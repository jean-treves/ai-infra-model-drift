import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import recursive_olsresiduals
from statsmodels.stats.multitest import multipletests
from pathlib import Path
import os
from typing import Tuple, Optional


def diebold_mariano(d: np.ndarray, h: int) -> Tuple[float, float]:
    """
    Compute the Diebold-Mariano test statistic with Harvey, Leybourne and Newbold correction.
    
    Parameters
    ----------
    d : np.ndarray
        Loss differential array (e.g., e_model^2 - e_benchmark^2)
    h : int
        Forecast horizon
        
    Returns
    -------
    stat : float
        DM test statistic
    p_value : float
        Two-sided p-value
    """
    n = len(d)
    # n = h makes the HLN factor exactly 0 (a DM of 0, p = 1): refused, never reported.
    if n <= h:
        raise ValueError(f"Sample size {n} must be greater than horizon {h}")
    
    # Compute autocovariances
    gamma = np.zeros(h)
    for lag in range(h):
        gamma[lag] = np.sum((d[lag:] - np.mean(d)) * (d[:n-lag] - np.mean(d))) / n
    
    # Long-run variance: rectangular kernel, Bartlett weights (1 - j/h) when it is not positive
    lr_var = gamma[0] + 2 * np.sum(gamma[1:h])
    if lr_var <= 0:
        lr_var = gamma[0] + 2 * np.sum((1 - np.arange(1, h) / h) * gamma[1:h])
    
    # Harvey, Leybourne and Newbold (1997) correction factor
    adjustment = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    
    # DM statistic with correction
    dm_stat = np.mean(d) * adjustment / np.sqrt(lr_var / n) if lr_var > 0 else 0.0
    
    # Two-sided p-value from Student's t distribution with n-1 degrees of freedom
    p_value = 2 * (1 - stats.t.cdf(abs(dm_stat), df=n-1))
    
    return float(dm_stat), float(p_value)


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    """
    Compute Population Stability Index (PSI) with 10 bins.
    
    Uses deciles of the reference distribution to create bins, with open extremes.
    Applies a floor of 1e-6 to proportions to avoid log(0).
    
    Parameters
    ----------
    reference : np.ndarray
        Reference distribution
    current : np.ndarray
        Current distribution
        
    Returns
    -------
    psi_value : float
        PSI value
    """
    # Create bins based on reference deciles
    bins = np.percentile(reference, np.linspace(0, 100, 11))
    bins[0] = -np.inf  # Open lower bound
    bins[-1] = np.inf  # Open upper bound
    
    # Compute proportions with floor
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)
    
    # Apply floor to proportions
    ref_props = np.maximum(ref_counts / len(reference), 1e-6)
    cur_props = np.maximum(cur_counts / len(current), 1e-6)
    
    # PSI calculation: sum of (observed - expected) * log(observed / expected)
    psi_value = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
    
    return float(psi_value)


def psi_pvalue(psi_value: float, n_ref: int, n_post: int) -> float:
    """
    p-value of a PSI with 10 bins under no drift (Yurdakul 2018).

    Parameters
    ----------
    psi_value : float
        PSI of the post sample against the reference.
    n_ref, n_post : int
        Sizes of the two samples.

    Returns
    -------
    float
        P(chi2(9) > PSI / (1/n_ref + 1/n_post)). Assumes independent draws.
    """
    return float(stats.chi2.sf(psi_value / (1 / n_ref + 1 / n_post), 9))


def adjust_pvalues(p: pd.Series) -> pd.DataFrame:
    """
    Benjamini-Hochberg and Bonferroni adjusted p-values over one family of tests.

    Parameters
    ----------
    p : pd.Series
        Raw p-values. NaN (a ticker that was not tested) is not counted in the family.

    Returns
    -------
    pd.DataFrame
        Columns 'bh' and 'bonf' on the index of ``p``, NaN where ``p`` is NaN.
    """
    adjusted = pd.DataFrame(np.nan, index=p.index, columns=['bh', 'bonf'])
    tested = p.notna()
    if tested.any():
        for column, method in (('bh', 'fdr_bh'), ('bonf', 'bonferroni')):
            adjusted.loc[tested, column] = multipletests(p[tested], method=method)[1]
    return adjusted


def cusum_first_exit(e: np.ndarray) -> Optional[int]:
    """
    Compute CUSUM first exit from 5% bounds.
    
    Implements the exact logic from Brown, Durbin and Evans (1975):
    Uses recursive residuals from OLS of e on constant, with 95% confidence bounds.
    
    The returned value is a 0-based index into the e array.
    
    Parameters
    ----------
    e : np.ndarray
        Residual series (errors from forecasts)
        
    Returns
    -------
    exit_index : int or None
        0-based index of first exit in e, or None if no exit
    """
    # OLS of e on constant (intercept only model)
    X = np.ones((len(e), 1))
    model = sm.OLS(e, X).fit()
    
    # Get recursive residuals and bounds
    out = recursive_olsresiduals(model, alpha=0.95)
    cusum = out[5][1:]  # CUSUM values (skip first which is 0)
    bounds = out[6]      # (lower_bound, upper_bound) tuple
    
    # Find first index where CUSUM is outside bounds
    hit = np.flatnonzero((cusum < bounds[0]) | (cusum > bounds[1]))
    
    # Return 0-based index in e, or None if no exit
    # Note: cusum[0] corresponds to e[1], so cusum index j corresponds to e index j+1
    return int(hit[0]) + 1 if hit.size > 0 else None


def part_a(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Part A: Forecast error analysis by (ticker, model).
    
    Computes RMSE of log errors vs anchored random walk, Diebold-Mariano test,
    and CUSUM first exit for each (ticker, model) combination.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        Forecasts with columns: date, ticker, model, actual, predicted
        
    Returns
    -------
    result : pd.DataFrame
        One row per (ticker, model) with metrics:
        ticker, model, n, rmse, rmse_rw, dm, p_value, cusum_first_exit (daily errors),
        cusum_block_first_exit (one mean error per 63-day block; last date of that block),
        dropped_first_block, dropped_nonpositive, then p_value adjusted for the number of
        tickers tested with the same model (p_bh, p_bonf).
    """
    # Validate input
    if predictions.duplicated(subset=['date', 'ticker', 'model']).any():
        raise ValueError("Duplicate (date, ticker, model) found")
    
    # Sort by date within each group
    predictions = predictions.sort_values(['ticker', 'model', 'date']).reset_index(drop=True)
    
    results = []
    
    for (ticker, model), group in predictions.groupby(['ticker', 'model']):
        # Check if length is multiple of 63 (walk_forward_step)
        if len(group) % 63 != 0:
            raise ValueError(f"Series length {len(group)} for {ticker}-{model} is not a multiple of 63")
        
        # Calculate block index k and horizon h
        group = group.copy()
        group['k'] = np.arange(len(group))
        group['block'] = group['k'] // 63
        group['h'] = group['k'] % 63 + 1  # 1-based horizon
        
        # Calculate log error: e = log(predicted / actual)
        # Only for positive predicted and actual values
        mask_positive = (group['predicted'] > 0) & (group['actual'] > 0)
        group['e'] = np.where(mask_positive, np.log(group['predicted'] / group['actual']), np.nan)
        
        # Reference random walk: e0 = log(P0 / actual) where P0 is last actual of previous block
        group['e0'] = np.nan
        
        # For each block except the first (block 0), calculate e0
        for block in group['block'].unique():
            if block == 0:
                # First block has no anchor - will be dropped
                continue
            
            # Get last actual of previous block
            prev_block_data = group[group['block'] == block - 1]
            if len(prev_block_data) > 0:
                P0 = prev_block_data['actual'].iloc[-1]  # Last actual of previous block
                # Apply to current block
                curr_mask = group['block'] == block
                group.loc[curr_mask, 'e0'] = np.log(P0 / group.loc[curr_mask, 'actual'])
        
        # Keep only rows with valid e and e0 (positive predictions and not in block 0)
        valid_mask = mask_positive & (group['block'] > 0)
        group_valid = group[valid_mask].copy()
        
        # Track dropped rows
        dropped_first_block = 63  # First block size (always dropped - no anchor)
        dropped_nonpositive = int((~mask_positive).sum())
        
        if len(group_valid) == 0:
            # No valid rows - return NaN metrics
            results.append({
                'ticker': ticker,
                'model': model,
                'n': 0,
                'rmse': np.nan,
                'rmse_rw': np.nan,
                'dm': np.nan,
                'p_value': np.nan,
                'cusum_first_exit': None,
                'cusum_block_first_exit': None,
                'dropped_first_block': dropped_first_block,
                'dropped_nonpositive': dropped_nonpositive
            })
            continue
        
        # Calculate RMSE of e and e0
        rmse = float(np.sqrt(np.mean(group_valid['e']**2)))
        rmse_rw = float(np.sqrt(np.mean(group_valid['e0']**2)))
        
        # Diebold-Mariano test on squared errors
        d = group_valid['e']**2 - group_valid['e0']**2
        dm_stat, p_value = diebold_mariano(d.values, h=63)
        
        # CUSUM first exit on e
        cusum_exit = cusum_first_exit(group_valid['e'].values)
        
        # Map CUSUM exit index to date (if any)
        # The contract's cusum_first_exit returns a 0-based index into e (which is group_valid['e'])
        cusum_date = None
        if cusum_exit is not None and cusum_exit < len(group_valid):
            cusum_date = group_valid.iloc[cusum_exit]['date']

        # Errors chain inside a block, which the CUSUM test does not allow for: on daily errors it
        # fires with no break at all. So it also runs on one error per block, the block's mean.
        by_block = group_valid.groupby('block')
        # From 3 blocks: with 2, the recursive residuals leave no degree of freedom.
        block_exit = cusum_first_exit(by_block['e'].mean().to_numpy()) if by_block.ngroups > 2 else None
        block_date = None if block_exit is None else by_block['date'].max().iloc[block_exit]

        results.append({
            'ticker': ticker,
            'model': model,
            'n': len(group_valid),
            'rmse': rmse,
            'rmse_rw': rmse_rw,
            'dm': dm_stat,
            'p_value': p_value,
            'cusum_first_exit': cusum_date,
            'cusum_block_first_exit': block_date,
            'dropped_first_block': dropped_first_block,
            'dropped_nonpositive': dropped_nonpositive
        })
    
    result_df = pd.DataFrame(results)
    # Sort for consistent ordering (tickers and models alphabetically)
    result_df = result_df.sort_values(['ticker', 'model']).reset_index(drop=True)
    # One family per model, like one per detector in part B: its DM tests across tickers.
    # The test is two-sided, so the sign of dm still says who wins.
    adjusted = pd.concat(adjust_pvalues(rows['p_value']) for _, rows in result_df.groupby('model'))
    return result_df.join(adjusted.add_prefix('p_'))


def cusum_report_lines(part_a_result: pd.DataFrame) -> list[str]:
    """CUSUM lines of the report.

    Parameters
    ----------
    part_a_result : pd.DataFrame
        The ``part_a`` table; only ``model``, ``ticker`` and ``cusum_block_first_exit`` are read.

    Returns
    -------
    list[str]
        The count on one error per block, then what the daily ``cusum_first_exit`` column is worth.
    """
    hits = part_a_result[part_a_result['cusum_block_first_exit'].notna()]
    names = ", ".join(f"{row.model} {row.ticker}" for row in hits.itertuples()) or "aucune"
    pairs = len(part_a_result)
    expected = f"{0.05 * pairs:.1f}".replace('.', ',')
    return [
        f"Ruptures CUSUM (bornes à 5 %, une erreur par bloc de 63 jours) : {len(hits)}/{pairs} paires ({names}), "
        f"pour {expected} attendue par hasard avec des erreurs indépendantes.",
        "La colonne cusum_first_exit teste les erreurs journalières, qui s'enchaînent dans chaque bloc : elle sort "
        "des bornes même sans rupture et ne vaut pas test.",
    ]


def rmse_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Part A: RMSE by horizon (pooled across tickers).
    
    Computes RMSE for horizons h in {1, 5, 21, 63} across all tickers.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        Forecasts with columns: date, ticker, model, actual, predicted
        
    Returns
    -------
    result : pd.DataFrame
        One row per (model, h) for h in {1, 5, 21, 63}, columns: model, h, n, rmse, rmse_rw
    """
    # Validate input
    if predictions.duplicated(subset=['date', 'ticker', 'model']).any():
        raise ValueError("Duplicate (date, ticker, model) found")
    
    predictions = predictions.sort_values(['ticker', 'model', 'date']).reset_index(drop=True)
    
    results = []
    horizons = [1, 5, 21, 63]
    
    for model in predictions['model'].unique():
        model_data = predictions[predictions['model'] == model]
        
        for (ticker, ticker_group) in model_data.groupby('ticker'):
            if len(ticker_group) % 63 != 0:
                raise ValueError(f"Series length {len(ticker_group)} for {ticker}-{model} is not a multiple of 63")
            
            ticker_group = ticker_group.copy()
            ticker_group['k'] = np.arange(len(ticker_group))
            ticker_group['block'] = ticker_group['k'] // 63
            ticker_group['h'] = ticker_group['k'] % 63 + 1
            
            # Calculate log error
            mask_positive = (ticker_group['predicted'] > 0) & (ticker_group['actual'] > 0)
            ticker_group['e'] = np.where(mask_positive, np.log(ticker_group['predicted'] / ticker_group['actual']), np.nan)
            
            # Reference random walk
            ticker_group['e0'] = np.nan
            
            for block in ticker_group['block'].unique():
                if block == 0:
                    continue
                prev_block_data = ticker_group[ticker_group['block'] == block - 1]
                if len(prev_block_data) > 0:
                    P0 = prev_block_data['actual'].iloc[-1]
                    curr_mask = ticker_group['block'] == block
                    ticker_group.loc[curr_mask, 'e0'] = np.log(P0 / ticker_group.loc[curr_mask, 'actual'])
            
            # Keep valid rows (positive predictions and not block 0)
            valid_mask = mask_positive & (ticker_group['block'] > 0)
            ticker_valid = ticker_group[valid_mask]
            
            if len(ticker_valid) == 0:
                continue
            
            # Calculate RMSE for each horizon
            for h in horizons:
                h_data = ticker_valid[ticker_valid['h'] == h]
                if len(h_data) > 0:
                    rmse = float(np.sqrt(np.mean(h_data['e']**2)))
                    rmse_rw = float(np.sqrt(np.mean(h_data['e0']**2)))
                    
                    # Check if we already have this (model, h) from another ticker
                    existing_idx = None
                    for i, r in enumerate(results):
                        if r['model'] == model and r['h'] == h:
                            existing_idx = i
                            break
                    
                    if existing_idx is None:
                        results.append({
                            'model': model,
                            'h': h,
                            'n': len(h_data),
                            'rmse': rmse**2 * len(h_data), # Store sum of squared errors
                            'rmse_rw': rmse_rw**2 * len(h_data) # Store sum of squared errors
                        })
                    else:
                        results[existing_idx]['n'] += len(h_data)
                        results[existing_idx]['rmse'] += rmse**2 * len(h_data)
                        results[existing_idx]['rmse_rw'] += rmse_rw**2 * len(h_data)
    
    result_df = pd.DataFrame(results)
    # Convert sum of squared errors back to RMSE
    result_df['rmse'] = np.sqrt(result_df['rmse'] / result_df['n'])
    result_df['rmse_rw'] = np.sqrt(result_df['rmse_rw'] / result_df['n'])
    # Sort for consistent ordering
    result_df = result_df.sort_values(['model', 'h']).reset_index(drop=True)
    return result_df


def part_b(cache_dir: str) -> pd.DataFrame:
    """
    Part B: Drift analysis of returns after the sample period.
    
    Compares the last 252 returns up to 2026-04-13 with returns from 2026-04-14 onward.
    Uses Kolmogorov-Smirnov test, PSI, and volatility ratio.
    
    Parameters
    ----------
    cache_dir : str
        Directory containing prices_*.parquet files
        
    Returns
    -------
    result : pd.DataFrame
        One row per ticker with drift metrics:
        ticker, ks_stat, ks_p, psi, psi_p, psi_crit, vol_ref, vol_post, vol_ratio, n_post,
        then psi_p and ks_p adjusted for the number of tickers tested (psi_p_bh,
        psi_p_bonf, ks_p_bh, ks_p_bonf).
    """
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache directory {cache_dir} not found")
    
    results = []
    
    for price_file in sorted(cache_path.glob("prices_*.parquet")):
        ticker = price_file.stem.removeprefix("prices_")
        
        # Load price data
        df = pd.read_parquet(price_file)
        df = df.sort_values('date').reset_index(drop=True)
        
        # Calculate log returns: r = log(Close_t / Close_{t-1})
        df['returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df = df.dropna(subset=['returns']).reset_index(drop=True)
        
        # Reference period: last 252 returns up to 2026-04-13 inclusive
        last_forecast = pd.Timestamp('2026-04-13')
        ref_mask = df['date'] <= last_forecast
        reference = df.loc[ref_mask, 'returns'].tail(252).values
        
        if len(reference) < 252:
            # Not enough reference data - insufficient for test
            results.append({
                'ticker': ticker,
                'ks_stat': np.nan,
                'ks_p': np.nan,
                'psi': np.nan,
                'psi_p': np.nan,
                'psi_crit': np.nan,
                'vol_ref': np.nan,
                'vol_post': np.nan,
                'vol_ratio': np.nan,
                'n_post': 0
            })
            continue
        
        # Post period: returns from 2026-04-14 to last session
        first_post = pd.Timestamp('2026-04-14')
        post_mask = df['date'] >= first_post
        current = df.loc[post_mask, 'returns'].values
        
        n_post = len(current)
        if n_post < 20:
            # Insufficient post data for test
            results.append({
                'ticker': ticker,
                'ks_stat': np.nan,
                'ks_p': np.nan,
                'psi': np.nan,
                'psi_p': np.nan,
                'psi_crit': np.nan,
                'vol_ref': np.nan,
                'vol_post': np.nan,
                'vol_ratio': np.nan,
                'n_post': n_post
            })
            continue
        
        # Kolmogorov-Smirnov two-sample test
        ks_stat, ks_p = stats.ks_2samp(reference, current)
        
        # PSI with 10 bins
        psi_value = psi(reference, current)
        
        # PSI critical value (Yurdakul 2018): chi2_0.95(9) * (1/n_ref + 1/n_post)
        chi2_crit = stats.chi2.ppf(0.95, 9)
        psi_crit = chi2_crit * (1 / len(reference) + 1 / n_post)
        
        # Volatility (annualized, ddof=1)
        vol_ref = float(np.std(reference, ddof=1) * np.sqrt(252))
        vol_post = float(np.std(current, ddof=1) * np.sqrt(252))
        vol_ratio = float(vol_post / vol_ref if vol_ref > 0 else np.nan)
        
        results.append({
            'ticker': ticker,
            'ks_stat': float(ks_stat),
            'ks_p': float(ks_p),
            'psi': float(psi_value),
            'psi_p': psi_pvalue(psi_value, len(reference), n_post),
            'psi_crit': float(psi_crit),
            'vol_ref': vol_ref,
            'vol_post': vol_post,
            'vol_ratio': vol_ratio,
            'n_post': int(n_post)
        })
    
    result_df = pd.DataFrame(results)
    # Sort for consistent ordering (alphabetically by ticker)
    result_df = result_df.sort_values('ticker').reset_index(drop=True)
    # One family per detector: the PSI tests of all tickers, and separately their KS tests.
    for detector in ('psi', 'ks'):
        adjusted = adjust_pvalues(result_df[f'{detector}_p'])
        result_df = result_df.join(adjusted.add_prefix(f'{detector}_p_'))
    return result_df


if __name__ == "__main__":
    # This block runs only when script is executed directly
    # Part A analysis
    predictions_path = "output/predictions.parquet"
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Predictions file {predictions_path} not found")
    
    predictions = pd.read_parquet(predictions_path)
    part_a_result = part_a(predictions)
    horizon_result = rmse_by_horizon(predictions)
    
    # Part B analysis
    part_b_result = part_b("cache")
    
    # Generate report
    from datetime import datetime, timezone
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    
    report_lines = []
    report_lines.append(f"Généré le {timestamp} (UTC)")
    report_lines.append("")
    report_lines.append("Partie A: 2017-10-03 -> 2026-04-13")
    report_lines.append("Partie B: 2026-04-14 -> " + str(pd.read_parquet("cache/prices_NVDA.parquet")['date'].max().date()))
    report_lines.append("")
    
    # Dropped rows table
    dropped_info = part_a_result[['ticker', 'model', 'dropped_first_block', 'dropped_nonpositive']].copy()
    dropped_info = dropped_info[(dropped_info['dropped_first_block'] > 0) | (dropped_info['dropped_nonpositive'] > 0)]
    if len(dropped_info) > 0:
        report_lines.append("Lignes ecartees :")
        report_lines.append(dropped_info.to_markdown(index=False))
        report_lines.append("")
    else:
        report_lines.append("Aucune ligne ecartee.")
        report_lines.append("")
    
    # Part A results table
    part_a_display = part_a_result[['ticker', 'model', 'n', 'rmse', 'rmse_rw', 'dm', 'p_value', 'p_bh', 'p_bonf',
                                    'cusum_first_exit']].copy()
    part_a_display['cusum_first_exit'] = part_a_display['cusum_first_exit'].apply(
        lambda x: x.strftime("%Y-%m-%d") if isinstance(x, pd.Timestamp) else ("---" if pd.isna(x) else str(x))
    )
    report_lines.append("Resume partie A :")
    report_lines.append(part_a_display.to_markdown(index=False))
    report_lines.append("")
    
    # Horizons table
    report_lines.append("RMSE par horizon :")
    report_lines.append(horizon_result.to_markdown(index=False))
    report_lines.append("")
    
    # Part B results table
    part_b_display = part_b_result.drop(
        columns=['psi_p', 'psi_p_bh', 'psi_p_bonf', 'ks_p_bh', 'ks_p_bonf'])
    # Format numeric columns for readability
    for col in ['ks_stat', 'ks_p', 'psi', 'psi_crit', 'vol_ref', 'vol_post', 'vol_ratio']:
        if col in part_b_display.columns:
            part_b_display[col] = part_b_display[col].apply(
                lambda x: f"{x:.6f}" if not pd.isna(x) else "---"
            )
    report_lines.append("Resume partie B :")
    report_lines.append(part_b_display.to_markdown(index=False))
    report_lines.append("")

    test_columns = ['ticker', 'psi_p', 'psi_p_bh', 'psi_p_bonf', 'ks_p', 'ks_p_bh', 'ks_p_bonf']
    report_lines.append("Tests multiples (une famille par détecteur, un test par ticker) :")
    report_lines.append(part_b_result[test_columns].to_markdown(index=False, floatfmt=".6f"))
    report_lines.append("")

    # Conclusion
    # Battent la marche aléatoire ancrée (DM < 0, p < 0,05)
    better = part_a_result[(part_a_result['dm'] < 0) & (part_a_result['p_value'] < 0.05)]
    better_sarimax = ", ".join(sorted(better[better['model'] == 'SARIMAXModel']['ticker'].tolist())) or "aucun"
    better_xgb = ", ".join(sorted(better[better['model'] == 'XGBoostModel']['ticker'].tolist())) or "aucun"
    better_lstm = ", ".join(sorted(better[better['model'] == 'LSTMModel']['ticker'].tolist())) or "aucun"
    
    # Font pire qu'elle (DM > 0, p < 0,05)
    worse = part_a_result[(part_a_result['dm'] > 0) & (part_a_result['p_value'] < 0.05)]
    worse_sarimax = ", ".join(sorted(worse[worse['model'] == 'SARIMAXModel']['ticker'].tolist())) or "aucun"
    worse_xgb = ", ".join(sorted(worse[worse['model'] == 'XGBoostModel']['ticker'].tolist())) or "aucun"
    worse_lstm = ", ".join(sorted(worse[worse['model'] == 'LSTMModel']['ticker'].tolist())) or "aucun"
    
    # Dérivent (PSI > 0,25)
    drifting = part_b_result[part_b_result['psi'] > 0.25]['ticker'].tolist()
    drifting_str = ", ".join(sorted(drifting)) if drifting else "aucun"
    
    # PSI au-delà du bruit à 5 % (Yurdakul 2018)
    beyond = part_b_result[part_b_result['psi'] > part_b_result['psi_crit']]['ticker'].tolist()
    beyond_str = ", ".join(sorted(beyond)) if beyond else "aucun"
    
    report_lines.append("Battent la marche aléatoire ancrée (DM < 0, p < 0,05) : SARIMAXModel = " + better_sarimax + " ; XGBoostModel = " + better_xgb + " ; LSTMModel = " + better_lstm)
    report_lines.append("Font pire qu'elle (DM > 0, p < 0,05) : SARIMAXModel = " + worse_sarimax + " ; XGBoostModel = " + worse_xgb + " ; LSTMModel = " + worse_lstm)
    for method, column in (('Benjamini-Hochberg', 'p_bh'), ('Bonferroni', 'p_bonf')):
        for verdict, side in (("Battent la marche aléatoire ancrée", part_a_result['dm'] < 0),
                              ("Font pire qu'elle", part_a_result['dm'] > 0)):
            hits = part_a_result[side & (part_a_result[column] < 0.05)]
            names = " ; ".join(f"{model} = " + (", ".join(sorted(hits.loc[hits['model'] == model, 'ticker'])) or "aucun")
                               for model in ('SARIMAXModel', 'XGBoostModel', 'LSTMModel'))
            report_lines.append(f"{verdict} après {method} (p < 0,05, famille de 10 par modèle) : {names}")
    report_lines.append("Dérivent (PSI > 0,25) : " + drifting_str)
    report_lines.append("PSI au-delà du bruit à 5 % (Yurdakul 2018) : " + beyond_str)
    for detector in ('psi', 'ks'):
        raw, bh, bonf = (
            ", ".join(part_b_result.loc[part_b_result[f'{detector}_p{suffix}'] < 0.05, 'ticker'])
            or "aucun" for suffix in ('', '_bh', '_bonf'))
        report_lines.append(f"{detector.upper()} à p < 0,05 : brut = {raw} ; "
                            f"Benjamini-Hochberg = {bh} ; Bonferroni = {bonf}")
    report_lines.extend(cusum_report_lines(part_a_result))
    report_lines.append("")
    report_lines.append("Note : Les exogènes étaient réalisées (prévision conditionnelle). Aucune affirmation de rentabilité n'est faite : une précision de prévision n'est pas une performance de trading (Hua et al. 2026).")
    report_lines.append("Les p-values de la partie B supposent des rendements indépendants ; la volatilité étant groupée, elles sont optimistes, même corrigées (LIMITATIONS.md §8).")

    # Write report
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "refine_2026-10-06.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    
    print(f"Analysis complete. Report written to {report_path}")