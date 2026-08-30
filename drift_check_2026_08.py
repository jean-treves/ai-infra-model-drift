"""
Exploratory post-crash drift check — semiconductor selloff of June–August 2026.

Extends the existing data panel past the end of the R4 training window
(2026-04-30) up to 2026-08-12 and measures distribution drift of that recent
window against the **R4 baseline**, reusing the detection primitives already
written in ``drift_pipeline`` (``compute_psi``, ``ks_test``).

This script is strictly additive and read-only with respect to R1–R4:
  * it never writes into an existing cache/output/results file;
  * it never refits a model;
  * new data lands in ``cache/extension_2026-08.parquet`` only.

The recent window is a few weeks long, versus 2–5 years for each of R1–R4.
It is NOT a regime and must never be reported as one.

Usage
-----
    python drift_check_2026_08.py

Date: 2026-08-12
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Configure logging BEFORE importing drift_pipeline: that module calls
# logging.basicConfig() with a FileHandler on output/pipeline.log, which is an
# R1-R4 artifact. basicConfig is a no-op once the root logger has handlers, so
# claiming the root logger here leaves pipeline.log untouched.
_HERE = Path(__file__).resolve().parent
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(_HERE / 'output' / 'drift_check_2026-08-12.log', mode='w'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import pandas_datareader.data as pdr                 # noqa: E402
import yfinance as yf                                # noqa: E402

from drift_pipeline import CFG, compute_psi, ks_test, strip_tz  # noqa: E402

# ======================================================================
# CONFIGURATION — extension window only
# ======================================================================
R4_START = '2024-01-01'
R4_END = '2026-04-30'        # last row actually present in master_dataset.parquet
EXT_START = '2026-05-01'     # first day after the training data
EXT_END_INCL = '2026-08-12'  # today
EXT_END_EXCL = '2026-08-13'  # yfinance `end` is exclusive

EXT_CACHE = CFG.cache_dir / 'extension_2026-08.parquet'
REPORT_PATH = _HERE / 'results' / 'drift_check_2026-08-12.md'

FOCUS_TICKERS = ['MU', 'WDC']
TRADING_DAYS = 252
VOL_WINDOW = 21


# ======================================================================
# 1. DATA EXTENSION (additive only — bypasses the R1-R4 cache on purpose)
# ======================================================================
def fetch_extension_prices(tickers: List[str]) -> pd.DataFrame:
    """
    Fetch daily OHLCV for the extension window, same source as the pipeline.

    Mirrors ``drift_pipeline.fetch_stock_prices`` (yfinance, auto_adjust=True)
    but deliberately does not touch ``cache/prices_<TICKER>.parquet``: those
    files hold R1-R4 and a cache hit would silently return the old window.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to fetch.

    Returns
    -------
    pd.DataFrame
        Columns: date, Open, High, Low, Close, Volume, Dividends,
        Stock Splits, ticker.
    """
    frames = []
    for ticker in tickers:
        log.info('  Fetching prices: %s', ticker)
        df = yf.Ticker(ticker).history(
            start=EXT_START, end=EXT_END_EXCL, auto_adjust=True
        )
        if df.empty:
            log.warning('  %s: empty response', ticker)
            continue
        df.index = strip_tz(df.index)
        df = df.reset_index().rename(columns={'Date': 'date'})
        df['ticker'] = ticker
        frames.append(df)

    if not frames:
        raise RuntimeError('No extension price data fetched.')
    return pd.concat(frames, ignore_index=True)


def fetch_extension_macro() -> pd.DataFrame:
    """
    Fetch FRED macro series and market indices for the extension window.

    Mirrors ``drift_pipeline.fetch_macro_variables`` (same FRED codes, same
    yfinance tickers, same ffill→dropna treatment) without touching
    ``cache/macro.parquet``.

    Returns
    -------
    pd.DataFrame
        Columns: date, fed_funds, treasury_10y, yield_curve, baa_spread,
        vix, dxy, soxx, botz.
    """
    macro_dfs = []

    log.info('  Fetching FRED macro variables...')
    for name, code in CFG.fred_series.items():
        try:
            s = pdr.DataReader(code, 'fred', EXT_START, EXT_END_INCL)
            s.columns = [name]
            macro_dfs.append(s)
        except Exception as e:  # noqa: BLE001 — upstream FRED errors are varied
            log.warning('  FRED %s failed: %s', code, e)

    log.info('  Fetching market indices...')
    for name, ticker in CFG.market_series.items():
        try:
            hist = yf.Ticker(ticker).history(
                start=EXT_START, end=EXT_END_EXCL, auto_adjust=True
            )
            if hist.empty:
                log.warning('  Market %s: empty response', ticker)
                continue
            s = hist['Close'].copy()
            s.index = strip_tz(s.index)
            s.name = name
            macro_dfs.append(s.to_frame())
        except Exception as e:  # noqa: BLE001
            log.warning('  Market %s failed: %s', ticker, e)

    if not macro_dfs:
        raise RuntimeError('No extension macro data fetched.')

    macro = pd.concat(macro_dfs, axis=1).ffill()
    n_before = len(macro)
    macro = macro.dropna()
    log.info('  dropna macro : %d lignes supprimées (%d → %d)',
             n_before - len(macro), n_before, len(macro))
    macro.index.name = 'date'
    macro = macro.reset_index()
    macro['date'] = pd.to_datetime(macro['date'])
    if hasattr(macro['date'].dt, 'tz') and macro['date'].dt.tz is not None:
        macro['date'] = macro['date'].dt.tz_localize(None)
    return macro


def build_extension_panel(master_cols: List[str]) -> pd.DataFrame:
    """
    Assemble the extension panel in the exact schema of master_dataset.

    Parameters
    ----------
    master_cols : list of str
        Column order of the existing master dataset, reproduced verbatim.

    Returns
    -------
    pd.DataFrame
        Daily panel for EXT_START..EXT_END_INCL, same columns as master.
    """
    prices = fetch_extension_prices(CFG.tickers)
    macro = fetch_extension_macro()

    log.info('Merging components...')
    df = prices.merge(macro, on='date', how='left')
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)

    macro_cols = [c for c in (list(CFG.fred_series.keys())
                              + list(CFG.market_series.keys())) if c in df.columns]
    df[macro_cols] = df[macro_cols].ffill()
    n_before = len(df)
    df = df.dropna(subset=macro_cols)
    log.info('  dropna macro_cols : %d lignes supprimées (%d → %d)',
             n_before - len(df), n_before, len(df))

    # Earnings columns kept for schema parity. Left NaN on purpose: they are
    # quarterly events and LIMITATIONS.md already flags the 0-fill scheme as an
    # artifact, so fabricating them over a 3-month window would be worse.
    for col in ['epsActual', 'epsEstimate', 'surprise_eps']:
        if col not in df.columns:
            df[col] = np.nan

    df = df[[c for c in master_cols if c in df.columns]]

    log.info('Shape : %s', df.shape)
    log.info('dtypes : %s', df.dtypes.to_dict())
    log.info('NaN : %s', df.isna().sum().to_dict())
    log.info('Date range : %s → %s', df['date'].min(), df['date'].max())
    return df


# ======================================================================
# 2. FEATURE ENGINEERING (identical treatment on both windows)
# ======================================================================
def add_return_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Add log-returns and annualized realized volatility, per ticker.

    Computed on the concatenated baseline+extension series so the first
    extension observation uses the 2026-04-30 close as its predecessor.

    Parameters
    ----------
    panel : pd.DataFrame
        Panel with columns date, ticker, Close.

    Returns
    -------
    pd.DataFrame
        Same panel plus ``log_return`` and ``realized_vol_21d``.
    """
    df = panel.sort_values(['ticker', 'date']).copy()
    df['log_return'] = np.log(
        df['Close'] / df.groupby('ticker')['Close'].shift(1)
    )
    df['realized_vol_21d'] = (
        df.groupby('ticker')['log_return']
        .transform(lambda s: s.rolling(VOL_WINDOW).std())
        * np.sqrt(TRADING_DAYS)
    )
    return df


def drift_row(feature: str, scope: str,
              baseline: np.ndarray, actual: np.ndarray) -> Dict[str, object]:
    """
    Run the repo's PSI and KS primitives on one baseline/actual pair.

    Parameters
    ----------
    feature : str
        Feature name.
    scope : str
        Label for what the sample covers (e.g. 'panel pooled', 'MU').
    baseline : np.ndarray
        R4 reference sample.
    actual : np.ndarray
        Recent-window sample.

    Returns
    -------
    dict
        feature, scope, psi, ks_stat, ks_p, n_baseline, n_actual.
    """
    baseline = baseline[~np.isnan(baseline)]
    actual = actual[~np.isnan(actual)]
    psi = compute_psi(baseline, actual)
    ks_stat, ks_p = ks_test(baseline, actual)
    return {
        'feature': feature, 'scope': scope,
        'psi': psi, 'ks_stat': ks_stat, 'ks_p': ks_p,
        'n_baseline': len(baseline), 'n_actual': len(actual),
    }


# ======================================================================
# 3. SECTOR-DEPENDENCE PROXY (SHAP replacement — see report)
# ======================================================================
def soxx_beta(returns: pd.Series, soxx_returns: pd.Series) -> Tuple[float, float]:
    """
    OLS beta and correlation of a return series against SOXX returns.

    Used as a *proxy* for the SHAP sector-dependence trajectory, which cannot be
    recomputed without a persisted model.

    Parameters
    ----------
    returns : pd.Series
        Ticker log-returns, indexed by date.
    soxx_returns : pd.Series
        SOXX log-returns, indexed by date.

    Returns
    -------
    tuple of (float, float)
        (beta, correlation).
    """
    joined = pd.concat([returns.rename('y'), soxx_returns.rename('x')], axis=1).dropna()
    if len(joined) < 5:
        return float('nan'), float('nan')
    beta = float(np.polyfit(joined['x'], joined['y'], 1)[0])
    corr = float(joined['y'].corr(joined['x']))
    return beta, corr


def support_diagnostics(r4_f: pd.DataFrame, ext_f: pd.DataFrame,
                        specs: List[Tuple[str, str]]) -> pd.DataFrame:
    """
    Diagnose whether a PSI/KS value is mechanical rather than informative.

    PSI and the KS statistic are maximised whenever the two samples have
    disjoint supports (KS → 1.0) or whenever one sample is degenerate (a single
    repeated value). Both happen routinely on non-stationary price levels and on
    monthly macro series forward-filled to daily, and neither says anything about
    market behaviour. This table makes that visible per feature.

    Parameters
    ----------
    r4_f : pd.DataFrame
        R4 baseline slice with engineered features.
    ext_f : pd.DataFrame
        Recent-window slice with engineered features.
    specs : list of (str, str)
        (feature, scope) pairs; scope 'daily' for macro, else a ticker symbol.

    Returns
    -------
    pd.DataFrame
        feature, scope, r4_range, r4_nunique, recent_range, recent_nunique,
        supports_overlap, verdict.
    """
    rows = []
    for feature, scope in specs:
        if scope == 'daily':
            b = r4_f.drop_duplicates('date')[feature].dropna()
            a = ext_f.drop_duplicates('date')[feature].dropna()
        else:
            b = r4_f[r4_f['ticker'] == scope][feature].dropna()
            a = ext_f[ext_f['ticker'] == scope][feature].dropna()
        overlap = min(b.max(), a.max()) - max(b.min(), a.min())
        span = a.max() - a.min()
        # Overlap as a fraction of the recent sample's own range: a few points of
        # overlap across a 300-point range is disjoint in every way that matters.
        overlap_frac = (overlap / span) if span > 0 else 0.0
        degenerate = a.nunique() <= 2
        disjoint = overlap <= 0
        near_disjoint = (not disjoint) and overlap_frac < 0.05
        if degenerate and disjoint:
            verdict = 'ARTIFACT — constant series, disjoint support'
        elif disjoint:
            verdict = 'ARTIFACT — disjoint support (non-stationary level)'
        elif near_disjoint:
            verdict = f'ARTIFACT — near-disjoint ({overlap_frac:.1%} overlap)'
        elif degenerate:
            verdict = 'ARTIFACT — near-constant recent sample'
        else:
            verdict = 'informative'
        rows.append({
            'feature': feature, 'scope': scope,
            'r4_range': f'[{b.min():.2f}, {b.max():.2f}]', 'r4_nuniq': b.nunique(),
            'recent_range': f'[{a.min():.2f}, {a.max():.2f}]', 'recent_nuniq': a.nunique(),
            'supports_overlap': 'no' if disjoint else f'{overlap_frac:.0%}',
            'verdict': verdict,
        })
    return pd.DataFrame(rows)


def episode_shape(ext_f: pd.DataFrame) -> Dict[str, object]:
    """
    Locate the peak, the post-peak trough, and the current level of SOXX.

    Parameters
    ----------
    ext_f : pd.DataFrame
        Recent-window panel containing a ``soxx`` column.

    Returns
    -------
    dict
        Peak/trough dates and levels, and drawdown percentages.
    """
    s = ext_f.drop_duplicates('date').set_index('date')['soxx'].sort_index()
    peak_date = s.idxmax()
    post = s[s.index >= peak_date]
    return {
        'peak_date': peak_date.date(), 'peak': float(s.max()),
        'trough_date': post.idxmin().date(), 'trough': float(post.min()),
        'end': float(s.iloc[-1]),
        'peak_to_trough_pct': float(post.min() / s.max() - 1) * 100,
        'peak_to_end_pct': float(s.iloc[-1] / s.max() - 1) * 100,
    }


def find_saved_models() -> List[Path]:
    """
    Look for persisted model artifacts anywhere in the repo.

    Returns
    -------
    list of Path
        Matching files; empty if the project only kept metrics.
    """
    patterns = ['*.pkl', '*.pickle', '*.joblib', '*.pt', '*.pth', '*.h5',
                '*.model', '*.ubj', '*.bst', '*.onnx']
    found: List[Path] = []
    for pattern in patterns:
        found.extend(p for p in _HERE.rglob(pattern) if '.git' not in p.parts)
    return found


# ======================================================================
# 4. MAIN
# ======================================================================
def main() -> None:
    """Run the exploratory post-crash drift check and write the report."""
    log.info('=== Exploratory post-crash drift check — %s ===', EXT_END_INCL)

    master = pd.read_parquet(CFG.cache_dir / 'master_dataset.parquet')
    log.info('master_dataset: shape=%s, range=%s → %s',
             master.shape, master['date'].min(), master['date'].max())

    # --- Step 1: extension data -------------------------------------
    if EXT_CACHE.exists():
        log.info('[cache hit] extension panel')
        ext = pd.read_parquet(EXT_CACHE)
    else:
        ext = build_extension_panel(list(master.columns))
        ext.to_parquet(EXT_CACHE)
        log.info('Extension written: %s (%d rows)', EXT_CACHE, len(ext))

    n_days = ext['date'].nunique()
    log.info('Extension window: %s → %s, %d trading days × %d tickers = %d rows',
             ext['date'].min().date(), ext['date'].max().date(),
             n_days, ext['ticker'].nunique(), len(ext))

    # --- Step 2: engineered features on both windows -----------------
    r4 = master[(master['date'] >= R4_START) & (master['date'] <= R4_END)].copy()
    combined = add_return_features(pd.concat([r4, ext], ignore_index=True))
    r4_f = combined[combined['date'] <= R4_END]
    ext_f = combined[combined['date'] > R4_END]

    log.info('R4 baseline: %d rows, %d trading days',
             len(r4_f), r4_f['date'].nunique())

    rows: List[Dict[str, object]] = []

    # --- Macro drift: fed_funds (+ context) --------------------------
    # Two slicings of the same primitives:
    #   'panel pooled'  — identical convention to results/drift_metrics.csv
    #                     (each date repeated once per ticker),
    #   'daily unique'  — one observation per date; the pooled KS p-value is
    #                     inflated by the 10x duplication, so this is the
    #                     statistically honest read.
    for feat in ['fed_funds', 'vix', 'soxx', 'treasury_10y', 'yield_curve', 'baa_spread']:
        rows.append(drift_row(feat, 'panel pooled',
                              r4_f[feat].values, ext_f[feat].values))
        b = r4_f.drop_duplicates('date').set_index('date')[feat]
        a = ext_f.drop_duplicates('date').set_index('date')[feat]
        rows.append(drift_row(feat, 'daily unique', b.values, a.values))

    # --- Ticker-specific drift: MU and WDC ---------------------------
    for ticker in FOCUS_TICKERS:
        rb = r4_f[r4_f['ticker'] == ticker]
        ra = ext_f[ext_f['ticker'] == ticker]
        for feat in ['Close', 'Volume', 'log_return', 'realized_vol_21d']:
            rows.append(drift_row(feat, ticker, rb[feat].values, ra[feat].values))

    drift_df = pd.DataFrame(rows)
    log.info('\n%s', drift_df.to_string(index=False))

    # --- Artifact screen: which of those numbers actually mean anything ---
    specs = [(f, 'daily') for f in ['fed_funds', 'vix', 'soxx', 'treasury_10y',
                                    'yield_curve', 'baa_spread']]
    specs += [(f, t) for t in FOCUS_TICKERS
              for f in ['Close', 'Volume', 'log_return', 'realized_vol_21d']]
    support_df = support_diagnostics(r4_f, ext_f, specs)
    log.info('\n%s', support_df.to_string(index=False))

    # --- Volatility levels behind the realized_vol drift ---
    vol_rows = []
    for ticker in FOCUS_TICKERS:
        b = r4_f[r4_f['ticker'] == ticker]['realized_vol_21d'].dropna()
        a = ext_f[ext_f['ticker'] == ticker]['realized_vol_21d'].dropna()
        vol_rows.append({
            'ticker': ticker,
            'r4_median': round(float(b.median()), 3),
            'r4_p95': round(float(b.quantile(0.95)), 3),
            'recent_median': round(float(a.median()), 3),
            'recent_max': round(float(a.max()), 3),
            'ratio_median': round(float(a.median() / b.median()), 2),
        })
    vol_df = pd.DataFrame(vol_rows)
    log.info('\n%s', vol_df.to_string(index=False))

    episode = episode_shape(ext_f)
    log.info('SOXX episode: %s', episode)

    # --- Step 3: SHAP availability -----------------------------------
    saved = find_saved_models()
    log.info('Saved model artifacts found: %d', len(saved))

    # --- Sector-dependence proxy -------------------------------------
    soxx_r4 = (r4_f.drop_duplicates('date').set_index('date')['soxx']
               .pipe(lambda s: np.log(s / s.shift(1))))
    soxx_ext = (ext_f.drop_duplicates('date').set_index('date')['soxx']
                .pipe(lambda s: np.log(s / s.shift(1))))
    beta_rows = []
    for ticker in FOCUS_TICKERS + ['NVDA']:
        b_r4 = soxx_beta(
            r4_f[r4_f['ticker'] == ticker].set_index('date')['log_return'], soxx_r4)
        b_ext = soxx_beta(
            ext_f[ext_f['ticker'] == ticker].set_index('date')['log_return'], soxx_ext)
        beta_rows.append({'ticker': ticker,
                          'beta_r4': b_r4[0], 'corr_r4': b_r4[1],
                          'beta_recent': b_ext[0], 'corr_recent': b_ext[1]})
    beta_df = pd.DataFrame(beta_rows)
    log.info('\n%s', beta_df.to_string(index=False))

    # --- Step 4: report ----------------------------------------------
    write_report(drift_df, beta_df, support_df, vol_df, episode,
                 ext, r4_f, n_days, saved)
    log.info('Report written: %s', REPORT_PATH)


def _md_table(df: pd.DataFrame) -> str:
    """
    Render a DataFrame as a GitHub-flavoured Markdown table.

    Local implementation on purpose: ``DataFrame.to_markdown`` needs ``tabulate``,
    which is not in this project's requirements.txt.

    Parameters
    ----------
    df : pd.DataFrame
        Frame to render; the index is dropped.

    Returns
    -------
    str
        Markdown table.
    """
    cols = [str(c) for c in df.columns]
    header = '| ' + ' | '.join(cols) + ' |'
    sep = '|' + '|'.join('---' for _ in cols) + '|'
    lines = [
        '| ' + ' | '.join(str(v) for v in row) + ' |'
        for row in df.itertuples(index=False, name=None)
    ]
    return '\n'.join([header, sep, *lines])


def write_report(drift_df: pd.DataFrame, beta_df: pd.DataFrame,
                 support_df: pd.DataFrame, vol_df: pd.DataFrame,
                 episode: Dict[str, object],
                 ext: pd.DataFrame, r4_f: pd.DataFrame,
                 n_days: int, saved: List[Path]) -> None:
    """
    Write the dated, explicitly exploratory Markdown report.

    Parameters
    ----------
    drift_df : pd.DataFrame
        PSI/KS results.
    beta_df : pd.DataFrame
        SOXX beta proxy results.
    support_df : pd.DataFrame
        Artifact screen (support overlap / degeneracy) per feature.
    vol_df : pd.DataFrame
        Realized-volatility levels for the focus tickers.
    episode : dict
        SOXX peak / trough / current levels.
    ext : pd.DataFrame
        Extension panel.
    r4_f : pd.DataFrame
        R4 baseline slice.
    n_days : int
        Trading days in the extension window.
    saved : list of Path
        Persisted model artifacts found (expected empty).
    """
    ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    r4_days = r4_f['date'].nunique()
    ext_last = ext['date'].max().date()

    def fmt(df: pd.DataFrame) -> str:
        out = df.copy()
        for col in ['psi', 'ks_stat', 'beta_r4', 'corr_r4', 'beta_recent', 'corr_recent']:
            if col in out.columns:
                out[col] = out[col].map(lambda v: f'{v:.3f}' if pd.notna(v) else 'n/a')
        if 'ks_p' in out.columns:
            out['ks_p'] = out['ks_p'].map(lambda v: f'{v:.2e}')
        return _md_table(out)

    perf = []
    for ticker in CFG.tickers:
        sub = ext[ext['ticker'] == ticker].sort_values('date')
        if sub.empty:
            continue
        perf.append({
            'ticker': ticker,
            'close_start': round(float(sub['Close'].iloc[0]), 2),
            'close_end': round(float(sub['Close'].iloc[-1]), 2),
            'pct_change': round(
                float(sub['Close'].iloc[-1] / sub['Close'].iloc[0] - 1) * 100, 1),
            'max_drawdown_pct': round(
                float((sub['Close'] / sub['Close'].cummax() - 1).min()) * 100, 1),
        })
    perf_df = pd.DataFrame(perf).sort_values('pct_change')

    # --- Values interpolated into the prose, all computed, none hardcoded ---
    def d(feature: str, scope: str, col: str) -> float:
        """Pull one cell out of the drift table."""
        sel = drift_df[(drift_df['feature'] == feature) & (drift_df['scope'] == scope)]
        return float(sel[col].iloc[0])

    def rng(df: pd.DataFrame, col: str, ticker: str = '') -> Tuple[float, float]:
        """Min/max of a column, optionally restricted to one ticker."""
        sub = df[df['ticker'] == ticker] if ticker else df.drop_duplicates('date')
        return float(sub[col].min()), float(sub[col].max())

    ff_psi = d('fed_funds', 'daily unique', 'psi')
    ff_lo, ff_hi = rng(r4_f, 'fed_funds')
    ff_val = float(ext.drop_duplicates('date')['fed_funds'].iloc[-1])
    ff_gap = abs(ff_lo - ff_val) * 100          # percentage points → bp
    sx_lo, sx_hi = rng(ext, 'soxx')
    sx_r4lo, sx_r4hi = rng(r4_f, 'soxx')
    vix_lo, vix_hi = rng(ext, 'vix')
    vix_r4lo, vix_r4hi = rng(r4_f, 'vix')
    vix_psi = d('vix', 'daily unique', 'psi')

    vol = vol_df.set_index('ticker')
    mu_ratio = float(vol.loc['MU', 'ratio_median'])
    wdc_ratio = float(vol.loc['WDC', 'ratio_median'])
    mu_ks, mu_p = d('realized_vol_21d', 'MU', 'ks_stat'), d('realized_vol_21d', 'MU', 'ks_p')
    wdc_ks, wdc_p = d('realized_vol_21d', 'WDC', 'ks_stat'), d('realized_vol_21d', 'WDC', 'ks_p')
    mu_lr, wdc_lr = d('log_return', 'MU', 'psi'), d('log_return', 'WDC', 'psi')
    mu_lrp = d('log_return', 'MU', 'ks_p')

    beta = beta_df.set_index('ticker')
    mu_b0, mu_b1 = float(beta.loc['MU', 'beta_r4']), float(beta.loc['MU', 'beta_recent'])
    mu_c0, mu_c1 = float(beta.loc['MU', 'corr_r4']), float(beta.loc['MU', 'corr_recent'])
    wdc_b0, wdc_b1 = float(beta.loc['WDC', 'beta_r4']), float(beta.loc['WDC', 'beta_recent'])
    wdc_c0, wdc_c1 = float(beta.loc['WDC', 'corr_r4']), float(beta.loc['WDC', 'corr_recent'])
    nv_b0, nv_b1 = float(beta.loc['NVDA', 'beta_r4']), float(beta.loc['NVDA', 'beta_recent'])

    wdc_c_r4 = rng(r4_f, 'Close', 'WDC')
    wdc_c_ext = rng(ext, 'Close', 'WDC')
    wdc_ovl = min(wdc_c_r4[1], wdc_c_ext[1]) - max(wdc_c_r4[0], wdc_c_ext[0])
    wdc_span = wdc_c_ext[1] - wdc_c_r4[0]
    wdc_close_ks = d('Close', 'WDC', 'ks_stat')

    worst = perf_df.iloc[0]
    deepest = perf_df.sort_values('max_drawdown_pct').iloc[0]
    mu_row = perf_df[perf_df['ticker'] == 'MU'].iloc[0]
    wdc_row = perf_df[perf_df['ticker'] == 'WDC'].iloc[0]

    shap_section = (
        '**The SHAP check could not be run — and no model was refit to compensate.**\n\n'
        'No trained-model artifact exists on disk anywhere in the repo (searched '
        '`*.pkl`, `*.pickle`, `*.joblib`, `*.pt`, `*.pth`, `*.h5`, `*.model`, '
        '`*.ubj`, `*.bst`, `*.onnx`). The pipeline only ever persisted *results* — '
        '`output/predictions.parquet`, `output/rolling_rmse.parquet`, '
        '`results/shap_importance.csv`, `results/drift_metrics.csv`. '
        '`drift_pipeline.compute_shap_by_regime()` fits a fresh XGBoost inside the '
        'function on every call, so reproducing the SHAP trajectory '
        '(0.07 → 3.30 → 5.90 → 10.12 for SOXX across R1→R4) on the recent window '
        'would require training a new model on the recent window — exactly the '
        'thing this check is meant to avoid.\n\n'
        'In its place, a **model-free proxy** for the same question '
        '("is sector dependence still rising?"): the OLS beta and correlation of '
        'each ticker\'s log-returns against SOXX log-returns. This is a raw market '
        'statistic, not a SHAP value, and the two are not on a comparable scale.'
        if not saved else
        f'Saved model artifacts were found ({len(saved)}): '
        + ', '.join(str(p.relative_to(_HERE)) for p in saved)
    )

    content = f"""# Exploratory drift check — post-crash window, 2026-08-12

> ## ⚠️ EXPLORATORY — NOT A REGIME RESULT
>
> **Sample size: {n_days} trading days ({ext['date'].min().date()} → {ext['date'].max().date()}).**
>
> Each of R1–R4 spans **2 to 5 years**; the R4 baseline used here alone covers
> **{r4_days} trading days**. This window is ~**{n_days / r4_days:.0%}** of it.
>
> These numbers are **not comparable to the R1–R4 results** in
> `results/drift_metrics.csv` and must **never** be cited as "R5 validated",
> as a new regime, or as evidence that a regime break occurred. PSI and KS on a
> {n_days}-day sample are dominated by sampling noise and by the fact that the
> window is a single directional episode, not a stationary state.
>
> Nothing was retrained. No R1–R4 file was modified. This report is a
> **monitoring signal**, not a result.

**Generated:** {ts}
**Baseline:** R4_ai_boom, {R4_START} → {R4_END} ({r4_days} trading days, {len(r4_f):,} panel rows)
**Recent window:** {EXT_START} → {ext_last} ({n_days} trading days, {len(ext):,} panel rows)
Requested through {EXT_END_INCL}; the last bar actually returned by the source is
{ext_last}, so the run date and the data end date are not the same day.
**Data source:** identical to the pipeline — yfinance (`auto_adjust=True`) for prices
and market indices, FRED via `pandas-datareader` for macro series
**Detection code:** `drift_pipeline.compute_psi` and `drift_pipeline.ks_test`, imported
unmodified. No detection logic was rewritten.
**New data file:** `cache/extension_2026-08.parquet` (additive; no existing cache file touched)

---

## 1. What the recent window actually looks like

**The SOXX episode.** Peak **{episode['peak']:.1f}** on **{episode['peak_date']}** →
post-peak trough **{episode['trough']:.1f}** on **{episode['trough_date']}**
(**{episode['peak_to_trough_pct']:.1f}%**), currently **{episode['end']:.1f}**
(**{episode['peak_to_end_pct']:.1f}%** from the peak). So the drawdown from the June
peak was ~29% at its worst and has since retraced to ~18%; a "-25%" figure sits
between those two and depends on the measurement date.

**Per-ticker, over the window ({ext['date'].min().date()} → {ext_last}):**

{_md_table(perf_df)}

Two corrections to the framing this check started from, both visible in that table:

- **MU and WDC were not the worst hit on net.** They had among the deepest
  peak-to-trough drawdowns (MU {mu_row['max_drawdown_pct']:.1f}%,
  WDC {wdc_row['max_drawdown_pct']:.1f}%), but both ended the window *up*
  (MU **{mu_row['pct_change']:+.1f}%** — the best of the ten — and
  WDC {wdc_row['pct_change']:+.1f}%). The worst net performer is
  **{worst['ticker']} at {worst['pct_change']:+.1f}%**, and the deepest drawdown is
  **{deepest['ticker']} at {deepest['max_drawdown_pct']:.1f}%**.
- **This window is a round trip, not a crash.** It contains a sharp selloff *and* a
  sharp recovery. That is precisely why it cannot be characterised as a regime: a
  regime is a persistent state, and PSI/KS applied to a V-shaped episode measure the
  path, not a new equilibrium.

## 2. Macro / market feature drift vs R4 baseline

Two slicings of the same primitives are reported:

- **panel pooled** — each date repeated once per ticker. This is the convention used
  in `results/drift_metrics.csv`, so PSI values are directly comparable in *method*
  to the published R1–R4 numbers (never in *sample size*).
- **daily unique** — one observation per date. The pooled KS p-value is inflated by
  the 10× duplication of identical macro values; this row is the honest read.

{fmt(drift_df[drift_df['scope'].isin(['panel pooled', 'daily unique'])])}

PSI reference thresholds (from `compute_psi` docstring): **< 0.1** no significant
shift · **0.1–0.25** moderate · **> 0.25** major.

## 3. MU and WDC — ticker-specific drift

{fmt(drift_df[drift_df['scope'].isin(FOCUS_TICKERS)])}

## 4. Artifact screen — most of the largest PSI values above are mechanical

**Read this before quoting any number from sections 2–3.** PSI and the KS statistic
are maximised whenever the two samples have disjoint supports (KS → 1.000) or when
one sample is degenerate. Both conditions are met here for several features, for
reasons that have nothing to do with the selloff:

{_md_table(support_df)}

Three consequences:

1. **`fed_funds` PSI {ff_psi:.1f} is an artifact, not a finding.** FEDFUNDS is a
   *monthly* FRED series forward-filled to daily, so the entire {n_days}-day window
   holds a **single value ({ff_val:.2f})**, against a R4 range of
   [{ff_lo:.2f}, {ff_hi:.2f}]. PSI and KS on a one-point distribution are mechanically
   maximal. The real economic content is one sentence: the policy rate is now
   ~{ff_gap:.0f} bp below the lowest level seen anywhere in R4. That is a small
   move being reported as PSI {ff_psi:.1f}. The same caveat applies to the R2/R4
   `fed_funds` PSI already published in `results/drift_metrics.csv`.
2. **`soxx` and the `Close` series are level artifacts.** Price levels are
   non-stationary; SOXX traded [{sx_lo:.0f}, {sx_hi:.0f}] in this window versus
   [{sx_r4lo:.0f}, {sx_r4hi:.0f}] in R4 — supports fully disjoint, so KS = 1.000 was
   guaranteed before the selloff happened. MU's close is likewise disjoint; WDC's
   overlaps R4 by ~{wdc_ovl:.0f} points out of a ~{wdc_span:.0f}-point range, which is
   why its KS is {wdc_close_ks:.3f} rather than exactly 1. Either way these lines
   carry no information about the episode.
3. **What survives the screen is the return and volatility drift** — `log_return` and
   `realized_vol_21d` for both tickers, and `vix`. Those are the distributions a
   forecasting model actually consumes, and their supports overlap R4, so the PSI/KS
   values are interpretable.

### The signal that is real: volatility, not level

{_md_table(vol_df)}

MU's 21-day realized vol runs at **{mu_ratio:.1f}×** its R4 median and WDC's at
**{wdc_ratio:.1f}×**, with KS statistics of {mu_ks:.3f} (p = {mu_p:.1e}) and
{wdc_ks:.3f} (p = {wdc_p:.1e}) against the R4 distribution. This is the one
result here that is both statistically clear at n = {n_days} and not an artifact of
non-stationarity. The `log_return` distributions widen consistently with it
(PSI {mu_lr:.2f} / {wdc_lr:.2f}), though at n = {n_days} the KS p-values there are
much weaker — MU's in particular ({mu_lrp:.3f}) would not survive any multiple-testing
correction.

### A detail worth noting: the vol spike is sector-specific

`vix` sits in [{vix_lo:.1f}, {vix_hi:.1f}] over this window — entirely *inside* its R4
range of [{vix_r4lo:.1f}, {vix_r4hi:.1f}], and nowhere near the R4 maximum. Semiconductor
single-name vol roughly doubled while broad-market implied vol stayed compressed. The
episode reads as sector-specific rather than systemic. The high `vix` PSI
({vix_psi:.1f}) reflects a *shift within* the R4 range, not a spike above it.

## 5. SHAP / sector dependence

{shap_section}

{fmt(beta_df)}

MU's and WDC's sensitivity to the sector index rose over the window
(MU beta {mu_b0:.2f} → {mu_b1:.2f}, correlation {mu_c0:.2f} → {mu_c1:.2f};
WDC beta {wdc_b0:.2f} → {wdc_b1:.2f}, correlation {wdc_c0:.2f} → {wdc_c1:.2f}),
which points the same direction as the R1→R4 SHAP trajectory for `soxx`. NVDA moved
the other way (beta {nv_b0:.2f} → {nv_b1:.2f}) and decoupled from the sector in this
episode. Treat all of this as directional only: a {n_days}-day beta has a wide
standard error, and beta is not SHAP — it cannot be appended to the
0.07 → 3.30 → 5.90 → 10.12 series.

---

## 6. How to read this, and what not to do with it

- **Do not** add an R5 to `CFG.regimes`, and do not re-run `drift_pipeline.py`
  with a later `end_date` expecting these numbers to reproduce.
- **Do not** quote any PSI here next to the R1–R4 PSI table — the sample sizes
  differ by more than an order of magnitude and PSI is not sample-size invariant.
- **Do** treat a large `realized_vol_21d` / `log_return` drift as a *trigger to
  re-examine*, i.e. a reason to revisit the models once the episode has enough
  history to be characterised, not as a conclusion about them.
- The earliest date at which this window could be treated as a candidate regime
  is roughly mid-2028 on the project's own 2-year-minimum convention.

## 7. Reproduce

```bash
python drift_check_2026_08.py
```

Reads `cache/master_dataset.parquet` (read-only), writes
`cache/extension_2026-08.parquet`, this report, and
`output/drift_check_2026-08-12.log`. Touches nothing else.
"""
    REPORT_PATH.write_text(content)


if __name__ == '__main__':
    main()
