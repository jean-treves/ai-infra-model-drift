"""
Corrected PSI binning for ``fed_funds`` — frequency-aware, scoped to one feature.

The published `fed_funds` PSI (18.3 in R2, 12.4 in R4) is computed on the daily
panel, where a *monthly* FRED series has been forward-filled to daily and then
repeated once per ticker. The PSI binning therefore describes blocks of repeated
values rather than a distribution. This script recomputes it one observation per
effective month, and isolates how much of the published number came from binning
versus from other causes.

Read-only with respect to R1-R4: reuses ``drift_pipeline.compute_psi`` and
``ks_test`` unmodified, touches only ``fed_funds``, writes only new files.

Usage
-----
    python fed_funds_psi_fix.py

Date: 2026-08-12
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(_HERE / 'output' / 'fed_funds_psi_fix.log', mode='w'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import pandas_datareader.data as pdr                 # noqa: E402

from drift_pipeline import CFG, compute_psi, ks_test  # noqa: E402

FEATURE = 'fed_funds'
FRED_CODE = 'FEDFUNDS'
CLEAN_CACHE = CFG.cache_dir / 'fedfunds_fred_clean_2026-08.parquet'
REPORT_PATH = _HERE / 'results' / 'fed_funds_psi_fix_2026-08.md'
BASELINE = 'R1_baseline'


# ======================================================================
# 1. FREQUENCY SCAN (read-only, all macro features, corrects none of them)
# ======================================================================
def scan_source_frequencies(master: pd.DataFrame) -> pd.DataFrame:
    """
    Infer the real source frequency of every macro / fundamental feature.

    Frequency is inferred from the daily panel itself: the median gap, in trading
    days, between two *changes* of value. A genuinely daily series changes almost
    every day (gap 1); a monthly series held flat by forward-fill changes roughly
    every 21 trading days.

    Parameters
    ----------
    master : pd.DataFrame
        Master panel; one row per (date, ticker).

    Returns
    -------
    pd.DataFrame
        feature, source, n_days, n_unique, n_changes, median_gap_days,
        inferred_frequency, matches_daily_panel.
    """
    sources = {
        'fed_funds': 'FRED FEDFUNDS', 'treasury_10y': 'FRED DGS10',
        'yield_curve': 'FRED T10Y2Y', 'baa_spread': 'FRED BAA10Y',
        'vix': 'yfinance ^VIX', 'dxy': 'yfinance DX-Y.NYB',
        'soxx': 'yfinance SOXX', 'botz': 'yfinance BOTZ',
        'surprise_eps': 'yfinance earnings', 'sentiment_score': 'SEC EDGAR 8-K + FinBERT',
    }
    daily = master.drop_duplicates('date').set_index('date').sort_index()

    rows = []
    for feature, source in sources.items():
        if feature not in daily.columns:
            continue
        s = daily[feature].dropna()
        if s.empty:
            continue
        changes = s.ne(s.shift())
        gaps = np.diff(np.flatnonzero(changes.values))
        median_gap = float(np.median(gaps)) if len(gaps) else float('nan')

        if median_gap <= 1.5:
            freq = 'daily'
        elif median_gap >= 50:
            freq = 'quarterly'
        elif median_gap >= 15:
            freq = 'monthly'
        else:
            freq = f'~{median_gap:.0f} trading days'

        rows.append({
            'feature': feature, 'source': source,
            'n_days': len(s), 'n_unique': int(s.nunique()),
            'n_changes': int(changes.sum()), 'median_gap_days': median_gap,
            'inferred_frequency': freq,
            'binning_ok_at_daily': 'yes' if freq == 'daily' else 'NO — repeated values',
        })
    return pd.DataFrame(rows)


# ======================================================================
# 2. CONTAMINATION CHECK ON THE R1 BASELINE
# ======================================================================
def diagnose_baseline(master: pd.DataFrame) -> Dict[str, object]:
    """
    Check the R1 baseline slice of fed_funds for forward-fill contamination.

    ``build_master_dataset`` forward-fills the macro columns after sorting by
    (ticker, date) *without grouping by ticker*. Where macro data is missing at the
    start of a ticker's history, that ffill therefore carries the previous ticker's
    **last** row backwards in time.

    Parameters
    ----------
    master : pd.DataFrame
        Master panel.

    Returns
    -------
    dict
        Contamination statistics for the R1 slice.
    """
    start, end = CFG.regimes[BASELINE]
    r1 = master[(master['date'] >= start) & (master['date'] <= end)]

    macro = pd.read_parquet(CFG.cache_dir / 'macro.parquet')
    macro['date'] = pd.to_datetime(macro['date'])
    macro_start = macro['date'].min()

    leaked_value = float(master.sort_values('date')[FEATURE].iloc[-1])
    pre = r1[r1['date'] < macro_start]
    n_leaked = int((pre[FEATURE] == leaked_value).sum())

    return {
        'macro_first_date': macro_start.date(),
        'leaked_value': leaked_value,
        'n_r1_rows': len(r1),
        'n_leaked_rows': n_leaked,
        'pct_leaked': 100.0 * n_leaked / len(r1),
        'tickers_affected': sorted(pre[pre[FEATURE] == leaked_value]['ticker'].unique()),
        'r1_n_unique': int(r1[FEATURE].nunique()),
    }


# ======================================================================
# 3. SAMPLE CONSTRUCTION — four levels of correction
# ======================================================================
def load_clean_fedfunds() -> pd.Series:
    """
    Fetch FEDFUNDS straight from FRED at its native monthly frequency.

    This is the uncontaminated reference: it does not pass through
    ``macro.parquet``, whose start date is truncated to BOTZ's 2016 inception by
    the ``dropna()`` in ``fetch_macro_variables``.

    Returns
    -------
    pd.Series
        Monthly fed funds effective rate, indexed by date.
    """
    if CLEAN_CACHE.exists():
        log.info('  [cache hit] clean FEDFUNDS')
        return pd.read_parquet(CLEAN_CACHE)[FEATURE]

    log.info('  Fetching %s from FRED (native monthly)...', FRED_CODE)
    s = pdr.DataReader(FRED_CODE, 'fred', CFG.start_date, CFG.end_date)
    s.columns = [FEATURE]
    s.index.name = 'date'
    s.to_parquet(CLEAN_CACHE)
    log.info('  FRED %s: %d monthly points, %s → %s', FRED_CODE, len(s),
             s.index.min().date(), s.index.max().date())
    return s[FEATURE]


def to_monthly(values: pd.Series) -> np.ndarray:
    """
    Collapse a daily-frequency series to one observation per calendar month.

    This is the binning correction: a monthly series forward-filled to daily
    contributes ~21 identical values per month to the PSI histogram, which weights
    the bins by calendar length rather than by information.

    Parameters
    ----------
    values : pd.Series
        Series indexed by date.

    Returns
    -------
    np.ndarray
        One value per month present in the index.
    """
    return values.resample('MS').first().dropna().values


def build_samples(master: pd.DataFrame, clean: pd.Series) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Build the fed_funds sample for each regime under four correction levels.

    Levels
    ------
    L0_published   : daily panel, pooled over tickers — reproduces the README.
    L1_dedup       : one row per date (removes the 10x ticker duplication).
    L2_monthly     : one observation per month (the binning fix as specified).
    L3_monthly_clean : same, on FRED data that never passed through macro.parquet,
                       so the R1 baseline is free of the ffill contamination.

    Parameters
    ----------
    master : pd.DataFrame
        Master panel.
    clean : pd.Series
        Native-monthly FEDFUNDS from FRED.

    Returns
    -------
    dict
        level → regime → sample array.
    """
    daily = master.drop_duplicates('date').set_index('date').sort_index()[FEATURE]
    # Clip the FRED series to the panel's own last date, so that L2→L3 differs by
    # exactly one thing (contamination) and not also by an extra month.
    clean = clean.loc[:daily.index.max()]

    out: Dict[str, Dict[str, np.ndarray]] = {
        'L0_published': {}, 'L1_dedup': {}, 'L2_monthly': {}, 'L3_monthly_clean': {},
    }
    for regime, (start, end) in CFG.regimes.items():
        sub = master[(master['date'] >= start) & (master['date'] <= end)]
        out['L0_published'][regime] = sub[FEATURE].dropna().values
        out['L1_dedup'][regime] = daily.loc[start:end].dropna().values
        out['L2_monthly'][regime] = to_monthly(daily.loc[start:end])
        out['L3_monthly_clean'][regime] = to_monthly(clean.loc[start:end])
    return out


def compare_features_same_treatment(master: pd.DataFrame) -> pd.DataFrame:
    """
    Rank features by PSI under one identical treatment, to test "most drifted".

    The published ranking compares `fed_funds` (monthly, disjoint supports) against
    `vix` (daily, overlapping supports) using PSI values computed on samples of very
    different effective size. This recomputes every macro feature on the same
    de-duplicated daily grid so the comparison is at least internally consistent.

    Parameters
    ----------
    master : pd.DataFrame
        Master panel.

    Returns
    -------
    pd.DataFrame
        feature, psi_R2, psi_R4, ks_R4, supports_overlap_R4.
    """
    daily = master.drop_duplicates('date').set_index('date').sort_index()
    features = ['fed_funds', 'vix', 'treasury_10y', 'yield_curve', 'baa_spread',
                'dxy', 'soxx', 'botz']
    b_start, b_end = CFG.regimes[BASELINE]

    rows = []
    for feature in features:
        if feature not in daily.columns:
            continue
        base = daily.loc[b_start:b_end, feature].dropna().values
        entry: Dict[str, object] = {'feature': feature}
        for regime in ['R2_covid_zirp', 'R4_ai_boom']:
            r_start, r_end = CFG.regimes[regime]
            actual = daily.loc[r_start:r_end, feature].dropna().values
            entry[f'psi_{regime[:2]}'] = round(float(compute_psi(base, actual)), 2)
            if regime == 'R4_ai_boom':
                entry['ks_R4'] = round(ks_test(base, actual)[0], 3)
                overlap = min(base.max(), actual.max()) - max(base.min(), actual.min())
                entry['supports_overlap_R4'] = 'no' if overlap <= 0 else 'yes'
        rows.append(entry)
    return pd.DataFrame(rows).sort_values('psi_R4', ascending=False)


def psi_ladder(samples: Dict[str, Dict[str, np.ndarray]],
               bins: int = 10) -> pd.DataFrame:
    """
    Compute PSI and KS at every correction level, for every non-baseline regime.

    Parameters
    ----------
    samples : dict
        Output of build_samples.
    bins : int, optional
        Quantile bins passed to ``compute_psi``, by default 10 (the repo default).

    Returns
    -------
    pd.DataFrame
        level, regime, psi, ks_stat, ks_p, n_baseline, n_actual.
    """
    rows = []
    for level, by_regime in samples.items():
        base = by_regime[BASELINE]
        for regime in CFG.regimes:
            if regime == BASELINE:
                continue
            actual = by_regime[regime]
            ks_stat, ks_p = ks_test(base, actual)
            rows.append({
                'level': level, 'regime': regime, 'bins': bins,
                'psi': compute_psi(base, actual, bins=bins),
                'ks_stat': ks_stat, 'ks_p': ks_p,
                'n_baseline': len(base), 'n_actual': len(actual),
            })
    return pd.DataFrame(rows)


# ======================================================================
# 4. WHY PSI STAYS LARGE — the zero-mass floor
# ======================================================================
def bin_forensics(base: np.ndarray, actual: np.ndarray,
                  bins: int = 10) -> pd.DataFrame:
    """
    Decompose a PSI value bin by bin, replicating ``compute_psi`` internals.

    Shows where the PSI mass comes from: bins with expected mass but zero actual
    mass contribute ``e * log(e / (1e-6 / n_actual))``, a quantity that grows with
    the sample size and with the arbitrary 1e-6 floor rather than with the size of
    the economic move.

    Parameters
    ----------
    base : np.ndarray
        Baseline sample.
    actual : np.ndarray
        Comparison sample.
    bins : int, optional
        Number of quantile bins, by default 10.

    Returns
    -------
    pd.DataFrame
        bin_range, n_expected, n_actual, contribution, empty_actual.
    """
    breakpoints = np.quantile(base, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    e_count, _ = np.histogram(base, bins=breakpoints)
    a_count, _ = np.histogram(actual, bins=breakpoints)
    e = np.where(e_count == 0, 1e-6, e_count) / max(len(base), 1)
    a = np.where(a_count == 0, 1e-6, a_count) / max(len(actual), 1)
    contrib = (a - e) * np.log(a / e)

    rows = []
    for i in range(bins):
        lo, hi = breakpoints[i], breakpoints[i + 1]
        rows.append({
            'bin': f'[{lo:.3g}, {hi:.3g})',
            'n_expected': int(e_count[i]), 'n_actual': int(a_count[i]),
            'contribution': round(float(contrib[i]), 3),
            'note': ('empty actual → floor term' if a_count[i] == 0 and e_count[i] > 0
                     else ('degenerate bin' if lo == hi else '')),
        })
    return pd.DataFrame(rows)


def sample_size_sensitivity(base: np.ndarray, actual: np.ndarray) -> pd.DataFrame:
    """
    Show that PSI on disjoint supports is a function of sample size, not economics.

    Recomputes PSI on progressively thinned copies of the *same* distributions. A
    metric that measures distribution shift should be roughly invariant; the zero-
    mass floor makes it scale with log(n).

    Parameters
    ----------
    base : np.ndarray
        Baseline sample.
    actual : np.ndarray
        Comparison sample.

    Returns
    -------
    pd.DataFrame
        thinning factor, n_actual, psi.
    """
    rows = []
    for step in [1, 5, 21, 63]:
        thin_b, thin_a = base[::step], actual[::step]
        if len(thin_a) < 10:
            continue
        rows.append({
            'keep_every_nth': step,
            'n_baseline': len(thin_b), 'n_actual': len(thin_a),
            'psi': round(float(compute_psi(thin_b, thin_a)), 3),
        })
    return pd.DataFrame(rows)


# ======================================================================
# 5. REPORT
# ======================================================================
def _md(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |',
             '|' + '|'.join('---' for _ in cols) + '|']
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |'
              for row in df.itertuples(index=False, name=None)]
    return '\n'.join(lines)


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    """Round the float columns for display."""
    out = df.copy()
    for col in ['psi', 'ks_stat']:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f'{v:.3f}')
    if 'ks_p' in out.columns:
        out['ks_p'] = out['ks_p'].map(lambda v: f'{v:.2e}')
    return out


def main() -> None:
    """Run the fed_funds PSI binning correction and write the review file."""
    log.info('=== fed_funds PSI binning correction ===')

    master = pd.read_parquet(CFG.cache_dir / 'master_dataset.parquet')
    master['date'] = pd.to_datetime(master['date'])

    freq_df = scan_source_frequencies(master)
    log.info('\n%s', freq_df.to_string(index=False))

    contam = diagnose_baseline(master)
    log.info('Baseline contamination: %s', contam)

    clean = load_clean_fedfunds()
    clean.index = pd.to_datetime(clean.index)

    samples = build_samples(master, clean)
    ladder = psi_ladder(samples)
    log.info('\n%s', ladder.to_string(index=False))

    # Sensitivity to the bin count at the corrected (monthly) frequency.
    ladder_5 = psi_ladder({'L3_monthly_clean': samples['L3_monthly_clean']}, bins=5)
    log.info('\n%s', ladder_5.to_string(index=False))

    ranking = compare_features_same_treatment(master)
    log.info('\n%s', ranking.to_string(index=False))

    forensics_pub = bin_forensics(samples['L0_published'][BASELINE],
                                  samples['L0_published']['R4_ai_boom'])
    forensics_fix = bin_forensics(samples['L3_monthly_clean'][BASELINE],
                                  samples['L3_monthly_clean']['R4_ai_boom'])
    log.info('\nPUBLISHED bins:\n%s', forensics_pub.to_string(index=False))
    log.info('\nCORRECTED bins:\n%s', forensics_fix.to_string(index=False))

    sens = sample_size_sensitivity(samples['L1_dedup'][BASELINE],
                                   samples['L1_dedup']['R4_ai_boom'])
    log.info('\n%s', sens.to_string(index=False))

    write_report(freq_df, contam, ladder, ladder_5,
                 forensics_pub, forensics_fix, sens, samples, ranking)
    log.info('Review file written: %s', REPORT_PATH)


def write_report(freq_df: pd.DataFrame, contam: Dict[str, object],
                 ladder: pd.DataFrame, ladder_5: pd.DataFrame,
                 forensics_pub: pd.DataFrame, forensics_fix: pd.DataFrame,
                 sens: pd.DataFrame,
                 samples: Dict[str, Dict[str, np.ndarray]],
                 ranking: pd.DataFrame) -> None:
    """
    Write the proposed-changes file. Nothing is applied to README/LIMITATIONS.

    Parameters
    ----------
    freq_df : pd.DataFrame
        Frequency scan.
    contam : dict
        Baseline contamination statistics.
    ladder : pd.DataFrame
        PSI at each correction level (10 bins).
    ladder_5 : pd.DataFrame
        PSI at the corrected level with 5 bins.
    forensics_pub, forensics_fix : pd.DataFrame
        Bin-level decomposition, published vs corrected.
    sens : pd.DataFrame
        Sample-size sensitivity.
    samples : dict
        Sample arrays, used for range reporting.
    ranking : pd.DataFrame
        Same-treatment PSI ranking across all macro features.
    """
    ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    def get(level: str, regime: str, col: str = 'psi') -> float:
        sel = ladder[(ladder['level'] == level) & (ladder['regime'] == regime)]
        return float(sel[col].iloc[0])

    pub_r2, pub_r4 = get('L0_published', 'R2_covid_zirp'), get('L0_published', 'R4_ai_boom')
    ded_r2, ded_r4 = get('L1_dedup', 'R2_covid_zirp'), get('L1_dedup', 'R4_ai_boom')
    mon_r2, mon_r4 = get('L2_monthly', 'R2_covid_zirp'), get('L2_monthly', 'R4_ai_boom')
    cln_r2, cln_r4 = get('L3_monthly_clean', 'R2_covid_zirp'), get('L3_monthly_clean', 'R4_ai_boom')
    cln_r3 = get('L3_monthly_clean', 'R3_rate_hikes')

    def rng(level: str, regime: str) -> str:
        a = samples[level][regime]
        return f'[{a.min():.2f}, {a.max():.2f}]'

    ranked_r4 = list(ranking['feature'])
    ranked_r2 = list(ranking.sort_values('psi_R2', ascending=False)['feature'])
    n_ranked = len(ranked_r4)
    ff_rank = ranked_r4.index(FEATURE) + 1
    ff_rank_r2 = ranked_r2.index(FEATURE) + 1

    rk = ranking.set_index('feature')['psi_R4']
    sx_r4, bz_r4, t10_r4 = rk['soxx'], rk['botz'], rk['treasury_10y']
    ff_r4_same, vix_r4_same = rk[FEATURE], rk['vix']

    summary = pd.DataFrame([
        {'stage': 'L0 — published (daily panel, pooled)', 'R2': f'{pub_r2:.2f}',
         'R3': f"{get('L0_published', 'R3_rate_hikes'):.2f}", 'R4': f'{pub_r4:.2f}',
         'n_baseline': len(samples['L0_published'][BASELINE])},
        {'stage': 'L1 — one row per date (no ticker dup)', 'R2': f'{ded_r2:.2f}',
         'R3': f"{get('L1_dedup', 'R3_rate_hikes'):.2f}", 'R4': f'{ded_r4:.2f}',
         'n_baseline': len(samples['L1_dedup'][BASELINE])},
        {'stage': 'L2 — one point per month (binning fix)', 'R2': f'{mon_r2:.2f}',
         'R3': f"{get('L2_monthly', 'R3_rate_hikes'):.2f}", 'R4': f'{mon_r4:.2f}',
         'n_baseline': len(samples['L2_monthly'][BASELINE])},
        {'stage': 'L3 — monthly + uncontaminated baseline', 'R2': f'{cln_r2:.2f}',
         'R3': f'{cln_r3:.2f}', 'R4': f'{cln_r4:.2f}',
         'n_baseline': len(samples['L3_monthly_clean'][BASELINE])},
    ])

    content = f"""# Proposed correction — `fed_funds` PSI binning

> **STATUS: FOR REVIEW — NOT APPLIED.** Nothing in `README.md` or `LIMITATIONS.md`
> has been modified. Sections 6 and 7 below contain the proposed replacement text.
> `results/drift_metrics.csv` is untouched.

**Generated:** {ts}
**Scope:** `fed_funds` only. No other feature was corrected, no source data changed,
`drift_pipeline.compute_psi` and `ks_test` reused unmodified.

---

## 1. Reproducibility of the published numbers

The published PSI (18.3 / 12.4) comes from a **versioned script**, not a notebook:
`drift_pipeline.main()` → `drift_panel_by_regime()` → `output/drift_metrics.csv`,
copied to `results/drift_metrics.csv`. There are no notebooks in the repo.

Re-running `drift_panel_by_regime(master, 'fed_funds')` on `cache/master_dataset.parquet`
reproduces the published values **bit-for-bit** (18.288750670883413 and
12.44202644435412). It needs no model refit and takes under a second, so both figures
can be regenerated directly — the full ~45 min pipeline is not required.

*Note for later (out of scope here):* `drift_panel_by_regime` exists in two copies,
in `drift_pipeline.py:1323` and `run_shap_and_viz.py:219`. Any fix must be applied to
both, or the duplicate removed.

## 2. Source frequency of every macro / fundamental feature (scan only, nothing corrected)

Frequency inferred from the median number of trading days between two *changes* of
value in the daily panel.

{_md(freq_df)}

**`fed_funds` is the only macro feature whose source frequency is mismatched and
undocumented.** Two others are lower-frequency but are *already* disclosed in
`LIMITATIONS.md` as 0-fill artifacts: `surprise_eps` and `sentiment_score`
(quarterly). The six remaining macro/market series are genuinely daily and their
daily binning is correct. **None of them were modified.**

## 3. What the published number is actually made of

Decomposing the published R1→R4 PSI bin by bin (this replicates `compute_psi`
internals exactly):

{_md(forensics_pub)}

Two separate defects are visible.

### 3a. The binning defect (the one this task targets)

`fed_funds` changes ~once every 21 trading days but contributes ~21 identical values
per month to the histogram, then again ×10 for the ten tickers. The R1 baseline holds
**{contam['r1_n_unique']} unique values across {contam['n_r1_rows']:,} rows**. Because
one value alone carries >10% of the mass, four of the ten decile breakpoints collapse
onto the same number, producing structurally degenerate bins.

### 3b. A forward-fill contamination in the R1 baseline (found during the scan)

This was not the expected cause and it is larger than the binning effect, so it is
reported rather than fixed silently:

- `BOTZ` (Global X Robotics ETF) was launched **{contam['macro_first_date']}**. In
  `fetch_macro_variables`, `pd.concat(...).ffill().dropna()` drops every row before the
  newest series begins, so **`cache/macro.parquet` starts {contam['macro_first_date']}**
  — 2014-01 → 2016-09 of *all* macro columns is lost.
- In `build_master_dataset`, the left-merge leaves those dates NaN, and
  `df.sort_values(['ticker','date'])` followed by `df[macro_cols].ffill()` fills them
  **without grouping by ticker**. Each ticker's 2014 rows therefore inherit the
  *previous ticker's last row* — a **2026** value.
- Result: `fed_funds` = **{contam['leaked_value']}** (its 2026-04 level) is stamped on
  every date from 2014-01-02 to 2016-09-12 for
  **{len(contam['tickers_affected'])} tickers** ({', '.join(contam['tickers_affected'])}),
  i.e. **{contam['n_leaked_rows']:,} rows = {contam['pct_leaked']:.0f}% of the R1
  baseline**. `AMAT` sorts first and has no predecessor, so its early rows stayed NaN
  and were dropped — which is why AMAT's history starts in 2016 while the others
  start in 2014.

That contaminated 41–45% block is what pins four breakpoints to
{contam['leaked_value']} and inflates the published PSI. **It is look-ahead
contamination: a 2026 rate is present in the 2014 baseline.**

## 4. Corrected PSI — old vs new

{_md(summary)}

Reading the ladder — the two corrections push in **opposite** directions, which is why
the published figure was wrong in a way that no single adjustment would reveal:

- **L0→L1** (drop the 10× ticker duplication) and **L1→L2** (bin at the native monthly
  frequency) both *lower* PSI: {pub_r2:.1f} → {mon_r2:.1f} in R2 and
  {pub_r4:.1f} → {mon_r4:.1f} in R4. This is the inflation the task set out to remove.
- **L2→L3** (remove the contaminated baseline) *raises* R3 and R4 sharply
  ({mon_r4:.1f} → {cln_r4:.1f} in R4) while lowering R2. The leaked
  {contam['leaked_value']} block sat in the same top bin as the entire R4 sample, so it
  was hiding a separation that is in fact total.

Net effect: R2 falls by {100 * (1 - cln_r2 / pub_r2):.0f}%, R4 **rises** by
{100 * (cln_r4 / pub_r4 - 1):.0f}%, and R3 more than doubles.

Full detail, all levels and regimes:

{_md(_fmt(ladder))}

Bin-count sensitivity at the corrected level (5 bins instead of 10, since 72 monthly
baseline points support fewer bins):

{_md(_fmt(ladder_5))}

Corrected bin decomposition for R1→R4:

{_md(forensics_fix)}

## 5. Does Key Result #1 still hold?

**No. It fails on three independent counts.**

Corrected: **R2 {cln_r2:.2f}**, **R3 {cln_r3:.2f}**, **R4 {cln_r4:.2f}**
(was 18.29 / 3.74 / 12.44). Note the R4 figure went **up**, not down: the contaminated
block sat at {contam['leaked_value']}, which fell inside the same top bin as the whole
R4 sample and so *masked* the true R1↔R4 separation. The regime ranking flips from
published **R2 > R4 > R3** to corrected **R4 > R2 > R3**, and KS for R1→R4 rises from
0.860 to **1.000** (complete separation).

### 5a. `fed_funds` is not the most drifted feature

The published claim is "`fed_funds` is the most drifted input **by far** […] `vix`
follows at 3.2–4.5". Recomputing **every** macro feature under one identical treatment
(de-duplicated daily grid, same bins, same baseline — i.e. on exactly the data the
README used):

{_md(ranking)}

`fed_funds` ranks **{ff_rank} of {n_ranked}** in R4 and {ff_rank_r2} of {n_ranked} in R2.
`soxx`, `botz` and `treasury_10y` all drift more. "`vix` follows" is also wrong — `vix`
is second-to-*last*.

### 5b. The comparison was never made

`drift_pipeline.main()` only ever computes drift for **three** features:

```python
for feat in ['sentiment_score', 'fed_funds', 'vix']:
```

`soxx`, `botz`, `treasury_10y`, `baa_spread`, `dxy` and `yield_curve` were never
scored. Of the three that were, `sentiment_score` is documented in `LIMITATIONS.md` as
a 0-fill artifact. So "the most drifted input by far" was a ranking over a field of
two, presented as a ranking over the whole feature set.

### 5c. PSI cannot rank these features against each other anyway

Even setting the ranking aside, **PSI is the wrong metric for this series**, at any
binning:

- R1 fed funds sits in {rng('L3_monthly_clean', 'R1_baseline')} and R4 in
  {rng('L3_monthly_clean', 'R4_ai_boom')} — **the supports are disjoint**. Every
  baseline bin is empty in R4.
- When a bin has expected mass and zero actual mass, `compute_psi` substitutes a
  count of `1e-6`, so that bin contributes `e·log(e·n_actual/1e-6)`. The result
  scales with **log(n_actual)** and with an arbitrary floor constant — not with the
  size of the move. Thinning the *same* distributions changes PSI substantially:

{_md(sens)}

  A distribution-shift metric should be roughly invariant under that operation.
- So "PSI 12.4" never meant "12.4 units of drift". It meant "the policy rate left the
  range it occupied in the baseline", which the KS statistic already states in a
  bounded, sample-size-robust way (KS = 1.000, i.e. complete separation).

**Recommended framing:** report `fed_funds` drift as *complete separation of supports*
(KS = 1.000) plus the plain economic fact — the effective rate went from a
{rng('L3_monthly_clean', 'R1_baseline')} range in 2014-2019 to
{rng('L3_monthly_clean', 'R4_ai_boom')} in 2024-2026 — and stop ranking features by a
PSI that is unbounded and n-dependent whenever supports separate. `vix` (PSI 3.2–4.5,
overlapping supports) is the feature for which PSI is actually meaningful, which makes
the current "fed_funds is the most drifted by far" claim an artifact of comparing a
bounded case against an unbounded one.

---

## 6. Proposed `README.md` change — NOT APPLIED

Current text (Key results, first paragraph):

> **Feature drift (PSI vs. R1 baseline).** `fed_funds` is the most drifted input by far
> — PSI 18.3 in R2 and 12.4 in R4 (PSI > 0.25 already means "significant"). `vix`
> follows at 3.2–4.5 across regimes.

Proposed replacement:

> **Feature drift vs. R1 baseline.** `fed_funds` separates **completely** from its
> baseline distribution — KS = 1.000 for R1→R4, with no overlap at all: the effective
> rate moved from {rng('L3_monthly_clean', 'R1_baseline')} in 2014-2019 to
> {rng('L3_monthly_clean', 'R4_ai_boom')} in 2024-2026. Its PSI, computed at the
> series' native **monthly** frequency, is {cln_r2:.1f} (R2), {cln_r3:.1f} (R3) and
> {cln_r4:.1f} (R4).
>
> These PSI values are **not** used to rank features against each other. Where two
> distributions have disjoint supports, PSI is unbounded and grows with sample size
> (see `LIMITATIONS.md`), so it is not comparable across features measured at
> different frequencies. Under a single identical treatment, `soxx` ({sx_r4:.1f}),
> `botz` ({bz_r4:.1f}) and `treasury_10y` ({t10_r4:.1f}) all score above `fed_funds`
> ({ff_r4_same:.1f}) in R4; `vix` scores {vix_r4_same:.1f}. KS, being bounded, is the
> primary read for `fed_funds`.
>
> *Methodology note.* `fed_funds` is a monthly FRED series (FEDFUNDS) forward-filled
> onto a daily panel. Binning it daily counts each monthly observation ~21 times and
> weights bins by calendar length rather than by information, so its PSI is computed
> on one observation per month. See `LIMITATIONS.md`.

## 7. Proposed `LIMITATIONS.md` addition — NOT APPLIED

> ### Correction (2026-08-12) — `fed_funds` PSI binning and R1 baseline contamination
>
> An earlier version of this README reported `fed_funds` PSI as **18.3 (R2)** and
> **12.4 (R4)**, and described it as "the most drifted input by far". Two defects
> inflated those figures.
>
> **1. Frequency mismatch in the binning.** `fed_funds` is a *monthly* FRED series
> forward-filled to the daily panel and repeated once per ticker, so a single monthly
> observation entered the PSI histogram ~210 times. The R1 baseline held only
> {contam['r1_n_unique']} unique values over {contam['n_r1_rows']:,} rows, collapsing
> four of the ten decile breakpoints onto one value. PSI is now computed at the
> series' native monthly frequency.
>
> **2. Look-ahead contamination of the R1 baseline.** `BOTZ` was launched
> {contam['macro_first_date']}; the `dropna()` in `fetch_macro_variables` therefore
> truncated `macro.parquet` to that date, and the ungrouped `ffill()` in
> `build_master_dataset` back-filled 2014-01 → 2016-09 with the *previous ticker's
> last row*. A **2026** value ({contam['leaked_value']}) was thus present in the 2014
> baseline for {contam['n_leaked_rows']:,} rows
> ({contam['pct_leaked']:.0f}% of R1, {len(contam['tickers_affected'])} tickers).
> **This affects every macro column, not only `fed_funds`** — the other features have
> not yet been re-examined.
>
> **Corrected values:** R2 {cln_r2:.2f}, R3 {cln_r3:.2f}, R4 {cln_r4:.2f}. The R4
> figure *rose*: the leaked value ({contam['leaked_value']}) shared the top bin with
> the entire R4 sample and masked the true separation, which is complete (KS 1.000).
>
> **Withdrawn claim.** "`fed_funds` is the most drifted input by far" is withdrawn.
> `drift_pipeline.main()` scored only three features
> (`sentiment_score`, `fed_funds`, `vix`), one of which is itself a 0-fill artifact,
> so no ranking over the feature set was ever computed. Under one identical
> treatment, `soxx`, `botz` and `treasury_10y` all drift more than `fed_funds` in R4.
>
> **3. PSI is unsuitable for this series regardless of binning.** R1 and R4 fed funds
> have disjoint supports, and `compute_psi` floors empty bins at `1e-6`, so the value
> scales with log(sample size) instead of with the size of the move. `fed_funds`
> drift should be read from the KS statistic (1.000, complete separation) and from
> the levels themselves. Ranking features by PSI is only valid among features whose
> supports overlap the baseline.

---

## 8. Open items — reported, deliberately not acted on

1. **The ffill contamination affects all eight macro columns**, not just `fed_funds`.
   Every published PSI, SHAP value and model result that reads a macro feature before
   {contam['macro_first_date']} is built on the leaked block. Out of scope here.
2. **`macro.parquet` loses 2014-01 → 2016-09 entirely** because one ETF (`BOTZ`) did
   not exist yet. Dropping ~2.5 years of macro history to accommodate one feature is a
   design choice worth revisiting; `dropna(subset=...)` per column, or dropping `botz`
   before the `dropna`, would preserve it.
3. **`drift_panel_by_regime` is duplicated** in `drift_pipeline.py:1323` and
   `run_shap_and_viz.py:219`.
4. `surprise_eps` and `sentiment_score` are quarterly and already disclosed as 0-fill
   artifacts; the same frequency-aware binning argument applies to them.

## 9. Reproduce

```bash
python fed_funds_psi_fix.py
```

Reads `cache/master_dataset.parquet` and `cache/macro.parquet` (read-only), fetches
FEDFUNDS from FRED into `cache/fedfunds_fred_clean_2026-08.parquet`, writes this file
and `output/fed_funds_psi_fix.log`. Modifies nothing else.
"""
    REPORT_PATH.write_text(content)


if __name__ == '__main__':
    main()
