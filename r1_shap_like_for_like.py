"""
Like-for-like SHAP comparison — old panel vs fixed panel, identical code path.

The published SHAP trajectory (0.07 → 3.30 → 5.90 → 10.12) was produced by
``run_shap_and_viz.py``, which differs from ``drift_pipeline.py``: it explains a
200-row sample instead of 500, and 80 of its 400 rows fall back to permutation
importance (a different metric in different units). Comparing the published numbers
against a fresh ``drift_pipeline`` run would therefore measure the implementation
change, not the contamination fix.

This script runs **one** implementation — ``drift_pipeline.compute_shap_by_regime`` —
over both panels, so the only thing that varies is the data.

Usage
-----
    python r1_shap_like_for_like.py

Date: 2026-08-12
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

import pandas as pd  # noqa: E402

from drift_pipeline import (CFG, attach_sentiment_to_panel,  # noqa: E402
                            compute_shap_by_regime)

OUT = _HERE / 'output' / 'shap_like_for_like.csv'


def prepare(master: pd.DataFrame, sentiment: pd.DataFrame) -> tuple:
    """
    Apply the pipeline's own feature preparation to a panel.

    Parameters
    ----------
    master : pd.DataFrame
        Raw master panel.
    sentiment : pd.DataFrame
        Sentiment panel.

    Returns
    -------
    tuple of (pd.DataFrame, list of str)
        Prepared panel and the feature column list.
    """
    df = master.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = attach_sentiment_to_panel(df, sentiment)
    feature_cols = (list(CFG.fred_series.keys()) + list(CFG.market_series.keys())
                    + ['surprise_eps', 'sentiment_score'])
    feature_cols = [c for c in feature_cols if c in df.columns]
    fill_zero = [c for c in feature_cols if c not in CFG.late_inception_series]
    df[fill_zero] = df[fill_zero].fillna(0)
    return df, feature_cols


def run(panel: pd.DataFrame, features: List[str], label: str) -> pd.DataFrame:
    """Compute SHAP for every ticker on one panel."""
    frames = []
    for ticker in CFG.tickers:
        sd = compute_shap_by_regime(panel, ticker, features)
        if not sd.empty:
            frames.append(sd)
    out = pd.concat(frames, ignore_index=True)
    out['panel'] = label
    return out


def main() -> None:
    """Run both panels through the same SHAP code and report the delta."""
    sentiment = pd.read_parquet(CFG.cache_dir / 'sentiment_panel.parquet')
    old_master = pd.read_parquet(CFG.cache_dir / '_prefix_master_dataset.parquet.bak')
    new_master = pd.read_parquet(CFG.cache_dir / 'master_dataset.parquet')

    old_panel, feats = prepare(old_master, sentiment)
    new_panel, _ = prepare(new_master, sentiment)
    log.info('Features: %s', feats)

    log.info('--- SHAP on the CONTAMINATED panel ---')
    old = run(old_panel, feats, 'before_fix')
    log.info('--- SHAP on the FIXED panel ---')
    new = run(new_panel, feats, 'after_fix')

    both = pd.concat([old, new], ignore_index=True)
    both.to_csv(OUT, index=False)

    order = list(CFG.regimes.keys())
    soxx = (both[both.feature == 'soxx']
            .groupby(['panel', 'regime'])['shap_importance'].mean().unstack()
            .reindex(columns=order).round(3))
    log.info('\n=== mean |SHAP| soxx, same code, both panels ===\n%s', soxx.to_string())

    log.info('\n=== top-3 features per regime ===')
    for panel in ['before_fix', 'after_fix']:
        for regime in order:
            g = both[(both.panel == panel) & (both.regime == regime)]
            if g.empty:
                continue
            top = g.groupby('feature')['shap_importance'].mean().nlargest(3)
            log.info('  %-11s %-14s %s', panel, regime,
                     ', '.join(f'{k} {v:.2f}' for k, v in top.items()))
    log.info('Written: %s', OUT)


if __name__ == '__main__':
    main()
