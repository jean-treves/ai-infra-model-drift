"""
Generate the presentation figures for README.md and the written report.

Reads only committed / regenerable artifacts (``cache/master_dataset.parquet``,
``output/predictions.parquet``, ``output/shap_importance.csv``,
``output/drift_metrics.csv``, ``output/shap_like_for_like.csv``) and writes PNGs to
``figures/``. Adds nothing to the analysis — presentation only.

Usage
-----
    python make_figures.py

Date: 2026-08-30
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from drift_pipeline import CFG  # noqa: E402

FIG = _HERE / 'figures'
OUT = _HERE / 'output'

REGIMES: Dict[str, Tuple[str, str]] = CFG.regimes
LABEL = {'R1_baseline': 'R1 · baseline\n2014–2019',
         'R2_covid_zirp': 'R2 · COVID/ZIRP\n2020–2021',
         'R3_rate_hikes': 'R3 · rate hikes\n2022–2023',
         'R4_ai_boom': 'R4 · AI boom\n2024–2026'}
SHORT = {'R1_baseline': 'R1', 'R2_covid_zirp': 'R2',
         'R3_rate_hikes': 'R3', 'R4_ai_boom': 'R4'}
BAND = {'R1_baseline': '#E8EDF2', 'R2_covid_zirp': '#FDF0D5',
        'R3_rate_hikes': '#FBE3E0', 'R4_ai_boom': '#E3F2ED'}
MODEL_COLOR = {'SARIMAXModel': '#1B4965', 'XGBoostModel': '#F08A24',
               'LSTMModel': '#B0BEC5'}
MODEL_NAME = {'SARIMAXModel': 'SARIMAX', 'XGBoostModel': 'XGBoost', 'LSTMModel': 'LSTM'}
INK = '#1A1A1A'
MUTED = '#6B7280'


def _style() -> None:
    """Apply a clean, print-friendly matplotlib style."""
    mpl.rcParams.update({
        'figure.dpi': 130, 'savefig.dpi': 160,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'axes.edgecolor': '#D1D5DB', 'axes.linewidth': 0.9,
        'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.spines.top': False, 'axes.spines.right': False,
        'grid.color': '#E5E7EB', 'grid.linewidth': 0.7,
        'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })


def _bands(ax: plt.Axes, labels: bool = True, y: float = 0.94) -> None:
    """Shade the four macro regimes on a date axis."""
    for name, (start, end) in REGIMES.items():
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        ax.axvspan(s, e, color=BAND[name], zorder=0)
        if labels:
            ax.text(s + (e - s) / 2, y, LABEL[name], transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8.5, color=MUTED, linespacing=1.4)


def regime_of(dates: pd.Series) -> pd.Series:
    """Map dates to regime keys."""
    out = pd.Series('unknown', index=dates.index, dtype=object)
    for name, (start, end) in REGIMES.items():
        out[(dates >= start) & (dates <= end)] = name
    return out


# ======================================================================
# Figure 0 — hero
# ======================================================================
def fig_hero(master: pd.DataFrame, preds: pd.DataFrame, drift: pd.DataFrame) -> None:
    """
    Three stacked panels telling the whole story on one canvas.

    Top: the universe, rebased, over the four regimes. Middle: forecast error per
    regime and model. Bottom: independent drift alarms per regime.

    Parameters
    ----------
    master : pd.DataFrame
        Corrected daily panel.
    preds : pd.DataFrame
        Walk-forward predictions of the final run.
    drift : pd.DataFrame
        drift_metrics.csv of the final run.
    """
    fig = plt.figure(figsize=(11.5, 10.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.0, 0.85], hspace=0.42)

    # --- panel 1: rebased universe -----------------------------------
    ax = fig.add_subplot(gs[0])
    _bands(ax)
    for ticker, g in master.groupby('ticker'):
        g = g.sort_values('date')
        ax.plot(g['date'], 100 * g['Close'] / g['Close'].iloc[0],
                color='#9AA5B1', lw=0.8, alpha=0.55, zorder=2)
    soxx = master.drop_duplicates('date').sort_values('date')
    ax.plot(soxx['date'], 100 * soxx['soxx'] / soxx['soxx'].iloc[0],
            color='#1B4965', lw=2.4, zorder=3, label='SOXX (sector index)')
    ax.set_yscale('log')
    ax.set_yticks([100, 300, 1000, 3000])
    ax.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_ylabel('rebased to 100 (log)', fontsize=9.5)
    ax.set_title('10 AI-infrastructure & semiconductor equities across four macro regimes',
                 fontsize=13, weight='bold', loc='left', pad=26)
    ax.legend(handles=[Line2D([], [], color='#1B4965', lw=2.4, label='SOXX (sector index)'),
                       Line2D([], [], color='#9AA5B1', lw=0.9, label='10 tickers')],
              loc='upper left', frameon=False, fontsize=9)
    ax.grid(axis='y', alpha=0.6)
    ax.margins(x=0.01)

    # --- panel 2: RMSE per model x regime ----------------------------
    ax2 = fig.add_subplot(gs[1])
    p = preds.copy()
    p['regime'] = regime_of(p['date'])
    p['e2'] = (p['actual'] - p['predicted']) ** 2
    tbl = p.groupby(['model', 'regime'])['e2'].mean().pow(0.5).unstack()
    order = list(REGIMES)
    x = np.arange(len(order))
    width = 0.26
    for i, model in enumerate(['SARIMAXModel', 'XGBoostModel', 'LSTMModel']):
        vals = [tbl.loc[model, r] for r in order]
        bars = ax2.bar(x + (i - 1) * width, vals, width, label=MODEL_NAME[model],
                       color=MODEL_COLOR[model], zorder=3)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v * 1.06, f'{v:.0f}',
                     ha='center', fontsize=8, color=MUTED)
    ax2.set_yscale('log')
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT[r] for r in order])
    ax2.set_ylabel('RMSE, price units (log)', fontsize=9.5)
    ax2.set_title('Forecast error grows ~4× from baseline to the AI boom — every model',
                  fontsize=11.5, weight='bold', loc='left')
    ax2.legend(frameon=False, fontsize=9, ncol=3, loc='upper left')
    ax2.grid(axis='y', alpha=0.6)
    ax2.set_ylim(top=tbl.values.max() * 3)

    # --- panel 3: Page-Hinkley alarms --------------------------------
    ax3 = fig.add_subplot(gs[2])
    ph = drift[drift['method'] == 'page_hinkley']
    pt = ph.pivot_table(index='model', columns='regime', values='ph_n_alarms')
    for i, model in enumerate(['SARIMAXModel', 'XGBoostModel', 'LSTMModel']):
        vals = [pt.loc[model, r] for r in order]
        ax3.plot(x, vals, marker='o', ms=6, lw=2.2, color=MODEL_COLOR[model],
                 label=MODEL_NAME[model], zorder=3)
    ax3.set_xticks(x)
    ax3.set_xticklabels([SHORT[r] for r in order])
    ax3.set_ylabel('Page-Hinkley alarms', fontsize=9.5)
    ax3.set_title('An independent sequential detector agrees: instability rises monotonically',
                  fontsize=11.5, weight='bold', loc='left')
    ax3.legend(frameon=False, fontsize=9, ncol=3, loc='upper left')
    ax3.grid(axis='y', alpha=0.6)
    ax3.margins(y=0.28)

    fig.savefig(FIG / 'fig0_hero.png')
    plt.close(fig)
    log.info('fig0_hero.png')


# ======================================================================
# Figure 6 — the self-correction
# ======================================================================
def fig_correction(lfl: pd.DataFrame) -> None:
    """
    Before/after the R1 contamination fix, same code over both panels.

    Parameters
    ----------
    lfl : pd.DataFrame
        output/shap_like_for_like.csv.
    """
    order = list(REGIMES)
    soxx = (lfl[lfl.feature == 'soxx']
            .groupby(['panel', 'regime'])['shap_importance'].mean().unstack()[order])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3),
                                  gridspec_kw={'width_ratios': [1.15, 1]})
    x = np.arange(len(order))
    width = 0.36
    ax.bar(x - width / 2, soxx.loc['before_fix'], width, label='contaminated panel',
           color='#D7DBE0', edgecolor='#B9C0C8', zorder=3)
    ax.bar(x + width / 2, soxx.loc['after_fix'], width, label='corrected panel',
           color='#1B4965', zorder=3)
    for i, r in enumerate(order):
        ax.text(i + width / 2, soxx.loc['after_fix', r] + 0.7,
                f"{soxx.loc['after_fix', r]:.1f}", ha='center', fontsize=8.5, color=INK)
    ax.annotate('R1 alone moves — ×19.5', xy=(width / 2, soxx.loc['after_fix', order[0]]),
                xytext=(0.55, 9.5), fontsize=9.5, color='#B23A48', va='center',
                arrowprops=dict(arrowstyle='->', color='#B23A48', lw=1.3,
                                connectionstyle='arc3,rad=-0.25'))
    ax.text(2.5, 12.8, 'R2–R4 bit-identical\nacross both panels',
            fontsize=9, color=MUTED, ha='center', style='italic', linespacing=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[r] for r in order])
    ax.set_ylabel('mean |SHAP| of SOXX', fontsize=9.5)
    ax.set_title('The leak suppressed the R1 baseline — and nothing else',
                 fontsize=11.5, weight='bold', loc='left')
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    ax.set_ylim(0, 26)
    ax.grid(axis='y', alpha=0.6)

    # right: published vs corrected trajectory
    published = [0.07, 3.30, 5.90, 10.12]
    corrected = soxx.loc['after_fix'].values
    ax2.plot(x, published, marker='s', ms=7, lw=2.2, color='#B9C0C8',
             label='as published (artifact)')
    ax2.plot(x, corrected, marker='o', ms=7, lw=2.6, color='#B23A48',
             label='corrected')
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT[r] for r in order])
    ax2.set_ylabel('mean |SHAP| of SOXX', fontsize=9.5)
    ax2.set_title('The headline "monotonic growth" does not survive',
                  fontsize=11.5, weight='bold', loc='left')
    ax2.legend(frameon=False, fontsize=9, loc='upper left')
    ax2.grid(axis='y', alpha=0.6)
    ax2.annotate('peak is R2,\nnot the AI boom', xy=(1.04, corrected[1] - 0.6),
                 xytext=(1.75, 17.5), fontsize=9.5, color='#B23A48',
                 arrowprops=dict(arrowstyle='->', color='#B23A48', lw=1.3))
    ax2.set_ylim(-1.5, 26)

    fig.savefig(FIG / 'fig6_correction.png')
    plt.close(fig)
    log.info('fig6_correction.png')


# ======================================================================
# Figure 7 — drift panel
# ======================================================================
def fig_drift(master: pd.DataFrame, drift: pd.DataFrame) -> None:
    """
    Feature drift: what actually separated, and what PSI cannot rank.

    Parameters
    ----------
    master : pd.DataFrame
        Corrected daily panel.
    drift : pd.DataFrame
        drift_metrics.csv of the final run.
    """
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # left: fed funds path with regimes — the textbook disjoint-support case
    d = master.drop_duplicates('date').sort_values('date')
    _bands(ax, labels=False)
    ax.plot(d['date'], d['fed_funds'], color='#1B4965', lw=2.0)
    for name, (start, end) in REGIMES.items():
        seg = d[(d.date >= start) & (d.date <= end)]['fed_funds']
        ax.text(pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2,
                0.94, SHORT[name], transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=9, color=MUTED)
        ax.hlines([seg.min(), seg.max()], pd.Timestamp(start), pd.Timestamp(end),
                  color='#B23A48', lw=1.0, ls=':', zorder=4)
    ax.set_ylabel('Fed funds effective rate (%)', fontsize=9.5)
    ax.set_title('R1 and R4 never overlap — KS = 1.000 by construction',
                 fontsize=11.5, weight='bold', loc='left')
    ax.grid(axis='y', alpha=0.6)
    ax.margins(x=0.01)

    # right: KS per feature, R1 -> R4, the bounded statistic
    # (feature, KS R1->R4, supports disjoint) — the flag is measured, not inferred
    # from KS: botz reaches 0.991 while still overlapping the baseline.
    ranking = [('soxx', 1.000, True), ('treasury_10y', 1.000, True),
               ('fed_funds', 1.000, True), ('botz', 0.991, False),
               ('baa_spread', 0.871, False), ('dxy', 0.710, False),
               ('yield_curve', 0.642, False), ('vix', 0.348, False)]
    names = [n for n, _, _ in ranking][::-1]
    vals = [v for _, v, _ in ranking][::-1]
    colors = ['#B23A48' if d else '#1B4965' for _, _, d in ranking][::-1]
    ax2.barh(names, vals, color=colors, zorder=3, height=0.62)
    for i, v in enumerate(vals):
        ax2.text(v + 0.015, i, f'{v:.3f}', va='center', fontsize=8.5, color=MUTED)
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel('KS statistic, R1 vs R4', fontsize=9.5)
    ax2.set_title('Bounded, so it ranks; three features separate completely',
                  fontsize=11.5, weight='bold', loc='left')
    ax2.grid(axis='x', alpha=0.6)
    ax2.legend(handles=[Patch(color='#B23A48', label='disjoint support'),
                        Patch(color='#1B4965', label='overlapping')],
               frameon=False, fontsize=9, loc='lower right')

    fig.savefig(FIG / 'fig7_drift_panel.png')
    plt.close(fig)
    log.info('fig7_drift_panel.png')


def main() -> None:
    """Generate every presentation figure."""
    _style()
    master = pd.read_parquet(CFG.cache_dir / 'master_dataset.parquet')
    master['date'] = pd.to_datetime(master['date'])
    preds = pd.read_parquet(OUT / 'predictions.parquet')
    preds['date'] = pd.to_datetime(preds['date'])
    drift = pd.read_csv(OUT / 'drift_metrics.csv')
    lfl = pd.read_csv(OUT / 'shap_like_for_like.csv')

    fig_hero(master, preds, drift)
    fig_correction(lfl)
    fig_drift(master, drift)
    log.info('done → %s', FIG)


if __name__ == '__main__':
    main()
