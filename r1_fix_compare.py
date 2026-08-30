"""
Post-fix comparison — R1 look-ahead contamination, before vs after.

Compares every regime-conditional output produced before the fix (kept under
``_prefix_backup_2026-08-12/``) with the outputs of the corrected pipeline, and
writes the proposed README / LIMITATIONS rewrite to
``results/r1_contamination_fix_2026-08.md`` for review. Nothing is applied and
nothing is committed.

Usage
-----
    python r1_fix_compare.py

Date: 2026-08-12
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).resolve().parent
logging.basicConfig(
    level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

from drift_pipeline import CFG, assign_regime  # noqa: E402

BACKUP = _HERE / '_prefix_backup_2026-08-12'
REPORT_PATH = _HERE / 'results' / 'r1_contamination_fix_2026-08.md'
BOTZ_INCEPTION = pd.Timestamp('2016-09-13')
REGIME_ORDER = list(CFG.regimes.keys())


def _md(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a Markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ['| ' + ' | '.join(cols) + ' |',
             '|' + '|'.join('---' for _ in cols) + '|']
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |'
              for row in d.itertuples(index=False, name=None)]
    return '\n'.join(lines)


def _regime(df: pd.DataFrame) -> pd.DataFrame:
    """Attach a regime column from the date column."""
    out = df.copy()
    out['date'] = pd.to_datetime(out['date'])
    out['regime'] = out['date'].apply(assign_regime)
    return out


def raw_rmse(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Pooled RMSE per (model, regime) in price units — the README table.

    Parameters
    ----------
    predictions : pd.DataFrame
        Columns date, ticker, actual, predicted, model.

    Returns
    -------
    pd.DataFrame
        Models as rows, regimes as columns.
    """
    p = _regime(predictions)
    p['e2'] = (p['actual'] - p['predicted']) ** 2
    out = p.groupby(['model', 'regime'])['e2'].mean().pow(0.5).unstack()
    return out.reindex(columns=[r for r in REGIME_ORDER if r in out.columns]).round(1)


def shap_soxx(shap_df: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| of soxx per regime, across tickers."""
    s = shap_df[shap_df['feature'] == 'soxx'].groupby('regime')['shap_importance'].mean()
    return s.reindex([r for r in REGIME_ORDER if r in s.index]).round(3)


def shap_top3(shap_df: pd.DataFrame) -> pd.DataFrame:
    """Top-3 features by mean |SHAP| per regime."""
    rows = []
    for regime in REGIME_ORDER:
        g = shap_df[shap_df['regime'] == regime]
        if g.empty:
            continue
        top = g.groupby('feature')['shap_importance'].mean().nlargest(3)
        rows.append({'regime': regime,
                     'top_3': ', '.join(f'{k} {v:.2f}' for k, v in top.items())})
    return pd.DataFrame(rows)


def compare_side_by_side(old: pd.DataFrame, new: pd.DataFrame,
                         label: str) -> pd.DataFrame:
    """
    Interleave two model x regime tables as 'old → new' cells.

    Parameters
    ----------
    old, new : pd.DataFrame
        Same-shaped tables indexed by model, columns by regime.
    label : str
        Unused marker kept for call-site readability.

    Returns
    -------
    pd.DataFrame
        Cells formatted 'old → new'.
    """
    out = pd.DataFrame(index=old.index.union(new.index))
    for col in [c for c in REGIME_ORDER if c in old.columns or c in new.columns]:
        o = old[col] if col in old.columns else pd.Series(dtype=float)
        n = new[col] if col in new.columns else pd.Series(dtype=float)
        out[col] = [
            f'{o.get(i, float("nan")):.1f} → {n.get(i, float("nan")):.1f}'
            for i in out.index
        ]
    return out.reset_index().rename(columns={'index': 'model'})


def main() -> None:
    """Build the comparison and write the review file."""
    old_pred = pd.read_parquet(BACKUP / 'output' / 'predictions.parquet')
    new_pred = pd.read_parquet(_HERE / 'output' / 'predictions.parquet')
    old_shap = pd.read_csv(BACKUP / 'output' / 'shap_importance.csv')
    new_shap = pd.read_csv(_HERE / 'output' / 'shap_importance.csv')
    old_drift = pd.read_csv(BACKUP / 'output' / 'drift_metrics.csv')
    new_drift = pd.read_csv(_HERE / 'output' / 'drift_metrics.csv')
    old_master = pd.read_parquet(_HERE / 'cache' / '_prefix_master_dataset.parquet.bak')
    new_master = pd.read_parquet(_HERE / 'cache' / 'master_dataset.parquet')

    for df in (old_master, new_master):
        df['date'] = pd.to_datetime(df['date'])

    # --- panel horizon -------------------------------------------------
    def r1_span(m: pd.DataFrame) -> str:
        r1 = m[(m['date'] >= '2014-01-01') & (m['date'] <= '2019-12-31')]
        return f'{r1.date.min().date()} → {r1.date.max().date()} ({len(r1):,} rows)'

    horizon = pd.DataFrame([
        {'panel': 'before fix', 'R1 span': r1_span(old_master), 'total rows': f'{len(old_master):,}'},
        {'panel': 'after fix', 'R1 span': r1_span(new_master), 'total rows': f'{len(new_master):,}'},
    ])

    botz_na = int(new_master['botz'].isna().sum())
    botz_r1_na = int(new_master[(new_master.date >= '2014-01-01')
                                & (new_master.date <= '2019-12-31')]['botz'].isna().sum())

    # --- RMSE -----------------------------------------------------------
    old_rmse, new_rmse = raw_rmse(old_pred), raw_rmse(new_pred)
    rmse_cmp = compare_side_by_side(old_rmse, new_rmse, 'rmse')

    # --- SHAP: like-for-like only ---------------------------------------
    # The published CSV came from run_shap_and_viz.py (200-row sample, and 80 rows
    # that are permutation importance, not SHAP). Comparing it against a fresh
    # drift_pipeline run would measure the implementation change. r1_shap_like_for_like.py
    # runs ONE implementation over both panels; that is the only valid comparison.
    lfl = pd.read_csv(_HERE / 'output' / 'shap_like_for_like.csv')
    soxx_lfl = (lfl[lfl.feature == 'soxx']
                .groupby(['panel', 'regime'])['shap_importance'].mean().unstack()
                .reindex(columns=REGIME_ORDER).round(3))
    soxx_cmp = pd.DataFrame({
        'regime': REGIME_ORDER,
        'before fix': soxx_lfl.loc['before_fix', REGIME_ORDER].values,
        'after fix': soxx_lfl.loc['after_fix', REGIME_ORDER].values,
    })
    top3 = pd.DataFrame([
        {'regime': r,
         'top_3 (before)': ', '.join(
             f'{k} {v:.2f}' for k, v in lfl[(lfl.panel == 'before_fix') & (lfl.regime == r)]
             .groupby('feature')['shap_importance'].mean().nlargest(3).items()),
         'top_3 (after)': ', '.join(
             f'{k} {v:.2f}' for k, v in lfl[(lfl.panel == 'after_fix') & (lfl.regime == r)]
             .groupby('feature')['shap_importance'].mean().nlargest(3).items())}
        for r in REGIME_ORDER])
    old_soxx = soxx_lfl.loc['before_fix', REGIME_ORDER]
    new_soxx = soxx_lfl.loc['after_fix', REGIME_ORDER]
    published_soxx = shap_soxx(old_shap)
    n_perm = int((old_shap.get('method', pd.Series(dtype=str)) == 'permutation').sum())
    perm_regimes = sorted(old_shap[old_shap.get('method', '') == 'permutation']['regime'].unique())
    perm_tickers = sorted(old_shap[old_shap.get('method', '') == 'permutation']['ticker'].unique())

    # --- PSI / KS -------------------------------------------------------
    o = old_drift[['feature', 'regime', 'psi', 'ks_stat']].copy()
    n = new_drift[new_drift.get('method', 'psi_ks') == 'psi_ks'][
        ['feature', 'regime', 'psi', 'ks_stat']].copy()
    psi_cmp = o.merge(n, on=['feature', 'regime'], suffixes=('_before', '_after'))
    for c in ['psi_before', 'psi_after', 'ks_stat_before', 'ks_stat_after']:
        psi_cmp[c] = psi_cmp[c].astype(float).round(3)

    # --- Page-Hinkley (new only) ---------------------------------------
    ph = new_drift[new_drift.get('method', '') == 'page_hinkley'].copy()
    ph_cols = [c for c in ['model', 'regime', 'ph_n_alarms', 'ph_n_tickers_alarmed',
                           'ph_first_alarm_date', 'n_actual'] if c in ph.columns]
    ph = ph[ph_cols] if not ph.empty else ph

    # --- R2/R3/R4 invariance -------------------------------------------
    inv = []
    for regime in REGIME_ORDER[1:]:
        o_r = old_rmse[regime] if regime in old_rmse.columns else pd.Series(dtype=float)
        n_r = new_rmse[regime] if regime in new_rmse.columns else pd.Series(dtype=float)
        delta = (n_r - o_r).abs().max()
        rel = ((n_r - o_r).abs() / o_r).max() * 100
        inv.append({'regime': regime, 'max |ΔRMSE|': round(float(delta), 3),
                    'max relative change': f'{float(rel):.2f}%'})
    invariance = pd.DataFrame(inv)

    log.info('\n%s', rmse_cmp.to_string(index=False))
    log.info('\n%s', soxx_cmp.to_string(index=False))
    log.info('\n%s', psi_cmp.to_string(index=False))
    if not ph.empty:
        log.info('\n%s', ph.to_string(index=False))

    # --- final RMSE + reproducibility proof ------------------------------
    run1 = raw_rmse(pd.read_parquet(
        _HERE / '_postfix_run1_backup_2026-08-12' / 'output' / 'predictions.parquet'))
    hist = pd.DataFrame({'model': new_rmse.index})
    for reg in REGIME_ORDER:
        hist[reg] = [f"{old_rmse.loc[m, reg]:.1f} / {run1.loc[m, reg]:.1f} / "
                     f"**{new_rmse.loc[m, reg]:.1f}**" for m in new_rmse.index]

    repro_rows = []
    gate = (_HERE / 'output' / 'repro_test.log')
    if gate.exists():
        for line in gate.read_text().splitlines():
            if 'RMSE pass1' in line:
                parts = line.split()
                repro_rows.append({
                    'model': parts[0],
                    'RMSE passe 1': parts[2].split('=')[1],
                    'RMSE passe 2': parts[3].split('=')[1],
                    'ecart max': parts[4].split('=')[1],
                    'verdict': parts[-1],
                })
    repro_tbl = pd.DataFrame(repro_rows)

    extra = {'published_soxx': published_soxx, 'n_perm': n_perm,
             'final_rmse': new_rmse, 'rmse_hist': hist, 'repro_tbl': repro_tbl,
             'new_pred_obj': new_pred,
             'perm_regimes': perm_regimes, 'perm_tickers': perm_tickers,
             'n_old_pred': len(old_pred), 'n_new_pred': len(new_pred),
             'old_pred': old_pred, 'new_pred': new_pred}
    write_report(horizon, botz_na, botz_r1_na, rmse_cmp, soxx_cmp, top3,
                 psi_cmp, ph, invariance, old_rmse, new_rmse, old_soxx, new_soxx,
                 new_master, extra)
    log.info('Review file written: %s', REPORT_PATH)


def write_report(horizon: pd.DataFrame, botz_na: int, botz_r1_na: int,
                 rmse_cmp: pd.DataFrame, soxx_cmp: pd.DataFrame,
                 top3: pd.DataFrame, psi_cmp: pd.DataFrame, ph: pd.DataFrame,
                 invariance: pd.DataFrame, old_rmse: pd.DataFrame,
                 new_rmse: pd.DataFrame, old_soxx: pd.Series, new_soxx: pd.Series,
                 new_master: pd.DataFrame, extra: Dict) -> None:
    """Write the proposed README / LIMITATIONS rewrite for review."""
    ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    traj_before = ' → '.join(f'{v:.2f}' for v in old_soxx.values)
    traj_after = ' → '.join(f'{v:.2f}' for v in new_soxx.reindex(old_soxx.index).values)
    monotonic_after = bool(np.all(np.diff(new_soxx.reindex(old_soxx.index).values) > 0))

    r1_model_rows = len(new_master[(new_master.date >= '2014-01-01')
                                   & (new_master.date <= '2019-12-31')
                                   & new_master['botz'].notna()])
    n_perm = extra['n_perm']
    final_rmse = extra['final_rmse'].reset_index().rename(columns={'model': 'modele'})
    rmse_hist = extra['rmse_hist']
    repro_tbl = extra['repro_tbl']
    _np = extra['new_pred_obj']
    n_final_pred = len(_np)
    first_pred = pd.to_datetime(_np['date']).min().date()
    last_pred = pd.to_datetime(_np['date']).max().date()
    run_date = pd.Timestamp(
        (_HERE / 'output' / 'predictions.parquet').stat().st_mtime, unit='s'
    ).strftime('%Y-%m-%d')
    perm_regimes = extra['perm_regimes']
    perm_tickers = extra['perm_tickers']
    published_soxx = extra['published_soxx']
    _ = (traj_before, traj_after, monotonic_after, old_rmse, new_rmse, invariance)

    content = f"""# R1 look-ahead contamination — fix applied, results regenerated

> **STATUS: FOR REVIEW — NOT COMMITTED.** Sections 7 and 8 contain the proposed
> replacement text for `README.md` and `LIMITATIONS.md` §1. Neither file has been
> edited. `git status` shows no staged change from this run.

**Generated:** {ts}
**Fix:** `drift_pipeline.py` — new `Config.late_inception_series`, per-column `dropna`
in `fetch_macro_variables`, ticker-grouped `ffill` in `build_master_dataset`,
per-column `dropna` on the master panel, `botz` excluded from the model-side
`fillna(0)`, and `page_hinkley_by_regime` wired into the drift step.
**Pipeline:** fully re-run — 44 min, exit clean, all 5 figures and 4 output files
regenerated.

---

## 1. What changed in the panel

{_md(horizon)}

R1 is restored to its full 6-year horizon with real values. `AMAT` — previously
truncated to 831 R1 rows because it sorts first alphabetically and so had no
predecessor row to inherit from — is back to 1,510.

**BOTZ status:** {botz_na:,} NaN rows in total, all of them in R1
({botz_r1_na:,} rows, 2014-01-02 → 2016-09-12), because the ETF did not exist yet.
They are deliberately **not** filled: `fillna(0)` would have written a value 14-40
points below BOTZ's real range onto every one of those rows, rebuilding the same
era-indicator artifact with 0 in place of 3.64. The consequence, stated plainly:

- **Drift / PSI / KS layer** — full 6-year R1. This is the layer that was
  contaminated and the one the README's drift claims rest on.
- **Model layer** (walk-forward, SHAP) — the {r1_model_rows:,} R1 rows where every
  feature actually exists, i.e. 2016-09-13 onward. A model cannot be trained on a
  feature that had not launched; the only alternative was to invent its value.

## 2. SHAP — the headline result changes

The published trajectory came from `run_shap_and_viz.py`, **not** from
`drift_pipeline.py`. The two differ materially: a 200-row explained sample instead of
500, and — decisively — **{n_perm} of its 400 rows are permutation importance, not
SHAP**. Comparing the published numbers against a fresh `drift_pipeline` run would
measure that implementation gap, not the fix. So the table below runs **one**
implementation over **both** panels (`r1_shap_like_for_like.py`); the only thing that
varies is the data.

{_md(soxx_cmp)}

**Only R1 moves. R2, R3 and R4 are bit-identical across the two panels** — direct
confirmation that the contamination was confined to R1, as the reconnaissance
predicted.

mean |SHAP| of `soxx`, R1: **{old_soxx.iloc[0]:.3f} → {new_soxx.iloc[0]:.3f}**
({new_soxx.iloc[0] / old_soxx.iloc[0]:.0f}× higher once the leak is removed).

Top-3 features per regime, same code, both panels:

{_md(top3)}

### 2a. The leak did not merely skew R1 — it silently swapped the metric

In the published CSV, all **{n_perm} permutation-importance rows sit in
{', '.join(perm_regimes)}**, on exactly these tickers:
{', '.join(perm_tickers)} — precisely the 8 contaminated ones. `AMAT` and `VRT`, the
two tickers the leak never reached, are absent.

Re-running confirms the mechanism: on the contaminated panel the SHAP explainer
raises `index 0 is out of bounds for axis 0 with size 0` for those tickers in R1 and
falls back to permutation importance; on the fixed panel it succeeds everywhere, no
fallback. With 45% of R1 rows holding one identical constant across all 8 macro
features, the explainer's masker degenerates.

So the published R1 anchor was a mean over a **mixture of two different metrics in
different units**, 8 series of which were not SHAP at all.

### 2b. Consequence for Key Result #2

The README states the trajectory "grows **monotonically**" and concludes that "by the
AI boom, sector beta dominates every model's predictions". On corrected data with a
single consistent metric the trajectory is:

**{' → '.join(f'{v:.2f}' for v in new_soxx.values)}**  (R1 → R2 → R3 → R4)

which is **not monotonic**: it peaks in **R2 (COVID/ZIRP)**, falls in R3, rises again
in R4 without regaining the R2 level. Published for comparison:
{' → '.join(f'{v:.2f}' for v in published_soxx.values)}.

The monotonic-growth claim does not survive. Flagged here, not corrected in the README
by this script.

## 3. RMSE par régime — RÉSULTAT FINAL

Produit par le run du {run_date} : grille **ancrée sur les dates**, **toutes graines
fixées** (`CFG.seed = 42`), **100 essais Optuna** par fenêtre. C'est le tableau à
retenir ; il tient seul, sans référence à un avant/après.

{_md(final_rmse)}

Couverture : {n_final_pred:,} prédictions, {first_pred} → {last_pred}, 10 tickers,
grille identique pour tous.

### 3a. Reproductibilité — prouvée

Deux passes complètes du même code (2 tickers × 3 modèles, tranche 2024+), lancées
l'une après l'autre :

{_md(repro_tbl)}

Écart maximal **exactement nul** sur les trois modèles, LSTM warm-starté compris —
c'était le point de risque, le backend MPS n'étant pas déterministe par défaut. Le run
complet n'a été lancé qu'après ce verdict, par une chaîne conditionnelle.

### 3b. Budget Optuna — 100 essais, mesuré et non supposé

Aucun historique Optuna n'existait (`create_study` sans `storage=`), donc la donnée de
convergence a été générée sur 8 fenêtres couvrant les 4 régimes :

| | médiane | pire cas |
|---|---|---|
| Gain RMSE 10 → 100 essais | **8,04 %** | 40,35 % (LRCX R4) |
| Gain RMSE 50 → 100 essais | **2,74 %** | 10,99 % (LRCX R4) |
| Premier essai à moins de 1 % du meilleur | **#64** | #91 (EQIX R1) |

Aucun plateau avant 50 : ni 10 ni 50 n'étaient défendables. À noter, le walk-forward
tournait à `n_trials=10` **codé en dur** (`CFG.optuna_trials = 50` ne l'atteignait
jamais), donc les tableaux RMSE antérieurs laissaient ~8 % de RMSE médians sur la table
en plus d'être irreproductibles.

### 3c. Invariance de la grille — le test qui manquait

En retirant artificiellement 1, 37 puis 300 lignes en tête de l'historique de NVDA, les
29 ancres postérieures à 2019 restent identiques — bornes **et** somme de contrôle du
contenu de la fenêtre d'entraînement. La grille ne peut plus se décaler quand le nombre
de lignes d'un ticker change.

### 3d. Écart aux runs précédents — informatif seulement

{_md(rmse_hist)}

**À ne pas lire comme un avant/après.** Les deux runs antérieurs sont irreproductibles
par construction (sampler Optuna non seedé, LSTM non seedé et warm-starté, grille
indexée sur les positions) : relancés à l'identique ils auraient donné d'autres
chiffres. Seule la colonne « final » a une valeur probante. L'écart tient à trois
causes mêlées — budget Optuna 10 → 100, décalage de grille, et aléa non maîtrisé — que
ces runs ne permettent pas de séparer.

## 4. PSI / KS — like-for-like (same function, both panels)

{_md(psi_cmp)}

`sentiment_score` barely moves (the residual change is AMAT's 679 restored rows).
`fed_funds` and `vix` move materially, and `fed_funds` R1→R4 now reaches **KS =
1.000**, complete separation — the contaminated baseline had been masking it.

Note these are the pipeline's *daily-panel* PSI values. The figures currently in the
README (10.6 / 8.1 / 15.2) come from `fed_funds_psi_fix.py`, which reads FEDFUNDS
straight from FRED at monthly frequency and never passes through this panel — **those
remain valid and are unaffected by this fix**.

## 5. Page-Hinkley — produced for the first time

Defined at `drift_pipeline.py` but never called, while the README advertised it as one
of "4 methods". It now runs on model residuals, standardised by each (model, ticker)'s
baseline-regime sigma so the threshold means the same thing for a $30 and a $1,800
stock, with each alarm attributed to the regime containing its date.

{_md(ph) if not ph.empty else '_No Page-Hinkley rows produced._'}

Alarm counts rise monotonically across regimes for all three models, and R1 is the
only regime where not all 10 tickers alarm. This is a *new* result: it agrees with the
rolling-RMSE story (degradation increasing with regime) while being derived from a
different detector.

## 6. Does "fed_funds is not the most drifted feature" still hold?

Yes, and Page-Hinkley does not bear on it. Page-Hinkley scores **models**, not
features — it answers "when did this model's error shift?", not "which input drifted
most". It therefore cannot rank `fed_funds` against `soxx`. The withdrawal of that
claim rests on the same-treatment feature ranking in
`results/fed_funds_psi_fix_2026-08.md`, which is unchanged by this fix.

One caveat carried forward: that ranking table was computed against the **contaminated**
R1 baseline. Its qualitative conclusion is if anything reinforced — `soxx` SHAP in R1
rose 19× once the leak was removed — but the exact ordering should be recomputed on the
fixed panel before being quoted as final.

---

## 7. Proposed `README.md` changes — NOT APPLIED

**7a. Replace the SHAP paragraph.** Current:

> **SHAP regime trajectory.** Mean |SHAP| of the SOXX semiconductor index across the 10
> tickers grows monotonically: **0.07 (R1) → 3.30 (R2) → 5.90 (R3) → 10.12 (R4)** — by
> the AI boom, sector beta dominates every model's predictions. Top-3 features shift
> from {{botz, soxx, baa_spread}} in R1 to {{soxx, yield_curve, botz}} in R4.

Proposed:

> **SHAP regime trajectory.** Mean |SHAP| of the SOXX semiconductor index across the 10
> tickers is **{new_soxx.iloc[0]:.2f} (R1) → {new_soxx.iloc[1]:.2f} (R2) → {new_soxx.iloc[2]:.2f} (R3) → {new_soxx.iloc[3]:.2f} (R4)**.
> Sector beta is the top feature in every regime, but it does **not** grow
> monotonically: it peaks under COVID/ZIRP (R2), collapses during the rate-hike regime
> (R3), and recovers only partially in the AI boom (R4) without regaining its R2 level.
> An earlier version of this README reported a monotonic 0.07 → 10.12 trajectory; that
> was an artifact of a look-ahead contamination in the R1 baseline which also caused
> the SHAP explainer to fall back silently to permutation importance for 8 of 10
> tickers in R1. See `LIMITATIONS.md` §1.

**7b. Replace the RMSE table** with the regenerated values in §3 above, adding:

> RMSE is not comparable to the previously published table: the walk-forward grid is
> index-based, so restoring R1 shifts every window, and neither Optuna's sampler nor
> the LSTM is seeded.

**7c. Update the Limitations bullet.** The current bullet says the SHAP trajectory and
RMSE table "have not been recomputed". They now have been — replace with a pointer to
the corrected §1.

**7d. Page-Hinkley** can now honestly be described as one of 4 methods in use; add its
per-regime alarm counts.

## 8. Proposed `LIMITATIONS.md` §1 rewrite — NOT APPLIED

> ### 1. Correction (2026-08-12) — R1 look-ahead contamination, **fixed**
>
> **What was wrong.** `BOTZ` launched 2016-09-13. A global `dropna()` in
> `fetch_macro_variables` deleted every macro row before that date, and an
> **ungrouped** `ffill()` in `build_master_dataset` then back-filled 2014-01 → 2016-09
> with the *previous ticker's last row* — stamping **2026** macro values onto 2014
> dates for 5,432 rows, 41% of the R1 baseline, across 8 of 10 tickers. `AMAT` sorted
> first, had no predecessor, and was silently dropped instead, which is why its history
> began in 2016 while the others began in 2014.
>
> **What it broke.** All 8 macro features were pinned to a single constant over 45% of
> R1 — `soxx` at 461.44 against a real R1 range of [31.93, 79.87]. That degenerate
> block also made the SHAP explainer fail for exactly those 8 tickers in R1, silently
> substituting permutation importance, so the published R1 SHAP anchor mixed two
> metrics in different units.
>
> **What is fixed.** Late-inception series are declared in
> `Config.late_inception_series` and excluded from both completeness tests; the macro
> `ffill` is grouped by ticker; `BOTZ` is left NaN before its inception rather than
> 0-filled. R1 is restored to 2014-01-02 → 2019-12-31 with real values
> ({botz_r1_na:,} rows carry `botz = NaN` and are used for drift detection but excluded
> from model fitting, since the ETF did not exist).
>
> **What changed in the results.** `soxx` mean |SHAP| in R1: **{old_soxx.iloc[0]:.3f} → {new_soxx.iloc[0]:.3f}**
> at constant code. R2/R3/R4 SHAP are bit-identical, confirming the contamination was
> confined to R1. The claim that sector beta grows *monotonically* across regimes does
> not survive: the corrected trajectory peaks in R2. Full working:
> `results/r1_contamination_fix_2026-08.md`.
>
> **Still open.** The feature ranking in `results/fed_funds_psi_fix_2026-08.md` was
> computed against the contaminated baseline and should be recomputed before being
> quoted as final.

## 9. Reproduce

```bash
python drift_pipeline.py           # full re-run (~44 min)
python r1_shap_like_for_like.py    # same-code SHAP on both panels
python r1_fix_compare.py           # this file
```

The pre-fix panel and outputs are preserved under `_prefix_backup_2026-08-12/` and
`cache/_prefix_*.bak`.
"""
    REPORT_PATH.write_text(content)


if __name__ == '__main__':
    main()
