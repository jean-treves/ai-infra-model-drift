# R1 look-ahead contamination — fix applied, results regenerated

> **STATUS: FOR REVIEW — NOT COMMITTED.** Sections 7 and 8 contain the proposed
> replacement text for `README.md` and `LIMITATIONS.md` §1. Neither file has been
> edited. `git status` shows no staged change from this run.

**Generated:** 2026-08-15 20:35:51
**Fix:** `drift_pipeline.py` — new `Config.late_inception_series`, per-column `dropna`
in `fetch_macro_variables`, ticker-grouped `ffill` in `build_master_dataset`,
per-column `dropna` on the master panel, `botz` excluded from the model-side
`fillna(0)`, and `page_hinkley_by_regime` wired into the drift step.
**Pipeline:** fully re-run — 44 min, exit clean, all 5 figures and 4 output files
regenerated.

---

## 1. What changed in the panel

| panel | R1 span | total rows |
|---|---|---|
| before fix | 2014-01-02 → 2019-12-31 (13,267 rows) | 29,167 |
| after fix | 2014-01-02 → 2019-12-31 (13,946 rows) | 29,846 |

R1 is restored to its full 6-year horizon with real values. `AMAT` — previously
truncated to 831 R1 rows because it sorts first alphabetically and so had no
predecessor row to inherit from — is back to 1,510.

**BOTZ status:** 6,111 NaN rows in total, all of them in R1
(6,111 rows, 2014-01-02 → 2016-09-12), because the ETF did not exist yet.
They are deliberately **not** filled: `fillna(0)` would have written a value 14-40
points below BOTZ's real range onto every one of those rows, rebuilding the same
era-indicator artifact with 0 in place of 3.64. The consequence, stated plainly:

- **Drift / PSI / KS layer** — full 6-year R1. This is the layer that was
  contaminated and the one the README's drift claims rest on.
- **Model layer** (walk-forward, SHAP) — the 7,835 R1 rows where every
  feature actually exists, i.e. 2016-09-13 onward. A model cannot be trained on a
  feature that had not launched; the only alternative was to invent its value.

## 2. SHAP — the headline result changes

The published trajectory came from `run_shap_and_viz.py`, **not** from
`drift_pipeline.py`. The two differ materially: a 200-row explained sample instead of
500, and — decisively — **80 of its 400 rows are permutation importance, not
SHAP**. Comparing the published numbers against a fresh `drift_pipeline` run would
measure that implementation gap, not the fix. So the table below runs **one**
implementation over **both** panels (`r1_shap_like_for_like.py`); the only thing that
varies is the data.

| regime | before fix | after fix |
|---|---|---|
| R1_baseline | 0.237 | 4.627 |
| R2_covid_zirp | 22.524 | 22.524 |
| R3_rate_hikes | 6.531 | 6.531 |
| R4_ai_boom | 18.249 | 18.249 |

**Only R1 moves. R2, R3 and R4 are bit-identical across the two panels** — direct
confirmation that the contamination was confined to R1, as the reconnaissance
predicted.

mean |SHAP| of `soxx`, R1: **0.237 → 4.627**
(20× higher once the leak is removed).

Top-3 features per regime, same code, both panels:

| regime | top_3 (before) | top_3 (after) |
|---|---|---|
| R1_baseline | botz 0.56, soxx 0.24, fed_funds 0.09 | soxx 4.63, botz 4.22, treasury_10y 1.70 |
| R2_covid_zirp | soxx 22.52, botz 5.56, baa_spread 5.44 | soxx 22.52, botz 5.56, baa_spread 5.44 |
| R3_rate_hikes | soxx 6.53, botz 5.47, fed_funds 3.68 | soxx 6.53, botz 5.47, fed_funds 3.68 |
| R4_ai_boom | soxx 18.25, fed_funds 11.90, yield_curve 8.07 | soxx 18.25, fed_funds 11.90, yield_curve 8.07 |

### 2a. The leak did not merely skew R1 — it silently swapped the metric

In the published CSV, all **80 permutation-importance rows sit in
R1_baseline**, on exactly these tickers:
ASML, CIEN, EQIX, LRCX, MU, NVDA, TSM, WDC — precisely the 8 contaminated ones. `AMAT` and `VRT`, the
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

**4.63 → 22.52 → 6.53 → 18.25**  (R1 → R2 → R3 → R4)

which is **not monotonic**: it peaks in **R2 (COVID/ZIRP)**, falls in R3, rises again
in R4 without regaining the R2 level. Published for comparison:
0.07 → 3.30 → 5.90 → 10.12.

The monotonic-growth claim does not survive. Flagged here, not corrected in the README
by this script.

## 3. RMSE par régime — RÉSULTAT FINAL

Produit par le run du 2026-08-15 : grille **ancrée sur les dates**, **toutes graines
fixées** (`CFG.seed = 42`), **100 essais Optuna** par fenêtre. C'est le tableau à
retenir ; il tient seul, sans référence à un avant/après.

| modele | R1_baseline | R2_covid_zirp | R3_rate_hikes | R4_ai_boom |
|---|---|---|---|---|
| LSTMModel | 64.8 | 170.6 | 172.1 | 294.7 |
| SARIMAXModel | 9.9 | 23.5 | 25.1 | 40.3 |
| XGBoostModel | 13.7 | 26.8 | 21.7 | 55.1 |

Couverture : 62,748 prédictions, 2017-10-03 → 2026-04-13, 10 tickers,
grille identique pour tous.

### 3a. Reproductibilité — prouvée

Deux passes complètes du même code (2 tickers × 3 modèles, tranche 2024+), lancées
l'une après l'autre :

| model | RMSE passe 1 | RMSE passe 2 | ecart max | verdict |
|---|---|---|---|---|
| LSTMModel | 120.0657846892 | 120.0657846892 | 0.000e+00 | IDENTIQUE |
| SARIMAXModel | 19.1433607610 | 19.1433607610 | 0.000e+00 | IDENTIQUE |
| XGBoostModel | 52.3234944302 | 52.3234944302 | 0.000e+00 | IDENTIQUE |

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

| model | R1_baseline | R2_covid_zirp | R3_rate_hikes | R4_ai_boom |
|---|---|---|---|---|
| LSTMModel | 77.9 / 68.5 / **64.8** | 213.7 / 177.6 / **170.6** | 223.0 / 177.6 / **172.1** | 350.4 / 292.8 / **294.7** |
| SARIMAXModel | 8.9 / 10.2 / **9.9** | 23.8 / 26.9 / **23.5** | 24.7 / 19.2 / **25.1** | 39.8 / 44.7 / **40.3** |
| XGBoostModel | 15.1 / 12.8 / **13.7** | 26.1 / 26.7 / **26.8** | 21.3 / 18.9 / **21.7** | 54.8 / 61.6 / **55.1** |

**À ne pas lire comme un avant/après.** Les deux runs antérieurs sont irreproductibles
par construction (sampler Optuna non seedé, LSTM non seedé et warm-starté, grille
indexée sur les positions) : relancés à l'identique ils auraient donné d'autres
chiffres. Seule la colonne « final » a une valeur probante. L'écart tient à trois
causes mêlées — budget Optuna 10 → 100, décalage de grille, et aléa non maîtrisé — que
ces runs ne permettent pas de séparer.

## 4. PSI / KS — like-for-like (same function, both panels)

| feature | regime | psi_before | ks_stat_before | psi_after | ks_stat_after |
|---|---|---|---|---|---|
| sentiment_score | R2_covid_zirp | 0.751 | 0.162 | 0.753 | 0.163 |
| sentiment_score | R3_rate_hikes | 1.029 | 0.192 | 1.031 | 0.193 |
| sentiment_score | R4_ai_boom | 0.0 | 0.198 | 0.0 | 0.198 |
| fed_funds | R2_covid_zirp | 18.289 | 0.877 | 14.371 | 0.729 |
| fed_funds | R3_rate_hikes | 3.74 | 0.583 | 8.431 | 0.667 |
| fed_funds | R4_ai_boom | 12.442 | 0.86 | 20.129 | 1.0 |
| vix | R2_covid_zirp | 4.464 | 0.697 | 5.859 | 0.627 |
| vix | R3_rate_hikes | 4.061 | 0.628 | 5.025 | 0.526 |
| vix | R4_ai_boom | 3.225 | 0.327 | 2.548 | 0.344 |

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

| model | regime | ph_n_alarms | ph_n_tickers_alarmed | ph_first_alarm_date | n_actual |
|---|---|---|---|---|---|
| LSTMModel | R1_baseline | 21.0 | 9.0 | 2018-03-01 | 5146 |
| LSTMModel | R2_covid_zirp | 31.0 | 10.0 | 2020-01-06 | 5050 |
| LSTMModel | R3_rate_hikes | 43.0 | 10.0 | 2022-01-10 | 5010 |
| LSTMModel | R4_ai_boom | 99.0 | 10.0 | 2024-01-09 | 5710 |
| SARIMAXModel | R1_baseline | 33.0 | 9.0 | 2018-03-09 | 5146 |
| SARIMAXModel | R2_covid_zirp | 71.0 | 10.0 | 2020-01-29 | 5050 |
| SARIMAXModel | R3_rate_hikes | 81.0 | 10.0 | 2022-01-04 | 5010 |
| SARIMAXModel | R4_ai_boom | 133.0 | 10.0 | 2024-01-11 | 5710 |
| XGBoostModel | R1_baseline | 31.0 | 9.0 | 2018-03-01 | 5146 |
| XGBoostModel | R2_covid_zirp | 66.0 | 10.0 | 2020-01-24 | 5050 |
| XGBoostModel | R3_rate_hikes | 75.0 | 10.0 | 2022-01-05 | 5010 |
| XGBoostModel | R4_ai_boom | 134.0 | 10.0 | 2024-01-18 | 5710 |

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
> from {botz, soxx, baa_spread} in R1 to {soxx, yield_curve, botz} in R4.

Proposed:

> **SHAP regime trajectory.** Mean |SHAP| of the SOXX semiconductor index across the 10
> tickers is **4.63 (R1) → 22.52 (R2) → 6.53 (R3) → 18.25 (R4)**.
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
> (6,111 rows carry `botz = NaN` and are used for drift detection but excluded
> from model fitting, since the ETF did not exist).
>
> **What changed in the results.** `soxx` mean |SHAP| in R1: **0.237 → 4.627**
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
