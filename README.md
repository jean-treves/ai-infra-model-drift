# ai-infra-model-drift

**Systematic model-drift detection on 10 AI-infrastructure & semiconductor equities across 4 macro regimes (2014–2026).**

## Motivation

A master's thesis on FinBERT + SARIMAX forecasting observed a sentiment→return coefficient **sign-flip post-COVID** — but had no framework to measure *when* and *how much* the relationship had drifted. This pipeline builds that instrument: a walk-forward, multi-model, multi-detector drift monitor over the AI-infrastructure stack.

## Methodology

- **Universe** — 10 tickers: NVDA, MU, WDC, LRCX, ASML, AMAT, VRT, EQIX, CIEN, TSM
- **Regimes** (hand-set, see Limitations): R1 baseline (2014–2019) · R2 COVID/ZIRP (2020–2021) · R3 rate hikes (2022–2023) · R4 AI boom (2024–2026)
- **Models** — SARIMAX (statsmodels) · XGBoost tuned with Optuna · LSTM (PyTorch, MPS→CPU fallback), all under **walk-forward validation** (252-day window, 63-day step)
- **Features** — FRED macro (fed funds, 10Y, yield curve, BAA spread), market (VIX, DXY, SOXX, BOTZ), FinBERT sentiment on SEC EDGAR 8-K press releases, EPS surprise
- **Drift detection (4 methods)** — PSI · Kolmogorov–Smirnov · Page-Hinkley (river) · rolling RMSE (90d)
- **Explainability** — SHAP feature importance per ticker × regime

## Key results

**Feature drift vs. R1 baseline.** `fed_funds` separates **completely** from its baseline distribution — KS = 1.000 for R1→R4, with no overlap at all: the effective rate moved from [0.07, 2.42] in 2014–2019 to [3.64, 5.33] in 2024–2026. Its PSI, computed at the series' native **monthly** frequency, is 10.6 (R2), 8.1 (R3) and 15.2 (R4).

These PSI values are **not** used to rank features against each other. Where two distributions have disjoint supports, PSI is unbounded and grows with sample size (see [LIMITATIONS.md](LIMITATIONS.md)), so it is not comparable across features measured at different frequencies. Under a single identical treatment on the corrected panel, the four most-drifted inputs in R4 are statistically indistinguishable — `soxx` 18.2, `botz` 18.1, `treasury_10y` 18.1, `fed_funds` 17.9 — and three of them (`soxx`, `treasury_10y`, `fed_funds`) have **disjoint supports**, which is precisely the regime where the PSI value is driven by the empty-bin floor rather than by the size of the move. `vix`, whose support does overlap the baseline, scores 2.4. KS, being bounded, is the primary read.

*Methodology note.* `fed_funds` is a monthly FRED series (FEDFUNDS) forward-filled onto a daily panel. Binning it daily counts each monthly observation ~21 times and weights bins by calendar length rather than by information, so its PSI is computed on one observation per month. See [LIMITATIONS.md](LIMITATIONS.md).

**SHAP regime trajectory.** Mean |SHAP| of the SOXX semiconductor index across the 10 tickers is **4.63 (R1) → 22.52 (R2) → 6.53 (R3) → 18.25 (R4)**. Sector beta is the top feature in **every** regime, but it does **not** grow monotonically: it peaks under COVID/ZIRP, collapses during the rate-hike regime, and recovers only partially in the AI boom without regaining its R2 level. Top-3 features shift from {soxx, botz, treasury_10y} in R1 to {soxx, fed_funds, yield_curve} in R4.

> An earlier version of this README reported a monotonic **0.07 → 3.30 → 5.90 → 10.12** trajectory and concluded that sector beta "dominates by the AI boom". That was an artifact: a look-ahead contamination in the R1 baseline (LIMITATIONS §1) also made the SHAP explainer degenerate and fall back **silently to permutation importance** — a different metric, in different units — for 8 of the 10 tickers in R1. The R1 anchor of that trajectory was therefore a mean over two incompatible metrics.

**Per-regime drift alarms (Page-Hinkley on model residuals, standardised by baseline sigma).** Alarm counts rise across every regime for all three models — an independent detector agreeing with the rolling-RMSE degradation story:

| Model | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| SARIMAX | 33 | 71 | 81 | **133** |
| XGBoost | 31 | 66 | 75 | **134** |
| LSTM | 21 | 31 | 43 | **99** |

**Per-regime RMSE (raw, from `predictions.parquet`)** — price units, pooled across tickers; comparable across regimes within a model. Produced with a **date-anchored** walk-forward grid, **all seeds fixed** (`CFG.seed = 42`) and **100 Optuna trials** per window; two identical passes reproduce it bit-for-bit:

| Model | R1 baseline | R2 COVID/ZIRP | R3 rate hikes | R4 AI boom |
|---|---|---|---|---|
| SARIMAX | **9.9** | **23.5** | 25.1 | **40.3** |
| XGBoost | 13.7 | 26.8 | **21.7** | 55.1 |
| LSTM | 64.8 | 170.6 | 172.1 | 294.7 |

![Model × regime RMSE](figures/fig5_regime_performance.png)
![SHAP drift across regimes](figures/fig4_shap_drift.png)

Every model degrades ~4× from R1 to R4; SARIMAX stays the most robust overall, except in R3 (rate hikes) where XGBoost takes the lead (21.7 vs 25.1). Both vastly outperform the LSTM. Note: `figures/fig5_regime_performance.png` reports the 90-day **rolling** RMSE averaged per regime — a smoothed metric with lower absolute values, but the same model ordering in every regime.

The R1 column covers 2017-10 onward: `BOTZ` did not exist before 2016-09-13, so rows where it is undefined are used for drift detection but excluded from model fitting rather than imputed (LIMITATIONS §1).

## How to run

```bash
pip install -r requirements.txt

# Optional .env at the repo root:
#   EDGAR_USER_AGENT="your-name your@email.com"   # SEC requires an identifying User-Agent
#   FINNHUB_API_KEY=...                            # optional, not required (earnings text comes from SEC EDGAR)

python drift_pipeline.py   # full pipeline: fetch → models → drift → figures (~4h20)
python run_shap_and_viz.py # light pass: visualisations only (requires populated cache/)
```

The full run takes ~4h20 because the walk-forward runs 100 Optuna trials per window (a convergence study on 8 representative windows showed no plateau before 50; the median gain from 10 to 100 trials was 8.0% RMSE). It is deterministic: `CFG.seed = 42` seeds Optuna's sampler, XGBoost, torch and the LSTM's warm start, and two identical passes reproduce every prediction bit-for-bit.

**The SHAP figures in this README come from `drift_pipeline.py`.** `run_shap_and_viz.py` carries a second, non-identical implementation (200-row explained sample instead of 500) whose numbers are *not* interchangeable with these — do not mix the two sources.

Outputs land in `output/` (gitignored); curated copies are committed under `results/` and `figures/`.

## Limitations

See [LIMITATIONS.md](LIMITATIONS.md). In particular:

- **A look-ahead contamination in the R1 baseline has been found and fixed** (LIMITATIONS §1): an ungrouped forward-fill had stamped a 2026 macro value onto 2014-01 → 2016-09, i.e. 41% of R1, across *every* macro column. All results above were regenerated from the corrected panel. The claim it invalidated — a monotonic SHAP trajectory — is withdrawn above.
- **The `sentiment_score` and `surprise_eps` results are artifacts of data sparsity** (quarterly events 0-filled to daily), not findings — the near-zero R4 PSI for sentiment and the all-zero SHAP for EPS surprise reflect the fill scheme, not market behaviour.

## Future work

A Bayesian hierarchical changepoint extension — estimating regime break dates *with uncertainty* instead of hand-setting them — is in progress.
