# Exploratory drift check — post-crash window, 2026-08-12

> ## ⚠️ EXPLORATORY — NOT A REGIME RESULT
>
> **Sample size: 70 trading days (2026-05-01 → 2026-08-11).**
>
> Each of R1–R4 spans **2 to 5 years**; the R4 baseline used here alone covers
> **584 trading days**. This window is ~**12%** of it.
>
> These numbers are **not comparable to the R1–R4 results** in
> `results/drift_metrics.csv` and must **never** be cited as "R5 validated",
> as a new regime, or as evidence that a regime break occurred. PSI and KS on a
> 70-day sample are dominated by sampling noise and by the fact that the
> window is a single directional episode, not a stationary state.
>
> Nothing was retrained. No R1–R4 file was modified. This report is a
> **monitoring signal**, not a result.

**Generated:** 2026-08-12 02:47:43
**Baseline:** R4_ai_boom, 2024-01-01 → 2026-04-30 (584 trading days, 5,840 panel rows)
**Recent window:** 2026-05-01 → 2026-08-11 (70 trading days, 700 panel rows)
Requested through 2026-08-12; the last bar actually returned by the source is
2026-08-11, so the run date and the data end date are not the same day.
**Data source:** identical to the pipeline — yfinance (`auto_adjust=True`) for prices
and market indices, FRED via `pandas-datareader` for macro series
**Detection code:** `drift_pipeline.compute_psi` and `drift_pipeline.ks_test`, imported
unmodified. No detection logic was rewritten.
**New data file:** `cache/extension_2026-08.parquet` (additive; no existing cache file touched)

---

## 1. What the recent window actually looks like

**The SOXX episode.** Peak **655.0** on **2026-06-22** →
post-peak trough **465.0** on **2026-07-29**
(**-29.0%**), currently **534.2**
(**-18.4%** from the peak). So the drawdown from the June
peak was ~29% at its worst and has since retraced to ~18%; a "-25%" figure sits
between those two and depends on the measurement date.

**Per-ticker, over the window (2026-05-01 → 2026-08-11):**

| ticker | close_start | close_end | pct_change | max_drawdown_pct |
|---|---|---|---|---|
| CIEN | 535.29 | 387.53 | -27.6 | -47.3 |
| VRT | 328.24 | 281.81 | -14.1 | -40.7 |
| EQIX | 1079.69 | 1032.4 | -4.4 | -10.5 |
| WDC | 431.41 | 437.93 | 1.5 | -41.8 |
| TSM | 396.74 | 422.06 | 6.4 | -21.5 |
| NVDA | 198.22 | 217.5 | 9.7 | -19.3 |
| LRCX | 256.54 | 311.41 | 21.4 | -41.8 |
| ASML | 1425.18 | 1799.38 | 26.3 | -22.0 |
| AMAT | 388.6 | 525.61 | 35.3 | -39.6 |
| MU | 542.13 | 868.52 | 60.2 | -39.1 |

Two corrections to the framing this check started from, both visible in that table:

- **MU and WDC were not the worst hit on net.** They had among the deepest
  peak-to-trough drawdowns (MU -39.1%,
  WDC -41.8%), but both ended the window *up*
  (MU **+60.2%** — the best of the ten — and
  WDC +1.5%). The worst net performer is
  **CIEN at -27.6%**, and the deepest drawdown is
  **CIEN at -47.3%**.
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

| feature | scope | psi | ks_stat | ks_p | n_baseline | n_actual |
|---|---|---|---|---|---|---|
| fed_funds | panel pooled | 41.234 | 1.000 | 0.00e+00 | 5840 | 700 |
| fed_funds | daily unique | 36.629 | 1.000 | 8.97e-96 | 584 | 70 |
| vix | panel pooled | 5.840 | 0.278 | 4.08e-43 | 5840 | 700 |
| vix | daily unique | 5.175 | 0.278 | 9.25e-05 | 584 | 70 |
| soxx | panel pooled | 18.299 | 1.000 | 0.00e+00 | 5840 | 700 |
| soxx | daily unique | 16.229 | 1.000 | 8.97e-96 | 584 | 70 |
| treasury_10y | panel pooled | 13.295 | 0.722 | 2.69e-321 | 5840 | 700 |
| treasury_10y | daily unique | 12.050 | 0.722 | 5.44e-33 | 584 | 70 |
| yield_curve | panel pooled | 12.791 | 0.457 | 2.42e-119 | 5840 | 700 |
| yield_curve | daily unique | 11.336 | 0.457 | 2.04e-12 | 584 | 70 |
| baa_spread | panel pooled | 11.308 | 0.465 | 2.05e-123 | 5840 | 700 |
| baa_spread | daily unique | 9.960 | 0.465 | 7.94e-13 | 584 | 70 |

PSI reference thresholds (from `compute_psi` docstring): **< 0.1** no significant
shift · **0.1–0.25** moderate · **> 0.25** major.

## 3. MU and WDC — ticker-specific drift

| feature | scope | psi | ks_stat | ks_p | n_baseline | n_actual |
|---|---|---|---|---|---|---|
| Close | MU | 16.229 | 1.000 | 8.97e-96 | 584 | 70 |
| Volume | MU | 10.869 | 0.742 | 4.05e-35 | 584 | 70 |
| log_return | MU | 0.543 | 0.191 | 1.75e-02 | 583 | 70 |
| realized_vol_21d | MU | 11.348 | 0.799 | 8.24e-42 | 563 | 70 |
| Close | WDC | 16.229 | 0.998 | 6.37e-94 | 584 | 70 |
| Volume | WDC | 0.253 | 0.122 | 2.85e-01 | 584 | 70 |
| log_return | WDC | 0.708 | 0.229 | 2.34e-03 | 583 | 70 |
| realized_vol_21d | WDC | 7.377 | 0.555 | 1.78e-18 | 563 | 70 |

## 4. Artifact screen — most of the largest PSI values above are mechanical

**Read this before quoting any number from sections 2–3.** PSI and the KS statistic
are maximised whenever the two samples have disjoint supports (KS → 1.000) or when
one sample is degenerate. Both conditions are met here for several features, for
reasons that have nothing to do with the selloff:

| feature | scope | r4_range | r4_nuniq | recent_range | recent_nuniq | supports_overlap | verdict |
|---|---|---|---|---|---|---|---|
| fed_funds | daily | [3.64, 5.33] | 11 | [3.63, 3.63] | 1 | no | ARTIFACT — constant series, disjoint support |
| vix | daily | [11.86, 52.33] | 463 | [14.90, 22.22] | 69 | 100% | informative |
| soxx | daily | [153.88, 461.60] | 581 | [461.84, 655.01] | 70 | no | ARTIFACT — disjoint support (non-stationary level) |
| treasury_10y | daily | [3.63, 4.79] | 103 | [4.36, 4.75] | 34 | 100% | informative |
| yield_curve | daily | [-0.47, 0.74] | 112 | [0.27, 0.54] | 25 | 100% | informative |
| baa_spread | daily | [1.36, 2.02] | 64 | [1.50, 1.69] | 18 | 100% | informative |
| Close | MU | [64.57, 524.56] | 581 | [542.13, 1213.37] | 70 | no | ARTIFACT — disjoint support (non-stationary level) |
| Volume | MU | [8409300.00, 107965900.00] | 582 | [27818600.00, 86405300.00] | 70 | 100% | informative |
| log_return | MU | [-0.18, 0.17] | 583 | [-0.14, 0.18] | 70 | 99% | informative |
| realized_vol_21d | MU | [0.27, 1.17] | 563 | [0.55, 1.32] | 70 | 80% | informative |
| Close | WDC | [30.41, 434.52] | 566 | [431.41, 746.23] | 70 | 1% | ARTIFACT — near-disjoint (1.0% overlap) |
| Volume | WDC | [2000508.00, 36269600.00] | 582 | [4492800.00, 23404400.00] | 70 | 100% | informative |
| log_return | WDC | [-0.20, 0.16] | 583 | [-0.14, 0.15] | 70 | 100% | informative |
| realized_vol_21d | WDC | [0.20, 1.06] | 563 | [0.41, 1.26] | 70 | 77% | informative |

Three consequences:

1. **`fed_funds` PSI 36.6 is an artifact, not a finding.** FEDFUNDS is a
   *monthly* FRED series forward-filled to daily, so the entire 70-day window
   holds a **single value (3.63)**, against a R4 range of
   [3.64, 5.33]. PSI and KS on a one-point distribution are mechanically
   maximal. The real economic content is one sentence: the policy rate is now
   ~1 bp below the lowest level seen anywhere in R4. That is a small
   move being reported as PSI 36.6. The same caveat applies to the R2/R4
   `fed_funds` PSI already published in `results/drift_metrics.csv`.
2. **`soxx` and the `Close` series are level artifacts.** Price levels are
   non-stationary; SOXX traded [462, 655] in this window versus
   [154, 462] in R4 — supports fully disjoint, so KS = 1.000 was
   guaranteed before the selloff happened. MU's close is likewise disjoint; WDC's
   overlaps R4 by ~3 points out of a ~716-point range, which is
   why its KS is 0.998 rather than exactly 1. Either way these lines
   carry no information about the episode.
3. **What survives the screen is the return and volatility drift** — `log_return` and
   `realized_vol_21d` for both tickers, and `vix`. Those are the distributions a
   forecasting model actually consumes, and their supports overlap R4, so the PSI/KS
   values are interpretable.

### The signal that is real: volatility, not level

| ticker | r4_median | r4_p95 | recent_median | recent_max | ratio_median |
|---|---|---|---|---|---|
| MU | 0.576 | 0.856 | 1.077 | 1.322 | 1.87 |
| WDC | 0.411 | 0.905 | 0.921 | 1.259 | 2.24 |

MU's 21-day realized vol runs at **1.9×** its R4 median and WDC's at
**2.2×**, with KS statistics of 0.799 (p = 8.2e-42) and
0.555 (p = 1.8e-18) against the R4 distribution. This is the one
result here that is both statistically clear at n = 70 and not an artifact of
non-stationarity. The `log_return` distributions widen consistently with it
(PSI 0.54 / 0.71), though at n = 70 the KS p-values there are
much weaker — MU's in particular (0.017) would not survive any multiple-testing
correction.

### A detail worth noting: the vol spike is sector-specific

`vix` sits in [14.9, 22.2] over this window — entirely *inside* its R4
range of [11.9, 52.3], and nowhere near the R4 maximum. Semiconductor
single-name vol roughly doubled while broad-market implied vol stayed compressed. The
episode reads as sector-specific rather than systemic. The high `vix` PSI
(5.2) reflects a *shift within* the R4 range, not a spike above it.

## 5. SHAP / sector dependence

**The SHAP check could not be run — and no model was refit to compensate.**

No trained-model artifact exists on disk anywhere in the repo (searched `*.pkl`, `*.pickle`, `*.joblib`, `*.pt`, `*.pth`, `*.h5`, `*.model`, `*.ubj`, `*.bst`, `*.onnx`). The pipeline only ever persisted *results* — `output/predictions.parquet`, `output/rolling_rmse.parquet`, `results/shap_importance.csv`, `results/drift_metrics.csv`. `drift_pipeline.compute_shap_by_regime()` fits a fresh XGBoost inside the function on every call, so reproducing the SHAP trajectory (0.07 → 3.30 → 5.90 → 10.12 for SOXX across R1→R4) on the recent window would require training a new model on the recent window — exactly the thing this check is meant to avoid.

In its place, a **model-free proxy** for the same question ("is sector dependence still rising?"): the OLS beta and correlation of each ticker's log-returns against SOXX log-returns. This is a raw market statistic, not a SHAP value, and the two are not on a comparable scale.

| ticker | beta_r4 | corr_r4 | beta_recent | corr_recent |
|---|---|---|---|---|
| MU | 1.236 | 0.772 | 1.479 | 0.870 |
| WDC | 0.960 | 0.667 | 1.130 | 0.755 |
| NVDA | 0.982 | 0.744 | 0.357 | 0.565 |

MU's and WDC's sensitivity to the sector index rose over the window
(MU beta 1.24 → 1.48, correlation 0.77 → 0.87;
WDC beta 0.96 → 1.13, correlation 0.67 → 0.75),
which points the same direction as the R1→R4 SHAP trajectory for `soxx`. NVDA moved
the other way (beta 0.98 → 0.36) and decoupled from the sector in this
episode. Treat all of this as directional only: a 70-day beta has a wide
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
