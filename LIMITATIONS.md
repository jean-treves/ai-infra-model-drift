# Limitations

Known limitations of the drift-detection pipeline, in decreasing order of impact on interpretation.

## 1. Correction (2026-08-12 → 2026-08-15) — R1 look-ahead contamination and `fed_funds` PSI binning, **both fixed**

An earlier version of `README.md` reported `fed_funds` PSI as **18.3 (R2)** and **12.4 (R4)**, and described it as "the most drifted input by far". Two defects inflated those figures.

**1. Frequency mismatch in the binning.** `fed_funds` is a *monthly* FRED series forward-filled to the daily panel and repeated once per ticker, so a single monthly observation entered the PSI histogram ~210 times. The R1 baseline held only 33 unique values over 13,267 rows, collapsing four of the ten decile breakpoints onto one value. PSI is now computed at the series' native monthly frequency.

**2. Look-ahead contamination of the R1 baseline.** `BOTZ` was launched 2016-09-13; the `dropna()` in `fetch_macro_variables` therefore truncated `macro.parquet` to that date, and the ungrouped `ffill()` in `build_master_dataset` back-filled 2014-01 → 2016-09 with the *previous ticker's last row*. A **2026** value (3.64) was thus present in the 2014 baseline for 5,432 rows (41% of R1, 8 tickers).

**This affected every macro column, not only `fed_funds`** — over 45% of the R1 rows of the 8 tickers concerned, all 8 macro features were pinned to a single constant far outside their real range (`soxx` at 461.44 against a real R1 range of [31.93, 79.87]).

**Both defects are now fixed** (2026-08-15). `Config.late_inception_series` declares the series that begin after `start_date`; they are excluded from the completeness tests in `fetch_macro_variables` and `build_master_dataset` instead of truncating the panel, and the macro `ffill` is now grouped by ticker. `BOTZ` is left **NaN** before its inception rather than 0-filled — 0 would have written a value 14–40 points below its real range onto every pre-2016 row, rebuilding the same era-indicator artifact with a different constant. R1 is restored to 2014-01-02 → 2019-12-31 with real values; the 6,111 rows where `botz` is undefined are used for drift detection but excluded from model fitting. Every result in `README.md` has been regenerated from the corrected panel.

**Corrected `fed_funds` PSI:** R2 10.58, R3 8.09, R4 15.17 (monthly binning, FRED direct). The R4 figure *rose*: the leaked value (3.64) shared the top bin with the entire R4 sample and masked the true separation, which is complete (KS 1.000).

**The contamination also silently swapped the SHAP metric.** With 45% of R1 rows holding one identical constant across all 8 macro features, the SHAP explainer degenerated (`index 0 is out of bounds for axis 0 with size 0`) for exactly the 8 contaminated tickers in R1 and fell back to permutation importance — a different metric in different units. All 80 permutation rows in the previously published `shap_importance.csv` sit in R1, on exactly those 8 tickers; `AMAT` and `VRT`, the two the leak never reached, are absent. The published R1 SHAP anchor was therefore a mean over two incompatible metrics, which is what produced the artificially small 0.07 value.

**Withdrawn claim #2.** "Mean |SHAP| of SOXX grows **monotonically** 0.07 → 3.30 → 5.90 → 10.12" is withdrawn. Measured with one consistent implementation on the corrected panel, the trajectory is **4.63 → 22.52 → 6.53 → 18.25**: it peaks under COVID/ZIRP, falls in R3, and recovers only partially in R4. Verified like-for-like — running the *same* code over both panels leaves R2, R3 and R4 bit-identical and moves only R1, confirming the contamination was confined to R1.

**Withdrawn claim #1.** "`fed_funds` is the most drifted input by far" is withdrawn. `drift_pipeline.main()` scored only three features (`sentiment_score`, `fed_funds`, `vix`), one of which is itself a 0-fill artifact, so no ranking over the feature set was ever computed. Under one identical treatment on the corrected panel, the R4 leaders are indistinguishable — `soxx` 18.17, `botz` 18.13, `treasury_10y` 18.09, `fed_funds` 17.93 — and three of them have disjoint supports, which is exactly the regime where PSI stops discriminating (see §3 below).

**3. PSI is unsuitable for this series regardless of binning.** R1 and R4 fed funds have disjoint supports, and `compute_psi` floors empty bins at `1e-6`, so the value scales with log(sample size) instead of with the size of the move. `fed_funds` drift should be read from the KS statistic (1.000, complete separation) and from the levels themselves. Ranking features by PSI is only valid among features whose supports overlap the baseline.

**4. Page-Hinkley was never actually run.** The README advertised "4 methods" but `page_hinkley_drift()` was defined and never called; only PSI, KS and rolling RMSE produced results. It now runs on model residuals, standardised by each (model, ticker)'s baseline-regime sigma so the detection threshold means the same thing for a $30 and a $1,800 stock, with each alarm attributed to the regime containing its date.

**5. Walk-forward reproducibility.** The walk-forward grid was indexed by row *position*, so adding or removing rows at the head of one ticker's history shifted every downstream window — which is why RMSE tables from before 2026-08-15 cannot be compared with each other. The grid is now anchored on dates drawn from the panel-wide trading calendar (verified: removing 1, 37 or 300 head rows leaves all later windows identical, content checksum included), and every RNG is seeded. The LSTM's warm start remains path-dependent between windows by design — a methodological choice, not a defect — but is now deterministic. Optuna's budget was also raised from a hardcoded 10 trials to 100, after a convergence study found no plateau before 50.

Full working: `results/fed_funds_psi_fix_2026-08.md` and `results/r1_contamination_fix_2026-08.md`, reproducible with `python fed_funds_psi_fix.py` and `python r1_fix_compare.py`.

## 2. Sentiment sparsity → PSI/SHAP artifacts

FinBERT sentiment is computed on **quarterly** SEC EDGAR 8-K press releases, then 0-filled to a daily panel. The resulting `sentiment_score` distribution is a point mass at 0 with rare non-zero spikes. Consequences visible in `results/drift_metrics.csv`:

- PSI for `sentiment_score` in R4 is ≈ 7×10⁻¹⁰ (i.e. "no drift") while the KS test on the same pair is highly significant — the PSI buckets are dominated by the zero mass, not by sentiment dynamics.
- SHAP importance for sentiment (0 → 0.10 → 0.32 → 0.20 across R1→R4) mostly tracks *event density*, not signal strength.

**These values are artifacts of the fill scheme and must not be read as "sentiment doesn't drift" or "sentiment doesn't matter".**

## 3. `surprise_eps` SHAP ≈ 0 — same cause

EPS surprise is also a quarterly event 0-filled to daily; its SHAP importance is exactly 0.0 in **all four regimes** (`results/shap_importance.csv`). Same artifact mechanism as §2, more extreme.

## 4. Regimes are hand-set dates, not estimated

The four regime windows (R1 2014–2019, R2 2020–2021, R3 2022–2023, R4 2024–2026) are imposed a priori from macro narrative, not estimated from the data. All regime-conditional results inherit this assumption — a misplaced boundary smears drift across neighbouring regimes. **This is precisely the motivation for the planned Bayesian hierarchical changepoint extension** (break dates estimated with posterior uncertainty).

## 5. Single asset class

All 10 tickers are AI-infrastructure / semiconductor equities, and two of the features (SOXX, BOTZ) are sector ETFs — near-collinear sector proxies. Findings (e.g. the SOXX SHAP trajectory) describe this sector's regime dynamics and do not generalise to other asset classes without re-estimation.

The 10 tickers were also chosen with hindsight: they are the names that carried the AI-infrastructure cycle, drawn from today's list rather than from a point-in-time universe, and no delisted name is included. That is selection (survivorship) bias — the error and drift levels describe winners, and a real deployment would also have monitored the names that did not make it. No claim is made about a neutral sample.

## 6. Walk-forward step widened for compute

The walk-forward step is 63 trading days (one quarter), widened from the original 21 to cut iterations 3×. This is a compute compromise, not a methodological optimum: drift onsets can be detected up to one quarter late, and rolling-RMSE granularity is correspondingly coarser.

## 7. `fed_funds` is stamped at the start of the month (tested 2026-12-18, left uncorrected)

FRED `FEDFUNDS` is a monthly average dated the 1st, and the pipeline joins it to prices on `date` with no
publication lag: on 2 January the models see the January average, which is only known in early
February. The point-in-time fix is to use the previous month's value. Tested on the cached panel with a
sklearn gradient-boosting walk-forward (same 252-day window, 63-day step, same features; a proxy, because
the XGBoost + Optuna / SARIMAX / LSTM stack was not re-run): the 1-month lag changes the Close RMSE by
+0.40% on average (5 of 10 tickers worse, none beyond ±4.3%) and leaves the `fed_funds` PSI alarm
unchanged (R2 / R3 / R4: 12.28 / 9.32 / 17.93 stamped vs 12.05 / 9.33 / 17.82 lagged, all far above 0.25).
No effect distinguishable from noise, so the published results are not corrected; the lagged variant
is the right default for any new work. Script: `analysis/ff_lag_test_2026-12-18.py`.

## 8. Ten tests at a time: post-sample drift and the random walk benchmark (2026-12-21)

**Multiple testing, corrected.** Ten tests at 5% give at least one false alarm 40% of the time when there is
nothing to find and the tests are independent. Each detector's p-values are therefore adjusted as one family of
ten (Benjamini & Hochberg 1995; Bonferroni): on PSI only WDC is left (adjusted p = 0.006), on KS no name. At a
10% false discovery rate AMAT, CIEN and LRCX would be back (BH 0.054–0.059). PSI and KS are treated as two
families; WDC would also pass a Bonferroni over all 20 tests (20 × 0.00065 = 0.013).

The Diebold–Mariano tests of the benchmark table are adjusted the same way, one family of ten per model. Under
BH, SARIMAX beats the random walk on 6 names instead of 7 (WDC drops), XGBoost on 2 instead of 3, and the LSTM
is significantly worse on 8 instead of 9. Under Bonferroni the LSTM count falls to 2: most of its p-values sit
between 0.005 and 0.05.

**Dependence, not corrected: even the raw p-values are optimistic.** The χ² null of PSI (Yurdakul 2018) and
the KS null assume independent draws. Daily returns have clustered volatility, so 252 and 121 days carry less
information than that many independent draws. Share of rejections when there is no drift at all (10,000
stationary series of 252 + 121 returns, nominal level 5%):

| Returns | PSI rejects | KS rejects | PSI reaches WDC's 0.355 |
|---|---|---|---|
| independent normal | 6.4% | 4.9% | 0.26% |
| GARCH(1,1), α = 0.05, β = 0.90 | 13.4% | 7.4% | 1.3% |
| GARCH(1,1), α = 0.10, β = 0.85 | 23.0% | 11.5% | 4.8% |

On the GARCH figures even WDC would not survive a ten-test correction (10 × 1.3% = 13%). The two GARCH
settings are illustrative, not fitted name by name, and no block bootstrap or volatility-filtered version of
the tests was run. Script: `analysis/size_check_2026-12-21.py`.

**Cross-sectional dependence.** The ten names are one sector and move together. BH controls the false
discovery rate under independence or positive dependence (Benjamini & Yekutieli 2001), plausible here but not
verified; Bonferroni holds under any dependence, but only for p-values that are themselves correct.

## 9. CUSUM on forecast errors: the daily version was not a test (corrected 2026-12-22)

The CUSUM of Brown, Durbin & Evans (1975) assumes independent errors. The out-of-sample check ran it on daily
log errors, which are chained inside each 63-day block (one anchor per block), and reported all 30 ticker ×
model pairs outside their 5% bounds. With no break at all, chained errors cross those bounds in every
simulated draw, so 30/30 was to be expected either way: **the claim that the mean forecast error is not
constant is withdrawn.**

The same test now runs on one error per block, its mean: 1 of 30 pairs leaves the bounds, against 1.5 expected
by chance with independent errors. Two limits. It has little power: with 33 blocks, a shift of one standard
deviation halfway is caught 24% of the time (false alarm rate 5.3%), and VRT has only 25 blocks. And the block
errors of XGBoost and LSTM are still correlated from one block to the next, so for those two models the false
alarm rate is above 5%: that would add exits, not remove them. Script: `analysis/size_check_2026-12-21.py`. The
daily count (30/30) was removed from the report and, on 2026-12-22, from the contract. The part A table still
lists the daily exit dates (`cusum_first_exit`, one of them pinned by the contract): they are not a test.

## Additional caveats

- RMSE is reported in **price units pooled across tickers**, so high-priced names dominate the level; compare across regimes within a model, not across models' absolute skill on individual names.
- LSTM RMSE (22.1 → 96.3 across regimes) is uncompetitive here — likely under-tuned for this data size rather than evidence against deep models in general. Note the LSTM is the only model whose hyperparameters are *not* searched: SARIMAX has a fixed order and XGBoost gets 100 Optuna trials per window, so the comparison flatters the tuned models.
