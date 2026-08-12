# Limitations

Known limitations of the drift-detection pipeline, in decreasing order of impact on interpretation.

## 1. Correction (2026-08-12) — `fed_funds` PSI binning and R1 baseline contamination

An earlier version of `README.md` reported `fed_funds` PSI as **18.3 (R2)** and **12.4 (R4)**, and described it as "the most drifted input by far". Two defects inflated those figures.

**1. Frequency mismatch in the binning.** `fed_funds` is a *monthly* FRED series forward-filled to the daily panel and repeated once per ticker, so a single monthly observation entered the PSI histogram ~210 times. The R1 baseline held only 33 unique values over 13,267 rows, collapsing four of the ten decile breakpoints onto one value. PSI is now computed at the series' native monthly frequency.

**2. Look-ahead contamination of the R1 baseline.** `BOTZ` was launched 2016-09-13; the `dropna()` in `fetch_macro_variables` therefore truncated `macro.parquet` to that date, and the ungrouped `ffill()` in `build_master_dataset` back-filled 2014-01 → 2016-09 with the *previous ticker's last row*. A **2026** value (3.64) was thus present in the 2014 baseline for 5,432 rows (41% of R1, 8 tickers).

**This affects every macro column, not only `fed_funds`.** Any result that reads a macro feature before 2016-09-13 — including the SHAP regime trajectory and the per-regime RMSE table in `README.md` — is built in part on that block. The other features have not yet been re-examined; treat R1-conditional results as provisional.

**Corrected values:** R2 10.58, R3 8.09, R4 15.17. The R4 figure *rose*: the leaked value (3.64) shared the top bin with the entire R4 sample and masked the true separation, which is complete (KS 1.000).

**Withdrawn claim.** "`fed_funds` is the most drifted input by far" is withdrawn. `drift_pipeline.main()` scored only three features (`sentiment_score`, `fed_funds`, `vix`), one of which is itself a 0-fill artifact, so no ranking over the feature set was ever computed. Under one identical treatment, `soxx`, `botz` and `treasury_10y` all drift more than `fed_funds` in R4.

**3. PSI is unsuitable for this series regardless of binning.** R1 and R4 fed funds have disjoint supports, and `compute_psi` floors empty bins at `1e-6`, so the value scales with log(sample size) instead of with the size of the move. `fed_funds` drift should be read from the KS statistic (1.000, complete separation) and from the levels themselves. Ranking features by PSI is only valid among features whose supports overlap the baseline.

Full working: `results/fed_funds_psi_fix_2026-08.md`, reproducible with `python fed_funds_psi_fix.py`.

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

## 6. Walk-forward step widened for compute

The walk-forward step is 63 trading days (one quarter), widened from the original 21 to cut iterations 3×. This is a compute compromise, not a methodological optimum: drift onsets can be detected up to one quarter late, and rolling-RMSE granularity is correspondingly coarser.

## Additional caveats

- RMSE is reported in **price units pooled across tickers**, so high-priced names dominate the level; compare across regimes within a model, not across models' absolute skill on individual names.
- LSTM RMSE (77.9 → 350.4 across regimes) is uncompetitive here — likely under-tuned for this data size rather than evidence against deep models in general.
