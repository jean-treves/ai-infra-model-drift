# ai-infra-model-drift

**When does a forecasting model stop being trustworthy?** A walk-forward, multi-model, multi-detector drift monitor over 10 AI-infrastructure and semiconductor equities, 2014–2026, across four macro regimes.

![Universe, forecast error and drift alarms across four regimes](figures/fig0_hero.png)

---

## Three findings

**1 · Every model degrades ~4× from the calm baseline to the AI boom.** SARIMAX stays the most robust (RMSE 10.0 → 40.2) and beats a fully-tuned XGBoost everywhere except the rate-hike regime. A 100-trial-per-window hyperparameter search does not rescue the tree model, and the LSTM, even after the 2026-10-06 fix below, is never competitive: it loses to a naive random walk on 9 of 10 tickers ([out-of-sample check](#out-of-sample-check-random-walk-benchmark-and-post-sample-drift)).

**2 · Sector beta dominates every regime, but it does not simply grow.** Mean |SHAP| of the SOXX index peaks under **COVID/ZIRP (22.5)**, collapses during the rate hikes (6.5), and only partly recovers in the AI boom (18.2). The tidy story — beta rising monotonically into an AI-driven market — is not what the data says.

**3 · The most-drifted macro inputs are not rankable by PSI.** In R4 the top four (`soxx` 18.2, `botz` 18.1, `treasury_10y` 18.1, `fed_funds` 17.9) are statistically indistinguishable, and three of them have **disjoint supports** — the regime where PSI is driven by its own empty-bin floor rather than by the size of the move. The bounded KS statistic is the honest read.

![Feature drift](figures/fig7_drift_panel.png)

## How this repo treats its own results

**Auditing the pipeline is part of the deliverable, not an afterthought.** Two headline claims from an earlier version of this README were tested against a corrected dataset and **withdrawn**: `fed_funds` as "the most drifted input by far", and a monotonic SHAP trajectory. Both were artifacts of a look-ahead contamination — an ungrouped forward-fill that stamped a 2026 macro value onto 2014–2016 dates, 41% of the baseline regime — which also made the SHAP explainer degenerate and silently swap in a different importance metric for 8 of 10 tickers.

The contamination is fixed, every result here is regenerated from the corrected panel, and the audit trail is kept rather than erased. A result that survives an attempt to break it is worth more than one that was never tested.

![Before and after the contamination fix](figures/fig6_correction.png)

Verified like-for-like: running the *same* code over both panels leaves R2, R3 and R4 bit-identical and moves only R1 — which is how we know the leak was confined to the baseline. Full audit in **[LIMITATIONS.md](LIMITATIONS.md) §1**.

## Method

| | |
|---|---|
| **Universe** | NVDA, MU, WDC, LRCX, ASML, AMAT, VRT, EQIX, CIEN, TSM |
| **Regimes** (hand-set) | R1 baseline 2014–19 · R2 COVID/ZIRP 2020–21 · R3 rate hikes 2022–23 · R4 AI boom 2024–26 |
| **Models** | SARIMAX · XGBoost (Optuna, 100 trials/window) · LSTM (PyTorch, MPS) |
| **Validation** | Walk-forward, 252-day window, 63-day step, grid anchored on dates |
| **Features** | FRED macro (fed funds, 10Y, yield curve, BAA spread) · market (VIX, DXY, SOXX, BOTZ) · FinBERT sentiment on SEC EDGAR 8-K · EPS surprise |
| **Drift detection** | PSI · Kolmogorov–Smirnov · Page-Hinkley on residuals · rolling RMSE (90d) |
| **Explainability** | SHAP, per ticker × regime |
| **Forecast evaluation** | Anchored random walk benchmark · Diebold–Mariano with the Harvey–Leybourne–Newbold correction · Brown–Durbin–Evans CUSUM |
| **Post-sample drift** | KS and PSI on daily log returns after the sample, PSI tested against its χ² null (Yurdakul 2018) |

**Reproducible by construction.** `CFG.seed = 42` seeds Optuna's sampler, XGBoost, torch and the LSTM's warm start; the walk-forward grid is anchored on calendar dates rather than row positions, so it cannot shift when a ticker's history changes length. Two identical passes reproduce every prediction bit-for-bit (verified: max |Δ| = 0 across all three models).

## Results

Per-regime RMSE, price units, pooled across tickers — comparable across regimes within a model:

| Model | R1 baseline | R2 COVID/ZIRP | R3 rate hikes | R4 AI boom |
|---|---|---|---|---|
| SARIMAX | **10.0** | **25.0** | 25.1 | **40.2** |
| XGBoost | 13.7 | 26.8 | **21.7** | 55.1 |
| LSTM | 22.1 | 54.7 | 42.0 | 96.3 |

**Rerun of 2026-10-06 (LSTM fix).** Two bugs made the LSTM look about 3× worse than it is:
- `predict()` zero-padded its first `lstm_seq_len` = 10 outputs, and the walk-forward saved those zeros as forecasts: 0.0 at horizons 1–10 of every 63-day block, 340 rows per ticker (260 for VRT, which listed later). The training window's last rows now give those days their context.
- `fit_incremental` kept the scalers of the first window (2016–17), so later prices sat far out of range (NVDA ~5 → ~190 USD). They are now re-fitted on each window, like the other models.

Before the fix the LSTM row read 64.8 / 170.6 / 172.1 / 294.7. SARIMAX moved slightly (R1 9.9 → 10.0, R2 23.5 → 25.0, R4 40.3 → 40.2; one more Page-Hinkley alarm in R4), most likely because scipy went from 1.15.3, which no longer loads under macOS 27, to 1.18.1, whose optimiser can converge differently on some windows. Within one environment two passes stay bit-identical. How the rerun compares with a naive benchmark is in the [out-of-sample check](#out-of-sample-check-random-walk-benchmark-and-post-sample-drift) below.

Page-Hinkley alarms on standardised residuals, an independent sequential detector:

| Model | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| SARIMAX | 33 | 71 | 81 | **134** |
| XGBoost | 31 | 66 | 75 | **134** |
| LSTM | 25 | 52 | 65 | **112** |

`fed_funds` separates completely from its baseline (KS = 1.000): the effective rate moved from [0.07, 2.42] in 2014–19 to [3.64, 5.33] in 2024–26, with no overlap. Its PSI, computed at the series' native monthly frequency, is 10.6 / 8.1 / 15.2 across R2 / R3 / R4.

📄 **[Full written report (PDF)](docs/drift-report.pdf)**: problem framing, literature, formulas, results, limitations. It predates the 2026-10-06 rerun, so its LSTM figures are the pre-fix ones, and it cites Araci (2019) for FinBERT while the pipeline loads `yiyanghkust/finbert-tone` (Huang, Wang & Yang 2023).

## Out-of-sample check: random walk benchmark and post-sample drift

**Do the forecasts beat doing nothing, and has the market moved since the sample ended?** Two questions, answered on the 2026-10-06 predictions without refitting any model ([report](results/refine_2026-10-06.md), [script](analysis/refine_2026-10-06.py)).

**Benchmark.** Each 63-day block is forecast from an anchor, so the fair naive forecast is a random walk anchored there: the last actual price of the previous block, carried flat. Errors are in logs, e = log(predicted / actual), from 2017-10-03 to 2026-04-13 (2,079 rows per pair, 1,575 for VRT; each series' first block has no anchor and is dropped). Equal accuracy is tested with Diebold & Mariano (1995) on the squared-error differential, with the small-sample correction of Harvey, Leybourne & Newbold (1997), h = 63, Student t with n − 1 degrees of freedom, and Bartlett weights (Newey & West 1987) when the rectangular long-run variance is not positive.

| Model | Beats the random walk (DM < 0, p < 0.05) | Worse than it (DM > 0, p < 0.05) | log-RMSE at h = 1 / 5 / 21 / 63 days |
|---|---|---|---|
| SARIMAX | **7 / 10** (AMAT, ASML, LRCX, MU, NVDA, TSM, WDC) | 0 | **0.018 / 0.037 / 0.085 / 0.188** |
| XGBoost | 3 / 10 (AMAT, ASML, LRCX) | 0 | 0.041 / 0.066 / 0.122 / 0.231 |
| LSTM | 0 / 10 | **9 / 10** (all but MU) | 0.215 / 0.230 / 0.245 / 0.349 |
| *Anchored random walk* | | | *0.033 / 0.062 / 0.131 / 0.256* |

Read with one caveat first: **the exogenous inputs were realised**, not forecast. SARIMAX and XGBoost condition on the actual path of SOXX, VIX and rates over the block (`predict(test[features])`), so part of their edge is knowing the sector's move in advance; these are conditional forecasts, not ex-ante ones, and forecast accuracy is not trading performance (Hua et al. 2026). Within that frame: XGBoost is worse than the random walk at one day (0.041 vs 0.033) and only catches up at longer horizons, and the LSTM's one-day error is 6.6× the random walk's: it has not learned that tomorrow's price is close to today's, which is what predicting the deviation from the last price would build in.

**Stability of the errors.** A CUSUM test on each pair's log errors (Brown, Durbin & Evans 1975, 5% bounds) leaves its bounds for all 30 ticker × model pairs, first between 2018 and 2022: the mean forecast error is not constant over the sample, consistent with the regime breaks above.

**Post-sample drift.** Prices refreshed to the last closed session (2026-10-05; a bar of a session still open is dropped) give 121 daily log returns after the sample, compared with the last 252 returns of the training window. PSI uses ten bins at the reference deciles (Siddiqi 2006), and its 5% null threshold, 0.207 here, follows from n·m/(n+m)·PSI ~ χ²(9) (Yurdakul 2018).

| Ticker | PSI | KS p-value | Annualised vol, after / before |
|---|---|---|---|
| WDC | **0.355** | **0.046** | 83% / 61% (×1.36) |
| AMAT | **0.260** | 0.122 | 69% / 46% (×1.49) |
| CIEN | 0.248 | **0.012** | 74% / 62% (×1.20) |
| LRCX | 0.235 | 0.110 | 71% / 49% (×1.45) |
| MU | 0.201 | 0.214 | 91% / 59% (×1.54) |
| ASML | 0.184 | 0.129 | 50% / 39% (×1.28) |
| NVDA | 0.155 | 0.258 | 39% / 35% (×1.11) |
| VRT | 0.114 | 0.293 | 68% / 57% (×1.19) |
| EQIX | 0.078 | 0.411 | 24% / 26% (×0.92) |
| TSM | 0.042 | 0.811 | 42% / 35% (×1.20) |

Two names drift past the usual 0.25 PSI cut (WDC, AMAT); four pass the 5% noise threshold (add CIEN and LRCX, with MU just under at 0.201). The common thread is volatility: memory and equipment names trade 36–54% more volatile than in the year before, while EQIX, the data-centre REIT, is the only name calmer than before.

**How this section was produced.** The analysis script was written by an LLM agent in a sandbox, under a read-only contract (`tests/contract/`, 13 known-answer tests): Diebold–Mariano, PSI and CUSUM on synthetic inputs, every number of the benchmark table pinned to independently computed references (tied to the predictions' sha256), refusals of malformed input, and a report whose five conclusion lines must match its own tables. The agent's work was accepted only once the contract passed, then reviewed for evidence integrity before the merge; two defects the review found (a weakened sample-size guard in Diebold–Mariano and a missing Bartlett fallback) were fixed afterwards and are covered by tests.

## Run it

```bash
pip install -r requirements.txt
python drift_pipeline.py    # full pipeline: fetch → models → drift → figures (~4h20)
python make_figures.py      # presentation figures
```

For the out-of-sample check, refresh the prices, run the analysis, then its contract:

```bash
python -I scripts/refresh_prices.py
python -I analysis/refine_2026-10-06.py
REFINE_DATE=2026-10-06 python -I -m pytest -q --noconftest -c tests/contract/pytest.ini tests/contract
```

The full run is long because the walk-forward runs 100 Optuna trials per window — a convergence study on 8 representative windows found no plateau before 50 (median gain 8.0% RMSE from 10 to 100 trials). Optional `.env`: `EDGAR_USER_AGENT="name email"` (SEC requires an identifying User-Agent).

Outputs land in `output/` (gitignored); curated copies are committed under `results/` and `figures/`. **SHAP figures come from `drift_pipeline.py`** — `run_shap_and_viz.py` carries a second, non-identical implementation whose numbers are not interchangeable.

## Limitations

See **[LIMITATIONS.md](LIMITATIONS.md)** — six documented, ordered by impact. The two that most constrain interpretation:

- **Regime dates are hand-set**, not estimated. A Bayesian hierarchical changepoint extension, estimating break dates with posterior uncertainty, is the planned successor.
- **`sentiment_score` and `surprise_eps` results are fill-scheme artifacts**, not findings: quarterly events 0-filled to a daily panel.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD 2019*, 2623–2631.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
- Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for testing the constancy of regression relationships over time. *Journal of the Royal Statistical Society: Series B*, 37(2), 149–192.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*, 785–794.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), article 44.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
- Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika*, 58(3), 509–523.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Hua, F., Yang, H., Hao, X., Zhang, H., Cao, B., Qi, Y., Li, J., & Guo, J. (2026). Agentic quantitative trading: A survey of workflows, systems, and evaluation. arXiv:2608.31041.
- Huang, A. H., Wang, H., & Yang, Y. (2023). FinBERT: A large language model for extracting information from financial text. *Contemporary Accounting Research*, 40(2), 806–841.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*, 4765–4774.
- Massey, F. J. (1951). The Kolmogorov–Smirnov test for goodness of fit. *Journal of the American Statistical Association*, 46(253), 68–78.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Yurdakul, B. (2018). *Statistical Properties of Population Stability Index* (Doctoral dissertation No. 3208). Western Michigan University.
