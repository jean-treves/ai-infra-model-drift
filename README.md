# ai-infra-model-drift

**When does a forecasting model stop being trustworthy?** A walk-forward, multi-model, multi-detector drift monitor over 10 AI-infrastructure and semiconductor equities, 2014–2026, across four macro regimes.

![Universe, forecast error and drift alarms across four regimes](figures/fig0_hero.png)

---

## Three findings

**1 · Every model degrades ~4× from the calm baseline to the AI boom.** SARIMAX stays the most robust (RMSE 10.0 → 40.2) and beats a fully-tuned XGBoost everywhere except the rate-hike regime. A 100-trial-per-window hyperparameter search does not rescue the tree model, and the LSTM, even after the 2026-10-06 fix below, is never competitive.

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

Before the fix the LSTM row read 64.8 / 170.6 / 172.1 / 294.7. SARIMAX moved slightly (R1 9.9 → 10.0, R2 23.5 → 25.0, R4 40.3 → 40.2; one more Page-Hinkley alarm in R4), most likely because scipy went from 1.15.3, which no longer loads under macOS 27, to 1.18.1, whose optimiser can converge differently on some windows. Within one environment two passes stay bit-identical. Against a random walk anchored at each block's start (log error, Diebold–Mariano with the Harvey–Leybourne–Newbold correction, h = 63), SARIMAX wins on 7 of 10 tickers, XGBoost on 3, and the LSTM loses on 9.

Page-Hinkley alarms on standardised residuals, an independent sequential detector:

| Model | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| SARIMAX | 33 | 71 | 81 | **134** |
| XGBoost | 31 | 66 | 75 | **134** |
| LSTM | 25 | 52 | 65 | **112** |

`fed_funds` separates completely from its baseline (KS = 1.000): the effective rate moved from [0.07, 2.42] in 2014–19 to [3.64, 5.33] in 2024–26, with no overlap. Its PSI, computed at the series' native monthly frequency, is 10.6 / 8.1 / 15.2 across R2 / R3 / R4.

📄 **[Full written report (PDF)](docs/drift-report.pdf)**: problem framing, literature, formulas, results, limitations. It predates the 2026-10-06 rerun, so its LSTM figures are the pre-fix ones.

## Run it

```bash
pip install -r requirements.txt
python drift_pipeline.py    # full pipeline: fetch → models → drift → figures (~4h20)
python make_figures.py      # presentation figures
```

The full run is long because the walk-forward runs 100 Optuna trials per window — a convergence study on 8 representative windows found no plateau before 50 (median gain 8.0% RMSE from 10 to 100 trials). Optional `.env`: `EDGAR_USER_AGENT="name email"` (SEC requires an identifying User-Agent).

Outputs land in `output/` (gitignored); curated copies are committed under `results/` and `figures/`. **SHAP figures come from `drift_pipeline.py`** — `run_shap_and_viz.py` carries a second, non-identical implementation whose numbers are not interchangeable.

## Limitations

See **[LIMITATIONS.md](LIMITATIONS.md)** — six documented, ordered by impact. The two that most constrain interpretation:

- **Regime dates are hand-set**, not estimated. A Bayesian hierarchical changepoint extension, estimating break dates with posterior uncertainty, is the planned successor.
- **`sentiment_score` and `surprise_eps` results are fill-scheme artifacts**, not findings: quarterly events 0-filled to a daily panel.
