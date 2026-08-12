# Proposed correction — `fed_funds` PSI binning

> **STATUS: FOR REVIEW — NOT APPLIED.** Nothing in `README.md` or `LIMITATIONS.md`
> has been modified. Sections 6 and 7 below contain the proposed replacement text.
> `results/drift_metrics.csv` is untouched.

**Generated:** 2026-08-12 13:47:01
**Scope:** `fed_funds` only. No other feature was corrected, no source data changed,
`drift_pipeline.compute_psi` and `ks_test` reused unmodified.

---

## 1. Reproducibility of the published numbers

The published PSI (18.3 / 12.4) comes from a **versioned script**, not a notebook:
`drift_pipeline.main()` → `drift_panel_by_regime()` → `output/drift_metrics.csv`,
copied to `results/drift_metrics.csv`. There are no notebooks in the repo.

Re-running `drift_panel_by_regime(master, 'fed_funds')` on `cache/master_dataset.parquet`
reproduces the published values **bit-for-bit** (18.288750670883413 and
12.44202644435412). It needs no model refit and takes under a second, so both figures
can be regenerated directly — the full ~45 min pipeline is not required.

*Note for later (out of scope here):* `drift_panel_by_regime` exists in two copies,
in `drift_pipeline.py:1323` and `run_shap_and_viz.py:219`. Any fix must be applied to
both, or the duplicate removed.

## 2. Source frequency of every macro / fundamental feature (scan only, nothing corrected)

Frequency inferred from the median number of trading days between two *changes* of
value in the daily panel.

| feature | source | n_days | n_unique | n_changes | median_gap_days | inferred_frequency | binning_ok_at_daily |
|---|---|---|---|---|---|---|---|
| fed_funds | FRED FEDFUNDS | 3100 | 65 | 78 | 21.0 | monthly | NO — repeated values |
| treasury_10y | FRED DGS10 | 3100 | 412 | 2191 | 1.0 | daily | yes |
| yield_curve | FRED T10Y2Y | 3100 | 259 | 2043 | 1.0 | daily | yes |
| baa_spread | FRED BAA10Y | 3100 | 193 | 1950 | 1.0 | daily | yes |
| vix | yfinance ^VIX | 3100 | 1402 | 2411 | 1.0 | daily | yes |
| dxy | yfinance DX-Y.NYB | 3100 | 1320 | 2394 | 1.0 | daily | yes |
| soxx | yfinance SOXX | 3100 | 2397 | 2415 | 1.0 | daily | yes |
| botz | yfinance BOTZ | 3100 | 2108 | 2386 | 1.0 | daily | yes |
| surprise_eps | yfinance earnings | 252 | 3 | 3 | 64.0 | quarterly | NO — repeated values |

**`fed_funds` is the only macro feature whose source frequency is mismatched and
undocumented.** Two others are lower-frequency but are *already* disclosed in
`LIMITATIONS.md` as 0-fill artifacts: `surprise_eps` and `sentiment_score`
(quarterly). The six remaining macro/market series are genuinely daily and their
daily binning is correct. **None of them were modified.**

## 3. What the published number is actually made of

Decomposing the published R1→R4 PSI bin by bin (this replicates `compute_psi`
internals exactly):

| bin | n_expected | n_actual | contribution | note |
|---|---|---|---|---|
| [-inf, 0.9) | 1251 | 0 | 1.898 | empty actual → floor term |
| [0.9, 1.16) | 1125 | 0 | 1.698 | empty actual → floor term |
| [1.16, 1.69) | 1535 | 0 | 2.352 | empty actual → floor term |
| [1.69, 1.95) | 1224 | 0 | 1.855 | empty actual → floor term |
| [1.95, 2.39) | 1440 | 0 | 2.2 | empty actual → floor term |
| [2.39, 3.64) | 1260 | 0 | 1.912 | empty actual → floor term |
| [3.64, 3.64) | 0 | 0 | 0.0 | degenerate bin |
| [3.64, 3.64) | 0 | 0 | 0.0 | degenerate bin |
| [3.64, 3.64) | 0 | 0 | 0.0 | degenerate bin |
| [3.64, inf) | 5432 | 5840 | 0.527 |  |

Two separate defects are visible.

### 3a. The binning defect (the one this task targets)

`fed_funds` changes ~once every 21 trading days but contributes ~21 identical values
per month to the histogram, then again ×10 for the ten tickers. The R1 baseline holds
**33 unique values across 13,267 rows**. Because
one value alone carries >10% of the mass, four of the ten decile breakpoints collapse
onto the same number, producing structurally degenerate bins.

### 3b. A forward-fill contamination in the R1 baseline (found during the scan)

This was not the expected cause and it is larger than the binning effect, so it is
reported rather than fixed silently:

- `BOTZ` (Global X Robotics ETF) was launched **2016-09-13**. In
  `fetch_macro_variables`, `pd.concat(...).ffill().dropna()` drops every row before the
  newest series begins, so **`cache/macro.parquet` starts 2016-09-13**
  — 2014-01 → 2016-09 of *all* macro columns is lost.
- In `build_master_dataset`, the left-merge leaves those dates NaN, and
  `df.sort_values(['ticker','date'])` followed by `df[macro_cols].ffill()` fills them
  **without grouping by ticker**. Each ticker's 2014 rows therefore inherit the
  *previous ticker's last row* — a **2026** value.
- Result: `fed_funds` = **3.64** (its 2026-04 level) is stamped on
  every date from 2014-01-02 to 2016-09-12 for
  **8 tickers** (ASML, CIEN, EQIX, LRCX, MU, NVDA, TSM, WDC),
  i.e. **5,432 rows = 41% of the R1
  baseline**. `AMAT` sorts first and has no predecessor, so its early rows stayed NaN
  and were dropped — which is why AMAT's history starts in 2016 while the others
  start in 2014.

That contaminated 41–45% block is what pins four breakpoints to
3.64 and inflates the published PSI. **It is look-ahead
contamination: a 2026 rate is present in the 2014 baseline.**

## 4. Corrected PSI — old vs new

| stage | R2 | R3 | R4 | n_baseline |
|---|---|---|---|---|
| L0 — published (daily panel, pooled) | 18.29 | 3.74 | 12.44 | 13267 |
| L1 — one row per date (no ticker dup) | 16.46 | 3.37 | 10.24 | 1510 |
| L2 — one point per month (binning fix) | 13.97 | 1.63 | 8.42 | 72 |
| L3 — monthly + uncontaminated baseline | 10.58 | 8.09 | 15.17 | 72 |

Reading the ladder — the two corrections push in **opposite** directions, which is why
the published figure was wrong in a way that no single adjustment would reveal:

- **L0→L1** (drop the 10× ticker duplication) and **L1→L2** (bin at the native monthly
  frequency) both *lower* PSI: 18.3 → 14.0 in R2 and
  12.4 → 8.4 in R4. This is the inflation the task set out to remove.
- **L2→L3** (remove the contaminated baseline) *raises* R3 and R4 sharply
  (8.4 → 15.2 in R4) while lowering R2. The leaked
  3.64 block sat in the same top bin as the entire R4 sample, so it
  was hiding a separation that is in fact total.

Net effect: R2 falls by 42%, R4 **rises** by
22%, and R3 more than doubles.

Full detail, all levels and regimes:

| level | regime | bins | psi | ks_stat | ks_p | n_baseline | n_actual |
|---|---|---|---|---|---|---|---|
| L0_published | R2_covid_zirp | 10 | 18.289 | 0.877 | 0.00e+00 | 13267 | 5050 |
| L0_published | R3_rate_hikes | 10 | 3.740 | 0.583 | 0.00e+00 | 13267 | 5010 |
| L0_published | R4_ai_boom | 10 | 12.442 | 0.860 | 0.00e+00 | 13267 | 5840 |
| L1_dedup | R2_covid_zirp | 10 | 16.455 | 0.877 | 5.64e-312 | 1510 | 505 |
| L1_dedup | R3_rate_hikes | 10 | 3.369 | 0.583 | 1.05e-119 | 1510 | 501 |
| L1_dedup | R4_ai_boom | 10 | 10.243 | 0.860 | 4.10e-322 | 1510 | 584 |
| L2_monthly | R2_covid_zirp | 10 | 13.974 | 0.875 | 5.64e-15 | 72 | 24 |
| L2_monthly | R3_rate_hikes | 10 | 1.628 | 0.583 | 3.90e-06 | 72 | 24 |
| L2_monthly | R4_ai_boom | 10 | 8.417 | 0.857 | 4.76e-16 | 72 | 28 |
| L3_monthly_clean | R2_covid_zirp | 10 | 10.578 | 0.722 | 1.45e-09 | 72 | 24 |
| L3_monthly_clean | R3_rate_hikes | 10 | 8.086 | 0.667 | 4.64e-08 | 72 | 24 |
| L3_monthly_clean | R4_ai_boom | 10 | 15.174 | 1.000 | 4.00e-25 | 72 | 28 |

Bin-count sensitivity at the corrected level (5 bins instead of 10, since 72 monthly
baseline points support fewer bins):

| level | regime | bins | psi | ks_stat | ks_p | n_baseline | n_actual |
|---|---|---|---|---|---|---|---|
| L3_monthly_clean | R2_covid_zirp | 5 | 7.573 | 0.722 | 1.45e-09 | 72 | 24 |
| L3_monthly_clean | R3_rate_hikes | 5 | 1.150 | 0.667 | 4.64e-08 | 72 | 24 |
| L3_monthly_clean | R4_ai_boom | 5 | 13.535 | 1.000 | 4.00e-25 | 72 | 28 |

Corrected bin decomposition for R1→R4:

| bin | n_expected | n_actual | contribution | note |
|---|---|---|---|---|
| [-inf, 0.09) | 3 | 0 | 0.582 | empty actual → floor term |
| [0.09, 0.12) | 11 | 0 | 2.333 | empty actual → floor term |
| [0.12, 0.14) | 7 | 0 | 1.441 | empty actual → floor term |
| [0.14, 0.38) | 7 | 0 | 1.441 | empty actual → floor term |
| [0.38, 0.595) | 8 | 0 | 1.661 | empty actual → floor term |
| [0.595, 1.15) | 6 | 0 | 1.222 | empty actual → floor term |
| [1.15, 1.48) | 8 | 0 | 1.661 | empty actual → floor term |
| [1.48, 1.89) | 7 | 0 | 1.441 | empty actual → floor term |
| [1.89, 2.26) | 7 | 0 | 1.441 | empty actual → floor term |
| [2.26, inf) | 8 | 28 | 1.953 |  |

## 5. Does Key Result #1 still hold?

**No. It fails on three independent counts.**

Corrected: **R2 10.58**, **R3 8.09**, **R4 15.17**
(was 18.29 / 3.74 / 12.44). Note the R4 figure went **up**, not down: the contaminated
block sat at 3.64, which fell inside the same top bin as the whole
R4 sample and so *masked* the true R1↔R4 separation. The regime ranking flips from
published **R2 > R4 > R3** to corrected **R4 > R2 > R3**, and KS for R1→R4 rises from
0.860 to **1.000** (complete separation).

### 5a. `fed_funds` is not the most drifted feature

The published claim is "`fed_funds` is the most drifted input **by far** […] `vix`
follows at 3.2–4.5". Recomputing **every** macro feature under one identical treatment
(de-duplicated daily grid, same bins, same baseline — i.e. on exactly the data the
README used):

| feature | psi_R2 | psi_R4 | ks_R4 | supports_overlap_R4 |
|---|---|---|---|---|
| soxx | 17.0 | 13.94 | 0.55 | yes |
| botz | 3.73 | 13.1 | 0.542 | yes |
| treasury_10y | 18.68 | 10.98 | 0.55 | yes |
| fed_funds | 16.46 | 10.24 | 0.86 | no |
| baa_spread | 1.48 | 7.58 | 0.576 | yes |
| dxy | 2.31 | 5.89 | 0.738 | yes |
| vix | 4.51 | 3.36 | 0.339 | yes |
| yield_curve | 1.03 | 2.61 | 0.366 | yes |

`fed_funds` ranks **4 of 8** in R4 and 3 of 8 in R2.
`soxx`, `botz` and `treasury_10y` all drift more. "`vix` follows" is also wrong — `vix`
is second-to-*last*.

### 5b. The comparison was never made

`drift_pipeline.main()` only ever computes drift for **three** features:

```python
for feat in ['sentiment_score', 'fed_funds', 'vix']:
```

`soxx`, `botz`, `treasury_10y`, `baa_spread`, `dxy` and `yield_curve` were never
scored. Of the three that were, `sentiment_score` is documented in `LIMITATIONS.md` as
a 0-fill artifact. So "the most drifted input by far" was a ranking over a field of
two, presented as a ranking over the whole feature set.

### 5c. PSI cannot rank these features against each other anyway

Even setting the ranking aside, **PSI is the wrong metric for this series**, at any
binning:

- R1 fed funds sits in [0.07, 2.42] and R4 in
  [3.64, 5.33] — **the supports are disjoint**. Every
  baseline bin is empty in R4.
- When a bin has expected mass and zero actual mass, `compute_psi` substitutes a
  count of `1e-6`, so that bin contributes `e·log(e·n_actual/1e-6)`. The result
  scales with **log(n_actual)** and with an arbitrary floor constant — not with the
  size of the move. Thinning the *same* distributions changes PSI substantially:

| keep_every_nth | n_baseline | n_actual | psi |
|---|---|---|---|
| 1 | 1510 | 584 | 10.243 |
| 5 | 302 | 117 | 9.344 |
| 21 | 72 | 28 | 8.417 |
| 63 | 24 | 10 | 7.88 |

  A distribution-shift metric should be roughly invariant under that operation.
- So "PSI 12.4" never meant "12.4 units of drift". It meant "the policy rate left the
  range it occupied in the baseline", which the KS statistic already states in a
  bounded, sample-size-robust way (KS = 1.000, i.e. complete separation).

**Recommended framing:** report `fed_funds` drift as *complete separation of supports*
(KS = 1.000) plus the plain economic fact — the effective rate went from a
[0.07, 2.42] range in 2014-2019 to
[3.64, 5.33] in 2024-2026 — and stop ranking features by a
PSI that is unbounded and n-dependent whenever supports separate. `vix` (PSI 3.2–4.5,
overlapping supports) is the feature for which PSI is actually meaningful, which makes
the current "fed_funds is the most drifted by far" claim an artifact of comparing a
bounded case against an unbounded one.

---

## 6. Proposed `README.md` change — NOT APPLIED

Current text (Key results, first paragraph):

> **Feature drift (PSI vs. R1 baseline).** `fed_funds` is the most drifted input by far
> — PSI 18.3 in R2 and 12.4 in R4 (PSI > 0.25 already means "significant"). `vix`
> follows at 3.2–4.5 across regimes.

Proposed replacement:

> **Feature drift vs. R1 baseline.** `fed_funds` separates **completely** from its
> baseline distribution — KS = 1.000 for R1→R4, with no overlap at all: the effective
> rate moved from [0.07, 2.42] in 2014-2019 to
> [3.64, 5.33] in 2024-2026. Its PSI, computed at the
> series' native **monthly** frequency, is 10.6 (R2), 8.1 (R3) and
> 15.2 (R4).
>
> These PSI values are **not** used to rank features against each other. Where two
> distributions have disjoint supports, PSI is unbounded and grows with sample size
> (see `LIMITATIONS.md`), so it is not comparable across features measured at
> different frequencies. Under a single identical treatment, `soxx` (13.9),
> `botz` (13.1) and `treasury_10y` (11.0) all score above `fed_funds`
> (10.2) in R4; `vix` scores 3.4. KS, being bounded, is the
> primary read for `fed_funds`.
>
> *Methodology note.* `fed_funds` is a monthly FRED series (FEDFUNDS) forward-filled
> onto a daily panel. Binning it daily counts each monthly observation ~21 times and
> weights bins by calendar length rather than by information, so its PSI is computed
> on one observation per month. See `LIMITATIONS.md`.

## 7. Proposed `LIMITATIONS.md` addition — NOT APPLIED

> ### Correction (2026-08-12) — `fed_funds` PSI binning and R1 baseline contamination
>
> An earlier version of this README reported `fed_funds` PSI as **18.3 (R2)** and
> **12.4 (R4)**, and described it as "the most drifted input by far". Two defects
> inflated those figures.
>
> **1. Frequency mismatch in the binning.** `fed_funds` is a *monthly* FRED series
> forward-filled to the daily panel and repeated once per ticker, so a single monthly
> observation entered the PSI histogram ~210 times. The R1 baseline held only
> 33 unique values over 13,267 rows, collapsing
> four of the ten decile breakpoints onto one value. PSI is now computed at the
> series' native monthly frequency.
>
> **2. Look-ahead contamination of the R1 baseline.** `BOTZ` was launched
> 2016-09-13; the `dropna()` in `fetch_macro_variables` therefore
> truncated `macro.parquet` to that date, and the ungrouped `ffill()` in
> `build_master_dataset` back-filled 2014-01 → 2016-09 with the *previous ticker's
> last row*. A **2026** value (3.64) was thus present in the 2014
> baseline for 5,432 rows
> (41% of R1, 8 tickers).
> **This affects every macro column, not only `fed_funds`** — the other features have
> not yet been re-examined.
>
> **Corrected values:** R2 10.58, R3 8.09, R4 15.17. The R4
> figure *rose*: the leaked value (3.64) shared the top bin with
> the entire R4 sample and masked the true separation, which is complete (KS 1.000).
>
> **Withdrawn claim.** "`fed_funds` is the most drifted input by far" is withdrawn.
> `drift_pipeline.main()` scored only three features
> (`sentiment_score`, `fed_funds`, `vix`), one of which is itself a 0-fill artifact,
> so no ranking over the feature set was ever computed. Under one identical
> treatment, `soxx`, `botz` and `treasury_10y` all drift more than `fed_funds` in R4.
>
> **3. PSI is unsuitable for this series regardless of binning.** R1 and R4 fed funds
> have disjoint supports, and `compute_psi` floors empty bins at `1e-6`, so the value
> scales with log(sample size) instead of with the size of the move. `fed_funds`
> drift should be read from the KS statistic (1.000, complete separation) and from
> the levels themselves. Ranking features by PSI is only valid among features whose
> supports overlap the baseline.

---

## 8. Open items — reported, deliberately not acted on

1. **The ffill contamination affects all eight macro columns**, not just `fed_funds`.
   Every published PSI, SHAP value and model result that reads a macro feature before
   2016-09-13 is built on the leaked block. Out of scope here.
2. **`macro.parquet` loses 2014-01 → 2016-09 entirely** because one ETF (`BOTZ`) did
   not exist yet. Dropping ~2.5 years of macro history to accommodate one feature is a
   design choice worth revisiting; `dropna(subset=...)` per column, or dropping `botz`
   before the `dropna`, would preserve it.
3. **`drift_panel_by_regime` is duplicated** in `drift_pipeline.py:1323` and
   `run_shap_and_viz.py:219`.
4. `surprise_eps` and `sentiment_score` are quarterly and already disclosed as 0-fill
   artifacts; the same frequency-aware binning argument applies to them.

## 9. Reproduce

```bash
python fed_funds_psi_fix.py
```

Reads `cache/master_dataset.parquet` and `cache/macro.parquet` (read-only), fetches
FEDFUNDS from FRED into `cache/fedfunds_fred_clean_2026-08.parquet`, writes this file
and `output/fed_funds_psi_fix.log`. Modifies nothing else.
