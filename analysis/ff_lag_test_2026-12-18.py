"""1-month publication lag on FEDFUNDS: effect on a walk-forward boosting error and on PSI.

Date: 2026-12-18. Run: uv run --with scikit-learn --with pandas --with numpy --with pyarrow python analysis/ff_lag_test_2026-12-18.py

Read-only proxy of drift_pipeline.py (its deps are not installed in the project venv): same cached
panel, same features, same 252-day window / 63-day step, same strictly-backward train/test split,
sklearn GradientBoosting instead of XGBoost+Optuna. A = fed_funds as stamped, B = previous month.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent / "cache"
WINDOW, STEP = 252, 63
REGIMES = {"R1": ("2014-01-01", "2019-12-31"), "R2": ("2020-01-01", "2021-12-31"),
           "R3": ("2022-01-01", "2023-12-31"), "R4": ("2024-01-01", "2026-05-01")}
FEATS = ["fed_funds", "treasury_10y", "yield_curve", "baa_spread", "vix", "dxy", "soxx", "botz",
         "surprise_eps", "sentiment_score"]

m = pd.read_parquet(ROOT / "master_dataset.parquet").sort_values(["ticker", "date"])
sent = pd.read_parquet(ROOT / "sentiment_panel.parquet")[["ticker", "date", "sentiment_score"]]
parts = []
for t, g in m.groupby("ticker"):
    s = sent[sent.ticker == t][["date", "sentiment_score"]].sort_values("date")
    g = pd.merge_asof(g.sort_values("date"), s, on="date", direction="backward") if len(s) else g.assign(sentiment_score=0.0)
    parts.append(g)
m = pd.concat(parts, ignore_index=True)
fill = [c for c in FEATS if c != "botz"]
m[fill] = m[fill].fillna(0)

monthly = m.drop_duplicates("date").set_index("date")["fed_funds"].resample("MS").first()
B = m.copy()
B["fed_funds"] = m["date"].dt.to_period("M").dt.to_timestamp().map(monthly.shift(1))
print("rows where the lagged value differs:", int((B.fed_funds != m.fed_funds).sum()), "of", len(m))


def walk(df, t):
    sub = df[df.ticker == t].sort_values("date").dropna(subset=FEATS + ["Close"]).reset_index(drop=True)
    out = []
    for pos in range(WINDOW, len(sub) - STEP, STEP):
        tr, te = sub.iloc[pos - WINDOW:pos], sub.iloc[pos:pos + STEP]
        mod = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                        random_state=0).fit(tr[FEATS], tr["Close"])
        out.append(pd.DataFrame({"date": te["date"].values, "err2": (te["Close"].values - mod.predict(te[FEATS])) ** 2}))
    return pd.concat(out).set_index("date")["err2"]


rows, reg_rows = [], []
for t in sorted(m.ticker.unique()):
    a, b = walk(m, t), walk(B, t)
    idx = a.index.intersection(b.index)
    rows.append({"ticker": t, "n": len(idx), "rmse_A": np.sqrt(a[idx].mean()), "rmse_B": np.sqrt(b[idx].mean())})
    for r, (lo, hi) in REGIMES.items():
        ii = idx[(idx >= lo) & (idx <= hi)]
        if len(ii):
            reg_rows.append({"regime": r, "ticker": t, "A": a[ii].mean(), "B": b[ii].mean()})
r = pd.DataFrame(rows)
r["B_vs_A_%"] = (r.rmse_B / r.rmse_A - 1) * 100
print(r.round(3).to_string(index=False))
print(f"mean RMSE change B vs A: {r['B_vs_A_%'].mean():+.2f}% | lag worse on "
      f"{(r['B_vs_A_%'] > 0).sum()}/{len(r)} tickers | max |change| {r['B_vs_A_%'].abs().max():.2f}%")
rr = pd.DataFrame(reg_rows).groupby("regime")[["A", "B"]].mean()
rr["B_vs_A_% (rmse)"] = (np.sqrt(rr.B / rr.A) - 1) * 100
print(rr.round(3))


def psi(e, a, bins=10):
    bp = np.quantile(e, np.linspace(0, 1, bins + 1)); bp[0], bp[-1] = -np.inf, np.inf
    he, _ = np.histogram(e, bins=bp); ha, _ = np.histogram(a, bins=bp)
    he = np.where(he == 0, 1e-6, he) / len(e); ha = np.where(ha == 0, 1e-6, ha) / len(a)
    return float(np.sum((ha - he) * np.log(ha / he)))


for name, df in (("A stamped", m), ("B lag1m ", B)):
    one = df.drop_duplicates("date").set_index("date")["fed_funds"].dropna()
    base = one["2014-01-01":"2019-12-31"].values
    print("PSI fed_funds", name, {k: round(psi(base, one[v[0]:v[1]].values), 3) for k, v in REGIMES.items() if k != "R1"})
