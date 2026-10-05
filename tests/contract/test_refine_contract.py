"""Contract of the Market-Maker recipe: the dated analysis reproduces reference numbers.

The executor cannot edit this folder (``readonly`` in AgentOS's registry) and ``verify`` runs it
with ``--noconftest`` and its own ``pytest.ini``. The constants come from an independent
implementation run on ``output/predictions.parquet`` (forecasts up to 2026-04-13):
Diebold and Mariano (1995) with the Harvey, Leybourne and Newbold (1997) correction, a decile
PSI (Siddiqi 2006) and the Brown, Durbin and Evans (1975) CUSUM bounds at 5 %.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]

# (ticker, model, rows kept, RMSE of the log error, RMSE of the anchored random walk, DM, p)
PART_A = [
    ("AMAT", "SARIMAXModel", 2079, 0.085718, 0.157703, -4.451726, 0.000009),
    ("AMAT", "LSTMModel", 1749, 0.776379, 0.169140, 3.944107, 0.000083),
    ("EQIX", "SARIMAXModel", 2079, 0.086393, 0.086801, -0.046768, 0.962703),
    ("NVDA", "XGBoostModel", 2079, 0.197826, 0.225950, -1.447158, 0.148004),
]
# (ticker, model, rows of block 0, non-positive forecasts after it)
DROPPED = [("AMAT", "LSTMModel", 63, 330), ("AMAT", "SARIMAXModel", 63, 0),
           ("VRT", "LSTMModel", 63, 250)]
# (model, h, rows, RMSE of the log error, RMSE of the anchored random walk), tickers pooled
HORIZONS = [("SARIMAXModel", 1, 322, 0.017825, 0.032538),
            ("SARIMAXModel", 63, 322, 0.187959, 0.255944),
            ("XGBoostModel", 1, 322, 0.041294, 0.032538),
            ("LSTMModel", 21, 322, 0.969215, 0.130890)]
# The conclusion's computed lines (tickers sorted; part A only: it does not move with the prices).
VERDICTS = (
    "Battent la marche aléatoire ancrée (DM < 0, p < 0,05) : SARIMAXModel = AMAT, ASML, LRCX, MU, "
    "NVDA, TSM, WDC ; XGBoostModel = AMAT, ASML, LRCX ; LSTMModel = aucun",
    "Font pire qu'elle (DM > 0, p < 0,05) : SARIMAXModel = aucun ; XGBoostModel = aucun ; "
    "LSTMModel = AMAT, ASML, CIEN, EQIX, LRCX, MU, NVDA, TSM, VRT",
    "Ruptures CUSUM (bornes à 5 %) : 30/30 paires",
)
LAST_FORECAST, FIRST_POST = "2026-04-13", "2026-04-14"


@pytest.fixture(scope="module")
def analysis() -> ModuleType:
    """The latest ``analysis/refine_<date>.py``, loaded by path (its name has dashes)."""
    scripts = sorted(ROOT.glob("analysis/refine_*.py"))
    if not scripts:
        pytest.fail("analysis/refine_<date>.py est absent")
    spec = importlib.util.spec_from_file_location("refine_contract_target", scripts[-1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("h", "stat"), [(1, 14.192219949545867), (5, 17.27345089383744),
                                         (63, 14.831345923439235)])
def test_diebold_mariano_matches_the_reference(analysis: ModuleType, h: int, stat: float) -> None:
    z = np.random.default_rng(0).standard_normal(500)
    got, p_value = analysis.diebold_mariano(3 * z**2, h)  # model errors twice the benchmark's
    assert got == pytest.approx(stat, rel=1e-6)
    assert p_value < 1e-30


def test_psi_matches_the_reference(analysis: ModuleType) -> None:
    rng = np.random.default_rng(0)
    reference, current = rng.standard_normal(500), rng.standard_normal(500)
    assert analysis.psi(reference, reference) == pytest.approx(0.0, abs=1e-12)
    assert analysis.psi(reference, current) == pytest.approx(0.027097930350878718, rel=1e-6)
    assert analysis.psi(reference, current + 3) == pytest.approx(8.685477827809644, rel=1e-6)


def test_cusum_first_exit_matches_the_reference(analysis: ModuleType) -> None:
    rng = np.random.default_rng(0)
    steady, broken = rng.standard_normal(500), rng.standard_normal(500)
    broken[250:] += 3
    assert analysis.cusum_first_exit(steady) is None
    assert analysis.cusum_first_exit(broken) == 277


def test_part_a_reproduces_the_reference_on_the_real_forecasts(analysis: ModuleType) -> None:
    table = analysis.part_a(pd.read_parquet(ROOT / "output" / "predictions.parquet"))
    assert len(table) == 30  # 10 tickers x 3 models
    assert table[["rmse", "rmse_rw", "dm", "p_value"]].notna().all().all()
    rows = table.set_index(["ticker", "model"])
    for ticker, model, n, rmse, rmse_rw, dm, p_value in PART_A:
        row = rows.loc[(ticker, model)]
        assert int(row["n"]) == n, (ticker, model)
        assert row["rmse"] == pytest.approx(rmse, abs=1e-6), (ticker, model)
        assert row["rmse_rw"] == pytest.approx(rmse_rw, abs=1e-6), (ticker, model)
        assert row["dm"] == pytest.approx(dm, abs=1e-4), (ticker, model)
        assert row["p_value"] == pytest.approx(p_value, abs=1e-4), (ticker, model)
    first_exit = rows.loc[("AMAT", "SARIMAXModel"), "cusum_first_exit"]
    assert pd.Timestamp(first_exit) == pd.Timestamp("2018-09-25")
    # Block 0 has no anchor; the LSTM's zeros are horizons 1-10 of every block (its predict pads
    # the first lstm_seq_len outputs with 0, drift_pipeline.py).
    for ticker, model, first_block, nonpositive in DROPPED:
        row = rows.loc[(ticker, model)]
        assert (int(row["dropped_first_block"]), int(row["dropped_nonpositive"])) == (
            first_block, nonpositive), (ticker, model)


def test_part_a_refuses_a_duplicate_or_a_broken_block(analysis: ModuleType) -> None:
    predictions = pd.read_parquet(ROOT / "output" / "predictions.parquet")
    with pytest.raises(ValueError):
        analysis.part_a(pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError):  # one series one row short of its last block
        analysis.part_a(predictions.drop(index=predictions.index[-1]))


def test_rmse_by_horizon_matches_the_reference(analysis: ModuleType) -> None:
    table = analysis.rmse_by_horizon(pd.read_parquet(ROOT / "output" / "predictions.parquet"))
    rows = table.set_index(["model", "h"])
    for model, h, n, rmse, rmse_rw in HORIZONS:
        row = rows.loc[(model, h)]
        assert int(row["n"]) == n, (model, h)
        assert row["rmse"] == pytest.approx(rmse, abs=1e-6), (model, h)
        assert row["rmse_rw"] == pytest.approx(rmse_rw, abs=1e-6), (model, h)
    assert ("LSTMModel", 1) not in rows.index  # only padding zeros there: nothing is left


def _windows(prices: Path) -> tuple[np.ndarray, np.ndarray]:
    """Log returns over the whole series, then the last 252 up to the last forecast, and after."""
    frame = pd.read_parquet(prices, columns=["date", "Close"]).sort_values("date")
    close = frame["Close"].to_numpy()
    returns = pd.Series(np.log(close[1:] / close[:-1]), index=pd.to_datetime(frame["date"])[1:])
    return (returns[returns.index <= LAST_FORECAST].tail(252).to_numpy(),
            returns[returns.index >= FIRST_POST].to_numpy())


def test_part_b_uses_the_recipe_windows(analysis: ModuleType) -> None:
    table = analysis.part_b(ROOT / "cache").set_index("ticker")
    prices = sorted((ROOT / "cache").glob("prices_*.parquet"))
    assert len(prices) == 10 and len(table) == 10
    for path in prices:
        reference, current = _windows(path)
        row = table.loc[path.stem.removeprefix("prices_")]
        assert len(reference) == 252 and int(row["n_post"]) == len(current) >= 20, path.name
        assert row["psi"] == pytest.approx(analysis.psi(reference, current), rel=1e-9), path.name
        assert row["ks_stat"] == pytest.approx(stats.ks_2samp(reference, current).statistic,
                                               rel=1e-9), path.name
        assert row["vol_ratio"] == pytest.approx(current.std(ddof=1) / reference.std(ddof=1),
                                                 rel=1e-9), path.name
        # Yurdakul (2018): n·m/(n+m)·PSI is chi2(k-1) without drift; at 252 and ~120 returns the
        # fixed 0.25 of Siddiqi (2006) sits barely above the 5 % noise level (about 0.21).
        crit = stats.chi2.ppf(0.95, 9) * (1 / len(reference) + 1 / len(current))
        assert row["psi_crit"] == pytest.approx(crit, rel=1e-9), path.name


def test_the_conclusion_states_the_computed_verdicts(analysis: ModuleType) -> None:
    [*_, report] = sorted(ROOT.glob("results/refine_*.md")) or [None]
    assert report is not None, "results/refine_<date>.md est absent"
    text = report.read_text()
    for line in VERDICTS:
        assert line in text
    table = analysis.part_b(ROOT / "cache")
    drifting = ", ".join(sorted(table.loc[table["psi"] > 0.25, "ticker"])) or "aucun"
    assert f"Dérivent (PSI > 0,25) : {drifting}" in text
    beyond = ", ".join(sorted(table.loc[table["psi"] > table["psi_crit"], "ticker"])) or "aucun"
    assert f"PSI au-delà du bruit à 5 % (Yurdakul 2018) : {beyond}" in text
