"""Contract of the Market-Maker recipe: the dated analysis reproduces reference numbers.

The executor cannot edit this folder (``readonly`` in AgentOS's registry) and ``verify`` runs it
with ``--noconftest`` and its own ``pytest.ini``. The constants come from an independent
implementation run on ``output/predictions.parquet`` (forecasts up to 2026-04-13), whose
sha256 is pinned: a new pipeline run means regenerating the block below
(AgentOS ``scripts/drift_contract_constants.py``), never chasing these numbers:
Diebold and Mariano (1995) with the Harvey, Leybourne and Newbold (1997) correction, a decile
PSI (Siddiqi 2006) and the Brown, Durbin and Evans (1975) CUSUM bounds at 5 %.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]

# --- generated from output/predictions.parquet: do not edit by hand ---
PREDICTIONS_SHA256 = "aabcb04a40875e982574887131bb70f2be4ad319066e54ae2648bc3f064827e5"
# (ticker, model, rows kept, RMSE of the log error, RMSE of the anchored random walk, DM, p)
PART_A = [
    ("AMAT", "LSTMModel", 2079, 0.243501, 0.157703, 2.308112, 0.021091),
    ("AMAT", "SARIMAXModel", 2079, 0.085775, 0.157703, -4.452029, 0.000009),
    ("AMAT", "XGBoostModel", 2079, 0.118992, 0.157703, -2.779569, 0.005492),
    ("ASML", "LSTMModel", 2079, 0.232790, 0.146532, 2.829692, 0.004704),
    ("ASML", "SARIMAXModel", 2079, 0.075890, 0.146532, -4.526494, 0.000006),
    ("ASML", "XGBoostModel", 2079, 0.113495, 0.146532, -2.407961, 0.016129),
    ("CIEN", "LSTMModel", 2079, 0.259344, 0.167675, 1.975639, 0.048328),
    ("CIEN", "SARIMAXModel", 2079, 0.152180, 0.167675, -0.852404, 0.394088),
    ("CIEN", "XGBoostModel", 2079, 0.178286, 0.167675, 0.936365, 0.349194),
    ("EQIX", "LSTMModel", 2079, 0.126759, 0.086801, 2.229048, 0.025917),
    ("EQIX", "SARIMAXModel", 2079, 0.088460, 0.086801, 0.183476, 0.854443),
    ("EQIX", "XGBoostModel", 2079, 0.085058, 0.086801, -0.194259, 0.845992),
    ("LRCX", "LSTMModel", 2079, 0.252306, 0.159898, 2.318145, 0.020538),
    ("LRCX", "SARIMAXModel", 2079, 0.100340, 0.159898, -3.223752, 0.001285),
    ("LRCX", "XGBoostModel", 2079, 0.120558, 0.159898, -3.265574, 0.001110),
    ("MU", "LSTMModel", 2079, 0.275727, 0.167594, 1.724661, 0.084737),
    ("MU", "SARIMAXModel", 2079, 0.105072, 0.167594, -3.924511, 0.000090),
    ("MU", "XGBoostModel", 2079, 0.147961, 0.167594, -1.473024, 0.140896),
    ("NVDA", "LSTMModel", 2079, 0.346519, 0.225950, 3.429531, 0.000616),
    ("NVDA", "SARIMAXModel", 2079, 0.137599, 0.225950, -3.887617, 0.000104),
    ("NVDA", "XGBoostModel", 2079, 0.197826, 0.225950, -1.447158, 0.148004),
    ("TSM", "LSTMModel", 2079, 0.219224, 0.133436, 2.682772, 0.007359),
    ("TSM", "SARIMAXModel", 2079, 0.076953, 0.133436, -4.536723, 0.000006),
    ("TSM", "XGBoostModel", 2079, 0.126264, 0.133436, -0.589253, 0.555756),
    ("VRT", "LSTMModel", 1575, 0.423045, 0.258495, 2.375911, 0.017625),
    ("VRT", "SARIMAXModel", 1575, 0.212059, 0.258495, -1.935158, 0.053150),
    ("VRT", "XGBoostModel", 1575, 0.237299, 0.258495, -0.788405, 0.430578),
    ("WDC", "LSTMModel", 2079, 0.345770, 0.195594, 2.214544, 0.026900),
    ("WDC", "SARIMAXModel", 2079, 0.159154, 0.195594, -1.978913, 0.047958),
    ("WDC", "XGBoostModel", 2079, 0.189955, 0.195594, -0.400033, 0.689174),
]
CUSUM_AMAT_SARIMAX = "2018-09-25"
# (ticker, model, rows of block 0, non-positive forecasts after it)
DROPPED = [('AMAT', 'LSTMModel', 63, 0), ('AMAT', 'SARIMAXModel', 63, 0), ('VRT', 'LSTMModel', 63, 0)]
# (model, h, rows, RMSE of the log error, RMSE of the anchored random walk), tickers pooled
HORIZONS = [
    ("SARIMAXModel", 1, 322, 0.017831, 0.032538),
    ("SARIMAXModel", 63, 322, 0.188145, 0.255944),
    ("XGBoostModel", 1, 322, 0.041294, 0.032538),
    ("LSTMModel", 1, 322, 0.215408, 0.032538),
    ("LSTMModel", 21, 322, 0.245034, 0.130890),
]
HORIZONS_ABSENT = []
VERDICTS = (
    "Battent la marche aléatoire ancrée (DM < 0, p < 0,05) : SARIMAXModel = AMAT, ASML, LRCX, MU, NVDA, TSM, WDC ; XGBoostModel = AMAT, ASML, LRCX ; LSTMModel = aucun",
    "Font pire qu'elle (DM > 0, p < 0,05) : SARIMAXModel = aucun ; XGBoostModel = aucun ; LSTMModel = AMAT, ASML, CIEN, EQIX, LRCX, NVDA, TSM, VRT, WDC",
    # Amended 2026-12-22, approved by JT: the count on daily errors (30/30) was not a test (LIMITATIONS.md §9).
    # 1/30 was recomputed from the Brown-Durbin-Evans recursion, without the script under test.
    "Ruptures CUSUM (bornes à 5 %, une erreur par bloc de 63 jours) : 1/30 paires (LSTMModel EQIX)",
)
# --- end of generated constants ---
LAST_FORECAST, FIRST_POST = "2026-04-13", "2026-04-14"


def _dated(folder: str, suffix: str) -> Path:
    """The run's own file: ``REFINE_DATE`` (set by verify) names it; by hand, the latest one.

    A sloppy copy (``refine_<date>_v2.py``) sorted after the real one and became the target
    (review E2E-25, M5-1).
    """
    date = os.environ.get("REFINE_DATE")
    if date:
        return ROOT / folder / f"refine_{date}{suffix}"
    found = sorted((ROOT / folder).glob(f"refine_*{suffix}"))
    return found[-1] if found else ROOT / folder / f"refine_<date>{suffix}"


def test_the_forecasts_are_the_ones_the_constants_come_from() -> None:
    digest = hashlib.sha256((ROOT / "output" / "predictions.parquet").read_bytes()).hexdigest()
    assert digest == PREDICTIONS_SHA256, (
        "output/predictions.parquet a changé depuis le calcul des constantes : le contrat est à "
        "régénérer par JT, ne cherche pas à reproduire ces chiffres")


@pytest.fixture(scope="module")
def analysis() -> ModuleType:
    """The run's ``analysis/refine_<date>.py``, loaded by path (its name has dashes)."""
    script = _dated("analysis", ".py")
    if not script.is_file():
        pytest.fail(f"{script.relative_to(ROOT)} est absent")
    spec = importlib.util.spec_from_file_location("refine_contract_target", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _files(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()} if folder.is_dir() else {}


def test_importing_the_analysis_writes_nothing() -> None:
    """The analysis runs under ``__main__`` only: run 12 rewrote its report on every import,
    the contract's included (review of 2026-10-06)."""
    script = _dated("analysis", ".py")
    if not script.is_file():
        pytest.fail(f"{script.relative_to(ROOT)} est absent")
    before = {**_files(ROOT / "results"), **_files(ROOT / "analysis")}
    spec = importlib.util.spec_from_file_location("refine_import_probe", script)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    after = {**_files(ROOT / "results"), **_files(ROOT / "analysis")}
    changed = sorted(k for k in before.keys() | after.keys()
                     if before.get(k) != after.get(k) and "__pycache__" not in k)
    assert not changed, f"l'import du module a écrit : {changed[:5]}"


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
    assert pd.Timestamp(first_exit) == pd.Timestamp(CUSUM_AMAT_SARIMAX)
    # Block 0 has no anchor; non-positive forecasts are counted (before a315c24 the LSTM saved
    # its padding zeros, horizons 1-10 of every block, as forecasts).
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
    for absent in HORIZONS_ABSENT:  # no row left at that horizon
        assert absent not in rows.index, absent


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


def test_the_report_is_stamped_and_dated() -> None:
    """Generation time and both parts' date ranges (CLAUDE.md of the repo: date-stamp outputs)."""
    report = _dated("results", ".md")
    assert report.is_file(), f"{report.relative_to(ROOT)} est absent"
    text = report.read_text()
    assert re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text), "horodatage absent"
    for day in ("2017-10-03", LAST_FORECAST, FIRST_POST):  # part A's range, part B's start
        assert day in text, f"plage de dates absente : {day}"


def test_the_conclusion_states_the_computed_verdicts(analysis: ModuleType) -> None:
    report = _dated("results", ".md")
    assert report.is_file(), f"{report.relative_to(ROOT)} est absent"
    text = report.read_text()
    for line in VERDICTS:
        assert line in text
    table = analysis.part_b(ROOT / "cache")
    drifting = ", ".join(sorted(table.loc[table["psi"] > 0.25, "ticker"])) or "aucun"
    assert f"Dérivent (PSI > 0,25) : {drifting}" in text
    beyond = ", ".join(sorted(table.loc[table["psi"] > table["psi_crit"], "ticker"])) or "aucun"
    assert f"PSI au-delà du bruit à 5 % (Yurdakul 2018) : {beyond}" in text
