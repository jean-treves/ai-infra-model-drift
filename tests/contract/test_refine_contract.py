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

ROOT = Path(__file__).resolve().parents[2]

# (ticker, model, rows kept, RMSE of the log error, RMSE of the anchored random walk, DM, p)
PART_A = [
    ("AMAT", "SARIMAXModel", 2079, 0.085718, 0.157703, -4.451726, 0.000009),
    ("AMAT", "LSTMModel", 1749, 0.776379, 0.169140, 3.944107, 0.000083),
    ("EQIX", "SARIMAXModel", 2079, 0.086393, 0.086801, -0.046768, 0.962703),
    ("NVDA", "XGBoostModel", 2079, 0.197826, 0.225950, -1.447158, 0.148004),
]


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
