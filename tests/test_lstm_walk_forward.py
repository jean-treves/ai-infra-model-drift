"""The LSTM's walk-forward forecasts: no padding zeros, scalers re-fitted on every window.

Skipped where torch is absent (the Market-Maker recipe's venv): drift_pipeline needs it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from drift_pipeline import CFG, LSTMModel, walk_forward_validate  # noqa: E402

FEATURES = ["f1", "f2"]


def _panel(days: int = 252 + 3 * 63 + 1) -> pd.DataFrame:
    """A trending price (5 -> ~200, like NVDA) driven by two features, one ticker."""
    rng = np.random.default_rng(0)
    trend = np.exp(np.linspace(np.log(5.0), np.log(200.0), days))
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=days), "ticker": "T",
                         "f1": np.log(trend) + rng.normal(0, 0.05, days),
                         "f2": rng.normal(0, 1, days), "Close": trend})


def test_every_test_day_gets_a_forecast_not_a_padding_zero() -> None:
    preds = walk_forward_validate(_panel(), "T", LSTMModel, FEATURES)
    assert len(preds) == 3 * 63
    assert (preds["predicted"] > 0).all()  # was 0.0 at horizons 1-10 of every block


def test_the_scalers_follow_the_window_instead_of_the_first_one() -> None:
    panel = _panel()
    model = LSTMModel(epochs=1).fit(panel[FEATURES][:252], panel["Close"][:252])
    first_mean = float(model.scaler_y.mean_[0])
    model.fit_incremental(panel[FEATURES][-252:], panel["Close"][-252:], epochs=1)
    assert model.scaler_y.mean_[0] == pytest.approx(panel["Close"][-252:].mean())
    assert model.scaler_y.mean_[0] > 3 * first_mean
    assert CFG.lstm_seq_len == model.seq_len
