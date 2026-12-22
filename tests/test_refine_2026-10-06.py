import numpy as np
import pandas as pd
import importlib.util
import os
import sys
from pathlib import Path
import pytest


def load_analysis_module():
    """Load the analysis module using importlib (same as contract test)."""
    ROOT = Path(__file__).resolve().parents[1]
    date = os.environ.get("REFINE_DATE", "2026-10-06")
    script = ROOT / "analysis" / f"refine_{date}.py"
    if not script.is_file():
        raise FileNotFoundError(f"{script} not found")
    spec = importlib.util.spec_from_file_location("refine_contract_target", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diebold_mariano_basic():
    """Test DM function with known inputs."""
    analysis = load_analysis_module()
    # Test case from contract: model errors twice benchmark's
    rng = np.random.default_rng(0)
    z = rng.standard_normal(500)
    d = 3 * z**2  # model errors twice benchmark's
    
    stat, p_value = analysis.diebold_mariano(d, h=1)
    assert abs(stat - 14.192219949545867) < 1e-6
    assert p_value < 1e-30
    
    stat, p_value = analysis.diebold_mariano(d, h=5)
    assert abs(stat - 17.27345089383744) < 1e-6
    assert p_value < 1e-30
    
    stat, p_value = analysis.diebold_mariano(d, h=63)
    assert abs(stat - 14.831345923439235) < 1e-6
    assert p_value < 1e-30


def test_psi_known_values():
    """Test PSI function with known values."""
    analysis = load_analysis_module()
    rng = np.random.default_rng(0)
    reference = rng.standard_normal(500)
    current = rng.standard_normal(500)
    
    # Identical distributions
    assert analysis.psi(reference, reference) == pytest.approx(0.0, abs=1e-12)
    
    # Different distributions
    assert analysis.psi(reference, current) == pytest.approx(0.027097930350878718, rel=1e-6)
    
    # Shifted distribution
    assert analysis.psi(reference, current + 3) == pytest.approx(8.685477827809644, rel=1e-6)


def test_cusum_first_exit_known():
    """Test CUSUM function with known values."""
    analysis = load_analysis_module()
    rng = np.random.default_rng(0)
    steady = rng.standard_normal(500)
    broken = rng.standard_normal(500)
    broken[250:] += 3  # Introduce break at index 250
    
    assert analysis.cusum_first_exit(steady) is None
    assert analysis.cusum_first_exit(broken) == 277  # 1-based index


def test_part_a_invariance_to_ordering():
    """Test that part_a gives same result regardless of input row order."""
    analysis = load_analysis_module()
    # Create small deterministic dataset
    dates = pd.date_range('2020-01-01', periods=189, freq='D')  # 3 blocks: 126 rows kept > h
    tickers = ['TEST']
    models = ['TESTMODEL']
    
    # Create predictions with known pattern
    data = []
    for i, date in enumerate(dates):
        ticker = tickers[0]
        model = models[0]
        # Actual price: random walk starting at 100
        actual = 100 + np.cumsum(np.random.default_rng(42).standard_normal(len(dates)))[i] * 0.01
        # Predicted: actual + small noise
        predicted = actual * (1 + np.random.default_rng(43).standard_normal() * 0.001)
        
        data.append({
            'date': date,
            'ticker': ticker,
            'model': model,
            'actual': actual,
            'predicted': predicted
        })
    
    df1 = pd.DataFrame(data)
    
    # Shuffle the rows
    df2 = df1.sample(frac=1, random_state=123).reset_index(drop=True)
    
    # Both should give same result
    result1 = analysis.part_a(df1)
    result2 = analysis.part_a(df2)
    
    # Compare key metrics
    pd.testing.assert_frame_equal(result1[['ticker', 'model', 'n', 'rmse', 'dm', 'p_value']], 
                                  result2[['ticker', 'model', 'n', 'rmse', 'dm', 'p_value']])


def _exponential_path(blocks: int) -> pd.DataFrame:
    """Perfect forecasts of actual_k = exp(0.01 k): e = 0 and, at horizon h, e0 = -0.01 h."""
    k = np.arange(63 * blocks)
    actual = np.exp(0.01 * k)
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=len(k)), "ticker": "TEST",
                         "model": "SARIMAXModel", "actual": actual, "predicted": actual})


def test_p0_is_the_last_actual_of_the_previous_block_and_h_restarts_each_block():
    """By hand: P0 = actual of row 63 b - 1, so log(P0 / actual) = -0.01 h at horizon h."""
    analysis = load_analysis_module()
    table = analysis.rmse_by_horizon(_exponential_path(3)).set_index(["model", "h"])
    for h in (1, 5, 21, 63):
        row = table.loc[("SARIMAXModel", h)]
        assert int(row["n"]) == 2  # one row per kept block (blocks 1 and 2)
        assert row["rmse"] == pytest.approx(0.0, abs=1e-12)
        assert row["rmse_rw"] == pytest.approx(0.01 * h, rel=1e-9)
    part = analysis.part_a(_exponential_path(3)).iloc[0]
    assert int(part["n"]) == 126 and int(part["dropped_first_block"]) == 63
    expected = 0.01 * np.sqrt(np.mean(np.arange(1, 64) ** 2))  # same 63 horizons, twice
    assert part["rmse_rw"] == pytest.approx(expected, rel=1e-9)


def test_dm_refuses_n_equal_to_h_and_falls_back_to_bartlett():
    """n = h zeroes the HLN factor; a negative rectangular variance takes Bartlett weights."""
    analysis = load_analysis_module()
    with pytest.raises(ValueError):
        analysis.diebold_mariano(np.ones(63), h=63)
    d = np.tile([1.1, -0.9], 50)  # alternating: rectangular gamma0 + 2 gamma1 < 0 at h = 2
    n, h = len(d), 2
    c = d - d.mean()
    g0, g1 = np.sum(c * c) / n, np.sum(c[1:] * c[:-1]) / n
    assert g0 + 2 * g1 < 0
    lrv = g0 + 2 * (1 - 1 / h) * g1
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat, _ = analysis.diebold_mariano(d, h=h)
    assert stat == pytest.approx(d.mean() * hln / np.sqrt(lrv / n), rel=1e-9)


def test_pvalues_and_corrections_match_hand_values():
    """chi2(9) table: 16.919 is the 5 % point, 21.666 the 1 % point; BH and Bonferroni by hand."""
    analysis = load_analysis_module()
    scale = 1 / 252 + 1 / 121  # PSI = chi2 quantile x (1/n + 1/m)
    assert analysis.psi_pvalue(16.918978 * scale, 252, 121) == pytest.approx(0.05, rel=1e-6)
    assert analysis.psi_pvalue(21.665994 * scale, 252, 121) == pytest.approx(0.01, rel=1e-6)

    # Five tests and one untested ticker (NaN), which does not count in the family.
    # Sorted p x 5/rank = .005, .02, .065, .05125, .6; BH takes the running minimum from the
    # largest, so .065 becomes .05125. Bonferroni is p x 5, capped at 1.
    adjusted = analysis.adjust_pvalues(pd.Series([0.041, 0.001, np.nan, 0.6, 0.039, 0.008]))
    np.testing.assert_allclose(adjusted["bh"], [0.05125, 0.005, np.nan, 0.6, 0.05125, 0.02])
    np.testing.assert_allclose(adjusted["bonf"], [0.205, 0.005, np.nan, 1.0, 0.195, 0.04])


def test_part_b_corrects_each_detector_over_the_tested_tickers(tmp_path):
    """Two tickers are tested, a third is too short: each detector's family has 2 tests."""
    analysis = load_analysis_module()
    rng = np.random.default_rng(0)
    for ticker, n_post, scale in (("AAA", 121, 3.0), ("BBB", 121, 1.0), ("CCC", 5, 1.0)):
        dates = pd.bdate_range(end="2026-04-13", periods=253).append(
            pd.bdate_range("2026-04-14", periods=n_post))
        returns = 0.02 * rng.standard_normal(len(dates))
        returns[253:] *= scale
        frame = pd.DataFrame({"date": dates, "Close": 100 * np.exp(np.cumsum(returns))})
        frame.to_parquet(tmp_path / f"prices_{ticker}.parquet")

    table = analysis.part_b(tmp_path).set_index("ticker")
    tested = table.loc[["AAA", "BBB"]]
    for _, row in tested.iterrows():
        assert row["psi_p"] == pytest.approx(analysis.psi_pvalue(row["psi"], 252, 121))
        assert (row["psi_p"] < 0.05) == (row["psi"] > row["psi_crit"])
    for detector in ("psi", "ks"):
        np.testing.assert_allclose(tested[f"{detector}_p_bonf"],
                                   np.minimum(1, 2 * tested[f"{detector}_p"]))
    assert table.loc["CCC", ["psi_p", "psi_p_bh", "psi_p_bonf", "ks_p_bh", "ks_p_bonf"]].isna().all()


def test_part_a_corrects_each_model_over_its_own_tickers():
    """Three tickers for one model, two for the other: the families have 3 and 2 tests, not 5."""
    analysis = load_analysis_module()
    rng = np.random.default_rng(0)
    frames = []
    for model, tickers in (("SARIMAXModel", ("AAA", "BBB", "CCC")), ("LSTMModel", ("AAA", "BBB"))):
        for ticker in tickers:
            actual = np.exp(np.cumsum(0.01 * rng.standard_normal(63 * 4)))
            noise = np.exp(0.05 * rng.standard_normal(len(actual)))
            frames.append(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=len(actual)),
                                        "ticker": ticker, "model": model, "actual": actual,
                                        "predicted": actual * noise}))

    table = analysis.part_a(pd.concat(frames, ignore_index=True))

    size = table["model"].map({"SARIMAXModel": 3, "LSTMModel": 2})
    np.testing.assert_allclose(table["p_bonf"], np.minimum(1, size * table["p_value"]))
    assert (table["p_bh"] >= table["p_value"]).all()
    assert (table["p_bh"] <= table["p_bonf"] * (1 + 1e-12)).all()


def _anchored_walk(seed: int, blocks: int = 40, bias: float = 0.0) -> pd.DataFrame:
    """A driftless price forecast by the last price of the previous block; from the middle block on,
    the forecast is biased by ``bias`` in logs."""
    actual = 100 * np.exp(np.cumsum(0.02 * np.random.default_rng(seed).standard_normal(63 * blocks)))
    anchor = np.r_[np.full(63, actual[0]), np.repeat(actual[62::63][:-1], 63)]
    shift = bias * (np.arange(len(actual)) >= 63 * (blocks // 2))
    return pd.DataFrame({"date": pd.bdate_range("2014-01-01", periods=len(actual)), "ticker": "TEST",
                         "model": "SARIMAXModel", "actual": actual, "predicted": anchor * np.exp(shift)})


def test_cusum_on_block_errors_ignores_chained_errors_and_catches_a_real_break():
    """With no break, daily errors chain inside a block and the daily CUSUM fires anyway."""
    analysis = load_analysis_module()
    calm = pd.concat([_anchored_walk(seed).assign(ticker=f"T{seed}") for seed in range(10)])
    table = analysis.part_a(calm)
    assert table["cusum_first_exit"].notna().sum() == 10
    assert table["cusum_block_first_exit"].notna().sum() <= 2  # 0.5 expected at 5 %

    broken = _anchored_walk(0, bias=0.5)
    exit_date = analysis.part_a(broken).loc[0, "cusum_block_first_exit"]
    assert exit_date >= broken["date"].iloc[63 * 20]


def test_report_cusum_line_counts_block_exits():
    """The daily column is not a test, so its count never makes the report."""
    analysis = load_analysis_module()
    table = pd.DataFrame({"model": ["A", "A", "B"], "ticker": ["X", "Y", "X"],
                          "cusum_first_exit": [pd.Timestamp("2018-01-02")] * 3,
                          "cusum_block_first_exit": [None, pd.Timestamp("2020-10-02"), None]})
    count, note = analysis.cusum_report_lines(table)
    assert count.startswith("Ruptures CUSUM (bornes à 5 %, une erreur par bloc de 63 jours) : 1/3 paires (A Y)")
    assert "3/3" not in count + note
    assert "ne vaut pas test" in note


if __name__ == "__main__":
    # Run tests manually if executed directly
    # Set environment variable for date
    os.environ["REFINE_DATE"] = "2026-10-06"
    
    # Run the tests
    test_diebold_mariano_basic()
    print("✓ diebold_mariano test passed")
    
    test_psi_known_values()
    print("✓ psi test passed")
    
    test_cusum_first_exit_known()
    print("✓ cusum_first_exit test passed")
    
    test_part_a_invariance_to_ordering()
    print("✓ part_a ordering invariance test passed")
    
    print("All tests passed!")