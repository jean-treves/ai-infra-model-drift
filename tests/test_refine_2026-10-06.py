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
    dates = pd.date_range('2020-01-01', periods=126, freq='D')  # 2 blocks of 63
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