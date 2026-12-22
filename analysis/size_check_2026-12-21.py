"""False alarm rates of the drift tests when nothing drifts (LIMITATIONS §8 and §9).

KS and PSI on stationary series of 252 + 121 returns, i.i.d. normal or GARCH(1,1), and the CUSUM on
33 blocks of 63 forecast errors: without a break, every rejection is a false one.
Run from the project root: ``.venv/bin/python -I analysis/size_check_2026-12-21.py``.
"""
from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy import stats

logger = logging.getLogger("size_check")
N_REF, N_POST, DRAWS = 252, 121, 10_000
BLOCKS, STEP, CUSUM_DRAWS = 33, 63, 4_000
WDC_PSI = 0.354685  # results/refine_2026-10-06.md: the only name that survives the correction

_spec = importlib.util.spec_from_file_location("refine", Path(__file__).with_name("refine_2026-10-06.py"))
refine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refine)


def garch_path(rng: np.random.Generator, alpha: float, beta: float, burn: int = 500) -> np.ndarray:
    """One GARCH(1,1) path of N_REF + N_POST returns, unit long-run variance (0, 0 is i.i.d.)."""
    shocks = rng.standard_normal(burn + N_REF + N_POST)
    returns, variance = np.empty_like(shocks), 1.0
    for t, shock in enumerate(shocks):
        returns[t] = np.sqrt(variance) * shock
        variance = (1 - alpha - beta) + alpha * returns[t] ** 2 + beta * variance
    return returns[burn:]


def cusum_rate(make: Callable[[], np.ndarray]) -> float:
    """Share, in %, of CUSUM_DRAWS series from ``make`` that leave the 5 % bounds."""
    return 100 * float(np.mean([refine.cusum_first_exit(make()) is not None for _ in range(CUSUM_DRAWS)]))


def cusum_rates() -> None:
    """Log how often the CUSUM leaves its bounds on daily errors and on one error per block."""
    rng = np.random.default_rng(0)
    # A random walk forecast of a driftless price: the daily error is a walk restarted each block.
    daily = cusum_rate(lambda: np.concatenate([np.cumsum(rng.standard_normal(STEP)) for _ in range(BLOCKS)]))
    calm = cusum_rate(lambda: rng.standard_normal(BLOCKS))
    shifted = cusum_rate(lambda: rng.standard_normal(BLOCKS) + (np.arange(BLOCKS) >= BLOCKS // 2))
    logger.info("CUSUM (%d draws): daily errors, no break %.1f%%; one error per block, no break %.1f%%, "
                "mean shifted by 1 sd halfway %.1f%%", CUSUM_DRAWS, daily, calm, shifted)


def main() -> None:
    """Log how often each test rejects at 5 % with nothing to find, and how often PSI reaches WDC's."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cusum_rates()
    for alpha, beta in ((0.0, 0.0), (0.05, 0.90), (0.10, 0.85)):
        rng = np.random.default_rng(0)
        psi_values, ks_p = np.empty(DRAWS), np.empty(DRAWS)
        for i in range(DRAWS):
            path = garch_path(rng, alpha, beta)
            psi_values[i] = refine.psi(path[:N_REF], path[N_REF:])
            ks_p[i] = stats.ks_2samp(path[:N_REF], path[N_REF:]).pvalue
        psi_p = np.array([refine.psi_pvalue(v, N_REF, N_POST) for v in psi_values])
        logger.info("alpha=%.2f beta=%.2f (%d draws): PSI rejects %.1f%%, KS rejects %.1f%%, "
                    "PSI >= %.3f in %.2f%%", alpha, beta, DRAWS, 100 * np.mean(psi_p < 0.05),
                    100 * np.mean(ks_p < 0.05), WDC_PSI, 100 * np.mean(psi_values >= WDC_PSI))


if __name__ == "__main__":
    main()
