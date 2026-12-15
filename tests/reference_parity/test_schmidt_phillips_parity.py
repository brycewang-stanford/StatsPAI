"""``sp.schmidt_phillips_test`` against ``urca::ur.sp`` and the tables of
Schmidt and Phillips.

Fixture: ``_fixtures/_generate_schmidt_phillips.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from statspai.timeseries.schmidt_phillips import _null_draws, _statistics

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "schmidt_phillips_urca.json").read_text(
        "utf-8"
    )
)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_statistics_equal_urca_under_its_weights(degree):
    # urca's long-run variance weights are not a kernel (see the Notes of
    # sp.schmidt_phillips_test); with them in place of the Bartlett ones the
    # statistics are urca's, so the regressions and the correction agree
    y = np.array(REF["y"])
    top = int(12 * (y.size / 100) ** 0.25)
    weights = (2 * (top - np.arange(1, top + 1)) / top) ** 2
    tau, rho, omega2 = _statistics(y, degree, weights)
    ref = REF["fits"][f"degree{degree}"]
    assert tau[0] / np.sqrt(omega2[0]) == pytest.approx(ref["tau"], rel=1e-10)
    assert rho[0] / omega2[0] == pytest.approx(ref["rho"], rel=1e-10)


@pytest.mark.parametrize("n", [50, 100])
def test_simulated_critical_values_reproduce_the_tables(n):
    # rho: the article's tables as held by urca, all degrees, two decimals or
    # one printed. tau: the article's Tables 1A and 1B (discussion paper 933 of
    # the Cowles Foundation); urca's tau values for degree 2 and above
    # are from other rows
    tau_table = {
        (50, 1): (-3.73, -3.11, -2.80),
        (100, 1): (-3.63, -3.06, -2.77),
        (50, 2): (-4.28, -3.65, -3.34),
        (100, 2): (-4.16, -3.60, -3.31),
    }
    for degree in (1, 2, 3, 4):
        draws = _null_draws(n, degree, 0, 20000, 1)
        q = np.quantile(draws, [0.01, 0.05, 0.10], axis=0)
        # simulation errors of 20000 and 50000 draws: at most 0.4 (1%), 0.15
        # and 0.1 for rho, 0.03, 0.013 and 0.01 for tau, times 3
        assert (
            np.abs(q[:, 1] - REF["tables"][f"{n}_{degree}_rho"]) < [1.2, 0.5, 0.4]
        ).all()
        if (n, degree) in tau_table:
            gap = np.abs(q[:, 0] - tau_table[n, degree])
            assert (gap < [0.09, 0.04, 0.03]).all()
