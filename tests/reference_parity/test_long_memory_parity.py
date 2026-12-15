"""Long-memory tools against R and Stata.

``sp.smoothed_gph`` against ``fracdiff::fdSperio`` 1.5.3,
``sp.arfima_simulate(innovations=)`` against ``fracdiff::fracdiff.sim``, the
long-run variance of ``sp.rescaled_range_test`` against the denominator of
``urca::ur.kpss`` and the statistic against Stata's ``lomodrs`` (SSC), whose
sample convention differs. Fixtures: ``_generate_long_memory.R`` and ``.do``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"
REF = json.loads((FIXTURES / "long_memory_r.json").read_text(encoding="utf-8"))
SERIES = sorted(REF["series"])


@pytest.mark.parametrize("name", SERIES)
def test_smoothed_gph_equals_fdsperio(name):
    for bandwidth, beta, d, sd_as, sd_reg in REF["sperio"][name]:
        res = sp.smoothed_gph(REF["series"][name], bandwidth, beta)
        assert res.d == pytest.approx(d, abs=1e-12)
        # R types the Parzen constant 151 / 280 as 0.539285 (6.6e-7 apart)
        assert res.se_asymptotic == pytest.approx(sd_as, rel=7e-7)
        shrink = np.sqrt((res.m - 2) / (res.m - 1))  # R divides by m - 1
        assert res.se_regression * shrink == pytest.approx(sd_reg, rel=1e-12)


@pytest.mark.parametrize("key, d", [("a", 0.4), ("b", -0.3)])
def test_series_from_given_innovations_equal_fracdiff_sim(key, d):
    mine = sp.arfima_simulate(200, d, innovations=REF["series"]["e"])
    np.testing.assert_allclose(mine, REF["sim"][key], atol=1e-12)


@pytest.mark.parametrize("name", SERIES)
def test_long_run_variance_equals_kpss_denominator(name):
    for lags, variance in REF["lrvar"][name]:
        res = sp.rescaled_range_test(REF["series"][name], int(lags))
        assert res.long_run_sd**2 == pytest.approx(variance, rel=1e-12)


def test_statistic_against_stata_lomodrs():
    """``lomodrs`` centres at the mean of all observations, then takes the
    range of the partial sums and the covariances (divisor ``n - q - 1``)
    over the last ``n - q`` dates only and scales by ``sqrt(n - q)``."""
    table = pd.read_csv(FIXTURES / "long_memory_lomodrs.csv")
    assert len(table) == 12
    for row in table.itertuples():
        x = np.array(REF["series"][row.series], float)
        n, q = x.size, int(row.lags)
        res = sp.rescaled_range_test(x, q)
        late = x[q:]
        cov = [np.cov(late, x[q - j : n - j])[0, 1] for j in range(q + 1)]
        weights = 1 - np.arange(1, q + 1) / (q + 1)
        variance = cov[0] + 2 * weights @ np.array(cov[1:])
        path = np.cumsum(x - x.mean())
        assert res.range == pytest.approx(np.ptp(path))
        theirs = np.ptp(path[q:]) / np.sqrt((n - q) * variance)
        assert row.nobs == n - q
        assert row.statistic == pytest.approx(theirs, rel=1e-12)
        if q == 0:  # only the divisor of the variance is left
            assert res.statistic * np.sqrt(1 - 1 / n) == pytest.approx(row.statistic)
