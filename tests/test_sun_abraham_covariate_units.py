"""Sun-Abraham estimates do not depend on the units of the covariates."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        g, a = [0, 4, 6][i % 3], rng.normal()
        for t in range(1, 9):
            x = rng.normal()
            y = a + 0.2 * t + (g > 0 and t >= g) + 0.5 * x + rng.normal()
            rows.append((i, t, g, x, 1.37 * (i % 5), y))
    return pd.DataFrame(rows, columns=["i", "t", "g", "x", "fixed", "y"])


def _fit(d, covariates):
    return sp.sun_abraham(d, y="y", g="g", t="t", i="i", covariates=covariates)


@pytest.mark.parametrize("unit", [1e-7, 1e-4, 1e5])
def test_units_of_a_covariate_do_not_matter(panel, unit):
    base, scaled = _fit(panel, ["x"]), _fit(panel.assign(x=panel.x * unit), ["x"])
    assert scaled.estimate == pytest.approx(base.estimate, rel=1e-9)
    assert scaled.se == pytest.approx(base.se, rel=1e-9)


def test_a_covariate_the_unit_effects_absorb_changes_no_estimate(panel):
    """``fixed`` is constant within units: its demeaned values are rounding."""
    assert _fit(panel, ["x", "fixed"]).estimate == pytest.approx(
        _fit(panel, ["x"]).estimate, rel=1e-9
    )
