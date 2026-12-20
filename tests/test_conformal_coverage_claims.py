"""Coverage statements of ``docs/guides/conformal_family.md``, sections 5 to 7.

The designs use linear outcome models that hold, so the coverage of each band
has a closed form (or a bound) and one large sample is enough.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

import statspai as sp

N = 20_000
#: quantile of at most 5,000 simulated differences, and N test rows
ATOL = 0.02


def _draw(seed, share=0.5, rho=0.0, n=N):
    """Y(0) = x + e0, Y(1) = 1 + x + e1, corr(e0, e1) = rho, D at random."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    d = (rng.random(n) < share).astype(int)
    e0 = rng.normal(size=n)
    e1 = rho * e0 + np.sqrt(1 - rho**2) * rng.normal(size=n)
    y = np.where(d == 1, 1 + x + e1, x + e0)
    return pd.DataFrame({"x": x, "d": d, "y": y}), 1 + e1 - e0


def _draw_quiet_treated(seed, n=N):
    """Treatment is rare where Y(1) varies most; e1 and e0 are opposite."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    d = (rng.random(n) < 1 / (1 + np.exp(2 * x))).astype(int)
    z = rng.normal(size=n)
    y0, y1 = x - 0.2 * z, 1 + x + np.exp(x) * z
    return pd.DataFrame({"x": x, "d": d, "y": np.where(d == 1, y1, y0)}), y1 - y0


def _covered(intervals, effect):
    return np.mean((intervals[:, 0] <= effect) & (effect <= intervals[:, 1]))


@pytest.mark.parametrize("rho", [-1.0, 0.0])
def test_residual_differences_cover_only_under_independent_errors(rho):
    """The window is about 1.645 * sqrt(2) wide on each side, the spread of a
    difference of independent errors. With opposite errors the effect has
    standard deviation 2 and the window covers 2 Phi(1.163) - 1 = 0.755."""
    train, _ = _draw(0, rho=rho)
    test, effect = _draw(1, rho=rho)
    got = sp.conformal_density_ite(
        train, "y", "d", ["x"], test_data=test, alpha=0.1, bandwidth=0.01
    )
    half = norm.ppf(0.95) * np.sqrt(2)
    want = 2 * norm.cdf(half / np.sqrt(2 - 2 * rho)) - 1
    assert _covered(got.intervals, effect) == pytest.approx(want, abs=ATOL)


@pytest.mark.parametrize("share", [0.5, 0.95])
def test_the_band_of_scores_covers_what_the_propensity_makes_it_cover(share):
    """A score is effect + e1 / p or effect - e0 / (1 - p), so the half-width
    solves p P(|e| < q p) + (1 - p) P(|e| < q (1 - p)) = 0.9, and the effect
    is N(1, 2) around the centre: 98% at p = 0.5, 84% at p = 0.95."""

    def inside(q):
        return sum(w * (2 * norm.cdf(q * w) - 1) for w in (share, 1 - share))

    want = 2 * norm.cdf(brentq(lambda q: inside(q) - 0.9, 0, 100) / np.sqrt(2)) - 1
    train, _ = _draw(2, share=share)
    test, effect = _draw(3, share=share)
    got = sp.conformal_debiased_ml(
        train, "y", "d", ["x"], test_data=test, alpha=0.1, seed=0
    )
    assert _covered(got.intervals, effect) == pytest.approx(want, abs=ATOL)


def test_stage_intervals_cover_under_constant_randomisation_only():
    """Opposite errors are the least favourable case: the half-width is twice
    the 0.95 quantile of |e| and the effect is 2 e, so coverage is 95%."""
    stage = (["y"], ["d"], [["x"]])
    train, _ = _draw(4, rho=-1.0)
    test, effect = _draw(5, rho=-1.0)
    got = sp.conformal_ite_multidp(train, *stage, test_data=test, alpha=0.1)
    assert _covered(got.intervals_per_stage[0], effect) == pytest.approx(0.95, abs=0.01)

    train, _ = _draw_quiet_treated(6)
    test, effect = _draw_quiet_treated(7)
    got = sp.conformal_ite_multidp(train, *stage, test_data=test, alpha=0.1)
    assert _covered(got.intervals_per_stage[0], effect) < 0.87
    # the propensity-weighted interval keeps its level on the same rows
    ite = sp.conformal_ite_interval(
        train,
        "y",
        "d",
        ["x"],
        X_test=test[["x"]].to_numpy(),
        alpha=0.1,
        model=LinearRegression(),
        random_state=0,
    )
    assert _covered(np.column_stack([ite.lower, ite.upper]), effect) >= 0.9
