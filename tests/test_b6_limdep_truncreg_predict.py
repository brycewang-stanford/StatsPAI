"""``sp.truncreg`` predictions deep in the tail (MUS ch. 19, batch 6 H1).

On expenditures in dollars ``x'b / sigma`` reaches -20; the old conditional
mean ``m + s phi(lo) / (1 - Phi(lo))`` divided by ``1 - Phi(20) = 0`` and
returned ``inf``. The reference numbers are Stata 18 MP:

* MUS ``mus219mepsambexp`` (``ambexp > 0``):
  ``truncreg ambexp age female educ blhisp totchr ins, ll(0) vce(robust)``
  then ``predict e(0,.)``, ``ystar(0,.)``, ``pr(5000,10000)``,
  ``e(5000,10000)`` on the rows with the smallest, second-smallest, median
  and largest ``xb`` (sorted by ``xb``).
* the synthetic sample of :func:`_synthetic` written with ``%.17g``:
  ``truncreg y x1 x2, ll(0) vce(robust) from(B, copy) iterate(0)`` at the
  StatsPAI estimates ``B``, then ``predict e(0,.)``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp
from statspai.exceptions import NumericalInstability
from statspai.regression.truncreg import _normal_interval_moments

# Stata: e(sigma) and the predictions on four MUS rows
MUS_SIGMA = 17536.03745943871
MUS_XB = np.array(
    [
        -361649.01927770209,
        -355905.30220075801,
        -219299.66743567382,
        76354.916743512556,
    ]
)
MUS_E = np.array(
    [
        846.35450554837007,
        859.88413274794584,
        1384.8636005383742,
        76355.451296828469,
    ]
)
MUS_YSTAR = np.array(
    [
        7.1929917131551803e-92,
        6.0398604938269979e-89,
        4.8139759337255421e-33,
        76354.941353001414,
    ]
)
# pr(5000,10000) / e(5000,10000) on the last row (Stata underflows to 0 /
# missing on the three tail rows)
MUS_PR_LAST = 0.000053586381912385856
MUS_E2_LAST = 7955.8239197892399


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    x1 = np.round(rng.normal(size=n), 6)
    x2 = (rng.uniform(size=n) < 0.4).astype(float)
    y = np.round(np.exp(6.5 + 0.3 * x1 + 0.3 * x2 + 0.85 * rng.normal(size=n)), 2)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_conditional_mean_matches_stata_in_the_far_tail():
    # x'b / sigma from -20.6 to 4.4; Stata's lnnormal-based e(0,.)
    e = _normal_interval_moments(MUS_XB, MUS_SIGMA, 0.0, np.inf, "e")
    np.testing.assert_allclose(e, MUS_E, rtol=1e-10)


def test_ystar_and_interval_statistics_match_stata():
    ys = _normal_interval_moments(MUS_XB, MUS_SIGMA, 0.0, np.inf, "ystar")
    np.testing.assert_allclose(ys, MUS_YSTAR, rtol=1e-9)
    pr = _normal_interval_moments(MUS_XB[3:], MUS_SIGMA, 5000.0, 10000.0, "pr")
    np.testing.assert_allclose(pr, [MUS_PR_LAST], rtol=1e-12)
    e2 = _normal_interval_moments(MUS_XB[3:], MUS_SIGMA, 5000.0, 10000.0, "e")
    np.testing.assert_allclose(e2, [MUS_E2_LAST], rtol=1e-12)


@pytest.mark.parametrize(
    "a, b",
    [(0.0, np.inf), (-np.inf, 0.0), (-1.0, 2.0), (0.5, 3.0), (-3.0, -0.5)],
)
def test_matches_direct_formula_where_it_is_accurate(a, b):
    # |limits - m| / s <= 4: the textbook ratio has no cancellation there
    m = np.linspace(-2.0, 2.0, 21)
    s = 1.3
    lo, hi = (a - m) / s, (b - m) / s
    P = special.ndtr(hi) - special.ndtr(lo)
    phi_lo = np.where(np.isfinite(lo), np.exp(-0.5 * lo**2), 0.0) / np.sqrt(2 * np.pi)
    phi_hi = np.where(np.isfinite(hi), np.exp(-0.5 * hi**2), 0.0) / np.sqrt(2 * np.pi)
    np.testing.assert_allclose(
        _normal_interval_moments(m, s, a, b, "pr"), P, rtol=1e-12
    )
    np.testing.assert_allclose(
        _normal_interval_moments(m, s, a, b, "e"),
        m + s * (phi_lo - phi_hi) / P,
        rtol=1e-11,
        atol=1e-12,
    )


def test_lower_tail_mirrors_upper_tail():
    # E(y | y < b) for m far above b is the mirror image of E(y | y > a)
    m = np.array([50.0, 200.0, 1e4])
    up = _normal_interval_moments(-m, 2.0, 0.0, np.inf, "e")
    down = _normal_interval_moments(m, 2.0, -np.inf, 0.0, "e")
    np.testing.assert_allclose(down, -up, rtol=1e-14)
    # and E(y | y > 0) -> 0 from above at the rate s^2 / |m|
    # (1 - 2 s^2 / m^2 + ...)
    assert np.all(np.abs(up * m / 4.0 - 1.0) < 3.0 * (2.0 / m) ** 2)


def test_truncreg_predict_e_matches_stata_at_the_same_estimates():
    d = _synthetic()
    fit = sp.truncreg(d, formula="y ~ x1 + x2", ll=0, robust="robust")
    e = np.asarray(fit.predict(what="e"), dtype=float)
    xb = np.asarray(fit.predict(what="xb"), dtype=float)
    sigma = float(np.exp(fit.params["ln_sigma"]))
    # tail rows exist (xb / sigma < -8.3 is where 1 - Phi(lo) underflowed)
    assert (xb / sigma).min() < -15
    assert np.all(np.isfinite(e))
    assert np.all(e > 0)
    np.testing.assert_allclose(
        e, _normal_interval_moments(xb, sigma, 0.0, np.inf, "e"), rtol=1e-14
    )
    # Stata at B = StatsPAI's estimates (rows 1-3); the fit is reproducible
    # to ~1e-9, which moves e(0,.) by less than 1e-7
    np.testing.assert_allclose(
        e[:3],
        [972.50010905766976, 1171.6736160774963, 1541.9643766856389],
        rtol=1e-7,
    )


def test_missing_index_gives_nan_and_bad_scale_raises():
    out = _normal_interval_moments(np.array([np.nan, -1e6]), 1.0, 0.0, np.inf, "e")
    assert np.isnan(out[0])
    # E(y | y > 0) for m = -1e6, s = 1 is s^2 / |m| to first order
    np.testing.assert_allclose(out[1], 1e-6, rtol=1e-11)
    with pytest.raises(NumericalInstability):
        _normal_interval_moments(np.zeros(2), 0.0, 0.0, np.inf, "e")
    with pytest.raises(ValueError):
        _normal_interval_moments(np.zeros(2), 1.0, 1.0, 0.0, "e")
