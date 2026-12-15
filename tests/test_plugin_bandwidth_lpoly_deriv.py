"""Direct plug-in bandwidths of sp.kdensity and sp.lpoly, and the derivative
estimates of sp.lpoly(deriv=): formulas, large-sample limits, edge cases.
Equality with KernSmooth and nprobust is in
``tests/reference_parity/test_smoothers_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.polynomial import hermite_e
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.nonparametric._plugin_bw import density_functional


# ---- plug-in, density ------------------------------------------------------
def test_density_functional_is_the_double_sum():
    """psi_4 at g: n^-2 g^-5 sum_ij phi''''((x_i - x_j) / g). The power of
    the bandwidth is r + 1 = 5 (dividing by another power, or with another
    constant than 1/sqrt(2 pi) in phi, changes the bandwidth's rate)."""
    x = np.random.default_rng(0).normal(size=30)
    u = (x[:, None] - x[None]) / 0.7
    phi4 = (u**4 - 6 * u**2 + 3) * stats.norm.pdf(u)
    want = phi4.sum() / 30**2 / 0.7**5
    assert density_functional(x, 4, 0.7) == pytest.approx(want, rel=1e-12)
    # the density's own integral: psi_4 = 3 / (8 sqrt(pi) sd^5) for a normal
    big = np.random.default_rng(1).normal(0, 2, 4000)
    truth = 3 / (8 * np.sqrt(np.pi) * 2**5)
    assert density_functional(big, 4, 0.8) == pytest.approx(truth, rel=0.25)


def test_density_dpi_approaches_the_optimum():
    """For normal data the optimal bandwidth is (4/3)^(1/5) sd n^(-1/5); for
    a mixture, the one with the true psi_4. 4,000 observations."""
    rng = np.random.default_rng(2)
    n = 4000
    x = rng.normal(0, 3, n)
    h = sp.kdensity(pd.DataFrame({"x": x}), "x", bw_method="dpi").bandwidth
    assert h == pytest.approx((4 / 3) ** 0.2 * 3 * n**-0.2, rel=0.05)

    two = np.where(rng.uniform(size=n) < 0.5, -3, 3) + rng.normal(size=n)
    grid = np.linspace(-9, 9, 4001)
    f2 = sum(0.5 * ((grid - m) ** 2 - 1) * stats.norm.pdf(grid - m) for m in (-3, 3))
    psi4 = np.sum(f2**2) * (grid[1] - grid[0])
    best = (1 / (2 * np.sqrt(np.pi)) / psi4 / n) ** 0.2
    d = pd.DataFrame({"x": two})
    h = sp.kdensity(d, "x", bw_method="dpi").bandwidth
    # the pilot stages start from a normal reference of sd 3.2, so some
    # oversmoothing is left; KernSmooth::dpik gives the same number
    assert best < h < 1.12 * best
    # the normal reference does not see the two modes
    assert sp.kdensity(d, "x", bw_method="silverman").bandwidth > 1.5 * best


def test_density_dpi_is_equivariant_and_rescales_by_kernel():
    x = np.random.default_rng(3).gamma(3.0, size=200)
    d = pd.DataFrame({"x": x, "s": 10 * x + 4})
    h = sp.kdensity(d, "x", bw_method="dpi").bandwidth
    assert sp.kdensity(d, "s", bw_method="dpi").bandwidth == pytest.approx(10 * h)
    e = sp.kdensity(d, "x", bw_method="dpi", kernel="epanechnikov").bandwidth
    # canonical bandwidths: [R(K)/mu2^2]^(1/5) is 15^(1/5) and (2 sqrt(pi))^(-1/5)
    assert e / h == pytest.approx(15**0.2 * (2 * np.sqrt(np.pi)) ** 0.2, rel=1e-9)


# ---- plug-in, regression ---------------------------------------------------
def test_regression_dpi_approaches_the_optimum():
    """m = sin(2 pi x) on uniform x, noise sd 0.4: the optimum is [R(K) s2 /
    (int m''^2 n)]^(1/5), int m''^2 = (2 pi)^4 / 2. Average over ten samples
    of 1,000; the pilot estimate of the curvature is biased by a few %."""
    rng, n, out = np.random.default_rng(4), 1000, []
    for _ in range(10):
        x = rng.uniform(size=n)
        y = np.sin(2 * np.pi * x) + rng.normal(0, 0.4, n)
        d = pd.DataFrame({"x": x, "y": y})
        out.append(sp.lpoly(d, "y", "x", bandwidth="dpi", kernel="gaussian").bandwidth)
    best = (0.4**2 / (2 * np.sqrt(np.pi)) / ((2 * np.pi) ** 4 / 2) / n) ** 0.2
    assert np.mean(out) == pytest.approx(best, rel=0.12)


# ---- derivatives -----------------------------------------------------------
@pytest.fixture(scope="module")
def cubic():
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"x": rng.uniform(-1, 2, 120)})
    d["p"] = 1 - d.x + 2 * d.x**2 - 0.5 * d.x**3
    d["y"] = d.p + rng.normal(0, 0.3, 120)
    return d


def test_derivatives_of_a_cubic_are_exact(cubic):
    at = np.array([-0.5, 0.3, 1.4])
    true = [
        1 - at + 2 * at**2 - 0.5 * at**3,
        -1 + 4 * at - 1.5 * at**2,
        4 - 3 * at,
        np.full(3, -3.0),
    ]
    for v, want in enumerate(true):
        fit = sp.lpoly(cubic, "p", "x", degree=3, deriv=v, bandwidth=0.9, grid=at)
        np.testing.assert_allclose(fit.fitted, want, atol=1e-8)
        assert fit.deriv == v


def test_derivative_at_infinite_bandwidth_is_the_global_slope(cubic):
    fit = sp.lpoly(cubic, "y", "x", degree=1, deriv=1, bandwidth=1e6, grid=[0.0, 1.0])
    ols = sp.regress("y ~ x", cubic, robust="hc1")
    np.testing.assert_allclose(fit.fitted, ols.params["x"], rtol=1e-9)
    np.testing.assert_allclose(fit.se, ols.std_errors["x"], rtol=1e-8)


def test_deriv_zero_is_the_default(cubic):
    a = sp.lpoly(cubic, "y", "x", degree=2, bandwidth=0.7)
    b = sp.lpoly(cubic, "y", "x", degree=2, bandwidth=0.7, deriv=0)
    np.testing.assert_array_equal(a.fitted, b.fitted)
    np.testing.assert_array_equal(a.se, b.se)
    assert "Derivative" not in a.summary()


# ---- errors ----------------------------------------------------------------
def test_bad_options_are_typed_errors(cubic):
    for deriv in (2, -1, 0.5, True):
        with pytest.raises(MethodIncompatibility, match="deriv"):
            sp.lpoly(cubic, "y", "x", degree=1, deriv=deriv)
    with pytest.raises(MethodIncompatibility, match="degree"):
        sp.lpoly(cubic, "y", "x", degree=2, bandwidth="dpi")
    with pytest.raises(MethodIncompatibility, match="unweighted"):
        sp.kdensity(cubic.assign(w=1.0), "x", weights="w", bw_method="dpi")
    tied = pd.DataFrame({"x": np.r_[np.zeros(60), np.arange(20)]})
    with pytest.raises(DataInsufficient, match="interquartile"):
        sp.kdensity(tied, "x", bw_method="dpi")


def test_hermite_convention():
    """He_4(u) = u^4 - 6 u^2 + 3, the polynomial of phi''''."""
    c = hermite_e.herme2poly([0, 0, 0, 0, 1])
    np.testing.assert_allclose(c, [3, 0, -6, 0, 1])
