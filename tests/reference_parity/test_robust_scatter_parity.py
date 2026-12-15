"""Robust covariance and the skew-t distribution against R.

``_fixtures/_generate_robust_cov_parity.R`` (robustbase, rrcov, MASS) on 48
bivariate points, 6 of them outliers: few enough for both sides to search all
elemental subsets. ``_generate_skew_t_parity.R`` (sn).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from statspai.multivariate import robust_cov, skew_t, skew_t_fit

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def ref():
    path = FIX / "robust_cov_parity.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sn():
    path = FIX / "skew_t_parity.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _check(fit, want, rtol):
    np.testing.assert_allclose(fit.center, want["center"], rtol=rtol)
    np.testing.assert_allclose(np.ravel(fit["cov"]), want["cov"], rtol=rtol)


def test_mcd_is_robustbase(ref):
    fit = robust_cov(ref["x"], "mcd")
    _check(fit, ref["mcd"], 1e-10)
    np.testing.assert_allclose(np.ravel(fit.raw_cov), ref["mcd"]["raw_cov"], rtol=1e-10)
    np.testing.assert_array_equal(np.asarray(fit.weights), ref["mcd"]["weights"])
    fit = robust_cov(ref["x"], "mcd", coverage=0.75)
    np.testing.assert_allclose(np.ravel(fit["cov"]), ref["mcd75"]["cov"], rtol=1e-10)


def test_ogk_is_robustbase(ref):
    fit = robust_cov(ref["x"], "ogk")
    _check(fit, ref["ogk"], 1e-10)
    np.testing.assert_allclose(np.ravel(fit.raw_cov), ref["ogk"]["raw_cov"], rtol=1e-10)


@pytest.mark.parametrize(
    "method, rtol",
    [
        ("s", 1e-7),
        ("mm", 1e-4),  # CovMMest stops its reweighting after a coarse change
        ("m", 1e-9),
    ],
)
def test_iterative_estimators_are_rrcov(ref, method, rtol):
    _check(robust_cov(ref["x"], method), ref[method], rtol)


def test_t_scatter_is_mass(ref):
    _check(robust_cov(ref["x"], "t", dof=5), ref["t"], 1e-9)


# ------------------------------------------------------------------ skew-t

XI, OMEGA, ALPHA = [0.1, -0.2], [[1, 0.4], [0.4, 2]], [1.5, -0.8]


def test_skew_t_law_is_sn(sn):
    st, normal = skew_t(XI, OMEGA, ALPHA, 5), skew_t(XI, OMEGA, ALPHA)
    np.testing.assert_allclose(st.pdf(sn["q"]), sn["dst"], rtol=1e-11)
    np.testing.assert_allclose(normal.pdf(sn["q"]), sn["dsn"], rtol=1e-10)
    # Multivariate probabilities by quasi-Monte Carlo on our side, to the
    # 1e-5 the docstring states. sn's normal values are exact here (2-d
    # quadrature agrees to 1e-15); ours are 6e-7 to 3e-6 off depending on
    # the QMC seed, SciPy version and platform (2.1e-6 on Linux CI)
    np.testing.assert_allclose(st.cdf(sn["q"]), sn["pst"], atol=2e-5)
    np.testing.assert_allclose(normal.cdf(sn["q"]), sn["psn"], atol=1e-5)
    np.testing.assert_allclose(st.mean(), sn["mean"], rtol=1e-12)
    np.testing.assert_allclose(np.ravel(st.cov()), sn["vcov"], rtol=1e-12)


def test_univariate_skew_t_and_portfolio_are_sn(sn):
    one = skew_t(0.1, 1.3**2, 2.0, 4)
    np.testing.assert_allclose(one.pdf([-1, 0, 2]), sn["u"]["pdf"], rtol=1e-11)
    np.testing.assert_allclose(one.cdf([-1, 0, 2]), sn["u"]["cdf"], atol=1e-9)
    np.testing.assert_allclose(one.ppf([0.01, 0.5, 0.99]), sn["u"]["q"], rtol=1e-6)
    p = skew_t(XI, OMEGA, ALPHA, 5).affine([0.3, 0.7], shift=0.5)
    loc, omega, slant, df = sn["affine"]
    got = [p.location[0], np.sqrt(p.scale[0, 0]), p.slant[0], p.dof]
    np.testing.assert_allclose(got, [loc, omega, slant, df], rtol=1e-12)


@pytest.mark.parametrize("family, key", [("skew_t", "ST"), ("skew_normal", "SN")])
def test_skew_t_fit_is_selm(sn, family, key):
    fit = skew_t_fit(np.array(sn["y"]), family)
    want = sn[key]
    assert fit.loglik == pytest.approx(want["loglik"], abs=1e-6)
    # selm stops at a relative change of the likelihood of about 1e-8
    np.testing.assert_allclose(fit.coef["estimate"], want["dp"], rtol=2e-3)
    np.testing.assert_allclose(fit.coef["se"], want["se"], rtol=2e-2)
