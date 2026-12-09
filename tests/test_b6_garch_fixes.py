"""Batch 6 book reports on ``sp.garch``.

* Cryer & Chan A1: GARCH(2,2) with ``constraints='positive_variance'``
  stopped at a local maximum (ll -475.169) below Stata's (-467.837); with
  only ``omega`` free no starting value had a positive variance path.
* Hamilton H1: OIM and robust standard errors of a regression with ARCH
  errors differed from Stata's by 5e-5 / 1.2e-4, the truncation error of
  the central-difference Hessian.

Reference numbers: Stata 18 MP ``arch``; the series are read with
``import delimited ..., asdouble`` (the commands are next to each number).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.timeseries import _garch_numerics as gn
from statspai.timeseries import _garch_pocket as gp
from tests.test_book_dec08_garch import _fedfunds


def _cryer_garch11() -> np.ndarray:
    """Cryer & Chan's simulated GARCH(1,1) of Exhibit 12.12, as the book
    port draws it (omega 0.02, alpha 0.05, beta 0.9, 500 observations
    after 100 burn-in draws)."""
    rng = np.random.default_rng(1234567)
    omega, alpha, beta, ntrans, n = 0.02, 0.05, 0.9, 100, 500
    s2 = omega / (1 - alpha - beta)
    e = rng.standard_normal(n + ntrans)
    x = np.zeros(n + ntrans)
    sig = np.zeros(n + ntrans)
    x[0], sig[0] = rng.normal(0, np.sqrt(s2)), s2
    for i in range(1, n + ntrans):
        sig[i] = omega + alpha * x[i - 1] ** 2 + beta * sig[i - 1]
        x[i] = e[i] * np.sqrt(sig[i])
    return x[ntrans:]


@pytest.fixture(scope="module")
def cryer() -> np.ndarray:
    return _cryer_garch11()


def test_garch22_positive_variance_reaches_the_maximum_beyond_the_unit_circle(cryer):
    with pytest.warns(RuntimeWarning, match="explosive"):
        g = sp.garch(cryer, p=2, q=2, mean=False, constraints="positive_variance")
    # Stata 18: arch x, noconstant arch(1/2) garch(1/2) technique(bfgs 50 nr
    # 200) nrtolerance(1e-7) tolerance(1e-12) ltolerance(1e-14) vce(oim)
    # converges (conv 1) at ll -467.836508438761; started at our estimate
    # with iterate(0) Stata's ll is -467.836508420467, and technique(nr)
    # from there backs up 50 times without improving it.
    assert g.log_likelihood == pytest.approx(-467.836508420467, abs=1e-8)
    assert g.log_likelihood >= -467.836508438761
    stata_b = {
        "omega": 0.0675191692938498,
        "alpha[1]": 0.0870154119183659,
        "alpha[2]": 0.0558642653686175,
        "beta[1]": -0.164692107414862,
        "beta[2]": 0.852914950154432,
    }
    # Stata's stopping point is 1.8e-8 below the maximum, yet 1e-4 away from
    # it: the likelihood is that sharply curved along the explosive root
    np.testing.assert_allclose(
        g.params[list(stata_b)].to_numpy(), list(stata_b.values()), rtol=3e-4
    )
    # the lagged-variance polynomial has a root just outside the unit circle
    stata_root = gp.largest_root(np.array([stata_b["beta[1]"], stata_b["beta[2]"]]))
    assert g.diagnostics["explosive_root"] == pytest.approx(stata_root, abs=1e-4)
    assert 1.0 < g.diagnostics["explosive_root"] < 1.02


def test_garch22_fixed_variance_lags_with_omega_free_matches_stata(cryer):
    fixed = {
        "alpha[1]": 0.0870154,
        "alpha[2]": 0.055863,
        "beta[1]": -0.1646921,
        "beta[2]": 0.852915,
    }
    # before: "no starting value of model='garch' gives a finite likelihood"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the explosive root
        g = sp.garch(
            cryer, p=2, q=2, mean=False, constraints="positive_variance", fixed=fixed
        )
    # Stata 18: the same model with constraint define 21-24 fixing the four
    # coefficients, technique(nr) nrtolerance(1e-9), conv 1:
    # _cons .0675187855854119, e(V)[_cons] 5.8399531817848e-06,
    # ll -467.836508467312
    assert g.params["omega"] == pytest.approx(0.0675187855854119, rel=1e-6)
    assert g.log_likelihood == pytest.approx(-467.836508467312, abs=1e-8)
    se_stata = np.sqrt(5.8399531817848e-06)
    assert g.std_errors["omega"] == pytest.approx(se_stata, rel=1e-5)


def test_stationary_default_is_unchanged_by_the_pocket_search(cryer):
    # the default restrictions keep the nonnegative maximum (beta[2] at 0)
    with pytest.warns(RuntimeWarning, match="boundary"):
        g = sp.garch(cryer, p=2, q=2, mean=False)
    assert g.log_likelihood == pytest.approx(-475.6962717722496, abs=1e-6)
    assert "explosive_root" not in (g.diagnostics or {})


def test_linear_block_fit_recovers_a_feasible_intercept(cryer):
    # for fixed lagged-variance coefficients the variances are linear in
    # omega and the ARCH terms; omega = 0.01 makes them negative
    from statspai.timeseries.garch import _garch_filter

    var0 = float(np.mean(cryer**2))
    th = np.array([0.01, 0.0870154, 0.055863, -0.1646921, 0.852915])

    def s2_of(t):
        return _garch_filter(np.asarray(t, float), cryer, 2, 2, False, "stata")[0]

    def obj(t):
        s2, _, ll, _ = _garch_filter(np.asarray(t, float), cryer, 2, 2, False, "stata")
        if not np.min(s2) > 1e-6 * var0 or not np.all(np.isfinite(ll)):
            return 1e15
        return float(-ll.sum())

    assert np.min(s2_of(th)) < 0
    out = gp.linear_block_fit(th, [0], s2_of, obj, var0, 1e-6 * var0)
    assert out is not None
    # the profile maximum over omega: Stata's constrained fit above
    assert out[0] == pytest.approx(0.0675187855854119, rel=1e-5)
    np.testing.assert_array_equal(out[1:], th[1:])


def test_largest_root_of_the_variance_polynomial():
    # lambda^2 - b1 lambda - b2 with roots 0.5 and -0.8: b1 = -0.3, b2 = 0.4
    assert gp.largest_root(np.array([-0.3, 0.4])) == pytest.approx(0.8)
    assert gp.largest_root(np.array([0.9])) == pytest.approx(0.9)
    assert gp.largest_root(np.zeros(0)) == 0.0
    beta = gp._move_root(np.array([-0.3, 0.4]), 1.01)
    lam = np.sort(np.abs(gp.variance_roots(beta)))
    np.testing.assert_allclose(lam, [0.5, 1.01], rtol=1e-12)


# ---------------------------------------------------------------------------
# Hamilton H1: Richardson-extrapolated Hessian
# ---------------------------------------------------------------------------


def test_fedfunds_regression_arch2_robust_and_oim_match_stata():
    df = _fedfunds()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # persistence > 1
        rob = sp.garch(
            "y", data=df, exog=["Ly"], p=0, q=2,
            constraints="positive_variance", vce="robust", ssc="stata",
        )  # fmt: skip
        oim = sp.garch(
            "y", data=df, exog=["Ly"], p=0, q=2, constraints="positive_variance"
        )
    names = ["mu", "Ly", "omega", "alpha[1]", "alpha[2]"]
    # Stata 18: arch y L.y, arch(1/2) technique(nr) nrtolerance(1e-7)
    # tolerance(1e-12) ltolerance(1e-14) iterate(100) vce(robust); diagonal
    # of e(V) in our order (_cons, L.y, ARCH:_cons, L.arch, L2.arch).
    # Releases through 1.48 were 1.2e-4 off on the first two.
    stata_var_robust = [
        1.53392562033063300e-03,
        7.62891813241284696e-05,
        2.84316480613952404e-05,
        2.90275580579193622e-02,
        6.67199710721385741e-03,
    ]
    np.testing.assert_allclose(
        rob.std_errors[names].to_numpy(), np.sqrt(stata_var_robust), rtol=1e-6
    )
    # vce(oim) (test_book_dec08_garch pins these at 1e-4; they were 5e-5 off)
    stata_se_oim = [
        0.022928321120852722,
        0.003614320350263659,
        0.003666765243076554,
        0.126119748471332782,
        0.068208874720057239,
    ]
    np.testing.assert_allclose(
        oim.std_errors[names].to_numpy(), stata_se_oim, rtol=2e-6
    )


def test_richardson_hessian_removes_the_truncation_error():
    # a likelihood curved on a scale much finer than the parameter (as the
    # mean coefficients of Hamilton's regression): the relative step 1e-4
    # leaves a central-difference error of (2 k h)^2 / 12, about 3e-5 here
    def f(t):
        return np.cos(100.0 * t[0]) + np.cos(50.0 * t[1]) + t[0] * t[1]

    th = np.array([1.0, 0.8])
    exact = np.array(
        [[-1e4 * np.cos(100.0 * th[0]), 1.0],
         [1.0, -2500.0 * np.cos(50.0 * th[1])]]
    )  # fmt: skip
    plain = gn.numeric_hessian(f, th, np.ones(2))
    rich = gn.numeric_hessian(f, th, np.ones(2), richardson=True)
    diag = np.abs(np.diag(exact))
    assert np.max(np.abs(np.diag(plain - exact)) / diag) > 1e-5
    assert np.max(np.abs(np.diag(rich - exact)) / diag) < 1e-7
    assert abs(rich[0, 1] - 1.0) < 1e-6


def test_richardson_falls_back_when_the_wide_step_is_undefined():
    # log is defined right of 1e-7; at x = 2.5e-6 the step is h = 1e-6
    # (1e-4 times the floor 1e-2 of the scale), so x - 2h is inside the
    # domain and x - 4h is not: the plain difference is returned
    def g(t):
        return float(np.log(t[0])) if t[0] > 1e-7 else np.nan

    th = np.array([1.0])
    rich = gn.numeric_hessian(g, th, np.ones(1), richardson=True)
    assert rich[0, 0] == pytest.approx(-1.0, rel=1e-7)
    th0 = np.array([2.5e-6])
    plain = gn.numeric_hessian(g, th0, np.ones(1))
    assert np.all(np.isfinite(plain))
    out = gn.numeric_hessian(g, th0, np.ones(1), richardson=True)
    np.testing.assert_array_equal(out, plain)
