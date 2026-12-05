"""sp.garch fixes from the December 2026 book problem reports.

Reference numbers are Stata 18 ``arch`` (and R 4.5 for the risk measures
and the Jarque-Bera test) on the simulated series built here; each series
was written with ``float_format='%.17g'`` and read by Stata with ``import
delimited ..., asdouble`` followed by ``tsset t``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries import _garch_numerics as gn
from statspai.timeseries.garch import garch_loglik


def _sim(T, mu, omega, a, b, ar=0.0, nu=None, seed=0, burn=200):
    """AR(1)-GARCH(1,1) with normal or unit-variance Student t shocks."""
    rng = np.random.default_rng(seed)
    n = T + burn
    if nu:
        z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    else:
        z = rng.standard_normal(n)
    s2 = np.empty(n)
    e = np.empty(n)
    u = np.zeros(n)
    s2[0] = omega / max(1 - a - b, 0.01)
    e[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, n):
        s2[t] = omega + a * e[t - 1] ** 2 + b * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z[t]
        u[t] = ar * u[t - 1] + e[t]
    return mu + u[burn:]


@pytest.fixture(scope="module")
def tiny_t():
    # daily-return scale: omega about 4e-6
    return _sim(1500, 5e-4, 2e-6, 0.08, 0.9, ar=0.05, nu=6, seed=11)


@pytest.fixture(scope="module")
def tiny_n():
    return _sim(1500, 3e-4, 2e-6, 0.06, 0.92, seed=12)


@pytest.fixture(scope="module")
def igarch():
    # the likelihood rises beyond alpha + beta = 1
    return _sim(400, 0.5, 0.05, 0.25, 0.78, ar=0.5, seed=2, burn=0)


def _quiet(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sp.garch(*args, **kw)


# ---------------------------------------------------------------- OIM SEs
class TestStandardErrorsAtSmallOmega:
    def test_general_path_matches_stata(self, tiny_t):
        # arch y, ar(1) arch(1) garch(1) distribution(t) vce(oim)
        # ll 4881.5884095384; the se of nu is the delta method on Stata's
        # lndfm2 (b 1.41520087475, se .222714198082).
        g = sp.garch(tiny_t, ar=1, dist="t")
        stata = {
            "mu": 0.00022457976154,
            "ar[1]": 0.0268583456747,
            "omega": 1.51046984986e-06,
            "alpha[1]": 0.0233965919734,
            "beta[1]": 0.0306288254086,
            "nu": np.exp(1.41520087475) * 0.222714198082,
        }
        # numerical Hessians on both sides, and stop points that differ
        # along the flat omega/beta direction (observed <= 3e-5)
        np.testing.assert_allclose(
            g.std_errors[list(stata)].to_numpy(), list(stata.values()), rtol=2e-4
        )
        assert g.log_likelihood >= 4881.5884095384 - 1e-8

    def test_plain_path_matches_stata(self, tiny_n):
        # arch y, arch(1) garch(1) vce(oim); ll 4810.0275696536
        g = sp.garch(tiny_n)
        stata = [0.000246431017034, 1.44634780064e-06, 0.0121580619197, 0.0221019669913]
        # Hessian by differences of the analytic score (observed 1e-5)
        np.testing.assert_allclose(g.std_errors.to_numpy(), stata, rtol=1e-4)
        assert g.log_likelihood == pytest.approx(4810.0275696536, abs=1e-6)

    @pytest.mark.parametrize("kw", [{}, {"ar": 1, "dist": "t"}])
    def test_standard_errors_follow_a_rescaling(self, tiny_t, kw):
        c = 100.0
        a, b = sp.garch(tiny_t, **kw), sp.garch(c * tiny_t, **kw)
        power = {"mu": 1, "omega": 2}
        f = np.array([c ** power.get(n, 0) for n in a.params.index])
        # the two searches stop at optimiser tolerance, not rounding
        np.testing.assert_allclose(b.std_errors / f, a.std_errors, rtol=1e-4)


# ------------------------------------------------- stationarity boundary
class TestStationarityBoundary:
    STATA_B = [0.443330040822, 0.477396124671, 0.136380047178, 0.279895106784,
               0.720104893216]  # fmt: skip
    STATA_SE = {
        "oim": [0.169493004093, 0.0468535103002, 0.0594666234294,
                0.0422631814915, 0.0422631814915],
        "opg": [0.186213147766, 0.044891992788, 0.0723808793173,
                0.053477234148, 0.053477234148],
    }  # fmt: skip

    @pytest.mark.parametrize("vce", ["oim", "opg"])
    def test_constrained_optimum_matches_stata(self, igarch, vce):
        # constraint 1 [ARCH]L.arch + [ARCH]L.garch = 1
        # arch y, ar(1) arch(1) garch(1) vce(`vce') constraints(1)
        # ll -1128.7808958765 (unconstrained arch: -1127.6618, alpha + beta
        # = 1.0417)
        with pytest.warns(RuntimeWarning, match="stationarity boundary"):
            g = sp.garch(igarch, ar=1, vce=vce)
        # ours is 3.7e-7 higher; the ridge is flat (observed 1.1e-4)
        assert g.log_likelihood >= -1128.7808958765 - 1e-9
        assert g.log_likelihood == pytest.approx(-1128.7808958765, abs=1e-5)
        np.testing.assert_allclose(g.params.to_numpy(), self.STATA_B, rtol=3e-4)
        np.testing.assert_allclose(
            g.std_errors.to_numpy(), self.STATA_SE[vce], rtol=1e-3
        )
        assert g.persistence == pytest.approx(1.0, abs=1e-12)
        assert g.diagnostics["stationarity_boundary"] is True
        assert g.diagnostics["multiplier"] > 0

    def test_gjr_boundary_matches_stata(self, igarch):
        # constraint 2 [ARCH]L.arch + 0.5*[ARCH]L.tarch + [ARCH]L.garch = 1
        # arch y, ar(1) arch(1) tarch(1) garch(1) vce(oim) constraints(2)
        # ll -1127.8232107833; alpha = arch + tarch, gamma = -tarch
        with pytest.warns(RuntimeWarning, match="alpha \\+ gamma/2 \\+ beta"):
            g = sp.garch(igarch, ar=1, model="gjr")
        assert g.log_likelihood >= -1127.8232107833 - 1e-9
        b = {
            "mu": 0.378880167391,
            "ar[1]": 0.481193505749,
            "omega": 0.146230879951,
            "alpha[1]": 0.343724924284 - 0.11734621791,
            "gamma[1]": 0.11734621791,
            "beta[1]": 0.714948184671,
        }
        se = {
            "mu": 0.175869031664,
            "ar[1]": 0.0467696617215,
            "omega": 0.0616062730932,
            "gamma[1]": 0.0850580848394,
            "beta[1]": 0.0413479840697,
        }
        # ours is 1.6e-6 higher on a flat ridge (observed 1e-3 in gamma)
        np.testing.assert_allclose(g.params[list(b)], list(b.values()), rtol=2e-3)
        np.testing.assert_allclose(g.std_errors[list(se)], list(se.values()), rtol=2e-3)
        assert g.persistence == pytest.approx(1.0, abs=1e-12)

    def test_constrained_covariance_is_singular_along_the_constraint(self, igarch):
        g = _quiet(igarch, ar=1)
        v = np.ones(2)  # alpha + beta is fixed, so its variance is zero
        V = g.vcov.loc[["alpha[1]", "beta[1]"], ["alpha[1]", "beta[1]"]].to_numpy()
        assert abs(v @ V @ v) <= 1e-10 * float(np.trace(V))

    def test_interior_fit_has_no_boundary_report(self, tiny_n):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            g = sp.garch(tiny_n)
        assert g.diagnostics is None and g.persistence < 1


# ---------------------------------------------------------------- search
def test_search_reaches_the_high_persistence_maximum():
    # Stata 18 arch stops at 3035.0417 with arch = -0.0066 (outside the
    # region), so there is no reference optimum. The true statement: the
    # maximum is at least the likelihood at any feasible point, here the
    # point at which releases through 1.47 stopped (alpha at zero).
    y = _sim(1000, 3e-4, 2e-6, 0.03, 0.96, nu=3.5, seed=2)
    old_point = [4.38841958e-04, 2.03576064e-05, 5.89965522e-15, 8.50063424e-01]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # not on a bound
        g = sp.garch(y)
    assert g.log_likelihood >= garch_loglik(y, old_point) + 0.7
    assert g.log_likelihood == pytest.approx(garch_loglik(y, g.coef), abs=1e-9)


def test_student_t_fit_is_converged(tiny_t):
    # A converged maximum: every score times its standard error is small
    # (the Newton step is a negligible fraction of a standard error).
    g = sp.garch(tiny_t, ar=1, dist="t")
    var0 = float(np.var(tiny_t))
    scale = np.array([np.sqrt(var0), 1, var0, 1, 1, 1])
    from statspai.timeseries.garch import _general_filter

    def terms(th):
        return _general_filter(th, tiny_t, 1, 1, True, 1, "t", "stata")[3]

    score = gn.numeric_scores(terms, g.coef, scale).sum(axis=0)
    assert np.max(np.abs(score * g.std_errors.to_numpy())) < 1e-5
    # Stata arch ..., ar(1) arch(1) garch(1) distribution(t): ll
    # 4881.5884095384 at default tolerances
    assert g.log_likelihood >= 4881.5884095384 - 1e-8


# ------------------------------------------------------------ mean= input
class TestMeanSpellings:
    def test_constant_and_zero(self, tiny_n):
        y = tiny_n[:400]
        a, b = _quiet(y, mean="constant"), _quiet(y, mean=True)
        assert a.log_likelihood == b.log_likelihood
        c, d = _quiet(y, mean="zero"), _quiet(y, mean=False)
        assert c.log_likelihood == d.log_likelihood and "mu" not in c.params

    def test_unknown_spelling_lists_the_allowed_values(self, tiny_n):
        with pytest.raises(MethodIncompatibility, match="'constant' or 'zero'"):
            sp.garch(tiny_n, mean="ar")
        with pytest.raises(MethodIncompatibility):
            sp.garch(tiny_n, mean=2)


# ------------------------------------------------------- VaR and shortfall
class TestRiskMeasures:
    MU, SIGMA, NU = -0.000601, 0.0078243, 5.751

    def test_upper_tail_matches_tsay_rmeasure(self):
        # R 4.5.2, Tsay's RMeasure (fGarch qstd / dstd for the t):
        # norm 0.99: VaR 0.0176010436708577 ES 0.0202524356242517
        # std  0.99: VaR 0.0195487930477393 ES 0.0254204454774439
        # std  0.95: VaR 0.0117737982438850 ES 0.0167623645232122
        var, es = gn.tail_measures(self.MU, self.SIGMA, 0.99, None)
        np.testing.assert_allclose(
            [var, es], [0.0176010436708577, 0.0202524356242517], rtol=1e-12
        )
        var, es = gn.tail_measures(self.MU, self.SIGMA, 0.99, self.NU)
        np.testing.assert_allclose(
            [var, es], [0.0195487930477393, 0.0254204454774439], rtol=1e-10
        )
        var, es = gn.tail_measures(self.MU, self.SIGMA, 0.95, self.NU)
        np.testing.assert_allclose(
            [var, es], [0.0117737982438850, 0.0167623645232122], rtol=1e-10
        )

    def test_lower_tail_matches_numerical_integration(self):
        # R: q <- qstd(0.01, nu=5.751); mu + sigma * q and
        # mu + sigma * integrate(z * dstd(z, nu), -Inf, q) / 0.01
        var, es = gn.tail_measures(self.MU, self.SIGMA, 0.01, self.NU)
        np.testing.assert_allclose(
            [var, es], [-0.0207507930477393, -0.0266224455678732], rtol=1e-8
        )

    def test_one_step_methods(self, tiny_t):
        g = sp.garch(tiny_t, ar=1, dist="t")
        m, s, nu = g.forecast_mean(1)[0], np.sqrt(g.forecast(1)[0]), g.nu
        c = np.sqrt((nu - 2) / nu)
        # the 1.47 formula, unchanged for horizon=1
        assert g.value_at_risk(0.01) == m + s * float(stats.t.ppf(0.01, nu) * c)
        qt = stats.t.ppf(0.01, nu)
        es = m - s * c * stats.t.pdf(qt, nu) / 0.01 * (nu + qt**2) / (nu - 1)
        assert g.expected_shortfall(0.01) == pytest.approx(es, rel=1e-12)
        assert g.expected_shortfall(0.01) < g.value_at_risk(0.01)

    def test_horizon_variance_of_an_ar1_sum(self, tiny_t):
        g = _quiet(tiny_t, ar=1)
        rho = float(g.ar[0])
        s2 = g.forecast(2)
        # y_{T+1} + y_{T+2}: eps_{T+1} enters twice, (1 + rho) in all
        sd = np.sqrt((1 + rho) ** 2 * s2[0] + s2[1])
        m = g.forecast_mean(2).sum()
        assert g.value_at_risk(0.05, horizon=2) == pytest.approx(
            m + sd * stats.norm.ppf(0.05), rel=1e-12
        )

    def test_horizon_without_ar_sums_the_variances(self, tiny_n):
        g = sp.garch(tiny_n)
        sd = np.sqrt(g.forecast(15).sum())
        m = 15 * g.mu
        assert g.expected_shortfall(0.99, horizon=15) == pytest.approx(
            m + sd * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, rel=1e-12
        )

    def test_bad_arguments(self, tiny_n):
        g = sp.garch(tiny_n)
        with pytest.raises(MethodIncompatibility):
            g.expected_shortfall(0.5)
        with pytest.raises(MethodIncompatibility):
            g.value_at_risk(0.01, horizon=0)
        with pytest.raises(MethodIncompatibility):
            g.value_at_risk(1.0)


# ---------------------------------------------------------- Jarque-Bera
def test_jarque_bera_matches_tseries():
    # R: tseries::jarque.bera.test(x); X-squared 23.4451348923086,
    # p-value 8.10874502332748e-06
    x = np.random.default_rng(5).standard_t(5, 200)
    out = gn.jarque_bera(x)
    assert out["statistic"] == pytest.approx(23.4451348923086, rel=1e-12)
    assert out["pvalue"] == pytest.approx(8.10874502332748e-06, rel=1e-9)
    assert out["df"] == 2 and out["n"] == 200


def test_normality_test_reads_the_standardised_residuals(tiny_n):
    g = sp.garch(tiny_n)
    out = g.normality_test()
    assert out == gn.jarque_bera(g.std_residuals)
    z = g.std_residuals - g.std_residuals.mean()
    assert out["kurtosis"] == pytest.approx(
        np.mean(z**4) / np.mean(z**2) ** 2, rel=1e-12
    )
