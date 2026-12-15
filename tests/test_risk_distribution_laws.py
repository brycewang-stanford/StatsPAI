"""Generalised hyperbolic and generalised lambda laws: identities, recovery
of known parameters and error handling."""

import numpy as np
import pytest
from scipy import integrate, stats

from statspai.exceptions import ConvergenceWarning, MethodIncompatibility
from statspai.risk import _ghyp as gh
from statspai.risk import _gld as gl
from statspai.risk import (
    compare_distributions,
    fit_distribution,
    rolling_var,
    value_at_risk,
)

GH = {
    "ghyp": np.array([0.1, 0.9, 1.4, 0.2, 0.7]),
    "hyp": np.array([0.1, 0.9, 1.4, -0.3]),
    "nig": np.array([0.1, 0.8, 1.2, -0.3]),
    "vg": np.array([0.1, 1.6, 0.25, 1.2]),
}
GLD = {
    "gld": [np.array([0.1, 2.0, -0.1, -0.2]), np.array([0.1, 2.0, 0.2, 0.3])],
    "gld_rs": [np.array([0.1, -0.5, -0.1, -0.15]), np.array([0.0, 0.2, 0.13, 0.2])],
}


@pytest.fixture(scope="module")
def returns():
    return 0.01 * np.random.default_rng(0).standard_t(5, size=800)


def test_bessel_derivatives():
    z = np.array([1e-3, 0.2, 1.0, 7.0, 60.0])
    for nu in (-1.3, 0.2, 2.5):
        h = 1e-5
        want = (gh.log_kv(nu + h, z) - gh.log_kv(nu - h, z)) / (2 * h)
        got = np.imag(gh.log_kv(complex(nu, 1e-30), z)) / 1e-30
        np.testing.assert_allclose(got, want, rtol=1e-6)
        want = (gh.log_kv(nu, z * (1 + h)) - gh.log_kv(nu, z * (1 - h))) / (2 * h * z)
        got = np.imag(gh.log_kv(nu, z + 1e-30j)) / 1e-30
        np.testing.assert_allclose(got, want, rtol=1e-6)
    long = np.exp(np.random.default_rng(1).uniform(-8, 4, 2000))
    np.testing.assert_allclose(
        gh._order_slope(0.7, long), gh._quadrature(0.7, long)[1], atol=1e-10
    )


@pytest.mark.parametrize("name", ["ghyp", "hyp", "nig"])
def test_hyperbolic_density_is_scipys(name):
    mu, delta, alpha, beta = GH[name][:4]
    lam = {"hyp": 1.0, "nig": -0.5}.get(name, GH[name][-1])
    law = stats.genhyperbolic(lam, alpha * delta, beta * delta, loc=mu, scale=delta)
    x = np.linspace(-8, 9, 31)
    np.testing.assert_allclose(gh.pdf(name, x, GH[name]), law.pdf(x), rtol=1e-11)
    mean, var = gh.moments(name, GH[name])
    assert mean == pytest.approx(law.mean()) and var == pytest.approx(law.var())


@pytest.mark.parametrize("name", list(GH))
def test_hyperbolic_integrals(name):
    theta = GH[name]

    def moment(v, k, a, b):
        return integrate.quad(
            lambda t: t**k * float(gh.pdf(name, t, theta)), a, b, limit=300
        )[0]

    assert gh._law(name, theta).total == pytest.approx(1.0, abs=1e-12)
    p = np.array([1e-7, 0.01, 0.3, 0.5, 0.9, 0.9999])
    q = gh.ppf(name, p, theta)
    np.testing.assert_allclose(gh.cdf(name, q, theta), p, rtol=1e-10)
    for a in (0.01, 0.95):
        x = float(gh.ppf(name, a, theta))
        ends = (-60.0, x) if a < 0.5 else (x, 60.0)
        mass = min(a, 1 - a)
        want = moment(theta, 1, *ends) / mass
        assert gh.tail_mean(name, a, theta) == pytest.approx(want, rel=1e-7)


def test_variance_gamma_is_the_limit_of_the_family():
    mu, alpha, beta, lam = GH["vg"]
    near = np.array([mu, 1e-5, alpha, beta, lam])
    x = np.array([-3.0, -0.5, 0.4, 2.0, 5.0])
    np.testing.assert_allclose(
        gh.pdf("ghyp", x, near), gh.pdf("vg", x, GH["vg"]), rtol=1e-6
    )


@pytest.mark.parametrize("name", list(GH))
def test_hyperbolic_fit_recovers_truth(name):
    theta = GH[name]
    rng = np.random.default_rng(3)
    x = gh.rvs(name, 2000, theta, rng)
    fit = fit_distribution(x, name)
    assert fit.converged
    at_truth = float(np.sum(gh.logpdf(name, x, theta)))
    # twice the gain over the truth is chi-squared with at most 5 df
    assert 0 <= 2 * (fit.loglik - at_truth) < stats.chi2.ppf(0.999, theta.size)
    assert np.all(np.abs(fit.params - theta) < 3.5 * fit.se)
    mean, _ = gh.moments(name, np.asarray(fit.params))
    if name != "vg":  # the ML mean of these laws is the sample mean
        assert mean == pytest.approx(x.mean(), abs=1e-6)


def test_fixed_parameters_and_nesting(returns):
    ghyp = fit_distribution(returns, "ghyp")
    nig = fit_distribution(returns, "nig")
    same = fit_distribution(returns, "ghyp", fixed={"lambda": -0.5})
    assert same.loglik == pytest.approx(nig.loglik, abs=1e-7)
    assert same.aic == pytest.approx(nig.aic, abs=1e-6)
    assert same.se["lambda"] == 0.0 or np.isnan(same.se["lambda"])
    test = ghyp.lr_test(nig)
    assert test["df"] == 1
    stat = 2 * (ghyp.loglik - nig.loglik)
    assert test["pvalue"] == pytest.approx(stats.chi2.sf(stat, 1))
    with pytest.raises(MethodIncompatibility):
        nig.lr_test(ghyp)
    with pytest.raises(MethodIncompatibility):
        ghyp.lr_test(fit_distribution(returns, "vg"))


def test_symmetric_member_and_its_test(returns):
    nig = fit_distribution(returns, "nig")
    sym = fit_distribution(returns, "nig", fixed={"beta": 0})
    assert sym.params["beta"] == 0 and sym.shape_triangle()["chi"] == 0
    assert nig.lr_test(sym)["df"] == 1
    with pytest.raises(MethodIncompatibility):
        sym.lr_test(nig)
    with pytest.raises(MethodIncompatibility):
        fit_distribution(returns, "nig", fixed={"lambda": 1.0})
    with pytest.raises(MethodIncompatibility):
        fit_distribution(returns, "t").shape_triangle()


def test_units_do_not_matter(returns):
    a = fit_distribution(returns, "nig")
    b = fit_distribution(5.0 + 100 * returns, "nig")
    assert b.params["delta"] == pytest.approx(100 * a.params["delta"], rel=1e-6)
    assert b.params["alpha"] == pytest.approx(a.params["alpha"] / 100, rel=1e-6)
    assert a.shape_triangle()["xi"] == pytest.approx(b.shape_triangle()["xi"])
    assert b.value_at_risk(0.01) == pytest.approx(5 + 100 * a.value_at_risk(0.01))


def test_a_normal_sample_has_no_interior_maximum():
    x = stats.norm.ppf((np.arange(500) + 0.5) / 500)  # no excess kurtosis
    with pytest.warns(ConvergenceWarning, match="normal distribution"):
        fit = fit_distribution(x, "nig")
    assert not fit.converged
    # the fitted law is still the normal one
    normal = fit_distribution(x, "normal")
    assert fit.loglik == pytest.approx(normal.loglik, abs=1.0)
    assert fit.value_at_risk(0.01) == pytest.approx(
        normal.value_at_risk(0.01), abs=0.05
    )


# --------------------------------------------------------------------- GLD


@pytest.mark.parametrize("name", list(GLD))
def test_lambda_law_identities(name):
    for theta in GLD[name]:
        p = np.array([1e-9, 1e-3, 0.2, 0.5, 0.97, 1 - 1e-7])
        x = gl.ppf(name, p, theta)
        np.testing.assert_allclose(gl.cdf(name, x, theta), p, rtol=1e-9)
        h = 1e-6
        mid = p[1:5]
        slope = (gl.ppf(name, mid + h, theta) - gl.ppf(name, mid - h, theta)) / (2 * h)
        np.testing.assert_allclose(gl.pdf(name, x[1:5], theta), 1 / slope, rtol=1e-5)

        def moment(f, a, b):
            return integrate.quad(
                lambda v: f(float(gl.ppf(name, v, theta)), v), a, b, limit=400
            )[0]

        for a in (0.05, 0.9):
            ends, mass = ((0, a), a) if a < 0.5 else ((a, 1), 1 - a)
            want = moment(lambda q, v: q, *ends) / mass
            assert gl.tail_mean(name, a, theta) == pytest.approx(want, rel=1e-6)
        mean, var = gl.moments(name, theta)
        assert mean == pytest.approx(moment(lambda q, v: q, 0, 1), abs=1e-6)
        want = moment(lambda q, v: (q - mean) ** 2, 0, 1)
        assert var == pytest.approx(want, rel=1e-4)
        lam = gl.lmoments_of(name, theta)
        l2 = moment(lambda q, v: q * (2 * v - 1), 0, 1)
        l3 = moment(lambda q, v: q * (6 * v**2 - 6 * v + 1), 0, 1)
        l4 = moment(lambda q, v: q * (20 * v**3 - 30 * v**2 + 12 * v - 1), 0, 1)
        np.testing.assert_allclose(lam, [mean, l2, l3 / l2, l4 / l2], atol=1e-6)


def test_lambda_law_at_zero_shapes_is_logistic():
    x = np.linspace(-6, 6, 13)
    got = gl.cdf("gld", x, np.array([0.0, 1.0, 0.0, 0.0]))
    np.testing.assert_allclose(got, stats.logistic.cdf(x), rtol=1e-12)
    near = gl.cdf("gld", x, np.array([0.0, 1.0, 1e-8, -1e-8]))
    np.testing.assert_allclose(near, got, rtol=1e-6)


@pytest.mark.parametrize("name", list(GLD))
def test_lambda_fits_recover_truth(name):
    theta = GLD[name][0]
    u = np.random.default_rng(8).uniform(size=1000)
    x = gl.ppf(name, u, theta)
    ml = fit_distribution(x, name)
    lm = fit_distribution(x, name, method="lmom")
    assert ml.loglik >= lm.loglik
    for fit in (ml, lm):
        assert np.all(np.abs(fit.params - theta) < 3.5 * fit.se)
    from statspai.risk import lmoments

    table = lmoments(x).table
    want = np.where(np.arange(4) < 2, table["l_moment"], table["ratio"])
    got = gl.lmoments_of(name, np.asarray(lm.params))
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_lambda_lmoment_standard_errors():
    rng = np.random.default_rng(9)
    theta = np.array([0.0, 1.5, 0.1, -0.1])
    est, se = [], []
    for _ in range(40):
        x = gl.ppf("gld", rng.uniform(size=600), theta)
        t, V = gl.fit_lmom("gld", x)
        est.append(t)
        se.append(np.sqrt(np.diag(V)))
    # 40 replications: the sd is known to 11%
    np.testing.assert_allclose(np.mean(se, axis=0), np.std(est, axis=0), rtol=0.35)


def test_lmom_is_only_for_the_lambda_law(returns):
    with pytest.raises(MethodIncompatibility):
        fit_distribution(returns, "nig", method="lmom")
    with pytest.raises(MethodIncompatibility):
        fit_distribution(returns, "gld", method="pwm")
    with pytest.raises(MethodIncompatibility):
        fit_distribution(returns, "gld", fixed={"lambda3": 0.1})


# ----------------------------------------------------- users of the new laws


def test_random_draws_follow_the_fit(returns):
    for name in ("nig", "gld", "t"):
        fit = fit_distribution(returns, name)
        x = fit.rvs(4000, seed=1)
        assert stats.kstest(x, fit.cdf).pvalue > 1e-3


def test_comparison_table(returns):
    res = compare_distributions(
        returns, ("normal", "t", "nig", "gamma"), symmetric=True, alpha=0.01
    )
    table = res.table.set_index("dist")
    assert list(res.failed) == ["gamma"]  # needs positive data
    assert table["aic"].is_monotonic_increasing and res.best == table.index[0]
    nig = fit_distribution(returns, "nig")
    assert table.loc["nig", "aic"] == pytest.approx(nig.aic)
    assert table.loc["nig", "var_0.01"] == pytest.approx(nig.value_at_risk(0.01))
    sym = res.fits["nig (symmetric)"]
    assert table.loc["nig", "p_symmetric"] == nig.lr_test(sym)["pvalue"]
    by_bic = compare_distributions(returns, ("normal", "t"), criterion="bic")
    assert by_bic.table["bic"].is_monotonic_increasing
    with pytest.raises(MethodIncompatibility):
        compare_distributions(returns, ("gamma",))
    with pytest.raises(MethodIncompatibility):
        compare_distributions(returns, criterion="hqic")


def test_value_at_risk_uses_the_fit(returns):
    fit = fit_distribution(returns, "hyp")
    res = value_at_risk(returns, 0.01, "hyp")
    assert res.var == pytest.approx(fit.value_at_risk(0.01))
    assert res.es == pytest.approx(fit.expected_shortfall(0.01))


def test_rolling_fit_is_the_fit_of_each_window(returns):
    res = rolling_var(
        returns, 780, 0.01, "fit", dist="gld", fit_method="lmom", refit_every=5
    )
    for i in (0, 7, 19):
        start = 5 * (i // 5)
        fit = fit_distribution(returns[start : start + 780], "gld", method="lmom")
        assert res.forecasts["var"].iloc[i] == pytest.approx(fit.value_at_risk(0.01))
        assert res.forecasts["es"].iloc[i] == pytest.approx(
            fit.expected_shortfall(0.01)
        )
    last = fit_distribution(returns[20:800], "gld", method="lmom")
    assert res.var == pytest.approx(last.value_at_risk(0.01))
    with pytest.raises(MethodIncompatibility):
        rolling_var(returns, 780, method="fit", refit_every=0)
