"""Extreme value tools: known truth, likelihood identities and errors."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.risk import (
    decluster,
    extremal_index,
    gev_fit,
    gpd_fit,
    lmoments,
    pp_fit,
    value_at_risk,
)
from statspai.risk._evt_lik import gev_logpdf, gpd_logpdf, rlargest_logpdf
from statspai.risk._evt_pwm import fit_gev_pwm, fit_gpd_pwm


@pytest.fixture(scope="module")
def loss():
    return np.random.default_rng(11).standard_t(4, size=3000)


# ------------------------------------------------------------------ L-moments


def test_lmoments_equal_their_definition():
    x = np.array([2.0, 7.0, 1.0, 12.0, 4.0])
    pairs = [abs(a - b) for i, a in enumerate(x) for b in x[i + 1 :]]
    res = lmoments(x, 3)
    assert res.l1 == pytest.approx(x.mean())
    assert res.l2 == pytest.approx(0.5 * np.mean(pairs))
    s = np.sort(x)
    triples = [
        s[i] - 2 * s[j] + s[k]
        for i in range(5)
        for j in range(i + 1, 5)
        for k in range(j + 1, 5)
    ]
    assert res.t3 * res.l2 == pytest.approx(np.mean(triples) / 3)


def test_lmoment_standard_errors_cover():
    rng = np.random.default_rng(0)
    fits = [lmoments(rng.exponential(size=300)).table for _ in range(400)]
    truth = np.array([1.0, 0.5, 1 / 3, 1 / 6])
    est = np.array(
        [np.where(np.arange(4) < 2, f["l_moment"], f["ratio"]) for f in fits]
    )
    se = np.array([f["se"] for f in fits])
    # 400 replications: the sd of est is known to 3.5%
    np.testing.assert_allclose(se.mean(axis=0), est.std(axis=0), rtol=0.12)
    cover = np.mean(np.abs(est - truth) < 1.96 * se, axis=0)
    assert np.all(cover > 0.90)


def test_lmoments_reject_bad_input():
    with pytest.raises(DataInsufficient):
        lmoments([1.0, 2.0, 3.0], 4)
    with pytest.raises(DataInsufficient):
        lmoments([1.0, np.nan, 3.0, 4.0])
    with pytest.raises(DataInsufficient, match="constant"):
        lmoments(np.ones(10))
    with pytest.raises(MethodIncompatibility):
        lmoments(np.arange(10.0), 2.5)


# --------------------------------------------- probability-weighted moments


def test_gpd_pwm_covariance_by_simulation():
    rng = np.random.default_rng(1)
    xi, beta, n = 0.2, 1.5, 400
    est = np.array(
        [
            fit_gpd_pwm(
                stats.genpareto.rvs(xi, scale=beta, size=n, random_state=rng), ""
            )[0]
            for _ in range(3000)
        ]
    )
    # covariance of the estimator at the truth; excesses with exact moments
    # xi, beta give it without simulation error
    grid = stats.genpareto.ppf((np.arange(20000) + 0.5) / 20000, xi, scale=beta)
    theta, V = fit_gpd_pwm(grid, "")
    np.testing.assert_allclose(theta, [xi, beta], rtol=0.01)
    V = V * 20000 / n
    got = np.cov(est.T)
    assert got[0, 1] < 0
    # 3000 draws and n = 400: about 8%
    np.testing.assert_allclose(got, V, rtol=0.12)


def test_gev_pwm_recovers_truth_and_its_standard_errors():
    rng = np.random.default_rng(2)
    fits = []
    for _ in range(600):
        z = stats.genextreme.rvs(-0.15, loc=3.0, scale=2.0, size=300, random_state=rng)
        theta, V = fit_gev_pwm(z, "")
        fits.append(np.concatenate([theta, np.sqrt(np.diag(V))]))
    fits = np.array(fits)
    np.testing.assert_allclose(fits[:, :3].mean(axis=0), [0.15, 2.0, 3.0], atol=0.02)
    np.testing.assert_allclose(
        fits[:, 3:].mean(axis=0), fits[:, :3].std(axis=0), rtol=0.10
    )


def test_pwm_has_no_standard_errors_without_a_variance():
    x = stats.genpareto.rvs(0.8, size=500, random_state=3)
    fit = gpd_fit(x, 0.0, method="pwm")
    assert fit.xi >= 0.5 and np.isnan(fit.se).all()


def test_pwm_offers_no_profile_interval(loss):
    fit = gpd_fit(loss, 1.5, method="pwm")
    with pytest.raises(MethodIncompatibility, match="profile"):
        fit.risk_measures(0.99, conf=0.95)
    table = fit.risk_measures(0.99, conf=0.95, interval="wald")
    assert (table["quantile_lower"] < table["quantile"]).all()
    with pytest.raises(MethodIncompatibility, match="profile"):
        gev_fit(loss, 30, method="pwm").return_level(10)


# --------------------------------------------------------------- intervals


def _constrained_max(loglik, target, value, theta):
    """Largest log likelihood subject to ``target == value`` by SLSQP."""
    from scipy.optimize import minimize

    size = np.maximum(np.abs(theta), 0.1)
    best = -np.inf
    for start in (theta, theta * 1.05 + 0.01, theta * 0.95 - 0.01):
        res = minimize(
            lambda u: -loglik(u * size),
            start / size,
            constraints={"type": "eq", "fun": lambda u: target(u * size) - value},
            method="SLSQP",
            options={"ftol": 1e-13, "maxiter": 500},
        )
        if abs(target(res.x * size) - value) < 1e-8:
            best = max(best, -res.fun)
    return best


@pytest.mark.parametrize("p", [0.95, 0.999])
def test_gpd_profile_limits_lie_on_the_likelihood_ratio_contour(loss, p):
    fit = gpd_fit(loss, 1.5)
    y = loss[loss > 1.5] - 1.5
    rate = y.size / loss.size

    def loglik(t):
        with np.errstate(all="ignore"):
            v = np.sum(gpd_logpdf(y, t[0], t[1]))
        return v if np.isfinite(v) else -1e10

    def quantile(t):
        return 1.5 + t[1] / t[0] * (((1 - p) / rate) ** -t[0] - 1)

    def shortfall(t):
        return (quantile(t) + t[1] - 1.5 * t[0]) / (1 - t[0])

    row = fit.risk_measures(p, conf=0.95).iloc[0]
    theta = np.array([fit.xi, fit.beta])
    drop = 0.5 * stats.chi2.ppf(0.95, 1)
    for name, target in (("quantile", quantile), ("sfall", shortfall)):
        assert row[f"{name}_lower"] < row[name] < row[f"{name}_upper"]
        for end in ("lower", "upper"):
            best = _constrained_max(loglik, target, row[f"{name}_{end}"], theta)
            assert fit.loglik - best == pytest.approx(drop, abs=1e-5)


def test_gev_and_point_process_profile_limits(loss):
    k = 25.0
    yp = -np.log(1 - 1 / k)

    def level(t):
        return t[2] + t[1] / t[0] * (yp ** -t[0] - 1)

    drop = 0.5 * stats.chi2.ppf(0.95, 1)
    top = -np.sort(-loss.reshape(-1, 30), axis=1)[:, :3]
    fit = gev_fit(loss, 30, r=3)

    def loglik(t):
        with np.errstate(all="ignore"):
            v = np.sum(rlargest_logpdf(top, *t))
        return v if np.isfinite(v) else -1e10

    theta = np.array([fit.xi, fit.sigma, fit.mu])
    got = fit.return_level(k)
    for end in ("lower", "upper"):
        best = _constrained_max(loglik, level, got[end], theta)
        assert fit.loglik - best == pytest.approx(drop, abs=1e-5)

    pp = pp_fit(loss, 1.5, npy=250)
    y = loss[loss > 1.5]

    def ll_pp(t):
        xi, sigma, mu = t
        with np.errstate(all="ignore"):
            arg = 1 + xi * (np.append(y, 1.5) - mu) / sigma
            if sigma <= 0 or arg.min() <= 0:
                return -1e10
            v = -(1 / xi + 1) * np.log(arg[:-1]) - np.log(sigma)
            return float(v.sum() - loss.size / 250 * arg[-1] ** (-1 / xi))

    theta = np.array([pp.xi, pp.sigma, pp.mu])
    assert ll_pp(theta) == pytest.approx(pp.loglik, abs=1e-9)
    got = pp.return_level(k)
    for end in ("lower", "upper"):
        best = _constrained_max(ll_pp, level, got[end], theta)
        assert pp.loglik - best == pytest.approx(drop, abs=1e-5)


def test_default_return_level_agrees_with_the_general_interval(loss):
    fit = gev_fit(loss, 30)
    old = fit.return_level(20)
    from statspai.risk._evt_interval import box_cox

    log_yp = np.log(-np.log(1 - 1 / 20))
    lo, hi = fit._interval(
        lambda t: t[2] + t[1] * box_cox(-log_yp, t[0]), 0.95, "profile"
    )
    np.testing.assert_allclose([lo, hi], old[["lower", "upper"]], rtol=1e-6)


def test_profile_interval_of_the_shape_covers():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(60):
        y = stats.genpareto.rvs(0.2, size=150, random_state=rng)
        fit = gpd_fit(y, 0.0)
        lo, hi = fit._interval(lambda t: t[0], 0.9, "profile")
        hits += lo < 0.2 < hi
    # binomial sd of the coverage is 3.9%
    assert 0.78 < hits / 60 < 0.995


# ------------------------------------------------------------ point process


def test_point_process_is_the_gpd_reparametrised(loss):
    gpd, pp = gpd_fit(loss, 1.5), pp_fit(loss, 1.5, npy=250)
    assert pp.xi == pytest.approx(gpd.xi)
    assert pp.sigma + pp.xi * (1.5 - pp.mu) == pytest.approx(gpd.beta)
    rate = (1 + pp.xi * (1.5 - pp.mu) / pp.sigma) ** (-1 / pp.xi)
    assert rate == pytest.approx(gpd.n_exceed / (loss.size / 250))
    # the score of the Poisson likelihood is zero there
    u = np.array([pp.xi, pp.sigma, pp.mu])
    from statspai.risk.point_process import _loglik

    f = _loglik(loss[loss > 1.5], 1.5, loss.size / 250)
    score = [np.sum(np.imag(f(u + 1e-30j * np.eye(3)[j]))) / 1e-30 for j in range(3)]
    assert np.max(np.abs(score)) < 1e-6


def test_point_process_parameters_are_those_of_the_period_maximum():
    x = np.random.default_rng(7).standard_exponential(200 * 365)
    fit = pp_fit(x, 5.0, npy=365)
    # maximum of 365 exponentials: Gumbel(log 365, 1)
    for name, truth in (("mu", np.log(365)), ("sigma", 1.0), ("xi", 0.0)):
        assert abs(fit[name] - truth) < 3 * fit.se[name]


def test_lower_tail_mirrors_the_upper(loss):
    up, low = pp_fit(loss, 1.5), pp_fit(-loss, -1.5, tail="lower")
    a, b = up.return_level(5), low.return_level(5)
    np.testing.assert_allclose(
        a[["lower", "level", "upper"]], -b[["upper", "level", "lower"]].to_numpy()
    )
    g, h = gpd_fit(loss, 1.5), gpd_fit(-loss, -1.5, tail="lower")
    a, b = g.return_level(2000), h.return_level(2000)
    np.testing.assert_allclose(a["upper"], -b["lower"])
    ta = g.risk_measures(0.99, conf=0.9).iloc[0]
    tb = h.risk_measures(0.99, conf=0.9).iloc[0]
    assert ta["sfall_upper"] == pytest.approx(-tb["sfall_lower"])


# ---------------------------------------------------------- r largest values


def test_r_largest_density_integrates_to_the_marginal():
    # integrating the second largest out leaves the GEV density of the maximum
    xi, sigma, mu = 0.2, 1.3, 0.4
    from scipy.integrate import quad

    for m in (0.5, 2.0, 6.0):
        low = mu - sigma / xi + 1e-12
        got, _ = quad(
            lambda v: float(
                np.exp(rlargest_logpdf(np.array([[m, v]]), xi, sigma, mu)[0])
            ),
            low,
            m,
        )
        want = float(np.exp(gev_logpdf(np.array([m]), xi, sigma, mu)[0]))
        assert got == pytest.approx(want, rel=1e-7)


def test_r_largest_table_and_series_give_the_same_fit(loss):
    table = pd.DataFrame(loss.reshape(-1, 30))
    a, b = gev_fit(loss, 30, r=4), gev_fit(table, r=4)
    assert a.loglik == pytest.approx(b.loglik)
    assert a.se["mu"] < gev_fit(loss, 30).se["mu"]
    one = gev_fit(table)
    assert one.loglik == pytest.approx(gev_fit(loss, 30).loglik)


def test_gev_option_errors(loss):
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss, 30, r=2, method="pwm")
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss, r=2)
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss, 3, r=4)
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss.reshape(-1, 30), r=31)
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss, 30, method="mom")
    with pytest.raises(MethodIncompatibility):
        gev_fit(loss, 30).return_level(10, interval="bootstrap")


# ---------------------------------------------------------------- threshold


def test_quantiles_inside_the_threshold_need_permission(loss):
    fit = gpd_fit(loss, 1.5)
    with pytest.raises(MethodIncompatibility, match="not beyond the threshold"):
        fit.value_at_risk(0.5)
    with pytest.warns(UserWarning, match="extrapolated"):
        got = fit.value_at_risk(0.5, extrapolate=True)
    t = 0.5 / (fit.n_exceed / fit.n)
    assert got == pytest.approx(1.5 + fit.beta / fit.xi * (t**-fit.xi - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit.value_at_risk(0.99, extrapolate=True)  # inside the data: no warning
    with pytest.raises(MethodIncompatibility):
        value_at_risk(loss, 0.5 + 1e-9, "gpd", threshold=1.5)
    with pytest.warns(UserWarning, match="extrapolated"):
        res = value_at_risk(loss, 0.6, "gpd", threshold=1.5, extrapolate=True)
    assert res.var < 1.5
    with pytest.raises(MethodIncompatibility):
        value_at_risk(loss, 0.6, extrapolate=True)


def test_wald_return_level_includes_the_rate(loss):
    fit = gpd_fit(loss, 1.5)
    m = 5000.0
    got = fit.return_level(m, interval="wald")
    rate = fit.n_exceed / fit.n

    def level(v):
        return 1.5 + v[1] / v[0] * ((m * v[2]) ** v[0] - 1)

    at = np.array([fit.xi, fit.beta, rate])
    grad = np.array([(level(at + h) - level(at - h)) / 2e-6 for h in 1e-6 * np.eye(3)])
    V = np.zeros((3, 3))
    V[:2, :2] = fit.vcov
    V[2, 2] = rate * (1 - rate) / fit.n
    se = np.sqrt(grad @ V @ grad)
    assert got["upper"] - got["level"] == pytest.approx(
        1.959963984540054 * se, rel=1e-6
    )
    with pytest.raises(MethodIncompatibility):
        fit.return_level(2)


# -------------------------------------------------------------- declustering


def test_decluster_keeps_labels_and_feeds_gpd_fit():
    days = pd.date_range("2024-01-01", periods=8)
    x = pd.Series([0, 5, 1, 6, 0, 0, 7, 7.0], index=days, name="loss")
    one = decluster(x, 4.0, run_length=1)
    assert one.n_clusters == 3 and one.clusters["size"].tolist() == [1, 1, 2]
    two = decluster(x, 4.0, run_length=2)
    assert two.clusters["peak"].tolist() == [6.0, 7.0]
    assert two.clusters["start"].tolist() == [days[1], days[6]]
    assert two.clusters["peak_at"].tolist() == [days[3], days[6]]  # first of a tie
    assert two.series.tolist() == [0, 4, 1, 6, 0, 0, 7, 4]
    assert two.series.index.equals(x.index)
    low = decluster(-x, -4.0, run_length=2, tail="lower")
    np.testing.assert_allclose(low.maxima, -two.maxima)


def test_decluster_matches_the_runs_extremal_index(loss):
    for r in (1, 4):
        a = decluster(loss, 1.5, run_length=r)
        b = extremal_index(loss, 1.5, "runs", run_length=r)
        assert a.extremal_index == pytest.approx(b.theta)
        assert gpd_fit(a.series, 1.5).n_exceed == a.n_clusters


def test_decluster_errors(loss):
    with pytest.raises(DataInsufficient):
        decluster(loss, 1e9)
    with pytest.raises(MethodIncompatibility):
        decluster(loss, 1.5, run_length=0)
    with pytest.raises(MethodIncompatibility):
        decluster(loss, 1.5, method="blocks")
    with pytest.raises(MethodIncompatibility):
        pp_fit(loss, 1.5, npy=0)
    with pytest.raises(DataInsufficient):
        pp_fit(loss, 1e9)
