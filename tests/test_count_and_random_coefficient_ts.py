"""Known-truth and contract tests of sp.rcar, sp.charma,
sp.price_change_model, sp.glarma, sp.acm and sp.multinomial_acm."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from statspai.timeseries import _count_ts_core as core

# -- independent re-implementations of the likelihoods -----------------------


def _rca_loglik(y, c, phi, s2, omega, errors=False):
    """Plain loop. ``errors``: CHARMA, the lags of the errors enter."""
    p, total = len(phi), 0.0
    a = np.zeros(y.size)
    first = p + (p if errors else 0)
    for t in range(p, y.size):
        lags = y[t - p : t][::-1]
        a[t] = y[t] - c - phi @ lags
        if t >= first:
            u = a[t - p : t][::-1] if errors else lags
            total += stats.norm.logpdf(a[t], 0.0, np.sqrt(s2 + u @ omega @ u))
    return total


def _rca(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(2, n):
        d = rng.normal(size=2) * [0.5, 0.3]
        y[t] = 0.2 + (0.4 + d[0]) * y[t - 1] + (-0.2 + d[1]) * y[t - 2] + rng.normal()
    return y


def test_rcar_likelihood_is_the_stated_one_and_is_maximised():
    y = _rca(400)
    fit = sp.rcar(y, 2)
    p = fit.params
    phi, Om = p[["L1.ar", "L2.ar"]].to_numpy(), fit.omega.to_numpy()
    ll = _rca_loglik(y, p["_cons"], phi, fit.sigma2, Om)
    assert fit.log_likelihood == pytest.approx(ll, rel=1e-10)
    for d in (-0.02, 0.02):
        assert _rca_loglik(y, p["_cons"] + d, phi, fit.sigma2, Om) < ll
        assert _rca_loglik(y, p["_cons"], phi + [d, 0], fit.sigma2, Om) < ll
        assert _rca_loglik(y, p["_cons"], phi, fit.sigma2 * (1 + d), Om) < ll
        assert _rca_loglik(y, p["_cons"], phi, fit.sigma2, Om + d * np.eye(2)) < ll


def test_charma_likelihood_is_the_stated_one():
    y = _rca(300, 3)
    fit = sp.charma(y, ar=2, order=2)
    ll = _rca_loglik(
        y,
        fit.params["_cons"],
        fit.params[["L1.ar", "L2.ar"]].to_numpy(),
        fit.sigma2,
        fit.omega.to_numpy(),
        errors=True,
    )
    assert fit.log_likelihood == pytest.approx(ll, rel=1e-10)


def test_rcar_recovers_its_parameters():
    fit = sp.rcar(_rca(6000, 1), 2)
    truth = [0.2, 0.4, -0.2, 1.0, 0.25, 0.0, 0.09]
    z = (fit.params.to_numpy() - truth) / fit.std_errors.to_numpy()
    assert np.abs(z).max() < 4


def test_rcar_is_free_of_units():
    y = _rca(500, 2)
    a, b = sp.rcar(y, 1), sp.rcar(1000.0 * y, 1)
    np.testing.assert_allclose(b.omega, a.omega, rtol=1e-6)
    assert b.sigma2 == pytest.approx(1e6 * a.sigma2, rel=1e-6)
    assert b.std_errors["omega[1,1]"] == pytest.approx(
        a.std_errors["omega[1,1]"], rel=1e-5
    )
    shift = a.n_obs * np.log(1000.0)
    assert b.log_likelihood == pytest.approx(a.log_likelihood - shift, rel=1e-9)


def test_rcar_second_moment_root_gives_the_variance():
    # var(y) = sigma2 / (1 - phi^2 - omega) for a first-order model
    fit = sp.rcar(_rca(800, 5), 1, constant=False)
    phi, om = fit.params["L1.ar"], fit.params["omega[1,1]"]
    assert fit.second_moment_root == pytest.approx(phi**2 + om, rel=1e-10)
    sim = fit.simulate(50000, seed=1)
    assert sim.var() == pytest.approx(
        fit.sigma2 / (1 - fit.second_moment_root), rel=0.1
    )


def test_rcar_without_random_coefficients():
    rng = np.random.default_rng(12)
    lr = []
    for _ in range(120):
        y = np.zeros(200)
        e = rng.normal(size=200)
        for t in range(1, 200):
            y[t] = 0.5 * y[t - 1] + e[t]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            lr.append(sp.rcar(y, 1).lr_constant)
    lr = np.array(lr)
    # on the boundary half of the mass is at zero, the rest chi-squared(1)
    assert 0.3 < np.mean(lr < 1e-6) < 0.8
    assert np.mean(0.5 * stats.chi2.sf(lr, 1) < 0.05) < 0.11


def test_charma_singular_covariance_is_flagged():
    y = np.random.default_rng(1).uniform(-1, 1, 300)  # less kurtosis than normal
    with pytest.warns(ConvergenceWarning, match="singular"):
        fit = sp.charma(y, order=1)
    assert fit.omega_boundary and np.isnan(fit.std_errors["omega[1,1]"])
    s2 = np.var(y[1:])
    assert fit.params["sigma2"] == pytest.approx(s2, rel=1e-5)
    # information of a normal variance given a known mean structure
    assert fit.std_errors["sigma2"] == pytest.approx(s2 * np.sqrt(2 / 299), rel=1e-4)


# -- price changes --------------------------------------------------------------


def _ticks(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    c = np.zeros(n)
    for t in range(1, n):
        up = 1 / (1 + np.exp(1.2 * np.sign(c[t - 1])))
        move = rng.random() < (0.5 if c[t - 1] else 0.3)
        sign = 1 if rng.random() < up else -1
        c[t] = move * sign * rng.geometric(0.6 if sign > 0 else 0.8)
    return c


def test_price_change_constants_have_closed_forms():
    c = _ticks()
    fit = sp.price_change_model(c, activity=[], direction=[], size=[])
    p = fit.params
    up, down = c[c > 0], -c[c < 0]
    odds = lambda v: np.log(v / (1 - v))  # noqa: E731
    assert p["activity:_cons"] == pytest.approx(odds((c != 0).mean()), rel=1e-9)
    assert p["direction:_cons"] == pytest.approx(
        odds(up.size / (up.size + down.size)), rel=1e-9
    )
    assert p["size_up:_cons"] == pytest.approx(odds(1 / up.mean()), rel=1e-9)
    assert p["size_down:_cons"] == pytest.approx(odds(1 / down.mean()), rel=1e-9)
    q = (c != 0).mean()
    assert fit.std_errors["activity:_cons"] == pytest.approx(
        1 / np.sqrt(c.size * q * (1 - q)), rel=1e-9
    )


def test_price_change_distribution_and_forecast_agree():
    c = _ticks(seed=1)
    fit = sp.price_change_model(c)
    dist = fit.distribution(max_ticks=60)
    assert dist.sum() == pytest.approx(1.0, abs=1e-10)
    row = fit.probabilities.iloc[-1]
    assert (dist * dist.index).sum() == pytest.approx(row["mean"], abs=1e-9)
    # the joint likelihood is the product of the four parts
    ll = sum(np.log(fit.distribution(i, 60)[int(v)]) for i, v in enumerate(c[1:200]))
    sub = fit.probabilities.iloc[:199]
    k = c[1:200]
    by_hand = np.where(
        k == 0,
        1 - sub["move"],
        np.where(
            k > 0,
            sub["move"] * sub["up"] * stats.geom.pmf(np.abs(k), sub["lambda_up"]),
            sub["move"]
            * (1 - sub["up"])
            * stats.geom.pmf(np.abs(k), sub["lambda_down"]),
        ),
    )
    assert ll == pytest.approx(np.log(by_hand).sum(), rel=1e-10)
    # two steps ahead: exact enumeration of the first step
    f = fit.forecast(2, n_paths=40000, max_ticks=3)
    first = fit.forecast(1, max_ticks=40).iloc[0]
    total = 0.0
    for v in range(-40, 41):
        q = first[f"P({v})"]
        x = fit.params["activity:_cons"] + fit.params["activity:L1.A"] * (v != 0)
        total += q / (1 + np.exp(-x))
    assert 1 - f["none"].iloc[1] == pytest.approx(total, abs=4e-3)


def test_price_change_tick_and_refusals():
    c = _ticks(1500, 2)
    a = sp.price_change_model(c)
    b = sp.price_change_model(c * 0.01, tick=0.01)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-10)
    with pytest.raises(MethodIncompatibility, match="whole multiples"):
        sp.price_change_model(c * 0.013, tick=0.01)
    with pytest.raises(MethodIncompatibility, match="L9"):
        sp.price_change_model(c, activity=["L9"])
    with pytest.raises(IdentificationFailure):  # every size is one tick
        sp.price_change_model(np.sign(c), size=[])
    one = np.sign(c)  # sizes of one tick: L1.S repeats L1.A
    with pytest.raises(IdentificationFailure, match="collinear"):
        sp.price_change_model(one, activity=["L1.A", "L1.S"])


# -- GLARMA ------------------------------------------------------------------------


def _glarma_by_hand(y, X, b, phi, theta, m=None, kind="pearson"):
    """Plain loop for AR(1) and MA(1) terms; Poisson, or binomial with m."""
    Z = e = total = 0.0
    for t in range(y.size):
        Z = phi * (Z + e) + theta * e
        w = X[t] @ b + Z
        if m is None:
            mu = v = np.exp(w)
            total += stats.poisson.logpmf(y[t], mu)
        else:
            p = 1 / (1 + np.exp(-w))
            mu, v = m[t] * p, m[t] * p * (1 - p)
            total += stats.binom.logpmf(y[t], m[t], p)
        e = (y[t] - mu) / {"pearson": np.sqrt(v), "score": v, "identity": 1.0}[kind]
    return total


def _counts(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x, e, y = rng.normal(size=n), 0.0, np.zeros(n)
    for t in range(n):
        mu = np.exp(0.6 + 0.3 * x[t] + 0.35 * e)
        y[t] = rng.poisson(mu)
        e = (y[t] - mu) / np.sqrt(mu)
    return pd.DataFrame({"y": y, "x": x})


@pytest.mark.parametrize("kind", ["pearson", "score"])
def test_glarma_poisson_likelihood_and_information(kind):
    df = _counts(300)
    fit = sp.glarma("y", ["x"], data=df, ma=1, residuals=kind)
    y, X = df["y"].to_numpy(), np.column_stack([np.ones(300), df["x"]])

    def ll(th):
        return _glarma_by_hand(y, X, th[:2], 0.0, th[2], kind=kind)

    th = fit.params.to_numpy()
    assert fit.log_likelihood == pytest.approx(ll(th), rel=1e-10)
    h, K = 1e-3, 3
    H = np.empty((K, K))
    step = np.eye(K) * h
    for i in range(K):
        for j in range(K):
            H[i, j] = (
                ll(th + step[i] + step[j])
                - ll(th + step[i] - step[j])
                - ll(th - step[i] + step[j])
                + ll(th - step[i] - step[j])
            ) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    np.testing.assert_allclose(fit.std_errors, se, rtol=2e-4)  # Om(h^2)


def test_glarma_without_lags_is_the_regression():
    df = _counts(400, 2)
    fit = sp.glarma("y", ["x"], data=df)
    ref = sp.poisson("y ~ x", data=df)  # the constant comes first in both
    np.testing.assert_allclose(fit.params, ref.params, rtol=1e-6)
    assert fit.lr_df == 0 and np.isnan(fit.lr_pvalue)


def test_glarma_binomial_ar_likelihood():
    rng = np.random.default_rng(3)
    m = rng.integers(2, 9, 300).astype(float)
    y = rng.binomial(m.astype(int), 0.4).astype(float)
    fit = sp.glarma(y, family="binomial", trials=m, ar=1)
    ll = _glarma_by_hand(
        y, np.ones((300, 1)), fit.params[:1].to_numpy(), fit.params["L1.ar"], 0.0, m
    )
    assert fit.log_likelihood == pytest.approx(ll, rel=1e-10)


def test_glarma_lr_test_size_and_recovery():
    rng = np.random.default_rng(8)
    p = [sp.glarma(rng.poisson(2.0, 150), ma=1).lr_pvalue for _ in range(150)]
    assert np.mean(np.array(p) < 0.05) < 0.125  # 4 standard errors
    fit = sp.glarma("y", ["x"], data=_counts(4000, 5), ma=1)
    z = (fit.params.to_numpy() - [0.6, 0.3, 0.35]) / fit.std_errors.to_numpy()
    assert np.abs(z).max() < 4


def test_glarma_offset_and_forecast():
    df = _counts(400, 4)
    df["log_e"] = 0.7
    a = sp.glarma("y", ["x"], data=df, ma=1)
    b = sp.glarma("y", ["x"], data=df, ma=1, offset="log_e")
    assert b.params["_cons"] == pytest.approx(a.params["_cons"] - 0.7, abs=1e-5)
    f = a.forecast(1, exog=[0.5])
    e = a.residuals.iloc[-1]
    mu = np.exp(a.params["_cons"] + 0.5 * a.params["x"] + a.params["L1.ma"] * e)
    assert f["forecast"].iloc[0] == pytest.approx(mu, rel=1e-10)
    with pytest.raises(MethodIncompatibility, match="exog"):
        a.forecast(2)
    with pytest.raises(MethodIncompatibility, match="offset"):
        b.forecast(1, exog=[0.0])


def test_negative_binomial_without_overdispersion_is_flagged():
    y = np.random.default_rng(2).binomial(10, 0.5, 300)  # variance below the mean
    for fit in (sp.glarma, sp.acm):
        kw = {"ma": 1} if fit is sp.glarma else {"order": (1, 0)}
        with pytest.warns(ConvergenceWarning):
            res = fit(y, family="negbin", **kw)
        assert np.isnan(res.std_errors.iloc[-1])


# -- autoregressive conditional mean ----------------------------------------------


def _ingarch(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y, lam = np.zeros(n), 2.0
    for t in range(1, n):
        lam = 0.4 + 0.3 * y[t - 1] + 0.5 * lam
        y[t] = rng.poisson(lam)
    return y


def test_acm_likelihood_information_and_recovery():
    y = _ingarch(500)
    fit = sp.acm(y)

    def ll(th):
        lam, total = y.mean(), 0.0
        for t in range(1, y.size):
            lam = th[0] + th[1] * y[t - 1] + th[2] * lam
            total += y[t] * np.log(lam) - lam
        return total - core.gammaln(y[1:] + 1).sum()

    th = fit.params.to_numpy()
    assert fit.log_likelihood == pytest.approx(ll(th), rel=1e-10)
    h = 1e-3
    H = np.empty((3, 3))
    step = np.eye(3) * h
    for i in range(3):
        for j in range(3):
            H[i, j] = (
                ll(th + step[i] + step[j])
                - ll(th + step[i] - step[j])
                - ll(th - step[i] + step[j])
                + ll(th - step[i] - step[j])
            ) / (4 * h * h)
    np.testing.assert_allclose(
        fit.std_errors, np.sqrt(np.diag(np.linalg.inv(-H))), rtol=1e-3
    )
    big = sp.acm(_ingarch(6000, 3))
    z = (big.params.to_numpy() - [0.4, 0.3, 0.5]) / big.std_errors.to_numpy()
    assert np.abs(z).max() < 4


def test_acm_forecast_converges_to_the_unconditional_mean():
    fit = sp.acm(_ingarch(1500, 4))
    f = fit.forecast(200, n_paths=50)
    mean = fit.params["omega"] / (1 - fit.persistence)
    assert f["forecast"].iloc[-1] == pytest.approx(mean, rel=1e-6)
    lam = (
        fit.params["omega"]
        + fit.params["alpha[1]"] * fit._state["y"][-1]
        + fit.params["gamma[1]"] * fit.intensity.iloc[-1]
    )
    assert f["forecast"].iloc[0] == pytest.approx(lam, rel=1e-12)


def test_double_poisson_at_unit_shape_is_poisson():
    y, mu, one = np.arange(12.0), np.full(12, 3.3), np.ones(12)
    np.testing.assert_allclose(
        core.log_density(y, mu, "double_poisson", 1.0, one),
        stats.poisson.logpmf(y, mu),
        rtol=1e-12,
    )
    # Efron's constant is an approximation: the probabilities add up to
    # nearly one, and the variance is nearly mu / shape
    k = np.arange(200.0)
    p = np.exp(
        core.log_density(k, np.full(200, 8.0), "double_poisson", 0.6, np.ones(200))
    )
    assert p.sum() == pytest.approx(1.0, abs=2e-3)
    m = (k * p).sum() / p.sum()
    assert ((k - m) ** 2 * p).sum() / p.sum() == pytest.approx(8.0 / 0.6, rel=0.03)


def test_pit_is_flat_for_the_right_distribution():
    fit = sp.acm(_ingarch(3000, 6))
    pit = fit.pit(10)
    assert pit.sum() == pytest.approx(1.0, rel=1e-12)
    # multinomial standard error of a bin is 0.0055
    assert np.abs(pit - 0.1).max() < 0.022
    rng = np.random.default_rng(0)
    wide = sp.acm(rng.negative_binomial(2, 0.3, 2000), order=(1, 0))
    ends = wide.pit(10).iloc[[0, -1]].sum()
    assert ends > 0.3  # U-shaped: overdispersed counts


# -- autoregressive conditional multinomial ------------------------------------------


def test_multinomial_acm_without_dynamics_is_mlogit():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    eta = np.column_stack([0.3 + 0.8 * x, -0.2 - 0.5 * x, np.zeros(500)])
    p = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
    s = np.array([rng.choice(["a", "b", "c"], p=q) for q in p])
    df = pd.DataFrame({"s": s, "x": x, "code": pd.Categorical(s).codes})
    fit = sp.multinomial_acm("s", (0, 0), ["x"], data=df, base="c")
    ref = sp.mlogit("code ~ x", data=df, base=2)
    np.testing.assert_allclose(
        np.sort(fit.params), np.sort(ref.params.to_numpy()), rtol=1e-5
    )
    np.testing.assert_allclose(
        np.sort(fit.std_errors), np.sort(ref.std_errors.to_numpy()), rtol=1e-4
    )


def test_multinomial_acm_does_not_depend_on_the_base():
    rng = np.random.default_rng(2)
    s = rng.choice([-1, 0, 1], size=400, p=[0.3, 0.4, 0.3])
    a = sp.multinomial_acm(s, (1, 0), base=0)
    b = sp.multinomial_acm(s, (1, 0), base=1)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, rel=1e-8)
    np.testing.assert_allclose(a.probabilities, b.probabilities, atol=1e-4)
    np.testing.assert_allclose(a.probabilities.sum(axis=1), 1.0, rtol=1e-12)
    f = a.forecast(3)
    np.testing.assert_allclose(f.sum(axis=1), 1.0, rtol=1e-12)


# -- refusals --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda y: sp.rcar(y, 0),
        lambda y: sp.rcar(y, 1, covariance="free"),
        lambda y: sp.charma(y, order=[]),
        lambda y: sp.charma(y, vce="hc1"),
        lambda y: sp.glarma(y + 0.5, ma=1),
        lambda y: sp.glarma(-1.0 * y, ma=1),
        lambda y: sp.glarma(y, ma=1, family="gamma"),
        lambda y: sp.glarma(y, ma=1, trials=5),
        lambda y: sp.glarma(y, family="binomial", trials=1),
        lambda y: sp.glarma(y, np.ones((3, 1)), ma=1),
        lambda y: sp.acm(y, order=2),
        lambda y: sp.acm(y, (0, 1)),
        lambda y: sp.acm(y, exog=["x"]),
        lambda y: sp.acm(np.where(np.arange(y.size) == 9, np.nan, y)),
        lambda y: sp.multinomial_acm(np.where(y > 0, "a", None)),
        lambda y: sp.multinomial_acm(y, base=99),
    ],
)
def test_options_that_cannot_be_used_are_refused(call):
    with pytest.raises(MethodIncompatibility) as err:
        call(_ingarch(150))
    assert err.value.recovery_hint


def test_collinear_regressors_and_short_series_are_refused():
    df = _counts(100)
    df["x2"] = 2 * df["x"] + 1
    for fn, kw in ((sp.glarma, {"ma": 1}), (sp.acm, {})):
        with pytest.raises(IdentificationFailure):
            fn("y", exog=["x", "x2"], data=df, **kw)
    with pytest.raises(DataInsufficient):
        sp.acm(np.array([1.0, 2, 0, 1, 3, 1]), order=(2, 2))
    with pytest.raises(DataInsufficient):
        sp.glarma(np.ones(50), ma=1)
