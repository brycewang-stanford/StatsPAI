"""Bayesian time-series models of batch P20 against exact results.

Closed forms (Kalman filter versus the dense normal, conjugate marginal
likelihoods), enumeration of every state path with quadrature over the
variances, and two-dimensional quadrature of small posteriors. Tolerances of
Monte Carlo comparisons are stated in Monte Carlo standard errors (MCSE).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import special, stats

import statspai as sp
from statspai.timeseries._bayes_ucm_core import TRENDS, UcmModel, VariancePrior


def _ar(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.normal()
    return y


# -- unobserved components ------------------------------------------------


def _dense(m: UcmModel, th: np.ndarray, y: np.ndarray):
    """Mean and covariance of the stacked states and the data."""
    Z, F, c, Q, H, a0, P0 = m.system(th)
    T, k = y.size, m.ms
    M = np.zeros((T * k, k + T * k))
    mu = np.zeros(T * k)
    a, cur = a0.copy(), np.zeros((k, k + T * k))
    cur[:, :k] = np.eye(k)
    for t in range(T):
        a, cur = c + F @ a, F @ cur
        cur[:, k + t * k : k + (t + 1) * k] += np.eye(k)
        M[t * k : (t + 1) * k], mu[t * k : (t + 1) * k] = cur, a
    V = np.zeros((k + T * k,) * 2)
    V[:k, :k] = P0
    for t in range(T):
        V[k + t * k : k + (t + 1) * k, k + t * k : k + (t + 1) * k] = Q
    Va = M @ V @ M.T
    ZZ = np.kron(np.eye(T), Z[None])
    Sy = ZZ @ Va @ ZZ.T + H * np.eye(T)
    return mu, Va, ZZ, Sy


@pytest.mark.parametrize("trend", TRENDS)
@pytest.mark.parametrize("cycle", [None, "ar1", "ar2"])
def test_ucm_likelihood_equals_dense_normal(trend, cycle) -> None:
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(size=9)) + rng.normal(size=9) + 3
    pr = {k: VariancePrior(("halfnormal", 1.0), "f", k) for k in
          ("irregular", "trend", "slope", "cycle")}  # fmt: skip
    na = {None: 0, "ar1": 1, "ar2": 2}[cycle]
    kt = 1 if trend in ("rwalk", "rwdrift") else 2
    for init in ("stationary", "zero"):
        m = UcmModel(y, trend, cycle, True, pr, (np.zeros(na), np.ones(na)),
                     (0.0, 1.0), (np.full(kt, 2.5), np.full(kt, 1.7)),
                     init)  # fmt: skip
        val = {"sigma_irregular": 0.8, "sigma_trend": 0.6, "sigma_slope": 0.3,
               "sigma_cycle": 0.9, "phi[1]": 0.9 if na == 2 else 0.6,
               "phi[2]": -0.4, "drift": 0.2}  # fmt: skip
        th = np.array([val[k] for k in m.names])
        mu, _, ZZ, Sy = _dense(m, th, y)
        exact = stats.multivariate_normal(ZZ @ mu, Sy).logpdf(y)
        # the filter is exact: only rounding separates the two
        assert m.log_likelihood(th) == pytest.approx(exact, abs=1e-9)
        assert np.allclose(m.from_u(m.to_u(th[None]))[0], th, atol=1e-12)


@pytest.mark.parametrize("trend,cycle", [("smooth", "ar2"), ("lltrend", None)])
def test_ucm_simulation_smoother_draws_the_exact_conditional(trend, cycle) -> None:
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.normal(size=8)) + rng.normal(size=8)
    pr = {k: VariancePrior(("halfnormal", 1.0), "f", k) for k in
          ("irregular", "trend", "slope", "cycle")}  # fmt: skip
    na = 2 if cycle else 0
    m = UcmModel(y, trend, cycle, True, pr, (np.zeros(na), np.ones(na)), (0.0, 1.0),
                 (np.zeros(2), np.full(2, 2.0)), "stationary")  # fmt: skip
    th = np.array([0.7, 0.5, 0.4, *([1.2, -0.5] if cycle else [])])[: len(m.names)]
    mu, Va, ZZ, Sy = _dense(m, th, y)
    G = Va @ ZZ.T @ np.linalg.inv(Sy)
    mean, cov = mu + G @ (y - ZZ @ mu), Va - G @ ZZ @ Va
    n = 4000
    d = np.array([m.draw_states(rng, th)[0].ravel() for _ in range(n)])
    sd = np.sqrt(np.diag(cov))
    # 4.5 standard errors over about 30 means; the variances within 10%
    # (the sd of a variance estimate from 4000 normal draws is 2.2%)
    assert np.abs(d.mean(0) - mean).max() < 4.5 * sd.max() / np.sqrt(n)
    assert np.allclose(d.var(0), sd**2, rtol=0.1)


def test_ucm_sv_invariance_of_the_gibbs_sweep() -> None:
    """Draw (states, parameters) from the prior, data from the model, and
    three sweeps: the result has the prior distribution again."""
    from statspai.timeseries._bayes_ucm_core import TrendVolatility

    rng = np.random.default_rng(1)
    T, n, lm, lv, V, ini = 10, 4000, np.array([0.0, -1.0]), 0.5, 0.3, (1.0, 2.0)

    def g(tau, h, w):
        return np.array([tau[0], tau[-1], tau[5] ** 2, *h[0], *h[-1], *w**2])

    D = []
    for _ in range(n):
        w = np.abs(np.sqrt(V) * rng.standard_normal(2))
        h = lm + np.sqrt(lv) * rng.standard_normal(2)
        h = h + np.cumsum(w * rng.standard_normal((T, 2)), 0)
        tau = ini[0] + np.sqrt(ini[1]) * rng.standard_normal()
        tau = tau + np.cumsum(np.exp(h[:, 1] / 2) * rng.standard_normal(T))
        y = tau + np.exp(h[:, 0] / 2) * rng.standard_normal(T)
        a = g(tau, h, w)
        smp = TrendVolatility(y, ini, lm, lv, V)
        h, w = h.copy(), w.copy()
        for _ in range(3):
            tau = smp.sweep(rng, h, w)
        D.append(g(tau, h, w) - a)
    D = np.array(D)
    z = D.mean(0) / D.std(0) * np.sqrt(n)
    # 11 z-scores of independent replications: |z| < 3.5 for all at the
    # 0.5% level; their mean square is about 1 under the null
    assert np.abs(z).max() < 3.5
    assert np.mean(z**2) < 2.5


def test_bayes_ucm_recovers_the_level_and_reports_components() -> None:
    rng = np.random.default_rng(0)
    level = np.cumsum(0.4 * rng.normal(size=200))
    y = level + rng.normal(size=200)
    fit = sp.bayes_ucm(y, draws=1000, burnin=600, seed=1, horizon=3)
    # the true sds are 1 and 0.4; 200 dates pin them to about 15%
    assert fit.params["sigma_irregular"] == pytest.approx(1.0, abs=0.2)
    assert fit.params["sigma_trend"] == pytest.approx(0.4, abs=0.2)
    assert np.corrcoef(fit.states["trend"], level)[0, 1] > 0.9
    assert list(fit.forecasts.columns) == ["mean", "sd", "lower", "upper"]
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="local level"):
        sp.bayes_ucm(y, cycle="ar2", volatility="sv")


# -- threshold autoregression ----------------------------------------------


def _mvt(Y, X, b0, v, a, b):
    """Marginal density of y under b ~ N(b0, v s2 I), s2 ~ IG(a, b)."""
    S = np.eye(len(Y)) + v * X @ X.T
    return stats.multivariate_t(
        X @ np.full(X.shape[1], b0), b / a * S, df=2 * a
    ).logpdf(Y)


@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("kind", ["observed", "uniform"])
def test_bayes_tar_marginal_likelihood_by_enumeration(common, kind) -> None:
    rng = np.random.default_rng(0)
    n = 60
    y = np.zeros(n)
    for t in range(1, n):
        lag = y[t - 1]
        y[t] = (-1 + 0.6 * lag if lag <= 0 else 1 + 0.3 * lag) + rng.normal()
    fit = sp.bayes_tar(y, ar_order=[1, 2], delay=[1, 2], common_variance=common,
                       coef_prior=(0.1, 2), sigma2_prior=(3, 2), threshold_prior=kind,
                       trim=0.2, seed=1, draws=4000)  # fmt: skip
    Y, X = y[2:], np.column_stack([np.ones(n - 2), y[1:-1], y[:-2]])
    tot, lo_cut = [], int(np.ceil(0.2 * 58))
    for d in (1, 2):
        z = y[2 - d : n - d]
        s = np.sort(z)
        L, W = [], []
        for i in range(lo_cut, 58 - lo_cut + 1):
            low = z <= s[i - 1]
            if common:
                Xr = np.column_stack([X[:, :2] * low[:, None], X * ~low[:, None]])
                L.append(_mvt(Y, Xr, 0.1, 2, 3, 2))
            else:
                L.append(_mvt(Y[low], X[low][:, :2], 0.1, 2, 3, 2)
                         + _mvt(Y[~low], X[~low], 0.1, 2, 3, 2))  # fmt: skip
            W.append(1.0 if kind == "observed" else s[i] - s[i - 1])
        tot.append(special.logsumexp(L, b=np.array(W) / sum(W)))
    exact = special.logsumexp(tot) - np.log(2)
    info = fit.model_info
    # both are closed forms; they differ by rounding only
    assert info["log_marginal_likelihood"] == pytest.approx(exact, abs=1e-8)
    assert info["log_ml_linear"] == pytest.approx(_mvt(Y, X, 0.1, 2, 3, 2), abs=1e-8)
    p1 = np.exp(tot[0] - special.logsumexp(tot))
    tab = info["threshold_posterior"]
    assert tab.loc[tab.delay == 1, "probability"].sum() == pytest.approx(p1, abs=1e-10)
    # independent draws: the share of delay 1 within 4 binomial sds
    share = float((fit.draws["delay"] == 1).mean())
    assert abs(share - p1) < 4 * np.sqrt(p1 * (1 - p1) / 4000)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="independent"):
        fit.diagnostics()


def test_bayes_tar_three_regimes_and_known_threshold() -> None:
    y = _ar(150, 0.5, 3)
    three = sp.bayes_tar(y, regimes=3, trim=0.2, draws=500, seed=1)
    th = three.draws[["threshold[1]", "threshold[2]"]].to_numpy()
    assert (th[:, 0] < th[:, 1]).all()
    fixed = sp.bayes_tar(y, threshold=0.0, draws=500, seed=1)
    assert "threshold" not in fixed.params.index
    low = y[:-1] <= 0.0
    assert fixed.states["regime1"].to_numpy() == pytest.approx(low.astype(float))
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="trim"):
        sp.bayes_tar(y, trim=0.6)


# -- Markov switching -------------------------------------------------------


@pytest.mark.parametrize("sv,init", [(True, "ergodic"), (False, "uniform")])
def test_bayes_mswitch_against_enumeration_of_all_paths(sv, init) -> None:
    y = np.array([0.3, -0.2, 1.6, 1.9, 0.1, -0.5, 1.4, 1.7, -0.1, 0.2])
    T, ip, vp, tp = y.size, (0.2, 1.5), (3.0, 1.0), np.array([[2.0, 1.0], [1.0, 2.0]])
    gl, wl = np.polynomial.legendre.leggauss(40)
    u, w = (gl + 1) / 2, wl / 2
    v = stats.invgamma.ppf(u, vp[0], scale=vp[1])
    p = stats.beta.ppf(u, 2, 1)  # probability of staying
    P11, P22, Wt = p[:, None], p[None, :], np.outer(w, w)
    Z = 0.0
    acc = np.zeros(4)
    for s in itertools.product([0, 1], repeat=T):
        s = np.array(s)
        nn = np.zeros((2, 2))
        np.add.at(nn, (s[:-1], s[1:]), 1)
        pi1 = (1 - P22) / (2 - P11 - P22)
        f = 0.5 if init == "uniform" else (pi1 if s[0] == 0 else 1 - pi1)
        lk = (
            f
            * P11 ** nn[0, 0]
            * (1 - P11) ** nn[0, 1]
            * P22 ** nn[1, 1]
            * (1 - P22) ** nn[1, 0]
            * Wt
        )  # noqa: E501
        ps, e11, e22 = lk.sum(), (lk * P11).sum(), (lk * P22).sum()

        def seg(yy):
            m = len(yy)
            pr = 1 / ip[1] + m / v
            r = ip[0] / ip[1] + yy.sum() / v
            ll = (-0.5 * m * np.log(2 * np.pi * v) - 0.5 * (yy**2).sum() / v
                  - 0.5 * ip[0] ** 2 / ip[1] + 0.5 * r * r / pr
                  - 0.5 * np.log(ip[1] * pr))  # fmt: skip
            return np.exp(ll), r / pr, 1 / pr

        a, ma, va = seg(y[s == 0])
        b, mb, vb = seg(y[s == 1])
        G = np.outer(a * w, b * w) if sv else np.diag(a * b * w)
        M0, M1 = np.broadcast_to(ma[:, None], G.shape), np.broadcast_to(
            mb[None, :], G.shape
        )
        sd = np.sqrt(va[:, None] + vb[None, :])
        up = special.ndtr((M1 - M0) / sd)  # P(intercept 2 > intercept 1)
        Emax = M0 * (1 - up) + M1 * up + sd * stats.norm.pdf((M1 - M0) / sd)
        Z += G.sum() * ps
        lo, hi = (G * up).sum(), (G * (1 - up)).sum()
        acc += np.array([(G * (M0 + M1 - Emax)).sum() * ps, (G * Emax).sum() * ps,
                         lo * e11 + hi * e22, lo * e22 + hi * e11])  # fmt: skip
    exact = acc / Z
    fit = sp.bayes_mswitch(y, intercept_prior=ip, sigma2_prior=vp, transition_prior=tp,
                           initial=init, switch_variance=sv, draws=20000, burnin=1000,
                           seed=2)  # fmt: skip
    tab = fit.table.loc[["Intercept[1]", "Intercept[2]", "p[1,1]", "p[2,2]"]]
    # within 4 MCSE of the exact posterior means
    assert np.all(np.abs(tab["mean"].to_numpy() - exact) < 4 * tab["mcse"].to_numpy())


def test_bayes_mswitch_finds_the_regimes() -> None:
    rng = np.random.default_rng(0)
    s = np.repeat([0, 1, 0, 1], 50)
    y = np.where(s == 0, -1.0, 1.0) + 0.6 * rng.normal(size=200)
    fit = sp.bayes_mswitch(y, ar_order=1, draws=800, burnin=300, seed=1)
    # states start at the second date (one lag); 95% of them classified
    hit = (fit.states["regime2"].to_numpy() > 0.5) == (s[1:] == 1)
    assert hit.mean() > 0.95
    assert fit.model_info["duration"].shape[0] == 2
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="differ by regime"):
        sp.bayes_mswitch(y, intercept_prior=[(0, 1), (1, 1)])


# -- AR(1) with a prior of one's own --------------------------------------


@pytest.mark.parametrize("init", ["conditional", "stationary"])
def test_bayes_arima_log_prior_against_grid(init) -> None:
    y = _ar(40, 0.5, 0)
    n = y.size

    def log_prior(p):  # rho ~ U(-1, 1), sigma ~ half-normal(sqrt 10)
        s = np.sqrt(p["sigma2"])
        return (-0.5 * s * s / 10 - np.log(2 * s) - 0.5 * np.log(2 * np.pi * 10)
                + np.log(2) - np.log(2))  # fmt: skip

    fit = sp.bayes_arima(y, order=(1, 0, 0), constant=False, log_prior=log_prior,
                         init=init, draws=6000, seed=1)  # fmt: skip
    R = np.linspace(-0.9995, 0.9995, 801)
    s = np.exp(np.linspace(-2, 2.5, 801))
    A, B = np.meshgrid(R, s, indexing="ij")
    e = y[1:, None, None] - A * y[:-1, None, None]
    L = -0.5 * (n - 1) * np.log(2 * np.pi * B**2) - 0.5 * (e**2).sum(0) / B**2
    if init == "stationary":
        L += (
            -0.5 * np.log(2 * np.pi * B**2 / (1 - A**2))
            - 0.5 * y[0] ** 2 * (1 - A**2) / B**2
        )
    L += -0.5 * B**2 / 10 - 0.5 * np.log(2 * np.pi * 10) + np.log(B)
    P = np.exp(L - L.max())
    Zs = P.sum()
    exact = [(P * A).sum() / Zs, (P * B**2).sum() / Zs]
    tab = fit.table
    assert np.all(np.abs(tab["mean"].to_numpy() - exact) < 4 * tab["mcse"].to_numpy())
    log_ml = L.max() + np.log(Zs * (R[1] - R[0]) * np.log(s[1] / s[0]))
    # the grid integral is accurate to about 1e-3; the estimator to 0.02
    assert fit.log_marginal_likelihood() == pytest.approx(log_ml, abs=0.05)
