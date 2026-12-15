"""``sp.mgarch``: known truths. Covariance paths and likelihoods recomputed
with plain NumPy / SciPy recursions, two-step standard errors against a
stacked sandwich built here by brute force, forecasts and volatility impulse
responses against their defining recursions, and recovery of simulated
parameters. Comparisons with Stata and R are in
``reference_parity/test_mgarch_{stata,r}_parity.py``."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIError

R0 = np.array([[1.0, 0.5], [0.5, 1.0]])


def simulate_dcc(seed, T=500, a=0.06, b=0.9, nu=None, burn=200):
    rng = np.random.default_rng(seed)
    h, Q = np.ones(2), R0.copy()
    y = np.empty((T + burn, 2))
    for t in range(T + burn):
        d = np.sqrt(np.diag(Q))
        z = np.linalg.cholesky(Q / np.outer(d, d)) @ rng.standard_normal(2)
        if nu:
            z = z * np.sqrt((nu - 2) / rng.chisquare(nu))
        y[t] = np.sqrt(h) * z
        h = 0.05 + 0.08 * y[t] ** 2 + 0.87 * h
        Q = (1 - a - b) * R0 + a * np.outer(z, z) + b * Q
    return pd.DataFrame(y[burn:], columns=["us", "uk"])


@pytest.fixture(scope="module")
def data():
    return simulate_dcc(1)


def mvn(e, H):
    """Per-date normal log density of e_t with covariance H_t."""
    quad = np.einsum("ti,tij,tj->t", e, np.linalg.inv(H), e)
    return -0.5 * (e.shape[1] * np.log(2 * np.pi) + np.linalg.slogdet(H)[1] + quad)


def garch_path(e, om, al, be, rug=False):
    m = np.mean(e**2)
    h = np.empty(e.size)
    for t in range(e.size):
        if t == 0:
            h[t] = m if rug else om + (al + be) * m
        else:
            h[t] = om + al * e[t - 1] ** 2 + be * h[t - 1]
    return h


# -- likelihoods recomputed ----------------------------------------------
def test_ccc_likelihood(data):
    res = sp.mgarch(data, model="ccc")
    p, Y = res.params, data.to_numpy()
    e = Y - p[["us:mu", "uk:mu"]].to_numpy()
    D = np.column_stack(
        [
            np.sqrt(garch_path(e[:, i], *p[[f"{s}:omega", f"{s}:alpha[1]",
                                            f"{s}:beta[1]"]]))
            for i, s in enumerate(["us", "uk"])
        ]
    )  # fmt: skip
    R = np.array([[1, p["rho[uk,us]"]], [p["rho[uk,us]"], 1]])
    H = D[:, :, None] * R * D[:, None, :]
    np.testing.assert_allclose(res.covariances, H, rtol=1e-11)
    assert res.log_likelihood == pytest.approx(mvn(e, H).sum(), rel=1e-13)
    assert res.n_params == 9
    assert res.aic == pytest.approx(18 - 2 * res.log_likelihood)


def test_dcc_likelihood_and_nesting_of_ccc(data):
    res = sp.mgarch(data, model="dcc")
    p, Y = res.params, data.to_numpy()
    e = Y - p[["us:mu", "uk:mu"]].to_numpy()
    sd = np.sqrt(
        np.column_stack(
            [
                garch_path(e[:, i], p[f"{s}:omega"], p[f"{s}:alpha[1]"],
                           p[f"{s}:beta[1]"])
                for i, s in enumerate(["us", "uk"])
            ]
        )
    )  # fmt: skip
    z, a, b = e / sd, p["a"], p["b"]
    R = np.array([[1, p["rho[uk,us]"]], [p["rho[uk,us]"], 1]])
    Q = ((1 - a - b) * R + a * z.T @ z) / (1 - b)  # Stata's start
    lag = np.ones((2, 2))
    H = np.empty((len(Y), 2, 2))
    for t in range(len(Y)):
        Q = (1 - a - b) * R + a * lag + b * Q
        d = np.sqrt(np.diag(Q))
        H[t] = Q / np.outer(d, d) * np.outer(sd[t], sd[t])
        lag = np.outer(z[t], z[t])
    np.testing.assert_allclose(res.covariances, H, rtol=1e-10)
    assert res.log_likelihood == pytest.approx(mvn(e, H).sum(), rel=1e-12)
    ccc = sp.mgarch(data, model="ccc")
    # a = 0 gives constant correlations
    assert res.log_likelihood >= ccc.log_likelihood - 1e-8
    path = res.correlation_path("us", "uk")
    assert path.iloc[-1] == pytest.approx(res.correlations[-1, 1, 0])


def _bekk_path(e, CC, A, B):
    S = e.T @ e / len(e)
    H, lag, prev = np.empty((len(e), 2, 2)), S, S
    for t in range(len(e)):
        H[t] = CC + A.T @ lag @ A + B.T @ prev @ B
        lag, prev = np.outer(e[t], e[t]), H[t]
    return H


def test_bekk_structures(data):
    fits = {
        s: sp.mgarch(data, model="bekk", structure=s)
        for s in ("scalar", "diagonal", "full")
    }
    for res in fits.values():
        e = data.to_numpy() - res.params[["us:mu", "uk:mu"]].to_numpy()
        x = res.extra
        A, B = (np.asarray(x[k]).reshape(2, 2) for k in ("A", "B"))
        H = _bekk_path(e, np.asarray(x["const"]), A, B)
        np.testing.assert_allclose(res.covariances, H, rtol=1e-9)
        assert res.log_likelihood == pytest.approx(mvn(e, H).sum(), rel=1e-12)
    ll = {s: r.log_likelihood for s, r in fits.items()}
    assert ll["scalar"] <= ll["diagonal"] + 1e-7
    assert ll["diagonal"] <= ll["full"] + 1e-7


def test_dvech_contains_diagonal_bekk(data):
    """Diagonal BEKK is the diagonal VECH with A[i,j] = a_i a_j and B[i,j] =
    b_i b_j, so its maximum cannot be higher."""
    vech = sp.mgarch(data, model="dvech")
    bekk = sp.mgarch(data, model="bekk", structure="diagonal")
    assert bekk.log_likelihood <= vech.log_likelihood + 1e-7
    p = vech.params
    e = data.to_numpy() - p[["us:mu", "uk:mu"]].to_numpy()
    S = e.T @ e / len(e)
    for i, j in [("us", "us"), ("uk", "us"), ("uk", "uk")]:
        u, v = (["us", "uk"].index(s) for s in (i, j))
        h, xy = np.empty(len(e)), e[:, u] * e[:, v]
        lag, prev = S[u, v], S[u, v]
        for t in range(len(e)):
            h[t] = p[f"S[{i},{j}]"] + p[f"A[{i},{j}]"] * lag + p[f"B[{i},{j}]"] * prev
            lag, prev = xy[t], h[t]
        np.testing.assert_allclose(vech.covariance_path(i, j), h, rtol=1e-9)


def test_multivariate_t_likelihood():
    y = simulate_dcc(3, nu=6)
    res = sp.mgarch(y, model="ccc", dist="t")
    e, H, nu = res.residuals.to_numpy(), res.covariances, res.nu
    ll = [
        stats.multivariate_t.logpdf(e[t], shape=H[t] * (nu - 2) / nu, df=nu)
        for t in range(len(e))
    ]
    assert res.log_likelihood == pytest.approx(np.sum(ll), rel=1e-11)
    assert abs(nu - 6) < 3.3 * res.std_errors["nu"]


def test_t_copula_likelihood():
    """Margins plus the t copula density at u = F(z), dates with the fitted
    correlations."""
    y = simulate_dcc(3, nu=6)
    res = sp.mgarch(y, model="copula", dist="t")
    total, x = 0.0, []
    for s in y:
        g = sp.garch(y[s], dist="t")
        assert res.params[f"{s}:nu"] == pytest.approx(g.nu, rel=1e-6)
        total += g.log_likelihood
        u = stats.t.cdf(g.std_residuals / np.sqrt((g.nu - 2) / g.nu), g.nu)
        x.append(stats.t.ppf(u, res.params["nu"]))
    x, nu, R = np.column_stack(x), res.params["nu"], res.correlations
    joint = [stats.multivariate_t.logpdf(x[t], shape=R[t], df=nu) for t in range(500)]
    total += np.sum(joint) - stats.t.logpdf(x, nu).sum()
    assert res.log_likelihood == pytest.approx(total, abs=1e-6)


# -- standard errors -----------------------------------------------------
def _dcc_second_step(v, Y, rows=slice(None)):
    """Per-date second-step terms as a function of every first-step quantity:
    v = (theta_1, theta_2, vech(tau), a, b)."""
    z = np.empty(Y.shape)
    for i in range(2):
        mu, om, al, be = v[4 * i : 4 * i + 4]
        e = Y[:, i] - mu
        z[:, i] = e / np.sqrt(garch_path(e, om, al, be, rug=True))
    tau = np.array([[v[8], v[9]], [v[9], v[10]]])
    a, b = v[11:]
    Q, lag, out = tau, np.ones((2, 2)), np.empty(len(Y))
    for t in range(len(Y)):
        Q = (1 - a - b) * tau + a * lag + b * Q
        r = Q[0, 1] / np.sqrt(Q[0, 0] * Q[1, 1])
        x, w = z[t]
        out[t] = -0.5 * (
            np.log(1 - r * r)
            + (x * x + w * w - 2 * r * x * w) / (1 - r * r)
            - x * x
            - w * w
        )
        lag = np.outer(z[t], z[t])
    return out, z


def _first_step(th, y):
    e = y - th[0]
    h = garch_path(e, *th[1:], rug=True)
    return -0.5 * (np.log(2 * np.pi) + np.log(h) + e * e / h)


def _gradient(f, x, step):
    cols = []
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = step[i]
        cols.append((f(x + d) - f(x - d)) / (2 * step[i]))
    return np.column_stack([np.atleast_1d(c) for c in cols])


def test_two_step_robust_standard_errors_by_brute_force():
    """The estimator solves stacked moment conditions: the scores of the two
    univariate likelihoods, the sample covariance of the standardised
    residuals, and the score of (a, b). The covariance is J^{-1} S J^{-T} with
    J their full Jacobian. Everything is recomputed here."""
    y = simulate_dcc(11, T=300)
    res = sp.mgarch(
        y, model="dcc", estimation="two_step", presample="rugarch", vce="robust"
    )
    Y, T = y.to_numpy(), len(y)
    th = res.params.to_numpy()
    tau = np.cov(_dcc_second_step(np.r_[th[:8], 1, 0, 1, th[8:]], Y)[1].T)
    v = np.r_[th[:8], tau[0, 0], tau[0, 1], tau[1, 1], th[8:]]
    step = 1e-4 * np.maximum(np.abs(v), 0.02)

    def moments(v):
        out = np.empty((T, 13))
        for i in range(2):
            lo = slice(4 * i, 4 * i + 4)
            out[:, lo] = _gradient(
                lambda th, i=i: _first_step(th, Y[:, i]), v[lo], step[lo]
            )
        _, z = _dcc_second_step(v, Y)
        c = z - z.mean(axis=0)
        pairs = np.column_stack([c[:, 0] ** 2, c[:, 0] * c[:, 1], c[:, 1] ** 2])
        out[:, 8:11] = pairs * T / (T - 1) - v[8:11]
        out[:, 11:] = _gradient(
            lambda ab: _dcc_second_step(np.r_[v[:11], ab], Y)[0], v[11:], step[11:]
        )
        return out

    M = moments(v)
    np.testing.assert_allclose(M.sum(axis=0)[8:11], 0.0, atol=1e-8)
    J = _gradient(lambda w: moments(w).sum(axis=0), v, step)
    inv = np.linalg.inv(J)
    V = inv @ (M.T @ M) @ inv.T
    se = np.sqrt(np.diag(V))[[*range(8), 11, 12]]
    # nested central differences are good to about 1e-3 here
    np.testing.assert_allclose(res.std_errors, se, rtol=5e-3)


def test_one_step_vce_kinds(data):
    """The sandwich is V_oim V_opg^{-1} V_oim, at the same estimates."""
    fits = {v: sp.mgarch(data, model="ccc", vce=v) for v in ("oim", "opg", "robust")}
    base = fits["oim"]
    for res in fits.values():
        np.testing.assert_allclose(res.params, base.params, rtol=1e-9)
    V = [fits[v].vcov.to_numpy() for v in ("oim", "opg", "robust")]
    np.testing.assert_allclose(V[2], V[0] @ np.linalg.inv(V[1]) @ V[0], rtol=1e-5)
    stata = sp.mgarch(data, model="ccc", vce="robust", ssc="stata")
    np.testing.assert_allclose(stata.vcov, V[2] * 500 / 499, rtol=1e-12)


# -- invariances ---------------------------------------------------------
@pytest.mark.parametrize("model, unit_free", [("dcc", "a b"), ("bekk", "A B")])
def test_units_and_order_of_the_series(data, model, unit_free):
    """The BEKK constant is singular in this sample, an edge whose element is
    held fixed in the information matrix whatever the order or the units."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*edge of the parameter")
        res = sp.mgarch(data, model=model)
        other = sp.mgarch(data[["uk", "us"]] * 100.0, model=model)
    if model == "bekk":
        assert res.std_errors.isna().sum() == 1
    names = [n for n in res.params.index if n[0] in unit_free and "rho" not in n]
    np.testing.assert_allclose(other.params[names], res.params[names], atol=1e-3)
    np.testing.assert_allclose(
        other.std_errors[names], res.std_errors[names], rtol=5e-3
    )
    jac = 2 * len(data) * np.log(100.0)
    assert other.log_likelihood == pytest.approx(res.log_likelihood - jac, abs=2e-4)
    np.testing.assert_allclose(
        other.covariances[:, ::-1, ::-1], 1e4 * res.covariances, rtol=5e-3
    )


# -- forecasts -----------------------------------------------------------
def test_bekk_forecasts_and_impulse_response(data):
    res = sp.mgarch(data, model="bekk")
    A, B, C = (np.asarray(res.extra[k]).reshape(2, 2) for k in ("A", "B", "const"))
    e = res.residuals.to_numpy()[-1]
    H = [C + A.T @ np.outer(e, e) @ A + B.T @ res.covariances[-1] @ B]
    for _ in range(3):
        H.append(C + A.T @ H[-1] @ A + B.T @ H[-1] @ B)
    np.testing.assert_allclose(res.forecast(4), H, rtol=1e-10)
    far = res.unconditional_covariance
    np.testing.assert_allclose(C + A.T @ far @ A + B.T @ far @ B, far, rtol=1e-9)

    # response to a shock xi at the long-run covariance: the difference of the
    # two forecast paths, with and without it
    xi = np.array([2.0, -1.0])
    val, vec = np.linalg.eigh(far)
    root = vec @ np.diag(np.sqrt(val)) @ vec.T
    hit = C + A.T @ np.outer(root @ xi, root @ xi) @ A + B.T @ far @ B
    irf = res.volatility_irf(xi, horizon=5)
    for h in range(5):
        want = hit - far
        got = irf.iloc[h]
        assert got["var[us]"] == pytest.approx(want[0, 0], abs=1e-10)
        assert got["cov[uk,us]"] == pytest.approx(want[0, 1], abs=1e-10)
        assert got["var[uk]"] == pytest.approx(want[1, 1], abs=1e-10)
        hit = C + A.T @ hit @ A + B.T @ hit @ B
    # the shock of the last date gives the forecast path less its baseline
    last = res.volatility_irf(date=-1, horizon=1)
    flat = C + A.T @ res.covariances[-1] @ A + B.T @ res.covariances[-1] @ B
    assert last.iloc[0]["var[us]"] == pytest.approx((H[0] - flat)[0, 0], abs=1e-10)
    with pytest.raises(MethodIncompatibility, match="closed form"):
        sp.mgarch(data, model="ccc").volatility_irf([1, 0])


def test_dcc_forecast_rule(data):
    """Variances and correlations are forecast separately; R_{T+h} decays to
    the target at rate a + b (compared while the gap is above rounding)."""
    res = sp.mgarch(data, model="dcc")
    F, p = res.forecast(40), res.params
    for i, s in enumerate(["us", "uk"]):
        h, pers = F[0, i, i], p[f"{s}:alpha[1]"] + p[f"{s}:beta[1]"]
        for k in range(1, 40):
            h = p[f"{s}:omega"] + pers * h
            assert F[k, i, i] == pytest.approx(h, rel=1e-10)
    r = res.forecast_correlation(40)[:, 0, 1]
    gap = r[:12] - p["rho[uk,us]"]
    np.testing.assert_allclose(gap[1:] / gap[:-1], p["a"] + p["b"], rtol=1e-8)


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_portfolio_risk_against_simulated_returns(dist):
    y = simulate_dcc(5, nu=6)
    res = sp.mgarch(y, model="ccc", dist=dist)
    w, n = np.array([0.3, 0.7]), 400_000
    draws = res.simulate_next(n, seed=0).to_numpy() @ w
    var = res.value_at_risk(w, alpha=0.05)
    share = np.mean(draws < var)
    assert abs(share - 0.05) < 4 * np.sqrt(0.05 * 0.95 / n)
    tail = draws[draws < var]
    es = res.expected_shortfall(w, alpha=0.05)
    assert abs(tail.mean() - es) < 4 * tail.std() / np.sqrt(tail.size)
    # a Series of weights is matched by name
    named = pd.Series({"uk": 0.7, "us": 0.3})
    assert res.value_at_risk(named, alpha=0.05) == pytest.approx(var)
    vol = res.portfolio_volatility(w)
    assert vol.iloc[7] == pytest.approx(np.sqrt(w @ res.covariances[7] @ w))


def test_variance_regressors_and_their_forecasts(data):
    x = np.random.default_rng(0).standard_normal(len(data))
    d = data.assign(x=x)
    res = sp.mgarch(d, y=["us", "uk"], model="ccc", variance_exog="x")
    p = res.params
    for i, s in enumerate(["us", "uk"]):
        om = np.exp(p[f"{s}:ln_omega"] + 0.7 * p[f"{s}:het:x"])
        want = (
            om
            + p[f"{s}:alpha[1]"] * res.residuals[s].iloc[-1] ** 2
            + p[f"{s}:beta[1]"] * res.covariances[-1, i, i]
        )
        assert res.forecast(1, variance_exog=[0.7])[0, i, i] == pytest.approx(want)
    with pytest.raises(StatsPAIError):
        res.forecast(1)


# -- component models ----------------------------------------------------
def test_ewma_decay_is_the_maximum_and_its_forecast_is_flat(data):
    res = sp.mgarch(data, model="ewma")
    lam = res.params["lam"]
    for other in (lam - 0.01, min(lam + 0.01, 0.999)):
        fixed = sp.mgarch(data, model="ewma", lam=float(other))
        assert fixed.log_likelihood < res.log_likelihood
    e, H = res.residuals.to_numpy(), res.covariances
    for t in (1, 50, 499):
        want = (1 - lam) * np.outer(e[t - 1], e[t - 1]) + lam * H[t - 1]
        np.testing.assert_allclose(H[t], want, rtol=1e-12)
    F = res.forecast(3)
    np.testing.assert_allclose(F[2], F[0], rtol=1e-14)


def test_estimates_on_the_edge_are_reported_without_standard_errors():
    """Independent draws: the best decay is one (a constant matrix), and the
    correlations do not move."""
    y = np.random.default_rng(0).standard_normal((1500, 6))
    with pytest.warns(RuntimeWarning, match="edge of the parameter space"):
        res = sp.mgarch(y, model="ewma")
    assert res.params["lam"] > 0.99
    assert np.isnan(res.std_errors["lam"])
    assert res.converged


def test_gogarch_recovers_the_factors():
    """y_t = M f_t with independent GARCH factors of unit variance: the
    conditional covariance is M diag(h_t) M'."""
    rng, T = np.random.default_rng(2), 4000
    M = np.array([[1.0, 0.4], [-0.3, 0.9]])
    h, f, V = np.ones(2), np.empty((T, 2)), np.empty((T, 2))
    al, be = np.array([0.15, 0.08]), np.array([0.80, 0.85])
    for t in range(T):
        V[t] = h
        f[t] = np.sqrt(h) * rng.standard_normal(2)
        h = (1 - al - be) + al * f[t] ** 2 + be * h
    y = pd.DataFrame(f @ M.T, columns=["a", "b"])
    truth = np.einsum("ik,tk,jk->tij", M, V, M)
    ica = sp.mgarch(y, model="gogarch", seed=0)
    ml = sp.mgarch(y, model="gogarch", rotation="ml")
    assert ml.log_likelihood >= ica.log_likelihood - 1e-6
    for i, j in [(0, 0), (1, 0), (1, 1)]:
        assert np.corrcoef(ml.covariances[500:, i, j], truth[500:, i, j])[0, 1] > 0.97
    load = np.asarray(ml.extra["loadings"])
    H = np.einsum("ik,tk,jk->tij", load, _factor_variances(ml, load), load)
    np.testing.assert_allclose(H, ml.covariances, rtol=1e-8)


def _factor_variances(res, load):
    inv = np.linalg.inv(load)
    return np.einsum("ki,tij,kj->tk", inv, res.covariances, inv)


def test_cholesky_model_is_positive_definite_and_orthogonalises(data):
    res = sp.mgarch(data, model="cholesky")
    eig = np.linalg.eigvalsh(res.covariances)
    assert eig.min() > 0
    assert res.n_obs < len(data)  # the first dates start the regressions
    assert res.index[0] == len(data) - res.n_obs


# -- checks of a fitted model --------------------------------------------
def test_diagnostics_reject_for_raw_series_and_not_for_the_model():
    y = simulate_dcc(21, T=2000)
    res = sp.mgarch(y, model="dcc", estimation="two_step")
    tab = res.diagnostic_tests(lags=10)
    raw = sp.mgarch_diag(y - y.mean(), y.cov().to_numpy(), lags=10)
    assert raw["p"].max() < 1e-4
    assert tab["p"].min() > 0.005


# -- input handling ------------------------------------------------------
def test_index_and_missing_ends():
    y = simulate_dcc(1, T=300)
    y.index = pd.date_range("2020-01-01", periods=300, freq="D")
    pad = y.copy()
    pad.iloc[:3, 0] = np.nan
    pad.iloc[-2:, 1] = np.nan
    res = sp.mgarch(pad, model="ccc")
    same = sp.mgarch(y.iloc[3:-2], model="ccc")
    assert res.n_obs == 295
    assert res.index[0] == y.index[3]
    assert res.log_likelihood == pytest.approx(same.log_likelihood, abs=1e-9)
    pad.iloc[100, 0] = np.nan
    with pytest.raises(StatsPAIError, match="mgarch"):
        sp.mgarch(pad, model="ccc")


def test_unusable_input(data):
    twin = data.assign(sum=data["us"] + data["uk"])
    with pytest.raises(StatsPAIError, match="mgarch"):
        sp.mgarch(twin)
    with pytest.raises(StatsPAIError, match="mgarch"):
        sp.mgarch(data.assign(c=1.0))
    with pytest.raises(StatsPAIError, match="mgarch"):
        sp.mgarch(data[["us"]])
    with pytest.raises(StatsPAIError, match="mgarch"):
        sp.mgarch(data, y=["us", "nope"])


def test_options_that_do_not_apply_are_refused(data):
    bad = [
        dict(model="garch"),
        dict(model="dcc", structure="diagonal"),
        dict(model="bekk", estimation="two_step"),
        dict(model="dvech", lam=0.9),
        dict(model="dcc", estimation="two_step", vce="opg"),
        dict(model="dcc", variance_model="gjr"),
        dict(model="dcc", dist="skewt"),
        dict(model="ewma", lam=1.2),
        dict(model="ccc", window=5),
        dict(model="copula", copula="angles", window=2),
    ]
    for kw in bad:
        with pytest.raises(StatsPAIError, match="mgarch") as err:
            sp.mgarch(data, **kw)
        assert err.value.recovery_hint


def test_small_models_of_the_copula_family(data):
    """With two series the local correlation of the angles uses three dates,
    the fewest that give a full-rank matrix."""
    res = sp.mgarch(data, model="copula", copula="angles")
    assert res.extra["window"] == 3
    assert np.abs(res.correlations[:, 0, 1]).max() < 1
    gjr = sp.mgarch(data, model="dcc", estimation="two_step", variance_model="gjr")
    for s in data:
        uni = sp.garch(data[s], model="gjr", vce="robust")
        assert gjr.params[f"{s}:gamma[1]"] == pytest.approx(uni.gamma[0], abs=1e-5)
        assert gjr.std_errors[f"{s}:gamma[1]"] == pytest.approx(
            uni.std_errors["gamma[1]"], rel=1e-3
        )


def test_result_object(data):
    res = sp.mgarch(data, model="dcc", estimation="two_step")
    again = pickle.loads(pickle.dumps(res))
    np.testing.assert_array_equal(again.forecast(3), res.forecast(3))
    assert "Dynamic conditional correlation" in res.summary()
    tab = res.tidy()
    assert list(tab["term"]) == list(res.params.index)
    ci = res.conf_int()
    np.testing.assert_allclose(
        ci["upper"] - ci["lower"], 2 * 1.959963984540054 * res.std_errors
    )
    u = res.std_residuals.to_numpy()
    np.testing.assert_allclose(
        np.sum(u**2, axis=1),
        np.einsum(
            "ti,tij,tj->t",
            res.residuals,
            np.linalg.inv(res.covariances),
            res.residuals,
        ),
        rtol=1e-10,
    )


def test_common_volatility_finds_the_combination_without_arch():
    """x1 = f + u1, x2 = f + u2 with one ARCH factor f: x1 - x2 is the only
    combination whose conditional variance is constant."""
    rng, T = np.random.default_rng(5), 5000
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = np.sqrt(0.5 + 0.5 * f[t - 1] ** 2) * rng.standard_normal()
    x = f[:, None] + rng.standard_normal((T, 2))
    res = sp.common_volatility(x, lags=5)
    last = res.transform.to_numpy()[:, -1]
    assert last[0] / last[1] == pytest.approx(-1.0, abs=0.15)
    assert res.arch_tests.loc["pvc1", "p"].max() < 1e-10
    assert res.arch_tests.loc["pvc2", "p"].min() > 0.01
