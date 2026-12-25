"""Options of the volatility, count, factor, subset and long-memory functions
that no other comparison uses.

Reference: ``_fixtures/_generate_option_values_ts2_R.R`` (rmgarch, MTS,
depmixS4, glarma, fracdiff, leaps, base R). Where neither R nor Stata has the
option the result is recomputed here from its definition, with derivatives
exact to rounding (``_exact_derivs.py``): ``opg`` and robust variances of the
count models, the diagonal memory of the multinomial model, imputation given
the first rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_twostep as two

from ._exact_derivs import hessian, scores

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "option_values_ts2_R.json").read_text(encoding="utf-8"))
OLD = json.loads((HERE / "spectral_filter_astsa.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(HERE / "nonlinear_ts_data.csv")
MG = pd.read_csv(HERE / "mgarch_data.csv")
Y3 = ["r1", "r2", "r3"]
DATES = np.array([1, 2, 3, 50, 400, 799, 800]) - 1


def series(name):
    return DATA[name].dropna().to_numpy(dtype=float)


def close(a, b, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float).ravel(),
        np.asarray(b, dtype=float).ravel(),
        rtol=rtol,
        atol=atol,
    )


# -- multivariate GARCH --------------------------------------------------------


def test_normal_copula_is_that_of_rmgarch():
    """Covariances and likelihood at rmgarch's estimates; ours are not lower."""
    ref, Y = R["copula_normal"], MG[Y3].to_numpy()
    b, none, ms = np.array(ref["b"]), np.empty((800, 0)), []
    for i, s in enumerate(Y3):
        m = two.Marginal(Y[:, i], s, none, [], True, 1, 1, "rugarch", "stationary")
        m.theta = b[4 * i : 4 * i + 4]
        ms.append(m)
    U = two.first_step_state(ms, [m.theta for m in ms], copula=True)
    # rmgarch cuts probabilities at 0.99999, and only at the upper end: a
    # residual of 5.2 becomes 4.3. Ours are not cut, which costs it 6.5 in the
    # log likelihood at the same estimates
    whole = two.CopulaStep(U, "normal")
    loss = whole.terms(b[12:]).sum()
    U = np.minimum(U, 0.99999)
    step = two.CopulaStep(U, "normal")
    loss -= step.terms(b[12:]).sum()
    assert loss == pytest.approx(6.45, abs=0.2)
    x = step.data(b[12:], U)
    path, _ = step.path(b[12:], x, two.sample_cov(x))
    S = np.sqrt(np.column_stack([m.filter(m.theta)[0] for m in ms]))
    H = (path * S[:, :, None] * S[:, None, :])[DATES]
    i, j = np.array([0, 1, 2, 1, 2, 2]), np.array([0, 0, 0, 1, 1, 2])
    close(H[:, i, j], ref["H"])
    ll = step.terms(b[12:]).sum() + sum(m.filter(m.theta)[2].sum() for m in ms)
    close(ll, ref["ll"], 1e-11)
    fit = sp.mgarch(MG, y=Y3, model="copula", copula="normal", presample="rugarch")
    assert 0.0 <= fit.log_likelihood - (ref["ll"] + loss) < 0.5


@pytest.mark.parametrize("kind", ["egarch", "gjr", "aparch", "tgarch", "ngarch"])
def test_first_step_variance_model_is_that_of_garch(kind):
    fit = sp.mgarch(
        MG,
        y=Y3,
        model="dcc",
        estimation="two_step",
        presample="rugarch",
        variance_model=kind,
    )
    for name in Y3:
        kw = {} if kind in ("egarch", "gjr") else {"presample": "rugarch"}
        one = sp.garch(MG[name], model=kind, **kw)
        ours = fit.params[[k for k in fit.params.index if k.startswith(f"{name}:")]]
        close(ours, one.coef, 1e-6, atol=1e-7)


@pytest.mark.parametrize("window", [6, 10])
def test_window_of_the_local_correlations(window):
    ref = R["tsetsui"]
    z, own = np.array(ref["z"]), ref[f"m{window}"]
    b = np.array(own["b"])  # (theta1, theta2, nu) = (b, a, nu)
    step = two.CorrelationStep(z, "vcc", "t", "rugarch", window)
    path, _ = step.path(b[[1, 0, 2]], z, two.sample_cov(z))
    close(path[[19, 399, 799]], own["R"], 1e-8)


@pytest.mark.parametrize("model, structure", [("bekk", "diagonal"), ("dvech", "full")])
def test_targeting_makes_the_long_run_covariance_that_of_the_sample(model, structure):
    pair = MG[["r1", "r2"]]
    fit = sp.mgarch(pair, model=model, structure=structure, targeting=True)
    E = np.asarray(fit.residuals)
    S = E.T @ E / len(E)
    close(fit.unconditional_covariance, S, 1e-8)


@pytest.mark.parametrize("lags", [3, 7])
def test_mchdiag_lags(lags):
    E = (MG[Y3] - MG[Y3].mean()).to_numpy()
    fit = sp.mgarch(MG, y=Y3, model="ewma", lam=0.96)
    tab = sp.mgarch_diag(E, fit.covariances, lags=lags)
    # MTS prints seven significant digits
    close(tab["statistic"], R["mchdiag"][str(lags)], 1e-6)


def test_arch_tests_of_the_volatility_components():
    fit = sp.common_volatility(MG, y=Y3, test_lags=(2, 5))
    tab = fit.arch_tests
    assert list(tab["lags"]) == [2, 5] * 3
    for (name, m), got in tab.set_index("lags", append=True)["F"].items():
        c = np.asarray(fit.components[name]) ** 2
        frame = pd.DataFrame({"y": c, **{f"l{j}": 0.0 for j in range(1, m + 1)}})
        for j in range(1, m + 1):
            frame[f"l{j}"] = frame["y"].shift(j)
        frame = frame.dropna()
        rhs = " + ".join(f"l{j}" for j in range(1, m + 1))
        ols = sp.regress(f"y ~ {rhs}", data=frame)
        close(got, ols.diagnostics["F-statistic"], 1e-8)


# -- hidden Markov model with one standard deviation ---------------------------


def test_hmm_common_variance():
    y = pd.read_csv(HERE / "option_values_ts_dax.csv")["y"].to_numpy()
    fit, ref = sp.hmm(y, 2, variance="common"), R["hmm_common"]
    names = ["mean[1]", "mean[2]", "sigma[1]", "p[1->2]", "p[2->1]"]
    close(fit.log_likelihood, ref["loglik"], 1e-11)
    close(fit.params[names], ref["par"], 1e-7)
    close(fit.std_errors[names], ref["se"], 1e-6)
    assert fit.params["sigma[1]"] == fit.params["sigma[2]"]


# -- count and multinomial models ----------------------------------------------


def _log_factorial(y):
    return np.cumsum(np.log(np.r_[1.0, np.arange(1, y.max() + 1)]))[y.astype(int)]


def _glarma_terms(y, X, n_ma):
    fact = _log_factorial(y)

    def f(p):
        beta, th = p[: X.shape[1]], p[X.shape[1] :]
        e, out = np.zeros(y.size + n_ma, dtype=complex), np.empty(y.size, dtype=complex)
        for t in range(y.size):
            z = sum(th[j] * e[t + n_ma - 1 - j] for j in range(n_ma))
            w = X[t] @ beta + z
            mu = np.exp(w)
            e[t + n_ma] = (y[t] - mu) / np.sqrt(mu)
            out[t] = y[t] * w - mu - fact[t]
        return out

    return f


def _acm_terms(y, x):
    fact = _log_factorial(y)

    def f(p):
        b, omega, alpha, gamma = p
        mult = np.exp(b * x)
        v = y / mult
        lam, out = v.mean(), np.empty(y.size - 1, dtype=complex)
        for t in range(1, y.size):
            lam = omega + alpha * v[t - 1] + gamma * lam
            mu = lam * mult[t]
            out[t - 1] = y[t] * np.log(mu) - mu - fact[t]
        return out

    return f


def _multinomial_terms(d):
    """States -1 and 0 against 1; own memory only."""

    def f(p):
        c, A, B = p[:2], p[2:6].reshape(2, 2), p[6:8]
        eta, e = c / (1 - B), np.zeros(2, dtype=complex)
        out = np.empty(len(d), dtype=complex)
        for t in range(len(d)):
            eta = c + A @ e + B * eta
            w = np.exp(eta)
            pi = w / (1 + w.sum())
            e = d[t] - pi
            out[t] = d[t] @ eta - np.log(1 + w.sum())
        return out

    return f


def _count_cases():
    n = 400
    y, x = series("gl_y")[:n], series("gl_x")[:n]
    frame = DATA.iloc[:n]
    X = np.column_stack([np.ones(n), x])
    state = series("state")[:600]
    d = np.column_stack([state == -1.0, state == 0.0]).astype(float)
    return {
        "glarma": (
            lambda **k: sp.glarma("gl_y", ["gl_x"], data=frame, ma=2, **k),
            _glarma_terms(y, X, 2),
        ),
        "glarma_nocons": (
            lambda **k: sp.glarma(
                "gl_y", ["gl_x"], data=frame, ma=2, constant=False, **k
            ),
            _glarma_terms(y, X[:, 1:], 2),
        ),
        "acm": (
            lambda **k: sp.acm(series("acm_y"), (1, 1), series("acm_x"), **k),
            _acm_terms(series("acm_y"), series("acm_x")),
        ),
        "multinomial_acm": (
            lambda **k: sp.multinomial_acm(state, memory="diagonal", base=1.0, **k),
            _multinomial_terms(d),
        ),
    }


@pytest.mark.parametrize("name", ["glarma", "glarma_nocons", "acm", "multinomial_acm"])
def test_variances_of_the_count_models(name):
    call, terms = _count_cases()[name]
    fit = call()
    b = fit.params.to_numpy(float)
    G = scores(terms, b)
    close(terms(b).sum().real, fit.log_likelihood, 1e-11)
    size = fit.std_errors.to_numpy(float)
    assert np.abs(G.sum(axis=0) * size).max() < 1e-6  # a maximum
    H = -hessian(
        None, b, step=0.02, scale=size, grad=lambda p: scores(terms, p).sum(axis=0)
    )
    bread, meat = np.linalg.inv(H), G.T @ G
    want = {"oim": bread, "opg": np.linalg.inv(meat), "robust": bread @ meat @ bread}
    for vce, V in want.items():
        got = call(vce=vce)
        close(got.params, b, 1e-9, atol=1e-10)
        close(got.std_errors, np.sqrt(np.diag(V)), 1e-6)


def test_glarma_without_a_constant_is_that_of_r():
    fit = sp.glarma("gl_y", ["gl_x"], data=DATA.iloc[:400], ma=2, constant=False)
    ref = R["glarma_nocons"]
    close(fit.log_likelihood, ref["loglik"], 1e-10)
    close(fit.params, ref["delta"], 1e-6)
    close(fit.std_errors, ref["se"], 1e-6)


# -- long memory, subsets, filters ---------------------------------------------


def test_fractional_noise_from_given_shocks():
    ref = R["fracdiff_sim"]
    x = sp.arfima_simulate(60, 0.3, innovations=ref["e"])
    close(x, ref["x"], 1e-9)
    scaled = sp.arfima_simulate(60, 0.3, innovations=ref["e"], sigma=2.0, mean=5.0)
    close(scaled, 5.0 + 2.0 * np.array(ref["x"]), 1e-9)
    two_ = sp.arfima_simulate(
        60, 0.3, innovations=np.column_stack([ref["e"], ref["e"]]), n_series=2
    )
    close(two_[:, 1], ref["x"], 1e-9)


@pytest.mark.parametrize("order", [6, 12])
def test_subsets_after_a_long_autoregression_of_given_order(order):
    ref = R["arma_subsets"][str(order)]
    res = sp.arma_subsets(series("tar"), 4, 3, ar_order=order, max_size=5)
    tab = res.table.sort_values("size")
    assert res.ar_order == order and res.n == ref["n"]
    close(tab["rss"], ref["rss"], 1e-10)
    close(tab["adj_r2"], ref["adjr2"], 1e-9)
    close(tab["cp"], ref["cp"], 1e-8, atol=1e-8)
    # leaps leaves the constant's own rounding of the criterion: the same up to
    # an additive term common to the sizes
    gap = tab["bic"].to_numpy() - np.array(ref["bic"])
    close(gap, np.full(5, gap[0]), 1e-7, atol=1e-8)


def test_untapered_filter_weights():
    """``SigExtract`` multiplies the inverse transform by a cosine bell; the
    weights without it are that transform."""
    ref, m = OLD["signal"]["low"], 20
    y = np.array(OLD["data"]["y"])
    plain = sp.extract_signal(y, (0, 0.11), n_terms=m, keep_zero=False, taper=False)
    s = np.array(ref["s"])
    bell = 0.5 * (1 + np.cos(2 * np.pi * s / (m - 1)))
    close(plain.weights.loc[s] * bell, ref["a"], atol=1e-13)


def test_frequency_is_a_change_of_unit():
    kw = dict(ar=[0.5, -0.3], ma=[0.4], sigma2=2.0, n_freq=64)
    one, year = sp.arma_spectrum(**kw), sp.arma_spectrum(frequency=12.0, **kw)
    close(year["freq"], 12.0 * one["freq"], 1e-14)
    close(year["spectrum"], one["spectrum"] / 12.0, 1e-14)


# -- factors -------------------------------------------------------------------


@pytest.mark.parametrize("criterion, key", [("ICp1", "ic1"), ("ICp3", "ic3")])
@pytest.mark.parametrize("demean", ["none", "series"])
def test_principal_components_of_the_periods(demean, criterion, key):
    X, ref = np.array(R["pca"]["X"]), R["pca"][demean]
    fit = sp.asymptotic_pca(X, demean=demean, criterion=criterion)
    close(fit.criteria[criterion], ref[key], 1e-9)
    close(fit.criteria["ICp2"], ref["ic2"], 1e-9)
    assert fit.n_factors == int(np.argmin(ref[key]))
    k = min(2, fit.n_factors)
    u = np.array(ref["u"])[:, :k] * np.sqrt(len(X))
    close(np.abs(fit.factors.iloc[:, :k]), np.abs(u), 1e-8, atol=1e-10)
    fit = sp.asymptotic_pca(X, 2, refine=True)
    ref = R["pca"]["refine"]
    close(np.abs(fit.factors), np.abs(ref["u"]) * np.sqrt(len(X)), 1e-8, atol=1e-10)
    # one eigenvalue is zero once the means are removed
    close(fit.eigenvalues, ref["ev"], 1e-9, atol=1e-12)


def test_constrained_factors_of_series_already_standardised():
    X = pd.read_csv(HERE / "mts_varma_data.csv").iloc[:, :5]
    H = np.c_[[1, 1, 1, 0, 0], [0, 0, 0, 1, 1], [1, 0, 0, 1, 0]]
    whole = sp.constrained_factor(X, H, n_factors=2)
    Z = (X - X.mean()) / X.std()
    plain = sp.constrained_factor(Z, H, n_factors=2, standardize=False)
    sign = np.sign(np.sum(whole.omega.to_numpy() * plain.omega.to_numpy(), axis=0))
    ratio = whole.omega.to_numpy() / (plain.omega.to_numpy() * sign)
    # the two divisors of the standard deviation, T and T - 1
    close(ratio, np.full(ratio.shape, ratio[0, 0]), 1e-9)
    close(whole.explained, plain.explained, 1e-10)


# -- imputation ----------------------------------------------------------------


def test_imputation_given_the_first_row():
    """The joint normal distribution of the rows after the first, whose shock
    is zero: ``method="conditional"``."""
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    M = np.array([[0.3, 0.0], [0.1, 0.2]])
    c, S = np.array([1.0, 2.0]), np.array([[1.0, 0.3], [0.3, 0.8]])
    rng = np.random.default_rng(4)
    T = 12
    Y = rng.multivariate_normal([2.0, 3.0], np.eye(2), size=T)
    mean, load = np.zeros((T, 2)), np.zeros((T, 2, 2 * T))
    mean[0] = Y[0]
    for t in range(1, T):
        mean[t] = c + A @ mean[t - 1]
        load[t] = A @ load[t - 1]
        load[t][:, 2 * t : 2 * t + 2] += np.eye(2)
        if t > 1:
            load[t][:, 2 * t - 2 : 2 * t] += M
    L = load.reshape(2 * T, 2 * T)
    G = L @ np.kron(np.eye(T), S) @ L.T
    lost = np.array([5, 10, 11, 23])
    seen = np.setdiff1d(np.arange(2, 2 * T), lost)
    W = np.linalg.solve(G[np.ix_(seen, seen)], G[np.ix_(seen, lost)]).T
    m, y = mean.ravel(), Y.ravel()
    gap = Y.copy()
    gap[lost // 2, lost % 2] = np.nan
    model = {"ar": [A], "ma": [M], "const": c, "sigma": S}
    frame = pd.DataFrame(gap, columns=["a", "b"])
    out = sp.varma_impute(frame, model, method="conditional")
    assert out.method == "conditional"
    close(out.estimates["estimate"], m[lost] + W @ (y[seen] - m[seen]), 1e-9)
    close(out.vcov, G[np.ix_(lost, lost)] - W @ G[np.ix_(seen, lost)], atol=1e-9)
    # a start far from zero under a unit root: the first level is not a shock
    e = rng.normal(size=61)
    y = 100.0 + np.cumsum(e[1:] + 0.6 * e[:-1])
    gap1 = y.copy()
    gap1[3] = np.nan
    unit = {"ar": [1.0], "ma": [0.6], "sigma": 1.0}
    got = sp.varma_impute(gap1, unit)
    assert got.method == "conditional"
    assert abs(got.estimates["estimate"].iloc[0] - y[3]) < 4 * got.estimates["se"][0]
    exact = sp.varma_impute(frame, model, method="exact")
    close(
        exact.estimates["estimate"],
        sp.varma_impute(frame, model).estimates["estimate"],
        1e-14,
    )
