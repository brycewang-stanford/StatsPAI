"""``sp.bayes_regress`` beyond the normal prior and iid errors, against
posteriors integrated from densities written out here.

Every case compares posterior means (four standard errors), standard
deviations (5 percent) and the marginal likelihood from bridge sampling
(0.05 on the log scale) with importance sampling from the density in the
test; see ``_bayes_exact.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, special, stats

import statspai as sp

sys.path.insert(0, str(Path(__file__).parent))
from _bayes_exact import check, log_columns  # noqa: E402

N = stats.norm
K = dict(draws=6000, burnin=500, seed=5)
KS = dict(K, sigma2_prior=(4, 4), prior_var=10.0)


def ig(s2):
    """sigma2 ~ InvGamma(2, 2), the prior of ``sigma2_prior=(4, 4)``."""
    return stats.invgamma.logpdf(s2, 2, scale=2)


def b10(u):
    return N.logpdf(u, 0, np.sqrt(10.0))


@pytest.fixture(scope="module")
def line():
    rng = np.random.default_rng(3)
    n = 40
    x, z = rng.normal(size=n), rng.uniform(1, 4, size=n)
    df = pd.DataFrame({"x": x, "z": z, "w": rng.uniform(0.5, 2, size=n)})
    df["y"] = 1 + 0.5 * x + stats.t.rvs(4, size=n, random_state=1)
    e = rng.normal(size=n) * np.exp(0.3 * (z - 2)) / np.sqrt(df["w"])
    df["h"] = 1 + 0.5 * x + e
    return df, np.column_stack([np.ones(n), x])


def test_student_t_with_estimated_dof(line):
    df, X = line
    y = df["y"].to_numpy()
    fit = sp.bayes_regress("y ~ x", df, model="t", dof="estimate", **KS)

    def lp(u):
        s2, nu = np.exp(u[:, 2]), np.exp(u[:, 3])
        e = (y - u[:, :2] @ X.T) / np.sqrt(s2)[:, None]
        val = stats.t.logpdf(e, nu[:, None]).sum(1) - 0.5 * len(y) * u[:, 2]
        val += b10(u[:, :2]).sum(1) + ig(s2) + u[:, 2]
        return val + stats.expon.logpdf(nu, scale=25) + u[:, 3]

    check(fit, lp, log_columns(2, 3), sd_tol=0.06)


@pytest.mark.parametrize(
    "prior, density",
    [
        ("laplace(0, 0.3)", lambda b: stats.laplace.logpdf(b, 0, 0.3)),
        ("t(3, 0, 0.5)", lambda b: stats.t.logpdf(b, 3, 0, 0.5)),
        ("cauchy(0, 0.5)", lambda b: stats.cauchy.logpdf(b, 0, 0.5)),
        ("flat", lambda b: np.zeros_like(b)),
    ],
)
def test_normal_errors_with_other_coefficient_priors(line, prior, density):
    df, X = line
    y = df["y"].to_numpy()
    fit = sp.bayes_regress("y ~ x", df, coef_prior={"x": prior}, **KS)

    def lp(u):
        s = np.exp(0.5 * u[:, [2]])
        val = N.logpdf(y - u[:, :2] @ X.T, 0, s).sum(1) + b10(u[:, 0])
        return val + density(u[:, 1]) + ig(s[:, 0] ** 2) + u[:, 2]

    # a flat prior has no marginal likelihood
    check(fit, lp, log_columns(2), lml=prior != "flat")


def test_constraint_cuts_the_prior(line):
    df, X = line
    y = df["y"].to_numpy()
    fit = sp.bayes_regress(
        "y ~ x",
        df,
        model="t",
        dof=4,
        coef_prior={"x": "cauchy(0, 0.5)"},
        constraints="x > 0.2",
        **KS,
    )
    assert fit.draws["x"].min() > 0.2
    mass = stats.cauchy.sf(0.2, 0, 0.5)

    def lp(u):
        s = np.exp(0.5 * u[:, [2]])
        e = (y - u[:, :2] @ X.T) / s
        val = (stats.t.logpdf(e, 4) - np.log(s)).sum(1) + b10(u[:, 0])
        val += stats.cauchy.logpdf(u[:, 1], 0, 0.5) - np.log(mass)
        val += ig(s[:, 0] ** 2) + u[:, 2]
        return np.where(u[:, 1] > 0.2, val, -np.inf)

    check(fit, lp, log_columns(2))


@pytest.mark.parametrize(
    "model, link",
    [
        ("normal", "exp"),
        ("normal", "square"),
        ("t", "exp"),
        pytest.param("skewnormal", "exp", marks=pytest.mark.slow),
    ],
)
def test_weights_and_variance_function(line, model, link):
    df, X = line
    y, z, w = (df[c].to_numpy() for c in ("h", "z", "w"))
    fit = sp.bayes_regress(
        "h ~ x",
        df,
        model=model,
        weights="w",
        variance="z",
        variance_link=link,
        variance_prior="normal(0, sd=1)",
        **dict(KS, draws=10000),
    )
    s = 3 if model == "skewnormal" else 2
    assert fit.draws.columns[s + 1] == "lnsigma2:z" or link == "square"

    def lp(u):
        g = np.outer(u[:, s + 1], z)
        ls = 0.5 * u[:, [s]] - 0.5 * np.log(w)
        ls = ls + (0.5 * g if link == "exp" else np.log(np.abs(1 + g)))
        e = y - u[:, :2] @ X.T
        val = b10(u[:, :2]).sum(1) + ig(np.exp(u[:, s])) + u[:, s]
        val += N.logpdf(u[:, s + 1])
        if model == "normal":
            return val + N.logpdf(e, 0, np.exp(ls)).sum(1)
        if model == "t":
            return val + (stats.t.logpdf(e / np.exp(ls), 5) - ls).sum(1)
        # e = delta |u| + sd v
        de, sd = u[:, [2]], np.exp(ls)
        total = np.sqrt(sd**2 + de**2)
        val += b10(u[:, 2])
        return val + stats.skewnorm.logpdf(e, de / sd, 0, total).sum(1)

    if model != "skewnormal":
        check(fit, lp, log_columns(s), sd_tol=0.06)
        return

    # delta and sigma2 trade off: compare the log of delta^2 + sigma2 and the
    # inverse hyperbolic tangent of delta over its root
    def to_u(d):
        d = np.array(d)
        t = d[:, 2] ** 2 + d[:, 3]
        d[:, 2], d[:, 3] = np.arctanh(d[:, 2] / np.sqrt(t)), np.log(t)
        return d

    def density(u):
        k, t = np.tanh(u[:, 2]), np.exp(u[:, 3])
        v = np.array(u)
        v[:, 2], v[:, 3] = np.sqrt(t) * k, np.log(t * (1 - k**2))
        # lp has the density of log sigma2; d(delta, sigma2) = t^1.5 (1 - k^2)
        return lp(v) - v[:, 3] + 1.5 * u[:, 3] + np.log1p(-(k**2))

    check(fit, density, to_u, sd_tol=0.08, least=1000)


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(8)
    n = 45
    x, e = rng.normal(size=n), np.zeros(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    df = pd.DataFrame({"x": x, "y": 1 + 0.5 * x + e, "tt": np.arange(n)})
    X = np.column_stack([np.ones(n), x])
    # the rows come in random order: time= must sort them
    return df.sample(frac=1, random_state=1), df["y"].to_numpy(), X


def test_ar1_errors_conditional_likelihood(series):
    df, y, X = series
    fit = sp.bayes_regress(
        "y ~ x",
        df,
        ar=1,
        time="tt",
        ar_start="conditional",
        arma_prior="normal(0, var=0.09)",
        **KS,
    )
    mass = N.cdf(1 / 0.3) - N.cdf(-1 / 0.3)

    def lp(u):
        e, p = y - u[:, :2] @ X.T, u[:, [3]]
        s = np.exp(0.5 * u[:, [2]])
        val = N.logpdf(e[:, 1:] - p * e[:, :-1], 0, s).sum(1)
        val += b10(u[:, :2]).sum(1) + ig(s[:, 0] ** 2) + u[:, 2]
        val += N.logpdf(p[:, 0], 0, 0.3) - np.log(mass)
        return np.where(np.abs(p[:, 0]) < 1, val, -np.inf)

    check(fit, lp, log_columns(2))
    # Savage-Dickey at 0.4: with the autocorrelation known the model is an
    # ordinary regression in quasi-differences, whose marginal likelihood is
    # available from another sampler
    c = 0.4
    quasi = pd.DataFrame(X[1:] - c * X[:-1], columns=["one", "x"])
    quasi["y"] = y[1:] - c * y[:-1]
    null = sp.bayes_regress("y ~ one + x - 1", quasi, **KS)
    want = null.log_marginal_likelihood() - fit.log_marginal_likelihood("bridge")
    got = sp.savage_dickey(fit, "ar1", c)["log_bf01"]
    assert got == pytest.approx(want, abs=0.1)


@pytest.mark.slow  # 10-20 s: two exact likelihoods by importance sampling
@pytest.mark.parametrize("kind", ["ar", "ma"])
def test_exact_likelihood_of_autocorrelated_errors(series, kind):
    df, y, X = series
    n = len(y)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    fit = sp.bayes_regress("y ~ x", df, time="tt", **{kind: 1}, **KS)

    def lp(u):
        out = np.full(len(u), -np.inf)
        base = b10(u[:, :2]).sum(1) + ig(np.exp(u[:, 2])) + u[:, 2] - np.log(2.0)
        e = y - u[:, :2] @ X.T
        for i in np.flatnonzero(np.abs(u[:, 3]) < 1):
            c = u[i, 3]
            if kind == "ar":
                R = c**lag / (1 - c * c)
            else:
                R = np.where(lag == 0, 1 + c * c, np.where(lag == 1, c, 0.0))
            low = linalg.cholesky(R, lower=True, check_finite=False)
            v = linalg.solve_triangular(low, e[i], lower=True, check_finite=False)
            out[i] = (
                -0.5 * (v @ v) * np.exp(-u[i, 2])
                - np.log(np.diag(low)).sum()
                - 0.5 * n * (u[i, 2] + np.log(2 * np.pi))
            )
        return out + base

    check(fit, lp, log_columns(2), n=12_000)


@pytest.fixture(scope="module")
def limited():
    rng = np.random.default_rng(12)
    n = 80
    x = rng.normal(size=n)
    y = 0.3 + 0.4 * x + rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": y, "b": (y > 0) * 1.0, "c": np.maximum(y, 0)})
    df["k"] = rng.poisson(np.exp(0.2 + 0.3 * x))
    return df, np.column_stack([np.ones(n), x])


@pytest.mark.parametrize(
    "model", ["probit", "logit", "tobit", "quantile", "poisson", "negbin"]
)
def test_laplace_prior_with_sign_constraint(limited, model):
    df, X = limited
    q = 2 * df["b"].to_numpy() - 1
    y, c, k = (df[v].to_numpy() for v in ("y", "c", "k"))
    lhs, kw, logs = {
        "probit": ("b", {}, ()),
        "logit": ("b", {}, ()),
        "tobit": ("c", {"lower": 0.0, "sigma2_prior": (4, 4)}, (2,)),
        "quantile": ("y", {"quantile": 0.3, "scale_prior": (4, 4)}, (2,)),
        "poisson": ("k", {}, ()),
        "negbin": ("k", {"size_prior": (2, 1)}, (2,)),
    }[model]
    fit = sp.bayes_regress(
        f"{lhs} ~ x",
        df,
        model=model,
        coef_prior={"x": "laplace(0, 0.3)"},
        constraints="x > 0",
        prior_var=10.0,
        **kw,
        **K,
    )

    def lp(u):
        m = u[:, :2] @ X.T
        # half of the Laplace prior is cut away
        val = b10(u[:, 0]) + stats.laplace.logpdf(u[:, 1], 0, 0.3) + np.log(2)
        if model == "probit":
            val += special.log_ndtr(q * m).sum(1)
        elif model == "logit":
            val -= np.logaddexp(0, -q * m).sum(1)
        elif model == "poisson":
            val += stats.poisson.logpmf(k, np.exp(m)).sum(1)
        elif model == "tobit":
            s = np.exp(0.5 * u[:, [2]])
            val += np.where(c > 0, N.logpdf(c, m, s), special.log_ndtr(-m / s)).sum(1)
            val += ig(s[:, 0] ** 2) + u[:, 2]
        elif model == "quantile":
            s = np.exp(u[:, [2]])
            e = (y - m) / s
            val += (np.log(0.21) - u[:, [2]] - e * (0.3 - (e < 0))).sum(1)
            val += ig(s[:, 0]) + u[:, 2]
        else:
            r, mu = np.exp(-u[:, [2]]), np.exp(m)
            val += stats.nbinom.logpmf(k, r, r / (r + mu)).sum(1)
            val += stats.gamma.logpdf(r[:, 0], 2) - u[:, 2]
        return np.where(u[:, 1] > 0, val, -np.inf)

    check(fit, lp, log_columns(*logs) if logs else None, sd_tol=0.06)


@pytest.fixture(scope="module")
def ordinal():
    rng = np.random.default_rng(11)
    n = 90
    x = rng.normal(size=n)
    yo = np.digitize(0.6 * x + rng.logistic(size=n), [-0.8, 0.4, 1.5])
    return pd.DataFrame({"x": x, "yo": yo})


@pytest.mark.parametrize("model", ["ologit", "oprobit"])
@pytest.mark.parametrize("kind", ["gaps", "cuts"])
def test_priors_on_the_cutpoints(ordinal, model, kind):
    x, yo = ordinal["x"].to_numpy(), ordinal["yo"].to_numpy()
    spec = (
        {"cut1": "normal(0, sd=1)", "gap": "gamma(5, scale=0.2)"}
        if kind == "gaps"
        else "normal(0, sd=2)"
    )
    fit = sp.bayes_regress("yo ~ x", ordinal, model=model, cut_prior=spec, **K)
    cdf = special.expit if model == "ologit" else special.ndtr

    def to_u(d):
        return np.column_stack([d[:, :2], np.log(np.diff(d[:, 1:4], axis=1))])

    def lp(u):
        c = np.column_stack([u[:, 1], np.exp(u[:, 2:4])]).cumsum(1)
        e = u[:, [0]] * x
        hi = np.where(yo == 3, 1.0, cdf(c[:, np.minimum(yo, 2)] - e))
        lo = np.where(yo == 0, 0.0, cdf(c[:, np.maximum(yo - 1, 0)] - e))
        val = np.log(np.maximum(hi - lo, 1e-300)).sum(1) + N.logpdf(u[:, 0], 0, 10)
        val += u[:, 2:4].sum(1)
        if kind == "gaps":
            val += N.logpdf(c[:, 0])
            return val + stats.gamma.logpdf(np.diff(c, axis=1), 5, scale=0.2).sum(1)
        # three iid normals in increasing order
        return val + N.logpdf(c, 0, 2).sum(1) + np.log(6.0)

    check(fit, lp, to_u, sd_tol=0.06)


def test_adjacent_category_logit(ordinal):
    x, yo = ordinal["x"].to_numpy(), ordinal["yo"].to_numpy()
    fit = sp.bayes_regress("yo ~ x", ordinal, model="acat", **K)

    def probs(u):
        s = np.arange(4)
        cum = np.column_stack([np.zeros(len(u)), np.cumsum(u[:, 1:4], 1)])
        return u[:, [0]][:, :, None] * x[None, :, None] * s - cum[:, None, :]

    def lp(u):
        g = probs(u)
        own = g[:, np.arange(len(x)), yo]
        return (own - special.logsumexp(g, axis=2)).sum(1) + N.logpdf(u, 0, 10).sum(1)

    check(fit, lp, sd_tol=0.06, n=20_000)
    got = fit.predict(what="probabilities").to_numpy()
    want = special.softmax(probs(fit.draws.to_numpy()[::10]), axis=2).mean(0)
    np.testing.assert_allclose(got, want, atol=0.01)


def test_multinomial_logit_order_constraint(ordinal):
    df = ordinal.assign(yo=np.minimum(ordinal["yo"], 2))
    x, yo = df["x"].to_numpy(), df["yo"].to_numpy()
    fit = sp.bayes_regress(
        "yo ~ x",
        df,
        model="mlogit",
        coef_prior={"1:x": "laplace(0, 0.5)"},
        constraints="2:x > 1:x",
        **K,
    )

    def raw(u):
        g = np.stack(
            [np.zeros((len(u), len(x)))]
            + [u[:, [2 * j]] + u[:, [2 * j + 1]] * x for j in range(2)],
            axis=2,
        )
        val = (g[:, np.arange(len(x)), yo] - special.logsumexp(g, axis=2)).sum(1)
        val += N.logpdf(u[:, [0, 2, 3]], 0, 10).sum(1)
        val += stats.laplace.logpdf(u[:, 1], 0, 0.5) + np.log(2)
        return np.where(u[:, 3] > u[:, 1], val, -np.inf)

    check(fit, raw, sd_tol=0.06, n=20_000)


@pytest.mark.parametrize("model", ["t", "tobit"])
def test_chib_reduced_run_agrees_with_bridge_sampling(limited, model):
    df, _ = limited
    kw = dict(dof=4) if model == "t" else dict(lower=0.0)
    lhs = "y" if model == "t" else "c"
    fit = sp.bayes_regress(f"{lhs} ~ x", df, model=model, **kw, **KS)
    a = fit.marginal_likelihood_details("chib")
    b = fit.marginal_likelihood_details("bridge")
    c = fit.marginal_likelihood_details("chib-jeliazkov")
    for other in (b, c):
        gap = a["log_marginal_likelihood"] - other["log_marginal_likelihood"]
        assert abs(gap) < 5 * np.hypot(a["mcse"], other["mcse"]) + 0.005


@pytest.mark.parametrize(
    "model, lhs", [("logit", "b"), ("probit", "b"), ("poisson", "k")]
)
def test_variational_bayes_for_index_models(limited, model, lhs):
    df, _ = limited
    vb = sp.bayes_regress(f"{lhs} ~ x", df, model=model, inference="vb", seed=1)
    mc = sp.bayes_regress(f"{lhs} ~ x", df, model=model, **K)
    z = (vb.params - mc.params) / mc.std_errors
    # a normal approximation to a nearly normal posterior
    assert np.abs(z).max() < 0.06
    assert np.abs(vb.std_errors / mc.std_errors - 1).max() < 0.05
    lml = mc.marginal_likelihood_details("bridge")
    gap = lml["log_marginal_likelihood"] - vb.model_info["elbo"]
    # the bound lies below the marginal likelihood, and close to it
    assert -5 * lml["mcse"] < gap < 0.03


def test_subsampling_reproduces_the_full_data_posterior():
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    p = special.expit(-0.5 + 0.5 * df["a"] - 0.3 * df["b"])
    df["y"] = (rng.uniform(size=n) < p) * 1.0
    kw = dict(model="logit", draws=4000, burnin=500)
    full = sp.bayes_regress("y ~ a + b", df, seed=1, **kw)
    sub = sp.bayes_regress("y ~ a + b", df, seed=2, inference="subsample", **kw)
    assert sub.model_info["subsample"] < n / 10
    assert sub.model_info["loglik_variance"] < 0.01
    se = np.hypot(full.table["mcse"], sub.table["mcse"])
    assert (np.abs(sub.params - full.params) / se).max() < 4.0
    assert np.abs(sub.std_errors / full.std_errors - 1).max() < 0.1
