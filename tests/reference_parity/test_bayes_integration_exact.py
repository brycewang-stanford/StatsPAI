"""Integration without a Markov chain, the particle filter, the closed forms
and the samplers of ``sp.bayes_custom``, against known posteriors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

import statspai as sp

# --------------------------------------------------------------------------
# closed forms
# --------------------------------------------------------------------------

CLOSED = {
    "binomial": ((2.0, 3.0), [1, 0, 1, 1, 0, 1], {}),
    "poisson": ((2.0, 1.5), [3, 0, 2, 4], {"exposure": [1.0, 0.5, 2.0, 1.2]}),
    "exponential": ((2.0, 1.5), [0.3, 1.2, 0.8], {}),
}


@pytest.mark.parametrize("model", CLOSED)
def test_conjugate_models_by_numerical_integration(model):
    prior, y, kw = CLOSED[model]
    yy = np.asarray(y, dtype=float)
    fit = sp.bayes_conjugate(y, model=model, prior=prior, **kw)
    w = np.asarray(kw.get("exposure", 1.0), dtype=float)
    if model == "binomial":
        hi, base = 1.0, stats.beta(*prior)

        def like(p):
            return p ** yy.sum() * (1 - p) ** (yy.size - yy.sum())

    else:
        hi, base = 60.0, stats.gamma(prior[0], scale=1 / prior[1])

        def like(r):
            if model == "poisson":
                return stats.poisson.pmf(yy, r * w).prod()
            return r**yy.size * np.exp(-r * yy.sum())

    def moment(k):
        return integrate.quad(
            lambda r: r**k * like(r) * base.pdf(r), 0, hi, epsabs=0, limit=200
        )[0]

    z, m, v = moment(0), moment(1), moment(2)
    assert fit.log_marginal_likelihood == pytest.approx(np.log(z), abs=1e-7)
    assert fit.params.iloc[0] == pytest.approx(m / z, rel=1e-7)
    assert fit.std_errors.iloc[0] == pytest.approx(
        np.sqrt(v / z - (m / z) ** 2), rel=1e-6
    )


def test_conjugate_normal_agrees_with_conjugate_regression():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"y": rng.normal(2, 1.5, 12)})
    # mean | s2 ~ N(1, s2 / .5), s2 ~ InvGamma(2, 3)
    a = sp.bayes_conjugate("y", df, model="normal", prior=(1.0, 0.5, 2.0, 3.0))
    b = sp.bayes_regress(
        "y ~ 1",
        df,
        model="conjugate",
        prior_mean=1.0,
        prior_var=2.0,
        sigma2_prior=(4, 6),
        draws=10,
        seed=1,
    )
    assert a.log_marginal_likelihood == pytest.approx(b.log_marginal_likelihood())
    assert np.allclose(a.table["mean"], b.table["mean"], atol=1e-10)
    assert np.allclose(a.table["sd"], b.table["sd"], atol=1e-10)
    assert np.allclose(a.table["lower"], b.table["lower"], atol=1e-8)


def test_conjugate_by_group_equals_separate_fits():
    df = pd.DataFrame({"y": [1, 4, 2, 0, 1, 1], "g": list("aaabbb")})
    both = sp.bayes_conjugate("y", df, model="poisson", prior=(1, 1), by="g")
    one = sp.bayes_conjugate(
        df.loc[df.g == "b", "y"].to_numpy(), model="poisson", prior=(1, 1)
    )
    assert np.allclose(both.params.to_numpy()[1], one.params.to_numpy()[0])


# --------------------------------------------------------------------------
# quadrature and importance sampling on the conjugate regression
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=30)})
    df["y"] = 1 + 0.5 * df["x"] + rng.normal(size=30)
    exact = sp.bayes_regress(
        "y ~ x",
        df,
        model="conjugate",
        prior_var=4.0,
        sigma2_prior=(3, 2),
        draws=10,
        seed=1,
    )
    return df, exact


def loglik(p, d):
    """Likelihood and the N(0, 4 s2) priors of the conjugate model."""
    e = d["y"].to_numpy() - p["a"] - p["b"] * d["x"].to_numpy()
    s = p["s2"]
    val = -0.5 * e.size * np.log(2 * np.pi * s) - 0.5 * e @ e / s
    return val - 0.5 * (p["a"] ** 2 + p["b"] ** 2) / (4 * s) - np.log(8 * np.pi * s)


PRIORS = {"a": "flat", "b": "flat", "s2": "invgamma(1.5, 1)"}
START = {"a": 0.0, "b": 0.0, "s2": 1.0}
SHOW = ["mean", "sd", "lower", "median", "upper"]


@pytest.mark.slow  # about 20 s: a three-dimensional lattice
def test_quadrature_reproduces_the_conjugate_posterior(regression):
    df, exact = regression
    fit = sp.bayes_quadrature(loglik, START, df, priors=PRIORS, tol=1e-3)
    gap = fit.table[SHOW].to_numpy() - exact.table[SHOW].to_numpy()
    # tol= bounds the change of the last halving, in standard deviations
    assert np.abs(gap).max() < 1e-3
    assert abs(fit.log_integral - exact.log_marginal_likelihood()) < 1e-3
    second = fit.expect(lambda p: p["s2"] ** 2)
    want = exact.std_errors["sigma2"] ** 2 + exact.params["sigma2"] ** 2
    assert second == pytest.approx(want, rel=1e-3)


def test_importance_sampling_within_its_own_standard_error(regression):
    df, exact = regression
    fit = sp.importance_sampling(loglik, START, df, priors=PRIORS, draws=4000, seed=1)
    z = (fit.params - exact.params.to_numpy()) / fit.table["mcse"]
    assert z.abs().max() < 4.0
    gap = fit.log_integral - exact.log_marginal_likelihood()
    assert abs(gap) < 4 * fit.log_integral_mcse
    assert fit.pareto_k < 0.5 and fit.ess > 1500
    again = sp.importance_sampling(loglik, START, df, priors=PRIORS, draws=4000, seed=1)
    assert again.params.equals(fit.params)


def test_importance_sampling_warns_when_the_weights_are_too_heavy():
    """A normal proposal under a Student-t target with three degrees."""
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="Pareto"):
        fit = sp.importance_sampling(
            lambda t: float(stats.t.logpdf(t, 3).sum()),
            [0.0, 0.0],
            dof=np.inf,
            adapt=0,
            inflate=0.6,
            seed=1,
        )
    assert fit.pareto_k > 0.7


# --------------------------------------------------------------------------
# bayes_custom: every sampler on a normal regression
# --------------------------------------------------------------------------


def custom_problem():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 2))
    y = X @ [1.0, -0.5] + 1.2 * rng.normal(size=50)

    def ll(p):
        e = y - X @ p["b"]
        return float(-50 * np.log(p["sigma"]) - 0.5 * e @ e / p["sigma"] ** 2)

    def grad(p):
        e = y - X @ p["b"]
        return {
            "b": X.T @ e / p["sigma"] ** 2,
            "sigma": -50 / p["sigma"] + e @ e / p["sigma"] ** 3,
        }

    # given sigma the coefficients are normal: integrate sigma on a grid
    s = np.linspace(0.5, 3.0, 1501)
    G, h = X.T @ X, X.T @ y
    logw, first, second = [], [], []
    for v in s:
        P = G / v**2 + np.eye(2) / 4
        V = np.linalg.inv(P)
        m = V @ h / v**2
        lw = -50 * np.log(v) - 0.5 * (y @ y / v**2 - m @ P @ m)
        logw.append(
            lw - 0.5 * np.log(np.linalg.det(P)) + stats.halfcauchy.logpdf(v, 0, 2.5)
        )
        first.append(np.r_[m, v])
        second.append(np.r_[np.diag(V) + m**2, v**2])
    w = special.softmax(logw)
    mean = w @ np.array(first)
    return ll, grad, mean, np.sqrt(w @ np.array(second) - mean**2)


CUSTOM = {"b": np.zeros(2), "sigma": 1.0}
CUSTOM_PRIORS = {"b": "normal(0, sd=2)", "sigma": "half_cauchy(0, 2.5)"}


@pytest.mark.parametrize(
    "sampler, draws, use_grad",
    [
        ("rwm", 12_000, False),
        ("nuts", 1500, True),
        ("nuts", 600, False),
        ("hmc", 1500, True),
        pytest.param("griddy", 700, False, marks=pytest.mark.slow),
    ],
)
def test_custom_samplers_on_a_known_posterior(sampler, draws, use_grad):
    ll, grad, mean, sd = custom_problem()
    fit = sp.bayes_custom(
        ll,
        CUSTOM,
        priors=CUSTOM_PRIORS,
        sampler=sampler,
        grad=grad if use_grad else None,
        draws=draws,
        burnin=500,
        seed=4,
    )
    assert list(fit.draws.columns) == ["b[1]", "b[2]", "sigma"]
    t = fit.table
    z = (t["mean"].to_numpy() - mean) / t["mcse"].to_numpy()
    assert np.abs(z).max() < 4.0, z.round(2)
    # sampling error of a standard deviation, four times over
    tol = 4 / np.sqrt(2 * t["ess"].min())
    assert np.abs(t["sd"].to_numpy() / sd - 1).max() < tol


@pytest.mark.slow  # about 15 s: two lattices and a chain
def test_savage_dickey_on_a_user_written_model():
    """Against the ratio of marginal likelihoods by quadrature."""
    ll, _, _, _ = custom_problem()
    fit = sp.bayes_custom(
        ll, CUSTOM, priors=CUSTOM_PRIORS, draws=12_000, burnin=1000, seed=5
    )
    full = sp.bayes_quadrature(ll, CUSTOM, priors=CUSTOM_PRIORS, tol=1e-2)

    def cut(p):
        return ll({"b": np.array([p["b1"], 0.0]), "sigma": p["sigma"]})

    null = sp.bayes_quadrature(
        cut,
        {"b1": 0.0, "sigma": 1.0},
        priors={"b1": "normal(0, sd=2)", "sigma": "half_cauchy(0, 2.5)"},
    )
    got = sp.savage_dickey(fit, "b[2]")
    log_bf01 = float(np.log(got["bf01"])) if "bf01" in got else float(got["log_bf01"])
    assert abs(log_bf01 - (null.log_integral - full.log_integral)) < 0.15


# --------------------------------------------------------------------------
# particle filter against the Kalman filter
# --------------------------------------------------------------------------


def linear_gaussian():
    rng = np.random.default_rng(0)
    T, phi, q, r = 40, 0.9, 0.5, 0.4
    sd0 = q / np.sqrt(1 - phi**2)
    x = np.zeros(T)
    x[0] = sd0 * rng.normal()
    for t in range(1, T):
        x[t] = phi * x[t - 1] + q * rng.normal()
    y = x + r * rng.normal(size=T)
    y[10] = np.nan
    m, P, ll, M, V = 0.0, sd0**2, 0.0, [], []
    for t in range(T):
        if t:
            m, P = phi * m, phi**2 * P + q**2
        if np.isfinite(y[t]):
            S = P + r**2
            ll += stats.norm.logpdf(y[t], m, np.sqrt(S))
            m, P = m + P / S * (y[t] - m), P - P**2 / S
        M.append(m)
        V.append(np.sqrt(P))
    kw = dict(
        init=lambda g, n: g.normal(0, sd0, n),
        transition=lambda g, x, t: phi * x + q * g.normal(size=x.shape),
        log_obs=lambda yt, x, t: stats.norm.logpdf(yt, x[:, 0], r),
    )
    return y, kw, phi, ll, np.array(M), np.array(V)


@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
def test_particle_filter_tracks_the_kalman_filter(method):
    y, kw, phi, ll, M, V = linear_gaussian()
    if method == "auxiliary":
        kw["look_ahead"] = lambda x, t: phi * x
    fit = sp.smc_filter(y, **kw, method=method, n_particles=20_000, seed=1)
    assert np.abs(fit.filtered["mean"].to_numpy() - M).max() < 0.04
    assert np.abs(fit.filtered["sd"].to_numpy() - V).max() < 0.03
    assert abs(fit.log_likelihood - ll) < 0.25


@pytest.mark.parametrize(
    "method, resampling",
    [
        ("bootstrap", "systematic"),
        ("bootstrap", "stratified"),
        ("bootstrap", "residual"),
        ("bootstrap", "multinomial"),
        ("auxiliary", "systematic"),
    ],
)
def test_particle_likelihood_is_unbiased(method, resampling):
    """``E(L-hat) = L``: what particle marginal Metropolis-Hastings needs."""
    y, kw, phi, ll, _, _ = linear_gaussian()
    if method == "auxiliary":
        kw["look_ahead"] = lambda x, t: phi * x
    ratio = np.exp(
        [
            sp.smc_filter(
                y, **kw, method=method, resampling=resampling, n_particles=400, seed=s
            ).log_likelihood
            - ll
            for s in range(120)
        ]
    )
    assert abs(ratio.mean() - 1) < 4 * ratio.std(ddof=1) / np.sqrt(ratio.size)
    assert ratio.std() < 1.0
