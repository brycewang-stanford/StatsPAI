"""Cox regression, ordered treatment, point-mass selection and nonlinear
regression, against posteriors computed without a sampler: enumeration of the
models, a grid, or importance sampling from a density written out here.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp

sys.path.insert(0, str(Path(__file__).parent))
from _bayes_exact import check  # noqa: E402

N = stats.norm


def against(fit, names, mean, sd, sd_tol=0.05):
    t = fit.table.loc[names]
    z = (t["mean"].to_numpy() - mean) / t["mcse"].to_numpy()
    assert np.abs(z).max() < 4.0, z.round(2)
    ratio = t["sd"].to_numpy() / sd
    assert np.abs(ratio - 1.0).max() < sd_tol, ratio.round(3)


# --------------------------------------------------------------------------
# point-mass prior: all 2^5 models
# --------------------------------------------------------------------------


@pytest.mark.parametrize("g, inclusion", [(None, 0.3), (10.0, 0.5)])
def test_point_mass_selection_enumerated(g, inclusion):
    """``beta | z ~ N(0, g sigma2 (X'X)^-1)``, ``p(sigma2) ~ 1/sigma2``: each
    model has a closed form."""
    rng = np.random.default_rng(1)
    n, p = 40, 5
    X = rng.normal(size=(n, p))
    X[:, 1] = 0.95 * X[:, 0] + 0.3 * X[:, 1]
    y = 1 + 0.6 * X[:, 0] + 0.3 * X[:, 2] + rng.normal(size=n)
    names = list("abcde")
    df = pd.DataFrame(X, columns=names).assign(y=y)
    fit = sp.bayes_shrink(
        "y ~ a+b+c+d+e",
        df,
        prior="pointmass",
        g_prior=g,
        sigma2_prior=(0, 0),
        inclusion=inclusion,
        draws=8000,
        burnin=300,
        seed=2,
    )
    c = float(n if g is None else g)
    Xc, yc = X - X.mean(0), y - y.mean()
    logw, inc, first, second = [], [], [], []
    for pick in itertools.product([0, 1], repeat=p):
        on = np.flatnonzero(pick)
        k = on.size
        m, v, rss = np.zeros(p), np.zeros(p), yc @ yc
        if k:
            G = Xc[:, on].T @ Xc[:, on]
            b = np.linalg.solve(G, Xc[:, on].T @ yc)
            rss -= c / (1 + c) * b @ G @ b
            m[on] = c / (1 + c) * b
            v[on] = rss / (n - 3) * c / (1 + c) * np.diag(np.linalg.inv(G))
        logw.append(
            k * np.log(inclusion)
            + (p - k) * np.log1p(-inclusion)
            - 0.5 * k * np.log1p(c)
            - 0.5 * (n - 1) * np.log(rss)
        )
        inc.append(pick)
        first.append(np.r_[m, rss / (n - 3)])
        second.append(v + m**2)
    w = np.exp(np.array(logw) - special.logsumexp(logw))
    mean = w @ np.array(first)
    sd = np.sqrt(w @ np.array(second) - mean[:p] ** 2)
    t = fit.table
    z = (t.loc[names + ["sigma2"], "mean"] - mean) / t.loc[names + ["sigma2"], "mcse"]
    assert z.abs().max() < 4.0
    assert np.abs(t.loc[names, "sd"] / sd - 1).max() < 0.05
    pip = w @ np.array(inc)
    # Rao-Blackwellised inclusion probabilities and exact zeros
    assert np.abs(t.loc[names, "pip"] - pip).max() < 0.015
    zero = (fit.draws[names] == 0).mean().to_numpy()
    assert np.abs(1 - zero - pip).max() < 0.03


# --------------------------------------------------------------------------
# Cox regression on a grid
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def durations():
    rng = np.random.default_rng(2)
    n = 60
    d = pd.DataFrame({"x": rng.normal(size=n), "z": 1.0 * rng.binomial(1, 0.5, n)})
    t = np.ceil(8 * rng.exponential(np.exp(-0.7 * d.x + 0.3 * d.z))) / 4
    d["t"] = np.minimum(t, np.ceil(4 * rng.uniform(0.25, 6.25, n)) / 4)
    d["e"] = (t <= d["t"]).astype(int)
    d["s"] = rng.integers(0, 2, n)
    d["b"] = d["t"] * rng.uniform(0, 0.5, n) * rng.binomial(1, 0.5, n)
    return d


def partial(d, beta, ties, strata=None, entry=None):
    """Log partial likelihood, one event time at a time."""
    eta = d[["x", "z"]].to_numpy() @ beta
    t, e = d["t"].to_numpy(), d["e"].to_numpy() == 1
    b = np.zeros(len(d)) if entry is None else d[entry].to_numpy()
    s = np.zeros(len(d)) if strata is None else d[strata].to_numpy()
    out = 0.0
    for level in np.unique(s):
        for at in np.unique(t[e & (s == level)]):
            risk = (s == level) & (t >= at) & (b < at)
            dead = risk & e & (t == at)
            m = dead.sum()
            R, D = np.exp(eta[risk]).sum(), np.exp(eta[dead]).sum()
            share = np.arange(m) / m if ties == "efron" else np.zeros(m)
            out += eta[dead].sum() - np.log(R - share * D).sum()
    return out


def piecewise(d, beta, edges, shape, rate):
    """Piecewise exponential likelihood with gamma levels integrated out."""
    eta = d[["x", "z"]].to_numpy() @ beta
    t, e = d["t"].to_numpy(), d["e"].to_numpy() == 1
    out = eta[e].sum()
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (e & (t > lo) & (t <= hi)).sum()
        risk = (np.exp(eta) * np.clip(np.minimum(t, hi) - lo, 0, None)).sum()
        out += special.gammaln(shape + m) - special.gammaln(shape)
        out += shape * np.log(rate) - (shape + m) * np.log(rate + risk)
    return out


CASES = {
    "efron": ({}, lambda d, b: partial(d, b, "efron")),
    "breslow": ({"ties": "breslow"}, lambda d, b: partial(d, b, "breslow")),
    "strata and entry": (
        {"strata": "s", "entry": "b"},
        lambda d, b: partial(d, b, "efron", "s", "b"),
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_cox_partial_likelihood_on_a_grid(durations, case):
    kw, like = CASES[case]
    fit = sp.bayes_cox(
        "Surv(t, e) ~ x + z",
        durations,
        prior_var=4.0,
        draws=8000,
        burnin=500,
        seed=3,
        **kw,
    )
    grid_check(fit, lambda b: like(durations, b) + N.logpdf(b, 0, 2).sum())


def test_piecewise_exponential_on_a_grid(durations):
    """The default centres the regressors, so the gamma prior is stated for
    the hazard at their means."""
    d = durations
    fit = sp.bayes_cox(
        "Surv(t, e) ~ x + z",
        d,
        prior_var=4.0,
        baseline="piecewise",
        cuts=[1.0, 2.0],
        baseline_prior=(1.0, 2.0),
        draws=8000,
        burnin=500,
        seed=3,
    )
    c = d.assign(x=d.x - d.x.mean(), z=d.z - d.z.mean())
    edges = [0.0, 1.0, 2.0, np.inf]
    grid_check(
        fit, lambda b: piecewise(c, b, edges, 1.0, 2.0) + N.logpdf(b, 0, 2).sum()
    )


def grid_check(fit, log_density):
    m, s = fit.table["mean"].to_numpy(), fit.table["sd"].to_numpy()
    g = [np.linspace(m[j] - 5.5 * s[j], m[j] + 5.5 * s[j], 29) for j in range(2)]
    G = np.array(list(itertools.product(*g)))
    lp = np.array([log_density(b) for b in G])
    w = np.exp(lp - lp.max())
    cell = np.prod([v[1] - v[0] for v in g])
    lml = lp.max() + np.log(w.sum() * cell)
    w /= w.sum()
    mean = w @ G
    against(fit, ["x", "z"], mean, np.sqrt(w @ (G - mean) ** 2))
    assert abs(fit.log_marginal_likelihood(method="bridge") - lml) < 0.03


# --------------------------------------------------------------------------
# ordered treatment
# --------------------------------------------------------------------------

GL = np.polynomial.legendre.leggauss(30)


def rectangle(a, b, c, d, rho):
    """P(a < v < b, c < e < d) for a standard bivariate normal, integrated
    over v after the change of variable to its distribution function."""
    lo, hi = N.cdf(a), N.cdf(b)
    s = np.sqrt(1 - rho**2)
    out = 0.0
    for node, weight in zip(*GL):
        v = N.ppf(lo + (hi - lo) * (node + 1) / 2)
        out = out + weight / 2 * (N.cdf((d - rho * v) / s) - N.cdf((c - rho * v) / s))
    return (hi - lo) * out


@pytest.mark.parametrize("kind", ["ordered", "normal"])
def test_ordered_treatment_posterior(kind):
    rng = np.random.default_rng(8)
    n = 60
    z, u = rng.normal(size=n), rng.normal(size=n)
    d = np.digitize(z + u, [-0.5, 0.7])
    ys = 0.5 * (d == 1) + 1.0 * (d == 2) + 0.5 * u + rng.normal(size=n)
    df = pd.DataFrame({"z": z, "d": d, "ys": ys, "y": np.digitize(ys, [0.5])})
    left = "y" if kind == "ordered" else "ys"
    # an ordered outcome has no error variance
    scale = {} if kind == "ordered" else {"sigma2_prior": (4, 4)}
    fit = sp.bayes_ordered_treatment(
        f"{left} ~ 1",
        "d ~ z",
        df,
        outcome_model=kind,
        prior_var=4.0,
        cut_prior_var=9.0,
        draws=4000,
        burnin=500,
        seed=1,
        **scale,
    )
    names = list(fit.draws.columns)
    col = {v: j for j, v in enumerate(names)}
    dc = [v for v in names if v.startswith("d:cut")]
    assert len(dc) == 2

    def to_u(a):
        a = np.array(a, dtype=float)
        a[:, col[dc[1]]] = np.log(a[:, col[dc[1]]] - a[:, col[dc[0]]])
        a[:, col["rho"]] = np.arctanh(a[:, col["rho"]])
        if kind == "normal":
            a[:, col["sigma2"]] = np.log(a[:, col["sigma2"]])
        return a

    effects = [f"{left}:d[1]", f"{left}:d[2]"]
    slope = ["d:z"]
    other = f"{left}:cut1" if kind == "ordered" else f"{left}:Intercept"

    def lp(a):
        c1 = a[:, col[dc[0]]]
        c2 = c1 + np.exp(a[:, col[dc[1]]])
        rho = np.tanh(a[:, col["rho"]])[:, None]
        cuts = np.column_stack([np.full(len(a), -40.0), c1, c2, np.full(len(a), 40.0)])
        ed = np.outer(a[:, col[slope[0]]], z)
        lo, hi = cuts[:, d] - ed, cuts[:, d + 1] - ed
        ey = a[:, [col[v] for v in effects]] @ np.array([d == 1, d == 2], dtype=float)
        val = N.logpdf(a[:, [col[v] for v in effects + slope]], 0, 2).sum(1)
        val += N.logpdf(c1, 0, 3) + N.logpdf(c2, 0, 3) + np.log(2)
        val += a[:, col[dc[1]]] + np.log1p(-(rho[:, 0] ** 2)) - np.log(2)
        cut = a[:, [col[other]]]
        val += N.logpdf(cut[:, 0], 0, 3)
        if kind == "ordered":
            one = df["y"].to_numpy() == 1
            c = np.where(one, cut, -40.0) - ey
            e = np.where(one, 40.0, cut) - ey
            return val + np.log(np.maximum(rectangle(lo, hi, c, e, rho), 1e-300)).sum(1)
        s2 = np.exp(a[:, [col["sigma2"]]])
        e = (df["ys"].to_numpy() - cut - ey) / np.sqrt(s2)
        s = np.sqrt(1 - rho**2)
        like = N.logpdf(e) - 0.5 * np.log(s2)
        p = N.cdf((hi - rho * e) / s) - N.cdf((lo - rho * e) / s)
        like += np.log(np.maximum(p, 1e-300))
        val += stats.invgamma.logpdf(s2[:, 0], 2, scale=2) + np.log(s2[:, 0])
        return val + like.sum(1)

    check(fit, lp, to_u, sd_tol=0.08, n=12_000, least=800)


# --------------------------------------------------------------------------
# nonlinear regression: two parameters by algebra, two on a grid
# --------------------------------------------------------------------------


@pytest.mark.slow  # about 20 s: 40,000 draws and a 150 x 81 grid
def test_growth_curve_posterior():
    """``y = a - b g^x``: given (g, tau) the pair (a, b) is normal."""
    rng = np.random.default_rng(4)
    x = np.array([1, 1.5, 2.5, 4, 5, 7, 8, 9, 10, 12, 13, 15, 17, 22, 29.0, 35])
    y = 2.6 - 0.95 * 0.8**x + 0.05 * rng.normal(size=x.size)
    fit = sp.bayes_nl(
        "y ~ {a} - {b} * {g}^x",
        pd.DataFrame({"x": x, "y": y}),
        {
            "a": "normal(0, sd=10)",
            "b": "normal(0, sd=10)",
            "g": "uniform(0.5, 0.95)",
            "tau": "gamma(1, rate=0.002)",
        },
        draws=40_000,
        burnin=1000,
        seed=1,
    )
    gs = 0.5 + 0.45 * (np.arange(150) + 0.5) / 150
    taus = np.exp(np.linspace(np.log(40), np.log(3000), 81))
    n, logw, first, second = x.size, [], [], []
    for g in gs:
        X = np.column_stack([np.ones(n), -(g**x)])
        for tau in taus:
            prec = tau * X.T @ X + np.eye(2) / 100
            V = np.linalg.inv(prec)
            m = V @ X.T @ y * tau
            lw = 0.5 * n * np.log(tau) - 0.5 * np.log(np.linalg.det(prec))
            lw += -0.5 * (tau * y @ y - m @ prec @ m) - 0.002 * tau + np.log(tau)
            logw.append(lw)
            mean = np.r_[m, g, tau]
            first.append(mean)
            second.append(mean**2 + np.r_[np.diag(V), 0, 0])
    w = np.exp(np.array(logw) - max(logw))
    w /= w.sum()
    mean = w @ np.array(first)
    sd = np.sqrt(w @ np.array(second) - mean**2)
    against(fit, ["a", "b", "g", "tau"], mean, sd, sd_tol=0.08)
