"""Exact posteriors for six samplers that have no R or Stata counterpart
(parity round 2026-12-20, package bayes2): ``sp.bayes_measurement_error``,
``sp.bayes_method_comparison``, ``sp.bayes_ivqr``, ``sp.bayes_impute_po``,
``sp.bayes_sdid`` and ``sp.bayes_nhlogit``.

Each reference is written here from ``scipy.stats`` and shares no code with
the sampler: the latent values are integrated out analytically and the
remaining parameters by importance sampling, on a grid, or in closed form.
A sampler has Monte Carlo error, so the bound on a posterior mean is four
combined Monte Carlo standard errors (the sampler's ``mcse`` and that of
the reference) and the posterior standard deviations must agree within the
stated relative tolerance (their own Monte Carlo error at the chain lengths
used). Only the likelihood of the non-homothetic logit is deterministic; it
is compared with ``bayesm::llnhlogit`` (frozen in ``bayes_choice_R.json``)
at 1e-8.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


def _importance(log_post, start, m, seed, nu=8):
    """Weighted draws from a Student t at the posterior mode, moved to the
    mean and covariance of a first round of 1,000 draws."""
    opt = optimize.minimize(lambda t: -log_post(t), start, method="BFGS")
    k = len(start)
    rng = np.random.default_rng(seed)
    at, cov = opt.x, opt.hess_inv
    for size in (1000, m):
        L = np.linalg.cholesky(1.3 * cov)
        z = rng.standard_normal((size, k))
        z /= np.sqrt(rng.chisquare(nu, size) / nu)[:, None]
        th = at + z @ L.T
        lq = -0.5 * (nu + k) * np.log1p((z**2).sum(axis=1) / nu)
        lw = np.array([log_post(t) for t in th]) - lq
        w = np.exp(lw - lw.max())
        w /= w.sum()
        at = w @ th
        cov = (th - at).T @ ((th - at) * w[:, None])
    return th, w


def _check(fit, names, values, w, sd_rel=0.15):
    # an effective importance sample of 1,500 keeps the reference's own
    # error of a mean below 0.026 posterior sd
    assert 1 / (w @ w) > 1500
    for nm, v in zip(names, values):
        mean = w @ v
        sd = np.sqrt(w @ (v - mean) ** 2)
        row = fit.table.loc[nm]
        assert abs(row["mean"] - mean) < 4 * np.hypot(row["mcse"], sd * np.sqrt(w @ w))
        assert row["sd"] == pytest.approx(sd, rel=sd_rel)


def _log_ig(lv, a, b):
    """Inverse gamma(a, b) density of exp(lv), times the Jacobian."""
    return -a * lv - b * np.exp(-lv)


# --------------------------------------------------------------------- #
#  bayes_measurement_error: gaussian outcome, known error sd
# --------------------------------------------------------------------- #


def test_bayes_measurement_error_known_error_sd():
    rng = np.random.default_rng(41)
    n, su = 80, 0.5
    z = rng.normal(size=n)
    x = 0.3 + 0.5 * z + rng.normal(0, 0.8, n)
    d = pd.DataFrame({"z": z, "y": 0.5 + 1.1 * x - 0.4 * z + rng.normal(0, 0.6, n)})
    d["x"] = x + rng.normal(0, su, n)
    Y = d[["y", "x"]].to_numpy()

    def log_post(t):
        b0, bz, bx, a0, az, ls2, lsx = t
        s2, sx = np.exp([ls2, lsx])
        mx = a0 + az * z
        M = np.column_stack([b0 + bz * z + bx * mx, mx])
        load = np.array([bx, 1.0])
        # the true covariate integrated out of (outcome, measurement)
        V = sx * np.outer(load, load) + np.diag([s2, su**2])
        ll = stats.multivariate_normal([0, 0], V).logpdf(Y - M).sum()
        lp = -0.5 * (b0**2 + bz**2 + bx**2) / 9.0 - 0.5 * (a0**2 + az**2) / 4.0
        # InvWishart(3, 0.5) of a scalar is InvGamma(1.5, 0.25)
        return ll + lp + _log_ig(ls2, 2, 1) + _log_ig(lsx, 1.5, 0.25)

    th, w = _importance(log_post, np.array([0.5, 0, 1, 0, 0.5, -1, -0.5]), 5000, 1)
    fit = sp.bayes_measurement_error(
        "y ~ z + x",
        d,
        error={"x": su},
        prior_var=9.0,
        sigma_prior=(2, 1),
        exposure_prior_var=4.0,
        exposure_sigma_prior=(3, 0.5),
        draws=5000,
        burnin=400,
        seed=3,
    )
    vals = [*th[:, :3].T, np.exp(th[:, 5] / 2), np.exp(th[:, 6] / 2)]
    _check(fit, ["Intercept", "z", "x", "sigma", "sd_true:x"], vals, w)
    # The check has bite: the regression on the measurement is attenuated
    # by the reliability, far outside the posterior of the corrected slope.
    naive = np.polyfit(d["x"] - np.polyval(np.polyfit(z, d["x"], 1), z), d["y"], 1)[0]
    assert naive < fit.table.loc["x", "mean"] - 2 * fit.table.loc["x", "sd"]


# --------------------------------------------------------------------- #
#  bayes_method_comparison: no subject-by-method bias
# --------------------------------------------------------------------- #


def test_bayes_method_comparison_without_subject_bias():
    rng = np.random.default_rng(29)
    n, J = 28, 3
    v = rng.normal(6, 2, n)
    e = rng.multivariate_normal([0, 0], [[1.0, 0.3], [0.3, 0.7]], size=(n, J))
    d = pd.DataFrame({"id": np.repeat(np.arange(n), J)})
    d["m1"] = (v[:, None] + e[:, :, 0]).ravel()
    d["m2"] = (0.5 + 1.1 * v[:, None] + e[:, :, 1]).ravel()
    M = d[["m1", "m2"]].to_numpy().reshape(n, J, 2)
    bar = M.mean(axis=1)
    R = (M - bar[:, None]).reshape(-1, 2)
    A = R.T @ R
    S0, nu0 = np.array([[1.5, 0.2], [0.2, 1.5]]), 5.0

    def log_post(t):
        a, b, mu, ltv, l1, c, l2 = t
        L = np.array([[np.exp(l1), 0.0], [c, np.exp(l2)]])
        S = L @ L.T
        tv = np.exp(ltv)
        # subject means: the true value integrated out; within-subject
        # deviations carry the error covariance only
        V = tv * np.outer([1, b], [1, b]) + S / J
        ll = stats.multivariate_normal([mu, a + b * mu], V).logpdf(bar).sum()
        Si = np.linalg.inv(S)
        ld = 2 * (l1 + l2)
        ll += -0.5 * n * (J - 1) * ld - 0.5 * np.trace(Si @ A)
        # InvWishart(nu0, S0) of S, with the Jacobian of the Cholesky factor
        lp = -0.5 * (nu0 + 3) * ld - 0.5 * np.trace(Si @ S0) + 3 * l1 + 2 * l2
        lp += -0.5 * a * a / 25 - 0.5 * (b - 1) ** 2 - 0.5 * (mu - 5) ** 2 / 16
        return ll + lp + _log_ig(ltv, 2, 1)

    th, w = _importance(log_post, np.array([0, 1, 6, 1, 0, 0.3, 0]), 8000, 2)
    fit = sp.bayes_method_comparison(
        d,
        "m1",
        "m2",
        id="id",
        subject_bias=False,
        prior_mean=(0.0, 1.0),
        prior_var=(25.0, 1.0),
        true_prior=(5.0, 16.0),
        variance_prior=(2.0, 1.0),
        sigma_prior=(5, S0),
        draws=8000,
        burnin=500,
        seed=1,
    )
    s1 = np.exp(th[:, 4])
    s2 = np.hypot(th[:, 5], np.exp(th[:, 6]))
    vals = [*th[:, :3].T, np.exp(th[:, 3] / 2), s1, s2, th[:, 5] / s2]
    assert "sd_subject" not in fit.params.index
    assert len(fit.params) == len(vals)
    _check(fit, list(fit.params.index), vals, w)


# --------------------------------------------------------------------- #
#  bayes_ivqr: the quasi-posterior on a grid
# --------------------------------------------------------------------- #


def test_bayes_ivqr_quasi_posterior_on_a_grid():
    rng = np.random.default_rng(77)
    n, tau = 150, 0.75
    z1, z2, u, v = rng.normal(size=(4, n))
    dd = 0.8 * z1 + 0.5 * z2 + 0.5 * u + 0.7 * v
    y = 0.5 + 0.8 * dd + u * (1 + 0.3 * np.abs(z2))
    df = pd.DataFrame({"y": y, "d": dd, "z1": z1, "z2": z2})
    Z = np.column_stack([np.ones(n), z1, z2])
    # criterion: n g' W g / 2, g the sample IV quantile moment and W the
    # inverse of its variance tau (1 - tau) Z'Z / n
    W = np.linalg.inv(Z.T @ Z / n) / (tau * (1 - tau))
    c = 0.5 + np.quantile(y - 0.8 * dd - 0.5, tau)
    A, B = np.linspace(c - 2.0, c + 2.0, 321), np.linspace(-1.0, 2.6, 321)
    lp = np.empty((321, 321))
    for j, b in enumerate(B):
        below = (y - b * dd)[None, :] <= A[:, None]
        g = (tau - below) @ Z / n
        lp[:, j] = -0.5 * n * np.einsum("ij,jk,ik->i", g, W, g)
    lp -= 0.5 * (A[:, None] ** 2 + B**2) / 4.0
    wgt = np.exp(lp - lp.max())
    wgt /= wgt.sum()
    # the grid holds the posterior: no mass on its border
    edge = wgt[0].sum() + wgt[-1].sum() + wgt[:, 0].sum() + wgt[:, -1].sum()
    assert edge < 1e-6
    fit = sp.bayes_ivqr(
        "y ~ (d ~ z1 + z2)",
        df,
        tau=tau,
        prior_var=4.0,
        draws=12000,
        burnin=1500,
        seed=5,
    )
    for nm, p, g in (("Intercept", wgt.sum(axis=1), A), ("d", wgt.sum(axis=0), B)):
        row = fit.table.loc[nm]
        assert abs(row["mean"] - p @ g) < 4 * row["mcse"]
        sd = np.sqrt(p @ (g - p @ g) ** 2)
        # 12,000 draws of a random walk: effective sample about 1,000,
        # relative error of an sd about 1 / sqrt(2 ess) = 2.2 percent
        assert row["sd"] == pytest.approx(sd, rel=0.07)
    t = fit.params.to_numpy()
    g = ((tau - (y <= t[0] + t[1] * dd))[:, None] * Z).mean(axis=0)
    assert fit.objective(t) == pytest.approx(n * g @ W @ g, rel=1e-10)


# --------------------------------------------------------------------- #
#  bayes_impute_po: two independent normal samples, closed form
# --------------------------------------------------------------------- #


def test_bayes_impute_po_two_sample_closed_form():
    rng = np.random.default_rng(8)
    n1, n0 = 30, 50
    N = n1 + n0
    d = pd.DataFrame({"w": rng.permutation([1] * n1 + [0] * n0)})
    d["y"] = 1.0 + 0.8 * d["w"] + rng.normal(0, 1 + 0.5 * d["w"])
    fit = sp.bayes_impute_po(d, "y", "w", prior_var=1e8, draws=10000, burnin=50, seed=4)
    y, w = d["y"].to_numpy(), d["w"].to_numpy() == 1
    # sigma_a^2 | y ~ InvGamma(1 + (n_a - 1)/2, 0.01 + SS_a/2) under the
    # default InvGamma(1, 0.01) and a flat mean; its posterior mean:
    v1 = (0.01 + 0.5 * n1 * y[w].var()) / (n1 - 1) * 2
    v0 = (0.01 + 0.5 * n0 * y[~w].var()) / (n0 - 1) * 2
    diff = y[w].mean() - y[~w].mean()

    def near(name, sd):
        row = fit.table.loc[name]
        assert abs(row["mean"] - diff) < 4 * row["mcse"]
        # 10,000 nearly independent draws: an sd is known to about 1 percent
        assert row["sd"] == pytest.approx(sd, rel=0.05)

    # super-population effect: difference of the two means
    near("ate_super", np.sqrt(v1 / n1 + v0 / n0))
    # finite-sample effect (rho = 0): uncertainty about the two means
    # weighted by the share of outcomes each has to impute, plus the
    # noise of the imputed outcomes themselves
    var = (n1 / N) ** 2 * v0 / n0 + (n0 / N) ** 2 * v1 / n1
    var += (n1 * v0 + n0 * v1) / N**2
    near("ate", np.sqrt(var))
    # effect on the treated: only their control outcomes are imputed
    near("att", np.sqrt(v0 / n0 + v0 / n1))
    # observed outcomes are never imputed
    assert (fit.potential_outcomes["y1"][w] == y[w]).all()
    assert (fit.potential_outcomes["y0"][~w] == y[~w]).all()


# --------------------------------------------------------------------- #
#  bayes_sdid: both weight vectors on a triangle
# --------------------------------------------------------------------- #


def _simplex_posterior(y, X, ridge, nu, s0, grid):
    """Posterior weights of ``grid`` and the posterior mean of the residual
    variance at each point, the constant and the variance integrated out."""
    y, X = y - y.mean(), X - X.mean(axis=0)
    ss = nu * s0**2 + ((y - grid @ X.T) ** 2).sum(axis=1)
    ss += ridge * (grid**2).sum(axis=1)
    df = nu + len(y) - 1
    lp = -0.5 * df * np.log(ss)
    q = np.exp(lp - lp.max())
    return q / q.sum(), 0.5 * ss / (0.5 * df - 1)


def test_bayes_sdid_posterior_on_a_grid():
    N1, T0, T1, nu = 1, 3, 3, 5.0
    rng = np.random.default_rng(12)
    Ntot, T = N1 + 3, T0 + T1
    f = np.cumsum(rng.normal(0, 0.5, T))
    lam = rng.normal(1, 0.4, Ntot)
    i, t = (
        v.ravel() for v in np.meshgrid(np.arange(Ntot), np.arange(T), indexing="ij")
    )
    d = pd.DataFrame({"i": i, "t": t, "w": ((i < N1) & (t >= T0)).astype(int)})
    d["y"] = lam[i] * f[t] + 1.0 * d["w"] + rng.normal(0, 0.3, Ntot * T)
    fit = sp.bayes_sdid(
        d, "y", "i", "t", "w", noise_prior=nu, draws=12000, burnin=200, seed=2
    )
    Y = d.pivot(index="i", columns="t", values="y").to_numpy()
    co, tr = Y[N1:], Y[:N1].mean(axis=0)
    s0 = np.diff(co[:, :T0], axis=1).std(ddof=1)
    zeta2 = np.sqrt(N1 * T1) * s0**2
    m = 70  # midpoints of a triangular grid of the simplex
    a, b = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    a, b = (v[a + b < m] for v in (a, b))
    G = np.column_stack([a + 1 / 3, b + 1 / 3, m - a - b - 2 / 3]) / m
    qw, vw = _simplex_posterior(tr[:T0], co[:, :T0].T, zeta2 * T0, nu, s0, G)
    post = co[:, T0:].mean(axis=1)
    ridge = (1e-6 * s0) ** 2 * 3
    ql, vl = _simplex_posterior(post, co[:, :T0], ridge, nu, s0, G)
    # the effect is the double difference plus the treated cell's noise
    Dtr = tr[T0:].mean() - G @ tr[:T0]
    Dco = post[:, None] - co[:, :T0] @ G.T
    Amat = Dtr[None, :] - G @ Dco
    mean = qw @ Amat @ ql
    noise = (ql @ vl) * (1 / N1 + qw @ (G**2).sum(axis=1))
    sd = np.sqrt(qw @ (Amat - mean) ** 2 @ ql + noise)
    row = fit.table.loc["att"]
    assert abs(row["mean"] - mean) < 4 * row["mcse"]
    assert row["sd"] == pytest.approx(sd, rel=0.05)
    for tab, q in ((fit.unit_weights, qw), (fit.time_weights, ql)):
        sds = np.sqrt(q @ (G - q @ G) ** 2)
        # 0.05 sd: four Monte Carlo errors at an effective sample of 6,400
        assert tab["mean"].to_numpy() == pytest.approx(q @ G, abs=0.05 * sds.max())
        assert tab["sd"].to_numpy() == pytest.approx(sds, rel=0.06)


# --------------------------------------------------------------------- #
#  bayes_nhlogit: the likelihood is that of bayesm::llnhlogit
# --------------------------------------------------------------------- #


def test_bayes_nhlogit_likelihood_against_bayesm():
    ref = json.loads((FIX / "bayes_choice_R.json").read_text(encoding="utf-8"))[
        "nhlogit"
    ]
    lp = np.array(ref["lnprice"], dtype=float)
    E = np.array(ref["expend"], dtype=float)
    chosen = np.array(ref["choice"], dtype=int) - 1
    m, J = lp.shape
    long = pd.DataFrame(
        {
            "trip": np.repeat(np.arange(m), J),
            "brand": np.tile(np.arange(J), m),
            "price": np.exp(lp).ravel(),
            "e1": np.repeat(E[:, 0], J),
            "e2": np.repeat(E[:, 1], J),
        }
    )
    long["buy"] = (long["brand"].to_numpy() == np.repeat(chosen, J)).astype(int)
    # a few iterations: only the model the function builds from the data
    # frame is used, at parameter values fixed by the R script
    fit = sp.bayes_nhlogit(
        long,
        "buy",
        "price",
        ["e1", "e2"],
        chid="trip",
        alt="brand",
        draws=50,
        burnin=50,
        seed=1,
    )
    model = fit._nh["model"]
    for t, want in zip(np.array(ref["theta"], dtype=float), ref["loglik"]):
        # bayesm's order: alpha (all J), kappa (J), gamma, tau. A constant
        # moved from every alpha to every kappa changes nothing, which puts
        # the base brand's alpha at zero as in our parametrisation.
        u = np.r_[t[1:J] - t[0], t[J : 2 * J] + t[0], t[2 * J : -1], np.log(t[-1])]
        assert model.log_lik(u) == pytest.approx(want, rel=1e-8)
