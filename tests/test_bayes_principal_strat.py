"""``sp.bayes_principal_strat`` against importance sampling from the
likelihood with the strata summed out."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
)


def importance(log_post, start, m, seed, nu=8):
    """Weighted draws from a Student t at the posterior mode, then moved to
    the mean and covariance of a first round. ``log_post`` is vectorised."""
    opt = optimize.minimize(lambda t: -log_post(t[None])[0], start, method="BFGS")
    k, rng = len(start), np.random.default_rng(seed)
    at, cov = opt.x, opt.hess_inv
    for size in (6000, 6000, m):
        L = np.linalg.cholesky(1.3 * cov)
        z = rng.standard_normal((size, k))
        z /= np.sqrt(rng.chisquare(nu, size) / nu)[:, None]
        th = at + z @ L.T
        lw = log_post(th) + 0.5 * (nu + k) * np.log1p((z**2).sum(axis=1) / nu)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        at = w @ th
        cov = (th - at).T @ ((th - at) * w[:, None])
    assert 1 / (w @ w) > 1500
    return th, w


def check(fit, names, values, w):
    for nm, v in zip(names, values):
        mean = w @ v
        sd = np.sqrt(w @ (v - mean) ** 2)
        row = fit.table.loc[nm]
        assert abs(row["mean"] - mean) < 4 * np.hypot(
            row["mcse"], sd * np.sqrt(w @ w)
        ), nm
        assert row["sd"] == pytest.approx(sd, rel=0.15), nm


def experiment(n, seed, always=0.25):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    e = np.column_stack([0.7 + 0.5 * x, np.zeros(n)]) + rng.gumbel(size=(n, 2))
    g = np.where(rng.random(n) < always, 2, np.argmin(e, axis=1))
    z = rng.permutation(np.arange(n) % 2)
    w = np.where(g == 2, 1, np.where(g == 1, 0, z))
    return pd.DataFrame({"x": x, "z": z, "w": w, "g": g})


def test_binary_outcome_two_sided():
    """Separate logits by stratum and arm under both exclusion restrictions,
    with a prior of artificial data on top of the normal prior."""
    d = experiment(160, 1)
    rng = np.random.default_rng(2)
    p = special.expit(-0.5 + 0.4 * d["x"] + 1.3 * d["w"] * (d["g"] == 0))
    d["y"] = (rng.random(160) < p).astype(int)
    N0 = 12.0
    fit = sp.bayes_principal_strat(
        d,
        "y",
        "w",
        "z",
        covariates=["x"],
        outcome="binary",
        prior_sd=1.5,
        prior_obs=N0,
        draws=2500,
        burnin=300,
        seed=3,
    )
    n = len(d)
    X = np.column_stack([np.ones(n), (d["x"] - d["x"].mean()) / d["x"].std(ddof=0)])
    y, z, w = (d[c].to_numpy() for c in ("y", "z", "w"))
    sets = {(a, b): (z == a) & (w == b) for a in (0, 1) for b in (0, 1)}

    def parts(th):
        eta = np.zeros((len(th), n, 3))
        eta[:, :, 1], eta[:, :, 2] = th[:, :2] @ X.T, th[:, 2:4] @ X.T
        ls = eta - special.logsumexp(eta, axis=2, keepdims=True)
        cell = [th[:, 4 + 2 * k : 6 + 2 * k] @ X.T for k in range(4)]  # c0 c1 n a
        return ls, cell

    def log_post(th):
        ls, cell = parts(th)
        one, zero = zip(*((-np.logaddexp(0, -e), -np.logaddexp(0, e)) for e in cell))
        f = [np.where(y == 1, a, b) for a, b in zip(one, zero)]
        mix = np.logaddexp(ls[:, :, 0] + f[0], ls[:, :, 1] + f[2])
        out = mix[:, sets[0, 0]].sum(axis=1)
        mix = np.logaddexp(ls[:, :, 0] + f[1], ls[:, :, 2] + f[3])
        out += mix[:, sets[1, 1]].sum(axis=1)
        out += (ls[:, :, 2] + f[3])[:, sets[0, 1]].sum(axis=1)
        out += (ls[:, :, 1] + f[2])[:, sets[1, 0]].sum(axis=1)
        out += N0 / (3 * n) * ls.sum(axis=(1, 2))
        for k, mult in enumerate((1, 1, 2, 2)):
            out += mult * N0 / (12 * n) * (one[k] + zero[k]).sum(axis=1)
        return out - 0.5 * (th**2).sum(axis=1) / 1.5**2

    th, q = importance(log_post, np.zeros(12), 12000, 5)
    ls, cell = parts(th)
    pc = np.exp(ls[:, :, 0])
    effect = (pc * (special.expit(cell[1]) - special.expit(cell[0]))).sum(axis=1)
    sx = d["x"].std(ddof=0)
    check(
        fit,
        ["cace_super", "never:Intercept", "always:x", "y_complier0:Intercept"]
        + ["y_complier1:x", "y_never:Intercept", "y_always:x"],
        [effect / pc.sum(axis=1), th[:, 0], th[:, 3] / sx, th[:, 4]]
        + [th[:, 7] / sx, th[:, 8], th[:, 11] / sx],
        q,
    )
    # the effect in the sample: strata and missing outcomes given the
    # parameters, for a resample of the importance draws
    rng = np.random.default_rng(6)
    pick = rng.choice(len(th), 4000, p=q)
    ls, cell = (v[pick] for v in (ls, np.array(cell).transpose(1, 0, 2)))
    f = np.where(y == 1, special.expit(cell), special.expit(-cell))
    other = np.where(z == 1, 2, 1)  # always- or never-takers in the mixture
    lc = np.exp(ls[:, :, 0]) * np.where(z == 1, f[:, 1], f[:, 0])
    lo = np.where(z == 1, np.exp(ls[:, :, 2]) * f[:, 3], np.exp(ls[:, :, 1]) * f[:, 2])
    assert set(other) == {1, 2}
    comp = (rng.random(lc.shape) < lc / (lc + lo)) & (z == w)
    miss = np.where(z == 1, cell[:, 0], cell[:, 1])
    ym = rng.random(lc.shape) < special.expit(miss)
    diff = np.where(z == 1, y - ym, ym * 1.0 - y)
    values = (diff * comp).sum(axis=1) / comp.sum(axis=1)
    flat = np.full(len(pick), 1 / len(pick))
    check(fit, ["cace", "share_complier"], [values, comp.mean(axis=1)], flat)


def test_normal_outcome_without_the_exclusion_restriction():
    """One-sided non-compliance, common slopes, an effect of assignment on
    never-takers. With 150 units and noisier outcomes the posterior has two
    modes, which importance sampling from one Student t misses; here the
    mixture is resolved."""
    n = 400
    d = experiment(n, 4, always=0.0)
    rng = np.random.default_rng(8)
    d["y"] = 3 + 2 * d["x"] + 4 * (d["g"] == 1) + 3 * d["w"] + rng.normal(0, 0.8, n)
    fit = sp.bayes_principal_strat(
        d,
        "y",
        "w",
        "z",
        covariates=["x"],
        exclusion="none",
        slopes="common",
        draws=2500,
        burnin=400,
        seed=3,
    )
    assert fit.model_info["strata"] == ["complier", "never"]
    sy, sx = d["y"].std(ddof=0), d["x"].std(ddof=0)
    x = ((d["x"] - d["x"].mean()) / sx).to_numpy()
    y = ((d["y"] - d["y"].mean()) / sy).to_numpy()
    z, w = d["z"].to_numpy(), d["w"].to_numpy()

    # theta: never logit (2), means c0 c1 n0 n1, slope, log variances
    def log_post(th):
        eta = th[:, :1] + th[:, 1:2] * x
        ln, lc = -np.logaddexp(0, -eta), -np.logaddexp(0, eta)
        f = [
            -0.5
            * (y - th[:, 2 + k, None] - th[:, 6, None] * x) ** 2
            * np.exp(-th[:, 7 + k, None])
            - 0.5 * th[:, 7 + k, None]
            for k in range(4)
        ]
        out = np.logaddexp(lc + f[0], ln + f[2])[:, z == 0].sum(axis=1)
        out += (lc + f[1])[:, w == 1].sum(axis=1)
        out += (ln + f[3])[:, (z == 1) & (w == 0)].sum(axis=1)
        out -= 0.5 * (th[:, :7] ** 2).sum(axis=1) / 2.5**2
        # InvGamma(3, 1) of the variances, on the log scale
        return out - (3 * th[:, 7:] + np.exp(-th[:, 7:])).sum(axis=1)

    start = np.array([-0.7, -0.4, -0.5, 0.3, 0.6, 0.6, 0.6, -1.5, -1.5, -1.5, -1.5])
    th, q = importance(log_post, start, 12000, 5)
    check(
        fit,
        ["cace_super", "itt_never_super", "never:x", "y_complier0:Intercept", "y:x"]
        + ["sigma_complier0", "sigma_never0"],
        [sy * (th[:, 3] - th[:, 2]), sy * (th[:, 5] - th[:, 4]), th[:, 1] / sx]
        + [d["y"].mean() + sy * th[:, 2], sy * th[:, 6] / sx]
        + [sy * np.exp(th[:, 7] / 2), sy * np.exp(th[:, 9] / 2)],
        q,
    )


@pytest.mark.parametrize("exclusion", ["never", "always"])
def test_one_exclusion_restriction(exclusion):
    """The restriction for one stratum only, with two thinned chains and the
    burn-in kept: neither changes the posterior."""
    d = experiment(200, 1)
    rng = np.random.default_rng(2)
    free = 2 if exclusion == "never" else 1  # the stratum with its own effect
    eta = -0.5 + 0.4 * d["x"] + 1.3 * d["w"] * (d["g"] == 0)
    eta += 1.5 * d["z"] * (d["g"] == free)
    d["y"] = (rng.random(200) < special.expit(eta)).astype(int)
    fit = sp.bayes_principal_strat(
        d,
        "y",
        "w",
        "z",
        covariates=["x"],
        outcome="binary",
        exclusion=exclusion,
        prior_sd=1.5,
        draws=1500,
        burnin=300,
        thin=2,
        chains=2,
        keep_burnin=True,
        seed=3,
    )
    assert len(fit.draws) == 3000 and len(fit.burnin_draws) == 600
    X = np.column_stack([np.ones(200), (d["x"] - d["x"].mean()) / d["x"].std(ddof=0)])
    y, z, w = (d[c].to_numpy() for c in ("y", "z", "w"))
    names = ["y_complier0", "y_complier1"]
    names += ["y_never", "y_always0", "y_always1"][: 5 if free == 2 else 0]
    names += ["y_never0", "y_never1", "y_always"][: 5 if free == 1 else 0]
    at = {nm: 4 + 2 * k for k, nm in enumerate(names)}

    def index(th, stratum, arm):
        """Linear index of a stratum in an arm, restricted or not."""
        nm = f"y_{stratum}{arm}"
        k = at[nm if nm in at else f"y_{stratum}"]
        return th[:, k : k + 2] @ X.T

    def log_post(th):
        eta = np.zeros((len(th), 200, 3))
        eta[:, :, 1], eta[:, :, 2] = th[:, :2] @ X.T, th[:, 2:4] @ X.T
        ls = eta - special.logsumexp(eta, axis=2, keepdims=True)

        def f(stratum, arm, k):
            e = index(th, stratum, arm)
            return ls[:, :, k] + np.where(y == 1, e, 0) - np.logaddexp(0, e)

        out = np.logaddexp(f("complier", 0, 0), f("never", 0, 1))
        total = out[:, (z == 0) & (w == 0)].sum(axis=1)
        out = np.logaddexp(f("complier", 1, 0), f("always", 1, 2))
        total += out[:, (z == 1) & (w == 1)].sum(axis=1)
        total += f("always", 0, 2)[:, (z == 0) & (w == 1)].sum(axis=1)
        total += f("never", 1, 1)[:, (z == 1) & (w == 0)].sum(axis=1)
        return total - 0.5 * (th**2).sum(axis=1) / 1.5**2

    th, q = importance(log_post, np.zeros(14), 20000, 5)
    label = {1: "never", 2: "always"}[free]
    eta = np.zeros((len(th), 200, 3))
    eta[:, :, 1], eta[:, :, 2] = th[:, :2] @ X.T, th[:, 2:4] @ X.T
    share = np.exp(eta[:, :, free] - special.logsumexp(eta, axis=2))
    gain = special.expit(index(th, label, 1)) - special.expit(index(th, label, 0))
    check(
        fit,
        [f"itt_{label}_super", f"y_{label}0:Intercept", f"y_{label}1:Intercept"]
        + ["y_complier0:Intercept", "never:Intercept"],
        [(share * gain).sum(axis=1) / share.sum(axis=1), th[:, at[f"y_{label}0"]]]
        + [th[:, at[f"y_{label}1"]], th[:, 4], th[:, 0]],
        q,
    )


def test_exclusion_restriction_of_an_empty_stratum():
    """Without always-takers their restriction has nothing to restrict."""
    d = experiment(100, 1, always=0.0)
    d["y"] = np.random.default_rng(2).normal(size=100) + d["w"]
    kw = dict(covariates=["x"], draws=60, burnin=20, seed=3)
    fits = {
        e: sp.bayes_principal_strat(d, "y", "w", "z", exclusion=e, **kw).draws
        for e in ("both", "never", "always", "none")
    }
    pd.testing.assert_frame_equal(fits["both"], fits["never"])
    pd.testing.assert_frame_equal(fits["always"], fits["none"])


def test_sigma_prior_that_fixes_the_residual_variance():
    """An inverse gamma of shape 1e9 and rate 4e9 is a point mass at 4, in
    units of the outcome's variance."""
    d = experiment(100, 1)
    d["y"] = np.random.default_rng(2).normal(size=100) + d["w"]
    fit = sp.bayes_principal_strat(
        d, "y", "w", "z", draws=60, burnin=20, seed=3, sigma_prior=(1e9, 4e9)
    )
    sig = fit.table.loc[[k for k in fit.table.index if k.startswith("sigma")], "mean"]
    assert len(sig) == 4
    # the prior sd of a variance is 4 / sqrt(1e9), 6e-5 of the sd after the root
    assert sig.to_numpy() == pytest.approx(2 * d["y"].std(ddof=0), rel=2e-4)


def test_agrees_with_two_stage_least_squares_in_a_large_sample():
    """Strata with the same outcome distribution apart from the effect: the
    likelihood adds little and the posterior sits at the Wald estimate."""
    d = experiment(1200, 11)
    rng = np.random.default_rng(1)
    d["y"] = 1 + 2 * d["w"] * (d["g"] == 0) + rng.normal(size=1200)
    fit = sp.bayes_principal_strat(d, "y", "w", "z", draws=600, burnin=200, seed=1)
    row = fit.table.loc["cace_super"]
    assert row["lower"] < 2 < row["upper"]
    wald = sp.iv("y ~ (w ~ z)", data=d)
    assert abs(row["mean"] - wald.params["w"]) < 2 * wald.std_errors["w"]
    assert row["sd"] < wald.std_errors["w"]
    share = d.groupby("z")["w"].mean()
    assert fit.params["share_complier"] == pytest.approx(share[1] - share[0], abs=0.06)


def test_strata_table():
    d = experiment(120, 3)
    d["y"] = np.random.default_rng(0).normal(size=120) + 5 * (d["g"] == 1)
    d.index = [f"u{i}" for i in range(120)]
    d.loc["u7", "x"] = np.nan
    fit = sp.bayes_principal_strat(
        d, "y", "w", "z", covariates=["x"], draws=300, burnin=50, seed=1
    )
    s, k = fit.strata, d.drop(index="u7")
    assert list(s.index) == list(k.index) and fit.n_obs == 119
    assert s.sum(axis=1).to_numpy() == pytest.approx(np.ones(119))
    assert (s["never"][(k["z"] == 1) & (k["w"] == 0)] == 1).all()
    assert (s["always"][(k["z"] == 0) & (k["w"] == 1)] == 1).all()
    assert (s["always"][(k["z"] == 0) & (k["w"] == 0)] == 0).all()
    # never-takers' outcomes are five sds higher, so the mixture is resolved
    open_ = (k["z"] == 0) & (k["w"] == 0)
    assert (s["never"][open_] > 0.5).eq(k["g"][open_] == 1).mean() > 0.95


def test_units_of_measurement_and_continuation():
    d = experiment(90, 5)
    d["y"] = d["x"] + d["w"] + np.random.default_rng(2).normal(size=90)
    kw = dict(covariates=["x"], burnin=20, seed=5)
    a = sp.bayes_principal_strat(d, "y", "w", "z", draws=80, **kw)
    e = d.assign(y=10 - 3 * d["y"], x=1000 * d["x"])
    b = sp.bayes_principal_strat(e, "y", "w", "z", draws=80, **kw)
    # not the same draws (the sign flips), so compare the shares' scale only
    assert b.prior == a.prior
    c = sp.bayes_principal_strat(
        d.assign(y=10 + 3 * d["y"], x=1000 * d["x"]), "y", "w", "z", draws=80, **kw
    )
    assert c.params["cace"] == pytest.approx(3 * a.params["cace"], rel=1e-5)
    assert c.params["never:x"] == pytest.approx(a.params["never:x"] / 1000, rel=1e-4)
    part = sp.bayes_principal_strat(d, "y", "w", "z", draws=50, **kw)
    more = sp.bayes_principal_strat(
        d, "y", "w", "z", covariates=["x"], draws=30, continue_from=part
    )
    assert more.draws.to_numpy() == pytest.approx(a.draws.to_numpy())


def test_bad_input():
    d = experiment(80, 6)
    d["y"] = np.random.default_rng(2).normal(size=80)
    f = sp.bayes_principal_strat
    with pytest.raises(MethodIncompatibility, match="'y' must be 0 or 1"):
        f(d, "y", "w", "z", outcome="binary")
    with pytest.raises(MethodIncompatibility, match="exclusion"):
        f(d, "y", "w", "z", exclusion="nt")
    with pytest.raises(MethodIncompatibility, match="took the treatment"):
        f(d.assign(w=d["z"]), "y", "w", "z")
    with pytest.raises(MethodIncompatibility, match="does not raise the share"):
        f(d.assign(z=1 - d["z"]), "y", "w", "z")
    with pytest.raises(MethodIncompatibility, match="improper"):
        f(d, "y", "w", "z", prior_sd=np.inf)
    with pytest.raises(MethodIncompatibility, match="collinear or constant"):
        f(d.assign(c=1.0), "y", "w", "z", covariates=["x", "c"])
    with pytest.raises(MethodIncompatibility, match="distinct"):
        f(d, "y", "w", "z", covariates=["z"])
    with pytest.raises(DataInsufficient, match="does not vary"):
        f(d.assign(y=1.0), "y", "w", "z")
    with pytest.raises(DataInsufficient, match="observe compliers"):
        f(d[d["z"] + d["w"] != 2], "y", "w", "z")


def test_few_compliers_are_reported():
    rng = np.random.default_rng(1)
    z = np.repeat([0, 1], 40)
    w = np.where(np.arange(80) % 40 < 10, 1, 0)
    w[0] = 0  # one more treated among the assigned
    d = pd.DataFrame({"z": z, "w": w, "y": rng.normal(size=80)})
    with pytest.warns(AssumptionWarning, match="no complier"):
        fit = sp.bayes_principal_strat(d, "y", "w", "z", draws=1500, seed=1)
    assert np.isfinite(fit.draws.to_numpy()).all()
    assert fit.model_info["draws_without_compliers"] > 0.01
