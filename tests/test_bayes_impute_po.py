"""``sp.bayes_impute_po``: posteriors in closed form or by integration over
the variances only."""

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def near(fit, name, mean, sd=None, rel=0.06):
    row = fit.table.loc[name]
    assert abs(row["mean"] - mean) < 4 * row["mcse"]
    if sd is not None:
        assert row["sd"] == pytest.approx(sd, rel=rel)


@pytest.fixture(scope="module")
def trial():
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"w": rng.permutation([1] * 24 + [0] * 36)})
    d["x"] = rng.normal(size=60)
    d["y"] = 2 + d["x"] + d["w"] * (1 + 0.5 * d["x"]) + rng.normal(0, 1 + d["w"])
    return d


def test_two_sample_closed_form(trial):
    fit = sp.bayes_impute_po(
        trial, "y", "w", prior_var=1e8, draws=8000, burnin=50, seed=1
    )
    y, w = trial["y"].to_numpy(), trial["w"].to_numpy() == 1
    n1, n0 = 24, 36
    # sigma^2 | y ~ IG(1 + (n - 1)/2, 0.01 + SS/2) with a flat prior of the mean
    v1 = (0.01 + 0.5 * n1 * y[w].var()) / (n1 - 1) * 2
    v0 = (0.01 + 0.5 * n0 * y[~w].var()) / (n0 - 1) * 2
    diff = y[w].mean() - y[~w].mean()
    near(fit, "ate_super", diff, np.sqrt(v1 / n1 + v0 / n0))
    var = (n1 / 60) ** 2 * v0 / n0 + (n0 / 60) ** 2 * v1 / n1
    var += (n1 * v0 + n0 * v1) / 60**2
    near(fit, "ate", diff, np.sqrt(var))
    near(fit, "att", diff, np.sqrt(v0 / n0 + v0 / n1))
    assert (fit.potential_outcomes["y1"][w] == y[w]).all()


def test_perfect_correlation_and_equal_variances_give_a_constant_effect(trial):
    fit = sp.bayes_impute_po(
        trial, "y", "w", rho=1.0, equal_variance=True, draws=200, burnin=20, seed=1
    )
    d = fit.draws
    for nm in ("ate", "att"):
        assert d[nm].to_numpy() == pytest.approx(d["ate_super"].to_numpy(), abs=1e-9)
    assert "sigma" in d and "sigma1" not in d


def test_covariates_by_arm_closed_form(trial):
    """With flat priors the expected missing outcomes are the least squares
    predictions from the other arm."""
    fit = sp.bayes_impute_po(
        trial, "y", "w", covariates=["x"], prior_var=1e8, draws=6000, seed=3
    )
    X = np.column_stack([np.ones(60), trial["x"]])
    y, w = trial["y"].to_numpy(), trial["w"].to_numpy() == 1
    b1 = np.linalg.lstsq(X[w], y[w], rcond=None)[0]
    b0 = np.linalg.lstsq(X[~w], y[~w], rcond=None)[0]
    full = np.where(w, y - X @ b0, X @ b1 - y)
    near(fit, "ate", full.mean())
    near(fit, "att", full[w].mean())
    near(fit, "ate_super", (X @ (b1 - b0)).mean())
    near(fit, "x:1", b1[1])


def _linear_gaussian(y, D, V, contrast, loading, shift):
    """Posterior mean and variance of ``contrast'b + loading'u + shift`` and
    the log marginal likelihood, for ``y ~ N(D b, V)`` with
    ``b ~ N(0, 1e4)`` and ``cov(u, y)`` given by ``loading``."""
    S = V + 1e4 * D @ D.T
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, y)
    ll = -0.5 * z @ z - np.log(np.diag(L)).sum()
    k = 1e4 * D @ contrast + loading
    a = np.linalg.solve(L, k)
    return a @ z + shift, 1e4 * contrast @ contrast - a @ a, ll


def test_pairs_by_integration_over_three_standard_deviations():
    """Chapter 10 of Imbens and Rubin: one effect per pair, uniform priors on
    the three standard deviations."""
    rng = np.random.default_rng(7)
    J = 14
    g = np.repeat(np.arange(J), 2)
    w = np.tile([0, 1], J)
    y = 5 + 2 * w + rng.normal(0, 3, J)[g] + rng.normal(0, 1.5, 2 * J)
    fit = sp.bayes_impute_po(
        pd.DataFrame({"g": g, "w": w, "y": y}),
        "y",
        "w",
        strata="g",
        strata_effects="common",
        sigma_prior="uniform",
        strata_prior="uniform",
        draws=9000,
        burnin=500,
        seed=2,
    )
    D = np.column_stack([1 - w, w]).astype(float)
    same = (g[:, None] == g[None, :]).astype(float)
    c = np.array([-0.5, 0.5])  # half the units miss each arm
    obs = np.where(w == 1, 1.0, -1.0)
    R, G = np.linspace(0.04, 5.0, 17), np.linspace(0.15, 11, 22)
    cells = []
    for s0 in R:
        for s1 in R:
            N = np.diag(np.where(w == 1, s1**2, s0**2))
            # ate = mean[w(y - m0 - u - e) + (1 - w)(m1 + u + e - y)]; the
            # pair effects cancel because each pair misses one of each arm
            for sg in G:
                m, v, ll = _linear_gaussian(
                    y, D, N + sg**2 * same, c, np.zeros(2 * J), (obs * y).mean()
                )
                v += J * (s0**2 + s1**2) / (2 * J) ** 2
                cells.append([ll, m, v + m * m, s0, sg])
    cells = np.array(cells)
    q = np.exp(cells[:, 0] - cells[:, 0].max())
    acc = np.concatenate([[1.0], q @ cells[:, 1:] / q.sum()])
    mean = acc[1] / acc[0]
    near(fit, "ate", mean, np.sqrt(acc[2] / acc[0] - mean**2))
    near(fit, "sigma0", acc[3] / acc[0])
    near(fit, "sd_strata", acc[4] / acc[0])


def test_strata_by_importance_sampling():
    """Stratum effects by arm: given the five variance parameters everything
    is linear and normal."""
    rng = np.random.default_rng(9)
    J, m = 9, 6
    g = np.repeat(np.arange(J), m)
    w = np.tile([0, 0, 0, 1, 1, 1], J)
    u = rng.multivariate_normal([0, 1], [[1.0, 0.7], [0.7, 1.0]], size=J)
    y = u[g, w] + rng.normal(0, 0.8, J * m)
    S0 = np.array([[1.0, 0.2], [0.2, 1.0]])
    fit = sp.bayes_impute_po(
        pd.DataFrame({"g": g, "w": w, "y": y}),
        "y",
        "w",
        strata="g",
        sigma_prior=(3.0, 2.0),
        strata_prior=(5.0, S0),
        draws=6000,
        burnin=300,
        seed=2,
    )
    D = np.column_stack([1 - w, w]).astype(float)
    n, M = J * m, 3000
    # propose the variances near their posterior given the variation within
    # cells, and the covariance from the cell means
    cell = np.array([[y[(g == j) & (w == a)] for a in (0, 1)] for j in range(J)])
    sse = cell.var(axis=2).sum(axis=0) * 3
    sh, rate = 3 + 18 / 2, 2 + sse / 2
    V = stats.invgamma(sh, scale=rate[None]).rvs((M, 2), random_state=1)
    lq = stats.invgamma(sh, scale=rate[None]).logpdf(V).sum(axis=1)
    df = 10.0
    P = S0 + 6 * (np.cov(cell.mean(axis=2), rowvar=False) - np.diag(sse / 54))
    Om = stats.invwishart(df, P).rvs(M, random_state=2)
    lq += stats.invwishart(df, P).logpdf(np.moveaxis(Om, 0, -1))
    lp = stats.invgamma(3, scale=2.0).logpdf(V).sum(axis=1)
    lp += stats.invwishart(5, S0).logpdf(np.moveaxis(Om, 0, -1))
    sg = (g[:, None] == g[None, :]).astype(float)
    obs = np.where(w == 1, 1.0, -1.0)
    out = np.empty((M, 2))
    for r in range(M):
        C = sg * Om[r][np.ix_(w, w)] + np.diag(V[r][w])
        # missing arm of everyone: covariance of its mean effect with y
        load = (
            np.array(
                [
                    (obs[g == g[i]] * -Om[r][1 - w[g == g[i]], w[i]]).sum()
                    for i in range(n)
                ]
            )
            / n
        )
        mean, _, ll = _linear_gaussian(
            y, D, C, np.array([-0.5, 0.5]), -load * -1.0, (obs * y).mean()
        )
        out[r] = mean, ll
    lw = lp - lq + out[:, 1]
    q = np.exp(lw - lw.max())
    q /= q.sum()
    assert 1 / (q @ q) > 150
    mean = q @ out[:, 0]
    err = np.sqrt(q**2 @ (out[:, 0] - mean) ** 2)
    row = fit.table.loc["ate"]
    assert abs(row["mean"] - mean) < 4 * np.hypot(err, row["mcse"])
    for nm, v in (("sigma0", np.sqrt(V[:, 0])), ("sd_strata1", np.sqrt(Om[:, 1, 1]))):
        mean = q @ v
        err = np.sqrt(q**2 @ (v - mean) ** 2)
        assert abs(fit.params[nm] - mean) < 4 * np.hypot(err, fit.table.loc[nm, "mcse"])


def test_two_part_model():
    """No covariates: the logit constant on a grid, the log outcome in closed
    form, and the share of imputed zeros that follows."""
    rng = np.random.default_rng(4)
    w = rng.permutation([1] * 70 + [0] * 70)
    pos = rng.random(140) < 0.5 + 0.2 * w
    d = pd.DataFrame({"w": w, "y": np.where(pos, rng.lognormal(1 + 0.3 * w, 0.6), 0)})
    fit = sp.bayes_impute_po(
        d,
        "y",
        "w",
        model="two_part",
        quantiles=[0.25],
        prior_var=4.0,
        draws=3000,
        seed=2,
    )
    k, n = int(pos[w == 1].sum()), 70
    a = np.linspace(-3, 4, 4001)
    lp = k * a - n * np.logaddexp(0, a) - a * a / 8
    p = np.exp(lp - lp.max())
    p /= p.sum()
    near(fit, "positive1:Intercept", p @ a, np.sqrt(p @ (a - p @ a) ** 2))
    ly = np.log(d["y"].to_numpy()[(w == 1) & pos])
    s = np.linspace(0.3, 1.2, 901)
    # constant ~ N(0, 4), variance ~ IG(1, 0.01): integrate over sigma
    v = 4.0 + s**2 / k
    lq = -2 * 1.0 * np.log(s) - 0.01 / s**2 - np.log(s)
    lq += -(k - 1) * np.log(s) - 0.5 * k * ly.var() / s**2
    lq += stats.norm.logpdf(ly.mean(), 0, np.sqrt(v))
    q = np.exp(lq - lq.max())
    q /= q.sum()
    near(fit, "sigma1", q @ s)
    near(fit, "log1:Intercept", q @ (4.0 / v * ly.mean()))
    # a control's imputed outcome averages over zeros and positive values
    assert fit.potential_outcomes["y1"][w == 0].min() > 0
    assert special.expit(fit.params["positive1:Intercept"]) < 1


def test_labels_missing_rows_and_continuation(trial):
    d = trial.set_index(pd.Index([f"u{i}" for i in range(60)]))
    d.loc["u4", "x"] = np.nan
    kw = dict(covariates=["x"], burnin=20, seed=5)
    whole = sp.bayes_impute_po(d, "y", "w", draws=90, **kw)
    part = sp.bayes_impute_po(d, "y", "w", draws=60, **kw)
    more = sp.bayes_impute_po(
        d, "y", "w", covariates=["x"], draws=30, continue_from=part
    )
    assert whole.n_obs == 59 and "u4" not in whole.potential_outcomes.index
    assert more.draws.to_numpy() == pytest.approx(whole.draws.to_numpy())


def test_bad_input(trial):
    f = sp.bayes_impute_po
    with pytest.raises(MethodIncompatibility, match="rho"):
        f(trial, "y", "w", rho=1.2)
    with pytest.raises(MethodIncompatibility, match="options of the normal model"):
        f(trial, "y", "w", model="two_part", rho=0.5)
    with pytest.raises(MethodIncompatibility, match="0 or 1"):
        f(trial.assign(w=trial["w"] + 1), "y", "w")
    with pytest.raises(MethodIncompatibility, match="collinear"):
        f(trial.assign(x2=-trial["x"]), "y", "w", covariates=["x", "x2"])
    with pytest.raises(DataInsufficient, match="does not vary"):
        f(trial.assign(y=trial["w"] * 1.0), "y", "w")
    with pytest.raises(MethodIncompatibility, match="confounded with the residuals"):
        p = pd.DataFrame({"g": np.repeat(range(8), 2), "w": [0, 1] * 8})
        f(p.assign(y=np.arange(16.0) ** 1.5), "y", "w", strata="g")
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        f(trial, "y", "w", model="two_part")
