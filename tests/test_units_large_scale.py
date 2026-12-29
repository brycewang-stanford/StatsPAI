"""Regressors in the billions, or far from zero, give the same answer.

``tests/test_units_contract.py`` multiplies the data by 2^10. Total assets in
yuan are 2^40, and a Unix timestamp is 2^31 seconds away from zero with a
spread of a day. There the information matrix loses all its digits, a floor
on a variance is above the variance, and a stopping rule on the coefficient is
met at the first step. Every estimator below reported wrong numbers without a
word on such data.

The reference is the same fit on the regressor in ordinary units: slopes and
their standard errors must agree, and only the constant may move with the
origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import statspai as sp

BIG = 2.0**40
FAR = 2.0**31


def _grid(x):
    """``x`` on a grid of 2^-17, so that adding 2^31 after times 2^17 is exact."""
    return np.round(np.asarray(x, dtype=float) * 2.0**17) / 2.0**17


def _slopes(result, names):
    return np.array(
        [[float(result.params[v]), float(result.std_errors[v])] for v in names]
    )


def _invariant(fit, data, x, names, own, rtol=1e-6, far=True):
    """``fit(data)`` against fits with ``x`` in other units and origins.

    ``names`` are the coefficients compared; those in ``own`` belong to ``x``
    and are multiplied back.
    """
    data = data.assign(**{x: _grid(data[x])})
    base = _slopes(fit(data), names)
    mine = np.array([v in own for v in names])
    versions = [(BIG, 0.0)] + ([(2.0**17, FAR)] if far else [])
    for unit, origin in versions:
        got = _slopes(fit(data.assign(**{x: data[x] * unit + origin})), names)
        got[mine] *= unit
        np.testing.assert_allclose(got, base, rtol=rtol)


@pytest.fixture(scope="module")
def cross():
    rng = np.random.default_rng(0)
    n = 400
    x, z = rng.normal(8.0, 1.0, n), rng.normal(size=n)
    u = 0.7 * (x - 8.0) - 0.5 * z
    d = pd.DataFrame({"x": x, "z": z, "g": rng.integers(0, 40, n)})
    d["ord"] = np.digitize(u + rng.logistic(size=n), [-1.0, 0.8])
    util = np.column_stack([np.zeros(n), u, -0.5 * u]) + rng.gumbel(size=(n, 3))
    d["cat"] = util.argmax(axis=1)
    return d


# --------------------------------------------------------------------
# Categorical outcomes: variances were floored at 1e-20
# --------------------------------------------------------------------


@pytest.mark.parametrize("vce", ["nonrobust", "robust", "cluster"])
@pytest.mark.parametrize("name", ["ologit", "oprobit", "mlogit"])
def test_categorical_outcomes(cross, name, vce):
    how = {"cluster": "g"} if vce == "cluster" else {"robust": vce}
    outcome = "cat" if name == "mlogit" else "ord"
    names = ["[1]x", "[2]x", "[1]z", "[2]z"] if name == "mlogit" else ["x", "z"]
    _invariant(
        lambda d: getattr(sp, name)(f"{outcome} ~ x + z", data=d, **how),
        cross,
        "x",
        names,
        [v for v in names if v.endswith("x")],
    )


def test_mlogit_constraint_and_cutpoints(cross):
    big = cross.assign(x=cross.x * BIG)
    one = sp.mlogit("cat ~ x + z", data=cross, constraints="[1]x = [2]x")
    two = sp.mlogit("cat ~ x + z", data=big, constraints="[1]x = [2]x")
    np.testing.assert_allclose(two.params["[1]x"] * BIG, one.params["[1]x"], rtol=1e-6)
    np.testing.assert_allclose(two.params["[1]x"], two.params["[2]x"], rtol=1e-12)
    np.testing.assert_allclose(
        two.std_errors["[2]_cons"], one.std_errors["[2]_cons"], rtol=1e-6
    )
    # the cut-points take up a shift: cut + shift * slope
    d = cross.assign(x=_grid(cross.x))
    a = sp.ologit("ord ~ x + z", data=d)
    b = sp.ologit("ord ~ x + z", data=d.assign(x=d.x + 2.0**20))
    np.testing.assert_allclose(
        b.params["/cut1"], a.params["/cut1"] + 2.0**20 * a.params["x"], rtol=1e-9
    )
    np.testing.assert_allclose(b.predicted_probs, a.predicted_probs, rtol=1e-7)
    # the fit keeps the regressors of the user for sp.ordinal_gof
    np.testing.assert_array_equal(b._ordinal_state["X"][:, 0], d.x + 2.0**20)


@pytest.mark.parametrize("family, y", [("binomial", "b"), ("poisson", "c")])
def test_glm_constraint(cross, family, y):
    d = cross.assign(b=(cross.x + cross.z > 0).astype(int) ^ (cross.index % 5 == 0))
    d["c"] = np.floor(np.exp(0.3 * d.z)).astype(int)
    big = d.assign(x=d.x * BIG)
    one = sp.glm(f"{y} ~ x + z", d, family=family, constraints="x = 0.1")
    two = sp.glm(f"{y} ~ x + z", big, family=family, constraints=f"x = {0.1 / BIG!r}")
    for part in ("params", "std_errors"):
        got, want = getattr(two, part), getattr(one, part)
        np.testing.assert_allclose(
            got[["Intercept", "z"]], want[["Intercept", "z"]], rtol=1e-7
        )


def test_clogit():
    rng = np.random.default_rng(1)
    n = 250
    x, z = rng.normal(8.0, 1.0, (n, 3)), rng.normal(size=(n, 3))
    pick = (0.8 * x - 0.5 * z + rng.gumbel(size=(n, 3))).argmax(axis=1)
    d = pd.DataFrame({"case": np.repeat(np.arange(n), 3), "x": x.ravel()})
    d["z"] = z.ravel()
    d["y"] = (np.arange(3)[None, :] == pick[:, None]).ravel().astype(int)
    _invariant(
        lambda f: sp.clogit("y ~ x + z", data=f, group="case"),
        d,
        "x",
        ["x", "z"],
        ["x"],
    )


# --------------------------------------------------------------------
# Spatial maximum likelihood: variances were floored at 1e-12
# --------------------------------------------------------------------


@pytest.fixture(scope="module")
def ring():
    rng = np.random.default_rng(2)
    n = 80
    W = np.zeros((n, n))
    for i in range(n):
        W[i, (i - 1) % n] = W[i, (i + 1) % n] = 1.0
    x, z = rng.normal(8.0, 1.0, n), rng.normal(size=n)
    e = np.linalg.solve(np.eye(n) - 0.2 * W, x + z + rng.normal(size=n))
    return W, pd.DataFrame({"y": e, "x": x, "z": z})


@pytest.mark.parametrize("vce", ["eim", "oim"])
@pytest.mark.parametrize("name", ["sar", "sdm", "sem", "sac", "sdem", "gns"])
def test_spatial_ml(ring, name, vce):
    W, d = ring
    names = ["x", "z"]
    names += [] if name in ("sem", "sdem") else ["rho"]
    names += [] if name in ("sar", "sdm") else ["lambda"]
    own = ["x"]
    if name in ("sdm", "sdem", "gns"):
        names, own = names + ["W_x"], ["x", "W_x"]
    _invariant(
        lambda f: getattr(sp, name)(W, data=f, formula="y ~ x + z", vce=vce),
        d,
        "x",
        names,
        own,
    )


def test_slx(ring):
    W, d = ring
    _invariant(
        lambda f: sp.slx(W, data=f, formula="y ~ x + z"),
        d,
        "x",
        ["x", "z", "W_x"],
        ["x", "W_x"],
    )


# --------------------------------------------------------------------
# Survival and panel
# --------------------------------------------------------------------


def _values(fit, data, x, rtol=1e-6, far=True, back=None):
    """``fit(data)`` returns numbers that do not depend on the units of ``x``."""
    data = data.assign(**{x: _grid(data[x])})
    base = np.asarray(fit(data), dtype=float)
    versions = [(BIG, 0.0)] + ([(2.0**17, FAR)] if far else [])
    for unit, origin in versions:
        got = np.array(fit(data.assign(**{x: data[x] * unit + origin})), dtype=float)
        if back is not None:
            got[back] *= unit
        np.testing.assert_allclose(got, base, rtol=rtol)


@pytest.mark.parametrize("vce", ["robust", "model"])
def test_finegray(vce):
    rng = np.random.default_rng(3)
    n = 250
    d = pd.DataFrame({"x": rng.normal(8.0, 1.0, n), "z": rng.normal(size=n)})
    t1 = rng.exponential(np.exp(-0.5 * (d.x - 8.0) + 0.3 * d.z))
    t2, c = rng.exponential(1.5, n), rng.exponential(2.0, n)
    d["t"] = np.minimum(np.minimum(t1, t2), c)
    d["e"] = np.where(d.t == t1, 1, np.where(d.t == t2, 2, 0))

    def fit(f):
        r = sp.finegray(f, duration="t", event="e", x=["x", "z"], vce=vce)
        return [r.params[0], r.bse[0], r.params[1], r.bse[1], r.loglik]

    _values(fit, d, "x", back=[0, 1])


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(4)
    N, T = 30, 12
    f, lam = rng.normal(size=T), rng.normal(size=N)
    x = rng.normal(8.0, 1.0, (N, T)) + 0.8 * lam[:, None] * f
    z = rng.normal(size=(N, T))
    y = 0.5 * x - z + lam[:, None] * f + 0.3 * rng.normal(size=(N, T))
    i, t = np.meshgrid(np.arange(N), np.arange(T), indexing="ij")
    return pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "x": x.ravel()}
    ).assign(z=z.ravel())


@pytest.mark.parametrize("robust", [True, False])
def test_interactive_fe(panel, robust):
    # the model has no constant, so only the units are free
    _invariant(
        lambda d: sp.interactive_fe(
            d, y="y", x=["x", "z"], id="i", time="t", n_factors=1, robust=robust
        ),
        panel,
        "x",
        ["x", "z"],
        ["x"],
        far=False,
    )


def test_panel_specification_tests(panel):
    def lm(d):
        return sp.panel_lm_test(d, "y ~ x + z", id="i", time="t").table["statistic"]

    def cd(d):
        return [sp.pcdtest(d, formula="y ~ x + z", id="i", time="t").statistic]

    _values(lm, panel, "x")
    _values(cd, panel, "x")


# --------------------------------------------------------------------
# Generalisation and regression adjustment
# --------------------------------------------------------------------


@pytest.fixture(scope="module")
def trial():
    rng = np.random.default_rng(5)
    n = 500
    d = pd.DataFrame({"x": rng.normal(8.0, 1.0, n), "z": rng.normal(size=n)})
    d["s"] = (rng.random(n) < 1 / (1 + np.exp(0.6 * (d.x - 8.0)))).astype(int)
    d["d"] = rng.integers(0, 2, n)
    d["y"] = 1.0 + d.d * (1.0 + 0.8 * (d.x - 8.0)) + d.x - d.z + rng.normal(size=n)
    d["b"] = (d.y > d.y.median()).astype(int)
    d["c"] = rng.poisson(np.exp(0.3 * d.d + 0.2 * (d.x - 8.0)))
    return d


@pytest.mark.parametrize("method", ["ipw", "aipw", "calibration"])
def test_pate(trial, method):
    def fit(f):
        r = sp.pate(
            f[f.s == 1],
            f[f.s == 0],
            y="y",
            treatment="d",
            covariates=["x", "z"],
            method=method,
            n_boot=20,
            seed=0,
        )
        return [r.estimate, r.se]

    _values(fit, trial, "x")


@pytest.mark.parametrize("by_arm", [False, True])
@pytest.mark.parametrize(
    "model, y", [("linear", "y"), ("logit", "b"), ("poisson", "c")]
)
def test_g_computation(trial, by_arm, model, y):
    def fit(f):
        r = sp.g_computation(
            f, y, "d", ["x", "z"], outcome_model=model, by_arm=by_arm, n_boot=20, seed=0
        )
        return [r.estimate, r.se]

    _values(fit, trial, "x")


@pytest.mark.parametrize("method", ["ipw", "aipw", "calibration"])
def test_pate_does_not_depend_on_the_origin(trial, method):
    """A calendar year (mean 400 standard deviations from zero) is enough.

    The gradient search of the participation logit stopped early without a
    word, and the index of the entropy weights was clipped at 30 in absolute
    value, so that from a mean of 30 on they did not balance (that one warned).
    """

    def fit(origin):
        f = trial.assign(x=_grid(trial.x) + origin)
        return sp.pate(
            f[f.s == 1],
            f[f.s == 0],
            y="y",
            treatment="d",
            covariates=["x", "z"],
            method=method,
            n_boot=2,
            seed=0,
        ).estimate

    base = fit(-8.0)
    np.testing.assert_allclose([fit(o) for o in (30, 100, 400, 2000)], base, rtol=1e-9)
    if method != "calibration":
        return
    # the calibration equations sum w (X - target mean) = 0, w = exp(X'l),
    # solved independently (R ebal::ebalance agrees to 12 digits)
    names = ["x", "z"]
    grid = trial.assign(x=_grid(trial.x) - 8.0)
    e, t = grid[grid.s == 1], grid[grid.s == 0]
    X = e[names].to_numpy() - t[names].to_numpy().mean(axis=0)
    lam = optimize.root(lambda q: np.exp(X @ q) @ X / len(X), [0.0, 0.0], tol=1e-14).x
    w = np.exp(X @ lam)
    means = [np.average(e.y[e.d == a], weights=w[e.d == a]) for a in (0, 1)]
    assert base == pytest.approx(means[1] - means[0], rel=1e-9)


# --------------------------------------------------------------------
# Choice, peers, mixed models, durations, noisy covariates
# --------------------------------------------------------------------


def test_nlogit():
    rng = np.random.default_rng(6)
    n, J = 500, 4
    x, z = rng.normal(8.0, 1.0, (n, J)), rng.normal(size=(n, J))
    pick = (0.8 * x - 0.5 * z + rng.gumbel(size=(n, J))).argmax(axis=1)
    d = pd.DataFrame({"case": np.repeat(np.arange(n), J), "x": x.ravel()})
    d["z"], d["alt"] = z.ravel(), np.tile(list("abcd"), n)
    d["y"] = (np.arange(J)[None, :] == pick[:, None]).ravel().astype(int)
    _invariant(
        lambda f: sp.nlogit(
            f,
            y="y",
            x=["x", "z"],
            chid="case",
            alt="alt",
            nests={"one": ["a", "b"], "two": ["c", "d"]},
        ),
        d,
        "x",
        ["x", "z", "lambda:one", "_cons:b"],
        ["x"],
    )


def test_peer_effects(ring):
    W, d = ring
    rng = np.random.default_rng(7)
    links = (rng.random(W.shape) < 0.05).astype(float) + W
    np.fill_diagonal(links, 0.0)

    def fit(f):
        r = sp.peer_effects(f, y="y", covariates=["x", "z"], W=links)
        return [r.direct["x"], r.se["x"], r.contextual_peer["x"], r.se["W*x"]] + [
            r.endogenous_peer,
            r.se["WY"],
        ]

    _values(fit, d, "x", back=[0, 1, 2, 3])


@pytest.mark.parametrize("vce", ["oim", "robust"])
@pytest.mark.parametrize("name", ["meologit", "meoprobit"])
def test_mixed_ordered(cross, name, vce):
    def fit(f):
        r = getattr(sp, name)(f, y="ord", x_fixed=["x", "z"], group="g", vce=vce)
        return [r.fixed_effects["x"], r._se_fixed["x"], r.fixed_effects["z"]] + [
            r._se_fixed["z"],
            r.log_likelihood,
        ]

    _values(fit, cross, "x", back=[0, 1], rtol=1e-5)
    d = cross.assign(x=_grid(cross.x))
    a = getattr(sp, name)(d, y="ord", x_fixed=["x"], group="g", vce=vce)
    b = getattr(sp, name)(d.assign(x=d.x + 2.0**20), y="ord", x_fixed=["x"], group="g")
    np.testing.assert_allclose(
        b.thresholds, a.thresholds + 2.0**20 * a.fixed_effects["x"], rtol=1e-6
    )
    # a calendar year: the default fit reported a slope of zero as converged
    c = getattr(sp, name)(d.assign(x=d.x + 1000.0), y="ord", x_fixed=["x"], group="g")
    np.testing.assert_allclose(
        [c.fixed_effects["x"], c._se_fixed["x"], c.log_likelihood],
        [b.fixed_effects["x"], b._se_fixed["x"], b.log_likelihood],
        rtol=1e-5,
    )


def test_acd():
    rng = np.random.default_rng(8)
    x = 1.0 + 0.125 * rng.normal(size=800)  # no clustering: a flat likelihood in omega
    a, b = sp.acd(x, dist="weibull"), sp.acd(x * BIG, dist="weibull")
    np.testing.assert_allclose(b.params[1:], a.params[1:], rtol=1e-9)
    np.testing.assert_allclose(b.std_errors[1:], a.std_errors[1:], rtol=1e-9)
    np.testing.assert_allclose(b.params.iloc[0], BIG * a.params.iloc[0], rtol=1e-9)
    np.testing.assert_allclose(b.psi, BIG * a.psi, rtol=1e-9)
    assert b.log_likelihood == pytest.approx(a.log_likelihood - 799 * np.log(BIG))
    np.testing.assert_allclose(b.forecast(3), BIG * a.forecast(3), rtol=1e-9)


@pytest.mark.parametrize("estimand", ["ATE", "partially_linear", "policy_effect"])
def test_noisy_covariates_common_unit(estimand):
    rng = np.random.default_rng(9)
    n, p = 200, 30
    X = rng.normal(size=(n, 3)) @ rng.normal(size=(3, p)) + 4.0
    d = pd.DataFrame(X + rng.normal(size=(n, p)), columns=[f"z{j}" for j in range(p)])
    d["d"] = (rng.random(n) < 1 / (1 + np.exp(-0.3 * (X[:, 0] - 4.0)))).astype(int)
    d["y"] = 2.0 * d.d + X[:, 0] + rng.normal(size=n)
    names = list(d.columns[:p])

    def fit(unit):
        kw = {"policy": {"z0": unit}} if estimand == "policy_effect" else {}
        f = d.assign(**{c: d[c] * unit for c in names})
        r = sp.noisy_covariates(f, "y", "d", names, estimand=estimand, **kw)
        return [r.estimate, r.se, r.model_info["threshold"] / unit]

    np.testing.assert_allclose(fit(BIG), fit(1.0), rtol=1e-9)


# --------------------------------------------------------------------
# Stochastic frontiers: the search bounds the constants of the variance,
# mean and class equations, and a covariate at a mean of 8 SD made the
# bound binding (usigma slope -0.728, log likelihood -303.290, no warning)
# --------------------------------------------------------------------


@pytest.fixture(scope="module")
def firms():
    rng = np.random.default_rng(3)
    n = 360
    x, z = _grid(rng.normal(size=n)), rng.normal(size=n)
    v = rng.normal(0, 0.3, n)
    d = pd.DataFrame({"x": x, "z": z, "i": np.repeat(np.arange(60), 6)})
    d["t"] = np.tile(np.arange(6), 60)
    d["y"] = 1 + 0.5 * x + 0.3 * z + v - np.abs(rng.normal(0, 0.6, n))
    rng.normal(0, 0.6, 60)
    late = np.abs(rng.normal(0, 0.9, n)) * (rng.random(n) < 0.6)
    d["zero"] = 1 + 0.5 * x + 0.3 * z + v - late
    first = rng.random(n) < 0.5
    d["two"] = np.where(first, 1 + 0.5 * x + 0.3 * z, 3 - 0.5 * x + z)
    d["two"] += 0.2 * rng.normal(size=n) - np.abs(rng.normal(0, 0.4, n))
    u = 0.8 + 0.5 * x + 0.5 * rng.normal(size=n)
    d["mean"] = 1 + 0.3 * z + v - np.where(u > 0, u, 0.1)
    return d


FRONTIERS = {
    "usigma": lambda f: sp.frontier(f, y="y", x=["z"], usigma=["x"]),
    "usigma robust": lambda f: sp.frontier(
        f, y="y", x=["z"], usigma=["x"], vce="robust"
    ),
    "usigma cluster": lambda f: sp.frontier(
        f, y="y", x=["z"], usigma=["x"], cluster="i"
    ),
    "usigma exponential": lambda f: sp.frontier(
        f, y="y", x=["z"], usigma=["x"], dist="exponential"
    ),
    "vsigma": lambda f: sp.frontier(f, y="y", x=["z"], vsigma=["x"]),
    "emean": lambda f: sp.frontier(
        f, y="mean", x=["z"], dist="truncated-normal", emean=["x"]
    ),
    "zprob": lambda f: sp.zisf(f, y="zero", x=["z"], zprob=["x"]),
    "lcsf": lambda f: sp.lcsf(f, y="two", x=["x", "z"]),
}


@pytest.mark.parametrize("name", list(FRONTIERS))
def test_frontiers_do_not_depend_on_the_origin(firms, name):
    fit = FRONTIERS[name]
    base = fit(firms)
    names = [v for v in base.params.index if "cons" not in v.lower()]
    names = [v for v in names if "intercept" not in v.lower()]
    assert any(v.endswith("x") for v in names)
    for unit, mean in ((1.0, 8.0), (1.0, 400.0), (2.0**20, 0.0)):
        got = fit(firms.assign(x=(firms.x + mean) * unit))
        size = np.array([unit if v.endswith("x") else 1.0 for v in names])
        for a, b in ((got.params, base.params), (got.std_errors, base.std_errors)):
            np.testing.assert_allclose(a[names] * size, b[names], rtol=1e-5)
        np.testing.assert_allclose(
            got.diagnostics["log_likelihood"],
            base.diagnostics["log_likelihood"],
            rtol=1e-9,
        )


@pytest.mark.parametrize(
    "name, coef, slope, se, loglik",
    [
        ("usigma", "u_x", -0.8081432, 0.09965714, -302.93195323),
        ("zprob", "p_x", 4.7067928, 1.79154263, -374.68610928),
    ],
)
def test_frontiers_at_a_mean_of_8_sd_reach_the_maximum(
    firms, name, coef, slope, se, loglik
):
    # The numbers come from an independent maximiser, not from another program:
    # the likelihood written out by hand, maximised from many starting points
    # with BFGS and Nelder-Mead, with a numerical Hessian. For usigma see also
    # reference_parity/test_frontier_origin_stata_parity.py; for zisf no other
    # program has been compared.
    r = FRONTIERS[name](firms.assign(x=firms.x + 8.0))
    np.testing.assert_allclose(r.params[coef], slope, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[coef], se, rtol=1e-5)
    np.testing.assert_allclose(r.diagnostics["log_likelihood"], loglik, rtol=1e-9)
