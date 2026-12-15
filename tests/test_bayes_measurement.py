"""``sp.bayes_measurement_error`` and ``sp.bayes_method_comparison`` against
importance sampling from the likelihood with the true values integrated out."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def importance(log_post, start, m, seed, nu=8):
    """Weighted draws from a Student t placed at the posterior mode, then
    moved to the mean and covariance of a first round of 1,000 draws."""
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


def check(fit, names, values, w):
    """Posterior means within four combined Monte Carlo errors."""
    assert 1 / (w @ w) > 1500
    for nm, v in zip(names, values):
        mean = w @ v
        sd = np.sqrt(w @ (v - mean) ** 2)
        row = fit.table.loc[nm]
        assert abs(row["mean"] - mean) < 4 * np.hypot(row["mcse"], sd * np.sqrt(w @ w))
        assert row["sd"] == pytest.approx(sd, rel=0.15)


def log_ig(lv, a, b):
    """Inverse gamma density of exp(lv), times the Jacobian."""
    return -a * lv - b * np.exp(-lv)


@pytest.fixture(scope="module")
def reps():
    rng = np.random.default_rng(17)
    n = 90
    z = rng.normal(size=n)
    x = 0.5 + 0.6 * z + rng.normal(0, 0.9, n)
    d = pd.DataFrame({"z": z, "y": 1 + 0.8 * x - 0.5 * z + rng.normal(0, 0.7, n)})
    d["w1"], d["w2"] = x + rng.normal(0, 0.6, (2, n))
    d["b"] = rng.binomial(1, special.expit(-0.2 + 1.0 * x - 0.5 * z))
    return d


def test_gaussian_outcome_with_replicates(reps):
    y, z = reps["y"].to_numpy(), reps["z"].to_numpy()
    W = reps[["w1", "w2"]].to_numpy()
    Y = np.column_stack([y, W])

    def log_post(t):
        b0, bz, bx, a0, az, ls2, lsx, lsu = t
        s2, sx, su = np.exp([ls2, lsx, lsu])
        mx = a0 + az * z
        M = np.column_stack([b0 + bz * z + bx * mx, mx, mx])
        load = np.array([bx, 1.0, 1.0])
        V = sx * np.outer(load, load) + np.diag([s2, su, su])
        ll = stats.multivariate_normal([0, 0, 0], V).logpdf(Y - M).sum()
        lp = -0.5 * (b0**2 + bz**2 + bx**2) / 9.0 - 0.5 * (a0**2 + az**2) / 9.0
        # IW(3, 0.5) for a scalar is IG(1.5, 0.25)
        return ll + lp + log_ig(ls2, 2, 1) + log_ig(lsu, 2, 1) + log_ig(lsx, 1.5, 0.25)

    th, w = importance(log_post, np.array([1, 0, 1, 0, 0, 0, 0, -1.0]), 4000, 1)
    fit = sp.bayes_measurement_error(
        "y ~ z + x",
        reps,
        error={"x": ["w1", "w2"]},
        prior_var=9.0,
        sigma_prior=(2, 1),
        error_prior=(2, 1),
        exposure_prior_var=9.0,
        exposure_sigma_prior=(3, 0.5),
        draws=4000,
        burnin=300,
        seed=2,
    )
    sx, su = np.exp(th[:, 6]), np.exp(th[:, 7])
    vals = [
        *th[:, :3].T,
        np.exp(th[:, 5] / 2),
        np.sqrt(sx),
        np.sqrt(su),
        sx / (sx + su),
    ]
    names = ["Intercept", "z", "x", "sigma", "sd_true:x", "sd_error:x"]
    check(fit, names + ["reliability:x"], vals, w)


@pytest.mark.parametrize("family", ["logit", "probit"])
def test_binary_outcome_with_known_error(reps, family):
    b, z, w1 = (reps[c].to_numpy(dtype=float) for c in ("b", "z", "w1"))
    nodes, wt = np.polynomial.hermite_e.hermegauss(24)
    wt = wt / wt.sum()
    F = special.expit if family == "logit" else special.ndtr
    su = 0.6**2

    def log_post(t):
        b0, bz, bx, a0, az, lsx = t
        sx = np.exp(lsx)
        mx = a0 + az * z
        ll = stats.norm.logpdf(w1, mx, np.sqrt(sx + su)).sum()
        v = 1 / (1 / sx + 1 / su)
        m = v * (mx / sx + w1 / su)
        p = F((b0 + bz * z + bx * m)[:, None] + bx * np.sqrt(v) * nodes) @ wt
        ll += np.log(np.where(b > 0, p, 1 - p)).sum()
        lp = -0.5 * (b0**2 + bz**2 + bx**2) / 4.0 - 0.5 * (a0**2 + az**2) / 9.0
        return ll + lp + log_ig(lsx, 1.5, 0.25)

    th, w = importance(log_post, np.array([0, 0, 1, 0, 0, 0.0]), 3000, 1)
    fit = sp.bayes_measurement_error(
        "b ~ z + x",
        reps.assign(x=reps["w1"]),
        error={"x": 0.6},
        family=family,
        prior_var=4.0,
        exposure_prior_var=9.0,
        exposure_sigma_prior=(3, 0.5),
        draws=4000,
        burnin=300,
        seed=2,
    )
    vals = [*th[:, :3].T, np.exp(th[:, 5] / 2)]
    check(fit, ["Intercept", "z", "x", "sd_true:x"], vals, w)


def test_tiny_error_is_ordinary_regression(reps):
    kw = dict(draws=3000, burnin=100, seed=1)
    a = sp.bayes_measurement_error("y ~ w1 + z", reps, error={"w1": 1e-4}, **kw)
    b = sp.bayes_regress("y ~ w1 + z", reps, draws=3000, seed=1)
    se = np.hypot(a.table["mcse"]["w1"], b.table["mcse"]["w1"])
    assert abs(a.params["w1"] - b.params["w1"]) < 4 * se


def test_two_mismeasured_covariates():
    """Large sample: the truth is recovered and ordinary least squares on the
    measurements is not close to it."""
    rng = np.random.default_rng(3)
    n = 3000
    X = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)
    d = pd.DataFrame({"y": X @ [1.0, -0.5] + rng.normal(0, 0.5, n)})
    d["u"], d["v"] = X[:, 0] + rng.normal(0, 0.7, n), X[:, 1]
    d["v1"], d["v2"] = (X[:, [1]] + rng.normal(0, 0.5, (n, 2))).T
    d.loc[:400, "v2"] = np.nan
    fit = sp.bayes_measurement_error(
        "y ~ u + v",
        d,
        error={"u": 0.7, "v": ["v1", "v2"]},
        draws=600,
        seed=1,
        burnin=200,
    )
    for nm, truth in (("u", 1.0), ("v", -0.5), ("sd_error:v", 0.5)):
        assert abs(fit.params[nm] - truth) < 4 * fit.std_errors[nm]
    ols = sp.regress("y ~ u + v1", d).params["u"]
    assert abs(ols - 1.0) > 5 * fit.std_errors["u"]
    r = np.corrcoef(fit.true_values["u"], X[:, 0])[0, 1]
    assert r > np.corrcoef(d["u"], X[:, 0])[0, 1]


def test_rows_labels_and_continuation(reps):
    d = reps.set_index(pd.Index([f"r{i}" for i in range(90)]))
    d.loc["r3", ["w1", "w2"]] = np.nan
    d.loc["r5", "y"] = np.nan
    kw = dict(error={"x": ["w1", "w2"]}, burnin=50, seed=4)
    whole = sp.bayes_measurement_error("y ~ x", d, draws=120, **kw)
    part = sp.bayes_measurement_error("y ~ x", d, draws=100, **kw)
    more = sp.bayes_measurement_error(
        "y ~ x", d, error={"x": ["w1", "w2"]}, draws=20, continue_from=part
    )
    assert whole.n_obs == 88
    assert "r3" not in whole.true_values.index
    assert more.draws.to_numpy() == pytest.approx(whole.draws.to_numpy())


def test_measurement_error_input(reps):
    f = sp.bayes_measurement_error
    with pytest.raises(MethodIncompatibility, match="must be terms"):
        f("y ~ z", reps, error={"w1": 0.1})
    with pytest.raises(MethodIncompatibility, match="transforms"):
        f("y ~ w1 + I(w1**2)", reps, error={"w1": 0.1})
    with pytest.raises(MethodIncompatibility, match="two replicate"):
        f("y ~ x", reps, error={"x": ["w1"]})
    with pytest.raises(MethodIncompatibility, match="must be positive"):
        f("y ~ w1", reps, error={"w1": 0.0})
    with pytest.raises(DataInsufficient, match="do not vary within"):
        f("y ~ x", reps.assign(w2=reps["w1"]), error={"x": ["w1", "w2"]})
    with pytest.raises(MethodIncompatibility, match="0/1 outcome"):
        f("y ~ w1", reps, error={"w1": 0.1}, family="logit")


# -------------------------------------------------------- method comparison


def _pairs(n=30, J=4, seed=23):
    rng = np.random.default_rng(seed)
    v = rng.normal(5, 2, n)
    s = rng.normal(0, 0.5, n)
    e = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 0.8]], size=(n, J))
    rows = np.repeat(np.arange(n), J)
    d = pd.DataFrame({"id": rows, "m1": (v[:, None] + e[:, :, 0]).ravel()})
    d["m2"] = (1 + 0.9 * v[:, None] + s[:, None] + e[:, :, 1]).ravel()
    return d


def test_method_comparison_by_importance_sampling():
    d, n, J = _pairs(), 30, 4
    M = d[["m1", "m2"]].to_numpy().reshape(n, J, 2)
    bar = M.mean(axis=1)
    R = (M - bar[:, None]).reshape(-1, 2)
    A = R.T @ R
    S0, nu0 = np.array([[2.0, 0.5], [0.5, 2.0]]), 5.0

    def log_post(t):
        a, b, mu, ltv, ltw, l1, c, l2 = t
        L = np.array([[np.exp(l1), 0.0], [c, np.exp(l2)]])
        S = L @ L.T
        tv, tw = np.exp([ltv, ltw])
        V = tv * np.outer([1, b], [1, b]) + np.diag([0.0, tw]) + S / J
        ll = stats.multivariate_normal([mu, a + b * mu], V).logpdf(bar).sum()
        Si = np.linalg.inv(S)
        ld = 2 * (l1 + l2)
        ll += -0.5 * n * (J - 1) * ld - 0.5 * np.trace(Si @ A)
        lp = -0.5 * (nu0 + 3) * ld - 0.5 * np.trace(Si @ S0) + 3 * l1 + 2 * l2
        lp += -0.5 * a * a / 25 - 0.5 * (b - 1) ** 2 - 0.5 * (mu - 4) ** 2 / 16
        return ll + lp + log_ig(ltv, 2, 1) + log_ig(ltw, 2, 1)

    start = np.array([0, 1, 5, 1, -1, 0, 0.3, 0])
    th, w = importance(log_post, start, 4000, 2)
    fit = sp.bayes_method_comparison(
        d,
        "m1",
        "m2",
        id="id",
        prior_mean=(0.0, 1.0),
        prior_var=(25.0, 1.0),
        true_prior=(4.0, 16.0),
        variance_prior=(2.0, 1.0),
        sigma_prior=(5, S0),
        draws=8000,
        burnin=500,
        seed=1,
    )
    s1 = np.exp(th[:, 5])
    s2 = np.hypot(th[:, 6], np.exp(th[:, 7]))
    vals = [*th[:, :3].T, np.exp(th[:, 3] / 2), np.exp(th[:, 4] / 2), s1, s2]
    check(fit, list(fit.params.index), vals + [th[:, 6] / s2], w)


def test_agreement_and_no_subject_bias():
    d = _pairs(60, 3, 2)
    fit = sp.bayes_method_comparison(
        d, "m1", "m2", id="id", subject_bias=False, draws=500, burnin=100, seed=1
    )
    assert "sd_subject" not in fit.params.index
    t = fit.agreement([0.0, 10.0])
    p = fit.draws
    assert t["bias"].to_numpy() == pytest.approx(
        [p["intercept"].mean(), (p["intercept"] + 10 * p["slope"]).mean() - 10]
    )
    assert (t["limit_lower"] < t["lower"]).all()


def test_method_comparison_input():
    d = _pairs(10, 2)
    with pytest.raises(DataInsufficient, match="replicate pairs"):
        sp.bayes_method_comparison(d.drop_duplicates("id"), "m1", "m2", id="id")
    with pytest.raises(MethodIncompatibility, match="one column"):
        sp.bayes_method_comparison(d, "m1", "m1", id="id")
    with pytest.raises(DataInsufficient, match="do not vary"):
        e = d.assign(m1=d.groupby("id")["m1"].transform("mean"))
        sp.bayes_method_comparison(e, "m1", "m2", id="id")
