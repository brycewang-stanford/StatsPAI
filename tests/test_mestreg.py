"""``sp.mestreg``: brute-force likelihoods, recovery and edge cases."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)


def _clustered(n_groups=40, size=5, sd=0.7, seed=0, slope=0.0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), size)
    x = rng.normal(size=g.size)
    u = rng.normal(0, sd, n_groups)[g] + x * rng.normal(0, slope, n_groups)[g]
    t = (rng.exponential(size=g.size) / np.exp(-1 + 0.5 * x + u)) ** (1 / 1.3)
    t0 = np.where(np.arange(g.size) % 2 == 0, 0.3 * t, 0.0)
    return pd.DataFrame(
        {"t": np.minimum(t, 5), "d": (t < 5).astype(int), "x": x, "g": g, "t0": t0}
    )


def _rows(d, eta, p, entry):
    """Weibull PH row contributions at linear predictor ``eta``."""
    H = np.exp(eta) * d["t"] ** p
    out = d["d"] * (eta + np.log(p) + (p - 1) * np.log(d["t"])) - H
    return out + (np.exp(eta) * d["t0"] ** p if entry else 0.0)


def _integrate(f, sd):
    val = integrate.quad(
        lambda u: np.exp(f(u)) * stats.norm.pdf(u, 0, sd), -8 * sd, 8 * sd, limit=400
    )[0]
    return np.log(val)


@pytest.mark.parametrize("rule", ["none", "conditional", "marginal"])
def test_likelihood_against_numerical_integration(rule):
    """Group by group with scipy.integrate, for each treatment of entry."""
    d = _clustered(15)
    kw = {} if rule == "none" else {"start": "t0", "truncation": rule}
    fit = sp.mestreg("t ~ x", data=d, event="d", group="g", intpoints=25, **kw)
    b0, b1, ln_p = fit.params
    p, sd = np.exp(ln_p), np.sqrt(fit.variance_components["estimate"].iloc[0])
    total = 0.0
    for _, part in d.groupby("g"):
        eta = b0 + b1 * part["x"]
        total += _integrate(
            lambda u: _rows(part, eta + u, p, rule == "conditional").sum(), sd
        )
        if rule == "marginal":
            total -= _integrate(
                lambda u: -(np.exp(eta + u) * part["t0"] ** p).sum(), sd
            )
    # 1e-9: 25-point quadrature with about five rows a group
    assert fit.model_info["ll"] == pytest.approx(total, rel=1e-9)
    assert fit.model_info["truncation"] == (None if rule == "none" else rule)


def test_laplace_standard_errors_are_the_curvature_of_its_likelihood():
    from statspai.survival._mestreg_core import FrailtyLikelihood

    d = _clustered(30)
    fit = sp.mestreg("t ~ x", data=d, event="d", group="g", intmethod="laplace")
    X = np.column_stack([np.ones(len(d)), d["x"]])
    engine = FrailtyLikelihood(
        "weibull",
        "ph",
        d["t"].to_numpy(),
        d["d"].to_numpy(),
        None,
        np.ones((len(d), 1)),
        np.arange(0, len(d), 5),
        None,
        1,
        "laplace",
    )

    def ll(theta):
        sd = np.array([[np.sqrt(theta[3])]])
        return float(engine.laplace(X @ theta[:2], sd, (theta[2],)).sum())

    at = np.append(fit.params, fit.variance_components["estimate"].iloc[0])
    assert ll(at) == pytest.approx(fit.model_info["ll"], rel=1e-12)
    h, E = 1e-4, np.eye(4)
    H = np.array(
        [
            [
                ll(at + h * (a + b))
                - ll(at + h * (a - b))
                - ll(at - h * (a - b))
                + ll(at - h * (a + b))
                for b in E
            ]
            for a in E
        ]
    ) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    ours = np.append(fit.std_errors, fit.variance_components["se"].iloc[0])
    # 1e-5: error of the second differences
    np.testing.assert_allclose(ours, se, rtol=1e-5)


def test_recovers_a_random_slope_model():
    d = _clustered(150, 8, sd=0.7, seed=3, slope=0.5)
    fit = sp.mestreg("t ~ x", data=d, event="d", group="g", x_random=["x"])
    est = pd.concat([fit.params, fit.variance_components["estimate"]])
    se = pd.concat([fit.std_errors, fit.variance_components["se"]])
    truth = {
        "_cons": -1.0,
        "x": 0.5,
        "ln_p": np.log(1.3),
        "var(x[g])": 0.25,
        "var(_cons[g])": 0.49,
        "cov(x[g],_cons[g])": 0.0,
    }
    assert set(est.index) == set(truth)
    for name, value in truth.items():
        assert abs(est[name] - value) < 4 * se[name], name
        assert se[name] < 0.2, name


def test_nested_likelihood_against_numerical_integration():
    """A double integral by scipy for each outer group."""
    rng = np.random.default_rng(5)
    d = _clustered(24, 5, seed=6).assign(h=lambda f: f["g"] // 4)
    d["t"] *= np.exp(rng.normal(0, 0.8, 6))[d["h"]]
    fit = sp.mestreg("t ~ x", data=d, event="d", group=["h", "g"], intpoints=21)
    b0, b1, ln_p = fit.params
    p = np.exp(ln_p)
    s_h, s_g = np.sqrt(fit.variance_components["estimate"])
    assert min(s_h, s_g) > 0.2
    grid, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    total = 0.0
    for _, outer in d.groupby("h"):
        at = np.ones_like(grid)
        for _, part in outer.groupby("g"):
            eta = (b0 + b1 * part["x"]).to_numpy()[:, None, None]
            t, e = part["t"].to_numpy(), part["d"].to_numpy()
            lin = eta + s_h * grid[:, None] + s_g * grid[None, :]
            H = np.exp(lin) * (t**p)[:, None, None]
            rows = (
                e[:, None, None]
                * (lin + np.log(p) + (p - 1) * np.log(t)[:, None, None])
                - H
            )
            at = at * (np.exp(rows.sum(axis=0)) @ w)
        total += np.log(at @ w)
    # 1e-7: 60 fixed nodes for a narrow integrand
    assert fit.model_info["ll"] == pytest.approx(total, rel=1e-7)
    assert fit.model_info["n_groups"] == 24
    assert fit.model_info["n_groups_outer"] == 6


def test_zero_variance_is_reported():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 6)
    # negatively correlated durations within groups: the variance is zero
    e = np.tile(stats.expon.ppf((np.arange(6) + 0.5) / 6), 30)
    d = pd.DataFrame({"t": e, "x": rng.normal(size=180), "g": g, "d": 1})
    with pytest.warns(ConvergenceWarning, match="boundary"):
        fit = sp.mestreg("t ~ x", data=d, event="d", group="g")
    plain = sp.survreg("t ~ x", data=d, event="d", metric="ph")
    np.testing.assert_allclose(fit.params, plain.params, rtol=1e-4)
    assert fit.model_info["boundary"]
    assert fit.variance_components["estimate"].iloc[0] < 1e-5


def test_predictions():
    d = _clustered(40)
    fit = sp.mestreg("t ~ x", data=d, event="d", group="g", intpoints=15)
    new = pd.DataFrame({"x": [0.2, 0.2], "g": [d["g"].iloc[0], -99]})
    plain = fit.predict(new, what="xb")
    with_re = fit.predict(new, what="xb", include_re=True)
    u0 = fit.random_effects["_cons"].iloc[0]
    assert with_re.iloc[0] - plain.iloc[0] == pytest.approx(u0, abs=1e-12)
    assert with_re.iloc[1] == plain.iloc[1]  # an unseen group
    # the marginal survivor function averages over the random effect
    sd, p = np.sqrt(fit.variance_components["estimate"].iloc[0]), np.exp(
        fit.params["ln_p"]
    )
    want = integrate.quad(
        lambda u: np.exp(-np.exp(plain.iloc[0] + u) * 2.0**p)
        * stats.norm.pdf(u, 0, sd),
        -8 * sd,
        8 * sd,
    )[0]
    got = fit.predict(new, what="survival", times=[2.0], marginal=True).iloc[0, 0]
    assert got == pytest.approx(want, rel=1e-8)


def test_repeated_index_labels():
    d = _clustered(20)
    twice = d.set_axis(np.arange(len(d)) // 2)
    a = sp.mestreg("t ~ x", data=d, event="d", group="g")
    b = sp.mestreg("t ~ x", data=twice, event="d", group="g")
    np.testing.assert_array_equal(a.params, b.params)
    assert b.predict().index.equals(twice.index)


def test_row_order_and_index_do_not_matter():
    d = _clustered(30)
    a = sp.mestreg("t ~ x", data=d, event="d", group="g")
    mixed = d.sample(frac=1, random_state=1)
    mixed.index = [f"r{i}" for i in range(len(d))]
    mixed.loc["r3", "x"] = np.nan
    d2 = mixed.dropna().sort_values("g", kind="stable")
    b = sp.mestreg("t ~ x", data=mixed, event="d", group="g")
    c = sp.mestreg("t ~ x", data=d2, event="d", group="g")
    assert b.data_info["nobs"] == len(d) - 1
    np.testing.assert_allclose(b.params, c.params, rtol=1e-8)
    assert a.data_info["nobs"] == len(d)
    assert b.predict().index.tolist() == [i for i in mixed.index if i != "r3"]


def test_split_records_are_flagged():
    d = _clustered(20)
    cut = 0.4 * d["t"]
    first = d.assign(t=cut, d=0, t0=0.0)
    second = d.assign(t0=cut)
    long = pd.concat([first, second], ignore_index=True)
    with warnings.catch_warnings():
        # the wrong likelihood need not have a maximum either
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.warns(AssumptionWarning, match="split into several records"):
            sp.mestreg("t ~ x", data=long, event="d", group="g", start="t0", maxiter=3)
    whole = sp.mestreg("t ~ x", data=d, event="d", group="g")
    split = sp.mestreg(
        "t ~ x", data=long, event="d", group="g", start="t0", truncation="conditional"
    )
    np.testing.assert_allclose(split.params, whole.params, rtol=1e-7)
    np.testing.assert_allclose(split.std_errors, whole.std_errors, rtol=1e-6)


def test_errors():
    d = _clustered(10)
    run = {"data": d, "event": "d", "group": "g"}
    with pytest.raises(MethodIncompatibility, match="not available|must be"):
        sp.mestreg("t ~ x", dist="ggamma", **run)
    with pytest.raises(MethodIncompatibility):
        sp.mestreg("t ~ x", dist="lognormal", metric="ph", **run)
    with pytest.raises(MethodIncompatibility, match="truncation"):
        sp.mestreg("t ~ x", truncation="none", **run)
    with pytest.raises(ColumnNotFound):
        sp.mestreg("t ~ x", data=d, event="d", group="hospital")
    with pytest.raises(DataInsufficient, match="several groups"):
        sp.mestreg("t ~ x", data=d.assign(g=1), event="d", group="g")
    with pytest.raises(MethodIncompatibility, match="start < duration"):
        sp.mestreg("t ~ x", start="t0", data=d.assign(t0=9.0), event="d", group="g")
