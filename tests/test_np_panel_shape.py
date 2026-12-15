"""Nonparametric panel regression, shape constraints, isotonic regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIError


@pytest.fixture(scope="module")
def panel():
    g = np.random.default_rng(0)
    i = np.repeat(np.arange(50), 4)
    u = g.normal(size=50)[i]
    d = pd.DataFrame({"i": i, "x": 0.8 * g.normal(size=200) + 0.6 * u})
    d["y"] = np.sin(1.5 * d.x) + 2 * u + 0.3 * g.normal(size=200)
    d["r"] = np.sin(1.5 * d.x) + g.normal(size=50)[i] + 0.3 * g.normal(size=200)
    return d


def wang_by_iteration(d, y, h, P, fixed):
    """Local linear solution of the likelihood equations, unit by unit, the
    other observations of the unit at their current fit."""
    x, v = d.x.to_numpy(), d[y].to_numpy()
    n = len(x)
    W = norm.pdf((x[:, None] - x) / h) * np.diag(P)
    off = P - np.diag(np.diag(P))
    m = np.full(n, v.mean())
    for _ in range(3000):
        target = (P @ v - off @ m) / np.diag(P)
        new = np.empty(n)
        for k in range(n):
            Z = np.column_stack([np.ones(n), x - x[k]])
            new[k] = np.linalg.solve(Z.T @ (W[k, :, None] * Z), Z.T @ (W[k] * target))[
                0
            ]
        if fixed:
            new += np.mean(v - new)
        if np.abs(new - m).max() < 1e-12:
            return new
        m = new
    raise AssertionError("no convergence")


def test_fixed_and_random_effects_solve_their_equations(panel):
    d = panel.iloc[:48]  # 12 units
    same = (d.i.to_numpy()[:, None] == d.i.to_numpy()).astype(float)
    r = sp.nppanel(d, "y", "x", id="i", method="fe", bandwidth=0.5)
    want = wang_by_iteration(d, "y", 0.5, np.eye(48) - same / 4, True)
    np.testing.assert_allclose(r.fitted, want, atol=1e-9)
    r = sp.nppanel(
        d,
        "y",
        "x",
        id="i",
        method="wang",
        bandwidth=0.5,
        variance_components=(0.5, 0.2),
    )
    P = np.linalg.inv(0.2 * np.eye(48) + 0.5 * same)
    np.testing.assert_allclose(
        r.fitted, wang_by_iteration(d, "y", 0.5, P, False), atol=1e-9
    )


def test_profile_is_partially_linear_in_the_dummies(panel):
    d = panel.iloc[:80].reset_index(drop=True)
    r = sp.nppanel(d, "y", "x", id="i", method="profile", bandwidth=0.5)
    D = pd.get_dummies(d.i, prefix="u", dtype=float)
    D = D.iloc[:, 1:].sub(D.iloc[:, 0], axis=0)  # effects sum to zero
    wide = pd.concat([d, D], axis=1)
    s = sp.semipar(wide, "y", list(D.columns), "x", bandwidth=0.5)
    gap = r.fitted.to_numpy() - s.g
    assert np.ptp(gap) < 1e-8  # equal up to the level


def test_without_effects_all_random_effects_estimators_are_pooled(panel):
    fits = [
        sp.nppanel(
            panel,
            "r",
            "x",
            id="i",
            method=m,
            bandwidth=0.4,
            variance_components=None if m == "pooled" else (0.0, 1.0),
        )
        for m in ("pooled", "re", "wang")
    ]
    np.testing.assert_allclose(fits[1].fitted, fits[0].fitted, atol=1e-10)
    np.testing.assert_allclose(fits[2].fitted, fits[0].fitted, atol=1e-10)


@pytest.mark.parametrize("method", ["fe", "profile"])
def test_fixed_effects_remove_the_confounding(panel, method):
    at = pd.DataFrame({"x": [-0.9, 0.0, 0.9]})
    truth = np.sin(1.5 * at.x)
    r = sp.nppanel(panel, "y", "x", id="i", method=method, bandwidth=0.3)
    c = r.curve(at)
    rise = c.g.iloc[2] - c.g.iloc[0]
    assert rise == pytest.approx(truth.iloc[2] - truth.iloc[0], abs=0.35)
    pooled = sp.nppanel(panel, "y", "x", id="i", method="pooled", bandwidth=0.3)
    assert pooled.curve(at).g.diff().sum() > rise + 1.0
    np.testing.assert_allclose(r.predict(panel), r.fitted, atol=1e-8)
    assert abs((panel.y - r.fitted).mean()) < 1e-10


def test_fixed_effects_ignore_unit_shifts_and_row_order(panel):
    a = sp.nppanel(panel, "y", "x", id="i", bandwidth=0.4)
    moved = panel.assign(y=panel.y + 10.0 * panel.i).sample(frac=1, random_state=1)
    b = sp.nppanel(moved, "y", "x", id="i", bandwidth=0.4)
    gap = b.fitted.sort_index() - a.fitted
    assert np.ptp(gap) < 1e-7
    np.testing.assert_allclose(b.gradient.sort_index(), a.gradient, atol=1e-8)
    np.testing.assert_allclose(b.se.sort_index(), a.se, atol=1e-8)


def test_hausman_test_finds_correlated_effects(panel):
    fe = sp.nppanel(panel, "y", "x", id="i", bandwidth=0.4)
    assert fe.hausman(n_boot=99).pvalue <= 0.02
    ok = sp.nppanel(panel, "r", "x", id="i", bandwidth=0.4)
    assert ok.hausman(n_boot=99).pvalue > 0.05
    with pytest.raises(MethodIncompatibility):
        sp.nppanel(panel, "r", "x", id="i", method="re", bandwidth=0.4).hausman()


def test_unbalanced_panel_and_cross_validation(panel):
    d = panel.drop(index=[0, 1, 2, 9, 30]).copy()  # one unit left with one row
    d.loc[40, "y"] = np.nan
    r = sp.nppanel(d, "y", "x", id="i")
    assert r.nobs == 194 and 0.1 < r.bandwidths["x"] < 3
    again = sp.nppanel(d, "y", "x", id="i")
    assert again.bandwidths["x"] == r.bandwidths["x"]


def test_panel_errors(panel):
    with pytest.raises(StatsPAIError):  # one observation per unit
        sp.nppanel(panel.iloc[::4], "y", "x", id="i", bandwidth=0.4)
    d = panel.assign(c=panel.i * 1.0)
    with pytest.raises(MethodIncompatibility, match="within units"):
        sp.nppanel(d, "y", ["x", "c"], id="i", bandwidth=0.4)
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.nppanel(panel, "y", "x", id="i", method="between")


# -- shape constraints -------------------------------------------------------
@pytest.fixture(scope="module")
def curve():
    g = np.random.default_rng(3)
    d = pd.DataFrame({"x": g.uniform(0, 1, 60)})
    d["y"] = 1 + np.sqrt(d.x) + 0.25 * g.normal(size=60)
    return d


def test_constrained_weights_solve_the_quadratic_program(curve):
    r = sp.npshape(curve, "y", "x", "increasing", bandwidth=0.07, points=25, degree=0)
    x, y, h = curve.x.to_numpy(), curve.y.to_numpy(), 0.07
    pt = np.linspace(x.min(), x.max(), 25)
    k = norm.pdf((pt[:, None] - x) / h)
    A = k / k.sum(axis=1, keepdims=True)
    dk = k * (x - pt[:, None]) / h**2
    D = dk / k.sum(axis=1, keepdims=True)
    D = (D - A * D.sum(axis=1, keepdims=True)) * y
    q = r.weights.to_numpy()
    assert (D @ q).min() > -1e-7 and q.sum() == pytest.approx(60)
    best = minimize(
        lambda w: np.sum((w - 1) ** 2),
        np.ones(60),
        jac=lambda w: 2 * (w - 1),
        constraints=[
            {"type": "ineq", "fun": lambda w: D @ w, "jac": lambda w: D},
            {"type": "eq", "fun": lambda w: w.sum() - 60, "jac": lambda w: np.ones(60)},
        ],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert best.success
    np.testing.assert_allclose(q, best.x, atol=1e-5)
    assert r.distance == pytest.approx(best.fun / 60**2, rel=1e-4)


@pytest.mark.parametrize("adjust", ["weights", "response"])
def test_the_estimate_has_the_shape(curve, adjust):
    r = sp.npshape(
        curve, "y", "x", ["increasing", "concave"], bandwidth=0.1, adjust=adjust
    )
    assert r.n_violated > 0 and r.n_binding > 0
    g = r.curve(points=150)
    assert g.constrained.diff().min() > -1e-6
    assert g.constrained.diff().diff().max() < 1e-6
    assert g.unconstrained.diff().diff().max() > 1e-4  # convex somewhere
    assert np.abs(g.constrained - g.unconstrained).max() < 0.4


def test_a_satisfied_constraint_changes_nothing(curve):
    d = curve.assign(y=3 * curve.x)
    r = sp.npshape(d, "y", "x", "increasing", bandwidth=0.2, n_boot=19)
    assert r.distance == 0 and r.pvalue == 1
    np.testing.assert_array_equal(r.weights, 1.0)
    np.testing.assert_allclose(r.fitted, d.y, atol=1e-10)


def test_bounds_and_the_origin_of_the_outcome(curve):
    r = sp.npshape(curve, "y", "x", None, lower=1.25, upper=1.9, bandwidth=0.08)
    g = r.curve(points=100).constrained
    assert g.min() > 1.25 - 1e-6 and g.max() < 1.9 + 1e-6
    moved = curve.assign(y=curve.y + 50)
    a, b = (
        sp.npshape(v, "y", "x", "increasing", bandwidth=0.08, adjust="response")
        for v in (curve, moved)
    )
    np.testing.assert_allclose(b.fitted - 50, a.fitted, atol=1e-8)


def test_two_regressors_and_the_bootstrap_test():
    g = np.random.default_rng(5)
    d = pd.DataFrame(g.uniform(0, 1, (80, 2)), columns=["k", "l"])
    d["y"] = np.sin(np.pi * d.k) + d.l + 0.2 * g.normal(size=80)
    kw = dict(bandwidth=[0.2, 0.3], n_boot=49, points=60)
    bad = sp.npshape(d, "y", ["k", "l"], {"k": "increasing"}, **kw)
    good = sp.npshape(d, "y", ["k", "l"], {"l": "increasing"}, **kw)
    assert bad.pvalue == pytest.approx(0.02) and good.pvalue > 0.05
    assert (good.curve().se > 0).all()


def test_shape_errors(curve):
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.npshape(curve, "y", "x", "monotone", bandwidth=0.1)
    with pytest.raises(MethodIncompatibility, match="derivative"):
        sp.npshape(curve, "y", "x", "convex", bandwidth=0.3, kernel="epan")
    with pytest.raises(MethodIncompatibility, match="no constraint"):
        sp.npshape(curve, "y", "x", None, bandwidth=0.1)
    with pytest.raises(MethodIncompatibility, match="lower"):
        sp.npshape(curve, "y", "x", None, lower=2, upper=1, bandwidth=0.1)


def test_isotonic_is_the_least_squares_monotone_fit():
    # min-max formula of Barlow et al.: max over s <= i of min over t >= i
    g = np.random.default_rng(6)
    x = np.round(g.uniform(0, 3, 40), 1)  # ties
    y, w = x + g.normal(size=40), g.uniform(0.5, 2, 40)
    d = pd.DataFrame({"x": x, "y": y, "w": w}, index=np.arange(40) + 100)
    v = np.unique(x)
    num = np.array([np.sum((w * y)[x == a]) for a in v])
    den = np.array([np.sum(w[x == a]) for a in v])

    def avg(s, t):
        return num[s : t + 1].sum() / den[s : t + 1].sum()

    k = len(v)
    want = [
        max(min(avg(s, t) for t in range(i, k)) for s in range(i + 1)) for i in range(k)
    ]
    r = sp.isotonic(d, "y", "x", weights="w")
    np.testing.assert_allclose(r.fitted, np.interp(x, v, want), rtol=1e-12)
    down = sp.isotonic(d.assign(y=-d.y), "y", "x", increasing=False, weights="w")
    np.testing.assert_allclose(down.fitted, -r.fitted, rtol=1e-12)
    np.testing.assert_allclose(r.predict(d), r.fitted, rtol=1e-12)
    with pytest.raises(MethodIncompatibility):
        sp.isotonic(d.assign(w=0.0), "y", "x", weights="w")
