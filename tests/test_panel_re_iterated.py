"""Unbalanced two-way, iterated and ML random effects: brute-force checks."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.panel._ec_operator import ErrorComponents, TwoWayWithin


def _panel(N=14, T=6, seed=0, drop=0.2, st=0.6):
    rng = np.random.default_rng(seed)
    u, t = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    d = pd.DataFrame({"id": u, "t": t, "x": rng.normal(size=N * T) + 0.2 * t})
    d["z"] = rng.normal(size=N)[u]
    d["y"] = (
        1
        + d.x
        + 0.5 * d.z
        + rng.normal(size=N)[u]
        + st * rng.normal(size=T)[t]
        + rng.normal(size=N * T)
    )
    return d[rng.uniform(size=len(d)) >= drop].reset_index(drop=True)


def _dense(d, ru, rl):
    Z = np.eye(d.id.nunique())[pd.factorize(d.id, sort=True)[0]]
    D = np.eye(d.t.nunique())[pd.factorize(d.t, sort=True)[0]]
    return np.eye(len(d)) + ru * Z @ Z.T + rl * D @ D.T, Z, D


@pytest.mark.parametrize("shape", [(14, 6), (5, 12)])
@pytest.mark.parametrize("ratios", [(0.7, 0.3), (0.0, 0.4), (1.3, 0.0)])
def test_operator_equals_the_dense_matrix(shape, ratios):
    d = _panel(*shape)
    V, Z, D = _dense(d, *ratios)
    u, t = (pd.factorize(d[c], sort=True)[0] for c in ("id", "t"))
    ec = ErrorComponents(u, t, *ratios)
    M = np.column_stack([d.x, d.y])
    np.testing.assert_allclose(ec.solve(M), np.linalg.solve(V, M), atol=1e-12)
    assert ec.logdet == pytest.approx(np.linalg.slogdet(V)[1], abs=1e-11)
    half = ec.half(np.eye(len(d)))
    np.testing.assert_allclose(half.T @ half, np.linalg.inv(V), atol=1e-12)
    Vi = np.linalg.inv(V)
    np.testing.assert_allclose(
        ec.traces(), [np.trace(Z.T @ Vi @ Z), np.trace(D.T @ Vi @ D)], rtol=1e-12
    )
    Q = np.eye(len(d)) - np.column_stack([Z, D]) @ np.linalg.pinv(
        np.column_stack([Z, D])
    )
    W = TwoWayWithin(u, t)
    np.testing.assert_allclose(W(M), Q @ M, atol=1e-12)
    assert W.rank == np.linalg.matrix_rank(np.column_stack([Z, D]))


def _fit(d, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sp.panel(d, "y ~ x + z", entity="id", time="t", method="re", **kw)


def _score(d, s, reml):
    """Score of the (restricted) Gaussian likelihood in the components."""
    V, Z, D = _dense(d, s[1] / s[0], s[2] / s[0])
    V = s[0] * V
    X = np.column_stack([np.ones(len(d)), d.x, d.z])
    Vi = np.linalg.inv(V)
    P = Vi - Vi @ X @ np.linalg.solve(X.T @ Vi @ X, X.T @ Vi)
    Py = P @ d.y.to_numpy()
    out = []
    for S in (np.eye(len(d)), Z @ Z.T, D @ D.T):
        quad = Py @ S @ Py
        out.append((quad - np.trace((P if reml else Vi) @ S)) / quad)
    return np.array(out)


def _components(fit):
    mi = fit.model_info
    return np.array([mi["sigma_e"], mi["sigma_u"], mi["sigma_lambda"]]) ** 2


@pytest.mark.parametrize("drop", [0.0, 0.25])
def test_imle_solves_the_likelihood_equations(drop):
    d = _panel(drop=drop, seed=2)
    fit = _fit(d, random_method="imle", effect="twoways")
    s = _components(fit)
    assert (s > 0).all() and fit.model_info["converged"]
    np.testing.assert_allclose(_score(d, s, reml=False), 0.0, atol=1e-9)


def test_iterated_swar_solves_the_reml_equations_when_balanced():
    d = _panel(drop=0.0, seed=2)
    s = _components(_fit(d, random_method="swar", effect="twoways", iterate=True))
    assert (s > 0).all()
    np.testing.assert_allclose(_score(d, s, reml=True), 0.0, atol=1e-9)


def test_iterated_components_reproduce_themselves_on_an_unbalanced_panel():
    """The fixed point: the quadratic forms of the GLS residuals equal their
    expectations at the reported components, by dense matrices."""
    d = _panel(drop=0.25, seed=2)
    fit = _fit(d, random_method="walhus", effect="twoways", iterate=True)
    s = _components(fit)
    V, Z, D = _dense(d, s[1] / s[0], s[2] / s[0])
    X = np.column_stack([np.ones(len(d)), d.x, d.z])
    Vi = np.linalg.inv(V)
    M = np.eye(len(d)) - X @ np.linalg.solve(X.T @ Vi @ X, X.T @ Vi)
    e = M @ d.y.to_numpy()
    np.testing.assert_allclose(e, fit_residuals(d, fit), atol=1e-8)

    def proj(A):
        return A @ np.linalg.pinv(A)

    for F in (np.eye(len(d)) - proj(np.column_stack([Z, D])), proj(Z), proj(D)):
        assert e @ F @ e == pytest.approx(s[0] * np.trace(M.T @ F @ M @ V), rel=1e-9)
    for other in ("amemiya", "swar"):  # same rule here, other start
        np.testing.assert_allclose(
            _components(_fit(d, random_method=other, effect="twoways", iterate=True)),
            s,
            rtol=1e-9,
        )


def fit_residuals(d, fit):
    b = fit.params
    return (d.y - b["Intercept"] - b["x"] * d.x - b["z"] * d.z).to_numpy()


def test_unbalanced_two_way_recovers_the_components():
    """Quadratic unbiased: the mean over draws is the truth."""
    rng = np.random.default_rng(4)
    N, T, reps = 20, 8, 250
    u, t = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    keep = rng.uniform(size=N * T) > 0.25
    x = rng.normal(size=N * T)
    from statspai.panel._re_iterated import twoway_unbalanced_components
    from statspai.panel._re_variants import _split

    idx = pd.MultiIndex.from_arrays([u[keep], t[keep]], names=["id", "t"])
    exog = pd.DataFrame({"const": 1.0, "x": x[keep]}, index=idx)
    got = {m: np.empty((reps, 3)) for m in ("swar", "walhus", "amemiya")}
    for r in range(reps):
        y = (
            x
            + rng.normal(size=N)[u] * np.sqrt(0.8)
            + rng.normal(size=T)[t] * np.sqrt(0.5)
            + rng.normal(size=N * T)
        )
        parts = _split(pd.Series(y[keep], index=idx), exog)
        for m, out in got.items():
            out[r] = twoway_unbalanced_components(parts, m)
    for m, out in got.items():
        z = (out.mean(0) - [1.0, 0.8, 0.5]) / (out.std(0, ddof=1) / np.sqrt(reps))
        assert np.abs(z).max() < 4, m


def test_zero_variance_is_a_boundary_solution_of_imle():
    d = _panel(drop=0.2, seed=1, st=0.0)
    two = _fit(d, random_method="imle", effect="twoways")
    one = _fit(d, random_method="imle")
    if two.model_info["sigma_lambda"] == 0.0:
        assert two.model_info["log_likelihood"] == pytest.approx(
            one.model_info["log_likelihood"], abs=1e-9
        )
        np.testing.assert_allclose(two.params, one.params, rtol=1e-8)
    assert two.model_info["log_likelihood"] >= one.model_info["log_likelihood"] - 1e-9


def test_fixef_dfirst_is_the_dummy_regression():
    d = _panel(drop=0.2)
    fit = sp.panel(d, "y ~ x", entity="id", time="t", method="fe")
    lsdv = sp.regress("y ~ x + C(id)", data=d)
    first = fit.fixef(type="dfirst")["id"]
    assert len(first) == d.id.nunique() - 1 and 0 not in first.index
    for unit, value in first.items():
        assert value == pytest.approx(lsdv.params[f"C(id)[T.{unit}]"], abs=1e-9)


def test_options_are_refused_where_they_mean_nothing():
    d = _panel(drop=0.0)
    with pytest.raises(MethodIncompatibility, match="iterate=True"):
        sp.panel(d, "y ~ x", entity="id", time="t", method="fe", iterate=True)
    with pytest.raises(MethodIncompatibility, match="already the converged"):
        _fit(d, random_method="imle", iterate=True)
    with pytest.raises(MethodIncompatibility, match="one-step"):
        _fit(d, random_method="sa", iterate=True)
