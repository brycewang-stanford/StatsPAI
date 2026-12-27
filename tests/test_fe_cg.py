"""Conjugate-gradient residualisation on worker-firm shaped data.

The reference is the exact projection from a dense least-squares fit: the
workers are swept out by their (weighted) means and the firm and year
dummies regressed out with ``numpy.linalg.lstsq``. It shares no code with
the solver.
"""

import importlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import NumericalInstability
from statspai.fast import _fe_cg
from statspai.fast._fe_cg import residualise_cg, suits

WORKERS, FIRMS, YEARS = 3000, 1100, 4


def _panel(kind: str, seed: int = 0) -> pd.DataFrame:
    """Worker-firm-year panel; ``kind`` sets who can move where."""
    rng = np.random.default_rng(seed)
    firm = np.concatenate([np.arange(FIRMS), rng.integers(0, FIRMS, WORKERS - FIRMS)])
    rows = []
    for t in range(YEARS):
        move = rng.uniform(size=WORKERS) < 0.12
        if kind == "random":
            new = rng.integers(0, FIRMS, WORKERS)
        elif kind == "chain":  # firms linked to their neighbours only
            new = np.minimum(firm + 1, FIRMS - 1)
        elif kind == "islands":  # ten labour markets, no moves between them
            new = firm // 110 * 110 + rng.integers(0, 110, WORKERS)
        else:
            raise ValueError(kind)
        firm = np.where(move, new, firm)
        rows.append(pd.DataFrame({"worker": np.arange(WORKERS), "firm": firm, "t": t}))
    d = pd.concat(rows, ignore_index=True)
    n = len(d)
    a, psi = rng.normal(size=WORKERS), rng.normal(size=FIRMS)
    d["x1"] = 0.4 * a[d["worker"]] + 0.3 * psi[d["firm"]] + rng.normal(size=n)
    d["x2"] = 0.2 * d["t"] + rng.normal(size=n)
    fe = a[d["worker"]] + psi[d["firm"]] + 0.1 * d["t"]
    d["y"] = 0.5 * d["x1"] - 0.25 * d["x2"] + fe + rng.normal(size=n)
    d["cnt"] = rng.poisson(np.exp(0.5 + 0.2 * d["x1"] - 0.1 * d["x2"] + 0.3 * fe))
    d["win"] = (d["y"] + rng.logistic(size=n) > 0).astype(int)
    d["w"] = rng.uniform(0.3, 3.0, size=n)
    return d


def _codes(d: pd.DataFrame, cols=("worker", "firm", "t")) -> list:
    return [pd.factorize(d[c])[0].astype(np.int64) for c in cols]


def _exact(X: np.ndarray, codes: list, w=None) -> np.ndarray:
    """Dense projection off the span of all effects."""
    n = X.shape[0]
    w = np.ones(n) if w is None else w
    D = np.hstack([np.eye(c.max() + 1)[c] for c in codes[1:]])
    Z = np.hstack([X, D])
    a = codes[0]
    total = np.zeros((a.max() + 1, Z.shape[1]))
    np.add.at(total, a, w[:, None] * Z)
    size = np.bincount(a, w)
    Z = Z - (total / np.where(size > 0, size, 1.0)[:, None])[a]
    root = np.sqrt(w)[:, None]
    X, D = Z[:, : X.shape[1]], Z[:, X.shape[1] :]
    gram = (root * D).T @ (root * D)
    coef = np.linalg.pinv(gram, rcond=1e-11, hermitian=True) @ (D.T @ (w[:, None] * X))
    return X - D @ coef


@pytest.fixture(scope="module")
def panels():
    return {k: _panel(k) for k in ("random", "chain", "islands")}


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kind", ["random", "chain", "islands"])
def test_matches_the_exact_projection(panels, kind, weighted):
    d = panels[kind]
    codes = _codes(d)
    assert suits(codes)
    w = d["w"].to_numpy() if weighted else None
    X = d[["y", "x1", "x2"]].to_numpy(float)
    R = X.copy(order="F")
    info = residualise_cg(R, codes, w)
    assert info is not None and all(info.converged)
    np.testing.assert_allclose(R, _exact(X, codes, w), atol=2e-10)


def test_two_effects_and_effect_order(panels):
    d = panels["random"]
    codes = _codes(d, ("worker", "firm"))
    X = d[["y", "x1"]].to_numpy(float)
    A, B = X.copy(order="F"), X.copy(order="F")
    assert residualise_cg(A, codes) is not None
    assert residualise_cg(B, codes[::-1]) is not None
    np.testing.assert_allclose(A, _exact(X, codes), atol=2e-10)
    np.testing.assert_allclose(A, B, atol=2e-10)


def test_factorises_when_the_iteration_would_take_too_long(panels, monkeypatch):
    # with no budget the probe always gives up, whatever the graph
    monkeypatch.setattr(_fe_cg, "_PROBE", 25)
    monkeypatch.setattr(_fe_cg, "_CG_BUDGET", 26)
    d = panels["chain"]
    codes = _codes(d)
    X = d[["y", "x1"]].to_numpy(float)
    R, state = X.copy(order="F"), {}
    info = residualise_cg(R, codes, state=state)
    assert info.method == "direct" and state["direct"]
    np.testing.assert_allclose(R, _exact(X, codes), atol=2e-10)
    again = residualise_cg(X.copy(order="F"), codes, state=state)
    assert again.iters == [0, 0]  # the next call factorises at once


def test_zero_weights_are_rows_left_out(panels):
    d = panels["random"]
    rng = np.random.default_rng(5)
    keep = rng.uniform(size=len(d)) > 0.2
    X = d[["y", "x1"]].to_numpy(float)
    R = X.copy(order="F")
    assert residualise_cg(R, _codes(d), keep.astype(float)) is not None
    sub = d[keep]
    want = _exact(X[keep], _codes(sub))
    np.testing.assert_allclose(R[keep], want, atol=2e-10)


def test_free_of_units_and_of_the_other_columns(panels):
    d = panels["random"]
    codes = _codes(d)
    X = d[["y", "x1"]].to_numpy(float)
    base = X.copy(order="F")
    residualise_cg(base, codes)
    alone = X[:, 1:].copy(order="F")
    residualise_cg(alone, codes)
    np.testing.assert_allclose(alone[:, 0], base[:, 1], atol=1e-12)
    moved = np.asfortranarray(1e6 * X)
    residualise_cg(moved, codes)
    np.testing.assert_allclose(moved / 1e6, base, atol=1e-10)
    shifted = np.asfortranarray(X + 1e5)  # constants are in the span
    residualise_cg(shifted, codes)
    np.testing.assert_allclose(shifted, base, atol=1e-9)


def test_well_connected_or_small_data_stay_on_projections():
    rng = np.random.default_rng(1)
    unit, t = np.repeat(np.arange(2000), 10), np.tile(np.arange(10), 2000)
    assert not suits([unit, t])  # panel: the second effect is small
    assert not suits([unit])
    assert not suits([rng.integers(0, 4000, 200_000), rng.integers(0, 1500, 200_000)])
    e, i, y = [z.ravel() for z in np.meshgrid(*map(range, (60, 60, 20)))]
    trade = [e * 60 + i, e * 20 + y, i * 20 + y]  # pair, exporter-, importer-year
    assert not suits(trade)
    X = rng.normal(size=(unit.size, 1))
    assert residualise_cg(X, [unit, t]) is None


def test_non_finite_input_is_left_untouched(panels):
    d = panels["random"]
    X = np.asfortranarray(d[["y", "x1"]].to_numpy(float))
    X[3, 0] = np.nan
    before = X.copy()
    assert residualise_cg(X, _codes(d)) is None
    np.testing.assert_array_equal(X, before)


@pytest.mark.parametrize("weighted", [False, True])
def test_feols_equals_the_dense_regression(panels, weighted):
    d = panels["random"]
    codes = _codes(d)
    w = d["w"].to_numpy() if weighted else None
    fit = sp.feols(
        "y ~ x1 + x2 | worker + firm + t",
        d,
        vcov="iid",
        weights="w" if weighted else None,
        fixef_rm="none",
    )
    assert fit.model_info["fe_kernel"] == "cg"
    assert fit.model_info["fe_solver"] == "conjugate gradients"
    Z = _exact(d[["y", "x1", "x2"]].to_numpy(float), codes, w)
    root = np.ones(len(d)) if w is None else np.sqrt(w)
    want = np.linalg.lstsq(root[:, None] * Z[:, 1:], root * Z[:, 0], rcond=None)[0]
    np.testing.assert_allclose(fit.params[["x1", "x2"]], want, rtol=1e-10)


@pytest.mark.parametrize("vcov", ["iid", "hetero", {"CRV1": "firm"}])
def test_same_fit_as_projections(panels, monkeypatch, vcov):
    d = panels["random"]
    f = "y ~ x1 + x2 | worker + firm + t"
    new = sp.feols(f, d, vcov=vcov)
    monkeypatch.setattr(_fe_cg, "suits", lambda codes: False)
    old = sp.feols(f, d, vcov=vcov)
    assert old.model_info["fe_kernel"] in ("rust", "numpy")
    np.testing.assert_allclose(new.params, old.params, rtol=1e-8)
    np.testing.assert_allclose(new.std_errors, old.std_errors, rtol=1e-8)


@pytest.mark.parametrize("fit", ["poisson", "logit"])
def test_generalised_linear_models_equal_the_dummy_regression(fit):
    # Few enough levels for the maximum-likelihood fit with every dummy in
    # the design, by Newton steps on the full normal equations.
    rng = np.random.default_rng(3)
    unit = np.repeat(np.arange(900), 12)
    group = (unit // 3 + rng.integers(0, 2, unit.size)) % 300  # a ring
    d = pd.DataFrame({"unit": unit, "group": group, "x": rng.normal(size=unit.size)})
    eta = 0.4 * d["x"] + 0.3 * rng.normal(size=900)[unit]
    eta = eta + 0.3 * rng.normal(size=300)[group]
    if fit == "poisson":
        d["y"] = rng.poisson(np.exp(0.5 + eta))
        new = sp.fepois("y ~ x | unit + group", d, vcov="iid")
    else:
        d["y"] = (rng.logistic(size=unit.size) < eta).astype(int)
        new = sp.feglm("y ~ x | unit + group", d, family="logit", vcov="iid")
    assert new.model_info["fe_kernel"] == "cg"

    y = d["y"].to_numpy(float)
    if fit == "logit":  # rows of all-0 or all-1 effects leave the sample
        keep = np.ones(len(d), bool)
        for _ in range(20):
            for c in ("unit", "group"):
                m = d[keep].groupby(c)["y"].agg(["min", "max"])
                ok = m.index[m["min"] < m["max"]]
                keep &= d[c].isin(ok).to_numpy()
        d, y = d[keep], y[keep]
    codes = _codes(d, ("unit", "group"))
    Z = np.column_stack([d["x"]] + [np.eye(c.max() + 1)[c] for c in codes])
    Z = Z[:, :-1]  # one level is redundant
    b = np.zeros(Z.shape[1])
    if fit == "poisson":
        b[1 : codes[0].max() + 2] = np.log(y.mean())
    for _ in range(12):
        e = Z @ b
        mu = np.exp(e) if fit == "poisson" else 1 / (1 + np.exp(-e))
        v = mu if fit == "poisson" else mu * (1 - mu)
        b = b + np.linalg.solve((Z.T * v) @ Z, Z.T @ (y - mu))
    np.testing.assert_allclose(new.params["x"], b[0], rtol=1e-8)


def test_poisson_agrees_with_the_direct_solve(panels, monkeypatch):
    # The projections do not converge on these weights without the compiled
    # kernels, so the reference residualises by the older direct solver.
    from statspai.fast._fe_direct import residualise_codes

    fepois = importlib.import_module("statspai.fast.fepois")

    def exact(arr, codes, counts, weights, **_):
        out, ok = residualise_codes(np.array(arr), codes, weights)
        return out, 1, ok

    d = panels["random"]
    f = "cnt ~ x1 + x2 | worker + firm + t"
    new = sp.fepois(f, d, vcov="iid")
    assert new.model_info["fe_kernel"] == "cg"
    monkeypatch.setattr(fepois, "_weighted_ap_demean", exact)
    old = sp.fepois(f, d, vcov="iid")
    np.testing.assert_allclose(new.params, old.params, rtol=1e-9)
    np.testing.assert_allclose(new.std_errors, old.std_errors, rtol=1e-9)


def test_hdfe_ols_and_demean_use_it(panels):
    d = panels["random"]
    f = "y ~ x1 + x2 | worker + firm + t"
    a = sp.hdfe_ols(f, d)
    b = sp.feols(f, d, vcov="iid")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-10)
    X = d[["y", "x1"]].to_numpy(float)
    fe = d[["worker", "firm", "t"]]
    R, info = sp.fast.demean(X, fe, drop_singletons=False)
    assert info.backend == "cg"
    np.testing.assert_allclose(R, _exact(X, _codes(d)), atol=2e-10)
    # a kernel asked for by name is used
    _, info = sp.fast.demean(X, fe, drop_singletons=False, backend="numpy", max_iter=3)
    assert info.backend == "numpy"


def test_absorbed_regressor_is_still_refused(panels):
    d = panels["random"].copy()
    d["size"] = np.random.default_rng(2).normal(size=FIRMS)[d["firm"]]
    with pytest.raises(NumericalInstability, match="size"):
        sp.fast.feols("y ~ x1 + size | worker + firm + t", data=d)
