"""The fast routes of the linear engine agree with the ones they stand for.

Cross-product projections behind a certificate (``core._projection``), factor
levels read from codes (``core._factor_levels``), the block-wise data hash,
and the notes a resampling loop no longer repeats.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core import _projection
from statspai.core._collinear import independent_columns
from statspai.core._factor_levels import C, fast_factor_levels
from statspai.core._projection import TallGram
from statspai.exceptions import ConvergenceWarning, IdentificationFailure


@pytest.fixture
def every_size(monkeypatch):
    """Send designs of any size down the large-design routes."""
    import statspai.iv as iv_pkg
    from statspai.core import _numba_kernels

    iv_mod = inspect.getmodule(sp.ivreg)
    for mod in (_projection, _numba_kernels, iv_pkg, iv_mod):
        monkeypatch.setattr(mod, "_LARGE", 0)


def _design(n=2000, k=12, seed=0):
    r = np.random.default_rng(seed)
    return np.column_stack([np.ones(n), r.normal(size=(n, k - 1))]), r


def _iv_data(n=1500, seed=3):
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 3))
    u = r.normal(size=n)
    g, c = r.integers(0, 20, n), r.integers(0, 40, n)
    d = z @ [0.5, 0.3, 0.2] + 0.6 * u + 0.1 * g + r.normal(size=n)
    x = r.normal(size=n) + 0.2 * z[:, 0]
    y = 1 + 0.7 * d + 0.4 * x + 0.05 * g + u * (1 + 0.3 * np.abs(x))
    out = pd.DataFrame(
        {"y": y, "d": d, "x": x, "g": g, "c": c, "w": r.uniform(1, 3, n)}
    )
    return out.assign(**{f"z{j}": z[:, j] for j in range(3)})


# ── the certified cross-product ─────────────────────────────────────────


def test_tall_gram_reproduces_the_orthogonal_factorisation(every_size):
    X, r = _design()
    M = X @ r.normal(size=(X.shape[1], 2)) + r.normal(size=(len(X), 2))
    t = TallGram.of(X)
    coef, resid = t.fit(M)
    exact = np.linalg.lstsq(X, M, rcond=None)[0]
    np.testing.assert_allclose(coef, exact, rtol=1e-12)
    np.testing.assert_allclose(resid, M - X @ exact, atol=1e-12)
    np.testing.assert_allclose(t.project(M), X @ exact, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(t.inverse() @ (X.T @ X), np.eye(X.shape[1]), atol=1e-11)
    # the factor of the leading columns is the factor of that design
    np.testing.assert_allclose(
        t.leading(5).residualize(M),
        M - X[:, :5] @ np.linalg.lstsq(X[:, :5], M, rcond=None)[0],
        atol=1e-12,
    )


@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-5])
def test_a_nearly_collinear_design_is_left_to_the_orthogonal_route(every_size, gap):
    """At a relative gap of 1e-5 the cross-product has lost ten digits."""
    X, r = _design()
    near = X[:, 1] + X[:, 2] + gap * r.normal(size=len(X))
    assert TallGram.of(np.column_stack([X, near])) is None


def test_rank_decision_does_not_depend_on_the_route():
    """The certificate only ever says "full rank"; what it declines goes to QR."""
    X, r = _design()
    exact = np.column_stack([X, X[:, 1] - 2 * X[:, 2]])
    close = np.column_stack([X, X[:, 1] + 1e-6 * r.normal(size=len(X))])
    labels = [f"v{j}" for j in range(exact.shape[1])]
    assert independent_columns(X, labels[:-1]) == (list(range(X.shape[1])), [])
    kept, omitted = independent_columns(exact, labels)
    assert len(kept) == X.shape[1] and len(omitted) == 1
    assert independent_columns(close, labels) == (list(range(close.shape[1])), [])


def test_an_instrument_the_controls_span_is_refused_on_the_fast_route(every_size):
    """Partialled out it is a rounding residue, which scaling to unit length
    would turn into a fourth instrument."""
    df = _iv_data(600)
    Z = df[["z0", "z1", "z2"]].assign(one=1.0)
    with pytest.raises(IdentificationFailure, match="rank deficient"):
        sp.iv.kleibergen_paap_rk(df[["d"]], Z, exog=["x"], data=df)


@pytest.mark.parametrize("vce", [{}, {"robust": "hc1"}, {"cluster": "c"}])
@pytest.mark.parametrize("method", ["2sls", "liml", "fuller", "gmm"])
def test_iv_is_the_same_on_both_routes(monkeypatch, method, vce):
    df = _iv_data()
    fml = "y ~ x + C(g) + (d ~ z0 + z1 + z2)"
    kw = dict(data=df, method=method, **vce)
    slow = sp.iv(fml, **kw)
    import statspai.iv as iv_pkg

    for mod in (_projection, iv_pkg, inspect.getmodule(sp.ivreg)):
        monkeypatch.setattr(mod, "_LARGE", 0)
    fast = sp.iv(fml, **kw)
    np.testing.assert_allclose(fast.params, slow.params, rtol=1e-9)
    np.testing.assert_allclose(fast.std_errors, slow.std_errors, rtol=1e-10)
    for key, value in slow.diagnostics.items():
        if isinstance(value, float) and "p-value" not in key and np.isfinite(value):
            assert fast.diagnostics[key] == pytest.approx(value, rel=1e-8, abs=1e-10)


def test_liml_is_the_same_on_both_routes(every_size, monkeypatch):
    df = _iv_data()
    fml = "y ~ x + (d ~ z0 + z1 + z2)"
    fast = sp.liml(fml, df, cluster="c")
    monkeypatch.setattr(_projection, "_LARGE", np.inf)
    slow = sp.liml(fml, df, cluster="c")
    np.testing.assert_allclose(fast.params, slow.params, rtol=1e-10)
    np.testing.assert_allclose(fast.std_errors, slow.std_errors, rtol=1e-10)


# ── factor levels ───────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["int", "float", "text", "missing"])
def test_factor_levels_read_from_codes_give_patsys_matrix(kind):
    import patsy

    r = np.random.default_rng(1)
    g = pd.Series(r.integers(0, 7, 6000))
    g = {
        "int": g,
        "float": g / 2,
        "text": g.map(lambda v: f"g{v}"),
        "missing": (g / 2).where(g != 3),
    }[kind]
    data = pd.DataFrame({"g": g, "x": r.normal(size=6000)})
    plain = patsy.dmatrix("x + C(g)", data, return_type="dataframe")
    with fast_factor_levels():
        fast = patsy.dmatrix("x + C(g)", {"C": C, "g": g, "x": data.x})
    assert list(plain.columns) == fast.design_info.column_names
    np.testing.assert_array_equal(np.asarray(plain), np.asarray(fast))


def test_contrasts_survive_the_fast_route():
    r = np.random.default_rng(1)
    df = pd.DataFrame({"g": r.integers(0, 4, 6000), "x": r.normal(size=6000)})
    df["y"] = df.x + df.g + r.normal(size=6000)
    res = sp.regress("y ~ x + C(g, Sum)", data=df)
    dev = np.column_stack(
        [(df.g == j) * 1.0 - (df.g == 3) * 1.0 for j in range(3)]
        + [df.x, np.ones(6000)]
    )
    b = np.linalg.lstsq(dev, df.y.to_numpy(), rcond=None)[0]
    got = [res.params[f"C(g, Sum)[S.{j}]"] for j in range(3)]
    np.testing.assert_allclose(got, b[:3], rtol=1e-10)


def test_data_hash_is_the_hash_of_the_row_major_bytes():
    """Hashing by blocks is an access pattern, not another hash."""
    from statspai.output._lineage import compute_data_hash

    values = np.random.default_rng(0).normal(size=(10_000, 3))
    by_column = pd.DataFrame(np.asfortranarray(values), columns=list("abc"))
    by_row = pd.DataFrame(np.ascontiguousarray(values), columns=list("abc"))
    assert compute_data_hash(by_column) == compute_data_hash(by_row)
    changed = by_column.copy()
    changed.iloc[9_999, 2] += 1e-9
    assert compute_data_hash(changed) != compute_data_hash(by_column)


# ── options ─────────────────────────────────────────────────────────────


def test_small_is_in_both_signatures_and_on_by_default():
    import statspai.iv as iv_pkg

    for fn in (iv_pkg._dispatch, sp.ivreg):
        p = inspect.signature(fn).parameters["small"]
        assert p.default is True
    assert "small" in {a["name"] for a in sp.describe_function("iv")["params"]}
    df = _iv_data(300)
    fml = "y ~ x + (d ~ z0 + z1 + z2)"
    on, off = sp.iv(fml, data=df), sp.iv(fml, data=df, small=False)
    # ivregress: e(rmse)^2 divides by N, with `small` by N - K
    ratio = on.std_errors / off.std_errors
    np.testing.assert_allclose(ratio, np.sqrt(300 / 297), rtol=1e-12)


def test_iterated_gmm_is_a_fixed_point_and_says_when_it_stopped_early():
    df = _iv_data(400)
    fml = "y ~ x + (d ~ z0 + z1 + z2)"
    res = sp.iv(fml, data=df, method="igmm", gmm_tol=1e-13)
    assert res.model_info["gmm_converged"]
    # the weight matrix at the estimate reproduces the estimate
    Z = np.column_stack([np.ones(400), df[["x", "z0", "z1", "z2"]]])
    X = np.column_stack([np.ones(400), df[["x", "d"]]])
    b = res.params[["Intercept", "x", "d"]].to_numpy()
    u = df.y.to_numpy() - X @ b
    S = np.linalg.inv((Z * u[:, None] ** 2).T @ Z)
    G = X.T @ Z
    again = np.linalg.solve(G @ S @ G.T, G @ S @ Z.T @ df.y.to_numpy())
    np.testing.assert_allclose(again, b, rtol=1e-10)
    with pytest.warns(ConvergenceWarning, match="gmm_max_iter"):
        short = sp.iv(fml, data=df, method="igmm", gmm_tol=1e-14, gmm_max_iter=2)
    assert not short.model_info["gmm_converged"]


def test_hc2_dfadjust_warns_when_sampling_weights_have_a_unit():
    """Stata's degrees of freedom grow with the scale of [pw] (33 to 341 for
    weights ten times as large, see the parity test)."""
    r = np.random.default_rng(0)
    df = pd.DataFrame({"y": r.normal(size=60), "x": r.normal(size=60)})
    df["w"] = r.uniform(1, 9, 60)
    df["w1"] = df.w / df.w.mean()
    kw = dict(robust="hc2", dfadjust=True, weights_as="sampling")
    with pytest.warns(UserWarning, match="weights"):
        scaled = sp.regress("y ~ x", df, weights="w", **kw)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        unit = sp.regress("y ~ x", df, weights="w1", **kw)
    assert not [m for m in seen if "degrees of freedom" in str(m.message)]
    a, b = (f.data_info["df_by_coefficient"]["x"] for f in (scaled, unit))
    assert a / b == pytest.approx(df.w.mean(), rel=0.05)


# ── notes of a resampling loop ──────────────────────────────────────────


def _sample_with_holes(name, n=400, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"unit": np.arange(n), "arm": r.integers(0, 2, n)})
    df[name] = np.round(2 * df.arm + r.normal(size=n) * 7, 1)
    df.loc[r.choice(n, 25, replace=False), name] = np.nan
    return df


def _messages(fit, reps):
    sp.reset_spec_counter()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        last = None
        for b in range(reps):
            last = fit(b)
    return [str(m.message) for m in seen], last


def test_a_bootstrap_loop_with_a_reset_index_is_noted_once():
    df = _sample_with_holes("gain_boot")

    def fit(b):
        draw = df.sample(len(df), replace=True, random_state=b)
        return sp.regress("gain_boot ~ arm", data=draw.reset_index(drop=True))

    seen, last = _messages(fit, 40)
    assert sum("dropped for missing" in m for m in seen) == 1
    assert len(seen) == 1
    assert last.model_info["multiplicity"]["specifications_tried"] == 1


def test_recursive_windows_are_one_search_warning():
    r = np.random.default_rng(2)
    df = pd.DataFrame(r.normal(size=(120, 2)), columns=["y_rec", "x"])
    seen, last = _messages(
        lambda b: sp.regress("y_rec ~ x", data=df.iloc[: 60 + b]), 40
    )
    assert sum("distinct specifications" in m for m in seen) <= 1


def test_a_real_specification_search_is_still_warned_about():
    r = np.random.default_rng(2)
    df = pd.DataFrame(r.normal(size=(200, 40)), columns=[f"v{j}" for j in range(40)])
    df["y_hunt"] = r.normal(size=200)
    seen, last = _messages(lambda b: sp.regress(f"y_hunt ~ v{b}", data=df), 40)
    assert last.model_info["multiplicity"]["specifications_tried"] == 40
    assert sum("distinct specifications" in m for m in seen) > 10
    # and other data with missing rows are noted again
    other = [_sample_with_holes("gain_mc", seed=s) for s in range(5)]
    seen, _ = _messages(lambda b: sp.regress("gain_mc ~ arm", data=other[b]), 5)
    assert sum("dropped for missing" in m for m in seen) == 5
