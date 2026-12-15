"""sp.mkspline(bspline=True), sp.orthpoly, sp.orthog: identities and edge
cases. Equality with Stata 18 is in
``tests/reference_parity/test_spline_basis_parity.py``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.gamma(2, 2, 150), "z": rng.normal(size=150)})
    d["w"] = rng.integers(1, 4, 150)
    d["y"] = np.log1p(d.x) + rng.normal(0, 0.2, 150)
    return d


# ---- B-splines -------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2, 3])
def test_bspline_spans_the_piecewise_polynomials(data, order):
    """Same space as 1, x, ..., x^order, (x - k)_+^order."""
    b = sp.mkspline(data, "x", knots=[2, 6], order=order, bspline=True)
    assert b.shape[1] == 2 + order + 1
    np.testing.assert_allclose(b.sum(axis=1), 1.0, rtol=1e-12)
    x = data.x.to_numpy()
    cols = [x**j for j in range(order + 1)]
    cols += [np.maximum(x - k, 0.0) ** order for k in (2, 6)]
    T = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(b.to_numpy(), T, rcond=None)
    np.testing.assert_allclose(b.to_numpy() @ coef, T, atol=1e-9 * np.abs(T).max())


def test_bspline_basis_on_new_data(data):
    b = sp.mkspline(data, "x", nknots=3, bspline=True)
    new = data.iloc[[3, 50, 99]]
    again = sp.mkspline(
        new, "x", knots=b.attrs["knots"], limits=b.attrs["limits"], bspline=True
    )
    np.testing.assert_allclose(again, b.iloc[[3, 50, 99]], atol=1e-14)
    assert again.index.equals(new.index)


def test_bspline_missing_values_and_default_knot(data):
    d = data[["x"]].copy()
    d.iloc[4] = np.nan
    b = sp.mkspline(d, "x", bspline=True, nknots=1)
    assert b.iloc[4].isna().all() and b.drop(index=4).notna().all(axis=None)
    np.testing.assert_allclose(b.attrs["knots"], [d.x.median()])


@pytest.mark.parametrize(
    "options, match",
    [
        ({"order": 4}, "order"),
        ({"cubic": True}, "cubic"),
        ({"bsepsilon": -1}, "bsepsilon"),
        ({"knots": [5, 2]}, "increase strictly"),
        ({"knots": [1e6]}, "increase strictly"),
        ({"knots": [2], "n": 3}, "either"),
        ({"knots": [2], "limits": (3, 1)}, "limits"),
        ({"knots": [2], "limits": (1.5, 3)}, "boundary knots"),
    ],
)
def test_bspline_bad_options(data, options, match):
    with pytest.raises(MethodIncompatibility, match=match):
        sp.mkspline(data, "x", bspline=True, **options)


def test_other_bases_are_unchanged_by_the_new_options(data):
    a = sp.mkspline(data, "x", knots=[2, 6])
    want = np.column_stack(
        [np.minimum(data.x, 2), np.clip(data.x, 2, 6) - 2, np.maximum(data.x, 6) - 6]
    )
    np.testing.assert_allclose(a, want, atol=1e-12)


# ---- orthogonal polynomials ------------------------------------------------
@pytest.mark.parametrize("weights", [None, "w"])
def test_orthpoly_gram_matrix_and_coefficients(data, weights):
    q = sp.orthpoly(data, "x", 5, weights=weights)
    w = np.ones(150) if weights is None else data.w.to_numpy(float)
    Q = np.column_stack([q, np.ones(150)])
    gram = Q.T @ (Q * w[:, None]) / w.sum()
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-12)
    P = q.attrs["poly"].to_numpy()
    X = np.column_stack([data.x**j for j in range(1, 6)] + [np.ones(150)])
    np.testing.assert_allclose(X @ P.T, Q, atol=1e-8)
    assert (np.diag(P) > 0).all()
    # coefficients on the orthogonal polynomials map to those on the powers
    b = np.linalg.lstsq(Q, data.y, rcond=None)[0]
    np.testing.assert_allclose(X @ (b @ P), Q @ b, atol=1e-8)


def test_orthpoly_keeps_orthogonality_where_powers_are_collinear():
    d = pd.DataFrame({"year": np.arange(1960.0, 2021.0)})
    q = sp.orthpoly(d, "year", 12)
    np.testing.assert_allclose(q.T @ q / 61, np.eye(12), atol=1e-11)


def test_orthog_is_gram_schmidt(data):
    q = sp.orthog(data, ["x", "z", "y"], weights="w")
    w = data.w / data.w.sum()
    Q = q.to_numpy()
    np.testing.assert_allclose(Q.T @ (Q * w.to_numpy()[:, None]), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(w @ Q, 0.0, atol=1e-12)
    R = q.attrs["R"].to_numpy()
    X = np.column_stack([data[["x", "z", "y"]], np.ones(150)])
    np.testing.assert_allclose(np.column_stack([Q, np.ones(150)]) @ R, X, atol=1e-12)


def test_orthpoly_missing_values_and_errors(data):
    d = data.copy()
    d.index = d.index + 7
    d.loc[9, "x"] = np.nan
    q = sp.orthpoly(d, "x", 2, prefix="p")
    assert q.columns.tolist() == ["p1", "p2"] and q.index.equals(d.index)
    assert q.loc[9].isna().all()
    np.testing.assert_allclose(
        q.drop(index=9), sp.orthpoly(d.drop(index=9), "x", 2), rtol=1e-14
    )
    with pytest.raises(DataInsufficient, match="distinct"):
        sp.orthpoly(pd.DataFrame({"x": [1, 2, 2, 1]}), "x", 2)
    with pytest.raises(MethodIncompatibility, match="degree"):
        sp.orthpoly(d, "x", 0)
    with pytest.raises(MethodIncompatibility, match="linear combinations"):
        sp.orthog(d.assign(v=2 * d.x - d.z + 1), ["x", "z", "v"])
    with pytest.raises(MethodIncompatibility, match="not numeric"):
        sp.orthog(d.assign(v="a"), ["x", "v"])
    with pytest.raises(MethodIncompatibility, match="once"):
        sp.orthog(d, ["x", "x"])
