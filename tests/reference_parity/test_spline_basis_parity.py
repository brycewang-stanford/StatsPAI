"""sp.mkspline(bspline=True), sp.orthpoly and sp.orthog against Stata 18
``makespline bspline``, ``orthpoly`` and ``orthog`` on the same bytes.

Fixture: ``_generate_smooth_basis_Stata.do`` on ``smooth_basis_data.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "smooth_basis_data.csv")


@pytest.fixture(scope="module")
def stata():
    s = pd.read_csv(
        FIX / "smooth_basis_stata.csv", na_values=".", skipinitialspace=True
    )
    return {
        k: g.pivot(index="row", columns="name", values="value").to_numpy()
        for k, g in s.groupby("case")
    }


# ---- makespline bspline ----------------------------------------------------
@pytest.mark.parametrize(
    "case, options",
    [
        (4, {"nknots": 3}),  # knots by Stata's percentile definition
        (5, {"nknots": 5, "order": 1}),
        (6, {"knots": [5], "bsepsilon": 0.05}),
        (7, {"nknots": 2, "order": 2}),
    ],
)
def test_bspline_basis_and_knots_equal_makespline(data, stata, case, options):
    basis = sp.mkspline(data, "x", bspline=True, **options)
    np.testing.assert_allclose(basis[:10], stata[f"basis{case}"], atol=1e-14)
    np.testing.assert_allclose(
        basis.attrs["knots"], stata[f"knots{case}"].ravel(), rtol=1e-14
    )


def test_knotslist_basis_and_regression_equal_makespline(data, stata):
    """makespline bspline, knotslist(2 6 12): seven columns, and regress on
    all but the sixth (the columns sum to one)."""
    basis = sp.mkspline(data, "x", knots=[2, 6, 12], bspline=True, prefix="b")
    assert basis.shape == (120, 7)
    np.testing.assert_allclose(basis[:10], stata["basis1"], atol=1e-14)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-14)
    six = [c for c in basis if c != "b6"]
    fit = sp.regress("y ~ " + " + ".join(six), pd.concat([data, basis], axis=1))
    got = np.vstack([fit.params, fit.std_errors])[:, np.r_[1:7, 0]]
    # Stata omits the sixth column as collinear and lists the constant last
    want = np.delete(stata["reg"], 5, axis=1)
    np.testing.assert_allclose(got, want, rtol=1e-10)


# ---- orthpoly / orthog -----------------------------------------------------
@pytest.mark.parametrize("degree, weights, key", [(4, None, "op"), (3, "w", "opw")])
def test_orthpoly_equals_stata(data, stata, degree, weights, key):
    q = sp.orthpoly(data, "x", degree, weights=weights)
    np.testing.assert_allclose(q[:10], stata[key], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(q.attrs["poly"], stata[key + "P"], atol=1e-12)


def test_orthog_equals_stata(data, stata):
    q = sp.orthog(data, ["x", "z", "y"])
    np.testing.assert_allclose(q[:10], stata["og"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(q.attrs["R"], stata["ogR"], atol=1e-12)
