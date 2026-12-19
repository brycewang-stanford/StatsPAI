"""sp.pls against R ``pls::plsr`` and sp.cv_error against R ``boot::cv.glm``,
on frozen fixtures.

Reference. ``_fixtures/_generate_pls_cv_error_R.R`` ran pls 2.9-0 and boot
1.3-32 under R 4.5.2 and wrote ``_fixtures/pls_cv_error_R.json`` at 17
significant digits (versions inside). No R runs at test time.

Data. ``_fixtures/pls_plsr.csv`` (60 rows, five predictors, a fold column)
and ``_fixtures/cv_error_cvglm.csv`` (97 rows, one numeric and one factor
regressor), written by ``_fixtures/_generate_pls_cv_error_data.py``; both
sides read the same bytes.

Tolerance. PLS1 and least-squares cross-validation are closed forms of the
same cross-products on both sides: 1e-9 relative (observed about 1e-13).

Conventions the numbers depend on.

* ``coef()`` of a ``plsr(scale = TRUE)`` fit is on the standardised
  predictors; ``sp.pls`` reports coefficients in the predictors' own units.
  The test multiplies ours by the sample standard deviations (``n - 1``).
* ``RMSEP`` for zero components is the leave-one-out value in R whatever
  the segments; ``sp.pls`` uses the given folds. The two coincide under
  leave-one-out, where the row is compared; otherwise rows 1.. are.
* ``method = "simpls"`` gives the same PLS1 fit under a different
  normalisation of the components, so only its fit is compared.
* ``cv.glm(K =)`` draws folds from R's generator. The fixture records the
  assignment (``set.seed(s); sample(rep(1:K, ceiling(n / K)), n)``) and the
  test passes it through ``foldid=``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
TOL = 1e-9  # closed forms of the same cross-products; observed ~1e-13
XS = list("abcde")


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "pls_cv_error_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pls_data():
    return pd.read_csv(FIX / "pls_plsr.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def cv_data():
    return pd.read_csv(FIX / "cv_error_cvglm.csv", float_precision="round_trip")


def test_fixture_versions(ref):
    assert ref["versions"]["pls"] == "2.9.0"
    assert ref["versions"]["boot"] == "1.3.32"


# ---------------------------------------------------------------- pls
PLS_CASES = [
    # key in the fixture, sp.pls keyword arguments
    ("scaled_given_folds", {"foldid": "fold"}),
    ("scaled_nipals", {}),
    ("scaled_simpls", {}),
    ("unscaled_consecutive", {"scale": False, "n_folds": 6}),
    ("scaled_loo", {"n_folds": 60}),
    ("unscaled_loo", {"scale": False, "n_folds": 60}),
]


@pytest.mark.parametrize("key, kw", PLS_CASES)
def test_pls_matches_plsr(ref, pls_data, key, kw):
    r = ref["pls"][key]
    k = r["ncomp"]
    res = sp.pls(pls_data, "y", XS, k, **kw)
    sd = np.asarray(r["sd_x"]) if r["scale"] else np.ones(len(XS))
    for a in range(1, k + 1):
        np.testing.assert_allclose(
            res.coefficients[f"{a} comps"].to_numpy() * sd,
            r["coef"][a - 1],
            rtol=TOL,
        )
        np.testing.assert_allclose(
            res.predict(pls_data, n_components=a), r["fitted"][a - 1], rtol=TOL
        )
    np.testing.assert_allclose(res.intercept.to_numpy(), r["intercept"], rtol=TOL)
    np.testing.assert_allclose(res.explained["x_var"], r["explvar"], rtol=TOL)
    np.testing.assert_allclose(res.explained["y_cumulative"], r["r2_train"], rtol=TOL)
    if "scores" in r:
        np.testing.assert_allclose(
            res.x_weights.to_numpy(), np.column_stack(r["loading_weights"]), rtol=TOL
        )
        np.testing.assert_allclose(
            res.x_loadings.to_numpy(), np.column_stack(r["loadings"]), rtol=TOL
        )
        np.testing.assert_allclose(res.y_loadings.to_numpy(), r["yloadings"], rtol=TOL)
        # scores are sums of products of centred data: an absolute floor
        # of 1e-12 covers the entries near zero
        np.testing.assert_allclose(
            res.scores.to_numpy(), np.column_stack(r["scores"]), rtol=TOL, atol=1e-12
        )
    if "rmsep_cv" in r:
        ours = res.cv["RMSEP"].to_numpy()
        np.testing.assert_allclose(ours[1:], r["rmsep_cv"][1:], rtol=TOL)
        if key.endswith("_loo"):
            # zero components: R always reports leave-one-out, which is
            # what the folds are here
            assert ours[0] == pytest.approx(r["rmsep_cv"][0], rel=TOL)


def test_pls_with_all_components_is_least_squares(ref, pls_data):
    res = sp.pls(pls_data, "y", XS, 5)
    ols = ref["pls"]["ols_coef"]  # coef(lm(y ~ a + b + c + d + e))
    assert float(res.intercept.iloc[-1]) == pytest.approx(ols[0], rel=1e-8)
    # the fifth component carries almost no covariance: 1e-8 leaves room
    # for the conditioning of the last deflation step
    np.testing.assert_allclose(
        res.coefficients["5 comps"].to_numpy(), ols[1:], rtol=1e-8
    )


def test_pls_out_of_sample_prediction_matches_predict_mvr(ref, pls_data):
    res = sp.pls(pls_data.iloc[:40], "y", XS, 3)
    new = pls_data.iloc[40:]
    for a in (1, 2, 3):
        np.testing.assert_allclose(
            res.predict(new, n_components=a),
            ref["pls"]["predict_41_60"][a - 1],
            rtol=TOL,
        )


# ---------------------------------------------------------------- cv_error
LOO_CASES = [
    ("loo_linear", "y ~ x"),
    ("loo_poly2_factor", "y ~ poly(x, 2) + C(g)"),
    ("loo_raw_poly3", "y ~ x + I(x**2) + I(x**3)"),
    ("loo_interaction", "y ~ x * C(g)"),
]


@pytest.mark.parametrize("key, formula", LOO_CASES)
def test_cv_error_leave_one_out_matches_cv_glm(ref, cv_data, key, formula):
    out = sp.cv_error(formula, cv_data)
    raw, adjusted = ref["cv_error"][key]["delta"]
    assert out.mse == pytest.approx(raw, rel=TOL)
    assert out.mse_adjusted == pytest.approx(adjusted, rel=TOL)
    assert out.n_folds == ref["cv_error"]["n"]


KFOLD_CASES = [
    ("k5_poly2_factor", "y ~ poly(x, 2) + C(g)"),
    ("k10_linear", "y ~ x"),
    ("k4_factor", "y ~ x + C(g)"),
]


@pytest.mark.parametrize("key, formula", KFOLD_CASES)
def test_cv_error_k_fold_matches_cv_glm(ref, cv_data, key, formula):
    r = ref["cv_error"][key]
    out = sp.cv_error(formula, cv_data, foldid=r["fold"])
    raw, adjusted = r["delta"]
    assert out.mse == pytest.approx(raw, rel=TOL)
    assert out.mse_adjusted == pytest.approx(adjusted, rel=TOL)
    assert out.n_folds == r["K"]


def test_cv_error_explicit_leave_one_out_equals_the_hat_matrix_shortcut(cv_data):
    # identity: refitting n times gives the hat-matrix value
    fast = sp.cv_error("y ~ x + C(g)", cv_data)
    slow = sp.cv_error("y ~ x + C(g)", cv_data, foldid=np.arange(len(cv_data)))
    assert slow.mse == pytest.approx(fast.mse, rel=1e-10)
    assert slow.mse_adjusted == pytest.approx(fast.mse_adjusted, rel=1e-10)
