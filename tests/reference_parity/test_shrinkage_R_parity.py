"""sp.shrinkage against R ``glmnet`` (ridge, lasso), ``pls::pcr`` (principal
components regression) and ``lm`` (least squares), on a frozen fixture.

Reference. ``_fixtures/_generate_shrinkage_R.R`` ran glmnet 4.1-10 and pls
2.9-0 under R 4.5.2 and wrote ``_fixtures/shrinkage_R.json`` at 17
significant digits (versions inside). No R runs at test time.

Data. ``_fixtures/shrinkage.csv`` (120 rows, eight predictors in different
units, six folds of 20 rows), written by
``_fixtures/_generate_shrinkage_data.py``.

Conventions the numbers depend on.

* The penalty. ``sp.shrinkage`` states it on the residual sum of squares
  with predictors scaled by the divisor-(n - 1) standard deviation; glmnet
  states ``lambda`` on ``RSS / (2n)`` with the divisor-n standard
  deviation and, for the ridge, an outcome scaled to unit variance. The
  exact mapping is in the generator's header. Under it the two solve the
  same problem, which is what the coefficient tests show.
* Cross-validation. ``sp.shrinkage`` holds its penalty fixed across folds
  and restandardises on every training fold. The reference curve is
  glmnet refitted on every training fold at the mapped ``lambda`` of that
  fold, pooled over observations. For the lasso with equal fold sizes
  ``cv.glmnet`` gives the same curve on one lambda sequence, and the
  fixture carries both.
* ``pls::pcr(scale = TRUE)`` rescales within every segment, as here.

Tolerances.

* Ridge, principal components and least squares are closed forms here.
  glmnet reaches the ridge by coordinate descent, run at ``thresh =
  1e-20`` (3e-10 from the closed form; at its default it is 1e-3 away).
  Ridge 1e-8, principal components and least squares 1e-10.
* Lasso: the reported fit is solved to a duality gap of 1e-8 of ``y'y``,
  which leaves the coefficients about 4e-8 from the converged solution.
  They are held to 1e-6 relative, the strict budget.
* Cross-validated errors are second order in the solver error: 1e-9.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
XS = [f"x{j}" for j in range(1, 9)]
COEF_TOL = {"lasso": 1e-6, "ridge": 1e-8}  # see the module docstring


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "shrinkage_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "shrinkage.csv", float_precision="round_trip")


def test_fixture_versions(ref):
    assert ref["versions"]["glmnet"] == "4.1.10"
    assert ref["versions"]["pls"] == "2.9.0"


@pytest.mark.parametrize("method", ["lasso", "ridge"])
def test_penalised_coefficients_match_glmnet(ref, data, method):
    r = ref[method]
    tol = COEF_TOL[method]
    for j, pen in enumerate(r["penalty"]):
        fit = sp.shrinkage(data, "y", XS, method=method, penalty=pen, n_folds=None)
        theirs = np.asarray(r["coef"][j])
        ours = fit.params_original.to_numpy()
        # the same predictors are dropped, exactly
        assert list(ours == 0) == list(theirs == 0)
        np.testing.assert_allclose(ours, theirs, rtol=tol)
        assert fit.intercept_original == pytest.approx(r["intercept"][j], rel=tol)


@pytest.mark.parametrize("method", ["lasso", "ridge"])
def test_cross_validated_error_matches_glmnet_on_the_training_folds(ref, data, method):
    r = ref[method]
    fit = sp.shrinkage(
        data, "y", XS, method=method, penalty=r["penalty"], foldid="fold"
    )
    np.testing.assert_allclose(fit.cv["mspe"], r["cv_mspe"], rtol=1e-9)
    best = int(np.argmin(r["cv_mspe"]))
    assert fit.penalty == r["penalty"][best]
    assert fit.cv_rmspe == pytest.approx(np.sqrt(r["cv_mspe"][best]), rel=1e-9)
    # the reported fit is the full-sample fit at the chosen penalty
    np.testing.assert_allclose(
        fit.params_original.to_numpy(), r["coef"][best], rtol=COEF_TOL[method]
    )


def test_lasso_cross_validation_matches_cv_glmnet(ref, data):
    r = ref["lasso"]
    fit = sp.shrinkage(
        data, "y", XS, method="lasso", penalty=r["penalty"], foldid="fold"
    )
    np.testing.assert_allclose(fit.cv["mspe"], r["cv_glmnet_cvm"], rtol=1e-9)
    # lambda.min is the same grid point (R counts from one)
    chosen = r["penalty"].index(fit.penalty) + 1
    assert chosen == r["cv_glmnet_lambda_min_index"]


def test_principal_components_regression_matches_pls_pcr(ref, data):
    r = ref["pcr"]
    sd = np.asarray(r["sd_x"])
    for a in range(1, 9):
        fit = sp.shrinkage(data, "y", XS, method="pcr", n_components=a, n_folds=None)
        # coef() of a scaled pcr fit is on the standardised predictors,
        # like ``params``; ``params_original`` is in the predictors' units
        np.testing.assert_allclose(
            fit.params.to_numpy(), r["coef_scaled"][a - 1], rtol=1e-10
        )
        np.testing.assert_allclose(
            fit.params_original.to_numpy() * sd, r["coef_scaled"][a - 1], rtol=1e-10
        )
        assert fit.intercept_original == pytest.approx(r["intercept"][a - 1], rel=1e-10)
        np.testing.assert_allclose(fit.predict(data), r["fitted"][a - 1], rtol=1e-10)
    cv = sp.shrinkage(data, "y", XS, method="pcr", foldid="fold")
    np.testing.assert_allclose(cv.cv["mspe"], r["cv_mspe"], rtol=1e-10)
    assert cv.n_components == int(np.argmin(r["cv_mspe"])) + 1


def test_least_squares_matches_lm_and_full_rank_pcr(ref, data):
    fit = sp.shrinkage(data, "y", XS, method="ols", foldid="fold")
    coef = ref["ols"]["coef"]
    assert fit.intercept_original == pytest.approx(coef[0], rel=1e-10)
    np.testing.assert_allclose(fit.params_original.to_numpy(), coef[1:], rtol=1e-10)
    assert fit.rmspe_in == pytest.approx(ref["ols"]["rmse_in"], rel=1e-10)
    # eight components of eight predictors are least squares, so the
    # cross-validated error is the last entry of pcr's curve
    assert fit.cv_rmspe == pytest.approx(np.sqrt(ref["pcr"]["cv_mspe"][-1]), rel=1e-10)
