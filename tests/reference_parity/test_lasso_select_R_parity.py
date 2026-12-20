"""sp.lasso_select against R ``glmnet`` / ``cv.glmnet`` (path, K-fold
choice, AIC, BIC) and ``gamlr`` (corrected AIC), on a frozen fixture.

Reference. ``_fixtures/_generate_lasso_select_R.R`` ran glmnet 4.1-10 and
gamlr 1.13-9 under R 4.5.2 and wrote ``_fixtures/lasso_select_R.json`` at
17 significant digits (versions inside). No R runs at test time.

Data. Two designs: ``_fixtures/shrinkage.csv`` (120 rows, 8 predictors;
the Gram solver) and ``_fixtures/lasso_select_wide.csv`` (40 rows, 60
predictors; the residual-update solver). ``_fixtures/lasso_select_folds.csv``
holds the folds that ``seed=`` produces here, written by
``_fixtures/_generate_lasso_select_data.py`` with the documented rule, and
passed to ``cv.glmnet(foldid=)`` on the R side.

What is the same on both sides, with no mapping: the objective
``RSS / (2n) + lambda * sum(|b|)`` on predictors scaled by the divisor-n
standard deviation, the 100-point grid from ``max |x'y| / n`` down to a
thousandth of it, restandardising on every training fold, pooling the
squared errors over observations, and gamlr's corrected AIC with the
intercept counted in the degrees of freedom.

Tolerances.

* The selected grid point and the set of selected variables are compared
  exactly, at the default settings.
* Coefficients, path, residual sum of squares, cross-validated error and
  corrected AIC: 1e-6 relative, the strict budget, at the default settings
  (observed 1.5e-9 on the tall design, 2.3e-7 at the saturated end of the
  wide path, where R's coordinate descent is slowest; ours solves for the
  coefficients on the selected support).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DESIGNS = {
    # name: (file, predictors, n_folds, seed)
    "tall": ("shrinkage.csv", [f"x{j}" for j in range(1, 9)], 6, 42),
    "wide": ("lasso_select_wide.csv", [f"w{j}" for j in range(1, 61)], 5, 7),
}
STRICT = 1e-6


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "lasso_select_R.json").read_text(encoding="utf-8"))


def _data(design):
    return pd.read_csv(FIX / DESIGNS[design][0], float_precision="round_trip")


def _fit(design, method, **kw):
    _, xs, k, seed = DESIGNS[design]
    return sp.lasso_select(
        _data(design), "y", xs, method=method, n_folds=k, seed=seed, verbose=False, **kw
    )


def _index(fit):
    lam = np.asarray(fit.lasso_path["lambdas"])
    return int(np.argmin(np.abs(lam - fit.lasso_path["lambda_best"]))) + 1


def _coef(fit, xs):
    return np.array([fit.coefficients.get(x, 0.0) for x in xs])


def test_fixture_versions(ref):
    assert ref["versions"]["glmnet"] == "4.1.10"
    assert ref["versions"]["gamlr"] == "1.13.9"


@pytest.mark.parametrize("design", list(DESIGNS))
def test_penalty_grid_is_glmnets_and_gamlrs(ref, design):
    r = ref[design]
    ours = np.asarray(_fit(design, "bic").lasso_path["lambdas"])
    np.testing.assert_allclose(ours, r["lambda"], rtol=1e-12)
    np.testing.assert_allclose(ours, r["gamlr_lambda"], rtol=1e-12)
    # glmnet's own sequence under nlambda = 100, lambda.min.ratio = 1e-3
    # is a prefix of it (glmnet stops once the fit stops improving)
    own = r["glmnet_own_lambda"]
    np.testing.assert_allclose(ours[: len(own)], own, rtol=1e-12)


@pytest.mark.parametrize("design", list(DESIGNS))
@pytest.mark.parametrize("method", ["cv", "bic", "aic", "aicc"])
def test_default_settings_select_the_same_model(ref, design, method):
    r = ref[design][method]
    xs = DESIGNS[design][1]
    fit = _fit(design, method)
    assert _index(fit) == r["index"]
    assert fit.lasso_path["lambda_best"] == pytest.approx(r["lambda"], rel=1e-12)
    theirs = np.asarray(r["coef"])
    assert fit.selected == [x for x, b in zip(xs, theirs) if b != 0]
    np.testing.assert_allclose(_coef(fit, xs), theirs, rtol=STRICT)
    assert fit.coefficients["_cons"] == pytest.approx(r["intercept"], rel=STRICT)


@pytest.mark.parametrize("design", list(DESIGNS))
def test_path_and_cross_validated_error_match(ref, design):
    r = ref[design]
    xs = DESIGNS[design][1]
    fit = _fit(design, "cv")
    np.testing.assert_allclose(fit.lasso_path["cv_mse"], r["cvm"], rtol=STRICT)
    hist = pd.DataFrame(fit.history)
    assert list(hist["n_selected"]) == r["df"]
    np.testing.assert_allclose(hist["rss"], r["rss"], rtol=STRICT)
    sd_free = np.column_stack([fit.lasso_path["coef_paths"][x] for x in xs])
    for row, point in zip(r["path_rows"], r["path"]):
        theirs = np.asarray(point["coef"])
        ours = sd_free[row - 1]
        assert list(np.abs(ours) > 0) == list(theirs != 0)
        np.testing.assert_allclose(ours, theirs, rtol=STRICT)


@pytest.mark.parametrize("design", list(DESIGNS))
def test_corrected_aic_is_gamlrs(ref, design):
    """The criterion itself, from the path's own RSS and model size."""
    r = ref[design]
    hist = pd.DataFrame(_fit(design, "aicc").history)
    n = r["n"]
    d = hist["n_selected"].to_numpy() + 1.0
    theirs = np.array([np.nan if v is None else v for v in r["aicc_values"]])
    ok = (n - d - 1 > 0) & np.isfinite(theirs)
    with np.errstate(divide="ignore", invalid="ignore"):
        ours = n * np.log(hist["rss"].to_numpy() / n) + 2 * d * n / (n - d - 1)
    # gamlr's own path is solved to its own tolerance: 1e-6 on a criterion
    # of order 100
    np.testing.assert_allclose(ours[ok], theirs[ok], rtol=STRICT)
    assert ok.sum() >= 35
