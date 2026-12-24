"""Reference parity: ``sp.rlassologit`` vs R ``hdm::rlassologit`` / ``glmnet``.

``hdm::rlassologit`` is the logistic rigorous (post-)Lasso; its penalized
fit is ``glmnet(family="binomial", alpha=1, lambda=λ, standardize=TRUE)``
at a single data-driven ``λ``.  StatsPAI reproduces glmnet's binomial
lasso at that ``λ`` directly (IRLS + weighted coordinate descent).

Tolerance discipline
--------------------
- the selected support matches exactly;
- ``post=True`` (default) is an unpenalised logistic refit on the selected
  set and matches ``hdm`` to 1e-7 relative;
- ``post=False`` is the penalised fit. ``hdm`` calls glmnet at its default
  ``thresh = 1e-7``, which stops 1e-6 (centred design) to 6e-5 (columns
  with nonzero means, no intercept) short of the minimum. The same glmnet
  fit at ``thresh = 1e-14`` is ours to 1e-7.

Fixture lifecycle: ``_generate_rlassologit.R`` writes the data and the
hdm/glmnet reference; re-run only on contract change.

References
----------
- Chernozhukov, V., Hansen, C. and Spindler, M. (2016). "hdm:
  High-Dimensional Metrics." *The R Journal*, 8(2), 185-199.
  [@chernozhukov2016hdm]
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.rlasso._logit import _glmnet_logit_lasso

_FIXTURE_DIR = pathlib.Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def R():
    with open(_FIXTURE_DIR / "rlassologit_R.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def data():
    df = pd.read_csv(_FIXTURE_DIR / "rlassologit_data.csv")
    y = df["y"].values
    X = df.drop(columns=["y"]).values
    cols = list(df.drop(columns=["y"]).columns)
    return X, y, cols


def test_glmnet_engine_matches_R(data, R):
    """Exact support, coefficients to glmnet's default stopping rule."""
    X, y, _ = data
    exp = R["glmnet_post"]
    beta, a0 = _glmnet_logit_lasso(X, y, exp["lambda"], intercept=True)
    sel = (np.where(np.abs(beta) > 1e-8)[0] + 1).tolist()
    assert sel == exp["sel"]
    np.testing.assert_allclose(beta, exp["beta"], atol=2e-6)
    np.testing.assert_allclose(a0, exp["a0"], atol=2e-6)


@pytest.mark.parametrize(
    "key,kwargs,btol",
    [
        ("rlassologit_post_int", dict(post=True, intercept=True), 1e-8),
        ("rlassologit_lasso_int", dict(post=False, intercept=True), 2e-6),
        ("rlassologit_post_noint", dict(post=True, intercept=False), 1e-8),
    ],
)
def test_rlassologit_matches_hdm(data, R, key, kwargs, btol):
    X, y, cols = data
    exp = R[key]
    fit = sp.rlassologit(X, y, colnames=cols, **kwargs)
    # exact support — the crux for post-Lasso correctness
    assert np.array_equal(fit.index, np.array(exp["index"], dtype=bool))
    assert fit.n_selected == exp["n_selected"]
    np.testing.assert_allclose(fit.beta, exp["beta"], atol=btol)
    np.testing.assert_allclose(fit.lambda0, exp["lambda0"], rtol=1e-8)
    np.testing.assert_allclose(fit.residuals, exp["residuals"], atol=btol)
    if exp["intercept"] is not None:
        np.testing.assert_allclose(fit.intercept, exp["intercept"], atol=btol)


def test_rlassologit_predict_matches_hdm(data, R):
    X, y, cols = data
    fit = sp.rlassologit(X, y, post=True, colnames=cols)
    np.testing.assert_allclose(
        fit.predict(X, type="response")[:10], R["predict_first10_response"], atol=1e-8
    )
    np.testing.assert_allclose(
        fit.predict(X, type="link")[:10], R["predict_first10_link"], atol=1e-8
    )


@pytest.mark.parametrize("key", ["int", "noint", "shifted_int", "shifted_noint"])
def test_penalised_fit_is_glmnet_at_a_tight_threshold(data, R, key):
    """``thresh = 1e-14`` closes the gap left by glmnet's default 1e-7, and
    our coefficients satisfy the first-order conditions at least as well."""
    X, y, _ = data
    if key.startswith("shifted"):
        X = X + np.array(R["shift"])
    fit = sp.rlassologit(X, y, post=False, intercept=not key.endswith("noint"))
    np.testing.assert_allclose(fit.beta, R["tight"][key]["beta"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(fit.intercept, R["tight"][key]["a0"], atol=1e-7)

    def violation(beta, a0):
        score = (X / X.std(axis=0)).T @ (y - 1 / (1 + np.exp(-a0 - X @ beta)))
        excess = score / len(y) - fit.lambda_ * np.sign(beta)
        return np.abs(excess[beta != 0]).max()

    assert violation(fit.beta, fit.intercept) < 1e-10
    assert violation(np.array(R["tight"][key]["beta"]), R["tight"][key]["a0"]) < 1e-7


@pytest.mark.parametrize("post, atol", [(True, 1e-7), (False, 1e-4)])
def test_no_intercept_on_columns_with_nonzero_means(data, R, post, atol):
    """Through 1.61.0 the columns were centred even without an intercept: 3
    covariates selected here instead of hdm's 11, coefficients off by up to
    1.17. The 1e-4 of the penalised fit is glmnet's stopping rule (above)."""
    X, y, _ = data
    exp = R["shifted_post_noint" if post else "shifted_lasso_noint"]
    fit = sp.rlassologit(X + np.array(R["shift"]), y, post=post, intercept=False)
    assert fit.index.astype(int).tolist() == exp["index"]
    np.testing.assert_allclose(fit.beta, exp["beta"], rtol=0, atol=atol)
    np.testing.assert_allclose(fit.residuals, exp["residuals"], rtol=0, atol=atol)
