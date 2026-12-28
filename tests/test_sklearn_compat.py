"""Logistic learners give one answer on every supported scikit-learn.

scikit-learn 1.10 removed ``LogisticRegression(penalty=)``, so ``sp.dml``
with ``ml_m='lasso'`` / ``'ridge'`` and ``sp.hal_tmle`` raised ``TypeError``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import expit

from statspai.core import _sklearn_compat as compat
from statspai.core._logit_cv import DevianceLogitCV
from statspai.core._sklearn_compat import logistic_regression


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (rng.random(400) < expit(0.2 + X @ [0.8, -0.5, 0.0])).astype(int)
    return X, y


def _score(model, X, y):
    """Gradient of the summed log-likelihood at the fit, constant first."""
    r = y - model.predict_proba(X)[:, 1]
    return np.r_[r.sum(), X.T @ r]


def test_infinite_c_is_the_unpenalised_mle(xy):
    X, y = xy
    fit = logistic_regression(C=np.inf, tol=1e-12, max_iter=5000).fit(X, y)
    assert np.max(np.abs(_score(fit, X, y))) < 1e-5


def test_l2_first_order_condition_fixes_the_meaning_of_c(xy):
    # max loglik - ||b||^2 / (2 C): X'(y - p) = b / C, constant unpenalised
    X, y = xy
    C = 0.05
    fit = logistic_regression(C=C, tol=1e-12, max_iter=5000).fit(X, y)
    s = _score(fit, X, y)
    assert abs(s[0]) < 1e-5
    np.testing.assert_allclose(s[1:], fit.coef_.ravel() / C, atol=1e-5)


def test_l1_first_order_condition(xy):
    # max loglik - ||b||_1 / C: |score_j| = 1/C where b_j != 0, less where 0
    X, y = xy
    C = 0.03
    fit = logistic_regression(
        C=C, l1=True, solver="liblinear", tol=1e-10, max_iter=20000, random_state=0
    ).fit(X, y)
    b, s = fit.coef_.ravel(), _score(fit, X, y)[1:]
    assert (b == 0).any() and (b != 0).any()
    np.testing.assert_allclose(s[b != 0], np.sign(b[b != 0]) / C, rtol=1e-4)
    assert np.all(np.abs(s[b == 0]) < 1 / C)


@pytest.mark.parametrize("l1", [True, False])
def test_cv_solves_at_the_penalty_with_the_smallest_deviance(xy, l1):
    X, y = xy
    fit = DevianceLogitCV(l1=l1).fit(X, y)
    assert fit.C_ == fit.Cs_[np.argmin(fit.deviance_)]
    assert set(fit.predict(X)) <= {0, 1}
    b, s = fit.coef_.ravel(), _score(fit, X, y)
    assert abs(s[0]) < 1e-5  # free intercept
    if l1:
        assert np.all(np.abs(s[1:]) <= (1 + 1e-9) / fit.C_)
        np.testing.assert_allclose(s[1:][b != 0], np.sign(b[b != 0]) / fit.C_)
    else:
        np.testing.assert_allclose(s[1:], b / fit.C_, atol=1e-5)


def test_no_deprecated_spelling_is_used(xy):
    X, y = xy
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        logistic_regression(C=1e6, solver="lbfgs", max_iter=500).fit(X, y)
        logistic_regression(C=np.inf).fit(X, y)
        DevianceLogitCV(n_splits=3).fit(X, y)
        DevianceLogitCV(l1=True, n_splits=3).fit(X, y)


class _Param:
    def __init__(self, default):
        self.default = default


@pytest.mark.parametrize(
    "params, C, l1, expected",
    [
        # up to 1.7
        ({"penalty": "l2", "C": 1.0}, 2.0, True, {"penalty": "l1", "C": 2.0}),
        ({"penalty": "l2", "C": 1.0}, 2.0, False, {"penalty": "l2", "C": 2.0}),
        # 1.8 and 1.9
        ({"penalty": "deprecated", "C": 1.0}, 2.0, True, {"l1_ratio": 1.0, "C": 2.0}),
        ({"penalty": "deprecated", "C": 1.0}, np.inf, False, {"C": np.inf}),
        # 1.10 on
        (
            {"alpha": 1.0, "C": "deprecated"},
            2.0,
            True,
            {"l1_ratio": 1.0, "alpha": 0.5},
        ),
        ({"alpha": 1.0, "C": "deprecated"}, np.inf, False, {"alpha": 0.0}),
    ],
)
def test_penalty_spelling_per_signature(params, C, l1, expected):
    signature = {k: _Param(v) for k, v in params.items()}
    assert compat._penalty_kwargs(signature, C=C, l1=l1) == expected
