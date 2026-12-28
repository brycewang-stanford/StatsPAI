"""Penalised logits whose penalty is chosen by cross-validated deviance.

The rule of R's ``cv.glmnet(type.measure = "deviance")`` with ``lambda.min``:

* the penalty per observation, ``lambda = 1 / (C * sum of the weights)``, is
  the one of the full sample in every fold. ``LogisticRegressionCV`` keeps
  ``C`` instead, so with five folds it judges penalties a quarter stronger
  than the one it then uses;
* the loss is the weighted deviance of all held-out rows together, with
  probabilities kept within ``1e-5`` of 0 and 1;
* of equally good penalties the strongest is taken.

Until 1.66 the learners built here scored penalties by the share of rows
classified correctly. When few rows are treated no penalty classifies better
than "nobody is treated", so the strongest won and every propensity score was
the treated share.

Import this module inside the functions that build a learner: it imports
scikit-learn, which ``import statspai`` must not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

from ..exceptions import DataInsufficient
from ._sklearn_compat import logistic_regression

__all__ = ["DevianceLogitCV"]

#: The inverse penalties searched: scikit-learn's ten, from strong to weak.
_GRID = np.logspace(-4, 4, 10)
_CLIP = 1e-5
_TOO_FEW = (
    "The penalty of the logit is chosen by cross-validation, which needs at "
    "least two rows of each class."
)
_HINT = (
    "Pass a learner without a search, such as ml_m='logistic', or use fewer "
    "cross-fitting folds."
)


class _L1Logit:
    """``min sum |b| + C sum w log(1 + exp(-+ (a + x'b)))`` for classes 0 and 1.

    Proximal Newton steps (a weighted lasso each, by coordinate descent) find
    the support; Newton's method then solves on it, and that solution is taken
    if it meets the optimality conditions of the columns left out.
    """

    def __init__(
        self, C: float, X: Any, t: Any, w: Any, theta: Any, tol: float, max_iter: int
    ):
        from ..selection._lasso_cd import lasso_path
        from ..tmle._l1_fits import _logit_on_support

        if t.min() == t.max():
            raise DataInsufficient(_TOO_FEW, recovery_hint=_HINT)
        n, share = len(t), float(w @ t / w.sum())
        Z = np.column_stack([X, np.ones(n)])
        if theta is None:
            theta = np.append(np.zeros(X.shape[1]), np.log(share / (1 - share)))

        def objective(theta: np.ndarray) -> float:
            eta = Z @ theta
            fit = w @ (np.logaddexp(0.0, eta) - t * eta)
            return float(np.abs(theta[:-1]).sum() + C * fit)

        value, exact = objective(theta), None
        for _ in range(min(max_iter, 200)):
            p = expit(Z @ theta)
            curve = np.maximum(p * (1 - p), 1e-12)
            r, target = w * curve, Z @ theta + (t - p) / curve
            mx, my = r @ X / r.sum(), float(r @ target / r.sum())
            rows = np.ascontiguousarray((X - mx) * np.sqrt(r)[:, None])
            path, _ = lasso_path(
                rows,
                (target - my) * np.sqrt(r),
                np.array([1.0 / (C * n)]),
                10_000,
                1e-9,
                start=theta[None, :-1],
            )
            step = np.append(path[0], my - mx @ path[0]) - theta
            size = 1.0
            new = objective(theta + step)
            while not new <= value + 1e-13 * abs(value) and size > 1e-10:
                size /= 2
                new = objective(theta + size * step)
            theta, value = theta + size * step, new
            moved = float(np.max(np.abs(size * step)))
            if moved < 1e-3:
                with np.errstate(over="ignore"):  # classes that separate
                    exact = _logit_on_support(Z, t, C * w, theta, free_last=True)
            if exact is not None or moved < tol:
                break
        theta = theta if exact is None else exact
        self.coef_, self.intercept_ = theta[None, :-1], theta[-1:]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities of the two classes."""
        p = expit(X @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1 - p, p])


class DevianceLogitCV(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """L1 or L2 logit at the penalty with the smallest held-out deviance.

    The intercept is not penalised. Fit it on standardised columns
    (:func:`statspai.core._unit_learners.standardized`).

    Parameters
    ----------
    l1 : bool
        Lasso instead of ridge penalty.
    n_splits : int
        Folds of the search, stratified by class in the order of the rows.
    tol, max_iter : float, int
        Stopping rule of the solver.
    random_state : int
        Passed to scikit-learn; it does not change the optimum.

    Attributes
    ----------
    C_ : float
        The inverse penalty chosen, on the scale of the whole sample.
    deviance_ : ndarray
        Mean held-out deviance at each of ``Cs_``.
    """

    def __init__(
        self,
        l1: bool = False,
        n_splits: int = 5,
        tol: float = 1e-10,
        max_iter: int = 10_000,
        random_state: int = 42,
    ):
        self.l1 = l1
        self.n_splits = n_splits
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state

    def _fit_at(self, C: float, X: Any, code: Any, w: Any, start: Any = None) -> Any:
        """The logit at one penalty; ``code`` numbers the classes from 0."""
        if self.l1:
            theta = None if start is None else np.append(start.coef_, start.intercept_)
            return _L1Logit(C, X, code.astype(float), w, theta, self.tol, self.max_iter)
        model = logistic_regression(
            C=C, tol=self.tol, max_iter=self.max_iter, random_state=self.random_state
        )
        if start is not None:
            model.set_params(warm_start=True)
            model.coef_, model.intercept_ = start.coef_, start.intercept_
        return model.fit(X, code, sample_weight=w)

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "DevianceLogitCV":
        """Search the penalty, then fit at it on all rows."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        self.classes_, code = np.unique(y, return_inverse=True)
        smallest = int(np.bincount(code).min())
        if smallest < 2 or len(self.classes_) < 2:
            raise DataInsufficient(_TOO_FEW, recovery_hint=_HINT)
        self.Cs_ = _GRID.copy()
        loss = np.zeros(len(self.Cs_))
        for train, test in StratifiedKFold(self.n_splits).split(X, code):
            share = w[train].sum() / w.sum()
            model = None
            for i, C in enumerate(self.Cs_):
                model = self._fit_at(C / share, X[train], code[train], w[train], model)
                p = model.predict_proba(X[test])[np.arange(len(test)), code[test]]
                loss[i] -= 2 * w[test] @ np.log(np.clip(p, _CLIP, 1 - _CLIP))
        self.deviance_ = loss / w.sum()
        self.C_ = float(self.Cs_[int(np.argmin(self.deviance_))])
        final = self._fit_at(self.C_, X, code, w)
        self.coef_, self.intercept_ = final.coef_, final.intercept_
        self._final = final
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, columns in the order of ``classes_``."""
        return np.asarray(self._final.predict_proba(np.asarray(X, dtype=float)))

    def predict(self, X: Any) -> np.ndarray:
        """Most probable class."""
        return np.asarray(self.classes_[np.argmax(self.predict_proba(X), axis=1)])
