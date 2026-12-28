"""Nuisance learners whose fit does not depend on the units of the data.

Three kinds of scikit-learn learner give another fit when a covariate is
measured in other units:

* **penalised and gradient-trained models** (``LogisticRegression`` with its
  default L2 penalty, ``LassoCV``, ``RidgeCV``, ``MLPClassifier``): the
  penalty falls on the raw coefficients, so a covariate in thousands is
  shrunk 1000 times as hard as the same covariate in units;
* **nearest neighbours**: the distance adds up the raw columns;
* **trees**: two values of a feature closer than ``1e-7`` count as equal and
  a node with an impurity below ``2.2e-16`` is not split, both absolute, so a
  covariate of order ``1e-6`` is partly or wholly ignored.

:func:`standardized` fits the first two on standardised columns and
:func:`tree_units` fits the third on columns (and an outcome) divided by a
power of two that brings them to order one. A power of two changes no digit
of a floating point number, so the trees on data of ordinary size are the
trees scikit-learn grows on the raw columns. Both are for the learners a
function builds itself; a learner the user passes in is fitted as it is.

Import this module inside the functions that build a learner: it imports
scikit-learn, which ``import statspai`` must not.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LassoCV, LogisticRegressionCV

from ._units import binary_scale

__all__ = [
    "ExactLassoCV",
    "LassoLogitCV",
    "UnitFreeClassifier",
    "UnitFreeRegressor",
    "logit_learner",
    "standardized",
    "tree_units",
]


def _center_and_spread(
    X: np.ndarray, w: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Column means and standard deviations; spread 0 for a constant column."""
    with np.errstate(invalid="ignore", over="ignore"):
        if np.isnan(X).any():  # missing values are the learner's business
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # empty column
                mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        elif w is None:
            mean, sd = X.mean(axis=0), X.std(axis=0)
        else:
            mean = np.average(X, axis=0, weights=w)
            sd = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=w))
        # a constant column has a spread of rounding error, not of zero
        sd = np.where(sd > 1e-12 * np.abs(mean), sd, 0.0)
    return np.asarray(mean), np.asarray(sd)


class _UnitFree(BaseEstimator):
    """A learner fitted on rescaled columns, with the raw ones as input.

    Parameters
    ----------
    estimator : scikit-learn estimator
    binary : bool
        ``False``: subtract the mean and divide by the standard deviation
        (weighted when ``fit`` gets ``sample_weight``), and leave out a column
        that does not vary: it carries no information, and scikit-learn
        before 1.8 gives ``RidgeCV`` another fit when one of its columns is
        all zeros. ``True``: only divide by a power of two (a tree never
        splits on a constant column).
    """

    _unit_free = True  # read by core/_learners.py::bare_learner

    def __init__(self, estimator: Any, binary: bool = False):
        self.estimator = estimator
        self.binary = binary

    def _fit_units(
        self, X: np.ndarray, w: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.binary:
            _, sd = _center_and_spread(X, None)
            return np.zeros(X.shape[1]), binary_scale(sd)
        mean, sd = _center_and_spread(X, w)
        return mean, np.where(sd > 0, sd, 1.0)

    def _fit(self, X: Any, y: np.ndarray, sample_weight: Any) -> None:
        X = np.asarray(X, dtype=float)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.x_center_, self.x_scale_ = self._fit_units(X, w)
        keep = np.ones(X.shape[1], dtype=bool)
        if not self.binary:
            varies = np.asarray(_center_and_spread(X, w)[1] > 0)
            if varies.any():
                keep = varies
        self.keep_ = keep
        self.estimator_ = clone(self.estimator)
        kwargs = {} if w is None else {"sample_weight": w}
        self.estimator_.fit(self._scaled(X), y, **kwargs)
        self.n_features_in_ = X.shape[1]

    def _scaled(self, X: Any) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.x_center_) / self.x_scale_
        return np.asarray(Z[:, self.keep_])

    def _expand(self, values: Any) -> np.ndarray:
        """Per-column values of the fitted learner, 0 for a left-out column."""
        values = np.asarray(values, dtype=float)
        out = np.zeros(values.shape[:-1] + (self.keep_.size,))
        out[..., self.keep_] = values
        return out

    @property
    def standardized_coef_(self) -> np.ndarray:
        """Coefficients on the standardised columns, one per input column."""
        return self._expand(self.estimator_.coef_)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Importances of the fitted learner (no units to convert)."""
        return self._expand(self.estimator_.feature_importances_)


class UnitFreeRegressor(RegressorMixin, _UnitFree):
    """Regressor on rescaled columns and a rescaled outcome."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "UnitFreeRegressor":
        """Fit; ``y`` is brought to order one as well."""
        y = np.asarray(y, dtype=float).ravel()
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        center, sd = self._fit_units(y[:, None], w)
        self.y_center_, self.y_scale_ = float(center[0]), float(sd[0])
        self._fit(X, (y - self.y_center_) / self.y_scale_, sample_weight)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predicted means in the units of ``y``."""
        out = np.asarray(self.estimator_.predict(self._scaled(X)), dtype=float)
        return np.asarray(self.y_center_ + self.y_scale_ * out)

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients of a linear learner on the raw columns."""
        return np.asarray(self.standardized_coef_ * self.y_scale_ / self.x_scale_)

    @property
    def intercept_(self) -> float:
        """Intercept of a linear learner on the raw columns."""
        inner = self.y_scale_ * float(self.estimator_.intercept_)
        return float(self.y_center_ + inner - self.coef_ @ self.x_center_)


class UnitFreeClassifier(ClassifierMixin, _UnitFree):
    """Classifier on rescaled columns."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "UnitFreeClassifier":
        """Fit; the labels are passed on as they are."""
        self._fit(X, np.asarray(y), sample_weight)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, columns in the order of ``classes_``."""
        return np.asarray(self.estimator_.predict_proba(self._scaled(X)))

    def predict(self, X: Any) -> np.ndarray:
        """Predicted labels."""
        return np.asarray(self.estimator_.predict(self._scaled(X)))

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients of a linear learner on the raw columns."""
        return np.asarray(self.standardized_coef_ / self.x_scale_)

    @property
    def intercept_(self) -> np.ndarray:
        """Intercept of a linear learner on the raw columns."""
        return np.asarray(self.estimator_.intercept_ - self.coef_ @ self.x_center_)


def _wrap(estimator: Any, binary: bool) -> Any:
    kind = UnitFreeClassifier if hasattr(estimator, "classes_") else None
    if kind is None:
        from sklearn.base import is_classifier

        kind = UnitFreeClassifier if is_classifier(estimator) else UnitFreeRegressor
    return kind(estimator, binary=binary)


def standardized(estimator: Any) -> Any:
    """``estimator`` on standardised columns (and a standardised outcome).

    For penalised linear models, neural networks and nearest neighbours.
    """
    return _wrap(estimator, binary=False)


def tree_units(estimator: Any) -> Any:
    """Tree ensemble on columns and an outcome scaled by powers of two."""
    return _wrap(estimator, binary=True)


class ExactLassoCV(LassoCV):  # type: ignore[misc]
    """``LassoCV`` with converged fits where they matter.

    scikit-learn's coordinate descent stops at a duality gap of 1e-4 of the
    outcome's sum of squares. That moves the predictions, and on a flat
    cross-validation curve the penalty that is chosen. Converging the whole
    search is slow with more columns than rows, so the penalties whose error is
    within one percent of the smallest are compared again on exact fits, and
    the final fit is exact.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "ExactLassoCV":
        """Search the penalty, then solve at it."""
        from sklearn.model_selection import check_cv

        super().fit(X, y, sample_weight=sample_weight)
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        error = self.mse_path_.mean(axis=1)
        near = np.flatnonzero(error <= 1.01 * error.min())
        near = np.arange(near[0], near[-1] + 1)
        exact = []
        for train, test in check_cv(self.cv).split(X, y):
            fit = _lasso_at(X[train], y[train], w[train], self.alphas_[near])
            if fit is None:
                break
            miss = y[test, None] - fit[1] - X[test] @ fit[0].T
            exact.append(np.average(miss**2, axis=0, weights=w[test]))
        else:
            best = int(np.argmin(np.mean(exact, axis=0)))
            self.alpha_ = self.alphas_[near[best]]
        fit = _lasso_at(X, y, w, np.array([float(self.alpha_)]))
        if fit is not None:  # else scikit-learn's own fit stands
            self.coef_, self.intercept_ = fit[0][0], float(fit[1][0])
        return self


def _lasso_at(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, alphas: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Coefficients (one row a penalty) and constants of converged fits."""
    from ..selection._lasso_cd import lasso_path

    w = w * (len(w) / w.sum())
    mx, my = np.average(X, axis=0, weights=w), float(np.average(y, weights=w))
    root = np.sqrt(w)
    rows = np.ascontiguousarray((X - mx) * root[:, None])
    path, short = lasso_path(rows, (y - my) * root, alphas, 200_000, 1e-10)
    return None if short else (path, my - path @ mx)


class LassoLogitCV(LogisticRegressionCV):  # type: ignore[misc]
    """Cross-validated L1 logit with a free intercept.

    ``liblinear`` penalises the intercept as well: under a strong penalty every
    probability goes to one half, whatever the share of ones. A large
    ``intercept_scaling`` makes that part of the penalty negligible, but
    scikit-learn leaves it out of the refit after the search. The refit is
    therefore done here, and then solved exactly on its support.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "LassoLogitCV":
        """Search the penalty, then fit at it."""
        from ..tmle._l1_fits import _logit_on_support
        from ._sklearn_compat import logistic_regression

        super().fit(X, y, sample_weight=sample_weight)
        best = getattr(self, "alpha_", None)
        C = float(np.ravel(self.C_ if best is None else 1.0 / np.asarray(best))[0])
        final = logistic_regression(
            C=C,
            l1=True,
            solver=self.solver,
            intercept_scaling=self.intercept_scaling,
            tol=self.tol,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(X, y, sample_weight=sample_weight)
        theta = np.append(final.coef_[0], final.intercept_[0])
        Z = np.column_stack([X, np.ones(np.shape(X)[0])])
        ones = (np.asarray(y) == self.classes_[1]).astype(float)
        row_C = C * (np.ones(len(Z)) if sample_weight is None else sample_weight)
        exact = _logit_on_support(Z, ones, row_C, theta, free_last=True)
        theta = theta if exact is None else exact
        self.coef_, self.intercept_ = theta[None, :-1], theta[-1:]
        return self


def logit_learner(C: float = np.inf) -> Any:
    """Logit on standardised columns, by default by maximum likelihood.

    Also multinomial. When the columns separate the classes the likelihood
    has no maximum; the fit then stops at probabilities of about 0 and 1,
    which the callers clip.
    """
    from ._sklearn_compat import logistic_regression

    return standardized(logistic_regression(C=C, max_iter=10_000, tol=1e-10))
