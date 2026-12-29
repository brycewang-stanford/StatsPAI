"""
Super Learner: Ensemble meta-learner for nuisance parameter estimation.

The Super Learner (van der Laan et al. 2007) finds the optimal weighted
combination of a library of candidate learners via cross-validation:

    weights = argmin_{w >= 0, sum(w)=1} sum_i (y_i - sum_k w_k * f_k(x_i))^2

where ``f_k`` are the out-of-fold predictions of each base learner.

This is a **convex-combination** quadratic program (QP) on the simplex:
non-negativity AND sum-to-one. Earlier versions of this module solved
the unconstrained NNLS problem and rescaled the solution by its sum;
that is *not* the simplex-constrained optimum and produced systematically
biased ensemble predictions. We now solve the QP directly via
:func:`scipy.optimize.minimize` (SLSQP).

References
----------
van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007).
"Super Learner."
Statistical Applications in Genetics and Molecular Biology, 6(1). [@vanderlaan2007super]
"""

from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np
from scipy.optimize import minimize

from .._aliases import accepts_aliases
from ..core._learners import positive_class_proba
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._sl_tools import fit_one, learner_name, resolve_folds, takes_weights

# sklearn is imported lazily inside the methods that need it so that
# ``import statspai`` doesn't pull ~245 sklearn submodules through this
# file when the user never touches super_learner. ``BaseEstimator`` only
# appears in type annotations here and is gated behind ``TYPE_CHECKING``.
if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


# ======================================================================
# Public API
# ======================================================================


@accepts_aliases(seed="random_state")
def super_learner(
    X: np.ndarray,
    y: np.ndarray,
    library: "Optional[List[BaseEstimator]]" = None,
    n_folds: int = 5,
    task: str = "regression",
    random_state: int = 42,
    fold_indices: Optional[Any] = None,
    meta: str = "cc_ls",
) -> "SuperLearner":
    """
    Fit a Super Learner ensemble.

    Parameters
    ----------
    X : np.ndarray (n, p)
    y : np.ndarray (n,)
    library : list of sklearn estimators, optional
        Candidate learners. If None, uses a default library.
    n_folds : int, default 5
        Cross-validation folds.
    task : str, default 'regression'
        'regression' or 'classification'.
    random_state : int, default 42
    fold_indices : array-like of int, CVFolds or list of pairs, optional
        The validation fold of every row (one id per row, at least two
        distinct ids), used instead of the internal ``KFold`` split: R
        ``SuperLearner``'s ``cvControl = list(validRows = ...)``, ``sl3``'s
        ``folds``, and the convention of ``sp.tmle(fold_indices=...)``. A
        :func:`cv_folds` result or a list of (training rows, validation
        rows) also works, and need not validate every row once: with rolling
        origins or resampling the validation predictions of all folds are
        stacked before the weights are fitted. ``n_folds`` is then not used.
    meta : {'cc_ls', 'nnls', 'discrete'}, default 'cc_ls'
        How the cross-validated predictions are combined. ``'cc_ls'``
        (the default, as before) minimises the squared error over the
        simplex (R ``method.CC_LS``); ``'nnls'`` is non-negative least
        squares rescaled to sum to one (R ``SuperLearner``'s default
        ``method.NNLS``, a different estimator); ``'discrete'`` puts all
        weight on the learner with the smallest cross-validated risk (the
        discrete Super Learner, ``sl3``'s ``Lrnr_cv_selector``).

    Returns
    -------
    SuperLearner
        Fitted ensemble. ``weights_`` holds the learner weights,
        ``cv_risks_`` the cross-validated risks and ``fold_ids_`` the
        validation fold of every row.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The default library no longer depends on the units of the data: its
        penalised and nearest-neighbour learners are fitted on standardised
        columns (the lasso also on a standardised outcome) and its trees on
        columns of order one. Learners passed in ``library`` are fitted as they
        are. The default ``'cc_ls'`` weights are the exact optimum for up to 12
        learners.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> from sklearn.linear_model import LinearRegression, Ridge
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> X = rng.normal(size=(n, 3))
    >>> beta = np.array([1.0, -0.5, 0.3])
    >>> y = X @ beta + rng.normal(scale=0.5, size=n)
    >>> sl = sp.super_learner(
    ...     X, y,
    ...     library=[LinearRegression(), Ridge(alpha=1.0)],
    ...     n_folds=3,
    ... )
    >>> round(float(sl.weights_.sum()), 2)  # simplex weights
    1.0
    >>> sl.predict(X[:5]).shape
    (5,)
    """
    sl = SuperLearner(
        library=library,
        n_folds=n_folds,
        task=task,
        random_state=random_state,
        fold_indices=fold_indices,
        meta=meta,
    )
    sl.fit(X, y)
    return sl


# ======================================================================
# Super Learner class
# ======================================================================


class SuperLearner:
    """
    Super Learner ensemble (van der Laan et al. 2007).

    Parameters
    ----------
    library : list of sklearn estimators, optional
        Candidate learners. If None, uses a default diverse library.
    n_folds : int, default 5
        Number of cross-validation folds.
    task : str, default 'regression'
        'regression' or 'classification'.
    random_state : int, default 42
    fold_indices : array-like of int, optional
        Validation fold of every row, replacing the internal split (see
        :func:`super_learner`).
    meta : {'cc_ls', 'nnls', 'discrete'}, default 'cc_ls'
        Meta-learner (see :func:`super_learner`).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> from sklearn.linear_model import LinearRegression, Ridge
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> X = rng.normal(size=(n, 3))
    >>> y = X @ np.array([1.0, -0.5, 0.3]) + rng.normal(scale=0.5, size=n)
    >>> sl = sp.SuperLearner(
    ...     library=[LinearRegression(), Ridge(alpha=1.0)],
    ...     n_folds=3,
    ... ).fit(X, y)
    >>> round(float(sl.weights_.sum()), 2)  # simplex weights
    1.0
    >>> sl.predict(X[:5]).shape
    (5,)

    The discrete Super Learner on folds given by the user:

    >>> folds = np.arange(n) % 4
    >>> dsl = sp.SuperLearner(
    ...     library=[LinearRegression(), Ridge(alpha=1.0)],
    ...     fold_indices=folds, meta="discrete",
    ... ).fit(X, y)
    >>> sorted(float(w) for w in dsl.weights_)
    [0.0, 1.0]

    References
    ----------
    vanderlaan2007super
    """

    def __init__(
        self,
        library: "Optional[List[BaseEstimator]]" = None,
        n_folds: int = 5,
        task: str = "regression",
        random_state: int = 42,
        fold_indices: Optional[Any] = None,
        meta: str = "cc_ls",
    ):
        self.library = library
        self.n_folds = n_folds
        self.task = task
        self.random_state = random_state
        self.fold_indices = fold_indices
        self.meta = meta
        self._fitted = False
        self.n_features_in_: Optional[int] = None

    # scikit-learn estimator protocol (duck-typed; inheriting BaseEstimator
    # would import scikit-learn on every ``import statspai``). ``clone``
    # needs get_params / set_params, which is how sp.lmtp / sp.ltmle /
    # sp.aipw take a fresh copy of a user learner per fold.
    def get_params(self, deep: bool = True) -> dict:
        """Constructor parameters (scikit-learn ``get_params``)."""
        del deep
        return {
            "library": self.library,
            "n_folds": self.n_folds,
            "task": self.task,
            "random_state": self.random_state,
            "fold_indices": self.fold_indices,
            "meta": self.meta,
        }

    def set_params(self, **params: Any) -> "SuperLearner":
        """Set constructor parameters (scikit-learn ``set_params``)."""
        valid = self.get_params()
        for k, v in params.items():
            if k not in valid:
                raise MethodIncompatibility(
                    f"SuperLearner.set_params(): unknown parameter {k!r}.",
                    recovery_hint=f"Valid parameters: {sorted(valid)}.",
                )
            setattr(self, k, v)
        return self

    @property
    def _estimator_type(self) -> str:
        return "classifier" if self.task == "classification" else "regressor"

    def __sklearn_tags__(self) -> Any:
        from ..core._sklearn_tags import duck_typed_tags

        return duck_typed_tags(self)

    def fit(
        self, X: Any, y: Any, sample_weight: Optional[Any] = None
    ) -> "SuperLearner":
        """
        Fit the Super Learner.

        1. Get cross-validated predictions from each base learner.
        2. Find optimal weights via simplex-constrained least squares.
        3. Refit all base learners on full data.

        ``sample_weight`` (observation weights, e.g. survey weights) is
        passed to every base learner's ``fit`` and weights the simplex
        least-squares and the CV risks -- R ``SuperLearner``'s
        ``obsWeights``. A learner whose ``fit`` does not take
        ``sample_weight`` raises rather than being fitted unweighted --
        except in the *default* library, where such learners (the k-nearest
        neighbours learner) are left out with a warning and listed in
        ``dropped_learners_``.
        """
        from sklearn.base import clone
        from sklearn.model_selection import KFold, StratifiedKFold

        self._validate_fit_controls()
        X, y = self._prepare_fit_arrays(X, y)
        n = len(y)
        given = resolve_folds(self.fold_indices, n)
        sw: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64).ravel()
            if sw.shape[0] != n or not np.all(np.isfinite(sw)) or np.any(sw < 0):
                raise MethodIncompatibility(
                    "SuperLearner.fit(): sample_weight must be finite, "
                    "non-negative and one per row.",
                    diagnostics={"n": n, "n_weights": int(sw.shape[0])},
                )
            if not np.any(sw > 0):
                raise DataInsufficient(
                    "SuperLearner.fit(): no sample_weight is positive.",
                    recovery_hint="Pass weights with positive total mass.",
                )

        # The library actually fitted lives in ``library_``; ``library``
        # stays the constructor argument (scikit-learn's contract), so a
        # refit -- weighted or not -- starts from the same place.
        self.dropped_learners_: List[str] = []
        library: Any = self.library
        if library is None:
            library = self._default_library()
            if sw is not None:
                kept = [m for m in library if takes_weights(m)]
                self.dropped_learners_ = [
                    learner_name(m) for m in library if m not in kept
                ]
                if self.dropped_learners_:
                    import warnings

                    warnings.warn(
                        "SuperLearner: the default library's "
                        f"{', '.join(self.dropped_learners_)} cannot take "
                        "sample_weight and is left out of this weighted fit. "
                        "Pass library= to choose the learners yourself.",
                        UserWarning,
                        stacklevel=2,
                    )
                library = kept
        if not isinstance(library, list) or len(library) == 0:
            raise MethodIncompatibility(
                "SuperLearner.fit() requires a non-empty learner library.",
                recovery_hint="Pass at least one sklearn-style estimator.",
                diagnostics={"library_type": type(library).__name__},
            )
        self.library_: List[Any] = list(library)
        n_learners = len(self.library_)

        # Multiclass guard: classification SuperLearner pulls
        # ``predict_proba(X)[:, 1]`` and would silently drop other class
        # columns for ≥3-class targets. Reject up-front rather than
        # train a learner whose predictions are garbage.
        if self.task == "classification":
            uniq = np.unique(y)
            if len(uniq) > 2:
                raise MethodIncompatibility(
                    "SuperLearner(task='classification') only supports binary "
                    f"targets; got {len(uniq)} unique values: "
                    f"{uniq[:10].tolist()}{'...' if len(uniq) > 10 else ''}. "
                    "Encode multi-class outcomes as binary indicators or use "
                    "task='regression' on a probabilistic target."
                )
            if len(uniq) < 2:
                raise DataInsufficient(
                    "SuperLearner(task='classification') needs two classes.",
                    recovery_hint="Provide both outcome classes.",
                    diagnostics={"classes": uniq.tolist()},
                )
            if not np.array_equal(uniq, np.array([0.0, 1.0])):
                raise MethodIncompatibility(
                    "SuperLearner(task='classification') expects y coded 0/1.",
                    recovery_hint=(
                        "Recode the negative class to 0 and positive class to 1."
                    ),
                    diagnostics={"classes": uniq.tolist()},
                )
            _, class_counts = np.unique(y, return_counts=True)
            if given is None and np.min(class_counts) < self.n_folds:
                raise DataInsufficient(
                    "SuperLearner(task='classification') needs at least "
                    "n_folds observations in each class.",
                    recovery_hint=(
                        "Reduce n_folds or provide more observations in the "
                        "rarer class."
                    ),
                    diagnostics={
                        "n_folds": int(self.n_folds),
                        "class_counts": class_counts.tolist(),
                    },
                )

        # Step 1: Cross-validated predictions
        # Stratify on y for classification so every fold contains both
        # classes (essential when one class is rare); the previous plain
        # KFold could put all positives into a single fold and crash
        # downstream `predict_proba` calls on constant-class folds.
        split_iter: Any
        if given is not None:
            split_iter = given
        elif self.task == "classification":
            splitter = StratifiedKFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state,
            )
            split_iter = splitter.split(X, y)
        else:
            splitter = KFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state,
            )
            split_iter = splitter.split(X)

        # The validation rows of all folds one after the other. They are put
        # back in the order of the data when every row is validated once; with
        # rolling or resampled folds they stay stacked (``cv_rows_``).
        self.cv_splits_ = list(split_iter)
        blocks = []
        for train_idx, test_idx in self.cv_splits_:
            block = np.empty((len(test_idx), n_learners))
            for k, learner in enumerate(self.library_):
                m = clone(learner)
                fit_one(
                    m, X[train_idx], y[train_idx], None if sw is None else sw[train_idx]
                )
                block[:, k] = self._predict_one(m, X[test_idx])
            blocks.append(block)
        rows = np.concatenate([v for _, v in self.cv_splits_])
        fold = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
        cv_preds = np.vstack(blocks)
        if len(rows) == n and np.unique(rows).size == n:
            order = np.argsort(rows)
            rows, fold, cv_preds = rows[order], fold[order], cv_preds[order]
        self.cv_rows_ = rows
        self.fold_ids_ = fold.astype(np.int64)

        # Step 2: combine the cross-validated predictions (meta-learner):
        # the simplex least squares by default (_cc_ls_weights)
        Z, y_cv = cv_preds, y[rows]
        sw_cv = None if sw is None else sw[rows]
        # CV risk per learner
        self.cv_risks_ = np.array(
            [
                np.average((y_cv - Z[:, k]) ** 2, weights=sw_cv)
                for k in range(n_learners)
            ]
        )
        if self.meta == "discrete":
            weights = np.zeros(n_learners)
            weights[int(np.argmin(self.cv_risks_))] = 1.0
        elif self.meta == "nnls":
            weights = _nnls_weights(Z, y_cv, sw_cv)
        else:
            weights = _cc_ls_weights(Z, y_cv, sw_cv)

        self.weights_ = weights
        self.meta_ = self.meta
        self.n_cv_folds_ = len(self.cv_splits_)
        self.cv_preds_ = cv_preds

        # Step 3: Refit all learners on full data
        self._fitted_learners = []
        for learner in self.library_:
            m = clone(learner)
            fit_one(m, X, y, sw)
            self._fitted_learners.append(m)

        self.n_features_in_ = X.shape[1]
        if self.task == "classification":
            self.classes_ = np.array([0.0, 1.0])
        self._fitted = True
        return self

    def _validate_fit_controls(self) -> None:
        """Validate scalar controls before cross-validation starts."""
        if self.task not in {"regression", "classification"}:
            raise MethodIncompatibility(
                "SuperLearner.fit(): task must be 'regression' or " "'classification'.",
                recovery_hint="Choose task='regression' or task='classification'.",
                diagnostics={"task": self.task},
            )
        if (
            not isinstance(self.n_folds, (int, np.integer))
            or isinstance(self.n_folds, bool)
            or int(self.n_folds) < 2
        ):
            raise MethodIncompatibility(
                "SuperLearner.fit(): n_folds must be an integer >= 2.",
                recovery_hint="Use at least two cross-validation folds.",
                diagnostics={"n_folds": self.n_folds},
            )
        self.n_folds = int(self.n_folds)
        meta = str(self.meta).strip().lower()
        if meta not in ("cc_ls", "nnls", "discrete"):
            raise MethodIncompatibility(
                f"SuperLearner.fit(): meta must be 'cc_ls', 'nnls' or "
                f"'discrete', got {self.meta!r}.",
                recovery_hint="'cc_ls' is the simplex least squares (default), "
                "'nnls' R SuperLearner's method.NNLS, 'discrete' the learner "
                "with the smallest cross-validated risk.",
                diagnostics={"meta": self.meta},
            )
        self.meta = meta

    def _prepare_fit_arrays(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Coerce and validate fit arrays with clear taxonomy errors."""
        try:
            X_arr = np.asarray(X, dtype=np.float64)
            y_arr = np.asarray(y, dtype=np.float64).ravel()
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "SuperLearner.fit() requires numeric X and y.",
                recovery_hint="Convert features and target to numeric arrays.",
            ) from exc
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        elif X_arr.ndim != 2:
            raise MethodIncompatibility(
                "SuperLearner.fit(): X must be a 1D or 2D numeric array.",
                recovery_hint="Pass X shaped (n_samples, n_features).",
                diagnostics={"x_ndim": int(X_arr.ndim)},
            )
        if X_arr.shape[0] != y_arr.shape[0]:
            raise MethodIncompatibility(
                "SuperLearner.fit(): X and y must have the same row count.",
                recovery_hint="Align features and target to the same sample.",
                diagnostics={
                    "n_x": int(X_arr.shape[0]),
                    "n_y": int(y_arr.shape[0]),
                },
            )
        if X_arr.shape[0] < self.n_folds:
            raise DataInsufficient(
                "SuperLearner.fit() needs at least n_folds observations.",
                recovery_hint="Reduce n_folds or provide more observations.",
                diagnostics={"nobs": int(X_arr.shape[0]), "n_folds": self.n_folds},
            )
        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise DataInsufficient(
                "SuperLearner.fit() needs at least one row and one feature.",
                recovery_hint="Pass a non-empty feature matrix.",
                diagnostics={
                    "nobs": int(X_arr.shape[0]),
                    "n_features": int(X_arr.shape[1]),
                },
            )
        if not np.isfinite(X_arr).all():
            raise MethodIncompatibility(
                "SuperLearner.fit(): X contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite feature rows.",
            )
        if not np.isfinite(y_arr).all():
            raise MethodIncompatibility(
                "SuperLearner.fit(): y contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite target rows.",
            )
        return X_arr, y_arr

    def _prepare_predict_matrix(self, X: Any) -> np.ndarray:
        """Validate prediction features against the fitted feature count."""
        try:
            X_arr = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "SuperLearner.predict() requires numeric X.",
                recovery_hint="Convert prediction features to numeric values.",
            ) from exc
        expected = self.n_features_in_
        if X_arr.ndim == 1:
            if expected is not None and expected > 1 and X_arr.size == expected:
                X_arr = X_arr.reshape(1, -1)
            elif expected in (None, 1):
                X_arr = X_arr.reshape(-1, 1)
            else:
                raise MethodIncompatibility(
                    "SuperLearner.predict(): one-dimensional input does not "
                    "match the fitted feature count.",
                    recovery_hint="Pass X shaped (n_samples, n_features).",
                    diagnostics={
                        "n_values": int(X_arr.size),
                        "expected_features": expected,
                    },
                )
        elif X_arr.ndim != 2:
            raise MethodIncompatibility(
                "SuperLearner.predict(): X must be a 1D or 2D numeric array.",
                recovery_hint="Pass X shaped (n_samples, n_features).",
                diagnostics={"x_ndim": int(X_arr.ndim)},
            )
        if X_arr.shape[0] == 0:
            raise DataInsufficient(
                "SuperLearner.predict() received no rows.",
                recovery_hint="Pass at least one prediction row.",
            )
        if expected is not None and X_arr.shape[1] != expected:
            raise MethodIncompatibility(
                "SuperLearner.predict(): feature count does not match fit().",
                recovery_hint=(
                    "Use the same number and order of features used at fit time."
                ),
                diagnostics={
                    "expected_features": expected,
                    "observed_features": int(X_arr.shape[1]),
                },
            )
        if not np.isfinite(X_arr).all():
            raise MethodIncompatibility(
                "SuperLearner.predict(): X contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite prediction rows.",
            )
        return X_arr

    def _predict_one(self, m: Any, X: np.ndarray) -> np.ndarray:
        """One base learner's prediction: P(Y = 1) for classifiers."""
        if self.task == "classification" and hasattr(m, "predict_proba"):
            return np.asarray(positive_class_proba(m, X, context="SuperLearner"))
        return np.asarray(m.predict(X), dtype=np.float64).ravel()

    def predict(self, X: Any) -> np.ndarray:
        """
        Predict using the weighted ensemble.

        For classification (``task='classification'``) the returned
        values are the convex combination of base-learner probability
        predictions and are clipped to ``(1e-6, 1 - 1e-6)`` so that
        callers can take ``logit(.)`` without inf. For regression no
        clipping is applied.

        Parameters
        ----------
        X : np.ndarray (n, p)

        Returns
        -------
        np.ndarray (n,)
        """
        if not self._fitted:
            raise MethodIncompatibility(
                "SuperLearner.predict() requires a fitted ensemble.",
                recovery_hint="Call fit() before predict().",
            )

        X = self._prepare_predict_matrix(X)
        n = X.shape[0]
        n_learners = len(self._fitted_learners)

        preds = np.zeros((n, n_learners))
        for k, m in enumerate(self._fitted_learners):
            preds[:, k] = self._predict_one(m, X)

        out = preds @ self.weights_
        # Classification: clip ensemble output away from {0, 1} so
        # downstream logit / inverse-propensity callers can't blow up.
        # `predict_proba` used to clip but `predict` did not — that
        # asymmetry meant TMLE callers using `sl_g.predict(W)` could
        # get exact 0/1 if every base learner produced exact 0/1
        # (e.g. RandomForest with deterministic terminal nodes).
        if self.task == "classification":
            out = np.clip(out, 1e-6, 1 - 1e-6)
        return np.asarray(out)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict P(Y = 1) (for classification task).

        Identical to :meth:`predict` under ``task='classification'``: a
        vector of shape ``(n,)``, not scikit-learn's ``(n, 2)`` array. The
        estimators that take a learner (``sp.aipw``, ``sp.ipw``,
        ``sp.ltmle``, ``sp.lmtp``) accept both shapes.
        """
        return self.predict(X)

    def summary(self) -> str:
        """Print Super Learner summary."""
        if not self._fitted:
            raise ValueError("SuperLearner must be fitted first.")

        lines = []
        lines.append("Super Learner Ensemble")
        lines.append("-" * 55)
        lines.append(f"{'Learner':<34} {'Weight':>8} {'CV Risk':>10}")
        lines.append("-" * 55)

        for k, learner in enumerate(self.library_):
            name = learner_name(learner)
            w = self.weights_[k]
            risk = self.cv_risks_[k]
            marker = " *" if w > 0.01 else ""
            lines.append(f"{name:<34} {w:>8.4f} {risk:>10.6f}{marker}")

        lines.append("-" * 55)
        return "\n".join(lines)

    def _default_library(self) -> List[Any]:
        """Build a diverse default library of learners."""
        from sklearn.ensemble import (
            GradientBoostingClassifier,
            GradientBoostingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.linear_model import (
            Lasso,
            LinearRegression,
            LogisticRegression,
            Ridge,
        )
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        from ..core._unit_learners import standardized, tree_units

        if self.task == "classification":
            return [
                standardized(
                    LogisticRegression(max_iter=1000, random_state=self.random_state)
                ),
                tree_units(
                    RandomForestClassifier(
                        n_estimators=100, max_depth=5, random_state=self.random_state
                    )
                ),
                tree_units(
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.1,
                        random_state=self.random_state,
                    )
                ),
                standardized(KNeighborsClassifier(n_neighbors=10)),
            ]
        else:
            return [
                LinearRegression(),
                standardized(Ridge(alpha=1.0, random_state=0)),
                standardized(Lasso(alpha=0.1, max_iter=5000, random_state=0)),
                tree_units(
                    RandomForestRegressor(
                        n_estimators=100, max_depth=5, random_state=self.random_state
                    )
                ),
                tree_units(
                    GradientBoostingRegressor(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.1,
                        random_state=self.random_state,
                    )
                ),
                standardized(KNeighborsRegressor(n_neighbors=10)),
            ]


# ======================================================================
# Meta-learners
# ======================================================================


def _cc_ls_weights(Z: np.ndarray, y: np.ndarray, sw: Optional[np.ndarray]) -> Any:
    """Simplex-constrained least squares (R ``method.CC_LS``).

    min_w ||y - Z w||^2 subject to w >= 0, sum(w) = 1, solved directly by
    SLSQP. Earlier versions solved NNLS and rescaled the solution, which is
    the simplex optimum only when the unconstrained sum is already one.

    Up to 12 learners with independent predictions get the exact optimum
    (``dml.model_averaging._cls_exact``, as ``sp.dml``'s short stacking);
    otherwise SLSQP, on an outcome of order one because its stopping rule is
    absolute.
    """
    from ..core._units import binary_scale
    from ..dml.model_averaging import _cls_exact

    n_learners = Z.shape[1]
    size = float(binary_scale(np.std(y)))
    Z, y = Z / size, y / size
    exact = _cls_exact(y, Z, np.ones(len(y)) if sw is None else sw)
    if exact is not None:
        return exact / exact.sum()
    Zw = Z if sw is None else Z * sw[:, None]
    ZTZ = Zw.T @ Z
    ZTy = Zw.T @ y

    def _obj(w: np.ndarray) -> float:
        # 0.5 * ||y - Z w||^2 up to a constant
        return 0.5 * float(w @ ZTZ @ w) - float(ZTy @ w)

    def _grad(w: np.ndarray) -> np.ndarray:
        return np.asarray(ZTZ @ w - ZTy)

    w0 = np.ones(n_learners) / n_learners
    bounds = [(0.0, 1.0)] * n_learners
    constraints = (
        {
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones_like(w),
        },
    )
    res = minimize(
        _obj,
        w0,
        jac=_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 200},
    )
    if res.success:
        weights = np.clip(res.x, 0.0, 1.0)
        # Renormalise tiny round-off drift so sum == 1 exactly.
        s = weights.sum()
        return weights / s if s > 0 else np.ones(n_learners) / n_learners
    # Fall back to equal weights; surface the failure so callers can
    # investigate. Equal weights are still a valid ensemble, not the optimum.
    import warnings

    warnings.warn(
        f"SuperLearner: simplex QP failed to converge "
        f"({res.message!r}); falling back to equal weights.",
        UserWarning,
        stacklevel=3,
    )
    return np.ones(n_learners) / n_learners


def _nnls_weights(Z: np.ndarray, y: np.ndarray, sw: Optional[np.ndarray]) -> Any:
    """R ``SuperLearner``'s ``method.NNLS``: NNLS, then rescaled to sum one.

    ``nnls(sqrt(w) Z, sqrt(w) y)``; when every coefficient is zero the
    ensemble has no weight and is refused (R warns and predicts zero).
    """
    from scipy.optimize import nnls

    root = np.ones(len(y)) if sw is None else np.sqrt(sw)
    coef, _ = nnls(Z * root[:, None], y * root)
    total = float(coef.sum())
    if not total > 0:
        raise MethodIncompatibility(
            "SuperLearner(meta='nnls'): non-negative least squares gives "
            "every learner zero weight.",
            recovery_hint="Use meta='cc_ls' (weights on the simplex) or "
            "meta='discrete'.",
        )
    return coef / total
