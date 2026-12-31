"""
Causal forests for heterogeneous treatment effect estimation.

Since 1.29 the default estimator (``split_rule="grf"``) is a faithful
re-implementation of ``grf::causal_forest`` (Athey, Tibshirani and Wager
2019; Wager and Athey 2018): gradient-based splitting on the causal
pseudo-outcome, cluster-level subsampling and honesty, out-of-bag
nuisances and CATE predictions, and bootstrap-of-little-bags variances.
The engine lives in :mod:`._grf_engine`; fitting in :mod:`._grf_fit`.

``fe="unit"`` / ``fe="twoway"`` turns the forest into a causal forest with
fixed effects for panel data: unit (and period) effects are removed within
every node and every honest leaf rather than once globally (Kattenberg,
Scheer and Thiel 2023).

The pre-1.29 estimator, which grew scikit-learn regression trees on the
treatment residual, is retained as ``split_rule="legacy"`` for one release
so earlier results can be reproduced; it is deprecated.

References
----------
[@athey2019generalized], [@wager2018estimation], [@kattenberg2023causal]
"""

import os
import sys
import warnings
from types import FrameType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeRegressor

# Import our core classes
from .._aliases import accepts_aliases
from .._frame_input import accepts_frames
from .._input_validation import missing_named_columns
from ..core._linalg import pinv as _pinv
from ..core.base import BaseModel
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)

if TYPE_CHECKING:
    from ..core.results import ScalarEffect


_STATSPAI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _external_stacklevel() -> int:
    """``stacklevel`` for a ``warnings.warn`` issued by this function's caller
    that attributes the warning to the first frame outside ``statspai``.

    A fixed level lands on whichever package frame happens to sit there
    (``_aliases.py`` under ``sp.causal_forest``, ``fit`` for direct
    ``CausalForest().fit``), and Python's default filter then shows the
    warning once per *package* line, i.e. once per session.
    """
    level = 1  # the caller of this helper, where warnings.warn is called
    frame: Optional[FrameType] = sys._getframe(1)
    prefix = _STATSPAI_DIR + os.sep
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        prefix
    ):
        level += 1
        frame = frame.f_back
    return level


def _sp_stats() -> Any:
    """Lazily import ``scipy.stats`` (result-time inference only)."""
    from .._deferred import stats as _stats

    return _stats


class CausalForest(BaseModel):
    """
    Causal Forest for heterogeneous treatment effect estimation

    This class implements the Causal Forest algorithm, which uses random forests
    to estimate conditional average treatment effects (CATE) in a non-parametric way.

    The method combines ideas from:
    1. Honest estimation to avoid overfitting
    2. Double machine learning to handle confounding
    3. Random forests for flexible function approximation

    Parameters
    ----------
    n_estimators : int, default=2000
        Number of trees (grf ``num.trees``).  Rounded up to a multiple of
        ``ci_group_size``.
    min_samples_leaf : int, default=5
        grf ``min.node.size``: a node with at most this many growing
        samples is not split, and each child of a stabilised split must
        hold at least this many treated-like and control-like samples.
    max_depth : int, default=None
        Optional depth cap (grf has none).
    max_samples : float, default=0.5
        Fraction of clusters drawn per tree (grf ``sample.fraction``); at
        most 0.5 when ``ci_group_size > 1``.
    model_y, model_t : estimator, optional
        scikit-learn estimators for ``E[Y | X, W]`` and ``E[T | X, W]``.
        When omitted, grf regression forests with out-of-bag predictions
        are used.  Supplied estimators are cross-fitted in
        ``nuisance_folds`` folds that never split a cluster.
    discrete_treatment : bool, default=True
        Whether treatment is binary (0/1).  Continuous treatments are
        supported by the causal forest itself; doubly-robust averages
        require a binary treatment.
    honest : bool, default=True
        grf ``honesty``: grow the tree on one half of the drawn clusters and
        estimate leaves on the other.  The nuisance forests stay honest
        under ``honest=False``, as in grf.
    bootstrap : None
        Not used by the grf engine (trees are grown on subsamples drawn
        without replacement).  Retained for the legacy engine.
    random_state : int, optional
        Seed.  Results are reproducible for a given seed and ``n_jobs``-
        independent.
    n_jobs : int, default=-1
        Threads used to grow trees (-1 = all cores). Results do not depend
        on it: every tree draws from its own seed and the trees are
        combined in a fixed order.

        .. versionchanged:: 1.40.0
           The default was ``1``. Estimates are byte-identical for any
           value (``tests/test_treatment_effects_oct19_fixes.py``).
    verbose : int, default=0
        Verbosity level
    split_rule : {"grf", "cffe", "legacy"}, default="grf"
        ``"cffe"`` (``fe=`` forests only) replaces the GRF gradient
        criterion with the tau-heterogeneity criterion of Kattenberg,
        Scheer and Thiel (2023), the rule the ``causalfe`` package
        implements; see :func:`statspai.causal_forest`.
        ``"legacy"`` reproduces the pre-1.29 estimator and is deprecated.
    mtry : int, optional
        Mean number of candidate variables per split (grf default
        ``min(ceil(sqrt(p) + 20), p)``).  The number is drawn at every node
        (Poisson, at least 1, at most p).
    honesty_fraction : float, default=0.5
    honesty_prune_leaves : bool, default=True
    alpha : float, default=0.05
        grf ``alpha``: minimum share of the parent's treatment variation
        each child of a stabilised split must retain.
    imbalance_penalty : float, default=0.0
    stabilize_splits : bool, default=True
    ci_group_size : int, optional
        Trees per little bag (``1`` disables variance estimates).  Defaults
        to 2 when ``max_samples <= 0.5`` and to 1, with a warning, otherwise.
    equalize_cluster_weights : bool, default=False
        grf ``equalize.cluster.weights``: draw the same number of
        observations from every cluster and weight clusters equally in
        averages.
    nuisance_folds : int, default=3
        Cross-fitting folds for user-supplied nuisance estimators.
    fe : {None, "unit", "twoway"}, default=None
        Panel fixed effects removed within every node and leaf.  Requires
        ``id=`` (and ``time=`` for ``"twoway"``) at fit time; trees are
        then sampled by unit.

    Attributes
    ----------
    fitted_ : bool
        Whether the model has been fitted
    params : pd.Series
        Not applicable for non-parametric methods, returns empty Series
    std_errors : pd.Series
        Not applicable for non-parametric methods, returns empty Series
    tvalues : pd.Series
        Not applicable for non-parametric methods, returns empty Series
    pvalues : np.ndarray
        Not applicable for non-parametric methods, returns empty array
    diagnostics : dict
        Model diagnostics and fit statistics
    data_info : dict
        Information about the data used in fitting

    Notes
    -----
    This implementation is inspired by the EconML library's CausalForestDML
    but adapted to fit the StatsPAI architecture and interface.

    .. versionchanged:: 1.62.0
        The little-bag variance of an effect is no longer set to zero below
        1e-10, which is a standard error of 1e-5 and common when the outcome is
        a share.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from statspai.forest import CausalForest
    >>>
    >>> # Generate sample data
    >>> np.random.seed(42)
    >>> n = 1000
    >>> X = np.random.normal(0, 1, (n, 3))
    >>> T = np.random.binomial(1, 0.5, n)
    >>> Y = X[:, 0] * T + X[:, 1] + np.random.normal(0, 1, n)
    >>> data = pd.DataFrame({
    ...     'Y': Y, 'T': T, 'X1': X[:, 0], 'X2': X[:, 1], 'X3': X[:, 2]
    ... })
    >>>
    >>> # Fit Causal Forest
    >>> cf = CausalForest(n_estimators=50, random_state=42)
    >>> cf = cf.fit('Y ~ T | X1 + X2 + X3', data=data)  # returns self
    >>> cf
    CausalForest(fitted=True, n_estimators=50)
    >>>
    >>> # Estimate treatment effects
    >>> cate = cf.effect(data[['X1', 'X2', 'X3']])
    >>> cate.shape
    (1000,)
    >>> ate = float(cate.mean())  # average treatment effect
    """

    def __init__(
        self,
        n_estimators: int = 2000,
        min_samples_leaf: int = 5,
        max_depth: Optional[int] = None,
        max_samples: float = 0.5,
        model_y: Optional[BaseEstimator] = None,
        model_t: Optional[BaseEstimator] = None,
        discrete_treatment: bool = True,
        honest: bool = True,
        bootstrap: Optional[bool] = None,
        random_state: Optional[int] = None,
        n_jobs: int = -1,
        verbose: int = 0,
        split_rule: str = "grf",
        mtry: Optional[int] = None,
        honesty_fraction: float = 0.5,
        honesty_prune_leaves: bool = True,
        alpha: float = 0.05,
        imbalance_penalty: float = 0.0,
        stabilize_splits: bool = True,
        ci_group_size: Optional[int] = None,
        equalize_cluster_weights: bool = False,
        nuisance_folds: int = 3,
        fe: Optional[str] = None,
    ):
        self.split_rule = split_rule
        self.mtry = mtry
        self.honesty_fraction = honesty_fraction
        self.honesty_prune_leaves = honesty_prune_leaves
        self.alpha = alpha
        self.imbalance_penalty = imbalance_penalty
        self.stabilize_splits = stabilize_splits
        self.ci_group_size = ci_group_size
        self.equalize_cluster_weights = equalize_cluster_weights
        self.nuisance_folds = nuisance_folds
        self.fe = fe
        self._user_model_y = model_y is not None
        self._user_model_t = model_t is not None
        self._engine: Any = None
        self._oob_tau: Optional[np.ndarray] = None
        self._oob_var: Optional[np.ndarray] = None
        self._clusters: Optional[np.ndarray] = None
        self._observation_weight: Optional[np.ndarray] = None
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.max_samples = max_samples
        self.model_y: BaseEstimator
        self.model_t: BaseEstimator
        self.discrete_treatment = discrete_treatment
        self.honest = honest
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

        # Initialize default models if not provided
        if model_y is None:
            self.model_y = RandomForestRegressor(
                n_estimators=100, random_state=random_state
            )
        else:
            self.model_y = model_y
        if model_t is not None:
            self.model_t = model_t
        else:
            if discrete_treatment:
                self.model_t = RandomForestClassifier(
                    n_estimators=100, random_state=random_state
                )
            else:
                self.model_t = RandomForestRegressor(
                    n_estimators=100, random_state=random_state
                )

        # Initialize internal state
        self.fitted_ = False
        self._forest: Optional[List[DecisionTreeRegressor]] = None
        self._treatment_values: Optional[np.ndarray] = None
        self._feature_names: Optional[List[str]] = None
        # Names of the w= columns when fitted through the column interface.
        self._control_names: List[str] = []

    @accepts_aliases(unit="id")
    def fit(  # type: ignore[override]
        self,
        formula: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        Y: Optional[np.ndarray] = None,
        T: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        W: Optional[np.ndarray] = None,
        clusters: Optional[Any] = None,
        Y_hat: Optional[Any] = None,
        W_hat: Optional[Any] = None,
        id: Optional[Any] = None,
        time: Optional[Any] = None,
    ) -> "CausalForest":
        """
        Fit the Causal Forest model

        Parameters
        ----------
        formula : str, optional
            Formula specification in the form "Y ~ T | X1 + X2 + ... [| W1 + W2 + ...]"
            where Y is outcome, T is treatment, X are effect modifiers, W are covariates
        data : pd.DataFrame, optional
            Data containing all variables if using formula interface
        Y : array-like, optional
            Outcome variable (n_samples,)
        T : array-like, optional
            Treatment variable (n_samples,)
        X : array-like, optional
            Effect modifier variables (n_samples, n_features)
        W : array-like, optional
            Control variables for confounding adjustment (n_samples, n_controls)
        clusters : array-like, optional
            Cluster ids (grf ``clusters``).  Trees are subsampled, split
            into honest halves, and cross-fitted by cluster, and averages
            report cluster-robust standard errors.  With ``fe`` set it
            defaults to ``id``.
        Y_hat, W_hat : array-like or scalar, optional
            Precomputed nuisances ``E[Y | X, W]`` and ``E[T | X, W]``; must be
            out-of-sample (cross-fitted or out-of-bag) predictions.
        id, time : array-like, optional
            Panel unit and period identifiers for ``fe="unit"`` /
            ``fe="twoway"`` (``unit=`` is accepted as an alias of ``id``).

        Returns
        -------
        self : CausalForest
            Fitted estimator
        """
        self._validate_fit_controls()
        split_rule = self._resolve_split_rule()

        # Parse inputs
        if formula is not None and data is not None:
            Y, T, X, W = self._parse_formula_inputs(formula, data)
        elif Y is not None and T is not None and X is not None:
            self._feature_names = None
            Y, T, X, W = self._validate_array_inputs(Y, T, X, W)
        else:
            raise ValueError(
                "Must provide either (formula, data) or (Y, T, X) arguments"
            )

        # Validate inputs
        try:
            Y = np.asarray(Y, dtype=float).ravel()
            T = np.asarray(T, dtype=float).ravel()
            X = np.asarray(X, dtype=float)
            if W is not None:
                W = np.asarray(W, dtype=float)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "CausalForest.fit() requires numeric Y, T, X, and W inputs.",
                recovery_hint=(
                    "Convert the outcome, treatment, effect modifiers, and "
                    "controls to numeric columns before fitting."
                ),
            ) from exc

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim != 2:
            raise MethodIncompatibility(
                "CausalForest.fit(): X must be a 1D or 2D numeric array.",
                recovery_hint="Pass X shaped (n_samples, n_features).",
                diagnostics={"x_ndim": int(X.ndim)},
            )
        if W is not None and W.ndim == 1:
            W = W.reshape(-1, 1)
        elif W is not None and W.ndim != 2:
            raise MethodIncompatibility(
                "CausalForest.fit(): W must be a 1D or 2D numeric array.",
                recovery_hint="Pass W shaped (n_samples, n_controls).",
                diagnostics={"w_ndim": int(W.ndim)},
            )

        n_samples = len(Y)
        if len(T) != n_samples or len(X) != n_samples:
            raise MethodIncompatibility(
                "CausalForest.fit(): Y, T, and X must have the same row count.",
                recovery_hint="Align all fit inputs to the same sample.",
                diagnostics={
                    "n_y": int(len(Y)),
                    "n_t": int(len(T)),
                    "n_x": int(len(X)),
                },
            )
        if W is not None and len(W) != n_samples:
            raise MethodIncompatibility(
                "CausalForest.fit(): W must have the same row count as Y.",
                recovery_hint="Align covariates to the outcome sample.",
                diagnostics={"n_y": int(len(Y)), "n_w": int(len(W))},
            )
        if n_samples < 3:
            raise DataInsufficient(
                "CausalForest.fit() needs at least 3 rows for cross-fitting.",
                recovery_hint="Use at least 3 complete observations.",
                diagnostics={"nobs": int(n_samples)},
            )
        if X.shape[1] == 0:
            raise MethodIncompatibility(
                "CausalForest.fit(): X must contain at least one feature.",
                recovery_hint="Pass at least one effect modifier column.",
            )
        if not np.isfinite(Y).all():
            raise MethodIncompatibility(
                "CausalForest.fit(): outcome contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite outcome rows.",
            )
        if not np.isfinite(T).all():
            raise MethodIncompatibility(
                "CausalForest.fit(): treatment contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite treatment rows.",
            )
        if not np.isfinite(X).all():
            raise MethodIncompatibility(
                "CausalForest.fit(): X contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite effect modifiers.",
            )
        if W is not None and not np.isfinite(W).all():
            raise MethodIncompatibility(
                "CausalForest.fit(): W contains NaN or infinite values.",
                recovery_hint="Drop or impute non-finite covariates.",
            )
        n_tree_samples = int(float(self.max_samples) * n_samples)
        min_tree_samples = 2 if self.honest else 1
        if n_tree_samples < min_tree_samples:
            raise DataInsufficient(
                "CausalForest.fit(): max_samples leaves too few rows per tree.",
                recovery_hint=(
                    "Increase max_samples or fit on more observations so each "
                    "tree has enough rows."
                ),
                diagnostics={
                    "nobs": int(n_samples),
                    "max_samples": float(self.max_samples),
                    "rows_per_tree": int(n_tree_samples),
                    "minimum_rows_per_tree": min_tree_samples,
                },
            )

        # Store data info
        self.data_info = {
            "nobs": n_samples,
            "n_features": X.shape[1],
            "n_controls": W.shape[1] if W is not None else 0,
            "treatment_values": np.unique(T),
        }

        treatment_values = np.unique(T)
        self._treatment_values = treatment_values
        self.data_info["treatment_values"] = treatment_values
        if self._feature_names is None or len(self._feature_names) != X.shape[1]:
            self._feature_names = [f"X{i}" for i in range(X.shape[1])]
        self._X_original = X.copy()
        self._T_original = T.copy()
        self._Y_original = Y.copy()
        # Kept so that sample-splitting diagnostics can refit the same forest.
        self._W_original = None if W is None else W.copy()

        # Validate treatment
        if self.discrete_treatment:
            if len(treatment_values) < 2:
                raise DataInsufficient(
                    "CausalForest.fit() needs two treatment values.",
                    recovery_hint="Provide both treated and control observations.",
                    diagnostics={"treatment_values": treatment_values.tolist()},
                )
            if len(treatment_values) > 2:
                raise MethodIncompatibility(
                    "CausalForest.fit() currently supports binary treatment only.",
                    recovery_hint=(
                        "Use sp.multi_arm_forest() for multi-arm treatments or "
                        "fit separate binary contrasts."
                    ),
                    diagnostics={"treatment_values": treatment_values.tolist()},
                    alternative_functions=["sp.multi_arm_forest"],
                )
            if not np.array_equal(treatment_values, np.array([0.0, 1.0])):
                raise MethodIncompatibility(
                    "CausalForest.fit() expects binary treatment coded as 0/1.",
                    recovery_hint="Recode the control group to 0 and treated group to 1.",
                    diagnostics={"treatment_values": treatment_values.tolist()},
                )
            _, treatment_counts = np.unique(T, return_counts=True)
            if np.min(treatment_counts) < 3:
                raise DataInsufficient(
                    "CausalForest.fit() needs at least 3 observations per "
                    "treatment group for 3-fold cross-fitting.",
                    recovery_hint=(
                        "Add observations or reduce the estimator to a design "
                        "that does not require 3-fold nuisance cross-fitting."
                    ),
                    diagnostics={
                        "treatment_values": treatment_values.tolist(),
                        "counts": treatment_counts.tolist(),
                    },
                )
        elif np.var(T) <= 1e-12:
            raise DataInsufficient(
                "CausalForest.fit() needs treatment variation.",
                recovery_hint="Provide a non-constant continuous treatment.",
            )

        if split_rule in ("grf", "cffe"):
            return self._fit_grf_path(
                Y,
                T,
                X,
                W,
                clusters=clusters,
                Y_hat=Y_hat,
                W_hat=W_hat,
                unit=id,
                time=time,
            )
        if clusters is not None or id is not None or Y_hat is not None:
            raise MethodIncompatibility(
                "CausalForest.fit(): clusters, panel ids and precomputed "
                "nuisances require split_rule='grf'.",
                recovery_hint="Drop split_rule='legacy' to use these options.",
            )

        # Step 1: Fit first stage models (Double ML approach)
        # This follows the EconML CausalForestDML implementation
        if self.verbose > 0:
            print("Fitting first stage models...")

        # Prepare features for first stage
        first_stage_features = X if W is None else np.hstack([X, W])

        # Fit outcome model
        if self.verbose > 0:
            print("  Fitting outcome model...")
        self.model_y.fit(first_stage_features, Y)
        Y_pred = cross_val_predict(
            self.model_y, first_stage_features, Y, cv=3, n_jobs=self.n_jobs
        )
        Y_residual = Y - Y_pred

        # Fit treatment model
        if self.verbose > 0:
            print("  Fitting treatment model...")
        self.model_t.fit(first_stage_features, T)
        if self.discrete_treatment:
            T_pred = cross_val_predict(
                self.model_t,
                first_stage_features,
                T,
                cv=3,
                method="predict_proba",
                n_jobs=self.n_jobs,
            )
            if T_pred.ndim == 2 and T_pred.shape[1] == 2:
                # Binary case - use probability of positive class (class 1)
                T_pred = T_pred[:, 1]
                T_residual = T - T_pred
            elif T_pred.ndim == 1 or T_pred.shape[1] == 1:
                # Single class case
                T_pred = T_pred.ravel()
                T_residual = T - T_pred
            else:
                # Multi-class case - use one-hot encoding
                T_onehot = np.zeros((len(T), len(self._treatment_values)))
                for i, val in enumerate(self._treatment_values):
                    T_onehot[T == val, i] = 1
                T_residual = T_onehot - T_pred
        else:
            T_pred = cross_val_predict(
                self.model_t, first_stage_features, T, cv=3, n_jobs=self.n_jobs
            )
            T_residual = T - T_pred

        # Stash cross-fitted nuisance predictions for downstream inference
        # (used by :func:`forest_inference.calibration_test` / :func:`rate`).
        self._m_insample = Y_pred
        self._e_insample = T_pred if np.asarray(T_pred).ndim == 1 else T_pred[:, 0]

        # Step 2: Fit causal forest on residuals
        if self.verbose > 0:
            print("Fitting causal forest...")

        self._forest = self._fit_causal_forest(X, T_residual, Y_residual)

        # Mark as fitted
        self.fitted_ = True

        # Store results for compatibility with EconometricResults
        # For non-parametric methods, we don't have traditional parameters
        self.params = pd.Series([], dtype=float)
        self.std_errors = pd.Series([], dtype=float)
        self.tvalues = pd.Series([], dtype=float)
        self.pvalues = np.array([])

        # Compute diagnostics
        ate = self.effect(X).mean()
        self.diagnostics = {
            "method": "Causal Forest",
            "engine": "legacy",
            "split_rule": "legacy",
            "n_estimators": self.n_estimators,
            "n_features": X.shape[1],
            "average_treatment_effect": ate,
            "treatment_type": "discrete" if self.discrete_treatment else "continuous",
        }
        self._record_nuisance_overlap()

        return self

    def _resolve_split_rule(self) -> str:
        rule = str(self.split_rule).lower().strip()
        if rule not in ("grf", "cffe", "legacy"):
            raise MethodIncompatibility(
                "CausalForest: split_rule must be 'grf', 'cffe' or 'legacy'.",
                recovery_hint="Use the default split_rule='grf'.",
                diagnostics={"split_rule": self.split_rule},
            )
        if rule == "cffe":
            if self.fe is None:
                raise MethodIncompatibility(
                    "CausalForest: split_rule='cffe' is the tau-heterogeneity "
                    "criterion of a causal forest with fixed effects.",
                    recovery_hint=(
                        "Pass fe='twoway' (with id= and time=), or use "
                        "split_rule='grf'."
                    ),
                )
            deep = self.max_depth is None or int(self.max_depth) > 6
            if int(self.min_samples_leaf) < 20 and deep:
                warnings.warn(
                    "CausalForest(split_rule='cffe') with StatsPAI's default "
                    "tree size: the tau-heterogeneity criterion compares leaf "
                    "ratios and was designed for the shallow, large-leaf trees "
                    "of its reference implementation. In StatsPAI's simulations "
                    "(the causalfe package's own DGP, 15 replications) its CATE "
                    "RMSE was 0.74 with min_samples_leaf=5 and no depth cap "
                    "against 0.53 with min_samples_leaf=20, max_depth=4 (the "
                    "GRF criterion: 0.50 either way). Pass those settings to "
                    "reproduce the reference implementation.",
                    AssumptionWarning,
                    stacklevel=3,
                )
        if rule == "legacy":
            warnings.warn(
                "CausalForest(split_rule='legacy') reproduces the pre-1.29 "
                "estimator, which grew scikit-learn regression trees on the "
                "treatment residual instead of splitting on treatment-effect "
                "heterogeneity, and used in-sample predictions for "
                "inference. It is deprecated and will be removed in a "
                "future release; see MIGRATION.md.",
                DeprecationWarning,
                stacklevel=3,
            )
            if self.fe is not None:
                raise MethodIncompatibility(
                    "CausalForest: fe= requires split_rule='grf'.",
                    recovery_hint="Drop split_rule='legacy'.",
                )
        else:
            if self.bootstrap:
                raise MethodIncompatibility(
                    "CausalForest: bootstrap=True is not supported by the "
                    "GRF engine, whose honesty and variance theory require "
                    "subsampling without replacement.",
                    recovery_hint="Leave bootstrap unset (None).",
                )
            if self.fe not in (None, "unit", "twoway"):
                raise MethodIncompatibility(
                    "CausalForest: fe must be None, 'unit' or 'twoway'.",
                    recovery_hint="Use fe='twoway' for unit and period effects.",
                    diagnostics={"fe": self.fe},
                )
            if self.ci_group_size is None:
                if float(self.max_samples) > 0.5:
                    warnings.warn(
                        "CausalForest: max_samples > 0.5 leaves no room for "
                        "little bags, so CATE variance estimates are "
                        "disabled (ci_group_size=1). Use max_samples <= 0.5 "
                        "for effect_interval() / effect_variance().",
                        AssumptionWarning,
                        stacklevel=3,
                    )
                    self.ci_group_size = 1
                else:
                    self.ci_group_size = 2
            for name in ("ci_group_size", "nuisance_folds"):
                value = getattr(self, name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, np.integer))
                    or int(value) < 1
                ):
                    raise MethodIncompatibility(
                        f"CausalForest: {name} must be a positive integer.",
                        recovery_hint=f"Use {name} >= 1.",
                        diagnostics={name: value},
                    )
            if int(self.nuisance_folds) < 2 and (
                self._user_model_y or self._user_model_t
            ):
                raise MethodIncompatibility(
                    "CausalForest: nuisance_folds must be >= 2 for "
                    "user-supplied nuisance models.",
                    recovery_hint="Use nuisance_folds=3 or more.",
                )
            if int(self.ci_group_size) > 1 and float(self.max_samples) > 0.5:
                raise MethodIncompatibility(
                    "CausalForest: max_samples must be at most 0.5 when "
                    "ci_group_size > 1 (little bags draw half-samples).",
                    recovery_hint=(
                        "Use max_samples <= 0.5, or ci_group_size=1 to "
                        "disable variance estimates."
                    ),
                    diagnostics={
                        "max_samples": self.max_samples,
                        "ci_group_size": self.ci_group_size,
                    },
                )
            if not 0.0 < float(self.honesty_fraction) < 1.0:
                raise MethodIncompatibility(
                    "CausalForest: honesty_fraction must be in (0, 1).",
                    recovery_hint="Use honesty_fraction=0.5.",
                )
            if not 0.0 <= float(self.alpha) < 0.25:
                raise MethodIncompatibility(
                    "CausalForest: alpha must be in [0, 0.25).",
                    recovery_hint="Use alpha=0.05.",
                )
            if float(self.imbalance_penalty) < 0.0:
                raise MethodIncompatibility(
                    "CausalForest: imbalance_penalty must be non-negative.",
                    recovery_hint="Use imbalance_penalty=0.",
                )
            if self.mtry is not None and (
                isinstance(self.mtry, bool)
                or not isinstance(self.mtry, (int, np.integer))
                or int(self.mtry) < 1
            ):
                raise MethodIncompatibility(
                    "CausalForest: mtry must be None or a positive integer.",
                    recovery_hint="Leave mtry=None for the default.",
                )
        return rule

    def _fit_grf_path(
        self,
        Y: np.ndarray,
        T: np.ndarray,
        X: np.ndarray,
        W: Optional[np.ndarray],
        *,
        clusters: Any,
        Y_hat: Any,
        W_hat: Any,
        unit: Any,
        time: Any,
    ) -> "CausalForest":
        from . import _grf_fit
        from ._panel_forest import fit_fe

        if self.fe is None and (unit is not None or time is not None):
            raise MethodIncompatibility(
                "CausalForest.fit(): id= / time= are only used with fe=.",
                recovery_hint=(
                    "Pass fe='twoway' (or 'unit') to remove panel fixed "
                    "effects, or use clusters=<unit ids> to cluster a pooled "
                    "forest."
                ),
            )
        if self.fe is not None:
            diagnostics = fit_fe(
                self,
                Y,
                T,
                X,
                W,
                clusters=clusters,
                Y_hat=Y_hat,
                W_hat=W_hat,
                unit=unit,
                time=time,
            )
        else:
            diagnostics = _grf_fit.fit_grf(
                self, Y, T, X, W, clusters=clusters, Y_hat=Y_hat, W_hat=W_hat
            )
        self.fitted_ = True
        self.params = pd.Series([], dtype=float)
        self.std_errors = pd.Series([], dtype=float)
        self.tvalues = pd.Series([], dtype=float)
        self.pvalues = np.array([])
        oob = np.asarray(self._oob_tau, dtype=float)
        self.diagnostics = {
            "method": "Causal Forest",
            "engine": "grf",
            "split_rule": self._resolve_split_rule(),
            "fe": self.fe,
            "n_estimators": int(self._engine.num_trees),
            "n_features": X.shape[1],
            # Plug-in mean of the out-of-bag CATE predictions (descriptive).
            "average_treatment_effect": float(np.nanmean(oob)),
            "treatment_type": "discrete" if self.discrete_treatment else "continuous",
            **diagnostics,
        }
        self._record_nuisance_overlap()
        return self

    #: Propensities outside this interval count as near-violations of
    #: overlap for the fit-time diagnostic below.
    NUISANCE_OVERLAP_BOUNDS: Tuple[float, float] = (0.01, 0.99)
    #: Warn when more than this share of the forest's internal propensities
    #: fall outside ``NUISANCE_OVERLAP_BOUNDS``.
    NUISANCE_OVERLAP_MAX_SHARE: float = 0.05

    def _record_nuisance_overlap(self) -> None:
        """Fit-time overlap check on the forest's own propensity ``W_hat``.

        The doubly robust averages (``ate()``, ``att()``,
        ``average_treatment_effect()``) divide by ``W_hat`` and
        ``1 - W_hat``. When many of the internal out-of-bag / cross-fitted
        propensities sit near 0 or 1 those averages are driven by a handful
        of units, and nothing in the point estimate says so. This records
        ``diagnostics["nuisance_overlap"]`` and emits an
        :class:`~statspai.AssumptionWarning` when the share outside
        ``NUISANCE_OVERLAP_BOUNDS`` exceeds ``NUISANCE_OVERLAP_MAX_SHARE``.
        It reads the nuisances only; no estimate changes.
        """
        lo, hi = self.NUISANCE_OVERLAP_BOUNDS
        info: Dict[str, Any] = {
            "bounds": (float(lo), float(hi)),
            "max_share": float(self.NUISANCE_OVERLAP_MAX_SHARE),
        }
        tv = np.asarray(getattr(self, "_treatment_values", []), dtype=float)
        binary = (
            bool(self.discrete_treatment)
            and tv.size == 2
            and set(tv.tolist()) == {0.0, 1.0}
        )
        e_raw = getattr(self, "_e_insample", None)
        if getattr(self, "fe", None) is not None:
            info.update(
                applicable=False,
                reason="fe= forest: W_hat is a within-transformed treatment "
                "prediction, not a propensity",
            )
        elif not binary or e_raw is None:
            info.update(
                applicable=False,
                reason="treatment is not binary 0/1; W_hat is not a propensity",
            )
        else:
            e = np.asarray(e_raw, dtype=float).ravel()
            n_lo = int(np.sum(e < lo))
            n_hi = int(np.sum(e > hi))
            share = (n_lo + n_hi) / max(e.size, 1)
            flagged = share > self.NUISANCE_OVERLAP_MAX_SHARE
            info.update(
                applicable=True,
                n=int(e.size),
                n_below=n_lo,
                n_above=n_hi,
                share_outside=float(share),
                min=float(np.min(e)),
                max=float(np.max(e)),
                n_at_zero=int(np.sum(e <= 0.0)),
                n_at_one=int(np.sum(e >= 1.0)),
                warning=flagged,
            )
            if flagged:
                warnings.warn(
                    f"CausalForest: {n_lo + n_hi}/{e.size} "
                    f"({100 * share:.1f}%) of the forest's internal "
                    f"propensities W_hat lie outside [{lo}, {hi}] "
                    f"(min {info['min']:.3g}, max {info['max']:.3g}). The "
                    "doubly robust ATE / ATT divide by W_hat and 1 - W_hat, "
                    "so they rest on a few units and may be unstable. Inspect "
                    "cf.get_nuisances() / cf.diagnostics['nuisance_overlap'], "
                    "consider target_sample='overlap', trimming, or a "
                    "smoother propensity model (model_t= or W_hat=).",
                    AssumptionWarning,
                    stacklevel=_external_stacklevel(),
                )
        self.diagnostics = dict(self.diagnostics or {})
        self.diagnostics["nuisance_overlap"] = info

    def get_nuisances(self) -> Dict[str, Any]:
        """Return the forest's internal nuisance predictions (read-only copies).

        Returns
        -------
        dict
            ``"Y_hat"``: ``E[Y | X, W]`` and ``"W_hat"``: ``E[T | X, W]``
            (the propensity for a binary treatment) for every training row,
            exactly the arrays the forest was grown on and the doubly robust
            averages use -- out-of-bag regression-forest predictions by
            default, cross-fitted ``model_y`` / ``model_t`` predictions, or
            the caller's ``Y_hat`` / ``W_hat``. The arrays are copies with
            ``writeable=False``. ``"source"`` says which, and ``"overlap"``
            is ``diagnostics["nuisance_overlap"]``.

        Examples
        --------
        >>> import numpy as np
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(300, 2))
        >>> T = rng.binomial(1, 0.5, size=300)
        >>> Y = X[:, 0] * T + rng.normal(size=300)
        >>> cf = sp.causal_forest(Y=Y, T=T, X=X, n_estimators=100,
        ...                       random_state=0)
        >>> nu = cf.get_nuisances()
        >>> nu["W_hat"].shape
        (300,)
        """
        if not getattr(self, "fitted_", False):
            raise MethodIncompatibility(
                "CausalForest.get_nuisances() requires a fitted forest.",
                recovery_hint="Call fit() (or sp.causal_forest()) first.",
            )
        out: Dict[str, Any] = {}
        for key, attr in (("Y_hat", "_m_insample"), ("W_hat", "_e_insample")):
            arr = np.array(getattr(self, attr), dtype=float, copy=True)
            arr.setflags(write=False)
            out[key] = arr
        diag = self.diagnostics or {}
        out["source"] = dict(
            diag.get("nuisance_source")
            or {
                "Y_hat": "legacy cross_val_predict",
                "W_hat": "legacy cross_val_predict",
            }
        )
        out["overlap"] = dict(diag.get("nuisance_overlap") or {})
        return out

    def _parse_formula_inputs(
        self, formula: str, data: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Parse formula inputs to extract Y, T, X, W arrays"""
        # Parse formula: "Y ~ T | X1 + X2 + ... [| W1 + W2 + ...]"
        parts = formula.split("|")
        if len(parts) < 2:
            raise ValueError(
                "Formula must have format 'Y ~ T | X1 + X2 + ...' or "
                "'Y ~ T | X1 + X2 + ... | W1 + W2 + ...'"
            )

        # Parse outcome and treatment
        yt_part = parts[0].strip()
        if "~" not in yt_part:
            raise ValueError(
                "Formula must contain '~' to separate outcome and treatment"
            )

        y_name, t_name = yt_part.split("~")
        y_name = y_name.strip()
        t_name = t_name.strip()

        # Parse effect modifiers (X)
        x_part = parts[1].strip()
        x_names = [name.strip() for name in x_part.split("+")]

        # Parse covariates (W) if provided
        w_names = []
        if len(parts) > 2:
            w_part = parts[2].strip()
            w_names = [name.strip() for name in w_part.split("+")]

        # Extract data
        missing = [c for c in [y_name, t_name, *w_names] if c not in data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                list(dict.fromkeys(missing)),
                data.columns,
                context="CausalForest.fit()",
                extra_diagnostics={"formula": formula},
            )
        Y = data[y_name].values
        T = data[t_name].values
        W = data[w_names].values if w_names else None
        # Effect modifiers may be categorical: one 0/1 column per level.
        from ._grf_family import one_hot_covariates

        x_block, x_names = one_hot_covariates(data, x_names, "CausalForest.fit()")
        X = x_block.values

        # Store feature names for later use
        self._feature_names = x_names

        return Y, T, X, W

    def _validate_array_inputs(
        self, Y: np.ndarray, T: np.ndarray, X: np.ndarray, W: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Validate direct array inputs"""
        Y = np.asarray(Y)
        T = np.asarray(T)
        X = np.asarray(X)
        if W is not None:
            W = np.asarray(W)
        return Y, T, X, W

    def _validate_fit_controls(self) -> None:
        """Validate scalar covariates before fitting expensive nuisance models."""
        if (
            not isinstance(self.n_estimators, (int, np.integer))
            or isinstance(self.n_estimators, bool)
            or int(self.n_estimators) < 1
        ):
            raise MethodIncompatibility(
                "CausalForest.fit(): n_estimators must be a positive integer.",
                recovery_hint="Use n_estimators >= 1.",
                diagnostics={"n_estimators": self.n_estimators},
            )
        if (
            not isinstance(self.min_samples_leaf, (int, np.integer))
            or isinstance(self.min_samples_leaf, bool)
            or int(self.min_samples_leaf) < 1
        ):
            raise MethodIncompatibility(
                "CausalForest.fit(): min_samples_leaf must be a positive integer.",
                recovery_hint="Use min_samples_leaf >= 1.",
                diagnostics={"min_samples_leaf": self.min_samples_leaf},
            )
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer))
            or isinstance(self.max_depth, bool)
            or int(self.max_depth) < 1
        ):
            raise MethodIncompatibility(
                "CausalForest.fit(): max_depth must be None or a positive integer.",
                recovery_hint="Use max_depth=None or max_depth >= 1.",
                diagnostics={"max_depth": self.max_depth},
            )
        try:
            max_samples = float(self.max_samples)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "CausalForest.fit(): max_samples must be a finite fraction.",
                recovery_hint="Use a scalar max_samples in the interval (0, 1].",
                diagnostics={"max_samples": self.max_samples},
            ) from exc
        if not np.isfinite(max_samples) or not 0.0 < max_samples <= 1.0:
            raise MethodIncompatibility(
                "CausalForest.fit(): max_samples must be in the interval (0, 1].",
                recovery_hint="Use a scalar max_samples such as 0.5 or 1.0.",
                diagnostics={"max_samples": self.max_samples},
            )

    def _prepare_effect_matrix(self, data: Any, *, context: str) -> np.ndarray:
        """Validate prediction/effect inputs against the fitted feature schema."""
        expected = None
        if hasattr(self, "data_info"):
            expected = int(self.data_info.get("n_features", 0))
        feature_names = list(getattr(self, "_feature_names", []) or [])

        if isinstance(data, pd.DataFrame):
            if feature_names:
                # A forest fitted on a categorical column carries one
                # feature per level, ``col[level]``; rebuild those from
                # ``data[col]`` (an unseen level is an error).
                from ._grf_family import one_hot_newdata

                data = one_hot_newdata(data, feature_names)
                missing = [name for name in feature_names if name not in data.columns]
                if missing:
                    raise ColumnNotFound.from_missing(
                        missing,
                        data.columns,
                        message=(
                            f"{context}: missing effect-modifier column(s) "
                            f"{missing}."
                        ),
                        extra_hint=(
                            "Pass a DataFrame containing the same effect "
                            "modifier columns used at fit time."
                        ),
                    )
                selected = data[feature_names]
            else:
                selected = data.select_dtypes(include=[np.number])
                if selected.shape[1] == 0:
                    raise MethodIncompatibility(
                        f"{context}: no numeric effect-modifier columns found.",
                        recovery_hint=(
                            "Pass numeric effect modifiers or fit with a formula "
                            "so column names can be reused."
                        ),
                    )
            try:
                X = selected.to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    f"{context}: effect-modifier columns must be numeric.",
                    recovery_hint=(
                        "Convert prediction columns to numeric values before "
                        "calling predict() or effect()."
                    ),
                    diagnostics={"columns": list(selected.columns)},
                ) from exc
        else:
            try:
                X = np.asarray(data, dtype=float)
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    f"{context}: effect modifiers must be numeric.",
                    recovery_hint=(
                        "Pass a numeric array or a DataFrame with the fitted "
                        "effect-modifier columns."
                    ),
                ) from exc

        if X.ndim == 1:
            if expected is not None and expected > 1 and X.size == expected:
                X = X.reshape(1, -1)
            elif expected in (None, 0, 1):
                X = X.reshape(-1, 1)
            else:
                raise MethodIncompatibility(
                    f"{context}: one-dimensional input has {X.size} values, "
                    f"but the model was fit with {expected} features.",
                    recovery_hint=(
                        "Pass a two-dimensional array with one row per "
                        "prediction sample."
                    ),
                    diagnostics={
                        "n_values": int(X.size),
                        "expected_features": expected,
                    },
                )
        elif X.ndim != 2:
            raise MethodIncompatibility(
                f"{context}: effect modifiers must be a 1D or 2D array.",
                recovery_hint="Pass an array shaped (n_samples, n_features).",
                diagnostics={"ndim": int(X.ndim)},
            )

        if X.shape[0] == 0:
            raise DataInsufficient(
                f"{context}: no prediction rows were supplied.",
                recovery_hint="Pass at least one row of effect modifiers.",
            )
        if expected not in (None, 0) and X.shape[1] != expected:
            raise MethodIncompatibility(
                f"{context}: expected {expected} effect-modifier column(s), "
                f"got {X.shape[1]}.",
                recovery_hint=(
                    "Use the same number and order of effect modifiers used "
                    "when fitting the causal forest."
                ),
                diagnostics={
                    "expected_features": expected,
                    "observed_features": int(X.shape[1]),
                },
            )
        if not np.isfinite(X).all():
            raise MethodIncompatibility(
                f"{context}: effect modifiers contain NaN or infinite values.",
                recovery_hint=(
                    "Drop or impute non-finite prediction rows before calling "
                    "predict() or effect()."
                ),
            )
        return np.asarray(X, dtype=float)

    def _fit_causal_forest(
        self, X: np.ndarray, T_residual: np.ndarray, Y_residual: np.ndarray
    ) -> List[DecisionTreeRegressor]:
        """
        Fit the causal forest using honest estimation

        This is the core of the causal forest algorithm, implementing honest
        random forests as described in Wager & Athey (2018).
        """
        n_samples, n_features = X.shape
        trees = []

        # Set random seed for reproducibility
        rng = np.random.RandomState(self.random_state)

        for tree_idx in range(self.n_estimators):
            if self.verbose > 1 and tree_idx % 50 == 0:
                print(f"  Fitting tree {tree_idx + 1}/{self.n_estimators}")

            # Sample for this tree
            if self.bootstrap is None or self.bootstrap:
                n_tree_samples = int(self.max_samples * n_samples)
                tree_indices = rng.choice(n_samples, n_tree_samples, replace=True)
            else:
                n_tree_samples = int(self.max_samples * n_samples)
                tree_indices = rng.choice(n_samples, n_tree_samples, replace=False)

            # Honest estimation: split samples for tree building and effect estimation
            if self.honest:
                split_idx = len(tree_indices) // 2
                build_indices = tree_indices[:split_idx]
                estimate_indices = tree_indices[split_idx:]
            else:
                build_indices = tree_indices
                estimate_indices = tree_indices

            # Build tree structure using building sample
            # For simplicity, we use sklearn's DecisionTreeRegressor
            # but replace leaf predictions with causal effect estimates
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=rng.randint(0, 2**31),
                max_features="sqrt" if n_features > 1 else None,
            )

            # Fit tree on building sample
            if len(build_indices) > 0:
                # Use treatment residual as target for tree structure
                # Ensure T_residual is 1D for tree fitting
                T_build = T_residual[build_indices]
                if T_build.ndim > 1:
                    T_build = T_build.ravel()

                tree.fit(X[build_indices], T_build)

                # Replace leaf values with honest causal effect estimates
                self._replace_leaf_values_with_causal_effects(
                    tree,
                    X[estimate_indices],
                    T_residual[estimate_indices],
                    Y_residual[estimate_indices],
                )
            else:
                # Fallback if not enough samples
                T_tree = T_residual[tree_indices]
                if T_tree.ndim > 1:
                    T_tree = T_tree.ravel()
                tree.fit(X[tree_indices], T_tree)

            trees.append(tree)

        return trees

    def _replace_leaf_values_with_causal_effects(
        self,
        tree: DecisionTreeRegressor,
        X_estimate: np.ndarray,
        T_residual_estimate: np.ndarray,
        Y_residual_estimate: np.ndarray,
    ) -> None:
        """
        Replace leaf values with honest causal effect estimates

        This implements the honest estimation procedure where leaf values
        are computed using a separate sample from tree construction.
        """
        if len(X_estimate) == 0:
            return

        # Get leaf assignments for estimation sample
        leaf_ids = tree.apply(X_estimate)

        # For each leaf, compute causal effect estimate
        for leaf_id in np.unique(leaf_ids):
            leaf_mask = leaf_ids == leaf_id
            if np.sum(leaf_mask) < 2:  # Need at least 2 samples
                continue

            # Get samples in this leaf
            t_leaf = T_residual_estimate[leaf_mask]
            y_leaf = Y_residual_estimate[leaf_mask]

            # Estimate causal effect in this leaf
            if self.discrete_treatment:
                if t_leaf.ndim == 1:
                    # Binary treatment
                    if np.var(t_leaf) > 1e-8:  # Check for variation
                        # OLS slope on residualized treatment.  Use one
                        # consistent denominator; mixing np.cov's ddof=1
                        # with np.var's ddof=0 inflates small leaves.
                        t_centered = t_leaf - np.mean(t_leaf)
                        y_centered = y_leaf - np.mean(y_leaf)
                        causal_effect = np.sum(y_centered * t_centered) / np.sum(
                            t_centered**2
                        )
                    else:
                        causal_effect = 0.0
                else:
                    # Multi-class treatment - use first treatment effect
                    if np.var(t_leaf[:, 0]) > 1e-8:
                        t_centered = t_leaf[:, 0] - np.mean(t_leaf[:, 0])
                        y_centered = y_leaf - np.mean(y_leaf)
                        causal_effect = np.sum(y_centered * t_centered) / np.sum(
                            t_centered**2
                        )
                    else:
                        causal_effect = 0.0
            else:
                # Continuous treatment
                if np.var(t_leaf) > 1e-8:
                    t_centered = t_leaf - np.mean(t_leaf)
                    y_centered = y_leaf - np.mean(y_leaf)
                    causal_effect = np.sum(y_centered * t_centered) / np.sum(
                        t_centered**2
                    )
                else:
                    causal_effect = 0.0

            # Update THIS leaf's value (leaf_id is the node index in tree.tree_)
            original_shape = tree.tree_.value[leaf_id].shape
            tree.tree_.value[leaf_id] = np.full(original_shape, causal_effect)

    def effect(self, X: np.ndarray) -> np.ndarray:
        """
        Estimate conditional average treatment effects

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Effect modifier variables

        Returns
        -------
        effects : array-like, shape (n_samples,)
            Estimated conditional average treatment effects
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.effect() requires a fitted model.",
                recovery_hint="Call fit() before requesting treatment effects.",
            )

        X = self._prepare_effect_matrix(X, context="effect()")
        if self._engine is not None:
            tau, _ = self._engine.predict(X)
            return np.asarray(tau, dtype=float)
        forest = self._forest
        if forest is None:
            raise MethodIncompatibility(
                "CausalForest.effect() has no fitted forest.",
                recovery_hint="Refit the causal forest before requesting effects.",
            )

        # Average predictions across all trees
        predictions_list: List[np.ndarray] = []
        for tree in forest:
            pred = tree.predict(X)
            # Ensure pred is 1D for each tree
            if pred.ndim > 1:
                pred = pred.ravel()
            predictions_list.append(pred)

        # Return average effect across trees
        predictions = np.array(predictions_list)  # shape: (n_trees, n_samples)
        return np.asarray(np.mean(predictions, axis=0), dtype=float)

    @accepts_frames
    def predict(self, data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate treatment effect predictions (required by BaseModel)

        Parameters
        ----------
        data : pd.DataFrame, optional
            Data containing effect modifier variables. If None, uses training data.

        Returns
        -------
        np.ndarray
            Predicted treatment effects

        Notes
        -----
        This method is required by the BaseModel interface. For Causal Forest,
        "predictions" are treatment effect estimates rather than outcome predictions.
        With ``data=None`` the GRF engine returns *out-of-bag* predictions for
        the training rows (each row predicted only by trees that did not see
        it), which is what every in-sample diagnostic should use.
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.predict() requires a fitted model.",
                recovery_hint="Call fit() before requesting predictions.",
            )

        if data is None:
            if self._oob_tau is not None:
                # Training rows: out-of-bag predictions (grf ``predict()``).
                return np.asarray(self._oob_tau, dtype=float).copy()
            if hasattr(self, "_X_original"):
                X = self._X_original
            else:
                raise MethodIncompatibility(
                    "CausalForest.predict() has no training data to reuse.",
                    recovery_hint=(
                        "Pass prediction data explicitly or refit the model "
                        "with retained training data."
                    ),
                )
        else:
            X = self._prepare_effect_matrix(data, context="predict()")

        return self.effect(X)

    def effect_interval(
        self, X: np.ndarray, alpha: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pointwise confidence intervals for the CATE.

        With the GRF engine the interval is ``tau(x) +/- z * sqrt(V(x))``
        where ``V(x)`` is the bootstrap-of-little-bags variance (requires
        ``ci_group_size >= 2``).  Intervals are pointwise, not uniform.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Effect modifier variables
        alpha : float, default=0.05
            Significance level (1-alpha is confidence level)

        Returns
        -------
        lower : array-like, shape (n_samples,)
            Lower bounds of confidence intervals
        upper : array-like, shape (n_samples,)
            Upper bounds of confidence intervals
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.effect_interval() requires a fitted model.",
                recovery_hint="Call fit() before requesting intervals.",
            )
        if not np.isscalar(alpha) or not np.isfinite(float(alpha)):
            raise MethodIncompatibility(
                "effect_interval(): alpha must be a finite scalar.",
                recovery_hint="Pass a scalar alpha in the open interval (0, 1).",
            )
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                "effect_interval(): alpha must be in the open interval (0, 1).",
                recovery_hint="Use a confidence level such as alpha=0.05.",
                diagnostics={"alpha": alpha},
            )

        X = self._prepare_effect_matrix(X, context="effect_interval()")
        if self._engine is not None:
            tau, var = self._engine_variance(X, context="effect_interval()")
            z = float(_sp_stats().norm.ppf(1.0 - alpha / 2.0))
            half = z * np.sqrt(var)
            return tau - half, tau + half
        warnings.warn(
            "effect_interval() on a legacy forest returns percentiles of "
            "individual tree predictions, which are not confidence intervals "
            "for the forest's CATE; refit with split_rule='grf'.",
            DeprecationWarning,
            stacklevel=2,
        )
        forest = self._forest
        if forest is None:
            raise MethodIncompatibility(
                "CausalForest.effect_interval() has no fitted forest.",
                recovery_hint="Refit the causal forest before requesting intervals.",
            )

        # Use bootstrap of little bags approach
        # Collect predictions from each tree (which are already bootstrap samples)
        predictions_list: List[np.ndarray] = []
        for tree in forest:
            pred = tree.predict(X)
            # Ensure pred is 1D
            if pred.ndim > 1:
                pred = pred.ravel()
            predictions_list.append(pred)

        # Convert to array and ensure consistent shapes
        try:
            predictions = np.array(predictions_list)  # shape: (n_trees, n_samples)
        except ValueError:
            # Handle inconsistent shapes by ensuring all predictions have same length
            min_len = min(len(p) for p in predictions_list)
            predictions = np.array([p[:min_len] for p in predictions_list])

        # Compute percentiles across trees for each sample
        lower_percentile = 100 * alpha / 2
        upper_percentile = 100 * (1 - alpha / 2)

        lower = np.percentile(predictions, lower_percentile, axis=0)
        upper = np.percentile(predictions, upper_percentile, axis=0)

        return lower, upper

    def _engine_variance(
        self, X: Optional[np.ndarray], context: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._engine is None:
            raise MethodIncompatibility(
                f"CausalForest.{context} needs a forest fitted with "
                "split_rule='grf'.",
                recovery_hint="Refit with the default split_rule='grf'.",
            )
        if int(self.ci_group_size) < 2:
            raise MethodIncompatibility(
                f"CausalForest.{context}: variance estimates need "
                "ci_group_size >= 2.",
                recovery_hint="Refit with ci_group_size=2 (the default).",
            )
        if X is None:
            tau = np.asarray(self._oob_tau, dtype=float)
            var = np.asarray(self._oob_var, dtype=float)
        else:
            tau, var = self._engine.predict(X, estimate_variance=True)
        if np.any(~np.isfinite(var)):
            raise NumericalInstability(
                f"CausalForest.{context}: some predictions have no little bag "
                "in which every tree has a non-empty leaf, so their variance "
                "cannot be estimated.",
                recovery_hint="Increase n_estimators.",
                diagnostics={"n_undefined": int(np.sum(~np.isfinite(var)))},
            )
        return np.asarray(tau, dtype=float), np.asarray(var, dtype=float)

    def oob_effect(self) -> np.ndarray:
        """Out-of-bag CATE predictions for the training rows (GRF engine)."""
        if not self.fitted_ or self._oob_tau is None:
            raise MethodIncompatibility(
                "CausalForest.oob_effect() needs a forest fitted with "
                "split_rule='grf'.",
                recovery_hint="Fit with the default split_rule='grf'.",
            )
        return np.asarray(self._oob_tau, dtype=float).copy()

    def effect_variance(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        """Little-bag variance of the CATE at ``X`` (OOB rows when ``None``)."""
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.effect_variance() requires a fitted model.",
                recovery_hint="Call fit() first.",
            )
        X_ = (
            None
            if X is None
            else self._prepare_effect_matrix(X, context="effect_variance()")
        )
        return self._engine_variance(X_, "effect_variance()")[1]

    def _insample_effect(self, X: Optional[Any] = None) -> np.ndarray:
        """CATE for ``X``; out-of-bag when ``X`` is the training design.

        ``X=None`` or a matrix identical to the fitted effect modifiers gets
        the OOB predictions of a GRF-engine forest (in-sample predictions for
        legacy forests); any other ``X`` is predicted by the whole forest.
        """
        if X is None:
            if self._oob_tau is not None:
                return np.asarray(self._oob_tau, dtype=float)
            return self.effect(self._X_original)
        if self._oob_tau is not None:
            X_ = self._prepare_effect_matrix(X, context="effect()")
            if X_.shape == self._X_original.shape and np.array_equal(
                X_, self._X_original
            ):
                return np.asarray(self._oob_tau, dtype=float)
        return self.effect(X)

    def split_frequencies(self, max_depth: int = 4) -> pd.DataFrame:
        """Number of splits on each covariate at each depth (GRF engine)."""
        if self._engine is None:
            raise MethodIncompatibility(
                "split_frequencies() needs a forest fitted with split_rule='grf'.",
                recovery_hint="Refit with the default split_rule='grf'.",
            )
        counts = self._engine.split_frequencies(int(max_depth))
        names = self._feature_names or [f"X{j}" for j in range(counts.shape[1])]
        return pd.DataFrame(
            counts,
            columns=names,
            index=pd.Index(range(1, counts.shape[0] + 1), name="depth"),
        )

    @accepts_aliases(_strict=True, controls="covariates")
    def average_treatment_effect(
        self,
        X: Optional[np.ndarray] = None,
        T: Optional[np.ndarray] = None,
        target_sample: str = "all",
        alpha: float = 0.05,
        clip: float = 0.01,
        variance: str = "forest",
        covariates: Any = "none",
        subset: Any = None,
    ) -> Dict[str, float]:
        """GRF-style ATE/ATT/ATC/ATO aggregation of CATE predictions.

        Forests with fixed effects support ``target_sample='treated'``
        only, estimated by imputation; ``variance`` applies to them (see
        :func:`statspai.average_treatment_effect`).

        The target may be given positionally, as in grf:
        ``cf.average_treatment_effect("treated")``.
        """
        from .forest_inference import average_treatment_effect

        if isinstance(X, str):
            if T is not None or target_sample != "all":
                raise MethodIncompatibility(
                    "average_treatment_effect(): a string first argument is "
                    "the target sample; do not also pass target_sample= or T=.",
                    recovery_hint="Call cf.average_treatment_effect('treated').",
                )
            target_sample, X = X, None

        return average_treatment_effect(
            self,
            X=X,
            T=T,
            target_sample=target_sample,
            alpha=alpha,
            clip=clip,
            variance=variance,
            covariates=covariates,
            subset=subset,
        )

    @accepts_aliases(_strict=True, controls="covariates")
    def group_effects(
        self,
        by: Any = None,
        *,
        members: Any = None,
        n_groups: int = 4,
        cluster: Any = None,
        variance: str = "forest",
        alpha: float = 0.05,
        scale: str = "level",
        min_rows: int = 1,
        covariates: Any = "none",
    ) -> pd.DataFrame:
        """Average effects by group; see :func:`statspai.forest_group_effects`."""
        from .forest_heterogeneity import forest_group_effects

        return forest_group_effects(
            self,
            by,
            members=members,
            n_groups=n_groups,
            cluster=cluster,
            variance=variance,
            alpha=alpha,
            scale=scale,
            min_rows=min_rows,
            covariates=covariates,
        )

    def forest_diagnostics(
        self,
        X: Optional[np.ndarray] = None,
        T: Optional[np.ndarray] = None,
        propensity_bounds: Tuple[float, float] = (0.05, 0.95),
    ) -> Dict[str, object]:
        """Overlap and CATE-distribution diagnostics for this fitted forest."""
        from .forest_inference import forest_diagnostics

        return forest_diagnostics(
            self,
            X=X,
            T=T,
            propensity_bounds=propensity_bounds,
        )

    def summary(self) -> str:
        """
        Return a summary of the fitted model

        Returns
        -------
        summary : str
            Model summary string
        """
        if not self.fitted_:
            return "Causal Forest (not fitted)"

        ate = self.diagnostics.get("average_treatment_effect", 0)

        summary_lines = [
            "=" * 60,
            "Causal Forest Results",
            "=" * 60,
            "Method:                   Causal Forest",
            # The trees actually grown (the engine rounds the request to a
            # multiple of ci_group_size).
            "Number of trees:          "
            f"{self.diagnostics.get('n_estimators', self.n_estimators)}",
            f"Min samples per leaf:     {self.min_samples_leaf}",
            f"Max depth:                {self.max_depth or 'None'}",
            f"Max samples per tree:     {self.max_samples}",
            f"Honest estimation:        {self.honest}",
            f"Engine / split rule:      {self.diagnostics.get('split_rule', 'legacy')}",
            f"Fixed effects:            {self.fe or 'none'}",
            f"Clusters:                 {self.diagnostics.get('n_clusters') or 'none'}",
            f"Treatment type:           {self.diagnostics.get('treatment_type', 'Unknown')}",
            "",
            f"Number of observations:   {self.data_info.get('nobs', 'Unknown')}",
            f"Number of features:       {self.data_info.get('n_features', 'Unknown')}",
            f"Number of covariates:       {self.data_info.get('n_controls', 0)}",
            "",
            f"Mean CATE (plug-in):      {ate:.6f}",
            "=" * 60,
            "",
            "Note: Use .effect(X) to estimate individual treatment effects",
            "      Use .effect_interval(X) for confidence intervals",
        ]

        return "\n".join(summary_lines)

    def __str__(self) -> str:
        """String representation"""
        if self.fitted_:
            return f"CausalForest(fitted=True, n_estimators={self.n_estimators})"
        else:
            return f"CausalForest(fitted=False, n_estimators={self.n_estimators})"

    def __repr__(self) -> str:
        """Detailed string representation"""
        return self.__str__()

    # ------------------------------------------------------------------ #
    #  GRF-inspired extensions
    # ------------------------------------------------------------------ #

    def variable_importance(
        self,
        method: Optional[str] = None,
        decay_exponent: float = 2.0,
        max_depth: int = 4,
    ) -> pd.Series:
        """Variable importance of the causal forest.

        Parameters
        ----------
        method : {"split", "permutation"}, default "split"
            ``"split"`` is ``grf::variable_importance``: the depth-weighted
            share of splits on each covariate (see
            :func:`statspai.variable_importance`).  ``"permutation"`` is the
            earlier StatsPAI measure: shuffle one covariate and record the
            mean squared change of ``effect(X)`` on the training rows (which
            uses in-bag trees, so it reflects the fitted function, not
            out-of-sample relevance).

            A forest grown with ``split_rule="legacy"`` records no split
            depths; for it the default is ``"permutation"``.

            .. versionchanged:: 1.39.0
               The default is ``"split"``. It was ``"permutation"``, with a
               ``FutureWarning`` announcing the change since 1.31.
        decay_exponent, max_depth
            Options of the ``"split"`` measure.

        Returns
        -------
        pandas.Series
            Normalised importance, indexed by covariate. The permutation
            measure sums to 1; the split measure sums to 1 when every
            counted depth has at least one split, and to less otherwise (a
            depth without splits contributes zero while its weight stays in
            the normaliser, grf's convention).
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.variable_importance() requires a fitted model.",
                recovery_hint="Call fit() before computing variable importance.",
            )
        if method is None:
            from . import _grf_inference as _gi

            method = "split" if _gi.is_grf_forest(self) else "permutation"
        if method == "split":
            from .forest_tools import variable_importance as _vi

            return _vi(self, decay_exponent=decay_exponent, max_depth=max_depth)
        if method != "permutation":
            raise MethodIncompatibility(
                f"CausalForest.variable_importance(): unknown method {method!r}.",
                recovery_hint="Use method='split' or method='permutation'.",
            )
        X = self._X_original.copy()
        cate_baseline = self.effect(X)
        n, k = X.shape
        rng = np.random.default_rng(0)
        importance = np.empty(k)
        for j in range(k):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            cate_perm = self.effect(X_perm)
            importance[j] = float(np.mean((cate_baseline - cate_perm) ** 2))
        total = importance.sum()
        importance = importance / total if total > 0 else importance
        names = self._feature_names or [f"X{j}" for j in range(k)]
        return pd.Series(importance, index=names).sort_values(ascending=False)

    @accepts_aliases(_strict=True, controls="covariates")
    def best_linear_projection(
        self,
        X_test: Optional[np.ndarray] = None,
        alpha: float = 0.05,
        clip: float = 0.01,
        covariates: Any = "none",
    ) -> pd.DataFrame:
        r"""Best Linear Projection (BLP) of CATE on features (Semenova-Chernozhukov 2021).

        For GRF-engine forests (the default) this is
        ``grf::best_linear_projection``: the doubly-robust scores built from
        the *out-of-bag* CATE are regressed on ``(1, X)`` on the covariates'
        original scale, with observation weights and an HC3 (cluster-robust
        when the forest has clusters) covariance.  ``X_test`` must then be
        the training rows' effect modifiers.  Legacy forests keep the
        standardised-covariate HC1 regression described below.

        Constructs the augmented inverse-propensity-weighted (AIPW) doubly-robust
        score :math:`\Gamma_i` and regresses it on :math:`X_i` with HC1 standard
        errors:

        .. math::
            \Gamma_i = \hat{\tau}(X_i)
                + \frac{T_i - \hat{e}(X_i)}{\hat{e}(X_i)(1-\hat{e}(X_i))}
                  \bigl(Y_i - \hat{m}(X_i) - (T_i - \hat{e}(X_i))\hat{\tau}(X_i)\bigr).

        :math:`\Gamma_i` is unbiased for :math:`\tau(X_i)` under standard
        cross-fitting / overlap conditions; OLS of :math:`\Gamma_i` on
        :math:`(1, X_i)` recovers the population BLP coefficients with
        valid heteroscedasticity-robust inference (HC1).

        This replaces the earlier plug-in OLS of :math:`\hat{\tau}(X_i)` on
        :math:`X_i`, which produces anti-conservative SEs (the SE on a fitted
        model is not the SE on the population BLP).

        Parameters
        ----------
        X_test : array-like, optional
            Features to evaluate the BLP at; defaults to in-sample X.
        alpha : float, default=0.05
            Significance level for CIs (reported alongside coef/SE).
        clip : float, default=0.01
            Propensity clip (binary discrete treatment only) to prevent the
            inverse-propensity term from blowing up under near-violations of
            overlap. Counts of clipped units are exposed via ``self.diagnostics``.

        Returns
        -------
        pd.DataFrame
            Index ``["Intercept", *features]`` with columns
            ``[coef, se, t, p, ci_lower, ci_upper]``. HC1 SEs.

        Notes
        -----
        Forests with fixed effects (``fe=``) have no propensity, so the
        response is the imputation score ``Y - alpha_hat_i - gamma_hat_t``
        of every treated cell (unit and period effects fitted on untreated
        cells) and the regression runs over treated cells; standard errors
        come from the exact linear weights of that estimator, clustered by
        the forest's clusters.  ``covariates`` adds covariates to that
        untreated model (see :func:`statspai.average_treatment_effect`).
        See :func:`statspai.forest_group_effects`.

        References
        ----------
        [@semenova2021debiased], [@athey2019generalized],
        [@borusyak2024revisiting]
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.best_linear_projection() requires a fitted model.",
                recovery_hint="Call fit() before computing the BLP.",
            )
        try:
            alpha_value = float(alpha)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "best_linear_projection(): alpha must be a finite scalar.",
                recovery_hint="Use an alpha value in the open interval (0, 1).",
                diagnostics={"alpha": alpha},
            ) from exc
        if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
            raise MethodIncompatibility(
                "best_linear_projection(): alpha must be in the open interval (0, 1).",
                recovery_hint="Use an alpha value such as 0.05.",
                diagnostics={"alpha": alpha},
            )
        try:
            clip_value = float(clip)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "best_linear_projection(): clip must be a finite scalar.",
                recovery_hint="Use a clip value in the interval [0, 0.5).",
                diagnostics={"clip": clip},
            ) from exc
        if not np.isfinite(clip_value) or not 0.0 <= clip_value < 0.5:
            raise MethodIncompatibility(
                "best_linear_projection(): clip must be in the interval [0, 0.5).",
                recovery_hint="Use a small propensity clip such as 0.01.",
                diagnostics={"clip": clip},
            )
        from .._deferred import stats as _stats

        if self._engine is not None:
            from . import _grf_inference as _gi

            if X_test is None:
                A = np.asarray(self._X_original, dtype=float)
                names = ["Intercept"] + list(
                    self._feature_names or [f"X{j}" for j in range(A.shape[1])]
                )
            else:
                A = self._prepare_effect_matrix(
                    X_test, context="best_linear_projection()"
                )
                if A.shape[0] != len(self._Y_original):
                    raise MethodIncompatibility(
                        "best_linear_projection(): for GRF-engine forests the "
                        "covariates must be aligned with the training rows "
                        "(the doubly-robust scores are defined there).",
                        recovery_hint=(
                            "Pass one row of covariates per training row, or "
                            "omit X_test to use the effect modifiers."
                        ),
                    )
                names = ["Intercept"] + list(
                    self._feature_names or [f"X{j}" for j in range(A.shape[1])]
                )
            e_hat = np.asarray(self._e_insample, dtype=float)
            binary = bool(np.all(np.isin(np.unique(self._T_original), (0.0, 1.0))))
            self.diagnostics = dict(self.diagnostics or {})
            self.diagnostics["blp_n_clipped_propensities"] = (
                int(np.sum((e_hat < clip_value) | (e_hat > 1 - clip_value)))
                if binary
                else 0
            )
            return _gi.best_linear_projection(
                self,
                A,
                names,
                alpha=alpha_value,
                clip=clip_value,
                covariates=covariates,
            )

        if X_test is None:
            X = self._X_original
        else:
            X = self._prepare_effect_matrix(
                X_test,
                context="best_linear_projection()",
            )
        n, k = X.shape

        # Use the in-sample DR construction (requires Y, T, m̂, ê).
        if X_test is not None and X.shape[0] != self._Y_original.shape[0]:
            warnings.warn(
                "best_linear_projection: X_test has a different sample size "
                "than the training data; falling back to the plug-in CATE "
                "regression with HC1 SE (no DR construction possible "
                "out-of-sample).",
                UserWarning,
                stacklevel=2,
            )
            cate = self.effect(X)
            gamma = cate
        else:
            tau = self.effect(self._X_original)
            Y = self._Y_original.astype(float)
            T = self._T_original.astype(float)
            m_hat = np.asarray(self._m_insample, dtype=float)
            e_hat = np.asarray(self._e_insample, dtype=float)

            if self.discrete_treatment:
                e_clip = np.clip(e_hat, clip_value, 1.0 - clip_value)
                n_clipped = int(np.sum((e_hat < clip_value) | (e_hat > 1 - clip_value)))
                weight = (T - e_clip) / (e_clip * (1.0 - e_clip))
            else:
                # Continuous treatment: use partialled-out Robinson form.
                # Γ_i = τ̂(X_i) + (T_i - ê(X_i))(Y_i - m̂(X_i) - (T_i-ê)τ̂)/Var(T-ê)
                resid_T = T - e_hat
                var_T = float(np.mean(resid_T**2)) + 1e-12
                weight = resid_T / var_T
                n_clipped = 0

            mu_hat = m_hat + (T - e_hat) * tau
            gamma = tau + weight * (Y - mu_hat)

            self.diagnostics = dict(self.diagnostics or {})
            self.diagnostics["blp_n_clipped_propensities"] = n_clipped

        # Regress Γ_i on (1, X_std) with HC1 SE.
        X_mean = X.mean(axis=0)
        X_sd = X.std(axis=0) + 1e-12
        X_std = (X - X_mean) / X_sd
        D = np.column_stack([np.ones(n), X_std])
        DtD = D.T @ D
        try:
            DtD_inv = np.linalg.inv(DtD)
        except np.linalg.LinAlgError:
            DtD_inv = _pinv(DtD)
        beta = DtD_inv @ (D.T @ gamma)
        resid = gamma - D @ beta

        # HC1 White SE with (n / (n - p)) finite-sample correction.
        p = D.shape[1]
        omega = D * resid[:, None]
        meat = omega.T @ omega
        cov = DtD_inv @ meat @ DtD_inv * (n / max(n - p, 1))
        se = np.sqrt(np.diag(cov))
        tvals = beta / np.where(se > 0, se, np.nan)
        df = max(n - p, 1)
        pvals = 2.0 * _stats.t.sf(np.abs(tvals), df=df)
        z = float(_stats.t.ppf(1.0 - alpha_value / 2.0, df=df))

        names = ["Intercept"] + (self._feature_names or [f"X{j}" for j in range(k)])
        return pd.DataFrame(
            {
                "coef": beta,
                "se": se,
                "t": tvals,
                "p": pvals,
                "ci_lower": beta - z * se,
                "ci_upper": beta + z * se,
            },
            index=names,
        )

    def _scalar_effect(
        self,
        value: float,
        estimand: str,
        target_sample: str,
        X: Optional[np.ndarray],
        T: Optional[np.ndarray] = None,
    ) -> "ScalarEffect":
        """Return the doubly-robust scalar effect with its own inference.

        ``value`` is the plug-in aggregation of the CATE predictions.  It
        is *not* the quantity the standard error describes: the SE, CI and
        p-value come from the GRF-style doubly-robust score in
        :func:`average_treatment_effect`, whose point estimate is the AIPW
        mean.  Until 1.29 the float value was the plug-in one, so the
        printed interval was not centred on the number beside it and the
        two could differ by more than a standard error under thin overlap.
        The float is now the doubly-robust estimate --- the quantity the
        interval belongs to, and the one ``grf::average_treatment_effect``
        returns --- with the plug-in average kept in
        ``detail['plug_in_estimate']``.

        When the score cannot be formed the plug-in value is returned with
        the failure reason attached instead of silently dropping inference.
        """
        from ..core.results import ScalarEffect

        try:
            detail = self.average_treatment_effect(
                X=X, T=T, target_sample=target_sample
            )
            detail = dict(detail)
            detail["plug_in_estimate"] = float(value)
            # The plug-in average and the doubly-robust estimate answer the
            # same question by different arithmetic; a large gap is a
            # diagnostic (it grows where the fitted propensity approaches
            # its bounds), so it is recorded rather than hidden.
            detail["plug_in_minus_aipw"] = float(value) - float(detail["estimate"])
            point = (
                float(detail["estimate"])
                if detail.get("method") != "plug_in"
                else float(value)
            )
            return ScalarEffect(
                point,
                estimand=estimand,
                se=detail.get("se"),
                ci=(detail["ci_low"], detail["ci_high"]),
                pvalue=(
                    float(
                        2 * _sp_stats().norm.sf(abs(detail["estimate"] / detail["se"]))
                    )
                    if detail.get("se")
                    else None
                ),
                detail=detail,
            )
        except (
            MethodIncompatibility,
            DataInsufficient,
            NumericalInstability,
            np.linalg.LinAlgError,
        ) as exc:
            # The plug-in value is still valid, so return it — but the
            # failure is recorded on the object and printed in its repr
            # rather than silently dropping the inference.
            return ScalarEffect(
                value,
                estimand=estimand,
                inference_error=f"{type(exc).__name__}: {exc}",
            )

    def ate(self, X: Optional[np.ndarray] = None) -> "ScalarEffect":
        """Average Treatment Effect.

        Returns a :class:`~statspai.core.results.ScalarEffect` — a
        ``float`` whose value is the GRF-style doubly-robust (AIPW)
        average, the quantity ``.se``, ``.ci`` and ``.pvalue`` describe,
        with the full aggregation payload in ``.detail`` and the plug-in
        mean CATE in ``.detail['plug_in_estimate']``.  Printing the
        result shows the inference; arithmetic and formatting behave
        exactly like a bare float.

        .. versionchanged:: 1.29.0
           The float value was the plug-in mean CATE before 1.29; it is
           now the doubly-robust estimate, so the point estimate and its
           interval refer to the same quantity.  See ``MIGRATION.md``.
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.ate() requires a fitted model.",
                recovery_hint="Call fit() before computing ATE.",
            )
        value = float(self._insample_effect(X).mean())
        return self._scalar_effect(value, "ATE", "all", X)

    def att(
        self, X: Optional[np.ndarray] = None, T: Optional[np.ndarray] = None
    ) -> "ScalarEffect":
        """Average Treatment Effect on the Treated.

        Returns a :class:`~statspai.core.results.ScalarEffect` whose float
        value is the GRF-style doubly-robust ATT score, with its own
        inference attached as ``.se`` / ``.ci`` / ``.pvalue`` /
        ``.detail`` and the plug-in mean CATE over treated rows in
        ``.detail['plug_in_estimate']``.

        .. versionchanged:: 1.29.0
           The float value was the plug-in average before 1.29.  See
           ``MIGRATION.md``.

        .. versionchanged:: 1.30.0
           Raises :class:`MethodIncompatibility` for a non-binary
           treatment instead of averaging over the rows with ``T == 1``.
        """
        if not self.fitted_:
            raise MethodIncompatibility(
                "CausalForest.att() requires a fitted model.",
                recovery_hint="Call fit() before computing ATT.",
            )
        if T is None:
            if hasattr(self, "_T_original"):
                T = self._T_original
            else:
                raise MethodIncompatibility(
                    "CausalForest.att() requires a treatment vector.",
                    recovery_hint="Pass T or fit the model before calling att().",
                )
        cate = self._insample_effect(X)
        X = X if X is not None else self._X_original
        try:
            T_arr = np.asarray(T, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "CausalForest.att() requires numeric treatment values.",
                recovery_hint="Pass a numeric binary treatment vector.",
            ) from exc
        if T_arr.shape[0] != cate.shape[0]:
            raise MethodIncompatibility(
                "CausalForest.att(): T must have the same row count as X.",
                recovery_hint="Pass treatment values aligned with the CATE rows.",
                diagnostics={
                    "n_t": int(T_arr.shape[0]),
                    "n_effects": int(cate.shape[0]),
                },
            )
        if not np.isfinite(T_arr).all():
            raise MethodIncompatibility(
                "CausalForest.att() requires finite treatment values.",
                recovery_hint="Drop or impute rows with NaN or infinite treatments.",
            )
        # Refuse before aggregating: _scalar_effect falls back to the
        # plug-in value when inference fails, and for a continuous
        # treatment that value would be the mean CATE over rows whose dose
        # equals one -- not an ATT.
        if not np.all(np.isin(np.unique(T_arr), (0.0, 1.0))):
            raise MethodIncompatibility(
                "CausalForest.att() needs a binary treatment; with a "
                "continuous treatment there is no treated group.",
                recovery_hint="Use ate() for the average partial effect, or "
                "refit with a binary treatment.",
            )
        mask = T_arr == 1
        if not np.any(mask):
            raise DataInsufficient(
                "CausalForest.att() received no treated observations.",
                recovery_hint="Pass a treatment vector with at least one T == 1 row.",
            )
        value = float(cate[mask].mean())
        return self._scalar_effect(value, "ATT", "treated", X, T=T_arr)


# ``n_trees`` is the name grf's documentation uses for the tree count; the
# ML4CI agent-surface audit found it the one documented keyword the callable
# rejected.  ``unit`` is the pre-house-style spelling of the panel id.  Passing
# both spellings of either is a TypeError, as for any duplicate argument.
# ``treat`` / ``covariates`` are the house-style names of ``d`` / ``x``.
@accepts_aliases(
    _strict=True,
    _warn=False,
    n_trees="n_estimators",
    unit="id",
    treat="d",
    covariates="x",
    seed="random_state",
)
def causal_forest(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    Y: Optional[np.ndarray] = None,
    T: Optional[np.ndarray] = None,
    X: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
    n_estimators: int = 2000,
    min_samples_leaf: int = 5,
    max_depth: Optional[int] = None,
    max_samples: float = 0.5,
    model_y: Optional[BaseEstimator] = None,
    model_t: Optional[BaseEstimator] = None,
    discrete_treatment: bool = True,
    random_state: Optional[int] = None,
    y: Optional[str] = None,
    d: Optional[str] = None,
    x: Optional[Any] = None,
    w: Optional[Any] = None,
    clusters: Optional[Any] = None,
    fe: Optional[str] = None,
    id: Optional[Any] = None,
    time: Optional[Any] = None,
    Y_hat: Optional[Any] = None,
    W_hat: Optional[Any] = None,
    n_jobs: int = -1,
    **kwargs: Any,
) -> CausalForest:
    """
    Convenience function to fit a Causal Forest model

    This function provides a simple interface to fit Causal Forest models,
    similar to the regress() function for OLS.

    Parameters
    ----------
    formula : str, optional
        Formula specification: "Y ~ T | X1 + X2 + ... [| W1 + W2 + ...]"
    data : pd.DataFrame, optional
        Data containing all variables if using formula interface
    Y : array-like, optional
        Outcome variable
    T : array-like, optional
        Treatment variable
    X : array-like, optional
        Effect modifier variables
    W : array-like, optional
        Control variables
    n_estimators : int, default=2000
        Number of trees in the forest (grf ``num.trees``)
    min_samples_leaf : int, default=5
        grf ``min.node.size``
    max_depth : int, optional
        Maximum tree depth
    max_samples : float, default=0.5
        Fraction of clusters drawn per tree
    model_y : estimator, optional
        First-stage outcome model
    model_t : estimator, optional
        First-stage treatment model
    discrete_treatment : bool, default=True
        Whether treatment is discrete
    random_state : int, optional
        Random seed
    y, d, x, w : str / list of str, optional
        Column-name interface (canonical vocabulary shared with
        ``sp.dml`` / ``sp.tarnet``): ``causal_forest(data=df,
        y="outcome", d="treatment", x=["x1", "x2"])``.  ``x`` and ``w``
        accept a single name or a list.  Mutually exclusive with the
        formula and array interfaces.
    clusters : str or array-like, optional
        Cluster ids, or a column name in ``data``.  Sampling, honesty and
        cross-fitting respect clusters and averages use cluster-robust
        standard errors.  Always cluster repeated observations of the same
        unit.
    fe : {None, "unit", "twoway"}, optional
        Remove unit (and period) fixed effects within every node and leaf
        -- a causal forest with fixed effects for panel data
        [@kattenberg2023causal].  Requires ``id`` (and ``time``).
    id, time : str or array-like, optional
        Panel unit and period identifiers (column names in ``data`` or
        arrays).  ``unit=`` is accepted as an alias of ``id``.
    Y_hat, W_hat : array-like, optional
        Precomputed out-of-sample nuisance predictions.
    n_jobs : int, default=-1
        Threads used to grow the trees (grf ``num.threads``); ``-1`` uses
        every core. The estimates do not depend on it.

        .. versionchanged:: 1.40.0
           The default was ``1``; outputs are byte-identical.
    **kwargs
        Additional arguments passed to :class:`CausalForest`
        (``split_rule``, ``mtry``, ``ci_group_size``, ``alpha``, ...).

    Returns
    -------
    result : CausalForest
        Fitted Causal Forest model

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> from statspai.forest import causal_forest
    >>>
    >>> # Generate sample data
    >>> np.random.seed(42)
    >>> n = 500
    >>> X = np.random.normal(0, 1, (n, 2))
    >>> T = np.random.binomial(1, 0.5, n)
    >>> Y = X[:, 0] * T + X[:, 1] + np.random.normal(0, 0.5, n)
    >>> data = pd.DataFrame({
    ...     'outcome': Y, 'treatment': T, 'X1': X[:, 0], 'X2': X[:, 1]
    ... })
    >>>
    >>> # Fit using formula interface
    >>> cf = causal_forest('outcome ~ treatment | X1 + X2', data=data,
    ...                   n_estimators=50, random_state=42)
    >>> print(cf.summary().splitlines()[1])
    Causal Forest Results
    >>>
    >>> # Estimate effects
    >>> effects = cf.effect(data[['X1', 'X2']])
    >>> effects.shape
    (500,)
    >>> mean_effect = float(effects.mean())
    """
    frame = data

    def _column_or_array(value: Any, label: str) -> Any:
        if isinstance(value, str):
            if frame is not None and value not in frame.columns:
                raise ColumnNotFound.from_missing(
                    {label: value},
                    frame.columns,
                    message=(
                        f"causal_forest(): {label}={value!r} is not a column of data."
                    ),
                    extra_hint=f"Or pass {label} as an array.",
                )
            if frame is None:
                raise MethodIncompatibility(
                    f"causal_forest(): {label}={value!r} is not a column of data.",
                    recovery_hint=f"Pass {label} as a column name in data or an array.",
                )
            return frame[value].to_numpy()
        return value

    clusters = _column_or_array(clusters, "clusters")
    id = _column_or_array(id, "id")
    time = _column_or_array(time, "time")
    if fe is not None:
        kwargs["fe"] = fe

    # Column-name interface: causal_forest(data=df, y="wage", d="grad",
    # x=["ability", ...]) — the same canonical y/d/x vocabulary used by
    # sp.dml / sp.tarnet, as an alternative to formula= or Y/T/X arrays.
    if y is not None or d is not None or x is not None or w is not None:
        if data is None:
            raise MethodIncompatibility(
                "causal_forest(): column names y=/d=/x= require data=.",
                recovery_hint="Pass the DataFrame via data=.",
            )
        if formula is not None or Y is not None or T is not None or X is not None:
            raise MethodIncompatibility(
                "causal_forest(): pass either column names (y/d/x), a "
                "formula, or arrays (Y/T/X) — not a mixture.",
                recovery_hint="Drop the redundant specification.",
            )
        if y is None or d is None or x is None:
            raise MethodIncompatibility(
                "causal_forest(): the column-name interface needs all of "
                "y=, d=, and x=.",
                recovery_hint="Pass y='outcome', d='treatment', x=[...cols].",
            )
        x_cols = [x] if isinstance(x, str) else list(x)
        w_cols = [] if w is None else ([w] if isinstance(w, str) else list(w))
        from ..core._covariates import _factor_column

        # An effect modifier may be written C(col), as in a formula: the
        # column that has to exist is col.
        named = missing_named_columns({"y": y, "d": d, "w": w_cols}, data.columns)
        named.update(
            {
                f"x[{i}]": c
                for i, c in enumerate(x_cols)
                if c not in data.columns and _factor_column(c) not in data.columns
            }
        )
        if named:
            missing = list(named.values())
            raise ColumnNotFound.from_missing(
                named,
                data.columns,
                message=f"causal_forest(): column(s) not in data: {missing}.",
            )
        Y = data[y].to_numpy()
        T = data[d].to_numpy()
        # Effect modifiers may be categorical: one 0/1 column per level,
        # as in the formula interface.
        from ._grf_family import one_hot_covariates

        x_block, x_cols = one_hot_covariates(data, x_cols, "causal_forest()")
        X = x_block.to_numpy()
        W = data[w_cols].to_numpy() if w_cols else None
        data = None  # arrays fully specify the fit below
    else:
        x_cols, w_cols = [], []

    cf = CausalForest(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        max_samples=max_samples,
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=discrete_treatment,
        random_state=random_state,
        n_jobs=n_jobs,
        **kwargs,
    )

    cf.fit(
        formula=formula,
        data=data,
        Y=Y,
        T=T,
        X=X,
        W=W,
        clusters=clusters,
        Y_hat=Y_hat,
        W_hat=W_hat,
        id=id,
        time=time,
    )
    if x_cols:
        # The column-name interface fits on arrays; keep the names so that
        # effect(df[x]), predict(df) and the BLP / importance tables use them.
        cf._feature_names = list(x_cols)
        cf._control_names = list(w_cols)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            cf,
            function="sp.causal_forest",
            params={
                "formula": formula,
                "n_estimators": n_estimators,
                "min_samples_leaf": min_samples_leaf,
                "max_depth": max_depth,
                "model_y": type(model_y).__name__ if model_y is not None else None,
                "model_t": type(model_t).__name__ if model_t is not None else None,
                "discrete_treatment": discrete_treatment,
                "random_state": random_state,
                "split_rule": getattr(cf, "split_rule", None),
                "fe": getattr(cf, "fe", None),
                "clustered": clusters is not None or fe is not None,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return cf
