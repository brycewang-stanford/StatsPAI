"""String-alias resolver for DML nuisance learners.

Users frequently pass ``ml_g='rf'`` / ``ml_m='gbm'`` instead of constructing
a scikit-learn estimator. The underlying estimator classes call
``sklearn.base.clone`` on the learner and crash with a cryptic
``TypeError: Cannot clone object 'rf' (type str) ...`` message.

This module turns common string aliases into properly configured
scikit-learn estimators, dispatched on whether the role is a
regressor or a classifier.

Aliases (case-insensitive)
--------------------------
* ``'rf'``, ``'random_forest'``       → RandomForest{Regressor,Classifier}
* ``'gbm'``, ``'gbr'``, ``'gbc'``,
  ``'gboost'``, ``'gradient_boosting'`` → GradientBoosting{Regressor,Classifier}
* ``'lasso'``                         → LassoCV / LogisticRegressionCV(L1)
* ``'rlasso'``, ``'rigorous_lasso'``  → RlassoRegressor / RlassologitClassifier
  (``hdm``: ``rlasso`` for outcomes, ``rlassologit`` for propensities)
* ``'rlassologit'``                   → classifier only (RlassologitClassifier)
* ``'rlasso_lpm'``                    → classifier only (RlassoClassifier, the
  linear-probability rigorous Lasso that ``'rlasso'`` meant before 1.40)
* ``'ridge'``                         → RidgeCV  / LogisticRegressionCV(L2)
* ``'linear'``, ``'ols'``             → LinearRegression / LogisticRegression
  (``'ols'`` is a regressor only)
* ``'logistic'``, ``'logit'``         → classifier only (LogisticRegression)
* ``'xgb'``, ``'xgboost'``            → xgboost.XGB{Regressor,Classifier} (optional)
* ``'lgbm'``, ``'lightgbm'``          → lightgbm.LGBM{Regressor,Classifier} (optional)

The learners built here do not depend on the units of the covariates or of
the outcome: the penalised ones (``'lasso'``, ``'ridge'`` and the logit, which
has scikit-learn's L2 penalty with ``C = 1``) are fitted on standardised
columns, the tree ensembles on columns divided by a power of two (see
``core/_unit_learners.py``). The logit keeps its penalty because cross-fitting
with nearly as many covariates as rows has no finite maximum likelihood fit;
pass ``LogisticRegression(C=numpy.inf)`` for an unpenalised one.

Anything that already looks like a scikit-learn estimator (i.e. exposes
``get_params`` and ``fit``) is returned unchanged.
"""

from __future__ import annotations

from typing import Any

_REGRESSOR_ALIASES = {
    "rf",
    "random_forest",
    "randomforest",
    "gbm",
    "gbr",
    "gboost",
    "gradient_boosting",
    "gradientboosting",
    "lasso",
    "rlasso",
    "rigorous_lasso",
    "ridge",
    "linear",
    "ols",
    "xgb",
    "xgboost",
    "lgbm",
    "lightgbm",
}
_CLASSIFIER_ALIASES = {
    "rf",
    "random_forest",
    "randomforest",
    "gbm",
    "gbc",
    "gboost",
    "gradient_boosting",
    "gradientboosting",
    "lasso",
    "rlasso",
    "rigorous_lasso",
    "rlassologit",
    "rigorous_logit",
    "logit_lasso",
    "rlasso_lpm",
    "ridge",
    "linear",
    "logistic",
    "logit",
    "xgb",
    "xgboost",
    "lgbm",
    "lightgbm",
}


def _is_estimator_like(obj: Any) -> bool:
    """Duck-typing check: scikit-learn-compatible estimator."""
    return hasattr(obj, "fit") and hasattr(obj, "get_params")


def _build_regressor(alias: str) -> Any:
    from ..core._unit_learners import standardized, tree_units

    a = alias.lower()
    if a in {"rf", "random_forest", "randomforest"}:
        from sklearn.ensemble import RandomForestRegressor

        return tree_units(
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=1,
            )
        )
    if a in {"gbm", "gbr", "gboost", "gradient_boosting", "gradientboosting"}:
        from sklearn.ensemble import GradientBoostingRegressor

        return tree_units(
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
            )
        )
    if a == "lasso":
        from sklearn.linear_model import LassoCV

        return standardized(LassoCV(cv=5, random_state=42))
    if a in {"rlasso", "rigorous_lasso"}:
        from ..rlasso.learner import RlassoRegressor

        return RlassoRegressor()
    if a == "ridge":
        from sklearn.linear_model import RidgeCV

        return standardized(RidgeCV())
    if a in {"linear", "ols"}:
        from sklearn.linear_model import LinearRegression

        return LinearRegression()
    if a in {"xgb", "xgboost"}:
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise ImportError(
                "ml_g/ml_m='xgb' requires the optional 'xgboost' package — "
                "install it via `pip install xgboost`."
            ) from e
        return tree_units(
            XGBRegressor(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=0,
            )
        )
    if a in {"lgbm", "lightgbm"}:
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ml_g/ml_m='lgbm' requires the optional 'lightgbm' package — "
                "install it via `pip install lightgbm`."
            ) from e
        return tree_units(
            LGBMRegressor(
                n_estimators=200,
                max_depth=-1,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=-1,
            )
        )
    raise ValueError(_alias_error_message(alias, kind="regressor"))


def _build_classifier(alias: str) -> Any:
    from ..core._unit_learners import standardized, tree_units

    a = alias.lower()
    if a in {"rf", "random_forest", "randomforest"}:
        from sklearn.ensemble import RandomForestClassifier

        return tree_units(
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=1,
            )
        )
    if a in {"gbm", "gbc", "gboost", "gradient_boosting", "gradientboosting"}:
        from sklearn.ensemble import GradientBoostingClassifier

        return tree_units(
            GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
            )
        )
    if a == "lasso":
        from ..core._sklearn_compat import logistic_regression_cv

        return standardized(
            logistic_regression_cv(
                l1=True,
                cv=5,
                solver="liblinear",
                max_iter=2000,
                random_state=42,
            )
        )
    if a in {
        "rlassologit",
        "rigorous_logit",
        "logit_lasso",
        "rlasso",
        "rigorous_lasso",
    }:
        # Logistic rigorous-Lasso propensity: what hdm fits for a binary
        # treatment or instrument (rlassologit). 'rlasso' meant the
        # linear-probability fit below until 1.40 (see MIGRATION.md).
        from ..rlasso.learner import RlassologitClassifier

        return RlassologitClassifier()
    if a == "rlasso_lpm":
        # Linear-probability rigorous Lasso on the 0/1 label, clipped to
        # [clip, 1 - clip]; the pre-1.40 meaning of 'rlasso' here.
        from ..rlasso.learner import RlassoClassifier

        return RlassoClassifier()
    if a == "ridge":
        from ..core._sklearn_compat import logistic_regression_cv

        return standardized(
            logistic_regression_cv(
                cv=5,
                max_iter=2000,
                random_state=42,
            )
        )
    if a in {"linear", "logistic", "logit"}:
        from sklearn.linear_model import LogisticRegression

        return standardized(LogisticRegression(max_iter=2000, random_state=42))
    if a == "ols":
        # OLS-as-classifier doesn't make sense — surface a clear error
        # rather than silently substituting LogisticRegression.
        raise ValueError(
            "ml_m='ols' is not valid for a classifier role (binary "
            "treatment / instrument). Use 'logistic' / 'linear' / 'rf' / "
            "'gbm' / 'lasso' / 'ridge' instead."
        )
    if a in {"xgb", "xgboost"}:
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise ImportError(
                "ml_m='xgb' requires the optional 'xgboost' package — "
                "install it via `pip install xgboost`."
            ) from e
        return tree_units(
            XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=0,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        )
    if a in {"lgbm", "lightgbm"}:
        try:
            from lightgbm import LGBMClassifier
        except ImportError as e:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ml_m='lgbm' requires the optional 'lightgbm' package — "
                "install it via `pip install lightgbm`."
            ) from e
        return tree_units(
            LGBMClassifier(
                n_estimators=200,
                max_depth=-1,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=-1,
            )
        )
    raise ValueError(_alias_error_message(alias, kind="classifier"))


def _alias_error_message(alias: str, *, kind: str) -> str:
    universe = _REGRESSOR_ALIASES if kind == "regressor" else _CLASSIFIER_ALIASES
    return (
        f"Unknown {kind} alias {alias!r}. "
        f"Supported string aliases: {sorted(universe)}. "
        f"Or pass any scikit-learn-compatible estimator object."
    )


def resolve_learner(
    spec: Any,
    *,
    kind: str,
    role: str,
) -> Any:
    """Turn ``spec`` into a scikit-learn estimator.

    Parameters
    ----------
    spec : str | estimator | None
        User-supplied learner. ``None`` is a sentinel meaning "use the
        caller's default" — the caller handles that case before this
        function is invoked.
    kind : {'regressor', 'classifier'}
        Required output type. The PLR ml_g is always 'regressor'; IRM
        ml_m is 'classifier'; etc.
    role : str
        Argument name (``'ml_g'`` / ``'ml_m'`` / ``'ml_r'``). Used in
        error messages so the user knows which argument to fix.
    """
    if spec is None:
        raise ValueError(
            f"resolve_learner({role}=None): callers must supply their "
            f"own default before reaching the resolver."
        )
    if isinstance(spec, str):
        if kind == "regressor":
            return _build_regressor(spec)
        if kind == "classifier":
            return _build_classifier(spec)
        raise ValueError(
            f"resolve_learner: kind must be 'regressor' or 'classifier', "
            f"got {kind!r}."
        )
    if _is_estimator_like(spec):
        return spec
    raise TypeError(
        f"{role}={spec!r} (type {type(spec).__name__}) is not a "
        f"scikit-learn estimator and not a recognised string alias. "
        f"Pass either an estimator object (with .fit / .get_params) or "
        f"one of the supported aliases: "
        f"{sorted(_REGRESSOR_ALIASES if kind == 'regressor' else _CLASSIFIER_ALIASES)}."
    )
