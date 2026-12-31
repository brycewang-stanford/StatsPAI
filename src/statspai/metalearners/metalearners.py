"""
Meta-Learners for heterogeneous treatment effect (CATE) estimation.

Implements five canonical meta-learners that decompose CATE estimation
into standard supervised-learning sub-problems. Citations live in
``paper.bib``; refer to the bib keys below for the canonical record:

- ``@kunzel2019metalearners`` — Künzel, Sekhon, Bickel & Yu (2019),
  *PNAS* 116(10), 4156-4165.
- ``@kennedy2023towards``     — Kennedy (2023), *EJS* 17(2).
- ``@nie2021quasi``           — Nie & Wager (2021), *Biometrika* 108(2).

All learners accept any scikit-learn compatible estimators for the
nuisance and CATE stages.

Supported learners
------------------
- **S-Learner** : single model with treatment as feature
- **T-Learner** : separate models per treatment arm
- **X-Learner** : two-stage imputed treatment effect (Künzel et al.)
- **R-Learner** : Robinson decomposition + loss minimisation (Nie & Wager)
- **DR-Learner**: doubly robust pseudo-outcome regression (Kennedy)
"""

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, weight_rule
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._learners import learner_class_name, positive_class_proba, proba_or_predict
from ..core._validate import treatment_as_float as _treatment_as_float
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility

# sklearn is imported lazily inside the functions/methods that need it so
# that ``import statspai`` doesn't pull ~245 sklearn submodules through
# this file when the user never touches metalearners.


# ======================================================================
# Helpers
# ======================================================================


def _nuisance_label(model: Any) -> str:
    """What a nuisance learner is, for ``model_info['nuisance_learners']``.

    ``'default'`` (none given), ``'linear'`` (least squares with an
    intercept), ``'logit'`` (unpenalized logistic regression), else the
    class name. A penalized ``LogisticRegression`` (scikit-learn's own
    default) is not a logit fit and keeps its class name.
    """
    if model is None:
        return "default"
    if isinstance(model, tuple):
        return "+".join(dict.fromkeys(_nuisance_label(m) for m in model))
    from ..core._learners import bare_learner

    name = learner_class_name(model)
    bare = bare_learner(model)
    params = bare.get_params(deep=False) if hasattr(bare, "get_params") else {}
    if not params.get("fit_intercept", False):
        return name
    if name == "LinearRegression" and not params.get("positive", False):
        return "linear"
    if name == "LogisticRegression" and params.get("class_weight") is None:
        from ..core._sklearn_compat import is_unpenalized

        if is_unpenalized(params):
            return "logit"
    return name


def _default_outcome_model() -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
    )


def _default_propensity_model() -> Any:
    from sklearn.ensemble import GradientBoostingClassifier

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
    )


def _default_cate_model() -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
    )


def _default_pseudo_outcome_model() -> Any:
    """Final-stage model of the R- and DR-learners.

    Their regression target is a pseudo-outcome with heavy tails
    (a residual divided by a treatment residual or by a propensity
    score). Trees with no minimum leaf size isolate the extreme values
    one at a time and return them as fitted effects: on a 2,000-unit
    design with effects between -1.5 and 3.8 the fitted values reached
    -24 and +27 and were less accurate than a constant. A minimum leaf
    size averages each extreme value with its neighbours, which is what
    the squared-error theory of both learners assumes.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    from ..core._unit_learners import tree_units

    return tree_units(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=42,
        )
    )


def _get_propensity(
    model: Any,
    X: np.ndarray,
    clip: Tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """Return P(D=1|X), clipped for stability."""
    p = proba_or_predict(model, X, context="metalearner propensity_model")
    return np.asarray(np.clip(p, clip[0], clip[1]), dtype=float)


def _prepare_effect_matrix(estimator: Any, X: Any, *, context: str) -> np.ndarray:
    """Validate direct low-level meta-learner CATE prediction inputs."""
    if not getattr(estimator, "_fitted", False):
        raise MethodIncompatibility(
            f"{context} requires a fitted learner.",
            recovery_hint="Call fit() before requesting CATE predictions.",
        )
    try:
        X_arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context} requires numeric covariates.",
            recovery_hint="Convert CATE prediction covariates to numeric values.",
        ) from exc
    expected = getattr(estimator, "_n_features", None)
    if X_arr.ndim == 1:
        if expected is not None and expected > 1 and X_arr.size == expected:
            X_arr = X_arr.reshape(1, -1)
        elif expected in (None, 1):
            X_arr = X_arr.reshape(-1, 1)
        else:
            raise MethodIncompatibility(
                f"{context}: one-dimensional input does not match fitted "
                "feature count.",
                recovery_hint="Pass X shaped (n_samples, n_features).",
                diagnostics={
                    "n_values": int(X_arr.size),
                    "expected_features": expected,
                },
            )
    elif X_arr.ndim != 2:
        raise MethodIncompatibility(
            f"{context}: X must be a 1D or 2D numeric array.",
            recovery_hint="Pass X shaped (n_samples, n_features).",
            diagnostics={"x_ndim": int(X_arr.ndim)},
        )
    if X_arr.shape[0] == 0:
        raise DataInsufficient(
            f"{context} received no rows.",
            recovery_hint="Pass at least one prediction row.",
        )
    if expected is not None and X_arr.shape[1] != expected:
        raise MethodIncompatibility(
            f"{context}: feature count does not match fit().",
            recovery_hint="Use the same covariates and order used at fit time.",
            diagnostics={
                "expected_features": expected,
                "observed_features": int(X_arr.shape[1]),
            },
        )
    if not np.isfinite(X_arr).all():
        raise MethodIncompatibility(
            f"{context}: X contains NaN or infinite values.",
            recovery_hint="Drop or impute non-finite CATE prediction rows.",
        )
    return X_arr


def _fold_splits(
    X: np.ndarray,
    n_folds: int,
    seed: int = 42,
    fold_indices: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Cross-fitting ``(train, test)`` index pairs.

    Without ``fold_indices`` this is the historical
    ``KFold(n_folds, shuffle=True, random_state=seed)`` split. With a
    validated label vector (see :func:`statspai.core._validate.
    validate_fold_indices`) fold ``k`` is held out as
    ``(flatnonzero(f != k), flatnonzero(f == k))``. ``KFold.split`` also
    returns sorted index arrays, so the label vector of a ``KFold`` split
    reproduces that split exactly.
    """
    if fold_indices is None:
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(kf.split(X))
    f = np.asarray(fold_indices)
    return [
        (np.flatnonzero(f != k), np.flatnonzero(f == k))
        for k in range(int(f.max()) + 1)
    ]


def _cross_fit_predict(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    method: str = "predict",
    fold_indices: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Out-of-fold predictions via cross-fitting (weighted fits if given)."""
    from sklearn.base import clone

    preds = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in _fold_splits(X, n_folds, 42, fold_indices):
        m = clone(model)
        if sample_weight is None:
            m.fit(X[train_idx], y[train_idx])
        else:
            try:
                m.fit(
                    X[train_idx], y[train_idx], sample_weight=sample_weight[train_idx]
                )
            except TypeError as exc:
                raise MethodIncompatibility(
                    f"metalearner(weights=): {learner_class_name(model)}.fit does "
                    "not accept sample_weight.",
                    recovery_hint="Pass a learner whose fit() takes "
                    "sample_weight, or drop weights=.",
                ) from exc
        if method == "predict_proba":
            preds[test_idx] = positive_class_proba(
                m, X[test_idx], context="metalearner propensity_model"
            )
        else:
            preds[test_idx] = m.predict(X[test_idx])
    return np.asarray(preds, dtype=float)


def _prepare_data(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    function: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract and validate arrays from DataFrame."""
    cols = [y, treat] + covariates
    check_columns(
        data,
        {"y": y, "treat": treat, "covariates": list(covariates)},
        function=function,
    )
    clean = data[cols].dropna()
    Y = clean[y].values.astype(float)
    D = _treatment_as_float(clean[treat], function="metalearner")
    X = clean[covariates].values.astype(float)
    return Y, D, X, len(Y)


def _cross_fit_aipw_phi(
    X: np.ndarray,
    Y: np.ndarray,
    D: np.ndarray,
    outcome_model: Any,
    propensity_model: Any,
    n_folds: int = 5,
    clip: Tuple[float, float] = (0.01, 0.99),
    seed: int = 42,
    fold_indices: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict[str, Any]]:
    """Cross-fit AIPW (DR) pseudo-outcome :math:`\\varphi_i`.

    Returns
    -------
    phi : ndarray of shape (n,)
        :math:`\\varphi_i = \\hat\\mu_1(X_i) - \\hat\\mu_0(X_i) +
        D_i (Y_i - \\hat\\mu_1(X_i)) / \\hat e(X_i) -
        (1-D_i)(Y_i - \\hat\\mu_0(X_i)) / (1 - \\hat e(X_i))`.
    diagnostics : dict
        Underlying nuisance arrays and clip counts so the caller can
        surface overlap warnings.

    Notes
    -----
    This is the **semiparametric efficient** estimating function for
    :math:`E[Y(1) - Y(0)]` (van der Laan & Robins 2003, Kennedy 2023).
    :math:`\\hat{\\rm ATE} = \\bar\\varphi` and its asymptotic SE is
    :math:`\\sigma(\\varphi)/\\sqrt{n}` regardless of which CATE
    estimator (S/T/X/R/DR) the user has chosen for heterogeneity.
    """
    from sklearn.base import clone

    n = len(Y)
    mu1_hat = np.zeros(n, dtype=float)
    mu0_hat = np.zeros(n, dtype=float)
    e_hat = np.zeros(n, dtype=float)

    def _fit(model: Any, Xf: np.ndarray, yf: np.ndarray, wf: Any) -> None:
        # Nuisances are weighted fits when sample weights are given; a
        # learner that cannot take them is refused, not fitted unweighted.
        if wf is None:
            model.fit(Xf, yf)
            return
        try:
            model.fit(Xf, yf, sample_weight=wf)
        except TypeError as exc:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"metalearner(weights=): {learner_class_name(model)}.fit does not "
                "accept sample_weight."
            ) from exc

    for tr, te in _fold_splits(X, n_folds, seed, fold_indices):
        X_tr, Y_tr, D_tr = X[tr], Y[tr], D[tr]
        W_tr = None if sample_weight is None else sample_weight[tr]
        X_te = X[te]
        if isinstance(outcome_model, tuple):  # (control model, treated model)
            m0, m1 = clone(outcome_model[0]), clone(outcome_model[1])
        else:
            m1 = clone(outcome_model)
            m0 = clone(outcome_model)
        tr_mask1 = D_tr == 1
        tr_mask0 = D_tr == 0
        # Fit each arm if both arms present in the training fold; fall
        # back to the arm mean otherwise. With pre-validated data and
        # n_folds=5 this fallback essentially never triggers, but the
        # branch keeps the helper safe on tiny / lopsided samples.
        if tr_mask1.sum() >= 2:
            _fit(
                m1,
                X_tr[tr_mask1],
                Y_tr[tr_mask1],
                None if W_tr is None else W_tr[tr_mask1],
            )
            mu1_hat[te] = m1.predict(X_te)
        else:
            mu1_hat[te] = float(np.mean(Y_tr[tr_mask1])) if tr_mask1.any() else 0.0
        if tr_mask0.sum() >= 2:
            _fit(
                m0,
                X_tr[tr_mask0],
                Y_tr[tr_mask0],
                None if W_tr is None else W_tr[tr_mask0],
            )
            mu0_hat[te] = m0.predict(X_te)
        else:
            mu0_hat[te] = float(np.mean(Y_tr[tr_mask0])) if tr_mask0.any() else 0.0
        prop = clone(propensity_model)
        _fit(prop, X_tr, D_tr, W_tr)
        e_hat[te] = _get_propensity(prop, X_te, clip=clip)
    e_clip = np.asarray(np.clip(e_hat, clip[0], clip[1]), dtype=float)
    n_clip_lo = int(np.sum(e_hat < clip[0]))
    n_clip_hi = int(np.sum(e_hat > clip[1]))
    phi = (
        mu1_hat
        - mu0_hat
        + D * (Y - mu1_hat) / e_clip
        - (1 - D) * (Y - mu0_hat) / (1 - e_clip)
    )
    diag = {
        "mu1_hat": mu1_hat,
        "mu0_hat": mu0_hat,
        "e_hat": e_hat,
        "n_clipped_below": n_clip_lo,
        "n_clipped_above": n_clip_hi,
        "clip": clip,
    }
    return np.asarray(phi, dtype=float), diag


def _is_binary(D: np.ndarray) -> bool:
    """True when the treatment takes the two values 0 and 1 only."""
    return bool(set(np.unique(D)) <= {0.0, 1.0})


def _resolve_learner_folds(
    learner: Any, n: int, D: np.ndarray, context: str
) -> Optional[np.ndarray]:
    """Validate a learner's ``fold_indices`` against the arrays given to fit."""
    raw = getattr(learner, "fold_indices", None)
    if raw is None:
        return None
    from ..core._validate import validate_fold_indices

    return validate_fold_indices(
        raw,
        n,
        context=context,
        n_folds=learner.n_folds,
        binary_target=D if _is_binary(D) else None,
    )


# ======================================================================
# S-Learner
# ======================================================================


class SLearner:
    """
    S-Learner: single model, treatment as a feature.

    Fits one model mu(X, D) and estimates CATE as:
        tau(x) = mu(x, 1) - mu(x, 0)

    Simple but may under-regularise the treatment effect when
    the treatment variable is just one of many features.

    Parameters
    ----------
    model : sklearn estimator, optional
        Outcome model mu(X, D). Default: GradientBoostingRegressor.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> D = (rng.random(n) < 0.5).astype(float)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * D + rng.normal(size=n)
    >>> learner = sp.SLearner().fit(X, Y, D)
    >>> cate = learner.effect(X)
    >>> bool(cate.shape == (n,))
    True

    References
    ----------
    kunzel2019metalearners
    """

    def __init__(self, model: Any = None) -> None:
        self.model = model if model is not None else _default_outcome_model()
        self._fitted = False

    def fit(self, X: Any, Y: Any, D: Any) -> "SLearner":
        """Fit mu(X, D)."""
        from sklearn.base import clone

        X, Y, D = np.asarray(X), np.asarray(Y).ravel(), np.asarray(D).ravel()
        XD = np.column_stack([X, D])
        self._model = clone(self.model)
        self._model.fit(XD, Y)
        self._n_features = X.shape[1]
        self._fitted = True
        return self

    def effect(self, X: Any) -> np.ndarray:
        """Estimate CATE: mu(X,1) - mu(X,0)."""
        X = _prepare_effect_matrix(self, X, context="SLearner.effect()")
        X1 = np.column_stack([X, np.ones(len(X))])
        X0 = np.column_stack([X, np.zeros(len(X))])
        return np.asarray(
            self._model.predict(X1) - self._model.predict(X0), dtype=float
        )


# ======================================================================
# T-Learner
# ======================================================================


class TLearner:
    """
    T-Learner: separate models for each treatment arm.

    Fits mu_1(X) on treated units and mu_0(X) on controls:
        tau(x) = mu_1(x) - mu_0(x)

    Simple and flexible but can suffer from regularisation imbalance
    when treatment/control group sizes differ substantially.

    Parameters
    ----------
    model_0 : sklearn estimator, optional
        Control outcome model. Default: GradientBoostingRegressor.
    model_1 : sklearn estimator, optional
        Treated outcome model. Default: same type as model_0.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> D = (rng.random(n) < 0.5).astype(float)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * D + rng.normal(size=n)
    >>> learner = sp.TLearner().fit(X, Y, D)
    >>> cate = learner.effect(X)
    >>> bool(cate.shape == (n,))
    True

    References
    ----------
    kunzel2019metalearners
    """

    def __init__(self, model_0: Any = None, model_1: Any = None) -> None:
        from sklearn.base import clone

        self.model_0 = model_0 if model_0 is not None else _default_outcome_model()
        self.model_1 = model_1 if model_1 is not None else clone(self.model_0)
        self._fitted = False

    def fit(self, X: Any, Y: Any, D: Any) -> "TLearner":
        from sklearn.base import clone

        X, Y, D = np.asarray(X), np.asarray(Y).ravel(), np.asarray(D).ravel()
        mask1 = D == 1
        mask0 = D == 0

        self._mu0 = clone(self.model_0)
        self._mu1 = clone(self.model_1)
        self._mu0.fit(X[mask0], Y[mask0])
        self._mu1.fit(X[mask1], Y[mask1])
        self._n_features = X.shape[1]
        self._fitted = True
        return self

    def effect(self, X: Any) -> np.ndarray:
        X = _prepare_effect_matrix(self, X, context="TLearner.effect()")
        return np.asarray(self._mu1.predict(X) - self._mu0.predict(X), dtype=float)


# ======================================================================
# X-Learner
# ======================================================================


class XLearner:
    """
    X-Learner (Künzel et al. 2019).

    Two-stage procedure:
    1. Fit mu_0, mu_1 (T-Learner first stage).
    2. Impute individual treatment effects:
       - For treated: D1_i = Y_i - mu_0(X_i)
       - For controls: D0_i = mu_1(X_i) - Y_i
    3. Fit CATE models tau_1(X) on D1 and tau_0(X) on D0.
    4. Combine: tau(x) = e(x)*tau_0(x) + (1-e(x))*tau_1(x)
       where e(x) is the propensity score.

    Particularly effective when treatment/control groups are
    very unbalanced.

    Parameters
    ----------
    model_0 : sklearn estimator, optional
        Control outcome model.
    model_1 : sklearn estimator, optional
        Treated outcome model.
    cate_model_0 : sklearn estimator, optional
        CATE model for control-side imputed effects.
    cate_model_1 : sklearn estimator, optional
        CATE model for treated-side imputed effects.
    propensity_model : sklearn estimator, optional
        Model for e(x) = P(D=1|X).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> e = 1 / (1 + np.exp(-X[:, 0]))
    >>> D = (rng.random(n) < e).astype(float)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * D + rng.normal(size=n)
    >>> learner = sp.XLearner().fit(X, Y, D)
    >>> cate = learner.effect(X)
    >>> bool(cate.shape == (n,))
    True

    References
    ----------
    kunzel2019metalearners
    """

    def __init__(
        self,
        model_0: Any = None,
        model_1: Any = None,
        cate_model_0: Any = None,
        cate_model_1: Any = None,
        propensity_model: Any = None,
    ) -> None:
        from sklearn.base import clone

        self.model_0 = model_0 if model_0 is not None else _default_outcome_model()
        self.model_1 = model_1 if model_1 is not None else clone(self.model_0)
        self.cate_model_0 = (
            cate_model_0 if cate_model_0 is not None else _default_cate_model()
        )
        self.cate_model_1 = (
            cate_model_1 if cate_model_1 is not None else clone(self.cate_model_0)
        )
        self.propensity_model = (
            propensity_model
            if propensity_model is not None
            else _default_propensity_model()
        )
        self._fitted = False

    def fit(self, X: Any, Y: Any, D: Any) -> "XLearner":
        from sklearn.base import clone

        X, Y, D = np.asarray(X), np.asarray(Y).ravel(), np.asarray(D).ravel()
        mask1 = D == 1
        mask0 = D == 0

        # Stage 1: outcome models
        self._mu0 = clone(self.model_0)
        self._mu1 = clone(self.model_1)
        self._mu0.fit(X[mask0], Y[mask0])
        self._mu1.fit(X[mask1], Y[mask1])

        # Stage 2: imputed treatment effects
        D1 = Y[mask1] - self._mu0.predict(X[mask1])  # treated imputation
        D0 = self._mu1.predict(X[mask0]) - Y[mask0]  # control imputation

        self._tau1 = clone(self.cate_model_1)
        self._tau0 = clone(self.cate_model_0)
        self._tau1.fit(X[mask1], D1)
        self._tau0.fit(X[mask0], D0)

        # Propensity score
        self._prop = clone(self.propensity_model)
        self._prop.fit(X, D)

        self._n_features = X.shape[1]
        self._fitted = True
        return self

    def effect(self, X: Any) -> np.ndarray:
        X = _prepare_effect_matrix(self, X, context="XLearner.effect()")
        e = _get_propensity(self._prop, X)
        tau0 = self._tau0.predict(X)
        tau1 = self._tau1.predict(X)
        return np.asarray(e * tau0 + (1 - e) * tau1, dtype=float)


# ======================================================================
# R-Learner
# ======================================================================


class RLearner:
    """
    R-Learner (Nie & Wager 2021).

    Based on the Robinson (1988) decomposition:
        Y - m(X) = tau(X) * (D - e(X)) + epsilon

    Estimates nuisance functions m(X) = E[Y|X] and e(X) = E[D|X]
    via cross-fitting, then minimises the R-loss:
        L(tau) = sum_i [ (Y_i - m_hat(X_i)) - tau(X_i)*(D_i - e_hat(X_i)) ]^2

    Achieves quasi-oracle rates under mild conditions.

    The decomposition does not need a binary treatment. With a continuous
    ``D`` the same loss is minimised with ``e(X) = E[D|X]`` fitted by a
    regressor, and ``tau(X)`` is the effect of one more unit of ``D`` at
    ``X`` under an outcome that is linear in ``D`` given ``X``: the
    conditional version of the partially linear model of double machine
    learning.

    Parameters
    ----------
    outcome_model : sklearn estimator, optional
        Model for m(X) = E[Y|X].
    propensity_model : sklearn estimator, optional
        Model for e(X) = E[D|X]: a classifier for a 0/1 treatment (default
        gradient-boosted classifier), a regressor for a continuous one
        (default: the outcome model's default regressor).
    cate_model : sklearn estimator, optional
        Model for tau(X), fitted to the pseudo-outcome with weights
        ``(D - e(X))**2``. Default: gradient boosting with at least 20
        observations per leaf.
    n_folds : int, default 5
        Cross-fitting folds for nuisance estimation.
    fold_indices : array-like of int, optional
        Explicit cross-fitting partition, one label in ``0..n_folds-1``
        per row passed to :meth:`fit`. Default ``None`` keeps the
        historical ``KFold(n_folds, shuffle=True, random_state=42)``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> e = 1 / (1 + np.exp(-X[:, 0]))
    >>> D = (rng.random(n) < e).astype(float)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * D + rng.normal(size=n)
    >>> learner = sp.RLearner(n_folds=3).fit(X, Y, D)
    >>> cate = learner.effect(X)
    >>> bool(cate.shape == (n,))
    True

    References
    ----------
    nie2021quasi
    """

    def __init__(
        self,
        outcome_model: Any = None,
        propensity_model: Any = None,
        cate_model: Any = None,
        n_folds: int = 5,
        fold_indices: Any = None,
    ) -> None:
        self.outcome_model = (
            outcome_model if outcome_model is not None else _default_outcome_model()
        )
        # Resolved in fit(): the default depends on the treatment's type.
        self.propensity_model = propensity_model
        self.cate_model = (
            cate_model if cate_model is not None else _default_pseudo_outcome_model()
        )
        self.n_folds = n_folds
        self.fold_indices = fold_indices
        self._fitted = False

    def fit(self, X: Any, Y: Any, D: Any) -> "RLearner":
        from sklearn.base import clone, is_classifier

        X, Y, D = np.asarray(X), np.asarray(Y).ravel(), np.asarray(D).ravel()
        D = D.astype(float)
        folds = _resolve_learner_folds(self, len(Y), D, "RLearner.fit()")
        binary = _is_binary(D)

        # Cross-fit nuisance
        m_hat = _cross_fit_predict(
            self.outcome_model, X, Y, self.n_folds, fold_indices=folds
        )
        if binary:
            prop = (
                self.propensity_model
                if self.propensity_model is not None
                else _default_propensity_model()
            )
            e_hat = _cross_fit_predict(
                prop,
                X,
                D,
                self.n_folds,
                method=(
                    "predict_proba" if hasattr(prop, "predict_proba") else "predict"
                ),
                fold_indices=folds,
            )
            e_hat = np.asarray(np.clip(e_hat, 0.01, 0.99), dtype=float)
        else:
            prop = (
                self.propensity_model
                if self.propensity_model is not None
                else _default_outcome_model()
            )
            if is_classifier(prop):
                raise MethodIncompatibility(
                    "RLearner: the treatment is not 0/1, so E[D|X] needs a "
                    f"regressor; propensity_model is {type(prop).__name__}.",
                    recovery_hint=(
                        "Pass a regressor as propensity_model, or leave it " "unset."
                    ),
                )
            e_hat = _cross_fit_predict(prop, X, D, self.n_folds, fold_indices=folds)

        # Residuals
        Y_res = Y - m_hat
        D_res = D - e_hat
        self._residuals = (np.asarray(Y_res, float), np.asarray(D_res, float))
        self._binary_treatment = binary

        # R-learner pseudo-outcome: Y_res / D_res
        # Weighted regression: minimise sum (Y_res - tau(X)*D_res)^2
        # Equivalent to fitting tau(X) on pseudo_Y = Y_res / D_res
        # with sample weights w = D_res^2
        weights = D_res**2
        pseudo_Y = np.where(np.abs(D_res) > 1e-6, Y_res / D_res, 0.0)

        self._cate = clone(self.cate_model)
        self._cate.fit(X, pseudo_Y, sample_weight=weights)

        self._n_features = X.shape[1]
        self._fitted = True
        return self

    def effect(self, X: Any) -> np.ndarray:
        X = _prepare_effect_matrix(self, X, context="RLearner.effect()")
        return np.asarray(self._cate.predict(X), dtype=float)


# ======================================================================
# DR-Learner
# ======================================================================


class DRLearner:
    """
    DR-Learner (Kennedy 2023): doubly robust CATE estimation.

    Constructs the doubly robust pseudo-outcome:
        phi(X) = mu_1(X) - mu_0(X)
                 + D*(Y - mu_1(X)) / e(X)
                 - (1-D)*(Y - mu_0(X)) / (1-e(X))

    Then regresses phi on X to obtain tau(X).

    Achieves oracle rates and is robust to mis-specification
    of either the outcome or propensity model (but not both).

    Parameters
    ----------
    outcome_model : sklearn estimator, optional
        Model for mu_d(X) = E[Y|X, D=d].
    propensity_model : sklearn estimator, optional
        Model for e(X) = P(D=1|X).
    cate_model : sklearn estimator, optional
        Final-stage model for tau(X). Default: gradient boosting with at
        least 20 observations per leaf.
    n_folds : int, default 5
        Cross-fitting folds for nuisance estimation.
    fold_indices : array-like of int, optional
        Explicit cross-fitting partition, one label in ``0..n_folds-1``
        per row passed to :meth:`fit`. Default ``None`` keeps the
        historical ``KFold(n_folds, shuffle=True, random_state=42)``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> e = 1 / (1 + np.exp(-X[:, 0]))
    >>> D = (rng.random(n) < e).astype(float)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * D + rng.normal(size=n)
    >>> learner = sp.DRLearner(n_folds=3).fit(X, Y, D)
    >>> cate = learner.effect(X)
    >>> bool(cate.shape == (n,))
    True

    References
    ----------
    kennedy2023towards
    """

    def __init__(
        self,
        outcome_model: Any = None,
        propensity_model: Any = None,
        cate_model: Any = None,
        n_folds: int = 5,
        fold_indices: Any = None,
    ) -> None:
        self.outcome_model = (
            outcome_model if outcome_model is not None else _default_outcome_model()
        )
        self.propensity_model = (
            propensity_model
            if propensity_model is not None
            else _default_propensity_model()
        )
        self.cate_model = (
            cate_model if cate_model is not None else _default_pseudo_outcome_model()
        )
        self.n_folds = n_folds
        self.fold_indices = fold_indices
        self._fitted = False

    def fit(self, X: Any, Y: Any, D: Any) -> "DRLearner":
        from sklearn.base import clone

        X, Y, D = np.asarray(X), np.asarray(Y).ravel(), np.asarray(D).ravel()
        n = len(Y)
        folds = _resolve_learner_folds(self, n, D, "DRLearner.fit()")

        mu1_hat = np.zeros(n, dtype=float)
        mu0_hat = np.zeros(n, dtype=float)
        e_hat = np.zeros(n, dtype=float)

        for train_idx, test_idx in _fold_splits(X, self.n_folds, 42, folds):
            X_tr, D_tr, Y_tr = X[train_idx], D[train_idx], Y[train_idx]
            X_te = X[test_idx]

            # Outcome models (fit on respective treatment arm)
            m1 = clone(self.outcome_model)
            m0 = clone(self.outcome_model)

            tr_mask1 = D_tr == 1
            tr_mask0 = D_tr == 0

            if tr_mask1.sum() > 0:
                m1.fit(X_tr[tr_mask1], Y_tr[tr_mask1])
                mu1_hat[test_idx] = m1.predict(X_te)
            if tr_mask0.sum() > 0:
                m0.fit(X_tr[tr_mask0], Y_tr[tr_mask0])
                mu0_hat[test_idx] = m0.predict(X_te)

            # Propensity
            prop = clone(self.propensity_model)
            prop.fit(X_tr, D_tr)
            e_hat[test_idx] = _get_propensity(prop, X_te)

        # DR pseudo-outcome — note that ``e_hat`` is already passed
        # through ``_get_propensity`` which clips to (0.01, 0.99).  We
        # also surface raw clip counts so the wrapper can warn on poor
        # overlap.
        n_clip_lo = int(np.sum(e_hat <= 0.01 + 1e-12))
        n_clip_hi = int(np.sum(e_hat >= 0.99 - 1e-12))
        phi = (
            mu1_hat
            - mu0_hat
            + D * (Y - mu1_hat) / e_hat
            - (1 - D) * (Y - mu0_hat) / (1 - e_hat)
        )

        # Final CATE model
        self._cate = clone(self.cate_model)
        self._cate.fit(X, phi)

        # Store pseudo-outcomes + diagnostics so the high-level
        # ``metalearner`` wrapper can reuse them for ATE / SE without
        # re-running cross-fitting.
        self._pseudo_outcomes = np.asarray(phi, dtype=float)
        self._pseudo_diag = {
            "mu1_hat": mu1_hat,
            "mu0_hat": mu0_hat,
            "e_hat": e_hat,
            "n_clipped_below": n_clip_lo,
            "n_clipped_above": n_clip_hi,
            "clip": (0.01, 0.99),
        }

        self._n_features = X.shape[1]
        self._fitted = True
        return self

    def effect(self, X: Any) -> np.ndarray:
        X = _prepare_effect_matrix(self, X, context="DRLearner.effect()")
        return np.asarray(self._cate.predict(X), dtype=float)


# ======================================================================
# High-level API
# ======================================================================


@records_call("metalearner")
@accepts_aliases(_strict=True, controls="covariates")
@accepts_vce(default="robust")
@_expands_categorical("covariates", "x")
@weight_rule("metalearner", blank=True)
def metalearner(
    data: pd.DataFrame,
    y: str,
    treat: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    learner: str = "dr",
    outcome_model: Optional[Any] = None,
    propensity_model: Optional[Any] = None,
    cate_model: Optional[Any] = None,
    n_folds: int = 5,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    d: Optional[str] = None,
    x: Optional[List[str]] = None,
    fold_indices: Optional[Any] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
) -> CausalResult:
    """
    Estimate heterogeneous treatment effects using meta-learners.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Binary treatment variable (0/1). ``learner='r'`` also takes a
        continuous treatment; see Notes.
    covariates : list of str
        Covariate / effect modifier variables. A text or ``category``
        column is expanded to indicator columns.
    learner : str, default 'dr'
        Meta-learner type: 's', 't', 'x', 'r', or 'dr'.
    outcome_model : sklearn estimator or (control, treated) pair, optional
        Custom ML model for outcome nuisance. For ``learner='t'`` and
        ``'x'`` a pair ``(control_model, treated_model)`` fits a different
        learner in each arm, which is the point of those two learners when
        the arms differ in size or in how smooth the response is (Kunzel
        et al. fit a forest to the large arm and a linear model to the
        small one). The pair is also used, arm by arm, in the AIPW scores
        behind ``estimate`` and ``se``.
    propensity_model : sklearn estimator, optional
        Custom propensity score model (used by X/R/DR learners).
    cate_model : sklearn estimator or (control, treated) pair, optional
        Custom model for final CATE stage (X/R/DR learners). The default
        of the R- and DR-learners is gradient boosting with at least 20
        observations per leaf, because the pseudo-outcomes they regress on
        have heavy tails. For ``learner='x'`` a pair
        ``(model_fit_on_controls, model_fit_on_treated)`` sets the two
        second-stage regressions separately.
    n_folds : int, default 5
        Cross-fitting folds for nuisance estimation (used by R/DR
        learners and the unified AIPW SE path; see Notes).
    n_bootstrap : int, default 200
        **Deprecated and ignored** as of v1.11.4. Previously the SE for
        S/T/X/R-Learner came from a re-sampling bootstrap of the fitted
        CATE values, which treats τ̂ as fixed and severely
        under-estimates uncertainty. The function now uses the AIPW
        influence function for SE regardless of ``learner=``. The
        argument is kept for backward compatibility and will be removed
        in a future minor release.
    alpha : float, default 0.05
        Significance level.
    fold_indices : array-like of int, optional
        Explicit cross-fitting partition: one label per row of ``data``,
        the labels being exactly ``0, ..., n_folds-1`` (the convention
        ``sp.dml(fold_indices=...)`` uses); rows dropped for missing values
        are dropped from the vector too. It replaces every internal split
        on this code path -- the R-/DR-Learner nuisance cross-fit and the
        AIPW cross-fit behind ``estimate`` / ``se`` for the S/T/X/R
        learners. Each training complement must contain treated and
        control units. The default ``None`` keeps the historical
        ``KFold(n_folds, shuffle=True, random_state=42)``; passing that
        split's labels reproduces the default result exactly.
    weights : str, optional
        Sampling-weight column. The AIPW score behind ``estimate`` / ``se``
        is then a weighted cross-fit (weighted outcome and propensity
        fits, weighted mean, weighted influence function) for every
        ``learner=``. The CATE function itself is fitted unweighted.
    cluster : str, optional
        Cluster column. Cross-fitting folds are formed over whole clusters
        and the SE sums the influence function within clusters, centred,
        with ``G/(G-1)`` -- which reduces to the default SE when every row
        is its own cluster.

    Returns
    -------
    CausalResult
        Result with ATE estimate, SE, CI, p-value, and individual
        CATE predictions accessible via ``result.model_info['cate']``.
        ``model_info['estimation_rows']`` holds the positions, in ``data``,
        of the rows behind ``cate`` (complete cases); the CATE diagnostics
        (``sp.cate_by_group``, ``sp.blp_test``, ``sp.gate_test``) use it to
        pair each effect with its own row.

    Notes
    -----
    **ATE / SE convention (v1.11.4+).** Regardless of which CATE
    estimator the user selects via ``learner=``, the population ATE and
    its SE are computed via the AIPW (DR) pseudo-outcome:

    .. math::

       \\varphi_i = \\hat\\mu_1(X_i) - \\hat\\mu_0(X_i)
                  + \\frac{D_i (Y_i - \\hat\\mu_1(X_i))}{\\hat e(X_i)}
                  - \\frac{(1-D_i)(Y_i - \\hat\\mu_0(X_i))}{1 - \\hat e(X_i)}

    with :math:`\\hat{\\rm ATE} = \\bar\\varphi`,
    :math:`\\widehat{\\rm SE} = \\sigma(\\varphi)/\\sqrt n`. AIPW is
    the semiparametric-efficient estimating function for
    :math:`E[Y(1) - Y(0)]` (van der Laan & Robins 2003; Kennedy 2023),
    so the SE is valid for *any* CATE estimator. The chosen
    ``learner=`` determines τ̂(X) (heterogeneity); ATE inference is
    learner-independent.

    Prior to v1.11.4, S/T/X/R-Learner used ``mean(τ̂)`` as ATE and a
    re-sampling bootstrap of τ̂ as SE. The bootstrap silently treated
    τ̂ as fixed → systematically too small SEs and severe under-
    coverage. ⚠️ This is a correctness fix; numerical results will
    change for non-DR learners.

    **What ``se`` does and does not describe.** A consequence of the
    convention above is that ``result.estimate`` and ``result.se`` are
    numerically *identical* across ``learner='s'``, ``'t'``, ``'x'`` and
    ``'dr'`` when the same outcome and propensity models are supplied:
    they describe the AIPW average, not the chosen learner. The
    learner-specific quantity is the fitted effect function
    ``result.model_info['cate']`` and its mean
    ``result.model_info['cate_mean']``, for which **no standard error is
    provided** (``model_info['cate_mean_se'] is None``). Pairing
    ``cate_mean`` with ``se`` produces an interval for the wrong
    functional; the learner-controlled Monte Carlo in the ML4CI companion
    paper shows the resulting coverage number measures the mismatch
    rather than the estimator. To compare learners at the average,
    compare ``cate_mean`` across calls and bootstrap the whole procedure
    for its uncertainty.

    **Continuous treatment (``learner='r'``).** The R-loss
    :math:`\\sum_i [(Y_i - \\hat m(X_i)) - \\tau(X_i)(D_i - \\hat e(X_i))]^2`
    is defined for any real-valued treatment, with
    :math:`\\hat e(X) = \\hat E[D \\mid X]` fitted by a regressor
    (``propensity_model``, default the outcome model's default). Then
    ``model_info['cate']`` is the effect of one more unit of the treatment
    at each ``X``, under an outcome linear in the treatment given ``X``.
    ``estimate`` is the partially linear coefficient
    :math:`\\sum_i \\tilde D_i \\tilde Y_i / \\sum_i \\tilde D_i^2` on the
    cross-fitted residuals (``estimand='APE'``): the average of
    :math:`\\tau(X)` weighted by the conditional variance of the treatment,
    with the standard error of its influence function. There are no
    propensity scores to clip, so the overlap diagnostics are empty.

    .. versionchanged:: 1.62.0
        The default tree ensembles are grown on covariates (and outcomes) of
        order one; scikit-learn's absolute tie rule used to ignore differences
        below 1e-7 in a covariate.

    References
    ----------
    Künzel, S. R., Sekhon, J. S., Bickel, P. J. and Yu, B. (2019).
    Metalearners for estimating heterogeneous treatment effects using
    machine learning. *Proceedings of the National Academy of Sciences*,
    116(10), 4156-4165. [@kunzel2019metalearners]

    Kennedy, E. H. (2023). Towards optimal doubly robust estimation of
    heterogeneous causal effects. *Electronic Journal of Statistics*,
    17(2), 3008-3049. [@kennedy2023towards]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> age = rng.normal(40, 8, n)
    >>> edu = rng.normal(13, 2, n)
    >>> training = (rng.random(n) < 0.5).astype(int)
    >>> wage = 0.05 * age + 0.3 * edu + (2.0 + 0.1 * edu) * training \\
    ...        + rng.normal(size=n)
    >>> df = pd.DataFrame({"wage": wage, "training": training,
    ...                    "age": age, "edu": edu})
    >>> result = sp.metalearner(df, y='wage', treat='training',
    ...                         covariates=['age', 'edu'],
    ...                         learner='dr', n_folds=3)
    >>> bool(isinstance(result.estimate, float))
    True
    >>> cate = result.model_info['cate']  # per-unit effects
    >>> bool(cate.shape == (n,))
    True
    """
    from sklearn.base import clone

    from ..core._param_aliases import resolve_alias

    treat = resolve_alias("treat", treat, "d", d)
    covariates = resolve_alias("covariates", covariates, "x", x)
    if treat is None:
        raise TypeError("metalearner() missing required argument: 'treat' (alias 'd')")
    if covariates is None:
        raise TypeError(
            "metalearner() missing required argument: 'covariates' (alias 'x')"
        )

    design = [c for c in (weights, cluster) if c is not None]
    check_columns(
        data, {"weights": weights, "cluster": cluster}, function="sp.metalearner"
    )
    n_input_rows = len(data)
    design_ok = np.ones(n_input_rows, dtype=bool)
    if design:
        # Complete cases on the design columns too, before the usual prep.
        design_ok = data[design].notna().all(axis=1).to_numpy()
        data = data.loc[data[design].notna().all(axis=1)]
    Y, D, X, n = _prepare_data(data, y, treat, covariates, function="sp.metalearner")
    keep_rows = data[[y, treat] + list(covariates)].notna().all(axis=1).to_numpy()
    # Positions, in the frame passed in, of the rows behind ``cate``; the
    # CATE diagnostics use them to pair each effect with its own row.
    estimation_rows = np.flatnonzero(design_ok)[keep_rows]
    sw: Optional[np.ndarray] = None
    if weights is not None:
        sw = data.loc[keep_rows, weights].to_numpy(dtype=float)
        if not np.all(np.isfinite(sw)) or np.any(sw <= 0):

            raise MethodIncompatibility(
                "metalearner: weights must be finite and strictly positive."
            )
        sw = sw * (n / sw.sum())
    cl_codes: Optional[np.ndarray] = None
    if cluster is not None:
        cl_codes = pd.factorize(data.loc[keep_rows, cluster])[0]
        if int(cl_codes.max()) + 1 < n_folds:

            raise DataInsufficient(
                f"metalearner(cluster=): {int(cl_codes.max()) + 1} clusters "
                f"cannot fill n_folds={n_folds} cluster-level folds."
            )

    # A 0/1 treatment for every learner; the R-learner also takes a
    # continuous one (its loss is the same residual-on-residual regression).
    unique_d = np.unique(D)
    binary_treatment = len(unique_d) == 2 and set(unique_d) == {0.0, 1.0}
    if not binary_treatment:
        if str(learner).lower() != "r" or len(unique_d) < 3:
            raise ValueError(
                f"Treatment must be binary (0/1), got unique values: "
                f"{unique_d[:10]}. A continuous treatment is supported by "
                "learner='r' only."
            )
        if propensity_model is not None:
            from sklearn.base import is_classifier

            if is_classifier(propensity_model):

                raise MethodIncompatibility(
                    "metalearner(learner='r'): the treatment is not 0/1, so "
                    "E[D|X] needs a regressor; propensity_model is "
                    f"{learner_class_name(propensity_model)}.",
                    recovery_hint="Pass a regressor, or leave it unset.",
                )

    folds: Optional[np.ndarray] = None
    if fold_indices is not None:
        from ..core._validate import validate_fold_indices

        # The vector is aligned with the frame passed in; rows dropped for a
        # missing weight / cluster are dropped from it like rows dropped for
        # a missing outcome, treatment or covariate.
        keep_input = np.zeros(n_input_rows, dtype=bool)
        keep_input[estimation_rows] = True
        folds = validate_fold_indices(
            fold_indices,
            n_input_rows,
            context="sp.metalearner",
            keep=keep_input,
            n_folds=n_folds,
            binary_target=D if binary_treatment else None,
        )

    if cl_codes is not None:
        if folds is None:
            # Cross-fit over whole clusters so no cluster is split between
            # a nuisance fit and its prediction.
            from sklearn.model_selection import KFold

            n_cl = int(cl_codes.max()) + 1
            cf = np.empty(n_cl, dtype=int)
            for k, (_, te) in enumerate(
                KFold(n_splits=n_folds, shuffle=True, random_state=42).split(
                    np.zeros(n_cl)
                )
            ):
                cf[te] = k
            folds = cf[cl_codes]
        elif (pd.Series(folds).groupby(cl_codes).nunique() > 1).any():

            raise MethodIncompatibility(
                "metalearner(cluster=): the supplied fold_indices split a "
                "cluster across folds."
            )

    learner = learner.lower()
    valid = {"s", "t", "x", "r", "dr"}
    if learner not in valid:
        raise ValueError(f"learner must be one of {valid}, got '{learner}'")

    # A (control, treated) pair gives each arm its own learner. Only the
    # T- and X-learners fit the arms separately.
    for _name, _value, _ok in (
        ("outcome_model", outcome_model, ("t", "x")),
        ("cate_model", cate_model, ("x",)),
    ):
        if isinstance(_value, (tuple, list)):
            if learner not in _ok or len(_value) != 2:
                raise MethodIncompatibility(
                    f"metalearner: {_name}= takes a (control, treated) pair "
                    f"of estimators only for learner in {_ok}; got a "
                    f"sequence of length {len(_value)} with "
                    f"learner={learner!r}.",
                    recovery_hint="Pass a single estimator, or use "
                    "learner='t' / 'x' with a pair.",
                )
    if isinstance(outcome_model, list):
        outcome_model = tuple(outcome_model)
    if isinstance(cate_model, list):
        cate_model = tuple(cate_model)

    def _pair(model: Any) -> Tuple[Any, Any]:
        if isinstance(model, tuple):
            return model[0], model[1]
        return model, (clone(model) if model is not None else None)

    # Build and fit the learner
    est: Any
    if learner == "s":
        est = SLearner(model=outcome_model)
    elif learner == "t":
        _m0, _m1 = _pair(outcome_model)
        est = TLearner(model_0=_m0, model_1=_m1)
    elif learner == "x":
        _m0, _m1 = _pair(outcome_model)
        _c0, _c1 = _pair(cate_model)
        est = XLearner(
            model_0=_m0,
            model_1=_m1,
            cate_model_0=_c0,
            cate_model_1=_c1,
            propensity_model=propensity_model,
        )
    elif learner == "r":
        est = RLearner(
            outcome_model=outcome_model,
            propensity_model=propensity_model,
            cate_model=cate_model,
            n_folds=n_folds,
            fold_indices=folds,
        )
    else:  # 'dr'
        est = DRLearner(
            outcome_model=outcome_model,
            propensity_model=propensity_model,
            cate_model=cate_model,
            n_folds=n_folds,
            fold_indices=folds,
        )

    est.fit(X, Y, D)
    cate = np.asarray(est.effect(X), dtype=float)

    # ATE estimation + SE — unified AIPW (DR pseudo-outcome) path for ALL
    # learners.  Rationale: the chosen learner determines τ̂(X) (CATE),
    # but the semiparametric-efficient estimating function for the
    # population ATE is always the AIPW score (van der Laan & Robins
    # 2003; Kennedy 2023).  Using mean(τ̂(X)) as ATE plus a re-sampling
    # bootstrap of those τ̂ values — as v1.11.3 and earlier did for
    # S/T/X/R-Learner — silently treats τ̂ as fixed and severely
    # under-estimates the SE.  We now reuse DR-Learner's own pseudo
    # outcomes when available (avoids a second cross-fit) and otherwise
    # build them via :func:`_cross_fit_aipw_phi`.
    aipw_diag: dict[str, Any]
    if not binary_treatment:
        # Continuous treatment: the average is the partially linear
        # coefficient, sum(D~ Y~) / sum(D~^2) on the cross-fitted residuals,
        # i.e. the average of tau(X) weighted by the conditional variance of
        # the treatment. Its influence function is the PLR score, and `phi`
        # below is built so that mean(phi) and sd(phi) / sqrt(n) (or their
        # weighted / clustered versions) are that estimate and its SE.
        y_res, d_res = est._residuals
        if sw is not None:
            # The documented weighted cross-fit: E[Y|X] and E[D|X] behind
            # the score are weighted fits (the CATE function itself stays
            # unweighted). Same folds as the R-learner's own nuisances.
            y_res = Y - _cross_fit_predict(
                est.outcome_model, X, Y, n_folds, fold_indices=folds, sample_weight=sw
            )
            d_res = D - _cross_fit_predict(
                (
                    est.propensity_model
                    if est.propensity_model is not None
                    else _default_outcome_model()
                ),
                X,
                D,
                n_folds,
                fold_indices=folds,
                sample_weight=sw,
            )
        om_c = np.ones(n) if sw is None else sw
        j0 = float(np.mean(om_c * d_res**2))
        theta = float(np.mean(om_c * d_res * y_res) / j0)
        phi = theta + d_res * (y_res - theta * d_res) / j0
        aipw_diag = {}
    elif learner == "dr" and hasattr(est, "_pseudo_outcomes") and sw is None:
        phi = np.asarray(est._pseudo_outcomes, dtype=float)
        aipw_diag = getattr(est, "_pseudo_diag", {}) or {}
    else:
        # Use the user-supplied or default outcome / propensity models
        # for a clean, learner-independent AIPW fit.  Without explicit
        # user models this matches the DR-Learner default exactly so
        # results are reproducible across learner= choices.
        _outcome = (
            outcome_model if outcome_model is not None else _default_outcome_model()
        )
        _prop = (
            propensity_model
            if propensity_model is not None
            else _default_propensity_model()
        )
        phi, aipw_diag = _cross_fit_aipw_phi(
            X,
            Y,
            D,
            _outcome,
            _prop,
            n_folds=n_folds,
            fold_indices=folds,
            sample_weight=sw,
        )
    if sw is None and cl_codes is None:
        ate = float(np.mean(phi))
        se = float(np.std(phi, ddof=1) / np.sqrt(n))
    else:
        om = np.ones(n) if sw is None else sw
        ate = float(np.mean(om * phi))
        infl = om * (phi - ate)
        if cl_codes is None:
            se = float(np.std(infl, ddof=1) / np.sqrt(n))
        else:
            # Centred cluster sums with G/(G-1): the line above when every
            # row is its own cluster (same convention as sp.tmle).
            S = np.bincount(cl_codes, weights=infl)
            G = S.shape[0]
            se = float(np.sqrt(G / (G - 1) * np.sum((S - S.mean()) ** 2)) / n)

    # Inference
    if se > 0:
        t_stat = ate / se
        pvalue = float(2 * stats.norm.sf(abs(t_stat)))
    else:
        pvalue = 0.0

    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci = (ate - z_crit * se, ate + z_crit * se)

    learner_names = {
        "s": "S-Learner",
        "t": "T-Learner",
        "x": "X-Learner",
        "r": "R-Learner",
        "dr": "DR-Learner",
    }

    # Overlap diagnostics + warning when many propensities were clipped
    # (the AIPW score blows up at e≈0 or e≈1, so a heavy clip share is
    # a red flag for identification, not a noise issue).
    n_clip_lo = int(aipw_diag.get("n_clipped_below", 0))
    n_clip_hi = int(aipw_diag.get("n_clipped_above", 0))
    clip_share = (n_clip_lo + n_clip_hi) / n if n > 0 else 0.0
    if clip_share > 0.05:
        import warnings

        warnings.warn(
            f"sp.metalearner: {n_clip_lo + n_clip_hi}/{n} "
            f"({100 * clip_share:.1f}%) propensity scores hit the "
            f"{aipw_diag.get('clip', (0.01, 0.99))} clip in the AIPW "
            f"score — overlap is poor and the ATE / SE may be biased "
            f"toward the trimmed sample. Inspect "
            f"result.model_info['aipw_diagnostics'] and consider "
            f"sp.overlap_plot() / a more flexible propensity model.",
            UserWarning,
            stacklevel=2,
        )

    model_info = {
        "learner": learner_names[learner],
        "n_covariates": len(covariates),
        "n_folds": n_folds if learner in ("r", "dr") else None,
        # ``outcome`` and ``propensity`` enter the estimate and its SE;
        # ``cate`` only the effect function.
        "nuisance_learners": {
            "outcome": _nuisance_label(outcome_model),
            "propensity": _nuisance_label(propensity_model),
            "cate": _nuisance_label(cate_model),
        },
        "cross_fit_partition": (
            "fold_indices"
            if fold_indices is not None
            else f"KFold(n_splits={n_folds}, shuffle=True, random_state=42)"
            + ("" if cluster is None else " over clusters")
        ),
        # All learners now use AIPW (DR pseudo-outcome) for ATE + SE —
        # the chosen learner only governs CATE prediction. See the
        # ``ate_method`` note in the docstring + the v1.11.x migration
        # guide.
        "se_method": (
            ("" if cl_codes is None else "cluster_")
            + (
                "aipw_influence_function"
                if binary_treatment
                else "plr_influence_function"
            )
        ),
        "ate_method": (
            "aipw_dr_pseudo_outcome"
            if binary_treatment
            else "partially_linear_residual_regression"
        ),
        "treatment_type": "binary" if binary_treatment else "continuous",
        "weights": weights,
        "cluster": cluster,
        "n_clusters": None if cl_codes is None else int(cl_codes.max()) + 1,
        # ``estimate`` / ``se`` describe the AIPW average and are invariant
        # to ``learner=``; ``cate_mean`` is the learner-specific average of
        # the fitted effect function and ships no standard error.  Stated
        # here so a caller (or an agent reading the result) cannot pair the
        # two by accident.
        "se_refers_to": (
            "estimate (AIPW average), not cate_mean"
            if binary_treatment
            else "estimate (partially linear coefficient), not cate_mean"
        ),
        "cate_mean_se": None,
        "covariates": covariates,
        "estimation_rows": estimation_rows,
        "n_input_rows": n_input_rows,
        "_estimator": est,
        "cate": cate,
        "cate_mean": float(np.mean(cate)),
        "cate_median": float(np.median(cate)),
        "cate_std": float(np.std(cate)),
        "cate_q25": float(np.percentile(cate, 25)),
        "cate_q75": float(np.percentile(cate, 75)),
        "n_treated": int(np.sum(D == 1)) if binary_treatment else None,
        "n_control": int(np.sum(D == 0)) if binary_treatment else None,
        "aipw_diagnostics": {
            "n_clipped_below": n_clip_lo,
            "n_clipped_above": n_clip_hi,
            "clip_share": float(clip_share),
            "clip": aipw_diag.get("clip", (0.01, 0.99)),
        },
    }

    _result = CausalResult(
        method=f"Meta-Learner ({learner_names[learner]})",
        estimand="ATE" if binary_treatment else "APE",
        estimate=ate,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=None,
        model_info=model_info,
        _citation_key="metalearner",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        outcome_model_name = (
            None
            if outcome_model is None
            else (
                "+".join(type(m).__name__ for m in outcome_model)
                if isinstance(outcome_model, tuple)
                else learner_class_name(outcome_model)
            )
        )
        propensity_model_name = (
            learner_class_name(propensity_model)
            if propensity_model is not None
            else None
        )
        cate_model_name = (
            None
            if cate_model is None
            else (
                "+".join(type(m).__name__ for m in cate_model)
                if isinstance(cate_model, tuple)
                else learner_class_name(cate_model)
            )
        )
        _attach_prov(
            _result,
            function="sp.metalearner",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "learner": learner,
                "n_folds": n_folds,
                "n_bootstrap": n_bootstrap,
                "fold_indices_supplied": fold_indices is not None,
                "alpha": alpha,
                "outcome_model": outcome_model_name,
                "propensity_model": propensity_model_name,
                "cate_model": cate_model_name,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# Register citation — kept verbatim in sync with paper.bib (the single source
# of truth per CLAUDE.md §10).  Touching this block requires touching
# paper.bib too; the BibTeX strings below are byte-identical to the entries
# under bib keys @kunzel2019metalearners, @nie2021quasi, @kennedy2023towards.
CausalResult._CITATIONS["metalearner"] = (
    "@article{kunzel2019metalearners,\n"
    "  title={Metalearners for estimating heterogeneous treatment effects "
    "using machine learning},\n"
    '  author={K{\\"u}nzel, S{\\"o}ren R. and Sekhon, Jasjeet S. and '
    "Bickel, Peter J. and Yu, Bin},\n"
    "  journal={Proceedings of the National Academy of Sciences},\n"
    "  volume={116},\n"
    "  number={10},\n"
    "  pages={4156--4165},\n"
    "  year={2019},\n"
    "  publisher={National Academy of Sciences}\n"
    "}\n\n"
    "@article{nie2021quasi,\n"
    "  title={Quasi-oracle estimation of heterogeneous treatment effects},\n"
    "  author={Nie, Xinkun and Wager, Stefan},\n"
    "  journal={Biometrika},\n"
    "  volume={108},\n"
    "  number={2},\n"
    "  pages={299--319},\n"
    "  year={2021},\n"
    "  publisher={Oxford University Press}\n"
    "}\n\n"
    "@article{kennedy2023towards,\n"
    "  title={Towards optimal doubly robust estimation of heterogeneous "
    "causal effects},\n"
    "  author={Kennedy, Edward H.},\n"
    "  journal={Electronic Journal of Statistics},\n"
    "  volume={17},\n"
    "  number={2},\n"
    "  pages={3008--3049},\n"
    "  year={2023}\n"
    "}"
)
