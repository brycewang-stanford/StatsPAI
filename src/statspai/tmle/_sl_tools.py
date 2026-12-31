"""Folds, weights, screeners and variable importance for the Super Learner."""

from __future__ import annotations

import inspect
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import weight_rule
from ..core._learners import bare_learner
from ..exceptions import MethodIncompatibility

Pair = Tuple[np.ndarray, np.ndarray]
_METHODS = ("correlation_pvalue", "correlation_rank", "coefs", "importance")


# ----------------------------------------------------------------- folds


def resolve_folds(fold_indices: Any, n: int) -> Optional[List[Pair]]:
    """The (training, validation) rows of ``fold_indices``; ``None`` if unset."""
    if fold_indices is None:
        return None
    from .cv_schemes import CVFolds

    given = fold_indices
    if isinstance(given, (list, tuple)) and len(given) and isinstance(given[0], tuple):
        given = CVFolds(given, n)
    if isinstance(given, CVFolds):
        if given.n != n:
            raise MethodIncompatibility(
                f"SuperLearner.fit(): the folds were made for {given.n} rows; "
                f"X has {n}.",
                recovery_hint="Make the folds on the sample being fitted.",
                diagnostics={"n": n, "n_fold_indices": given.n},
            )
        return list(given)
    raw = np.asarray(given).ravel()
    if raw.shape[0] != n:
        raise MethodIncompatibility(
            f"SuperLearner.fit(): fold_indices has {raw.shape[0]} entries "
            f"for {n} rows.",
            recovery_hint="Pass one fold id per row of X.",
            diagnostics={"n": n, "n_fold_indices": int(raw.shape[0])},
        )
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)) or not np.array_equal(raw, np.round(raw)):
            raise MethodIncompatibility(
                "SuperLearner.fit(): fold_indices must be whole numbers.",
                recovery_hint="Use integer fold ids such as 0, 1, ..., K-1.",
            )
    _, ids = np.unique(raw, return_inverse=True)
    if ids.max() < 1:
        raise MethodIncompatibility(
            "SuperLearner.fit(): fold_indices holds a single fold; the "
            "cross-validated predictions need at least two.",
            recovery_hint="Assign the rows to two or more folds.",
        )
    return [
        (np.flatnonzero(ids != k), np.flatnonzero(ids == k))
        for k in range(int(ids.max()) + 1)
    ]


# ------------------------------------------------------- learners, weights


def _steps(model: Any) -> List[Tuple[str, Any]]:
    """Steps of a scikit-learn ``Pipeline``; empty for any other learner."""
    steps = getattr(model, "steps", None)
    return (
        list(steps)
        if isinstance(steps, list) and hasattr(model, "_final_estimator")
        else []
    )


def takes_weights(model: Any) -> bool:
    """Does ``fit`` (of the last step, in a pipeline) take ``sample_weight``?"""
    model = bare_learner(model)
    steps = _steps(model)
    if steps:
        return takes_weights(steps[-1][1])
    return "sample_weight" in inspect.signature(model.fit).parameters


def learner_name(model: Any) -> str:
    """Class name; the steps joined by ``+`` for a pipeline."""
    model = bare_learner(model)
    steps = _steps(model)
    return (
        "+".join(learner_name(s) for _, s in steps) if steps else type(model).__name__
    )


def fit_one(model: Any, X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray]) -> None:
    """Fit with the observation weights, also through a pipeline.

    In a scikit-learn ``Pipeline`` the weights go to every step that takes
    ``sample_weight``, so a screener or scaler sees the same weighted sample
    as the learner after it.
    """
    if w is None:
        model.fit(X, y)
        return
    steps = _steps(model)
    if not takes_weights(model) and steps:
        raise _no_weights(learner_name(model))
    if steps:
        weights = {
            f"{name}__sample_weight": w
            for name, step in steps
            if step is not None and not isinstance(step, str) and takes_weights(step)
        }
        model.fit(X, y, **weights)
        return
    try:
        model.fit(X, y, sample_weight=w)
    except TypeError as exc:
        raise _no_weights(learner_name(model)) from exc


def _no_weights(name: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"SuperLearner: {name}.fit does not accept sample_weight, so it cannot "
        "be fitted with weights.",
        recovery_hint="Use learners that accept sample_weight.",
    )


# -------------------------------------------------------------- screeners


class LearnerScreener:
    """Choose columns before a learner is fitted (a pipeline step).

    Made by :func:`sl_screener`. Follows scikit-learn's transformer contract.

    Parameters
    ----------
    method, threshold, n_keep, min_keep, learner, always
        See :func:`sl_screener`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(300, 4))
    >>> y = 2 * X[:, 2] + rng.normal(size=300)
    >>> sp.sl_screener("correlation_rank", n_keep=1).fit(X, y).selected_.tolist()
    [2]
    """

    _estimator_type = "transformer"

    def __init__(
        self,
        method: str = "correlation_pvalue",
        threshold: Optional[float] = None,
        n_keep: Optional[int] = None,
        min_keep: int = 2,
        learner: Any = None,
        always: Optional[Sequence[int]] = None,
    ) -> None:
        self.method = method
        self.threshold = threshold
        self.n_keep = n_keep
        self.min_keep = min_keep
        self.learner = learner
        self.always = always

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Constructor parameters (scikit-learn ``get_params``)."""
        del deep
        names = ("method", "threshold", "n_keep", "min_keep", "learner", "always")
        return {k: getattr(self, k) for k in names}

    def set_params(self, **params: Any) -> "LearnerScreener":
        """Set constructor parameters (scikit-learn ``set_params``)."""
        for k, v in params.items():
            if k not in self.get_params():
                raise MethodIncompatibility(
                    f"LearnerScreener: unknown parameter {k!r}.",
                    recovery_hint=f"Valid parameters: {sorted(self.get_params())}.",
                )
            setattr(self, k, v)
        return self

    def __sklearn_tags__(self) -> Any:
        from ..core._sklearn_tags import duck_typed_tags

        tags = duck_typed_tags(self)
        from sklearn.utils import TransformerTags

        tags.transformer_tags = TransformerTags()
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "selected_")

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "LearnerScreener":
        """Find the columns to keep."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        p = X.shape[1]
        w = None if sample_weight is None else np.asarray(sample_weight, float).ravel()
        if self.method in ("correlation_pvalue", "correlation_rank"):
            score, pval = _correlation(X, y, w)
            keep = np.zeros(p, dtype=bool)
            if self.method == "correlation_pvalue":
                keep = pval <= (0.1 if self.threshold is None else self.threshold)
        else:
            score = self._learner_scores(X, y, w)
            cut = 1e-3 if self.threshold is None else self.threshold
            keep = score > cut if self.method == "coefs" else np.zeros(p, dtype=bool)
        order = np.argsort(-score, kind="stable")
        ranked = self.method in ("correlation_rank", "importance")
        most = 2 if ranked and self.n_keep is None else self.n_keep
        if ranked:
            keep[order[:most]] = True
        elif most is not None and keep.sum() > most:
            keep[:] = False
            keep[order[:most]] = True
        if not ranked and keep.sum() < min(self.min_keep, p):
            keep[:] = False
            keep[order[: self.min_keep]] = True
        if self.always is not None:
            keep[np.asarray(self.always, dtype=int)] = True
        self.scores_ = score
        self.selected_ = np.flatnonzero(keep)
        self.n_features_in_ = p
        return self

    def _learner_scores(
        self, X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray]
    ) -> np.ndarray:
        """|coefficient| or importance of the fitted helper learner."""
        from sklearn.base import clone

        model: Any
        if self.learner is not None:
            model = clone(self.learner)
        elif self.method == "coefs":
            from sklearn.linear_model import LassoCV

            from ..core._unit_learners import standardized

            model = standardized(LassoCV(cv=5, random_state=0))
        else:
            from sklearn.ensemble import RandomForestRegressor

            from ..core._unit_learners import tree_units

            model = tree_units(RandomForestRegressor(n_estimators=100, random_state=0))
        fit_one(model, X, y, w)
        last = _steps(model)[-1][1] if _steps(model) else model
        names: tuple = ("coef_", "feature_importances_")
        if getattr(last, "_unit_free", False):  # coefficients on standardised columns
            names = ("standardized_coef_", "feature_importances_")
        for name in names:
            if hasattr(last, name):
                val = np.abs(np.asarray(getattr(last, name), dtype=float))
                val = val.max(axis=0) if val.ndim == 2 else val
                if val.shape[0] == X.shape[1]:
                    return np.asarray(val)
        raise MethodIncompatibility(
            f"sl_screener: {learner_name(model)} has neither coef_ nor "
            "feature_importances_ with one value per column.",
            recovery_hint="Use a lasso, a linear model or a tree ensemble.",
        )

    def transform(self, X: Any) -> np.ndarray:
        """The kept columns of ``X``."""
        if not hasattr(self, "selected_"):
            raise MethodIncompatibility(
                "LearnerScreener.transform(): fit first.",
                recovery_hint="Call fit(X, y), or use it in a pipeline.",
            )
        return np.asarray(np.asarray(X, dtype=np.float64)[:, self.selected_])

    def fit_transform(self, X: Any, y: Any, sample_weight: Any = None) -> np.ndarray:
        """``fit`` then ``transform``."""
        return self.fit(X, y, sample_weight).transform(X)


def _correlation(
    X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """|t| of the (weighted) Pearson correlations and their p-values."""
    from .._deferred import stats

    n = len(y)
    w = np.ones(n) if w is None else w
    w = w / w.sum()
    Xc, yc = X - w @ X, y - w @ y
    vx, vy = w @ Xc**2, float(w @ yc**2)
    flat = vx <= 1e-20 * np.maximum(np.max(X**2, axis=0), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (w @ (Xc * yc[:, None])) / np.sqrt(vx * vy)
        t = np.abs(r) * np.sqrt((n - 2) / np.clip(1 - r**2, 1e-300, None))
    t = np.where(flat | ~np.isfinite(t), 0.0, t)
    return t, np.asarray(2 * stats.t.sf(t, n - 2))


def sl_screener(
    method: Literal[
        "correlation_pvalue", "correlation_rank", "coefs", "importance"
    ] = "correlation_pvalue",
    *,
    threshold: Optional[float] = None,
    n_keep: Optional[int] = None,
    min_keep: int = 2,
    learner: Any = None,
    always: Optional[Sequence[int]] = None,
) -> LearnerScreener:
    """Covariate screener for a Super Learner library.

    Put it before a learner in a scikit-learn pipeline and pass the pipeline
    to ``sp.super_learner(library=...)``. The screening is then repeated in
    every training fold, so the cross-validated risk accounts for it, as R
    ``SuperLearner`` does with ``list("SL.glm", "screen.corP")`` and ``sl3``
    with ``Pipeline`` and ``Lrnr_screener_*``.

    Parameters
    ----------
    method : {'correlation_pvalue', 'correlation_rank', 'coefs', 'importance'}, \
default 'correlation_pvalue'
        Keep the columns whose Pearson correlation with the outcome has a
        p-value at most ``threshold`` (R ``screen.corP``); the ``n_keep``
        most correlated ones (R ``screen.corRank``); the ones whose
        coefficient in ``learner`` exceeds ``threshold`` in absolute value
        (``screen.glmnet``, ``Lrnr_screener_coefs``); or the ``n_keep`` most
        important in ``learner`` (``screen.randomForest``,
        ``Lrnr_screener_importance``).
    threshold : float, optional
        Default 0.1 for ``'correlation_pvalue'``, 0.001 for ``'coefs'``.
    n_keep : int, optional
        Number of columns kept by the two ranking methods (default 2), and the
        most that the other two keep (default: no limit).
    min_keep : int, default 2
        The two threshold methods never keep fewer; the best-ranked columns
        fill up.
    learner : estimator, optional
        For ``'coefs'`` (default ``LassoCV`` on standardised columns and a
        standardised outcome, whose coefficients ``threshold`` refers to) and
        ``'importance'`` (default a random forest).
    always : sequence of int, optional
        Column positions that are kept in any case, for example the treatment
        (``sl3``'s ``Lrnr_screener_augment``).

    Returns
    -------
    LearnerScreener
        A transformer with ``selected_`` (kept columns) and ``scores_`` after
        fitting.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> from sklearn.linear_model import LinearRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> rng = np.random.default_rng(1)
    >>> X = rng.normal(size=(200, 10))
    >>> y = X[:, 0] - X[:, 1] + rng.normal(size=200)
    >>> screened = make_pipeline(
    ...     sp.sl_screener("correlation_rank", n_keep=2), LinearRegression()
    ... )
    >>> sl = sp.super_learner(X, y, library=[screened, LinearRegression()])
    >>> bool(sl.cv_risks_[0] < sl.cv_risks_[1])
    True

    References
    ----------
    van der Laan, M. J., Polley, E. C. & Hubbard, A. E. (2007). Super Learner.
    *Statistical Applications in Genetics and Molecular Biology*, 6(1).
    [@vanderlaan2007super]
    """
    if method not in _METHODS:
        raise MethodIncompatibility(
            f"sl_screener: unknown method {method!r}.",
            recovery_hint="One of " + ", ".join(repr(m) for m in _METHODS) + ".",
        )
    for name, val, low in (("n_keep", n_keep, 1), ("min_keep", min_keep, 0)):
        if val is not None and (int(val) != val or val < low):
            raise MethodIncompatibility(
                f"sl_screener: {name} must be a whole number >= {low}.",
                recovery_hint=f"Pass {name} as an integer.",
            )
    if learner is not None and method.startswith("correlation"):
        raise MethodIncompatibility(
            f"sl_screener: learner is not used by method {method!r}.",
            recovery_hint="Use method='coefs' or 'importance'.",
        )
    if method in ("correlation_rank", "importance") and threshold is not None:
        raise MethodIncompatibility(
            f"sl_screener: threshold is not used by method {method!r}.",
            recovery_hint="Set n_keep.",
        )
    return LearnerScreener(method, threshold, n_keep, min_keep, learner, always)


# --------------------------------------------------- variable importance


def _loss(
    loss: Union[str, Callable[..., Any]], y: np.ndarray, p: np.ndarray
) -> np.ndarray:
    if callable(loss):
        return np.asarray(loss(y, p), dtype=float)
    if loss == "squared":
        return np.asarray((y - p) ** 2)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.asarray(-(y * np.log(p) + (1 - y) * np.log(1 - p)))


@accepts_aliases(weights="sample_weight", seed="random_state")
@weight_rule("sl_importance", weights=("sample_weight",), rows=("X", "y"))
def sl_importance(
    learner: Any,
    X: Any,
    y: Any,
    *,
    by: Literal["permute", "remove"] = "permute",
    metric: Literal["difference", "ratio"] = "difference",
    loss: Union[Literal["squared", "log"], Callable[..., Any]] = "squared",
    groups: Optional[Mapping[str, Sequence[Any]]] = None,
    n_repeats: int = 5,
    sample_weight: Any = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Variable importance of a Super Learner from its cross-validated risk.

    How much the cross-validated risk of the ensemble rises when a covariate
    is permuted, or when the ensemble is fitted without it (R
    ``sl3::importance`` with ``type = "permute"`` / ``"remove"`` and
    ``fold_number = "validation"``).

    Parameters
    ----------
    learner : SuperLearner
        Fitted or not: its library, folds and meta-learner are fitted again on
        ``X`` and ``y``.
    X : array-like or DataFrame (n, p)
    y : array-like (n,)
    by : {'permute', 'remove'}, default 'permute'
        ``'permute'`` shuffles the covariate among the rows and predicts with
        the learners of each training fold; nothing is refitted.
        ``'remove'`` refits the ensemble without the covariate.
    metric : {'difference', 'ratio'}, default 'difference'
        Risk without the information minus, or over, the risk with it.
    loss : {'squared', 'log'} or callable, default 'squared'
        Squared error, the negative log-likelihood of a 0/1 outcome, or a
        function ``loss(y, prediction)`` giving one value per row.
    groups : mapping of str to sequence, optional
        Sets of columns (names, or positions when ``X`` is an array) that are
        permuted or removed together. Default: each column by itself.
    n_repeats : int, default 5
        Permutations averaged per covariate (``'permute'`` only).
    sample_weight : array-like, optional
        Observation weights of the fits and of the risk.
    random_state : int, default 42
        Seed of the permutations.

    Returns
    -------
    pandas.DataFrame
        One row per covariate or group, largest importance first:
        ``feature``, ``importance``, ``risk`` (without the information).
        ``attrs['risk']`` is the risk of the full ensemble.

    Notes
    -----
    Permuting asks how much the fitted ensemble uses the covariate. Removing
    asks what the other covariates cannot replace. In a linear model with
    independent covariates the first is ``2 b**2 Var(x)`` and the second
    ``b**2 Var(x)``; with correlated covariates they can rank differently.
    Neither is a causal effect.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> from sklearn.linear_model import LinearRegression
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("abc"))
    >>> y = 2 * X["b"] + 0.5 * X["a"] + rng.normal(size=500)
    >>> sl = sp.SuperLearner(library=[LinearRegression()])
    >>> sp.sl_importance(sl, X, y)["feature"].tolist()
    ['b', 'a', 'c']

    References
    ----------
    van der Laan, M. J., Polley, E. C. & Hubbard, A. E. (2007). Super Learner.
    *Statistical Applications in Genetics and Molecular Biology*, 6(1).
    [@vanderlaan2007super]
    """
    from sklearn.base import clone

    from .super_learner import SuperLearner

    if not isinstance(learner, SuperLearner):
        raise MethodIncompatibility(
            "sl_importance: learner must be a SuperLearner.",
            recovery_hint="Wrap one learner as sp.SuperLearner(library=[learner]).",
        )
    for name, val, ok in (
        ("by", by, ("permute", "remove")),
        ("metric", metric, ("difference", "ratio")),
        ("loss", "squared" if callable(loss) else loss, ("squared", "log")),
    ):
        if val not in ok:
            raise MethodIncompatibility(
                f"sl_importance: {name} must be one of {ok}, got {val!r}.",
                recovery_hint=f"Set {name} to one of the listed values.",
            )
    if by == "permute" and (int(n_repeats) != n_repeats or n_repeats < 1):
        raise MethodIncompatibility(
            "sl_importance: n_repeats must be a whole number >= 1.",
            recovery_hint="The default is 5.",
        )
    names = (
        list(X.columns)
        if isinstance(X, pd.DataFrame)
        else list(range(np.asarray(X).reshape(len(X), -1).shape[1]))
    )
    sets: Dict[Any, List[int]] = {c: [j] for j, c in enumerate(names)}
    if groups is not None:
        unknown = [c for cols in groups.values() for c in cols if c not in names]
        if unknown or not groups or any(len(c) == 0 for c in groups.values()):
            raise MethodIncompatibility(
                f"sl_importance: groups has empty sets or unknown columns {unknown}.",
                recovery_hint="Map each group name to column names of X "
                "(positions for an array).",
            )
        sets = {g: [names.index(c) for c in cols] for g, cols in groups.items()}
    if by == "remove" and any(len(v) == len(names) for v in sets.values()):
        raise MethodIncompatibility(
            "sl_importance: by='remove' would leave no covariate.",
            recovery_hint="Use by='permute', or smaller groups.",
        )

    def fresh() -> Any:
        return SuperLearner(**learner.get_params())

    base = fresh().fit(X, y, sample_weight=sample_weight)
    Xa, ya = base._prepare_fit_arrays(X, y)
    sw = None if sample_weight is None else np.asarray(sample_weight, float).ravel()
    rows = base.cv_rows_
    w_cv = None if sw is None else sw[rows]
    pos = {}
    for k in range(base.n_cv_folds_):
        pos[k] = np.flatnonzero(base.fold_ids_ == k)

    def risk(pred: np.ndarray) -> float:
        return float(np.average(_loss(loss, ya[rows], pred), weights=w_cv))

    full = risk(base.cv_preds_ @ base.weights_)
    out = {}
    if by == "remove":
        for name, cols in sets.items():
            sl = fresh()
            sl.fold_indices = base.cv_splits_
            sl.fit(np.delete(Xa, cols, axis=1), ya, sample_weight=sample_weight)
            same = sl.cv_preds_ @ sl.weights_
            out[name] = risk(same)
    else:
        active = [k for k in range(len(base.library_)) if base.weights_[k] > 0]
        fitted = []
        for train, _ in base.cv_splits_:
            models = []
            for k in active:
                m = clone(base.library_[k])
                fit_one(m, Xa[train], ya[train], None if sw is None else sw[train])
                models.append(m)
            fitted.append(models)
        rng = np.random.default_rng(random_state)
        perms = [rng.permutation(len(ya)) for _ in range(int(n_repeats))]
        for name, cols in sets.items():
            total = 0.0
            for perm in perms:
                Xp = Xa.copy()
                Xp[:, cols] = Xa[np.ix_(perm, cast(Any, cols))]
                pred = np.zeros(len(rows))
                for f, models in enumerate(fitted):
                    at = Xp[rows[pos[f]]]
                    for k, m in zip(active, models):
                        pred[pos[f]] += base.weights_[k] * base._predict_one(m, at)
                total += risk(pred)
            out[name] = total / len(perms)
    tab = pd.DataFrame(
        {
            "feature": list(out),
            "importance": [
                r - full if metric == "difference" else r / full for r in out.values()
            ],
            "risk": list(out.values()),
        }
    )
    tab = tab.sort_values("importance", ascending=False, ignore_index=True)
    tab.attrs.update(risk=full, by=by, metric=metric, n_folds=base.n_cv_folds_)
    return tab
