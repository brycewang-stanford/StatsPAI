"""``sp.random_forest`` and ``sp.boosting``.

The single trees are grown by scikit-learn; sampling, out-of-bag errors,
importance by variable, the number of boosting steps and the interface are
written here, in the conventions of R ``randomForest`` and ``gbm``.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._units import binary_scale
from ..exceptions import MethodIncompatibility
from ._frame import Training, folds_of, read_training
from ._model import PredictionModel, attach, common_fields, confusion, importance_lines

__all__ = ["random_forest", "RandomForestResult", "boosting", "BoostingResult"]


def _matrix(p: Any, frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    M, _, owner = p.dummies(frame)
    return np.ascontiguousarray(M, dtype=np.float32), owner


def _impurity_gain(tree: Any, owner: np.ndarray, p: int) -> np.ndarray:
    """Total decrease of weight times impurity over the splits of a tree."""
    t = tree.tree_
    inner = np.flatnonzero(t.children_left >= 0)
    mass = t.weighted_n_node_samples * t.impurity
    gain = mass[inner] - mass[t.children_left[inner]] - mass[t.children_right[inner]]
    return np.bincount(owner[t.feature[inner]], weights=gain, minlength=p)


@dataclass(repr=False)
class RandomForestResult(PredictionModel):
    """Forest returned by :func:`statspai.random_forest`.

    Attributes
    ----------
    importance : pandas.DataFrame
        By variable: ``permutation`` (mean increase over the trees of the
        out-of-bag error when the variable is permuted), ``permutation_z``
        (that mean over its standard error), ``impurity`` (decrease of the
        node impurity, summed over splits, averaged over trees).
    oob_error : float
        Out-of-bag mean squared error, or share misclassified.
    r2 : float or None
        Share of the variance explained out of bag (regression).
    oob_prediction : pandas.Series
    error_path : numpy.ndarray
        Out-of-bag error of the first 1, 2, ... trees.
    confusion : pandas.DataFrame or None
        Actual class by out-of-bag prediction, with the error of each class.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.uniform(size=(200, 3)), columns=list("abc"))
    >>> d["y"] = 4 * d.a + rng.normal(size=200) * 0.2
    >>> fit = sp.random_forest(d, "y", list("abc"), n_trees=50, seed=0)
    >>> fit.importance.index[0]
    'a'
    >>> bool(fit.r2 > 0.8)
    True
    """

    _citation_keys = ("breiman2001random",)
    _function = "random_forest"

    importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    oob_error: float = float("nan")
    r2: Optional[float] = None
    oob_prediction: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    error_path: np.ndarray = field(default_factory=lambda: np.empty(0))
    confusion: Optional[pd.DataFrame] = None
    n_trees: int = 0
    max_features: int = 0
    _trees: List[Any] = field(default_factory=list, repr=False)

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        assert self._predictors is not None
        X, _ = _matrix(self._predictors, frame)
        if self.classes is None:
            total = np.zeros(len(X))
            for tree in self._trees:
                total += tree.predict(X, check_input=False)
            return total / len(self._trees)
        votes = np.zeros((len(X), len(self.classes)))
        rows = np.arange(len(X))
        for tree in self._trees:
            votes[rows, _tree_class(tree, X)] += 1.0
        return votes / len(self._trees)

    @property
    def params(self) -> pd.Series:
        """The impurity importance of each variable."""
        return self.importance["impurity"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The importance table."""
        return self.importance

    def summary(self) -> str:
        lines = self._head("Random forest")
        lines.append(
            f"Trees             : {self.n_trees}, {self.max_features} variables "
            "tried at each split"
        )
        if self.classes is None:
            lines.append(f"Out-of-bag MSE    : {self.oob_error:.5g}")
            lines.append(f"Variance explained: {100 * float(self.r2 or 0):.2f}%")
        else:
            lines.append(f"Out-of-bag error  : {100 * self.oob_error:.2f}%")
            assert self.confusion is not None
            lines += ["", self.confusion.to_string(float_format=lambda v: f"{v:.3f}")]
        return "\n".join(lines + importance_lines(self.importance))


def _tree_class(tree: Any, X: np.ndarray) -> np.ndarray:
    """Code of the class with the largest share in the leaf of each row."""
    t = tree.tree_
    leaf = t.apply(X)
    code = tree.classes_.astype(int)
    return np.asarray(code[t.value[:, 0, :].argmax(axis=1)[leaf]])


def random_forest(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    n_trees: int = 500,
    max_features: Union[None, int, float] = None,
    min_node: Optional[int] = None,
    max_leaves: Optional[int] = None,
    replace: bool = True,
    sample_size: Union[None, int, float] = None,
    weights: Optional[str] = None,
    importance: bool = True,
    seed: Optional[int] = None,
    n_jobs: int = 1,
) -> RandomForestResult:
    """Random forest for a number or for classes.

    Averages many deep trees, each grown on a bootstrap sample with a random
    subset of the predictors tried at every split [@breiman2001random].
    Reports the out-of-bag error and the importance of each variable. The
    conventions and defaults are those of R ``randomForest::randomForest``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes.
    x : sequence of str
        Predictors, numbers or categories.
    formula : str, optional
        ``'y ~ a + b'`` or ``'y ~ .'`` in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    n_trees : int, default 500
    max_features : int or float, optional
        Predictors tried at each split (``mtry``): a number, or a share of
        them. Default a third for a regression and the square root for
        classes. All of them gives bagging.
    min_node : int, optional
        A node is split only with more rows than this (``nodesize``).
        Default 5 for a regression, 1 for classes.
    max_leaves : int, optional
        Largest number of leaves per tree. The node whose split helps most is
        opened first, as in ``gbm``; ``randomForest(maxnodes=)`` goes level
        by level and can stop at another tree.
    replace : bool, default True
        Sample rows with replacement.
    sample_size : int or float, optional
        Rows drawn for each tree, as a number or a share. Default all of
        them with replacement, 0.632 of them without.
    weights : str, optional
        Column of sampling weights: rows are drawn in proportion to it, and
        it is used nowhere else (``weights`` of ``randomForest``).
    importance : bool, default True
        Compute the permutation importance as well.
    seed : int, optional
    n_jobs : int, default 1
        Threads that grow trees. Results do not depend on it.

    Returns
    -------
    RandomForestResult

    Notes
    -----
    The trees come from scikit-learn, so a forest agrees with R's only up to
    the random draws. Without any randomness (one tree, all rows, all
    predictors) the two give the same tree.

    A category with three or more levels enters as one indicator per level:
    a split separates one level from the rest, where ``randomForest``
    divides the levels into two sets, and ``max_features`` counts the
    indicators. Importance is reported for the variable as a whole, all its
    indicators permuted together.

    ``permutation`` is the mean over trees of the increase in the out-of-bag
    error (``importance(fit, scale = FALSE)`` in R) and ``permutation_z``
    divides it by its standard error (R's ``%IncMSE``). Variables with many
    distinct values look more important by ``impurity`` than they are.

    For forests with confidence intervals use :func:`statspai.regression_forest`
    and, for treatment effects, :func:`statspai.causal_forest`.

    Examples
    --------
    >>> import statspai as sp
    >>> d = sp.cps_wage().head(300)
    >>> fit = sp.random_forest(d, formula="log_wage ~ education + experience",
    ...                        n_trees=40, seed=1)
    >>> fit.n_trees
    40
    >>> bool(0 < fit.oob_error < d["log_wage"].var())
    True

    References
    ----------
    [@breiman2001random]
    """
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    t = read_training(data, y, x, formula, task, weights, "random_forest")
    X, owner = _matrix(t.predictors, t.frame)
    n, q, p = t.n, X.shape[1], len(t.predictors.names)
    if n_trees < 1:
        raise MethodIncompatibility("random_forest: n_trees must be at least 1.")
    if max_features is None:
        m = max(int(q / 3), 1) if not t.classification else max(int(np.sqrt(q)), 1)
    elif isinstance(max_features, float) and 0 < max_features <= 1:
        m = max(int(max_features * q), 1)
    else:
        m = int(max_features)
    if not 1 <= m <= q:
        raise MethodIncompatibility(
            f"random_forest: max_features must lie between 1 and {q}, the number "
            "of predictor columns.",
            recovery_hint="Leave it out for the default.",
        )
    if sample_size is None:
        size = n if replace else int(np.ceil(0.632 * n))
    elif isinstance(sample_size, float) and 0 < sample_size <= 1:
        size = max(int(np.ceil(sample_size * n)), 1)
    else:
        size = int(sample_size)
    if size < 1 or (not replace and size > n):
        raise MethodIncompatibility(
            f"random_forest: cannot draw {size} of {n} rows"
            + ("." if replace else " without replacement."),
        )
    nodesize = (1 if t.classification else 5) if min_node is None else int(min_node)
    prob = None if weights is None else t.weights / t.weights.sum()
    if prob is not None and not replace and size == n and np.ptp(prob) > 0:
        warnings.warn(
            "random_forest: weights= has no effect here, because every tree "
            "uses all rows. Draw with replacement, or a smaller sample_size.",
            UserWarning,
            stacklevel=2,
        )
    target, unit = _in_units(t)
    kind: Any = DecisionTreeClassifier if t.classification else DecisionTreeRegressor
    streams = np.random.SeedSequence(seed).spawn(int(n_trees))

    def one(stream: Any) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(stream)
        if not replace and size == n:
            rows: np.ndarray = np.arange(n)
        else:
            rows = rng.choice(n, size=size, replace=replace, p=prob)
        tree = kind(
            max_features=m if m < q else None,
            min_samples_split=max(nodesize + 1, 2),
            max_leaf_nodes=max_leaves,
            random_state=int(rng.integers(2**31 - 1)),
        )
        tree.fit(X[rows], target[rows])
        tree.tree_.value[:] *= unit
        tree.tree_.impurity[:] *= unit**2
        out = np.ones(n, dtype=bool)
        out[rows] = False
        free = np.flatnonzero(out)
        rise = np.full(p, np.nan)
        guess = np.empty(0)
        if len(free):
            XF = X[free]
            guess = _tree_class(tree, XF) if t.classification else tree.predict(XF)
            if importance:
                base = _loss(t, free, guess)
                used = np.unique(owner[tree.tree_.feature[tree.tree_.feature >= 0]])
                rise[:] = 0.0
                for j in used:
                    cols = np.flatnonzero(owner == j)
                    moved = XF.copy()
                    moved[:, cols] = XF[np.ix_(rng.permutation(len(free)), cols)]
                    new = (
                        _tree_class(tree, moved)
                        if t.classification
                        else tree.predict(moved)
                    )
                    rise[j] = _loss(t, free, new) - base
        return tree, free, guess, np.vstack([rise, _impurity_gain(tree, owner, p)])

    if n_jobs == 1:
        grown = [one(s) for s in streams]
    else:
        with ThreadPoolExecutor(max_workers=n_jobs if n_jobs > 0 else None) as pool:
            grown = list(pool.map(one, streams))
    K = len(t.classes) if t.classes is not None else 0
    tally = np.zeros((n, max(K, 1)))
    hits = np.zeros(n)
    path = np.full(int(n_trees), np.nan)
    for b, (_, free, guess, _) in enumerate(grown):
        if K:
            tally[free, guess.astype(int)] += 1.0
        else:
            tally[free, 0] += guess
        hits[free] += 1.0
        seen = np.flatnonzero(hits > 0)
        if len(seen):
            path[b] = _loss(t, seen, _average(tally[seen], hits[seen], K))
    seen = np.flatnonzero(hits > 0)
    oob = np.full(n, np.nan)
    oob[seen] = _average(tally[seen], hits[seen], K)
    if 0 < len(seen) < n:
        warnings.warn(
            f"random_forest: {n - len(seen)} rows were never out of bag; grow "
            "more trees for the out-of-bag error.",
            UserWarning,
            stacklevel=2,
        )
    gains = np.array([g[3] for g in grown])
    table: Dict[str, np.ndarray] = {}
    if importance and len(seen):
        rise = gains[:, 0]
        mean = np.nanmean(rise, axis=0)
        B = np.sum(~np.isnan(rise), axis=0)
        sd = np.sqrt(np.nanmean((rise - mean) ** 2, axis=0))
        se = sd / np.sqrt(B)
        table["permutation"] = mean
        table["permutation_z"] = np.divide(
            mean, se, out=np.zeros_like(mean), where=se > 0
        )
    table["impurity"] = gains[:, 1].mean(axis=0)
    names = t.predictors.names
    imp = pd.DataFrame(table, index=names)
    imp = imp.sort_values(imp.columns[0], ascending=False, kind="stable")
    error = float(path[-1])
    oob_series: pd.Series = pd.Series(oob, index=t.frame.index, name="oob_prediction")
    r2 = matrix = None
    if t.classes is not None:
        matrix = confusion(t.y[seen], oob[seen], t.classes)
        labels = np.full(n, None, dtype=object)
        labels[seen] = np.asarray(t.classes, dtype=object)[oob[seen].astype(int)]
        oob_series = pd.Series(labels, index=t.frame.index, name="oob_prediction")
    elif len(seen):
        r2 = 1.0 - error / float(np.mean((t.y - t.y.mean()) ** 2))
    result = RandomForestResult(
        **common_fields(t),
        importance=imp,
        oob_error=error,
        r2=r2,
        oob_prediction=oob_series,
        error_path=path,
        confusion=matrix,
        n_trees=int(n_trees),
        max_features=m,
        model_info={
            "min_node": nodesize,
            "sample_size": size,
            "replace": replace,
            "seed": seed,
            "rows_dropped": int(len(t.keep) - n),
        },
        _trees=[g[0] for g in grown],
    )
    return attach(result, t, data, "random_forest", n_trees=int(n_trees), seed=seed)


def _in_units(t: Training) -> Tuple[np.ndarray, float]:
    """The class numbers, or the outcome over a power of two near its SD.

    The trees of scikit-learn stop at nodes of impurity below 2.2e-16, so an
    outcome in very large units (small numbers) would give smaller trees.
    """
    if t.classification:
        return t.y.astype(int), 1.0
    unit = float(binary_scale(t.y.std()))
    return t.y / unit, unit


def _average(tally: np.ndarray, hits: np.ndarray, K: int) -> np.ndarray:
    return np.asarray(tally.argmax(axis=1) if K else tally[:, 0] / hits, dtype=float)


def _loss(t: Training, rows: np.ndarray, guess: np.ndarray) -> float:
    if t.classification:
        return float(np.mean(guess != t.y[rows]))
    return float(np.mean((guess - t.y[rows]) ** 2))


# ---------------------------------------------------------------- boosting
_LOSSES = {
    "regression": {
        "squared": "squared_error",
        "absolute": "absolute_error",
        "huber": "huber",
        "quantile": "quantile",
    },
    "classification": {"logistic": "log_loss", "exponential": "exponential"},
}


@dataclass(repr=False)
class BoostingResult(PredictionModel):
    """Model returned by :func:`statspai.boosting`.

    Attributes
    ----------
    importance : pandas.DataFrame
        ``influence``: decrease of the squared error of the working residuals
        by the splits of each variable, in percent of the total; ``gain``:
        the same, not scaled.
    train_error, cv_error : numpy.ndarray or None
        Loss after 1, 2, ... trees, on the training data and cross-validated:
        mean squared error (also for ``'huber'``, whose threshold moves from
        tree to tree), deviance for classes, or the loss chosen.
    n_trees : int
        Trees used for predictions: the number with the smallest
        cross-validated loss, or all.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.uniform(size=(200, 2)), columns=["a", "b"])
    >>> d["y"] = np.sin(6 * d.a) + 0.1 * rng.normal(size=200)
    >>> fit = sp.boosting(d, "y", ["a", "b"], n_trees=60, seed=0)
    >>> bool(fit.train_error[-1] < fit.train_error[0] / 3)
    True
    >>> fit.predict(d.head(3)).shape
    (3,)
    """

    _citation_keys = ("friedman2001greedy",)
    _function = "boosting"

    importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    train_error: np.ndarray = field(default_factory=lambda: np.empty(0))
    cv_error: Optional[np.ndarray] = None
    n_trees: int = 0
    n_trees_fitted: int = 0
    learning_rate: float = 0.1
    interaction_depth: int = 1
    loss: str = "squared"
    _model: Any = field(default=None, repr=False)
    _unit: float = field(default=1.0, repr=False)

    def _staged(self, frame: pd.DataFrame) -> np.ndarray:
        assert self._predictors is not None
        X, _ = _matrix(self._predictors, frame)
        stages = (
            self._model.staged_predict(X)
            if self.classes is None
            else self._model.staged_predict_proba(X)
        )
        for i, out in enumerate(stages):
            if i == self.n_trees - 1:
                return self._unit * np.asarray(out)
        raise AssertionError

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        return self._staged(frame)

    @property
    def params(self) -> pd.Series:
        """The relative influence of each variable."""
        return self.importance["influence"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The importance table."""
        return self.importance

    def summary(self) -> str:
        lines = self._head("Gradient boosting")
        lines += [
            f"Loss              : {self.loss}",
            f"Trees             : {self.n_trees} of {self.n_trees_fitted}, "
            f"{self.interaction_depth} split(s) each, learning rate "
            f"{self.learning_rate:g}",
            f"Training loss     : {self.train_error[self.n_trees - 1]:.5g}",
        ]
        if self.cv_error is not None:
            best = self.cv_error[self.n_trees - 1]
            lines.append(f"Cross-validated   : {best:.5g}")
        return "\n".join(lines + importance_lines(self.importance))


def boosting(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    loss: Optional[str] = None,
    quantile: float = 0.5,
    n_trees: int = 100,
    interaction_depth: int = 1,
    learning_rate: float = 0.1,
    min_leaf: int = 10,
    subsample: float = 0.5,
    weights: Optional[str] = None,
    n_folds: int = 0,
    foldid: Union[None, str, Sequence[Any]] = None,
    seed: Optional[int] = None,
) -> BoostingResult:
    """Gradient boosting of small trees.

    Adds many small trees one after the other, each fitted to the errors that
    are left and shrunk by the learning rate [@friedman2001greedy]. The
    defaults and conventions are those of R ``gbm::gbm``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes.
    x : sequence of str
        Predictors, numbers or categories.
    formula : str, optional
        ``'y ~ a + b'`` or ``'y ~ .'`` in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    loss : {'squared', 'absolute', 'huber', 'quantile', 'logistic', \
'exponential'}, optional
        Default ``'squared'`` for a number and ``'logistic'`` (multinomial
        with more than two classes) for classes. ``'exponential'`` is
        AdaBoost, for two classes.
    quantile : float, default 0.5
        Quantile for ``loss='quantile'``; for ``'huber'`` the quantile of
        the absolute residuals beyond which they count linearly (0.9 is
        usual).
    n_trees : int, default 100
        Trees fitted. More are needed with a smaller ``learning_rate``;
        cross-validation says how many to use.
    interaction_depth : int, default 1
        Splits in each tree; 1 gives an additive model.
    learning_rate : float, default 0.1
    min_leaf : int, default 10
        Smallest leaf.
    subsample : float, default 0.5
        Share of the rows drawn, without replacement, for each tree. 1 makes
        the fit deterministic.
    weights : str, optional
        Column of case weights.
    n_folds : int, default 0
        With 2 or more, cross-validate and use the number of trees with the
        smallest loss.
    foldid : str or sequence, optional
        Fold of each row, in place of random ones.
    seed : int, optional

    Returns
    -------
    BoostingResult

    Notes
    -----
    The trees are fitted by scikit-learn, grown best split first up to
    ``interaction_depth`` splits. With ``subsample=1`` a fit gives the
    predictions of ``gbm(bag.fraction = 1)``; with sampling it differs by
    the random draws. A category with three or more levels enters as one
    indicator per level, where ``gbm`` divides the levels into two sets.

    Losses reported for classes are deviances per row (minus twice the log
    likelihood).

    Examples
    --------
    >>> import statspai as sp
    >>> d = sp.cps_wage().head(400)
    >>> fit = sp.boosting(d, formula="log_wage ~ education + experience",
    ...                   n_trees=80, n_folds=3, seed=0)
    >>> bool(1 <= fit.n_trees <= 80)
    True
    >>> bool(abs(fit.importance["influence"].sum() - 100) < 1e-8)
    True

    References
    ----------
    [@friedman2001greedy]
    """
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    t = read_training(data, y, x, formula, task, weights, "boosting")
    group = _LOSSES["classification" if t.classification else "regression"]
    if loss is None:
        loss = "logistic" if t.classification else "squared"
    if loss not in group:
        raise MethodIncompatibility(
            f"boosting: loss must be one of {list(group)} for this outcome, "
            f"got {loss!r}.",
            recovery_hint="Set task= if the outcome was read the wrong way.",
        )
    if loss == "exponential" and len(t.classes or []) != 2:
        raise MethodIncompatibility("boosting: loss='exponential' needs two classes.")
    if n_trees < 1 or interaction_depth < 1 or not 0 < subsample <= 1:
        raise MethodIncompatibility(
            "boosting: n_trees and interaction_depth must be at least 1 and "
            "subsample in (0, 1]."
        )
    if not learning_rate > 0:
        raise MethodIncompatibility("boosting: learning_rate must be positive.")
    if not 0 < quantile < 1:
        raise MethodIncompatibility("boosting: quantile must lie in (0, 1).")
    X, owner = _matrix(t.predictors, t.frame)
    target, unit = _in_units(t)
    chosen = loss

    def fit(rows: np.ndarray) -> Any:
        options: Dict[str, Any] = dict(
            loss=group[chosen],
            n_estimators=int(n_trees),
            learning_rate=float(learning_rate),
            max_leaf_nodes=int(interaction_depth) + 1,
            max_depth=None,
            min_samples_leaf=int(min_leaf),
            subsample=float(subsample),
            random_state=seed,
        )
        if not t.classification:
            options["alpha"] = float(quantile)
        kind: Any = (
            GradientBoostingClassifier
            if t.classification
            else GradientBoostingRegressor
        )
        if signature(kind).parameters["criterion"].default == "friedman_mse":
            options["criterion"] = "squared_error"  # the only one from 1.9 on
        return kind(**options).fit(X[rows], target[rows], sample_weight=t.weights[rows])

    def path(model: Any, rows: np.ndarray) -> np.ndarray:
        """Loss of each row after every number of trees."""
        out = np.empty((int(n_trees), len(rows)))
        stages = (
            model.staged_predict_proba(X[rows])
            if t.classification
            else model.staged_predict(X[rows])
        )
        for i, guess in enumerate(stages):
            if t.classification:
                own = np.clip(guess[np.arange(len(rows)), target[rows]], 1e-300, None)
                out[i] = (
                    np.sqrt((1.0 - own) / own)
                    if chosen == "exponential"
                    else -2.0 * np.log(own)
                )
                continue
            gap = t.y[rows] - unit * guess
            if chosen == "quantile":
                out[i] = np.where(gap > 0, quantile, quantile - 1) * gap
            else:
                out[i] = np.abs(gap) if chosen == "absolute" else gap**2
        return out

    every = np.arange(t.n)
    model = fit(every)
    w = t.weights
    train = path(model, every) @ w / w.sum()
    used, cv = int(n_trees), None
    if n_folds or foldid is not None:
        folds = folds_of(
            t, data, foldid, n_folds, np.random.default_rng(seed), "boosting"
        )
        total = np.zeros(int(n_trees))
        for f in range(folds.max() + 1):
            rest, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            if t.classification and len(np.unique(target[rest])) < len(t.classes or []):
                raise MethodIncompatibility(
                    "boosting: a training fold lacks one of the classes.",
                    recovery_hint="Use fewer folds.",
                )
            total += path(fit(rest), test) @ w[test]
        cv = total / w.sum()
        used = int(np.argmin(cv)) + 1
    p = len(t.predictors.names)
    gain = np.zeros(p)
    for tree in model.estimators_[:used].ravel():
        gain += _impurity_gain(tree, owner, p) * unit**2
    share = 100.0 * gain / gain.sum() if gain.sum() > 0 else gain
    imp = pd.DataFrame({"influence": share, "gain": gain}, index=t.predictors.names)
    result = BoostingResult(
        **common_fields(t),
        importance=imp.sort_values("influence", ascending=False, kind="stable"),
        train_error=train,
        cv_error=cv,
        n_trees=used,
        n_trees_fitted=int(n_trees),
        learning_rate=float(learning_rate),
        interaction_depth=int(interaction_depth),
        loss=loss,
        model_info={
            "min_leaf": int(min_leaf),
            "subsample": float(subsample),
            "seed": seed,
            "rows_dropped": int(len(t.keep) - t.n),
        },
        _model=model,
        _unit=unit,
    )
    return attach(result, t, data, "boosting", n_trees=int(n_trees), seed=seed)
