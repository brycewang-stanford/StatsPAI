"""``sp.svm``: support vector machines with the conventions of R ``e1071``.

Both use LIBSVM; the scaling, the default kernel width, the grid search and
the naming of predictors are written here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from ..exceptions import MethodIncompatibility
from ._frame import error_of, folds_of, read_training
from ._model import PredictionModel, attach, common_fields

__all__ = ["svm", "SVMResult"]

_KERNELS = {
    "radial": "rbf",
    "linear": "linear",
    "polynomial": "poly",
    "sigmoid": "sigmoid",
}


@dataclass(repr=False)
class SVMResult(PredictionModel):
    """Machine returned by :func:`statspai.svm`.

    Attributes
    ----------
    cost, gamma : float
        The values used (chosen by cross-validation from a grid).
    n_support : int
        Number of support vectors.
    support : numpy.ndarray
        Index labels of the rows that are support vectors.
    cv : pandas.DataFrame or None
        ``cost``, ``gamma``, ``cv_error`` and ``cv_sd`` (standard deviation
        over the folds) of every cell of the grid.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
    >>> d["inside"] = np.where(d.a**2 + d.b**2 < 1, "yes", "no")
    >>> fit = sp.svm(d, "inside", ["a", "b"], cost=10)
    >>> bool((fit.predict(d) == d["inside"]).mean() > 0.9)
    True
    """

    _citation_keys = ("cortes1995support", "chang2011libsvm")
    _function = "svm"

    kernel: str = "radial"
    cost: float = 1.0
    gamma: float = float("nan")
    n_support: int = 0
    support: np.ndarray = field(default_factory=lambda: np.empty(0))
    cv: Optional[pd.DataFrame] = None
    scale: pd.DataFrame = field(default_factory=pd.DataFrame)
    _model: Any = field(default=None, repr=False)
    _outcome_scale: Tuple[float, float] = field(default=(0.0, 1.0), repr=False)

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        assert self._predictors is not None
        M = self._predictors.dummies(frame)[0]
        return np.asarray(
            (M - self.scale["mean"].to_numpy()) / self.scale["sd"].to_numpy()
        )

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        if self.classes is not None:
            raise MethodIncompatibility(
                "svm: a support vector machine gives classes, not probabilities.",
                recovery_hint="Use decision_function(data) for a score, or "
                "sp.random_forest / sp.boosting for probabilities.",
            )
        mean, sd = self._outcome_scale
        return np.asarray(self._model.predict(self._design(frame)) * sd + mean)

    def _class(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._model.predict(self._design(frame)), dtype=int)

    @accepts_frames
    def decision_function(self, data: Any) -> pd.DataFrame:
        """Signed decision values, one column per pair of classes ``'a/b'``;
        positive values vote for ``a``."""
        if self.classes is None:
            raise MethodIncompatibility("svm: decision values are for classes.")
        frame, missing = self._complete(data)
        raw = np.asarray(self._model.decision_function(self._design(frame)))
        K = len(self.classes)
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        # LIBSVM: positive for the first of the pair; scikit-learn turns the
        # sign of the two-class value around
        raw = -raw.reshape(-1, 1) if K == 2 else raw
        out = np.full((len(data), len(pairs)), np.nan)
        out[~missing] = raw
        names = [f"{self.classes[i]}/{self.classes[j]}" for i, j in pairs]
        return pd.DataFrame(out, index=data.index, columns=names)

    @property
    def params(self) -> pd.Series:
        """For a linear kernel and a number or two classes: the coefficients
        in the units of the data, ``intercept`` first. For two classes the
        index is positive for the second one."""
        if self.kernel != "linear" or (
            self.classes is not None and len(self.classes) > 2
        ):
            raise MethodIncompatibility(
                "svm: coefficients exist for the linear kernel with a number or "
                "two classes.",
                recovery_hint="Use decision_function(data), or for a regression "
                "partial_dependence(data, variable).",
            )
        b = np.asarray(self._model.coef_, dtype=float).ravel()
        a = float(np.ravel(self._model.intercept_)[0])
        mean, sd = self._outcome_scale
        b = b * sd / self.scale["sd"].to_numpy()
        a = a * sd + mean - float(b @ self.scale["mean"].to_numpy())
        return pd.Series(np.r_[a, b], index=["intercept", *self.scale.index])

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The cross-validation grid, or the scaling of the columns."""
        return self.scale if self.cv is None else self.cv

    def summary(self) -> str:
        lines = self._head("Support vector machine")
        shape = "" if self.kernel == "linear" else f", gamma = {self.gamma:.6g}"
        lines += [
            f"Kernel            : {self.kernel} (cost = {self.cost:g}{shape})",
            f"Support vectors   : {self.n_support}",
        ]
        if self.cv is not None:
            best = self.cv["cv_error"].min()
            lines.append(f"CV error          : {best:.5g}")
            if len(self.cv) > 1:
                lines += [
                    "",
                    self.cv.to_string(index=False, float_format=lambda v: f"{v:.5g}"),
                ]
        return "\n".join(lines)


def _grid(value: Any, name: str) -> List[float]:
    out = [float(v) for v in np.atleast_1d(np.asarray(value, dtype=float))]
    if not out or min(out) <= 0 or not np.isfinite(out).all():
        raise MethodIncompatibility(f"svm: {name} must be positive.")
    return out


def svm(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    kernel: str = "radial",
    cost: Union[float, Sequence[float]] = 1.0,
    gamma: Union[None, float, Sequence[float]] = None,
    degree: int = 3,
    coef0: float = 0.0,
    epsilon: float = 0.1,
    class_weights: Optional[Mapping[Any, float]] = None,
    scale: bool = True,
    n_folds: int = 0,
    foldid: Union[None, str, Sequence[Any]] = None,
    seed: Optional[int] = None,
    tol: float = 1e-3,
) -> SVMResult:
    """Support vector machine for classes or a number.

    Separates classes by the widest margin in the feature space of a kernel
    [@cortes1995support], or fits a number within a tube of half-width
    ``epsilon``. Both this function and R ``e1071::svm`` run LIBSVM
    [@chang2011libsvm]; defaults and scaling follow ``e1071``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes.
    x : sequence of str
        Predictors. A category enters as one indicator per level (one
        indicator for two levels), not scaled.
    formula : str, optional
        ``'y ~ a + b'`` or ``'y ~ .'`` in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    kernel : {'radial', 'linear', 'polynomial', 'sigmoid'}, default 'radial'
    cost : float or sequence of float, default 1
        Price of a violation of the margin. A large value fits the training
        data closely.
    gamma : float or sequence of float, optional
        Width of the radial, polynomial and sigmoid kernels; default one over
        the number of columns.
    degree : int, default 3
    coef0 : float, default 0
    epsilon : float, default 0.1
        Half-width of the tube of a regression, in standard deviations of the
        outcome when ``scale`` is on.
    class_weights : mapping, optional
        Multiplier of the cost of each class, ``{'default': 5}``.
    scale : bool, default True
        Centre numeric columns, and the outcome of a regression, and divide
        them by their standard deviation (divisor ``n - 1``).
    n_folds : int, default 0
        Folds of the cross-validation that picks ``cost`` and ``gamma`` from
        the values given (``e1071::tune.svm``).
    foldid : str or sequence, optional
        Fold of each row, in place of random ones.
    seed : int, optional
    tol : float, default 1e-3
        Stopping tolerance of LIBSVM.

    Returns
    -------
    SVMResult

    Notes
    -----
    The kernels are ``exp(-gamma |u - v|^2)``, ``u'v``,
    ``(gamma u'v + coef0)^degree`` and ``tanh(gamma u'v + coef0)``. More than
    two classes are decided by votes over all pairs.

    The cross-validated error of a cell is the mean over the folds of the
    error in the fold, as in ``e1071``. Every fold is scaled on its own
    training rows.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> d = pd.DataFrame(rng.normal(size=(120, 2)), columns=["a", "b"])
    >>> d["y"] = np.where(d.a * d.b > 0, "same", "opposite")
    >>> fit = sp.svm(d, "y", ["a", "b"], cost=[0.1, 10], n_folds=5, seed=0)
    >>> fit.cost
    10.0
    >>> line = sp.svm(d, "y", ["a", "b"], kernel="linear")
    >>> line.params.index.tolist()
    ['intercept', 'a', 'b']

    References
    ----------
    [@cortes1995support], [@chang2011libsvm]
    """
    from sklearn.svm import SVC, SVR

    if kernel not in _KERNELS:
        raise MethodIncompatibility(
            f"svm: kernel must be one of {list(_KERNELS)}, got {kernel!r}."
        )
    t = read_training(data, y, x, formula, task, None, "svm")
    M, names, owner = t.predictors.dummies(t.frame)
    number = np.array([t.predictors.names[j] not in t.predictors.levels for j in owner])
    costs = _grid(cost, "cost")
    gammas = _grid(1.0 / M.shape[1] if gamma is None else gamma, "gamma")
    if kernel == "linear":
        gammas = gammas[:1]
    weight: Any = None
    if class_weights is not None:
        if t.classes is None:
            raise MethodIncompatibility("svm: class_weights are for classes.")
        unknown = [c for c in class_weights if c not in t.classes]
        if unknown:
            raise MethodIncompatibility(
                f"svm: class_weights names {unknown}, the classes are {t.classes}."
            )
        weight = {t.classes.index(c): float(v) for c, v in class_weights.items()}

    def fit(rows: np.ndarray, c: float, g: float) -> Tuple[Any, Any, Any]:
        mean, sd = np.zeros(M.shape[1]), np.ones(M.shape[1])
        if scale:
            s = M[rows].std(axis=0, ddof=1)
            use = number & (s > 0)
            mean[use], sd[use] = M[rows].mean(axis=0)[use], s[use]
        options: Dict[str, Any] = dict(
            C=c,
            kernel=_KERNELS[kernel],
            gamma=g,
            degree=int(degree),
            coef0=float(coef0),
            tol=float(tol),
            cache_size=200,
        )
        Z, target, out = (M[rows] - mean) / sd, t.y[rows], (0.0, 1.0)
        if t.classification:
            model: Any = SVC(
                class_weight=weight, decision_function_shape="ovo", **options
            )
            target = target.astype(int)
        else:
            model = SVR(epsilon=float(epsilon), **options)
            if scale and target.std() > 0:
                out = (float(target.mean()), float(target.std(ddof=1)))
                target = (target - out[0]) / out[1]
        # libsvm needs no seed here, but scikit-learn draws one from NumPy's
        # global generator when this is None (SVR has no such argument).
        model.random_state = 0
        return model.fit(Z, target), (mean, sd), out

    grid = list(product(gammas, costs))
    table = None
    if n_folds or foldid is not None:
        folds = folds_of(t, data, foldid, n_folds, np.random.default_rng(seed), "svm")
        errors = np.empty((folds.max() + 1, len(grid)))
        for f in range(folds.max() + 1):
            rest, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            for i, (g, c) in enumerate(grid):
                model, (mean, sd), out = fit(rest, c, g)
                guess = model.predict((M[test] - mean) / sd)
                if not t.classification:
                    guess = guess * out[1] + out[0]
                errors[f, i] = error_of(t, test, guess).mean()
        table = pd.DataFrame(
            {
                "cost": [c for _, c in grid],
                "gamma": [g for g, _ in grid],
                "cv_error": errors.mean(axis=0),
                "cv_sd": errors.std(axis=0, ddof=1),
            }
        )
        best_gamma, best_cost = grid[int(table["cv_error"].to_numpy().argmin())]
    elif len(grid) > 1:
        raise MethodIncompatibility(
            "svm: several values of cost or gamma need cross-validation.",
            recovery_hint="Pass n_folds=10.",
        )
    else:
        best_gamma, best_cost = grid[0]
    model, (mean, sd), out = fit(np.arange(t.n), best_cost, best_gamma)
    result = SVMResult(
        **common_fields(t),
        kernel=kernel,
        cost=best_cost,
        gamma=best_gamma,
        n_support=int(len(model.support_)),
        support=t.frame.index.to_numpy()[model.support_],
        cv=table,
        scale=pd.DataFrame({"mean": mean, "sd": sd}, index=names),
        model_info={
            "epsilon": epsilon,
            "degree": degree,
            "coef0": coef0,
            "seed": seed,
            "rows_dropped": int(len(t.keep) - t.n),
        },
        _model=model,
        _outcome_scale=out,
    )
    return attach(result, t, data, "svm", kernel=kernel, cost=best_cost, seed=seed)
