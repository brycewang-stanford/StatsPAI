"""``sp.knn``: k-nearest-neighbour regression and classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._frame import folds_of, read_training
from ._model import PredictionModel, attach, common_fields

__all__ = ["knn", "KNNResult"]


def _neighbours(
    train: np.ndarray, test: np.ndarray, k: int, leave_one_out: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(row of test, row of train, distance)`` of every neighbour: the
    ``k`` nearest and those tied with the last of them."""
    from scipy.spatial import cKDTree

    n = len(train)
    extra = 1 if leave_one_out else 0
    if n - extra < k:
        raise MethodIncompatibility(
            f"knn: k={k} with {n - extra} training rows.",
            recovery_hint="Use a smaller k.",
        )
    ask = min(k + extra + 4, n)
    dist, at = cKDTree(train).query(test, k=list(range(1, ask + 1)))
    if leave_one_out:
        own = at == np.arange(len(test))[:, None]
        dist = np.where(own, np.inf, dist)
        order = np.argsort(dist, axis=1, kind="stable")
        dist = np.take_along_axis(dist, order, axis=1)
        at = np.take_along_axis(at, order, axis=1)
    radius = dist[:, k - 1] * (1.0 + 1e-12)
    full = ask < n and bool(np.any(dist[:, ask - 1 - extra] <= radius))
    if full:  # more ties than were asked for
        rows, cols, ds = [], [], []
        for i in range(0, len(test), 256):
            part = test[i : i + 256]
            d = np.sqrt(((part[:, None, :] - train[None]) ** 2).sum(axis=2))
            if leave_one_out:
                d[np.arange(len(part)), i + np.arange(len(part))] = np.inf
            r = np.partition(d, k - 1, axis=1)[:, k - 1] * (1.0 + 1e-12)
            a, b = np.nonzero(d <= r[:, None])
            rows.append(a + i)
            cols.append(b)
            ds.append(d[a, b])
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(ds)
    a, b = np.nonzero(dist <= radius[:, None])
    return a, at[a, b], dist[a, b]


def _vote(
    rows: np.ndarray,
    cols: np.ndarray,
    dist: np.ndarray,
    n_test: int,
    y: np.ndarray,
    K: int,
    kernel: str,
) -> np.ndarray:
    """Average outcome, or class shares, over the neighbours of each row."""
    if kernel == "uniform":
        w: np.ndarray = np.ones(len(rows))
    else:
        near = np.zeros(n_test, dtype=bool)
        near[rows[dist == 0.0]] = True
        w = np.where(
            near[rows], dist == 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0)
        ).astype(float)
    total = np.bincount(rows, weights=w, minlength=n_test)
    if not K:
        return np.asarray(np.bincount(rows, weights=w * y[cols], minlength=n_test)) / (
            total
        )
    out = np.zeros((n_test, K))
    np.add.at(out, (rows, y[cols].astype(int)), w)
    return np.asarray(out / total[:, None])


def _pick(
    share: np.ndarray, rows: np.ndarray, cols: np.ndarray, dist: np.ndarray, y: Any
) -> np.ndarray:
    """Class with the most votes; of tied classes the one that is closer on
    average, then the first."""
    top = share >= share.max(axis=1, keepdims=True) - 1e-12
    out = top.argmax(axis=1)
    tied = np.flatnonzero(top.sum(axis=1) > 1)
    if len(tied):
        code = y[cols].astype(int)
        total, count = np.zeros(share.shape), np.zeros(share.shape)
        np.add.at(total, (rows, code), dist)
        np.add.at(count, (rows, code), 1.0)
        mean = np.where(top & (count > 0), total / np.maximum(count, 1), np.inf)
        out[tied] = mean[tied].argmin(axis=1)
    return np.asarray(out)


@dataclass(repr=False)
class KNNResult(PredictionModel):
    """Model returned by :func:`statspai.knn`.

    Attributes
    ----------
    k : int
        Neighbours used.
    cv : pandas.DataFrame or None
        Cross-validated error of each ``k`` tried.
    scale : pandas.DataFrame
        Mean and standard deviation taken from each column.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(100, 2)), columns=["a", "b"])
    >>> d["group"] = np.where(d.a + d.b > 0, "up", "down")
    >>> fit = sp.knn(d, "group", ["a", "b"], k=[1, 5, 15], n_folds=5, seed=0)
    >>> fit.k in (1, 5, 15)
    True
    >>> fit.predict(pd.DataFrame({"a": [2.0], "b": [2.0]})).tolist()
    ['up']
    """

    _citation_keys = ("cover1967nearest",)
    _function = "knn"

    k: int = 1
    kernel: str = "uniform"
    cv: Optional[pd.DataFrame] = None
    scale: pd.DataFrame = field(default_factory=pd.DataFrame)
    _Z: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), repr=False)
    _target: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    def _near(self, frame: pd.DataFrame) -> Tuple[Any, np.ndarray]:
        assert self._predictors is not None
        M = self._predictors.dummies(frame)[0]
        Z = (M - self.scale["mean"].to_numpy()) / self.scale["sd"].to_numpy()
        hit = _neighbours(self._Z, Z, self.k, False)
        K = len(self.classes) if self.classes is not None else 0
        return hit, _vote(*hit, len(Z), self._target, K, self.kernel)

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        return self._near(frame)[1]

    def _class(self, frame: pd.DataFrame) -> np.ndarray:
        (rows, cols, dist), share = self._near(frame)
        return _pick(share, rows, cols, dist, self._target)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The table of cross-validated errors, or the scaling."""
        return self.scale if self.cv is None else self.cv

    def summary(self) -> str:
        lines = self._head("Nearest neighbours")
        lines.append(f"k                 : {self.k} ({self.kernel} weights)")
        if self.cv is not None:
            best = self.cv.loc[self.cv["k"] == self.k, "cv_error"].iloc[0]
            lines.append(f"CV error          : {best:.5g}")
            if len(self.cv) > 1:
                table = self.cv.to_string(
                    index=False, float_format=lambda v: f"{v:.5g}"
                )
                lines += ["", table]
        return "\n".join(lines)


def knn(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    k: Union[int, Sequence[int]] = 5,
    kernel: str = "uniform",
    scale: bool = True,
    n_folds: int = 0,
    foldid: Union[None, str, Sequence[Any]] = None,
    loo: bool = False,
    seed: Optional[int] = None,
) -> KNNResult:
    """k-nearest-neighbour prediction of a number or a class.

    Predicts the average outcome, or the most frequent class, of the ``k``
    training rows closest to a new row [@cover1967nearest]. R equivalents:
    ``class::knn``, ``class::knn.cv``, ``FNN::knn.reg``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes.
    x : sequence of str
        Predictors. A category enters as one indicator per level.
    formula : str, optional
        ``'y ~ a + b'`` or ``'y ~ .'`` in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    k : int or sequence of int, default 5
        Neighbours. From several values the one with the smallest
        cross-validated error is used (of equal ones the largest).
    kernel : {'uniform', 'distance'}, default 'uniform'
        Weight of a neighbour: equal, or one over its distance.
    scale : bool, default True
        Centre each column and divide it by its standard deviation (divisor
        ``n - 1``), so that the units do not decide who is close. The R
        functions do not do this: pass ``False``, or scale there as well.
    n_folds : int, default 0
        Folds of the cross-validation; needed for several ``k`` unless
        ``loo`` or ``foldid`` is given.
    foldid : str or sequence, optional
        Fold of each row, in place of random ones.
    loo : bool, default False
        Leave one out instead of folds.
    seed : int, optional

    Returns
    -------
    KNNResult

    Notes
    -----
    Distances are Euclidean. Rows as far away as the ``k``-th neighbour all
    count, as in ``class::knn(use.all = TRUE)``. Tied votes go to the class
    whose neighbours are closer on average, where R draws one at random.
    Every fold is scaled by its own training rows. ``loo=True`` scales once,
    by all rows, which is ``knn.cv`` or ``knn.reg`` on ``scale(X)`` in R.

    Examples
    --------
    >>> import statspai as sp
    >>> d = sp.cps_wage()
    >>> fit = sp.knn(d, formula="log_wage ~ education + experience",
    ...              k=[5, 20, 80], n_folds=5, seed=0)
    >>> fit.cv["k"].tolist()
    [5, 20, 80]
    >>> fit.predict(d.head(2)).shape
    (2,)

    References
    ----------
    [@cover1967nearest]
    """
    if kernel not in ("uniform", "distance"):
        raise MethodIncompatibility(
            f"knn: kernel must be 'uniform' or 'distance', got {kernel!r}."
        )
    ks = sorted({int(v) for v in np.atleast_1d(np.asarray(k))})
    if ks[0] < 1:
        raise MethodIncompatibility("knn: k must be at least 1.")
    t = read_training(data, y, x, formula, task, None, "knn")
    M, names, _ = t.predictors.dummies(t.frame)
    K = len(t.classes) if t.classes is not None else 0

    def standard(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not scale:
            return np.zeros(M.shape[1]), np.ones(M.shape[1])
        sd = M[rows].std(axis=0, ddof=1)
        return M[rows].mean(axis=0), np.where(sd > 0, sd, 1.0)

    every = np.arange(t.n)
    cross = loo or bool(n_folds) or foldid is not None
    if len(ks) > 1 and not cross:
        raise MethodIncompatibility(
            "knn: several values of k need cross-validation.",
            recovery_hint="Pass n_folds=10 or loo=True.",
        )
    table = None
    if cross:
        loss = np.zeros((t.n, len(ks)))
        folds = None
        if not loo:
            folds = folds_of(
                t, data, foldid, n_folds, np.random.default_rng(seed), "knn"
            )
        for f in range(1 if folds is None else folds.max() + 1):
            test = every if folds is None else np.flatnonzero(folds == f)
            train = every if folds is None else np.flatnonzero(folds != f)
            mean, sd = standard(train)
            Z = (M - mean) / sd
            for i, one in enumerate(ks):
                hit = _neighbours(Z[train], Z[test], one, loo)
                share = _vote(*hit, len(test), t.y[train], K, kernel)
                if K:
                    wrong = _pick(share, *hit, t.y[train]) != t.y[test]
                    loss[test, i] = wrong
                else:
                    loss[test, i] = (share - t.y[test]) ** 2
        table = pd.DataFrame({"k": ks, "cv_error": loss.mean(axis=0)})
        err = table["cv_error"].to_numpy()
        ks = [ks[int(np.flatnonzero(err <= err.min() * (1 + 1e-12))[-1])]]
    if ks[0] > t.n:
        raise MethodIncompatibility(f"knn: k={ks[0]} with {t.n} training rows.")
    mean, sd = standard(every)
    result = KNNResult(
        **common_fields(t),
        k=ks[0],
        kernel=kernel,
        cv=table,
        scale=pd.DataFrame({"mean": mean, "sd": sd}, index=names),
        model_info={
            "n_folds": "leave one out" if loo else n_folds,
            "seed": seed,
            "rows_dropped": int(len(t.keep) - t.n),
        },
        _Z=(M - mean) / sd,
        _target=t.y,
    )
    return attach(result, t, data, "knn", k=ks[0], seed=seed)
