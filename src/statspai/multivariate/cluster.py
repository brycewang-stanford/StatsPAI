"""k-means and hierarchical (agglomerative) cluster analysis.

- :func:`kmeans` is Lloyd's algorithm, the one run by Stata's
  ``cluster kmeans`` and R's ``kmeans(..., algorithm = "Lloyd")``: assign
  every observation to the closest centre, recompute the centres as group
  means after the complete pass, repeat until no observation moves. The
  starting centres follow Stata's ``start()`` options.
- :func:`hclust` is R's ``hclust`` on a dissimilarity computed like R's
  ``dist``; ``cut`` numbers the groups as R's ``cutree`` does.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility

__all__ = ["kmeans", "KMeansResult", "hclust", "HClustResult"]

_STARTS = ("firstk", "lastk", "krandom", "everykth", "segments")
_LINKAGES = (
    "complete",
    "single",
    "average",
    "mcquitty",
    "ward.D2",
    "ward.D",
    "centroid",
    "median",
)
#: R ``dist`` method -> scipy ``pdist`` metric
_METRICS = {
    "euclidean": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "manhattan": "cityblock",
    "maximum": "chebyshev",
}


def _numeric_frame(
    data: pd.DataFrame, variables: Optional[Sequence[str]], who: str
) -> Tuple[List[str], pd.DataFrame]:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the clustering variables as columns.",
        )
    if isinstance(variables, str):
        variables = [variables]
    names = (
        [str(v) for v in variables]
        if variables is not None
        else [str(c) for c in data.select_dtypes("number").columns]
    )
    missing = [v for v in names if v not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"sp.{who}: {missing} are not columns of the data.",
            recovery_hint="Check the variable names.",
        )
    if not names:
        raise MethodIncompatibility(
            f"sp.{who}: no numeric variables to cluster on.",
            recovery_hint="List the variables with variables=[...].",
        )
    frame = data[names].apply(pd.to_numeric, errors="coerce").dropna()
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise MethodIncompatibility(
            f"sp.{who}: the variables hold infinite values.",
            recovery_hint="Set them to missing or drop those rows.",
        )
    return names, frame


class KMeansResult(ResultProtocolMixin):
    """Outcome of :func:`kmeans`.

    Attributes
    ----------
    labels : pandas.Series
        Group of each row used (1, ..., k), indexed like the data.
    centers : pandas.DataFrame
        Group means, one row per group.
    sizes : pandas.Series
    withinss : pandas.Series
        Within-group sums of squared distances to the centre.
    tot_withinss, betweenss, totss : float
        ``totss = tot_withinss + betweenss`` (R's ``kmeans`` names).
    iterations : int
        Passes through the data (the last one moved nobody).
    start : str
    n_obs : int

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"a": [0.0, 0.1, 0.2, 5.0, 5.1, 5.2]})
    >>> sp.kmeans(df, 2).labels.tolist()
    [1, 1, 1, 2, 2, 2]
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("hastie2009elements",)

    def __init__(
        self,
        *,
        labels: pd.Series,
        centers: pd.DataFrame,
        withinss: pd.Series,
        totss: float,
        iterations: int,
        start: str,
    ) -> None:
        self.method = "k-means (Lloyd)"
        self.labels = labels
        self.centers = centers
        self.k = int(len(centers))
        self.sizes = labels.value_counts().reindex(centers.index).rename("size")
        self.withinss = withinss
        self.tot_withinss = float(withinss.sum())
        self.totss = float(totss)
        self.betweenss = self.totss - self.tot_withinss
        self.iterations = int(iterations)
        self.start = start
        self.n_obs = int(len(labels))

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """Closest centre (1, ..., k) of each row of ``data``; ties go to
        the lowest-numbered group."""
        names = list(self.centers.columns)
        _, frame = _numeric_frame(data, names, "KMeansResult.predict")
        d = _sq_dist(frame.to_numpy(dtype=float), self.centers.to_numpy())
        return pd.Series(d.argmin(axis=1) + 1, index=frame.index, name="group")

    def summary(self) -> str:
        table = self.centers.assign(size=self.sizes, withinss=self.withinss)
        return "\n".join(
            [
                f"{self.method}, k = {self.k}, start = {self.start}",
                f"Number of obs = {self.n_obs:,}    iterations = {self.iterations}",
                (
                    f"between SS / total SS = {self.betweenss / self.totss:.4f}"
                    if self.totss > 0
                    else "total SS = 0"
                ),
                "",
                table.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "k": self.k,
            "start": self.start,
            "n_obs": self.n_obs,
            "iterations": self.iterations,
            "centers": self.centers.to_dict(orient="index"),
            "sizes": self.sizes.to_dict(),
            "withinss": self.withinss.to_dict(),
            "tot_withinss": self.tot_withinss,
            "betweenss": self.betweenss,
            "totss": self.totss,
        }

    def __repr__(self) -> str:
        return self.summary()


def _sq_dist(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.asarray(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))


def _partition_centers(x: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([x[groups == g].mean(axis=0) for g in range(k)])


def _start_centers(
    x: np.ndarray, k: int, start: Any, rng: np.random.Generator
) -> Tuple[np.ndarray, str]:
    n = x.shape[0]
    if isinstance(start, str):
        if start not in _STARTS:
            raise MethodIncompatibility(
                f"sp.kmeans: unknown start {start!r}.",
                recovery_hint=f"Use one of {list(_STARTS)} or a k-row array of "
                "starting centres.",
            )
        if start == "firstk":
            return x[:k].copy(), start
        if start == "lastk":
            return x[n - k :].copy(), start
        if start == "krandom":
            return x[np.sort(rng.choice(n, size=k, replace=False))].copy(), start
        if start == "everykth":
            return _partition_centers(x, np.arange(n) % k, k), start
        # segments: nearly equal consecutive blocks
        blocks = np.repeat(
            np.arange(k), [len(b) for b in np.array_split(np.arange(n), k)]
        )
        return _partition_centers(x, blocks, k), start
    centers = np.asarray(start, dtype=float)
    if centers.ndim != 2 or centers.shape != (k, x.shape[1]):
        raise MethodIncompatibility(
            f"sp.kmeans: start has shape {centers.shape}; expected "
            f"({k}, {x.shape[1]}) (k rows, one column per variable).",
            recovery_hint="Pass one starting centre per group.",
        )
    return centers.copy(), "given"


def _lloyd(
    x: np.ndarray, centers: np.ndarray, max_iter: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Lloyd iterations with Stata's tie rule (stay in the current group if
    it is among the closest, else the lowest-numbered one)."""
    k = centers.shape[0]
    d = _sq_dist(x, centers)
    labels = d.argmin(axis=1)
    for it in range(1, max_iter + 1):
        counts = np.bincount(labels, minlength=k)
        if (counts == 0).any():
            raise ConvergenceFailure(
                f"sp.kmeans: group(s) {list(np.flatnonzero(counts == 0) + 1)} "
                f"lost all their observations at pass {it}.",
                recovery_hint="Use other starting centres (start=) or fewer " "groups.",
            )
        centers = _partition_centers(x, labels, k)
        d = _sq_dist(x, centers)
        best = d.min(axis=1)
        current = d[np.arange(x.shape[0]), labels]
        new = np.where(current <= best, labels, d.argmin(axis=1))
        if np.array_equal(new, labels):
            return labels, centers, it
        labels = new
    raise ConvergenceFailure(
        f"sp.kmeans: observations still moved after max_iter={max_iter} passes.",
        recovery_hint="Raise max_iter.",
    )


def kmeans(
    data: pd.DataFrame,
    k: int,
    variables: Optional[Sequence[str]] = None,
    *,
    start: Union[str, np.ndarray, pd.DataFrame] = "krandom",
    n_init: int = 1,
    max_iter: int = 10000,
    seed: Optional[int] = None,
) -> KMeansResult:
    """k-means cluster analysis (Stata ``cluster kmeans``, R ``kmeans``
    with ``algorithm = "Lloyd"``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing clustering variable are dropped.
    k : int
        Number of groups.
    variables : list of str, optional
        Clustering variables (Euclidean distance on them as given; scale
        them first if their units differ). Default: every numeric column.
    start : str or array, default 'krandom'
        Starting centres, as Stata's ``start()``: ``'krandom'`` (k distinct
        rows drawn at random, Stata's default), ``'firstk'`` / ``'lastk'``
        (the first / last k rows), ``'everykth'`` (means of rows 1, 1+k,
        1+2k, ...; 2, 2+k, ...), ``'segments'`` (means of k nearly equal
        consecutive blocks), or a ``(k, p)`` array / DataFrame of centres
        (R's ``centers = matrix``).
    n_init : int, default 1
        With ``start='krandom'``, the number of random starts; the fit with
        the smallest total within-group sum of squares is kept (R's
        ``nstart``).
    max_iter : int, default 10000
        Maximum passes through the data (Stata ``iterate()``).
    seed : int, optional
        Seed of the random starts. The draws are NumPy's, not Stata's or
        R's.

    Returns
    -------
    KMeansResult
        ``labels``, ``centers``, ``sizes``, ``withinss``, ``tot_withinss``,
        ``betweenss``, ``totss``, ``iterations``, ``predict(data)``.

    Notes
    -----
    A group numbered ``j`` is the one grown from the ``j``-th starting
    centre, as in Stata and R. An observation equally close to several
    centres stays in its group if that is one of them, else joins the
    lowest-numbered one (Stata's rule). A group that loses all its
    observations raises an error (R's Lloyd does the same; Stata instead
    moves the centre to a far observation).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    >>> df.loc[30:, "a"] += 6
    >>> res = sp.kmeans(df, 2, start="firstk")
    >>> int(res.sizes.sum())
    60
    >>> bool(abs(res.totss - res.tot_withinss - res.betweenss) < 1e-9)
    True
    """
    names, frame = _numeric_frame(data, variables, "kmeans")
    x = frame.to_numpy(dtype=float)
    n = x.shape[0]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise MethodIncompatibility(
            f"sp.kmeans: k={k!r} must be a positive whole number.",
            recovery_hint="Pass the number of groups, e.g. k=3.",
        )
    if n < k:
        raise DataInsufficient(
            f"sp.kmeans: {n} complete rows for k={k} groups.",
            recovery_hint="Use fewer groups or more observations.",
        )
    for label, value in (("n_init", n_init), ("max_iter", max_iter)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise MethodIncompatibility(
                f"sp.kmeans: {label}={value!r} must be a positive whole number.",
                recovery_hint=f"Pass {label} as an integer of at least 1.",
            )
    if n_init > 1 and not (isinstance(start, str) and start == "krandom"):
        raise MethodIncompatibility(
            "sp.kmeans: n_init > 1 needs random starts (start='krandom').",
            recovery_hint="Drop n_init or use start='krandom'.",
        )
    if isinstance(start, pd.DataFrame):
        start = start[names].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    best: Optional[Tuple[float, np.ndarray, np.ndarray, int, str]] = None
    for _ in range(int(n_init)):
        centers0, how = _start_centers(x, int(k), start, rng)
        labels, centers, it = _lloyd(x, centers0, int(max_iter))
        wss = float(((x - centers[labels]) ** 2).sum())
        if best is None or wss < best[0]:
            best = (wss, labels, centers, it, how)
    assert best is not None
    _, labels, centers, it, how = best
    groups = pd.Index(np.arange(1, int(k) + 1), name="group")
    withinss = pd.Series(
        [float(((x[labels == g] - centers[g]) ** 2).sum()) for g in range(int(k))],
        index=groups,
        name="withinss",
    )
    totss = float(((x - x.mean(axis=0)) ** 2).sum())
    return KMeansResult(
        labels=pd.Series(labels + 1, index=frame.index, name="group"),
        centers=pd.DataFrame(centers, index=groups, columns=names),
        withinss=withinss,
        totss=totss,
        iterations=it,
        start=how,
    )


class HClustResult(ResultProtocolMixin):
    """Outcome of :func:`hclust`.

    Attributes
    ----------
    merge : pandas.DataFrame
        R's ``merge`` matrix: row ``i`` joins the two entries; a negative
        entry ``-j`` is observation ``j`` (1-based, in the order of the
        rows used), a positive entry is the cluster formed at that step.
    height : pandas.Series
        Dissimilarity at each merge (R's ``height``).
    method, metric : str
    n_obs : int

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"a": [0.0, 0.1, 5.0, 5.3]})
    >>> sp.hclust(df).cut(2).tolist()
    [1, 1, 2, 2]
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("hastie2009elements",)

    def __init__(
        self,
        *,
        linkage: np.ndarray,
        height: np.ndarray,
        index: pd.Index,
        method: str,
        metric: str,
    ) -> None:
        self.method = method
        self.metric = metric
        self.n_obs = int(len(index))
        self._linkage = linkage
        self._index = index
        n = self.n_obs
        rows = []
        for a, b in linkage[:, :2].astype(int):
            pair = [(-(v + 1)) if v < n else (v - n + 1) for v in (a, b)]
            # R lists singletons first, then by increasing number
            pair.sort(key=lambda v: (v > 0, abs(v)))
            rows.append(pair)
        self.merge = pd.DataFrame(rows, columns=["first", "second"])
        self.merge.index = pd.RangeIndex(1, n, name="step")
        self.height = pd.Series(height, index=self.merge.index, name="height")

    def cut(self, k: Optional[int] = None, h: Optional[float] = None) -> pd.Series:
        """Groups after cutting the tree into ``k`` groups or at height
        ``h`` (R's ``cutree``): numbered 1, 2, ... in the order in which
        the rows first appear, indexed like the rows used."""
        if (k is None) == (h is None):
            raise MethodIncompatibility(
                "HClustResult.cut: give exactly one of k= and h=.",
                recovery_hint="cut(k=3) or cut(h=2.5).",
            )
        n = self.n_obs
        if k is not None:
            if isinstance(k, bool) or not 1 <= int(k) <= n or int(k) != k:
                raise MethodIncompatibility(
                    f"HClustResult.cut: k={k!r} must be a whole number in 1..{n}.",
                    recovery_hint="Ask for at most as many groups as rows.",
                )
            steps = n - int(k)
        else:
            if np.any(np.diff(self.height.to_numpy()) < 0):
                raise MethodIncompatibility(
                    "HClustResult.cut: the merge heights are not increasing "
                    f"({self.method} linkage), so a cut at a height is not "
                    "defined.",
                    recovery_hint="Cut into k groups instead.",
                )
            assert h is not None
            steps = int((self.height.to_numpy() <= float(h)).sum())
        parent = np.arange(2 * n - 1)

        def find(v: int) -> int:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = int(parent[v])
            return v

        for s in range(steps):
            a, b = self._linkage[s, :2].astype(int)
            parent[find(a)] = n + s
            parent[find(b)] = n + s
        roots = [find(i) for i in range(n)]
        codes: Dict[int, int] = {}
        out = [codes.setdefault(r, len(codes) + 1) for r in roots]
        return pd.Series(out, index=self._index, name="group")

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Dendrogram (scipy's)."""
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))
        lk = self._linkage.copy()
        lk[:, 2] = self.height.to_numpy()
        dendrogram(lk, ax=ax, labels=[str(i) for i in self._index], **kwargs)
        ax.set_ylabel("height")
        ax.set_title(f"Cluster dendrogram ({self.method} linkage)")
        return ax

    def summary(self) -> str:
        return "\n".join(
            [
                f"Hierarchical clustering: {self.method} linkage, "
                f"{self.metric} distance",
                f"Number of obs = {self.n_obs:,}",
                "",
                self.merge.assign(height=self.height)
                .tail(10)
                .to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "metric": self.metric,
            "n_obs": self.n_obs,
            "merge": self.merge.to_numpy().tolist(),
            "height": self.height.tolist(),
        }

    def __repr__(self) -> str:
        return self.summary()


def hclust(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    method: str = "complete",
    metric: str = "euclidean",
) -> HClustResult:
    """Agglomerative hierarchical clustering (R ``hclust(dist(x))``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing clustering variable are dropped.
    variables : list of str, optional
        Clustering variables. Default: every numeric column.
    method : str, default 'complete'
        Linkage, with R's names: ``'complete'``, ``'single'``,
        ``'average'``, ``'mcquitty'``, ``'ward.D2'``, ``'ward.D'``,
        ``'centroid'``, ``'median'``.
    metric : str, default 'euclidean'
        Dissimilarity between rows, as R's ``dist``: ``'euclidean'``,
        ``'manhattan'``, ``'maximum'``, or ``'sqeuclidean'`` (squared
        Euclidean, R's ``dist(x)^2``).

    Returns
    -------
    HClustResult
        ``merge`` and ``height`` (R's conventions), ``cut(k=|h=)``,
        ``plot()``.

    Notes
    -----
    Every linkage updates the dissimilarities with the Lance-Williams
    formula applied to the dissimilarity chosen by ``metric``, as R's
    ``hclust`` does. ``'ward.D2'`` on Euclidean distances is Ward's
    minimum-variance method (scipy's ``'ward'``). ``'ward.D'``,
    ``'centroid'`` and ``'median'`` have their geometric meaning on
    squared Euclidean distances: use ``metric='sqeuclidean'`` for that;
    Stata's ``cluster wardslinkage`` / ``centroidlinkage`` /
    ``medianlinkage`` use squared Euclidean distances by default.

    When two merges tie in height the order in which they are made can
    differ from R's; the clusters at a cut that separates the ties are
    the same.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> df = pd.DataFrame(rng.normal(size=(20, 2)), columns=["a", "b"])
    >>> res = sp.hclust(df, method="average")
    >>> res.merge.shape
    (19, 2)
    >>> int(res.cut(k=3).nunique())
    3
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist

    names, frame = _numeric_frame(data, variables, "hclust")
    if method not in _LINKAGES:
        raise MethodIncompatibility(
            f"sp.hclust: unknown method {method!r}.",
            recovery_hint=f"Use one of {list(_LINKAGES)}.",
        )
    if metric not in _METRICS:
        raise MethodIncompatibility(
            f"sp.hclust: unknown metric {metric!r}.",
            recovery_hint=f"Use one of {list(_METRICS)}.",
        )
    if len(frame) < 2:
        raise DataInsufficient(
            f"sp.hclust: {len(frame)} complete rows; clustering needs two.",
            recovery_hint="Check the missing values of the variables.",
        )
    d = pdist(frame.to_numpy(dtype=float), metric=_METRICS[metric])
    # scipy's ward / centroid / median take distances and apply the
    # Lance-Williams update to their squares; feeding sqrt(d) and squaring
    # the heights applies it to d itself, as R's ward.D / centroid / median.
    squared = method in ("ward.D", "centroid", "median")
    scipy_method = {
        "mcquitty": "weighted",
        "ward.D2": "ward",
        "ward.D": "ward",
    }.get(method, method)
    lk = linkage(np.sqrt(d) if squared else d, method=scipy_method)
    height = lk[:, 2] ** 2 if squared else lk[:, 2].copy()
    if not np.isfinite(height).all():
        raise MethodIncompatibility(
            f"sp.hclust: the {method} update produced undefined heights on "
            f"{metric} distances.",
            recovery_hint="Use metric='sqeuclidean' with ward.D, centroid and "
            "median linkage.",
        )
    return HClustResult(
        linkage=lk, height=height, index=frame.index, method=method, metric=metric
    )
