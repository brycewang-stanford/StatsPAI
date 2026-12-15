"""Clusters of threshold exceedances: extremal index and declustering."""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import Tail, tail_series


class ExtremalIndexResult(DictResult):
    """Result of :func:`extremal_index`: ``theta`` and the counts behind it.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> x = np.random.RandomState(4).standard_normal(5000)
    >>> res = sp.extremal_index(x, threshold=2.0)
    >>> isinstance(res, sp.ExtremalIndexResult), bool(res.theta > 0.8)
    (True, True)
    """

    _title = "Extremal index"


def _intervals(gaps: np.ndarray) -> float:
    """Intervals estimator of Ferro and Segers from the times between
    successive exceedances."""
    if gaps.max() <= 2:
        theta = 2.0 * gaps.sum() ** 2 / (gaps.size * np.sum(gaps**2))
    else:
        theta = (
            2.0
            * np.sum(gaps - 1.0) ** 2
            / (gaps.size * np.sum((gaps - 1.0) * (gaps - 2.0)))
        )
    return min(1.0, float(theta))


def extremal_index(
    x: Any,
    threshold: float,
    method: Literal["intervals", "runs", "blocks"] = "intervals",
    *,
    block: Optional[int] = None,
    run_length: int = 1,
    tail: Tail = "upper",
) -> ExtremalIndexResult:
    """Extremal index of a series: the reciprocal mean cluster size of
    the exceedances of a high threshold.

    Parameters
    ----------
    x : array-like
        The series, in time order.
    threshold : float
        Threshold on the scale of ``x``; exceedances are observations
        strictly above it (strictly below with ``tail="lower"``).
    method : {"intervals", "runs", "blocks"}, default "intervals"
        ``"intervals"``: the intervals estimator of Ferro and Segers from
        the times between exceedances (R ``evd::exi(r = 0)``), capped at
        1. ``"runs"``: number of clusters over number of exceedances,
        clusters separated by at least ``run_length`` non-exceedances
        (``evd::exi(r = run_length)``). ``"blocks"``: ``log(1 - K / b) /
        (block * log(1 - N / n))`` with ``b`` blocks of length ``block``,
        ``K`` of them with an exceedance, and ``N`` exceedances (the
        estimate R's ``evir::exindex`` plots).
    block : int, optional
        Block length, required for ``method="blocks"``.
    run_length : int, default 1
        Run parameter of ``method="runs"``.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` uses the exceedances below ``threshold``.

    Returns
    -------
    ExtremalIndexResult
        ``theta``, ``method``, ``n``, ``n_exceed`` and, by method,
        ``n_clusters`` or ``n_blocks`` / ``n_blocks_exceed``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.RandomState(4).standard_normal(5000)
    >>> res = sp.extremal_index(x, threshold=2.0)
    >>> bool(res.theta > 0.8)
    True
    """
    data = tail_series(x, tail, "extremal_index")
    u = -float(threshold) if tail == "lower" else float(threshold)
    n = data.size
    idx = np.flatnonzero(data > u)
    n_exc = int(idx.size)
    if method not in ("intervals", "runs", "blocks"):
        raise MethodIncompatibility(
            f"extremal_index: method={method!r} is not supported.",
            recovery_hint="Use 'intervals', 'runs' or 'blocks'.",
        )
    if n_exc < 2:
        raise DataInsufficient(
            f"extremal_index: {n_exc} exceedance(s) of the threshold; at least "
            "2 are needed.",
            recovery_hint="Lower the threshold.",
            diagnostics={"n_exceed": n_exc},
        )
    out: dict = {
        "method": method,
        "n": int(n),
        "n_exceed": n_exc,
        "threshold": threshold,
    }
    if method == "intervals":
        theta = _intervals(np.diff(idx).astype(float))
    elif method == "runs":
        r = int(run_length)
        if r < 1 or r != run_length:
            raise MethodIncompatibility(
                f"extremal_index: run_length={run_length!r} must be a "
                "positive integer.",
                recovery_hint="run_length is the number of non-exceedances "
                "that end a cluster.",
            )
        n_clusters = 1 + int(np.sum(np.diff(idx) > r))
        theta = n_clusters / n_exc
        out["n_clusters"] = n_clusters
    else:
        if block is None or int(block) < 1 or int(block) != block:
            raise MethodIncompatibility(
                "extremal_index: method='blocks' needs block= (a positive integer).",
                recovery_hint="E.g. block=21 for months of trading days.",
            )
        b = int(block)
        n_blocks = int(np.ceil(n / b))
        k_hit = int(np.unique(idx // b).size)
        if k_hit >= n_blocks or n_exc >= n:
            raise DataInsufficient(
                "extremal_index: every block has an exceedance, so the blocks "
                "estimator is undefined.",
                recovery_hint="Raise the threshold or shorten the blocks.",
            )
        theta = float(np.log(1.0 - k_hit / n_blocks) / (b * np.log(1.0 - n_exc / n)))
        out["n_blocks"], out["n_blocks_exceed"] = n_blocks, k_hit
    out["theta"] = float(theta)
    return ExtremalIndexResult(**out)


class DeclusterResult(DictResult):
    """Result of :func:`decluster`: ``clusters`` (one row per cluster),
    ``maxima``, ``series`` (ready for :func:`gpd_fit`), ``n_clusters``,
    ``run_length`` and ``extremal_index``.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.decluster([0, 3, 4, 0, 0, 5, 0], threshold=2)
    >>> isinstance(res, sp.DeclusterResult), res.n_clusters
    (True, 2)
    """

    _title = "Clusters of threshold exceedances"


def _auto_run_length(gaps: np.ndarray) -> int:
    """Run length implied by the intervals estimator: the largest ``C - 1``
    gaps separate clusters, ``C - 1 = floor(theta N)``, lowered until
    the ``C``-th gap is strictly smaller than the ``(C - 1)``-th."""
    ordered = np.sort(gaps)[::-1]
    count = int(np.floor(_intervals(gaps) * (gaps.size + 1) + 1e-9))
    if count >= ordered.size:
        return 0
    while count > 0 and ordered[count - 1] == ordered[count]:
        count -= 1
    return int(ordered[count])


def decluster(
    x: Any,
    threshold: float,
    run_length: int = 1,
    *,
    method: Literal["runs", "intervals"] = "runs",
    tail: Tail = "upper",
) -> DeclusterResult:
    """Group the exceedances of a threshold into clusters and keep their peaks.

    Extreme values of a dependent series come in clusters. The peaks of well
    separated clusters are close to independent, so the peaks-over-threshold
    model and its standard errors apply to them.

    Parameters
    ----------
    x : array-like
        The series, in time order. A pandas Series keeps its index in the
        output.
    threshold : float
        Threshold on the scale of ``x``.
    run_length : int, default 1
        A cluster ends when at least this many consecutive observations do not
        exceed the threshold (``r`` of R ``extRemes::decluster`` and
        ``evd::clusters``). Ignored by ``method="intervals"``.
    method : {"runs", "intervals"}, default "runs"
        ``"intervals"`` chooses the run length from the data, as the one that
        agrees with the intervals estimate of the extremal index.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` groups the values below ``threshold``; the peaks are then
        the cluster minima.

    Returns
    -------
    DeclusterResult
        ``clusters`` with ``start``, ``end`` (positions, or index labels of a
        Series), ``size``, ``peak_at`` and ``peak``; ``maxima`` (the peaks);
        ``series``, the input with every exceedance that is not a peak moved
        to the threshold, to be passed to :func:`gpd_fit` or :func:`pp_fit`
        with the same threshold; ``n_exceed``, ``n_clusters``,
        ``extremal_index`` (their ratio) and the ``run_length`` used.

    See Also
    --------
    extremal_index : Reciprocal mean cluster size.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.decluster([0, 3, 4, 0, 0, 5, 0], threshold=2)
    >>> res.maxima.tolist()
    [4.0, 5.0]
    >>> res.series.tolist()
    [0.0, 2.0, 4.0, 0.0, 0.0, 5.0, 0.0]

    References
    ----------
    [@ferro2003inference]
    """
    fn = "decluster"
    data = tail_series(x, tail, fn)
    u = -float(threshold) if tail == "lower" else float(threshold)
    if method not in ("runs", "intervals"):
        raise MethodIncompatibility(
            f"{fn}: method={method!r} must be 'runs' or 'intervals'.",
            recovery_hint="'runs' needs run_length=; 'intervals' chooses it.",
        )
    idx = np.flatnonzero(data > u)
    if idx.size < (2 if method == "intervals" else 1):
        raise DataInsufficient(
            f"{fn}: {idx.size} observation(s) exceed the threshold.",
            recovery_hint="Lower the threshold.",
            diagnostics={"n_exceed": int(idx.size)},
        )
    gaps = np.diff(idx)
    if method == "intervals":
        r = _auto_run_length(gaps.astype(float))
    else:
        r = int(run_length)
        if r < 1 or r != run_length:
            raise MethodIncompatibility(
                f"{fn}: run_length={run_length!r} must be a positive integer.",
                recovery_hint="It is the number of non-exceedances that end a "
                "cluster.",
            )
    cuts = np.flatnonzero(gaps > r) + 1
    groups = np.split(idx, cuts)
    peaks = np.array([g[int(np.argmax(data[g]))] for g in groups])
    index = x.index if isinstance(x, pd.Series) else pd.RangeIndex(data.size)
    sign = -1.0 if tail == "lower" else 1.0
    kept = data.copy()
    kept[np.setdiff1d(idx, peaks)] = u
    clusters = pd.DataFrame(
        {
            "start": index[[g[0] for g in groups]],
            "end": index[[g[-1] for g in groups]],
            "size": [int(g.size) for g in groups],
            "peak_at": index[peaks],
            "peak": sign * data[peaks],
        }
    )
    return DeclusterResult(
        clusters=clusters,
        maxima=sign * data[peaks],
        series=pd.Series(sign * kept, index=index, name=getattr(x, "name", None)),
        threshold=float(threshold),
        run_length=r,
        method=method,
        tail=tail,
        n=int(data.size),
        n_exceed=int(idx.size),
        n_clusters=len(groups),
        extremal_index=len(groups) / int(idx.size),
    )


__all__ = [
    "extremal_index",
    "decluster",
    "ExtremalIndexResult",
    "DeclusterResult",
]
