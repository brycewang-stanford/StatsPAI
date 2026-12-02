"""Order in which the matches of a unit are listed in the matched frame.

``_n1`` is the nearest match, ``_n2`` the next one, and so on; matches at
the same distance are listed by observation id. Every member of the match
set is listed, so with ties a unit has more than ``n_matches`` entries
(Stata ``teffects psmatch / nnmatch, generate(stub)`` writes ``stub1`` ...
``stubK`` the same way, ``K`` being the largest match set).

The order is bookkeeping only: the estimate, the weights and ``_y`` are
computed from the match sets as the estimator built them.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

__all__ = ["match_distances", "nearest_first", "neighbor_width"]

#: distances closer than this (relative to the largest of the set) are the
#: same distance: the tied matches are then listed by observation id
_SAME_DISTANCE = 1e-9

#: cells of the ``_n{j}`` table (rows x columns) beyond which it is cut
_MAX_NEIGHBOR_CELLS = 20_000_000


def nearest_first(ids: np.ndarray, distance: Optional[np.ndarray]) -> np.ndarray:
    """Permutation that lists matches nearest first, ties by ``ids``.

    Without distances (or with a non-finite one) the given order is kept.
    """
    m = len(ids)
    if distance is None or m < 2:
        return np.arange(m)
    d = np.asarray(distance, dtype=float)
    if d.shape != (m,) or not np.all(np.isfinite(d)):
        return np.arange(m)
    by_distance = np.argsort(d, kind="stable")
    ds = d[by_distance]
    tol = _SAME_DISTANCE * max(1.0, float(np.abs(ds).max()))
    level = np.r_[0, np.cumsum(np.diff(ds) > tol)]
    within = np.lexsort((np.asarray(ids)[by_distance], level))
    return np.asarray(by_distance[within])


def neighbor_width(
    n_matches: int, *match_lists: Sequence[np.ndarray], n_rows: int = 0
) -> int:
    """Number of ``_n{j}`` columns: the largest match set, at least
    ``n_matches``.

    A score with few distinct values can tie thousands of units, and one
    column per tied match over ``n_rows`` rows would not fit in memory; the
    table is then cut at ``_MAX_NEIGHBOR_CELLS`` cells and a warning says
    how many matches are listed (``_nn`` still counts them all).
    """
    k = max(int(n_matches), 1)
    width = k
    for matches in match_lists:
        for m in matches:
            if len(m) > width:
                width = len(m)
    if n_rows > 0 and width > k and width * n_rows > _MAX_NEIGHBOR_CELLS:
        cut = max(k, _MAX_NEIGHBOR_CELLS // n_rows)
        if cut < width:
            warnings.warn(
                f"sp.match: the largest match set has {width} tied members; "
                f"the matched frame lists the nearest {cut} of each set in "
                f"_n1 ... _n{cut} (one column per member over {n_rows} rows "
                "would not fit in memory). _nn counts every member, and the "
                "estimate uses them all.",
                UserWarning,
                stacklevel=2,
            )
            width = cut
    return width


def match_distances(
    block: Callable[[np.ndarray, np.ndarray], Any],
    idx_from: np.ndarray,
    idx_to: np.ndarray,
    matches: Sequence[np.ndarray],
    chunk: int = 512,
) -> List[np.ndarray]:
    """Distance from each target to its matches.

    ``block(rows_from, rows_to)`` returns the distance matrix between the
    positions ``rows_from`` and ``rows_to`` of the sample, as the matching
    computed it. Targets are taken ``chunk`` at a time and only the columns
    of their own matches are computed, so the full matrix is never built.
    A target with fewer than two matches gets zeros (its order is trivial).
    """
    out: List[np.ndarray] = [np.zeros(len(m), dtype=float) for m in matches]
    need = [i for i, m in enumerate(matches) if len(m) > 1]
    for start in range(0, len(need), chunk):
        rows = np.asarray(need[start : start + chunk], dtype=int)
        cols = np.unique(np.concatenate([np.asarray(matches[i], int) for i in rows]))
        d = np.asarray(block(idx_from[rows], idx_to[cols]), dtype=float)
        for r, i in enumerate(rows):
            at = np.searchsorted(cols, np.asarray(matches[i], dtype=int))
            out[i] = d[r, at]
    return out
