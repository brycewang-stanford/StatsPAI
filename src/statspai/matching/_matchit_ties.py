"""Which of several equally close controls R ``MatchIt`` takes.

``MatchIt::matchit(method = "nearest")`` on a propensity score sorts all units
by the score, equal scores in data order, and looks for a control to the left
and to the right of the treated unit's place in that list. The nearer score
wins. When both sides are equally near, the side whose candidate is fewer
places away wins, and the left one if that is equal too. With several matches
and no replacement the places of a later pass are counted from the unit's own
earlier match on that side.

The rule was worked out from the matches of MatchIt 4.7.2 on data with many
ties (see ``tests/reference_parity/_fixtures/_generate_match_ties.R``), not
from its source. It applies to a scalar score; given a distance matrix,
MatchIt takes the first control in data order.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

__all__ = ["matchit_neighbors"]


class _Free:
    """Places of the sorted list that still hold an available control."""

    def __init__(self, free: np.ndarray) -> None:
        n = len(free)
        self.n = n
        self.right = [j if j == n or free[j] else j + 1 for j in range(n + 1)]
        self.left = [j if j == 0 or free[j - 1] else j - 1 for j in range(n + 1)]

    @staticmethod
    def _root(links: List[int], j: int) -> int:
        r = j
        while links[r] != r:
            r = links[r]
        while links[j] != r:
            links[j], j = r, links[j]
        return r

    def after(self, j: int) -> int:
        """First free place ``> j`` (``n``: none)."""
        return self._root(self.right, min(j + 1, self.n))

    def before(self, j: int) -> int:
        """Last free place ``< j`` (``-1``: none)."""
        return self._root(self.left, max(j, 0)) - 1

    def take(self, j: int) -> None:
        self.right[j] = j + 1
        self.left[j + 1] = j


def matchit_neighbors(
    target: np.ndarray,
    pool: np.ndarray,
    target_order: np.ndarray,
    pool_order: np.ndarray,
    n_matches: int,
    processing: np.ndarray,
    replace: bool,
    caliper: Optional[float] = None,
) -> List[np.ndarray]:
    """Matches of every target unit under MatchIt's rule.

    Parameters
    ----------
    target, pool : ndarray
        Scores of the treated units and of the controls.
    target_order, pool_order : ndarray
        Place of every unit in the data.
    n_matches : int
        Controls per treated unit; without replacement they are handed out in
        as many passes.
    processing : ndarray
        Order in which the treated units choose.
    replace : bool
        With replacement.
    caliper : float, optional
        Largest score difference allowed.

    Returns
    -------
    list of ndarray
        Positions in ``pool``, one array per target unit.
    """
    n_target = len(target)
    score = np.concatenate([target, pool])
    order = np.lexsort((np.concatenate([target_order, pool_order]), score))
    place = np.empty(len(order), dtype=int)
    place[order] = np.arange(len(order))
    free = _Free(order >= n_target)
    s = score[order].tolist()
    start = place[:n_target].tolist()
    width = np.inf if caliper is None else float(caliper)
    n = free.n

    def choose(home: int, left_from: int, right_from: int, at: List[int]) -> int:
        """Nearest free place seen from ``home``; ``at`` holds the places that
        steps are counted from. Returns ``-1`` without one in the caliper."""
        a, b = free.before(left_from), free.after(right_from)
        da = abs(s[home] - s[a]) if a >= 0 else np.inf
        db = abs(s[home] - s[b]) if b < n else np.inf
        if min(da, db) > width or (a < 0 and b >= n):
            return -1
        if da != db:
            return a if da < db else b
        return a if at[0] - a <= b - at[1] else b

    got: List[List[int]] = [[] for _ in range(n_target)]
    if replace:
        for i in range(n_target):
            home = low = high = start[i]
            for _ in range(n_matches):
                j = choose(home, low, high, [home, home])
                if j < 0:
                    break
                got[i].append(j)
                low, high = min(low, j), max(high, j)
    else:
        for pass_ in range(n_matches):
            for i in processing.tolist():
                if pass_ and not got[i]:
                    continue
                low = min([start[i]] + got[i])
                high = max([start[i]] + got[i])
                j = choose(start[i], low, high, [low, high])
                if j >= 0:
                    got[i].append(j)
                    free.take(j)
    return [order[np.asarray(g, dtype=int)] - n_target for g in got]
