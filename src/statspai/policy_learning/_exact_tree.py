"""Exact welfare-maximising policy-tree search.

The policy-learning objective (Athey & Wager 2021) is

    max_{pi in Pi_d}  sum_i Gamma_i * pi(X_i)

over the class ``Pi_d`` of axis-aligned decision trees of depth ``<= d``,
where ``Gamma_i`` is the doubly-robust (AIPW) score for *treating* unit
``i`` and ``pi(X_i) in {0, 1}``.  Writing the two-action reward matrix as
``(0, Gamma_i)`` makes this identical to the objective solved by
``policytree::policy_tree`` (Sverdrup, Kanodia, Zhou, Athey & Wager 2020),
so the two implementations are directly comparable.

Why this module exists
----------------------
The previous in-house search was **greedy**: the root split was scored as
if both children were terminal leaves, and only then did the routine
recurse.  For ``depth = 2`` that is not the welfare optimum -- the root
split that looks best when its children are leaves is frequently *not*
the root split that admits the best pair of depth-1 subtrees.  The search
also subsampled candidate thresholds to at most 50 quantiles per feature,
so it did not even return the greedy optimum over the full split grid.

This module implements the exact optimum for ``depth <= 2`` over the
complete grid of distinct covariate values, matching the ``<=``-goes-left
split convention and the "smallest permitted terminal node" reading of
``min_leaf_size`` used by ``policytree``.

Algorithm
---------
Let ``S`` be a node's index set.  For every feature ``k`` maintain the
rank-indexed partial sums

    SA[k, r] = sum_{i in S, rank(x_ik) <= r} Gamma_i
    SC[k, r] = #{i in S : rank(x_ik) <= r}

so that the exact depth-1 value of ``S`` is a single vectorised reduction

    max_{k, r} [ max(SA[k, r], 0) + max(totA - SA[k, r], 0) ]

subject to both terminal nodes holding at least ``min_leaf_size`` units.

For depth 2 we sweep the root threshold along each feature in rank order.
Each step moves one group of tied points from the right child to the left
child, updating ``SA`` / ``SC`` incrementally, so both children's exact
depth-1 values are recomputed with two ``cumsum`` calls rather than a
fresh scan.  Complexity is ``O(p^2 n^2)`` element-operations -- the
intrinsic cost of exact depth-2 tree search, and the same order as the
reference C++ implementation -- but the inner loop is fully vectorised.

The optimum is often reached by several trees. :mod:`._ties` states which one
is returned and counts the others.

References
----------
[@athey2021policy], [@zhou2023offline]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

try:  # numba is a core dependency; the fallback keeps imports safe.
    from numba import njit  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - numba missing

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return lambda fn: fn


from ._ties import first_best, only_leaf, tie_tolerance

TreeNode = Dict[str, Any]

_NEG_INF = -np.inf

# Element-operation budget for the exact depth-2 sweep under
# ``search="auto"``.  The sweep costs about ``p^2 * n * U`` float
# operations (U = distinct values per feature, <= n).  5e8 keeps a
# five-covariate problem exact up to roughly n = 10,000 while stopping
# ``sp.policy_tree`` from silently turning a 100k-row call into a
# multi-minute exhaustive search.
_AUTO_EXACT_BUDGET = 5e8


class ExactSearch(NamedTuple):
    """The tree of an exact search and what is needed to list its ties."""

    tree: TreeNode
    grid: Optional["_RankIndex"]  # None when no split was admissible
    shallow_value: float  # best value of a tree of depth <= 1
    root_values: Optional[np.ndarray]  # (p, U): best depth-2 value by root split
    tol: float
    same_leaf: Optional[np.ndarray] = None  # (p, U): root with two equal leaves


def _leaf(scores: np.ndarray, tol: float = 0.0) -> TreeNode:
    """Terminal node: treat iff the node's AIPW scores add up to more than 0.

    A sum within ``tol`` of zero is a tie, and a tie is not treated.
    """
    n = int(scores.size)
    mean = float(np.mean(scores)) if n else 0.0
    return {
        "type": "leaf",
        "action": 1 if n * mean > tol else 0,
        "value": mean,
        "n": n,
    }


@njit(cache=True)
def _thin(ok: np.ndarray, SC: np.ndarray, step: int) -> np.ndarray:
    """``policytree``'s ``split.step``: going up a covariate, look at the first
    split that has at least ``step`` rows between it and the last one looked at
    (or the start). Found from the trees ``policytree`` returns."""
    out = np.zeros_like(ok)
    for k in range(ok.shape[0]):
        last = 0
        for r in range(ok.shape[1]):
            if ok[k, r] and SC[k, r] - last >= step:
                out[k, r] = True
                last = SC[k, r]
    return out


def split_values(x: np.ndarray, min_leaf: int, step: int) -> np.ndarray:
    """Thresholds of one covariate that a node with values ``x`` looks at."""
    u, count = np.unique(x, return_counts=True)
    left = np.cumsum(count)
    ok = (left >= min_leaf) & (len(x) - left >= max(min_leaf, 1))
    return np.asarray(u[_thin(ok[None], left[None], step)[0]] if step > 1 else u[ok])


class _RankIndex:
    """Per-feature distinct values, ranks, and the candidate-split mask.

    ``ranks[i, k]`` is the position of ``X[i, k]`` among the sorted
    distinct values of column ``k``.  A split at rank ``r`` of feature
    ``k`` sends ``{i : rank(x_ik) <= r}`` left, mirroring the
    ``x <= threshold`` convention of ``policytree`` and of
    :meth:`PolicyTree._predict_tree`.
    """

    def __init__(self, X: np.ndarray, split_step: int = 1) -> None:
        n, p = X.shape
        uvals: List[np.ndarray] = []
        ranks = np.empty((n, p), dtype=np.intp)
        for k in range(p):
            u, inv = np.unique(X[:, k], return_inverse=True)
            uvals.append(u)
            ranks[:, k] = inv.reshape(-1)
        self.n = n
        self.p = p
        self.uvals = uvals
        self.ranks = ranks
        self.U = max((len(u) for u in uvals), default=1)

        # Candidate mask over the padded (p, U) grid.  Rank r is a usable
        # split only if a strictly larger value exists (r <= len(u) - 2);
        # padded columns beyond a feature's distinct-value count are never
        # candidates.  ``split_step`` counts rows of a node, see
        # :meth:`admissible`.
        cand = np.zeros((p, self.U), dtype=bool)
        for k in range(p):
            n_splits = len(uvals[k]) - 1
            if n_splits > 0:
                cand[k, :n_splits] = True
        self.cand = cand
        self.split_step = int(split_step)

    def admissible(self, SC: np.ndarray, n: int, min_leaf: int) -> np.ndarray:
        """Splits to look at in a node of ``n`` rows, ``SC`` of them on the
        left of each grid position."""
        ok = self.cand & (SC >= min_leaf) & ((n - SC) >= min_leaf)
        if self.split_step > 1:
            ok = _thin(ok, SC, self.split_step)
        return np.asarray(ok)

    def accumulate(
        self, scores: np.ndarray, rows: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rank-indexed score sums / counts over ``rows`` (default: all).

        ``scores`` has one entry per row counted.
        """
        ranks = self.ranks if rows is None else self.ranks[rows]
        A = np.zeros((self.p, self.U), dtype=np.float64)
        C = np.zeros((self.p, self.U), dtype=np.int64)
        for k in range(self.p):
            A[k] = np.bincount(ranks[:, k], weights=scores, minlength=self.U)
            C[k] = np.bincount(ranks[:, k], minlength=self.U)
        return A, C


def _depth1_best(
    SA: np.ndarray,
    SC: np.ndarray,
    tot_a: float,
    tot_c: int,
    index: _RankIndex,
    min_leaf: int,
    tol: float = 0.0,
) -> Tuple[float, Optional[Tuple[int, int]]]:
    """Exact depth-1 value of a node, given its rank-indexed partial sums.

    Returns ``(value, split)`` where ``split`` is ``(feature, rank)`` or
    ``None`` when the node is best left (or forced to remain) terminal.
    ``value`` is ``-inf`` when the node cannot host any admissible tree,
    i.e. it holds fewer than ``min_leaf`` observations.
    """
    if tot_c < min_leaf:
        return _NEG_INF, None

    leaf_value = max(tot_a, 0.0)

    # A split is admissible only when *both* terminal nodes are large
    # enough.  Padded grid positions satisfy SC == tot_c, hence
    # tot_c - SC == 0 < min_leaf, and drop out automatically.
    ok = index.admissible(SC, tot_c, min_leaf)
    if not ok.any():
        return leaf_value, None

    value = np.maximum(SA, 0.0) + np.maximum(tot_a - SA, 0.0)
    value = np.where(ok, value, _NEG_INF)
    flat = first_best(value, tol)
    best = float(value.flat[flat])
    if best <= leaf_value + tol:
        # A split never scores below the terminal option, so equality
        # means the split is redundant; prefer the simpler tree.
        return leaf_value, None
    k, r = np.unravel_index(flat, value.shape)
    return best, (int(k), int(r))


def _same_leaf(
    SA: np.ndarray,
    SC: np.ndarray,
    SA_all: np.ndarray,
    SC_all: np.ndarray,
    index: _RankIndex,
    m: int,
    tol: float,
) -> bool:
    """Whether a root split has a leaf as its only optimum on both sides,
    with the same action. ``SA`` / ``SC`` are the partial sums of the left
    side, ``SA_all`` / ``SC_all`` those of the node."""
    multi = SA.ndim == 3
    actions = []
    for S, C in ((SA, SC), (SA_all - SA, SC_all - SC)):
        n = int(C[0, -1])
        ok = index.admissible(C, n, m)
        rewards = S if multi else np.stack([np.zeros_like(S), S], axis=2)
        actions.append(only_leaf(rewards, rewards[0, -1], ok, tol))
    return actions[0] is not None and actions[0] == actions[1]


def _materialise_depth1(
    X: np.ndarray,
    scores: np.ndarray,
    index: _RankIndex,
    rows: np.ndarray,
    split: Optional[Tuple[int, int]],
    tol: float = 0.0,
) -> TreeNode:
    """Turn a ``(feature, rank)`` decision into the nested node dict."""
    if split is None:
        return _leaf(scores[rows], tol)
    k, r = split
    threshold = float(index.uvals[k][r])
    left_mask = X[rows, k] <= threshold
    left_rows = rows[left_mask]
    right_rows = rows[~left_mask]
    return {
        "type": "split",
        "feature": k,
        "threshold": threshold,
        "left": _leaf(scores[left_rows], tol),
        "right": _leaf(scores[right_rows], tol),
        "n": int(rows.size),
    }


def exact_policy_tree(
    X: np.ndarray,
    scores: np.ndarray,
    *,
    max_depth: int,
    min_leaf_size: int,
    split_step: int = 1,
) -> TreeNode:
    """Welfare-maximising policy tree for ``max_depth <= 2``.

    Parameters
    ----------
    X : ndarray (n, p)
        Policy covariates.
    scores : ndarray (n,)
        Doubly-robust scores ``Gamma_i`` for treating unit ``i``.
    max_depth : int
        Tree depth; must be ``<= 2``.
    min_leaf_size : int
        Smallest permitted terminal node, matching ``policytree``'s
        ``min.node.size``.
    split_step : int, default 1
        Rows between two splits that are looked at, as ``split.step`` of
        ``policytree``.  ``1`` searches the complete grid.

    Returns
    -------
    dict
        Nested ``{"type": "split"|"leaf", ...}`` node, the same shape the
        greedy search produced. Among several optimal trees it is the one the
        rule of :mod:`._ties` picks, whatever the order of the rows.
    """
    return search_exact_tree(
        X,
        scores,
        max_depth=max_depth,
        min_leaf_size=min_leaf_size,
        split_step=split_step,
    ).tree


def search_exact_tree(
    X: np.ndarray,
    scores: np.ndarray,
    *,
    max_depth: int,
    min_leaf_size: int,
    split_step: int = 1,
) -> ExactSearch:
    """:func:`exact_policy_tree` with the values needed to report ties."""
    if max_depth > 2:
        raise ValueError("exact_policy_tree supports max_depth <= 2")
    n, p = X.shape
    min_leaf = max(1, int(min_leaf_size))
    rows_all = np.arange(n, dtype=np.intp)
    tol = tie_tolerance(scores)

    if max_depth <= 0 or n < 2 * min_leaf or p == 0:
        return ExactSearch(
            _leaf(scores, tol), None, max(float(np.sum(scores)), 0.0), None, tol
        )

    index = _RankIndex(X, split_step=split_step)
    A_tot, C_tot = index.accumulate(scores)
    SA_tot = np.cumsum(A_tot, axis=1)
    SC_tot = np.cumsum(C_tot, axis=1)
    tot_a = float(np.sum(scores))

    # Depth-1 (and, implicitly, depth-0) optimum over the whole sample.
    best_value, root_split = _depth1_best(
        SA_tot, SC_tot, tot_a, n, index, min_leaf, tol
    )
    best_tree = _materialise_depth1(X, scores, index, rows_all, root_split, tol)
    if max_depth == 1:
        return ExactSearch(best_tree, index, best_value, None, tol)

    # Depth-2: sweep the root threshold along each feature, keeping the
    # left child's rank-indexed partial sums up to date incrementally.
    # The value of every root split is kept, and the choice is made at the
    # end: comparing with a running best would let rounding, and with it the
    # order of the rows, decide between equal values.
    totals = np.full((p, index.U), _NEG_INF)
    same_leaf = np.zeros((p, index.U), dtype=bool)
    running = best_value
    root_ok = index.admissible(SC_tot, n, min_leaf)
    for j in range(p):
        order = np.argsort(index.ranks[:, j], kind="stable")
        rank_j = index.ranks[order, j]
        # Start index of each tied group in the sorted order.
        group_start = np.flatnonzero(np.r_[True, rank_j[1:] != rank_j[:-1]])
        group_rank = rank_j[group_start]
        group_end = np.r_[group_start[1:], n]

        A = np.zeros((index.p, index.U), dtype=np.float64)
        C = np.zeros((index.p, index.U), dtype=np.int64)
        tot_a_left = 0.0
        tot_c_left = 0
        n_splits = len(index.uvals[j]) - 1

        for g, r in enumerate(group_rank):
            if r > n_splits - 1:
                break
            grp = order[group_start[g] : group_end[g]]
            grp_ranks = index.ranks[grp]  # (g_size, p)
            feat_idx = np.tile(np.arange(index.p, dtype=np.intp), grp.size)
            np.add.at(A, (feat_idx, grp_ranks.ravel()), np.repeat(scores[grp], index.p))
            np.add.at(C, (feat_idx, grp_ranks.ravel()), 1)
            tot_a_left += float(np.sum(scores[grp]))
            tot_c_left += int(grp.size)

            if not root_ok[j, r]:
                continue

            SA = np.cumsum(A, axis=1)
            SC = np.cumsum(C, axis=1)
            left_value, _ = _depth1_best(
                SA, SC, tot_a_left, tot_c_left, index, min_leaf
            )
            right_value, _ = _depth1_best(
                SA_tot - SA,
                SC_tot - SC,
                tot_a - tot_a_left,
                n - tot_c_left,
                index,
                min_leaf,
            )
            total = left_value + right_value
            totals[j, r] = total
            if total >= running - tol:  # may be among the tied roots
                running = max(running, total)
                same_leaf[j, r] = _same_leaf(
                    SA, SC, SA_tot, SC_tot, index, min_leaf, tol
                )

    if totals.max() <= best_value + tol:
        return ExactSearch(best_tree, index, best_value, totals, tol, same_leaf)

    j, r = (int(v) for v in np.unravel_index(first_best(totals, tol), totals.shape))
    threshold = float(index.uvals[j][r])
    left_mask = X[:, j] <= threshold
    left_rows = rows_all[left_mask]
    right_rows = rows_all[~left_mask]

    def child(rows: np.ndarray) -> TreeNode:
        A, C = index.accumulate(scores[rows], rows)
        _, split = _depth1_best(
            np.cumsum(A, axis=1),
            np.cumsum(C, axis=1),
            float(np.sum(scores[rows])),
            int(rows.size),
            index,
            min_leaf,
            tol,
        )
        return _materialise_depth1(X, scores, index, rows, split, tol)

    tree = {
        "type": "split",
        "feature": j,
        "threshold": threshold,
        "left": child(left_rows),
        "right": child(right_rows),
        "n": int(n),
    }
    return ExactSearch(tree, index, best_value, totals, tol, same_leaf)


def exact_search_is_affordable(n: int, p: int, max_depth: int) -> bool:
    """Whether the exact depth-2 sweep fits the ``search='auto'`` budget."""
    if max_depth <= 1:
        return True
    return float(p) ** 2 * float(n) ** 2 <= _AUTO_EXACT_BUDGET


def warn_greedy_fallback(n: int, p: int, max_depth: int) -> None:
    """Loud notice that ``search='auto'`` declined the exact search."""
    warnings.warn(
        f"policy_tree: exact depth-{max_depth} search over n={n} rows and "
        f"p={p} policy covariates exceeds the automatic budget "
        f"(cost ~ p^2*n^2 = {p ** 2 * n ** 2:.3g} > {_AUTO_EXACT_BUDGET:.3g}); "
        "falling back to the greedy search, whose tree is not guaranteed to "
        "maximise the estimated policy value. Pass search='exact' to force "
        "the exhaustive search, or split_step>1 to thin the candidate grid.",
        UserWarning,
        stacklevel=3,
    )
