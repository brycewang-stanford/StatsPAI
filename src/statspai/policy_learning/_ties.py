"""Ties between optimal policy trees: the rule that breaks them, the report.

The exact search maximises a sum of scores over the rows. Two trees that send
every row to the same action have the same sum, so a depth-2 optimum is often
not unique: the root threshold can slide between two values when the split
below it already assigns the rows in between. The tied trees then differ only
where there are no rows, which is where a rule gets used next.

Rule. Among the trees whose sums agree up to rounding the search returns the
one with the fewest levels, then the first root split and then the first
splits below it, left before right. Splits are ordered by covariate, as the
caller lists them, and then by threshold, smallest first. A leaf takes the
first action (for a 0/1 treatment: do not treat). The order of the rows plays
no part.

:func:`tie_report` counts the distinct rules that reach the optimum. Two trees
are the same rule when they assign the same action everywhere, not only on
the sample.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from ._exact_tree import ExactSearch

TreeNode = Dict[str, Any]
Split = Tuple[int, int]
Plan = Tuple[Any, ...]

#: Values closer than this share of the total absolute score are equal. A sum
#: of n doubles carries an error near ``n * 1e-16``, so the share is far above
#: rounding and far below any difference between scores that means something.
_TIE_SHARE = 1e-12

#: Trees examined before the report stops and says the count is a lower bound.
_MAX_TREES = 1000

TIE_RULE = (
    "fewest levels, then first covariate in the order given, then smallest "
    "threshold; a tied leaf takes the first action"
)


def tie_tolerance(R: np.ndarray) -> float:
    """Rounding scale of a sum of rows of the scores or rewards ``R``."""
    return _TIE_SHARE * float(np.abs(R).sum())


def first_best(values: np.ndarray, tol: float) -> int:
    """Flat position of the first value within ``tol`` of the largest."""
    return int(np.argmax(values >= values.max() - tol))


def only_leaf(
    S: np.ndarray, tot: np.ndarray, ok: np.ndarray, tol: float
) -> Optional[int]:
    """The action of a node whose only optimal subtree is a leaf, else None.

    ``S`` holds the ``(p, U, A)`` partial sums of the node, ``tot`` its totals
    and ``ok`` its admissible splits. That is the case when one action beats
    every other on the node and on both sides of every split.
    """
    a = int(np.argmax(tot))
    rest = [b for b in range(tot.size) if b != a]
    if (tot[rest] >= tot[a] - tol).any():
        return None
    side = S[ok]
    for b in rest:
        lead = side[:, a] - side[:, b]
        if lead.size and not (
            lead.min() > tol and (tot[a] - tot[b]) - lead.max() > tol
        ):
            return None
    return a


def _subtree_options(
    index: Any, R: np.ndarray, rows: np.ndarray, m: int, tol: float, split: bool
) -> List[Plan]:
    """Every tree of depth <= 1 that is optimal on ``rows``.

    A plan is ``("leaf", action)`` or ``("split", k, rank, left, right)``.
    """
    n_rows, n_act = rows.size, R.shape[1]
    tot = R[rows].sum(axis=0)
    best = float(tot.max())
    leaves: List[Plan] = [("leaf", int(a)) for a in np.flatnonzero(tot >= best - tol)]
    if not split or n_rows < 2 * m:
        return leaves
    S = np.zeros((index.p, index.U, n_act))
    C = np.zeros((index.p, index.U), dtype=np.int64)
    for k in range(index.p):
        rk = index.ranks[rows, k]
        C[k] = np.bincount(rk, minlength=index.U)
        for a in range(n_act):
            S[k, :, a] = np.bincount(rk, weights=R[rows, a], minlength=index.U)
    S, C = np.cumsum(S, axis=1), np.cumsum(C, axis=1)
    ok = index.cand & (C >= m) & ((n_rows - C) >= m)
    if not ok.any():
        return leaves
    right = tot[None, None, :] - S
    val = np.where(ok, S.max(axis=2) + right.max(axis=2), -np.inf)
    top = max(best, float(val.max()))
    out = leaves if best >= top - tol else []
    ks, rs = np.nonzero(val >= top - tol)
    tied_l = S[ks, rs] >= S[ks, rs].max(axis=1, keepdims=True) - tol
    tied_r = right[ks, rs] >= right[ks, rs].max(axis=1, keepdims=True) - tol
    # One and the same best action on both sides is the leaf again; on a node
    # where everyone gains this is nearly every split.
    same = (tied_l.sum(axis=1) == 1) & (tied_l == tied_r).all(axis=1)
    for at in np.flatnonzero(~same):
        out.extend(
            ("split", int(ks[at]), int(rs[at]), ("leaf", int(x)), ("leaf", int(z)))
            for x in np.flatnonzero(tied_l[at])
            for z in np.flatnonzero(tied_r[at])
            if x != z
        )
        if len(out) > _MAX_TREES:
            break
    return out


def _signature(plan: Plan) -> Tuple[Any, ...]:
    """A form of the rule that depends on the function, not on the tree.

    The plan is evaluated on the cells its thresholds cut out; a threshold
    with the same actions on both sides is then dropped.
    """
    cuts: Dict[int, List[int]] = {}

    def collect(node: Plan) -> None:
        if node[0] == "split":
            cuts.setdefault(node[1], []).append(node[2])
            collect(node[3])
            collect(node[4])

    collect(plan)
    feats = sorted(cuts)
    grid = [sorted(set(cuts[f])) for f in feats]
    table = np.empty([len(g) + 1 for g in grid], dtype=np.int64)
    for cell in np.ndindex(*table.shape):
        node = plan
        while node[0] == "split":
            at = feats.index(node[1])
            # Cell c of a feature lies at or below threshold t iff c <= t.
            node = node[3] if cell[at] <= grid[at].index(node[2]) else node[4]
        table[cell] = node[1]
    for ax in range(len(feats)):
        for c in range(len(grid[ax]) - 1, -1, -1):
            if np.array_equal(table.take(c, axis=ax), table.take(c + 1, axis=ax)):
                table = np.delete(table, c, axis=ax)
                del grid[ax][c]
    used = [i for i, g in enumerate(grid) if g]
    table = table.reshape([len(grid[i]) + 1 for i in used])
    return (
        tuple((feats[i], tuple(grid[i])) for i in used),
        tuple(table.ravel().tolist()),
    )


def _apply(plan: Plan, X: np.ndarray, index: Any) -> np.ndarray:
    if plan[0] == "leaf":
        return np.full(X.shape[0], plan[1], dtype=np.int64)
    _, k, r, left, right = plan
    below = X[:, k] <= index.uvals[k][r]
    return np.where(below, _apply(left, X, index), _apply(right, X, index))


def tie_report(
    X: np.ndarray,
    R: np.ndarray,
    search: "ExactSearch",
    *,
    min_leaf_size: int,
    names: Sequence[str],
    X_apply: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """How many distinct rules reach the optimum an exact search found.

    ``R`` is the ``n x A`` reward matrix (``[0, score]`` for a binary
    treatment) and ``search`` the result of the exact search on it.
    ``X_apply`` holds the rows the rule is applied to, the fitting rows by
    default; ``share_rows_affected`` is the share of them that some two tied
    rules treat differently.
    """
    m, tol, index = max(1, int(min_leaf_size)), search.tol, search.grid
    rows = np.arange(X.shape[0], dtype=np.intp)
    totals = search.root_values
    best = max(search.shallow_value, -np.inf if totals is None else float(totals.max()))
    distinct: Dict[Tuple[Any, ...], Plan] = {}
    thresholds: Dict[str, List[float]] = {}
    complete, examined = True, 0

    def record(plans: Iterable[Plan]) -> bool:
        """Add the plans; False once the cap is reached."""
        nonlocal examined
        for plan in plans:
            if plan[0] == "split" and plan[3] == plan[4] and plan[3][0] == "leaf":
                plan = plan[3]  # the split changes nothing
            if plan[0] == "split":
                examined += 1
                seen = thresholds.setdefault(str(names[plan[1]]), [])
                value = float(index.uvals[plan[1]][plan[2]])  # type: ignore[union-attr]
                if value not in seen:
                    seen.append(value)
            distinct.setdefault(_signature(plan), plan)
            if examined >= _MAX_TREES:
                return False
        return True

    if search.shallow_value >= best - tol:
        complete = record(
            _subtree_options(index, R, rows, m, tol, split=index is not None)
        )
    roots = []
    if totals is not None:
        # A root whose two sides are the same leaf is the rule "everyone gets
        # one action", already recorded above.
        tied = (totals >= best - tol) & ~search.same_leaf  # type: ignore[operator]
        roots = np.argwhere(tied).tolist()
    for j, r in roots:
        if not complete:
            break
        low = search.grid.ranks[:, j] <= r  # type: ignore[union-attr]
        below = _subtree_options(index, R, rows[low], m, tol, split=True)
        above = _subtree_options(index, R, rows[~low], m, tol, split=True)
        complete = record(("split", j, r, x, z) for x in below for z in above)
    where = X if X_apply is None else X_apply
    assigned = np.array([_apply(p, where, index) for p in distinct.values()])
    affected = (assigned != assigned[0]).any(axis=0)
    return {
        "unique": len(distinct) == 1,
        "n_optimal_rules": len(distinct),
        "count_is_complete": complete,
        "root_thresholds": {k: sorted(v) for k, v in thresholds.items()},
        "share_rows_affected": float(affected.mean()) if affected.size else 0.0,
        "tie_rule": TIE_RULE,
    }
