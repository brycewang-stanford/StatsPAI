"""Growing and pruning one classification or regression tree.

Breiman, Friedman, Olshen and Stone (1984): the split of a node is the one
that lowers its impurity most; the grown tree is cut back by cost-complexity
("weakest link") pruning. The search is written on cumulative sums.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np

_TIE = 1e-10  # improvements closer than this (relative) count as equal


@dataclass
class Node:
    number: int  # root 1, children 2k and 2k + 1
    n: int
    weight: float
    risk: float  # sum of squares, or weight of the misclassified
    value: float  # mean, or code of the predicted class
    shares: Optional[np.ndarray]  # weighted class totals
    variable: int = -1
    cut: float = np.nan
    left_codes: Optional[np.ndarray] = None  # codes sent left
    known_codes: Optional[np.ndarray] = None
    improve: float = 0.0
    left: int = -1
    right: int = -1
    complexity: float = 0.0


def _impurity(totals: np.ndarray, kind: str) -> np.ndarray:
    """Weight times Gini index or entropy; classes in the last axis."""
    w = totals.sum(axis=-1)
    safe = np.where(w > 0, w, 1.0)
    if kind == "gini":
        return np.asarray(w - (totals**2).sum(axis=-1) / safe)
    p = totals / safe[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(p > 0, p * np.log(p), 0.0)
    return np.asarray(-w * e.sum(axis=-1))


class Grower:
    """Search and recursion on the columns of ``X`` (codes for categories)."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        n_classes: int,
        unordered: Sequence[int],
        criterion: str,
        min_split: int,
        min_leaf: int,
        max_depth: int,
        stop: float = 0.0,
    ) -> None:
        self.X, self.y, self.w, self.K = X, y, w, n_classes
        self.unordered = set(unordered)
        self.criterion = criterion
        self.min_split, self.min_leaf = min_split, min_leaf
        self.max_depth, self.stop = max_depth, stop
        self.unit = np.eye(n_classes)[y.astype(int)] if n_classes else None

    def node(self, rows: np.ndarray, number: int) -> Node:
        w, y = self.w[rows], self.y[rows]
        total = float(w.sum())
        if self.K:
            shares = np.bincount(y.astype(int), weights=w, minlength=self.K)
            best = int(np.argmax(shares >= shares.max() * (1 - 1e-12)))
            risk = total - float(shares[best])
            return Node(number, len(rows), total, max(risk, 0.0), float(best), shares)
        mean = float(w @ y / total)
        risk = float(w @ (y - mean) ** 2)
        return Node(number, len(rows), total, risk, mean, None)

    # -- one variable ----------------------------------------------------
    def _gain(self, stat: np.ndarray, wl: np.ndarray) -> np.ndarray:
        """Decrease of the impurity for left totals ``stat`` (class weights,
        or the weighted sum of the centred outcome)."""
        if self.K:
            right = self._all - stat
            return np.asarray(
                self._parent
                - (_impurity(stat, self.criterion) + _impurity(right, self.criterion))
            )
        wr = self._weight - wl
        ok = (wl > 0) & (wr > 0)
        safe = np.where(ok, wl * wr, 1.0)
        return np.where(ok, stat**2 * self._weight / safe, 0.0)

    def _numeric(self, v: np.ndarray) -> Tuple[float, float]:
        order = np.argsort(v, kind="stable")
        s = v[order]
        n = len(s)
        at = np.flatnonzero(s[1:] > s[:-1])  # last row of the left child
        at = at[(at + 1 >= self.min_leaf) & (n - at - 1 >= self.min_leaf)]
        if not len(at):
            return 0.0, np.nan
        wl = np.cumsum(self._w[order])[at]
        gain = self._gain(np.cumsum(self._stat[order], axis=0)[at], wl)
        best = int(np.argmax(gain >= gain.max() * (1 - _TIE)))
        cut = 0.5 * (s[at[best]] + s[at[best] + 1])
        if not s[at[best]] < cut:
            cut = s[at[best] + 1]
        return float(gain[best]), float(cut)

    def _categories(self, v: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        levels, code = np.unique(v, return_inverse=True)
        L = len(levels)
        if L < 2:
            return 0.0, None
        count = np.bincount(code)
        wt = np.bincount(code, weights=self._w)
        if self.K:
            stat: np.ndarray = np.zeros((L, self.K))
            np.add.at(stat, code, self._stat)
        else:
            stat = np.bincount(code, weights=self._stat)
        exact = self.K > 2 and L <= 12
        if exact:  # every division into two sets
            sets = [
                np.array((0,) + c)
                for size in range(0, L - 1)
                for c in combinations(range(1, L), size)
            ]
            member: np.ndarray = np.zeros((len(sets), L))
            for i, c in enumerate(sets):
                member[i, c] = 1.0
        else:  # ordered by the outcome, the best division is a cut
            if not self.K:
                key = stat / wt
            elif self.K == 2:
                key = -stat[:, 0] / wt
            else:
                share = stat / wt[:, None]
                centred = (share - self._all / self._weight) * np.sqrt(wt)[:, None]
                key = share @ np.linalg.svd(centred, full_matrices=False)[2][0]
            order = np.argsort(key, kind="stable")
            member = np.zeros((L - 1, L))
            for i in range(L - 1):
                member[i, order[: i + 1]] = 1.0
        left = member @ count
        ok = (left >= self.min_leaf) & (len(v) - left >= self.min_leaf)
        if not ok.any():
            return 0.0, None
        member = member[ok]
        gain = self._gain(member @ stat, member @ wt)
        best = int(np.argmax(gain >= gain.max() * (1 - _TIE)))
        return float(gain[best]), levels[member[best] > 0]

    def split(self, rows: np.ndarray, node: Node) -> bool:
        """Best split of the node, stored in it; ``False`` without one."""
        self._w, self._weight = self.w[rows], node.weight
        if self.K:
            assert self.unit is not None and node.shares is not None
            self._stat = self.unit[rows] * self._w[:, None]
            self._all = node.shares
            self._parent = float(_impurity(node.shares, self.criterion))
            floor = 1e-12 * self._parent
        else:
            self._stat = self._w * (self.y[rows] - node.value)
            floor = 1e-12 * node.risk
        best = floor
        for j in range(self.X.shape[1]):
            v = self.X[rows, j]
            if j in self.unordered:
                gain, codes = self._categories(v)
                cut = np.nan
            else:
                gain, cut = self._numeric(v)
                codes = None
            if gain > best * (1 + _TIE) and gain > floor:
                best = gain
                node.variable, node.cut, node.improve = j, cut, gain
                node.left_codes = codes
                node.known_codes = np.unique(v) if codes is not None else None
        return node.variable >= 0

    def grow(self) -> List[Node]:
        rows = np.arange(len(self.y))
        nodes = [self.node(rows, 1)]
        stack = [(0, rows, 0)]
        while stack:
            at, rows, depth = stack.pop()
            node = nodes[at]
            if (
                node.n < self.min_split
                or depth >= self.max_depth
                or node.risk <= max(self.stop, 1e-12 * nodes[0].risk)
                or not self.split(rows, node)
            ):
                continue
            go = goes_left(node, self.X[rows, node.variable])
            for side, sub in enumerate((rows[go], rows[~go])):
                child = self.node(sub, 2 * node.number + side)
                nodes.append(child)
                if side == 0:
                    node.left = len(nodes) - 1
                else:
                    node.right = len(nodes) - 1
                stack.append((len(nodes) - 1, sub, depth + 1))
        set_complexity(nodes)
        return nodes


def goes_left(node: Node, v: np.ndarray) -> np.ndarray:
    if node.left_codes is None:
        return np.asarray(v < node.cut)
    return np.isin(v, node.left_codes)


def set_complexity(nodes: List[Node]) -> None:
    """Penalty per leaf at which each split is cut away: repeated weakest-link
    pruning, so that a node never outlives its parent.

    A branch can raise the risk when its splits were chosen by another rule
    (``split_rule='tstat'`` of :func:`statspai.causal_tree`). Such links are cut one at a time from the
    most negative, so that a useful split is not lost with a harmful one
    below it; their penalty is recorded as zero."""
    parent = np.full(len(nodes), -1)
    risk = np.array([d.risk for d in nodes])
    gain = np.zeros(len(nodes))  # risk removed by the branch
    leaves = np.ones(len(nodes), dtype=int)
    order = sorted(range(len(nodes)), key=lambda i: -nodes[i].number.bit_length())
    inner = [i for i in order if nodes[i].left >= 0]
    for i in inner:  # deepest first
        a, b = nodes[i].left, nodes[i].right
        parent[a] = parent[b] = i
        leaves[i] = leaves[a] + leaves[b]
        gain[i] = risk[i] - (risk[a] - gain[a]) - (risk[b] - gain[b])
    live = set(inner)
    floor = -np.inf
    while live:
        ids = np.array(sorted(live))
        g = gain[ids] / (leaves[ids] - 1)
        low = max(float(g.min()), floor)
        floor = low
        for i in sorted(
            ids[g <= low + abs(low) * _TIE + 1e-300],
            key=lambda i: nodes[i].number.bit_length(),
        ):
            if i not in live:
                continue
            branch = [int(i)]
            while branch:
                t = branch.pop()
                if t in live:
                    live.discard(t)
                    nodes[t].complexity = max(low, 0.0)
                    branch += [nodes[t].left, nodes[t].right]
            drop_gain, drop_leaves = gain[i], leaves[i] - 1
            t = int(parent[i])
            gain[i], leaves[i] = 0.0, 1
            while t >= 0:
                gain[t] -= drop_gain
                leaves[t] -= drop_leaves
                t = int(parent[t])


def prune(nodes: List[Node], alpha: float) -> List[Node]:
    """The subtree left at penalty ``alpha`` (absolute), renumbered."""
    from copy import copy

    out: List[Node] = []

    def add(i: int) -> int:
        d = copy(nodes[i])
        at = len(out)
        out.append(d)
        if d.left >= 0 and d.complexity > alpha * (1 + _TIE):
            d.left, d.right = add(d.left), add(d.right)
        elif d.left >= 0:
            d.left = d.right = d.variable = -1
            d.cut, d.improve = np.nan, 0.0
            d.left_codes = d.known_codes = None
        return at

    add(0)
    return out


def leaf_of(nodes: List[Node], X: np.ndarray, alpha: float = -1.0) -> np.ndarray:
    """Position in ``nodes`` of the leaf each row ends in, in the tree left
    at penalty ``alpha``."""
    out = np.zeros(len(X), dtype=int)
    stack = [(0, np.arange(len(X)))]
    while stack:
        i, rows = stack.pop()
        d = nodes[i]
        if d.left < 0 or d.complexity <= alpha * (1 + _TIE) or not len(rows):
            out[rows] = i
            continue
        v = X[rows, d.variable]
        go = goes_left(d, v)
        if d.known_codes is not None:  # a level this node never saw
            big_left = nodes[d.left].n >= nodes[d.right].n
            go = np.where(np.isin(v, d.known_codes), go, big_left)
        stack.append((d.left, rows[go]))
        stack.append((d.right, rows[~go]))
    return out


def penalty_table(nodes: List[Node], cp: float) -> Tuple[np.ndarray, List[int]]:
    """``(cp of each subtree, number of splits)``: the nested sequence from
    the root down to ``cp``; ``cp`` in units of the risk of the root."""
    root = nodes[0].risk
    values = sorted(
        (d.complexity / root for d in nodes if d.left >= 0 and root > 0), reverse=True
    )
    cps: List[float] = []
    for v in values:
        if v > cp and (not cps or v < cps[-1] * (1 - _TIE)):
            cps.append(v)
    splits = [sum(v > c * (1 + _TIE) for v in values) for c in cps]
    cps.append(cp)
    splits.append(sum(v > cp * (1 + _TIE) for v in values))
    return np.array(cps), splits
