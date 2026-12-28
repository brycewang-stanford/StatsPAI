"""Growing and scoring one causal tree (Athey and Imbens 2016).

Written from the paper: the splitting criteria of its sections on causal
trees, fit-based trees and squared t-statistic trees, and their honest
versions, as differences of cumulative sums.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..ml._cart import _TIE, Node, goes_left, set_complexity

RULES = ("ct", "fit", "tstat")


def moments(y: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per row: count, then for the treated and the controls the count and
    the sums of ``w``, ``wy``, ``w^2``, ``w^2 y``, ``w^2 y^2``."""
    parts: List[np.ndarray] = [np.ones(len(y))]
    for arm in (d, 1.0 - d):
        v = arm * w
        parts += [arm, v, v * y, v**2, v**2 * y, v**2 * y**2]
    return np.column_stack(parts)


def arms(s: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Means and variances of the mean (no degrees-of-freedom correction) of
    the two arms, from sums in the last axis."""
    out = []
    for at in (1, 7):
        n, w, wy, ww, wwy, wwyy = (s[..., at + i] for i in range(6))
        safe = np.where(w > 0, w, 1.0)
        mean = wy / safe
        spread = np.maximum(wwyy - 2 * mean * wwy + mean**2 * ww, 0.0)
        out += [mean, spread / safe**2, n]
    return tuple(out)


def criterion(
    s: np.ndarray, rule: str, honest: float, share: float, unbiased: bool = False
) -> np.ndarray:
    """Value of a leaf with sums ``s``, in units of the number of rows.

    ``honest`` is ``1 + N_train / N_estimation``, 0 for the adaptive version;
    ``share`` the weight of the fit against the variance; ``unbiased``
    divides the variances by ``n - 1``, which matters in the small leaves of
    a held-out fold."""
    m1, v1, n1, m0, v0, n0 = arms(s)
    if unbiased:
        v1 = v1 * n1 / np.maximum(n1 - 1.0, 1.0)
        v0 = v0 * n0 / np.maximum(n0 - 1.0, 1.0)
    n = s[..., 0]
    if rule == "fit":
        gain, noise = n1 * m1**2 + n0 * m0**2, n1 * v1 + n0 * v0
    else:
        gain, noise = n * (m1 - m0) ** 2, n * (v1 + v0)
    if honest <= 0.0:
        return np.asarray(gain)
    # the weights add up to 2 so that share = 1/2 is the criterion of the paper
    return np.asarray(2.0 * (share * gain - (1.0 - share) * honest * noise))


class CausalGrower:
    """Recursive splits on the training sample; every child also has to hold
    ``least`` treated and control rows of the estimation sample, whose
    outcomes are never looked at."""

    def __init__(
        self,
        X: np.ndarray,
        S: np.ndarray,
        unordered: Sequence[int],
        rule: str,
        honest: float,
        share: float,
        min_leaf: int,
        max_depth: int,
        other: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.X, self.S, self.unordered = X, S, set(unordered)
        self.rule, self.honest, self.share = rule, honest, share
        self.min_leaf, self.max_depth = min_leaf, max_depth
        self.other = other

    def node(self, rows: np.ndarray, number: int) -> Node:
        s = self.S[rows].sum(axis=0)
        m1, _, _, m0, _, _ = arms(s)
        base = "fit" if self.rule == "fit" else "ct"
        value = float(criterion(s, base, self.honest, self.share))
        return Node(number, len(rows), float(len(rows)), -value, float(m1 - m0), s)

    def _score(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Ranking of divisions with these sums."""
        if self.rule == "tstat":
            a, b = arms(left), arms(right)
            gap = (a[0] - a[3]) - (b[0] - b[3])
            # sample variances: divisor n - 1
            noise = sum(
                arm[i] * arm[i + 1] / np.maximum(arm[i + 1] - 1.0, 1.0)
                for arm in (a, b)
                for i in (1, 4)
            )
            return np.asarray(gap**2 / np.where(noise > 0, noise, np.inf))
        return np.asarray(self._value(left) + self._value(right))

    def _value(self, s: np.ndarray) -> np.ndarray:
        base = "fit" if self.rule == "fit" else "ct"
        return criterion(s, base, self.honest, self.share)

    def _allowed(
        self, left: np.ndarray, total: np.ndarray, hold: Optional[np.ndarray]
    ) -> np.ndarray:
        ok = np.ones(len(left), dtype=bool)
        for at in (1, 7):
            ok &= (left[:, at] >= self.min_leaf) & (
                total[at] - left[:, at] >= self.min_leaf
            )
        if hold is not None:
            ok &= hold
        return ok

    def _hold(
        self,
        j: int,
        rows2: np.ndarray,
        cuts: Optional[np.ndarray],
        member: Optional[List[np.ndarray]],
    ) -> Optional[np.ndarray]:
        """Whether both children keep two treated and two controls of the
        estimation sample."""
        if self.other is None:
            return None
        X2, d2 = self.other
        v, d = X2[rows2, j], d2[rows2]
        if cuts is not None:
            t, c = np.sort(v[d == 1]), np.sort(v[d == 0])
            a, b = np.searchsorted(t, cuts), np.searchsorted(c, cuts)
            return np.asarray(
                (a >= 2) & (b >= 2) & (len(t) - a >= 2) & (len(c) - b >= 2)
            )
        assert member is not None
        out = []
        for codes in member:
            go = np.isin(v, codes)
            counts = [np.sum(go & (d == k)) for k in (0, 1)]
            rest = [np.sum(~go & (d == k)) for k in (0, 1)]
            out.append(min(counts + rest) >= 2)
        return np.array(out, dtype=bool)

    def split(self, rows: np.ndarray, rows2: np.ndarray, node: Node) -> bool:
        assert node.shares is not None
        total = node.shares
        best = -np.inf
        for j in range(self.X.shape[1]):
            v = self.X[rows, j]
            if j in self.unordered:
                levels, code = np.unique(v, return_inverse=True)
                L = len(levels)
                if L < 2:
                    continue
                by = np.zeros((L, self.S.shape[1]))
                np.add.at(by, code, self.S[rows])
                if L <= 10:
                    sets = [
                        np.array((0,) + c)
                        for size in range(0, L - 1)
                        for c in combinations(range(1, L), size)
                    ]
                else:  # cuts of the levels ordered by their effect
                    m1, _, n1, m0, _, n0 = arms(by)
                    effect = np.where((n1 > 0) & (n0 > 0), m1 - m0, node.value)
                    order = np.argsort(effect, kind="stable")
                    sets = [order[: k + 1] for k in range(L - 1)]
                left = np.array([by[c].sum(axis=0) for c in sets])
                member = [levels[c] for c in sets]
                ok = self._allowed(left, total, self._hold(j, rows2, None, member))
                cuts = None
            else:
                order = np.argsort(v, kind="stable")
                s = v[order]
                at = np.flatnonzero(s[1:] > s[:-1])
                if not len(at):
                    continue
                cuts = 0.5 * (s[at] + s[at + 1])
                cuts = np.where(s[at] < cuts, cuts, s[at + 1])
                left = np.cumsum(self.S[rows][order], axis=0)[at]
                ok = self._allowed(left, total, self._hold(j, rows2, cuts, None))
            if not ok.any():
                continue
            score = np.where(ok, self._score(left, total - left), -np.inf)
            top = score.max()
            i = int(np.argmax(score >= top - _TIE * abs(top)))
            if np.isfinite(best) and top <= best + _TIE * abs(best):
                continue
            best = top
            node.variable = j
            node.cut = np.nan if cuts is None else float(cuts[i])
            node.left_codes = np.sort(member[i]) if cuts is None else None
            node.known_codes = levels if cuts is None else None
            node.improve = float(
                self._value(left[i]) + self._value(total - left[i]) + node.risk
            )
        # causalTree makes no split that lowers the criterion, also when one
        # below it would raise it; the t statistic has no such floor
        if self.rule != "tstat" and node.improve <= _TIE * abs(node.risk):
            node.variable = -1
        return node.variable >= 0

    def grow(self) -> List[Node]:
        rows = np.arange(len(self.X))
        rows2 = np.arange(0 if self.other is None else len(self.other[0]))
        nodes = [self.node(rows, 1)]
        stack = [(0, rows, rows2, 0)]
        while stack:
            at, rows, rows2, depth = stack.pop()
            node = nodes[at]
            if depth >= self.max_depth or not self.split(rows, rows2, node):
                continue
            go = goes_left(node, self.X[rows, node.variable])
            if self.other is None:
                halves = (rows2, rows2)
            else:
                go2 = goes_left(node, self.other[0][rows2, node.variable])
                halves = (rows2[go2], rows2[~go2])
            for side, sub in enumerate((rows[go], rows[~go])):
                nodes.append(self.node(sub, 2 * node.number + side))
                if side == 0:
                    node.left = len(nodes) - 1
                else:
                    node.right = len(nodes) - 1
                stack.append((len(nodes) - 1, sub, halves[side], depth + 1))
        set_complexity(nodes)
        return nodes


def held_out_score(
    nodes: List[Node],
    X: np.ndarray,
    S: np.ndarray,
    alpha: float,
    rule: str,
    honest: float,
    share: float,
) -> float:
    """Criterion of the tree left at penalty ``alpha``, on rows that were not
    used to grow it. A leaf without two treated and two controls among them
    is judged together with its sibling."""

    def visit(i: int, rows: np.ndarray) -> Tuple[float, bool]:
        d = nodes[i]
        s = S[rows].sum(axis=0)
        enough = bool(min(s[1], s[7]) >= 2)
        if d.left >= 0 and d.complexity > alpha * (1 + _TIE):
            v = X[rows, d.variable]
            go = goes_left(d, v)
            if d.known_codes is not None:
                big_left = nodes[d.left].n >= nodes[d.right].n
                go = np.where(np.isin(v, d.known_codes), go, big_left)
            a, ok_a = visit(d.left, rows[go])
            b, ok_b = visit(d.right, rows[~go])
            if ok_a and ok_b:
                return a + b, True
        if not enough:
            return 0.0, False
        if honest > 0.0:
            return float(criterion(s, rule, honest, share, unbiased=True)), True
        # adaptive: fitted values from the training rows, 2 a b - b^2
        assert d.shares is not None
        m1, _, n1, m0, _, n0 = arms(s)
        f1, _, _, f0, _, _ = arms(d.shares)
        if rule == "fit":
            value = n1 * (2 * m1 * f1 - f1**2) + n0 * (2 * m0 * f0 - f0**2)
        else:
            value = s[0] * (2 * (m1 - m0) * (f1 - f0) - (f1 - f0) ** 2)
        return float(value), True

    return visit(0, np.arange(len(X)))[0]
