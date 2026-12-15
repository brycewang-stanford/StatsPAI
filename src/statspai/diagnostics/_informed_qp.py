"""Convex program behind :func:`statspai.informed_sensitivity`.

Matched set ``i`` holds one treated individual; ``theta_ij`` is the chance
that it is individual ``j``. A bias of at most ``gamma`` means ``sum_j
theta_ij = 1`` and ``theta_ij <= gamma * theta_ik``. A statistic ``T = sum of
the scores of the treated`` has ``E = sum_i theta_i'q_i`` and ``V = sum_i
(theta_i'q_i^2 - (theta_i'q_i)^2)``, so for any ``c``

``f(theta) = (T - E)^2 - c * V``

is a convex quadratic, and ``f <= 0`` says that the squared deviate is at most
``c``. Minimising one such function subject to others being at most zero is a
convex quadratically constrained program. It is solved by a primal-dual
interior-point method; the Hessian is block diagonal by set plus a few rank-one terms,
so a step is linear in the number of sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..exceptions import ConvergenceFailure

Blocks = List[np.ndarray]


@dataclass
class Statistic:
    """One treated-sum statistic: scores by block of sets and its value."""

    scores: Blocks
    value: float

    def moments(self, theta: Blocks) -> Tuple[float, float]:
        """Expectation and variance at assignment probabilities ``theta``."""
        mean = var = 0.0
        for q, th in zip(self.scores, theta):
            m = (th * q).sum(axis=1)
            mean += float(m.sum())
            var += float(((th * q**2).sum(axis=1) - m**2).sum())
        return mean, var

    def deviate(self, theta: Blocks) -> float:
        """Standardised deviate at ``theta``."""
        mean, var = self.moments(theta)
        return float((self.value - mean) / np.sqrt(var))

    def excess(self, theta: Blocks, c: float) -> float:
        """``(T - E)^2 - c V`` at ``theta``."""
        mean, var = self.moments(theta)
        return (self.value - mean) ** 2 - c * var

    def gradient(self, theta: Blocks, c: float) -> Blocks:
        """Gradient of :meth:`excess`."""
        gap = self.value - self.moments(theta)[0]
        out = []
        for q, th in zip(self.scores, theta):
            m = (th * q).sum(axis=1, keepdims=True)
            out.append(-2 * gap * q - c * (q**2 - 2 * m * q))
        return out


def uniform(blocks: Blocks) -> Blocks:
    """Randomised assignment within sets."""
    return [np.full(q.shape, 1.0 / q.shape[1]) for q in blocks]


def standardized(scores: Blocks, value: float) -> Statistic:
    """Centre the scores by set and give the statistic unit variance."""
    shift = sum(float(q.mean(axis=1).sum()) for q in scores)
    centred = [q - q.mean(axis=1, keepdims=True) for q in scores]
    scale = np.sqrt(sum(float((q**2).mean(axis=1).sum()) for q in centred))
    return Statistic([q / scale for q in centred], (value - shift) / scale)


def _blockwise(size: float, base: Blocks, move: Blocks) -> Blocks:
    return [x + size * v for x, v in zip(base, move)]


@dataclass
class _Point:
    """Primal and dual variables.

    ``low`` is the smallest probability scale ``s_i`` of a set, with ``s_i <=
    theta_ij <= gamma * s_i``. ``up`` and ``down`` are the slacks of these two
    inequalities (kept on their own, as differences lose digits at a vertex),
    ``above`` and ``below`` their multipliers, ``equal`` the multiplier of
    ``sum_j theta_ij = 1``, and ``spare`` and ``limit`` the slacks and
    multipliers of the quadratic limits.
    """

    theta: Blocks
    low: Blocks
    up: Blocks
    down: Blocks
    above: Blocks
    below: Blocks
    equal: Blocks
    spare: np.ndarray
    limit: np.ndarray

    def moved(self, size: float, d: "_Point") -> "_Point":
        return _Point(
            _blockwise(size, self.theta, d.theta),
            _blockwise(size, self.low, d.low),
            _blockwise(size, self.up, d.up),
            _blockwise(size, self.down, d.down),
            _blockwise(size, self.above, d.above),
            _blockwise(size, self.below, d.below),
            _blockwise(size, self.equal, d.equal),
            self.spare + size * d.spare,
            self.limit + size * d.limit,
        )

    def positive(self) -> List[np.ndarray]:
        """Everything that must stay positive."""
        return self.up + self.down + self.above + self.below + [self.spare, self.limit]


def _largest_step(point: _Point, move: _Point) -> float:
    """Largest step that keeps every slack and multiplier positive."""
    out = np.inf
    for v, d in zip(point.positive(), move.positive()):
        falling = d < 0
        if falling.any():
            out = min(out, float((v[falling] / -d[falling]).min()))
    return float(out)


@dataclass
class _Problem:
    goal: Statistic
    c: float
    limits: Sequence[Tuple[Statistic, float]]
    gamma: float

    def __post_init__(self) -> None:
        self.stats = [self.goal] + [stat for stat, _ in self.limits]
        self.levels = [self.c] + [lev for _, lev in self.limits]

    def excesses(self, theta: Blocks) -> np.ndarray:
        """Values of the quadratic limits."""
        return np.array([stat.excess(theta, lev) for stat, lev in self.limits])

    def gradients(self, theta: Blocks) -> List[Blocks]:
        pairs = zip(self.stats, self.levels)
        return [stat.gradient(theta, lev) for stat, lev in pairs]

    def gap(self, p: _Point) -> float:
        """Complementarity products, the duality gap at a feasible point."""
        out = float(p.spare @ p.limit)
        for a, b in zip(p.up + p.down, p.above + p.below):
            out += float((a * b).sum())
        return out

    def residual(self, p: _Point, grads: List[Blocks]) -> float:
        """Largest violation of stationarity and of the limits."""
        out = float(np.abs(self.excesses(p.theta) + p.spare).max(initial=0.0))
        for b, (al, be, y) in enumerate(zip(p.above, p.below, p.equal)):
            r = grads[0][b] - al + be + y[:, None]
            for k, nu in enumerate(p.limit):
                r = r + nu * grads[k + 1][b]
            side = al.sum(axis=1) - self.gamma * be.sum(axis=1)
            out = max(out, float(np.abs(r).max()), float(np.abs(side).max()))
        return out

    def direction(self, p: _Point, grads: List[Blocks], target: float) -> _Point:
        """Newton direction of the perturbed optimality conditions."""
        gamma, n_lim = self.gamma, len(self.limits)
        n_terms = n_lim + 1
        curve = np.r_[1.0, p.limit]
        ratio = p.limit / p.spare
        excess = self.excesses(p.theta)
        pull = p.limit + target / p.spare + ratio * excess
        n_rank = n_terms + n_lim
        inner = np.diag(1.0 / np.r_[2 * curve, ratio])
        right = np.zeros(n_rank)
        solved = []
        for b, th in enumerate(p.theta):
            n, m = th.shape
            up, down, al, be = p.up[b], p.down[b], p.above[b], p.below[b]
            # unknowns of a set: for each individual the change e_j of its
            # tighter slack, then s. Both cases leave the other slack at
            # (gamma - 1) s - e_j, and theta_j = sign * e_j + lift * s.
            at_low = al / up >= be / down
            sign = np.where(at_low, 1.0, -1.0)
            lift = np.where(at_low, 1.0, gamma)
            near = np.where(at_low, al / up, be / down)
            far = np.where(at_low, be / down, al / up)
            pull_near = target / np.where(at_low, up, down)
            pull_far = target / np.where(at_low, down, up)
            ix = np.arange(m)

            def to_set(v: np.ndarray) -> np.ndarray:
                out = np.zeros((n, m + 2))
                out[:, :m] = sign * v
                out[:, m] = (lift * v).sum(axis=1)
                return out

            kkt = np.zeros((n, m + 2, m + 2))
            kkt[:, ix, ix] = near + far
            kkt[:, :m, m] = kkt[:, m, :m] = -(gamma - 1) * far
            kkt[:, m, m] = (gamma - 1) ** 2 * far.sum(axis=1)
            kkt[:, :, m + 1] = kkt[:, m + 1, :] = to_set(np.ones((n, m)))
            g = grads[0][b] + p.equal[b][:, None]
            low_rank = np.zeros((n, m + 2, n_rank))
            for k, stat in enumerate(self.stats):
                q = to_set(stat.scores[b])
                low_rank[:, :, k] = q
                bend = 2 * curve[k] * self.levels[k]
                # q_i q_i' in the new unknowns
                kkt += bend * q[:, :, None] * q[:, None, :]
                if k:
                    g = g + pull[k - 1] * grads[k][b]
                    low_rank[:, :, n_terms + k - 1] = to_set(grads[k][b])
            side = to_set(g)
            side[:, :m] += pull_far - pull_near
            side[:, m] -= (gamma - 1) * pull_far.sum(axis=1)
            # rescale so that the pivots of a set are of order one
            d = np.ones((n, m + 2))
            d[:, : m + 1] = 1.0 / np.sqrt(kkt[:, np.arange(m + 1), np.arange(m + 1)])
            d[:, m + 1] = 1.0 / np.abs(kkt[:, :-1, -1] * d[:, :-1]).max(axis=1)
            scaled = kkt * d[:, :, None] * d[:, None, :]
            rhs = np.concatenate([-side[:, :, None], low_rank], axis=2)
            sol = np.linalg.solve(scaled, rhs * d[:, :, None]) * d[:, :, None]
            solved.append((sol, at_low, sign, lift))
            inner += np.einsum("nij,nik->jk", low_rank, sol[:, :, 1:])
            right += np.einsum("nij,ni->j", low_rank, sol[:, :, 0])
        coef = np.linalg.solve(inner, right)
        # the last coefficients are the changes of the limit multipliers; taking
        # them from here avoids the cancellation in ratio * gradient' * move
        d_limit = coef[n_terms:] + pull - p.limit
        d_spare = (target - p.spare * d_limit) / p.limit - p.spare
        out = _Point([], [], [], [], [], [], [], d_spare, d_limit)
        for b, (sol, at_low, sign, lift) in enumerate(solved):
            v = sol[:, :, 0] - sol[:, :, 1:] @ coef
            e, ds = v[:, :-2], v[:, -2][:, None]
            other = (gamma - 1) * ds - e
            d_up, d_down = np.where(at_low, e, other), np.where(at_low, other, e)
            out.theta.append(sign * e + lift * ds)
            out.low.append(v[:, -2])
            out.up.append(d_up)
            out.down.append(d_down)
            out.above.append((target - p.above[b] * d_up) / p.up[b] - p.above[b])
            out.below.append((target - p.below[b] * d_down) / p.down[b] - p.below[b])
            out.equal.append(v[:, -1])
        return out


def minimize_excess(
    goal: Statistic,
    c: float,
    limits: Sequence[Tuple[Statistic, float]],
    gamma: float,
    *,
    tol: float = 1e-9,
) -> Tuple[Blocks, float, float]:
    """Minimise ``goal.excess(theta, c)`` subject to ``excess <= 0`` limits.

    Parameters
    ----------
    goal, c : Statistic, float
        Objective.
    limits : sequence of (Statistic, float)
        Constraints, known to be satisfiable with strict inequality.
    gamma : float
        Bias, ``> 1``.
    tol : float
        Bound on the duality gap; the optimality residual may be 100 times as
        large (the statistics have unit variance).

    Returns
    -------
    (theta, value, gap)
        ``value - gap`` is a lower bound of the minimum.
    """
    problem = _Problem(goal, c, limits, gamma)
    theta = uniform(goal.scores)
    n_ineq = len(limits) + 2 * sum(th.size for th in theta)
    first = max(1.0, abs(goal.excess(theta, c))) / n_ineq
    low = [2 * th[:, 0] / (1 + gamma) for th in theta]
    up = [th - s[:, None] for th, s in zip(theta, low)]
    down = [gamma * s[:, None] - th for th, s in zip(theta, low)]
    spare = np.maximum(-problem.excesses(theta), 1.0)
    p = _Point(
        theta,
        low,
        up,
        down,
        [first / a for a in up],
        [first / a for a in down],
        [s * 0 for s in low],
        spare,
        first / spare,
    )
    for _ in range(100):
        grads = problem.gradients(p.theta)
        gap, off = problem.gap(p), problem.residual(p, grads)
        if gap <= tol and off <= 100 * tol:
            return p.theta, goal.excess(p.theta, c), gap
        probe = problem.direction(p, grads, 0.0)
        size = min(1.0, _largest_step(p, probe))
        ahead = max(problem.gap(p.moved(size, probe)), 0.0) / gap
        target = max(ahead**3, 1e-4) * gap / n_ineq
        move = problem.direction(p, grads, max(target, 0.01 * tol / n_ineq))
        p = p.moved(min(1.0, 0.99 * _largest_step(p, move)), move)
    raise ConvergenceFailure(
        "informed_sensitivity: the convex program did not converge.",
        recovery_hint="Check the scores for extreme outliers, or use the default "
        "trim=3 instead of untrimmed outcomes.",
        diagnostics={"gap": gap, "residual": off},
    )


def feasible(limits: Sequence[Tuple[Statistic, float]], gamma: float) -> bool:
    """Can one biased assignment mechanism satisfy all limits strictly?

    The limits are brought in one after the other: the excess of the next one
    is minimised subject to those already known to be satisfiable.
    """
    for k, (stat, level) in enumerate(limits):
        _, value, _ = minimize_excess(stat, level, limits[:k], gamma)
        if not value < -1e-8:
            return False
    return True


def smallest_deviate(
    goal: Statistic, limits: Sequence[Tuple[Statistic, float]], gamma: float
) -> Tuple[Blocks, float]:
    """Smallest absolute deviate of ``goal`` subject to ``limits``.

    Dinkelbach's iteration: ``c`` is replaced by the squared deviate at the
    minimiser of ``(T - E)^2 - c V`` until the minimum is zero.
    """
    theta, value, _ = minimize_excess(goal, 0.0, limits, gamma)
    if value < 1e-9:
        return theta, 0.0
    square = goal.deviate(theta) ** 2
    for _ in range(30):
        new, _, _ = minimize_excess(goal, square, limits, gamma)
        candidate = goal.deviate(new) ** 2
        if candidate >= square - 1e-9 * max(1.0, square):
            break
        theta, square = new, candidate
    return theta, float(np.sqrt(square))
