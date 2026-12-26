"""Likelihood of the rank-ordered (exploded) logit, ties included.

A ranking is read as a sequence of choices: the best alternative is chosen
from all, the next best from the rest, and so on. With ``r_i = exp(x_i'b)``
the stage that picks ``i`` from the set ``R`` has probability
``r_i / sum_R r``. When ``d`` alternatives are tied at a stage, with ``S`` the
sum of ``r`` over the alternatives ranked below them:

* exact: the probability that the tied set precedes the rest in any order,
  ``int_0^inf e^{-t} prod_i (1 - exp(-t r_i / S)) dt`` (the race of
  independent exponentials behind the logit);
* Breslow: ``prod r_i / (S + sum_D r)^d``;
* Efron: ``prod r_i / prod_l (S + (1 - l / d) sum_D r)``, ``l = 0..d-1``.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np

#: Trapezoid nodes in ``v = log t``. The integrand is entire in ``v`` and
#: decays at both ends, so the rule converges geometrically: the spacing
#: 0.25 gives rounding error for small ties (checked against the sum over
#: permutations). The integrand narrows like ``1 / sqrt(d)`` and moves up to
#: ``t = d`` with the number ``d`` of tied members, so above
#: ``_FIXED_GRID_TIES`` the nodes are placed by :func:`_nodes_for`.
_FIXED_GRID_TIES = 5
_V = np.arange(-44.0, 4.2, 0.25)
_LOGW = np.log(0.25) + _V - np.exp(_V)


Rule = Tuple[np.ndarray, np.ndarray]


def _nodes_for(log_rho: np.ndarray) -> Rule:
    """Trapezoid nodes in ``log t`` for one tie, by its size and scores.

    The log integrand is concave in ``v = log t``, its peak lies below
    ``t = d`` and its curvature there is at most about ``1.4 d + 1``. A scan
    of the fixed spacing finds the interval outside which the integrand is
    below ``e^-45`` of its peak; the nodes then cover it at half a standard
    deviation of the narrowest possible peak.
    """
    d = len(log_rho)
    if d <= _FIXED_GRID_TIES:
        return _V, _LOGW
    scan = np.arange(_V[0], np.log(d + 12.0 * np.sqrt(d) + 60.0) + 0.5, 0.25)
    height = scan - np.exp(scan)
    for block in np.array_split(log_rho, d // 2000 + 1):
        u = np.exp(np.minimum(scan[:, None] + block[None, :], 700.0))
        height += np.sum(np.log(np.maximum(-np.expm1(-u), 1e-300)), axis=1)
    inside = np.flatnonzero(height > height.max() - 45.0)
    lo = scan[max(inside[0] - 1, 0)]
    hi = scan[min(inside[-1] + 1, len(scan) - 1)]
    step = min(0.25, 0.5 / np.sqrt(d + 1.0))
    v = np.arange(lo, hi + step, step)
    return v, np.log(step) + v - np.exp(v)


def tie_rule(n_points: Optional[int]) -> Optional[Rule]:
    """``(log t, log weight)`` of the rule for ``int_0^inf e^{-t} f(t) dt``.

    ``None`` is the trapezoid rule, with nodes chosen for each tie. A
    number of points gives the Gauss-Laguerre rule; Stata's ``rologit`` uses
    15 points, which is not exact when the utilities of a tied set differ
    much from the rest or the tie is large.
    """
    if n_points is None:
        return None
    t, w = np.polynomial.laguerre.laggauss(int(n_points))
    keep = w > 0
    return np.log(t[keep]), np.log(w[keep])


class RankData(NamedTuple):
    """Stages of every ranking, flattened."""

    # ordinary stages: rows of the risk set, their log weight, stage id
    rows: np.ndarray
    logw: np.ndarray
    starts: np.ndarray
    stage_group: np.ndarray
    # numerator: how many times each row is picked
    picked: np.ndarray
    # exact ties: (tied rows, rows ranked below, group)
    exact: List[Tuple[np.ndarray, np.ndarray, int]]
    group: np.ndarray
    n_groups: int
    rule: Optional[Rule] = None


def build_rank_data(
    level: np.ndarray,
    ranked: np.ndarray,
    starts: np.ndarray,
    ties: str,
    n_points: Optional[int] = None,
) -> RankData:
    """``level``: preference, larger is better; ``ranked``: False for the
    alternatives only known to be below every ranked one; ``starts``: first
    row of each group (rows are contiguous by group)."""
    n = len(level)
    ends = np.r_[starts[1:], n]
    rows: List[np.ndarray] = []
    logw: List[np.ndarray] = []
    stage_group: List[int] = []
    picked = np.zeros(n)
    exact: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for g, (a, b) in enumerate(zip(starts, ends)):
        idx = np.arange(a, b)
        lev, use = level[a:b], ranked[a:b]
        for value in np.sort(np.unique(lev[use]))[::-1]:
            tied = idx[use & (lev == value)]
            below = idx[~use | (lev < value)]
            d = len(tied)
            if d == 1 and not len(below):
                continue  # the last alternative: nothing left to choose
            if d > 1 and ties == "exact":
                if len(below):
                    exact.append((tied, below, g))
                continue
            picked[tied] += 1.0
            for step in range(d):
                rows.append(np.r_[tied, below])
                frac = 1.0 - step / d if ties == "efron" else 1.0
                logw.append(np.r_[np.full(d, np.log(frac)), np.zeros(len(below))])
                stage_group.append(g)
    sizes = np.array([len(r) for r in rows], dtype=int)
    return RankData(
        np.concatenate(rows) if rows else np.zeros(0, dtype=int),
        np.concatenate(logw) if logw else np.zeros(0),
        np.r_[0, np.cumsum(sizes)[:-1]].astype(int) if len(sizes) else sizes,
        np.array(stage_group, dtype=int),
        picked,
        exact,
        np.repeat(np.arange(len(starts)), ends - starts),
        len(starts),
        tie_rule(n_points),
    )


def _exact_stage(
    eta: np.ndarray,
    X: np.ndarray,
    tied: np.ndarray,
    below: np.ndarray,
    rule: Optional[Rule] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """log P, gradient and Hessian of one exactly treated tie."""
    top = eta[below].max()
    w = np.exp(eta[below] - top)
    S = w.sum()
    p = w / S
    Xb = X[below]
    mean = p @ Xb
    cov = (Xb * p[:, None]).T @ Xb - np.outer(mean, mean)
    # rho_i = r_i / S
    log_rho = eta[tied] - top - np.log(S)
    Z = X[tied] - mean
    log_t, log_w = _nodes_for(log_rho) if rule is None else rule
    u = np.exp(np.minimum(log_t[:, None] + log_rho[None, :], 700.0))
    em = -np.expm1(-u)
    logG = log_w + np.sum(np.log(np.maximum(em, 1e-300)), axis=1)
    peak = logG.max()
    G = np.exp(logG - peak)
    total = G.sum()
    G = G / total
    # a_i = d log(1 - e^{-u}) / d log rho_i = u / (e^u - 1), and its slope
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.where(u < 600.0, u * np.exp(-u) / em, 0.0)
    da = a * (1.0 - u - a)
    Ea = G @ a
    grad = Ea @ Z
    second = (a * G[:, None]).T @ a + np.diag(G @ da) - np.outer(Ea, Ea)
    hess = Z.T @ second @ Z - Ea.sum() * cov
    return float(peak + np.log(total)), grad, hess


def rank_derivatives(
    beta: np.ndarray, X: np.ndarray, D: RankData
) -> Tuple[float, np.ndarray, np.ndarray]:
    """log-likelihood, score per group and Hessian."""
    k = X.shape[1]
    eta = X @ beta
    score = np.zeros((D.n_groups, k))
    hess = np.zeros((k, k))
    ll = 0.0
    if len(D.rows):
        e = eta[D.rows] + D.logw
        sizes = np.diff(np.r_[D.starts, len(D.rows)])
        member = np.repeat(np.arange(len(D.starts)), sizes)
        top = np.maximum.reduceat(e, D.starts)
        w = np.exp(e - top[member])
        tot = np.add.reduceat(w, D.starts)
        p = w / tot[member]
        XR = X[D.rows]
        mean = np.add.reduceat(XR * p[:, None], D.starts, axis=0)
        ll = float(D.picked @ eta - np.sum(top + np.log(tot)))
        np.add.at(score, D.group, X * D.picked[:, None])
        np.add.at(score, D.stage_group, -mean)
        hess = -((XR * p[:, None]).T @ XR - mean.T @ mean)
    for tied, below, g in D.exact:
        v, s, h = _exact_stage(eta, X, tied, below, D.rule)
        ll += v
        score[g] += s
        hess += h
    return ll, score, hess
