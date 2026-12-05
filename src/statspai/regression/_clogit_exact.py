"""Exact conditional likelihood of ``sp.clogit`` for groups with several
positive outcomes.

In a group of ``n`` rows with ``k`` positive outcomes the conditional
likelihood (Stata ``clogit``, R ``survival::clogit(method="exact")``) is

    L = exp(sum_{i positive} x_i'b) / sum_{|S| = k} exp(sum_{i in S} x_i'b),

the denominator running over every subset of ``k`` rows. It is the
elementary symmetric polynomial ``e_k(w)`` of ``w_i = exp(x_i'b)``, which
the recursion ``e_j(w_1..w_m) = e_j(w_1..w_{m-1}) + w_m e_{j-1}(w_1..w_{m-1})``
evaluates in ``O(n k)`` steps; differentiating the recursion gives the
gradient and the Hessian of ``log e_k`` in the same pass. A group with
``k > n / 2`` is handled through its complement (``x -> -x``, positives and
negatives swapped), which gives the same likelihood with a shorter
recursion. Groups with one positive reduce to the multinomial-logit form
the caller evaluates in closed form; this module only sees ``k >= 2``.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..exceptions import NumericalInstability


class ExactGroups:
    """The groups with ``2 <= k <= n - 2`` positives, ready for the
    recursion: each as ``(X_g, k_g, sum of x over the positives)`` after
    the complement flip."""

    def __init__(self, blocks: List[Tuple[np.ndarray, int, np.ndarray]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    @classmethod
    def build(
        cls, X: np.ndarray, y_pos: np.ndarray, groups: List[np.ndarray]
    ) -> "ExactGroups":
        """``groups`` lists row positions, one array per group."""
        blocks = []
        for rows in groups:
            Xg = X[rows]
            pos = y_pos[rows]
            k = int(pos.sum())
            if 2 * k > len(rows):
                Xg, pos, k = -Xg, ~pos, len(rows) - k
            blocks.append((np.ascontiguousarray(Xg), k, Xg[pos].sum(axis=0)))
        return cls(blocks)

    def evaluate(
        self, beta: np.ndarray, need_hessian: bool = True
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Log likelihood, gradient, information (minus the Hessian) and the
        per-group scores (one row per group, in ``blocks`` order)."""
        p = beta.shape[0]
        ll = 0.0
        grad = np.zeros(p)
        info = np.zeros((p, p))
        scores = np.zeros((len(self.blocks), p))
        for g, (Xg, k, xpos) in enumerate(self.blocks):
            log_ek, d_log, h_log = _log_esp(Xg, Xg @ beta, k, need_hessian)
            ll += float(xpos @ beta) - log_ek
            scores[g] = xpos - d_log
            grad += scores[g]
            if need_hessian:
                info += h_log
        return ll, grad, info, scores


def _log_esp(
    X: np.ndarray, xb: np.ndarray, k: int, need_hessian: bool
) -> Tuple[float, np.ndarray, np.ndarray]:
    """``log e_k(exp(xb))`` with its gradient and Hessian in ``b``.

    The terms are shifted by the largest ``xb`` and the running vectors
    rescaled after every row, so neither large indices nor many subsets
    overflow.
    """
    n, p = X.shape
    shift = float(np.max(xb))
    w = np.exp(xb - shift)
    B = np.zeros(k + 1)
    B[0] = 1.0
    D = np.zeros((k + 1, p))
    H = np.zeros((k + 1, p, p)) if need_hessian else None
    log_scale = 0.0
    for m in range(n):
        x = X[m]
        wm = w[m]
        Bp, Dp = B[:-1], D[:-1]
        if need_hessian:
            assert H is not None
            Hp = H[:-1]
            outer_d = x[None, :, None] * Dp[:, None, :]
            H[1:] = H[1:] + wm * (
                Hp
                + outer_d
                + outer_d.transpose(0, 2, 1)
                + Bp[:, None, None] * np.outer(x, x)[None]
            )
        D[1:] = D[1:] + wm * (Dp + Bp[:, None] * x[None, :])
        B[1:] = B[1:] + wm * Bp
        top = float(np.max(B))
        B /= top
        D /= top
        if need_hessian:
            assert H is not None
            H /= top
        log_scale += np.log(top)
    if not (B[k] > 0 and np.isfinite(B[k])):
        raise NumericalInstability(
            "clogit: the exact conditional likelihood underflowed in a group "
            f"of {n} rows with {k} positive outcomes.",
            recovery_hint="Rescale the regressors; very large linear indices "
            "make the subset sums unrepresentable.",
        )
    d_log = D[k] / B[k]
    h_log = np.zeros((p, p))
    if need_hessian:
        assert H is not None
        h_log = H[k] / B[k] - np.outer(d_log, d_log)
    return float(np.log(B[k]) + log_scale + k * shift), d_log, h_log
