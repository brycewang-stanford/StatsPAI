"""Linear programmes over return scenarios: CVaR and drawdown portfolios.

Rockafellar and Uryasev (2000) write the conditional value at risk of the
loss ``L_t = -r_t'w`` as the minimum over ``z`` of
``z + sum(max(L_t - z, 0)) / (alpha T)``, which is linear in ``(w, z)`` once
the positive parts are variables. Chekhlov, Uryasev and Zabarankin (2005) do
the same for the drawdown ``max_{s<=t} y_s'w - y_t'w`` of the cumulative
returns ``y_t``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ._inputs import Constraints


def tail_average(loss: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Mean of the worst ``alpha`` share of the losses (the observation at
    the edge counted in part) and the ``1 - alpha`` quantile."""
    order = np.sort(loss)[::-1]
    size = alpha * order.size
    whole = int(np.floor(size * (1.0 + 1e-13)))
    rest = max(size - whole, 0.0)
    total = float(order[:whole].sum())
    edge = float(order[min(whole, order.size - 1)])
    if rest > 1e-12 * size:
        total += rest * edge
        quantile = edge
    else:
        quantile = float(order[whole - 1])
    return total / size, quantile


def cumulative(returns: np.ndarray, wealth: str) -> np.ndarray:
    """Cumulative return of each asset, starting from a row of zeros."""
    if wealth == "compound":
        path = np.cumprod(1.0 + returns, axis=0) - 1.0
    else:
        path = np.cumsum(returns, axis=0)
    return np.vstack([np.zeros((1, returns.shape[1])), path])


def drawdowns(path: np.ndarray) -> np.ndarray:
    """Distance of a cumulative return from its running maximum."""
    return np.asarray(np.maximum.accumulate(path) - path)


class _Program:
    """Rows of a sparse linear programme in ``(w, extra variables)``."""

    def __init__(self, n: int, con: Constraints, fully_invested: bool) -> None:
        self.n = n
        self.size = n
        self.lower: List[np.ndarray] = [con.lower]
        self.upper: List[np.ndarray] = [con.upper]
        self.ub: List[Tuple[Any, Any, np.ndarray]] = []  # (w block, extras, rhs)
        box = int(np.isfinite(con.lower).sum() + np.isfinite(con.upper).sum())
        if con.A_in.shape[0] > box:
            self.ub.append((-con.A_in[box:], {}, -con.b_in[box:]))
        self.eq = (con.A_eq, con.b_eq)
        if not fully_invested:
            self.ub.append((con.A_eq[:1], {}, con.b_eq[:1]))
            self.eq = (con.A_eq[1:], con.b_eq[1:])

    def add(self, count: int, lower: float) -> int:
        """New variables; returns the position of the first."""
        start = self.size
        self.size += count
        self.lower.append(np.full(count, lower))
        self.upper.append(np.full(count, np.inf))
        return start

    def rows(self, w: Any, extras: Dict[int, Any], rhs: np.ndarray) -> None:
        """``w @ weights + sum(block @ extra) <= rhs``."""
        self.ub.append((w, extras, np.atleast_1d(rhs)))

    def solve(self, c: np.ndarray, function: str) -> np.ndarray:
        from scipy import sparse
        from scipy.optimize import linprog

        data = []
        for w, extras, rhs in self.ub:
            m = rhs.size
            block = sparse.lil_matrix((m, self.size))
            block[:, : self.n] = np.asarray(w).reshape(m, self.n)
            block = block.tocsr()
            for start, part in extras.items():
                part = sparse.csr_matrix(part)
                left = sparse.csr_matrix((m, start))
                right = sparse.csr_matrix((m, self.size - start - part.shape[1]))
                block = block + sparse.hstack([left, part, right], format="csr")
            data.append(block)
        A_ub = sparse.vstack(data, format="csr") if data else None
        b_ub = np.concatenate([r for _, _, r in self.ub]) if data else None
        A_eq = sparse.csr_matrix(
            np.hstack([self.eq[0], np.zeros((self.eq[0].shape[0], self.size - self.n))])
        )
        obj = np.zeros(self.size)
        obj[: c.size] = c
        bounds = np.column_stack(
            [np.concatenate(self.lower), np.concatenate(self.upper)]
        )
        res = linprog(
            obj,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq if A_eq.shape[0] else None,
            b_eq=self.eq[1] if A_eq.shape[0] else None,
            bounds=bounds,
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        if res.status == 2:
            raise MethodIncompatibility(
                f"{function}: no portfolio satisfies all constraints.",
                recovery_hint="Relax the risk limits, the bounds or "
                "target_return=; fully_invested=False allows cash.",
            )
        if res.status == 3:
            raise MethodIncompatibility(
                f"{function}: the problem is unbounded: with these short sales "
                "some long-short position improves the objective in every "
                "scenario.",
                recovery_hint="Use shorts=False or finite lower= / upper= bounds.",
            )
        if res.status != 0:
            raise ConvergenceFailure(
                f"{function}: the linear programme failed: {res.message}",
                recovery_hint="Rescale the returns or relax tight limits.",
            )
        return np.asarray(res.x)


def _cvar_block(prog: _Program, returns: np.ndarray, alpha: float) -> np.ndarray:
    """Adds the CVaR variables; returns its coefficients over all variables."""
    T = returns.shape[0]
    q = prog.add(1, -np.inf)
    z = prog.add(T, 0.0)
    from scipy import sparse

    prog.rows(-returns, {q: -np.ones((T, 1)), z: -sparse.identity(T)}, np.zeros(T))
    coef = np.zeros(z + T)
    coef[q] = 1.0
    coef[z : z + T] = 1.0 / (alpha * T)
    return coef


def _drawdown_block(prog: _Program, path: np.ndarray) -> int:
    """Adds the running maxima ``u_t``; returns the position of ``u_0``."""
    from scipy import sparse

    m = path.shape[0]
    u = prog.add(m, 0.0)
    prog.rows(path, {u: -sparse.identity(m)}, np.zeros(m))
    step = sparse.diags([1.0, -1.0], [0, 1], shape=(m - 1, m))
    prog.rows(np.zeros((m - 1, prog.n)), {u: step}, np.zeros(m - 1))
    return u


def _cdar_block(prog: _Program, path: np.ndarray, u: int, alpha: float) -> np.ndarray:
    from scipy import sparse

    m = path.shape[0]
    q = prog.add(1, -np.inf)
    z = prog.add(m, 0.0)
    prog.rows(
        -path,
        {u: sparse.identity(m), q: -np.ones((m, 1)), z: -sparse.identity(m)},
        np.zeros(m),
    )
    coef = np.zeros(z + m)
    coef[q] = 1.0
    coef[z : z + m] = 1.0 / (alpha * m)
    return coef


def solve_scenarios(
    returns: np.ndarray,
    con: Constraints,
    function: str,
    *,
    objective: str,
    gain: np.ndarray,
    target: Optional[float],
    alpha: float,
    wealth: str,
    max_cvar: Optional[float],
    max_drawdown: Optional[float],
    max_average_drawdown: Optional[float],
    max_cdar: Optional[float],
    fully_invested: bool,
) -> np.ndarray:
    """Weights of ``min_cvar``, ``min_cdar`` or ``max_return`` under risk
    limits. ``gain`` is the vector whose product with the weights is
    maximised (``max_return``) or tied to ``target``."""
    from scipy import sparse

    n = returns.shape[1]
    prog = _Program(n, con, fully_invested)
    if target is not None:
        size = float(np.abs(gain).max()) or 1.0
        A, b = prog.eq
        prog.eq = (
            np.vstack([A, gain[None, :] / size]),
            np.append(b, float(target) / size),
        )
    cost = np.zeros(n)
    if objective == "max_return":
        cost[:n] = -gain
    cvar_coef = None
    if objective == "min_cvar" or max_cvar is not None:
        cvar_coef = _cvar_block(prog, returns, alpha)
    if objective == "min_cdar" or any(
        v is not None for v in (max_drawdown, max_average_drawdown, max_cdar)
    ):
        path = cumulative(returns, wealth)
        m = path.shape[0]
        u = _drawdown_block(prog, path)
        if max_drawdown is not None:
            prog.rows(-path, {u: sparse.identity(m)}, np.full(m, float(max_drawdown)))
        if max_average_drawdown is not None:
            prog.rows(
                -path.mean(axis=0)[None, :],
                {u: np.full((1, m), 1.0 / m)},
                np.array([float(max_average_drawdown)]),
            )
        if objective == "min_cdar" or max_cdar is not None:
            coef = _cdar_block(prog, path, u, alpha)
            if objective == "min_cdar":
                cost = coef
            if max_cdar is not None:
                prog.rows(
                    coef[None, :n],
                    {n: coef[None, n:]},
                    np.array([float(max_cdar)]),
                )
    if cvar_coef is not None:
        if objective == "min_cvar":
            cost = cvar_coef
        if max_cvar is not None:
            prog.rows(
                cvar_coef[None, :n],
                {n: cvar_coef[None, n:]},
                np.array([float(max_cvar)]),
            )
    return prog.solve(cost, function)[:n]
