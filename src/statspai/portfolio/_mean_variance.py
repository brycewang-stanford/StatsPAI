"""Weights of the variance-based portfolios."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..exceptions import (
    ConvergenceFailure,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._inputs import Constraints
from ._qp import solve_qp


def min_variance(
    cov: np.ndarray,
    con: Constraints,
    function: str,
    linear: Optional[np.ndarray] = None,
    mean: Optional[np.ndarray] = None,
    target: Optional[float] = None,
) -> np.ndarray:
    """``min 0.5 w'Cw - linear'w`` under the constraints and, with
    ``target``, ``mean'w = target``."""
    Ae, be = con.A_eq, con.b_eq
    if target is not None and mean is not None:
        # centred, so that equal means do not repeat the budget row
        centre = float(mean.mean())
        row = mean - centre
        rhs = float(target) - centre * con.budget
        size = float(np.abs(row).max())
        if size > 1e-14 * max(abs(centre), 1e-300):
            Ae = np.vstack([Ae, row[None, :] / size])
            be = np.append(be, rhs / size)
        elif abs(rhs) > 1e-12 * max(abs(centre), 1e-300):
            raise IdentificationFailure(
                f"{function}: all assets have the same expected return, so "
                f"target_return={target} cannot be reached.",
                recovery_hint="Drop target_return=.",
            )
    c = np.zeros(cov.shape[0]) if linear is None else linear
    return solve_qp(cov, c, Ae, be, con.A_in, con.b_in, function)


def max_ratio(
    cov: np.ndarray, gain: np.ndarray, con: Constraints, function: str, what: str
) -> np.ndarray:
    """Weights that maximise ``gain'w / sqrt(w'Cw)``.

    With ``w = y / k`` and ``k = sum(y) / budget`` the ratio does not change,
    so the solution is the minimum of ``y'Cy`` subject to ``gain'y = 1`` and
    the constraints multiplied through by ``k`` (Schaible's transformation).
    """
    n = gain.size
    ones = np.ones(n) / con.budget
    size = float(np.abs(gain).max())
    if not size > 0:
        raise IdentificationFailure(
            f"{function}: {what} is zero for every asset.",
            recovery_hint="Check the expected returns and rf=.",
        )
    Ae = np.vstack([gain[None, :] / size, con.A_eq[1:] - con.b_eq[1:, None] * ones])
    be = np.concatenate([[1.0], np.zeros(con.b_eq.size - 1)])
    Ai = np.vstack([con.A_in - con.b_in[:, None] * ones, ones[None, :]])
    bi = np.zeros(Ai.shape[0])
    try:
        y = solve_qp(cov, np.zeros(n), Ae, be, Ai, bi, function)
    except IdentificationFailure:
        raise
    except (MethodIncompatibility, ConvergenceFailure, np.linalg.LinAlgError) as exc:
        # what solve_qp raises when the scaled problem has no solution
        raise IdentificationFailure(
            f"{function}: no feasible portfolio has a positive {what}, so the "
            "ratio has no maximum.",
            recovery_hint="Lower rf=, widen the bounds, or use "
            "objective='min_variance'.",
        ) from exc
    total = float(y.sum())
    if not total > 1e-10 * float(np.abs(y).sum()):
        raise IdentificationFailure(
            f"{function}: the ratio keeps rising as the positions grow without "
            f"limit; no portfolio with weights summing to {con.budget:g} "
            "attains its maximum.",
            recovery_hint="With short sales this happens when rf is at or above "
            "the expected return of the minimum-variance portfolio. Lower rf=, "
            "or set bounds.",
            diagnostics={"sum_of_unscaled_weights": total},
        )
    return np.asarray(y * (con.budget / total))


def es_parity(
    cov: np.ndarray,
    mean: np.ndarray,
    multiple: float,
    budgets: np.ndarray,
    total: float,
    function: str,
) -> np.ndarray:
    """Long-only weights whose contributions to ``multiple * sd(w) -
    mean'w`` (the normal expected shortfall) are proportional to
    ``budgets``: the minimum of that convex function less ``sum(budgets log
    y)``, rescaled."""

    def value(v: np.ndarray) -> float:
        sd = float(np.sqrt(v @ cov @ v))
        return multiple * sd - float(mean @ v) - float(budgets @ np.log(v))

    y = risk_parity(cov, budgets, 1.0, function)
    risk = value(y) + float(budgets @ np.log(y))
    failed = IdentificationFailure(
        f"{function}: no long-only portfolio splits the expected shortfall in "
        "these shares: some portfolio has a negative expected shortfall.",
        recovery_hint="Check that mean= and cov= refer to the same period, or "
        "use risk_measure='sd'.",
    )
    if not risk > 0:
        raise failed
    y = y / risk
    for _ in range(500):
        Cy = cov @ y
        sd = float(np.sqrt(y @ Cy))
        g = multiple * Cy / sd - mean - budgets / y
        if float(np.abs(g * y).max()) <= 1e-14:
            break
        H = multiple * (cov / sd - np.outer(Cy, Cy) / sd**3) + np.diag(budgets / y**2)
        step = -np.linalg.solve(H, g)
        neg = step < 0
        t = min(1.0, 0.99 * float(np.min(-y[neg] / step[neg]))) if neg.any() else 1.0
        f0, dec = value(y), float(-g @ step)
        if dec <= 1e-28:
            break
        while t > 1e-12 and value(y + t * step) > f0 - 1e-4 * t * dec + 1e-15 * (
            1 + abs(f0)
        ):
            t *= 0.5
        y = y + t * step
    sd = float(np.sqrt(y @ cov @ y))
    parts = y * (multiple * (cov @ y) / sd - mean)
    if not np.all(np.isfinite(parts)) or float(np.abs(parts - budgets).max()) > 1e-9:
        raise failed
    return np.asarray(y * (total / y.sum()))


def risk_parity(
    cov: np.ndarray, budgets: np.ndarray, total: float, function: str
) -> np.ndarray:
    """Long-only weights whose risk contributions are proportional to
    ``budgets``: ``y`` minimises ``0.5 y'Cy - sum(budgets log y)`` (convex),
    then rescaled. Newton's method on the correlation scale."""
    sd = np.sqrt(np.diag(cov))
    if not np.all(sd > 0):
        raise IdentificationFailure(
            f"{function}: an asset has zero variance, so it carries no risk.",
            recovery_hint="Drop the riskless asset.",
        )
    R = cov / np.outer(sd, sd)
    c = float(np.sqrt(np.ones(sd.size) @ R @ np.ones(sd.size)))
    y = np.ones(sd.size) / max(c, 1e-8)

    def value(v: np.ndarray) -> float:
        return float(0.5 * v @ R @ v - budgets @ np.log(v))

    for _ in range(500):
        g = R @ y - budgets / y
        if float(np.abs(g * y).max()) <= 1e-15 * float(budgets.max()) * sd.size:
            break
        H = R + np.diag(budgets / y**2)
        step = -np.linalg.solve(H, g)
        dec = float(-g @ step)
        neg = step < 0
        t = min(1.0, 0.99 * float(np.min(-y[neg] / step[neg]))) if neg.any() else 1.0
        f0 = value(y)
        if dec <= 1e-28:
            break
        while t > 1e-12 and value(y + t * step) > f0 - 1e-4 * t * dec + 1e-15 * (
            1 + abs(f0)
        ):
            t *= 0.5
        y = y + t * step
    share = y * (R @ y)
    share = share / share.sum()
    if float(np.abs(share - budgets).max()) > 1e-9:
        raise ConvergenceFailure(
            f"{function}: the risk contributions did not reach their targets.",
            recovery_hint="Check for assets with (nearly) perfect correlation.",
            diagnostics={"max_gap": float(np.abs(share - budgets).max())},
        )
    w = y / sd
    return np.asarray(w * (total / w.sum()))
