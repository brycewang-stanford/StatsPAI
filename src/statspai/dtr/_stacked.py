"""Closed-form standard errors for :func:`statspai.g_estimation`."""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import IdentificationFailure, NumericalInstability


def _solve(bread: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``rows @ inv(bread)'``, refusing a singular bread."""
    try:
        out = np.linalg.solve(bread, rows.T).T
    except np.linalg.LinAlgError:
        out = np.full(rows.shape, np.nan)
    if not np.all(np.isfinite(out)):
        raise NumericalInstability(
            "g_estimation: the stacked estimating equations are singular, so "
            "there is no sandwich standard error.",
            recovery_hint="Check overlap in the treatment model, or use fewer "
            "propensity covariates.",
        )
    return np.asarray(out)


def solve_blip(H: np.ndarray, A: np.ndarray, pi: np.ndarray, u: np.ndarray) -> Any:
    """``psi`` of ``sum (A - pi) H (u - b - A H'psi) = 0`` with ``b`` the mean
    of ``u - A H'psi``.

    The intercept ``b`` drops out while ``pi`` solves the score equations of a
    logistic regression on ``H``. With propensities cut off at bounds it does
    not, and without it ``psi`` would depend on the origin of the outcome.
    Repeated columns of ``H`` leave ``psi`` undetermined but not the blip
    ``H psi``: the minimum-norm solution is returned, with a warning. A stage
    at which everyone gets the same action says nothing about the blip.
    """
    if np.ptp(A) == 0:
        raise IdentificationFailure(
            "dynamic treatment regime: every unit has the same action at one "
            "stage, so the effect of that action is not identified.",
            recovery_hint="Drop the stage from `actions` / `stage_covariates`, "
            "or use a sample in which both actions occur.",
            diagnostics={"action": float(A[0])},
        )
    norms = np.linalg.norm(H, axis=0)
    Hs = H / np.where(norms > 0, norms, 1.0)
    w = A - pi
    AH = Hs * A[:, None]
    lhs = (Hs * w[:, None]).T @ (AH - AH.mean(axis=0))
    rhs = Hs.T @ (w * (u - u.mean()))
    psi, _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=1e-12)
    if rank < H.shape[1]:
        warnings.warn(
            "dynamic treatment regime: some history columns are linear "
            "combinations of others, so the blip coefficients are not unique "
            "(the minimum-norm solution is reported). The blip itself and the "
            "recommended actions do not depend on the choice.",
            UserWarning,
            stacklevel=3,
        )
    return psi / np.where(norms > 0, norms, 1.0)


def stacked_sandwich(
    y: np.ndarray,
    treatments: List[np.ndarray],
    x_stages: List[np.ndarray],
    p_stages: List[np.ndarray],
    m_stages: List[np.ndarray],
    coefs: List[np.ndarray],
    *,
    weights: Optional[np.ndarray] = None,
    propensity_model: str = "logit",
) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    """Sandwich errors of the stage effects, of their sum and of the blips.

    With ``theta`` all parameters of all stages (treatment model,
    treatment-free model, blip) and ``U`` the stacked estimating functions,
    the variance is ``J^-1 S J^-T / n`` with ``J`` the mean derivative of
    ``U`` and ``S`` its mean outer product. The stack is triangular (a stage
    depends on its own treatment model and on the later stages' blips), so
    the influence functions follow by substitution from the last stage back.
    Weights are taken as known.
    """
    from .g_estimation import _full_rank, _logit_fit_predict

    n = len(y)
    w = np.ones(n) if weights is None else weights
    share = w / w.sum()
    influence: List[np.ndarray] = [np.empty(0)] * len(treatments)
    effects = np.empty((n, len(treatments)))
    outcome = y.astype(float).copy()
    blip_rows: List[np.ndarray] = []
    for a, m in zip(treatments, m_stages):
        blip_rows.append(np.column_stack([np.ones(n), m]))

    for k in range(len(treatments) - 1, -1, -1):
        a, b = treatments[k], blip_rows[k]
        x = _full_rank(np.column_stack([np.ones(n), x_stages[k]]))
        p = _full_rank(np.column_stack([np.ones(n), p_stages[k]]))
        # treatment model
        if propensity_model == "logit":
            fitted = _logit_fit_predict(p, a, weights)
            slope = fitted * (1 - fitted)
        else:
            root = np.sqrt(w)[:, None]
            fitted = p @ _lstsq(p * root, a * root[:, 0], rcond=None)[0]
            slope = np.ones(n)
        inf_p = _solve(
            (p * (w * slope)[:, None]).T @ p, p * (w * (a - fitted))[:, None]
        )
        # treatment-free model and blip
        design = np.column_stack([x, a[:, None] * b])
        instrument = np.column_stack([x, (a - fitted)[:, None] * b])
        bread = (instrument * w[:, None]).T @ design
        beta = _solve(bread, (instrument * (w * outcome)[:, None]).sum(0)[None, :])[0]
        resid = outcome - design @ beta
        score = instrument * (w * resid)[:, None]
        # the treatment model moves the instrument of the blip
        d_p = (b * (w * resid * slope)[:, None]).T @ p
        score[:, x.shape[1] :] -= inf_p @ d_p.T
        # a later blip moves the outcome
        for later in range(k + 1, len(treatments)):
            moved = treatments[later][:, None] * blip_rows[later]
            score -= influence[later] @ ((instrument * w[:, None]).T @ moved).T
        influence[k] = _solve(bread, score)[:, x.shape[1] :]
        # the stage effect is the blip averaged over the sample
        blip = b @ coefs[k]
        mean = np.average(b, axis=0, weights=w)
        effects[:, k] = influence[k] @ mean + share * (blip - mean @ coefs[k])
        outcome = outcome - blip * a

    def se(columns: np.ndarray) -> np.ndarray:
        return np.asarray(np.sqrt((columns**2).sum(axis=0)))

    return (
        se(effects),
        float(se(effects.sum(axis=1))),
        [se(inf) for inf in influence],
    )
