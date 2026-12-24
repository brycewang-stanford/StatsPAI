"""One-step targeting of the effect on the treated along a universal path.

``sp.tmle(estimand="ATT" | "ATC", fluctuation="universal")``. The outcome fit
and the propensity score move together, in steps of fixed size, along the
submodel whose score at every point is the efficient influence function; the
path stops when the likelihood stops rising. This is the targeting step of R
``tmle::tmle`` for these two parameters, and the constants here (step 0.001,
at most 2,000 steps, the common-support rows, the intercept shift of the
propensity score, the bounds) are that package's, so that the two agree. R
``tmle`` is used under its BSD 3-clause licence, copyright 2012 The Regents of
the University of California.
"""

from __future__ import annotations

from typing import Dict, NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from ..exceptions import MethodIncompatibility

STEP = 1e-3
MAX_STEPS = 2000


class OneStep(NamedTuple):
    psi: float
    ic: np.ndarray  # one value per row used
    rows: np.ndarray  # mask of the rows used
    Q1: np.ndarray  # targeted outcome fits, NaN on the other rows
    Q0: np.ndarray
    distance: float
    info: Dict[str, float]


def common_support(a: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Rows whose propensity is at least the smallest among the treated.

    All rows when either arm would keep ten units or fewer.
    """
    rows = g >= g[a == 1].min()
    treated_side = g <= g[a == 0].max()
    if (1 - a[rows]).sum() > 10 and a[treated_side].sum() > 10:
        return np.asarray(rows)
    return np.ones(len(a), dtype=bool)


def _shift(a: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Propensities with the intercept that makes their mean the treated share."""
    index = logit(g)
    share = a.mean()
    c = brentq(lambda v: float(expit(index + v).mean() - share), -30, 30, xtol=1e-14)
    return np.asarray(expit(index + c))


def one_step_att(
    y: np.ndarray,
    a: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
    g: np.ndarray,
    g_floor: float,
    q_bound: float,
) -> OneStep:
    """Effect on the treated; outcomes and fits are on the unit interval."""
    rows = common_support(a, g)
    if (1 - a[rows]).sum() < 0.9 * (1 - a).sum():
        raise MethodIncompatibility(
            "tmle: fluctuation='universal' keeps the rows on the common support, "
            f"which drops {int((1 - a[~rows]).sum())} of the "
            f"{int((1 - a).sum())} comparison units; past ten percent the "
            "propensity model has to be refitted on the rest.",
            recovery_hint="Restrict the data to the common support first, or use "
            "fluctuation='single'.",
        )
    y, a, q1, q0, g = y[rows], a[rows], q1[rows], q0[rows], g[rows]
    g = _shift(a, g)
    share = a.mean()

    def bound_g(p: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(p, g_floor, 1.0))

    def summary(
        q1: np.ndarray, q0: np.ndarray, g1: np.ndarray, g0: np.ndarray
    ) -> tuple:
        qa = np.where(a == 1, q1, q0)
        psi = float(np.mean((q1 - q0) * g1) / share)
        odds = np.where(a == 1, 1.0, -g1 / g0)
        ic = (odds * (y - qa) + a * (q1 - q0 - psi)) / share
        with np.errstate(divide="ignore", invalid="ignore"):
            fit = y * np.log(qa) + (1 - y) * np.log(1 - qa)
            loss = -float(np.mean(fit + np.where(a == 1, np.log(g1), np.log(g0))))
        return psi, ic, loss if np.isfinite(loss) else np.inf

    g1 = bound_g(g)
    g0 = bound_g(1 - g1)
    psi, ic, loss = summary(q1, q0, g1, g0)
    step = STEP if ic.mean() > 0 else -STEP
    n_steps, improved = 0, np.isfinite(loss)
    lagged = psi
    while improved and n_steps < MAX_STEPS:
        last = (psi, ic, q1, q0)
        odds = g1 / (1 - g1)
        # R centres the propensity step at the estimate one step back; with
        # the current one the result moves by about 1e-6 of itself
        g_new = expit(logit(g1) + step * (q1 - q0 - lagged))
        lagged = psi
        q1 = np.clip(expit(logit(q1) + step), q_bound, 1 - q_bound)
        q0 = np.clip(expit(logit(q0) - step * odds), q_bound, 1 - q_bound)
        g0, g1 = bound_g(1 - g_new), bound_g(g_new)
        psi, ic, new_loss = summary(q1, q0, g1, g0)
        improved, loss = loss > new_loss, new_loss
        n_steps += 1
    if n_steps:
        psi, ic, q1, q0 = last
    full = np.full((2, len(rows)), np.nan)
    full[0, rows], full[1, rows] = q1, q0
    return OneStep(
        psi,
        ic,
        rows,
        full[0],
        full[1],
        step * max(n_steps - 1, 0),
        {
            "n_on_support": int(rows.sum()),
            "n_steps": n_steps,
            "converged": bool(not improved),
            "eif_mean": float(ic.mean()),
        },
    )
