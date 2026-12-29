"""Doubly robust AS / WAS contributions for ``sp.did_multiplegt_stat``.

With a treatment that takes many values the stayers cannot be matched to
the switchers on ``D_{t-1}``; the doubly robust estimators of
[@dechaisemartin2022difference] model three functions of ``D_{t-1}``:

* ``mu(d)``: mean outcome change of the stayers, by least squares;
* ``P0(d)``: probability of staying, by logit;
* for the AS, ``e(d) = E[S / dD | d]`` by least squares over all units; for
  the WAS, ``P+(d)`` and ``P-(d)``, the probabilities of a treatment
  increase and of a decrease, by logit.

Every function is a polynomial in ``d`` (the logits have a polynomial
index). With ``r = dY - mu(d)``, ``S`` the switcher indicator and ``N_s``
the number of switchers,

* ``AS  = sum[ (S / dD - e(d) (1 - S) / P0(d)) r ] / N_s``;
* ``WAS = sum[ (sgn(dD) - (P+(d) - P-(d)) (1 - S) / P0(d)) r ] / sum |dD|``.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

__all__ = ["parse_orders", "doubly_robust_terms"]

_MAX_ORDER = 10


def parse_orders(order: Union[int, Sequence[int]]) -> Tuple[int, int, int, int]:
    """One order for all functions, or ``(mu, P0, P+, P-)``."""
    values = [order] if isinstance(order, (int, np.integer)) else list(order)
    bad = any(
        isinstance(v, bool)
        or not isinstance(v, (int, np.integer))
        or not 0 <= v <= _MAX_ORDER
        for v in values
    )
    if bad or len(values) not in (1, 4):
        raise MethodIncompatibility(
            "did_multiplegt_stat: order must be an integer between 0 and "
            f"{_MAX_ORDER}, or four of them; got {order!r}.",
            recovery_hint="Pass order=2, or order=(mu, stay, increase, "
            "decrease) with one polynomial order per nuisance function.",
        )
    if len(values) == 1:
        values = values * 4
    return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))


def _basis(d: np.ndarray, order: int) -> np.ndarray:
    """Polynomial basis in the standardised baseline treatment (same column
    space as the raw powers, better conditioned)."""
    scale = float(np.std(d))
    z = (d - d.mean()) / scale if scale > 0 else np.zeros_like(d)
    return np.vander(z, order + 1, increasing=True)


def _ols_fit(X: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    fitted: np.ndarray = at @ _lstsq(X, y, rcond=None)[0]
    return fitted


def _logit_fit(X: np.ndarray, y: np.ndarray, label: str) -> np.ndarray:
    """Fitted logit probabilities by Newton steps.

    A constant ``y`` returns its value. When some previous treatments hold
    only one of the two groups the coefficients diverge but the fitted
    probabilities converge (to 0 or 1 there); the iterations stop once the
    score is zero to rounding, as they do for a regular sample.
    """
    share = float(y.mean())
    if share in (0.0, 1.0):
        return np.full(len(y), share)
    # drop directions the sample does not identify
    q, rr = np.linalg.qr(X)
    diag = np.abs(np.diag(rr))
    q = q[:, diag > 1e-10 * diag.max()] * np.sqrt(len(y))
    beta = np.zeros(q.shape[1])
    p = np.full(len(y), 0.5)
    for _ in range(200):
        grad = q.T @ (y - p)
        if np.abs(grad).max() <= 1e-11 * len(y):
            break
        hess = q.T @ (q * (p * (1.0 - p))[:, None])
        beta = beta + _lstsq(hess, grad, rcond=None)[0]
        p = 1.0 / (1.0 + np.exp(-np.clip(q @ beta, -500.0, 500.0)))
    else:
        raise ConvergenceFailure(
            f"did_multiplegt_stat: the logit for {label} given the previous "
            "treatment did not converge.",
            recovery_hint="Lower order=.",
            diagnostics={"share": share, "n": int(len(y))},
        )
    return p


def doubly_robust_terms(
    base: np.ndarray,
    dD: np.ndarray,
    dY: np.ndarray,
    which: str,
    orders: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Unit contributions to the numerator and the denominator, and the
    smallest fitted probability of staying among the stayers."""
    sw = dD != 0
    stay = ~sw
    o_mu, o_stay, o_up, o_down = orders
    X_mu = _basis(base, o_mu)
    if int(stay.sum()) <= o_mu + 1:
        raise DataInsufficient(
            f"did_multiplegt_stat: {int(stay.sum())} stayers in a period "
            f"cannot fit an outcome polynomial of order {o_mu}.",
            recovery_hint="Lower order= or pool thin periods.",
        )
    r = dY - _ols_fit(X_mu[stay], dY[stay], X_mu)
    p0 = _logit_fit(_basis(base, o_stay), stay.astype(float), "staying")
    if np.abs(p0 - stay).max() < 1e-6:
        raise IdentificationFailure(
            "did_multiplegt_stat: the previous treatment separates the "
            "switchers from the stayers in a period, so no stayer is "
            "comparable with a switcher.",
            recovery_hint="Lower order=, or restrict the sample to previous "
            "treatments at which both groups are observed.",
            diagnostics={"n_switchers": int(sw.sum()), "n_stayers": int(stay.sum())},
        )
    if which == "as":
        inv = np.where(sw, 1.0 / np.where(sw, dD, 1.0), 0.0)
        num = inv
        cond = _ols_fit(X_mu, inv, X_mu)
        b = sw.astype(float)
    else:
        num = np.sign(dD)
        up = _logit_fit(_basis(base, o_up), (dD > 0).astype(float), "an increase")
        down = _logit_fit(_basis(base, o_down), (dD < 0).astype(float), "a decrease")
        cond = up - down
        b = np.abs(dD)
    ratio = np.zeros_like(r)
    ratio[stay] = cond[stay] / p0[stay]
    phi = (num - ratio) * r
    return phi, b, float(p0[stay].min())
