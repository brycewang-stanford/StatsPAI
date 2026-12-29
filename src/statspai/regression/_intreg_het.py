"""Heteroskedastic interval regression: Stata ``intreg ..., het(varlist)``.

``ln sigma_i = z_i'g`` (with a constant). The likelihood is the one of
:mod:`.intreg` with ``sigma`` replaced by ``sigma_i``; it is fitted with the
bounds divided by a scale ``s`` and mapped back exactly (``b = s b*``,
``g_cons = g*_cons + ln s``), so the units of the outcome do not matter.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import special

from ..core._linalg import lstsq as _lstsq
from ..core._vcov import ml_vcov
from ._optim_helpers import inverse_information, ml_fit, warn_not_converged

__all__ = ["fit_intreg_het"]


def fit_intreg_het(
    X: np.ndarray,
    Z: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    wt: np.ndarray,
    y_scale: float,
    se_kind: str,
    clusters: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Fit ``(b, g)``; ``X`` and ``Z`` carry their constant in column 0.

    Returns a dict with ``theta`` (original units), ``V``, ``loglik`` (the
    weighted sum as fitted, i.e. with weights scaled to sum to ``n``),
    ``converged`` and ``grad_norm``.
    """
    from .intreg import _log_prob_between

    n, k = X.shape
    kz = Z.shape[1]
    point = lo == hi
    left = np.isnan(lo) & ~np.isnan(hi)
    right = ~np.isnan(lo) & np.isnan(hi)
    inter = ~point & ~left & ~right
    s = float(y_scale) if y_scale > 0 else 1.0
    lo0 = np.where(np.isnan(lo), 0.0, lo) / s
    hi0 = np.where(np.isnan(hi), 0.0, hi) / s
    half_log_2pi = 0.5 * np.log(2 * np.pi)

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        xb = X @ theta[:k]
        ln_s = Z @ theta[k:]
        sg = np.exp(ln_s)
        out = np.zeros(n, dtype=np.result_type(theta, float))
        if point.any():
            r = (lo0[point] - xb[point]) / sg[point]
            out[point] = -half_log_2pi - ln_s[point] - 0.5 * r * r
        if left.any():
            out[left] = special.log_ndtr((hi0[left] - xb[left]) / sg[left])
        if right.any():
            out[right] = special.log_ndtr((xb[right] - lo0[right]) / sg[right])
        if inter.any():
            out[inter] = _log_prob_between(
                (lo0[inter] - xb[inter]) / sg[inter],
                (hi0[inter] - xb[inter]) / sg[inter],
            )
        return wt * out

    mid = np.where(point | inter, 0.5 * (lo0 + hi0), np.where(left, hi0, lo0))
    b0 = _lstsq(X, mid, rcond=None)[0]
    g0 = np.zeros(kz)
    g0[0] = np.log(max(float(np.std(mid - X @ b0)), 1e-3))
    theta_s, scores, H, converged, grad_norm, _ = ml_fit(
        obs_loglik, np.r_[b0, g0], maxiter=2000, gtol=1e-6
    )
    if not converged:
        warn_not_converged("intreg", grad_norm)
    T = np.ones(k + kz)
    T[:k] = s
    theta = theta_s * T
    theta[k] += np.log(s)
    V = ml_vcov(
        inverse_information(H),
        scores if se_kind != "nonrobust" else None,
        kind=se_kind,
        clusters=clusters,
    ) * np.outer(T, T)
    with np.errstate(all="ignore"):
        ll = float(np.sum(obs_loglik(theta_s))) - float(wt[point].sum()) * np.log(s)
    return {
        "theta": theta,
        "V": np.asarray(V, dtype=float),
        "loglik": ll,
        "converged": converged,
        "grad_norm": grad_norm,
    }
