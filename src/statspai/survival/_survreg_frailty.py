"""Pieces of :func:`sp.survreg` beyond the four AFT families.

* the Gompertz proportional-hazards model of Stata ``streg, d(gompertz)``:
  ``h(t) = exp(x'b + gamma t)``, ``S(t) = exp{-e^{x'b} (e^{gamma t} - 1)
  / gamma}``;
* unshared frailty (one frailty per row) with a gamma or an
  inverse-Gaussian distribution of mean one and variance ``theta``;
* shared frailty (one frailty per group), Stata ``streg, shared()``;
* the re-expression of a Weibull or exponential AFT fit as log hazard
  ratios (``metric='ph'``).

Every function works on per-row log densities ``log f`` and log survivors
``log S`` of the model without frailty and is complex-step safe, so the
caller's scores and Hessian come from the same code as the likelihood.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, special

FRAILTY_KINDS = ("gamma", "invgaussian")
_FRAILTY_ALIASES = {
    "gamma": "gamma",
    "invgaussian": "invgaussian",
    "invgauss": "invgaussian",
    "inverse-gaussian": "invgaussian",
    "inverse_gaussian": "invgaussian",
    "ig": "invgaussian",
}


def frailty_kind(frailty: Optional[str]) -> Optional[str]:
    """Canonical frailty name, or ``None``; ``ValueError`` subclasses
    are raised by the caller for unknown names."""
    if frailty is None:
        return None
    return _FRAILTY_ALIASES.get(str(frailty).lower().strip(), "?")


def gompertz_parts(
    xb: np.ndarray, gamma: complex, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """``log f(t)`` and ``log S(t)`` of the Gompertz PH model."""
    gt = gamma * t
    if abs(gamma) * float(np.max(t)) < 1e-6:
        # series of expm1(g t) / g, exact to O((g t)^3) and smooth at g = 0
        cum = t * (1.0 + gt / 2.0 + gt * gt / 6.0)
    else:
        cum = np.expm1(gt) / gamma
    log_S = -np.exp(xb) * cum
    log_h = xb + gt
    return np.asarray(log_h + log_S), np.asarray(log_S)


def unshared_frailty(
    log_f: np.ndarray, log_S: np.ndarray, ln_theta: complex, kind: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Row-level frailty: ``(log f, log S)`` of the marginal model.

    gamma: ``S_th = [1 - th log S]^(-1/th)``, ``h_th = h / [1 - th log S]``.
    inverse Gaussian: ``S_th = exp{(1 - q) / th}``, ``h_th = h / q`` with
    ``q = sqrt(1 - 2 th log S)``.
    """
    th = np.exp(ln_theta)
    log_h = log_f - log_S
    if kind == "gamma":
        g = np.log(1.0 - th * log_S)
        return np.asarray(log_h - (1.0 / th + 1.0) * g), np.asarray(-g / th)
    q = np.sqrt(1.0 - 2.0 * th * log_S)
    log_S_th = (1.0 - q) / th
    return np.asarray(log_h - np.log(q) + log_S_th), np.asarray(log_S_th)


class SharedGroups:
    """Group bookkeeping for a shared frailty: the row-to-group matrix,
    the number of events per group and, for the inverse-Gaussian frailty,
    the log coefficients of the half-integer Bessel polynomial."""

    def __init__(self, codes: np.ndarray, events: np.ndarray) -> None:
        labels, gidx = np.unique(codes, return_inverse=True)
        n = len(gidx)
        self.labels = labels
        self.n_groups = int(len(labels))
        self.M = sparse.csr_matrix(
            (np.ones(n), (gidx, np.arange(n))), shape=(self.n_groups, n)
        )
        self.D = np.asarray(self.M @ events.astype(float))
        # K_{n + 1/2}(z) = sqrt(pi / 2z) e^{-z} sum_k c_k (2z)^{-k}, with
        # c_k = (n + k)! / (k! (n - k)!) and n = max(D - 1, 0) (the order
        # D - 1/2 is -1/2 when D = 0, and K_{-1/2} = K_{1/2}).
        nn = np.maximum(self.D - 1.0, 0.0).astype(int)
        kmax = int(nn.max()) + 1
        k = np.arange(kmax)[None, :]
        nb = nn[:, None]
        with np.errstate(invalid="ignore"):
            logc = (
                special.gammaln(nb + k + 1.0)
                - special.gammaln(k + 1.0)
                - special.gammaln(np.maximum(nb - k, 0) + 1.0)
            )
        self.log_c = np.where(k <= nb, logc, -np.inf)
        self.k = np.arange(kmax).astype(float)


def _log_bessel_k_half(groups: SharedGroups, z: np.ndarray) -> np.ndarray:
    """``log K_{D - 1/2}(z)`` per group, complex-step safe."""
    terms = groups.log_c - groups.k[None, :] * np.log(2.0 * z)[:, None]
    m = np.max(np.real(np.where(np.isfinite(groups.log_c), terms, -np.inf)), axis=1)
    s = np.sum(np.exp(terms - m[:, None]), axis=1)
    return np.asarray(0.5 * np.log(np.pi / (2.0 * z)) - z + m + np.log(s))


def shared_frailty(
    log_f: np.ndarray,
    log_S: np.ndarray,
    events: np.ndarray,
    ln_theta: complex,
    kind: str,
    groups: SharedGroups,
) -> np.ndarray:
    """Per-group log likelihood with one frailty shared by the group.

    gamma: ``sum d log h + D log th + lnG(1/th + D) - lnG(1/th)
    - (1/th + D) log(1 + th H)``; inverse Gaussian: ``sum d log h + 1/th
    - log(2 pi th) / 2 + log 2 - (D - 1/2) log(1 + 2 th H) / 2
    + log K_{D - 1/2}(sqrt(1 + 2 th H) / th)``, with ``H = -sum log S``.
    """
    th = np.exp(ln_theta)
    log_h = np.where(events, log_f - log_S, 0.0)
    sum_logh = groups.M @ log_h
    H = -(groups.M @ log_S)
    D = groups.D
    if kind == "gamma":
        inv = 1.0 / th
        return np.asarray(
            sum_logh
            + D * ln_theta
            + special.loggamma(inv + D)
            - special.loggamma(inv)
            - (inv + D) * np.log(1.0 + th * H)
        )
    u = 1.0 + 2.0 * th * H
    z = np.sqrt(u) / th
    return np.asarray(
        sum_logh
        + 1.0 / th
        - 0.5 * np.log(2.0 * np.pi * th)
        + np.log(2.0)
        - 0.5 * (D - 0.5) * np.log(u)
        + _log_bessel_k_half(groups, z)
    )


def aft_to_ph(
    params: pd.Series, V: np.ndarray
) -> Tuple[pd.Series, pd.Series, np.ndarray]:
    """Weibull / exponential AFT coefficients as log hazard ratios.

    ``b_ph = -b / sigma`` and ``ln_p = -log(sigma)``; ``log(theta)`` of a
    frailty is the same in both metrics. Delta-method covariance.
    """
    names: List[str] = list(params.index)
    k = len(names)
    b = params.to_numpy(dtype=float)
    s_pos = names.index("log(sigma)") if "log(sigma)" in names else None
    inv_sigma = float(np.exp(-b[s_pos])) if s_pos is not None else 1.0
    J = np.zeros((k, k))
    new = np.empty(k)
    for j, name in enumerate(names):
        if j == s_pos:
            new[j], J[j, j] = -b[j], -1.0  # ln_p = -log(sigma)
        elif name == "log(theta)":
            new[j], J[j, j] = b[j], 1.0
        else:
            new[j] = -b[j] * inv_sigma
            J[j, j] = -inv_sigma
            if s_pos is not None:
                J[j, s_pos] = b[j] * inv_sigma
    finite = np.isfinite(new)
    Vf = np.where(np.isfinite(V), V, 0.0)
    V_ph = J @ Vf @ J.T
    if not finite.all():  # log(theta) = -inf at the boundary keeps no SE
        V_ph[~finite, :] = np.nan
        V_ph[:, ~finite] = np.nan
    labels = ["ln_p" if n_ == "log(sigma)" else n_ for n_ in names]
    se = np.sqrt(np.clip(np.diag(V_ph), 0, None))
    return (
        pd.Series(new, index=labels, name="coef"),
        pd.Series(se, index=labels, name="se"),
        V_ph,
    )
