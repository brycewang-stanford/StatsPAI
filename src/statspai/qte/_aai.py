"""Conditional quantile effects for compliers, Abadie, Angrist and Imbens
(2002) [@abadie2002instrumental].

For compliers ``Q_tau(Y | D, X) = a D + X'b``. The coefficients minimise the
check function with Abadie's weights ``kappa = 1 - D (1 - Z) / (1 - pi(X)) -
(1 - D) Z / pi(X)``. Those can be negative, which makes the problem
non-convex, so they are replaced by their projection ``E(kappa | Y, D, X)``,
which is a probability. As Stata ``ivqte, aai`` does by default, the
projection is linear in ``(1, X, Y)`` within each treatment arm and negative
fitted values count as zero.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import IdentificationFailure


def aai_weights(
    Y: np.ndarray, D: np.ndarray, Z: np.ndarray, X1: np.ndarray, pi: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """``kappa`` and its linear projection on ``(X, Y)`` within each arm."""
    kappa = 1.0 - D * (1.0 - Z) / (1.0 - pi) - (1.0 - D) * Z / pi
    projected = np.empty_like(kappa)
    for arm in (0.0, 1.0):
        m = D == arm
        H = np.column_stack([X1[m], Y[m]])
        projected[m] = H @ _lstsq(H, kappa[m], rcond=None)[0]
    return kappa, projected


def aai_point(
    Y: np.ndarray, W: np.ndarray, weights: np.ndarray, taus: np.ndarray
) -> np.ndarray:
    """Weighted quantile regressions, shape ``(len(taus), W.shape[1])``.

    The check function is homogeneous of degree one, so a weighted fit is the
    unweighted one on rows multiplied by their weight.
    """
    from .qte import _qreg_coef

    w = np.maximum(weights, 0.0)
    keep = w > 0
    if _matrix_rank(W[keep]) < W.shape[1]:
        raise IdentificationFailure(
            "dist_iv: the covariates are collinear among rows with positive "
            "complier weight.",
            recovery_hint="Drop the redundant covariates.",
        )
    y_w, W_w = Y[keep] * w[keep], W[keep] * w[keep, None]
    return np.array([_qreg_coef(y_w, W_w, float(t)) for t in taus])


def aai_covariances(
    Y: np.ndarray,
    Z: np.ndarray,
    D: np.ndarray,
    W: np.ndarray,
    X1: np.ndarray,
    pi: np.ndarray,
    kappa: np.ndarray,
    weights: np.ndarray,
    coef: np.ndarray,
    taus: np.ndarray,
) -> np.ndarray:
    """Sandwich covariance of the coefficients at each quantile.

    ``J^-1 E(psi psi') J^-1 / n``, ``J`` the kernel-weighted second moment of
    ``W`` at residual zero. With ``m = (tau - 1{U < 0}) W`` and ``w`` the
    projected weight, ``psi = w m + p (kappa - w)`` plus the influence of the
    logit that estimates ``pi``; ``p`` is the projection of ``1{w > 0} m`` on
    the regressors of the weight step, which carries its sampling error. (A
    weight step without functional form would give ``kappa m`` in place of the
    first two terms, the variance of the 2002 article.)
    """
    n = len(Y)
    score = X1 * (Z - pi)[:, None]
    info = (X1 * (pi * (1.0 - pi))[:, None]).T @ X1 / n
    if_logit = np.linalg.solve(info, score.T).T
    slope = -D * (1.0 - Z) * pi / (1.0 - pi) + (1.0 - D) * Z * (1.0 - pi) / pi
    w = np.maximum(weights, 0.0)
    out = []
    for b, tau in zip(coef, taus):
        u = Y - W @ b
        tiny = 1e-9 * max(1.0, float(np.abs(Y).max()))
        m = W * (tau - (u < -tiny))[:, None]
        p = np.empty_like(m)
        for arm in (0.0, 1.0):
            rows = D == arm
            H = np.column_stack([X1[rows], Y[rows]])
            active = m[rows] * (weights[rows] > 0)[:, None]
            p[rows] = H @ _lstsq(H, active, rcond=None)[0]
        G = (p * slope[:, None]).T @ X1 / n
        psi = w[:, None] * m + p * (kappa - weights)[:, None] + if_logit @ G.T
        out.append(_sandwich(psi, W, u, w))
    return np.array(out)


def ivqte_covariances(
    Y: np.ndarray,
    Z: np.ndarray,
    D: np.ndarray,
    W: np.ndarray,
    X1: np.ndarray,
    pi: np.ndarray,
    kappa: np.ndarray,
    weights: np.ndarray,
    coef: np.ndarray,
    taus: np.ndarray,
) -> np.ndarray:
    """The variance of Abadie, Angrist and Imbens (2002) as Stata ``ivqte,
    aai variance`` evaluates it.

    ``psi = kappa m + H(X) (Z - pi)``, ``H(X) = E(m dkappa/dpi | X)``, with
    ``H`` the least-squares fit on the covariates. The density in ``J`` has a
    biweight kernel of half-width ``sd(u) N^(-1/5)``. Everything runs over the
    ``N`` rows with a positive projected weight. The article leaves the kernel,
    the width and those rows open; they were read off ``e(V)`` for weights and
    scores chosen by us, where they reproduce it to 1e-14.
    """
    keep = weights > 0
    Y, Z, D, W, X1, pi = (a[keep] for a in (Y, Z, D, W, X1, pi))
    kappa, weights = kappa[keep], weights[keep]
    slope = -D * (1.0 - Z) / (1.0 - pi) ** 2 + (1.0 - D) * Z / pi**2
    tiny = 1e-9 * max(1.0, float(np.abs(Y).max()))
    out = []
    for b, tau in zip(coef, taus):
        u = Y - W @ b
        m = W * (tau - (u < -tiny))[:, None]
        H = X1 @ _lstsq(X1, m * slope[:, None], rcond=None)[0]
        psi = kappa[:, None] * m + H * (Z - pi)[:, None]
        h = float(np.std(u, ddof=1)) * len(u) ** -0.2
        k = 0.9375 * np.maximum(1.0 - (u / h) ** 2, 0.0) ** 2 / h
        J = np.linalg.inv((W * (weights * k)[:, None]).T @ W)
        out.append(J @ (psi.T @ psi) @ J.T)
    return np.array(out)


def _sandwich(
    psi: np.ndarray, W: np.ndarray, u: np.ndarray, w: np.ndarray
) -> np.ndarray:
    n = len(u)
    h = _bandwidth(u, w)
    k = np.exp(-0.5 * (u / h) ** 2) / (h * np.sqrt(2.0 * np.pi))
    J = np.linalg.inv((W * (w * k)[:, None]).T @ W / n)
    return np.asarray(J @ (psi.T @ psi / n) @ J.T / n)


def _bandwidth(u: np.ndarray, w: np.ndarray) -> float:
    """Silverman's rule on the weighted residuals (that of
    :func:`statspai.qte._core.kernel_density_at`)."""
    from ._core import weighted_quantile

    p = w / w.sum()
    sd = float(np.sqrt(p @ (u - p @ u) ** 2))
    q75, q25 = weighted_quantile(u, np.array([0.75, 0.25]), p)
    iqr = float(q75 - q25)
    scale = min(sd, iqr / 1.349) if iqr > 0 else sd
    return float(0.9 * scale * float(1.0 / np.sum(p**2)) ** (-0.2))


def aai_estimate(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    X1: np.ndarray,
    pi: np.ndarray,
    taus: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Point estimates on the rows given (already trimmed)."""
    kappa, projected = aai_weights(Y, D, Z, X1, pi)
    share = float(projected.mean())
    if share <= 0:
        raise IdentificationFailure(
            f"dist_iv: estimated complier share is {share:.4g} <= 0.",
            recovery_hint="Check the sign and the strength of the first stage.",
        )
    W = np.column_stack([D, X1])
    return {
        "kappa": kappa,
        "weights": projected,
        "W": W,
        "coef": aai_point(Y, W, projected, taus),
    }
