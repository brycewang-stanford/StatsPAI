"""
Kenward-Roger small-sample inference for ``sp.mixed(dfmethod="kroger")``.

Kenward and Roger (1997) replace the plug-in covariance of the REML
fixed effects ``Phi = (X' Sigma^{-1} X)^{-1}`` by

    Phi_A = Phi + 2 Phi { sum_ij W_ij (Q_ij - P_i Phi P_j - R_ij / 4) } Phi

and refer the Wald statistic of ``L' beta = 0`` (``l`` rows) to an
``F(l, m)`` distribution after scaling by ``lambda``, with

    P_i  = X' d(Sigma^{-1})/d psi_i X = -X' Sigma^{-1} Sigma_i Sigma^{-1} X
    Q_ij = X' Sigma^{-1} Sigma_i Sigma^{-1} Sigma_j Sigma^{-1} X
    R_ij = X' Sigma^{-1} Sigma_ij Sigma^{-1} X

``Sigma_i = d Sigma / d psi_i`` for the variance parameters ``psi`` on
their natural scale (variances, covariances, residual correlation
parameters) and ``W`` the inverse of the expected REML information
``I_ij = tr(P Sigma_i P Sigma_j) / 2``, ``P = Sigma^{-1} - Sigma^{-1} X
Phi X' Sigma^{-1}``.  For a single coefficient the scale is one and the
denominator degrees of freedom equal ``2 / A`` with ``A = sum_ij W_ij
a_i a_j``, ``a_i = l' Phi P_i Phi l / (l' Phi l)``.

``Sigma`` is block diagonal over the connected components of the data
(observations linked by a shared random-effect level or residual
block); every quantity is a sum over components, each handled with
dense matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility

__all__ = ["KRComponent", "KRAdjustment", "kenward_roger", "kr_wald"]

#: Largest component (rows) that is handled with dense matrices.
KR_MAX_COMPONENT = 6000


@dataclass
class KRComponent:
    """One diagonal block of ``Sigma`` with its parameter derivatives."""

    X: np.ndarray  # (n_c, p)
    Sigma: np.ndarray  # (n_c, n_c)
    dSigma: List[np.ndarray]  # r matrices (n_c, n_c)
    #: second derivatives, (i, j) -> matrix, only the nonzero pairs
    d2Sigma: dict


@dataclass
class KRAdjustment:
    Phi: np.ndarray  # unadjusted covariance of beta
    PhiA: np.ndarray  # Kenward-Roger adjusted covariance
    P: List[np.ndarray]
    W: np.ndarray  # covariance of the variance parameters (inverse expected info)
    df: np.ndarray  # per-coefficient denominator degrees of freedom


def kenward_roger(components: Sequence[KRComponent]) -> KRAdjustment:
    """Adjusted covariance and per-coefficient degrees of freedom."""
    if not components:
        raise MethodIncompatibility("kenward_roger: no data components")
    p = components[0].X.shape[1]
    r = len(components[0].dSigma)
    XtSX = np.zeros((p, p))
    P = [np.zeros((p, p)) for _ in range(r)]
    Q = [[np.zeros((p, p)) for _ in range(r)] for _ in range(r)]
    R = [[np.zeros((p, p)) for _ in range(r)] for _ in range(r)]
    tr_SS = np.zeros((r, r))
    for comp in components:
        Sinv = np.linalg.inv(comp.Sigma)
        Sinv = 0.5 * (Sinv + Sinv.T)
        Y = Sinv @ comp.X  # Sigma^{-1} X
        XtSX += comp.X.T @ Y
        A = [Sinv @ D for D in comp.dSigma]  # Sigma^{-1} Sigma_i
        U = [D @ Y for D in comp.dSigma]  # Sigma_i Sigma^{-1} X
        for i in range(r):
            P[i] -= Y.T @ U[i]
            SU_i = Sinv @ U[i]
            for j in range(i, r):
                Qij = U[j].T @ SU_i  # X'S^-1 S_j S^-1 S_i S^-1 X
                Q[j][i] += Qij
                if j != i:
                    Q[i][j] += Qij.T
                t = float(np.sum(A[i] * A[j].T))
                tr_SS[i, j] += t
                if j != i:
                    tr_SS[j, i] += t
        for (i, j), D2 in comp.d2Sigma.items():
            Rij = Y.T @ D2 @ Y
            R[i][j] += Rij
            if i != j:
                R[j][i] += Rij
    Phi = np.linalg.inv(XtSX)
    Phi = 0.5 * (Phi + Phi.T)
    info = np.zeros((r, r))
    for i in range(r):
        for j in range(r):
            info[i, j] = 0.5 * (
                tr_SS[i, j]
                - 2.0 * float(np.trace(Phi @ Q[i][j]))
                + float(np.trace(Phi @ P[i] @ Phi @ P[j]))
            )
    W = np.linalg.inv(info)
    W = 0.5 * (W + W.T)
    middle = np.zeros((p, p))
    for i in range(r):
        for j in range(r):
            middle += W[i, j] * (Q[i][j] - P[i] @ Phi @ P[j] - 0.25 * R[i][j])
    PhiA = Phi + 2.0 * Phi @ middle @ Phi
    PhiA = 0.5 * (PhiA + PhiA.T)
    df = np.empty(p)
    for k in range(p):
        L = np.zeros((1, p))
        L[0, k] = 1.0
        df[k] = kr_wald(L, np.zeros(p), Phi, PhiA, P, W)[2]
    return KRAdjustment(Phi=Phi, PhiA=PhiA, P=P, W=W, df=df)


def kr_wald(
    L: np.ndarray,
    beta: np.ndarray,
    Phi: np.ndarray,
    PhiA: np.ndarray,
    P: Sequence[np.ndarray],
    W: np.ndarray,
) -> Tuple[float, int, float, float]:
    """Kenward-Roger F test of ``L beta = 0``.

    Returns ``(F, numerator df, denominator df, scale lambda)``; ``F`` is
    already multiplied by ``lambda``.
    """
    L = np.atleast_2d(np.asarray(L, dtype=float))
    ell = int(_matrix_rank(L))
    Lb = L @ beta
    F_raw = float(Lb @ np.linalg.solve(L @ PhiA @ L.T, Lb)) / ell
    Theta = L.T @ np.linalg.solve(L @ Phi @ L.T, L)
    r = len(P)
    M = [Theta @ Phi @ P[i] @ Phi for i in range(r)]
    tr = np.array([float(np.trace(Mi)) for Mi in M])
    A1 = float(tr @ W @ tr)
    A2 = 0.0
    for i in range(r):
        for j in range(r):
            A2 += W[i, j] * float(np.sum(M[i] * M[j].T))
    B = (A1 + 6.0 * A2) / (2.0 * ell)
    g = ((ell + 1.0) * A1 - (ell + 4.0) * A2) / ((ell + 2.0) * A2)
    den = 3.0 * ell + 2.0 * (1.0 - g)
    c1, c2, c3 = g / den, (ell - g) / den, (ell + 2.0 - g) / den
    E = 1.0 / (1.0 - A2 / ell)
    V = (2.0 / ell) * (1.0 + c1 * B) / ((1.0 - c2 * B) ** 2 * (1.0 - c3 * B))
    rho = V / (2.0 * E**2)
    m = 4.0 + (ell + 2.0) / (ell * rho - 1.0)
    lam = m / (E * (m - 2.0))
    return lam * F_raw, ell, float(m), float(lam)
