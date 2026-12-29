"""Expected-information covariances for the full-information spatial ML fits.

``sp.sdem`` / ``sp.gns`` / ``sp.sac`` report the observed information by
default (Stata ``spregress, ml``). With ``vce="eim"`` they report the inverse
of the expected information evaluated at the estimates instead, the
asymptotic covariance R ``spatialreg`` prints:

* error models (``lag=False``; ``errorsarlm``, ``Durbin = TRUE`` for SDEM),
  where ``lambda`` is information-orthogonal to the regression coefficients;
* lag + error models (``lag=True``; ``sacsarlm``, ``Durbin = TRUE`` for GNS),
  with the ``rho``-``lambda`` and ``rho``-coefficient cross terms.

Both return the covariance in the parameter order ``(g, [rho], lambda,
sigma2)`` used by :func:`statspai.spatial.models._fiml._fit`.
"""

from __future__ import annotations

import numpy as np

from ...core._reframe import reframe
from ...exceptions import NumericalInstability

__all__ = ["eim_vcov"]


def eim_vcov(
    Z: np.ndarray,
    Wd: np.ndarray,
    g: np.ndarray,
    rho: float,
    lam: float,
    s2: float,
    lag: bool,
) -> np.ndarray:
    """Inverse expected information in ``(g, [rho], lambda, sigma2)``.

    With ``A = I - rho W``, ``B = I - lambda W``, ``G_A = W A^{-1}`` and
    ``G_B = W B^{-1}`` (``rho = 0`` without the lag), the blocks are those of
    ``spatialreg::sacsarlm`` / ``errorsarlm`` (``method = "eigen"``)::

        I_gg = (B Z)'(B Z) / s2
        I_ll = tr(G_B G_B) + tr(G_B' G_B)          I_ls = tr(G_B) / s2
        I_rr = tr(G_A G_A) + tr(H' H) + |B G_A Z g|^2 / s2
        I_rg = (B Z)' B G_A Z g / s2               I_rs = tr(G_A) / s2
        I_rl = tr(G_B' H) + tr(W G_A B^{-1})       I_ss = n / (2 s2^2)

    where ``H = B G_A B^{-1}``; ``I_lg = 0``.
    """
    n, k = Z.shape
    frame = reframe(Z, intercept="find")
    Zg, Z = Z @ g, frame.Z
    eye = np.eye(n)
    B = eye - lam * Wd
    Binv = np.linalg.inv(B)
    GB = Wd @ Binv
    BZ = B @ Z
    m = k + int(lag) + 2
    il, i_s = m - 2, m - 1
    info = np.zeros((m, m))
    info[:k, :k] = BZ.T @ BZ / s2
    info[il, il] = np.trace(GB @ GB) + float(np.sum(GB * GB))
    info[il, i_s] = info[i_s, il] = np.trace(GB) / s2
    info[i_s, i_s] = n / (2.0 * s2**2)
    if lag:
        ir = k
        GA = Wd @ np.linalg.inv(eye - rho * Wd)
        H = B @ GA @ Binv
        BGAZg = B @ (GA @ Zg)
        info[ir, ir] = (
            np.trace(GA @ GA) + float(np.sum(H * H)) + float(BGAZg @ BGAZg) / s2
        )
        info[:k, ir] = info[ir, :k] = BZ.T @ BGAZg / s2
        info[ir, i_s] = info[i_s, ir] = np.trace(GA) / s2
        info[ir, il] = info[il, ir] = float(np.sum(GB * H)) + np.trace(Wd @ GA @ Binv)
    try:
        return frame.vcov(np.linalg.inv(info))
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            "spatial ML: the expected information is singular.",
            recovery_hint="Use vce='oim', or drop collinear regressors.",
        ) from exc
