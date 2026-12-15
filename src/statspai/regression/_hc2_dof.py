"""HC2 variance with Bell-McCaffrey degrees of freedom under weights.

Stata ``regress [aw=w], vce(hc2, dfadjust)`` and ``[pw=w]``. Without weights
``sp.regress`` takes the general CR2 route (every row its own cluster).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..exceptions import NumericalInstability

__all__ = ["weighted_hc2_dof"]


def weighted_hc2_dof(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    counts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""HC2 covariance and per-coefficient degrees of freedom.

    Parameters
    ----------
    X, y : ndarray
        The design and the outcome, not scaled by the weights.
    weights : ndarray
        Weights on any scale. The covariance does not depend on the scale.
    counts : ndarray, optional
        The weights as the degrees of freedom read them; default
        ``weights``. See Notes.

    Returns
    -------
    (V, dof)

    Notes
    -----
    With ``M = (X'WX)^{-1}``, ``q_ij = x_i' M x_j`` and leverages
    ``h_i = w_i q_ii``, HC2 is ``M [sum_i w_i^2 e_i^2 x_i x_i' / (1 - h_i)] M``.

    Bell and McCaffrey take the mean and variance of that quadratic form
    under independent homoskedastic errors. Stata evaluates both as if row
    ``i`` stood for ``c_i`` identical observations: with
    ``d_i = c_i m_i^2 / (1 - h_i)``, ``m_i`` the coefficient's element of
    ``M x_i``,

    .. math::

        \mathrm{dof} = \frac{\bigl(\sum_i c_i d_i (1 - q_{ii})\bigr)^2}
        {\sum_i c_i d_i^2 [(1 - q_{ii})^2 - q_{ii}^2]
         + \sum_{i,j} c_i c_j d_i d_j q_{ij}^2} .

    For whole-number frequencies this is the number of the expanded data.
    For other weights it depends on their scale: ``[aw=]`` normalises the
    weights to sum to ``N`` first, ``[pw=]`` does not. The formula was
    found by matching Stata 18's output on both, to 1e-12
    (``tests/reference_parity/test_linear_engine_stata_parity.py``).
    """
    w = np.asarray(weights, dtype=float).ravel()
    c = w if counts is None else np.asarray(counts, dtype=float).ravel()
    root = np.sqrt(w)
    Q, R = np.linalg.qr(X * root[:, None])
    coef = np.linalg.solve(R, Q.T @ (y * root))
    resid = y - X @ coef
    h = np.einsum("ij,ij->i", Q, Q)
    if np.any(h >= 1.0 - 1e-10):
        raise NumericalInstability(
            "regress: HC2 is not defined when a row has leverage 1 (its "
            "regressor is nonzero for that row only).",
            recovery_hint="Drop the row or the regressor, or use robust='hc1'.",
            diagnostics={"max_leverage": float(h.max())},
        )
    R_inv = np.linalg.inv(R)
    lean = (Q * root[:, None]) @ R_inv.T  # w_i (M x_i)'
    score = lean * (resid / np.sqrt(1.0 - h))[:, None]
    V = score.T @ score

    # the same pieces on the scale the degrees of freedom read
    ratio = float(c.sum() / w.sum())
    q = h / w / ratio
    Xq = X @ R_inv / np.sqrt(ratio)  # q_ij = Xq_i . Xq_j
    m = lean / w[:, None] / ratio
    dof = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        d = c * m[:, j] ** 2 / (1.0 - h)
        u = c * d
        S = Xq.T @ (Xq * u[:, None])
        mean = float(np.sum(u * (1.0 - q)))
        spread = float(np.sum(u * d * ((1.0 - q) ** 2 - q**2)) + np.sum(S * S))
        dof[j] = mean * mean / spread
    return V, dof
