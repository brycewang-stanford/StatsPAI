"""Tsay's t copula with time-varying angles (``MTS::mtCopula``), one of the
copulas of :func:`statspai.mgarch`.

The correlation matrix is ``R_t = X_t' X_t`` with ``X_t`` upper triangular
with unit columns, written in angles (the spherical form of its columns).
The angles follow ``theta_t = (1 - a - b) theta_0 + b theta_{t-1} + a
phi_{t-1}`` with ``phi_{t-1}`` the angles of the sample correlation of the
last ``window`` standardised residuals, so ``R_t`` is a correlation matrix
whatever the angles are. The copula density takes the standardised
residuals themselves as scaled t variates with the copula's degrees of
freedom (no probability transform), as in Tsay's book.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from . import _mgarch_core as _mc
from ._mgarch_models import ll_terms


def upper_index(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Row and column (column > row) of each angle, row by row."""
    ii, jj = np.triu_indices(k, 1)
    return ii, jj


def angles_of(R: np.ndarray) -> np.ndarray:
    """Angles of the Cholesky factor of a correlation matrix."""
    X = np.linalg.cholesky(R).T
    k = X.shape[0]
    out = []
    X = X.copy()
    for i in range(k - 1):
        th = np.arccos(np.clip(X[i, i + 1 :], -1.0, 1.0))
        out.append(th)
        X[i + 1 :, i + 1 :] /= np.sin(th)
    res: np.ndarray = np.concatenate(out)
    return res


def factor_of(theta: np.ndarray, k: int) -> np.ndarray:
    """Upper triangular factors ``X_t`` (T x k x k) of angles (T x m)."""
    T = theta.shape[0]
    ii, jj = upper_index(k)
    X = np.zeros((T, k, k))
    rest = np.ones((T, k))
    for pos in range(ii.size):
        i, j = ii[pos], jj[pos]
        X[:, i, j] = np.cos(theta[:, pos]) * rest[:, j]
        rest[:, j] = rest[:, j] * np.sin(theta[:, pos])
    for j in range(k):
        X[:, j, j] = rest[:, j]
    return X


class AngleCopula:
    """Second-step likelihood; ``theta = (a, b, nu, theta_0)``. The first
    ``window`` dates have the constant correlation ``R(theta_0)`` and do
    not enter the likelihood."""

    def __init__(self, z: np.ndarray, window: int) -> None:
        self.state = self.z = np.ascontiguousarray(z)
        self.T, self.k = z.shape
        self.window = window
        self.kind, self.dist = "angles", "t"
        ii, jj = upper_index(self.k)
        self.n_ang = ii.size
        self.names = ["a", "b", "nu"] + [
            f"theta0[{i + 1},{j + 1}]" for i, j in zip(ii, jj)
        ]
        self.bounds: List[Any] = [(1e-8, 0.9999)] * 2 + [(2.01, 1e4)]
        self.bounds += [(1e-3, np.pi - 1e-3)] * self.n_ang
        self.scale = np.ones(len(self.names))
        Psi = _mc.kernel(_mc._local_corr_loop)(
            self.z, window, window, np.corrcoef(self.z, rowvar=False)
        )
        self.phi = np.array([angles_of(P) for P in Psi[window:]])

    def angle_path(self, theta: np.ndarray) -> np.ndarray:
        """``theta_t`` for dates 1 .. T + 1."""
        from scipy.signal import lfilter

        a, b, th0 = theta[0], theta[1], theta[3:]
        drive = (1.0 - a - b) * th0 + a * self.phi
        zi = (b * th0)[None, :]
        tail, _ = lfilter([1.0], [1.0, -b], drive, axis=0, zi=zi)
        out: np.ndarray = np.vstack([np.tile(th0, (self.window, 1)), tail])
        return out

    def correlations(self, theta: np.ndarray) -> np.ndarray:
        X = factor_of(self.angle_path(theta), self.k)
        out: np.ndarray = np.einsum("tmi,tmj->tij", X, X)
        return out

    def terms(self, theta: np.ndarray) -> np.ndarray:
        from . import _garch_dists as _gd

        theta = np.asarray(theta, float)
        X = factor_of(self.angle_path(theta)[:-1], self.k)
        diag = np.abs(np.einsum("tii->ti", X))
        nu = float(theta[2])
        u = np.empty((self.T, self.k))
        with np.errstate(all="ignore"):
            for j in range(self.k):
                u[:, j] = (
                    self.z[:, j] - np.einsum("ti,ti->t", X[:, :j, j], u[:, :j])
                ) / X[:, j, j]
            joint = ll_terms(
                2.0 * np.log(diag).sum(axis=1), np.sum(u * u, axis=1), self.k, nu
            )
            ll = joint - _gd.log_density(self.z, "t", (nu,)).sum(axis=1)
        ll[: self.window] = 0.0
        out: np.ndarray = ll
        return out

    def feasible(self, theta: np.ndarray) -> bool:
        return bool(theta[0] + theta[1] < 1.0 and theta[2] > 2.0)

    def starts(self) -> List[np.ndarray]:
        th0 = angles_of(np.corrcoef(self.z, rowvar=False))
        grid = ((0.04, 0.8), (0.02, 0.95), (0.1, 0.6))
        return [np.concatenate([[a, b, 8.0], th0]) for a, b in grid]

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        return theta
