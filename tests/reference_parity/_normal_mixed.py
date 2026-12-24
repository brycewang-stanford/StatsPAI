"""The marginal normal likelihood of a linear mixed model, written out.

Dense covariance matrices, one per group, from the reference's own working
parameters (``lnsig_e``, ``atanh`` correlations, ...). Every operation takes
complex numbers, so ``_exact_derivs`` gives its derivatives to rounding: the
arbiter when two programs' optimisers end 1e-6 apart.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


class Model:
    """``cov(v, pack)`` returns the stacked group covariances; ``pack`` maps a
    column to its (groups, rows) array, padded with zeros."""

    def __init__(self, d: pd.DataFrame, y: str, group: str, cov: Callable, reml=False):
        code, _ = pd.factorize(d[group], sort=True)
        pos = pd.Series(code).groupby(code).cumcount().to_numpy()
        shape = (code.max() + 1, pos.max() + 1)

        def pack(column):
            out = np.zeros(shape)
            out[code, pos] = np.asarray(column, dtype=float)
            return out

        self.pack = {c: pack(d[c]) for c in d.columns}
        self.on = pack(np.ones(len(d)))
        self.X = np.stack([self.on, self.pack["x"], self.pack["t"]], axis=-1)
        self.y, self.n, self.reml, self.cov = self.pack[y], len(d), reml, cov

    def parts(self, v):
        """Inverse covariances and log determinants, padding taken out."""
        mask = self.on[:, :, None] * self.on[:, None, :]
        V = self.cov(v, self.pack) * mask
        i = np.arange(V.shape[1])
        V[:, i, i] += 1.0 - self.on
        return np.linalg.inv(V), np.log(np.linalg.det(V))

    def beta(self, v):
        Vi, _ = self.parts(v)
        A = np.einsum("gij,gik,gkl->jl", self.X, Vi, self.X)
        b = np.einsum("gij,gik,gk->j", self.X, Vi, self.y)
        return np.linalg.solve(A, b), A

    def terms(self, theta):
        """Group log-likelihoods at ``(beta, v)``."""
        Vi, logdet = self.parts(theta[3:])
        e = self.y - self.X @ theta[:3]
        quad = np.einsum("gi,gij,gj->g", e, Vi, e)
        return -0.5 * (self.on.sum(1) * np.log(2 * np.pi) + logdet + quad)

    def profile(self, v):
        """The (restricted) log-likelihood with the coefficients at their GLS
        value."""
        b, A = self.beta(v)
        out = self.terms(np.r_[b, v]).sum()
        if self.reml:
            out = out + 1.5 * np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(A))
        return out


def lag(pack):
    return np.abs(pack["t"][:, :, None] - pack["t"][:, None, :]).astype(int)


def ar(phi, lags):
    """Autocorrelations of an AR(p), p <= 3, from the Yule-Walker equations."""
    a, b, c = (list(phi) + [0.0, 0.0])[:3]
    A = np.array([[1 - b, -c], [-a - c, 1]])
    r = [1.0, *np.linalg.solve(A, np.array([a, b]))]
    for k in range(3, int(lags.max()) + 1):
        r.append(a * r[k - 1] + b * r[k - 2] + c * r[k - 3])
    return np.array(r)[lags]
