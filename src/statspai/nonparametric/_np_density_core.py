"""Product-kernel sums and bandwidth criteria of the density estimators.

Shared by ``sp.npdensity`` (joint density and probability of continuous and
categorical variables) and ``sp.npcdensity`` (conditional density). The
weights here are normalised: continuous kernels are divided by their
bandwidth and categorical kernels are probability functions, so the mean of
a product over the sample is the density estimate itself.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ._np_kernels import ContinuousKernel, DiscreteKernel, leave_one_out_products
from ._np_mixed import ProductKernel

__all__ = [
    "DensityKernel",
    "density_size",
    "joint_criterion",
    "ConditionalCriterion",
]

_PAIRS = 4_000_000  # elements of a pair matrix handled at once


def density_size(x: np.ndarray) -> float:
    """Order of magnitude of a density of the columns of ``x``, which is also
    that of its least-squares criterion."""
    return float(np.prod(1.0 / np.std(x, axis=0, ddof=1)))


class DensityKernel:
    """Some of the variables of a :class:`ProductKernel`.

    ``cont`` / ``disc`` are the columns of the continuous and of the
    categorical variables used, so that the response and the regressors of a
    conditional density share one bandwidth vector.
    """

    def __init__(
        self,
        kernel: ProductKernel,
        cont: Optional[Sequence[int]] = None,
        disc: Optional[Sequence[int]] = None,
    ) -> None:
        self.ck: ContinuousKernel = kernel.ck
        self.q_all = kernel.q
        self.cont = list(range(kernel.q)) if cont is None else list(cont)
        self.disc = list(range(len(kernel.dk))) if disc is None else list(disc)
        self.dk: List[DiscreteKernel] = [kernel.dk[j] for j in self.disc]
        #: positions of these variables in the bandwidth vector
        self.where = self.cont + [self.q_all + j for j in self.disc]

    def _factors(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        x: np.ndarray,
        c: np.ndarray,
        bw: np.ndarray,
        what: str,
        grad: bool,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Each variable's factor and its derivative in ``log h`` / ``lam``.

        ``what``: ``'pdf'``; ``'cdf'`` (integral up to the point; the point
        itself for unordered categories); ``'conv'`` (integral of the
        product of the kernels centred on the two points).
        """
        vals, ders = [], []
        for j in self.cont:
            h = float(bw[j])
            u = (x0[:, None, j] - x[None, :, j]) / h
            if what == "cdf":
                vals.append(self.ck.cdf(u))
                if grad:
                    ders.append(-u * self.ck(u))
                continue
            if what == "pdf":
                k = self.ck(u) / h
                dk = self.ck.deriv(u) if grad else None
            else:
                k = self.ck.conv(u) / h
                dk = self.ck.conv_deriv(u) if grad else None
            vals.append(k)
            if dk is not None:
                ders.append(-u * dk / h - k)
        for j, d in zip(self.disc, self.dk):
            lam = float(bw[self.q_all + j])
            ix = (c0[:, j][:, None], c[:, j][None, :])
            if what == "conv":
                T, dT = d.density_conv(lam)
            else:
                T, dT = d.density_table(lam), d.density_dtable(lam)
            if what == "cdf" and d.ordered:
                T, dT = _distribution(T, dT)
            vals.append(T[ix])
            if grad:
                ders.append(dT[ix])
        return vals, ders

    def weights(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        x: np.ndarray,
        c: np.ndarray,
        bw: np.ndarray,
        what: str = "pdf",
    ) -> np.ndarray:
        """``(m, n)`` matrix of products; its row means estimate the density
        (``'pdf'``) or the distribution function (``'cdf'``)."""
        vals, _ = self._factors(x0, c0, x, c, bw, what, False)
        if not vals:
            return np.ones((x0.shape[0], x.shape[0]))
        out = vals[0]
        for v in vals[1:]:
            out = out * v
        return out

    def weights_and_slopes(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        x: np.ndarray,
        c: np.ndarray,
        bw: np.ndarray,
        what: str = "pdf",
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        vals, ders = self._factors(x0, c0, x, c, bw, what, True)
        if not vals:
            return np.ones((x0.shape[0], x.shape[0])), []
        rest = leave_one_out_products(vals)
        return vals[0] * rest[0], [r * d for r, d in zip(rest, ders)]


def _distribution(T: np.ndarray, dT: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distribution function over the categories of the columns of ``T``,
    scaled to reach one at the last category, and its derivative."""
    s, ds = T.sum(axis=0), dT.sum(axis=0)
    F, dF = np.cumsum(T, axis=0), np.cumsum(dT, axis=0)
    if not np.all(s > 0):
        return np.full_like(F, np.nan), np.full_like(F, np.nan)
    return F / s, dF / s - F * ds / s**2


def _blocks(n: int, width: int) -> List[slice]:
    step = max(1, _PAIRS // max(width, 1))
    return [slice(i, min(n, i + step)) for i in range(0, n, step)]


def joint_criterion(
    dk: DensityKernel, x: np.ndarray, c: np.ndarray, rule: str
) -> Callable[[np.ndarray, bool], Tuple[float, np.ndarray]]:
    """``f(bw, grad) -> (value, gradient)``.

    ``'cv_ml'``: minus the mean log leave-one-out density. ``'cv_ls'``: the
    integrated squared density minus twice the mean leave-one-out density.
    """
    n = x.shape[0]
    k = len(dk.where)

    def ml(bw: np.ndarray, grad: bool) -> Tuple[float, np.ndarray]:
        total, slope = 0.0, np.zeros(k)
        for sl in _blocks(n, n):
            row = np.arange(sl.start, sl.stop)
            if grad:
                W, D = dk.weights_and_slopes(x[sl], c[sl], x, c, bw)
            else:
                W, D = dk.weights(x[sl], c[sl], x, c, bw), []
            own = W[np.arange(row.size), row]
            f = (W.sum(axis=1) - own) / (n - 1)
            if not np.all(f > 1e-300):
                return np.inf, np.full(k, np.nan)
            total -= float(np.sum(np.log(f)))
            for s, d in enumerate(D):
                df = (d.sum(axis=1) - d[np.arange(row.size), row]) / (n - 1)
                slope[s] -= float(np.sum(df / f))
        return total / n, slope / n

    def ls(bw: np.ndarray, grad: bool) -> Tuple[float, np.ndarray]:
        value, slope = 0.0, np.zeros(k)
        for what, scale in (("conv", 1.0 / n**2), ("pdf", -2.0 / (n * (n - 1.0)))):
            for sl in _blocks(n, n):
                row = np.arange(sl.start, sl.stop)
                diag = (np.arange(row.size), row)
                loo = what == "pdf"
                if grad:
                    W, D = dk.weights_and_slopes(x[sl], c[sl], x, c, bw, what)
                else:
                    W, D = dk.weights(x[sl], c[sl], x, c, bw, what), []
                value += scale * float(W.sum() - (W[diag].sum() if loo else 0.0))
                for s, d in enumerate(D):
                    slope[s] += scale * float(d.sum() - (d[diag].sum() if loo else 0))
        return value, slope

    return ml if rule == "cv_ml" else ls


class ConditionalCriterion:
    """Cross-validation criteria of ``f(y | x)`` and ``F(y | x)``.

    ``'cv_ml'``: minus the mean log of the leave-one-out conditional
    density. ``'cv_ls'``: the weighted integrated squared error criterion of
    Hall, Racine and Li, with the regressors at their sample values.
    ``'cv_cdf'``: the mean squared distance between the indicator ``Y_i <=
    Y_j``, ``j != i``, and the leave-one-out distribution function at ``(Y_j,
    X_i)``, the criterion of Li, Lin and Racine with the integral over the
    sample.

    ``square_loo=False`` keeps observation ``i`` in the squared term of
    ``'cv_ls'``. That is what np 0.70 computes; the criterion as published
    leaves it out of both terms.
    """

    def __init__(
        self,
        ky: DensityKernel,
        kx: DensityKernel,
        x: np.ndarray,
        c: np.ndarray,
        rule: str,
        square_loo: bool = True,
    ) -> None:
        self.square_loo = square_loo
        self.ky, self.kx, self.x, self.c, self.rule = ky, kx, x, c, rule
        self.n = x.shape[0]
        self.size = x.shape[1] + c.shape[1]
        if rule == "cv_cdf":
            # 1(Y_i <= Y_j), over all the response variables
            below = np.ones((self.n, self.n), dtype=bool)
            for j in ky.cont:
                below &= x[:, None, j] <= x[None, :, j]
            for j in ky.disc:
                below &= c[:, None, j] <= c[None, :, j]
            self.below = below.astype(float)

    def __call__(self, bw: np.ndarray, grad: bool) -> Tuple[float, np.ndarray]:
        args = (self.x, self.c, self.x, self.c, bw)
        bad = (np.inf, np.full(self.size, np.nan))
        A, dA = (
            self.kx.weights_and_slopes(*args)
            if grad
            else (
                self.kx.weights(*args),
                [],
            )
        )
        own = (A.copy(), [d.copy() for d in dA]) if not self.square_loo else None
        A = A.copy()
        np.fill_diagonal(A, 0.0)
        for d in dA:
            np.fill_diagonal(d, 0.0)
        s = A.sum(axis=1)
        if not np.all(s > 1e-300):
            return bad
        A /= s[:, None]
        # derivatives of the normalised weights
        dA = [d / s[:, None] - A * (d.sum(axis=1) / s)[:, None] for d in dA]
        if self.rule == "cv_cdf":
            return self._cdf(args, A, dA, grad)
        B, dB = (
            self.ky.weights_and_slopes(*args)
            if grad
            else (
                self.ky.weights(*args),
                [],
            )
        )
        f = np.einsum("ij,ij->i", A, B)
        slope = np.zeros(self.size)
        if self.rule == "cv_ml":
            if not np.all(f > 1e-300):
                return bad
            w = -1.0 / (self.n * f)
            value = -float(np.mean(np.log(f)))
        else:
            w = np.full(self.n, -2.0 / self.n)
            value = float(w @ f)
        for pos, d in zip(self.kx.where, dA):
            slope[pos] += float(w @ np.einsum("ij,ij->i", d, B))
        for pos, d in zip(self.ky.where, dB):
            slope[pos] += float(w @ np.einsum("ij,ij->i", A, d))
        if self.rule == "cv_ml":
            return value, slope
        C, dC = (
            self.ky.weights_and_slopes(*args, "conv")
            if grad
            else (
                self.ky.weights(*args, "conv"),
                [],
            )
        )
        if own is not None:
            A, dA = own
            s = A.sum(axis=1)
            A = A / s[:, None]
            dA = [d / s[:, None] - A * (d.sum(axis=1) / s)[:, None] for d in dA]
        AC = A @ C
        value += float(np.sum(AC * A)) / self.n
        for pos, d in zip(self.kx.where, dA):
            slope[pos] += 2.0 * float(np.sum(AC * d)) / self.n
        if dC:
            G = A.T @ A
            for pos, d in zip(self.ky.where, dC):
                slope[pos] += float(np.sum(G * d)) / self.n
        return value, slope

    def _cdf(
        self,
        args: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        A: np.ndarray,
        dA: List[np.ndarray],
        grad: bool,
    ) -> Tuple[float, np.ndarray]:
        """``sum_{i != j} (1(Y_i <= Y_j) - F_{-i}(Y_j | X_i))^2 / n^2``."""
        m = self.n**2
        G, dG = (
            self.ky.weights_and_slopes(*args, what="cdf")
            if grad
            else (
                self.ky.weights(*args, what="cdf"),
                [],
            )
        )
        E = A @ G.T - self.below  # (i, j)
        np.fill_diagonal(E, 0.0)
        value = float(np.sum(E * E)) / m
        slope = np.zeros(self.size)
        for pos, d in zip(self.kx.where, dA):
            slope[pos] = 2.0 * float(np.sum((E @ G) * d)) / m
        if dG:
            AE = A.T @ E  # (observation, point)
            for pos, d in zip(self.ky.where, dG):
                slope[pos] = 2.0 * float(np.sum(AE.T * d)) / m
        return value, slope
