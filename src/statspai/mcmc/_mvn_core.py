"""
Normal mixtures in several dimensions: the shared kernel.

``x_i | z_i = k ~ N(mu_k, Sigma_k)`` with the conjugate prior
``mu_k | Sigma_k ~ N(mubar, Sigma_k / a)``, ``Sigma_k ~ IW(nu, V)`` and
either Dirichlet weights or a Dirichlet process. The component parameters
integrate out, so the allocations move by a collapsed Gibbs sweep and the
parameters are drawn afterwards from their conditional posterior. Used by
``sp.bayes_mvn_mixture``, the heterogeneity distribution of
``sp.bayes_mixlogit`` and the error distribution of
``sp.bayes_ivreg(errors='dp')``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, special

_KERNEL: Dict[str, Any] = {}


def _refresh_py(
    S: np.ndarray, cnt: float, kappa0: float, nu0: float, L: np.ndarray
) -> Tuple[float, float, float]:
    """Cholesky factor of ``S`` in place and the constants of the
    predictive Student density of a component with ``cnt`` members."""
    p = S.shape[0]
    logdet = 0.0
    for a in range(p):
        for b in range(a + 1):
            t = S[a, b]
            for c in range(b):
                t -= L[a, c] * L[b, c]
            if a == b:
                L[a, a] = math.sqrt(t)
                logdet += 2.0 * math.log(L[a, a])
            else:
                L[a, b] = t / L[b, b]
    kappa = kappa0 + cnt
    df = nu0 + cnt - p + 1.0
    factor = (kappa + 1.0) / kappa
    const = (
        math.lgamma(0.5 * (df + p))
        - math.lgamma(0.5 * df)
        - 0.5 * p * math.log(math.pi * factor)
        - 0.5 * logdet
    )
    return const, 0.5 * (df + p), factor


def _reallocate(
    z: np.ndarray,
    x: np.ndarray,
    cnt: np.ndarray,
    mean: np.ndarray,
    S: np.ndarray,
    L: np.ndarray,
    con: np.ndarray,
    m0: np.ndarray,
    V0: np.ndarray,
    kappa0: float,
    nu0: float,
    weight: float,
    dp: bool,
    u: np.ndarray,
) -> None:
    """Reallocate every observation once, in place.

    The last slot of a process is working space: with ``cap - 1`` clusters
    no new one opens.
    """
    n, p = x.shape
    cap = cnt.shape[0]
    logw = np.empty(cap)
    r = np.empty(p)
    for i in range(n):
        c = z[i]
        cnt[c] -= 1.0
        if cnt[c] < 0.5:
            cnt[c] = 0.0
            for a in range(p):
                mean[c, a] = m0[a]
                for b in range(p):
                    S[c, a, b] = V0[a, b]
        else:
            kap = kappa0 + cnt[c]
            for a in range(p):
                r[a] = x[i, a] - mean[c, a]
            # mean without i, then the downdate of the scatter
            for a in range(p):
                mean[c, a] -= r[a] / kap
            f = (kap + 1.0) / kap
            lost = False
            for a in range(p):
                was = S[c, a, a]
                for b in range(p):
                    S[c, a, b] -= f * r[a] * r[b]
                lost = lost or S[c, a, a] < 1e-6 * was
            if lost:  # cancellation: rebuild from the remaining members
                kap = kappa0
                for a in range(p):
                    mean[c, a] = m0[a]
                    for b in range(p):
                        S[c, a, b] = V0[a, b]
                for j in range(n):
                    if z[j] == c and j != i:
                        for a in range(p):
                            r[a] = x[j, a] - mean[c, a]
                        for a in range(p):
                            mean[c, a] += r[a] / (kap + 1.0)
                            for b in range(p):
                                S[c, a, b] += kap / (kap + 1.0) * r[a] * r[b]
                        kap += 1.0
        con[c, 0], con[c, 1], con[c, 2] = _refresh_py(S[c], cnt[c], kappa0, nu0, L[c])
        occupied = 0
        for k in range(cap):
            if cnt[k] > 0.5:
                occupied += 1
        empty_seen = dp and occupied >= cap - 1
        top = -np.inf
        for k in range(cap):
            if cnt[k] < 0.5 and dp:
                if empty_seen:
                    logw[k] = -np.inf
                    continue
                empty_seen = True
                lw = math.log(weight)
            elif dp:
                lw = math.log(cnt[k])
            else:
                lw = math.log(cnt[k] + weight)
            q = 0.0
            for a in range(p):
                t = x[i, a] - mean[k, a]
                for b in range(a):
                    t -= L[k, a, b] * r[b]
                r[a] = t / L[k, a, a]
                q += r[a] * r[a]
            logw[k] = lw + con[k, 0] - con[k, 1] * math.log1p(q / con[k, 2])
            if logw[k] > top:
                top = logw[k]
        total = 0.0
        for k in range(cap):
            logw[k] = math.exp(logw[k] - top)
            total += logw[k]
        target = u[i] * total
        acc = 0.0
        new = -1
        for k in range(cap):
            acc += logw[k]
            if logw[k] > 0.0:
                new = k
                if target < acc:
                    break
        z[i] = new
        kap = kappa0 + cnt[new]
        for a in range(p):
            r[a] = x[i, a] - mean[new, a]
        f = kap / (kap + 1.0)
        for a in range(p):
            mean[new, a] += r[a] / (kap + 1.0)
            for b in range(p):
                S[new, a, b] += f * r[a] * r[b]
        cnt[new] += 1.0
        con[new, 0], con[new, 1], con[new, 2] = _refresh_py(
            S[new], cnt[new], kappa0, nu0, L[new]
        )


def _kernels() -> Tuple[Any, Any]:
    if "sweep" not in _KERNEL:
        from ..core._linked_njit import linked_njit

        k = linked_njit(_refresh_py, _reallocate)
        _KERNEL.update(refresh=k["_refresh_py"], sweep=k["_reallocate"])
    return _KERNEL["sweep"], _KERNEL["refresh"]


@dataclass
class HyperGrid:
    """Uniform priors, on grids, of the Dirichlet process' base measure
    ``G0``: ``a ~ U(a_lim)``, ``nu = p - 1 + exp(s)`` with ``s ~ U(nu_lim)``
    and ``V = nu v I`` with ``v ~ U(v_lim)``."""

    a_lim: Tuple[float, float] = (0.01, 10.0)
    nu_lim: Tuple[float, float] = (0.01, 3.0)
    v_lim: Tuple[float, float] = (0.1, 4.0)
    size: int = 100

    def grid(self, lim: Tuple[float, float]) -> np.ndarray:
        return np.linspace(lim[0], lim[1], self.size)


@dataclass
class NormalMixture:
    """State and conditional draws of a normal mixture of ``x`` (n x p)."""

    p: int
    cap: int
    dp: bool
    alpha: float
    m0: np.ndarray
    a: float
    nu: float
    V: np.ndarray
    alpha_prior: Optional[Tuple[float, float]] = None
    hyper: Optional[HyperGrid] = None
    z: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    cnt: np.ndarray = field(default_factory=lambda: np.zeros(0))
    capped: bool = False

    def start(self, x: np.ndarray, parts: int) -> None:
        """Split ``x`` into ``parts`` slices along its first principal
        axis; the last slot of a process stays empty (``_reallocate``)."""
        n = len(x)
        parts = max(1, min(parts, self.cap - 1 if self.dp else self.cap))
        dev = x - x.mean(axis=0)
        sd = dev.std(axis=0)
        dev = dev / np.where(sd > 0, sd, 1.0)
        axis = np.linalg.svd(dev, full_matrices=False)[2][0]
        order = np.argsort(dev @ axis, kind="stable")
        self.z = np.empty(n, np.int64)
        self.z[order] = np.arange(n) * parts // n
        self.cnt = np.bincount(self.z, minlength=self.cap).astype(float)

    def get_state(self) -> Dict[str, Any]:
        return {
            "z": self.z.copy(),
            "alpha": self.alpha,
            "a": self.a,
            "nu": self.nu,
            "V": self.V.copy(),
            "capped": self.capped,
        }

    def set_state(self, st: Dict[str, Any]) -> None:
        self.z = np.array(st["z"], dtype=np.int64)
        self.alpha, self.a, self.nu = st["alpha"], st["a"], st["nu"]
        self.V = np.array(st["V"], dtype=float)
        self.capped = bool(st["capped"])
        self.cnt = np.bincount(self.z, minlength=self.cap).astype(float)

    # ------------------------------------------------------------------
    def _moments(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mean and scale matrix of every slot, from the data."""
        mean = np.repeat(self.m0[None, :], self.cap, axis=0)
        S = np.repeat(self.V[None, :, :], self.cap, axis=0)
        for k in np.flatnonzero(self.cnt > 0.5):
            xk = x[self.z == k]
            nk, xbar = len(xk), xk.mean(axis=0)
            dev = xk - xbar
            gap = xbar - self.m0
            mean[k] = (self.a * self.m0 + nk * xbar) / (self.a + nk)
            S[k] += dev.T @ dev + self.a * nk / (self.a + nk) * np.outer(gap, gap)
        return mean, S

    def sweep(self, rng: np.random.Generator, x: np.ndarray) -> None:
        """Allocations given ``x``, the component parameters integrated out."""
        if self.cap == 1:
            return
        run, refresh = _kernels()
        x = np.ascontiguousarray(x, dtype=float)
        mean, S = self._moments(x)
        L = np.zeros_like(S)
        con = np.empty((self.cap, 3))
        for k in range(self.cap):
            con[k] = refresh(S[k], self.cnt[k], self.a, self.nu, L[k])
        run(
            self.z,
            x,
            self.cnt,
            mean,
            S,
            L,
            con,
            self.m0,
            self.V,
            float(self.a),
            float(self.nu),
            float(self.alpha),
            self.dp,
            rng.random(len(x)),
        )
        if self.dp and self.occupied >= self.cap - 1:
            self.capped = True

    @property
    def occupied(self) -> int:
        return int((self.cnt > 0.5).sum())

    def components(
        self, rng: np.random.Generator, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Means and covariances of the slots given the allocations. A
        Dirichlet process only fills the occupied slots (the others are
        NaN); a finite mixture draws its empty components from the prior."""
        mean, S = self._moments(x)
        mu = np.full((self.cap, self.p), np.nan)
        Sigma = np.full((self.cap, self.p, self.p), np.nan)
        for k in range(self.cap):
            if self.dp and self.cnt[k] < 0.5:
                continue
            mu[k], Sigma[k] = rniw(
                rng, mean[k], self.a + self.cnt[k], self.nu + self.cnt[k], S[k]
            )
        return mu, Sigma

    def update_hyper(
        self, rng: np.random.Generator, mu: np.ndarray, Sigma: np.ndarray
    ) -> None:
        """Concentration and base-measure parameters of the process."""
        if not self.dp:
            return
        occ = self.occupied
        if self.alpha_prior is not None:
            # Escobar and West's auxiliary variable
            shape, rate = self.alpha_prior
            n = float(self.cnt.sum())
            eta = rng.beta(self.alpha + 1.0, n)
            rate = rate - np.log(eta)
            odds = (shape + occ - 1.0) / (n * rate)
            bump = float(rng.random() < odds / (1.0 + odds))
            self.alpha = float(rng.gamma(shape + occ - 1.0 + bump) / rate)
        if self.hyper is None:
            return
        h, p = self.hyper, self.p
        use = np.flatnonzero(self.cnt > 0.5)
        Si = np.linalg.inv(Sigma[use])
        dev = mu[use] - self.m0
        quad = float(np.einsum("ka,kab,kb->", dev, Si, dev))
        trace = float(np.einsum("kaa->", Si))
        logdet = float(np.linalg.slogdet(Sigma[use])[1].sum())
        grid = h.grid(h.a_lim)
        self.a = _pick(rng, grid, 0.5 * p * occ * np.log(grid) - 0.5 * grid * quad)
        # v given nu, then nu given v
        v = h.grid(h.v_lim)
        nu = self.nu
        v_new = _pick(rng, v, 0.5 * nu * p * occ * np.log(v) - 0.5 * nu * v * trace)
        s = h.grid(h.nu_lim)
        nus = p - 1.0 + np.exp(s)
        logp = (
            occ
            * (
                0.5 * nus * p * np.log(nus * v_new / 2.0)
                - special.multigammaln(0.5 * nus, p)
            )
            - 0.5 * nus * logdet
            - 0.5 * nus * v_new * trace
        )
        self.nu = _pick(rng, nus, logp)
        self.V = self.nu * v_new * np.eye(p)

    def distribution(
        self, rng: np.random.Generator, mu: np.ndarray, Sigma: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Weights, means and covariances of one draw of the mixing
        distribution. For a process the mass outside the occupied clusters
        is broken into further atoms until 0.1% of the total is left."""
        if not self.dp:
            w = rng.dirichlet(self.cnt + self.alpha) if self.cap > 1 else np.ones(1)
            return w, mu, Sigma
        use = np.flatnonzero(self.cnt > 0.5)
        w = rng.dirichlet(np.r_[self.cnt[use], self.alpha])
        left = float(w[-1])
        ws: List[float] = list(w[:-1])
        extra = []
        while left > 0.0:
            take = left * rng.beta(1.0, self.alpha) if left > 1e-3 else left
            extra.append(rniw(rng, self.m0, self.a, self.nu, self.V))
            ws.append(take)
            left -= take
            if len(extra) > 500:  # pragma: no cover - alpha beyond reason
                ws[-1] += left
                break
        means = np.concatenate([mu[use], np.array([e[0] for e in extra])])
        covs = np.concatenate([Sigma[use], np.array([e[1] for e in extra])])
        return np.array(ws), means, covs

    def moments(
        self,
        mu: np.ndarray,
        Sigma: np.ndarray,
        dist: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the mixture. Those of a process are taken
        over the occupied clusters at their shares: the mass outside them
        is of order ``alpha / n``, but a base measure with few degrees of
        freedom gives it covariances without a finite mean."""
        if not self.dp:
            return mixture_moments(*dist)
        use = np.flatnonzero(self.cnt > 0.5)
        return mixture_moments(self.cnt[use] / self.cnt.sum(), mu[use], Sigma[use])


def _pick(rng: np.random.Generator, grid: np.ndarray, logp: np.ndarray) -> float:
    prob = np.exp(logp - logp.max())
    return float(rng.choice(grid, p=prob / prob.sum()))


def rniw(
    rng: np.random.Generator, m: np.ndarray, kappa: float, df: float, scale: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """One draw from the normal inverse-Wishart distribution."""
    p = len(m)
    L = linalg.cholesky(scale, lower=True, check_finite=False)
    # A A' ~ W(df, I); Sigma = L (A A')^-1 L'
    A = np.zeros((p, p))
    low = np.tril_indices(p, -1)
    A[low] = rng.standard_normal(len(low[0]))
    A[np.diag_indices(p)] = np.sqrt(rng.chisquare(df - np.arange(p)))
    root = linalg.solve_triangular(A, L.T, lower=True, check_finite=False).T
    Sigma = root @ root.T
    return m + root @ rng.standard_normal(p) / np.sqrt(kappa), Sigma


def mixture_moments(
    w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a normal mixture."""
    mean = w @ mu
    dev = mu - mean
    cov = np.einsum("k,kab->ab", w, Sigma) + (dev * w[:, None]).T @ dev
    return mean, cov


class MixtureDraws:
    """Draws of a mixing distribution, stored with a variable number of
    components per draw."""

    def __init__(self, p: int) -> None:
        self.p = p
        self._w: List[np.ndarray] = []
        self._mu: List[np.ndarray] = []
        self._S: List[np.ndarray] = []

    def add(self, w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> None:
        self._w.append(np.asarray(w, np.float64))
        self._mu.append(np.asarray(mu, np.float32))
        self._S.append(np.asarray(Sigma, np.float32))

    def __len__(self) -> int:
        return len(self._w)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._w[i], self._mu[i].astype(float), self._S[i].astype(float)

    def rows(self, start: int, stop: int) -> "MixtureDraws":
        out = MixtureDraws(self.p)
        out._w = self._w[start:stop]
        out._mu = self._mu[start:stop]
        out._S = self._S[start:stop]
        return out

    def joined(self, other: "MixtureDraws") -> "MixtureDraws":
        out = MixtureDraws(self.p)
        out._w = self._w + other._w
        out._mu = self._mu + other._mu
        out._S = self._S + other._S
        return out

    def logpdf(self, i: int, pts: np.ndarray, dims: List[int]) -> np.ndarray:
        """Log density of draw ``i`` at ``pts`` (m x len(dims))."""
        w, mu, S = self[i]
        keep = w > 1e-12
        w, mu, S = w[keep], mu[keep][:, dims], S[keep][:, dims][:, :, dims]
        L = np.linalg.cholesky(S)
        dev = pts[None, :, :] - mu[:, None, :]
        sol = np.linalg.solve(L, np.swapaxes(dev, 1, 2))
        logdet = np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
        lp = (
            np.log(w)[:, None]
            - 0.5 * (sol**2).sum(axis=1)
            - logdet[:, None]
            - 0.5 * len(dims) * np.log(2.0 * np.pi)
        )
        return np.asarray(special.logsumexp(lp, axis=0))

    def sample(self, rng: np.random.Generator, i: int, size: int) -> np.ndarray:
        w, mu, S = self[i]
        k = rng.choice(len(w), size=size, p=w / w.sum())
        L = np.linalg.cholesky(S)
        return np.asarray(
            mu[k] + np.einsum("nab,nb->na", L[k], rng.standard_normal((size, self.p)))
        )


def partition_summary(
    allocations: np.ndarray, order: np.ndarray, max_draws: int = 1000
) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior similarity matrix and the sampled partition closest to it
    in squared error; clusters are numbered by their mean of ``order``."""
    take = np.linspace(0, len(allocations) - 1, min(len(allocations), max_draws))
    zs = allocations[take.astype(int)]
    n = zs.shape[1]
    sim = np.zeros((n, n), dtype=np.float32)
    for zz in zs:
        sim += zz[:, None] == zz[None, :]
    sim /= len(zs)
    cand = zs[:: max(1, len(zs) // 200)]
    loss = [float((((zz[:, None] == zz[None, :]) - sim) ** 2).sum()) for zz in cand]
    best = cand[int(np.argmin(loss))]
    _, lab = np.unique(best, return_inverse=True)
    means = np.bincount(lab, weights=order) / np.bincount(lab)
    rank = np.empty(len(means), dtype=int)
    rank[np.argsort(means)] = np.arange(len(means))
    return sim, rank[lab] + 1


__all__ = [
    "HyperGrid",
    "MixtureDraws",
    "NormalMixture",
    "mixture_moments",
    "partition_summary",
    "rniw",
]
