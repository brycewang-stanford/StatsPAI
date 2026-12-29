"""Integrated nested Laplace approximation of a latent Gaussian model.

Rue, Martino and Chopin (2009). The posterior of the hyperparameters is
approximated by the Laplace method applied to the latent field,
``p(theta | y) ~ p(y, x, theta) / q(x | theta, y)`` at the mode of ``x``; it
is explored on a grid (or a central composite design) in coordinates scaled
by the curvature at its mode, and the marginal of every latent variable is
the mixture over those points of an approximation of
``p(x_j | theta, y)``. Three approximations of the latter are available:

``gaussian``
    the marginal of the Gaussian approximation of the field;
``simplified``
    the same with the first-order corrections of its mean and its skewness
    from the third derivatives of the log likelihood, as a skew normal. With
    ``V = var(eta)`` and ``c_j = cov(eta, x_j)`` under the Gaussian
    approximation the mean moves by ``sum_i l'''_i V_i c_ij / 2`` and the
    skewness is ``sum_i l'''_i c_ij^3 / sd_j^3``;
``laplace``
    a second Laplace approximation in the remaining variables for each value
    of ``x_j`` on a grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, optimize, sparse, special

from ..exceptions import ConvergenceFailure
from ._lgm import Approximation, LatentGaussian

_LOG_2PI = float(np.log(2.0 * np.pi))
#: above this many latent variables the skewness of the random effects is
#: computed at the modal hyperparameters only
_SKEW_MAX = 1500


# --------------------------------------------------------------- variances


def _row_variance_py(
    ap: Any, ai: Any, ax: Any, lp: Any, li: Any, z: Any, out: Any
) -> Any:
    """``a_i' Z a_i`` for sparse rows ``a_i`` in the order of the factor,
    ``Z`` on the pattern of ``L`` by columns (lower triangle)."""
    for r in range(out.size):
        acc = 0.0
        for s in range(ap[r], ap[r + 1]):
            for t in range(ap[r], s + 1):
                i, j = ai[s], ai[t]
                if i < j:
                    i, j = j, i
                lo, hi = lp[j], lp[j + 1]
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if li[mid] <= i:
                        lo = mid
                    else:
                        hi = mid
                v = ax[s] * ax[t] * z[lo]
                acc += v if s == t else 2.0 * v
        out[r] = acc


_KERNEL: Dict[str, Any] = {}


def eta_variance(model: LatentGaussian, ap: Approximation) -> np.ndarray:
    """``var(eta_i)`` under the Gaussian approximation."""
    if model.dense:
        cov = ap.cov_times(np.eye(model.p))
        AS = model.A @ cov
        if sparse.issparse(model.A):
            return np.asarray(model.A.multiply(AS).sum(axis=1)).ravel()
        return np.asarray((AS * model.A).sum(axis=1))
    from ._sparse_chol import _kernel

    fac = ap.factor
    z = _kernel("inverse")(fac.pat.n, fac.lp, fac.li, fac.lx)
    if "row" not in _KERNEL:
        from numba import njit

        _KERNEL["row"] = njit(cache=True)(_row_variance_py)
    B = sparse.csr_matrix(sparse.csc_matrix(model.A)[:, fac.pat.perm])
    out = np.empty(model.n)
    _KERNEL["row"](
        B.indptr.astype(np.int64),
        B.indices.astype(np.int64),
        B.data,
        fac.lp,
        fac.li,
        z,
        out,
    )
    if ap.HC is not None:
        assert ap.S is not None
        G = model.A @ ap.HC
        out -= np.einsum("ij,jk,ik->i", G, ap.S, G)
    return np.maximum(out, 0.0)


def skewness(
    model: LatentGaussian, ap: Approximation, idx: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    d3 = model.lik.derivs(ap.eta, ap.theta)[2]
    out = np.empty(len(idx))
    for a in range(0, len(idx), 256):
        sub = idx[a : a + 256]
        E = np.zeros((model.p, len(sub)))
        E[sub, np.arange(len(sub))] = 1.0
        c = model.A @ ap.cov_times(E)
        out[a : a + 256] = (d3 @ (c * c * c)) / np.maximum(sd[sub], 1e-300) ** 3
    return out


# ------------------------------------------------------ exploration of theta


@dataclass
class HyperGrid:
    """Support points of ``theta`` and their weights."""

    points: np.ndarray  # K x d
    log_post: np.ndarray
    weights: np.ndarray  # sum to one
    mode: np.ndarray
    scale: np.ndarray  # columns: directions with unit curvature
    up: np.ndarray  # stretch of the positive half axes
    down: np.ndarray
    log_marginal: float
    strategy: str
    axes: Optional[List[np.ndarray]] = None
    table: Optional[np.ndarray] = None

    def to_theta(self, z: np.ndarray) -> np.ndarray:
        s = np.where(z >= 0, z * self.up, z * self.down)
        return np.asarray(self.mode + s @ self.scale.T)


class Explorer:
    def __init__(self, model: LatentGaussian) -> None:
        self.model = model
        self.warm: Optional[np.ndarray] = None
        self.evaluations = 0

    def approx(self, theta: np.ndarray) -> Optional[Approximation]:
        self.evaluations += 1
        for start in (self.warm, None):
            try:
                ap = self.model.approximate(theta, start)
            except ConvergenceFailure:
                continue
            if np.isfinite(ap.log_post):
                return ap
        return None

    def value(self, theta: np.ndarray) -> float:
        if theta.size and np.max(np.abs(theta)) > 40.0:
            return -1e10
        ap = self.approx(theta)
        if ap is None:
            return -1e10
        self.warm = ap.mean
        return ap.log_post

    def mode(self) -> Tuple[np.ndarray, np.ndarray]:
        """Mode of the hyperparameters and directions of unit curvature."""
        d = self.model.d
        if d == 0:
            return np.zeros(0), np.zeros((0, 0))

        def f(t: np.ndarray) -> float:
            return -self.value(t)

        best: Any = None
        x0 = self.model.start_theta()
        for start in (x0, np.where(np.arange(d) % 2 == 0, x0 + 2.0, x0 - 1.0)):
            res = optimize.minimize(
                f, start, method="BFGS", options={"gtol": 1e-4, "eps": 1e-4}
            )
            if best is None or res.fun < best.fun - 1e-6:
                best = res
        polished = optimize.minimize(
            f,
            best.x,
            method="Nelder-Mead",
            options={
                "xatol": 1e-4,
                "fatol": 1e-7,
                "maxiter": 100 * d,
                "initial_simplex": np.vstack([best.x, best.x + 0.05 * np.eye(d)]),
            },
        )
        x = polished.x if polished.fun < best.fun else best.x
        h = 0.02
        H = np.empty((d, d))
        f0 = f(x)
        E = h * np.eye(d)
        for i in range(d):
            H[i, i] = (f(x + E[i]) - 2 * f0 + f(x - E[i])) / h**2
            for j in range(i):
                H[i, j] = H[j, i] = (
                    f(x + E[i] + E[j])
                    - f(x + E[i] - E[j])
                    - f(x - E[i] + E[j])
                    + f(x - E[i] - E[j])
                ) / (4 * h * h)
        ev, V = np.linalg.eigh(H)
        ev = np.maximum(ev, 0.02)  # a flat direction is walked, not trusted
        V = V * np.where(np.abs(V).max(axis=0) == V.max(axis=0), 1.0, -1.0)
        return np.asarray(x), np.asarray(V / np.sqrt(ev))

    def explore(
        self, strategy: str, step: Optional[float] = None, cutoff: float = 7.5
    ) -> HyperGrid:
        d = self.model.d
        x, scale = self.mode()
        f0 = self.value(x)
        if d == 0 or strategy == "eb":
            lm = f0
            if d:
                lm += 0.5 * d * _LOG_2PI + float(np.linalg.slogdet(scale)[1])
            one = np.ones(d)
            return HyperGrid(
                x[None, :], np.array([f0]), np.ones(1), x, scale, one, one, lm, "eb"
            )
        up, down = np.ones(d), np.ones(d)
        for k in range(d):
            for sign, arr in ((1.0, up), (-1.0, down)):
                r = np.sqrt(2.0)
                for _ in range(8):
                    drop = f0 - self.value(x + sign * r * scale[:, k])
                    if 0.2 < drop < 4.0:
                        break
                    r *= 2.0 if drop <= 0.2 else 0.6
                arr[k] = np.clip(r / np.sqrt(2.0 * max(drop, 0.05)), 0.1, 20.0)
        hg = HyperGrid(
            np.zeros((0, d)), np.zeros(0), np.zeros(0), x, scale, up, down, 0.0, ""
        )
        hg.strategy = strategy
        if strategy == "ccd":
            self._ccd(hg, f0)
        else:
            self._grid(hg, f0, step, cutoff)
        return hg

    def _grid(
        self, hg: HyperGrid, f0: float, step: Optional[float], limit: float
    ) -> None:
        d = hg.mode.size
        h = {1: 0.5, 2: 0.75}.get(d, 1.0) if step is None else float(step)
        axes: List[np.ndarray] = []
        drops: List[np.ndarray] = []
        most = max(40, int(np.ceil(4.0 * np.sqrt(2.0 * limit) / h)))
        for k in range(d):
            nodes, vals = [0.0], [0.0]
            for sign in (1.0, -1.0):
                j = 0
                while j < most:
                    j += 1
                    z: np.ndarray = np.zeros(d)
                    z[k] = sign * j * h
                    v = self.value(hg.to_theta(z[None, :])[0])
                    nodes.append(z[k])
                    vals.append(f0 - v)
                    if f0 - v > limit:
                        break
            o = np.argsort(nodes)
            axes.append(np.asarray(nodes)[o])
            drops.append(np.asarray(vals)[o])
        shape = tuple(len(a) for a in axes)
        table = np.empty(shape)
        origin = [int(np.flatnonzero(a == 0.0)[0]) for a in axes]
        keep_z, keep_lp = [], []
        for ix in np.ndindex(*shape):
            off = [k for k in range(d) if ix[k] != origin[k]]
            drop = sum(float(drops[k][ix[k]]) for k in range(d))
            z = np.array([axes[k][ix[k]] for k in range(d)])
            if len(off) > 1 and drop <= limit + 4.0:
                drop = f0 - self.value(hg.to_theta(z[None, :])[0])
            table[ix] = -min(drop, 60.0 + limit)
            if drop <= limit:
                keep_z.append(z)
                keep_lp.append(f0 - drop)
        z = np.array(keep_z)
        lp = np.array(keep_lp)
        jac = _half_axes(hg, z)
        lw = lp + np.log(jac)
        tot = special.logsumexp(lw)
        hg.points, hg.log_post = hg.to_theta(z), lp
        hg.weights = np.exp(lw - tot)
        hg.log_marginal = float(tot + d * np.log(h) + np.linalg.slogdet(hg.scale)[1])
        hg.axes, hg.table, hg.strategy = axes, table, "grid"

    def _ccd(self, hg: HyperGrid, f0: float) -> None:
        d = hg.mode.size
        f = 1.1
        corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T
        star = np.sqrt(d) * np.vstack([np.eye(d), -np.eye(d)])
        z = np.vstack([np.zeros(d), f * corners, f * star])
        lp = np.array([self.value(hg.to_theta(v[None, :])[0]) for v in z])
        # equal weights on the sphere, chosen so that a Gaussian keeps its
        # mass and its second moments
        delta = np.full(len(z), 1.0)
        delta[1:] = np.exp(0.5 * d * f * f) / ((len(z) - 1) * (f * f - 1.0))
        # the half axes are stretched by their own factors, as on the grid
        w = delta * np.exp(lp - lp.max()) * _half_axes(hg, z)
        hg.points, hg.log_post = hg.to_theta(z), lp
        hg.weights = w / w.sum()
        hg.log_marginal = float(
            f0
            + 0.5 * d * _LOG_2PI
            + np.linalg.slogdet(hg.scale)[1]
            + np.log(0.5 * (hg.up + hg.down)).sum()
        )


def _half_axes(hg: HyperGrid, z: np.ndarray) -> np.ndarray:
    """Volume factor of the map to ``theta``. Each half axis is stretched by
    its own factor; a node at zero belongs to both halves."""
    f = np.where(z > 0, hg.up, np.where(z < 0, hg.down, 0.5 * (hg.up + hg.down)))
    return np.asarray(f.prod(axis=1))


def hyper_sample(hg: HyperGrid) -> Tuple[np.ndarray, np.ndarray]:
    """A dense weighted sample of ``theta``: a fine mesh of the grid in which
    the log density is interpolated, or quasi-random draws of the
    split-normal interpolant of a central composite design."""
    d = hg.mode.size
    if d == 0 or len(hg.points) == 1:
        return hg.points.copy(), np.ones(len(hg.points))
    if hg.table is not None and hg.axes is not None:
        m = {1: 2001, 2: 161, 3: 49}.get(d, 21)
        fine, frac = [], []
        for a in hg.axes:
            # subdivide the intervals of the grid: zero, where the two halves
            # of an axis meet, stays a node
            parts = max(4, int(np.ceil((m - 1) / (len(a) - 1))))
            g = np.linspace(a[0], a[-1], (len(a) - 1) * parts + 1)
            g[np.abs(g) < 1e-9 * (a[1] - a[0])] = 0.0
            fine.append(g)
            frac.append((g - a[0]) / (a[1] - a[0]))
        coords = np.array(np.meshgrid(*frac, indexing="ij")).reshape(d, -1)
        lp = ndimage.map_coordinates(hg.table, coords, order=3, mode="nearest")
        z = np.array(np.meshgrid(*fine, indexing="ij")).reshape(d, -1).T
        w = np.exp(lp - lp.max()) * _half_axes(hg, z)
    else:
        from scipy.stats import qmc

        u = qmc.Sobol(d, scramble=True, seed=0).random(8192)
        z = special.ndtri(np.clip(u, 1e-12, 1 - 1e-12))
        w = np.where(z >= 0, hg.up, hg.down).prod(axis=1)
    keep = w > 1e-12 * w.max()
    return hg.to_theta(z[keep]), w[keep] / w[keep].sum()


def weighted_summary(
    x: np.ndarray, w: np.ndarray, probs: Sequence[float]
) -> Tuple[float, float, np.ndarray]:
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    mean = float(ws @ xs)
    sd = float(np.sqrt(max(float(ws @ (xs - mean) ** 2), 0.0)))
    cdf = np.cumsum(ws) - 0.5 * ws
    return mean, sd, np.interp(probs, cdf, xs)


# --------------------------------------------------------- latent marginals


def _skew_normal(x: np.ndarray, m: Any, s: Any, g: Any) -> np.ndarray:
    """Skew-normal density with the given mean, sd and skewness."""
    g = np.clip(g, -0.95, 0.95)
    r = np.abs(g) ** (2.0 / 3.0)
    dl = np.sign(g) * np.sqrt(
        0.5 * np.pi * r / (r + (0.5 * (4.0 - np.pi)) ** (2.0 / 3.0))
    )
    b = np.sqrt(2.0 / np.pi)
    om = s / np.sqrt(1.0 - (b * dl) ** 2)
    xi = m - om * b * dl
    z = (x - xi) / om
    al = dl / np.sqrt(1.0 - dl * dl)
    return np.asarray(
        2.0 / om * np.exp(-0.5 * z * z - 0.5 * _LOG_2PI) * special.ndtr(al * z)
    )


@dataclass
class Marginals:
    """Grid of density values for each latent variable."""

    x: np.ndarray  # J x m
    density: np.ndarray
    mean: np.ndarray
    sd: np.ndarray

    def quantiles(self, probs: Sequence[float]) -> np.ndarray:
        out = np.empty((len(self.x), len(probs)))
        for j, (x, f) in enumerate(zip(self.x, self.density)):
            step = x[1] - x[0]
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * step)])
            cdf /= cdf[-1]
            k = np.concatenate([[True], np.diff(cdf) > 0])
            out[j] = np.interp(probs, cdf[k], x[k])
        return out


def _finish(x: np.ndarray, f: np.ndarray) -> Marginals:
    step = (x[:, 1] - x[:, 0])[:, None]
    f = f / (f.sum(axis=1, keepdims=True) * step)
    mean = (f * x).sum(axis=1) * step[:, 0]
    var = (f * (x - mean[:, None]) ** 2).sum(axis=1) * step[:, 0]
    return Marginals(x, f, mean, np.sqrt(var))


@dataclass
class LatentFit:
    marginals: Marginals
    eta_mean: np.ndarray  # K x n
    eta_var: np.ndarray
    field_mean: np.ndarray  # K x p, with the correction
    field_sd: np.ndarray


def latent_marginals(
    ex: Explorer,
    hg: HyperGrid,
    strategy: str,
    laplace_idx: np.ndarray,
    points: int = 301,
) -> LatentFit:
    model = ex.model
    K, p = len(hg.points), model.p
    mean, sd = np.empty((K, p)), np.empty((K, p))
    skew = np.zeros((K, p))
    eta_m, eta_v = np.empty((K, model.n)), np.empty((K, model.n))
    top = int(np.argmax(hg.weights))
    everyone = np.arange(p)
    big = p > _SKEW_MAX
    nodes = np.array([-4.0, -3.0, -2.0, -1.2, -0.5, 0.0, 0.5, 1.2, 2.0, 3.0, 4.0])
    curves = np.zeros((K, len(laplace_idx), len(nodes)))
    correct = strategy != "gaussian" and not model.lik.gaussian
    for k, theta in enumerate(hg.points):
        ap = ex.approx(theta)
        if ap is None:
            raise ConvergenceFailure(
                "The latent field could not be approximated at "
                f"theta = {np.round(theta, 3).tolist()}.",
                recovery_hint="Tighten the priors of the hyperparameters.",
            )
        ex.warm = ap.mean
        s = np.sqrt(ap.variances())
        v = eta_variance(model, ap)
        m = ap.mean.copy()
        if correct:
            d3 = model.lik.derivs(ap.eta, theta)[2]
            m = m + 0.5 * ap.cov_times(model.At @ (d3 * v))
            if not big:
                skew[k] = skewness(model, ap, everyone, s)
            else:
                skew[k, : model.k] = skewness(model, ap, everyone[: model.k], s)
                if k == top:
                    rest = skewness(model, ap, everyone[model.k :], s)
        mean[k], sd[k] = m, s
        eta_m[k] = model.offset + model.A @ m
        eta_v[k] = v
        for q, j in enumerate(laplace_idx):
            if not (correct and strategy == "laplace"):
                break
            a = np.zeros(p)
            a[j] = 1.0
            path = ap.cov_times(a) / s[j] ** 2
            for r, z in enumerate(nodes):
                c = m[j] + z * s[j]
                ac = model.approximate(
                    theta, ap.mean + path * (c - ap.mean[j]), extra=(a, c)
                )
                # relative to the Gaussian, so that it interpolates smoothly
                curves[k, q, r] = ac.log_joint - ac.log_norm + 0.5 * z * z
    if big and correct:
        skew[:, model.k :] = rest
    w = hg.weights
    mix_m = w @ mean
    mix_s = np.sqrt(w @ (sd**2 + (mean - mix_m) ** 2))
    grid = np.linspace(-7.0, 7.0, points)
    x = mix_m[:, None] + mix_s[:, None] * grid
    f = np.zeros_like(x)
    full = set(laplace_idx.tolist()) if correct and strategy == "laplace" else set()
    pos = {int(j): q for q, j in enumerate(laplace_idx)}
    plain = np.array([j for j in range(p) if j not in full], dtype=int)
    for k in range(K):
        f[plain] += w[k] * _skew_normal(
            x[plain],
            mean[k, plain, None],
            sd[k, plain, None],
            skew[k, plain, None],
        )
    if full:
        from scipy.interpolate import CubicSpline

        for j in full:
            for k in range(K):
                z = (x[j] - mean[k, j]) / sd[k, j]
                cur = curves[k, pos[j]]
                sp = CubicSpline(nodes, cur - cur.max(), bc_type="natural")
                # linear beyond the last node
                zc = np.clip(z, nodes[0], nodes[-1])
                g = sp(zc) + sp(zc, 1) * (z - zc) - 0.5 * z * z
                d = np.exp(g - g.max())
                f[j] += w[k] * d / (d.sum() * (x[j, 1] - x[j, 0]))
    marg = _finish(x, f)
    # the mixture's own moments; those of the curve stop at 7 sds
    marg.mean[plain], marg.sd[plain] = mix_m[plain], mix_s[plain]
    return LatentFit(marg, eta_m, eta_v, mean, sd)


__all__ = [
    "Explorer",
    "HyperGrid",
    "LatentFit",
    "Marginals",
    "eta_variance",
    "hyper_sample",
    "latent_marginals",
    "weighted_summary",
]
