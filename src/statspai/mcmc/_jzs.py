"""Quadrature behind the default Bayes factors (``sp.bf_ttest`` and others).

Every Bayes factor here is a ratio of marginal likelihoods in which the
location and scale have been integrated out analytically under the prior
``p(mu, sigma^2) proportional to 1/sigma^2``. What is left is an integral over
one effect size, one correlation or a few prior variances ``g``, done by
Gauss-Legendre panels or the trapezoid rule in ``log g``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, special

from .._deferred import stats

_X, _W = np.polynomial.legendre.leggauss(16)


def panels(lo: float, hi: float, n: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of ``n`` Gauss-Legendre panels on ``[lo, hi]``."""
    edge = np.linspace(lo, hi, n + 1)
    half = 0.5 * np.diff(edge)[:, None]
    mid = 0.5 * (edge[1:] + edge[:-1])[:, None]
    return (mid + half * _X).ravel(), (half * _W).ravel()


def support(
    logf: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, drop: float = 45.0
) -> Tuple[float, float]:
    """The part of ``[lo, hi]`` where ``logf`` is within ``drop`` of its peak."""
    for _ in range(8):
        x = np.linspace(lo, hi, 801)
        v = logf(x)
        keep = np.flatnonzero(v > np.max(v) - drop)
        a, b = x[max(keep[0] - 1, 0)], x[min(keep[-1] + 1, 800)]
        if (b - a) > 0.4 * (hi - lo):
            return float(a), float(b)
        lo, hi = a, b
    return float(lo), float(hi)


def log_integral(
    logf: Callable[[np.ndarray], np.ndarray], lo: float, hi: float
) -> Tuple[float, float]:
    """Log of the integral of ``exp(logf)`` and the change from halving the
    number of panels (a bound on the relative error in practice)."""
    a, b = support(logf, lo, hi)
    out = []
    for n in (20, 40):
        x, w = panels(a, b, n)
        out.append(float(special.logsumexp(logf(x), b=w)))
    return out[1], abs(out[1] - out[0])


def log_ig(u: np.ndarray, scale: float) -> np.ndarray:
    """Log density of ``u = log g`` when ``g ~ IG(1/2, scale^2 / 2)``."""
    b = 0.5 * scale**2
    return np.asarray(0.5 * np.log(b) - special.gammaln(0.5) - 0.5 * u - b * np.exp(-u))


# ---------------------------------------------------------------------------
# t tests
# ---------------------------------------------------------------------------
def log_nct_ratio(t: float, nu: float, ncp: np.ndarray) -> np.ndarray:
    """``log f(t | nu, ncp) - log f(t | nu, 0)`` of the noncentral t density.

    The noncentral t density is a one-dimensional integral over
    ``s = sqrt(chi2 / nu)``; in ``log s`` the integrand is smooth and has one
    peak, located exactly.
    """
    lam = np.atleast_1d(np.asarray(ncp, dtype=float))
    a = nu + t * t
    b = t * lam

    def kernel(bb: np.ndarray, lam2: np.ndarray) -> np.ndarray:
        peak = (bb + np.sqrt(bb * bb + 4.0 * a * (nu + 1.0))) / (2.0 * a)
        width = 1.0 / np.sqrt(a * peak**2 + nu + 1.0)
        # the left tail falls like exp((nu + 1) v) only
        z = np.arange(-max(12.0, 60.0 / np.sqrt(nu + 1.0)), 12.0, 0.15)
        v = np.log(peak)[:, None] + width[:, None] * z
        s = np.exp(v)
        e = (nu + 1.0) * v - 0.5 * a * s * s + bb[:, None] * s
        return np.asarray(
            special.logsumexp(e, axis=1) + np.log(width * (z[1] - z[0])) - 0.5 * lam2
        )

    zero = kernel(np.zeros(1), np.zeros(1))[0]
    return np.asarray(kernel(b, lam * lam) - zero)


def jzs_t(t: float, nu: float, n_eff: float, scale: float) -> Tuple[float, float]:
    """Two-sided JZS log Bayes factor, integrating over ``g``."""

    def logf(u: np.ndarray) -> np.ndarray:
        a = 1.0 + n_eff * np.exp(u)
        return np.asarray(
            log_ig(u, scale)
            - 0.5 * np.log(a)
            - 0.5 * (nu + 1.0) * (np.log1p(t * t / (a * nu)) - np.log1p(t * t / nu))
        )

    return log_integral(logf, -80.0, 160.0)


def t_effect_grid(
    t: float, nu: float, n_eff: float, scale: float, lo: float, hi: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Posterior of the effect size on ``[lo, hi]`` under a Cauchy prior cut to
    that interval: nodes, weights, log (posterior unnormalised), log Bayes
    factor against an effect of zero, and its error."""
    root = np.sqrt(n_eff)
    mass = float(stats.cauchy.cdf(hi, scale=scale) - stats.cauchy.cdf(lo, scale=scale))

    def logf(d: np.ndarray) -> np.ndarray:
        return np.asarray(
            log_nct_ratio(t, nu, root * d) + stats.cauchy.logpdf(d, scale=scale)
        )

    reach = (abs(t) + 45.0 * np.sqrt(1.0 + t * t / nu)) / root + 10.0 / root
    a, b = max(lo, -reach), min(hi, reach)
    if not a < b:  # an interval far from the estimate
        a = lo if np.isfinite(lo) else hi - reach
        b = hi if np.isfinite(hi) else lo + reach
    a, b = support(logf, a, b)
    vals = []
    for n in (15, 30):
        x, w = panels(a, b, n)
        v = logf(x)
        vals.append(float(special.logsumexp(v, b=w)))
    return x, w, v, vals[1] - np.log(mass), abs(vals[1] - vals[0])


def panel_quantiles(
    x: np.ndarray, p: np.ndarray, probabilities: Sequence[float]
) -> List[float]:
    """Quantiles of a density from its probabilities ``p`` at the nodes ``x`` of
    :func:`panels`: inside a panel the density is the polynomial through its
    nodes, integrated exactly. (Interpolating the cumulated weights instead was
    off by about ``1e-4`` of the tail probability.)"""
    size = _X.size
    nodes, mass = x.reshape(-1, size), p.reshape(-1, size)
    ends = np.append(0.0, np.cumsum(mass.sum(axis=1)))
    legendre = np.polynomial.legendre
    out = []
    for q in probabilities:
        j = int(np.clip(np.searchsorted(ends, q) - 1, 0, len(mass) - 1))
        # projection of the density on the Legendre polynomials of the panel
        k = np.arange(size)
        coef = (k + 0.5) * (legendre.legvander(_X, size - 1).T @ mass[j])
        primitive = legendre.legint(coef, lbnd=-1.0)

        def gap(s: float, prim: np.ndarray = primitive, at: float = q - ends[j]):
            return float(legendre.legval(s, prim)) - at

        s = 1.0 if gap(1.0) <= 0 else -1.0 if gap(-1.0) >= 0 else None
        if s is None:
            s = float(optimize.brentq(gap, -1.0, 1.0, xtol=1e-14))
        half = (nodes[j, -1] - nodes[j, 0]) / (_X[-1] - _X[0])
        out.append(float(0.5 * (nodes[j, 0] + nodes[j, -1]) + half * s))
    return out


def grid_summary(
    x: np.ndarray, w: np.ndarray, logv: np.ndarray, level: float
) -> Dict[str, float]:
    """Mean, sd and quantiles of a density given at the nodes of ``panels``."""
    p = w * np.exp(logv - np.max(logv))
    p /= p.sum()
    mean = float(p @ x)
    sd = float(np.sqrt(p @ (x - mean) ** 2))
    a = 0.5 * (1.0 - level)
    q = panel_quantiles(x, p, [a, 0.5, 1.0 - a])
    return {
        "mean": mean,
        "sd": sd,
        "lower": float(q[0]),
        "median": float(q[1]),
        "upper": float(q[2]),
    }


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------
def log_corr_lik(r: float, n: int, rho: np.ndarray) -> np.ndarray:
    """Log likelihood of a correlation, relative to zero, with both means and
    variances integrated out under ``1 / (sigma_x sigma_y)``.

    The scales leave ``int (cosh u - rho r)^-(n-1) du``, whose integrand is
    smooth, so the trapezoid rule is accurate to rounding.
    """
    m = n - 1.0
    # beyond this point the integrand is below exp(-45) of its peak
    u = np.linspace(0.0, np.arccosh(2.0 * np.exp(45.0 / m) - 1.0), 900)
    c = np.cosh(u)
    w = np.full(u.size, u[1] - u[0])
    w[0] *= 0.5

    def inner(q: np.ndarray) -> np.ndarray:
        return np.asarray(special.logsumexp(-m * np.log(c - q[:, None]), axis=1, b=w))

    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    base = inner(np.zeros(1))[0]
    return np.asarray(0.5 * m * np.log1p(-rho * rho) + inner(rho * r) - base)


def corr_grid(
    r: float, n: int, scale: float, lo: float, hi: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Posterior of rho on ``[lo, hi]`` under a stretched beta(1/scale,
    1/scale) prior cut to that interval. Nodes are for ``atanh(rho)``."""
    a = 1.0 / scale
    const = special.betaln(a, a) + (2.0 * a - 1.0) * np.log(2.0)
    mass = special.betainc(a, a, 0.5 * (hi + 1.0)) - special.betainc(
        a, a, 0.5 * (lo + 1.0)
    )

    def logf(z: np.ndarray) -> np.ndarray:
        # log(1 - tanh(z)^2) without cancellation
        ls = -2.0 * (np.logaddexp(z, -z) - np.log(2.0))
        rho = np.tanh(z)
        near = np.clip(rho, -1 + 1e-15, 1 - 1e-15)
        return np.asarray(
            log_corr_lik(r, n, near)
            - 0.5 * (n - 1.0) * np.log1p(-near * near)
            + (0.5 * (n - 1.0) + a) * ls
            - const
        )

    zl = -18.0 if lo <= -1 else np.arctanh(lo)
    zu = 18.0 if hi >= 1 else np.arctanh(hi)
    zl, zu = support(logf, float(zl), float(zu))
    vals = []
    for k in (15, 30):
        x, w = panels(zl, zu, k)
        v = logf(x)
        vals.append(float(special.logsumexp(v, b=w)))
    return x, w, v, vals[1] - float(np.log(mass)), abs(vals[1] - vals[0])


# ---------------------------------------------------------------------------
# Contingency tables
# ---------------------------------------------------------------------------
def _log_dir(a: np.ndarray) -> float:
    return float(special.gammaln(a).sum() - special.gammaln(a.sum()))


def contingency(y: np.ndarray, sampling: str, a: float) -> float:
    """Gunel-Dickey log Bayes factor of dependence against independence."""
    nr, nc = y.shape
    cells = np.full((nr, nc), a)
    row = cells.sum(axis=1) - (nc - 1.0)  # priors the null implies
    col = cells.sum(axis=0) - (nr - 1.0)
    yr, yc = y.sum(axis=1), y.sum(axis=0)
    if sampling == "hypergeometric":
        # both margins fixed: cells ~ Dirichlet-multinomial given the margins
        n1, n2, m1 = int(yr[0]), int(yr[1]), int(yc[0])
        k = np.arange(max(0, m1 - n2), min(n1, m1) + 1)
        tab = np.stack([k, n1 - k, m1 - k, n2 - m1 + k], axis=1)
        one = (special.gammaln(tab + a) - special.gammaln(tab + 1.0)).sum(axis=1)
        nul = -special.gammaln(tab + 1.0).sum(axis=1)
        at = int(y[0, 0]) - k[0]
        return float(
            one[at] - special.logsumexp(one) - nul[at] + special.logsumexp(nul)
        )
    marg_c = _log_dir(yc + col) - _log_dir(col)
    marg_r = _log_dir(yr + row) - _log_dir(row)
    full = _log_dir((y + cells).ravel()) - _log_dir(cells.ravel())
    if sampling == "joint":
        return full - marg_r - marg_c
    if sampling == "poisson":
        n, tot = float(y.sum()), float(cells.sum())
        tot0 = tot - (nr - 1.0) * (nc - 1.0)
        b = nr * nc * a / n  # prior rate, set from the total as in the paper
        one = full + special.gammaln(n + tot) - special.gammaln(tot)
        nul = marg_r + marg_c + special.gammaln(n + tot0) - special.gammaln(tot0)
        one += tot * np.log(b) - (n + tot) * np.log(1.0 + b)
        nul += tot0 * np.log(b) - (n + tot0) * np.log(1.0 + b)
        return float(one - nul)
    if sampling == "columns":
        y, cells, col = y.T, cells.T, row
        yc = yr
    part = sum(_log_dir(y[i] + cells[i]) - _log_dir(cells[i]) for i in range(len(y)))
    return float(part - (_log_dir(yc + col) - _log_dir(col)))


# ---------------------------------------------------------------------------
# Linear models with one g per group of columns
# ---------------------------------------------------------------------------
class GModel:
    """``y = mu + X theta + e`` with ``theta_j ~ N(0, g_k sigma^2 I)``.

    ``blocks`` are the centred columns of each group, ``scales`` the scale of
    the inverse-gamma(1/2, scale^2/2) prior of its ``g``.
    """

    def __init__(
        self, y: np.ndarray, blocks: Sequence[np.ndarray], scales: Sequence[float]
    ) -> None:
        self.k = len(blocks)
        self.scales = np.asarray(scales, dtype=float)
        # effects within a group are exchangeable, so only X X' matters: keep the
        # principal components and drop the directions the mean absorbs
        comps = []
        for b in blocks:
            u, d, _ = np.linalg.svd(b - b.mean(axis=0), full_matrices=False)
            comps.append((u * d)[:, d > 1e-9 * d[0]])
        x = np.column_stack(comps)
        yc = y - y.mean()
        self.n = y.size
        self.which = np.repeat(np.arange(self.k), [c.shape[1] for c in comps])
        self.xx = x.T @ x
        self.xy = x.T @ yc / np.sqrt(float(yc @ yc))
        self.eig = np.linalg.eigh(self.xx) if self.k == 1 else None

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """Log of (Bayes factor against the mean-only model times the prior of
        ``log g``) at each row of ``u``."""
        u = np.atleast_2d(u)
        prior = sum(log_ig(u[:, j], self.scales[j]) for j in range(self.k))
        if self.eig is not None:
            lam, vec = self.eig
            lam = np.maximum(lam, 0.0)
            g = np.exp(u)
            det = np.log1p(g * lam).sum(axis=1)
            fit = (g * (vec.T @ self.xy) ** 2 / (1.0 + g * lam)).sum(axis=1)
        else:
            det, fit = np.empty(len(u)), np.empty(len(u))
            q = self.which.size
            step = max(1, int(4e6 / q**2))
            for s in range(0, len(u), step):
                root = np.exp(0.5 * u[s : s + step])[:, self.which]
                a = root[:, :, None] * self.xx * root[:, None, :]
                a[:, np.arange(q), np.arange(q)] += 1.0
                low = np.linalg.cholesky(a)
                b = np.linalg.solve(low, (root * self.xy)[:, :, None])[:, :, 0]
                det[s : s + step] = 2.0 * np.log(
                    np.diagonal(low, axis1=1, axis2=2)
                ).sum(axis=1)
                fit[s : s + step] = np.einsum("ij,ij->i", b, b)
        left = np.maximum(1.0 - fit, 1e-300)
        return np.asarray(prior - 0.5 * det - 0.5 * (self.n - 1) * np.log(left))

    def log_bf(self, seed: int = 0) -> Tuple[float, float]:
        """Log Bayes factor against the mean-only model and its error."""
        if self.k == 1:
            return log_integral(lambda u: self(u[:, None]), -80.0, 160.0)
        start = np.log(self.scales**2) - 0.5
        res = optimize.minimize(
            lambda v: -float(self(v[None, :])[0]), start, method="BFGS"
        )
        mode = res.x
        cov = self._curvature(mode)
        if self.k == 2:
            return self._lattice(mode, cov)
        return self._qmc(mode, cov, seed)

    def _curvature(self, mode: np.ndarray) -> np.ndarray:
        k, h = self.k, 0.05
        pts: List[np.ndarray] = []
        for i in range(k):
            for j in range(k):
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    p = mode.copy()
                    p[i] += si * h
                    p[j] += sj * h
                    pts.append(p)
        v = self(np.array(pts)).reshape(k, k, 4)
        hess = -(v[..., 0] - v[..., 1] - v[..., 2] + v[..., 3]) / (4 * h * h)
        lam, vec = np.linalg.eigh(0.5 * (hess + hess.T))
        return np.asarray((vec / np.clip(lam, 0.05, None)) @ vec.T)

    def _lattice(self, mode: np.ndarray, cov: np.ndarray) -> Tuple[float, float]:
        sd = np.sqrt(np.diag(cov))
        # the prior of log g falls double-exponentially on the left and like
        # exp(-u / 2) on the right
        out = []
        axes = []
        for j in range(2):
            e = np.zeros(2)
            e[j] = 1.0
            peak = float(self(mode[None, :])[0])
            lo = hi = 0.0
            while float(self((mode + lo * e)[None, :])[0]) > peak - 34.0:
                lo -= 0.5 * sd[j]
            while float(self((mode + hi * e)[None, :])[0]) > peak - 34.0:
                hi += 2.0 * sd[j]
            axes.append((mode[j] + 1.5 * lo, mode[j] + hi + 10.0))
        for mult in (1, 2):
            g = []
            for j, (a, b) in enumerate(axes):
                g.append(np.arange(a, b, min(sd[j], 1.2) * 0.5 / mult))
            uu = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 2)
            vol = np.prod([gg[1] - gg[0] for gg in g])
            out.append(float(special.logsumexp(self(uu)) + np.log(vol)))
        return out[1], abs(out[1] - out[0])

    def _qmc(self, mode: np.ndarray, cov: np.ndarray, seed: int) -> Tuple[float, float]:
        """Importance sampling from a t(4) around the mode, with scrambled
        Sobol points; the error comes from independent scramblings."""
        k, dof = self.k, 4.0
        low = np.linalg.cholesky(1.6 * cov)
        rng = np.random.default_rng(seed)
        est = []
        for _ in range(8):
            sob = stats.qmc.Sobol(k + 1, scramble=True, seed=rng).random_base2(9)
            sob = np.clip(sob, 1e-12, 1 - 1e-12)
            z = special.ndtri(sob[:, :k])
            s = np.sqrt(stats.chi2.ppf(sob[:, k], dof) / dof)
            x = mode + (z / s[:, None]) @ low.T
            q = ((z / s[:, None]) ** 2).sum(axis=1)
            logq = (
                special.gammaln(0.5 * (dof + k))
                - special.gammaln(0.5 * dof)
                - 0.5 * k * np.log(dof * np.pi)
                - np.log(np.diag(low)).sum()
                - 0.5 * (dof + k) * np.log1p(q / dof)
            )
            est.append(special.logsumexp(self(x) - logq) - np.log(len(x)))
        e = np.asarray(est)
        top = e.max()
        p = np.exp(e - top)
        return (
            float(top + np.log(p.mean())),
            float(p.std(ddof=1) / np.sqrt(len(p)) / p.mean()),
        )


def contrast(levels: int) -> np.ndarray:
    """Orthonormal basis of the sum-to-zero space (levels x levels-1)."""
    helmert = np.zeros((levels, levels - 1))
    for j in range(1, levels):
        helmert[:j, j - 1] = 1.0
        helmert[j, j - 1] = -float(j)
        helmert[:, j - 1] /= np.sqrt(j * (j + 1.0))
    return helmert


def row_kron(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray((a[:, :, None] * b[:, None, :]).reshape(len(a), -1))


def whiten(x: np.ndarray) -> Tuple[np.ndarray, int]:
    """Columns spanning ``x`` (centred) with ``Z'Z = n I``, and their number."""
    xc = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(xc / np.maximum(np.abs(xc).max(axis=0), 1e-300), False)
    rank = int((s > 1e-10 * s[0]).sum())
    return np.asarray(u[:, :rank] * np.sqrt(len(x))), rank
