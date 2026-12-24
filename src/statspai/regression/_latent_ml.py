"""Maximum likelihood with Gaussian latent variables by adaptive quadrature.

The engine behind :func:`statspai.gsem`, :func:`statspai.xtheckman` and
:func:`statspai.mtreatreg`. Conditional on a vector ``u ~ N(0, I_q)`` that is
constant within a cluster, the responses are independent, each with a known
density in one or more linear indices

    eta_k = x_k' b_k + u' L_k

and a few ancillary parameters. The likelihood of a cluster is the integral
over ``u`` of the product of its densities. It is computed by Gauss-Hermite
quadrature centred at the posterior mean of ``u`` and scaled by its posterior
covariance (mean-variance adaptive quadrature, Stata's default
``intmethod(mvaghermite)``).

Reduced and structural parameters. The densities depend on the *reduced*
vector ``r = (b_1, ..., b_K, L, ancillaries)``, in which the cluster scores
are analytic. An estimator supplies a complex-safe map ``r(theta)`` from its
own parameters (loadings, latent variances and correlations, equality
constraints); the chain rule gives the scores in ``theta``. The Hessian is a
central difference of the exact scores at fixed quadrature nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, sparse

from ..exceptions import ConvergenceFailure, MethodIncompatibility, NumericalInstability
from ._fmm_families import Family
from ._ml_engine import _ascent_step

_LOG_2PI = float(np.log(2.0 * np.pi))
_H = 1e-30

#: ``(eta n x M x m, aux, grad) -> (log f n x M, d/d eta, [d/d aux])``
Density = Callable[
    [np.ndarray, np.ndarray, bool], Tuple[np.ndarray, np.ndarray, List[np.ndarray]]
]


def family_density(fam: Family, y: np.ndarray, extra: Any = None) -> Density:
    """A class density of :mod:`._fmm_families` with quadrature nodes in the
    place of its classes."""

    def parts(
        eta: np.ndarray, aux: np.ndarray, grad: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        E = eta if fam.m > 1 else eta[:, :, 0]
        A = np.repeat(np.asarray(aux)[:, None], E.shape[1], axis=1)
        return fam.parts(E, A, y, extra or {}, grad)

    return parts


def gaussian_density(y: np.ndarray) -> Density:
    """Normal with log standard deviation as ancillary parameter."""

    def parts(
        eta: np.ndarray, aux: np.ndarray, grad: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        z = (y[:, None] - eta[:, :, 0]) * np.exp(-aux[0])
        logf = -0.5 * _LOG_2PI - aux[0] - 0.5 * z * z
        return logf, (z * np.exp(-aux[0]))[:, :, None], [z * z - 1.0]

    return parts


def logit_density(y: np.ndarray) -> Density:
    def parts(
        eta: np.ndarray, aux: np.ndarray, grad: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        from scipy import special

        e = eta[:, :, 0]
        yc = y[:, None]
        logf = yc * e - np.logaddexp(0.0, e)
        return logf, (yc - special.expit(e))[:, :, None], []

    return parts


def poisson_density(y: np.ndarray) -> Density:
    from scipy import special

    lgy = special.gammaln(y + 1.0)[:, None]

    def parts(
        eta: np.ndarray, aux: np.ndarray, grad: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        e = eta[:, :, 0]
        mu = np.exp(e)
        yc = y[:, None]
        return yc * e - mu - lgy, (yc - mu)[:, :, None], []

    return parts


@dataclass
class Block:
    """One response: its rows, the design of each of its indices and the
    density of the observed values given the indices."""

    name: str
    rows: np.ndarray
    X: List[np.ndarray]
    density: Density
    aux: List[str] = field(default_factory=list)


class _Eval(NamedTuple):
    ll: np.ndarray  # per cluster
    post: np.ndarray  # clusters x nodes
    scores: Optional[np.ndarray]  # clusters x reduced parameters


class LatentModel:
    """Likelihood of a set of :class:`Block` that share ``q`` standard normal
    latent variables within each cluster."""

    def __init__(
        self,
        blocks: Sequence[Block],
        q: int,
        cluster: np.ndarray,
        weights: np.ndarray,
        points: int,
    ) -> None:
        self.blocks = list(blocks)
        self.q = int(q)
        self.cluster = np.asarray(cluster, dtype=int)
        self.C = int(self.cluster.max()) + 1
        self.w = np.asarray(weights, dtype=float)
        self.points = int(points)
        # layout of the reduced vector
        self.index: List[Tuple[int, int, slice]] = []  # block, position, slice
        pos = 0
        for b, bl in enumerate(self.blocks):
            for j, X in enumerate(bl.X):
                self.index.append((b, j, slice(pos, pos + X.shape[1])))
                pos += X.shape[1]
        self.K = len(self.index)
        self.load = slice(pos, pos + self.K * self.q)
        pos += self.K * self.q
        self.aux: List[slice] = []
        for bl in self.blocks:
            self.aux.append(slice(pos, pos + len(bl.aux)))
            pos += len(bl.aux)
        self.size = pos
        self._sum = []
        for bl in self.blocks:
            g = self.cluster[bl.rows]
            one = np.ones(g.size)
            self._sum.append(
                sparse.csr_matrix((one, (g, np.arange(g.size))), (self.C, g.size))
            )
        z, v = np.polynomial.hermite_e.hermegauss(self.points)
        grid = np.meshgrid(*([z] * self.q), indexing="ij")
        self.z = np.column_stack([g.ravel() for g in grid])
        wgrid = np.meshgrid(*([np.log(v)] * self.q), indexing="ij")
        # log of weight / standard normal kernel at the node
        self.logv = sum(g.ravel() for g in wgrid) + 0.5 * np.sum(self.z**2, axis=1)
        self.logv = self.logv - 0.5 * self.q * _LOG_2PI

    # -- integration points ----------------------------------------------
    def nodes(
        self, centre: np.ndarray, chol: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Points ``C x M x q`` and the log of weight times prior density."""
        u = centre[:, None, :] + np.einsum("cij,mj->cmi", chol, self.z)
        logdet = np.sum(np.log(np.einsum("cii->ci", chol)), axis=1)
        lw = self.logv[None, :] + logdet[:, None] - 0.5 * np.sum(u * u, axis=2)
        return u, lw

    def evaluate(
        self, r: np.ndarray, u: np.ndarray, lw: np.ndarray, grad: bool
    ) -> _Eval:
        """Log likelihood, posterior node weights and scores in ``r``."""
        L = r[self.load].reshape(self.K, self.q)
        M = u.shape[1]
        total = np.array(lw, dtype=float)
        kept = []
        for b, bl in enumerate(self.blocks):
            g = self.cluster[bl.rows]
            where = [(k, s) for k, (bb, _, s) in enumerate(self.index) if bb == b]
            eta = np.empty((bl.rows.size, M, len(where)))
            for j, (k, s) in enumerate(where):
                e = (bl.X[j] @ r[s])[:, None]
                if np.any(L[k]):
                    e = e + (u @ L[k])[g]
                eta[:, :, j] = e
            with np.errstate(all="ignore"):
                logf, dE, dA = bl.density(eta, r[self.aux[b]], grad)
            total += self._sum[b] @ np.where(np.isfinite(logf), logf, -np.inf)
            kept.append((g, where, dE, dA))
        top = total.max(axis=1, keepdims=True)
        with np.errstate(all="ignore"):
            post = np.exp(total - top)
            denom = post.sum(axis=1)
            ll = top[:, 0] + np.log(denom)
            post = post / denom[:, None]
        if not grad:
            return _Eval(ll, post, None)
        S = np.zeros((self.C, self.size))
        SL = np.zeros((self.C, self.K, self.q))
        for b, (g, where, dE, dA) in enumerate(kept):
            pr = post[g]
            agg = self._sum[b]
            for j, (k, s) in enumerate(where):
                pd_ = pr * dE[:, :, j]
                S[:, s] = agg @ (self.blocks[b].X[j] * pd_.sum(axis=1)[:, None])
                SL[:, k, :] = np.einsum("cm,cmj->cj", agg @ pd_, u)
            for a, dv in enumerate(dA):
                S[:, self.aux[b].start + a] = agg @ np.sum(pr * dv, axis=1)
        S[:, self.load] = SL.reshape(self.C, -1)
        return _Eval(ll, post, S)

    def _posterior_mode(self, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Mode of ``u`` given the data and the Cholesky factor of the
        inverse curvature there, by damped Newton steps."""
        L = r[self.load].reshape(self.K, self.q)

        def value(u: np.ndarray) -> np.ndarray:
            lw = -0.5 * np.sum(u * u, axis=1)[:, None]
            return self.evaluate(r, u[:, None, :], lw, False).ll

        def slope(u: np.ndarray) -> np.ndarray:
            out = -u.copy()
            for b, bl in enumerate(self.blocks):
                where = [(k, s) for k, (bb, _, s) in enumerate(self.index) if bb == b]
                g = self.cluster[bl.rows]
                eta = np.stack(
                    [bl.X[j] @ r[s] + (u @ L[k])[g] for j, (k, s) in enumerate(where)],
                    axis=1,
                )
                with np.errstate(all="ignore"):
                    _, dE, _ = bl.density(eta[:, None, :], r[self.aux[b]], True)
                out += self._sum[b] @ (dE[:, 0, :] @ L[[k for k, _ in where]])
            return np.nan_to_num(out)

        def curvature(u: np.ndarray) -> np.ndarray:
            h = 1e-5
            A: np.ndarray = np.empty((self.C, self.q, self.q))
            for j in range(self.q):
                d = np.zeros(self.q)
                d[j] = h
                A[:, :, j] = -(slope(u + d) - slope(u - d)) / (2.0 * h)
            A = 0.5 * (A + A.transpose(0, 2, 1))
            ev, U = np.linalg.eigh(A)
            # the prior alone has unit curvature; a density that is not log
            # concave may fall below it, never use less than a tenth
            return np.asarray(np.einsum("cij,cj,ckj->cik", U, np.maximum(ev, 0.1), U))

        u: np.ndarray = np.zeros((self.C, self.q))
        f = value(u)
        for _ in range(60):
            step = np.linalg.solve(curvature(u), slope(u)[:, :, None])[:, :, 0]
            step = np.clip(step, -4.0, 4.0)
            t = np.ones(self.C)
            for _half in range(20):
                cand = u + t[:, None] * step
                fc = value(cand)
                bad = ~(fc >= f - 1e-10 * (1.0 + np.abs(f)))
                if not bad.any():
                    break
                t[bad] *= 0.5
            take = fc >= f - 1e-10 * (1.0 + np.abs(f))
            u = np.where(take[:, None], cand, u)
            f = np.where(take, fc, f)
            if np.max(np.abs(step) * t[:, None]) < 1e-5:
                break
        return u, np.linalg.cholesky(np.linalg.inv(curvature(u)))

    def adapt(
        self,
        r: np.ndarray,
        start: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        sweeps: int = 12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mean and Cholesky factor of the posterior covariance of
        ``u`` in every cluster, by repeated quadrature."""
        centre, chol = self._posterior_mode(r) if start is None else start
        if self.points == 1:  # Laplace: stay at the mode
            return self._posterior_mode(r)
        for _ in range(sweeps):
            u, lw = self.nodes(centre, chol)
            post = self.evaluate(r, u, lw, False).post
            m = np.einsum("cm,cmj->cj", post, u)
            d = u - m[:, None, :]
            V = np.einsum("cm,cmi,cmj->cij", post, d, d)
            bad = ~np.isfinite(V).all(axis=(1, 2))
            dv = np.einsum("cii->ci", V)
            bad |= (dv <= 1e-12).any(axis=1)
            V[bad] = np.einsum("ij,kj->ik", np.eye(self.q), np.eye(self.q))
            m[bad] = 0.0
            V = V + 1e-12 * np.eye(self.q)
            new = np.linalg.cholesky(V)
            move = max(np.max(np.abs(m - centre)), np.max(np.abs(new - chol)))
            centre, chol = m, new
            if move < 1e-9:
                break
        return centre, chol


class SimulatedModel(LatentModel):
    """The same likelihood by simulation: the integral is the average over
    ``S`` fixed draws of ``u`` per cluster (``C x S x q``)."""

    def __init__(
        self,
        blocks: Sequence[Block],
        q: int,
        cluster: np.ndarray,
        weights: np.ndarray,
        draws: np.ndarray,
    ) -> None:
        super().__init__(blocks, q, cluster, weights, 1)
        self.draws = draws
        self.points = draws.shape[1]

    def nodes(
        self, centre: np.ndarray, chol: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        C, S, _ = self.draws.shape
        return self.draws, np.full((C, S), -np.log(S))

    def adapt(
        self,
        r: np.ndarray,
        start: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        sweeps: int = 12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        e = self.evaluate(r, *self.nodes(r, r), False)
        m = np.einsum("cs,csj->cj", e.post, self.draws)
        d = self.draws - m[:, None, :]
        V = np.einsum("cs,csi,csj->cij", e.post, d, d)
        return m, np.linalg.cholesky(V + 1e-12 * np.eye(self.q))


class LatentFit(NamedTuple):
    theta: np.ndarray
    ll: float
    scores: np.ndarray  # clusters x parameters, unweighted
    hessian: np.ndarray
    n_iter: int
    converged: bool
    centre: np.ndarray
    chol: np.ndarray


def jacobian(
    reduced: Callable[[np.ndarray], np.ndarray], theta: np.ndarray
) -> np.ndarray:
    """Jacobian of a complex-safe map by the complex step."""
    cols = []
    for j in range(theta.size):
        tc = theta.astype(complex)
        tc[j] += 1j * _H
        cols.append(np.imag(reduced(tc)) / _H)
    return np.column_stack(cols)


def _score_size(d: np.ndarray) -> np.ndarray:
    """Root of the outer product of the scores, 1 for a flat direction."""
    return np.sqrt(np.where(d > 0.0, d, 1.0))


def maximise_latent(
    model: LatentModel,
    reduced: Callable[[np.ndarray], np.ndarray],
    theta0: np.ndarray,
    *,
    maxiter: int,
    tol: float,
    who: str,
    readapt: bool = False,
) -> LatentFit:
    """Maximise the quadrature log likelihood over ``theta``.

    Quasi-Newton on fixed nodes in coordinates scaled by the outer product
    of the scores, with the nodes adapted again between runs; then Newton
    steps with the nodes adapted at every step, until Stata's
    ``g'(-H)^{-1} g`` is below ``tol``. The Hessian is taken at the final
    nodes (Stata ``gsem``), or with ``readapt`` at nodes that follow the
    parameters (Stata ``xtheckman``); the two meet as points are added.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    w = model.w

    def at(
        th: np.ndarray, nodes: Tuple[np.ndarray, np.ndarray], grad: bool = True
    ) -> Tuple[float, Any]:
        with np.errstate(all="ignore"):
            r = np.real(reduced(th))
            if not np.all(np.isfinite(r)):
                return -np.inf, None
            e = model.evaluate(r, *nodes, grad)
        ll = float(w @ e.ll)
        if not np.isfinite(ll):
            return -np.inf, None
        return ll, (e.scores @ jacobian(reduced, th) if grad else None)

    state = model.adapt(np.real(reduced(theta)))
    nodes = model.nodes(*state)
    ll, S = at(theta, nodes)
    if S is None:
        raise NumericalInstability(
            f"{who}: the log likelihood is not finite at the starting values.",
            recovery_hint="Rescale the covariates, or simplify the model.",
        )
    n_iter = 0
    for _ in range(40):
        G = (S * w[:, None]).T @ S
        d = _score_size(np.diag(G))
        ev, U = np.linalg.eigh(G / np.outer(d, d))
        T = (U / np.sqrt(np.maximum(ev, 1e-8 * ev.max()))) / d[:, None]

        def fun(phi: np.ndarray) -> Tuple[float, np.ndarray]:
            v, s = at(theta + T @ phi, nodes)
            if s is None:
                return 1e100, np.zeros(phi.size)
            return -v, -(T.T @ (w @ s))

        out = optimize.minimize(
            fun,
            np.zeros(theta.size),
            jac=True,
            method="BFGS",
            options={"maxiter": 60, "gtol": 1e-5},
        )
        n_iter += int(out.nit)
        theta = theta + T @ out.x
        state = model.adapt(np.real(reduced(theta)), state)
        nodes = model.nodes(*state)
        ll_new, S = at(theta, nodes)
        if S is None:  # the old centres no longer fit
            state = model.adapt(np.real(reduced(theta)))
            nodes = model.nodes(*state)
            ll_new, S = at(theta, nodes)
        if S is None:
            raise NumericalInstability(
                f"{who}: the log likelihood became infinite.",
                recovery_hint="Simplify the model or rescale the covariates.",
            )
        done = abs(ll_new - ll) < 1e-7 * (1.0 + abs(ll_new))
        ll = ll_new
        if done or n_iter >= maxiter:
            break

    def adapted(th: np.ndarray) -> Any:
        return model.nodes(*model.adapt(np.real(reduced(th)), state))

    def hessian(th: np.ndarray, nd: Any = None, final: bool = False) -> np.ndarray:
        H = np.empty((th.size, th.size))
        base = _score_size(np.diag((S * w[:, None]).T @ S))

        def slope(e: np.ndarray, h: float) -> np.ndarray:
            up = at(th + e, adapted(th + e) if nd is None else nd)[1]
            dn = at(th - e, adapted(th - e) if nd is None else nd)[1]
            if up is None or dn is None:
                raise NumericalInstability(
                    f"{who}: the Hessian cannot be computed at the estimate.",
                    recovery_hint="A parameter sits on the edge of its range; "
                    "drop a latent variable or an ancillary parameter.",
                )
            return np.asarray(w @ (up - dn) / (2.0 * h))

        for j in range(th.size):
            h = 1e-3 / base[j]  # a thousandth of a standard error, in any unit
            e = np.zeros(th.size)
            e[j] = h
            H[:, j] = slope(e, h)
            if final:  # cancel the h^2 term, which reaches 1e-5 in flat directions
                H[:, j] = (4.0 * slope(0.5 * e, 0.5 * h) - H[:, j]) / 3.0
        return 0.5 * (H + H.T)

    converged = False
    H = hessian(theta, nodes)
    crit = np.inf
    path: List[float] = []
    for k in range(60):
        g = w @ S
        step, concave = _ascent_step(H, g)
        last, crit = crit, float(g @ step)
        path.append(crit)
        if k >= 15 and crit > max(1e-4, 0.5 * min(path[:-10])):
            break  # ten steps without progress: the maximum is not interior
        if concave and crit < tol:
            converged = True
            if crit < 1e-18 or (k > 2 and crit > 0.25 * last):
                break
        big = float(np.max(np.abs(step) * np.sqrt(np.abs(np.diag(H)))))
        t = min(1.0, 20.0 / big) if big > 20.0 else 1.0
        moved = False
        for _ in range(25):
            cand = theta + t * step
            v = at(cand, nodes, grad=False)[0]
            if v >= ll - 1e-9 * (1.0 + abs(ll)):
                moved = True
                break
            t *= 0.5
        if not moved:
            break
        theta = cand
        n_iter += 1
        state = model.adapt(np.real(reduced(theta)), state)
        nodes = model.nodes(*state)
        ll, S = at(theta, nodes)
        if crit > 1e-6 or not concave:
            H = hessian(theta, nodes)
    if not converged:
        raise ConvergenceFailure(
            f"{who}: no convergence after {n_iter} iterations "
            f"(g'(-H)^-1 g = {crit:.3g}).",
            recovery_hint="The latent variances or loadings may be weakly "
            "identified; fix one, drop a latent variable, or raise intpoints.",
            diagnostics={"loglik": ll, "theta": theta.tolist()},
        )
    H = hessian(theta, None if readapt else nodes, final=True)
    return LatentFit(theta, ll, S, H, n_iter, converged, *state)


def cholesky_small(V: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor written out, so that it is complex-safe."""
    q = V.shape[0]
    L = np.zeros_like(V)
    for i in range(q):
        for j in range(i + 1):
            s = V[i, j] - sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                if np.real(s) <= 0:
                    return np.full_like(V, np.nan)
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def check_points(points: Any, q: int, who: str) -> int:
    if isinstance(points, bool) or int(points) != points or not 1 <= points <= 195:
        raise MethodIncompatibility(
            f"{who}: intpoints must be an integer from 1 to 195; got {points!r}.",
            recovery_hint="7 is the default; 15 or 30 for a check.",
        )
    if int(points) ** q > 20000:
        raise MethodIncompatibility(
            f"{who}: {int(points)} points in each of {q} latent dimensions are "
            f"{int(points) ** q} evaluations per cluster.",
            recovery_hint="Use fewer latent variables or fewer points.",
        )
    return int(points)
