"""Adaptive Gauss-Hermite quadrature for parametric survival models with
Gaussian random effects (the numerical core of :func:`sp.mestreg`).

With ``u = L v``, ``v ~ N(0, I)`` and ``G = L L'`` the covariance of the
random effects, group ``j`` contributes

    ``log int exp{ sum_i l_ij(x_ij'b + z_ij'L v) } phi(v) dv``,

``l_ij`` being ``d log f + (1 - d) log S - log S(entry)``. The integral is
evaluated on nodes ``v = m_j + C_j x_k`` that follow the group's integrand:

* ``mvaghermite``: ``m_j`` and ``C_j C_j'`` are the posterior mean and
  covariance of ``v``, computed by the same rule and iterated to a fixed
  point (Stata's default);
* ``mcaghermite``: the posterior mode and the inverse curvature there;
* ``laplace``: the mode-curvature rule with one point.

For a given set of nodes the likelihood is complex-step safe, so scores
and Hessian come from ``regression/_optim_helpers.py`` with the nodes held
fixed, and the nodes are refreshed at every Newton step. That is what
Stata does: the two agree to 1e-10 at seven points, where the rule itself
is off by 1e-4. With one point the node carries the whole dependence on
the parameters, so the Laplace likelihood is differentiated through the
mode and the curvature (:meth:`FrailtyLikelihood.laplace`).

All arrays carry an axis ``M`` for the nodes of an outer level (length one
in a two-level model): a nested random intercept is integrated by the same
code, conditioning the inner level on each outer node.
"""

from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy import special

from . import _families as fam

_LOG_2PI = float(np.log(2.0 * np.pi))


class Nodes(NamedTuple):
    """Quadrature points (``v`` scale) and log weights of both levels."""

    inner: np.ndarray  # (J, M, K, q)
    inner_logw: np.ndarray  # (J, M, K)
    outer: Optional[np.ndarray]  # (C, M)
    outer_logw: Optional[np.ndarray]  # (C, M)


def logsumexp(a: np.ndarray) -> np.ndarray:
    """Over the last axis; complex-step safe."""
    m = np.max(np.real(a), axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.asarray(m[..., 0] + np.log(np.sum(np.exp(a - m), axis=-1)))


def hermite_rule(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes ``x`` and log weights for ``int g(x) dx`` where ``g`` is close
    to a normal density: ``log w + x^2 / 2`` of the probabilists' rule."""
    x, w = special.roots_hermitenorm(k)
    return np.asarray(x), np.asarray(np.log(w) + 0.5 * x * x)


def tensor_rule(k: int, q: int) -> Tuple[np.ndarray, np.ndarray]:
    """``k ** q`` product rule: nodes ``(K, q)`` and log weights ``(K,)``."""
    x, lw = hermite_rule(k)
    grid = np.stack(np.meshgrid(*([x] * q), indexing="ij"), axis=-1).reshape(-1, q)
    lws = np.stack(np.meshgrid(*([lw] * q), indexing="ij"), axis=-1).reshape(-1, q)
    return grid, lws.sum(axis=1)


def eta_derivatives(
    family: str,
    metric: str,
    t: np.ndarray,
    event: np.ndarray,
    t0: Optional[np.ndarray],
    eta: np.ndarray,
    anc: Tuple[Any, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    """First and second derivative of the row log-likelihood in ``eta``."""

    def log_s(time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Derivatives of ``log S`` in ``eta``."""
        log_f, log_S = fam.family_parts(family, metric, time, eta, anc)
        if metric == "ph":
            return log_S, log_S  # -H, and d H / d eta = H
        s = 1.0 if family == "exponential" else np.exp(anc[0])
        h = np.exp(log_f - log_S + (anc[0] if family != "exponential" else 0.0))
        h = h * time  # hazard of w = (log t - eta) / s
        a, _ = log_f_w(time)
        return h / s, -h * (a + h) / s**2

    def log_f_w(time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Derivatives of the log density in ``w``."""
        s = 1.0 if family == "exponential" else np.exp(anc[0])
        w = (np.log(time) - eta) / s
        if family in ("exponential", "weibull"):
            e = np.exp(w)
            return 1.0 - e, -e
        if family == "lognormal":
            return -w, np.full_like(w, -1.0)
        if family == "loglogistic":
            F = 1.0 / (1.0 + np.exp(-w))
            return 1.0 - 2.0 * F, -2.0 * F * (1.0 - F)
        e = np.exp(s * w)  # gamma: kappa = s
        return -(e - 1.0) / s, -e

    with np.errstate(over="ignore", invalid="ignore"):
        d1, d2 = log_s(t)
        if metric == "ph":
            d1 = d1 + event
        else:
            s = 1.0 if family == "exponential" else np.exp(anc[0])
            a, b = log_f_w(t)
            d1 = np.where(event, -a / s, d1)
            d2 = np.where(event, b / s**2, d2)
        if t0 is not None:
            entered = t0 > 0
            e1, e2 = log_s(np.where(entered, t0, 1.0))
            d1 = d1 - np.where(entered, e1, 0.0)
            d2 = d2 - np.where(entered, e2, 0.0)
    return np.asarray(d1), np.asarray(d2)


class FrailtyLikelihood:
    """Marginal likelihood of rows sorted by (outer group,) inner group."""

    def __init__(
        self,
        family: str,
        metric: str,
        t: np.ndarray,
        event: np.ndarray,
        t0: Optional[np.ndarray],
        Z: np.ndarray,
        starts: np.ndarray,
        outer_starts: Optional[np.ndarray],
        points: int,
        method: str,
        outer_points: int = 7,
    ) -> None:
        self.family, self.metric = family, metric
        self.t, self.event = t, event.astype(bool)
        self.t0 = t0 if t0 is not None and np.any(t0 > 0) else None
        self.Z = Z
        self.q = Z.shape[1]
        self.starts = starts
        self.J = len(starts)
        counts = np.diff(np.append(starts, len(t)))
        self.gidx = np.repeat(np.arange(self.J), counts)
        self.outer_starts = outer_starts
        if outer_starts is not None:
            width = np.diff(np.append(outer_starts, self.J))
            self.cidx = np.repeat(np.arange(len(outer_starts)), width)
        self.method = method
        k = 1 if method == "laplace" else points
        self.x, self.lw = tensor_rule(k, self.q)
        self.xo, self.lwo = hermite_rule(outer_points)

    # -- rows ---------------------------------------------------------------
    def rows(self, eta: np.ndarray, anc: Tuple[Any, ...]) -> np.ndarray:
        """Row log-likelihood at ``eta`` of shape ``(n, ...)``."""
        extra = (1,) * (eta.ndim - 1)
        t = self.t.reshape((-1,) + extra)
        ev = self.event.reshape((-1,) + extra)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            log_f, log_S = fam.family_parts(self.family, self.metric, t, eta, anc)
            out = np.where(ev, log_f, log_S)
            if self.t0 is not None:
                t0 = self.t0.reshape((-1,) + extra)
                at = np.where(t0 > 0, t0, 1.0)
                _, log_S0 = fam.family_parts(self.family, self.metric, at, eta, anc)
                out = out - np.where(t0 > 0, log_S0, 0.0)
        return np.asarray(np.where(np.isnan(out), -np.inf, out))

    def by_group(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(np.add.reduceat(rows, self.starts, axis=0))

    def integrand(
        self, eta0: np.ndarray, L: np.ndarray, anc: Tuple[Any, ...], v: np.ndarray
    ) -> np.ndarray:
        """``sum_i l_ij + log phi(v)`` at nodes ``v`` of shape (J, M, K, q)."""
        u = v @ L.T
        shift = np.einsum("nq,nmkq->nmk", self.Z, u[self.gidx])
        total = self.by_group(self.rows(eta0[:, :, None] + shift, anc))
        return np.asarray(
            total - 0.5 * np.sum(v * v, axis=-1) - 0.5 * self.q * _LOG_2PI
        )

    # -- adaptation -----------------------------------------------------------
    def _curvature(
        self, eta0: np.ndarray, L: np.ndarray, anc: Tuple[Any, ...], v: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Gradient and negative Hessian of the integrand in ``v``."""
        ZL = self.Z @ L
        eta = eta0 + np.einsum("nq,nmq->nm", ZL, v[self.gidx])
        d1, d2 = eta_derivatives(
            self.family,
            self.metric,
            self.t[:, None],
            self.event[:, None],
            None if self.t0 is None else self.t0[:, None],
            eta,
            anc,
        )
        g = self.by_group(d1[:, :, None] * ZL[:, None, :]) - v
        outer = ZL[:, :, None] * ZL[:, None, :]
        H = np.eye(self.q) - self.by_group(d2[:, :, None, None] * outer[:, None])
        return g, H

    def modes(
        self, eta0: np.ndarray, L: np.ndarray, anc: Tuple[Any, ...]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mode ``(J, M, q)`` of the integrand and the Cholesky factor of
        its inverse curvature, by Newton with step halving."""
        v = np.zeros((self.J, eta0.shape[1], self.q))

        def curvature(point: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return self._curvature(eta0, L, anc, point)

        def height(point: np.ndarray) -> np.ndarray:
            return np.asarray(self.integrand(eta0, L, anc, point[:, :, None])[..., 0])

        here = height(v)
        for _ in range(100):
            g, H = curvature(v)
            step = np.linalg.solve(H, g[..., None])[..., 0]
            scale = np.ones(v.shape[:2])
            for _half in range(40):
                new = v + scale[..., None] * step
                there = height(new)
                bad = ~(there >= here - 1e-12 * (1.0 + np.abs(here)))
                if not bad.any():
                    break
                scale = np.where(bad, 0.5 * scale, scale)
            v, here = new, there
            if np.max(np.abs(scale[..., None] * step)) < 1e-10:
                break
        _, H = curvature(v)
        C = np.linalg.cholesky(np.linalg.inv(H))
        return v, C

    def _place(self, m: np.ndarray, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = m[:, :, None, :] + np.einsum("jmqr,kr->jmkq", C, self.x)
        logdet = np.log(np.abs(np.einsum("jmqq->jmq", C))).sum(axis=-1)
        return v, logdet[:, :, None] + self.lw

    def adapt_inner(
        self, eta0: np.ndarray, L: np.ndarray, anc: Tuple[Any, ...]
    ) -> Tuple[np.ndarray, np.ndarray]:
        m, C = self.modes(eta0, L, anc)
        v, logw = self._place(m, C)
        if self.method != "mvaghermite" or len(self.x) == 1:
            return v, logw
        for _ in range(200):
            a = self.integrand(eta0, L, anc, v) + logw
            p = np.exp(a - logsumexp(a)[..., None])
            m_new = np.einsum("jmk,jmkq->jmq", p, v)
            dev = v - m_new[:, :, None, :]
            S = np.einsum("jmk,jmkq,jmkr->jmqr", p, dev, dev)
            try:
                C_new = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                break  # a degenerate group keeps its mode-curvature nodes
            change = max(np.max(np.abs(m_new - m)), np.max(np.abs(C_new - C)))
            m, C = m_new, C_new
            v, logw = self._place(m, C)
            if change < 1e-9:
                break
        return v, logw

    def adapt(
        self,
        eta0: np.ndarray,
        L: np.ndarray,
        anc: Tuple[Any, ...],
        sd_outer: Optional[float],
    ) -> Nodes:
        """Nodes of every level at the given (real) parameters."""
        if self.outer_starts is None or sd_outer is None:
            v, logw = self.adapt_inner(eta0[:, None], L, anc)
            return Nodes(v, logw, None, None)
        n_c = len(self.outer_starts)
        m, s = np.zeros(n_c), np.ones(n_c)
        for _ in range(100):
            vo = m[:, None] + s[:, None] * self.xo
            lwo = np.log(s)[:, None] + self.lwo
            eta = eta0[:, None] + sd_outer * vo[self.cidx[self.gidx]]
            v, logw = self.adapt_inner(eta, L, anc)
            inner = logsumexp(self.integrand(eta, L, anc, v) + logw)
            a = np.add.reduceat(inner, self.outer_starts, axis=0)
            a = a - 0.5 * vo * vo - 0.5 * _LOG_2PI + lwo
            p = np.exp(a - logsumexp(a)[:, None])
            m_new = np.sum(p * vo, axis=1)
            s_new = np.sqrt(np.sum(p * (vo - m_new[:, None]) ** 2, axis=1))
            change = max(np.max(np.abs(m_new - m)), np.max(np.abs(s_new - s)))
            if change < 1e-9:
                break
            m, s = m_new, s_new
        return Nodes(v, logw, vo, lwo)

    # -- likelihood -----------------------------------------------------------
    def laplace(
        self, eta0: np.ndarray, L: np.ndarray, anc: Tuple[Any, ...]
    ) -> np.ndarray:
        """Laplace log-likelihood of each group, complex-step safe in the
        parameters: from the mode at their real part, one Newton step with
        the complex gradient is the first-order move of the mode."""
        real_anc = tuple(np.real(a) for a in anc)
        mode, _ = self.modes(np.real(eta0)[:, None], np.real(L), real_anc)
        v: np.ndarray = mode
        if any(np.iscomplexobj(a) for a in (eta0, L, *anc)):
            g, _ = self._curvature(eta0[:, None], L, anc, mode)
            _, H_real = self._curvature(
                np.real(eta0)[:, None], np.real(L), real_anc, mode
            )
            v = mode + 1j * np.linalg.solve(H_real, np.imag(g)[..., None])[..., 0]
        _, H = self._curvature(eta0[:, None], L, anc, v)
        sign, logdet = np.linalg.slogdet(H[:, 0])
        if np.iscomplexobj(H):
            logdet = logdet + 1j * np.angle(sign)
        top = self.integrand(eta0[:, None], L, anc, v[:, :, None])[:, 0, 0]
        return np.asarray(top + 0.5 * self.q * _LOG_2PI - 0.5 * logdet)

    def loglik(
        self,
        eta0: np.ndarray,
        L: np.ndarray,
        anc: Tuple[Any, ...],
        sd_outer: Any,
        nodes: Nodes,
    ) -> np.ndarray:
        """Log-likelihood of each top-level group on fixed nodes."""
        if self.method == "laplace":
            return self.laplace(eta0, L, anc)
        if nodes.outer is None or nodes.outer_logw is None:
            a = self.integrand(eta0[:, None], L, anc, nodes.inner)
            return np.asarray(logsumexp(a + nodes.inner_logw)[:, 0])
        eta = eta0[:, None] + sd_outer * nodes.outer[self.cidx[self.gidx]]
        a = self.integrand(eta, L, anc, nodes.inner) + nodes.inner_logw
        inner = logsumexp(a)
        total = np.add.reduceat(inner, np.asarray(self.outer_starts), axis=0)
        vo = nodes.outer
        return logsumexp(total - 0.5 * vo * vo - 0.5 * _LOG_2PI + nodes.outer_logw)

    def posterior(
        self,
        eta0: np.ndarray,
        L: np.ndarray,
        anc: Tuple[Any, ...],
        sd_outer: Optional[float],
        nodes: Nodes,
    ) -> List[np.ndarray]:
        """Empirical Bayes means and standard deviations of the random
        effects: ``[inner mean (J, q), inner sd, outer mean (C,), outer sd]``
        (the last two only in a nested model)."""
        eta = eta0[:, None]
        if nodes.outer is not None:
            eta = eta + float(sd_outer or 0.0) * nodes.outer[self.cidx[self.gidx]]
        a = self.integrand(eta, L, anc, nodes.inner) + nodes.inner_logw
        inner = logsumexp(a)
        p = np.exp(a - inner[..., None])
        u = nodes.inner @ L.T
        m1 = np.einsum("jmk,jmkq->jmq", p, u)
        m2 = np.einsum("jmk,jmkq->jmq", p, u * u)
        if nodes.outer is None or nodes.outer_logw is None:
            mean = m1[:, 0]
            return [mean, np.sqrt(np.maximum(m2[:, 0] - mean**2, 0.0))]
        vo = nodes.outer
        b = np.add.reduceat(inner, np.asarray(self.outer_starts), axis=0)
        b = b - 0.5 * vo * vo + nodes.outer_logw
        po = np.exp(b - logsumexp(b)[:, None])
        wide = po[self.cidx]
        mean = np.einsum("jm,jmq->jq", wide, m1)
        second = np.einsum("jm,jmq->jq", wide, m2)
        sd_o = float(sd_outer or 0.0)
        om = sd_o * np.sum(po * vo, axis=1)
        o2 = sd_o**2 * np.sum(po * vo * vo, axis=1)
        return [
            mean,
            np.sqrt(np.maximum(second - mean**2, 0.0)),
            om,
            np.sqrt(np.maximum(o2 - om**2, 0.0)),
        ]
