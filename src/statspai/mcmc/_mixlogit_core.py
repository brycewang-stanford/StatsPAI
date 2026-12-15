"""
Sampler of the hierarchical multinomial logit, ``sp.bayes_mixlogit``.

``u_ij = x_ij' T(beta_i) + w_ij' alpha + e_ij`` with type-I extreme value
``e``, ``beta_i = Delta' z_i + t_i`` and ``t_i`` from a normal, a finite
mixture of normals or a Dirichlet process mixture. One iteration

1. moves every unit's ``beta_i`` by a random-walk Metropolis step whose
   covariance combines the unit's information with its component's prior
   (Rossi, Allenby and McCulloch 2005, section 5.4);
2. draws the allocations with the component parameters integrated out, the
   components, ``Delta`` and the hyperparameters from their conditionals;
3. moves ``alpha`` by random-walk Metropolis;
4. shifts all units together with the component means (or with a row of
   ``Delta``), and rescales the units' deviations together with the
   covariances. These two moves change the likelihood and leave the
   distribution of ``beta_i`` given its parents unchanged, so they travel
   far when units carry little information of their own.

Step sizes and the units' information matrices adapt in the burn-in only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg

from ._mvn_core import MixtureDraws, NormalMixture

DISTRIBUTIONS = ("normal", "lognormal", "censored_normal", "johnson_sb")
_KERNEL: Dict[str, Any] = {}


def transform(beta: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Coefficients from the underlying normals; last axis = coefficient."""
    out = np.array(beta, dtype=float)
    for j in np.flatnonzero(dist):
        b = out[..., j]
        if dist[j] == 1:
            out[..., j] = np.exp(b)
        elif dist[j] == 2:
            out[..., j] = np.maximum(b, 0.0)
        else:
            out[..., j] = 1.0 / (1.0 + np.exp(-b))
    return out


def _coef_py(b: float, code: int) -> float:
    if code == 0:
        return b
    if code == 1:
        return float(np.exp(b))
    if code == 2:
        return max(b, 0.0)
    return float(1.0 / (1.0 + np.exp(-b)))


def _unit_ll_py(
    i: int,
    c: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    case_ptr: np.ndarray,
    unit_ptr: np.ndarray,
    chosen: np.ndarray,
) -> float:
    """Log likelihood of unit ``i`` at the coefficients ``c``."""
    K = X.shape[1]
    total = 0.0
    for t in range(unit_ptr[i], unit_ptr[i + 1]):
        ref = chosen[t]
        s = 0.0
        for r in range(case_ptr[t], case_ptr[t + 1]):
            v = offset[r] - offset[ref]
            for k in range(K):
                v += (X[r, k] - X[ref, k]) * c[k]
            s += np.exp(v)
        total -= np.log(s)
    return total


def _all_ll_py(
    beta: np.ndarray,
    dist: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    case_ptr: np.ndarray,
    unit_ptr: np.ndarray,
    chosen: np.ndarray,
    out: np.ndarray,
    coef: Any,
    unit_ll: Any,
) -> None:
    N, K = beta.shape
    c = np.empty(K)
    for i in range(N):
        for k in range(K):
            c[k] = coef(beta[i, k], dist[k])
        out[i] = unit_ll(i, c, X, offset, case_ptr, unit_ptr, chosen)


def _info_py(
    beta: np.ndarray,
    dist: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    case_ptr: np.ndarray,
    unit_ptr: np.ndarray,
    H: np.ndarray,
    coef: Any,
) -> None:
    """Information of every unit at ``beta`` (into ``H``)."""
    N, K = beta.shape
    c = np.empty(K)
    d = np.empty(K)
    mean = np.empty(K)
    for i in range(N):
        for k in range(K):
            c[k] = coef(beta[i, k], dist[k])
            if dist[k] == 0:
                d[k] = 1.0
            elif dist[k] == 1:
                d[k] = c[k]
            elif dist[k] == 2:
                d[k] = 1.0 if beta[i, k] > 0 else 0.0
            else:
                d[k] = c[k] * (1.0 - c[k])
        H[i] = 0.0
        for t in range(unit_ptr[i], unit_ptr[i + 1]):
            top = -np.inf
            for r in range(case_ptr[t], case_ptr[t + 1]):
                v = offset[r]
                for k in range(K):
                    v += X[r, k] * c[k]
                top = max(top, v)
            s = 0.0
            for k in range(K):
                mean[k] = 0.0
            for r in range(case_ptr[t], case_ptr[t + 1]):
                v = offset[r] - top
                for k in range(K):
                    v += X[r, k] * c[k]
                p = np.exp(v)
                s += p
                for k in range(K):
                    mean[k] += p * X[r, k]
            for r in range(case_ptr[t], case_ptr[t + 1]):
                v = offset[r] - top
                for k in range(K):
                    v += X[r, k] * c[k]
                p = np.exp(v) / s
                for a in range(K):
                    xa = (X[r, a] - mean[a] / s) * d[a]
                    for b in range(K):
                        H[i, a, b] += p * xa * (X[r, b] - mean[b] / s) * d[b]


def _unit_step_py(
    beta: np.ndarray,
    ll: np.ndarray,
    m: np.ndarray,
    comp: np.ndarray,
    Sinv: np.ndarray,
    H: np.ndarray,
    step: np.ndarray,
    eps: np.ndarray,
    logu: np.ndarray,
    prob: np.ndarray,
    dist: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    case_ptr: np.ndarray,
    unit_ptr: np.ndarray,
    chosen: np.ndarray,
    coef: Any,
    unit_ll: Any,
) -> None:
    """One Metropolis step for every unit, in place."""
    N, K = beta.shape
    L = np.zeros((K, K))
    new = np.empty(K)
    c = np.empty(K)
    for i in range(N):
        P = Sinv[comp[i]]
        for a in range(K):
            for b in range(a + 1):
                t = H[i, a, b] + P[a, b]
                for q in range(b):
                    t -= L[a, q] * L[b, q]
                if a == b:
                    L[a, a] = np.sqrt(t)
                else:
                    L[a, b] = t / L[b, b]
        for a in range(K - 1, -1, -1):
            t = eps[i, a]
            for q in range(a + 1, K):
                t -= L[q, a] * new[q]
            new[a] = t / L[a, a]
        quad = 0.0
        for a in range(K):
            new[a] = beta[i, a] + step[i] * new[a]
        for a in range(K):
            for b in range(K):
                quad += P[a, b] * (
                    (new[a] - m[i, a]) * (new[b] - m[i, b])
                    - (beta[i, a] - m[i, a]) * (beta[i, b] - m[i, b])
                )
        for a in range(K):
            c[a] = coef(new[a], dist[a])
        cand = unit_ll(i, c, X, offset, case_ptr, unit_ptr, chosen)
        lr = cand - ll[i] - 0.5 * quad
        if not np.isfinite(lr):
            prob[i] = 0.0
            continue
        prob[i] = np.exp(min(lr, 0.0))
        if logu[i] < lr:
            ll[i] = cand
            for a in range(K):
                beta[i, a] = new[a]


def _kernels() -> Dict[str, Any]:
    if not _KERNEL:
        from numba import njit

        for name, fn in (
            ("coef", _coef_py),
            ("unit_ll", _unit_ll_py),
            ("all_ll", _all_ll_py),
            ("info", _info_py),
            ("unit_step", _unit_step_py),
        ):
            _KERNEL[name] = njit(cache=True)(fn)
    return _KERNEL


@dataclass
class ChoicePanel:
    """Choice rows sorted by unit and case."""

    X: np.ndarray  #: rows x random coefficients
    W: np.ndarray  #: rows x fixed coefficients
    case_ptr: np.ndarray  #: first row of every case, and the end
    unit_ptr: np.ndarray  #: first case of every unit, and the end
    chosen: np.ndarray  #: row of the chosen alternative of every case
    Z: np.ndarray  #: units x unit regressors, demeaned
    dist: np.ndarray  #: code of every random coefficient's distribution

    def ll(self, beta: np.ndarray, offset: np.ndarray) -> np.ndarray:
        kern = _kernels()
        out = np.empty(len(beta))
        kern["all_ll"](
            beta,
            self.dist,
            self.X,
            offset,
            self.case_ptr,
            self.unit_ptr,
            self.chosen,
            out,
            kern["coef"],
            kern["unit_ll"],
        )
        return out

    def info(self, beta: np.ndarray, offset: np.ndarray) -> np.ndarray:
        kern = _kernels()
        K = beta.shape[1]
        H = np.empty((len(beta), K, K))
        kern["info"](
            beta,
            self.dist,
            self.X,
            offset,
            self.case_ptr,
            self.unit_ptr,
            H,
            kern["coef"],
        )
        return H


@dataclass
class HBSampler:
    """State and transition of the hierarchical logit."""

    data: ChoicePanel
    mix: NormalMixture
    delta0: np.ndarray  #: prior mean of Delta (nz x K)
    delta_prec: np.ndarray  #: prior precision of vec(Delta), (nz K)^2
    fixed0: np.ndarray
    fixed_prec: np.ndarray
    fixed_cov: np.ndarray  #: shape of the proposal of alpha
    beta: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    alpha: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Delta: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    H: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    steps: Dict[str, np.ndarray] = field(default_factory=dict)
    count: int = 0

    KEYS = ("beta", "alpha", "Delta", "H", "count")

    def start(
        self, rng: np.random.Generator, beta: np.ndarray, alpha: np.ndarray
    ) -> None:
        N, K = len(self.data.unit_ptr) - 1, self.data.X.shape[1]
        nz = self.data.Z.shape[1]
        self.beta = np.tile(beta, (N, 1)) + 0.1 * rng.standard_normal((N, K))
        self.alpha = alpha.copy()
        self.Delta = np.zeros((nz, K))
        self.steps = {
            "unit": np.full(N, 2.38 / np.sqrt(K)),
            "fixed": np.array([2.38 / np.sqrt(max(len(alpha), 1))]),
            "shift": np.full(1 + nz, 2.38 / np.sqrt(K)),
            "scale": np.full(K, 0.1),
        }
        self.H = self.data.info(self.beta, self.offset)
        self.mix.start(self.beta, 3)
        self.prepare()

    def prepare(self) -> None:
        self.ll = self.data.ll(self.beta, self.offset)
        self._window = np.zeros_like(self.beta)
        self._seen = 0

    @property
    def offset(self) -> np.ndarray:
        return np.asarray(self.data.W @ self.alpha)

    def get_state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            k: np.copy(getattr(self, k)) if k != "count" else self.count
            for k in self.KEYS
        }
        out["steps"] = {k: v.copy() for k, v in self.steps.items()}
        out["mix"] = self.mix.get_state()
        return out

    def set_state(self, st: Dict[str, Any]) -> None:
        for k in self.KEYS:
            val = st[k]
            setattr(self, k, val if k == "count" else np.array(val, dtype=float))
        self.steps = {k: np.array(v) for k, v in st["steps"].items()}
        self.mix.set_state(st["mix"])
        self.prepare()

    # ------------------------------------------------------------------
    def _adapt(self, key: str, j: Any, prob: Any, target: float, t: int) -> None:
        rate = min(0.5, 4.0 / np.sqrt(t + 1.0))
        self.steps[key][j] *= np.exp(rate * (prob - target))

    def sweep(
        self, rng: np.random.Generator, adapt: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One iteration; ``adapt = (iteration, burn-in length)`` tunes the
        proposals. Returns the component means and covariances."""
        d, mix = self.data, self.mix
        N, K = self.beta.shape
        # 2. mixing distribution of the units
        resid = self.beta - d.Z @ self.Delta
        mix.sweep(rng, resid)
        mu, Sigma = mix.components(rng, resid)
        mix.update_hyper(rng, mu, Sigma)
        used = np.flatnonzero(~np.isnan(mu[:, 0]))
        Sinv = np.zeros_like(Sigma)
        Sinv[used] = np.linalg.inv(Sigma[used])
        Sinv = 0.5 * (Sinv + np.swapaxes(Sinv, 1, 2))
        if d.Z.shape[1]:
            self._draw_delta(rng, mu, Sinv)
        m = mu[mix.z] + d.Z @ self.Delta
        # 1. units
        offset = self.offset
        kern = _kernels()
        prob = np.empty(N)
        kern["unit_step"](
            self.beta,
            self.ll,
            m,
            mix.z,
            np.ascontiguousarray(Sinv),
            self.H,
            self.steps["unit"],
            rng.standard_normal((N, K)),
            np.log(rng.random(N)),
            prob,
            d.dist,
            d.X,
            offset,
            d.case_ptr,
            d.unit_ptr,
            d.chosen,
            kern["coef"],
            kern["unit_ll"],
        )
        self.accept = float(prob.mean())
        if adapt is not None:
            self._adapt("unit", slice(None), prob, 0.35, adapt[0])
        # 3. fixed coefficients
        if len(self.alpha):
            self._move_fixed(rng, adapt)
        # 4. joint moves
        self._shift(rng, 0, mu, Sinv, used, adapt)
        nz = d.Z.shape[1]
        if nz:
            self._shift(rng, 1 + self.count % nz, mu, Sinv, used, adapt)
        self._rescale(rng, self.count % K, mu, Sigma, Sinv, used, adapt)
        self.count += 1
        if adapt is not None:
            self._learn_information(*adapt)
        return mu, Sigma

    def _learn_information(self, it: int, burnin: int) -> None:
        """The units' information at their running mean, refreshed four
        times in the first three quarters of the burn-in."""
        if it >= 0.75 * burnin:
            return
        self._window += self.beta
        self._seen += 1
        edge = max(int(0.1875 * burnin), 20)
        if self._seen >= edge:
            self.H = self.data.info(self._window / self._seen, self.offset)
            self._window[:] = 0.0
            self._seen = 0

    def _draw_delta(
        self, rng: np.random.Generator, mu: np.ndarray, Sinv: np.ndarray
    ) -> None:
        Z, K = self.data.Z, self.beta.shape[1]
        nz = Z.shape[1]
        prec = self.delta_prec.copy()
        rhs = self.delta_prec @ self.delta0.reshape(-1)
        resid = self.beta - mu[self.mix.z]
        for k in np.flatnonzero(self.mix.cnt > 0.5):
            at = self.mix.z == k
            prec += np.kron(Z[at].T @ Z[at], Sinv[k])
            rhs += (Z[at].T @ resid[at] @ Sinv[k]).reshape(-1)
        L = linalg.cholesky(prec, lower=True)
        mean = linalg.cho_solve((L, True), rhs)
        eps = linalg.solve_triangular(L.T, rng.standard_normal(nz * K), lower=False)
        self.Delta = (mean + eps).reshape(nz, K)

    def _decide(
        self,
        rng: np.random.Generator,
        beta: np.ndarray,
        offset: np.ndarray,
        log_prior: float,
        key: str,
        j: int,
        target: float,
        adapt: Optional[Tuple[int, int]],
    ) -> bool:
        ll = self.data.ll(beta, offset)
        lr = float(ll.sum() - self.ll.sum()) + log_prior
        lr = lr if np.isfinite(lr) else -np.inf
        if adapt is not None:
            self._adapt(key, j, float(np.exp(min(lr, 0.0))), target, adapt[0])
        if np.log(rng.random()) < lr:
            self.beta, self.ll = beta, ll
            return True
        return False

    def _move_fixed(self, rng: np.random.Generator, adapt: Any) -> None:
        k = len(self.alpha)
        L = linalg.cholesky(self.fixed_cov, lower=True)
        new = self.alpha + self.steps["fixed"][0] * (L @ rng.standard_normal(k))
        old_dev, new_dev = self.alpha - self.fixed0, new - self.fixed0
        prior = -0.5 * float(
            new_dev @ self.fixed_prec @ new_dev - old_dev @ self.fixed_prec @ old_dev
        )
        if self._decide(
            rng, self.beta, self.data.W @ new, prior, "fixed", 0, 0.3, adapt
        ):
            self.alpha = new

    def _shift(
        self,
        rng: np.random.Generator,
        j: int,
        mu: np.ndarray,
        Sinv: np.ndarray,
        used: np.ndarray,
        adapt: Any,
    ) -> None:
        """Move all units with the component means (``j = 0``) or with row
        ``j - 1`` of ``Delta``."""
        K = self.beta.shape[1]
        w = np.ones(len(self.beta)) if j == 0 else self.data.Z[:, j - 1]
        info = np.einsum("i,iab->ab", w * w, self.H)
        info += 1e-8 * np.trace(info) / K * np.eye(K) + 1e-10 * np.eye(K)
        L = linalg.cholesky(info, lower=True)
        step = self.steps["shift"][j] * linalg.solve_triangular(
            L.T, rng.standard_normal(K), lower=False
        )
        if j == 0:
            dev = mu[used] - self.mix.m0
            change = np.einsum(
                "ka,kab,kb->", dev + step, Sinv[used], dev + step
            ) - np.einsum("ka,kab,kb->", dev, Sinv[used], dev)
            prior = -0.5 * self.mix.a * float(change)
        else:
            Delta = self.Delta.copy()
            Delta[j - 1] += step
            old = (self.Delta - self.delta0).reshape(-1)
            new = (Delta - self.delta0).reshape(-1)
            prior = -0.5 * float(
                new @ self.delta_prec @ new - old @ self.delta_prec @ old
            )
        beta = self.beta + w[:, None] * step
        if self._decide(rng, beta, self.offset, prior, "shift", j, 0.3, adapt):
            if j == 0:
                mu[used] += step
            else:
                self.Delta = Delta

    def _rescale(
        self,
        rng: np.random.Generator,
        j: int,
        mu: np.ndarray,
        Sigma: np.ndarray,
        Sinv: np.ndarray,
        used: np.ndarray,
        adapt: Any,
    ) -> None:
        """Stretch coefficient ``j``'s deviations from its mean together
        with row and column ``j`` of every covariance."""
        ld = self.steps["scale"][j] * rng.standard_normal()
        scale = np.ones(self.beta.shape[1])
        scale[j] = np.exp(ld)
        m = mu[self.mix.z] + self.data.Z @ self.Delta
        beta = m + (self.beta - m) * scale
        new = Sinv[used] / np.outer(scale, scale)
        dev = mu[used] - self.mix.m0
        prior = -(self.mix.nu + 1.0) * ld * len(used)
        prior -= 0.5 * float(np.einsum("ab,kab->", self.mix.V, new - Sinv[used]))
        prior -= (
            0.5
            * self.mix.a
            * float(np.einsum("ka,kab,kb->", dev, new - Sinv[used], dev))
        )
        if self._decide(rng, beta, self.offset, prior, "scale", j, 0.44, adapt):
            Sigma[used] = Sigma[used] * np.outer(scale, scale)
            Sinv[used] = new

    def moments(
        self, rng: np.random.Generator, mu: np.ndarray, Sigma: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Any]:
        """Mean and covariance of the mixing distribution, and the draw."""
        dist = self.mix.distribution(rng, mu, Sigma)
        mean, cov = self.mix.moments(mu, Sigma, dist)
        return mean, cov, dist


def unit_tables(draws: np.ndarray, level: float, names: List[str], units: Any) -> Any:
    """Posterior mean, sd and interval of every unit's coefficients."""
    import pandas as pd

    lo = 0.5 * (1.0 - level)
    cols = {
        "mean": draws.mean(axis=0),
        "sd": draws.std(axis=0, ddof=1),
        "lower": np.quantile(draws, lo, axis=0),
        "upper": np.quantile(draws, 1.0 - lo, axis=0),
    }
    index = pd.MultiIndex.from_product([units, names], names=["unit", "coefficient"])
    return pd.DataFrame({k: v.reshape(-1) for k, v in cols.items()}, index=index)


__all__ = [
    "ChoicePanel",
    "DISTRIBUTIONS",
    "HBSampler",
    "MixtureDraws",
    "transform",
    "unit_tables",
]
