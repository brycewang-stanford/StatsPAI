"""Data augmentation for principal strata: the sampler behind
``sp.bayes_principal_strat``."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from numba import njit
from scipy import special

from ..mcmc._core import rinvgamma, rmvnorm_prec

_DF = 6.0


@njit(cache=True)
def _objective(X, S, m, prec, theta):  # type: ignore[no-untyped-def]
    """``sum S eta - m log(1 + sum exp(eta))`` with a normal prior."""
    R, d = X.shape
    K = S.shape[1]
    eta = np.empty(K)
    out = -0.5 * np.sum(prec * theta * theta)
    for i in range(R):
        if m[i] == 0.0:
            continue
        top = 0.0
        for k in range(K):
            e = 0.0
            for j in range(d):
                e += X[i, j] * theta[k * d + j]
            eta[k] = e
            top = max(top, e)
            out += S[i, k] * e
        tot = np.exp(-top)
        for k in range(K):
            tot += np.exp(eta[k] - top)
        out -= m[i] * (top + np.log(tot))
    return out


@njit(cache=True)
def _derivatives(X, S, m, prec, theta):  # type: ignore[no-untyped-def]
    R, d = X.shape
    K = S.shape[1]
    q = K * d
    grad = -prec * theta
    H = np.diag(prec).copy()
    p = np.empty(K)
    for i in range(R):
        if m[i] == 0.0:
            continue
        top = 0.0
        for k in range(K):
            e = 0.0
            for j in range(d):
                e += X[i, j] * theta[k * d + j]
            p[k] = e
            top = max(top, e)
        tot = np.exp(-top)
        for k in range(K):
            p[k] = np.exp(p[k] - top)
            tot += p[k]
        for k in range(K):
            p[k] /= tot
        for k in range(K):
            r = S[i, k] - m[i] * p[k]
            for j in range(d):
                grad[k * d + j] += r * X[i, j]
            for h in range(k + 1):
                c = m[i] * p[k] * ((1.0 if h == k else 0.0) - p[h])
                for j in range(d):
                    a = c * X[i, j]
                    for u in range(d):
                        H[k * d + j, h * d + u] += a * X[i, u]
    for k in range(K):
        for h in range(k):
            for j in range(d):
                for u in range(d):
                    H[h * d + u, k * d + j] = H[k * d + j, h * d + u]
    assert q == H.shape[0]
    return grad, H


@njit(cache=True)
def logit_step(X, S, m, prec, theta, mode, z, scale, logu):  # type: ignore
    """An independence Metropolis step for a (multinomial) logit with
    fractional counts: the proposal is a multivariate t at the mode. ``z`` is
    standard normal and ``scale`` the square root of df over a chi-square.
    ``mode`` is a starting value for the search, the mode of the step before:
    the target is log-concave, so it does not matter for the result. Returns
    the new value, the mode and whether the proposal was accepted."""
    for _ in range(60):
        g, H = _derivatives(X, S, m, prec, mode)
        step = np.linalg.solve(H, g)
        dec = g @ step
        if dec < 0.1:
            # quadratic convergence: below 1e-6 the next error is negligible
            mode = mode + step
            if dec < 1e-6:
                break
            continue
        f, t = _objective(X, S, m, prec, mode), 1.0
        while t > 1e-9 and _objective(X, S, m, prec, mode + t * step) < f:
            t *= 0.5
        mode = mode + t * step
    _, H = _derivatives(X, S, m, prec, mode)
    L = np.linalg.cholesky(H)
    prop = mode + np.linalg.solve(L.T, z) * scale
    n = len(theta)

    def tail(x):  # type: ignore[no-untyped-def]
        v = L.T @ (x - mode)
        return -0.5 * (_DF + n) * np.log1p(v @ v / _DF)

    ratio = _objective(X, S, m, prec, prop) - _objective(X, S, m, prec, theta)
    ratio += tail(theta) - tail(prop)
    if logu < ratio:
        return prop, mode, True
    return theta, mode, False


class Cell(NamedTuple):
    """One outcome distribution: the stratum, and the arm it is for (None for
    both, under the exclusion restriction)."""

    name: str
    stratum: int
    arm: Optional[int]


class Block(NamedTuple):
    """Regressions fitted together: the design, the unit and cell of each of
    its rows, and the position of each cell's constant."""

    D: np.ndarray
    unit: np.ndarray
    cell: np.ndarray
    cells: List[int]


class StrataSampler:
    """Strata are compliers (0), never-takers (1) and always-takers (2);
    ``groups`` lists those present."""

    def __init__(
        self,
        y: np.ndarray,
        w: np.ndarray,
        z: np.ndarray,
        X: np.ndarray,
        groups: List[int],
        cells: List[Cell],
        binary: bool,
        common: bool,
        prior_sd: float,
        sigma_prior: Tuple[float, float],
        pseudo: Tuple[float, float],
    ) -> None:
        self.y, self.w, self.z = y, w, z
        self.n, self.p = X.shape
        self.X1 = np.column_stack([np.ones(self.n), X])
        self.groups, self.cells, self.binary = groups, cells, binary
        self.others = [g for g in groups if g != 0]
        prec = 0.0 if np.isinf(prior_sd) else 1.0 / prior_sd**2
        self.prec, self.ig = prec, sigma_prior
        # pseudo-observations at every covariate row: per stratum, and per
        # arm, stratum and outcome value
        self.w_strata, self.w_cell = pseudo
        self.weight = np.array([2.0 if c.arm is None else 1.0 for c in cells])
        self.index = np.zeros((3, 2), dtype=int)
        for k, c in enumerate(cells):
            for a in (0, 1) if c.arm is None else (c.arm,):
                self.index[c.stratum, a] = k
        K = len(cells)
        self.blocks: List[Block] = []
        every = np.arange(self.n)
        if common and self.p:
            D = np.zeros((K * self.n, K + self.p))
            for k in range(K):
                D[k * self.n : (k + 1) * self.n, k] = 1.0
            D[:, K:] = np.tile(X, (K, 1))
            self.blocks.append(
                Block(
                    D, np.tile(every, K), np.repeat(np.arange(K), self.n), [*range(K)]
                )
            )
        else:
            for k in range(K):
                self.blocks.append(Block(self.X1, every, np.full(self.n, k), [k]))
        # units whose stratum is not determined by the observed pair
        self.open = [
            (np.flatnonzero((z == a) & (w == a)), a, g)
            for a, g in ((0, 1), (1, 2))
            if g in groups
        ]
        self.fixed = np.zeros(self.n, dtype=int)
        self.fixed[(z == 1) & (w == 0)] = 1
        self.fixed[(z == 0) & (w == 1)] = 2
        self.total = np.zeros((self.n, 3))
        self.count = 0

    # -- state ------------------------------------------------------------
    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        st: Dict[str, Any] = {
            "gamma": np.zeros(len(self.others) * (self.p + 1)),
            "beta": [np.zeros(b.D.shape[1]) for b in self.blocks],
            "s2": np.ones(len(self.cells)),
            "modes": {},
            "g": self.fixed.copy(),
        }
        # shares by the method of moments, and the rows split at random
        sh = np.array(
            [
                0.0,
                np.mean(self.w[self.z == 1] == 0),
                np.mean(self.w[self.z == 0] == 1),
            ]
        )
        sh[0] = max(1.0 - sh.sum(), 0.1)
        for rows, _, g in self.open:
            q = sh[g] / (sh[0] + sh[g])
            if jitter:
                q = np.clip(q * rng.uniform(0.5, 1.5), 0.05, 0.95)
            st["g"][rows] = np.where(rng.random(len(rows)) < q, g, 0)
        self._parameters(rng, st)
        return st

    def log_shares(self, gamma: np.ndarray) -> np.ndarray:
        out = np.full((self.n, 3), -np.inf)
        eta = np.zeros((self.n, len(self.others) + 1))
        eta[:, 1:] = self.X1 @ gamma.reshape(len(self.others), -1).T
        out[:, [0, *self.others]] = eta - special.logsumexp(eta, axis=1, keepdims=True)
        return out

    def index_of(self, st: Dict[str, Any], k: int) -> np.ndarray:
        """Linear predictor of cell ``k`` for every unit."""
        if len(self.blocks) == 1 and len(self.cells) > 1:
            b = st["beta"][0]
            return np.asarray(b[k] + self.X1[:, 1:] @ b[len(self.cells) :])
        return np.asarray(self.X1 @ st["beta"][k])

    def density(self, st: Dict[str, Any], k: int, rows: np.ndarray) -> np.ndarray:
        eta, y = self.index_of(st, k)[rows], self.y[rows]
        if self.binary:
            return np.asarray(y * eta - np.logaddexp(0.0, eta))
        s2 = st["s2"][k]
        return np.asarray(-0.5 * ((y - eta) ** 2 / s2 + np.log(s2)))

    # -- steps ------------------------------------------------------------
    def _parameters(self, rng: np.random.Generator, st: Dict[str, Any]) -> float:
        acc: List[bool] = []

        def logit(
            key: int, D: np.ndarray, S: np.ndarray, m: np.ndarray, old: np.ndarray
        ) -> np.ndarray:
            new, st["modes"][key], ok = logit_step(
                D,
                S,
                m,
                np.full(len(old), self.prec),
                old,
                st["modes"].get(key, old),
                rng.standard_normal(len(old)),
                np.sqrt(_DF / rng.chisquare(_DF)),
                np.log(rng.random()),
            )
            acc.append(bool(ok))
            return np.asarray(new)

        g, v = st["g"], self.w_strata
        if self.others:
            S = np.column_stack([(g == h) + v for h in self.others])
            m = np.full(self.n, 1.0 + len(self.groups) * v)
            st["gamma"] = logit(-1, self.X1, S, m, st["gamma"])
        mine = self.index[g, self.z]
        for j, b in enumerate(self.blocks):
            here = mine[b.unit] == b.cell
            if self.binary:
                wt = self.w_cell * self.weight[b.cell]
                S = (here * self.y[b.unit] + wt)[:, None]
                st["beta"][j] = logit(j, b.D, S, here + 2.0 * wt, st["beta"][j])
                continue
            D, yy, kk = b.D[here], self.y[b.unit[here]], b.cell[here]
            s2 = st["s2"][kk]
            Q = (D / s2[:, None]).T @ D + self.prec * np.eye(D.shape[1])
            beta, _ = rmvnorm_prec(rng, D.T @ (yy / s2), Q)
            st["beta"][j] = beta
            e2 = (yy - D @ beta) ** 2
            a0, b0 = self.ig
            for k in b.cells:
                at = kk == k
                st["s2"][k] = rinvgamma(
                    rng, a0 + 0.5 * at.sum(), b0 + 0.5 * e2[at].sum()
                )
        return float(np.mean(acc)) if acc else 1.0

    def _strata(self, rng: np.random.Generator, st: Dict[str, Any]) -> None:
        """Draw the strata that the observed pair leaves open."""
        lp = self.log_shares(st["gamma"])
        st["odds"] = []
        for rows, arm, g in self.open:
            a = lp[rows, g] + self.density(st, self.index[g, arm], rows)
            b = lp[rows, 0] + self.density(st, self.index[0, arm], rows)
            q = special.expit(a - b)
            st["odds"].append(q)
            st["g"][rows] = np.where(rng.random(len(rows)) < q, g, 0)

    # -- a move with the strata summed out ----------------------------------
    def pack(self, st: Dict[str, Any]) -> np.ndarray:
        parts = [st["gamma"], *st["beta"]]
        if not self.binary:
            parts.append(np.log(st["s2"]))
        return np.concatenate(parts)

    def unpack(self, theta: np.ndarray, st: Dict[str, Any]) -> Dict[str, Any]:
        out = {**st}
        at = len(st["gamma"])
        out["gamma"] = theta[:at]
        out["beta"] = []
        for b in st["beta"]:
            out["beta"].append(theta[at : at + len(b)])
            at += len(b)
        if not self.binary:
            out["s2"] = np.exp(theta[at:])
        return out

    def log_marginal(self, theta: np.ndarray, st: Dict[str, Any]) -> float:
        """Log posterior of the parameters with the strata summed out."""
        st = self.unpack(theta, st)
        lp = self.log_shares(st["gamma"])
        every = np.arange(self.n)
        f = [self.density(st, k, every) for k in range(len(self.cells))]
        cells = np.column_stack(f)
        shut = np.ones(self.n, dtype=bool)
        for rows, _, _ in self.open:
            shut[rows] = False
        gs = self.fixed[shut]
        out = float((lp[shut, gs] + cells[shut, self.index[gs, self.z[shut]]]).sum())
        for rows, arm, g in self.open:
            a = lp[rows, g] + cells[rows, self.index[g, arm]]
            b = lp[rows, 0] + cells[rows, self.index[0, arm]]
            out += float(np.logaddexp(a, b).sum())
        if self.w_strata:
            out += self.w_strata * float(lp[:, self.groups].sum())
        for j, blk in enumerate(self.blocks):
            beta = st["beta"][j]
            if self.binary and self.w_cell:
                eta = blk.D @ beta
                pair = -np.logaddexp(0.0, eta) - np.logaddexp(0.0, -eta)
                out += self.w_cell * float(self.weight[blk.cell] @ pair)
        k = len(theta) - (0 if self.binary else len(self.cells))
        out -= 0.5 * self.prec * float(theta[:k] @ theta[:k])
        if not self.binary:
            ls = theta[-len(self.cells) :]
            a0, b0 = self.ig
            out -= float((a0 * ls + b0 * np.exp(-ls)).sum())
        return out

    def step(
        self, rng: np.random.Generator, state: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        st = {**state, "beta": list(state["beta"]), "s2": state["s2"].copy()}
        st["g"], st["modes"] = state["g"].copy(), dict(state["modes"])
        self._strata(rng, st)
        acc = self._parameters(rng, st)
        L = st.get("L")
        if L is not None:
            # a random walk on all parameters, then the strata given them:
            # data augmentation alone crawls when strata are hard to tell apart
            theta = self.pack(st)
            new = theta + st["scale"] * (L @ rng.standard_normal(len(theta)))
            up = self.log_marginal(new, st) - self.log_marginal(theta, st)
            ok = np.log(rng.random()) < up
            if ok:
                st = self.unpack(new, st)
                st["beta"] = list(st["beta"])
            st["moved"] = st.get("moved", 0.0) + float(ok)
            self._strata(rng, st)
        return st, acc

    def adapt(self, acc: float, st: Dict[str, Any], i: int) -> Dict[str, Any]:
        """Covariance of the random walk from the second half of the burn-in
        so far, every 100 iterations from the 200th; fixed afterwards."""
        hist = st.get("history", [])
        hist.append(self.pack(st))
        st = {**st, "history": hist}
        if (i + 1) % 100 or i < 199:
            return st
        H = np.array(hist[len(hist) // 2 :])
        C = np.cov(H, rowvar=False) + 1e-10 * np.eye(H.shape[1])
        k = H.shape[1]
        scale = st.get("scale", 2.38 / np.sqrt(k))
        if "L" in st:
            rate = st.get("moved", 0.0) / 100.0
            scale *= float(np.exp(np.clip(rate - 0.234, -0.5, 0.5)))
        st.update(L=np.linalg.cholesky(C), scale=scale, moved=0.0)
        return st

    def keep(self, st: Dict[str, Any]) -> None:
        P = np.zeros((self.n, 3))
        P[np.arange(self.n), self.fixed] = 1.0
        for (rows, _, g), q in zip(self.open, st["odds"]):
            P[rows, g], P[rows, 0] = q, 1.0 - q
        self.total += P
        self.count += 1

    # -- output -----------------------------------------------------------
    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        """Effects, shares, then the parameters. Effects in the sample fill in
        the missing potential outcomes; those in the population average the
        two means over the covariate rows with the stratum probabilities."""
        share = np.exp(self.log_shares(st["gamma"]))
        eta = [self.index_of(st, k) for k in range(len(self.cells))]
        mu = [special.expit(e) for e in eta] if self.binary else eta
        out: List[float] = []
        for g in self.groups:
            k0, k1 = self.index[g]
            if k0 == k1:
                continue
            rows = np.flatnonzero(st["g"] == g)
            pop = float(
                share[:, g] @ (mu[k1] - mu[k0]) / max(share[:, g].sum(), 1e-300)
            )
            if len(rows) == 0:
                out += [np.nan, pop]
                continue
            z = self.z[rows]
            m = np.where(z == 1, mu[k0][rows], mu[k1][rows])
            if self.binary:
                other = (rng.random(len(rows)) < m).astype(float)
            else:
                s2 = np.where(z == 1, st["s2"][k0], st["s2"][k1])
                other = m + np.sqrt(s2) * rng.standard_normal(len(rows))
            diff = np.where(z == 1, self.y[rows] - other, other - self.y[rows])
            out += [float(diff.mean()), pop]
        out += [float(np.mean(st["g"] == g)) for g in self.groups]
        tail = [st["gamma"], *st["beta"]]
        if not self.binary:
            tail.append(np.sqrt(st["s2"]))
        return np.concatenate([out, *tail])


__all__ = ["Block", "Cell", "StrataSampler", "logit_step"]
