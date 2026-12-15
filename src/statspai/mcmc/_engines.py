"""
Samplers for an arbitrary log density: the No-U-Turn sampler, Hamiltonian
Monte Carlo with a fixed trajectory length, and the griddy Gibbs sampler.

Each ``*_chain`` function runs one chain and returns every iteration, the
state a later run continues from, and the statistics of the kept part.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg

from ..exceptions import MethodIncompatibility

LogDens = Callable[[np.ndarray], float]
Grad = Callable[[np.ndarray], np.ndarray]


class _DualAverage:
    """Step-size adaptation of Hoffman and Gelman (2014, section 3.2)."""

    def __init__(self, eps: float, target: float) -> None:
        self.target = target
        self.restart(eps)

    def restart(self, eps: float) -> None:
        self.mu = np.log(10.0 * eps)
        self.h = 0.0
        self.log_eps = np.log(eps)
        self.log_bar = 0.0
        self.t = 0

    def update(self, accept: float) -> float:
        self.t += 1
        t = self.t
        eta = 1.0 / (t + 10.0)
        self.h = (1.0 - eta) * self.h + eta * (self.target - accept)
        self.log_eps = self.mu - np.sqrt(t) / 0.05 * self.h
        w = t**-0.75
        self.log_bar = w * self.log_eps + (1.0 - w) * self.log_bar
        return float(np.exp(self.log_eps))

    @property
    def final(self) -> float:
        return float(np.exp(self.log_bar))


class _Hamiltonian:
    """The target in coordinates ``w`` with ``u = L w`` and unit masses."""

    def __init__(self, lp: LogDens, grad: Grad, L: np.ndarray) -> None:
        self.lp, self.grad_u, self.L = lp, grad, L

    def value(self, w: np.ndarray) -> Tuple[float, np.ndarray]:
        u = self.L @ w
        val = self.lp(u)
        if not np.isfinite(val):
            return -np.inf, np.zeros_like(w)
        return val, np.asarray(self.L.T @ self.grad_u(u))

    def step(
        self, w: np.ndarray, r: np.ndarray, g: np.ndarray, eps: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r = r + 0.5 * eps * g
        w = w + eps * r
        val, g = self.value(w)
        return w, r + 0.5 * eps * g, g, val


def _first_step(h: _Hamiltonian, rng: np.random.Generator, w: np.ndarray) -> float:
    """A step size whose one-step acceptance probability crosses one half."""
    val, g = h.value(w)
    eps = 1.0
    r = rng.standard_normal(w.size)
    h0 = val - 0.5 * float(r @ r)

    def gain(e: float) -> float:
        _, r1, _, v1 = h.step(w, r, g, e)
        out = v1 - 0.5 * float(r1 @ r1) - h0
        return out if np.isfinite(out) else -np.inf

    up = gain(eps) > np.log(0.5)
    for _ in range(60):
        trial = eps * 2.0 if up else eps * 0.5
        if up and not gain(trial) > np.log(0.5):
            break
        eps = trial
        if not up and gain(trial) > np.log(0.5):
            break
    return eps


class _Tree:
    """One doubling of the trajectory."""

    __slots__ = ("lo", "hi", "prop", "log_w", "rho", "ok", "div", "acc", "n")

    def __init__(
        self, lo: Any, hi: Any, prop: Any, log_w: float, rho: np.ndarray
    ) -> None:
        self.lo, self.hi, self.prop = lo, hi, prop  # (w, r, g, value) tuples
        self.log_w, self.rho = log_w, rho
        self.ok, self.div, self.acc, self.n = True, False, 0.0, 0


def _no_turn(rho: np.ndarray, r_lo: np.ndarray, r_hi: np.ndarray) -> bool:
    return float(rho @ r_lo) > 0.0 and float(rho @ r_hi) > 0.0


def _build(
    h: _Hamiltonian,
    rng: np.random.Generator,
    state: Any,
    depth: int,
    eps: float,
    h0: float,
) -> _Tree:
    if depth == 0:
        w, r, g, _ = state
        w, r, g, val = h.step(w, r, g, eps)
        delta = val - 0.5 * float(r @ r) - h0
        delta = delta if np.isfinite(delta) else -np.inf
        new = (w, r, g, val)
        tree = _Tree(new, new, new, delta, r.copy())
        tree.div = delta < -1000.0
        tree.ok = not tree.div
        tree.acc, tree.n = float(np.exp(min(delta, 0.0))), 1
        return tree
    a = _build(h, rng, state, depth - 1, eps, h0)
    if not a.ok:
        return a
    b = _build(h, rng, a.hi if eps > 0 else a.lo, depth - 1, eps, h0)
    a.acc, a.n, a.div = a.acc + b.acc, a.n + b.n, b.div
    if not b.ok:
        a.ok = False
        return a
    total = float(np.logaddexp(a.log_w, b.log_w))
    if np.log(rng.random()) < b.log_w - total:
        a.prop = b.prop
    left, right = (a, b) if eps > 0 else (b, a)
    rho = a.rho + b.rho
    a.ok = (
        _no_turn(rho, left.lo[1], right.hi[1])
        # the half trees joined to their neighbour's first point
        and _no_turn(left.rho + right.lo[1], left.lo[1], right.lo[1])
        and _no_turn(right.rho + left.hi[1], left.hi[1], right.hi[1])
    )
    a.lo, a.hi = left.lo, right.hi
    a.log_w, a.rho = total, rho
    return a


def _nuts_step(
    h: _Hamiltonian, rng: np.random.Generator, cur: Any, eps: float, max_depth: int
) -> Tuple[Any, float, int, bool]:
    """One No-U-Turn transition with multinomial sampling of the trajectory
    (Hoffman and Gelman 2014)."""
    w, g, val = cur
    r = rng.standard_normal(w.size)
    h0 = val - 0.5 * float(r @ r)
    lo = hi = (w, r, g, val)
    prop = lo
    log_w, rho = 0.0, r.copy()
    acc, n, div = 0.0, 0, False
    for depth in range(max_depth):
        forward = rng.random() < 0.5
        sub = _build(h, rng, hi if forward else lo, depth, eps if forward else -eps, h0)
        acc, n, div = acc + sub.acc, n + sub.n, div or sub.div
        if not sub.ok:
            break
        # biased progressive sampling favours the new half
        if np.log(rng.random()) < sub.log_w - log_w:
            prop = sub.prop
        log_w = float(np.logaddexp(log_w, sub.log_w))
        r_lo, r_hi, rho_old = lo[1], hi[1], rho
        rho = rho_old + sub.rho
        if forward:
            ok = _no_turn(rho_old + sub.lo[1], r_lo, sub.lo[1]) and _no_turn(
                sub.rho + r_hi, r_hi, sub.hi[1]
            )
            hi = sub.hi
        else:
            ok = _no_turn(sub.rho + r_lo, sub.lo[1], r_lo) and _no_turn(
                rho_old + sub.hi[1], sub.hi[1], r_hi
            )
            lo = sub.lo
        if not (ok and _no_turn(rho, lo[1], hi[1])):
            break
    return (prop[0], prop[2], prop[3]), acc / max(n, 1), n, div


def _hmc_step(
    h: _Hamiltonian, rng: np.random.Generator, cur: Any, eps: float, length: float
) -> Tuple[Any, float, int, bool]:
    """A trajectory of random length, uniform on (0, 2 length)."""
    w, g, val = cur
    r = rng.standard_normal(w.size)
    h0 = val - 0.5 * float(r @ r)
    n = int(np.clip(np.ceil(2.0 * length * rng.random() / eps), 1, 1000))
    w1, r1, g1, v1 = w, r, g, val
    for _ in range(n):
        w1, r1, g1, v1 = h.step(w1, r1, g1, eps)
        if not np.isfinite(v1):
            break
    delta = v1 - 0.5 * float(r1 @ r1) - h0
    delta = delta if np.isfinite(delta) else -np.inf
    acc = float(np.exp(min(delta, 0.0)))
    if rng.random() < acc:
        cur = (w1, g1, v1)
    return cur, acc, n, delta < -1000.0


def _windows(burnin: int) -> List[int]:
    """Iterations at which the metric is re-estimated: a first stretch for
    the step size, doubling windows, a last stretch for the step size."""
    if burnin < 60:
        return []
    first, last = max(20, burnin // 12), max(25, burnin // 12)
    ends, pos, size = [], first, 25
    while True:
        stop = pos + size
        if stop + 2 * size > burnin - last:
            ends.append(burnin - last)
            return ends
        ends.append(stop)
        pos, size = stop, 2 * size


def hamiltonian_chain(
    kind: str,
    lp: LogDens,
    grad: Grad,
    rng: np.random.Generator,
    u0: np.ndarray,
    burnin: int,
    n_iter: int,
    *,
    target: float = 0.8,
    max_depth: int = 10,
    length: float = float(np.pi / 2.0),
    metric: Optional[np.ndarray] = None,
    state: Any = None,
) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    """A NUTS or HMC chain of ``burnin + n_iter`` iterations in ``u``.

    Step size and covariance are adapted in the burn-in only. ``state`` is
    the last state of an earlier run, continued without burn-in.
    """
    k = u0.size
    u = np.array(u0, dtype=float)
    if state is not None:
        u, eps, L = np.array(state[0]), float(state[1]), np.array(state[2])
        burnin = 0
    else:
        L = np.eye(k) if metric is None else linalg.cholesky(metric, lower=True)
        # one memory layout, so that a continued run repeats every bit
        L = np.ascontiguousarray(L)
        eps = 0.0
    h = _Hamiltonian(lp, grad, L)

    def enter(v: np.ndarray) -> Any:
        w = linalg.solve_triangular(h.L, v, lower=True)
        val, g = h.value(w)
        return w, g, val

    if state is not None:
        w0 = np.array(state[3])
        val0, g0 = h.value(w0)
        cur = (w0, g0, val0)
    else:
        cur = enter(u)
        eps = _first_step(h, rng, cur[0])
    adapt = _DualAverage(eps, target)
    ends = _windows(burnin) if state is None else []
    begin = max(20, burnin // 12)
    out = np.empty((burnin + n_iter, k))
    stat = np.zeros(4)  # acceptance, leapfrog steps, divergences, capped trees
    for it in range(burnin + n_iter):
        if kind == "nuts":
            cur, acc, n, div = _nuts_step(h, rng, cur, eps, max_depth)
        else:
            cur, acc, n, div = _hmc_step(h, rng, cur, eps, length)
        out[it] = h.L @ cur[0]
        if it < burnin:
            eps = adapt.update(acc)
            if it + 1 in ends:
                part = out[begin : it + 1]
                m = part.shape[0]
                cov = np.atleast_2d(np.cov(part, rowvar=False))
                cov = m / (m + 5.0) * cov + 1e-3 * 5.0 / (m + 5.0) * np.eye(k)
                h.L = np.ascontiguousarray(linalg.cholesky(cov, lower=True))
                cur = enter(out[it])
                eps = _first_step(h, rng, cur[0])
                adapt.restart(eps)
                begin = it + 1
            if it + 1 == burnin:
                eps = adapt.final
        else:
            stat += (acc, n, float(div), float(n >= 2**max_depth - 1))
    info = {
        "step_size": float(eps),
        "mean_accept": float(stat[0] / max(n_iter, 1)),
        "mean_leapfrog": float(stat[1] / max(n_iter, 1)),
        "divergences": int(stat[2]),
        "max_treedepth_hits": int(stat[3]) if kind == "nuts" else 0,
    }
    return out, (out[-1].copy(), float(eps), h.L.copy(), cur[0].copy()), info


# --------------------------------------------------------------------------
# Griddy Gibbs
# --------------------------------------------------------------------------


def _grid_draw(
    rng: np.random.Generator, x: np.ndarray, logf: np.ndarray
) -> Tuple[float, Callable[[float], float]]:
    """A draw from the piecewise linear density through ``exp(logf)`` at the
    nodes ``x``, and that density (unnormalised)."""
    # the floor keeps every point of the grid reachable, so that the
    # Metropolis correction is valid where the grid misses a narrow peak
    f = np.exp(logf - logf.max()) + 1e-4
    area = 0.5 * (f[1:] + f[:-1]) * np.diff(x)
    cum = np.cumsum(area)
    j = int(min(np.searchsorted(cum, rng.random() * cum[-1]), area.size - 1))
    a, b, width = f[j], f[j + 1], x[j + 1] - x[j]
    v = rng.random()
    # inverse of the quadratic distribution function within the cell
    root = np.sqrt(a * a + v * (b * b - a * a))
    frac = v if abs(b - a) < 1e-12 * max(a, b) else (root - a) / (b - a)
    return float(x[j] + width * np.clip(frac, 0.0, 1.0)), lambda t: float(
        np.interp(t, x, f, left=0.0, right=0.0)
    )


def griddy_chain(
    lp: LogDens,
    rng: np.random.Generator,
    u0: np.ndarray,
    burnin: int,
    n_iter: int,
    lower: np.ndarray,
    upper: np.ndarray,
    fixed: np.ndarray,
    points: int,
    state: Any = None,
) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    """Griddy Gibbs (Ritter and Tanner 1992) in ``u``.

    Each coordinate is drawn from a piecewise linear approximation of its
    full conditional on a grid. The draw is accepted with the Metropolis
    probability of an independence proposal, so the approximation affects
    the mixing and not the stationary distribution; only the range of the
    grid does. Ranges not ``fixed`` by the user are re-centred twice in the
    burn-in.
    """
    k = u0.size
    lo, hi = np.array(lower, dtype=float), np.array(upper, dtype=float)
    cur = np.clip(np.array(u0, dtype=float), lo, hi)
    if state is not None:
        cur, lo, hi = (np.array(v, dtype=float) for v in state)
        burnin = 0
    val = lp(cur)
    if not np.isfinite(val):
        raise MethodIncompatibility(
            "griddy Gibbs: the log posterior is not finite at the start of the chain "
            "inside the grid.",
            recovery_hint="Widen grid= or change init=.",
        )
    out = np.empty((burnin + n_iter, k))
    accepted, edge = 0, np.zeros(k)
    resets = (burnin // 3, 2 * burnin // 3) if burnin >= 90 else ()
    for it in range(burnin + n_iter):
        if it in resets and it > 0:
            part = out[it - burnin // 3 + burnin // 12 : it]
            m, s = part.mean(axis=0), part.std(axis=0, ddof=1)
            free = ~fixed & (s > 0)
            lo[free], hi[free] = (m - 7.0 * s)[free], (m + 7.0 * s)[free]
            cur = np.clip(cur, lo, hi)
            val = lp(cur)
        for j in range(k):
            x = np.linspace(lo[j], hi[j], points)
            trial = cur.copy()
            logf: np.ndarray = np.empty(points)
            for i, xi in enumerate(x):
                trial[j] = xi
                logf[i] = lp(trial)
            top = logf.max()
            if not np.isfinite(top):
                continue
            logf = np.where(np.isfinite(logf), logf, -np.inf)
            if it >= burnin:
                edge[j] += float(max(logf[0], logf[-1]) > top - 6.9)
            new, dens = _grid_draw(rng, x, logf)
            trial[j] = new
            val_new = lp(trial)
            ratio = val_new - val + np.log(dens(cur[j])) - np.log(dens(new))
            if np.log(rng.random()) < ratio:
                cur, val = trial.copy(), val_new
                accepted += int(it >= burnin)
        out[it] = cur
    info = {
        "mean_accept": accepted / max(n_iter * k, 1),
        "grid_points": points,
        "grid_lower": lo.copy(),
        "grid_upper": hi.copy(),
        "edge_share": edge / max(n_iter, 1),
    }
    return out, (cur.copy(), lo.copy(), hi.copy()), info
