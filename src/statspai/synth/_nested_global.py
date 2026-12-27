"""Global search for the predictor weights V of the nested synthetic control.

The nested problem of Abadie, Diamond and Hainmueller (2010) chooses V so
that the donor weights ``W(V)`` fit the pre-treatment outcomes best. Its
loss has many local minima, and as entries of V go to zero ``W(V)`` keeps
moving, so the infimum need not be attained. Two things make the answer
well defined, as in Becker and Klößner (2018) [@becker2018fast]:

* the ratio of the smallest to the largest entry of V is bounded below
  (``ratio_bound``, 1e-8 as in R ``MSCMT``);
* when the treated unit's predictors lie in the donors' convex hull, every
  such V is minimised by the whole set of weights that balance the
  predictors exactly, and the member of that set with the best outcome fit is
  taken.

The search then has three stages. (1) Inside the hull the answer is a convex
quadratic programme. (2) Otherwise the weights that fit the outcomes best
with no predictors at all bound the loss from below; whether some admissible
V yields them is a linear feasibility problem in V, and if so they are the
global optimum. (3) Otherwise differential evolution runs over the logs of
V from many independent populations, and the best point is refined.

This module was written from the paper and the help pages of ``MSCMT``
(GPL); its source was not consulted.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import optimize

from ..core._numba_kernels import _NUMBA_CACHE, njit

__all__ = ["solve_nested_global"]

#: smallest admissible ratio of a predictor weight to the largest one
RATIO_BOUND = 1e-8

#: more predictors than this and a fit takes half a minute or longer
SLOW_FROM = 15


@njit(cache=_NUMBA_CACHE)
def _affine_lsq(P: np.ndarray, S: np.ndarray, m: int, out: np.ndarray) -> bool:
    """Minimise ``||P[:, S[:m]] a||`` subject to ``sum(a) = 1``.

    The constraint is substituted out and the least-squares problem solved
    by Householder QR on the columns themselves: forming cross-products
    would square the condition number, and the rows of ``P`` differ by up
    to four orders of magnitude. Returns False when the points are affinely
    dependent.
    """
    K = P.shape[0]
    q = m - 1
    if q == 0:
        out[0] = 1.0
        return True
    if q > K:
        return False
    A = np.empty((K, q + 1))
    for c in range(q):
        for k in range(K):
            A[k, c] = P[k, S[c + 1]] - P[k, S[0]]
    for k in range(K):
        A[k, q] = -P[k, S[0]]
    for c in range(q):
        full = 0.0
        for k in range(K):
            full += A[k, c] * A[k, c]
        s = 0.0
        for k in range(c, K):
            s += A[k, c] * A[k, c]
        norm = np.sqrt(s)
        if norm <= 1e-11 * np.sqrt(full) or norm == 0.0:
            return False
        alpha = -norm if A[c, c] > 0 else norm
        v0 = A[c, c] - alpha
        vv = s - A[c, c] * A[c, c] + v0 * v0
        A[c, c] = v0
        for j in range(c + 1, q + 1):
            t = 0.0
            for k in range(c, K):
                t += A[k, c] * A[k, j]
            t *= 2.0 / vv
            for k in range(c, K):
                A[k, j] -= t * A[k, c]
        # keep R's diagonal in out[] (the reflector is not needed again)
        out[c + 1] = alpha
    total = 0.0
    for c in range(q - 1, -1, -1):
        t = A[c, q]
        for j in range(c + 1, q):
            t -= A[c, j] * out[j + 1]
        out[c + 1] = t / out[c + 1]
        total += out[c + 1]
    out[0] = 1.0 - total
    return True


@njit(cache=_NUMBA_CACHE)
def _nearest_in_hull(P: np.ndarray, w: np.ndarray) -> None:
    """Weights of the point of ``conv(columns of P)`` nearest to the origin.

    Active-set method of Wolfe (1976) for the minimum-norm point.
    """
    K, J = P.shape
    big = 0.0
    j0 = 0
    small = np.inf
    for j in range(J):
        s = 0.0
        for k in range(K):
            s += P[k, j] * P[k, j]
        if s > big:
            big = s
        if s < small:
            small = s
            j0 = j
        w[j] = 0.0
    S = np.empty(K + 3, dtype=np.int64)
    a = np.empty(K + 3)
    x = np.empty(K)
    S[0] = j0
    m = 1
    w[j0] = 1.0
    for _ in range(50 * (K + 2)):
        for k in range(K):
            x[k] = 0.0
            for i in range(m):
                x[k] += w[S[i]] * P[k, S[i]]
        xx = 0.0
        for k in range(K):
            xx += x[k] * x[k]
        best = np.inf
        jb = -1
        for j in range(J):
            s = 0.0
            for k in range(K):
                s += x[k] * P[k, j]
            if s < best:
                best = s
                jb = j
        if xx - best <= 1e-13 * np.sqrt(big * max(xx, 1e-300)) or w[jb] > 0.0:
            break
        if m > K:
            break
        S[m] = jb
        m += 1
        while True:
            if not _affine_lsq(P, S, m, a):
                # affinely dependent: leave the newest point out
                m -= 1
                break
            lowest = np.inf
            for i in range(m):
                if a[i] < lowest:
                    lowest = a[i]
            if lowest > 1e-12:
                for i in range(m):
                    w[S[i]] = a[i]
                break
            theta = 1.0
            for i in range(m):
                if a[i] <= 1e-12:
                    d = w[S[i]] - a[i]
                    if d > 0.0 and w[S[i]] / d < theta:
                        theta = w[S[i]] / d
            keep = 0
            for i in range(m):
                j = S[i]
                v = (1.0 - theta) * w[j] + theta * a[i]
                if v <= 1e-12:
                    w[j] = 0.0
                else:
                    w[j] = v
                    S[keep] = j
                    keep += 1
            m = keep
            if m <= 1:
                if m == 1:
                    w[S[0]] = 1.0
                break
    s = 0.0
    for j in range(J):
        s += w[j]
    for j in range(J):
        w[j] /= s


@njit(cache=_NUMBA_CACHE)
def _outer_loss(
    u: np.ndarray, D: np.ndarray, E: np.ndarray, P: np.ndarray, w: np.ndarray
) -> float:
    """Outcome loss of ``W(V)`` with ``V = exp(u)``; ``w`` holds the weights."""
    K, J = D.shape
    for k in range(K):
        r = np.exp(0.5 * u[k])
        for j in range(J):
            P[k, j] = r * D[k, j]
    _nearest_in_hull(P, w)
    total = 0.0
    for t in range(E.shape[0]):
        s = 0.0
        for j in range(J):
            if w[j] > 0.0:
                s += E[t, j] * w[j]
        total += s * s
    return total


@njit(cache=_NUMBA_CACHE)
def _evolve(
    pop: np.ndarray,
    top: int,
    D: np.ndarray,
    E: np.ndarray,
    low: float,
    max_gen: int,
    wait: int,
    spread: float,
    seed: int,
) -> Tuple[np.ndarray, float]:
    """Differential evolution (rand/1/bin) with a random step per trial.

    The loss depends on the ratios of V only. ``top`` is the coordinate held
    at 0, or -1 to leave all of them free: neither way finds every minimum.
    """
    np.random.seed(seed)
    n, K = pop.shape
    P = np.empty_like(D)
    w = np.empty(D.shape[1])
    f = np.empty(n)
    for i in range(n):
        if top >= 0:
            pop[i, top] = 0.0
        f[i] = _outer_loss(pop[i], D, E, P, w)
    trial = np.empty(K)
    mark = f.min()
    last = 0
    for gen in range(max_gen):
        for i in range(n):
            a = np.random.randint(n)
            b = np.random.randint(n)
            c = np.random.randint(n)
            forced = np.random.randint(K)
            step = 0.3 + 0.7 * np.random.random()
            for k in range(K):
                trial[k] = pop[i, k]
                if k != top and (k == forced or np.random.random() < 0.9):
                    v = pop[a, k] + step * (pop[b, k] - pop[c, k])
                    # at a bound: stop there or reflect, one time in two
                    if v < low:
                        v = low if np.random.random() < 0.5 else 2.0 * low - v
                    if v > 0.0:
                        v = 0.0 if np.random.random() < 0.5 else -v
                    trial[k] = min(max(v, low), 0.0)
            g = _outer_loss(trial, D, E, P, w)
            if g <= f[i]:
                f[i] = g
                for k in range(K):
                    pop[i, k] = trial[k]
        best = f.min()
        if best < mark * (1.0 - 1e-9):
            mark = best
            last = gen
        elif gen - last >= wait or f.max() - best <= spread * best:
            break
    i = int(np.argmin(f))
    return pop[i].copy(), float(f[i])


def _admissible_v(D: np.ndarray, w: np.ndarray, ratio_bound: float) -> List[np.ndarray]:
    """Candidates for a V in ``[ratio_bound, 1]^K`` that yields the weights ``w``.

    With ``r = D w`` the gradient of the inner loss for donor ``j`` is
    ``2 sum_k V_k D_kj r_k``, linear in V. ``w`` is optimal when it is the
    same for every donor with a positive weight and no smaller for the
    others: a linear programme for each predictor taken as the one with the
    largest weight. The solver meets the conditions only up to its tolerance,
    so the caller has to solve the inner problem at the V returned.
    """
    K, J = D.shape
    G = D * (D @ w)[:, None]
    G = G - (G @ w)[:, None]
    size = float(np.abs(G).max())
    if size == 0.0:
        return [np.ones(K)]
    G = G / size
    used = w > 1e-10
    found: List[np.ndarray] = []
    for top in range(K):
        bounds = [(ratio_bound, 1.0)] * K
        bounds[top] = (1.0, 1.0)
        lp = optimize.linprog(
            np.zeros(K),
            A_ub=-G[:, ~used].T if np.any(~used) else None,
            b_ub=np.zeros(int(np.sum(~used))) if np.any(~used) else None,
            A_eq=G[:, used].T,
            b_eq=np.zeros(int(np.sum(used))),
            bounds=bounds,
            method="highs",
        )
        if lp.status == 0:
            found.append(np.clip(np.asarray(lp.x, dtype=float), ratio_bound, 1.0))
    return found


def _newton_polish(
    u: np.ndarray, D: np.ndarray, E: np.ndarray, low: float
) -> np.ndarray:
    """Newton steps on the coordinates of ``u`` strictly inside their range.

    A search on the loss alone stops when the loss is flat to rounding, and
    the donor weights are then right to its square root only. Here the
    gradient is set to zero instead, from central differences of ``W(V)``. A
    step is kept if it makes the gradient smaller without raising the loss.
    """
    P = np.empty_like(D)
    w = np.empty(D.shape[1])
    free = np.flatnonzero((u < -1e-6) & (u > low + 1e-6))
    if not free.size:
        return u

    def gradient(x: np.ndarray) -> np.ndarray:
        _outer_loss(x, D, E, P, w)
        r = E @ w
        out = np.empty(free.size)
        for i, k in enumerate(free):
            ends = []
            for h in (1e-4, -1e-4):
                moved = x.copy()
                moved[k] += h
                _outer_loss(moved, D, E, P, w)
                ends.append(E @ w)
            out[i] = float(r @ (ends[0] - ends[1])) / 1e-4
        return out

    loss = _outer_loss(u, D, E, P, w)
    g = gradient(u)
    for _ in range(5):
        H = np.empty((free.size, free.size))
        for i, k in enumerate(free):
            up, down = u.copy(), u.copy()
            up[k] += 1e-3
            down[k] -= 1e-3
            H[i] = (gradient(up) - gradient(down)) / 2e-3
        step = np.linalg.lstsq((H + H.T) / 2.0, -g, rcond=1e-8)[0]
        new = u.copy()
        new[free] += step
        if not np.all((new[free] < 0.0) & (new[free] > low)):
            break
        new_loss = _outer_loss(new, D, E, P, w)
        new_g = gradient(new)
        if new_loss > loss * (1.0 + 1e-13) or not (
            np.abs(new_g).max() < np.abs(g).max()
        ):
            break
        u, loss, g = new, new_loss, new_g
    return u


def solve_nested_global(
    D: np.ndarray,
    E: np.ndarray,
    *,
    ratio_bound: float = RATIO_BOUND,
    seed: int = 42,
) -> Dict[str, Any]:
    """Global optimum of the nested problem, treated unit outside the hull.

    Parameters
    ----------
    D : (K, J) array
        Scaled predictors of the donors minus those of the treated unit.
    E : (T0, J) array
        Pre-treatment outcomes of the donors minus those of the treated unit.
    ratio_bound : float
        Lower bound for ``min(V) / max(V)``.
    seed : int
        Seed of the evolutionary search.

    Returns
    -------
    dict
        ``w``, ``u`` (log V, maximum 0), ``loss``, ``stage``
        (``'outcome_optimum'`` or ``'search'``), ``runs`` (the best loss of
        every run) and ``settled`` (at least two independent runs ended at
        the best point and the restarts from it brought nothing better).
    """
    D = np.ascontiguousarray(D, dtype=np.float64)
    E = np.ascontiguousarray(E, dtype=np.float64)
    K, J = D.shape
    low = float(np.log(ratio_bound))
    P = np.empty_like(D)
    w = np.empty(J)

    # (2) the fit that ignores the predictors, if some V supports it
    if J > 1:
        free = np.empty(J)
        _nearest_in_hull(E.copy(), free)
        bound = float(np.sum((E @ free) ** 2))
        for v in _admissible_v(D, free, ratio_bound):
            u = np.log(v)
            loss = _outer_loss(u, D, E, P, w)
            if loss <= bound * (1.0 + 1e-9):
                return {
                    "w": w.copy(),
                    "u": u,
                    "loss": loss,
                    "stage": "outcome_optimum",
                    "runs": [loss],
                    "settled": True,
                }

    if K > SLOW_FROM:
        warnings.warn(
            f"synth: the global search over {K} predictor weights can take "
            "minutes for each fit, and as long again for each placebo. Use fewer "
            "predictors, n_jobs=-1, placebo=False, or v_search='multistart', "
            "which is quick and can stop at a local minimum.",
            UserWarning,
            stacklevel=2,
        )

    # (3) independent evolutionary searches, two with each predictor held at the
    # largest weight and as many with none held. One search reaches the global
    # minimum with a probability of about 0.3 in hard cases, so there are more
    # until two have ended at the best point. The optimum often has several
    # weights at a bound, a corner that a uniform population hardly ever holds,
    # so some entries start there.
    rng = np.random.default_rng(seed)
    n = max(20 * (K - 1), 20)
    ends: List[Tuple[float, np.ndarray]] = []
    hits = 0
    while len(ends) < 4 * K or (hits < 2 and len(ends) < 8 * K):
        pop = rng.uniform(low, 0.0, size=(n, K))
        at_bound = rng.random((n, K))
        pop[at_bound < 0.15] = low
        pop[at_bound > 0.85] = 0.0
        top = -1 if len(ends) % 2 else (len(ends) // 2) % K
        u, f = _evolve(pop, top, D, E, low, 1000, 60, 1e-7, int(rng.integers(2**31)))
        ends.append((f, u - u.max()))
        least = min(e[0] for e in ends)
        hits = sum(e[0] <= least * (1.0 + 1e-4) for e in ends)
    runs = [f for f, _ in ends]
    # restarts around the best point until they bring nothing: the end points
    # of all runs, small moves, and moves of one or two coordinates to
    # the bound or anywhere in their range (neighbouring minima often differ in
    # one weight)
    ends.sort(key=lambda e: e[0])
    f, u = ends[0]
    first = f
    quiet = 0
    settled = False
    for _ in range(12):
        pop = u + rng.normal(scale=0.3, size=(n, K))
        jumps = u + np.zeros((n, K))
        for row in jumps:
            at = rng.choice(K, size=min(int(rng.integers(1, 3)), K), replace=False)
            row[at] = low if rng.random() < 0.3 else rng.uniform(low, 0.0, size=at.size)
        others = np.vstack([e[1] for e in ends[: 4 * K]])
        pop = np.clip(np.vstack([u, others, pop[: n // 3], jumps]), low, 0.0)
        u2, f2 = _evolve(pop, -1, D, E, low, 1000, 60, 1e-7, int(rng.integers(2**31)))
        quiet = 0 if f2 < f * (1.0 - 1e-6) else quiet + 1
        if f2 < f:
            f, u = f2, u2 - u2.max()
        if quiet == 2:
            settled = hits >= 2 and f >= first * (1.0 - 1e-4)
            break
    # refinement: a tight population, which copes with the kinks where a donor
    # enters or leaves, then a simplex search until it stands still
    for scale in (0.1, 0.003):
        pop = np.clip(u + rng.normal(scale=scale, size=(n, K)), low, 0.0)
        pop[0] = u
        u2, f2 = _evolve(
            pop,
            -1,
            D,
            E,
            low,
            600,
            60,
            1e-14,
            int(rng.integers(2**31)),
        )
        if f2 < f:
            f, u = f2, u2 - u2.max()

    def loss_at(x: np.ndarray) -> float:
        x = np.clip(x - x.max(), low, 0.0)
        return float(_outer_loss(x, D, E, P, w))

    still = 0
    for turn in range(20):
        size = (1e-3, 1e-4, 1e-5)[turn % 3]
        step = np.vstack([u, u + size * (np.eye(K) - 0.5 * np.ones((K, K)))])
        fine = optimize.minimize(
            loss_at,
            u,
            method="Nelder-Mead",
            options={
                "maxiter": 400 * K,
                "maxfev": 400 * K,
                "xatol": 1e-11,
                "fatol": 1e-16 * f,
                "initial_simplex": step,
            },
        )
        gain = f - float(fine.fun)
        if gain > 0.0:
            f = float(fine.fun)
            u = np.clip(fine.x - fine.x.max(), low, 0.0)
        # the loss is right to about 1e-15, the weights to its square root
        still = still + 1 if gain <= 1e-14 * f else 0
        if still == 3:
            break
    u = _newton_polish(u, D, E, low)
    loss = _outer_loss(u, D, E, P, w)
    return {
        "w": w.copy(),
        "u": u,
        "loss": loss,
        "stage": "search",
        "runs": runs,
        "settled": settled,
    }
