"""Fixed-effect residualisation by preconditioned conjugate gradients.

For worker-firm shaped data: one fixed effect with very many levels, each
of which meets only a few levels of the others. Alternating projections
sweep the rows once per step there and need many steps, because the graph
of firms linked by movers is long and thin. The normal equations of the
same projection are small and sparse:

* the residual is ``r = x - D a`` with ``D' W D a = D' W x``;
* the largest fixed effect has a diagonal block, so it is eliminated by
  hand and leaves a Schur complement ``S`` on the levels of the others
  (firms, years), built once per weight vector;
* ``S`` is scaled to a unit diagonal (Jacobi) and solved by conjugate
  gradients, one independent recursion per column.

One step then costs a product with ``S`` rather than passes over the rows.
Badly connected graphs, where conjugate gradients are slow too, have an
``S`` that factorises with little fill: when the observed rate says the
iteration would take too long, ``S`` is factorised instead
(:class:`statspai.fast._fe_direct._Solver` does the same after a failed
projection run).

Stopping rule. The squared error of the residualised column in the
weighted norm equals ``||a_k - a||^2`` in the norm of the normal
equations, and conjugate gradients reduce it by exactly
``alpha_i * r_i' z_i`` at step ``i``. The sum over the last steps, with the
geometric tail added, therefore estimates the distance to the projection
itself. A rule on the step size does not: on a slow graph small steps can
be far from the answer.

The solver returns ``None`` when the data do not have the shape described
above (:func:`suits`), and the callers go on with alternating projections,
which are the better method for balanced panels and well connected graphs.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import numpy as np

#: The second largest fixed effect must have at least this many levels.
#: Below it alternating projections are already fast.
MIN_LEVELS = 250
#: Upper bound on ``sum(d_g ** 2) / n`` over the levels ``g`` of the largest
#: fixed effect, ``d_g`` being how many levels of the others it meets. It
#: bounds the work and the memory of the Schur complement.
MAX_FILL = 64.0
#: Projections on the two largest effects must shrink the error by less than
#: this factor per sweep. Timed on data of thirteen shapes: worker-firm
#: panels sit between 0.75 and 0.95 and are solved 3 to 60 times faster
#: here; trade, user-item and firm by industry-year data sit below 0.55,
#: converge in a few sweeps and are faster under projections.
SLOW_RATE = 0.7
_RATE_STEPS = 6

_TOL = 1e-12
_WINDOW = 10
#: After this many steps the rate is extrapolated: continue if the total
#: stays below ``_CG_BUDGET``, factorise otherwise.
_PROBE = 200
_CG_BUDGET = 1000
_CG_MAX = 20000
_MAX_REFINE = 6
_CHUNK = 16
_EPS = float(np.finfo(np.float64).eps)

#: ``CGInfo.method`` in words, as reported on the fitted models.
SOLVER_LABEL = {"cg": "conjugate gradients", "direct": "sparse direct"}


class CGInfo(NamedTuple):
    """What the solver did.

    ``max_mean`` is the largest weighted group mean left in each column;
    ``method`` is ``"cg"``, or ``"direct"`` when the normal equations were
    factorised.
    """

    iters: List[int]
    converged: List[bool]
    max_mean: List[float]
    method: str


def _levels(codes: Sequence[np.ndarray]) -> List[int]:
    return [int(c.max()) + 1 if c.size else 0 for c in codes]


def _tabulate(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, shape: tuple[int, int]
) -> Any:
    from scipy import sparse

    return sparse.coo_matrix((w, (a, b)), shape=shape).tocsr()


def suits(codes: Sequence[np.ndarray]) -> bool:
    """Whether the fixed effects have the shape this solver is meant for.

    A few sweeps of the projection on the two largest effects, started from
    a fixed random vector, show how fast it contracts. The rate is that of
    the steps rather than of the iterates, so the constants of separate
    connected components, which never move, do not count.
    """
    if len(codes) < 2:
        return False
    G = _levels(codes)
    order = sorted(range(len(codes)), key=lambda j: -G[j])
    if G[order[1]] < MIN_LEVELS:
        return False
    a, g = codes[order[0]], G[order[0]]
    n = a.shape[0]
    one = np.ones(n)
    met = np.zeros(g)
    pair = None
    for j in order[1:]:
        table = _tabulate(a, codes[j], one, (g, G[j]))
        met += np.diff(table.indptr)
        pair = table if pair is None else pair
    if float(met @ met) > MAX_FILL * n:
        return False
    assert pair is not None
    back = pair.T.tocsr()
    size_a = np.maximum(np.bincount(a, minlength=g), 1)
    size_b = np.maximum(np.bincount(codes[order[1]], minlength=G[order[1]]), 1)
    v = np.random.default_rng(0).normal(size=G[order[1]])
    steps = []
    for _ in range(_RATE_STEPS):
        new = (back @ ((pair @ v) / size_a)) / size_b
        steps.append(float(np.einsum("i,i,i->", size_b, new - v, new - v)))
        v = new
    # a step at the rounding floor of the first one: already converged
    if steps[-2] <= 1e-24 * steps[0]:
        return False
    return steps[-1] > SLOW_RATE**2 * steps[-2]


class _Normal:
    """The scaled Schur complement for one weight vector."""

    def __init__(self, codes: Sequence[np.ndarray], w: Optional[np.ndarray]) -> None:
        from scipy import sparse

        G = _levels(codes)
        order = sorted(range(len(codes)), key=lambda j: -G[j])
        self.codes = [codes[j] for j in order]
        self.G = G = [G[j] for j in order]
        self.w = w
        n = self.codes[0].shape[0]
        wv = np.ones(n) if w is None else w
        a, rest = self.codes[0], self.codes[1:]
        k = len(rest)

        self.level_w = [np.bincount(c, wv, g) for c, g in zip(self.codes, G)]
        wa = self.level_w[0]
        self.a_inv = np.where(wa > 0, 1.0 / np.where(wa > 0, wa, 1.0), 0.0)
        self.B = sparse.hstack(
            [_tabulate(a, c, wv, (G[0], g)) for c, g in zip(rest, G[1:])], format="csr"
        )
        self.Bt = self.B.T.tocsr()
        blocks: List[List[Any]] = [[None] * k for _ in range(k)]
        for i in range(k):
            blocks[i][i] = sparse.diags(self.level_w[i + 1])
            for j in range(i + 1, k):
                cross = _tabulate(rest[i], rest[j], wv, (G[i + 1], G[j + 1]))
                blocks[i][j], blocks[j][i] = cross, cross.T
        C = sparse.bmat(blocks, format="csr")
        S = (C - self.Bt @ (sparse.diags(self.a_inv) @ self.B)).tocsr()
        # A level met only by its own levels of the largest effect (a firm
        # nobody leaves) has a zero row up to rounding: its coefficient is
        # not needed and is set to zero.
        c_diag, s_diag = C.diagonal(), S.diagonal()
        live = s_diag > 1e-12 * c_diag
        self.s = np.where(live, 1.0 / np.sqrt(np.where(live, s_diag, 1.0)), 0.0)
        self.S = (sparse.diags(self.s) @ S @ sparse.diags(self.s)).tocsr()
        self.offsets = np.cumsum([0] + G[1:])
        self._factor: Any = None

    def sums(self, X: np.ndarray) -> List[np.ndarray]:
        """Weighted group sums of the columns of ``X``, one array per effect."""
        out = [np.empty((g, X.shape[1])) for g in self.G]
        for j in range(X.shape[1]):
            v = X[:, j] if self.w is None else self.w * X[:, j]
            for c, g, o in zip(self.codes, self.G, out):
                o[:, j] = np.bincount(c, v, g)
        return out

    def worst_mean(self, sums: List[np.ndarray]) -> np.ndarray:
        """Largest absolute weighted group mean of each column."""
        worst = np.zeros(sums[0].shape[1])
        for g, lw in zip(sums, self.level_w):
            m = np.abs(g) / np.where(lw > 0, lw, 1.0)[:, None]
            worst = np.maximum(worst, m.max(axis=0))
        return worst

    def rhs(self, sums: List[np.ndarray]) -> np.ndarray:
        b = np.vstack(sums[1:]) - self.Bt @ (self.a_inv[:, None] * sums[0])
        return np.asarray(self.s[:, None] * b)

    def subtract(self, X: np.ndarray, sums: List[np.ndarray], u: np.ndarray) -> None:
        """``X -= D a`` for the scaled solution ``u`` on the smaller effects."""
        a2 = self.s[:, None] * u
        a1 = self.a_inv[:, None] * (sums[0] - self.B @ a2)
        for j in range(X.shape[1]):
            fit = a1[self.codes[0], j]
            for i, c in enumerate(self.codes[1:]):
                fit += a2[self.offsets[i] : self.offsets[i + 1], j][c]
            X[:, j] -= fit

    def direct(self, b: np.ndarray) -> np.ndarray:
        """``S^+ b`` from a factorisation of the slightly shifted ``S``."""
        if self._factor is None:
            from scipy import sparse
            from scipy.sparse.linalg import splu

            from ._fe_direct import _SHIFT

            dead = (self.s == 0).astype(np.float64)
            M = self.S + sparse.diags(dead + _SHIFT)
            self._factor = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A")
        return np.asarray(self._factor.solve(b))


def _dots(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # einsum, not BLAS: the result must not depend on the thread count
    return np.asarray(np.einsum("ij,ij->j", A, B))


def _cg(
    S: Any, b: np.ndarray, target: np.ndarray, max_iter: int, probe: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conjugate gradients, one recursion per column of ``b``.

    ``target``: largest acceptable error of each residualised column in the
    weighted norm. Returns the solution, the steps taken and which columns
    got there. With ``probe`` the run is given up after ``_PROBE`` steps when
    the rate says the budget will not do.
    """
    p = b.shape[1]
    out = np.zeros_like(b)
    iters = np.zeros(p, dtype=int)
    done = np.zeros(p, dtype=bool)
    act = np.arange(p)
    u, r, q = np.zeros_like(b), b.copy(), b.copy()
    rz = _dots(r, r)
    goal = target**2
    gains: List[np.ndarray] = []  # energy removed per step, all columns
    for it in range(1, max_iter + 1):
        Sq = S @ q
        curv = _dots(q, Sq)
        ok = (curv > 0) & (rz > 0)
        alpha = np.where(ok, rz / np.where(ok, curv, 1.0), 0.0)
        u += alpha * q
        r -= alpha * Sq
        gain = np.zeros(p)
        gain[act] = alpha * rz
        gains.append(gain)
        rz_new = _dots(r, r)
        stop = ~ok  # solved exactly (or b was zero)
        err2 = np.zeros(act.size)
        if it >= 2 * _WINDOW:
            now = np.sum(gains[-_WINDOW:], axis=0)[act]
            before = np.sum(gains[-2 * _WINDOW : -_WINDOW], axis=0)[act]
            rate = np.minimum(now / np.where(before > 0, before, 1.0), 0.999)
            err2 = now / (1.0 - rate)  # error a window ago, tail included
            stop = stop | (err2 <= goal[act])
        if stop.any():
            idx = act[stop]
            out[:, idx] = u[:, stop]
            iters[idx], done[idx] = it, True
            keep = ~stop
            act = act[keep]
            if not act.size:
                break
            u, r, q = u[:, keep], r[:, keep], q[:, keep]
            Sq, rz, rz_new, err2 = Sq[:, keep], rz[keep], rz_new[keep], err2[keep]
        if probe and it == _PROBE:
            first = np.sum(gains[_WINDOW : 2 * _WINDOW], axis=0)[act]
            last = np.sum(gains[-_WINDOW:], axis=0)[act]
            drop = np.log(np.maximum(first, 1e-300) / np.maximum(last, 1e-300))
            left = np.log(np.maximum(err2, 1e-300) / np.maximum(goal[act], 1e-300))
            per_step = drop / (_PROBE - 2 * _WINDOW)
            if (left > per_step * (_CG_BUDGET - _PROBE)).any():
                break
        q = r + (rz_new / np.where(rz > 0, rz, 1.0)) * q
        rz = rz_new
        if len(gains) > 2 * _WINDOW and it > _PROBE:
            gains = gains[-2 * _WINDOW :]
    if act.size:
        out[:, act] = u
        iters[act] = it
    return out, iters, done


def residualise_cg(
    X: np.ndarray,
    codes: Sequence[np.ndarray],
    weights: Optional[np.ndarray] = None,
    *,
    check: bool = True,
    state: Optional[Dict[str, Any]] = None,
) -> Optional[CGInfo]:
    """Residualise the columns of ``X`` in place on dense effect codes.

    Returns ``None``, with ``X`` untouched, when the data do not suit the
    solver (skipped with ``check=False``) or when it did not reach the
    accuracy it checks for at the end: every weighted group mean of the
    result at most ``1e-12`` of the column's scale, or at the rounding
    floor below ``1e-9`` of it.

    ``state``: an empty dict kept by a caller that solves the same effects
    again and again with changing weights (iteratively reweighted least
    squares). It remembers whether the data suit the solver and whether the
    normal equations had to be factorised, in which case the next calls do
    so at once.
    """
    if state is None:
        state = {}
    if check:
        if "suits" not in state:
            state["suits"] = suits(codes)
        if not state["suits"]:
            return None
    p = X.shape[1]
    normal = _Normal(codes, weights)
    iters: List[int] = []
    means: List[float] = []
    methods = set()
    blocks = []  # X is only written once every column has passed
    for lo in range(0, p, _CHUNK):
        cols = slice(lo, min(lo + _CHUNK, p))
        R = np.array(X[:, cols], dtype=np.float64, order="F")
        steps = _solve_block(normal, R, methods, state)
        if steps is None:
            return None
        iters += steps[0]
        means += steps[1]
        blocks.append(R)
    lo = 0
    for R in blocks:
        X[:, lo : lo + R.shape[1]] = R
        lo += R.shape[1]
    return CGInfo(iters, [True] * p, means, "direct" if "direct" in methods else "cg")


def _solve_block(
    normal: _Normal, R: np.ndarray, methods: set[str], state: Dict[str, Any]
) -> Optional[tuple[List[int], List[float]]]:
    """Residualise ``R`` in place; ``None`` when the check at the end fails."""
    w = normal.w
    scale = np.abs(R).max(axis=0)
    wsum = float(R.shape[0]) if w is None else float(w.sum())
    if not np.isfinite(scale).all() or not wsum > 0:
        return None
    raw = np.sqrt(wsum) * scale
    for j in range(R.shape[1]):  # the constant is in the span
        R[:, j] -= float(R[:, j].sum() if w is None else (w * R[:, j]).sum()) / wsum

    total = np.zeros(R.shape[1], dtype=int)
    sums = normal.sums(R)
    worst = normal.worst_mean(sums)
    for sweep in range(_MAX_REFINE):
        norm = np.sqrt(
            np.array(
                [
                    np.einsum("i,i->", c, c if w is None else w * c)
                    for c in (R[:, j] for j in range(R.shape[1]))
                ]
            )
        )
        target = _TOL * norm + 8.0 * _EPS * raw
        b = normal.rhs(sums)
        u, done = np.zeros_like(b), np.zeros(b.shape[1], dtype=bool)
        if not state.get("direct"):
            u, steps, done = _cg(normal.S, b, target, _CG_BUDGET, probe=True)
            total += steps
            methods.add("cg")
        if not done.all():
            try:
                u[:, ~done] = normal.direct(b[:, ~done])
                methods.add("direct")
                state["direct"] = True
            except (MemoryError, RuntimeError):
                u, steps, done = _cg(normal.S, b, target, _CG_MAX, probe=False)
                total += steps
                if not done.all():
                    return None
        normal.subtract(R, sums, u)
        sums = normal.sums(R)
        previous, worst = worst, normal.worst_mean(sums)
        if (worst <= _TOL * scale).all():
            break
        if sweep and (worst >= 0.5 * previous).all():  # rounding floor
            break
    if not (worst <= 1e-9 * scale).all():
        return None
    return [int(t) for t in total], [float(v) for v in worst]


__all__ = ["CGInfo", "SOLVER_LABEL", "residualise_cg", "suits"]
