"""
Adaptive quadrature over nested random effects.

The random effects of a nested model form a tree: rows sit in innermost
groups, those in the groups above, up to independent top-level clusters.
For one cluster with effects ``b`` (all levels stacked), conditional mode
``b_hat`` and negative Hessian ``H`` of the log integrand there, the
Gaussian ``N(b_hat, H^{-1})`` factorises along the tree,

    p(u_top) * prod p(u_child | ancestors),

with the conditional mean linear in the ancestors' deviations from their
modes.  Nodes are placed level by level on that factorisation (the scaling
of multilevel adaptive Gaussian quadrature, [@pinheiro2006efficient]):
``K ** q`` points per group and level, inner sums nested inside outer ones,
so the cost per row is ``K ** (sum of q)`` whatever the number of groups.
With one point per dimension the sum is the joint Laplace approximation.
With one level it is the rule of :mod:`._glmm_multi` (Stata
``intmethod(mcaghermite)``).

The kernel knows nothing about the response: it receives
``curv_score(eta)`` (negative second and first derivative of every row's
log-likelihood in its linear predictor) and ``loglik_vec(eta, rows)``.
It returns one log-likelihood per top-level cluster, which is what
cluster-robust scores need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ._glmm_multi import tensor_nodes

__all__ = ["Tree", "TreeState", "tree_loglik", "tree_mode"]

_LOG_2PI = float(np.log(2.0 * np.pi))
#: largest rows x nodes block evaluated at once
_CHUNK = 4_000_000

CurvScore = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
LogLik = Callable[[np.ndarray, slice], np.ndarray]


@dataclass
class Tree:
    """Nested design; every array is in the sorted row / group order."""

    order: np.ndarray  # sorted position -> original row
    Z: np.ndarray  # (n, Q) random-effect columns, top level first
    q: List[int]  # random effects per level
    #: level l: first child of every group (a group of level l + 1, or a row)
    starts: List[np.ndarray]
    #: level l >= 1: index of the parent group (level 0: unused)
    parent: List[np.ndarray]
    #: level l: group of every row
    row_group: List[np.ndarray]
    #: level l: position of every group in order of first appearance
    appearance: List[np.ndarray]
    labels: List[List[Any]]  # group keys in order of first appearance

    @property
    def n_levels(self) -> int:
        return len(self.q)

    @property
    def n_groups(self) -> List[int]:
        return [int(s.size) for s in self.starts]

    def top_of(self, level: int) -> np.ndarray:
        """Top-level cluster of every group of ``level``."""
        out = np.arange(self.n_groups[level])
        for lv in range(level, 0, -1):
            out = self.parent[lv][out]
        return np.asarray(out)

    @classmethod
    def build(
        cls, df: pd.DataFrame, levels: Sequence[str], Zs: Sequence[np.ndarray]
    ) -> "Tree":
        """Level ``i`` groups are the distinct combinations of ``levels[:i+1]``."""
        codes = [
            df.groupby(list(levels[: i + 1]), sort=False).ngroup().to_numpy()
            for i in range(len(levels))
        ]
        n = len(df)
        order = np.lexsort(tuple([np.arange(n)] + codes[::-1]))
        labels: List[List[Any]] = []
        for i, c in enumerate(codes):
            first = np.unique(c, return_index=True)[1]
            sub = df[list(levels[: i + 1])].iloc[first]
            if i == 0:
                labels.append(list(sub.iloc[:, 0]))
            else:
                labels.append(list(sub.itertuples(index=False, name=None)))
        row_group, appearance, row_starts = [], [], []
        for c in codes:
            cs = c[order]
            st = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            row_starts.append(st)
            appearance.append(cs[st])
            row_group.append(np.repeat(np.arange(st.size), np.diff(np.r_[st, n])))
        starts = [
            np.searchsorted(row_starts[i + 1], row_starts[i])
            for i in range(len(levels) - 1)
        ] + [row_starts[-1]]
        parent = [np.zeros(row_starts[0].size, dtype=np.intp)] + [
            row_group[i - 1][row_starts[i]] for i in range(1, len(levels))
        ]
        Zs = [np.asarray(Z, dtype=float).reshape(n, -1) for Z in Zs]
        return cls(
            order=order,
            Z=np.hstack(Zs)[order],
            q=[Z.shape[1] for Z in Zs],
            starts=starts,
            parent=parent,
            row_group=row_group,
            appearance=appearance,
            labels=labels,
        )


@dataclass
class TreeState:
    """Conditional modes and the factorised curvature at them."""

    b: List[np.ndarray]  # level l: (G_l, q_l)
    H: List[np.ndarray] = field(default_factory=list)  # Schur-reduced blocks
    B: List[np.ndarray] = field(default_factory=list)  # regression on ancestors
    converged: bool = False

    @classmethod
    def zeros(cls, tree: Tree) -> "TreeState":
        return cls(b=[np.zeros((g, q)) for g, q in zip(tree.n_groups, tree.q)])


def _offsets(q: Sequence[int]) -> List[int]:
    return [0] + [int(v) for v in np.cumsum(q)]


def _eliminate(
    tree: Tree,
    W: np.ndarray,
    s: np.ndarray,
    b: List[np.ndarray],
    Ginv: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Newton step by block elimination, leaves first: ``(step, H, B)``."""
    L, off = tree.n_levels, _offsets(tree.q)
    Z = tree.Z
    WZ = W[:, None] * Z
    M = np.add.reduceat(WZ[:, :, None] * Z[:, None, :], tree.starts[-1], axis=0)
    g = np.add.reduceat(s[:, None] * Z, tree.starts[-1], axis=0)
    Hs: List[np.ndarray] = [np.zeros(0)] * L
    Bs: List[np.ndarray] = [np.zeros(0)] * L
    a: List[np.ndarray] = [np.zeros(0)] * L
    for lv in range(L - 1, -1, -1):
        up, own = slice(0, off[lv]), slice(off[lv], off[lv + 1])
        H = M[:, own, own] + Ginv[lv]
        rhs = np.concatenate(
            [M[:, own, up], (g[:, own] - b[lv] @ Ginv[lv])[:, :, None]], axis=2
        )
        sol = np.linalg.solve(H, rhs)
        Hs[lv], Bs[lv], a[lv] = H, sol[:, :, :-1], sol[:, :, -1]
        if lv:
            C = M[:, up, own]
            S = M[:, up, up] - C @ Bs[lv]
            gu = g[:, up] - np.einsum("gij,gj->gi", C, a[lv])
            M = np.add.reduceat(S, tree.starts[lv - 1], axis=0)
            g = np.add.reduceat(gu, tree.starts[lv - 1], axis=0)
    step = [a[0]]
    path = a[0]
    for lv in range(1, L):
        above = path[tree.parent[lv]]
        d = a[lv] - np.einsum("gij,gj->gi", Bs[lv], above)
        step.append(d)
        path = np.concatenate([above, d], axis=1)
    return step, Hs, Bs


def _eta(tree: Tree, eta_fixed: np.ndarray, b: List[np.ndarray]) -> np.ndarray:
    full = np.concatenate([b[lv][tree.row_group[lv]] for lv in range(len(b))], axis=1)
    return np.asarray(eta_fixed + np.einsum("nq,nq->n", tree.Z, full))


def tree_mode(
    tree: Tree,
    eta_fixed: np.ndarray,
    Ginv: List[np.ndarray],
    curv_score: CurvScore,
    loglik_vec: LogLik,
    b0: List[np.ndarray],
    max_inner: int = 60,
    tol: float = 1e-10,
) -> TreeState:
    """Joint conditional modes of every top-level cluster (damped Newton).

    Steps are capped at ``5 max(|b|, 1)`` per cluster and halved until the
    cluster's log integrand does not fall, as in :func:`.multi_mode`.
    """
    L = tree.n_levels
    tops = [tree.top_of(lv) for lv in range(L)]
    n_top = tree.n_groups[0]
    row_starts = np.searchsorted(tree.row_group[0], np.arange(n_top))
    everything = slice(0, tree.Z.shape[0])

    def integrand(b: List[np.ndarray]) -> np.ndarray:
        ll = loglik_vec(_eta(tree, eta_fixed, b)[:, None], everything)[:, 0]
        out = np.add.reduceat(ll, row_starts)
        for lv in range(L):
            quad = np.einsum("ga,ab,gb->g", b[lv], Ginv[lv], b[lv])
            out = out - 0.5 * np.bincount(tops[lv], weights=quad, minlength=n_top)
        return np.asarray(out)

    def norm(v: List[np.ndarray]) -> np.ndarray:
        sq = np.zeros(n_top)
        for lv in range(L):
            sq += np.bincount(tops[lv], weights=np.sum(v[lv] ** 2, 1), minlength=n_top)
        return np.asarray(np.sqrt(sq))

    b = [v.astype(float).copy() for v in b0]
    f_cur = integrand(b)
    done = converged = False
    for _ in range(max_inner):
        W, s = curv_score(_eta(tree, eta_fixed, b))
        try:
            step, _, _ = _eliminate(tree, W, s, b, Ginv)
        except np.linalg.LinAlgError:
            break
        snorm, bnorm = norm(step), norm(b) + 1e-12
        cap = 5.0 * np.maximum(bnorm, 1.0)
        scale = np.where(snorm > cap, cap / np.maximum(snorm, 1e-300), 1.0)
        for _h in range(30):
            b_new = [b[lv] + scale[tops[lv]][:, None] * step[lv] for lv in range(L)]
            f_new = integrand(b_new)
            worse = ~(f_new >= f_cur - 1e-12 * np.abs(f_cur))
            if not np.any(worse):
                break
            scale[worse] *= 0.5
        b, f_cur = b_new, f_new
        if done:
            converged = True
            break
        done = bool(np.all(snorm * scale < tol * (1.0 + bnorm)))
    W, s = curv_score(_eta(tree, eta_fixed, b))
    _, H, B = _eliminate(tree, W, s, b, Ginv)
    return TreeState(b=b, H=H, B=B, converged=converged)


def _node_scale(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``L`` with ``L L' = H^{-1}`` per group, and ``log|L|``.

    Stata orders the effects of a level slopes first, intercept last, and
    the tensor rule is not rotation invariant: factor in that order.
    """
    q = H.shape[1]
    perm = np.r_[np.arange(1, q), 0]
    Hinv = np.linalg.inv(H[:, perm][:, :, perm])
    Lp = np.linalg.cholesky(0.5 * (Hinv + np.swapaxes(Hinv, 1, 2)))
    out = np.zeros_like(Lp)
    out[:, perm, :] = Lp
    logdet = np.sum(np.log(np.diagonal(Lp, axis1=1, axis2=2)), axis=1)
    return out, logdet


def tree_loglik(
    tree: Tree,
    eta_fixed: np.ndarray,
    Gs: Sequence[np.ndarray],
    curv_score: CurvScore,
    loglik_vec: LogLik,
    state: TreeState,
    gh_nodes: np.ndarray,
    gh_log_weights: np.ndarray,
) -> Optional[np.ndarray]:
    """Marginal log-likelihood of every top-level cluster.

    Warm-starts the modes from ``state`` and leaves the new ones there.
    ``None`` when a covariance or curvature is not positive definite.
    """
    L = tree.n_levels
    try:
        LG = [np.linalg.cholesky(G) for G in Gs]
        Ginv = [np.linalg.inv(G) for G in Gs]
        new = tree_mode(tree, eta_fixed, Ginv, curv_score, loglik_vec, state.b)
        scales = [_node_scale(H) for H in new.H]
    except np.linalg.LinAlgError:
        return None
    state.b, state.H, state.B, state.converged = new.b, new.H, new.B, new.converged
    rules = [tensor_nodes(gh_nodes, gh_log_weights, q) for q in tree.q]
    total = int(np.prod([r[1].size for r in rules]))
    n = tree.Z.shape[0]
    n_top = tree.n_groups[0]
    eta_hat = _eta(tree, eta_fixed, state.b)
    # bounds[l][j]: first group of level l below top cluster j (rows last)
    bounds = [np.arange(n_top + 1)]
    for lv in range(1, L):
        bounds.append(np.r_[tree.starts[lv - 1], tree.n_groups[lv]][bounds[-1]])
    row_bounds = np.r_[tree.starts[-1], n][bounds[-1]]
    per_chunk = max(_CHUNK // max(total, 1), 1)
    out = np.empty(n_top)
    a = 0
    while a < n_top:
        z = int(np.searchsorted(row_bounds, row_bounds[a] + per_chunk, side="right"))
        z = min(max(z - 1, a + 1), n_top)
        span = [slice(int(bd[a]), int(bd[z])) for bd in bounds]
        rows = slice(int(row_bounds[a]), int(row_bounds[z]))
        out[a:z] = _integrate(
            tree, eta_hat, LG, loglik_vec, state, scales, rules, span, rows
        )
        a = z
    return out if np.all(np.isfinite(out)) else None


def _integrate(
    tree: Tree,
    eta_hat: np.ndarray,
    LG: List[np.ndarray],
    loglik_vec: LogLik,
    state: TreeState,
    scales: List[Tuple[np.ndarray, np.ndarray]],
    rules: List[Tuple[np.ndarray, np.ndarray]],
    span: List[slice],
    rows: slice,
) -> np.ndarray:
    """Nested sums for one run of top-level clusters."""
    L = tree.n_levels
    dev: np.ndarray = np.zeros(0)  # (G_l, M_l, Q_l): deviations along the path
    logterm: List[np.ndarray] = []
    for lv in range(L):
        sl = span[lv]
        q = tree.q[lv]
        Zg, lw = rules[lv]
        m = lw.size
        shift = np.sqrt(2.0) * np.einsum("gab,mb->gma", scales[lv][0][sl], Zg)
        if lv == 0:
            own = shift
            dev = own
            above_m = 1
        else:
            par = tree.parent[lv][sl] - span[lv - 1].start
            above = dev[par]
            above_m = above.shape[1]
            mean = -np.einsum("gij,gmj->gmi", state.B[lv][sl], above)
            own = (mean[:, :, None, :] + shift[:, None, :, :]).reshape(
                shift.shape[0], above_m * m, q
            )
            dev = np.concatenate([np.repeat(above, m, axis=1), own], axis=2)
        U = state.b[lv][sl][:, None, :] + own
        sol = np.linalg.solve(LG[lv], U.reshape(-1, q).T).T.reshape(U.shape)
        logterm.append(
            -0.5 * q * _LOG_2PI
            - float(np.sum(np.log(np.diag(LG[lv]))))
            - 0.5 * np.sum(sol * sol, axis=2)
            + np.tile(np.sum(Zg * Zg, axis=1) + lw, above_m)[None, :]
            + (0.5 * q * np.log(2.0) + scales[lv][1][sl])[:, None]
        )
    leaf = tree.row_group[-1][rows] - span[-1].start
    eta = np.repeat(eta_hat[rows][:, None], dev.shape[1], axis=1)
    for k in range(tree.Z.shape[1]):
        eta += tree.Z[rows, k][:, None] * dev[leaf, :, k]
    T = loglik_vec(eta, rows)
    origin = rows.start
    for lv in range(L - 1, -1, -1):
        T = np.add.reduceat(T, tree.starts[lv][span[lv]] - origin, axis=0)
        T = (T + logterm[lv]).reshape(T.shape[0], -1, rules[lv][1].size)
        T = special.logsumexp(T, axis=2)
        origin = span[lv].start
    return np.asarray(T[:, 0])
