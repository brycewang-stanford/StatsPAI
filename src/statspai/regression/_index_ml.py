"""Maximum likelihood for models written in linear indices.

The count models of ``sp.count_reg`` and ``sp.bivariate_count`` have a
log-likelihood contribution ``l_i(eta_1i, ..., eta_Ei)`` in a few linear
indices ``eta_e = X_e b_e``: the log mean, a log dispersion, a log odds of a
structural zero, and so on. A scalar ancillary parameter is an index on a
constant. The derivatives in the parameters then follow from those in the
indices by the chain rule,

    d l / d b_e = sum_i l_e X_ei,
    d2 l / d b_e d b_f' = sum_i l_ef X_ei X_fi',

and the first ones are exact (complex step), the second a central
difference of the first in the index, whose scale is that of a logarithm.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import NumericalInstability

__all__ = ["IndexFit", "index_derivatives", "fit_index_ml", "block_positions"]

#: ``[eta_1, ..., eta_E] -> (n,) log-likelihood contributions``; complex-safe
ObsIndex = Callable[[List[np.ndarray]], np.ndarray]

_IMAG = 1e-30


class IndexFit(NamedTuple):
    """What :func:`fit_index_ml` returns, in the units of the designs given."""

    theta: np.ndarray
    ll: float
    llobs: np.ndarray
    #: per-observation scores, unweighted, ``(n, K)``
    scores: np.ndarray
    hessian: np.ndarray
    #: ``(-hessian)^{-1}``
    bread: np.ndarray
    converged: bool
    #: ``g' (-H)^{-1} g`` at the last iterate
    criterion: float
    n_iter: int


def block_positions(widths: Sequence[int]) -> List[np.ndarray]:
    """Positions of each equation's coefficients in the stacked vector."""
    ends = np.cumsum([0] + list(widths))
    return [np.arange(ends[i], ends[i + 1]) for i in range(len(widths))]


def _gradient(obs: ObsIndex, etas: List[np.ndarray]) -> np.ndarray:
    n = etas[0].size
    out = np.empty((n, len(etas)))
    for e in range(len(etas)):
        z = [v.astype(complex) if j == e else v for j, v in enumerate(etas)]
        z[e] = z[e] + 1j * _IMAG
        out[:, e] = np.imag(obs(z)) / _IMAG
    return out


def index_derivatives(
    obs: ObsIndex, etas: List[np.ndarray], *, fine: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(l, l_e, l_ef)`` of every observation.

    ``fine`` extrapolates the difference of the gradients from two steps
    (error of order ``h^4``); the plain difference is what the iterations
    use.
    """
    E = len(etas)
    value = np.real(obs(etas))
    G = _gradient(obs, etas)
    H = np.empty((value.size, E, E))
    h = 1e-3 if fine else 1e-5
    for e in range(E):

        def shifted(step: float) -> np.ndarray:
            up = [v + step if j == e else v for j, v in enumerate(etas)]
            dn = [v - step if j == e else v for j, v in enumerate(etas)]
            return np.asarray((_gradient(obs, up) - _gradient(obs, dn)) / (2 * step))

        D = shifted(h)
        if fine:
            D = (4.0 * shifted(0.5 * h) - D) / 3.0
        H[:, e, :] = D
    return value, G, 0.5 * (H + np.transpose(H, (0, 2, 1)))


def _standardise(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(X M, M)``: columns centred (when a constant is there) and scaled."""
    k = X.shape[1]
    M = np.eye(k)
    if k == 1:
        return X, M
    const = [j for j in range(k) if np.ptp(X[:, j]) == 0 and X[0, j] != 0]
    c = const[0] if const else None
    for j in range(k):
        if j == c:
            continue
        col = X[:, j]
        mean = float(col.mean()) if c is not None else 0.0
        scale = float(np.sqrt(np.mean((col - mean) ** 2)))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        M[j, j] = 1.0 / scale
        if c is not None:
            M[c, j] = -mean / (scale * X[0, c])
    return X @ M, M


def _ascent(H: np.ndarray, g: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Newton step, and whether the Hessian is negative definite there."""
    A = -0.5 * (H + H.T)
    d = np.sqrt(np.maximum(np.abs(np.diag(A)), 1e-300))
    A = A / np.outer(d, d)
    w, U = np.linalg.eigh(A)
    concave = bool(w.min() > 1e-13 * max(1.0, float(w.max())))
    if not concave:
        w = np.maximum(np.abs(w), 1e-4 * max(1.0, float(np.abs(w).max())))
    step = (U @ ((U.T @ (g / d)) / w)) / d
    return np.asarray(step), concave


def _information_inverse(H: np.ndarray) -> np.ndarray:
    """Inverse of ``-H``; NaN where it is not negative definite."""
    A = -0.5 * (H + H.T)
    d = np.sqrt(np.maximum(np.abs(np.diag(A)), 1e-300))
    A = A / np.outer(d, d)
    try:
        w = np.linalg.eigvalsh(A)
        if not np.all(np.isfinite(w)) or w.min() <= 1e-13 * w.max():
            return np.full_like(A, np.nan)
        return np.asarray(np.linalg.inv(A) / np.outer(d, d))
    except np.linalg.LinAlgError:
        return np.full_like(A, np.nan)


def fit_index_ml(
    obs: ObsIndex,
    designs: Sequence[np.ndarray],
    starts: Sequence[np.ndarray],
    *,
    weights: Optional[np.ndarray] = None,
    maxiter: int = 200,
    max_step: float = 3.0,
    who: str = "ml",
) -> IndexFit:
    """Maximise ``sum_i w_i l_i`` from the best of several starting vectors.

    Newton-Raphson on regressors centred and scaled internally. A step that
    would move some index by more than ``max_step`` (root mean square) is
    shortened, then halved until the log-likelihood does not decrease.
    Convergence is Stata's rule ``g' (-H)^{-1} g < 1e-5`` at a negative
    definite Hessian; the iterations run on to rounding error.
    """
    widths = [X.shape[1] for X in designs]
    pos = block_positions(widths)
    K = int(sum(widths))
    std = [_standardise(np.asarray(X, dtype=float)) for X in designs]
    Z = [s[0] for s in std]
    M = np.zeros((K, K))
    for p, s in zip(pos, std):
        M[np.ix_(p, p)] = s[1]
    w = None if weights is None else np.asarray(weights, dtype=float)

    def total(values: np.ndarray) -> float:
        v = float(np.sum(values if w is None else w * values))
        return v if np.isfinite(v) else -np.inf

    def etas(t: np.ndarray) -> List[np.ndarray]:
        return [A @ t[p] for A, p in zip(Z, pos)]

    def value(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            return total(np.real(obs(etas(t))))

    def assemble(
        G: np.ndarray, Hi: np.ndarray, D: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        S = np.hstack([G[:, [e]] * D[e] for e in range(len(D))])
        H = np.empty((K, K))
        for e, pe in enumerate(pos):
            for f, pf in enumerate(pos):
                if f < e:
                    continue
                c = Hi[:, e, f] if w is None else w * Hi[:, e, f]
                block = D[e].T @ (c[:, None] * D[f])
                H[np.ix_(pe, pf)] = block
                H[np.ix_(pf, pe)] = block.T
        return S, H

    best: Optional[np.ndarray] = None
    best_ll = -np.inf
    for start in starts:
        point = np.asarray(np.linalg.solve(M, np.asarray(start, dtype=float)))
        v = value(point)
        if v > best_ll:
            best, best_ll = point, v
    if best is None:
        raise NumericalInstability(
            f"{who}: the log-likelihood is not finite at the starting values.",
            recovery_hint="Rescale the regressors or check the outcome.",
        )
    theta, ll = best, best_ll
    crit, concave, it, polish, idle = np.inf, False, 0, 0, 0
    for it in range(1, maxiter + 1):
        with np.errstate(all="ignore"):
            _, G, Hi = index_derivatives(obs, etas(theta))
        S, H = assemble(G, Hi, Z)
        g = S.sum(axis=0) if w is None else w @ S
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        step, concave = _ascent(H, g)
        crit = float(g @ step)
        if concave and crit < 1e-8:
            polish += 1
            if crit < 1e-24 or polish > 4:
                break
        moved = max(float(np.sqrt(np.mean(v**2))) for v in etas(step))
        if moved > max_step:
            step = step * (max_step / moved)
        for _ in range(40):
            new = value(theta + step)
            if new >= ll - 1e-13 * max(1.0, abs(ll)):
                break
            step = step / 2.0
        else:
            break
        # a parameter that runs to a limit improves the likelihood by less
        # and less without ever meeting the gradient rule
        idle = idle + 1 if new - ll < 1e-10 * max(1.0, abs(ll)) else 0
        theta, ll = theta + step, new
        if idle >= 8:
            break
    with np.errstate(all="ignore"):
        llobs, G, Hi = index_derivatives(obs, etas(theta), fine=True)
    _, H_std = assemble(G, Hi, Z)
    g = (G if w is None else w[:, None] * G).T
    grad = np.concatenate([g[e] @ Z[e] for e in range(len(Z))])
    bread_std = _information_inverse(H_std)
    crit = float(grad @ bread_std @ grad) if np.all(np.isfinite(bread_std)) else np.inf
    S, H = assemble(G, Hi, [np.asarray(X, dtype=float) for X in designs])
    return IndexFit(
        theta=M @ theta,
        ll=total(llobs),
        llobs=llobs,
        scores=S,
        hessian=H,
        bread=M @ bread_std @ M.T,
        converged=bool(np.isfinite(crit) and crit < 1e-5),
        criterion=crit,
        n_iter=it,
    )


def likelihood_tests(ll: float, ll0: float, df: int) -> Dict[str, Any]:
    """LR chi2 against a nested model, its p-value and the pseudo R2."""
    from .._deferred import stats

    lr = 2.0 * (ll - ll0)
    return {
        "ll_null": ll0,
        "lr_chi2": lr,
        "lr_df": df,
        "lr_pvalue": float(stats.chi2.sf(lr, df)) if df > 0 else float("nan"),
        "pseudo_r2": 1.0 - ll / ll0 if ll0 != 0 else float("nan"),
    }
