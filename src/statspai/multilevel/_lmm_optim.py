"""
Convergence certificate and bounded finish for the profiled LMM criterion.

``sp.mixed`` maximises the profiled (RE)ML criterion with L-BFGS-B on a
forward-difference gradient, then finishes with Newton steps
(:func:`statspai.multilevel.glmm._newton_polish`).  On a flat criterion
of order 10^4 the forward-difference gradient carries noise of order
``eps * |f| / 1e-8 ~ 1e-4``, so the quasi-Newton search stops wherever
its relative-change rule fires, and a Newton step on a noisy Hessian
can fail to make progress, which the polish reads as convergence.  Two
textbook fits stopped 1.4e-3 (Rabe-Hesketh and Skrondal, ``asian``) and
1.2e-3 (Mitchell, ``school_read``) short of the maximum.

:func:`lmm_certified` checks the Newton decrement ``g' H^{-1} g`` with a
central-difference gradient and a Richardson-extrapolated Hessian; it is
the analogue of Stata's ``nrtolerance()``.  When a fit is not certified,
:func:`lmm_bounded_finish` restarts L-BFGS-B from the stopping point
with a central-difference gradient and a near-zero relative tolerance,
in a parameterisation that contains the boundary of the covariance
space (Cholesky diagonal / standard deviations entered directly, bounded
below by zero).  Certified fits never reach the finish, so their numbers
do not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from ._core import _n_cov_params

__all__ = [
    "lmm_certified",
    "lmm_bounded_finish",
    "BoundedFinish",
    "lmm_snap_zero_variances",
]


def _central_gradient(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    """Central differences with a step relative to each coordinate."""
    x = np.asarray(x, dtype=float)
    g = np.zeros(x.size)
    for i in range(x.size):
        h = 1e-6 * max(1.0, abs(x[i]))
        e = np.zeros(x.size)
        e[i] = h
        g[i] = (float(f(x + e)) - float(f(x - e))) / (2.0 * h)
    return g


def lmm_certified(crit: Callable[[np.ndarray], float], x: np.ndarray) -> bool:
    """Is ``x`` a certified local minimum of ``crit``?

    Certified means the Richardson-extrapolated Hessian is positive
    definite and the Newton decrement ``g' H^{-1} g`` (twice the predicted
    distance to the minimum in criterion units) is below
    ``1e-9 * max(1, |f|)``.  The numerical-derivative noise floor of the
    decrement is many orders below that threshold for criteria of any
    practical size.
    """
    from .glmm import _numerical_hessian

    x = np.asarray(x, dtype=float)
    f0 = float(crit(x))
    if not np.isfinite(f0):
        return False
    H = (
        4.0 * _numerical_hessian(crit, x, step=1e-3)
        - _numerical_hessian(crit, x, step=2e-3)
    ) / 3.0
    try:
        L = np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return False
    g = _central_gradient(crit, x)
    z = np.linalg.solve(L, g)
    return bool(float(z @ z) <= 1e-9 * max(1.0, abs(f0)))


@dataclass
class BoundedFinish:
    """Outcome of :func:`lmm_bounded_finish`."""

    G: np.ndarray
    sigma2: float
    fun: float
    #: some variance (unstructured: some conditional variance) is zero
    on_boundary: bool
    #: the solution in the working (log) parameterisation; ``None`` on
    #: the boundary, where it does not exist
    x_log: Optional[np.ndarray]


def lmm_bounded_finish(
    nll_at: Callable[[np.ndarray, float], float],
    x_log: np.ndarray,
    q: int,
    cov_type: str,
    maxiter: int,
) -> Optional[BoundedFinish]:
    """Restart from ``x_log`` in a parameterisation containing the boundary.

    ``nll_at(G, sigma2)`` is the profiled criterion; ``x_log`` the current
    point in the working parameterisation of :func:`._core._unpack_G`
    followed by ``log sigma2``.  Returns ``None`` when the restart does
    not lower the criterion.
    """
    x_log = np.asarray(x_log, dtype=float)
    n_cov = _n_cov_params(q, cov_type)
    f_start = float(nll_at(*_G_from_log(x_log, q, cov_type)))

    if cov_type == "unstructured":
        tril = np.tril_indices(q)
        diag_pos = np.flatnonzero(tril[0] == tril[1])

        def G_of(par: np.ndarray) -> np.ndarray:
            L = np.zeros((q, q))
            L[tril] = par[:n_cov]
            return L @ L.T

        raw0 = x_log.copy()
        raw0[diag_pos] = np.exp(raw0[diag_pos])
        nonneg = set(diag_pos.tolist())
    else:
        # identity / diagonal: standard deviations, G = diag(sd^2)
        def G_of(par: np.ndarray) -> np.ndarray:
            sd = par[:n_cov]
            return np.diag(np.resize(sd**2, q))

        raw0 = x_log.copy()
        raw0[:n_cov] = np.exp(0.5 * raw0[:n_cov])
        nonneg = set(range(n_cov))

    def fr(par: np.ndarray) -> float:
        return float(nll_at(G_of(par), float(np.exp(par[n_cov]))))

    nonneg_idx = np.array(sorted(nonneg), dtype=np.intp)
    opts = {"maxiter": max(int(maxiter), 1000), "ftol": 1e-15, "gtol": 1e-10}

    def run(start: np.ndarray, zero: np.ndarray) -> np.ndarray:
        bounds: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * (
            n_cov + 1
        )
        for i in nonneg_idx:
            bounds[i] = (0.0, 0.0) if i in zero else (0.0, None)
        out = minimize(
            fr,
            start,
            jac=lambda z: _central_gradient(fr, z),
            method="L-BFGS-B",
            bounds=bounds,
            options=opts,
        )
        return np.asarray(out.x, dtype=float)

    par = run(raw0, np.array([], dtype=np.intp))
    f_new = fr(par)
    if not (np.isfinite(f_new) and f_new < f_start - 1e-12 * max(1.0, abs(f_start))):
        return None

    # Entries whose (conditional) standard deviation is small relative to
    # the scale of the fit: the criterion is flat to second order at zero
    # in each of them, so the bounded search stops short of a maximum on
    # the boundary.  Refit with them held at zero and keep the boundary
    # solution when it is at least as good.
    small = nonneg_idx[_relative_sd(par, q, cov_type, n_cov) < 5e-2]
    on_boundary = False
    trials = [small] + (
        [small[[k]] for k in range(small.size)] if small.size > 1 else []
    )
    for zero in trials if small.size else []:
        start = par.copy()
        start[zero] = 0.0
        par_b = run(start, zero)
        f_b = fr(par_b)
        if np.isfinite(f_b) and f_b <= f_new + 1e-12 * max(1.0, abs(f_new)):
            par, f_new, on_boundary = par_b, f_b, True
            break

    sigma2 = float(np.exp(par[n_cov]))
    G = G_of(par)
    if on_boundary or np.any(par[nonneg_idx] <= 0.0):
        return BoundedFinish(G, sigma2, f_new, True, None)
    x_new = par.copy()
    if cov_type == "unstructured":
        x_new[nonneg_idx] = np.log(par[nonneg_idx])
    else:
        x_new[:n_cov] = 2.0 * np.log(par[:n_cov])
    return BoundedFinish(G, sigma2, f_new, False, x_new)


def _relative_sd(par: np.ndarray, q: int, cov_type: str, n_cov: int) -> np.ndarray:
    """Each non-negative entry relative to the scale it is compared with.

    Unstructured: ``L_ii`` over the marginal standard deviation of row
    ``i`` (the conditional share).  Identity / diagonal: the standard
    deviation over the largest of them and the residual one.
    """
    if cov_type == "unstructured":
        tril = np.tril_indices(q)
        L = np.zeros((q, q))
        L[tril] = par[:n_cov]
        sd = np.sqrt(np.einsum("ij,ij->i", L, L))
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(sd > 0, np.abs(np.diag(L)) / sd, 0.0)
        # The first row's ratio is 1 by construction; compare the marginal
        # standard deviation with the largest one instead.
        out[0] = abs(L[0, 0]) / max(float(np.max(sd)), np.finfo(float).tiny)
        return np.asarray(out, dtype=float)
    sd = np.abs(par[:n_cov])
    scale = max(float(np.max(sd)), float(np.exp(0.5 * par[n_cov])))
    return np.asarray(sd / scale, dtype=float)


def _G_from_log(x_log: np.ndarray, q: int, cov_type: str) -> Tuple[np.ndarray, float]:
    from ._core import _unpack_G

    n_cov = _n_cov_params(q, cov_type)
    return _unpack_G(x_log[:n_cov], q, cov_type), float(np.exp(x_log[n_cov]))


def lmm_snap_zero_variances(
    nll_at: Callable[[np.ndarray, float], float],
    G: np.ndarray,
    sigma2: float,
    f_cur: float,
    rel: float = 1e-6,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Set variances that converge to zero exactly to zero.

    In the log parameterisation a variance whose maximum lies on the
    boundary is approached only asymptotically, so the optimiser stops at
    some tiny positive value (``sp.mixed`` stopped at 4e-10 and 4.9e-9 on
    two textbook fits; Stata ``xtreg, mle`` reports ``sigma_u = 0``).
    A diagonal entry ``G_ii`` below ``rel * sigma2`` is set to zero, with
    its row and column, when (i) the criterion at zero is no worse than at
    the stopping point and (ii) the criterion rises when the variance
    moves off zero (one-sided derivative at zero not negative), i.e. the
    maximum is on the boundary.

    The residual variance is then re-maximised with ``G`` held, so it is
    the maximum of the restricted model (with no random effect left, the
    linear model).  Returns ``(G_snapped, sigma2, nll)`` or ``None`` when
    nothing was snapped.
    """
    G = np.asarray(G, dtype=float)
    q = G.shape[0]
    tol = 1e-10 * max(1.0, abs(float(f_cur)))
    out = G.copy()
    f_out = float(f_cur)
    snapped = False
    for i in range(q):
        if not (0.0 <= out[i, i] < rel * sigma2):
            continue
        G0 = out.copy()
        G0[i, :] = 0.0
        G0[:, i] = 0.0
        f0 = float(nll_at(G0, sigma2))
        if not (np.isfinite(f0) and f0 <= f_out + tol):
            continue
        Gh = G0.copy()
        Gh[i, i] = rel * sigma2
        fh = float(nll_at(Gh, sigma2))
        if not (np.isfinite(fh) and fh >= f0):
            continue
        out, f_out, snapped = G0, min(f0, f_out), True
    if not snapped:
        return None
    from scipy.optimize import minimize_scalar

    ls0 = float(np.log(sigma2))
    opt = minimize_scalar(
        lambda ls: float(nll_at(out, float(np.exp(ls)))),
        bounds=(ls0 - 1.0, ls0 + 1.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    if np.isfinite(opt.fun) and float(opt.fun) <= f_out:
        sigma2, f_out = float(np.exp(opt.x)), float(opt.fun)
    # Brent stops at a relative 1.5e-8 in log sigma2; finish with Newton
    # steps on a Richardson-extrapolated central difference (truncation
    # error O(h^4), rounding error of order 1e-11 / curvature)
    ls, h = float(np.log(sigma2)), 1e-3

    def f1(v: float) -> float:
        return float(nll_at(out, float(np.exp(v))))

    for _ in range(3):
        f_mid = f1(ls)
        fm, fp = f1(ls - h), f1(ls + h)
        fm2, fp2 = f1(ls - h / 2), f1(ls + h / 2)
        curv = (fp - 2.0 * f_mid + fm) / (h * h)
        grad = (4.0 * (fp2 - fm2) / h - (fp - fm) / (2.0 * h)) / 3.0
        if not (np.isfinite(curv) and curv > 0 and np.isfinite(grad)):
            break
        step = grad / curv
        f_c = f1(ls - step)
        # near the optimum the criterion is flat to rounding, so a step
        # is judged by its size, not by a criterion difference
        if not (np.isfinite(f_c) and abs(step) < 1e-2):
            break
        ls, f_out = ls - step, f_c
    return out, float(np.exp(ls)), f_out
