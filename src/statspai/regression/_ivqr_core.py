"""Search and covariance of the inverse quantile regression (``sp.ivqreg``).

For a given ``alpha`` the auxiliary quantile regression of ``y - D alpha`` on
``W = [X, Z]`` gives instrument coefficients ``b(alpha)``. They are a
continuous, piecewise linear function of ``alpha``: as long as the ``k``
observations the fit interpolates do not change, the slope is
``-W_h^{-1} D_h`` for those rows ``h``. The function is not monotone in a
finite sample, so a local descent from one starting value can stop at a point
that does not solve ``b(alpha) = 0``; the scalar search here brackets a sign
change instead.
"""

from __future__ import annotations

import warnings
from typing import Callable, List, NamedTuple, Optional, Tuple, Union

import numpy as np

from .._deferred import optimize, stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import MethodIncompatibility
from .quantile import _hall_sheather, _qreg_fit, _stata_percentile

_MAX_DOUBLINGS = 40
_LOCAL_MINIMA = 8


class ProfileFit(NamedTuple):
    alpha: np.ndarray  # coefficients of the endogenous regressors
    b: np.ndarray  # instrument coefficients at alpha
    beta: np.ndarray  # coefficients of the exogenous regressors
    grid: np.ndarray
    criterion: np.ndarray


def _start(
    Y: np.ndarray, D: np.ndarray, X: np.ndarray, Z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """2SLS coefficient of ``D`` and a scale for its sampling error."""
    n, kd = D.shape
    W = np.column_stack([X, Z])
    D_hat = W @ _lstsq(W, D, rcond=None)[0]
    P = np.column_stack([D_hat, X])
    theta = _lstsq(P, Y, rcond=None)[0]
    e = Y - np.column_stack([D, X]) @ theta
    if X.shape[1]:
        D_hat = D_hat - X @ _lstsq(X, D_hat, rcond=None)[0]
    spread = np.sqrt(np.diag(_pinv(D_hat.T @ D_hat)))
    half = 5.0 * float(np.std(e)) * spread
    ok = np.isfinite(half) & (half > 0)
    return theta[:kd], np.where(ok, half, 1.0 + np.abs(theta[:kd]))


def _polish(
    alpha: np.ndarray,
    evaluate: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    Y: np.ndarray,
    D: np.ndarray,
    W: np.ndarray,
    kx: int,
    max_iter: int = 60,
) -> Tuple[np.ndarray, float]:
    """Gauss-Newton with the exact slope of ``b`` on the current segment."""
    k = W.shape[1]
    crit, coef = evaluate(alpha)
    for _ in range(max_iter):
        if crit == 0.0:
            break
        resid = np.abs(Y - D @ alpha - W @ coef)
        rows = np.argpartition(resid, k - 1)[:k]
        try:
            slope = -np.linalg.solve(W[rows], D[rows])[kx:]
        except np.linalg.LinAlgError:
            break
        step = -_lstsq(slope, coef[kx:], rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        for halving in range(25):
            trial = alpha + step / 2.0**halving
            crit_new, coef_new = evaluate(trial)
            if crit_new < crit:
                break
        else:
            break
        done = crit - crit_new <= 1e-14 * crit
        alpha, crit, coef = trial, crit_new, coef_new
        if done:
            break
    return alpha, crit


def _scalar_root(
    f: Callable[[float], float], grid: np.ndarray, values: np.ndarray
) -> Optional[float]:
    """The middle root of ``f`` among those the grid brackets."""
    exact = [float(a) for a, v in zip(grid, values) if v == 0.0]
    cross = np.flatnonzero(values[:-1] * values[1:] < 0)
    found: List[Tuple[float, int]] = [(a, -1) for a in exact]
    found += [(float(grid[i]), int(i)) for i in cross]
    if not found:
        return None
    found.sort()
    at, i = found[(len(found) - 1) // 2]
    if i < 0:
        return at
    lo, hi = float(grid[i]), float(grid[i + 1])
    root = optimize.brentq(f, lo, hi, xtol=1e-15 * (abs(lo) + abs(hi)), rtol=1e-14)
    return float(root)


def profile_fit(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    tau: float,
    n_grid: int = 41,
    refine: bool = True,
) -> ProfileFit:
    """Minimise ``||b(alpha)||^2``; the arrays have a spread of order one."""
    kd, kx = D.shape[1], X.shape[1]
    W = np.column_stack([X, Z])

    def evaluate(alpha_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        coef = _qreg_fit(Y - D @ alpha_vec, W, tau)
        b = coef[kx:]
        return float(b @ b), coef

    def finish(alpha_vec: np.ndarray, grid: np.ndarray, crit: np.ndarray) -> ProfileFit:
        coef = evaluate(alpha_vec)[1]
        return ProfileFit(alpha_vec, coef[kx:], coef[:kx], grid, crit)

    centre, half = _start(Y, D, X, Z)

    if kd > 1:
        empty = np.array([])
        best, crit = _polish(centre, evaluate, Y, D, W, kx)
        # Gauss-Newton can stop at a kink that is not a minimum. A simplex
        # search has no slope to be misled by; polish again from its end.
        if crit > 1e-20:
            for _ in range(3):
                simplex = np.vstack([best, best + np.diag(half / 5.0)])
                res = optimize.minimize(
                    lambda a: evaluate(a)[0],
                    best,
                    method="Nelder-Mead",
                    options={
                        "initial_simplex": simplex,
                        "xatol": 1e-9,
                        "fatol": 1e-18,
                        "maxiter": 400 * kd,
                    },
                )
                trial, crit_new = _polish(res.x, evaluate, Y, D, W, kx)
                gained = crit - crit_new
                if crit_new < crit:
                    best, crit = trial, crit_new
                if crit <= 1e-20 or gained <= 1e-9 * crit:
                    break
        return finish(best, empty, empty)

    n_grid = max(int(n_grid), 3)
    c0, h0 = float(centre[0]), float(half[0])
    just_identified = Z.shape[1] == 1

    def b_at(a: float) -> float:
        return float(evaluate(np.array([a]))[1][kx])

    def crit_at(a: float) -> float:
        return evaluate(np.array([a]))[0]

    # Widen the interval until it holds the solution: a sign change with one
    # instrument, an interior minimum with several.
    for _ in range(_MAX_DOUBLINGS):
        if just_identified:
            if b_at(c0 - h0) * b_at(c0 + h0) <= 0:
                break
        elif min(crit_at(c0 - h0), crit_at(c0 + h0)) > crit_at(c0):
            break
        h0 *= 2.0
    else:
        warnings.warn(
            "ivqreg: no bracket for the coefficient of the endogenous "
            "regressor was found; the instruments may carry no information "
            f"at tau={tau:.3g}. The best point of the grid is reported.",
            UserWarning,
            stacklevel=4,
        )
        h0 = float(half[0])

    grid = np.linspace(c0 - h0, c0 + h0, n_grid)
    fits = [evaluate(np.array([a])) for a in grid]
    crits = np.array([c for c, _ in fits])
    best_a = float(grid[int(np.argmin(crits))])
    if not refine:
        return finish(np.array([best_a]), grid, crits)

    if just_identified:
        root = _scalar_root(b_at, grid, np.array([c[kx] for _, c in fits]))
        if root is not None:
            return finish(np.array([root]), grid, crits)

    # Several instruments (or no bracket): the criterion is jagged, with many
    # dips of nearly the same depth. A finer grid over the part of the coarse
    # one that comes within a tenth of its minimum, then a search in each of
    # the lowest dips.
    cell = float(grid[1] - grid[0])
    low = grid[crits <= 1.1 * crits.min()]
    fine = np.arange(
        min(low.min() - cell, best_a - 3.0 * cell),
        max(low.max() + cell, best_a + 3.0 * cell) + 0.5 * cell / 7.0,
        cell / 7.0,
    )
    values = np.array([crit_at(float(a)) for a in fine])
    padded = np.concatenate([[np.inf], values, [np.inf]])
    dips = np.flatnonzero((values <= padded[:-2]) & (values <= padded[2:]))
    dips = dips[np.argsort(values[dips])][:_LOCAL_MINIMA]
    best_c = float(crits.min())
    step = fine[1] - fine[0]
    for i in dips:
        res = optimize.minimize_scalar(
            crit_at,
            bounds=(fine[i] - step, fine[i] + step),
            method="bounded",
            options={"xatol": 1e-3 * step},
        )
        if res.fun < best_c:
            best_a, best_c = float(res.x), float(res.fun)
    # A bounded search resolves 1e-8 of its argument; searching over the
    # distance from the first answer settles a minimum at a kink.
    centre_a, width = best_a, 5e-3 * step
    res = optimize.minimize_scalar(
        lambda s: crit_at(centre_a + s),
        bounds=(-width, width),
        method="bounded",
        options={"xatol": 1e-9 * width},
    )
    if res.fun < best_c:
        best_a, best_c = centre_a + float(res.x), float(res.fun)
    a, c = _polish(np.array([best_a]), evaluate, Y, D, W, kx)
    return finish(a if c < best_c else np.array([best_a]), grid, crits)


def residual_bandwidth(e: np.ndarray, tau: float, rule: Union[str, float]) -> float:
    """Bandwidth of the residual density at zero ([R] ivqregress)."""
    n = len(e)
    if not isinstance(rule, str):
        if not (np.isfinite(rule) and rule > 0):
            raise MethodIncompatibility(
                f"bwidth must be positive; got {rule!r}",
                recovery_hint="Pass a positive number or a rule by name.",
            )
        return float(rule)
    iqr = _stata_percentile(e, 75) - _stata_percentile(e, 25)
    sd = float(np.std(e, ddof=1))
    scale = min(sd, iqr / 1.349) if iqr > 0 else sd
    if rule == "silverman":
        return float(0.9 * scale * n ** (-0.2))
    if rule == "hsheather":
        h = _hall_sheather(n, tau, 0.05)
    elif rule == "bofinger":
        q = stats.norm.ppf(tau)
        h = (
            n ** (-0.2)
            * (4.5 * stats.norm.pdf(q) ** 4 / (2.0 * q**2 + 1.0) ** 2) ** 0.2
        )
    else:
        raise MethodIncompatibility(
            "bwidth must be 'silverman', 'hsheather', 'bofinger' or a positive "
            f"number; got {rule!r}",
            recovery_hint="Use bwidth='silverman', the default.",
        )
    if tau - h <= 0 or tau + h >= 1:
        raise MethodIncompatibility(
            f"ivqreg: the {rule} bandwidth h={h:.4g} puts tau +/- h outside "
            "(0, 1); too few observations for this quantile.",
            recovery_hint="Use bwidth='silverman' or bootstrap=400.",
            diagnostics={"tau": tau, "bandwidth": h, "n": n},
        )
    return float(scale * (stats.norm.ppf(tau + h) - stats.norm.ppf(tau - h)))


def analytic_vcov(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    tau: float,
    kernel: str = "epan",
    bwidth: Union[str, float] = "silverman",
) -> Tuple[np.ndarray, float]:
    """Covariance of ``(alpha, beta)`` and the bandwidth it used.

    Theorem 3 of [@chernozhukov2006instrumental] with the density estimated
    by a kernel. With ``s = mean (tau - 1{e <= 0}) (X, Z)`` the instrument
    coefficients behave as ``b(a) = G_z (s - J_d (a - alpha))`` near the
    truth, where ``G`` is the inverse of ``J = E f (X, Z)(X, Z)'`` and
    ``J_d = E f (X, Z) D'``; minimising ``||b(a)||^2`` gives the two linear
    maps below. As many instruments as endogenous regressors give the plain
    ``J^{-1} S J^{-1}'``.
    """
    from ..nonparametric._np_kernels import _ALIASES, CONTINUOUS_KERNELS, _base

    name = _ALIASES.get(kernel, kernel)
    if name not in CONTINUOUS_KERNELS:
        raise ValueError(
            f"kernel must be one of {', '.join(CONTINUOUS_KERNELS)}; got {kernel!r}"
        )
    n = len(Y)
    kd, kx = D.shape[1], X.shape[1]
    e = Y - D @ alpha - X @ beta
    h = residual_bandwidth(e, tau, bwidth)
    f = _base(e / h, name) / h
    Psi = np.column_stack([X, Z])
    S = tau * (1.0 - tau) * (Psi.T @ Psi) / n
    J_d = (Psi * f[:, None]).T @ D / n
    try:
        if Z.shape[1] == kd:
            J = np.column_stack([J_d, (Psi * f[:, None]).T @ X / n])
            A = np.linalg.inv(J)
        else:
            G = np.linalg.inv((Psi * f[:, None]).T @ Psi / n)
            M = G[kx:] @ J_d
            A_a = np.linalg.solve(M.T @ M, M.T @ G[kx:])
            A_b = G[:kx] - G[:kx] @ J_d @ A_a
            A = np.vstack([A_a, A_b])
    except np.linalg.LinAlgError:
        warnings.warn(
            "ivqreg: the density-weighted moment matrix is singular at the "
            "estimate, so the analytic standard errors are NaN. Use "
            "bootstrap=400 or a larger bwidth.",
            UserWarning,
            stacklevel=4,
        )
        return np.full((kd + kx, kd + kx), np.nan), h
    V = A @ S @ A.T / n
    return (V + V.T) / 2.0, h
