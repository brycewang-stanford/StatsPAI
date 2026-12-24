"""Numerical derivatives, Newton polish and the stationarity-boundary
search used by :func:`statspai.timeseries.garch.garch`.

Every difference step is relative to a *natural scale* of its parameter
(the standard deviation of the series for the mean, the variance for
``omega``, one for the dimensionless coefficients), so the steps follow
the parameters when the series is rescaled: the standard errors of
``sp.garch(c * y)`` are those of ``sp.garch(y)`` mapped by ``c``. A fixed
floor (the rule up to 1.47) made the step of ``omega`` as large as
``omega`` itself for daily returns (``omega`` about 1e-6), and the
standard errors were wrong there.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.optimize import minimize

#: relative step of a central second difference (Hessian)
_H_STEP = 1e-4
#: relative step of a central first difference (scores, gradient)
_G_STEP = 1e-6


def steps(theta: np.ndarray, scale: np.ndarray, rel: float) -> np.ndarray:
    """``rel * max(|theta_i|, 1e-2 * scale_i)``: relative to the parameter,
    and to its natural scale when the parameter is near zero."""
    out: np.ndarray = rel * np.maximum(np.abs(theta), 1e-2 * np.asarray(scale, float))
    return out


def numeric_scores(
    fun: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """T x K per-observation scores by central differences of ``fun``
    (theta -> T log-likelihood terms)."""
    h = steps(theta, scale, _G_STEP)
    cols = []
    for i in range(theta.size):
        e = np.zeros(theta.size)
        e[i] = h[i]
        cols.append((fun(theta + e) - fun(theta - e)) / (2.0 * h[i]))
    return np.column_stack(cols)


def numeric_hessian(
    fun: Callable[[np.ndarray], float],
    theta: np.ndarray,
    scale: np.ndarray,
    richardson: bool = False,
    rel_step: float = _H_STEP,
) -> np.ndarray:
    """Hessian of the scalar ``fun`` by central second differences.

    ``richardson=True`` (the covariance of the estimates) combines the
    steps ``h`` and ``2h`` as ``(4 H(h) - H(2h)) / 3``, which removes the
    ``O(h^2)`` truncation error of the central difference. That error is
    about 5e-5 of the variances of the mean coefficients of a regression
    with ARCH errors (Hamilton's federal funds ARCH(2), where Stata's
    numerical Hessian agrees with the extrapolated one to 3e-7). When the
    wider steps leave the region where the likelihood is defined, the
    plain ``H(h)`` is returned. ``rel_step`` is the relative step ``h``.
    """
    H1 = _second_differences(fun, theta, steps(theta, scale, rel_step))
    if not richardson:
        return H1
    H2 = _second_differences(fun, theta, steps(theta, scale, 2.0 * rel_step))
    if not (np.all(np.isfinite(H1)) and np.all(np.isfinite(H2))):
        return H1
    out: np.ndarray = (4.0 * H1 - H2) / 3.0
    return out


def _second_differences(
    fun: Callable[[np.ndarray], float], theta: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Central second differences of ``fun`` with the steps ``h``."""
    K = theta.size
    H = np.empty((K, K))
    for i in range(K):
        for k in range(i, K):
            ei = np.zeros(K)
            ek = np.zeros(K)
            ei[i] = h[i]
            ek[k] = h[k]
            H[i, k] = H[k, i] = (
                fun(theta + ei + ek)
                - fun(theta + ei - ek)
                - fun(theta - ei + ek)
                + fun(theta - ei - ek)
            ) / (4.0 * h[i] * h[k])
    return H


def shocks_at_kink(
    eps_of: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    scale: np.ndarray,
) -> int:
    """Number of shocks whose sign changes within the steps of
    :func:`numeric_hessian`.

    The EGARCH and TGARCH variances are functions of ``|eps|``. A second
    difference that moves a shock across zero picks up the jump of the slope
    divided by the step, an error that can outweigh the information of the
    whole sample.
    """
    h = 4.0 * steps(theta, scale, _H_STEP)  # the widest step taken
    base = eps_of(theta) < 0.0
    moved = np.zeros(base.shape, dtype=bool)
    for i in range(theta.size):
        for sign in (-1.0, 1.0):
            shifted = theta.copy()
            shifted[i] += sign * h[i]
            moved |= (eps_of(shifted) < 0.0) != base
    return int(moved.sum())


def warn_kinked(count: int, stacklevel: int = 3) -> None:
    """Warn that ``count`` shocks make the numerical information unreliable."""
    if count:
        warnings.warn(
            f"garch: {count} shock(s) are so close to zero that the numerical "
            "information matrix differences across the kink of |eps|; the "
            "standard errors can be far off. Pass hessian='auto' or 'exact' "
            "(or vce='opg').",
            RuntimeWarning,
            stacklevel=stacklevel + 1,
        )


def newton_polish(
    objective: Callable[[np.ndarray], float],
    raw: Callable[[np.ndarray], float],
    terms: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    scale: np.ndarray,
    max_iter: int = 20,
) -> np.ndarray:
    """Newton steps on the numerical gradient and Hessian, with step
    halving, until the Newton decrement ``g' H^{-1} g`` (scale free) is
    below 1e-12.

    ``objective`` is the negative log-likelihood with the feasibility
    penalty (a candidate must not raise it), ``raw`` the same without the
    penalty (differences may step outside the region), ``terms`` the
    per-observation log-likelihood terms.
    """
    theta = np.asarray(theta, float)
    f0 = objective(theta)
    for _ in range(max_iter):
        g = -numeric_scores(terms, theta, scale).sum(axis=0)
        H = numeric_hessian(raw, theta, scale)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        decrement = float(g @ step)
        if not decrement > 0.0:  # not a descent direction (H not PD)
            break
        if decrement < 1e-12:
            break
        t = 1.0
        moved = False
        for _ in range(30):
            cand = theta - t * step
            fc = objective(cand)
            if np.isfinite(fc) and fc <= f0 + 1e-12 * max(1.0, abs(f0)):
                theta, f0, moved = cand, fc, True
                break
            t *= 0.5
        if not moved:
            break
    return theta


def boundary_jacobian(K: int, drop: int, coef: np.ndarray) -> np.ndarray:
    """``d theta / d r`` for ``theta = insert(r, drop, 1 - coef . r)``:
    the map from the free parameters to the full vector on the boundary
    ``coef . theta = 1`` (``coef[drop]`` is 1)."""
    J = np.zeros((K, K - 1))
    free = [i for i in range(K) if i != drop]
    for col, i in enumerate(free):
        J[i, col] = 1.0
        J[drop, col] = -coef[i]
    return J


def boundary_fit(
    raw: Callable[[np.ndarray], float],
    feasible_closed: Callable[[np.ndarray], bool],
    starts: list,
    bounds: list,
    drop: int,
    coef: np.ndarray,
    scale: np.ndarray,
    terms: Callable[[np.ndarray], np.ndarray],
) -> Tuple[Optional[np.ndarray], float]:
    """Maximum of the likelihood on ``coef . theta = 1`` (the persistence
    at one: an integrated GARCH), the dropped coordinate solved from the
    others.

    Returns the full parameter vector and its negative log-likelihood, or
    ``(None, inf)`` when no start is feasible.
    """
    K = coef.size
    free = [i for i in range(K) if i != drop]
    others = coef.copy()
    others[drop] = 0.0

    def full(r: np.ndarray) -> np.ndarray:
        th = np.empty(K)
        th[free] = r
        th[drop] = 1.0 - float(others[free] @ r)
        return th

    def obj(r: np.ndarray) -> float:
        th = full(np.asarray(r, float))
        if not feasible_closed(th):
            return 1e15
        v = raw(th)
        return float(v) if np.isfinite(v) else 1e15

    def obj_terms(r: np.ndarray) -> np.ndarray:
        return terms(full(np.asarray(r, float)))

    def obj_raw(r: np.ndarray) -> float:
        return float(raw(full(np.asarray(r, float))))

    r_bounds = [b for i, b in enumerate(bounds) if i != drop]
    r_scale = np.asarray(scale, float)[free]
    best_r: Optional[np.ndarray] = None
    best_f = np.inf
    for th0 in starts:
        r0 = np.asarray(th0, float)[free]
        if not obj(r0) < 1e15:
            continue
        res = minimize(
            obj,
            r0,
            method="L-BFGS-B",
            bounds=r_bounds,
            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-8},
        )
        if np.isfinite(res.fun) and res.fun < best_f:
            best_f, best_r = float(res.fun), np.asarray(res.x, float)
    if best_r is None:
        return None, np.inf
    best_r = newton_polish(obj, obj_raw, obj_terms, best_r, r_scale)
    return full(best_r), obj(best_r)


def tail_measures(
    mean: float, sd: float, alpha: float, nu: Optional[float]
) -> Tuple[float, float]:
    """Value at risk (the ``alpha`` quantile) and expected shortfall (the
    mean beyond it, in the tail on the far side of the median) of
    ``mean + sd * z`` with ``z`` standard normal, or Student t with ``nu``
    degrees of freedom scaled to unit variance.

    For ``alpha < 0.5`` the tail is the lower one, ``E[X | X <= VaR]``;
    for ``alpha > 0.5`` the upper one, ``E[X | X >= VaR]`` (a loss
    series, as in Tsay's ``RMeasure``).
    """
    upper = alpha > 0.5
    tail = 1.0 - alpha if upper else alpha
    if nu is None:
        q = float(stats.norm.ppf(alpha))
        q_low = float(stats.norm.ppf(tail))  # lower-tail quantile, < 0
        es = -float(stats.norm.pdf(q_low)) / tail
    else:
        s = float(np.sqrt((nu - 2.0) / nu))
        q = float(stats.t.ppf(alpha, nu) * s)
        qt = float(stats.t.ppf(tail, nu))
        # E[T | T <= qt] for T ~ t(nu), scaled to unit variance
        es = -float(stats.t.pdf(qt, nu)) / tail * (nu + qt * qt) / (nu - 1.0) * s
    if upper:
        es = -es
    return float(mean + sd * q), float(mean + sd * es)


def sum_forecast_variance(
    rho: np.ndarray, variances: np.ndarray, ma: Optional[np.ndarray] = None
) -> float:
    """Variance of the sum of the next ``H`` observations of ``y_t = m_t +
    u_t``, ``u_t = sum_k rho_k u_{t-k} + eps_t + sum_k ma_k eps_{t-k}``,
    given the forecast variances of ``eps`` (``variances``, length ``H``):
    ``sum_j (sum_{k=0}^{H-j} psi_k)^2 sigma2_{T+j}`` with ``psi`` the
    moving-average weights of the ARMA filter (``ma`` by lag, zeros at
    the lags not in the model)."""
    H = int(variances.size)
    theta = np.zeros(0) if ma is None else np.asarray(ma, float)
    psi = np.zeros(H)
    psi[0] = 1.0
    for k in range(1, H):
        psi[k] = sum(rho[i] * psi[k - 1 - i] for i in range(min(rho.size, k)))
        if k <= theta.size:
            psi[k] += theta[k - 1]
    cum = np.cumsum(psi)
    weights = cum[::-1]  # shock at T + j enters the sum with cum[H - j]
    return float(np.sum(weights**2 * variances))


def jarque_bera(z: np.ndarray) -> dict:
    """Jarque-Bera test of normality of ``z``: ``n / 6 (S^2 + (K - 3)^2 /
    4)`` with the moment skewness ``S`` and kurtosis ``K``, against
    chi-squared with two degrees of freedom."""
    z = np.asarray(z, float)
    n = z.size
    d = z - z.mean()
    m2 = float(np.mean(d**2))
    skew = float(np.mean(d**3) / m2**1.5)
    kurt = float(np.mean(d**4) / m2**2)
    stat = n / 6.0 * (skew**2 + (kurt - 3.0) ** 2 / 4.0)
    return {
        "statistic": float(stat),
        "pvalue": float(stats.chi2.sf(stat, 2)),
        "df": 2,
        "skewness": skew,
        "kurtosis": kurt,
        "n": int(n),
    }


def search_boundary(
    theta: np.ndarray,
    raw: Callable[[np.ndarray], float],
    objective: Callable[[np.ndarray], float],
    feasible_closed: Callable[[np.ndarray], bool],
    bounds: list,
    drop: int,
    coef: np.ndarray,
    scale: np.ndarray,
    terms: Callable[[np.ndarray], np.ndarray],
    spread: Callable[[float, int, str], list],
    layout: Tuple[int, int, int, int],
) -> Tuple[Optional[np.ndarray], float]:
    """Maximise on the stationarity boundary ``coef . theta = 1`` and
    read off the Lagrange multiplier ``lam = d loglik / d theta_drop``
    there (the likelihood rises across the boundary when ``lam > 0``).

    When ``lam <= 0`` the maximum lies inside the region: the search is
    restarted from the boundary point pulled slightly inside, and that
    interior point is returned instead (with ``lam``).
    """
    jv, q, n_g, p = layout
    a_sl = slice(jv + 1, jv + 1 + q)
    g_sl = slice(jv + 1 + q, jv + 1 + q + n_g)
    b_sl = slice(jv + 1 + q + n_g, jv + 1 + q + n_g + p)
    starts = []
    pers = float(coef @ theta)
    if pers > 0:
        proj = np.asarray(theta, float).copy()
        mask = coef != 0
        proj[mask] = proj[mask] / pers
        starts.append(proj)
    for a_tot in (0.05, 0.15, 0.3):
        th = np.asarray(theta, float).copy()
        th[g_sl] = 0.0
        if p:
            th[a_sl] = spread(a_tot, q, "equal")
            th[b_sl] = spread(1.0 - a_tot, p, "equal")
        else:
            th[a_sl] = spread(1.0, q, "equal")
        starts.append(th)
    theta_b, _ = boundary_fit(
        raw, feasible_closed, starts, bounds, drop, coef, scale, terms
    )
    if theta_b is None:
        return None, np.nan
    h = steps(theta_b, scale, _G_STEP)[drop]
    e = np.zeros(theta_b.size)
    e[drop] = h
    lam = -(raw(theta_b + e) - raw(theta_b - e)) / (2.0 * h)
    if not np.isfinite(lam):
        return None, np.nan
    if lam > 0.0:
        return theta_b, float(lam)
    inside = theta_b.copy()
    mask = coef != 0
    inside[mask] = inside[mask] * 0.999
    res = minimize(
        objective,
        inside,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-8},
    )
    cand = np.asarray(res.x, float) if np.isfinite(res.fun) else inside
    cand = newton_polish(objective, raw, terms, cand, scale)
    return cand, float(lam)
