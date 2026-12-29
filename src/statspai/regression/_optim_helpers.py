"""Shared helpers for ML estimators that need a covariance matrix.

The asymptotic covariance of an MLE is the inverse observed Fisher
information at the optimum,

    V = [ -H(theta_hat) ]^{-1},

where H is the Hessian of the log-likelihood. Several `sp.regression`
modules previously read `scipy.optimize.minimize(method="BFGS").hess_inv`
as a stand-in. That object is BFGS's running quasi-Newton update of
the inverse Hessian — it is good enough to drive the optimiser, but it
is NOT a reliable estimator of the true Hessian at the optimum.

Parity comparisons against R / Stata for `sp.tobit`, `sp.ologit`,
`sp.mlogit`, and friends showed SE errors of 13-30% (and 26% for the
main coefficient of ordered logit) traceable to this approximation.

This module provides a single helper, ``numerical_hessian``, that
computes the Hessian by central finite differences. The result is
inverted (with a Moore-Penrose fallback) and returned as the
covariance matrix.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import pinv as _pinv
from ..exceptions import ConvergenceWarning, DataInsufficient


def require_two_clusters(clusters: Any, function: str) -> int:
    """Refuse a cluster-robust variance with fewer than two clusters.

    At the MLE the scores sum to zero over the sample, so with a single
    cluster the clustered meat ``sum_g s_g s_g'`` is zero up to rounding and
    ``G/(G-1)`` is undefined: the variance is not estimable. ``sp.regress``,
    ``sp.glm`` and ``sp.iv`` refuse this input; the likelihood estimators
    used to report standard errors of order 1e-16 (or a 1e-10 floor).
    Returns the number of clusters.
    """
    n_clusters = int(len(pd.unique(np.asarray(clusters).ravel())))
    if n_clusters < 2:
        raise DataInsufficient(
            f"{function}: cluster-robust standard errors need at least two "
            f"clusters; the cluster variable has {n_clusters} distinct value"
            f"{'' if n_clusters == 1 else 's'} in the estimation sample.",
            recovery_hint=(
                "Cluster on a variable with several groups, or use "
                "robust='robust' for heteroskedasticity-robust standard "
                "errors."
            ),
            diagnostics={"n_clusters": n_clusters},
        )
    return n_clusters


def robust_convergence(opt_result: Any, grad_tol: float = 1e-3) -> Tuple[bool, float]:
    """Robust convergence flag for a ``scipy.optimize.minimize`` MLE fit.

    SciPy's BFGS frequently returns ``success=False`` with status 2
    ("Desired error not necessarily achieved due to precision loss") at a
    perfectly good optimum of a flat log-likelihood — a line-search
    artefact, not a real failure (Nelder-Mead reaches the identical
    objective and coefficients). Trusting ``success`` alone makes MLE
    estimators (``tobit``, ``truncreg``, ``zip``/``zinb``, ...) report
    ``converged=False`` on correct fits.

    This treats a small gradient norm at the optimum as convergence:
    ``success`` **or** ``norm(grad) < grad_tol`` with a finite objective. It
    only ever relaxes a *false negative* — a genuinely non-converged run
    leaves a large gradient and still reports ``False``, so the flag never
    wrongly claims convergence.

    Parameters
    ----------
    opt_result : scipy.optimize.OptimizeResult
        Object returned by ``scipy.optimize.minimize``. Only its
        ``success``, ``jac`` and ``fun`` attributes are read.
    grad_tol : float, default 1e-3
        Gradient-norm threshold below which a non-``success`` optimum is
        accepted as converged.

    Returns
    -------
    (converged, gradient_norm) : tuple of (bool, float)
        ``gradient_norm`` is ``inf`` when no gradient is available.
    """
    grad = getattr(opt_result, "jac", None)
    grad_norm = (
        float(np.linalg.norm(np.asarray(grad, dtype=float)))
        if grad is not None
        else float("inf")
    )
    success = bool(getattr(opt_result, "success", False))
    fun = getattr(opt_result, "fun", np.inf)
    converged = bool(success or (np.isfinite(fun) and grad_norm < grad_tol))
    return converged, grad_norm


def newton_convergence(
    scores: np.ndarray, H: np.ndarray, tol: float = 1e-5
) -> Tuple[bool, float]:
    """Convergence at a Newton-polished maximum, judged as Stata judges it.

    ``scores`` are the ``(n, k)`` per-observation scores and ``H`` the
    Hessian of the log-likelihood at the point. The point is a maximum when
    ``H`` is negative definite and the scaled gradient ``g' (-H)^{-1} g`` is
    below ``tol`` (Stata ``ml``'s ``nrtolerance(1e-5)``). A quasi-Newton
    optimiser's own flag is about where *it* stopped; the estimates that
    are reported are those after the polish, so this is the flag to report.

    Returns
    -------
    (converged, scaled_gradient)
        ``scaled_gradient`` is ``inf`` when ``H`` is not negative definite.
    """
    g = np.asarray(scores, dtype=float).sum(axis=0)
    Hm = np.asarray(H, dtype=float)
    if not np.all(np.isfinite(Hm)) or not np.all(np.isfinite(g)):
        return False, float("inf")
    sym = 0.5 * (Hm + Hm.T)
    try:
        top = float(np.max(np.linalg.eigvalsh(sym)))
        if not top < 0.0:
            return False, float("inf")
        scaled = float(-g @ np.linalg.solve(sym, g))
    except np.linalg.LinAlgError:
        return False, float("inf")
    return bool(np.isfinite(scaled) and scaled < tol), scaled


def numerical_hessian(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float | None = None,
) -> np.ndarray:
    """Central-difference Hessian of a scalar-valued ``func`` at ``x``.

    The (i, j) entry is

        H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j)
                   - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 h_i h_j)

    with a per-coordinate step ``h_i = eps * max(|x_i|, 1)`` (Press et
    al., *Numerical Recipes*, §5.7). The matrix is then symmetrised.

    Parameters
    ----------
    func : callable
        Returns a scalar (e.g. negative log-likelihood at ``x``).
    x : np.ndarray
        Point at which to evaluate the Hessian. Length ``k`` triggers
        ``2*k*(k+1)`` function evaluations.
    eps : float, optional
        Relative step size. Default ``(machine_eps)**(1/3) ≈ 6e-6``,
        which minimises truncation + round-off error for a smooth
        twice-differentiable ``func``.

    Returns
    -------
    H : np.ndarray of shape (k, k)
        Symmetric numerical Hessian.
    """
    x = np.asarray(x, dtype=float).copy()
    k = x.size
    if eps is None:
        eps = float(np.finfo(float).eps ** (1.0 / 3.0))
    h = eps * np.maximum(np.abs(x), 1.0)

    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            dx_i = np.zeros(k)
            dx_i[i] = h[i]
            dx_j = np.zeros(k)
            dx_j[j] = h[j]
            fpp = func(x + dx_i + dx_j)
            fpm = func(x + dx_i - dx_j)
            fmp = func(x - dx_i + dx_j)
            fmm = func(x - dx_i - dx_j)
            H[i, j] = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[j, i] = H[i, j]
    return H


def hessian_cov(
    neg_loglik: Callable[[np.ndarray], float],
    theta_hat: np.ndarray,
    eps: float | None = None,
    ridge: float = 1e-10,
) -> np.ndarray:
    """Covariance matrix from the numerical observed information.

    Inverts ``H_neg = numerical_hessian(neg_loglik, theta_hat)`` (which
    equals ``-H(loglik)``). Falls back to a small ridge plus pseudo-
    inverse when the Hessian is singular or indefinite. The caller is
    expected to clip negative diagonal entries before taking the
    sqrt for standard errors.

    Parameters
    ----------
    neg_loglik : callable
        Negative log-likelihood evaluated at ``theta``.
    theta_hat : np.ndarray
        MLE estimate.
    eps : float, optional
        Step size override forwarded to :func:`numerical_hessian`.
    ridge : float
        Diagonal ridge added before pinv fallback.

    Returns
    -------
    V : np.ndarray of shape (k, k)
        Estimated covariance matrix of ``theta_hat``.
    """
    H_neg = numerical_hessian(neg_loglik, theta_hat, eps=eps)
    try:
        V = np.linalg.inv(H_neg)
    except np.linalg.LinAlgError:
        V = _pinv(H_neg + ridge * np.eye(H_neg.shape[0]))
    return V


# ---------------------------------------------------------------------------
# Per-observation scores and the observed information, to machine precision
# ---------------------------------------------------------------------------
#
# ``numerical_hessian`` differences the *total* log-likelihood twice, so its
# round-off error is ~ |ll| * eps_mach / h^2: with ll ~ 1e3 and h ~ 1e-5 that
# is ~1e-3 in absolute terms, visible in the fifth digit of a standard error.
# The helpers below differentiate a *per-observation* log-likelihood written
# with complex-safe primitives (``np.exp``, ``np.log``, ``scipy.special.ndtr``
# / ``log_ndtr`` / ``loggamma``): the complex-step derivative
# ``Im f(theta + i h e_j) / h`` has no subtractive cancellation, so the scores
# are exact to rounding, and the Hessian -- one central difference of those
# exact scores -- is accurate to ~1e-10 relative.  Robust and cluster
# sandwiches also need the per-observation scores, which ``numerical_hessian``
# cannot supply.

ObsLoglik = Callable[[np.ndarray], np.ndarray]


def complex_step_scores(
    obs_loglik: ObsLoglik, theta: np.ndarray, h: float = 1e-30
) -> np.ndarray:
    """Per-observation scores ``d l_i / d theta`` by the complex-step method.

    Parameters
    ----------
    obs_loglik : callable
        Maps a (possibly complex) parameter vector to the ``(n,)`` vector of
        per-observation log-likelihood contributions. It must be built from
        complex-safe operations (no ``np.clip``, no ``astype(float)``).
    theta : np.ndarray
        Real parameter vector of length ``k``.
    h : float, default 1e-30
        Imaginary step; any value far below ``sqrt(eps_mach)`` gives the same
        result because there is no cancellation.

    Returns
    -------
    np.ndarray of shape (n, k)
    """
    theta = np.asarray(theta, dtype=float)
    columns = []
    for j in range(theta.size):
        tc = theta.astype(complex)
        tc[j] += 1j * h
        columns.append(np.imag(obs_loglik(tc)) / h)
    return np.column_stack(columns)


def _hessian_steps(
    scores: np.ndarray, theta: np.ndarray, rel_step: float, delta: float
) -> np.ndarray:
    """Finite-difference steps that follow the scale of each parameter.

    ``h_j = delta / rms_i(s_ij)``: by the information equality the mean
    squared score is the per-observation curvature, so ``h_j`` moves every
    parameter by the same amount in units of its own curvature and the
    step rescales with the parameter (a regressor in other units, an
    outcome in dollars rather than thousands). A step tied to
    ``max(1, |theta_j|)`` does not: the coefficient of ``age**2`` is
    ~1e-3 while its regressor is ~4e3, so a step of 1e-5 moved the index
    by 0.04 and ``sp.ivprobit`` reported standard errors up to 28% off.

    Where the scores carry no scale (all zero, non-finite) the old rule
    ``rel_step * max(1, |theta_j|)`` is used, and no step exceeds
    ``0.1 * max(1, |theta_j|)``.
    """
    mag = np.maximum(1.0, np.abs(theta))
    with np.errstate(all="ignore"):
        rms = np.sqrt(np.mean(np.abs(scores) ** 2, axis=0))
        natural = delta / rms
    usable = np.isfinite(natural) & (rms > 0)
    h = np.where(usable, natural, rel_step * mag)
    return np.asarray(np.minimum(h, 0.1 * mag), dtype=float)


def _score_difference_column(
    obs_loglik: ObsLoglik, theta: np.ndarray, j: int, h: float
) -> np.ndarray:
    """Central difference of the complex-step total score along parameter j."""
    tp, tm = theta.copy(), theta.copy()
    tp[j] += h
    tm[j] -= h
    return np.asarray(
        (
            complex_step_scores(obs_loglik, tp).sum(axis=0)
            - complex_step_scores(obs_loglik, tm).sum(axis=0)
        )
        / (tp[j] - tm[j])
    )


def _score_difference(
    obs_loglik: ObsLoglik, theta: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Central difference of the complex-step total score, column by column."""
    k = theta.size
    D = np.empty((k, k))
    for j in range(k):
        D[:, j] = _score_difference_column(obs_loglik, theta, j, float(h[j]))
    return D


def _extrapolated_score_difference(
    obs_loglik: ObsLoglik, theta: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Richardson extrapolation of the score difference from ``h`` and ``2h``.

    The two differences of a column must agree to 1e-3 of the curvature
    scale; where they do not, the step is too long for that parameter and
    is cut by 10 (at most six times). That is the case of a coefficient
    that has run off under separation: its scores are ~0, the step that
    follows from them is huge, and extrapolating across it returned a
    curvature of the wrong sign (a NaN standard error where the direction
    is merely flat).
    """
    k = theta.size
    h = np.asarray(h, dtype=float).copy()
    D1 = _score_difference(obs_loglik, theta, h)
    D2 = _score_difference(obs_loglik, theta, 2.0 * h)
    for j in range(k):
        for _ in range(6):
            with np.errstate(all="ignore"):
                scale = np.sqrt(np.abs(np.diag(D1)) * abs(D1[j, j]))
                gap = np.abs(D2[:, j] - D1[:, j])
                ok = bool(np.all(gap[scale > 0] <= 1e-3 * scale[scale > 0]))
            if ok and np.all(np.isfinite(D2[:, j])):
                break
            h[j] /= 10.0
            D1[:, j] = _score_difference_column(obs_loglik, theta, j, h[j])
            D2[:, j] = _score_difference_column(obs_loglik, theta, j, 2.0 * h[j])
    return np.asarray((4.0 * D1 - D2) / 3.0)


def ml_scores_hessian(
    obs_loglik: ObsLoglik,
    theta: np.ndarray,
    rel_step: float = 1e-5,
    *,
    extrapolate: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-observation scores and the Hessian of the total log-likelihood.

    The Hessian is the central difference of the complex-step total score,
    symmetrised. The step of parameter ``j`` is set from the size of its
    own scores (:func:`_hessian_steps`), so the result does not depend on
    the units of the regressors or of the outcome.

    Parameters
    ----------
    obs_loglik : callable
        Complex-safe per-observation log-likelihood.
    theta : np.ndarray
        Point of evaluation.
    rel_step : float, default 1e-5
        Step of a parameter whose scores are all zero or non-finite,
        relative to ``max(1, |theta_j|)``.
    extrapolate : bool, default True
        Richardson-extrapolate the difference from steps ``h`` and ``2h``
        (error of order ``h**4``, about 1e-12 relative per entry). ``False``
        takes one difference at a smaller step (about 1e-10), at half the
        cost; :func:`ml_newton_polish` uses it for the intermediate steps.

    Returns
    -------
    (scores, H)
        ``scores`` has shape ``(n, k)``; ``H`` is the ``(k, k)`` Hessian of
        the log-likelihood (negative definite at a maximum), so the
        observed information is ``-H``.
    """
    theta = np.asarray(theta, dtype=float)
    scores = complex_step_scores(obs_loglik, theta)
    if extrapolate:
        h = _hessian_steps(scores, theta, rel_step, 2e-4)
        H = _extrapolated_score_difference(obs_loglik, theta, h)
    else:
        h = _hessian_steps(scores, theta, rel_step, 1e-5)
        H = _score_difference(obs_loglik, theta, h)
    return scores, 0.5 * (H + H.T)


def ml_newton_polish(
    obs_loglik: ObsLoglik,
    theta: np.ndarray,
    maxiter: int = 50,
    tol: float = 1e-10,
    *,
    extrapolate: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Newton-Raphson from a nearby start to the maximum of ``sum(obs_loglik)``.

    Quasi-Newton optimisers stop on a gradient tolerance that leaves the
    estimates several digits short of the optimum Stata's Newton-Raphson
    reaches; a few exact Newton steps close the gap. Each step is halved
    until the log-likelihood does not decrease, and iteration stops when the
    largest step is below ``tol * (1 + max|theta|)``. If no improving step
    exists the input is returned unchanged.

    The Newton steps use the single-difference Hessian; the one returned
    is Richardson-extrapolated (see :func:`ml_scores_hessian`) unless
    ``extrapolate=False``, for a caller that polishes again and only needs
    the point.

    Returns
    -------
    (theta, scores, H, n_steps)
        The polished estimate with its per-observation scores and Hessian
        (see :func:`ml_scores_hessian`).
    """
    theta = np.asarray(theta, dtype=float).copy()

    def total(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(np.sum(np.real(obs_loglik(t))))
        return value if np.isfinite(value) else -np.inf

    scores, H = ml_scores_hessian(obs_loglik, theta, extrapolate=False)
    ll = total(theta)
    steps = 0
    for _ in range(maxiter):
        try:
            step = np.linalg.solve(H, scores.sum(axis=0))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        for _halving in range(40):
            candidate = theta - step
            ll_new = total(candidate)
            if ll_new >= ll - 1e-12 * abs(ll):
                break
            step = step / 2.0
        else:
            break
        theta, ll = candidate, ll_new
        scores, H = ml_scores_hessian(obs_loglik, theta, extrapolate=False)
        steps += 1
        if np.max(np.abs(step)) < tol * (1.0 + np.max(np.abs(theta))):
            break
    if extrapolate:
        scores, H = ml_scores_hessian(obs_loglik, theta)
    return theta, scores, H, steps


def newton_converged(scores: np.ndarray, H: np.ndarray, tol: float = 1e-5) -> bool:
    """Stata's Newton-Raphson convergence rule at a polished optimum.

    ``g' (-H)^{-1} g < tol`` with ``g`` the total score -- ``ml``'s default
    ``nrtolerance(1e-5)``. Judge convergence here, after
    :func:`ml_newton_polish`, rather than on the quasi-Newton run that only
    supplied the start: BFGS often stops on a line-search failure short of
    the optimum the polish then reaches, and reporting its flag said
    ``converged=False`` for correct estimates (``sp.oprobit`` on the
    Princelings replication, QJE 2019).
    """
    g = np.asarray(scores, dtype=float)
    g = g.sum(axis=0) if g.ndim == 2 else g
    if not np.all(np.isfinite(g)):
        return False
    try:
        v = float(g @ np.linalg.solve(-np.asarray(H, dtype=float), g))
    except np.linalg.LinAlgError:
        return False
    return bool(np.isfinite(v) and abs(v) < tol)


def inverse_information(H: np.ndarray) -> np.ndarray:
    """``(-H)^{-1}`` with a pseudo-inverse fallback for a singular Hessian.

    Warns when the matrix is so close to singular that rounding reaches the
    standard errors: a regressor whose mean is some hundred thousand standard
    deviations next to a constant.
    """
    neg = -np.asarray(H, dtype=float)
    size = np.sqrt(np.abs(np.diag(neg)))
    if neg.size and np.all(np.isfinite(neg)) and np.all(size > 0):
        w = np.linalg.eigvalsh(0.5 * (neg + neg.T) / np.outer(size, size))
        if 0.0 < w[0] <= 1e-11 * w[-1]:
            warnings.warn(
                "The information matrix is singular but for rounding, so the "
                "standard errors have few correct digits. A regressor far from "
                "zero relative to its spread (a year, a timestamp, an ID) does "
                "this: subtract its mean, which changes the constant only.",
                RuntimeWarning,
                stacklevel=3,
            )
    try:
        return np.linalg.inv(neg)
    except np.linalg.LinAlgError:
        return _pinv(neg)


def se_from_vcov(V: np.ndarray) -> np.ndarray:
    """Standard errors from a covariance matrix; negative variances become NaN.

    ``sqrt(abs(diag))`` would report a finite standard error for a variance
    the optimiser got wrong in sign, which is the failure that should be
    visible.
    """
    d = np.diag(np.asarray(V, dtype=float))
    with np.errstate(invalid="ignore"):
        return np.where(d >= 0, np.sqrt(np.maximum(d, 0.0)), np.nan)


# ---------------------------------------------------------------------------
# Fitting a location-scale likelihood in standardised units
# ---------------------------------------------------------------------------
#
# ``y = x'b + sigma * e`` models (tobit, truncreg, intreg, xttobit, ...) are
# equivariant: with ``y* = y / s`` and ``X* = X M`` the parameters map as
# ``b = s M b*`` and ``ln sigma = ln sigma* + ln s``.  The optimisers are not:
# with medical spending in dollars BFGS started at a gradient of 1e10 and
# stopped far from the maximum (``sp.truncreg`` returned a coefficient of
# -7384 where the maximum is at 28484, ``sp.xttobit`` coefficients of 1e9).
# The estimators below fit in standardised units and map the estimates and
# their covariance back with the exact linear map held here.


def outcome_scale(values: Any) -> float:
    """Standard deviation of the finite entries of ``values``; 1 if degenerate."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    s = float(np.std(v)) if v.size else 1.0
    return s if np.isfinite(s) and s > 0 else 1.0


class LocationScaleStandardiser:
    """Exact map between a location-scale model and its standardised fit.

    Parameters
    ----------
    X : np.ndarray of shape (n, k)
        Design matrix of the mean.
    y_scale : float
        The outcome (and every censoring or truncation limit) is divided by
        this before fitting.
    intercept : int, optional
        Column of ``X`` that is the constant. When given, the other columns
        are centred and scaled to unit standard deviation; without it they
        are scaled by their root mean square.
    n_log_scale : int, default 1
        Number of log standard deviations that follow the ``k`` mean
        coefficients in the parameter vector (2 for a random-effects model
        with ``ln sigma_u`` and ``ln sigma_e``).

    Attributes
    ----------
    X : np.ndarray
        The standardised design ``X_original @ M``.
    A, c : np.ndarray
        ``theta = A @ theta_std + c`` for the full parameter vector.
    """

    def __init__(
        self,
        X: np.ndarray,
        y_scale: float,
        intercept: Optional[int] = None,
        n_log_scale: int = 1,
    ) -> None:
        X = np.asarray(X, dtype=float)
        k = X.shape[1]
        M = np.eye(k)
        for j in range(k):
            if j == intercept:
                continue
            col = X[:, j]
            if intercept is not None:
                centre = float(np.mean(col))
                spread = float(np.std(col))
            else:
                centre = 0.0
                spread = float(np.sqrt(np.mean(col * col)))
            if not (np.isfinite(spread) and spread > 0 and np.isfinite(centre)):
                continue
            M[j, j] = 1.0 / spread
            if intercept is not None:
                M[intercept, j] = -centre / spread
        self.y_scale = float(y_scale)
        self.k = k
        self.X = X @ M
        size = k + int(n_log_scale)
        self.A = np.eye(size)
        self.A[:k, :k] = self.y_scale * M
        self.c = np.zeros(size)
        self.c[k:] = np.log(self.y_scale)

    def to_original(self, theta_std: np.ndarray) -> np.ndarray:
        """Parameters on the scale of the data."""
        return np.asarray(self.A @ np.asarray(theta_std, dtype=float) + self.c)

    def to_standard(self, theta: np.ndarray) -> np.ndarray:
        """Standardised parameters of a vector on the scale of the data."""
        return np.asarray(
            np.linalg.solve(self.A, np.asarray(theta, dtype=float) - self.c)
        )

    def vcov(self, V_std: np.ndarray) -> np.ndarray:
        """Covariance on the scale of the data (exact: the map is linear)."""
        return np.asarray(self.A @ np.asarray(V_std, dtype=float) @ self.A.T)

    def loglik(self, loglik_std: float, density_weight: float) -> float:
        """Log-likelihood of the data as given.

        ``density_weight`` is the (weighted) number of observations that
        enter through a density of ``y`` rather than a probability: each
        one shifts the log-likelihood by ``-ln(y_scale)``.
        """
        return float(loglik_std - density_weight * np.log(self.y_scale))


def warn_not_converged(function: str, grad_norm: float, stacklevel: int = 3) -> None:
    """Say plainly that the returned numbers are not a maximum."""
    import warnings

    warnings.warn(
        f"{function}: the optimiser did not converge (largest score "
        f"{grad_norm:.3g} in standardised units). The reported coefficients "
        "are NOT maximum likelihood estimates and the standard errors are "
        "not valid; model_info['converged'] is False. Check for collinear "
        "or near-constant regressors and for limits that leave almost no "
        "variation in the outcome, or simplify the model.",
        ConvergenceWarning,
        stacklevel=stacklevel,
    )


def ml_fit(
    obs_loglik: ObsLoglik,
    start: np.ndarray,
    maxiter: int = 1000,
    gtol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, int]:
    """BFGS on complex-step scores, then Newton to the maximum.

    Meant for a likelihood written in standardised units (see
    :class:`LocationScaleStandardiser`), where the convergence rule is
    meaningful: Stata's ``g'(-H)^{-1}g < 1e-5`` at a negative definite
    Hessian, or a largest score below 1e-6.

    Returns
    -------
    (theta, scores, H, converged, grad_norm, n_iter)
        ``grad_norm`` is the largest absolute total score and ``n_iter``
        the number of quasi-Newton iterations before the Newton steps.
    """
    from scipy import optimize

    def fun(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = float(np.sum(np.real(obs_loglik(t))))
        return -v if np.isfinite(v) else 1e300

    def jac(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            g = -complex_step_scores(obs_loglik, t).sum(axis=0)
        return np.asarray(np.where(np.isfinite(g), g, 0.0))

    res = optimize.minimize(
        fun,
        np.asarray(start, dtype=float),
        jac=jac,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": gtol},
    )
    theta, scores, H, _ = ml_newton_polish(obs_loglik, np.asarray(res.x, dtype=float))
    total = scores.sum(axis=0)
    grad_norm = float(np.max(np.abs(total))) if np.all(np.isfinite(total)) else np.inf
    try:
        concave = bool(np.all(np.linalg.eigvalsh(-H) > 0))
    except np.linalg.LinAlgError:
        concave = False
    converged = bool(
        np.isfinite(grad_norm)
        and concave
        and (grad_norm < 1e-6 or newton_converged(scores, H))
    )
    return theta, scores, H, converged, grad_norm, int(getattr(res, "nit", 0) or 0)
