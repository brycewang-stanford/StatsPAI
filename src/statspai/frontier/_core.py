"""
Shared primitives for stochastic frontier analysis (SFA).

Provides log-density kernels, Jondrow-style posterior moments of u|eps,
Battese-Coelli exp(-u) technical efficiency, numerical Hessian / design-matrix
helpers, and sign-convention utilities used by both cross-sectional
(``sfa.py``) and panel (``panel.py``) estimators.

Sign convention
---------------
Composed error: ``y = x'beta + v + sign * u``, with ``u >= 0``,
``sign = -1`` for production (output frontier), ``sign = +1`` for cost frontier.

Distributions supported
-----------------------
* Normal / half-normal (Aigner-Lovell-Schmidt 1977)
* Normal / exponential (Meeusen-van den Broeck 1977; Greene 2008)
* Normal / truncated-normal (Stevenson 1980)

Heteroskedasticity
------------------
All kernels accept vector-valued ``sigma_u`` and ``sigma_v`` so that the
caller can plug in ``sigma_u_i = exp(w_i' gamma)`` (Caudill-Ford-Gropper
1995, Hadri 1999) or ``sigma_v_i = exp(r_i' eta)`` (Wang 2002).  The mean
parameter ``mu`` of the truncated-normal may likewise be either a scalar
or a vector ``mu_i = z_i' delta`` (Battese-Coelli 1995, Kumbhakar-Ghosh-
McGuckin 1991).

References
----------
Aigner, D., Lovell, C.A.K. & Schmidt, P. (1977). "Formulation and Estimation
    of Stochastic Frontier Production Function Models." J. Econometrics 6, 21-37.
Battese, G.E. & Coelli, T.J. (1988). "Prediction of Firm-level Technical
    Efficiencies with a Generalized Frontier Production Function and Panel
    Data." J. Econometrics 38, 387-399.
Battese, G.E. & Coelli, T.J. (1992). "Frontier Production Functions,
    Technical Efficiency and Panel Data: With Application to Paddy Farmers
    in India." J. Productivity Analysis 3, 153-169.
Battese, G.E. & Coelli, T.J. (1995). "A Model for Technical Inefficiency
    Effects in a Stochastic Frontier Production Function for Panel Data."
    Empirical Economics 20, 325-332.
Caudill, S.B., Ford, J.M. & Gropper, D.M. (1995). "Frontier Estimation and
    Firm-specific Inefficiency Measures in the Presence of Heteroscedasticity."
    J. Business & Economic Statistics 13, 105-111.
Greene, W.H. (2008). "The Econometric Approach to Efficiency Analysis." In
    Fried, H., Lovell, C.A.K. & Schmidt, S. (eds), The Measurement of
    Productive Efficiency and Productivity Growth, Oxford U.P.
Jondrow, J., Lovell, C.A.K., Materov, I.S. & Schmidt, P. (1982). "On the
    Estimation of Technical Inefficiency in the Stochastic Frontier
    Production Function Model." J. Econometrics 19, 233-238.
Meeusen, W. & van den Broeck, J. (1977). "Efficiency Estimation from
    Cobb-Douglas Production Functions With Composed Error." IER 18, 435-444.
Pitt, M.M. & Lee, L.-F. (1981). "The Measurement and Sources of Technical
    Inefficiency in the Indonesian Weaving Industry." J. Development
    Economics 9, 43-64.
Stevenson, R.E. (1980). "Likelihood Functions for Generalized Stochastic
    Frontier Estimation." J. Econometrics 13, 57-66. [@aigner1977formulation]
"""

from __future__ import annotations

import warnings
from typing import Callable, Collection, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.optimize import minimize

from ..core import _units
from ..core._linalg import lstsq as _lstsq
from ..core._term_names import INTERCEPT
from ..core._units import unit_scale, unscale_matrix
from ..exceptions import ConvergenceWarning

_LN_2PI = np.log(2.0 * np.pi)
_LOG_TWO = np.log(2.0)
_SQRT2 = np.sqrt(2.0)
_LOG_EPS = 1e-300  # floor for log(Phi) to avoid -inf
_PHI_FLOOR = 1e-300  # floor for Phi denominator in Jondrow


# ---------------------------------------------------------------------------
# log Phi helpers (numerically stable)
# ---------------------------------------------------------------------------


def _log_phi_cdf(x: np.ndarray) -> np.ndarray:
    """Numerically-stable log Phi(x)."""
    # scipy's logcdf is accurate in the left tail.
    return np.asarray(stats.norm.logcdf(x), dtype=float)


def _log_phi_cdf_scaled(x: np.ndarray) -> np.ndarray:
    """``log Phi(x) + x^2 / 2`` for ``x <= 0``, without forming ``x^2``.

    ``log Phi(x) = log erfcx(-x / sqrt 2) - x^2 / 2 - log 2``. Where two
    left-tail ``log Phi`` terms meet other terms of order ``x^2`` the
    squares cancel algebraically; evaluating them separately keeps only a
    few digits once ``|x|`` is large. Callers pass ``x <= 0`` only.
    """
    x = np.asarray(x, dtype=float)
    return np.asarray(np.log(special.erfcx(-x / _SQRT2)) - _LOG_TWO, dtype=float)


def _phi_over_Phi(x: np.ndarray) -> np.ndarray:
    """phi(x) / Phi(x), numerically stable via Mills ratio in the left tail.

    For very negative ``x``, ``Phi(x) -> 0`` and a naive ratio blows up.
    We use the standard Mills-ratio asymptotic expansion phi/Phi ~ -x when
    x << 0 via the identity ``phi(x)/Phi(x) = exp(log phi - log Phi)``.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    # Use direct formula in the safe region.
    safe = x > -30.0
    if np.any(safe):
        pdf = stats.norm.pdf(x[safe])
        cdf = np.clip(stats.norm.cdf(x[safe]), _PHI_FLOOR, None)
        out[safe] = pdf / cdf
    if np.any(~safe):
        # Mills-ratio tail: phi(x)/Phi(x) ~ -x(1 - 1/x^2 + 3/x^4 - ...) for x << 0.
        xt = x[~safe]
        out[~safe] = -xt * (1.0 - 1.0 / xt**2 + 3.0 / xt**4)
    return out


# ---------------------------------------------------------------------------
# Distribution-specific log likelihoods (per observation)
# ---------------------------------------------------------------------------


def loglik_halfnormal(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    sign: int,
) -> np.ndarray:
    """Normal / half-normal log density of ``eps = y - x'beta``.

    log f(eps) = log 2 - log sigma - 0.5 log(2 pi)
                 - 0.5 (eps/sigma)^2 + log Phi(sign * eps * lam / sigma)

    where sigma^2 = sigma_v^2 + sigma_u^2, lam = sigma_u / sigma_v.

    For production (sign = -1) large negative ``eps`` raises the density
    (left-skewed composed error).  For cost (sign = +1) mirror image.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    sigma2 = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma2)
    lam = sigma_u / sigma_v
    z = sign * eps * lam / sigma
    return np.asarray(
        _LOG_TWO
        - np.log(sigma)
        - 0.5 * _LN_2PI
        - 0.5 * (eps / sigma) ** 2
        + _log_phi_cdf(z),
        dtype=float,
    )


def loglik_exponential(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    sign: int,
) -> np.ndarray:
    """Normal / exponential log density (Greene 2008, eq. 2.39).

    For production (sign = -1):
        log f(eps) = -log sigma_u + eps/sigma_u + (sigma_v/sigma_u)^2 / 2
                     + log Phi(-eps/sigma_v - sigma_v/sigma_u).
    Unified form:
        log f(eps) = -log sigma_u - sign*eps/sigma_u + (sigma_v/sigma_u)^2/2
                     + log Phi(sign*eps/sigma_v - sigma_v/sigma_u).

    With ``a = sigma_v/sigma_u - sign*eps/sigma_v`` and ``a >= 0`` the same
    density is evaluated as::

        -log sigma_u - eps^2 / (2 sigma_v^2) + log erfcx(a / sqrt 2) - log 2

    because ``log Phi(-a) = log erfcx(a/sqrt 2) - a^2/2 - log 2``. The plain
    form adds two terms of order ``(sigma_v/sigma_u)^2`` that cancel: near
    ``sigma_u = 0`` it kept a few digits, the optimiser's finite-difference
    gradients were noise, and whether ``sigma_u`` was found at the boundary
    depended on the platform.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    eps = np.asarray(eps, dtype=float)
    a = sigma_v / sigma_u - sign * eps / sigma_v
    tail = a >= 0.0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        stable = (
            -np.log(sigma_u)
            - 0.5 * (eps / sigma_v) ** 2
            + np.log(special.erfcx(np.where(tail, a, 0.0) / _SQRT2))
            - _LOG_TWO
        )
        plain = (
            -np.log(sigma_u)
            - sign * eps / sigma_u
            + 0.5 * (sigma_v / sigma_u) ** 2
            + _log_phi_cdf(-np.where(tail, 0.0, a))
        )
    return np.asarray(np.where(tail, stable, plain), dtype=float)


def loglik_truncated_normal(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    mu: np.ndarray,
    sign: int,
) -> np.ndarray:
    """Normal / truncated-normal log density (Stevenson 1980).

    ``u ~ N^+(mu, sigma_u^2)`` truncated at 0.  Density of eps:

        f(eps) = (1/sigma) phi((eps - sign * mu)/sigma) Phi(mu_* / sigma_*)
                 / Phi(mu / sigma_u)

    with ``mu_*`` and ``sigma_*`` as computed by :func:`jondrow_truncnormal`.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    mu = np.asarray(mu, dtype=float)

    sigma2 = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma2)
    # Density of eps is (1/sigma) * phi((eps - sign*mu)/sigma) * Phi(mu*/sigma*) /
    # Phi(mu/sigma_u).
    # For production (sign=-1): (eps - (-1)*mu) = eps + mu (composed error centred at
    # -mu).
    # For cost       (sign=+1): (eps -  1 *mu) = eps - mu (composed error centred at
    # +mu).
    centered = (eps - sign * mu) / sigma

    mu_star = (mu * sigma_v**2 + sign * eps * sigma_u**2) / sigma2
    sigma_star = sigma_v * sigma_u / sigma
    a = mu_star / sigma_star
    b = mu / sigma_u

    # With a < 0 and b < 0 both log Phi terms carry a square of order
    # (mu / sigma_u)^2 that cancels against the other and against
    # centered^2: centered^2 + a^2 - b^2 = eps^2 / sigma_v^2 exactly. The
    # plain sum kept a few digits as sigma_u -> 0 with mu < 0, the same
    # failure loglik_exponential had.
    tail = (a < 0.0) & (b < 0.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        stable = (
            -0.5 * _LN_2PI
            - np.log(sigma)
            - 0.5 * (eps / sigma_v) ** 2
            + _log_phi_cdf_scaled(np.where(tail, a, 0.0))
            - _log_phi_cdf_scaled(np.where(tail, b, 0.0))
        )
    plain = (
        -0.5 * _LN_2PI
        - np.log(sigma)
        - 0.5 * centered**2
        + _log_phi_cdf(a)
        - _log_phi_cdf(b)
    )
    return np.asarray(np.where(tail, stable, plain), dtype=float)


# ---------------------------------------------------------------------------
# Jondrow-style posterior moments E[u | eps] and E[exp(-u) | eps]
# ---------------------------------------------------------------------------


def jondrow_halfnormal(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    sign: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior E[u|eps] and Battese-Coelli E[exp(-u)|eps] for half-normal.

    Derivation: u | eps ~ N^+(mu_*, sigma_*^2) with
        mu_*   = sign * eps * sigma_u^2 / sigma^2
        sigma_* = sigma_v * sigma_u / sigma
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    sigma2 = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma2)

    mu_star = sign * eps * sigma_u**2 / sigma2
    sigma_star = sigma_v * sigma_u / sigma

    E_u = _posterior_truncnormal_mean(mu_star, sigma_star)
    TE_bc = _battese_coelli_te(mu_star, sigma_star)
    return E_u, TE_bc


def jondrow_exponential(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    sign: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior E[u|eps] and E[exp(-u)|eps] for normal/exponential.

    u | eps ~ N^+(mu_tilde, sigma_v^2) with
        mu_tilde = sign * eps - sigma_v^2 / sigma_u
        sigma_*  = sigma_v.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    mu_tilde = sign * eps - sigma_v**2 / sigma_u
    sigma_star = sigma_v
    E_u = _posterior_truncnormal_mean(mu_tilde, sigma_star)
    TE_bc = _battese_coelli_te(mu_tilde, sigma_star)
    return E_u, TE_bc


def jondrow_truncnormal(
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    mu: np.ndarray,
    sign: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior E[u|eps] and E[exp(-u)|eps] for truncated normal.

    u | eps ~ N^+(mu_*, sigma_*^2) with
        mu_*    = (mu sigma_v^2 + sign * eps sigma_u^2) / sigma^2
        sigma_* = sigma_v sigma_u / sigma.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma2 = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma2)
    mu_star = (mu * sigma_v**2 + sign * eps * sigma_u**2) / sigma2
    sigma_star = sigma_v * sigma_u / sigma
    E_u = _posterior_truncnormal_mean(mu_star, sigma_star)
    TE_bc = _battese_coelli_te(mu_star, sigma_star)
    return E_u, TE_bc


def posterior_truncnormal_params(
    dist: str,
    eps: np.ndarray,
    sigma_v: np.ndarray,
    sigma_u: np.ndarray,
    sign: int,
    mu: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Location and scale of ``u | eps ~ N^+(mu_*, sigma_*^2)``.

    The same ``mu_*`` / ``sigma_*`` as :func:`jondrow_halfnormal`,
    :func:`jondrow_exponential` and :func:`jondrow_truncnormal`.
    """
    sigma_v = np.asarray(sigma_v, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    if dist == "exponential":
        mu_star = sign * eps - sigma_v**2 / sigma_u
        return np.asarray(mu_star, dtype=float), np.broadcast_to(
            sigma_v, np.shape(mu_star)
        ).astype(float)
    sigma2 = sigma_v**2 + sigma_u**2
    m0 = 0.0 if mu is None else np.asarray(mu, dtype=float)
    mu_star = (m0 * sigma_v**2 + sign * eps * sigma_u**2) / sigma2
    sigma_star = sigma_v * sigma_u / np.sqrt(sigma2)
    return (
        np.asarray(mu_star, dtype=float),
        np.broadcast_to(sigma_star, np.shape(mu_star)).astype(float),
    )


def truncnormal_exp_moment(
    mu: np.ndarray, sigma: np.ndarray, c: "float | np.ndarray"
) -> np.ndarray:
    """``E[exp(-c X)]`` for ``X ~ N^+(mu, sigma^2)`` truncated at 0.

    ``exp(-c mu + c^2 sigma^2 / 2) Phi(mu/sigma - c sigma) / Phi(mu/sigma)``
    evaluated in log space.  ``c = 1`` is the Battese-Coelli efficiency;
    ``c = -1`` gives ``E[exp(u) | eps]``, what Stata's ``predict, te``
    reports after a cost frontier.  No clipping: the value exceeds 1 when
    ``c < 0``.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    c = np.asarray(c, dtype=float)
    return np.asarray(np.exp(_log_truncnormal_exp_moment(mu, sigma, c)), dtype=float)


def _log_truncnormal_exp_moment(
    mu: np.ndarray, sigma: np.ndarray, c: "float | np.ndarray"
) -> np.ndarray:
    """``log E[exp(-c X)]`` for ``X ~ N^+(mu, sigma^2)``.

    When both ``mu/sigma - c sigma`` and ``mu/sigma`` are negative the
    squares in the two ``log Phi`` terms cancel ``-c mu + c^2 sigma^2 / 2``
    exactly, leaving the difference of the two scaled terms.
    """
    m = mu / sigma
    x = m - c * sigma
    tail = (x < 0.0) & (m < 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        stable = _log_phi_cdf_scaled(np.where(tail, x, 0.0)) - _log_phi_cdf_scaled(
            np.where(tail, m, 0.0)
        )
        plain = -c * mu + 0.5 * c**2 * sigma**2 + _log_phi_cdf(x) - _log_phi_cdf(m)
    return np.asarray(np.where(tail, stable, plain), dtype=float)


def _posterior_truncnormal_mean(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """E[X] for X ~ N^+(mu, sigma^2) truncated at 0.

    The closed-form ``mu + sigma * phi(mu/sigma)/Phi(mu/sigma)`` is
    mathematically non-negative but can dip slightly below zero at
    extreme ``mu/sigma << 0`` because of Mills-ratio series truncation.
    We clamp to ``>= 0`` to preserve the theoretical support.
    """
    ratio = mu / sigma
    return np.asarray(
        np.maximum(mu + sigma * _phi_over_Phi(ratio), 0.0),
        dtype=float,
    )


def _battese_coelli_te(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """E[exp(-X)] for X ~ N^+(mu, sigma^2) truncated at 0.

    Battese-Coelli (1988): exp(-mu + 0.5 sigma^2) * Phi(mu/sigma - sigma) / Phi(mu/sigma).

    Implementation works entirely in log-space to survive large sigma
    (otherwise ``exp(0.5 * sigma^2)`` overflows float64 at sigma ~ 40).
    Bootstrap paths can feed extreme sigma values that slip past the
    optimizer's evaluate_sigma guards, so we stabilize here as well.
    """
    # log TE = -mu + 0.5 * sigma^2 + log Phi(mu/sigma - sigma) - log Phi(mu/sigma)
    log_te = _log_truncnormal_exp_moment(
        np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float), 1.0
    )
    # log_te should be <= 0 analytically; clip at 0 before exp to prevent
    # any numerical drift above 1.0 from leaking past the final clip.
    log_te = np.minimum(log_te, 0.0)
    te = np.exp(log_te)
    return np.asarray(np.clip(te, 0.0, 1.0), dtype=float)


# ---------------------------------------------------------------------------
# Numerical Hessian / variance helpers
# ---------------------------------------------------------------------------


def numerical_hessian(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    step: "float | np.ndarray" = 1e-5,
) -> np.ndarray:
    """Central-difference numerical Hessian of a scalar function.

    Uses second-order central differences; cost O(k^2) evaluations.
    ``step`` is a scalar (the same absolute step in every coordinate) or a
    length-``k`` array of per-coordinate steps.
    """
    x = np.asarray(x, dtype=float)
    k = x.size
    h = np.broadcast_to(np.asarray(step, dtype=float), (k,))
    f0 = f(x)
    H = np.zeros((k, k))
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        fp = f(x + ei)
        fm = f(x - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / h[i] ** 2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            fpp = f(x + ei + ej)
            fpm = f(x + ei - ej)
            fmp = f(x - ei + ej)
            fmm = f(x - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = H[j, i] = val
    return H


def curvature_scaled_steps(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    delta: float = 1e-2,
) -> np.ndarray:
    """Per-coordinate steps of ``delta`` standard errors.

    A pilot central difference (step ``1e-4 * max(|x_i|, 1)``) estimates
    the diagonal curvature ``d_i`` of ``f``; the step for coordinate ``i``
    is ``delta / sqrt(d_i)``, so every coordinate moves ``f`` by about
    ``delta**2 / 2`` whatever the scale of its regressor.  A coordinate with
    non-positive or non-finite pilot curvature keeps the pilot step.  Steps
    are kept within ``[1e-8, 1e-1] * max(|x_i|, 1)``.
    """
    x = np.asarray(x, dtype=float)
    scale = np.maximum(np.abs(x), 1.0)
    h0 = 1e-4 * scale
    f0 = f(x)
    h = h0.copy()
    for i in range(x.size):
        ei = np.zeros(x.size)
        ei[i] = h0[i]
        d = (f(x + ei) - 2.0 * f0 + f(x - ei)) / h0[i] ** 2
        if np.isfinite(d) and d > 0.0:
            h[i] = delta / np.sqrt(d)
    out: np.ndarray = np.clip(h, 1e-8 * scale, 1e-1 * scale)
    return out


def _richardson(
    f: Callable[[np.ndarray], float], x: np.ndarray, h: "float | np.ndarray"
) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    out: np.ndarray = (
        4.0 * numerical_hessian(f, x, step=h) - numerical_hessian(f, x, step=2.0 * h)
    ) / 3.0
    return out


def richardson_hessian(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    step: "Optional[float | np.ndarray]" = None,
) -> np.ndarray:
    """Richardson-extrapolated central-difference Hessian.

    ``(4 H(h) - H(2h)) / 3`` cancels the O(h^2) truncation term of
    :func:`numerical_hessian`, so a step large enough to keep round-off
    small (``|f| * eps / h^2``) can be used.

    With ``step=None`` (the default) the Hessian is taken in two passes.
    The first uses the per-coordinate steps of
    :func:`curvature_scaled_steps`.  If that pilot ``H1 = C C'`` is
    positive definite, the second differences ``g(z) = f(x + C^{-T} z)``,
    whose Hessian is close to the identity, with steps of 0.0125, 0.025
    and 0.05 in every direction, halved while they still matter (the third
    level removes the O(h^4) term, which was 1.3e-5 of the SE of ``mu`` in a
    truncated-normal panel model and 2e-4 in a flat inefficiency-effects
    model), and maps back with
    ``H = C H_z C'``.  The whitening matters when regressors are collinear
    with the constant (log inputs near 11): the inverse Hessian then
    amplifies coordinate-wise errors by the condition number, and SEs from
    the pilot alone are 1e-6 to 5e-6 off.

    Until 2026-12 this used one absolute step ``h = 1e-3`` for every
    parameter, which left a truncation error of 27% in the slope SEs of a
    cost frontier with log regressors near 13 and ``sigma_v = 0.08``
    (Greene's Swiss railroads) and 1.1% on Bogetoft-Otto's ``milkProd``.
    The two-pass Hessian agrees with Stata's analytic one to about 3e-8.
    Passing ``step`` (scalar or per-coordinate array) uses those absolute
    steps in a single pass instead.
    """
    x = np.asarray(x, dtype=float)
    if step is not None:
        return _richardson(f, x, step)
    H1 = _richardson(f, x, curvature_scaled_steps(f, x))
    if not np.all(np.isfinite(H1)):
        return H1
    try:
        C = np.linalg.cholesky(0.5 * (H1 + H1.T))
    except np.linalg.LinAlgError:
        return H1
    A = np.linalg.inv(C).T

    def g(z: np.ndarray) -> float:
        return f(x + A @ z)

    zero = np.zeros(x.size)
    h = 1.25e-2
    fine, coarse = _richardson(g, zero, h), _richardson(g, zero, 2.0 * h)
    Hz = (16.0 * fine - coarse) / 15.0
    # In a flat direction (the mean of a truncated normal with a standard
    # error of several units) even 0.0125 standard errors is a long way, so
    # halve the steps until the extrapolation settles or rounding takes over.
    floor = np.finfo(float).eps * max(abs(f(x)), 1.0)
    for _ in range(4):
        change = np.max(np.abs(Hz - fine))
        h /= 2.0
        if not change > max(1e-7, 4.0 * floor / h**2):
            break
        coarse, fine = fine, _richardson(g, zero, h)
        Hz = (16.0 * fine - coarse) / 15.0
    # The pilot already makes Hz close to the identity.  A large departure
    # means the pilot was not a usable local quadratic (a parameter on the
    # boundary, e.g. sigma_u -> 0, where the whitened steps reach the
    # likelihood's guard values); keep the pilot then.
    if not np.all(np.isfinite(Hz)) or np.max(np.abs(Hz - np.eye(x.size))) > 0.5:
        return H1
    H: np.ndarray = C @ Hz @ C.T
    out: np.ndarray = 0.5 * (H + H.T)
    return out


def central_gradient(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    step: "float | np.ndarray" = 1e-5,
) -> np.ndarray:
    """Central-difference gradient.

    A scalar ``step`` gives the second-order two-point difference with step
    ``max(step * |x_i|, step)``.  An array ``step`` gives the fourth-order
    four-point difference with those per-coordinate steps; with the steps of
    :func:`curvature_scaled_steps` its truncation error is negligible even
    where the third derivative is large.
    """
    x = np.asarray(x, dtype=float)
    g = np.empty(x.size)
    if np.ndim(step) == 0:
        for i in range(x.size):
            h = max(float(step) * abs(x[i]), float(step))
            xp = x.copy()
            xm = x.copy()
            xp[i] += h
            xm[i] -= h
            g[i] = (f(xp) - f(xm)) / (2.0 * h)
        return g
    hv = np.broadcast_to(np.asarray(step, dtype=float), (x.size,))
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = hv[i]
        g[i] = (8.0 * (f(x + e) - f(x - e)) - (f(x + 2.0 * e) - f(x - 2.0 * e))) / (
            12.0 * hv[i]
        )
    return g


def newton_polish(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    bounds: Optional[list] = None,
    max_steps: int = 25,
    gtol: float = 1e-9,
) -> np.ndarray:
    """Finish a quasi-Newton MLE with damped Newton steps.

    L-BFGS-B driven by *forward*-difference gradients cannot resolve a
    log-likelihood optimum beyond the gradient noise (about
    ``|f| * 1e-8``), so on flat directions it stops well short of the
    maximiser while reporting success.  This takes Newton steps from ``x``
    and accepts a step only if it lowers ``f``; it returns ``x`` unchanged
    when the Hessian is not positive definite (the quasi-Newton point is
    then the best available answer).

    Gradient and Hessian use the per-coordinate steps of
    :func:`curvature_scaled_steps` (four-point gradient).  A fixed relative
    step of 1e-5 is not enough: on a frontier with log regressors near 11
    the third derivative is large enough that the two-point difference
    vanishes 1.4e-5 (relative) away from the maximiser, so the polish
    stopped there with a log-likelihood 1.3e-9 below Stata's.
    """
    x = np.asarray(x, dtype=float).copy()
    lo = hi = None
    if bounds is not None:
        lo = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
        hi = np.array([np.inf if b[1] is None else b[1] for b in bounds])
    fx = f(x)
    last_steps = 0
    for _ in range(max_steps):
        h = curvature_scaled_steps(f, x)
        g = central_gradient(f, x, step=h)
        if np.max(np.abs(g)) < gtol:
            break
        H = numerical_hessian(f, x, step=h)
        try:
            np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            break
        step = np.linalg.solve(H, g)
        # The step gains 0.5 g'H^-1 g. Below the rounding error of f, comparing
        # two values of f says nothing, and the step used to be refused at
        # random. The gradient still resolves it. The error of f is that of a
        # sum over the sample and depends on the C library (on Windows it
        # exceeds 8 eps |f|), hence the wide margin. H is a plain difference,
        # so a step leaves about 1e-4 of the distance: one step from here
        # stopped up to 3e-8 standard errors short, where the standard errors
        # of a flat model are off by 3e-7. Take up to three.
        gain = 0.5 * float(g @ step)
        slack = 1e-10 * max(abs(fx), 1.0)
        if gain <= slack:
            cand = x - step
            inside = lo is None or bool(np.all(cand >= lo) and np.all(cand <= hi))
            if not inside or not f(cand) <= fx + slack:
                break
            x, last_steps = cand, last_steps + 1
            if last_steps == 3 or gain <= 1e-20:
                break
            continue
        t = 1.0
        improved = False
        while t > 1e-4:
            cand = x - t * step
            if lo is not None and (np.any(cand < lo) or np.any(cand > hi)):
                t *= 0.5
                continue
            fc = f(cand)
            if np.isfinite(fc) and fc <= fx:
                improved = fc < fx or t == 1.0
                x, fx = cand, fc
                break
            t *= 0.5
        if not improved:
            break
    return x


def _distance_from_optimum(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    bounds: list,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """``(max_i |g_i| / sqrt(d_i), standard-error-sized steps, gradient)``.

    The first entry is how far, in standard errors, the worst coordinate is
    from the maximiser; coordinates held by a bound do not count.
    """
    delta = 1e-2
    h = curvature_scaled_steps(f, x, delta)
    g = central_gradient(f, x, step=h)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    held = ((x - lo <= 2.0 * h) & (g > 0)) | ((hi - x <= 2.0 * h) & (g < 0))
    dist = float(np.max(np.where(held, 0.0, np.abs(g) * h / delta)))
    return dist, h / delta, g


def finish_mle(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    x: np.ndarray,
    bounds: list,
    maxiter: int,
    tol: float,
    fn: str,
) -> Tuple[np.ndarray, bool]:
    """:func:`newton_polish`, then check that the result is an optimum.

    The first L-BFGS-B step follows the raw gradient to the bounds.  When
    the likelihood is not finite there, the line search backtracks to a step
    of 1e-16, the function decrease falls below ``ftol`` and the routine
    reports convergence at the start values.  If the polished point is more
    than 0.01 standard errors from an optimum, the search is repeated from
    ``x0`` with every parameter in standard-error units and a first step of
    one unit.  Returns the point and whether it is an optimum; warns if not.
    """
    x = newton_polish(f, x, bounds)
    dist, _, _ = _distance_from_optimum(f, x, bounds)
    if dist <= 1e-2:
        return x, True
    for start in (np.asarray(x0, dtype=float), x):
        _, e, g = _distance_from_optimum(f, start, bounds)
        size = float(np.max(np.abs(g * e)))
        if not np.isfinite(size) or size <= 0.0:
            continue
        res = minimize(
            lambda z: f(start + e * z) / size,
            np.zeros(start.size),
            method="L-BFGS-B",
            bounds=[
                ((b[0] - s) / k, (b[1] - s) / k) for b, s, k in zip(bounds, start, e)
            ],
            options={"maxiter": maxiter, "ftol": tol / size, "gtol": tol},
        )
        cand = newton_polish(f, start + e * res.x, bounds)
        if f(cand) < f(x):
            x = cand
            dist, _, _ = _distance_from_optimum(f, x, bounds)
            if dist <= 1e-2:
                return x, True
    warnings.warn(
        f"{fn}: the likelihood maximisation stopped {dist:.2g} standard errors "
        "away from an optimum; the estimates are not maximum likelihood. "
        "Simplify the specification, or pass other starting values.",
        ConvergenceWarning,
        stacklevel=3,
    )
    return x, False


def sigmas_on_boundary(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    log_sigmas: dict[str, int],
    bounds: list,
    fn: str,
) -> dict[str, int]:
    """The standard deviations estimated at the edge of their range.

    ``log_sigmas`` maps a parameter name to its position in ``x``; the entries
    at the edge are returned.  A standard deviation is at zero when the
    likelihood maximised with it held at 0.7 or 0.1 percent of the others is as
    high as at ``x`` (1e-4): its logarithm then stops anywhere on a plateau, not at
    the bound.  (At the bound itself the exponential and truncated-normal
    likelihoods lose their digits.)  Only parameters that look small are
    checked, so a regular fit pays one evaluation each.  Warns when there is
    one.
    """
    fx = f(x)
    # The residual has an SD near 1 in the units of the optimiser.
    single = [0.0] if len(log_sigmas) == 1 else []
    top = max([x[j] for j in log_sigmas.values()] + single, default=0.0)
    out = {}
    for name, j in log_sigmas.items():
        lo, hi = bounds[j]
        at_edge = x[j] >= hi - 1e-6 or x[j] <= lo + 1e-6
        for depth in (5.0, 7.0):
            if at_edge:
                break
            small = x.copy()
            small[j] = max(lo, min(top - depth, x[j] - 1.0))
            if x[j] >= top - 3.0 and f(small) >= fx + 5.0:
                break
            pin = (small[j], small[j])
            held = [pin if i == j else b for i, b in enumerate(bounds)]
            res = minimize(f, small, method="L-BFGS-B", bounds=held)
            at_edge = float(res.fun) <= fx + 1e-4
        if at_edge:
            out[name] = j
    if out:
        warnings.warn(
            f"{fn}: {', '.join(out)} estimated at the boundary (a standard "
            "deviation of zero, or without an upper limit). It has no standard "
            "error (NaN), its value is where the search stopped, and the other "
            "standard errors hold it fixed.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return out


def per_obs_scores(
    per_obs_loglik: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    step: float = 1e-6,
) -> np.ndarray:
    """Finite-difference per-observation score matrix ``J`` with ``J[i, k] = d log f_i / d theta_k``.

    Used for OPG / robust / cluster-robust standard errors.  Cost is
    ``2k`` evaluations of ``per_obs_loglik``; each call must return a
    length-``n`` vector of log-likelihood contributions.

    The step size is *scaled* with ``|theta[j]|`` so that large
    log-sigma parameters (which can sit near ``ln sigma ~ 5``) do not
    suffer catastrophic cancellation against a fixed absolute step.
    """
    theta = np.asarray(theta, dtype=float)
    k = theta.size
    n = per_obs_loglik(theta).shape[0]
    J = np.empty((n, k))
    for j in range(k):
        # Scale-adaptive central-difference step: relative for |theta_j|
        # of O(1) or larger, absolute floor `step` for near-zero params.
        h = max(step * abs(theta[j]), step)
        th = theta.copy()
        th[j] += h
        fp = per_obs_loglik(th)
        th[j] -= 2.0 * h
        fm = per_obs_loglik(th)
        J[:, j] = (fp - fm) / (2.0 * h)
    return J


def robust_vcov(
    H: np.ndarray,
    scores: np.ndarray,
    cluster_idx: Optional[np.ndarray] = None,
    fixed: Collection[int] = (),
) -> np.ndarray:
    """Sandwich variance ``H^{-1} (S' S) H^{-1}`` times ``m / (m - 1)``.

    ``m`` is the number of rows of ``scores``, or of clusters, as in Stata's
    ``vce(robust)`` and ``vce(cluster)`` after maximum likelihood.

    Parameters
    ----------
    H : ndarray
        Hessian of *negative* log-likelihood at the MLE.
    scores : ndarray, shape (n, k)
        Per-observation scores ``d log f_i / d theta_k``.
    cluster_idx : ndarray, optional
        If provided, sum scores within cluster before outer-producting
        (Liang-Zeger 1986 / Wooldridge 2010 cluster-robust).
    fixed : collection of int, optional
        Parameters held fixed (see :func:`safe_invert_hessian`).
    """
    m = len(scores)
    if cluster_idx is None:
        B = scores.T @ scores
    else:
        # Sum rows by cluster. Negative codes (from pd.Categorical NaN
        # rows) silently alias to cluster_scores[-1] via np.add.at, so
        # validate explicitly before aggregating.
        cluster_idx = np.asarray(cluster_idx)
        if (cluster_idx < 0).any():
            raise ValueError(
                "cluster_idx contains negative codes (likely NaN in the "
                "cluster column). Drop NaN rows before calling robust_vcov."
            )
        n_clusters = int(cluster_idx.max()) + 1
        cluster_scores = np.zeros((n_clusters, scores.shape[1]))
        np.add.at(cluster_scores, cluster_idx, scores)
        B = cluster_scores.T @ cluster_scores
        m = n_clusters
    H_inv = safe_invert_hessian(H, fixed)
    return np.asarray(H_inv @ B @ H_inv * (m / max(m - 1, 1)), dtype=float)


def safe_invert_hessian(H: np.ndarray, fixed: Collection[int] = ()) -> np.ndarray:
    """Invert a Hessian with ridge regularization on failure.

    Parameters in ``fixed`` (estimated on a boundary) are held where they are:
    the information of the others is inverted, and their rows are zero.
    """
    if fixed:
        free = np.setdiff1d(np.arange(H.shape[0]), list(fixed))
        out = np.zeros_like(H)
        out[np.ix_(free, free)] = safe_invert_hessian(H[np.ix_(free, free)])
        return out
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        ridge = 1e-8 * np.eye(H.shape[0])
        for _ in range(6):
            try:
                return np.linalg.inv(H + ridge)
            except np.linalg.LinAlgError:
                ridge *= 10.0
        return np.full_like(H, np.nan)


# ---------------------------------------------------------------------------
# Units of measurement
# ---------------------------------------------------------------------------


def std_errors(vcov: np.ndarray) -> np.ndarray:
    """Square roots of the diagonal; NaN where a variance is not positive."""
    d = np.diag(vcov)
    return np.sqrt(np.where(d > 0.0, d, np.nan))


def column_scales(X: np.ndarray) -> np.ndarray:
    """Power-of-two scale of each column's SD (1 for a constant column)."""
    return _units.column_scales(X, 2.0**-6, 2.0**6, centred=True)


def outcome_scale(y: np.ndarray, X: np.ndarray) -> float:
    """Power-of-two scale of the OLS residual SD, the size of ``v + sign u``."""
    beta = _lstsq(X, y, rcond=None)[0]
    return unit_scale(float(np.std(y - X @ beta)), 2.0**-5, 4.0)


# ---------------------------------------------------------------------------
# Design-matrix helpers
# ---------------------------------------------------------------------------


def build_design(
    data: pd.DataFrame,
    y: str,
    x: list[str],
    add_constant: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return ``(y_vec, X_mat, names)`` with optional leading constant."""
    y_vec = data[y].to_numpy(dtype=float)
    X_block = data[x].to_numpy(dtype=float) if x else np.empty((len(data), 0))
    if add_constant:
        const = np.ones((len(data), 1))
        X_mat = np.concatenate([const, X_block], axis=1)
        # the frontier constant was _cons before 1.49 (FrontierResult
        # keeps the old label answering)
        names = [INTERCEPT] + list(x)
    else:
        X_mat = X_block
        names = list(x)
    return y_vec, X_mat, names


def const_name_for(prefix: str) -> str:
    """Return the canonical constant parameter name for a given design prefix.

    Single source of truth for the ``<prefix>_cons`` convention used by
    :func:`build_optional_design` and consumers like
    ``FrontierResult._eval_sigma``. Callers should never hard-code the
    string; any change here automatically propagates.
    """
    return f"{prefix}_cons"


def build_optional_design(
    data: pd.DataFrame,
    cols: Optional[list[str]],
    include_constant: bool = True,
    prefix: str = "",
) -> tuple[Optional[np.ndarray], list[str]]:
    """Return (matrix, names) for optional heteroskedasticity / determinant design.

    If ``cols`` is None, returns ``(None, [])``.  Otherwise constructs a
    matrix ``[1, cols...]`` (or just cols when ``include_constant=False``)
    with names ``['<prefix>_cons', '<prefix><col>', ...]``.
    """
    if cols is None:
        return None, []
    block = data[cols].to_numpy(dtype=float) if cols else np.empty((len(data), 0))
    if include_constant:
        const = np.ones((len(data), 1))
        mat = np.concatenate([const, block], axis=1)
        names = [const_name_for(prefix)] + [f"{prefix}{c}" for c in cols]
    else:
        mat = block
        names = [f"{prefix}{c}" for c in cols]
    return mat, names


def evaluate_sigma(
    gamma: np.ndarray,
    design: Optional[np.ndarray],
    fallback_log_sigma: float,
    n: int,
) -> np.ndarray:
    """Return sigma vector (length n).

    If ``design`` is None (homoskedastic), returns ``exp(fallback_log_sigma)`` broadcast
    to length n.  Otherwise returns ``exp(design @ gamma)``.
    """
    if design is None:
        return np.full(n, np.exp(fallback_log_sigma), dtype=float)
    return np.asarray(np.exp(design @ gamma), dtype=float)


# ---------------------------------------------------------------------------
# LR test helpers
# ---------------------------------------------------------------------------


def lr_test_statistic(ll_unrestricted: float, ll_restricted: float) -> float:
    """2 (ll_u - ll_r)."""
    return 2.0 * (ll_unrestricted - ll_restricted)


def mixed_chi_bar_pvalue(lr_stat: float, df_boundary: int = 1) -> float:
    """Mixed chi-bar-squared p-value for one-sided LR (boundary of parameter space).

    For a single boundary parameter sigma_u = 0, the asymptotic distribution
    of ``-2 log Lambda`` is 0.5 * chi2(0) + 0.5 * chi2(1) (Kodde-Palm 1986).
    """
    if lr_stat <= 0:
        return 1.0
    if df_boundary == 1:
        return float(0.5 * stats.chi2.sf(lr_stat, df=1))
    # Simpler fallback: use chi2(df_boundary).
    return float(stats.chi2.sf(lr_stat, df=df_boundary))


def chi2_pvalue(lr_stat: float, df: int) -> float:
    if lr_stat <= 0:
        return 1.0
    return float(stats.chi2.sf(lr_stat, df=df))


# ---------------------------------------------------------------------------
# Skewness test for presence of inefficiency (Schmidt-Lin 1984, Coelli 1995)
# ---------------------------------------------------------------------------


def ols_residual_skewness(residuals: np.ndarray) -> float:
    """Sample skewness of OLS residuals (a quick specification diagnostic)."""
    r = residuals - residuals.mean()
    m2 = np.mean(r**2)
    m3 = np.mean(r**3)
    if m2 <= 0:
        return 0.0
    return float(m3 / m2**1.5)


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


def group_panel(
    data: pd.DataFrame,
    id_col: str,
    time_col: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Return ``(group_idx, time_vec, counts, unique_ids)``.

    ``group_idx`` is an integer array with each observation's group index,
    ``time_vec`` is the time column (or zeros when ``time_col`` is None),
    ``counts`` has per-group sizes ``T_i`` in the same order as ``unique_ids``.
    """
    ids = data[id_col].to_numpy()
    unique_ids, group_idx = np.unique(ids, return_inverse=True)
    time_vec = (
        data[time_col].to_numpy(dtype=float)
        if time_col is not None
        else np.zeros(len(data), dtype=float)
    )
    counts = np.bincount(group_idx)
    return group_idx, time_vec, counts, list(unique_ids)


__all__ = [
    "loglik_halfnormal",
    "loglik_exponential",
    "loglik_truncated_normal",
    "jondrow_halfnormal",
    "jondrow_exponential",
    "jondrow_truncnormal",
    "posterior_truncnormal_params",
    "truncnormal_exp_moment",
    "numerical_hessian",
    "richardson_hessian",
    "curvature_scaled_steps",
    "finish_mle",
    "safe_invert_hessian",
    "per_obs_scores",
    "robust_vcov",
    "build_design",
    "build_optional_design",
    "const_name_for",
    "evaluate_sigma",
    "lr_test_statistic",
    "mixed_chi_bar_pvalue",
    "chi2_pvalue",
    "ols_residual_skewness",
    "group_panel",
    "std_errors",
    "unit_scale",
    "column_scales",
    "outcome_scale",
    "unscale_matrix",
]
