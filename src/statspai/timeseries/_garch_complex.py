"""Exact scores and information of the GARCH models whose likelihood is not
smooth enough for wide difference steps.

The news term ``|eps|^delta`` of the power models and the skewed t density
have second derivatives that are unbounded or jump where a shock changes
sign, and the wide steps of :mod:`._smooth_derivs` cross such points: their
standard errors were 1e-5 to 5e-5 off. Here the first derivatives come from
the complex step (no subtraction, exact to rounding) and the information
from differences of them over a thousandth of a standard error, with the
signs of the shocks held where the estimates put them.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy.special import loggamma

from ._garch_ext_filter import MODEL_CODES, Layout, _kernel

_TINY = 1e-30
#: first difference step of the scores, in standard errors
_STEP = 1e-3


def _t_log_density(u: np.ndarray, nu: complex) -> Any:
    return (
        loggamma((nu + 1.0) / 2.0)
        - loggamma(nu / 2.0)
        - 0.5 * np.log(np.pi * (nu - 2.0))
        - 0.5 * (nu + 1.0) * np.log(1.0 + u * u / (nu - 2.0))
    )


def _skew_shift(extra: np.ndarray) -> Any:
    """Mean and standard deviation of the unscaled skewed t."""
    nu, xi = extra[0], extra[1]
    m1 = (
        2.0
        * np.sqrt(nu - 2.0)
        * np.exp(loggamma((nu + 1.0) / 2.0) - loggamma(nu / 2.0))
        / (np.sqrt(np.pi) * (nu - 1.0))
    )
    mean = m1 * (xi - 1.0 / xi)
    return mean, np.sqrt(xi * xi + 1.0 / (xi * xi) - 1.0 - mean * mean)


def _log_density(
    z: np.ndarray, dist: str, extra: np.ndarray, right: Optional[np.ndarray] = None
) -> Any:
    """``right`` marks the shocks on the right-hand piece of the skewed t."""
    if dist == "normal":
        return -0.5 * (np.log(2.0 * np.pi) + z * z)
    nu = extra[0]
    if dist == "t":
        return _t_log_density(z, nu)
    xi = extra[1]
    mean, sd = _skew_shift(extra)
    x = sd * z + mean
    scaled = np.where(x.real >= 0.0 if right is None else right, x / xi, x * xi)
    return np.log(sd) + np.log(2.0 / (xi + 1.0 / xi)) + _t_log_density(scaled, nu)


def _abs_moment(delta: complex, dist: str, extra: np.ndarray) -> Any:
    """``E|z|^delta`` of the standard normal or the unit-variance t."""
    half = loggamma((delta + 1.0) / 2.0) - 0.5 * np.log(np.pi)
    if dist == "normal":
        return np.exp(0.5 * delta * np.log(2.0) + half)
    nu = extra[0]
    tail = loggamma((nu - delta) / 2.0) - loggamma(nu / 2.0)
    return np.exp(0.5 * delta * np.log(nu - 2.0) + half + tail)


def supported(lay: Layout, presample: str, free_variance: bool) -> bool:
    """Whether the model needs :func:`derivatives` and is covered by it.

    With ``free_variance`` the maximum may lie next to an explosive root,
    where the likelihood is too sharply curved for the wide steps."""
    power = lay.model in ("aparch", "tgarch")
    if not (power or free_variance or lay.dist == "skewt") or lay.dist == "t_scale":
        return False
    # Stata's start needs E(|z| - g z)^delta, closed form without skewness
    return not (power and presample != "rugarch" and lay.dist == "skewt")


class _Terms:
    """The log-likelihood terms of :func:`._garch_ext_filter.filter_ext` for a
    complex ``theta``, with the signs of the shocks held at ``theta0`` and,
    for the skewed t, the piece of the density each is on held where the first
    call (at ``theta0``) found it: the second derivative jumps between them."""

    def __init__(
        self,
        theta0: np.ndarray,
        y: np.ndarray,
        lay: Layout,
        presample: str,
        in_mean: Any,
        m_fixed: Optional[float],
        X: Optional[np.ndarray],
        Z: Optional[np.ndarray],
        eps: np.ndarray,
    ) -> None:
        self.y, self.lay, self.presample = y, lay, presample
        self.in_mean, self.m_fixed, self.X, self.Z = in_mean, m_fixed, X, Z
        self.signs = np.where(eps < 0.0, -1.0, 1.0)
        self.right: Optional[np.ndarray] = None

    def __call__(self, theta: np.ndarray) -> Any:
        from scipy.signal import lfilter

        lay, th = self.lay, np.asarray(theta, complex)
        n = self.y.shape[0]
        w = self.y - (th[0] if lay.mean else 0.0)
        if lay.n_x and self.X is not None:
            w = w - self.X @ th[lay.j_x : lay.j_psi]
        w = np.ascontiguousarray(w, dtype=complex)
        ma = np.zeros(max(lay.ma_lags) if lay.ma_lags else 0, complex)
        for lag, coef in zip(lay.ma_lags, th[lay.j_ma : lay.jv]):
            ma[lag - 1] = coef
        rho = th[lay.j_ar : lay.j_ma].copy()
        omega = np.full(n, th[lay.jv])
        if lay.z_names and self.Z is not None:
            omega = omega + self.Z @ th[lay.z_sl]
            if lay.z_exponential:
                omega = np.exp(omega)
        gamma, beta = th[lay.g_sl].copy(), th[lay.b_sl].copy()
        delta = {"aparch": th[lay.j_delta], "tgarch": 1.0 + 0j}.get(lay.model, 2.0 + 0j)
        extra = th[lay.j_dist : lay.K]
        transform, mean_lags = self.in_mean if self.in_mean else (0, ())
        power = lay.model in ("aparch", "tgarch")

        def size(v: np.ndarray) -> Any:  # |v|^delta
            return (np.where(v.real < 0.0, -v, v)) ** delta

        e0 = w
        if not self.in_mean and (rho.size or ma.size):
            e0 = lfilter(np.r_[1.0, -rho], np.r_[1.0, ma], w)
        if self.presample == "rugarch":
            m_r = np.mean(size(e0)) ** (2.0 / delta)
            m = m_r if self.in_mean else np.mean(e0 * e0)
        else:
            m = np.mean(e0 * e0) if not self.in_mean else complex(self.m_fixed or 0.0)
            m_r = m
        news = np.zeros(lay.q, complex)
        if power and self.presample != "rugarch":
            half = 0.5 * ((1.0 - gamma) ** delta + (1.0 + gamma) ** delta)
            news = half * _abs_moment(delta, lay.dist, extra) * m ** (delta / 2.0)
        s2, eps, _ = _kernel()(
            w, rho, ma, th[lay.j_psi : lay.j_ar].copy(),
            np.asarray(mean_lags, dtype=np.int64), int(transform), omega,
            th[lay.a_sl].copy(), gamma, beta, complex(delta), MODEL_CODES[lay.model],
            complex(m), news, max(lay.p, lay.q) if self.presample == "rugarch" else 0,
            complex(m_r), float(np.sqrt(2.0 / np.pi)), self.signs,
        )  # fmt: skip
        if lay.model == "aparch" and np.any(eps.real * self.signs < 0.0):
            return np.full(n, np.nan)  # the step carried a shock across zero
        sd = np.sqrt(s2)
        if lay.dist == "skewt" and self.right is None:
            mean, scale = _skew_shift(extra)
            self.right = np.asarray((scale * eps / sd + mean).real >= 0.0)
        out = _log_density(eps / sd, lay.dist, extra, self.right) - np.log(sd)
        if self.presample == "conditional":
            out[: max(lay.p, lay.q)] = 0.0
        return out


def derivatives(
    theta: np.ndarray,
    A: np.ndarray,
    unit: np.ndarray,
    ll: float,
    y: np.ndarray,
    lay: Layout,
    presample: str,
    in_mean: Any,
    m_fixed: Optional[float],
    X: Optional[np.ndarray],
    Z: Optional[np.ndarray],
    eps: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Scores (one row per date) and information of the free parameters.

    ``A`` maps them to ``theta`` and ``unit`` holds their approximate
    standard errors. ``ll`` is the real log-likelihood at ``theta``: None is
    returned when the complex one does not reproduce it, or when a step
    leaves the region where the likelihood is defined."""
    terms = _Terms(theta, y, lay, presample, in_mean, m_fixed, X, Z, eps)
    return complex_step(terms, theta, A, unit, ll)


def complex_step(
    terms: Callable[[np.ndarray], Any],
    theta: np.ndarray,
    A: np.ndarray,
    unit: np.ndarray,
    ll: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Scores and information of ``A``'s columns from ``terms``, the
    log-likelihood of each date as an analytic function of a complex
    ``theta``. The other arguments and None are as in :func:`derivatives`."""

    def scores(at: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.imag(terms(at + 1j * _TINY * column)) / _TINY for column in A.T]
        )

    with np.errstate(all="ignore"):
        value = float(np.sum(terms(theta)).real)
        if not abs(value - ll) <= 1e-9 * max(1.0, abs(ll)):
            return None
        k = A.shape[1]
        H = np.empty((k, k))
        for i in range(k):
            levels = []
            for h in (_STEP * unit[i], 0.5 * _STEP * unit[i]):
                up = scores(theta + h * A[:, i]).sum(axis=0)
                levels.append((up - scores(theta - h * A[:, i]).sum(axis=0)) / (2 * h))
            H[i] = (4.0 * levels[1] - levels[0]) / 3.0
        S = scores(theta)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(S))):
        return None
    return S, -(H + H.T) / 2.0
