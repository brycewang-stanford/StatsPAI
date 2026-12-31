"""Frequency-domain estimators of the memory parameter ``d``: the
log-periodogram regression of Geweke and Porter-Hudak (GPH) and the
Whittle approximation to the Gaussian likelihood of an ARFIMA model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .spectral import _series

__all__ = ["gph", "GPHResult"]


def _fourier_periodogram(x: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """``lambda_j = 2 pi j / n`` and ``I(lambda_j) = |sum x_t e^{-i lambda_j t}|^2
    / (2 pi n)`` for ``j = 1 .. m`` (mean removed)."""
    n = x.size
    xc = x - x.mean()
    dft = np.fft.fft(xc)[1 : m + 1]
    lam = 2.0 * np.pi * np.arange(1, m + 1) / n
    return lam, np.abs(dft) ** 2 / (2.0 * np.pi * n)


@dataclass
class GPHResult(ResultProtocolMixin):
    """Log-periodogram (GPH) estimate of ``d`` from :func:`statspai.gph`.

    Attributes
    ----------
    d : float
        Memory parameter, minus the slope of ``log I(lambda_j)`` on
        ``log(4 sin^2(lambda_j / 2))``.
    se_asymptotic : float
        ``pi / sqrt(6 * sum (x_j - xbar)^2)``, the standard error from the
        known variance ``pi^2 / 6`` of the log periodogram (R ``fdGPH``
        ``sd.as``).
    se_regression : float
        The least-squares standard error of the slope, residual variance
        over ``m - 2`` (as ``lm``). R ``fdGPH``'s ``sd.reg`` divides by
        ``m - 1``: it is this value times ``sqrt((m - 2) / (m - 1))``.
    m : int
        Number of Fourier frequencies used.
    n : int
        Observations.
    table : pandas.DataFrame
        ``freq`` (cycles), ``lambda``, ``log_periodogram``, ``regressor``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.gph(np.random.default_rng(0).normal(size=400))
    >>> abs(res.d) < 3 * res.se_asymptotic
    True
    """

    d: float
    se_asymptotic: float
    se_regression: float
    m: int
    n: int
    bandwidth: float
    table: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    def pvalue(self, se: str = "asymptotic") -> float:
        """Two-sided p-value of ``d = 0`` (normal reference).

        Parameters
        ----------
        se : {'asymptotic', 'regression'}, default 'asymptotic'
        """
        if se not in ("asymptotic", "regression"):
            raise MethodIncompatibility(
                f"GPHResult.pvalue: se={se!r} is not 'asymptotic' or 'regression'.",
                recovery_hint="Choose one of the two standard errors.",
            )
        s = self.se_asymptotic if se == "asymptotic" else self.se_regression
        return float(2.0 * stats.norm.sf(abs(self.d) / s))

    def summary(self) -> str:
        """Plain-text table."""
        return "\n".join(
            [
                "GPH log-periodogram regression",
                f"  observations           {self.n}",
                f"  frequencies used (m)   {self.m}  (bandwidth n^{self.bandwidth:g})",
                f"  d                      {self.d:.6f}",
                f"  s.e. (asymptotic)      {self.se_asymptotic:.6f}",
                f"  s.e. (regression)      {self.se_regression:.6f}",
            ]
        )


def gph(
    data: Any,
    y: Optional[str] = None,
    bandwidth: float = 0.5,
    m: Optional[int] = None,
) -> GPHResult:
    """Geweke-Porter-Hudak log-periodogram estimate of the memory parameter.

    Regresses ``log I(lambda_j)`` on ``log(4 sin^2(lambda_j / 2))`` over the
    first ``m`` Fourier frequencies ``lambda_j = 2 pi j / n``; ``d`` is minus
    the slope. R ``fracdiff::fdGPH(x, bandw.exp = bandwidth)``.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The series, in time order.
    y : str, optional
        Column of ``data`` when it is a DataFrame.
    bandwidth : float, default 0.5
        ``m = floor(n ** bandwidth)`` frequencies are used (R's
        ``bandw.exp``), between 0 and 1.
    m : int, optional
        Number of frequencies, overriding ``bandwidth``.

    Returns
    -------
    GPHResult
        ``d``, ``se_asymptotic``, ``se_regression``, ``m``, ``pvalue()``.

    Notes
    -----
    The regression is the same with ``-2 log(2 sin(lambda_j / 2))`` as the
    regressor, which has slope ``+d`` (Shumway and Stoffer's Example 5.3,
    which uses ``m = floor(n ** 0.8)``). The asymptotic standard error uses
    the variance ``pi^2 / 6`` of the log of an exponential variable; the
    regression one estimates it. The estimate is consistent for
    ``-0.5 < d < 0.5`` as ``m`` grows more slowly than ``n``; short-memory
    dynamics bias it upwards when ``m`` is large.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = rng.normal(size=3000)
    >>> j = np.arange(1, 3000)
    >>> psi = np.r_[1.0, np.cumprod((j - 1 + 0.3) / j)]
    >>> x = np.convolve(e, psi)[:3000][1000:]
    >>> res = sp.gph(x, bandwidth=0.7)
    >>> round(res.d, 1)
    0.3
    """
    x = _series(data, y, "gph")
    n = x.size
    if m is None:
        if not 0.0 < float(bandwidth) < 1.0:
            raise MethodIncompatibility(
                f"sp.gph: bandwidth={bandwidth!r} is not between 0 and 1.",
                recovery_hint="m = n ** bandwidth frequencies; 0.5 is R's default.",
            )
        k = int(np.floor(n ** float(bandwidth)))
    else:
        if int(m) != m or int(m) < 3:
            raise MethodIncompatibility(
                f"sp.gph: m={m!r} must be an integer of at least 3.",
                recovery_hint="Pass the number of low frequencies to use.",
            )
        k = int(m)
    if k < 3 or k > (n - 1) // 2:
        raise DataInsufficient(
            f"sp.gph: {k} frequencies from {n} observations; between 3 and "
            f"{(n - 1) // 2} are needed.",
            recovery_hint="Use a longer series or another bandwidth.",
        )
    if np.ptp(x) == 0.0:
        raise DataInsufficient(
            "sp.gph: the series is constant.",
            recovery_hint="Check the series.",
        )
    lam, per = _fourier_periodogram(x, k)
    if np.any(per <= 0.0):
        raise DataInsufficient(
            "sp.gph: a periodogram ordinate is zero, so its logarithm is not "
            "defined.",
            recovery_hint="Use other frequencies (bandwidth=) or check the series.",
        )
    reg = np.log(4.0 * np.sin(lam / 2.0) ** 2)
    yy = np.log(per)
    xc = reg - reg.mean()
    sxx = float(xc @ xc)
    slope = float(xc @ (yy - yy.mean()) / sxx)
    resid = yy - yy.mean() - slope * xc
    s2 = float(resid @ resid) / (k - 2)
    table = pd.DataFrame(
        {
            "freq": lam / (2.0 * np.pi),
            "lambda": lam,
            "log_periodogram": yy,
            "regressor": reg,
        }
    )
    return GPHResult(
        d=-slope,
        se_asymptotic=float(np.pi / np.sqrt(6.0 * sxx)),
        se_regression=float(np.sqrt(s2 / sxx)),
        m=k,
        n=int(n),
        bandwidth=float(np.log(k) / np.log(n)) if m is not None else float(bandwidth),
        table=table,
    )


# --------------------------------------------------------------- Whittle
def _shape(lam: np.ndarray, phi: np.ndarray, theta: np.ndarray, d: float) -> np.ndarray:
    """``g(lambda) = |theta(e^{-i lambda})|^2 / |phi(e^{-i lambda})|^2
    * |2 sin(lambda / 2)|^(-2 d)``: the ARFIMA spectral density times
    ``2 pi / sigma2``."""
    z = np.exp(-1j * lam)
    num = np.ones_like(z)
    for j, t in enumerate(theta, start=1):
        num = num + t * z**j
    den = np.ones_like(z)
    for j, p in enumerate(phi, start=1):
        den = den - p * z**j
    return np.asarray(
        np.abs(num) ** 2
        / np.abs(den) ** 2
        * np.abs(2.0 * np.sin(lam / 2.0)) ** (-2 * d)
    )


def whittle_objective(
    lam: np.ndarray,
    per: np.ndarray,
    phi: np.ndarray,
    theta: np.ndarray,
    d: float,
) -> Tuple[float, float]:
    """Whittle criterion with the innovation variance profiled out; returns
    it and that variance.

    The negative Whittle log-likelihood over the ``m`` frequencies is
    ``m log(sigma2 / 2 pi) + sum_j log g_j + (2 pi / sigma2) sum_j I_j / g_j``.
    For a stationary, invertible ARFIMA model ``log g`` integrates to zero
    over ``(-pi, pi)`` (Kolmogorov's formula), so the middle term is
    replaced by its integral, zero, and the criterion is
    ``m log(sigma2 / 2 pi) + m`` with ``sigma2 = (2 pi / m) sum_j I_j / g_j``
    (the normalisation of R ``longmemo::WhittleEst``).
    """
    g = _shape(lam, phi, theta, d)
    m = lam.size
    sigma2 = float(2.0 * np.pi * np.mean(per / g))
    val = float(m * np.log(sigma2 / (2.0 * np.pi)) + m)
    return val, sigma2


def whittle_inputs(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fourier frequencies ``2 pi j / n``, ``j = 1 .. floor((n - 1) / 2)``,
    and the periodogram of the demeaned series there."""
    return _fourier_periodogram(x, (x.size - 1) // 2)


def whittle_information(phi: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    """Asymptotic information of ``(ar, ma, d)`` under the Whittle (or exact)
    likelihood: ``(n / 2 pi) int_0^pi grad log g grad log g' d lambda``.

    ``d log g / d phi_k = 2 Re(z^k / phi(z))``, ``d log g / d theta_k =
    2 Re(z^k / theta(z))`` with ``z = e^{-i lambda}``, and
    ``d log g / d d = -2 log|2 sin(lambda / 2)|``.
    """
    from scipy import integrate

    p, q = phi.size, theta.size
    k = p + q + 1

    def grad(lam: float) -> np.ndarray:
        z = np.exp(-1j * lam)
        ph = 1.0 - sum(c * z ** (j + 1) for j, c in enumerate(phi))
        th = 1.0 + sum(c * z ** (j + 1) for j, c in enumerate(theta))
        out = np.empty(k)
        for j in range(p):
            out[j] = 2.0 * np.real(z ** (j + 1) / ph)
        for j in range(q):
            out[p + j] = 2.0 * np.real(z ** (j + 1) / th)
        out[-1] = -2.0 * np.log(abs(2.0 * np.sin(lam / 2.0)))
        return out

    info = np.empty((k, k))
    for a in range(k):
        for b in range(a, k):
            val, _ = integrate.quad(
                lambda lam: float(grad(lam)[a] * grad(lam)[b]),
                0.0,
                np.pi,
                limit=400,
                epsabs=1e-12,
                epsrel=1e-11,
            )
            info[a, b] = info[b, a] = val
    return info * n / (2.0 * np.pi)
