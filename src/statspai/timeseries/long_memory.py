"""Long memory: Lo's modified rescaled-range test, Reisen's smoothed
log-periodogram regression and the simulation of ARFIMA processes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_choice, check_int
from ._spectral_longmemory import GPHResult

__all__ = [
    "rescaled_range_test",
    "RescaledRangeResult",
    "smoothed_gph",
    "SmoothedGPHResult",
    "arfima_simulate",
]

#: integral of the squared Parzen kernel, the variance factor of a spectral
#: estimate with lag truncation M: var(log f) = 151 / 280 * M / n
_PARZEN_VARIANCE = 151.0 / 280.0


def _regular(y: Any, data: Optional[pd.DataFrame], fn: str, least: int) -> np.ndarray:
    """The series as a float array, without gaps and not constant."""
    x = np.asarray(read_series(y, data, fn=fn)[0], dtype=float)
    if x.size < least:
        raise DataInsufficient(
            f"{fn}: {x.size} observations; at least {least} are needed.",
            recovery_hint="Use a longer series.",
            diagnostics={"n": int(x.size)},
        )
    if not np.isfinite(x).all():
        raise MethodIncompatibility(
            f"{fn}: the series has missing or infinite values.",
            recovery_hint="Fill the gap, or use the longest stretch without one.",
        )
    if np.ptp(x) <= 1e-12 * np.abs(x).max():
        raise DataInsufficient(
            f"{fn}: the series is constant.",
            recovery_hint="A constant has no memory to estimate; check the column.",
        )
    return x


def range_cdf(v: float) -> float:
    """Distribution of the range of a Brownian bridge on the unit interval."""
    if v < 0.2:  # below 1e-40
        return 0.0
    kv2 = (np.arange(1, 101) * v) ** 2
    total = float(np.sum((1.0 - 4.0 * kv2) * np.exp(-2.0 * kv2)))
    return float(np.clip(1.0 + 2.0 * total, 0.0, 1.0))


def range_quantile(prob: float) -> float:
    """Inverse of :func:`range_cdf`."""
    from scipy.optimize import brentq

    return float(brentq(lambda v: range_cdf(v) - prob, 0.2, 10.0, xtol=1e-13))


@dataclass
class RescaledRangeResult(ResultProtocolMixin):
    """Outcome of :func:`rescaled_range_test`.

    Attributes
    ----------
    statistic : float
        ``V = R / (sigma(q) sqrt(n))``.
    pvalue : float
        Two-sided, against long memory of either sign.
    pvalue_persistent : float
        One-sided: a range too wide for short memory (``d > 0``).
    pvalue_antipersistent : float
        One-sided: a range too narrow (``d < 0``).
    critical_values : tuple of float
        Acceptance region of the two-sided test at level ``alpha``.
    reject : bool
    lags : int
        Autocovariances in the long-run variance; 0 is the classical
        statistic of Hurst and Mandelbrot.
    range : float
        Range of the partial sums of the deviations from the mean.
    long_run_sd : float
        ``sigma(q)``.
    nobs : int
    alpha : float

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.rescaled_range_test(np.random.default_rng(0).normal(size=300))
    >>> res.critical_values[0] < res.statistic < res.critical_values[1]
    True
    """

    statistic: float
    pvalue: float = np.nan
    pvalue_persistent: float = np.nan
    pvalue_antipersistent: float = np.nan
    critical_values: Tuple[float, float] = (np.nan, np.nan)
    reject: bool = False
    lags: int = 0
    range: float = np.nan
    long_run_sd: float = np.nan
    nobs: int = 0
    alpha: float = 0.05

    _citation_keys: ClassVar[Tuple[str, ...]] = ("lo1991long",)

    def summary(self) -> str:
        """Plain-text report."""
        low, high = self.critical_values
        kind = "Classical" if self.lags == 0 else "Modified"
        return "\n".join(
            [
                f"{kind} rescaled-range test (H0: short memory)",
                f"  observations         {self.nobs}",
                f"  autocovariances (q)  {self.lags}",
                f"  statistic V          {self.statistic:.4f}",
                f"  {100 * (1 - self.alpha):g}% acceptance      "
                f"[{low:.3f}, {high:.3f}]",
                f"  p, two-sided         {self.pvalue:.4f}",
                f"  p, persistence       {self.pvalue_persistent:.4f}",
                f"  p, antipersistence   {self.pvalue_antipersistent:.4f}",
            ]
        )

    def __repr__(self) -> str:
        return (
            f"RescaledRangeResult(V={self.statistic:.4f}, p={self.pvalue:.4f}, "
            f"lags={self.lags}, n={self.nobs})"
        )


def rescaled_range_test(
    y: Any,
    lags: Union[int, str] = "auto",
    *,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    convention: str = "article",
) -> RescaledRangeResult:
    """Lo's modified rescaled-range (R/S) test for long memory.

    The range of the partial sums of the deviations from the mean, divided
    by the square root of ``n`` times the long-run variance. Under short
    memory it behaves like the range of a Brownian bridge; long memory makes
    it too wide, antipersistence too narrow.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series in time order, or the name of a column of ``data``. It
        should be stationary under the null: returns, not prices.
    lags : int or "auto", default "auto"
        Autocovariances ``q`` in the long-run variance (Bartlett weights).
        ``"auto"`` is Andrews' rule for a first-order autoregression, the
        integer part of ``(3 n / 2)^(1/3) (2 |r| / (1 - r^2))^(2/3)`` with
        ``r`` the first autocorrelation. 0 gives the classical statistic of
        Hurst and Mandelbrot, which takes short-run dependence for long
        memory.
    data : pandas.DataFrame, optional
    alpha : float, default 0.05
        Level of ``reject`` and of ``critical_values``.
    convention : {"article", "stata"}, default "article"
        Sample of the statistic. ``"article"``: all ``n`` observations.
        ``"stata"``: the last ``n - q``, as the Stata command ``lomodrs``
        (see Notes).

    Returns
    -------
    RescaledRangeResult

    Raises
    ------
    DataInsufficient
        Fewer than 10 observations, or a constant series.
    MethodIncompatibility
        Missing values inside the series, or an invalid option.

    Notes
    -----
    The long-run variance uses all ``n`` observations and divides every
    autocovariance by ``n``, as in the article. The Stata command
    ``lomodrs`` centres at the mean of all ``n`` observations but takes the
    range of the partial sums over the last ``n - q`` dates, and the
    covariances over the same dates, each centred at its own mean and
    divided by ``n - q - 1``; it scales by ``sqrt(n - q)``. Its statistic
    therefore differs in short samples, by up to several per cent when the
    partial sums peak in the first ``q`` dates. ``convention="stata"``
    returns that statistic, with ``nobs`` equal to ``n - q``.

    The outcome depends on ``q``: a long window absorbs genuine long memory
    into the variance and the test loses its power
    [@teverovsky1999critical]. Report the statistic for several values of
    ``q``, next to an estimate of the memory parameter (:func:`gph`,
    :func:`smoothed_gph`, :func:`arfima`). A shift in the mean widens the
    range as long memory does.

    Examples
    --------
    >>> import statspai as sp
    >>> x = sp.arfima_simulate(1000, 0.4, seed=1)
    >>> res = sp.rescaled_range_test(x)
    >>> res.pvalue_persistent < 0.05
    True

    References
    ----------
    [@lo1991long], [@andrews1991heteroskedasticity],
    [@teverovsky1999critical]
    """
    fn = "rescaled_range_test"
    x = _regular(y, data, fn, 10)
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"{fn}: alpha={alpha!r} is not between 0 and 1.",
            recovery_hint="Use alpha=0.05.",
        )
    check_choice(convention, "convention", fn, ("article", "stata"))
    n = x.size
    z = x - x.mean()
    if lags == "auto":
        r = float(z[1:] @ z[:-1] / (z @ z))
        rule = (1.5 * n) ** (1 / 3) * (2 * abs(r) / (1 - r * r)) ** (2 / 3)
        q = min(int(rule), n - 1)
    elif isinstance(lags, str):
        raise MethodIncompatibility(
            f"{fn}: lags={lags!r} is neither a number nor 'auto'.",
            recovery_hint="Pass lags='auto' or a non-negative integer.",
        )
    else:
        q = check_int(lags, "lags", fn)
        if q >= n:
            raise MethodIncompatibility(
                f"{fn}: lags={q} with {n} observations.",
                recovery_hint="Use fewer lags than observations.",
            )
    weights = 1.0 - np.arange(1, q + 1) / (q + 1.0)
    path = np.cumsum(z)
    if convention == "article":
        gamma = np.array([z[: n - j] @ z[j:] for j in range(q + 1)]) / n
    else:
        if n - q < 3:
            raise DataInsufficient(
                f"{fn}: convention='stata' leaves {n - q} observations at " f"q={q}.",
                recovery_hint="Use fewer lags.",
            )
        late = z[q:] - z[q:].mean()  # each lag centred at its own mean
        gamma = np.array([late @ z[q - j : n - j] for j in range(q + 1)])
        gamma = gamma / (n - q - 1.0)
        path, n = path[q:], n - q
    lrv = float(gamma[0] + 2.0 * weights @ gamma[1:])
    if not lrv > 0.0:
        raise DataInsufficient(
            f"{fn}: the long-run variance estimate is not positive at q={q}.",
            recovery_hint="Use fewer lags, or convention='article'.",
        )
    sd = float(np.sqrt(lrv))
    width = float(path.max() - path.min())
    stat = float(width / (sd * np.sqrt(n)))
    below = range_cdf(stat)
    p = min(1.0, 2.0 * min(below, 1.0 - below))
    return RescaledRangeResult(
        statistic=stat,
        pvalue=p,
        pvalue_persistent=1.0 - below,
        pvalue_antipersistent=below,
        critical_values=(range_quantile(alpha / 2), range_quantile(1 - alpha / 2)),
        reject=bool(p < alpha),
        lags=q,
        range=width,
        long_run_sd=sd,
        nobs=n,
        alpha=float(alpha),
    )


@dataclass
class SmoothedGPHResult(GPHResult):
    """Estimate of ``d`` from :func:`smoothed_gph`.

    The attributes of :class:`GPHResult` (``d``, ``se_asymptotic``,
    ``se_regression``, ``m``, ``n``, ``bandwidth``, ``table``,
    ``pvalue()``) and

    Attributes
    ----------
    lag : int
        Truncation point of the Parzen lag window.
    beta : float
        The exponent it came from; NaN when ``lag`` was given.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.smoothed_gph(np.random.default_rng(0).normal(size=400))
    >>> res.lag
    219
    """

    lag: int = 0
    beta: float = np.nan

    _citation_keys: ClassVar[Tuple[str, ...]] = ("reisen1994estimation",)

    def summary(self) -> str:
        """Plain-text table."""
        head, *rest = super().summary().split("\n")
        window = f"  Parzen lag window      {self.lag}"
        return "\n".join(["Smoothed log-periodogram regression", window, *rest])


def smoothed_gph(
    y: Any,
    bandwidth: float = 0.5,
    beta: float = 0.9,
    *,
    data: Optional[pd.DataFrame] = None,
    m: Optional[int] = None,
    lag: Optional[int] = None,
) -> SmoothedGPHResult:
    """Memory parameter from the smoothed periodogram (Reisen).

    The regression of Geweke and Porter-Hudak with the periodogram replaced
    by a spectral estimate with a Parzen lag window. The estimate varies
    less than that of :func:`gph` and is pulled towards zero, more so the
    shorter the window.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series in time order, or the name of a column of ``data``.
    bandwidth : float, default 0.5
        ``floor(n ** bandwidth)`` Fourier frequencies enter the regression.
    beta : float, default 0.9
        The lag window is truncated at ``floor(n ** beta)``.
    data : pandas.DataFrame, optional
    m : int, optional
        Number of frequencies, in place of ``bandwidth``.
    lag : int, optional
        Truncation point, in place of ``beta``.

    Returns
    -------
    SmoothedGPHResult

    Raises
    ------
    DataInsufficient
        Fewer than 10 observations, or a constant series.
    MethodIncompatibility
        Missing values inside the series, or an invalid option.

    Notes
    -----
    R ``fracdiff::fdSperio(x, bandw.exp = bandwidth, beta = beta)``: ``d``
    and ``se_asymptotic`` are its ``d`` and ``sd.as``. The asymptotic
    standard error uses the variance ``(151 / 280) lag / n`` of the log of
    the spectral estimate. R's ``sd.reg`` divides the residual sum of
    squares by ``m - 1``; ``se_regression`` divides it by ``m - 2``. The
    smoothed ordinates are correlated across frequencies, so both standard
    errors are too small: prefer :func:`gph` or :func:`arfima` for a test.

    Examples
    --------
    >>> import statspai as sp
    >>> x = sp.arfima_simulate(2000, 0.3, seed=4)
    >>> res = sp.smoothed_gph(x)
    >>> abs(res.d - 0.3) < 0.15
    True

    References
    ----------
    [@reisen1994estimation], [@geweke1983estimation]
    """
    fn = "smoothed_gph"
    x = _regular(y, data, fn, 10)
    n = x.size
    for name, value in (("bandwidth", bandwidth), ("beta", beta)):
        if not 0.0 < float(value) < 1.0:
            raise MethodIncompatibility(
                f"{fn}: {name}={value!r} is not between 0 and 1.",
                recovery_hint=f"Leave {name} at its default.",
            )
    n_freq = int(n**bandwidth) if m is None else check_int(m, "m", fn, 1)
    cut = int(n**beta) if lag is None else check_int(lag, "lag", fn, 1)
    if not 3 <= n_freq <= (n - 1) // 2 or cut >= n:
        raise MethodIncompatibility(
            f"{fn}: {n_freq} frequencies and lag {cut} with {n} observations.",
            recovery_hint="Use 3 to (n - 1) / 2 frequencies and a lag below n.",
            diagnostics={"m": n_freq, "lag": cut, "n": n},
        )
    z = x - x.mean()
    s = np.arange(1, cut + 1)
    gamma = np.array([z[: n - j] @ z[j:] for j in range(cut + 1)]) / n
    u = s / cut
    window = np.where(u <= 0.5, 1 - 6 * u**2 * (1 - u), 2 * (1 - u) ** 3)
    lam = 2.0 * np.pi * np.arange(1, n_freq + 1) / n
    f = (gamma[0] + 2.0 * np.cos(np.outer(lam, s)) @ (window * gamma[1:])) / (2 * np.pi)
    # the Parzen window has a non-negative transform, so f > 0
    reg = np.log(4.0 * np.sin(lam / 2.0) ** 2)
    dev = reg - reg.mean()
    sxx = float(dev @ dev)
    logf = np.log(f)
    slope = float(dev @ logf) / sxx
    e = logf - logf.mean() - slope * dev
    return SmoothedGPHResult(
        d=-slope,
        se_asymptotic=float(np.sqrt(_PARZEN_VARIANCE * cut / n / sxx)),
        se_regression=float(np.sqrt(e @ e / (n_freq - 2) / sxx)),
        m=n_freq,
        n=n,
        bandwidth=float(bandwidth) if m is None else float(np.log(n_freq) / np.log(n)),
        table=pd.DataFrame(
            {
                "freq": lam / (2 * np.pi),
                "lambda": lam,
                "log_periodogram": logf,
                "regressor": reg,
            }
        ),
        lag=cut,
        beta=float(beta) if lag is None else np.nan,
    )


def circulant_eigenvalues(gamma: np.ndarray) -> np.ndarray:
    """Eigenvalues of the circulant matrix with first row ``gamma_0 ..
    gamma_N, gamma_{N-1} .. gamma_1``."""
    out: np.ndarray = np.fft.fft(np.r_[gamma, gamma[-2:0:-1]]).real
    return out


def circulant_draw(
    eig: np.ndarray, a: np.ndarray, b: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Two independent series of length ``n`` from the standard normal
    ``a`` and ``b`` (last axis of the length of ``eig``)."""
    w = np.fft.fft(np.sqrt(eig / eig.size) * (a + 1j * b), axis=-1)
    return w.real[..., :n], w.imag[..., :n]


def innovations_to_series(gamma: np.ndarray, e: np.ndarray) -> np.ndarray:
    """``L e`` with ``L`` the Cholesky factor of the Toeplitz matrix of
    ``gamma``, by the Durbin-Levinson recursion; ``e`` is ``n x r``."""
    n = e.shape[0]
    x = np.empty_like(e)
    phi = np.empty(0)
    v = float(gamma[0])
    x[0] = np.sqrt(v) * e[0]
    for t in range(1, n):
        last = (gamma[t] - phi @ gamma[t - 1 : 0 : -1]) / v
        phi = np.r_[phi - last * phi[::-1], last]
        v *= 1.0 - last * last
        x[t] = phi @ x[t - 1 :: -1] + np.sqrt(v) * e[t]
    return x


def arfima_simulate(
    n: int,
    d: float = 0.0,
    *,
    ar: Union[float, Sequence[float]] = (),
    ma: Union[float, Sequence[float]] = (),
    mean: float = 0.0,
    sigma: float = 1.0,
    n_series: int = 1,
    innovations: Optional[Any] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate a stationary ARFIMA(p, d, q) process exactly.

    ``phi(B) (1 - B)^d (y_t - mean) = theta(B) e_t``. The draws have the
    autocovariances of the process from the first observation on: nothing
    is truncated and there is no burn-in.

    Parameters
    ----------
    n : int
        Length of each series.
    d : float, default 0
        Memory parameter, between -0.5 and 0.5. For an integrated series
        (``d`` from 0.5 to 1.5) simulate ``d - 1`` and cumulate.
    ar, ma : float or sequence of float, optional
        ``phi(B) = 1 - ar_1 B - ...`` and ``theta(B) = 1 + ma_1 B + ...``,
        the signs of :func:`arfima` and Stata (R's ``fracdiff.sim`` has the
        opposite sign for ``ma``).
    mean : float, default 0
    sigma : float, default 1
        Standard deviation of the innovations.
    n_series : int, default 1
    innovations : array of shape (n,) or (n, n_series), optional
        Standardised shocks (mean 0, variance 1) to use in place of normal
        draws, from any distribution. The series is then built one
        observation at a time from the best linear predictor and the shock
        scaled by the prediction standard deviation, which takes ``n^2``
        operations.
    seed : int, optional

    Returns
    -------
    numpy.ndarray
        Shape ``(n,)``, or ``(n, n_series)`` when ``n_series > 1``.

    Raises
    ------
    MethodIncompatibility
        ``d`` outside (-0.5, 0.5), an autoregression that is not
        stationary, or an invalid option.

    Notes
    -----
    Normal series come from the circulant embedding of Davies and Harte in
    ``n log n`` operations. When the embedding has a negative eigenvalue it
    is widened, and after that the recursion above is used. Without ``ar``
    and ``ma`` the recursion gives the series of R
    ``fracdiff::fracdiff.sim(n, d = d, innov = e)``; with them R starts from
    a burn-in and the two differ by a transient.

    Examples
    --------
    >>> import statspai as sp
    >>> x = sp.arfima_simulate(500, 0.3, ar=0.5, seed=0)
    >>> x.shape
    (500,)

    References
    ----------
    [@hosking1981fractional], [@davies1987tests],
    [@craigmile2003simulating]
    """
    from .arfima import arfima_acvf

    fn = "arfima_simulate"
    n = check_int(n, "n", fn, 1)
    n_series = check_int(n_series, "n_series", fn, 1)
    phi = np.atleast_1d(np.asarray(ar, dtype=float)).ravel()
    theta = np.atleast_1d(np.asarray(ma, dtype=float)).ravel()
    if not (np.isfinite(phi).all() and np.isfinite(theta).all()):
        raise MethodIncompatibility(
            f"{fn}: ar or ma has a value that is not finite.",
            recovery_hint="Pass numbers.",
        )
    if not -0.5 < d < 0.5:
        raise MethodIncompatibility(
            f"{fn}: d={d!r} is not between -0.5 and 0.5; the process is not "
            "stationary and invertible.",
            recovery_hint="Simulate d - 1 and take np.cumsum of the series.",
            diagnostics={"d": float(d)},
        )
    if phi.any() and np.abs(np.roots(np.r_[1.0, -phi])).max() >= 1.0 - 1e-8:
        raise MethodIncompatibility(
            f"{fn}: the autoregression ar={phi.tolist()} is not stationary.",
            recovery_hint="All roots of 1 - ar_1 z - ... must lie outside the "
            "unit circle; put an integer order of integration in np.cumsum.",
        )
    if not (np.isfinite(sigma) and sigma > 0 and np.isfinite(mean)):
        raise MethodIncompatibility(
            f"{fn}: sigma={sigma!r}, mean={mean!r}.",
            recovery_hint="sigma must be positive and mean finite.",
        )
    if innovations is not None:
        e = np.asarray(innovations, dtype=float)
        if e.ndim == 1:
            e = e[:, None]
        if e.shape != (n, n_series) or not np.isfinite(e).all():
            raise MethodIncompatibility(
                f"{fn}: innovations has shape {np.shape(innovations)}; "
                f"({n}, {n_series}) finite values are needed.",
                recovery_hint="Pass one standardised shock per observation.",
            )
        out = innovations_to_series(arfima_acvf(phi, theta, float(d), n), e)
    else:
        rng = np.random.default_rng(seed)
        out = _gaussian(phi, theta, float(d), n, n_series, rng)
    out = mean + sigma * out
    return out[:, 0] if n_series == 1 else out


def _gaussian(
    phi: np.ndarray,
    theta: np.ndarray,
    d: float,
    n: int,
    n_series: int,
    rng: np.random.Generator,
) -> np.ndarray:
    from .arfima import arfima_acvf

    half = 1 << max(int(np.ceil(np.log2(max(n, 2)))), 3)
    for _ in range(4):
        eig = circulant_eigenvalues(arfima_acvf(phi, theta, d, half + 1))
        if eig.min() >= -1e-12 * eig.max():
            eig = np.maximum(eig, 0.0)
            pairs = (n_series + 1) // 2
            z = rng.standard_normal((2, pairs, eig.size))
            one, two = circulant_draw(eig, z[0], z[1], n)
            both = np.empty((2 * pairs, n))
            both[::2], both[1::2] = one, two
            return both[:n_series].T
        half *= 2
    gamma = arfima_acvf(phi, theta, d, n)
    return innovations_to_series(gamma, rng.standard_normal((n, n_series)))
