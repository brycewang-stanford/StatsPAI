"""Linear filters designed in the frequency domain: ``sp.lagged_regression``
(the lag coefficients between two series from their cross-spectrum) and
``sp.extract_signal`` (a symmetric filter with a prescribed frequency
response). The methods are those of Shumway and Stoffer (2017, chapter 4),
which their R package astsa provides as ``LagReg`` and ``SigExtract``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_choice, check_int
from .spectral import (
    _circular_smooth,
    _daniell_kernel,
    _next_fast_length,
    _taper_detrend,
)

__all__ = [
    "lagged_regression",
    "LaggedRegressionResult",
    "extract_signal",
    "SignalExtractionResult",
]


def _even(value: Any, fn: str) -> int:
    m = check_int(value, "n_terms", fn, 4)
    if m % 2:
        raise MethodIncompatibility(
            f"{fn}: n_terms must be even, got {m}.",
            recovery_hint=f"n_terms={m + 1}",
        )
    return m


@dataclass
class LaggedRegressionResult(ResultProtocolMixin):
    """Outcome of :func:`lagged_regression`.

    Attributes
    ----------
    coefficients : pandas.Series
        ``b_s`` by lag ``s``: the weight of ``x[t - s]`` in ``y[t]``; negative
        lags are leads of ``x``.
    used : list of int
        Lags in the fitted equation.
    intercept : float
    fitted, residuals : pandas.Series
        Of that equation; missing where a lag or lead falls outside the sample.
    mse : float
        Mean squared residual.
    r2 : float
        ``1 - mse / variance of y`` over the fitted periods.
    model_info : dict
        Settings, and ``gain``: the estimated frequency response at the
        frequencies ``k / n_terms``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=400)
    >>> y = 2 * np.r_[np.zeros(3), x[:-3]] + rng.normal(size=400)
    >>> sp.lagged_regression(y, x, n_terms=16, threshold=0.5).used
    [3]
    """

    coefficients: pd.Series
    used: list
    intercept: float
    fitted: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    mse: float = np.nan
    r2: float = np.nan
    n: int = 0
    names: Tuple[str, str] = ("y", "x")
    model_info: Dict[str, Any] = field(default_factory=dict, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("shumway2017time",)

    def summary(self) -> str:
        """The fitted equation."""
        y, x = self.names
        lines = [
            f"Lagged regression of {y} on {x} from the cross-spectrum "
            f"(n = {self.n}, {self.model_info['n_terms']} terms, spans "
            f"{self.model_info['spans']})",
            f"{'lag':>6s}{'coef':>14s}",
        ]
        lines += [f"{s:6d}{self.coefficients[s]:14.6g}" for s in self.used]
        lines.append(f"{'const':>6s}{self.intercept:14.6g}")
        lines.append(f"MSE {self.mse:.6g}   R2 {self.r2:.4f}")
        return "\n".join(lines)

    def plot(self, ax: Any = None) -> Any:
        """The coefficients by lag."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        b = self.coefficients
        shown = b.index.isin(self.used)
        ax.vlines(b.index, 0.0, b, color=np.where(shown, "C0", "0.7"))
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.set_xlabel("lag (negative: lead)")
        ax.set_ylabel("coefficient")
        return ax


def lagged_regression(
    y: Any,
    x: Any,
    *,
    data: Optional[pd.DataFrame] = None,
    spans: Union[int, Sequence[int]] = (3, 3),
    n_terms: int = 40,
    threshold: float = 0.0,
    lags: str = "past",
    ends: str = "interpolate",
    detrend: str = "linear",
    taper: float = 0.0,
) -> LaggedRegressionResult:
    """Estimate ``y[t] = a + sum_s b_s x[t - s] + v[t]`` from the cross-spectrum.

    The ratio of the cross-spectrum to the spectrum of ``x`` is the frequency
    response of the filter that takes ``x`` into ``y``; its inverse Fourier
    transform gives the lag coefficients. Each coefficient is estimated
    without choosing the others, leads of ``x`` included, so the method shows
    which lags matter before a model is written down; it needs no model for
    the noise ``v``.

    Parameters
    ----------
    y, x : array, pandas.Series or str
        Output and input series of equal length, or columns of ``data``.
    data : pandas.DataFrame, optional
    spans : int or sequence of int, default (3, 3)
        Widths of the Daniell smoothers of the spectra (R's ``spans``). Wider
        spans steady the coefficients and blur sharp features of the response.
    n_terms : int, default 40
        Number of frequencies ``M`` (even) in the inverse transform; lags up
        to ``M / 2 - 1`` either way are returned.
    threshold : float, default 0
        Coefficients not above it in absolute value stay out of the fitted
        equation.
    lags : {"past", "future", "both"}, default "past"
        Which side enters the fitted equation: lags ``s >= 0``, leads
        ``s <= 0``, or all.
    ends : {"interpolate", "astsa"}, default "interpolate"
        The response at frequency 0, where detrended series carry no
        information: from the neighbouring frequencies, or left out of the
        transform as ``astsa::LagReg`` does. Leaving it out sets the
        long-run response to zero and moves every coefficient down by about
        ``sum(b) / n_terms``. ``"astsa"`` also counts frequency 1/2 twice
        and takes ``k / n_terms`` to the Fourier frequency below it, as that
        function does.
    detrend : {"linear", "mean", "none"}, default "linear"
        Removed from each series before the transform.
    taper : float, default 0
        Share of a split cosine bell taper at each end.

    Returns
    -------
    LaggedRegressionResult
        ``.coefficients``, ``.fitted``, ``.mse``, ``.plot()``.

    Notes
    -----
    With ``ends="astsa"`` the coefficients and the intercept are those of
    ``astsa::LagReg``. Version 2.5 of that function, given ``ts`` objects,
    compares the output of each period with the prediction for the period
    before, so its mean squared error is too large; ``mse`` here is not. The
    estimate has no simple standard errors; for inference fit the chosen lags
    with :func:`statspai.arimax`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(size=500)
    >>> y = 1.5 * np.r_[0, x[:-1]] - np.r_[0, 0, x[:-2]] + rng.normal(size=500)
    >>> res = sp.lagged_regression(y, x, n_terms=20, spans=9, threshold=0.3)
    >>> res.used
    [1, 2]

    References
    ----------
    [@shumway2017time]
    """
    fn = "lagged_regression"
    ya, index, y_name = read_series(y, data, fn=fn, allow_missing=False)
    if data is not None and isinstance(x, str):
        if x not in data.columns:
            raise ColumnNotFound(
                f"{fn}: column {x!r} is not in data.",
                recovery_hint=f"Columns: {list(data.columns)[:20]}.",
            )
        both = data[[y, x]].to_numpy(dtype=float)
        if not np.isfinite(both).all():
            raise MethodIncompatibility(
                f"{fn}: the two columns must be complete.",
                recovery_hint="Drop the periods where either is missing.",
            )
        xa, x_name = both[:, 1], x
    else:
        xa, _, x_name = read_series(x, None, fn=fn)
    if ya.size != xa.size:
        raise MethodIncompatibility(
            f"{fn}: y has {ya.size} observations, x {xa.size}.",
            recovery_hint="The series must cover the same periods.",
        )
    check_choice(lags, "lags", fn, ("past", "future", "both"))
    check_choice(ends, "ends", fn, ("interpolate", "astsa"))
    check_choice(detrend, "detrend", fn, ("linear", "mean", "none"))
    if not 0.0 <= taper <= 0.5:
        raise MethodIncompatibility(
            f"{fn}: taper={taper} is not between 0 and 0.5.",
            recovery_hint="taper is the share tapered at each end.",
        )
    m = _even(n_terms, fn)
    n = ya.size
    if n < 2 * m:
        raise DataInsufficient(
            f"{fn}: {n} observations for n_terms={m}; at least {2 * m} are needed.",
            recovery_hint="Fewer terms: lags up to n_terms / 2 - 1 are estimated.",
        )
    raw = [spans] if np.isscalar(spans) else list(spans)  # type: ignore[arg-type]
    widths = tuple(check_int(s, "spans", fn, 1) for s in raw)
    kern = _daniell_kernel(widths, "modified.daniell")
    # the frequencies k / M are Fourier frequencies of a multiple of M
    size = m * -(-n // m) if ends == "interpolate" else _next_fast_length(n)
    if kern.size < 3 or kern.size > size // 2:
        raise MethodIncompatibility(
            f"{fn}: spans={spans!r} must smooth over 3 or more ordinates, and over "
            "fewer than half of them.",
            recovery_hint="spans=(3, 3), or wider for a smoother response.",
        )
    dx = np.fft.fft(_taper_detrend(xa, taper, detrend, fn), size)
    dy = np.fft.fft(_taper_detrend(ya, taper, detrend, fn), size)
    fxx, fyx = np.abs(dx) ** 2, dy * np.conj(dx)
    for arr in (fxx, fyx):  # frequency zero carries nothing after detrending
        arr[0] = 0.5 * (arr[1] + arr[-1]).real
    fxx = _circular_smooth(fxx, kern)
    fyx = _circular_smooth(fyx.real, kern) + 1j * _circular_smooth(fyx.imag, kern)
    if not float(fxx.min()) > 1e-14 * float(fxx.max()):
        raise DataInsufficient(
            f"{fn}: the spectrum of {x_name!r} is zero at some frequency, where "
            "the response is not identified.",
            recovery_hint="Check that x varies; widen spans.",
        )
    at = np.arange(m // 2 + 1) * size // m
    half = fyx[at] / fxx[at]
    gain = np.r_[half, np.conj(half[1:-1][::-1])]
    if ends == "astsa":
        gain[0] = 0.0
        gain[m // 2] *= 2.0
    top = m // 2 - 1
    s = np.arange(-top, top + 1)
    waves = np.exp(2j * np.pi * np.outer(s, np.arange(m)) / m)
    b = (waves @ gain).real / m

    side = {"past": s >= 0, "future": s <= 0, "both": s == s}[lags]
    used = s[side & (np.abs(b) > threshold)]
    if not used.size:
        raise MethodIncompatibility(
            f"{fn}: no coefficient exceeds threshold={threshold}.",
            recovery_hint=f"The largest is {np.abs(b[side]).max():.4g}.",
        )
    weight = b[used + top]
    # the means of the whole series, as astsa has it
    const = float(ya.mean() - weight.sum() * xa.mean())
    fitted = np.full(n, np.nan)
    lo, hi = max(int(used.max()), 0), n + min(int(used.min()), 0)
    t = np.arange(lo, hi)
    fitted[lo:hi] = const + sum(w * xa[t - k] for k, w in zip(used, weight))
    resid = ya - fitted
    mse = float(np.mean(resid[lo:hi] ** 2))
    idx = index if index is not None else pd.RangeIndex(n)
    return LaggedRegressionResult(
        coefficients=pd.Series(b, index=pd.Index(s, name="lag")),
        used=[int(k) for k in used],
        intercept=const,
        fitted=pd.Series(fitted, index=idx),
        residuals=pd.Series(resid, index=idx),
        mse=mse,
        r2=1.0 - mse / float(np.var(ya[lo:hi])),
        n=n,
        names=(str(y_name), str(x_name)),
        model_info={
            "n_terms": m,
            "spans": widths,
            "ends": ends,
            "gain": pd.Series(gain, index=np.arange(m) / m),
        },
    )


@dataclass
class SignalExtractionResult(ResultProtocolMixin):
    """Outcome of :func:`extract_signal`.

    Attributes
    ----------
    signal : pandas.Series
        The filtered series; missing for ``n_terms / 2 - 1`` periods at each
        end.
    weights : pandas.Series
        Filter coefficients by lag, symmetric.
    response : pandas.DataFrame
        By frequency: ``desired`` and ``attained`` frequency response.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.random.default_rng(0).normal(size=200)
    >>> res = sp.extract_signal(y, band=(0, 0.1), n_terms=20)
    >>> len(res.weights)
    19
    """

    signal: pd.Series
    weights: pd.Series = field(repr=False)
    response: pd.DataFrame = field(repr=False)
    n_terms: int = 0

    _citation_keys: ClassVar[Tuple[str, ...]] = ("shumway2017time",)

    def summary(self) -> str:
        """Plain-text description."""
        r = self.response
        keep = r["desired"] > 0.5
        inside = float(r.loc[keep, "attained"].mean()) if keep.any() else np.nan
        outside = float(r.loc[~keep, "attained"].abs().mean()) if (~keep).any() else 0
        return "\n".join(
            [
                f"Signal extraction: symmetric filter of {len(self.weights)} terms",
                f"  sum of the weights (response at 0)  {self.weights.sum():.4f}",
                f"  mean response where 1 was desired   {inside:.4f}",
                f"  mean |response| elsewhere           {outside:.4f}",
            ]
        )

    def plot(self, ax: Any = None) -> Any:
        """Desired and attained frequency response."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(self.response.index, self.response["desired"], "0.6", label="desired")
        ax.plot(self.response.index, self.response["attained"], "C0", label="attained")
        ax.set_xlabel("frequency")
        ax.set_ylabel("response")
        ax.legend()
        return ax


def extract_signal(
    y: Any,
    band: Union[Tuple[float, float], Callable[[np.ndarray], Any]] = (0.0, 0.05),
    *,
    data: Optional[pd.DataFrame] = None,
    n_terms: int = 50,
    taper: bool = True,
    keep_zero: bool = True,
    frequency: float = 1.0,
) -> SignalExtractionResult:
    """Filter a series so as to keep chosen frequencies.

    Builds the symmetric moving average of ``n_terms - 1`` terms whose frequency
    response is closest to the one asked for at the frequencies ``k /
    n_terms``, tapered to damp the ripples that cutting the filter off
    causes, and applies it.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series, or the name of a column of ``data``.
    band : tuple or callable, default (0, 0.05)
        Frequencies to keep, ``(low, high)`` in cycles per observation (times
        ``frequency``); or a function of the frequency giving the desired
        response, for instance the optimal (Wiener) filter ``f_s / (f_s +
        f_n)`` of a signal with spectrum ``f_s`` in noise with spectrum
        ``f_n``.
    data : pandas.DataFrame, optional
    n_terms : int, default 50
        Even number ``M`` of frequencies; the filter uses ``M / 2 - 1``
        observations on either side. A band edge is resolved to about
        ``1 / M``.
    taper : bool, default True
        Multiply the weights by a cosine bell.
    keep_zero : bool, default True
        Give frequency zero the desired response. ``False`` leaves it out, as
        ``astsa::SigExtract`` does: the filter then shrinks the level and the
        slowest movements of the series.
    frequency : float, default 1
        Observations per unit of time, e.g. 12 to state the band in cycles
        per year for monthly data.

    Returns
    -------
    SignalExtractionResult
        ``.signal``, ``.weights``, ``.response``.

    Notes
    -----
    With ``keep_zero=False`` the weights and the filtered series equal those of
    ``astsa::SigExtract``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> t = np.arange(240)
    >>> y = np.sin(2 * np.pi * t / 60) + np.cos(2 * np.pi * t / 6)
    >>> slow = sp.extract_signal(y, band=(0, 0.06), n_terms=60).signal
    >>> bool(np.nanmax(np.abs(slow - np.sin(2 * np.pi * t / 60))) < 0.05)
    True

    References
    ----------
    [@shumway2017time]
    """
    fn = "extract_signal"
    ya, index, name = read_series(y, data, fn=fn)
    m = _even(n_terms, fn)
    if ya.size < m:
        raise DataInsufficient(
            f"{fn}: {ya.size} observations for a filter of {m - 1} terms.",
            recovery_hint=f"n_terms below {ya.size}.",
        )
    if not (np.isfinite(frequency) and frequency > 0):
        raise MethodIncompatibility(
            f"{fn}: frequency={frequency!r} is not a positive number.",
            recovery_hint="12 for monthly data in years.",
        )
    grid = np.arange(m // 2 + 1) / m
    if callable(band):
        wanted: Callable[[np.ndarray], Any] = band
    else:
        try:
            low, high = (float(v) for v in band)
        except (TypeError, ValueError):
            low, high = 1.0, 0.0
        if not 0.0 <= low < high <= 0.5 * frequency + 1e-12:
            raise MethodIncompatibility(
                f"{fn}: band={band!r} must be (low, high) with 0 <= low < high <= "
                f"{0.5 * frequency:g}.",
                recovery_hint="Frequencies in cycles per unit of time.",
            )

        def wanted(f: np.ndarray) -> Any:
            return (f >= low - 1e-12) & (f <= high + 1e-12)

    desired = np.asarray(wanted(grid * frequency), dtype=float)
    if desired.shape != grid.shape or not np.isfinite(desired).all():
        raise MethodIncompatibility(
            f"{fn}: the desired response must be finite at every frequency.",
            recovery_hint="A function of an array of frequencies, returning as "
            "many values.",
        )
    if not keep_zero:
        desired[0] = 0.0
    if not np.any(desired):
        raise MethodIncompatibility(
            f"{fn}: no frequency k / {m} lies in the band.",
            recovery_hint="Raise n_terms or widen the band.",
        )
    top = m // 2 - 1
    s = np.arange(-top, top + 1)
    full = np.r_[desired, desired[1:-1][::-1]]
    a = np.cos(2 * np.pi * np.outer(s, np.arange(m)) / m) @ full / m
    if taper:
        a = a * 0.5 * (1.0 + np.cos(2 * np.pi * s / (m - 1)))
    out = np.full(ya.size, np.nan)
    out[top : ya.size - top] = np.convolve(ya, a, mode="valid")
    fine = np.arange(0, 251) / 500.0
    attained = np.cos(2 * np.pi * np.outer(fine, s)) @ a
    idx = index if index is not None else pd.RangeIndex(ya.size)
    return SignalExtractionResult(
        signal=pd.Series(out, index=idx, name=name),
        weights=pd.Series(a, index=pd.Index(s, name="lag")),
        response=pd.DataFrame(
            {
                "desired": np.asarray(wanted(fine * frequency), dtype=float),
                "attained": attained,
            },
            index=pd.Index(fine * frequency, name="frequency"),
        ),
        n_terms=m,
    )
