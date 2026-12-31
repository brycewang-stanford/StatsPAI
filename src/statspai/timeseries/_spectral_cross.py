"""Cross-spectrum of two series: smoothed co- and quadrature spectra,
squared coherence and phase (R ``spec.pgram`` / ``spectrum`` on a
two-column series, astsa ``mvspec``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .spectral import (
    _circular_smooth,
    _daniell_kernel,
    _next_fast_length,
    _normalise_kernel,
    _series,
    _taper_detrend,
)

__all__ = ["cross_spectrum", "CrossSpectrumResult"]


@dataclass
class CrossSpectrumResult(ResultProtocolMixin):
    """Smoothed cross-spectrum returned by :func:`statspai.cross_spectrum`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per frequency: ``freq`` (cycles per observation, or per
        unit of time with ``frequency=``), ``spec_x``, ``spec_y`` (the two
        smoothed spectra), ``cospectrum`` and ``quadrature`` (real part and
        minus the imaginary part of the cross-spectrum ``f_xy``),
        ``coherence`` (squared coherence ``|f_xy|^2 / (f_x f_y)``) and
        ``phase`` (``arg f_xy``, radians), plus ``coh_lower`` /
        ``coh_upper`` and ``phase_lower`` / ``phase_upper``, pointwise
        intervals for the squared coherence and the phase.
    df : float
        Equivalent degrees of freedom of each smoothed ordinate.
    bandwidth : float
        Equivalent bandwidth of the kernel.
    n : int
        Observations used.
    names : tuple of str
        Names of the two series.
    settings : dict

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=200)
    >>> y = np.r_[0.0, x[:-1]] + 0.3 * rng.normal(size=200)
    >>> res = sp.cross_spectrum(x, y, spans=9, kernel="daniell")
    >>> bool(res.table["coherence"].mean() > 0.6)
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("brockwell1991time",)

    table: pd.DataFrame
    df: float
    bandwidth: float
    n: int
    names: Tuple[str, str]
    settings: Dict[str, Any] = field(default_factory=dict)

    def coherence_threshold(
        self, alpha: float = 0.001, L: Optional[float] = None
    ) -> float:
        """Squared coherence above which zero coherence is rejected.

        ``F / (L - 1 + F)`` with ``F`` the upper ``alpha`` quantile of
        ``F(2, df - 2)`` (Shumway and Stoffer's test, their Example 4.25
        in the 4th edition, 7.13 in *Time Series: A Data Analysis
        Approach Using R*).

        Parameters
        ----------
        alpha : float, default 0.001
            Level of the pointwise test.
        L : float, optional
            Number of averaged ordinates in the denominator. Default
            ``df / 2``, the equivalent number. Shumway and Stoffer use the
            kernel span: ``L = 19`` for ``kernel("daniell", 9)``
            (``spans=19, kernel="daniell"`` here), their ``C = F / (18 +
            F)``. The two agree without padding or tapering; with
            ``fast=True`` the series is padded (453 to 480 for SOI and
            Recruitment) and ``df = 2 L n / n_pad`` is smaller, so
            ``df / 2 = 17.93`` gives 0.3350 and ``L=19`` the book's 0.3215.
            ``df - 2`` in the ``F`` quantile is unchanged either way.

            .. versionadded:: 1.50

        Returns
        -------
        float
        """
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"cross_spectrum coherence_threshold: alpha={alpha} is not "
                "between 0 and 1.",
                recovery_hint="Pass e.g. alpha=0.001.",
            )
        if self.df <= 2.0:
            raise DataInsufficient(
                "cross_spectrum coherence_threshold: the test needs more than "
                f"2 degrees of freedom; the smoother gives {self.df:.3g}.",
                recovery_hint="Smooth with wider spans.",
            )
        if L is None:
            n_avg = self.df / 2.0
        else:
            if isinstance(L, bool) or not np.isfinite(L) or L <= 1.0:
                raise MethodIncompatibility(
                    f"cross_spectrum coherence_threshold: L={L!r} must be a "
                    "number of averaged ordinates above 1.",
                    recovery_hint="Pass the kernel span, e.g. L=19 for "
                    "spans=19, kernel='daniell'.",
                )
            n_avg = float(L)
        f = float(stats.f.ppf(1.0 - alpha, 2.0, self.df - 2.0))
        return f / (n_avg - 1.0 + f)

    def summary(self) -> str:
        """Plain-text description."""
        tab = self.table
        peak = tab.loc[tab["coherence"].idxmax()]
        return "\n".join(
            [
                f"Cross-spectrum of {self.names[0]} and {self.names[1]}",
                f"  observations            {self.n}",
                f"  frequencies             {len(tab)}",
                f"  kernel                  {self.settings.get('kernel')} "
                f"{self.settings.get('spans')}",
                f"  equivalent df           {self.df:.4f}",
                f"  bandwidth               {self.bandwidth:.6g}",
                f"  largest coherence       {float(peak['coherence']):.4f} at "
                f"frequency {float(peak['freq']):.5g}",
            ]
        )

    def plot(self, ax: Any = None, what: str = "coherence") -> Any:
        """Plot the squared coherence (``what='coherence'``) or the phase.

        Parameters
        ----------
        ax : matplotlib Axes, optional
        what : {'coherence', 'phase'}, default 'coherence'
        """
        import matplotlib.pyplot as plt

        if what not in ("coherence", "phase"):
            raise MethodIncompatibility(
                f"cross_spectrum plot: what={what!r} is not 'coherence' or " "'phase'.",
                recovery_hint="Choose one of the two.",
            )
        if ax is None:
            _, ax = plt.subplots()
        tab = self.table
        ax.plot(tab["freq"], tab[what], color="C0", lw=1.2)
        if what == "coherence":
            ax.fill_between(
                tab["freq"], tab["coh_lower"], tab["coh_upper"], color="C0", alpha=0.15
            )
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("squared coherence")
        else:
            ax.fill_between(
                tab["freq"],
                tab["phase_lower"],
                tab["phase_upper"],
                color="C0",
                alpha=0.15,
            )
            ax.set_ylabel("phase (radians)")
        ax.set_xlabel("frequency")
        return ax


def _as_pair(
    data: Any, x: Any, y: Any
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, str]]:
    if isinstance(data, pd.DataFrame):
        if not (isinstance(x, str) and isinstance(y, str)):
            raise MethodIncompatibility(
                "sp.cross_spectrum: with a DataFrame, x and y must name two of "
                "its columns.",
                recovery_hint="sp.cross_spectrum(df, 'soi', 'rec').",
            )
        return (
            _series(data, x, "cross_spectrum"),
            _series(data, y, "cross_spectrum"),
            (x, y),
        )
    if x is None:
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise MethodIncompatibility(
                "sp.cross_spectrum: pass two series (x and y), a two-column "
                "array, or a DataFrame with two column names.",
                recovery_hint="sp.cross_spectrum(x, y, spans=9).",
            )
        return (
            _series(arr[:, 0], None, "cross_spectrum"),
            _series(arr[:, 1], None, "cross_spectrum"),
            ("x", "y"),
        )
    if y is not None:
        raise MethodIncompatibility(
            "sp.cross_spectrum: x and y name columns only when data is a " "DataFrame.",
            recovery_hint="sp.cross_spectrum(x_array, y_array).",
        )
    # positional form cross_spectrum(first, second)
    names = (
        str(getattr(data, "name", None) or "x"),
        str(getattr(x, "name", None) or "y"),
    )
    return (
        _series(data, None, "cross_spectrum"),
        _series(x, None, "cross_spectrum"),
        names,
    )


def cross_spectrum(
    data: Any,
    x: Any = None,
    y: Optional[str] = None,
    *,
    spans: Union[int, Sequence[int]] = 3,
    kernel: str = "modified.daniell",
    taper: float = 0.1,
    detrend: str = "linear",
    pad: float = 0.0,
    fast: bool = False,
    alpha: float = 0.05,
    frequency: float = 1.0,
) -> CrossSpectrumResult:
    """Smoothed cross-spectrum, squared coherence and phase of two series.

    The periodograms and the cross-periodogram ``d_x(f) conj(d_y(f)) / n``
    of the detrended, tapered series are smoothed with the same Daniell
    kernel. R ``spec.pgram(cbind(x, y), ...)`` and ``spectrum``, astsa
    ``mvspec(cbind(x, y), ...)``.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The first series; or a two-column array; or a DataFrame whose
        columns ``x`` and ``y`` name the two series.
    x : array-like or str, optional
        The second series, or with a DataFrame the first column name.
    y : str, optional
        With a DataFrame, the second column name.
    spans : int or sequence of int, default 3
        Kernel widths; a span ``s`` has half-width ``m = s // 2``. R
        ``kernel("daniell", 9)`` is ``spans=19, kernel="daniell"``. The
        squared coherence of an unsmoothed periodogram is identically 1,
        so a span of at least 3 is required.
    kernel : {'modified.daniell', 'daniell'}, default 'modified.daniell'
        ``'daniell'``: equal weights; ``'modified.daniell'``: the two
        outermost weights halved (R ``spans=``).
    taper : float, default 0.1
        Split cosine bell share at each end, as :func:`statspai.periodogram`.
    detrend : {'linear', 'mean', 'none'}, default 'linear'
        Removed from each series before the transform.
    pad : float, default 0
        Zeros appended, as a share of the length.
    fast : bool, default False
        Pad to a length with prime factors 2, 3 and 5 (R's default).
    alpha : float, default 0.05
        ``coh_lower`` / ``coh_upper`` form a pointwise ``1 - alpha``
        interval for the squared coherence (Fisher's z on the coherence,
        variance ``1 / df``, as R's ``plot.spec.coherency``).
        ``phase_lower`` / ``phase_upper``: the same for the phase.
    frequency : float, default 1
        Observations per unit of time: frequencies are multiplied by it and
        spectra divided by it, as :func:`statspai.periodogram`.

    Returns
    -------
    CrossSpectrumResult
        ``.table``, ``.df``, ``.bandwidth``, ``.coherence_threshold(alpha)``,
        ``.summary()``, ``.plot()``.

    Notes
    -----
    Squared coherence ``|f_xy|^2 / (f_x f_y)`` lies in ``[0, 1]`` and
    measures how much of ``y``'s variation at a frequency is a linear,
    time-invariant filter of ``x``. The phase ``arg f_xy`` is in radians,
    with R's sign: for ``y_t = x_{t-k}`` the phase is ``2 pi f k``. The
    interval is ``tanh(atanh(c) -/+ z / sqrt(df))`` squared, ``c`` the
    coherence, clipped at zero. The interval of the phase is ``phase -/+
    arcsin(t * sqrt(g (1 / C - 1) / (2 (1 - g))))`` with ``C`` the squared
    coherence, ``g = 2 / df`` and ``t`` the ``1 - alpha / 2`` quantile of
    Student's t with ``df - 2`` degrees of freedom; where the argument is
    above 1 the data do not restrict the phase and the limits are ``phase
    -/+ pi``. R's ``plot(spec, plot.type = "phase", ci = 0.95)`` puts the
    0.95 quantile there, not the 0.975 one: its band is ``alpha=0.10`` here.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> x = rng.normal(size=256)
    >>> y = np.r_[np.zeros(2), x[:-2]] + rng.normal(size=256)
    >>> res = sp.cross_spectrum(x, y, spans=11, kernel="daniell", taper=0)
    >>> list(res.table.columns)[:4]
    ['freq', 'spec_x', 'spec_y', 'cospectrum']
    >>> 0 < res.coherence_threshold(0.001) < 1
    True
    """
    who = "cross_spectrum"
    xa, ya, names = _as_pair(data, x, y)
    if xa.size != ya.size:
        raise MethodIncompatibility(
            f"sp.cross_spectrum: the series have {xa.size} and {ya.size} "
            "observations; they must cover the same periods.",
            recovery_hint="Align the two series first.",
        )
    n = xa.size
    if n < 4:
        raise DataInsufficient(
            f"sp.cross_spectrum: {n} observations.",
            recovery_hint="A cross-spectrum needs at least four observations.",
        )
    kind = _normalise_kernel(kernel, who)
    raw = [spans] if np.isscalar(spans) else list(spans)  # type: ignore[arg-type]
    if not raw or any(int(s) != s or int(s) < 1 for s in raw):  # type: ignore
        raise MethodIncompatibility(
            f"sp.cross_spectrum: spans={spans!r} must be positive integers.",
            recovery_hint="Pass e.g. spans=9 or spans=(5, 5).",
        )
    span_list = tuple(int(s) for s in raw)  # type: ignore[arg-type]
    kern = _daniell_kernel(span_list, kind)
    if kern.size < 3:
        raise MethodIncompatibility(
            "sp.cross_spectrum: without smoothing the squared coherence is 1 "
            "at every frequency.",
            recovery_hint="Pass spans of at least 3.",
        )
    if not 0.0 <= taper <= 0.5:
        raise MethodIncompatibility(
            f"sp.cross_spectrum: taper={taper} is not between 0 and 0.5.",
            recovery_hint="taper is the share tapered at each end.",
        )
    if detrend not in ("linear", "mean", "none"):
        raise MethodIncompatibility(
            f"sp.cross_spectrum: detrend={detrend!r} is not 'linear', 'mean' "
            "or 'none'.",
            recovery_hint="Choose what to remove before the transform.",
        )
    if pad < 0:
        raise MethodIncompatibility(
            f"sp.cross_spectrum: pad={pad} is negative.",
            recovery_hint="pad is the share of zeros appended.",
        )
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"sp.cross_spectrum: alpha={alpha} is not between 0 and 1.",
            recovery_hint="Pass e.g. alpha=0.05.",
        )
    per_unit = float(frequency)
    if not (np.isfinite(per_unit) and per_unit > 0):
        raise MethodIncompatibility(
            f"sp.cross_spectrum: frequency={frequency!r} is not a positive number.",
            recovery_hint="12 for monthly data in years; 1 keeps everything "
            "per observation.",
        )
    xw = _taper_detrend(xa, taper, detrend, who)
    yw = _taper_detrend(ya, taper, detrend, who)
    u2 = 1.0 - (5.0 / 8.0) * taper * 2.0
    u4 = 1.0 - (93.0 / 128.0) * taper * 2.0
    n_pad = n + int(n * pad)  # truncated, as R does
    if fast:
        n_pad = _next_fast_length(n_pad)
    if kern.size > n_pad:
        raise DataInsufficient(
            f"sp.cross_spectrum: spans={span_list} cover {kern.size} ordinates "
            f"but there are only {n_pad}.",
            recovery_hint="Use narrower spans.",
        )
    dx = np.fft.fft(xw, n_pad)
    dy = np.fft.fft(yw, n_pad)
    pxx = np.abs(dx) ** 2 / n
    pyy = np.abs(dy) ** 2 / n
    pxy = dx * np.conj(dy) / n
    for arr in (pxx, pyy, pxy):
        # frequency zero carries nothing once the mean is removed
        arr[0] = 0.5 * (arr[1] + arr[-1])
    pxx = _circular_smooth(pxx, kern)
    pyy = _circular_smooth(pyy, kern)
    pxy = _circular_smooth(pxy.real, kern) + 1j * _circular_smooth(pxy.imag, kern)
    n_spec = n_pad // 2
    sl = slice(1, n_spec + 1)
    fx = pxx[sl] / u2
    fy = pyy[sl] / u2
    fxy = pxy[sl] / u2
    coh = np.abs(fxy) ** 2 / (fx * fy)
    phase = np.angle(fxy)
    freq = np.arange(1, n_spec + 1) / n_pad
    offsets = np.arange(kern.size) - (kern.size - 1) // 2
    df = 2.0 / float(kern @ kern) / (u4 / u2**2) * n / n_pad
    bandwidth = float(np.sqrt(np.sum((1.0 / 12.0 + offsets**2) * kern))) / n_pad
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    root = np.arctanh(np.sqrt(np.clip(coh, 0.0, 1.0 - 1e-15)))
    lo = np.tanh(np.maximum(root - z / np.sqrt(df), 0.0)) ** 2
    hi = np.tanh(root + z / np.sqrt(df)) ** 2
    half = np.full(coh.shape, np.nan)
    if df > 2.0:
        g = 2.0 / df
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df - 2.0))
        with np.errstate(divide="ignore"):
            odds = np.maximum(1.0 / coh - 1.0, 0.0)
        sine = t_crit * np.sqrt(g * odds / (2.0 * (1.0 - g)))
        half = np.where(sine < 1.0, np.arcsin(np.minimum(sine, 1.0)), np.pi)
    table = pd.DataFrame(
        {
            "freq": freq * per_unit,
            "spec_x": fx / per_unit,
            "spec_y": fy / per_unit,
            "cospectrum": fxy.real / per_unit,
            "quadrature": -fxy.imag / per_unit,
            "coherence": coh,
            "phase": phase,
            "coh_lower": lo,
            "coh_upper": hi,
            "phase_lower": phase - half,
            "phase_upper": phase + half,
        }
    )
    return CrossSpectrumResult(
        table=table,
        df=float(df),
        bandwidth=bandwidth * per_unit,
        n=int(n),
        names=names,
        settings={
            "spans": span_list,
            "kernel": kind,
            "taper": float(taper),
            "detrend": detrend,
            "pad": float(pad),
            "fast": bool(fast),
            "n_padded": n_pad,
            "alpha": float(alpha),
            "frequency": per_unit,
        },
    )
