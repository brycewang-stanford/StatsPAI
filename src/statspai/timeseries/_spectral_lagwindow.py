"""Lag-window (Blackman-Tukey) estimate of a spectral density, used by
``sp.periodogram(method='lagwindow')``.

The estimate weights the sample autocovariances by a kernel and takes the
Fourier transform,

    s(w) = (1 / 2 pi) [g_0 + 2 sum_{j=1}^{q} k(j / (q + 1)) g_j cos(w j)],

Hamilton's [6.3.15] with the Bartlett kernel. The kernels are those of
``sp.lrvar`` (shared through ``lrvar._kernel_weights``), so at frequency
zero ``2 pi s(0)`` is the long-run variance with bandwidth ``q + 1``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple

import numpy as np

from .._deferred import stats
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from .lrvar import _kernel_weights

_WINDOWS = {
    "bartlett": "bartlett",
    "parzen": "parzen",
    "tukey": "tukey-hanning",
    "tukey-hanning": "tukey-hanning",
    "tukey.hanning": "tukey-hanning",
    "hanning": "tukey-hanning",
}


def normalise_window(window: Any) -> str:
    """Canonical kernel name of ``window`` for ``lrvar._kernel_weights``."""
    key = str(window).strip().lower().replace("_", "-").replace(" ", "-")
    if key not in _WINDOWS:
        raise MethodIncompatibility(
            f"sp.periodogram: window={window!r} is not 'bartlett', 'parzen' "
            "or 'tukey'.",
            recovery_hint="'bartlett' is Hamilton's [6.3.15]; 'parzen' and "
            "'tukey' (Tukey-Hanning) are the other classical lag windows.",
        )
    return _WINDOWS[key]


def lag_window_estimate(
    x: np.ndarray,
    window: str,
    window_lags: Any,
    n_freq: int,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Frequencies (cycles per observation), the density per cycle, its
    pointwise interval, the equivalent degrees of freedom and settings."""
    n = x.size
    kernel = normalise_window(window)
    if window_lags is None:
        raise MethodIncompatibility(
            "sp.periodogram: method='lagwindow' needs window_lags=.",
            recovery_hint="The highest autocovariance lag q that enters, e.g. "
            "window_lags=12 (Hamilton's Bartlett example); a larger q lowers "
            "the bias and raises the variance.",
        )
    if (
        isinstance(window_lags, (bool, np.bool_))
        or int(window_lags) != window_lags
        or not 1 <= int(window_lags) <= n - 1
    ):
        raise MethodIncompatibility(
            f"sp.periodogram: window_lags={window_lags!r} is not an integer "
            f"between 1 and n - 1 = {n - 1}.",
            recovery_hint="Pass the truncation lag q, e.g. window_lags=12.",
        )
    q = int(window_lags)
    if int(n_freq) < 2:
        raise MethodIncompatibility(
            f"sp.periodogram: n_freq={n_freq} is below 2.",
            recovery_hint="Use the default of 500.",
        )
    xc = x - x.mean()
    acov = np.array([xc[: n - j] @ xc[j:] / n for j in range(q + 1)])
    if not acov[0] > 0.0:
        raise DataInsufficient(
            "sp.periodogram: the series has no variation.",
            recovery_hint="There is no variance to decompose.",
        )
    weights = _kernel_weights(np.arange(q + 1) / (q + 1.0), kernel)
    freq = np.linspace(0.0, 0.5, int(n_freq))
    lags = np.arange(1, q + 1)
    cosines = np.cos(2.0 * np.pi * np.outer(freq, lags))
    spec = acov[0] + 2.0 * cosines @ (weights[1:] * acov[1:])
    df = 2.0 * n / float(weights[0] ** 2 + 2.0 * np.sum(weights[1:] ** 2))
    lo_q, hi_q = stats.chi2.ppf([alpha / 2.0, 1.0 - alpha / 2.0], df)
    if np.any(spec < 0.0):
        warnings.warn(
            f"sp.periodogram: the {kernel} lag-window estimate is negative at "
            f"{int(np.sum(spec < 0.0))} frequencies; this window's spectral "
            "window takes negative values; use 'bartlett' or 'parzen' for an "
            "estimate that cannot be negative.",
            AssumptionWarning,
            stacklevel=3,
        )
    settings = {
        "window": kernel,
        "window_lags": q,
        "weights": weights,
        "alpha": float(alpha),
    }
    return freq, spec, spec * df / hi_q, spec * df / lo_q, df, settings
