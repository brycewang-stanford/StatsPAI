"""One-sample Kolmogorov-Smirnov test against a stated distribution.

Backs :func:`statspai.ksmirnov` when ``cdf=`` is given (Stata ``ksmirnov
x = normal((x - m) / s)``, R ``ks.test(x, "pnorm", m, s)``).
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

_NAMED = {
    "normal": (stats.norm, (0.0, 1.0)),
    "uniform": (stats.uniform, (0.0, 1.0)),
}


def resolve_cdf(
    cdf: Any, cdf_params: Optional[Sequence[float]]
) -> Callable[[np.ndarray], np.ndarray]:
    """A vectorised distribution function from ``cdf=`` / ``cdf_params=``."""
    if isinstance(cdf, str):
        key = cdf.strip().lower()
        if key not in _NAMED:
            raise MethodIncompatibility(
                f"ksmirnov: unknown cdf {cdf!r}.",
                recovery_hint="Use 'normal' or 'uniform', a frozen "
                "scipy.stats distribution, or a function returning F(x).",
            )
        dist, default = _NAMED[key]
        params = tuple(default if cdf_params is None else cdf_params)
        if len(params) != 2:
            raise MethodIncompatibility(
                f"ksmirnov: cdf_params for {key!r} are two numbers, got "
                f"{params!r}.",
                recovery_hint="normal: (mean, sd); uniform: (low, high).",
            )
        a, b = (float(v) for v in params)
        if key == "normal":
            if not b > 0:
                raise MethodIncompatibility(
                    "ksmirnov: the normal sd must be positive.",
                    recovery_hint="cdf_params=(mean, sd)",
                )
            frozen = dist(loc=a, scale=b)
        else:
            if not b > a:
                raise MethodIncompatibility(
                    "ksmirnov: the uniform needs low < high.",
                    recovery_hint="cdf_params=(low, high)",
                )
            frozen = dist(loc=a, scale=b - a)
        return frozen.cdf  # type: ignore[no-any-return]
    if cdf_params is not None:
        raise MethodIncompatibility(
            "ksmirnov: cdf_params= goes with cdf='normal' or 'uniform'.",
            recovery_hint="Put the parameters into the function or the "
            "frozen distribution.",
        )
    if hasattr(cdf, "cdf") and callable(cdf.cdf):
        return cdf.cdf  # type: ignore[no-any-return]
    if callable(cdf):
        return cdf  # type: ignore[no-any-return]
    raise MethodIncompatibility(
        f"ksmirnov: cdf must be a name, a distribution or a function; got "
        f"{type(cdf).__name__}.",
        recovery_hint="cdf='normal', cdf=scipy.stats.norm(0, 2), or "
        "cdf=lambda x: ...",
    )


def kolmogorov_sf(d: float, n: int) -> float:
    """``P(D_n >= d)`` of the two-sided statistic for ``n`` observations.

    ``P(D_n < d)`` is ``n! / n^n`` times one entry of the ``n``-th power of a
    banded matrix of order ``2 [n d] + 1`` (Durbin's formula). SciPy's
    ``kstwo`` switches to an asymptotic expansion above 140 observations,
    off by up to 2e-5 relative at n = 152. In the tail the complement would
    lose digits, and there the two one-sided events do not occur together
    (probability below ``exp(-8 n d^2)``), so twice the exact one-sided
    probability is used.
    """
    if d <= 0:
        return 1.0
    if d >= 1:
        return 0.0
    if n * d * d >= 4:
        return float(min(1.0, 2.0 * special.smirnov(n, d)))
    k = int(n * d) + 1
    m = 2 * k - 1
    if m > 700:  # n above 30,000: the expansion is accurate to 1e-8 there
        return float(stats.kstwo.sf(d, n))
    h = k - n * d
    i = np.arange(m)
    H = (i[:, None] - i[None, :] + 1 >= 0).astype(float)
    powers = h ** (i + 1.0)
    H[:, 0] -= powers
    H[m - 1, :] -= powers[::-1]
    if 2 * h > 1:
        H[m - 1, 0] += (2 * h - 1) ** m
    lag = np.maximum(i[:, None] - i[None, :] + 1, 0)
    H *= np.exp(-special.gammaln(lag + 1.0))
    # repeated squaring; the scale is kept apart in logarithms
    power, log_scale = None, 0.0
    base, log_base = H, 0.0
    e = n
    while e:
        if e & 1:
            power = base if power is None else power @ base
            log_scale += log_base
            top = float(power.max())
            power, log_scale = power / top, log_scale + float(np.log(top))
        e >>= 1
        if e:
            base = base @ base
            top = float(base.max())
            base, log_base = base / top, 2 * log_base + float(np.log(top))
    assert power is not None
    log_cdf = log_scale + special.gammaln(n + 1.0) - n * np.log(n)
    cdf = float(power[k - 1, k - 1]) * float(np.exp(log_cdf))
    return float(min(1.0, max(0.0, 1.0 - cdf)))


def one_sample(
    x: np.ndarray,
    name: str,
    cdf: Any,
    cdf_params: Optional[Sequence[float]],
    exact: bool,
) -> dict:
    """D+, D-, D and their p-values for one sample against ``cdf``."""
    n = x.size
    if n < 1:
        raise DataInsufficient(
            "ksmirnov: no non-missing observations.",
            recovery_hint="Check the column.",
        )
    f = np.asarray(resolve_cdf(cdf, cdf_params)(np.sort(x)), dtype=float)
    if f.shape != (n,) or not np.all(np.isfinite(f)) or f.min() < 0 or f.max() > 1:
        raise MethodIncompatibility(
            "ksmirnov: cdf must return a probability in [0, 1] for every "
            "observation.",
            recovery_hint="Pass the cumulative distribution function F(x).",
        )
    if np.any(np.diff(f) < -1e-12):
        raise MethodIncompatibility(
            "ksmirnov: cdf is not non-decreasing over the data.",
            recovery_hint="Pass a cumulative distribution function.",
        )
    if np.unique(x).size < n:
        warnings.warn(
            f"ksmirnov: {n - np.unique(x).size} tied values; the test "
            "assumes a continuous distribution.",
            UserWarning,
            stacklevel=3,
        )
    i = np.arange(1, n + 1)
    d_plus = float(max(np.max(i / n - f), 0.0))
    d_minus = float(min(np.min((i - 1) / n - f), 0.0))
    d = max(d_plus, -d_minus)
    table = pd.DataFrame(
        {
            "D": [d_plus, d_minus, d],
            "pvalue": [
                float(np.exp(-2 * n * d_plus**2)),
                float(np.exp(-2 * n * d_minus**2)),
                float(stats.kstwobign.sf(d * np.sqrt(n))),
            ],
        },
        index=[name, "Cumulative", "combined"],
    )
    p_asymptotic = float(table.loc["combined", "pvalue"])
    estimates: dict = {"n": int(n)}
    pvalue = p_asymptotic
    if exact:
        pvalue = kolmogorov_sf(d, n)
        table["p_exact"] = [np.nan, np.nan, pvalue]
        estimates.update(p_exact=pvalue, p_asymptotic=p_asymptotic)
    return {"statistic": d, "pvalue": pvalue, "table": table, "estimates": estimates}
