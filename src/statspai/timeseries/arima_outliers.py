"""Additive and innovation outliers of a fitted ARIMA model:
``sp.arima_outliers``.

The likelihood-ratio statistics of Chang, Tiao and Chen (1988). With
``pi(B) = phi(B) (1 - B)^d / theta(B)`` and ``e_t`` the innovations of the
fitted model, an innovation outlier at ``t`` has the estimate ``e_t`` and an
additive one ``(e_t - pi_1 e_{t+1} - ... ) / (1 + pi_1^2 + ...)``, the
regression of the innovations from ``t`` on the filtered pulse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from ._arma_gls import lag_filter
from ._nlts_common import check_choice

__all__ = ["arima_outliers", "ARIMAOutlierResult"]


@dataclass
class ARIMAOutlierResult(ResultProtocolMixin):
    """Outcome of :func:`arima_outliers`.

    Attributes
    ----------
    outliers : pandas.DataFrame
        One row per period where a statistic exceeds ``critical``, indexed
        like the series: ``type`` (``"AO"`` or ``"IO"``, the larger statistic
        of the two), ``effect`` (its estimated size), ``statistic`` and the
        Bonferroni ``pvalue``, largest statistic first.
    statistics : pandas.DataFrame
        ``ao_effect``, ``ao_stat``, ``io_effect``, ``io_stat`` of every
        period; missing in the observations that differencing uses up.
    critical : float
        Bonferroni critical value of the absolute statistics.
    sigma : float
        Innovation standard deviation used.
    alpha : float
    scale : str
    n_tests : int
        Periods tested (the Bonferroni divisor).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.random.default_rng(0).normal(size=100)
    >>> y[50] += 8
    >>> out = sp.arima_outliers(sp.arima(y, order=(0, 0, 0)))
    >>> list(out.outliers.index)
    [50]
    """

    outliers: pd.DataFrame
    statistics: pd.DataFrame = field(repr=False)
    critical: float = np.nan
    sigma: float = np.nan
    alpha: float = 0.05
    scale: str = "robust"
    n_tests: int = 0

    _citation_keys: ClassVar[Tuple[str, ...]] = ("chang1988estimation",)

    def summary(self) -> str:
        """Plain-text table of the outliers found."""
        head = (
            f"Outliers of the ARIMA model: |statistic| > {self.critical:.4f} "
            f"(Bonferroni, {self.n_tests} periods, alpha = {self.alpha:g})"
        )
        body = "none" if self.outliers.empty else self.outliers.to_string()
        return f"{head}\nInnovation s.d.: {self.sigma:.6g}\n{body}"


def _poly(params: pd.Series, regular: str, seasonal: str, sign: float) -> np.ndarray:
    """``(1 + sign sum a_j B^j)(1 + sign sum A_j B^j)`` from labelled
    coefficients."""

    def one(prefix: str) -> np.ndarray:
        lags = {
            int(str(k)[len(prefix) :]): float(v)
            for k, v in params.items()
            if str(k).startswith(prefix)
        }
        out = np.zeros(max(lags, default=0) + 1)
        out[0] = 1.0
        for lag, value in lags.items():
            out[lag] = sign * value
        return out

    return np.convolve(one(regular), one(seasonal))


def _innovations(result: Any) -> np.ndarray:
    """Innovations scaled to the steady-state variance; NaN where the
    differencing leaves none."""
    from ._arimax_result import ARIMAXResult

    if isinstance(result, ARIMAXResult):
        return np.asarray(result.residuals.to_numpy(float))
    fitted = getattr(result, "_model", None)
    filt = getattr(fitted, "filter_results", None)
    if filt is None:  # conditional sum of squares
        return np.asarray(result.residuals, dtype=float)
    e = np.array(filt.standardized_forecasts_error[0], dtype=float)
    e *= float(np.sqrt(result.params["sigma2"]))
    e[~np.isfinite(np.asarray(result.residuals, dtype=float))] = np.nan
    return e


def arima_outliers(
    result: Any, alpha: float = 0.05, scale: str = "robust", kind: str = "both"
) -> ARIMAOutlierResult:
    """Search a fitted ARIMA model for additive and innovation outliers.

    An additive outlier (AO) disturbs one observation; an innovation outlier
    (IO) is a shock to the innovation that works its way through the ARIMA
    recursion. Every period is tested for both with the statistics of
    Chang, Tiao and Chen (1988), given the fitted coefficients, against a
    Bonferroni critical value.

    Parameters
    ----------
    result : ARIMAResult or ARIMAXResult
        A fit of :func:`statspai.arima` or :func:`statspai.arimax`.
    alpha : float, default 0.05
        Familywise level: each period is tested at ``alpha / n``.
    scale : {"robust", "ml"}, default "robust"
        Innovation standard deviation: ``"robust"`` is the mean absolute
        innovation times ``sqrt(pi / 2)``, which an outlier inflates less;
        ``"ml"`` the maximum-likelihood estimate.
    kind : {"both", "ao", "io"}, default "both"
        Which outliers to look for.

    Returns
    -------
    ARIMAOutlierResult

    Notes
    -----
    Refit with the outliers and look again: an additive one is a plain
    pulse, ``sp.arimax(..., interventions={"ao": ("pulse", t)})``, an innovation
    one ``sp.arimax(..., innovation_outliers=[t])``. One outlier distorts the
    statistics of its neighbours, so add the largest first.

    For a model without differencing the statistics equal those of
    ``detectAO`` and ``detectIO`` in the R package TSA. With differencing,
    TSA leaves the factor ``(1 - B)^d`` out of ``pi(B)``, so that its additive
    statistic is for an outlier in the differenced series; here it is for one
    in the series itself. Its robust standard deviation also averages over the
    first ``d`` residuals, which R reports as almost zero, and comes out
    smaller; here only the innovations that exist enter.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> y = np.zeros(150)
    >>> for t in range(1, 150):
    ...     y[t] = 0.6 * y[t - 1] + rng.normal() + (9.0 if t == 70 else 0.0)
    >>> out = sp.arima_outliers(sp.arima(y, order=(1, 0, 0)))
    >>> out.outliers.index[0], out.outliers["type"].iloc[0]
    (70, 'IO')

    References
    ----------
    [@chang1988estimation]
    """
    from ._arimax_result import ARIMAXResult
    from .arima import ARIMAResult

    if not isinstance(result, (ARIMAResult, ARIMAXResult)):
        raise MethodIncompatibility(
            "arima_outliers: the argument must be a fit of sp.arima or sp.arimax, "
            f"got {type(result).__name__}.",
            recovery_hint="sp.arima_outliers(sp.arima(y, order=(1, 0, 0)))",
        )
    check_choice(scale, "scale", "arima_outliers", ("robust", "ml"))
    check_choice(kind, "kind", "arima_outliers", ("both", "ao", "io"))
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"arima_outliers: alpha must lie between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05",
        )
    e = _innovations(result)
    n = e.size
    seen = np.flatnonzero(np.isfinite(e))
    first = int(seen[0])
    u = e[first:]
    m = u.size
    phi = _poly(result.params, "ar.L", "ar.S.L", -1.0)
    theta = _poly(result.params, "ma.L", "ma.S.L", 1.0)
    for _ in range(int(result.order[1])):
        phi = np.convolve(phi, [1.0, -1.0])
    if result.seasonal_order:
        _, D, _, s = result.seasonal_order
        for _ in range(int(D)):
            phi = np.convolve(phi, np.r_[1.0, np.zeros(int(s) - 1), -1.0])
    unit = np.zeros(m)
    unit[0] = 1.0
    pi = lag_filter(unit, phi, -theta[1:])
    cross = np.correlate(u, pi, mode="full")[m - 1 :]
    size = np.cumsum(pi**2)[::-1]
    sigma = (
        float(np.mean(np.abs(u)) * np.sqrt(np.pi / 2.0))
        if scale == "robust"
        else float(np.sqrt(getattr(result, "sigma2")))
    )
    table = np.full((n, 4), np.nan)
    table[first:, 0] = cross / size
    table[first:, 1] = cross / np.sqrt(size) / sigma
    table[first:, 2] = u
    table[first:, 3] = u / sigma
    index = getattr(result, "_index", None)
    if isinstance(result, ARIMAXResult):
        index = result.residuals.index
    idx = index if index is not None and len(index) == n else pd.RangeIndex(n)
    statistics = pd.DataFrame(
        table, index=idx, columns=["ao_effect", "ao_stat", "io_effect", "io_stat"]
    )
    ao, io = np.abs(table[:, 1]), np.abs(table[:, 3])
    if kind == "ao":
        io = np.full(n, -np.inf)  # never the larger one
    elif kind == "io":
        ao = np.full(n, -np.inf)
    critical = float(stats.norm.isf(alpha / (2.0 * m)))
    rows = []
    for t in seen:
        best = np.nanmax([ao[t], io[t]])
        if best > critical:
            additive = not io[t] >= ao[t]
            k = 0 if additive else 2
            rows.append(
                (
                    t,
                    "AO" if additive else "IO",
                    table[t, k],
                    table[t, k + 1],
                    min(1.0, 2.0 * m * float(stats.norm.sf(best))),
                )
            )
    rows.sort(key=lambda r: -abs(r[3]))
    found = pd.DataFrame(
        [r[1:] for r in rows],
        index=idx[[r[0] for r in rows]],
        columns=["type", "effect", "statistic", "pvalue"],
    )
    return ARIMAOutlierResult(
        outliers=found,
        statistics=statistics,
        critical=critical,
        sigma=sigma,
        alpha=float(alpha),
        scale=scale,
        n_tests=m,
    )
