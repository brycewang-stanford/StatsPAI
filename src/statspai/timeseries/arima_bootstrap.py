"""Model-based bootstrap of an ARIMA fit: ``sp.arima_bootstrap``.

Series are generated from the fitted model, with normal or resampled
innovations, started from the stationary distribution or from the first
observations, and the model is refitted to each by exact maximum likelihood
(:mod:`._arma_gls`). The design choices are those of ``arima.boot`` in the R
package TSA (Cryer and Chan, 2008, section 7.6).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._arma_core import expand
from ._arma_gls import ArmaRegression, Orders, hannan_rissanen_start
from ._nlts_common import check_choice, check_int

__all__ = ["arima_bootstrap", "ARIMABootstrapResult"]

_FN = "arima_bootstrap"


@dataclass
class ARIMABootstrapResult(ResultProtocolMixin):
    """Bootstrap distribution of :func:`arima_bootstrap`.

    Attributes
    ----------
    draws : pandas.DataFrame
        One row per bootstrap series, the estimates in the columns, named as in
        the fitted model (``sigma2`` included). Any function of the parameters
        has its bootstrap distribution in the same function of the columns.
    params : pandas.Series
        Estimates of the original fit.
    std_errors : pandas.Series
        Standard deviation of the draws.
    bias : pandas.Series
        Mean of the draws less ``params``.
    n_failed : int
        Bootstrap series whose refit did not converge; they are left out of
        ``draws``.
    errors, start : str
        How the innovations were drawn and the series started.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(80)
    >>> for t in range(1, 80):
    ...     y[t] = 0.5 * y[t - 1] + rng.normal()
    >>> res = sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0)), 50, seed=1)
    >>> res.draws.shape
    (50, 3)
    """

    draws: pd.DataFrame = field(repr=False)
    params: pd.Series
    std_errors: pd.Series
    bias: pd.Series
    n_failed: int = 0
    errors: str = "normal"
    start: str = "stationary"

    _citation_keys: ClassVar[Tuple[str, ...]] = ("cryer2008time",)

    def conf_int(self, alpha: float = 0.05, method: str = "percentile") -> pd.DataFrame:
        """Bootstrap confidence limits of level ``1 - alpha``: quantiles of
        the draws (``"percentile"``), those quantiles reflected about the
        estimate (``"basic"``), or ``params +- z std_errors`` (``"normal"``)."""
        check_choice(method, "method", "conf_int", ("percentile", "basic", "normal"))
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"conf_int: alpha={alpha!r} must lie between 0 and 1.",
                recovery_hint="alpha=0.05 gives 95% limits.",
            )
        if method == "normal":
            half = stats.norm.isf(alpha / 2) * self.std_errors
            lo, hi = self.params - half, self.params + half
        else:
            q = self.draws.quantile([alpha / 2, 1 - alpha / 2])
            lo, hi = q.iloc[0], q.iloc[1]
            if method == "basic":
                lo, hi = 2 * self.params - hi, 2 * self.params - lo
        return pd.DataFrame({"lower": lo, "upper": hi})

    def summary(self, alpha: float = 0.05) -> str:
        """Plain-text table: estimate, bias, standard error, percentile limits."""
        table = pd.DataFrame(
            {"coef": self.params, "bias": self.bias, "boot se": self.std_errors}
        ).join(self.conf_int(alpha))
        how = "resampled residuals" if self.errors == "residual" else "normal errors"
        head = (
            f"ARIMA bootstrap: {len(self.draws)} series, {how}, {self.start} start"
            + (f" ({self.n_failed} refits failed)" if self.n_failed else "")
        )
        return f"{head}\n{table.to_string(float_format=lambda v: f'{v:.6g}')}"


def _unpack(result: Any) -> Tuple[np.ndarray, np.ndarray, Orders, Tuple[int, int]]:
    """``(series, innovations, orders, (d, D))`` of a fit without regressors."""
    from ._arimax_result import ARIMAXResult
    from .arima import ARIMAResult

    if not isinstance(result, (ARIMAResult, ARIMAXResult)):
        raise MethodIncompatibility(
            f"{_FN}: the first argument must be a fit of sp.arima or sp.arimax, "
            f"got {type(result).__name__}.",
            recovery_hint="sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0)))",
        )
    if any(not isinstance(result.order[i], (int, np.integer)) for i in (0, 2)):
        raise MethodIncompatibility(
            f"{_FN}: subset models (lists of lags) are not covered.",
            recovery_hint="Refit with full orders p and q.",
        )
    p, d, q = (int(v) for v in result.order)
    P, D, Q, s = result.seasonal_order or (0, 0, 0, 0)
    orders = Orders(p, q, int(P), int(Q), int(s))
    if isinstance(result, ARIMAXResult):
        if not result.effects.empty:
            raise MethodIncompatibility(
                f"{_FN}: the model has regressors, which are not covered.",
                recovery_hint="Bootstrap a model without inputs.",
            )
        y = np.asarray(result._state["y"], dtype=float)
        e = result.residuals.to_numpy(float)
    else:
        filt = getattr(result._model, "filter_results", None)
        if result.exog_names or filt is None:
            raise MethodIncompatibility(
                f"{_FN}: covers models without regressors fitted by exact maximum "
                "likelihood.",
                recovery_hint="sp.arima(y, order=...) with the default method.",
            )
        y = np.ravel(np.asarray(result._model.model.endog, dtype=float))
        e = np.array(filt.standardized_forecasts_error[0], dtype=float)
        e = e * float(np.sqrt(result.params["sigma2"]))
    burn = d + int(D) * int(s)
    e = np.asarray(e[burn:], dtype=float)
    if not np.isfinite(e).all() or not np.isfinite(y).all():
        raise MethodIncompatibility(
            f"{_FN}: the series has missing values.",
            recovery_hint="Bootstrap a fit to a complete series.",
        )
    return y, e, orders, (d, int(D))


def arima_bootstrap(
    result: Any,
    n_boot: int = 999,
    *,
    errors: str = "normal",
    start: str = "stationary",
    seed: Optional[int] = None,
) -> ARIMABootstrapResult:
    """Bootstrap the estimates of an ARIMA model.

    ``n_boot`` series of the length of the data are generated from the fitted
    model and the model is refitted to each. The spread of the estimates gives
    standard errors, bias and confidence limits that do not rest on the normal
    approximation, which is poor in short series and for coefficients near the
    edge of the stationary or invertible region.

    Parameters
    ----------
    result : ARIMAResult or ARIMAXResult
        A fit of :func:`statspai.arima` (exact likelihood) or
        :func:`statspai.arimax`, seasonal or not, without regressors.
    n_boot : int, default 999
        Number of bootstrap series.
    errors : {"normal", "residual"}, default "normal"
        Innovations drawn from a normal distribution with the estimated
        variance, or resampled from the centred standardised residuals.
    start : {"stationary", "conditional"}, default "stationary"
        ``"stationary"``: the (differenced) series starts from its
        stationary distribution. ``"conditional"``: the first ``p + P s``
        values of the differenced series are kept as observed in every
        bootstrap series, with the fitted innovations of those periods.
    seed : int, optional
        Seed of the random numbers.

    Returns
    -------
    ARIMABootstrapResult
        ``.draws``, ``.std_errors``, ``.bias``, ``.conf_int()``.

    Notes
    -----
    A model with differences is generated and refitted in differences: the
    level at which the series starts does not enter the estimates.

    The four combinations are those of ``arima.boot`` in the R package TSA. For
    a pure autoregression with a stationary start the two agree in
    distribution, except that TSA does not centre the residuals it resamples,
    so that a nonzero mean of theirs shifts the level. With moving-average terms
    version 1.3.1 of TSA is not usable: the series it generates have an
    innovation variance and moving-average coefficients far from the fitted
    ones. Those models, and the conditional start, are checked against direct
    simulation with ``stats::arima`` instead.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(60)
    >>> for t in range(1, 60):
    ...     y[t] = 0.8 * y[t - 1] + rng.normal()
    >>> res = sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0)), 99, seed=0)
    >>> bool(res.bias["ar.L1"] < 0)  # autoregressions are biased downwards
    True
    >>> ci = res.conf_int()
    >>> bool(ci.loc["ar.L1", "lower"] < ci.loc["ar.L1", "upper"])
    True

    References
    ----------
    [@cryer2008time]
    """
    from scipy.signal import lfilter

    from ._arimax_result import _difference

    n_boot = check_int(n_boot, "n_boot", _FN, 2)
    check_choice(errors, "errors", _FN, ("normal", "residual"))
    check_choice(start, "start", _FN, ("stationary", "conditional"))
    y, resid, o, (d, D) = _unpack(result)
    names = list(result.params.index)
    det = next((k for k in ("const", "drift") if k in names), None)
    arma_names = (
        [f"ar.L{j}" for j in range(1, o.p + 1)]
        + [f"ma.L{j}" for j in range(1, o.q + 1)]
        + [f"ar.S.L{j * o.s}" for j in range(1, o.P + 1)]
        + [f"ma.S.L{j * o.s}" for j in range(1, o.Q + 1)]
    )
    arma = result.params[arma_names].to_numpy(float)
    w = _difference(y, d, D, o.s)
    n = w.size
    trend: np.ndarray = np.empty((n, 0))
    if det is not None:
        base = np.ones(y.size) if det == "const" else np.arange(1.0, y.size + 1.0)
        trend = _difference(base, d, D, o.s)[:, None]
    level = trend @ np.array([result.params[det]] if det else [])
    sigma = float(np.sqrt(result.sigma2))
    phi, theta = expand(np.ascontiguousarray(arma), *o)

    rng = np.random.default_rng(seed)
    keep = phi.size if start == "conditional" else 0
    burn = theta.size
    if start == "stationary" and phi.size:
        slow = float(np.abs(np.roots(np.r_[1.0, -phi])).max())
        burn += 50 + int(min(np.ceil(np.log(1e-9) / np.log(min(slow, 1 - 1e-9))), 2e5))
    pool = resid - resid.mean()

    def draw() -> np.ndarray:
        if errors == "normal":
            e = rng.normal(scale=sigma, size=burn + n)
        else:
            e = rng.choice(pool, size=burn + n)
        if not keep:
            u = lfilter(np.r_[1.0, theta], np.r_[1.0, -phi], e)
            return np.asarray(u[burn:])
        e[burn : burn + keep] = resid[:keep]
        shock = lfilter(np.r_[1.0, theta], [1.0], e)[burn:]
        u = np.empty(n)
        u[:keep] = (w - level)[:keep]
        past = np.array([phi[i:] @ u[:keep][::-1][: phi.size - i] for i in range(keep)])
        u[keep:] = lfilter([1.0], np.r_[1.0, -phi], shock[keep:], zi=past)[0]
        return u

    # unit spread, so that the search does not depend on the units
    scale = float(np.std(w))
    design = (lambda a, x: trend) if det else None
    unit = np.r_[np.ones(arma.size), [scale] if det else [], [scale**2]]
    rows, failed = [], 0
    for _ in range(n_boot):
        model = ArmaRegression((level + draw()) / scale, o, design)
        starts = [model.join(arma, np.empty(0))]
        if o.n_coef:
            starts.append(hannan_rissanen_start(model.w, o, trend if det else None))
            starts[1] = model.join(starts[1], np.empty(0))
        fit = model.maximise(starts, thorough=False)
        if not fit.converged:
            fit = model.maximise(starts, thorough=True)
        if fit.converged and np.isfinite(fit.loglik):
            rows.append(np.r_[fit.arma, fit.beta, fit.sigma2] * unit)
        else:
            failed += 1
    if failed > 0.05 * n_boot or len(rows) < 2:
        warnings.warn(
            f"{_FN}: {failed} of {n_boot} refits did not converge and are left "
            "out; the distribution is of the series that could be fitted.",
            ConvergenceWarning,
            stacklevel=2,
        )
    draws = pd.DataFrame(
        rows, columns=arma_names + ([det] if det else []) + ["sigma2"], dtype=float
    )
    order = [k for k in names if k in draws.columns]
    order += [k for k in draws.columns if k not in order]
    draws = draws[order]
    params = pd.Series({**result.params.to_dict(), "sigma2": result.sigma2})[order]
    return ARIMABootstrapResult(
        draws=draws,
        params=params,
        std_errors=draws.std(ddof=1),
        bias=draws.mean() - params,
        n_failed=failed,
        errors=errors,
        start=start,
    )
