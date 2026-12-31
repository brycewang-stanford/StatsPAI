"""The result of :func:`statspai.arimax`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._arma_core import expand
from ._arma_gls import ArmaRegression, Orders, lag_filter
from ._forecast_common import forecast_frame, future_index, normalise_levels
from ._nlts_common import CoefMixin, check_int

__all__ = ["ARIMAXResult"]


class _Transfer(NamedTuple):
    label: str  # name in the coefficient table
    source: str  # column, or intervention
    den: int
    num: int
    delay: int


def _intervention(kind: str, at: int, n: int) -> np.ndarray:
    t = np.arange(n, dtype=float)
    if kind == "pulse":
        return np.asarray((t == at).astype(float))
    if kind == "step":
        return (t >= at).astype(float)
    return np.maximum(t - at + 1.0, 0.0)


@dataclass
class ARIMAXResult(CoefMixin):
    """Fitted transfer-function model returned by :func:`arimax`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``const`` or ``drift``, the plain regressors, ``<input>:omega0``,
        ``<input>:omega1`` ... and ``<input>:delta1`` ... for each transfer
        function, ``IO.<period>`` for each innovation outlier, then ``ar.L1``,
        ``ma.L1``, ``ar.S.L12``, ``ma.S.L12`` ...
    sigma2 : float
        Innovation variance (maximum likelihood).
    log_likelihood, aic, bic, aicc : float
        ``aic``, ``bic`` and ``aicc`` count the innovation variance, as
        :func:`statspai.arima` and R's ``arima`` do. TSA's ``arimax`` leaves it
        out, so its AIC is smaller by 2.
    vcov : pandas.DataFrame
    gain : pandas.DataFrame
        Long-run effect of each input, ``w(1) / d(1)``, with its delta-method
        standard error.
    effects : pandas.DataFrame
        Contribution of every regressor, transfer function and innovation
        outlier to the series, period by period.
    noise : pandas.Series
        The series less those contributions (constant or drift included in
        the noise): what the ARIMA part describes.
    residuals : pandas.Series
        One-step innovations, each divided by the square root of its variance
        relative to ``sigma2`` (R's convention); the first ``d + s D`` are
        missing.
    n, n_used : int
        Length of the series and observations in the likelihood.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> step = (np.arange(120) >= 60).astype(float)
    >>> y = pd.Series(5 + 2 * step + rng.normal(size=120))
    >>> res = sp.arimax(y, order=(0, 0, 0), interventions={"law": ("step", 60)})
    >>> list(res.params.index)
    ['const', 'law']
    """

    order: Tuple[int, int, int]
    seasonal_order: Optional[Tuple[int, int, int, int]]
    params: pd.Series
    std_errors: pd.Series
    sigma2: float
    log_likelihood: float
    aic: float
    bic: float
    aicc: float
    n: int
    n_used: int
    vcov: pd.DataFrame = field(repr=False)
    gain: pd.DataFrame = field(repr=False)
    effects: pd.DataFrame = field(repr=False)
    noise: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    converged: bool = True
    name: str = "y"
    model_info: Dict[str, Any] = field(repr=False, default_factory=dict)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "box1975intervention",
        "cryer2008time",
    )

    def _transfer(
        self, name: str, coef: Optional[pd.Series] = None
    ) -> Tuple[_Transfer, np.ndarray, np.ndarray]:
        b = self.params if coef is None else coef
        for tr in self._state["transfers"]:
            if tr.label == name:
                w = [b[f"{name}:omega{j}"] for j in range(tr.num + 1)]
                d = [b[f"{name}:delta{j}"] for j in range(1, tr.den + 1)]
                return tr, np.array(w, dtype=float), np.array(d, dtype=float)
        raise MethodIncompatibility(
            f"ARIMAXResult: {name!r} is not a transfer function of the model.",
            recovery_hint="Transfer functions: "
            f"{[t.label for t in self._state['transfers']]}.",
        )

    def _mean_path(
        self, coef: pd.Series, inputs: Dict[str, np.ndarray], n_all: int
    ) -> np.ndarray:
        """Everything but the ARIMA noise at the coefficients ``coef``."""
        st, pre = self._state, self._state["pre"]
        mean = np.zeros(n_all)
        for c in st["plain"]:
            mean += float(coef[c]) * inputs[c][pre:]
        for tr in st["transfers"]:
            _, w, d = self._transfer(tr.label, coef)
            mean += _delayed(lag_filter(inputs[tr.source], w, d), tr.delay)[pre:]
        arma = coef[st["arma_names"]].to_numpy(float)
        for key, at in st["outliers"]:
            mean += float(coef[key]) * _outlier_path(dict(st, arma=arma), at, n_all)
        if "const" in coef.index:
            mean += float(coef["const"])
        elif "drift" in coef.index:
            mean += float(coef["drift"]) * np.arange(1.0, n_all + 1.0)
        return mean

    def _loglik_at(self, coef: pd.Series) -> float:
        """Log likelihood at given coefficients, the innovation variance
        concentrated out."""
        st = self._state
        o = st["orders"]
        noise = st["y"] - self._mean_path(coef, st["inputs"], self.n)
        model = ArmaRegression(_difference(noise, st["d"], st["D"], o.s), o)
        arma = coef[st["arma_names"]].to_numpy(float)
        return model.loglik(arma, np.empty(0))[0]

    def impulse_response(
        self, name: str, horizon: int = 12, cumulative: bool = False
    ) -> pd.DataFrame:
        """Response of the series to a one-period unit change of an input.

        Parameters
        ----------
        name : str
            A transfer function (its label in ``params``).
        horizon : int, default 12
            Periods after the change.
        cumulative : bool, default False
            The running sum instead: the response to a permanent unit change
            (a step).

        Returns
        -------
        pandas.DataFrame
            ``response`` and its delta-method ``std_error`` by period
            ``0 .. horizon``.
        """
        tr, w, d = self._transfer(name)
        h = check_int(horizon, "horizon", "impulse_response")
        keys = [f"{name}:omega{j}" for j in range(tr.num + 1)] + [
            f"{name}:delta{j}" for j in range(1, tr.den + 1)
        ]
        unit = np.zeros(h + 1 + tr.delay)
        unit[tr.delay] = 1.0
        resp = lag_filter(unit, w, d)
        back = lag_filter(unit, np.ones(1), d)
        jac: np.ndarray = np.empty((resp.size, len(keys)))
        for j in range(tr.num + 1):
            jac[:, j] = np.r_[np.zeros(j), back[: back.size - j]]
        twice = lag_filter(resp, np.ones(1), d)
        for j in range(1, tr.den + 1):
            jac[:, tr.num + j] = np.r_[np.zeros(j), twice[: twice.size - j]]
        if cumulative:
            resp, jac = resp.cumsum(), jac.cumsum(axis=0)
        V = self.vcov.loc[keys, keys].to_numpy(float)
        var = np.einsum("ij,jk,ik->i", jac, V, jac)
        out = pd.DataFrame(
            {"response": resp, "std_error": np.sqrt(np.maximum(var, 0.0))}
        ).iloc[: h + 1]
        out.index.name = "period"
        return out

    def forecast(
        self,
        horizon: int = 10,
        alpha: float = 0.05,
        *,
        level: Optional[Any] = None,
        exog: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Forecasts with prediction intervals.

        Parameters
        ----------
        horizon : int, default 10
        alpha : float, default 0.05
            Columns ``forecast``, ``lower``, ``upper`` at level ``1 - alpha``.
        level : float or sequence of float, optional
            Coverage in percent, e.g. ``(80, 95)``; columns ``lower_80`` ...
        exog : pandas.DataFrame, optional
            Future values, one row per period, of every regressor and
            transfer input that is a column of the data. Interventions are
            continued by themselves.

        Returns
        -------
        pandas.DataFrame

        Notes
        -----
        The intervals treat the coefficients and the future inputs as known.
        """
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        from .arima import _exact_diffuse

        h = check_int(horizon, "horizon", "forecast", 1)
        st = self._state
        need = [c for c in st["columns"] if c not in st["interventions"]]
        future: Dict[str, np.ndarray] = {}
        for c in need:
            if exog is None or c not in getattr(exog, "columns", []):
                raise MethodIncompatibility(
                    f"forecast: future values of {c!r} are needed.",
                    recovery_hint=f"Pass exog=DataFrame with the columns {need}.",
                )
            z = np.asarray(exog[c], dtype=float)
            if z.shape != (h,) or not np.isfinite(z).all():
                raise MethodIncompatibility(
                    f"forecast: exog[{c!r}] must hold {h} finite values.",
                    recovery_hint="One row per forecast period.",
                )
            future[c] = np.r_[st["inputs"][c], z]
        n_all, pre = self.n + h, st["pre"]
        for c, (kind, at) in st["interventions"].items():
            future[c] = _intervention(kind, at + pre, n_all + pre)
        mean = self._mean_path(self.params, future, n_all)
        seas = self.seasonal_order or (0, 0, 0, 0)
        model = SARIMAX(st["y"] - mean[: self.n], order=self.order, seasonal_order=seas)
        _exact_diffuse(model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.smooth(np.r_[st["arma"], self.sigma2], cov_type="none")
            fc = res.get_forecast(steps=h)
        pred = np.asarray(fc.predicted_mean, dtype=float).ravel() + mean[self.n :]
        sd = np.asarray(fc.se_mean, dtype=float).ravel()
        idx = future_index(st["index"], self.n, h)
        if level is not None:
            return forecast_frame(pred, normalise_levels(level), sd=sd, index=idx)
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"forecast: alpha must lie between 0 and 1, got {alpha!r}.",
                recovery_hint="alpha=0.05 gives 95% intervals.",
            )
        from .._deferred import stats

        q = float(stats.norm.ppf(1.0 - alpha / 2.0))
        return pd.DataFrame(
            {"forecast": pred, "lower": pred - q * sd, "upper": pred + q * sd},
            index=idx,
        )

    def summary(self) -> str:
        """Plain-text table of the fit."""
        title = f"ARIMAX{tuple(self.order)}"
        if self.seasonal_order:
            title += f"x{tuple(self.seasonal_order)}"
        out = [f"{title}: {self.name}", "=" * 60]
        out.append(f"Observations: {self.n_used} of {self.n}")
        out.append(f"Log likelihood: {self.log_likelihood:.6g}   AIC: {self.aic:.6g}")
        out.append(f"Innovation variance: {self.sigma2:.6g}")
        out += self.coef_lines()
        if len(self.gain):
            out.append("Long-run effect of each input")
            for key, row in self.gain.iterrows():
                out.append(f"  {key}: {row['gain']:.6g} ({row['std_error']:.6g})")
        return "\n".join(out)


def _delayed(x: np.ndarray, delay: int) -> np.ndarray:
    return np.r_[np.zeros(delay), x[: x.size - delay]] if delay else x


def _difference(a: np.ndarray, d: int, D: int, s: int) -> np.ndarray:
    for _ in range(d):
        a = np.diff(a, axis=0)
    for _ in range(D):
        a = a[s:] - a[:-s]
    return a


def _outlier_path(state: Dict[str, Any], at: int, n: int) -> np.ndarray:
    """Effect on the level of a unit shock to the innovation at ``at``."""
    o: Orders = state["orders"]
    phi, theta = expand(np.ascontiguousarray(state["arma"]), *o)
    poly = np.r_[1.0, -phi]
    for _ in range(state["d"]):
        poly = np.convolve(poly, [1.0, -1.0])
    for _ in range(state["D"]):
        poly = np.convolve(poly, np.r_[1.0, np.zeros(o.s - 1), -1.0])
    return lag_filter(_intervention("pulse", at, n), np.r_[1.0, theta], -poly[1:])
