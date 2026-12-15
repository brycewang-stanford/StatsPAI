"""Smooth-transition autoregression (LSTAR, ESTAR) by nonlinear least
squares.

``y_t = (a_0 + a' lags) (1 - G_t) + (b_0 + b' lags) G_t + e_t`` with

* ``'lstar'``: ``G = 1 / (1 + exp(-gamma (z - c)))``, two regimes with a
  smooth switch at ``c`` (a step as ``gamma`` grows: ``sp.tar``);
* ``'estar'``: ``G = 1 - exp(-gamma (z - c)^2)``, an inner regime near
  ``c`` and an outer one on both sides.

Estimates and standard errors agree with Stata ``nl``; the model and its
units for ``gamma`` are those of R ``tsDyn::lstar``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _st_core as core
from ._forecast_common import (
    Levels,
    forecast_frame,
    future_index,
    normalise_levels,
    path_quantiles,
    read_series,
)
from ._nlts_common import CoefMixin, check_choice, check_int, check_trim, lag_matrix

__all__ = ["star", "STARResult"]

_KINDS = {"lstar": "logistic", "estar": "exponential"}


@dataclass
class STARResult(CoefMixin):
    """Fitted smooth-transition autoregression returned by :func:`star`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``low:_cons``, ``low:L1`` ... (``inner:`` for an ESTAR),
        ``high:_cons`` ... (``outer:``), ``gamma`` and ``c``.
    vcov : pandas.DataFrame
    gamma_scaled : float
        ``gamma`` times the standard deviation of the transition variable
        (its variance for an ESTAR); free of the units of the data.
    transition : pandas.Series
        ``G_t``, the weight of the second regime.
    fitted, residuals : pandas.Series
    ssr, sigma2, r2 : float
        ``sigma2 = ssr / (n_obs - n_params)``.
    log_likelihood, aic, bic : float
        Gaussian, at ``ssr / n_obs``; the error variance is counted.
    converged : bool

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(100)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     G = 1 / (1 + np.exp(-4 * y[t - 1]))
    ...     y[t] = 0.8 * y[t - 1] * (1 - G) - 0.6 * y[t - 1] * G + rng.normal()
    >>> fit = sp.star(y)
    >>> isinstance(fit, sp.STARResult), list(fit.params.index)[-2:]
    (True, ['gamma', 'c'])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    model: str
    orders: Tuple[int, int]
    delay: int
    gamma_scaled: float
    ssr: float
    sigma2: float
    r2: float
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int
    n_params: int
    vce: str
    converged: bool
    threshold_name: str
    name: str
    transition: pd.Series = field(repr=False)
    fitted: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("terasvirta1994specification",)

    def _paths(
        self, start: np.ndarray, shocks: np.ndarray, z: Optional[np.ndarray]
    ) -> np.ndarray:
        st = self._state
        b1, b2 = st["b1"], st["b2"]
        c0 = st["constant"]
        gamma, c = float(self.params["gamma"]), float(self.params["c"])
        paths, steps = shocks.shape
        m = start.size
        y = np.empty((paths, m + steps))
        y[:, :m] = start
        for t in range(m, m + steps):
            mu = []
            for b, lags in ((b1, st["lags1"]), (b2, st["lags2"])):
                val = np.full(paths, b[0] if c0 else 0.0)
                for bj, j in zip(b[int(c0) :], lags):
                    val = val + bj * y[:, t - j]
                mu.append(val)
            zt = y[:, t - self.delay] if z is None else np.full(paths, z[t - m])
            G = core.transition(_KINDS[self.model], zt, gamma, c)[0]
            y[:, t] = mu[0] * (1.0 - G) + mu[1] * G + shocks[:, t - m]
        return y[:, m:]

    def skeleton(self, n: int = 500, burnin: int = 500) -> np.ndarray:
        """Path of the model with the errors set to zero, started at the
        first observations."""
        if self._state["z"] is not None:
            raise MethodIncompatibility(
                "STARResult.skeleton: the transition variable is outside the "
                "model, so the path of y alone is not defined.",
                recovery_hint="Use forecast(threshold_future=...).",
            )
        n = check_int(n, "n", "skeleton", 1)
        burnin = check_int(burnin, "burnin", "skeleton")
        m = self._state["start"]
        path = self._paths(self._state["y"][:m], np.zeros((1, n + burnin)), None)
        return np.asarray(path[0, burnin:])

    def forecast(
        self,
        horizon: int = 10,
        level: Levels = (80, 95),
        *,
        n_paths: int = 5000,
        seed: Optional[int] = 0,
        errors: str = "normal",
        threshold_future: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Forecasts and prediction intervals by simulation.

        Parameters
        ----------
        horizon : int, default 10
        level : float or tuple, default (80, 95)
        n_paths : int, default 5000
        seed : int, optional
        errors : {'normal', 'resample'}, default 'normal'
            Normal errors with variance ``sigma2``, or draws from the
            centred residuals.
        threshold_future : sequence of float, optional
            Future values of an external transition variable.

        Returns
        -------
        pandas.DataFrame
            ``forecast`` (mean of the paths), ``median`` and the interval
            bounds, with the estimates taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        check_choice(errors, "errors", "forecast", ("normal", "resample"))
        levels = normalise_levels(level)
        y, z = self._state["y"], self._state["z"]
        path_z = None
        if z is not None:
            known = z[y.size - self.delay :]
            extra = np.zeros(0)
            if threshold_future is not None:
                extra = np.asarray(threshold_future, float).ravel()
            if horizon - known.size > extra.size:
                raise MethodIncompatibility(
                    f"forecast: {horizon - known.size} future value(s) of "
                    f"{self.threshold_name!r} are needed.",
                    recovery_hint="Pass them as threshold_future=.",
                )
            path_z = np.concatenate([known, extra])[:horizon]
        rng = np.random.default_rng(seed)
        if errors == "normal":
            e = np.sqrt(self.sigma2) * rng.standard_normal((n_paths, horizon))
        else:
            res = self.residuals.to_numpy(float)
            e = rng.choice(res - res.mean(), size=(n_paths, horizon))
        m = self._state["start"]
        paths = self._paths(y[y.size - m :], e, path_z)
        out = forecast_frame(
            paths.mean(axis=0),
            levels,
            bounds=path_quantiles(paths, levels),
            index=future_index(self._state["index"], y.size, horizon),
        )
        out.insert(1, "median", np.median(paths, axis=0))
        return out

    def summary(self) -> str:
        """Model, fit and coefficients."""
        form = (
            "1 / (1 + exp(-gamma (z - c)))"
            if self.model == "lstar"
            else "1 - exp(-gamma (z - c)^2)"
        )
        lines = [
            f"{self.model.upper()} of {self.name}: orders {self.orders}, "
            f"transition on {self.threshold_name} lagged {self.delay}",
            f"G = {form}; gamma in units of z's spread " f"{self.gamma_scaled:.4g}",
            f"n = {self.n_obs}, SSR {self.ssr:.6g}, error variance "
            f"{self.sigma2:.6g}, R2 {self.r2:.4f}",
            f"log-likelihood {self.log_likelihood:.4f}, AIC {self.aic:.4f}, "
            f"BIC {self.bic:.4f}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"STARResult(model={self.model!r}, orders={self.orders}, "
            f"gamma={self.params['gamma']:.6g}, c={self.params['c']:.6g}, "
            f"n_obs={self.n_obs})"
        )


def _lag_list(value: Any, name: str, fn: str) -> List[int]:
    """An order ``p`` (lags 1..p) or an explicit list of lags."""
    if isinstance(value, (list, tuple, np.ndarray, range)):
        lags = [check_int(v, name, fn, 1) for v in value]
        if len(set(lags)) != len(lags):
            raise MethodIncompatibility(
                f"{fn}: {name} repeats a lag: {lags}.",
                recovery_hint="List each lag once.",
            )
        return sorted(lags)
    return list(range(1, check_int(value, name, fn) + 1))


def external_series(
    threshold_var: Any, data: Optional[pd.DataFrame], full_size: int, fn: str
) -> Tuple[np.ndarray, str]:
    """An external transition variable as an array as long as the input."""
    if isinstance(threshold_var, str):
        if data is None or threshold_var not in data.columns:
            raise MethodIncompatibility(
                f"{fn}: threshold_var={threshold_var!r} is not a column of data.",
                recovery_hint="Pass data= with that column, or the series itself.",
            )
        raw, label = data[threshold_var].to_numpy(float), threshold_var
    else:
        raw = np.asarray(threshold_var, dtype=float).ravel()
        label = str(getattr(threshold_var, "name", None) or "z")
    if raw.size != full_size:
        raise MethodIncompatibility(
            f"{fn}: threshold_var has {raw.size} values, the series has "
            f"{full_size}.",
            recovery_hint="Both must cover the same periods.",
        )
    return raw, label


@records_call("star")
def star(
    y: Any,
    order: Union[int, Sequence[int]] = 1,
    delay: int = 1,
    model: str = "lstar",
    *,
    data: Optional[pd.DataFrame] = None,
    order_high: Union[int, Sequence[int], None] = None,
    threshold_var: Any = None,
    constant: bool = True,
    trim: Union[float, Tuple[float, float]] = 0.1,
    start: Optional[Tuple[float, float]] = None,
    vce: str = "ols",
) -> STARResult:
    """Smooth-transition autoregression (LSTAR or ESTAR).

    ===========================================  ============================
    Call                                         Reference
    ===========================================  ============================
    ``sp.star(y, 2, delay=2)``                   ``tsDyn::lstar(y, m=2,
                                                 mTh=c(0, 1))``
    ``sp.star(y, 2, vce="robust")``              Stata ``nl (...), vce(robust)``
    ===========================================  ============================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    order : int or list of int, default 1
        Autoregressive order of the first regime, or the list of its lags;
        also of the second one unless ``order_high`` is given.
    delay : int, default 1
        The transition variable is ``y_{t-d}``.
    model : {'lstar', 'estar'}, default 'lstar'
        Logistic or exponential transition.
    data : pandas.DataFrame, optional
    order_high : int or list of int, optional
        Order or lags of the second regime (``G`` near 1).
    threshold_var : array-like or str, optional
        Another series as the transition variable, also lagged ``delay``.
    constant : bool, default True
        A constant in each regime.
    trim : float or pair, default 0.1
        The starting grid for ``c`` runs between these quantiles of the
        transition variable.
    start : tuple of float, optional
        ``(gamma, c)`` to start from in place of the grid search.
    vce : {'ols', 'robust'}, default 'ols'
        Gauss-Newton covariance, or its heteroskedasticity-robust version
        with the factor ``n / (n - k)`` (Stata ``nl``).

    Returns
    -------
    STARResult

    Raises
    ------
    MethodIncompatibility
        Unknown options, or lags that are not whole numbers.
    DataInsufficient
        Too few observations for the number of parameters.
    IdentificationFailure
        No ``(gamma, c)`` on the grid identifies the coefficients.

    Notes
    -----
    The sum of squares is profiled on ``(gamma, c)`` and minimised from
    the best points of a grid and, for an LSTAR, from the best steps, with
    a break tried between every two observed values. In samples of a few
    hundred a step often fits better than the gradual transition that made
    the data; the warning then names the best gradual fit, which ``start=``
    keeps. Test linearity first with
    :func:`statspai.star_test`: under a linear model ``gamma`` and ``c``
    are not identified, and the t-ratio of ``gamma`` is not a test of
    linearity. When ``gamma`` is large, few observations lie on the slope,
    its standard error is large, and :func:`statspai.tar` fits as well.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> y = np.zeros(500)
    >>> for t in range(1, 500):
    ...     G = 1 - np.exp(-0.8 * y[t - 1] ** 2)
    ...     y[t] = 1.1 * y[t - 1] * (1 - G) + 0.2 * y[t - 1] * G + rng.normal()
    >>> fit = sp.star(y, model="estar", constant=False)
    >>> list(fit.params.index)
    ['inner:L1', 'outer:L1', 'gamma', 'c']

    References
    ----------
    [@terasvirta1994specification], [@luukkonen1988testing]
    """
    check_choice(model, "model", "star", tuple(_KINDS))
    check_choice(vce, "vce", "star", ("ols", "robust"))
    delay = check_int(delay, "delay", "star", 1)
    trim_ab = check_trim(trim, "star")
    lags1 = _lag_list(order, "order", "star")
    lags2 = lags1 if order_high is None else _lag_list(order_high, "order_high", "star")
    values, index, name = read_series(y, data, fn="star")
    n = values.size
    z_full, z_name = values, name
    z_ext = None
    if threshold_var is not None:
        src = data[y] if data is not None and isinstance(y, str) else y
        raw_y = np.asarray(src, dtype=float).ravel()
        raw, z_name = external_series(threshold_var, data, raw_y.size, "star")
        first = int(np.flatnonzero(np.isfinite(raw_y))[0])
        z_full = z_ext = raw[first : first + n]
    m = max(lags1 + lags2 + [delay])
    k = len(lags1) + len(lags2) + 2 * int(constant) + 2
    if n - m < k + 5:
        raise DataInsufficient(
            f"star: {n} observations are too few for {k} parameters.",
            recovery_hint="Lower the orders or use a longer series.",
        )
    if len(lags1) + int(constant) == 0 and len(lags2) + int(constant) == 0:
        raise MethodIncompatibility(
            "star: the model has no regressors.",
            recovery_hint="Give a positive order or constant=True.",
        )
    lags = lag_matrix(values, m, m)
    ones = np.ones((n - m, 1))

    def design(which: List[int]) -> np.ndarray:
        cols = lags[:, [j - 1 for j in which]]
        return np.hstack([ones, cols]) if constant else cols

    Y = values[m:]
    z = z_full[m - delay : n - delay]
    if not np.all(np.isfinite(z)):
        raise MethodIncompatibility(
            "star: threshold_var has missing or infinite values in the sample.",
            recovery_hint="Use a stretch where both series are observed.",
        )
    if np.ptp(z) == 0:
        raise DataInsufficient(
            "star: the transition variable is constant.",
            recovery_hint="Check the column.",
        )
    if start is not None:
        g0, c0 = float(start[0]), float(start[1])
        if not (g0 > 0 and z.min() <= c0 <= z.max()):
            raise MethodIncompatibility(
                f"star: start={start!r} needs gamma > 0 and c inside the range "
                "of the transition variable.",
                recovery_hint="Drop start= to use the grid search.",
            )
        start = (g0, c0)
    prof = core.Profile(Y[:, None], design(lags1), design(lags2), z, _KINDS[model])
    opt = core.search(prof, trim_ab, start=start)
    if not opt["ok"]:
        raise IdentificationFailure(
            "star: no smoothness and location on the grid identify the "
            "coefficients of both regimes.",
            recovery_hint="Lower the orders.",
        )
    p = prof.parts(opt["gamma"], opt["c"])
    converged = opt["gradient"] < 1e-5
    if opt["edge_gamma_high"]:
        warnings.warn(
            "star: gamma ran to the top of its search range; the transition "
            "is a step and gamma has no finite estimate. Use sp.tar."
            + core.interior_hint(opt),
            ConvergenceWarning,
            stacklevel=3,
        )
    elif opt["edge_gamma_low"] or opt["edge_c"] or not converged:
        warnings.warn(
            "star: the minimum is at the edge of the search range or was not "
            "reached; the transition is not identified by these data. Test "
            "linearity with sp.star_test.",
            ConvergenceWarning,
            stacklevel=3,
        )
        converged = False
    J = core.jacobian(p)[:, 0, :]
    e = p["E"][:, 0]
    T = n - m
    ssr = float(e @ e)
    s2 = ssr / (T - k)
    col = np.sqrt(np.sum(J * J, axis=0))
    labels = []
    first_name, second_name = (
        ("low", "high") if model == "lstar" else ("inner", "outer")
    )
    for reg, which in ((first_name, lags1), (second_name, lags2)):
        labels += ([f"{reg}:_cons"] if constant else []) + [
            f"{reg}:L{j}" for j in which
        ]
    labels += ["gamma", "c"]
    V: np.ndarray = np.full((k, k), np.nan)
    if np.all(col > 0):
        Js = J / col
        JJ = Js.T @ Js
        if np.linalg.cond(JJ) < 1e14:
            inv = np.linalg.inv(JJ)
            if vce == "ols":
                V = s2 * inv
            else:
                V = T / (T - k) * inv @ ((Js * (e * e)[:, None]).T @ Js) @ inv
            V = V / np.outer(col, col)
    if np.isnan(V).any():
        warnings.warn(
            "star: the Jacobian is singular at the estimates; standard errors "
            "set to NaN.",
            ConvergenceWarning,
            stacklevel=3,
        )
    b = p["B"][:, 0]
    q1 = len(lags1) + int(constant)
    theta = np.concatenate([b, [opt["gamma"], opt["c"]]])
    ll = -0.5 * T * (1.0 + np.log(2.0 * np.pi) + np.log(ssr / T))
    idx = pd.RangeIndex(m, n) if index is None else index[m:]
    centred = Y - Y.mean() if constant else Y
    return STARResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        model=model,
        orders=(max(lags1, default=0), max(lags2, default=0)),
        delay=delay,
        gamma_scaled=opt["gamma_scaled"],
        ssr=ssr,
        sigma2=s2,
        r2=float(1.0 - ssr / float(centred @ centred)),
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * (k + 1)),
        bic=float(-2.0 * ll + np.log(T) * (k + 1)),
        n_obs=T,
        n_params=k,
        vce=vce,
        converged=converged,
        threshold_name=z_name,
        name=name,
        transition=pd.Series(p["G"], index=idx),
        fitted=pd.Series(Y - e, index=idx),
        residuals=pd.Series(e, index=idx),
        _state={
            "y": values,
            "z": z_ext,
            "index": index,
            "b1": b[:q1],
            "b2": b[q1:],
            "lags1": lags1,
            "lags2": lags2,
            "constant": bool(constant),
            "start": m,
        },
    )
