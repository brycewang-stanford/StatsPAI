"""Two-regime threshold autoregression with its own order in each regime.

``y_t = a_0 + a_1 y_{t-1} + ... + a_{p1} y_{t-p1} + s_1 e_t``  if ``z_{t-d} <= r``
``y_t = b_0 + b_1 y_{t-1} + ... + b_{p2} y_{t-p2} + s_2 e_t``  otherwise,

with ``z`` the series itself (self-exciting, SETAR) or another series.
The threshold is searched over the observed values of ``z_{t-d}``, by
minimum AIC (with the two orders chosen at the same time) or by
conditional least squares. Conventions follow the R package TSA (Cryer
and Chan), which was run as a black box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import (
    Levels,
    forecast_frame,
    future_index,
    normalise_levels,
    path_quantiles,
    read_series,
)
from ._nlts_common import CoefMixin, check_choice, check_int, check_trim
from ._tar_core import simulate_tar
from ._tar_fit import MIN_DF, constants, orders_at, regime_fit, search_threshold

__all__ = ["tar", "tar_simulate", "TARResult"]


def _draw(
    rng: np.random.Generator,
    errors: str,
    size: Tuple[int, int],
    pool: Optional[np.ndarray],
) -> np.ndarray:
    if errors == "normal" or pool is None:
        return rng.standard_normal(size)
    return np.asarray(rng.choice(pool, size=size, replace=True))


@dataclass
class TARResult(CoefMixin):
    """Fitted threshold autoregression returned by :func:`tar`.

    Attributes
    ----------
    threshold : float
        The threshold ``r``; regime ``'low'`` is ``z_{t-d} <= r``.
    delay : int
        The delay ``d``.
    orders : tuple of int
        Autoregressive orders ``(p1, p2)`` of the two regimes, after the
        selection when there was one.
    params, std_errors : pandas.Series
        Coefficients named ``low:_cons``, ``low:L1`` ..., ``high:L1``
        ..., and their least-squares standard errors given the threshold.
    sigma2 : dict
        Error variance of each regime, residual sum of squares over
        residual degrees of freedom (TSA's ``rms1``, ``rms2``); the common
        one, twice, with ``error_variance='pooled'``.
    rss, n_regime : dict
        Residual sum of squares and observations of each regime.
    log_likelihood, aic, bic : float
        Gaussian, with a variance for each regime (``rss / n`` at the
        maximum), or one with ``error_variance='pooled'``. ``aic`` and
        ``bic`` count the coefficients, the variances and, when it was
        estimated, the threshold.
    n_params, n_obs : int
    regime : pandas.Series
        ``'low'`` / ``'high'`` for each estimation period.
    fitted, residuals, std_residuals : pandas.Series
    grid : pandas.DataFrame
        Criterion at every candidate threshold.
    delay_table : pandas.DataFrame or None
        Criterion of each delay when several were given.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-0.5, 0.3], 0.0, n=300, seed=0)
    >>> fit = sp.tar(y, p1=2, p2=2, delay=1)
    >>> isinstance(fit, sp.TARResult), fit.orders
    (True, (1, 1))
    """

    threshold: float
    delay: int
    orders: Tuple[int, int]
    params: pd.Series
    std_errors: pd.Series
    sigma2: Dict[str, float]
    rss: Dict[str, float]
    n_regime: Dict[str, int]
    log_likelihood: float
    aic: float
    bic: float
    n_params: int
    n_obs: int
    method: str
    threshold_estimated: bool
    threshold_name: str
    name: str
    regime: pd.Series = field(repr=False)
    fitted: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    std_residuals: pd.Series = field(repr=False)
    grid: pd.DataFrame = field(repr=False)
    delay_table: Optional[pd.DataFrame] = field(repr=False, default=None)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("cryer2008time",)

    def _coef(self, regime: str) -> np.ndarray:
        """Constant first, then every lag up to the regime's order."""
        p = self.orders[0 if regime == "low" else 1]
        out = np.zeros(p + 1)
        for j, key in enumerate(["_cons"] + [f"L{k}" for k in range(1, p + 1)]):
            out[j] = float(self.params.get(f"{regime}:{key}", 0.0))
        return out

    def _sigmas(self) -> Tuple[float, float]:
        return float(np.sqrt(self.sigma2["low"])), float(np.sqrt(self.sigma2["high"]))

    def _need_self_exciting(self, what: str) -> None:
        if self._state["z"] is not None:
            raise MethodIncompatibility(
                f"TARResult.{what}: the regime is set by {self.threshold_name!r}, "
                "a series outside the model, so the path of y alone is not "
                "defined.",
                recovery_hint="Use forecast(threshold_future=...).",
            )

    def skeleton(
        self,
        n: int = 500,
        burnin: int = 500,
        start: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Path of the model with the errors set to zero.

        Parameters
        ----------
        n : int, default 500
            Values returned, after ``burnin`` discarded ones.
        burnin : int, default 500
        start : sequence of float, optional
            Initial values, oldest first; default the first
            ``max(p1, p2, d)`` observations.

        Returns
        -------
        numpy.ndarray
            The trajectory. A stationary TAR usually has a skeleton that
            settles on a fixed point or a limit cycle.
        """
        self._need_self_exciting("skeleton")
        m = max(*self.orders, self.delay)
        init = self._state["y"][:m] if start is None else np.asarray(start, float)
        if init.size < m:
            raise MethodIncompatibility(
                f"TARResult.skeleton: start needs {m} values, got {init.size}.",
                recovery_hint="Give max(p1, p2, d) values, oldest first.",
            )
        n, burnin = check_int(n, "n", "skeleton", 1), check_int(
            burnin, "burnin", "skeleton"
        )
        path = simulate_tar(
            self._coef("low"),
            self._coef("high"),
            (0.0, 0.0),
            self.threshold,
            self.delay,
            init,
            np.zeros((1, n + burnin)),
        )
        return np.asarray(path[0, burnin:])

    def skeleton_limit(self, max_period: int = 100, tol: float = 1e-8) -> Dict:
        """What the skeleton settles on.

        Returns
        -------
        dict
            ``kind``: ``'fixed point'``, ``'limit cycle'``, ``'explosive'``
            or ``'none found'`` (no period up to ``max_period``);
            ``period``; ``values`` of one period.
        """
        max_period = check_int(max_period, "max_period", "skeleton_limit", 1)
        with np.errstate(over="ignore", invalid="ignore"):
            path = self.skeleton(n=3 * max_period + 1, burnin=5000)
        if not np.all(np.isfinite(path)) or np.abs(path).max() > 1e12 * (
            1.0 + float(np.abs(self._state["y"]).max())
        ):
            return {"kind": "explosive", "period": None, "values": None}
        scale = 1.0 + float(np.abs(path).max())
        for k in range(1, max_period + 1):
            if np.max(np.abs(path[k:] - path[:-k])) <= tol * scale:
                kind = "fixed point" if k == 1 else "limit cycle"
                return {"kind": kind, "period": k, "values": path[:k].copy()}
        return {"kind": "none found", "period": None, "values": None}

    def simulate(
        self,
        n: int = 500,
        burnin: int = 500,
        seed: Optional[int] = 0,
        *,
        errors: str = "normal",
        start: Optional[Sequence[float]] = None,
        shocks: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """One series of length ``n`` from the fitted model.

        Parameters
        ----------
        n, burnin : int, default 500
        seed : int, optional
        errors : {'normal', 'resample'}, default 'normal'
            Standard normal errors, or draws from the standardised
            residuals (centred).
        start : sequence of float, optional
            Initial values; default the first observations.
        shocks : sequence of float, optional
            ``burnin + n`` standardised errors to use instead.
        """
        self._need_self_exciting("simulate")
        check_choice(errors, "errors", "simulate", ("normal", "resample"))
        n, burnin = check_int(n, "n", "simulate", 1), check_int(
            burnin, "burnin", "simulate"
        )
        m = max(*self.orders, self.delay)
        init = self._state["y"][:m] if start is None else np.asarray(start, float)
        if init.size < m:
            raise MethodIncompatibility(
                f"TARResult.simulate: start needs {m} values, got {init.size}.",
                recovery_hint="Give max(p1, p2, d) values, oldest first.",
            )
        rng = np.random.default_rng(seed)
        pool = self.std_residuals.to_numpy(float)
        if shocks is None:
            e = _draw(rng, errors, (1, n + burnin), pool - pool.mean())
        else:
            e = np.asarray(shocks, float).reshape(1, -1)
            if e.shape[1] != n + burnin:
                raise MethodIncompatibility(
                    f"TARResult.simulate: shocks has {e.shape[1]} values, "
                    f"burnin + n is {n + burnin}.",
                    recovery_hint="Pass burnin=0 when shocks covers n only.",
                )
        path = simulate_tar(
            self._coef("low"),
            self._coef("high"),
            self._sigmas(),
            self.threshold,
            self.delay,
            init,
            e,
        )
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
            Coverage of the intervals, in percent.
        n_paths : int, default 5000
            Simulated futures.
        seed : int, optional
        errors : {'normal', 'resample'}, default 'normal'
            Distribution of the errors, as in :meth:`simulate`.
        threshold_future : sequence of float, optional
            Future values of an external threshold variable; needed when
            ``horizon`` exceeds the delay.

        Returns
        -------
        pandas.DataFrame
            ``forecast`` (mean of the paths), ``median`` (what TSA's
            ``predict`` reports) and the interval bounds. The estimates
            are taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        check_choice(errors, "errors", "forecast", ("normal", "resample"))
        levels = normalise_levels(level)
        y = self._state["y"]
        z = self._state["z"]
        path_z = None
        if z is not None:
            known = z[y.size - self.delay :]
            need = horizon - known.size
            extra = np.zeros(0)
            if threshold_future is not None:
                extra = np.asarray(threshold_future, float).ravel()
            if need > extra.size:
                raise MethodIncompatibility(
                    f"forecast: {need} future value(s) of "
                    f"{self.threshold_name!r} are needed for horizon="
                    f"{horizon}.",
                    recovery_hint="Pass them as threshold_future=.",
                )
            path_z = np.concatenate([known, extra])[:horizon]
        m = max(*self.orders, self.delay)
        rng = np.random.default_rng(seed)
        pool = self.std_residuals.to_numpy(float)
        paths = simulate_tar(
            self._coef("low"),
            self._coef("high"),
            self._sigmas(),
            self.threshold,
            self.delay,
            y[y.size - m :] if m else y[:0],
            _draw(rng, errors, (n_paths, horizon), pool - pool.mean()),
            path_z,
        )
        out = forecast_frame(
            paths.mean(axis=0),
            levels,
            bounds=path_quantiles(paths, levels),
            index=future_index(self._state["index"], y.size, horizon),
        )
        out.insert(1, "median", np.median(paths, axis=0))
        return out

    def summary(self) -> str:
        """Threshold, regimes, fit and coefficients."""
        how = {"maic": "minimum AIC", "cls": "conditional least squares"}[self.method]
        src = "estimated" if self.threshold_estimated else "given"
        lines = [
            f"Threshold autoregression of {self.name}: orders {self.orders}, "
            f"delay {self.delay} ({how})",
            f"threshold {self.threshold:.6g} ({src}) on {self.threshold_name}",
            f"low regime {self.n_regime['low']} obs, variance "
            f"{self.sigma2['low']:.6g}; high regime {self.n_regime['high']} "
            f"obs, variance {self.sigma2['high']:.6g}",
            f"log-likelihood {self.log_likelihood:.4f}, AIC {self.aic:.4f}, "
            f"BIC {self.bic:.4f}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"TARResult(threshold={self.threshold:.6g}, orders={self.orders}, "
            f"delay={self.delay}, n_obs={self.n_obs})"
        )


@records_call("tar")
def tar(
    y: Any,
    p1: int = 1,
    p2: Optional[int] = None,
    delay: Union[int, Sequence[int]] = 1,
    *,
    data: Optional[pd.DataFrame] = None,
    method: str = "maic",
    order_select: Optional[bool] = None,
    threshold: Optional[float] = None,
    threshold_var: Any = None,
    constant: Union[bool, Tuple[bool, bool]] = True,
    trim: Union[float, Tuple[float, float]] = 0.1,
    error_variance: Literal["regime", "pooled"] = "regime",
) -> TARResult:
    """Two-regime threshold autoregression (TAR, SETAR).

    =============================================  ==========================
    Call                                           R
    =============================================  ==========================
    ``sp.tar(y, 4, 3, 2, trim=0.1)``               ``TSA::tar(y, 4, 3, 2,
                                                   a=.1, b=.9)``
    ``sp.tar(y, 4, 3, 2, order_select=False)``     ``order.select=FALSE``
    ``sp.tar(y, 4, 3, 2, method="cls")``           ``method="CLS"``
    ``fit.skeleton()``                             ``TSA::tar.skeleton``
    ``fit.forecast(10)``                           ``predict(fit, n.ahead=10)``
    =============================================  ==========================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    p1, p2 : int
        Autoregressive orders of the low and the high regime; the largest
        orders tried when they are selected. ``p2`` defaults to ``p1``.
        They may differ, and 0 leaves a constant only.
    delay : int or sequence of int, default 1
        ``d`` in ``z_{t-d}``. With several values the delay is chosen by
        the same criterion, on the sample common to all of them.
    data : pandas.DataFrame, optional
        Frame that holds ``y`` (and ``threshold_var``) as columns.
    method : {'maic', 'cls'}, default 'maic'
        ``'maic'`` minimises the AIC of the Gaussian likelihood with one
        error variance per regime; ``'cls'`` the total sum of squared
        residuals (conditional least squares).
    order_select : bool, optional
        Choose the orders from 0 to ``p1`` and from 0 to ``p2`` by AIC,
        jointly with the threshold. Default: yes with ``'maic'``; not
        available with ``'cls'``.
    threshold : float, optional
        A known threshold; by default it is estimated.
    threshold_var : array-like or str, optional
        Another series ``z`` that sets the regime; default ``y`` itself.
    constant : bool or pair of bool, default True
        Constants of the two regimes.
    trim : float or pair, default 0.1
        The search runs over the observed ``z`` between these quantiles;
        ``0.1`` is ``(0.1, 0.9)``. Each regime also keeps five residual
        degrees of freedom.
    error_variance : {'regime', 'pooled'}, default 'regime'
        ``'regime'``: each regime has its own error variance, as in R
        ``TSA::tar``. ``'pooled'``: one variance, the total sum of squared
        residuals over ``N`` less the number of coefficients, in the
        standard errors, the likelihood and the simulations, as Stata
        ``threshold`` reports; for ``method='cls'``, whose criterion assumes
        it.

    Returns
    -------
    TARResult
        Estimates, ``skeleton()``, ``simulate()`` and ``forecast()``.

    Raises
    ------
    MethodIncompatibility
        Unknown options, orders or delays that are not whole numbers,
        missing values inside the series.
    DataInsufficient
        No threshold leaves enough observations in both regimes.

    Notes
    -----
    The estimation sample starts at ``max(p1, p2, d) + 1`` with the orders
    that were asked for, not the selected ones, as in TSA.

    ``aic`` counts the coefficients, both variances and the threshold. TSA
    prints that number less 4 (it leaves the variances out), rounded to
    one decimal; with a regime that has no constant it still charges for
    one.

    The threshold converges at rate ``n``, so the coefficients have the
    usual distribution as if it were known; the standard errors shown are
    the least-squares ones of each regime. For a confidence interval of
    the threshold see :func:`statspai.threshold`, for tests of linearity
    :func:`statspai.tar_test`.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-0.5, 0.3, -0.4], 0.0, n=400, seed=1)
    >>> fit = sp.tar(y, p1=3, p2=3, delay=[1, 2])
    >>> fit.delay, fit.orders
    (1, (1, 2))
    >>> fit.forecast(3).shape
    (3, 6)

    References
    ----------
    [@cryer2008time], [@chan1993consistency], [@tong1980threshold]
    """
    check_choice(method, "method", "tar", ("maic", "cls"))
    check_choice(error_variance, "error_variance", "tar", ("regime", "pooled"))
    pooled = error_variance == "pooled"
    if pooled and method != "cls":
        raise MethodIncompatibility(
            "tar: error_variance='pooled' needs method='cls'; the minimum AIC "
            "criterion has one error variance per regime.",
            recovery_hint="Pass method='cls'.",
        )
    p = (check_int(p1, "p1", "tar"), check_int(p1 if p2 is None else p2, "p2", "tar"))
    const = constants(constant)
    trim_ab = check_trim(trim, "tar")
    if order_select is None:
        select = method == "maic"
    else:
        select = bool(order_select)
    if select and method == "cls":
        raise MethodIncompatibility(
            "tar: conditional least squares cannot choose orders; a longer "
            "lag always lowers the sum of squares.",
            recovery_hint="Use method='maic', or order_select=False.",
        )
    if isinstance(delay, (list, tuple, np.ndarray, range)):
        delays = [check_int(d, "delay", "tar", 1) for d in delay]
        if not delays:
            raise MethodIncompatibility(
                "tar: delay is empty.", recovery_hint="Give at least one delay."
            )
    else:
        delays = [check_int(delay, "delay", "tar", 1)]
    values, index, name = read_series(y, data, fn="tar")
    z_ext, z_name = _external(threshold_var, y, data, values.size, name)
    z = values if z_ext is None else z_ext
    if values.size - max(*p, *delays) < sum(p) + sum(const) + 2 * MIN_DF:
        raise DataInsufficient(
            f"tar: {values.size} observations are too few for orders {p}.",
            recovery_hint="Lower p1 and p2, or use a longer series.",
        )
    table = None
    d = delays[0]
    found: Dict[str, Any] = {}
    if threshold is None:
        if len(delays) > 1:
            common = max(*p, *delays)
            rows = []
            for cand in delays:
                f = search_threshold(
                    values, z, p, cand, common, const, trim_ab, method, select
                )
                rows.append(
                    {
                        "delay": cand,
                        "criterion": f["crit"],
                        "threshold": f["threshold"],
                        "p1": f["orders"][0],
                        "p2": f["orders"][1],
                    }
                )
            table = pd.DataFrame(rows)
            d = int(table.loc[table["criterion"].idxmin(), "delay"])
        start = max(*p, d)
        found = search_threshold(values, z, p, d, start, const, trim_ab, method, select)
        r = found["threshold"]
        orders = found["orders"]
        grid = found["grid"]
    else:
        if len(delays) > 1:
            raise MethodIncompatibility(
                "tar: a known threshold needs a single delay.",
                recovery_hint="Pass delay as one integer.",
            )
        r = float(threshold)
        start = max(*p, d)
        orders = orders_at(values, z, p, d, start, const, r, select)
        grid = pd.DataFrame({"threshold": [r], "criterion": [np.nan], "n_low": [-1]})
    n = values.size
    low = z[start - d : n - d] <= r
    if threshold is not None:
        grid["n_low"] = int(low.sum())
    f1 = regime_fit(values, low, start, orders[0], const[0])
    f2 = regime_fit(values, ~low, start, orders[1], const[1])
    N = n - start
    ll = -0.5 * N * (1.0 + np.log(2.0 * np.pi))
    n_coef = f1["b"].size + f2["b"].size
    if pooled:
        total = f1["rss"] + f2["rss"]
        ll -= 0.5 * N * np.log(total / N)
        common_s2 = float(total / (N - n_coef))
        for f in (f1, f2):
            f["se"] = f["se"] * np.sqrt(common_s2 / f["s2"])
            f["s2"] = common_s2
    else:
        for f in (f1, f2):
            ll -= 0.5 * f["n"] * np.log(f["rss"] / f["n"])
    k = n_coef + (1 if pooled else 2) + int(threshold is None)
    labels = [f"low:{v}" for v in f1["names"]] + [f"high:{v}" for v in f2["names"]]
    fit, res, std = np.empty(N), np.empty(N), np.empty(N)
    for rows_, f in ((low, f1), (~low, f2)):
        fit[rows_], res[rows_] = f["fit"], f["res"]
        std[rows_] = f["res"] / np.sqrt(f["s2"])
    idx = pd.RangeIndex(start, n) if index is None else index[start:]
    return TARResult(
        threshold=float(r),
        delay=d,
        orders=orders,
        params=pd.Series(np.concatenate([f1["b"], f2["b"]]), index=labels),
        std_errors=pd.Series(np.concatenate([f1["se"], f2["se"]]), index=labels),
        sigma2={"low": f1["s2"], "high": f2["s2"]},
        rss={"low": f1["rss"], "high": f2["rss"]},
        n_regime={"low": int(f1["n"]), "high": int(f2["n"])},
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * k),
        bic=float(-2.0 * ll + np.log(N) * k),
        n_params=int(k),
        n_obs=int(N),
        method=method,
        threshold_estimated=threshold is None,
        threshold_name=z_name,
        name=name,
        regime=pd.Series(np.where(low, "low", "high"), index=idx),
        fitted=pd.Series(fit, index=idx),
        residuals=pd.Series(res, index=idx),
        std_residuals=pd.Series(std, index=idx),
        grid=grid,
        delay_table=table,
        _state={"y": values, "z": z_ext, "index": index},
    )


def _external(
    threshold_var: Any, y: Any, data: Optional[pd.DataFrame], n: int, name: str
) -> Tuple[Optional[np.ndarray], str]:
    """The external threshold series aligned with the trimmed ``y``."""
    if threshold_var is None:
        return None, name
    if isinstance(threshold_var, str):
        if data is None or threshold_var not in data.columns:
            raise MethodIncompatibility(
                f"tar: threshold_var={threshold_var!r} is not a column of data.",
                recovery_hint="Pass data= with that column, or the series itself.",
            )
        label, raw = threshold_var, data[threshold_var].to_numpy(float)
    else:
        label = str(getattr(threshold_var, "name", None) or "z")
        raw = np.asarray(threshold_var, dtype=float).ravel()
    source = data[y] if data is not None and isinstance(y, str) else y
    full = np.asarray(source, dtype=float).ravel()
    if raw.size != full.size:
        raise MethodIncompatibility(
            f"tar: threshold_var has {raw.size} values, y has {full.size}.",
            recovery_hint="Both series must cover the same periods.",
        )
    first = int(np.flatnonzero(np.isfinite(full))[0])
    z = raw[first : first + n]
    if not np.all(np.isfinite(z)):
        raise MethodIncompatibility(
            "tar: threshold_var has missing or infinite values in the sample.",
            recovery_hint="Use a stretch where both series are observed.",
        )
    return z, label


def tar_simulate(
    low: Sequence[float],
    high: Sequence[float],
    threshold: float,
    delay: int = 1,
    sigma: Union[float, Tuple[float, float]] = 1.0,
    n: int = 500,
    burnin: int = 500,
    seed: Optional[int] = None,
    start: Optional[Sequence[float]] = None,
    shocks: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Simulate a two-regime threshold autoregression.

    Parameters
    ----------
    low, high : sequence of float
        Constant and lag coefficients of each regime, ``[a0, a1, ...]``.
        The two may have different lengths.
    threshold : float
        Regime ``low`` applies when ``y_{t-d} <= threshold``.
    delay : int, default 1
    sigma : float or pair, default 1.0
        Error standard deviation of each regime.
    n : int, default 500
        Length of the series.
    burnin : int, default 500
        Initial values simulated and dropped.
    seed : int, optional
    start : sequence of float, optional
        Starting values, oldest first; default zeros.
    shocks : sequence of float, optional
        ``burnin + n`` standardised errors to use instead of normal draws.

    Returns
    -------
    numpy.ndarray
        The series (``TSA::tar.sim``, ``NTS::uTAR.sim``).

    Raises
    ------
    MethodIncompatibility
        Wrong lengths, or a parameter set whose path explodes.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([0.0, 0.5], [0.0, -1.8], -1.0, sigma=(1, 2),
    ...                     n=100, seed=3)
    >>> y.shape
    (100,)

    References
    ----------
    [@cryer2008time]
    """
    a, b = np.atleast_1d(np.asarray(low, float)), np.atleast_1d(np.asarray(high, float))
    delay = check_int(delay, "delay", "tar_simulate", 1)
    n = check_int(n, "n", "tar_simulate", 1)
    burnin = check_int(burnin, "burnin", "tar_simulate")
    s = (
        (float(sigma), float(sigma))  # type: ignore[arg-type]
        if np.isscalar(sigma)
        else tuple(float(v) for v in sigma)  # type: ignore[union-attr]
    )
    if len(s) != 2 or min(s) < 0:
        raise MethodIncompatibility(
            f"tar_simulate: sigma={sigma!r} must be one or two non-negative numbers.",
            recovery_hint="sigma=(1.0, 2.0) gives each regime its own.",
        )
    m = max(a.size - 1, b.size - 1, delay)
    init = np.zeros(m) if start is None else np.asarray(start, float).ravel()
    if init.size < m:
        raise MethodIncompatibility(
            f"tar_simulate: start needs {m} values, got {init.size}.",
            recovery_hint="Give max(order, delay) values, oldest first.",
        )
    if shocks is None:
        e = np.random.default_rng(seed).standard_normal((1, n + burnin))
    else:
        e = np.asarray(shocks, float).reshape(1, -1)
        if e.shape[1] != n + burnin:
            raise MethodIncompatibility(
                f"tar_simulate: shocks has {e.shape[1]} values, burnin + n is "
                f"{n + burnin}.",
                recovery_hint="Pass burnin=0 when shocks covers n only.",
            )
    with np.errstate(over="ignore", invalid="ignore"):
        y = simulate_tar(a, b, (s[0], s[1]), float(threshold), delay, init, e)[0]
    if not np.all(np.isfinite(y)):
        raise MethodIncompatibility(
            "tar_simulate: the simulated path explodes.",
            recovery_hint="The parameters do not define a stationary model.",
        )
    return np.asarray(y[burnin:])
