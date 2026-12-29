"""Efficient single-equation estimators of a cointegrating regression.

Least squares is superconsistent in ``y_t = d_t'a + x_t'b + u_t`` with
``x_t`` integrated of order one, but its limit is not normal when ``u_t``
is correlated with the innovations of ``x_t``. FMOLS, CCR and DOLS remove
the dependence, so that t and Wald statistics have their usual limits.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from .lrvar import _ANDREWS, _bw_newey_west, _kernel_weights
from .var import _consecutive_rows, _refuse_repeated_dates

__all__ = ["cointreg", "CointRegResult"]

_METHODS = ("fmols", "ccr", "dols")
_TRENDS = {"n": 0, "c": 1, "ct": 2, "ctt": 3}
_TREND_NAMES = [INTERCEPT, "trend", "trend2"]
_KERNELS = ("bartlett", "parzen", "qs", "none")
_RULES = ("nwfixed", "rule", "andrews", "newey-west")
_VCE = ("rescaled", "hac", "ols")


class CointRegResult(EconometricResults):
    """Result of :func:`sp.cointreg`: the cointegrating regression as a
    coefficient table, with the long-run quantities behind it.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(200, 2))
    >>> x = np.cumsum(e[:, 1])
    >>> d = pd.DataFrame({"y": 1 + 2 * x + e[:, 0] + 0.5 * e[:, 1], "x": x})
    >>> fit = sp.cointreg(d, "y", "x")
    >>> sorted(fit.long_run)
    ['bandwidth', 'lrse', 'omega', 'one_sided']
    """

    @property
    def long_run(self) -> Dict[str, Any]:
        """``lrse``, the long-run standard error of the equation given the
        regressors; ``omega`` and ``one_sided``, the two-sided long-run
        covariance of ``(u, dx)`` and the one-sided sum
        ``sum_{j>=0} E v_{t-j} v_t'`` (``None`` for DOLS); ``bandwidth``."""
        info = self.model_info
        return {k: info[k] for k in ("lrse", "omega", "one_sided", "bandwidth")}


def _pick(value: Any, allowed: Sequence[str], arg: str) -> str:
    if value not in allowed:
        raise MethodIncompatibility(
            f"cointreg: {arg}= must be one of {list(allowed)}, got {value!r}.",
            recovery_hint=f"Pick one of {list(allowed)}.",
        )
    return str(value)


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    out: np.ndarray = _lstsq(X, y, rcond=None)[0]
    return out


def _andrews(v: np.ndarray, kernel: str) -> float:
    """Plug-in bandwidth of Andrews (1991) with an AR(1) for each series.

    The series are residuals and innovations of mean zero, so the AR(1) has
    no intercept; :func:`sp.lrvar`, for data with a mean, fits one.
    """
    lag, lead = v[:-1], v[1:]
    rho = (lag * lead).sum(axis=0) / (lag * lag).sum(axis=0)
    if np.any(np.abs(rho) >= 1.0):
        raise MethodIncompatibility(
            "cointreg: an innovation series is not stationary, so the Andrews "
            "bandwidth is not defined.",
            recovery_hint="Check that x is integrated of order one, or pass a "
            "number in bandwidth=.",
        )
    s4 = np.mean((lead - rho * lag) ** 2, axis=0) ** 2
    const, q = _ANDREWS[kernel]
    top = 4.0 * rho**2 * s4
    if q == 1:
        top = top / ((1.0 - rho) ** 6 * (1.0 + rho) ** 2)
    else:
        top = top / (1.0 - rho) ** 8
    ratio = float(top.sum() / np.sum(s4 / (1.0 - rho) ** 4))
    return float(const * (ratio * v.shape[0]) ** (1.0 / (2 * q + 1)))


def _bandwidth(
    spec: Union[str, float], v: np.ndarray, kernel: str, prewhite: int
) -> float:
    """Scale ``S`` of the kernel weights ``k(j / S)``."""
    n = v.shape[0]
    if kernel == "none":
        return float("nan")
    if isinstance(spec, str):
        rule = _pick(spec, _RULES, "bandwidth")
        if rule == "nwfixed":
            return float(4.0 * (n / 100.0) ** (2.0 / 9.0))
        if rule == "rule":
            return float(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)) + 1.0)
        if rule == "andrews":
            return _andrews(v, kernel)
        return _bw_newey_west(v, kernel, n, prewhite)
    if isinstance(spec, bool) or not float(spec) > 0.0 or not np.isfinite(spec):
        raise MethodIncompatibility(
            f"cointreg: bandwidth= must be positive or a rule, got {spec!r}.",
            recovery_hint=f"Rules: {list(_RULES)}. For the Bartlett kernel with "
            "L lags pass L + 1.",
        )
    return float(spec)


def _long_run(
    v: np.ndarray, kernel: str, bandwidth: Union[str, float], prewhite: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Contemporaneous covariance ``G0``, one-sided ``sum_{j>=0} E v_{t-j}
    v_t'``, two-sided long-run covariance and the bandwidth.

    The divisor is the number of rows throughout. With ``prewhite`` a VAR(p)
    with intercept is fitted first. For ``v_t = A v_{t-1} + e_t`` and
    ``R = (I - A)^{-1}`` the one-sided sum is ``R (sum_{j>=0} E e_{t-j} e_t')
    R' - R A G0``: the two-sided sum of the fitted VAR less its other side.
    Written so, and not as ``G0 + G0 A' R' + ...``, the mean of ``v`` (the
    drift of a regressor) does not enter when ``A`` is zero, and the
    coefficients are those of Stata ``cointreg, vlag(1)``. A VAR(p) is put in
    companion form.
    """
    n, m = v.shape
    G0 = v.T @ v / n
    e = v
    if prewhite:
        lagged = np.hstack([v[prewhite - j : n - j] for j in range(1, prewhite + 1)])
        lagged = np.column_stack([lagged, np.ones(n - prewhite)])
        coef = _ols(lagged, v[prewhite:])
        e = v[prewhite:] - lagged @ coef
        pm = prewhite * m
        F = np.zeros((pm, pm))  # companion matrix
        F[:m] = coef[:pm].T
        F[m:, : pm - m] = np.eye(pm - m)
        if np.max(np.abs(np.linalg.eigvals(F))) >= 1.0 - 1e-8:
            raise MethodIncompatibility(
                "cointreg: the prewhitening VAR is not stationary.",
                recovery_hint="Use a lower prewhite=, or 0; a regressor that is "
                "not integrated of order one also does this.",
            )
        Rz = np.linalg.inv(np.eye(pm) - F)
        R = Rz[:m, :m]
    bw = _bandwidth(bandwidth, e, kernel, prewhite)
    S = e.T @ e / n
    strict = np.zeros((m, m))  # sum_{j>=1} w_j e_t e_{t-j}'
    if kernel != "none":
        w = _kernel_weights(np.arange(e.shape[0]) / bw, kernel)
        for j in np.flatnonzero(np.abs(w) > 1e-12):
            if j:
                strict += w[j] * (e[j:].T @ e[:-j]) / n
    if not prewhite:
        omega, one = S + strict + strict.T, strict.T + G0
    else:
        omega = R @ (S + strict + strict.T) @ R.T
        gz = np.zeros((pm, pm))  # E z_t z_t', z_t = (v_t, ..., v_{t-p+1})
        for i in range(prewhite):
            for j in range(prewhite):
                h = abs(i - j)
                c = v[h:].T @ v[: n - h] / n  # E v_t v_{t-h}'
                gz[i * m : (i + 1) * m, j * m : (j + 1) * m] = c if i <= j else c.T
        one = R @ (S + strict.T) @ R.T - (Rz @ F @ gz)[:m, :m]
    return G0, one, 0.5 * (omega + omega.T), bw


def _lags(value: Any, arg: str) -> int:
    ok = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not ok or value < 0:
        raise MethodIncompatibility(
            f"cointreg: {arg}= must be a non-negative integer, got {value!r}.",
            recovery_hint="Or leads='aic' / 'bic' to select both orders.",
        )
    return int(value)


def _dols_design(
    D: np.ndarray, X: np.ndarray, leads: int, lags: int, first: int, last: int
) -> np.ndarray:
    """Rows ``first..last-1`` of ``(d, x, dx_{t+leads}, ..., dx_{t-lags})``."""
    dx = np.vstack([np.full((1, X.shape[1]), np.nan), np.diff(X, axis=0)])
    rows = np.arange(first, last)
    blocks = [D[rows], X[rows]] + [dx[rows + j] for j in range(leads, -lags - 1, -1)]
    return np.column_stack(blocks)


def _select_orders(
    y: np.ndarray, D: np.ndarray, X: np.ndarray, criterion: str, top: int
) -> Tuple[int, int]:
    """Leads and lags with the smallest AIC / BIC over ``0..top`` each, on
    the sample all of them share."""
    n = y.size
    first, last = top + 1, n - top
    T = last - first
    best, choice = np.inf, (0, 0)
    for leads in range(top + 1):
        for lags in range(top + 1):
            W = _dols_design(D, X, leads, lags, first, last)
            e = y[first:last] - W @ _ols(W, y[first:last])
            penalty = 2.0 if criterion == "aic" else np.log(T)
            value = T * np.log(float(e @ e) / T) + penalty * W.shape[1]
            if value < best - 1e-10:
                best, choice = value, (leads, lags)
    return choice


@records_call("cointreg")
def cointreg(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    method: str = "fmols",
    trend: str = "c",
    x_trend: Optional[str] = None,
    kernel: str = "bartlett",
    bandwidth: Union[str, float] = "nwfixed",
    prewhite: int = 0,
    leads: Union[int, str] = 1,
    lags: Optional[int] = None,
    max_order: Optional[int] = None,
    vce: str = "rescaled",
    df_adjust: Optional[bool] = None,
    first_step_sample: str = "common",
    time: Optional[str] = None,
    alpha: float = 0.05,
) -> CointRegResult:
    """Cointegrating regression by FMOLS, CCR or DOLS.

    Estimates ``y_t = d_t'a + x_t'b + u_t`` for series that are integrated
    of order one and cointegrated, with standard errors that are valid for
    ordinary z and Wald tests. Counterpart of Stata's ``cointreg``
    [@wang2012long] and of R ``cointReg``.

    Parameters
    ----------
    data : DataFrame
        The series in time order (or give ``time=``), without gaps.
    y : str
        Dependent variable.
    x : str or list of str
        The integrated regressors.
    method : {'fmols', 'ccr', 'dols'}, default 'fmols'
        ``'fmols'``: fully modified least squares [@phillips1990statistical],
        which subtracts from ``y`` the part of ``u`` that goes with the
        innovations of ``x`` and from the cross product the remaining bias.
        ``'ccr'``: canonical cointegrating regression
        [@park1992canonical], which transforms ``y`` and ``x`` and runs
        least squares. ``'dols'``: dynamic least squares
        [@stock1993simple; @saikkonen1991asymptotically], which adds leads
        and lags of the differences of ``x``.
    trend : {'n', 'c', 'ct', 'ctt'}, default 'c'
        Deterministic terms of the equation: none, constant, linear trend,
        quadratic trend. The trend is ``1, 2, ...``.
    x_trend : {'n', 'c', 'ct', 'ctt'}, optional
        Deterministic terms of the regressors, removed from them before
        their innovations are taken (``'fmols'`` and ``'ccr'``; Stata
        ``xtrend()``). Default: ``trend``. R ``cointReg`` uses ``'c'``
        whatever the equation has.
    kernel : {'bartlett', 'parzen', 'qs', 'none'}, default 'bartlett'
        Kernel of the long-run covariance; ``'none'`` keeps the
        contemporaneous covariance only and is for ``prewhite > 0``.
    bandwidth : float or str, default 'nwfixed'
        Scale ``S`` of the kernel: lag ``j`` has weight ``k(j / S)``.
        ``'nwfixed'`` is ``4 (T/100)^(2/9)`` (Stata ``cointreg,
        bmeth(nwfixed)``), ``'rule'`` the same rounded down plus one (an
        integer number of Newey-West lags), ``'andrews'`` and
        ``'newey-west'`` the plug-in rules of :func:`sp.lrvar`. The
        default of Stata's ``cointreg`` is ``bmeth(neweyw)``, which is not
        checked against any of these rules (``sp.from_stata`` refuses it),
        so give ``bmeth()`` in Stata when comparing.
    prewhite : int, default 0
        Order of the prewhitening VAR (Stata ``vlag()``).
    leads, lags : int, default 1 and ``leads``
        Leads and lags of ``dx`` for ``'dols'``; ``dx_t`` itself always
        enters. ``leads='aic'`` or ``'bic'`` selects both orders, each from
        ``0..max_order``, on the sample they share.
    max_order : int, optional
        Largest order tried by the selection. Default ``min((T - K) / 3,
        12 (T/100)^(1/4))`` rounded down and at most 8.
    vce : {'rescaled', 'hac', 'ols'}, default 'rescaled'
        Standard errors of ``'dols'``: the least-squares covariance with
        the long-run variance of the residuals in the place of their
        variance; the Newey-West sandwich with the chosen kernel; or least
        squares (valid only without serial correlation).
    df_adjust : bool, optional
        Multiply the variance by ``T / (T - K)``. Default: ``True`` for
        ``'dols'`` (Stata), ``False`` for the other two.
    first_step_sample : {'common', 'all'}, default 'common'
        Rows of the least-squares regression that gives the residuals for
        ``'fmols'`` and ``'ccr'``: the ``T - 1`` rows that have a
        difference (Stata), or all ``T`` (R ``cointReg``).
    time : str, optional
        Column to sort by.
    alpha : float, default 0.05
        Level of the confidence intervals.

    Returns
    -------
    CointRegResult
        Coefficient table (normal inference) with ``long_run`` (long-run
        standard error, covariances, bandwidth). For ``'dols'`` the
        coefficients of the leads and lags are in
        ``model_info['short_run']``.

    Notes
    -----
    A cointegrating relation is assumed, not tested: test it with
    :func:`sp.engle_granger`, :func:`sp.phillips_ouliaris` or
    :func:`sp.johansen`. The regressors must not be cointegrated among
    themselves.

    Against Stata ``cointreg`` (st0272): estimates and standard errors are
    the same for ``nwfixed``, a fixed or the Andrews bandwidth, and with
    ``vlag(1)``. Differences: ``dlead(p) dlag(q)`` there put ``p`` lags
    and ``q`` leads into the equation, the reverse of their names;
    ``nodivn`` with ``est(dols)`` inflates its standard errors by
    ``sqrt(T)``; its Newey-West automatic bandwidth uses another pilot lag
    than :func:`sp.lrvar`. R ``cointRegFM`` multiplies
    the one-sided covariance by ``T`` in the bias correction where the sums run
    over ``T - 1`` rows, a difference of order ``1/T`` in the coefficients
    only.

    See Also
    --------
    statspai.lrvar : the long-run variance itself.
    statspai.ardl : long-run coefficients of an autoregressive
        distributed-lag model.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(300, 2))
    >>> x = np.cumsum(e[:, 1])
    >>> d = pd.DataFrame({"y": 1 + 2 * x + e[:, 0] + 0.5 * e[:, 1], "x": x})
    >>> fit = sp.cointreg(d, "y", "x", method="fmols")
    >>> bool(abs(fit.params["x"] - 2) < 0.05)
    True
    >>> dols = sp.cointreg(d, "y", "x", method="dols", leads=2, lags=2)
    >>> int(dols.data_info["n_obs"])
    295

    References
    ----------
    [@phillips1990statistical], [@park1992canonical], [@stock1993simple],
    [@saikkonen1991asymptotically], [@wang2012long]
    """
    method = _pick(method, _METHODS, "method")
    trend = _pick(trend, tuple(_TRENDS), "trend")
    x_trend = trend if x_trend is None else _pick(x_trend, tuple(_TRENDS), "x_trend")
    kernel = _pick(kernel, _KERNELS, "kernel")
    vce = _pick(vce, _VCE, "vce")
    sample = _pick(first_step_sample, ("common", "all"), "first_step_sample")
    prewhite = _lags(prewhite, "prewhite")
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"cointreg: alpha= must lie in (0, 1), got {alpha!r}.",
            recovery_hint="0.05 gives 95% intervals.",
        )
    if method != "dols" and vce != "rescaled":
        raise MethodIncompatibility(
            f"cointreg: vce={vce!r} applies to method='dols'.",
            recovery_hint="FMOLS and CCR have one standard error, from the "
            "long-run variance.",
        )
    names = [x] if isinstance(x, str) else list(x)
    wanted = [y, *names] + ([time] if time is not None else [])
    absent = [c for c in wanted if c not in data.columns]
    if absent:
        raise MethodIncompatibility(
            f"cointreg: {absent} are not columns of data.",
            recovery_hint="Check y=, x= and time=.",
        )
    if not names or len(set([y, *names])) < len(names) + 1:
        raise MethodIncompatibility(
            "cointreg: x= needs at least one regressor, each once, without y.",
            recovery_hint="Pass the names of the integrated regressors.",
        )
    frame = data
    if time is not None:
        _refuse_repeated_dates(data[time], time, "cointreg")
        frame = data.sort_values(time).set_index(time)
    Z = _consecutive_rows(frame[[y, *names]], "cointreg").to_numpy(dtype=float)
    yv, X = Z[:, 0], Z[:, 1:]
    n, m = X.shape
    t = np.arange(1, n + 1, dtype=float)
    poly = np.column_stack([np.ones(n), t, t**2])
    D = poly[:, : _TRENDS[trend]]
    kd = D.shape[1]
    adjust = (method == "dols") if df_adjust is None else bool(df_adjust)
    if n < kd + 2 * m + 5:
        raise DataInsufficient(
            f"cointreg: {n} periods are too few for {m} regressor(s).",
            recovery_hint="Use a longer sample.",
        )

    info: Dict[str, Any] = {
        "model_type": "Cointegrating regression",
        "method": {"fmols": "FMOLS", "ccr": "CCR", "dols": "DOLS"}[method],
        "dependent_var": y,
        "trend": trend,
        "kernel": kernel,
        "prewhite": prewhite,
        "df_adjust": adjust,
    }
    if method == "dols":
        theta, V, extra = _fit_dols(
            yv, D, X, names, kernel, bandwidth, prewhite, leads, lags, max_order, vce
        )
        info.update(extra)
        info["vce"] = vce
        rows = int(extra["n_rows"])
        n_coef = int(extra["n_coef"])
    else:
        Dx = poly[:, : _TRENDS[x_trend]]
        theta, V, extra = _fit_modified(
            method, yv, D, X, Dx, sample, kernel, bandwidth, prewhite
        )
        info.update(extra)
        info["x_trend"] = x_trend
        info["first_step_sample"] = sample
        rows, n_coef = n - 1, kd + m
    if adjust:
        factor = rows / (rows - n_coef)
        V = V * factor
        info["lrse"] = float(info["lrse"] * np.sqrt(factor))
    labels = _TREND_NAMES[:kd] + names
    order = list(range(kd, kd + m)) + list(range(kd))
    labels = [labels[i] for i in order]
    theta, V = theta[order], V[np.ix_(order, order)]
    resid = yv - X @ theta[:m] - D @ theta[m:]
    tss = float(np.sum((yv - yv.mean()) ** 2)) if kd else float(yv @ yv)
    info["se_type"] = {
        "rescaled": f"long-run variance ({kernel} kernel)",
        "hac": f"HAC ({kernel} kernel)",
        "ols": "classical (iid)",
    }[vce]
    return CointRegResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        model_info={**info, "alpha": float(alpha)},
        data_info={
            "n_obs": rows,
            "nobs": rows,
            "inference": "z",
            "df_resid": rows - n_coef,
            "var_cov": V,
            "var_names": labels,
            "residuals": resid,
        },
        diagnostics={
            "long_run_se": info["lrse"],
            "bandwidth": info["bandwidth"],
            "r_squared": 1.0 - float(resid @ resid) / tss,
        },
    )


def _fit_modified(
    method: str,
    y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    Dx: np.ndarray,
    sample: str,
    kernel: str,
    bandwidth: Union[str, float],
    prewhite: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """FMOLS and CCR on rows ``2..T``; coefficients ordered ``(d, x)``."""
    n, m = X.shape
    kd = D.shape[1]
    W = np.column_stack([D, X])
    span = slice(None) if sample == "all" else slice(1, None)
    if _matrix_rank(W[1:] / np.linalg.norm(W[1:], axis=0)) < W.shape[1]:
        raise IdentificationFailure(
            "cointreg: the regressors are collinear.",
            recovery_hint="Drop the regressor that repeats the others or the trend.",
        )
    first = _ols(W[span], y[span])
    u = y - W @ first
    ex = X - Dx @ _ols(Dx, X) if Dx.shape[1] else X
    v = np.column_stack([u[1:], np.diff(ex, axis=0)])
    G0, one, omega, bw = _long_run(v, kernel, bandwidth, prewhite)
    g = np.linalg.solve(omega[1:, 1:], omega[1:, 0])
    lr2 = float(omega[0, 0] - omega[0, 1:] @ g)
    if not lr2 > 0.0:
        raise IdentificationFailure(
            "cointreg: the long-run variance of the equation given its "
            "regressors is not positive.",
            recovery_hint="Use the Bartlett, Parzen or qs kernel, a shorter "
            "bandwidth, or check for an exact relation among the series.",
        )
    W1, y1, T = W[1:], y[1:], n - 1
    if method == "fmols":
        bias = one[1:, 0] - one[1:, 1:] @ g
        bread = np.linalg.inv(W1.T @ W1)
        cross = W1.T @ (y1 - v[:, 1:] @ g)
        cross[kd:] -= T * bias
        theta = bread @ cross
    else:
        M = np.linalg.solve(G0, one[1:].T)  # G0^{-1} sum_{j>=0} E v_t dx_{t-j}'
        shift = M @ first[kd:] + np.concatenate([[0.0], g])
        Ws = np.column_stack([D[1:], X[1:] - v @ M])
        bread = np.linalg.inv(Ws.T @ Ws)
        theta = bread @ (Ws.T @ (y1 - v @ shift))
    extra = {
        "lrse": float(np.sqrt(lr2)),
        "omega": omega,
        "one_sided": one,
        "bandwidth": bw,
        "ols_params": first,
    }
    return theta, lr2 * bread, extra


def _fit_dols(
    y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    names: List[str],
    kernel: str,
    bandwidth: Union[str, float],
    prewhite: int,
    leads: Union[int, str],
    lags: Optional[int],
    max_order: Optional[int],
    vce: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """DOLS; coefficients of ``(d, x)`` and the short-run part apart."""
    n, m = X.shape
    kd = D.shape[1]
    extra: Dict[str, Any] = {"omega": None, "one_sided": None}
    if isinstance(leads, str):
        criterion = _pick(leads, ("aic", "bic"), "leads")
        if lags is not None:
            raise MethodIncompatibility(
                "cointreg: lags= is selected together with leads='aic' / 'bic'.",
                recovery_hint="Drop lags=, or give both orders.",
            )
        if max_order is None:
            rule = min((n - kd - m) / 3.0, 12.0 * (n / 100.0) ** 0.25, 8.0)
            # the largest equation must leave residual degrees of freedom
            room = (n - 1 - kd - 2 * m - 2) / (2.0 * m + 2.0)
            top = max(int(min(rule, room)), 0)
        else:
            top = _lags(max_order, "max_order")
        if n - 2 * top - 1 <= kd + m * (2 * top + 2):
            raise DataInsufficient(
                f"cointreg: max_order={top} leaves no degrees of freedom.",
                recovery_hint="Lower max_order=.",
            )
        n_lead, n_lag = _select_orders(y, D, X, criterion, top)
        extra.update(selection=criterion, max_order=top)
    else:
        n_lead = _lags(leads, "leads")
        n_lag = n_lead if lags is None else _lags(lags, "lags")
    first, last = n_lag + 1, n - n_lead
    k = kd + m * (n_lead + n_lag + 2)
    T = last - first
    if T <= k + 1:
        raise DataInsufficient(
            f"cointreg: {T} usable periods for {k} coefficients.",
            recovery_hint="Use fewer leads and lags.",
        )
    W = _dols_design(D, X, n_lead, n_lag, first, last)
    if _matrix_rank(W / np.linalg.norm(W, axis=0)) < k:
        raise IdentificationFailure(
            "cointreg: the regressors and their differences are collinear.",
            recovery_hint="Drop a regressor that repeats the others or the trend.",
        )
    theta = _ols(W, y[first:last])
    e = y[first:last] - W @ theta
    bread = np.linalg.inv(W.T @ W)
    if vce == "ols":
        lr2, bw = float(e @ e) / T, float("nan")
        V = lr2 * bread
    else:
        _, _, omega, bw = _long_run(e[:, None], kernel, bandwidth, prewhite)
        lr2 = float(omega[0, 0])
        V = lr2 * bread
        if vce == "hac":
            _, _, meat, _ = _long_run(W * e[:, None], kernel, bw, 0)
            V = T * bread @ meat @ bread
    keep = kd + m
    steps = range(n_lead, -n_lag - 1, -1)
    tags = ["D" if j == 0 else f"D.F{j}" if j > 0 else f"D.L{-j}" for j in steps]
    short = [f"{tag}.{name}" for tag in tags for name in names]
    extra.update(
        leads=n_lead,
        lags=n_lag,
        lrse=float(np.sqrt(lr2)),
        bandwidth=bw,
        n_rows=T,
        n_coef=k,
        short_run=pd.Series(theta[keep:], index=short),
    )
    return theta[:keep], V[:keep, :keep], extra
