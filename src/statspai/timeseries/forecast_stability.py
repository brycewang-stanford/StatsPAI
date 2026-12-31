"""Conditional and time-varying tests of equal predictive accuracy.

* :func:`gw_test` — the Giacomini-White test of *conditional* equal
  predictive accuracy: the loss differential ``d_{t+1}`` must be
  unpredictable from information ``h_t`` available when the forecasts were
  made, ``E[h_t d_{t+1}] = 0``. With ``h_t = 1`` it is an unconditional
  (Diebold-Mariano type) test.
* :func:`fluctuation_test` — the Giacomini-Rossi fluctuation test: the
  Diebold-Mariano statistic on a rolling window of the out-of-sample
  period, and the test that its largest absolute value is too large for
  equal accuracy at every point in time.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from .dm_test import _errors

__all__ = ["gw_test", "fluctuation_test"]


def _differential(
    e1: Any,
    e2: Any,
    loss_diff: Any,
    power: float,
    data: Optional[pd.DataFrame],
    who: str,
) -> np.ndarray:
    """``|e1|^power - |e2|^power`` (or ``loss_diff``) with no missing value."""
    if loss_diff is not None:
        if e1 is not None or e2 is not None:
            raise MethodIncompatibility(
                f"{who}: give the two error series or loss_diff=, not both.",
                recovery_hint="loss_diff holds loss1 - loss2 period by period.",
            )
        d = _errors(loss_diff, data, "loss_diff")
    else:
        if e1 is None or e2 is None:
            raise MethodIncompatibility(
                f"{who}: needs the forecast errors e1 and e2, or loss_diff=.",
                recovery_hint=f"sp.{who}(e1, e2) or sp.{who}(loss_diff=d).",
            )
        if not float(power) > 0:
            raise MethodIncompatibility(
                f"{who}: power must be positive, got {power!r}.",
                recovery_hint="2 compares squared errors, 1 absolute errors.",
            )
        a, b = _errors(e1, data, "e1"), _errors(e2, data, "e2")
        if a.shape != b.shape:
            raise MethodIncompatibility(
                f"{who}: e1 has {a.size} values and e2 has {b.size}; both must "
                "cover the same forecast periods.",
                recovery_hint="Align the two error series first.",
            )
        d = np.abs(a) ** float(power) - np.abs(b) ** float(power)
    if not np.all(np.isfinite(d)):
        raise MethodIncompatibility(
            f"{who}: the loss differential has missing or infinite values.",
            recovery_hint="Pass the periods where both forecasts exist, in "
            "time order and without gaps.",
        )
    return np.asarray(d, dtype=float)


def gw_test(
    e1: Any = None,
    e2: Any = None,
    *,
    loss_diff: Any = None,
    power: float = 2,
    instruments: Union[str, Any] = "lag",
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Giacomini-White test of conditional equal predictive accuracy
    (one-step forecasts).

    Parameters
    ----------
    e1, e2 : array-like or str
        One-step forecast errors of the two methods over the same periods,
        in time order (column names when ``data`` is given). The loss is
        ``|e|**power``.
    loss_diff : array-like or str, optional
        The loss differential ``loss1 - loss2`` itself, instead of
        ``e1`` / ``e2`` (e.g. a log-score difference).
    power : float, default 2
    instruments : {'lag', 'constant'} or array-like, default 'lag'
        The test function ``h_t``. ``'constant'``: ``h_t = 1`` (the
        unconditional test). ``'lag'``: a constant and the previous loss
        differential, ``h_t = (1, d_t)``, as in Giacomini and White's
        application. An array (or list of column names of ``data``) with
        one row per period: row ``t`` holds the information available when
        the forecast for period ``t`` was made; a constant is not added.
    data : pandas.DataFrame, optional
    alpha : float, default 0.05

    Returns
    -------
    dict
        ``statistic`` (chi-squared with ``df`` = number of instruments),
        ``pvalue``, ``df``, ``n_obs``, ``mean_loss_diff``, ``reject``
        and ``test``. When rejected, ``prediction_sign`` is the share of
        periods in which the fitted value of ``d`` on ``h`` is positive
        (method 2 predicted to be the more accurate) — Giacomini and
        White's decision rule.

    Raises
    ------
    MethodIncompatibility
        Unknown ``instruments``, mismatched lengths, missing values.
    DataInsufficient
        No more periods than instruments.
    NumericalInstability
        Collinear instruments (singular second-moment matrix).

    Notes
    -----
    With ``Z_t = h_{t-1} d_t`` the statistic is ``n Zbar' Omega^{-1} Zbar``,
    ``Omega = (1/n) sum Z_t Z_t'``, which equals ``n`` times the uncentred
    R-squared of the regression of a constant on ``Z_t``. Multi-step
    forecasts (whose ``Z_t`` are serially correlated) are not covered.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e1, e2 = rng.normal(size=300), rng.normal(size=300)
    >>> res = sp.gw_test(e1, e2)
    >>> res["df"]
    2
    """
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"gw_test: alpha must lie strictly between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05 is the usual level.",
        )
    d = _differential(e1, e2, loss_diff, power, data, "gw_test")
    H: np.ndarray
    if isinstance(instruments, str) and instruments in ("lag", "constant"):
        if instruments == "constant":
            H = np.ones((d.size, 1))
            dd = d
        else:
            H = np.column_stack([np.ones(d.size - 1), d[:-1]])
            dd = d[1:]
    else:
        if isinstance(instruments, str) or (
            isinstance(instruments, Sequence)
            and len(instruments) > 0
            and all(isinstance(c, str) for c in instruments)
        ):
            cols = [instruments] if isinstance(instruments, str) else list(instruments)
            if data is None or any(c not in data.columns for c in cols):
                raise MethodIncompatibility(
                    f"gw_test: instruments={instruments!r} is neither 'lag', "
                    "'constant' nor columns of data.",
                    recovery_hint="Pass an array of test-function values or "
                    "column names together with data=.",
                )
            H = data[cols].to_numpy(dtype=float)
        else:
            H = np.asarray(instruments, dtype=float)
        if H.ndim == 1:
            H = H[:, None]
        if H.shape[0] != d.size or not np.all(np.isfinite(H)):
            raise MethodIncompatibility(
                f"gw_test: the instruments have {H.shape[0]} rows for {d.size} "
                "loss differentials, or missing values.",
                recovery_hint="One row of h_t per forecast period.",
            )
        dd = d
    Z = H * dd[:, None]
    n, q = Z.shape
    if n <= q:
        raise DataInsufficient(
            f"gw_test: {n} periods for {q} instruments.",
            recovery_hint="More forecast periods are needed.",
        )
    zbar = Z.mean(axis=0)
    omega = Z.T @ Z / n
    if np.linalg.cond(omega) > 1e12:
        raise NumericalInstability(
            "gw_test: the instruments times the loss differential are "
            "collinear, so the second-moment matrix cannot be inverted.",
            recovery_hint="Drop a redundant instrument.",
        )
    stat = float(n * zbar @ np.linalg.solve(omega, zbar))
    p = float(stats.chi2.sf(stat, q))
    out: Dict[str, Any] = {
        "test": "Giacomini-White test of conditional predictive ability",
        "statistic": stat,
        "pvalue": p,
        "df": int(q),
        "n_obs": int(n),
        "mean_loss_diff": float(dd.mean()),
        "reject": bool(p < alpha),
        "prediction_sign": None,
    }
    if out["reject"]:
        coef = _lstsq(H, dd, rcond=None)[0]
        out["prediction_sign"] = float(np.mean(H @ coef > 0))
    return out


def _sup_bridge_cv(
    mu: float, alpha: float, reps: int = 20000, grid: int = 1000
) -> float:
    """Simulated ``1 - alpha`` quantile of ``sup |B(t) - B(t - mu)| / sqrt(mu)``
    over ``t`` in ``[mu, 1]``, ``B`` a standard Brownian motion."""
    rng = np.random.default_rng(20100101)
    w = max(int(round(mu * grid)), 1)
    sups = []
    chunk = 1000
    for start in range(0, reps, chunk):
        size = min(chunk, reps - start)
        steps = rng.standard_normal((size, grid)) / np.sqrt(grid)
        B = np.concatenate([np.zeros((size, 1)), np.cumsum(steps, axis=1)], axis=1)
        incr = np.abs(B[:, w:] - B[:, : grid + 1 - w]) / np.sqrt(w / grid)
        sups.append(incr.max(axis=1))
    return float(np.quantile(np.concatenate(sups), 1.0 - alpha))


def _bartlett_lrvar(d: np.ndarray, lags: int, demean: bool) -> float:
    """Newey-West long-run variance of ``d``, divisor ``len(d)``."""
    n = d.size
    dc = d - d.mean() if demean else d
    out = float(dc @ dc) / n
    for j in range(1, lags + 1):
        out += 2.0 * (1.0 - j / (lags + 1.0)) * float(dc[j:] @ dc[:-j]) / n
    return out


def fluctuation_test(
    e1: Any = None,
    e2: Any = None,
    *,
    loss_diff: Any = None,
    power: float = 2,
    window: int,
    hac_lags: Optional[int] = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    demean: bool = True,
    variance: Literal["full", "window"] = "full",
) -> Dict[str, Any]:
    """Giacomini-Rossi fluctuation test of equal predictive accuracy at
    every point of the out-of-sample period.

    Parameters
    ----------
    e1, e2 : array-like or str
        Forecast errors of the two methods over the ``P`` out-of-sample
        periods, in time order. The loss is ``|e|**power``.
    loss_diff : array-like or str, optional
        ``loss1 - loss2`` itself instead of ``e1`` / ``e2``.
    power : float, default 2
    window : int
        Length ``m`` of the rolling window, ``2 <= m <= P``.
    hac_lags : int, optional
        Newey-West (Bartlett) lags of the long-run variance of the loss
        differential, estimated once on the whole sample. Default
        ``floor(P ** (1/3))``.
    data : pandas.DataFrame, optional
    alpha : float, default 0.05
        Level of the two-sided critical value.
    demean : bool, default True
        Subtract the mean of the loss differential before its long-run
        variance is estimated. ``False`` uses the raw cross-products,
        which are consistent only under the null of equal accuracy (the
        variance then includes the squared mean, and the statistic is
        smaller in absolute value); it is the estimator of R
        ``murphydiagram::fluctuation_test``, up to that function's
        ``P / (P - 1)`` factor.
    variance : {'full', 'window'}, default 'full'
        Sample the long-run variance is estimated on. ``'full'`` is one
        variance from the whole out-of-sample period, as in Giacomini and
        Rossi's statistic. ``'window'`` re-estimates it inside every window,
        so each point is that window's Diebold-Mariano statistic (Stata
        ``giacross``); ``lrvar`` is then the array of window variances.

    Returns
    -------
    dict
        ``path`` (a Series of the rolling statistic, indexed by the last
        period of each window), ``statistic`` (``max |path|``),
        ``critical_value``, ``reject``, ``mu = m / P``, ``lrvar``,
        ``window``, ``hac_lags``, ``n_obs`` and ``test``.

    Raises
    ------
    MethodIncompatibility
        A window outside ``[2, P]``, bad ``hac_lags`` / ``alpha``.
    NumericalInstability
        The loss differential has no variance.

    Notes
    -----
    The rolling statistic is ``F_t = sum_{j = t - m + 1}^{t} d_j /
    (sigma sqrt(m))`` with ``sigma^2`` the Newey-West long-run variance of
    ``d`` over the whole out-of-sample period (divisor ``P``, demeaned
    unless ``demean=False``).
    Under the null of equal accuracy at every date ``max_t |F_t|`` tends to
    ``sup |B(t) - B(t - mu)| / sqrt(mu)`` over ``t`` in ``[mu, 1]``; the
    critical value is the quantile of that limit, simulated here (20,000
    Brownian paths on a grid of 1,000 steps, fixed seed, Monte Carlo error
    about 0.01). With ``window = P`` the path is one point, the
    Diebold-Mariano statistic with the same variance, and the critical
    value is the normal one. ``F_t > 0`` means method 2 was the more
    accurate over the window ending at ``t``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e1, e2 = rng.normal(size=200), rng.normal(size=200)
    >>> res = sp.fluctuation_test(e1, e2, window=60)
    >>> len(res["path"])
    141
    """
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            "fluctuation_test: alpha must lie strictly between 0 and 1, "
            f"got {alpha!r}.",
            recovery_hint="alpha=0.05 or 0.10 are the usual levels.",
        )
    d = _differential(e1, e2, loss_diff, power, data, "fluctuation_test")
    P = d.size
    if isinstance(window, bool) or int(window) != window or not 2 <= int(window) <= P:
        raise MethodIncompatibility(
            f"fluctuation_test: window must be an integer in [2, {P}], got {window!r}.",
            recovery_hint="Giacomini and Rossi tabulate windows of 10% to 90% "
            "of the out-of-sample period.",
        )
    m = int(window)
    lags = int(np.floor(P ** (1.0 / 3.0))) if hac_lags is None else hac_lags
    if isinstance(lags, bool) or int(lags) != lags or not 0 <= int(lags) < P:
        raise MethodIncompatibility(
            f"fluctuation_test: hac_lags must be an integer in [0, {P - 1}], "
            f"got {hac_lags!r}.",
            recovery_hint="Leave it out for floor(P ** (1/3)).",
        )
    lags = int(lags)
    if not isinstance(demean, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"fluctuation_test: demean must be True or False, got {demean!r}.",
            recovery_hint="demean=True (the default) centres the loss "
            "differential before its long-run variance is estimated.",
        )
    if variance not in ("full", "window"):
        raise MethodIncompatibility(
            f"fluctuation_test: variance must be 'full' or 'window', got {variance!r}.",
            recovery_hint="'full' is Giacomini and Rossi's statistic, 'window' "
            "Stata giacross.",
        )
    if variance == "window" and lags >= m:
        raise MethodIncompatibility(
            f"fluctuation_test: variance='window' needs hac_lags < window, got "
            f"{lags} >= {m}.",
            recovery_hint="Use fewer lags or a longer window.",
        )
    scale = float(np.max(np.abs(d)))
    floor = 1e-20 * max(scale * scale, np.finfo(float).tiny)
    lrvar: Any
    if variance == "full":
        lrvar = _bartlett_lrvar(d, lags, demean)
    else:
        lrvar = np.array(
            [_bartlett_lrvar(d[i : i + m], lags, demean) for i in range(P - m + 1)]
        )
    if not np.min(lrvar) > floor:
        raise NumericalInstability(
            "fluctuation_test: the loss differential has no variance "
            f"({float(np.min(lrvar)):.3g}); the two forecasts are identical"
            + (" within a window." if variance == "window" else "."),
            recovery_hint="Nothing to compare.",
        )
    csum = np.concatenate([[0.0], np.cumsum(d)])
    path = (csum[m:] - csum[:-m]) / np.sqrt(lrvar * m)
    mu = m / P
    if m == P:
        cv = float(stats.norm.ppf(1.0 - alpha / 2.0))
    else:
        cv = _sup_bridge_cv(mu, float(alpha))
    index = (
        data.index[m - 1 :]
        if data is not None and len(data) == P
        else np.arange(m - 1, P)
    )
    stat = float(np.max(np.abs(path)))
    return {
        "test": "Giacomini-Rossi fluctuation test",
        "path": pd.Series(path, index=index, name="fluctuation"),
        "statistic": stat,
        "critical_value": cv,
        "reject": bool(stat > cv),
        "mu": float(mu),
        "lrvar": lrvar,
        "window": m,
        "hac_lags": lags,
        "n_obs": int(P),
    }
