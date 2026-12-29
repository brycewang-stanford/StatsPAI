"""Threshold VAR: two regimes switched by a lagged threshold variable.

``y_t = c_1 + A_11 y_{t-1} + ... + A_1p y_{t-p} + e_t``  if ``z_{t-d} <= gamma``
``y_t = c_2 + A_21 y_{t-1} + ... + A_2p y_{t-p} + e_t``  otherwise.

``gamma`` is found by a grid search over the observed values of
``z_{t-d}`` (trimmed so that each regime keeps a share ``trim`` of the
observations), each candidate fitted by least squares regime by regime,
keeping the smallest total sum of squared residuals: the conditional least
squares estimate of R's ``tsDyn::TVAR`` (``nthresh = 1``, ``model =
"TAR"``). ``linearity_test`` is the likelihood-ratio test of one linear
VAR against the TVAR, with the residual bootstrap of ``tsDyn::TVAR.LRtest``
for the p-value (the threshold is not identified under the null, so the
statistic has no chi-squared distribution).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["tvar", "TVARResult"]


def _design(levels: np.ndarray, lags: int, trend: str) -> Tuple[np.ndarray, np.ndarray]:
    n = levels.shape[0]
    T = n - lags
    Y = levels[lags:]
    blocks = [levels[lags - j : n - j] for j in range(1, lags + 1)]
    X = np.column_stack(blocks)
    if trend == "c":
        X = np.column_stack([np.ones(T), X])
    return Y, X


def _ols_resid(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    B = _lstsq(X, Y, rcond=None)[0]
    return B, Y - X @ B


def _search(
    Y: np.ndarray,
    X: np.ndarray,
    z: np.ndarray,
    trim: float,
    grid: Union[int, np.ndarray, None] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Threshold minimising the total SSR; returns ``(gamma, ssr,
    candidates, ssr by candidate)``. ``grid`` replaces the observed values
    by equally spaced points between the trimming quantiles, or by the
    values given."""
    T = Y.shape[0]
    if grid is None:
        order = np.sort(z)
        lo = int(np.ceil(trim * T))
        hi = int(np.floor((1.0 - trim) * T))
        cands = np.unique(order[lo - 1 : hi])
        share = trim * T
    else:
        if isinstance(grid, np.ndarray):
            cands = np.unique(grid)
        else:
            ends = np.quantile(z, [trim, 1.0 - trim])
            cands = np.linspace(ends[0], ends[1], grid)
        share = 0.0  # the ends of the grid do the trimming
    ssr = np.full(cands.size, np.nan)
    m = X.shape[1]
    for i, g in enumerate(cands):
        low = z <= g
        n_low = int(low.sum())
        if n_low < share or T - n_low < share or min(n_low, T - n_low) <= m:
            continue
        r1 = _ols_resid(X[low], Y[low])[1]
        r2 = _ols_resid(X[~low], Y[~low])[1]
        ssr[i] = float((r1**2).sum() + (r2**2).sum())
    if np.all(np.isnan(ssr)):
        raise DataInsufficient(
            "tvar: no candidate threshold leaves enough observations in both "
            "regimes.",
            recovery_hint="Lower trim, use fewer lags, or a longer sample.",
        )
    best = int(np.nanargmin(ssr))
    return float(cands[best]), float(ssr[best]), cands, ssr


def _logdet(resid: np.ndarray) -> float:
    T = resid.shape[0]
    sign, ld = np.linalg.slogdet(resid.T @ resid / T)
    return float(ld) if sign > 0 else float("-inf")


class TVARResult(ResultProtocolMixin):
    """Fitted threshold VAR (:func:`tvar`).

    Attributes
    ----------
    threshold : float
        The estimated threshold ``gamma``; regime ``'low'`` is ``z_{t-d} <=
        gamma``.
    coefs : dict
        ``{'low': DataFrame, 'high': DataFrame}``, rows the regressors
        (``_cons``, ``L1.<y>`` ...), columns the equations.
    n_regime : dict
        Observations in each regime.
    regime : pandas.Series
        ``'low'`` / ``'high'`` for each estimation period.
    residuals : pandas.DataFrame
    sigma : pandas.DataFrame
        ``U'U / T`` over both regimes.
    ssr, log_likelihood, aic, bic : float
        ``aic = T ln|sigma| + 2 k`` and ``bic = T ln|sigma| + k ln T`` with
        ``k`` the coefficients of both regimes plus the threshold (the
        definitions of ``tsDyn``'s ``AIC`` / ``BIC``); ``log_likelihood``
        is the Gaussian one.
    grid : pandas.DataFrame
        Candidate thresholds and their total SSR.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros((300, 2))
    >>> for t in range(1, 300):
    ...     a = 0.7 if y[t - 1, 0] <= 0 else -0.3
    ...     y[t] = a * y[t - 1] + rng.normal(size=2)
    >>> fit = sp.tvar(pd.DataFrame(y, columns=["y1", "y2"]), lags=1)
    >>> isinstance(fit, sp.TVARResult), bool(abs(fit.threshold) < 0.5)
    (True, True)
    """

    def __init__(self, **f: Any) -> None:
        self.threshold: float = f["threshold"]
        self.threshold_var: str = f["threshold_var"]
        self.delay: int = f["delay"]
        self.lags: int = f["lags"]
        self.var_names: List[str] = f["var_names"]
        self.n_obs: int = f["n_obs"]
        self.coefs: Dict[str, pd.DataFrame] = f["coefs"]
        self.n_regime: Dict[str, int] = f["n_regime"]
        self.regime: pd.Series = f["regime"]
        self.residuals: pd.DataFrame = f["residuals"]
        self.sigma: pd.DataFrame = f["sigma"]
        self.ssr: float = f["ssr"]
        self.log_likelihood: float = f["log_likelihood"]
        self.aic: float = f["aic"]
        self.bic: float = f["bic"]
        #: ``T (ln|Sigma_linear| - ln|Sigma_TVAR|)``
        self.lr_statistic: float = f["lr_statistic"]
        self.grid: pd.DataFrame = f["grid"]
        self._fit: Dict[str, Any] = f["_fit"]

    def linearity_test(
        self, reps: int = 500, seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """Likelihood-ratio test of a linear VAR against this TVAR.

        ``LR = T (ln|Sigma_linear| - ln|Sigma_TVAR|)``, the statistic of
        ``tsDyn::TVAR.LRtest(test = "1vs")``. Its p-value is the share of
        ``reps`` bootstrap statistics at least as large: each replicate
        draws a series from the fitted linear VAR with resampled residuals
        (started at the observed first ``p`` values), and re-runs the
        threshold search on it.

        Returns
        -------
        dict
            ``statistic``, ``pvalue``, ``reps``, ``critical_values``
            (bootstrap 90 / 95 / 99%), ``boot`` (the bootstrap statistics).
        """
        if int(reps) != reps or reps < 20:
            raise MethodIncompatibility(
                f"tvar linearity_test: reps must be an integer >= 20, got {reps!r}.",
                recovery_hint="A few hundred replications are usual.",
            )
        fit = self._fit
        levels, lags, trend, trim, delay = (
            fit["levels"],
            fit["lags"],
            fit["trend"],
            fit["trim"],
            fit["delay"],
        )
        z_col = fit["z_col"]
        Y, X = _design(levels, lags, trend)
        B_lin, r_lin = _ols_resid(X, Y)
        stat = float(self.lr_statistic)
        rng = np.random.default_rng(seed)
        T, k = Y.shape
        boot = np.empty(int(reps))
        for b in range(int(reps)):
            e = r_lin[rng.integers(0, T, size=T)]
            sim = np.empty_like(levels)
            sim[:lags] = levels[:lags]
            for t in range(lags, levels.shape[0]):
                x = [sim[t - j] for j in range(1, lags + 1)]
                parts = ([np.ones(1)] if trend == "c" else []) + x
                row = np.concatenate(parts)
                sim[t] = row @ B_lin + e[t - lags]
            Yb, Xb = _design(sim, lags, trend)
            zb = _threshold_series(sim, fit["z_external"], z_col, lags, delay)
            _, rl = _ols_resid(Xb, Yb)
            g, _, _, _ = _search(Yb, Xb, zb, trim, fit["grid"])
            low = zb <= g
            r = np.vstack(
                [_ols_resid(Xb[low], Yb[low])[1], _ols_resid(Xb[~low], Yb[~low])[1]]
            )
            boot[b] = T * (_logdet(rl) - _logdet(r))
        return {
            "test": "LR test of linear VAR against threshold VAR",
            "statistic": stat,
            "pvalue": float(np.mean(boot >= stat)),
            "reps": int(reps),
            "critical_values": {
                q: float(np.quantile(boot, q)) for q in (0.90, 0.95, 0.99)
            },
            "boot": boot,
        }

    def summary(self) -> str:
        """Threshold, regime sizes, fit and coefficients."""
        lines = [
            "Threshold VAR (two regimes)",
            f"threshold {self.threshold:.6g} on {self.threshold_var} lagged "
            f"{self.delay}; low regime {self.n_regime['low']} obs, high "
            f"{self.n_regime['high']} obs",
            f"SSR {self.ssr:.6g}, AIC {self.aic:.6g}, BIC {self.bic:.6g}, "
            f"LR vs linear {self.lr_statistic:.6g}",
        ]
        for reg in ("low", "high"):
            lines.append(f"-- {reg} regime")
            lines.append(self.coefs[reg].to_string(float_format=lambda v: f"{v:.6g}"))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"TVARResult(threshold={self.threshold:.6g}, n_obs={self.n_obs})"


def _threshold_series(
    levels: np.ndarray,
    z_external: Optional[np.ndarray],
    z_col: int,
    lags: int,
    delay: int,
) -> np.ndarray:
    n = levels.shape[0]
    z = levels[:, z_col] if z_external is None else z_external
    return np.asarray(z[lags - delay : n - delay], dtype=float)


def tvar(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    threshold_var: Optional[str] = None,
    delay: int = 1,
    trim: float = 0.15,
    trend: str = "c",
    grid: Union[int, Sequence[float], None] = None,
) -> TVARResult:
    """Two-regime threshold VAR by conditional least squares.

    =================================================  =========================
    Call                                               R ``tsDyn``
    =================================================  =========================
    ``sp.tvar(df, ['y1', 'y2'], lags=2, delay=1)``     ``TVAR(df, lag=2,
                                                       nthresh=1, thDelay=1,
                                                       mTh=1, trim=0.15)``
    ``fit.linearity_test(reps)``                       ``TVAR.LRtest(...,
                                                       test="1vs")``
    =================================================  =========================

    Parameters
    ----------
    data : pandas.DataFrame
        The series in time order.
    variables : list of str, optional
        The endogenous series; default every numeric column.
    lags : int, default 1
    threshold_var : str, optional
        The column whose lagged value switches the regime; default the
        first variable. It may be a column outside ``variables`` (it is
        then not modelled; R's ``thVar``).
    delay : int, default 1
        ``d`` in ``z_{t-d}``, between 1 and ``lags`` when the threshold
        variable is endogenous (``thDelay``).
    trim : float, default 0.15
        Each regime keeps at least this share of the observations;
        candidate thresholds are the observed values between the
        ``trim`` and ``1 - trim`` quantiles.
    trend : {'c', 'n'}, default 'c'
        A regime-specific constant, or none.
    grid : int or sequence of float, optional
        Candidate thresholds. Default: every observed value between the
        trimming quantiles, which finds the least-squares estimate. An
        integer ``m`` takes ``m`` equally spaced points from the ``trim``
        to the ``1 - trim`` quantile (linear interpolation), the usual
        shortcut in macroeconomic code. A sequence gives the values
        themselves.

    Returns
    -------
    TVARResult
        ``threshold``, the regime coefficients, ``lr_statistic`` and
        ``linearity_test()``.

    Raises
    ------
    MethodIncompatibility
        Bad ``lags`` / ``delay`` / ``trim`` / ``trend``, unknown columns.
    DataInsufficient
        Too few observations for both regimes.

    Notes
    -----
    The coefficient estimates in each regime are least squares given the
    threshold, which is itself estimated; their usual standard errors
    ignore that and are not reported. Only one threshold (two regimes) is
    implemented, and the regime is set by the level of the threshold
    variable (``model = "TAR"``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros((300, 2))
    >>> for t in range(1, 300):
    ...     a = 0.7 if y[t - 1, 0] <= 0 else -0.3
    ...     y[t] = a * y[t - 1] + rng.normal(size=2)
    >>> fit = sp.tvar(pd.DataFrame(y, columns=["y1", "y2"]), lags=1)
    >>> bool(abs(fit.threshold) < 0.5)
    True
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "tvar: data must be a pandas DataFrame.",
            recovery_hint="Pass the series as columns of a DataFrame.",
        )
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [str(v) for v in variables]
    if isinstance(lags, bool) or int(lags) != lags or lags < 1:
        raise MethodIncompatibility(
            f"tvar: lags must be a positive integer, got {lags!r}.",
            recovery_hint="Choose the order with sp.varsoc on the linear VAR.",
        )
    lags = int(lags)
    if trend not in ("c", "n"):
        raise MethodIncompatibility(
            f"tvar: trend must be 'c' or 'n', got {trend!r}.",
            recovery_hint="'c' gives each regime its own constant.",
        )
    if not 0.0 < float(trim) < 0.5:
        raise MethodIncompatibility(
            f"tvar: trim must lie in (0, 0.5), got {trim!r}.",
            recovery_hint="0.15 is the usual trimming.",
        )
    zname = names[0] if threshold_var is None else str(threshold_var)
    missing = [c for c in names + [zname] if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"tvar: column(s) {sorted(set(missing))} are not in the data.",
            recovery_hint="Check variables= and threshold_var=.",
        )
    external = zname not in names
    if isinstance(delay, bool) or int(delay) != delay or delay < 1:
        raise MethodIncompatibility(
            f"tvar: delay must be a positive integer, got {delay!r}.",
            recovery_hint="delay=1 switches on last period's value.",
        )
    delay = int(delay)
    if not external and delay > lags:
        raise MethodIncompatibility(
            f"tvar: delay={delay} exceeds lags={lags}; the threshold lag must "
            "be one of the lags of the model.",
            recovery_hint="Raise lags or lower delay.",
        )
    values: Union[int, np.ndarray, None] = None
    if grid is not None:
        if isinstance(grid, (int, np.integer)) and not isinstance(grid, bool):
            values = int(grid)
            bad = values < 2
        else:
            points = np.asarray(grid, dtype=float).ravel()
            bad = points.size == 0 or not np.all(np.isfinite(points))
            values = points
        if bad or isinstance(grid, bool):
            raise MethodIncompatibility(
                f"tvar: grid={grid!r} must be an integer of at least 2 or a "
                "list of thresholds.",
                recovery_hint="grid=100 searches 100 equally spaced points.",
            )
    from .var import _consecutive_rows

    cols = names + ([zname] if external else [])
    frame = _consecutive_rows(data[cols], "tvar")
    levels = frame[names].to_numpy(dtype=float)
    z_ext = frame[zname].to_numpy(dtype=float) if external else None
    if external and delay > lags:
        raise MethodIncompatibility(
            f"tvar: delay={delay} exceeds lags={lags}; the first estimation "
            "period needs z at t - delay inside the sample.",
            recovery_hint="Use delay <= lags.",
        )
    if levels.shape[0] - lags <= 2 * (levels.shape[1] * lags + 1):
        raise DataInsufficient(
            f"tvar: {levels.shape[0]} observations are too few for two "
            f"regimes of a VAR({lags}).",
            recovery_hint="Use fewer lags or a longer sample.",
        )
    z_col = names.index(zname) if not external else -1
    Y, X = _design(levels, lags, trend)
    z = _threshold_series(levels, z_ext, z_col, lags, delay)
    gamma, ssr, cands, ssr_grid = _search(Y, X, z, float(trim), values)
    low = z <= gamma
    B1, r1 = _ols_resid(X[low], Y[low])
    B2, r2 = _ols_resid(X[~low], Y[~low])
    resid = np.empty_like(Y)
    resid[low], resid[~low] = r1, r2
    T, k = Y.shape
    _, r_lin = _ols_resid(X, Y)
    ld = _logdet(resid)
    n_par = 2 * X.shape[1] * k + 1
    rows = (["_cons"] if trend == "c" else []) + [
        f"L{j}.{v}" for j in range(1, lags + 1) for v in names
    ]
    index = frame.index[lags:]
    return TVARResult(
        threshold=gamma,
        threshold_var=zname,
        delay=delay,
        lags=lags,
        var_names=names,
        n_obs=int(T),
        coefs={
            "low": pd.DataFrame(B1, index=rows, columns=names),
            "high": pd.DataFrame(B2, index=rows, columns=names),
        },
        n_regime={"low": int(low.sum()), "high": int((~low).sum())},
        regime=pd.Series(np.where(low, "low", "high"), index=index),
        residuals=pd.DataFrame(resid, index=index, columns=names),
        sigma=pd.DataFrame(resid.T @ resid / T, index=names, columns=names),
        ssr=ssr,
        log_likelihood=float(-0.5 * T * (k * (1.0 + np.log(2.0 * np.pi)) + ld)),
        aic=float(T * ld + 2 * n_par),
        bic=float(T * ld + np.log(T) * n_par),
        lr_statistic=float(T * (_logdet(r_lin) - ld)),
        grid=pd.DataFrame({"threshold": cands, "ssr": ssr_grid}),
        _fit={
            "levels": levels,
            "lags": lags,
            "trend": trend,
            "trim": float(trim),
            "grid": values,
            "delay": delay,
            "z_col": z_col,
            "z_external": z_ext,
        },
    )
