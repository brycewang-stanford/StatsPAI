"""Tests of linear adjustment, and of no cointegration, against threshold
cointegration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _tvecm_core as core
from ._nlts_common import check_choice, check_int
from .threshold_vecm import _check_share, check_beta, prepare

__all__ = ["tvecm_test", "TVECMTestResult"]


@dataclass
class TVECMTestResult(ResultProtocolMixin):
    """Outcome of :func:`tvecm_test`.

    Attributes
    ----------
    null : str
        ``'linear'`` or ``'no_cointegration'``.
    statistic : float
        Largest LM (linear null) or Wald statistic over the thresholds.
    pvalue : float
        Share of the bootstrap statistics at least as large; NaN with
        ``reps=0``.
    threshold : float or tuple of float
        Where the statistic is largest (not the estimate of the
        threshold); the pair of thresholds for ``null='no_cointegration'``.
    critical_values : pandas.Series
        90, 95 and 99% quantiles of the bootstrap statistics.
    beta : pandas.Series
    bootstrap : str
    reps, n_obs, lags, n_candidates : int
    path : pandas.DataFrame
        The statistic at every threshold, or pair of thresholds, tried.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> spot = rng.normal(size=200).cumsum()
    >>> df = pd.DataFrame({"a": spot + rng.normal(size=200), "b": spot})
    >>> res = sp.tvecm_test(df, beta=1.0, reps=0)
    >>> isinstance(res, sp.TVECMTestResult), res.n_candidates
    (True, 179)
    """

    null: str
    statistic: float
    pvalue: float
    threshold: Union[float, Tuple[float, float]]
    critical_values: pd.Series
    beta: pd.Series
    beta_estimated: bool
    bootstrap: str
    reps: int
    lags: int
    trim: float
    n_obs: int
    n_candidates: int
    path: pd.DataFrame = field(repr=False)
    boot: np.ndarray = field(repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "hansen2002testing",
        "seo2006bootstrap",
    )

    def summary(self) -> str:
        """Statistic, p-value and critical values."""
        rel = ", ".join(f"{k} {v:.6g}" for k, v in self.beta.items())
        linear = self.null == "linear"
        at = (
            f"threshold {self.threshold:.6g}"
            if isinstance(self.threshold, float)
            else "thresholds " + ", ".join(f"{v:.6g}" for v in self.threshold)
        )
        lines = [
            (
                "Sup-LM test of a linear VECM against two regimes"
                if linear
                else "Sup-Wald test of no cointegration against threshold "
                "cointegration"
            ),
            f"cointegrating coefficients: {rel} "
            f"({'estimated' if self.beta_estimated else 'given'})",
            f"sup-{'LM' if linear else 'Wald'} = {self.statistic:.4f} at {at} "
            f"({self.n_candidates} tried), n = {self.n_obs}",
        ]
        if self.reps:
            cv = self.critical_values
            lines.append(
                f"p-value {self.pvalue:.4f} ({self.bootstrap} bootstrap, "
                f"{self.reps} samples); critical values "
                + ", ".join(f"{k} {v:.3f}" for k, v in cv.items())
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"TVECMTestResult(statistic={self.statistic:.6g}, "
            f"pvalue={self.pvalue:.4g}, reps={self.reps})"
        )


class _Fixed:
    """Pieces of the statistic that do not change when only ``Y`` does."""

    def __init__(self, X: np.ndarray, cuts: np.ndarray) -> None:
        self.X, self.c = X, cuts - 1
        self.T, self.q = X.shape
        xx = np.cumsum(np.einsum("ti,tj->tij", X, X), axis=0)
        self.I1 = np.linalg.inv(xx[self.c])
        self.I2 = np.linalg.inv(xx[-1] - xx[self.c])
        self.Q, _ = np.linalg.qr(X)

    def __call__(self, Y: np.ndarray) -> np.ndarray:
        """LM statistics from ``Y`` sorted as ``X``. The coefficients of
        the two regimes are taken from the residuals of the linear model:
        their difference is the same."""
        E = Y - self.Q @ (self.Q.T @ Y)
        k, q, c = Y.shape[1], self.q, self.c
        xi = (E[:, :, None] * self.X[:, None, :]).reshape(self.T, k * q)
        s = np.cumsum(xi, axis=0)[c].reshape(-1, k, q)
        # the scores of the linear model add up to zero
        A = (s @ (self.I1 + self.I2)).reshape(-1, k * q)
        iu, ju = np.triu_indices(k * q)
        om = np.cumsum(xi[:, iu] * xi[:, ju], axis=0)
        V = np.zeros((c.size, k * q, k * q))
        for inv, part in ((self.I1, om[c]), (self.I2, om[-1] - om[c])):
            full = np.empty((c.size, k * q, k * q))
            full[:, iu, ju] = part
            full[:, ju, iu] = part
            f = full.reshape(-1, k, q, k * q)
            f = np.matmul(inv[:, None], f).reshape(-1, k * q, k * q)
            f = f.reshape(-1, k * q, k, q) @ inv[:, None]
            V += f.reshape(-1, k * q, k * q)
        sol = np.linalg.solve(V, A[:, :, None])[:, :, 0]
        return np.asarray(np.sum(A * sol, axis=1))


def _statistic(
    Y: np.ndarray,
    L: np.ndarray,
    Z: np.ndarray,
    b: np.ndarray,
    trim: float,
    min_obs: int,
    n_grid: Optional[int],
) -> Optional[Dict[str, Any]]:
    w = L[:, 0] - L[:, 1:] @ b
    order = np.argsort(w, kind="stable")
    w = w[order]
    cuts = core.candidate_indices(w, trim, min_obs, n_grid)
    if cuts.size == 0:
        return None
    X = np.column_stack([w, Z[order]])
    rms = np.sqrt(np.mean(X * X, axis=0))
    stat = _Fixed(X / np.where(rms > 0, rms, 1.0), cuts)
    sd = Y.std(axis=0)
    values = stat(Y[order] / sd)
    return {"values": values, "w": w, "cuts": cuts, "stat": stat, "order": order}


def _sup_wald(
    Y: np.ndarray,
    L: np.ndarray,
    Z: np.ndarray,
    b: np.ndarray,
    trim: float,
    min_obs: int,
    n_grid: Optional[int],
) -> Optional[Dict[str, Any]]:
    """Wald statistics of no adjustment in either outer regime, at every
    pair of thresholds. The middle regime has no adjustment under either
    hypothesis and may be empty; the other coefficients are common."""
    s = core.Sorted(Y, L[:, 0] - L[:, 1:] @ b, Z, "ect")
    cuts = core.candidate_indices(s.w, trim, min_obs, n_grid)
    if cuts.size == 0:
        return None
    a, c = np.triu_indices(cuts.size)
    i, j = cuts[a], cuts[c]
    gain = s.ect_gain(i, j)
    # trace(S^-1 gain) with S = syy - gain, on the standardised series
    value = s.T * np.einsum("mab,mba->m", np.linalg.inv(s.syy - gain), gain)
    value = np.where(np.isfinite(value), value, -np.inf)
    return {"values": value, "w": s.w, "low": i, "high": j}


def tvecm_test(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    beta: Union[None, float, Sequence[float]] = None,
    null: str = "linear",
    trend: str = "c",
    trim: float = 0.05,
    n_grid: Optional[int] = 300,
    bootstrap: Optional[str] = None,
    reps: int = 1000,
    seed: Optional[int] = 0,
) -> TVECMTestResult:
    """Tests against threshold cointegration: linear adjustment (Hansen and
    Seo) or no cointegration at all (Seo).

    =============================================  ==========================
    Call                                           R ``tsDyn``
    =============================================  ==========================
    ``sp.tvecm_test(df, n_grid=None)``             ``TVECM.HStest(y, lag=1)``
    ``sp.tvecm_test(df, beta=1.0, n_grid=None)``   ``TVECM.HStest(...,
                                                   fixed.beta=1)``
    ``sp.tvecm_test(df, beta=1.0, trim=0.1,        ``TVECM.SeoTest(y, lag=1,
    null="no_cointegration", n_grid=None)``        beta=1)``
    =============================================  ==========================

    Parameters
    ----------
    data : pandas.DataFrame
        The levels in time order.
    variables : list of str, optional
        At least two series; default every numeric column.
    lags : int, default 1
        Number of lagged differences.
    beta : float or sequence of float, optional
        Known ``b`` in ``w = y1 - b' y2``; estimated from the linear model
        when left out. ``null='no_cointegration'`` needs it.
    null : {'linear', 'no_cointegration'}, default 'linear'
        ``'linear'``: cointegration with one speed of adjustment, against
        two regimes in which every coefficient may differ. A sup-LM test.
        ``'no_cointegration'``: no adjustment at all, against adjustment
        below a lower and above an upper threshold, with the other
        coefficients common. A sup-Wald test over pairs of thresholds.
    trend : {'c', 'n'}, default 'c'
        A constant, or none.
    trim : float, default 0.05
        Share of the sample kept on either side of every threshold tried.
    n_grid : int or None, default 300
        Number of thresholds tried, evenly spaced among the ordered
        observations; ``None`` tries all. The pairs tried for
        ``null='no_cointegration'`` grow with its square.
    bootstrap : {'fixed', 'residual'}, optional
        Default ``'fixed'`` for the linear null and ``'residual'`` for no
        cointegration, the only choice there.
        ``'fixed'`` keeps the regressors and multiplies the residuals by
        normal draws, which allows for heteroskedasticity. ``'residual'``
        generates new series from the model under the null with resampled
        residuals and repeats every step, the estimate of ``b`` included.
    reps : int, default 1000
        Bootstrap samples; 0 gives the statistic only.
    seed : int, optional

    Returns
    -------
    TVECMTestResult

    Raises
    ------
    MethodIncompatibility
        Unknown columns or options; no ``beta`` or a fixed-regressor
        bootstrap with ``null='no_cointegration'``.
    DataInsufficient
        No threshold leaves enough observations on both sides.

    Notes
    -----
    The default null is cointegration with linear adjustment, so test for
    cointegration first: with ``null='no_cointegration'`` when adjustment
    is expected only far from equilibrium, where a linear test has little
    power, or with ``sp.johansen``. The LM statistic is robust to
    heteroskedasticity and lets all coefficients change.

    The sup-Wald statistic assumes homoskedastic errors. It is scaled by
    the number of observations used; ``TVECM.SeoTest`` multiplies by the
    full length of the series, lags included, so its value is larger by
    ``(n + lags + 1) / n``, and it asks for a share ``trim`` of the sample
    in the middle regime too, which may be empty here.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> y = np.zeros((400, 2))
    >>> for t in range(1, 400):
    ...     w = y[t - 1, 0] - y[t - 1, 1]
    ...     pull = np.array([-0.6, 0.3]) * w * (w < -1)
    ...     y[t] = y[t - 1] + pull + rng.normal(size=2)
    >>> df = pd.DataFrame(y, columns=["a", "b"])
    >>> bool(sp.tvecm_test(df, beta=1.0, reps=100, n_grid=50).pvalue < 0.05)
    True

    References
    ----------
    [@hansen2002testing]

    [@seo2006bootstrap]
    """
    fn = "tvecm_test"
    check_choice(null, "null", fn, ("linear", "no_cointegration"))
    linear = null == "linear"
    if bootstrap is None:
        bootstrap = "fixed" if linear else "residual"
    check_choice(bootstrap, "bootstrap", fn, ("fixed", "residual"))
    if not linear and bootstrap == "fixed":
        raise MethodIncompatibility(
            "tvecm_test: bootstrap='fixed' keeps the regressors, which are not "
            "stationary under null='no_cointegration'.",
            recovery_hint="Use bootstrap='residual'.",
        )
    if not linear and beta is None:
        raise MethodIncompatibility(
            "tvecm_test: null='no_cointegration' needs beta=; without "
            "cointegration there is no vector to estimate.",
            recovery_hint="Give the value from theory, e.g. beta=1.0 for a spread.",
        )
    share = _check_share(trim, fn, 1)
    reps = check_int(reps, "reps", fn)
    if n_grid is not None:
        n_grid = check_int(n_grid, "n_grid", fn, 1)
    d = prepare(data, variables, lags, trend, fn)
    Y, L, Z, names, lags = d["Y"], d["L"], d["Z"], d["names"], d["lags"]
    T, k = Y.shape
    given = check_beta(beta, k, fn)
    b = given if given is not None else core.linear_beta(Y, L, Z)[0]
    min_obs = d["q"] + k
    evaluate = _statistic if linear else _sup_wald
    res = evaluate(Y, L, Z, b, share, min_obs, n_grid)
    if res is None:
        raise DataInsufficient(
            "tvecm_test: no threshold leaves enough observations on both sides.",
            recovery_hint="Use fewer lags or a longer sample.",
        )
    stat = float(res["values"].max())
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    X = np.column_stack([L[:, 0] - L[:, 1:] @ b, Z])
    if linear:
        B, E = core.ols(X, Y)
    elif X.shape[1] > 1:
        B, E = core.ols(Z, Y)
        B = np.vstack([np.zeros(k), B])
    else:
        B, E = np.zeros((1, k)), Y
    if bootstrap == "fixed":
        Es = E[res["order"]] / Y.std(axis=0)
        for r in range(reps):
            boot[r] = res["stat"](Es * rng.standard_normal((T, 1))).max()
    else:
        levels = d["levels"]
        vec = np.concatenate([[1.0], -b])
        # level representation: y_t = c + P_1 y_{t-1} + ... + P_{p+1} y_{t-p-1}
        c0 = int(trend == "c")
        const = B[1] if c0 else np.zeros(k)
        G = [B[1 + c0 + k * j : 1 + c0 + k * (j + 1)].T for j in range(lags)]
        P = [np.eye(k) + np.outer(B[0], vec)] + [np.zeros((k, k))] * lags
        for j in range(lags):
            P[j] = P[j] + G[j]
            P[j + 1] = P[j + 1] - G[j]
        m = lags + 1
        for r in range(reps):
            if r % 200 == 0:  # the recursion runs over 200 samples at once
                size = min(200, reps - r)
                e = E[rng.integers(0, T, size=(size, T))] + const
                many = np.empty((size, *levels.shape))
                many[:, :m] = levels[:m]
                for t in range(m, levels.shape[0]):
                    many[:, t] = e[:, t - m]
                    for j in range(m):
                        many[:, t] += many[:, t - 1 - j] @ P[j].T
            y = many[r % 200]
            Yb, Lb, Zb = core.differences(y, lags, bool(c0))
            bb = given if given is not None else core.linear_beta(Yb, Lb, Zb)[0]
            one = evaluate(Yb, Lb, Zb, bb, share, min_obs, n_grid)
            boot[r] = np.nan if one is None else one["values"].max()
        boot = boot[np.isfinite(boot)]
    cv = np.quantile(boot, [0.9, 0.95, 0.99]) if boot.size else np.full(3, np.nan)
    w, best = res["w"], int(res["values"].argmax())
    if linear:
        path = pd.DataFrame({"threshold": w[res["cuts"] - 1], "lm": res["values"]})
        where: Union[float, Tuple[float, float]] = float(path["threshold"][best])
    else:
        path = pd.DataFrame(
            {
                "low": w[res["low"] - 1],
                "high": w[res["high"] - 1],
                "wald": res["values"],
            }
        )
        where = (float(path["low"][best]), float(path["high"][best]))
    return TVECMTestResult(
        null=null,
        statistic=stat,
        pvalue=float(np.mean(boot >= stat)) if boot.size else float("nan"),
        threshold=where,
        critical_values=pd.Series(cv, index=["90%", "95%", "99%"]),
        beta=pd.Series(b, index=names[1:]),
        beta_estimated=given is None,
        bootstrap=bootstrap,
        reps=int(boot.size),
        lags=lags,
        trim=share,
        n_obs=int(T),
        n_candidates=len(path),
        path=path,
        boot=boot,
    )
