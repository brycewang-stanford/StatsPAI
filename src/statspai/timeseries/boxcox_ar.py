"""Profile likelihood of the Box-Cox parameter under an autoregression,
R's ``TSA::BoxCox.ar``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import optimize, stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .ar_yw import ar_yw
from .spectral import _series

__all__ = ["boxcox_ar", "BoxCoxARResult"]

_METHODS = {"mle": "mle", "yule-walker": "yule-walker", "yw": "yule-walker"}


@dataclass
class BoxCoxARResult(ResultProtocolMixin):
    """Box-Cox profile likelihood returned by :func:`statspai.boxcox_ar`.

    Attributes
    ----------
    loglik : pandas.Series
        Profile log likelihood at each ``lambda`` of the grid (TSA
        ``$loglike``).
    mle : float
        Grid value with the largest log likelihood (TSA ``$mle``).
    ci : tuple of float
        Smallest and largest grid values whose log likelihood is within
        ``chi2_{1, level} / 2`` of the maximum (TSA ``$ci``).
    orders : pandas.Series
        Autoregressive order chosen by AIC at each ``lambda``.
    order_max : int
        Highest order considered at every ``lambda``.
    method : str
        ``'mle'`` or ``'yule-walker'``.
    n : int
        Observations used.
    level : float
        Confidence level of ``ci``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = np.zeros(200)
    >>> for t in range(1, 200):
    ...     z[t] = 0.5 * z[t - 1] + 0.1 * rng.normal()
    >>> res = sp.boxcox_ar(np.exp(z + 3), method="yule-walker", order_max=1)
    >>> bool(res.ci[0] <= 0.0 <= res.ci[1])
    True
    """

    loglik: pd.Series
    mle: float
    ci: Tuple[float, float]
    orders: pd.Series
    order_max: int
    method: str
    n: int
    level: float = 0.95
    settings: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Plain-text report."""
        pct = f"{100 * self.level:g}%"
        return "\n".join(
            [
                "Box-Cox profile likelihood under an autoregression",
                f"  observations           {self.n}",
                f"  AR fit                 {self.method}, order by AIC "
                f"up to {self.order_max}",
                f"  lambda (grid maximum)  {self.mle:g}",
                f"  {pct} interval          [{self.ci[0]:g}, {self.ci[1]:g}]",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Profile log likelihood with the interval cut-off."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(self.loglik.index, self.loglik.to_numpy(), color="C0")
        cut = float(self.loglik.max()) - 0.5 * stats.chi2.ppf(self.level, 1)
        ax.axhline(cut, ls="--", color="grey", lw=0.8)
        for v in (self.ci[0], self.mle, self.ci[1]):
            ax.axvline(v, ls="--", color="grey", lw=0.8)
        ax.set_xlabel("lambda")
        ax.set_ylabel("log likelihood")
        return ax


def _ar_mle(
    x: np.ndarray, order_max: int, warm: Optional[Dict[int, np.ndarray]] = None
) -> Tuple[int, float]:
    """R ``ar.mle(x, order.max)``: exact maximum likelihood AR fits with a
    mean, order by AIC; returns ``(order, var_pred)``. ``warm`` maps an
    order to a starting point (partial autocorrelations on the arctanh
    scale) and receives the solutions."""
    n = x.size
    var0 = float(np.mean((x - x.mean()) ** 2))
    best_aic = n * np.log(var0) + 4.0 + n + n * np.log(2.0 * np.pi)
    best = (0, var0)
    if order_max == 0:
        return best
    from ._boxcox_ar_core import ar_profile

    xc = np.ascontiguousarray(x, dtype=float)
    start = ar_yw(x, order_max=order_max, aic=False).partial_acf
    for p in range(1, order_max + 1):
        u0 = np.arctanh(np.clip(start[:p], -0.95, 0.95))
        if warm is not None and p in warm:
            u0 = warm[p]

        def objective(u: np.ndarray) -> float:
            ll, _ = ar_profile(xc, np.tanh(u))
            return -ll / n if np.isfinite(ll) else np.inf

        sol = optimize.minimize(
            objective, u0, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000}
        )
        if warm is not None:
            warm[p] = sol.x
        ll, sigma2 = ar_profile(xc, np.tanh(sol.x))
        aic = -2.0 * ll + 2.0 * (p + 2)
        if aic < best_aic:
            best_aic, best = aic, (p, sigma2)
    return best


def _fit(
    x: np.ndarray, method: str, order_max: int, warm: Dict[int, np.ndarray]
) -> Tuple[int, float]:
    if method == "mle":
        return _ar_mle(x, order_max, warm)
    res = ar_yw(x, order_max=order_max)
    return int(res.order), float(res.var_pred)


def boxcox_ar(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Sequence[float], Any],
    y: Optional[str] = None,
    lambdas: Optional[Sequence[float]] = None,
    method: str = "mle",
    order_max: Optional[int] = None,
    level: float = 0.95,
) -> BoxCoxARResult:
    """Profile log likelihood of the Box-Cox parameter under an AR model.

    For each ``lambda`` on a grid the series is transformed to
    ``(y**lambda - 1) / lambda`` (``log y`` at 0), an autoregression is
    fitted with its order chosen by AIC, and the log likelihood
    ``-n/2 log(var_pred) + (lambda - 1) sum log y`` is recorded. The
    numbers are those of R ``TSA::BoxCox.ar(y, lambda, method)``.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        A positive series, in time order (a DataFrame with ``y`` naming
        the column).
    y : str, optional
        Column of ``data`` when it is a DataFrame.
    lambdas : sequence of float, optional
        Grid of ``lambda``. Default ``-2, -1.9, ..., 2`` (TSA's grid when
        ``lambda`` is not given).
    method : {'mle', 'yule-walker'}, default 'mle'
        How each autoregression is fitted: exact Gaussian maximum
        likelihood with a mean (R ``ar.mle``) or Yule-Walker (R
        ``ar.yw``). ``'yw'`` is accepted for ``'yule-walker'``.
    order_max : int, optional
        Highest AR order at every ``lambda``. Default, as TSA: the order
        that ``ar.mle`` chooses for the log of the series (itself at most
        ``min(n - 1, 12, floor(10 log10 n))``).
    level : float, default 0.95
        Confidence level of the likelihood-ratio interval.

    Returns
    -------
    BoxCoxARResult
        ``loglik`` over the grid, ``mle``, ``ci``, the AR order at each
        ``lambda``, ``summary()`` and ``plot()``.

    Notes
    -----
    As in TSA the series is first divided by ``max|y| + 1``; this adds a
    constant to the profile log likelihood and changes neither its shape,
    ``mle`` nor ``ci``. ``mle`` and ``ci`` are grid points (no
    interpolation): pass a finer ``lambdas`` for more digits. The
    ``'mle'`` fits maximise the exact likelihood to a tight tolerance;
    R's ``arima0`` sometimes stops short (its "possible convergence
    problem" warning), so R's log likelihood can be lower in the fourth
    or fifth significant digit. TSA ignores its own ``order`` argument
    (it is overwritten by the log-series order); ``order_max`` here is
    honoured.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> z = np.zeros(300)
    >>> for t in range(1, 300):
    ...     z[t] = 0.7 * z[t - 1] + 0.05 * rng.normal()
    >>> res = sp.boxcox_ar(np.exp(2 + z), method="yule-walker")
    >>> bool(res.ci[0] <= 0.0 <= res.ci[1])
    True
    """
    key = str(method).strip().lower()
    if key not in _METHODS:
        raise MethodIncompatibility(
            f"sp.boxcox_ar: method={method!r} is not 'mle' or 'yule-walker'.",
            recovery_hint="'mle' is TSA's default; 'yule-walker' is faster.",
        )
    meth = _METHODS[key]
    if not 0.0 < float(level) < 1.0:
        raise MethodIncompatibility(
            f"sp.boxcox_ar: level={level!r} is not between 0 and 1.",
            recovery_hint="e.g. level=0.95.",
        )
    x = _series(data, y, "boxcox_ar")
    n = x.size
    if np.any(x <= 0.0):
        raise MethodIncompatibility(
            "sp.boxcox_ar: the Box-Cox transformation needs a positive series; "
            f"{int(np.sum(x <= 0.0))} values are zero or negative.",
            recovery_hint="Add a constant to make the series positive, or "
            "analyse it untransformed.",
        )
    if n < 4:
        raise DataInsufficient(
            f"sp.boxcox_ar: {n} observations.",
            recovery_hint="Use a longer series.",
        )
    if lambdas is None:
        grid = np.round(np.linspace(-2.0, 2.0, 41), 10)
    else:
        grid = np.asarray(lambdas, dtype=float).ravel()
        if grid.size < 2 or not np.isfinite(grid).all():
            raise MethodIncompatibility(
                "sp.boxcox_ar: lambdas must hold at least two finite values.",
                recovery_hint="e.g. lambdas=np.arange(-2, 2.01, 0.01).",
            )
    ys = x / (np.max(np.abs(x)) + 1.0)
    sum_log = float(np.sum(np.log(ys)))
    default_top = min(n - 1, 12, int(np.floor(10.0 * np.log10(n))))
    if order_max is None:
        top, _ = _ar_mle(np.log(ys), default_top)
    else:
        if (
            isinstance(order_max, (bool, np.bool_))
            or int(order_max) != order_max
            or not 0 <= int(order_max) < n - 1
        ):
            raise MethodIncompatibility(
                f"sp.boxcox_ar: order_max={order_max!r} is not an integer "
                f"between 0 and n - 2 = {n - 2}.",
                recovery_hint="Leave it to the default (TSA's choice).",
            )
        top = int(order_max)
    warm: Dict[int, np.ndarray] = {}
    loglik = np.empty(grid.size)
    orders = np.empty(grid.size, dtype=int)
    for i, lam in enumerate(grid):
        z = np.log(ys) if lam == 0.0 else (ys**lam - 1.0) / lam
        p, var_pred = _fit(z, meth, top, warm)
        orders[i] = p
        loglik[i] = -0.5 * n * np.log(var_pred) + (lam - 1.0) * sum_log
    cut = loglik.max() - 0.5 * stats.chi2.ppf(float(level), 1)
    inside = grid[loglik >= cut]
    return BoxCoxARResult(
        loglik=pd.Series(loglik, index=pd.Index(grid, name="lambda"), name="loglik"),
        mle=float(grid[int(np.argmax(loglik))]),
        ci=(float(inside[0]), float(inside[-1])),
        orders=pd.Series(orders, index=pd.Index(grid, name="lambda"), name="order"),
        order_max=int(top),
        method=meth,
        n=int(n),
        level=float(level),
        settings={"scaled_by": float(np.max(np.abs(x)) + 1.0)},
    )
