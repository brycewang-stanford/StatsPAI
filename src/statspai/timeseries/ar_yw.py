"""Autoregression fitted by the Yule-Walker equations, order chosen by AIC
(R's ``ar(x, method = "yule-walker")``) or BIC."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .spectral import _series, _yule_walker

__all__ = ["ar_yw", "ARYWResult"]


@dataclass
class ARYWResult(ResultProtocolMixin):
    """Yule-Walker autoregression returned by :func:`statspai.ar_yw`.

    Attributes
    ----------
    order : int
        Selected (or fixed) order ``p``.
    params : pandas.Series
        AR coefficients ``ar.L1 .. ar.Lp`` of the demeaned series
        (R ``$ar``).
    var_pred : float
        Innovation variance ``v_p n / (n - (p + 1))``, ``v_p`` the
        Levinson-Durbin prediction variance (R ``$var.pred``).
    x_mean : float
        Mean removed before fitting (0 with ``demean=False``).
    aic : pandas.Series
        AIC of orders ``0 .. order_max`` minus its minimum (R ``$aic``).
        ``None`` when the order was fixed.
    partial_acf : np.ndarray
        Sample partial autocorrelations at lags ``1 .. order_max``.
    vcov : pandas.DataFrame
        Asymptotic covariance of the coefficients (R ``$asy.var.coef``);
        ``se`` (alias ``std_errors``) holds the square roots of its
        diagonal.
    resid : np.ndarray
        Innovations; the first ``p`` are missing.
    n : int
        Observations used.
    order_max : int
        Highest order considered.
    bic : pandas.Series or None
        BIC ``n log(v_k) + k log(n)`` of orders ``0 .. order_max`` minus its
        minimum (astsa ``spec.ic``'s BIC column); ``None`` when the order
        was fixed.
    ic : str or None
        Criterion that chose the order (``'aic'`` or ``'bic'``), ``None``
        when it was fixed.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.zeros(300)
    >>> for t in range(1, 300):
    ...     x[t] = 0.5 * x[t - 1] + rng.normal()
    >>> res = sp.ar_yw(x)
    >>> res.order
    1
    """

    order: int
    params: pd.Series
    var_pred: float
    x_mean: float
    aic: Optional[pd.Series]
    partial_acf: np.ndarray
    vcov: pd.DataFrame
    resid: np.ndarray
    n: int
    order_max: int
    _x: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    bic: Optional[pd.Series] = None
    ic: Optional[str] = None

    @property
    def se(self) -> pd.Series:
        """Asymptotic standard errors of the coefficients."""
        return pd.Series(
            np.sqrt(np.diag(self.vcov.to_numpy())), index=self.params.index
        )

    @property
    def std_errors(self) -> pd.Series:
        """Alias of :attr:`se`, the name the other estimators use."""
        return self.se

    def predict(self, n_ahead: int = 1) -> pd.DataFrame:
        """Forecasts from the end of the series (R ``predict.ar``).

        Parameters
        ----------
        n_ahead : int, default 1
            Number of periods ahead.

        Returns
        -------
        pandas.DataFrame
            ``forecast`` and ``se``; ``se`` is
            ``sqrt(var_pred * (1 + psi_1^2 + ... + psi_{h-1}^2))``.
        """
        h = int(n_ahead)
        if h < 1:
            raise MethodIncompatibility(
                f"ar_yw predict: n_ahead must be at least 1, got {n_ahead!r}.",
                recovery_hint="Pass a positive number of periods.",
            )
        p = self.order
        phi = self.params.to_numpy()
        hist = list(self._x[-p:] - self.x_mean) if p else []
        out = []
        for _ in range(h):
            nxt = float(np.dot(phi, hist[::-1][:p])) if p else 0.0
            out.append(nxt)
            hist.append(nxt)
        psi = np.zeros(h)
        psi[0] = 1.0
        for j in range(1, h):
            psi[j] = sum(phi[i] * psi[j - 1 - i] for i in range(min(p, j)))
        se = np.sqrt(self.var_pred * np.cumsum(psi**2))
        return pd.DataFrame(
            {"forecast": np.asarray(out) + self.x_mean, "se": se},
            index=pd.RangeIndex(self.n, self.n + h),
        )

    def summary(self) -> str:
        """Plain-text table of the fit."""
        lines = [
            f"AR({self.order}) by Yule-Walker"
            + (f" (order by {self.ic.upper()})" if self.ic else ""),
            f"  observations         {self.n}",
            f"  mean removed         {self.x_mean:.6g}",
            f"  innovation variance  {self.var_pred:.6g}",
        ]
        se = self.se
        for name, val in self.params.items():
            lines.append(f"  {name:<8s} {val:>12.6f}  ({se[name]:.6f})")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def ar_yw(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Any],
    y: Optional[str] = None,
    order_max: Optional[int] = None,
    aic: bool = True,
    demean: bool = True,
    ic: str = "aic",
) -> ARYWResult:
    """Fit an autoregression by the Yule-Walker equations.

    R's ``ar(x, method = "yule-walker")`` (``ar.yw``): the coefficients
    solve the Yule-Walker equations of the divisor-``n`` sample
    autocovariances (Levinson-Durbin recursion), and the order minimises
    AIC over ``0 .. order_max``.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The series, in time order (a DataFrame with ``y`` naming the
        column).
    y : str, optional
        Column of ``data`` when it is a DataFrame.
    order_max : int, optional
        Highest order tried, or the order fitted with ``aic=False``.
        Default ``min(n - 1, floor(10 log10 n))``, as R.
    aic : bool, default True
        Choose the order by the information criterion ``ic``; ``False``
        fits ``order_max``.
    demean : bool, default True
        Remove the sample mean first.
    ic : {'aic', 'bic'}, default 'aic'
        Criterion that chooses the order when ``aic=True``:
        ``n log(v_k) + 2 k`` (R ``ar``) or ``n log(v_k) + k log(n)``
        (astsa ``spec.ic(x, BIC=TRUE)``). Both tables are returned.

    Returns
    -------
    ARYWResult
        ``order``, ``params``, ``var_pred``, ``x_mean``, ``aic``, ``bic``,
        ``partial_acf``, ``vcov``, ``resid`` and ``predict(n_ahead)``.

    Notes
    -----
    AIC of order ``k`` is ``n log(v_k) + 2k``, ``v_k`` the Levinson-Durbin
    prediction variance; only the differences matter and the table is
    reported relative to its minimum, as in R. The asymptotic covariance
    is ``var_pred / n`` times the inverse Toeplitz matrix of the first
    ``p`` autocovariances. Yule-Walker estimates are biased towards zero
    in short or nearly non-stationary series; :func:`statspai.arima` gives
    the maximum likelihood fit.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> x = np.zeros(400)
    >>> for t in range(2, 400):
    ...     x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + rng.normal()
    >>> fit = sp.ar_yw(x, order_max=2, aic=False)
    >>> fit.params.round(1).tolist()
    [0.6, -0.3]
    >>> fit.predict(3).shape
    (3, 2)
    """
    if ic not in ("aic", "bic"):
        raise MethodIncompatibility(
            f"sp.ar_yw: ic={ic!r} is not 'aic' or 'bic'.",
            recovery_hint="Use ic='aic' (R ar) or ic='bic' (astsa spec.ic BIC).",
        )
    x = _series(data, y, "ar_yw")
    n = x.size
    if n < 3:
        raise DataInsufficient(
            f"sp.ar_yw: {n} observation(s); an autoregression needs at least 3.",
            recovery_hint="Use a longer series.",
        )
    if order_max is None:
        top = min(n - 1, int(np.floor(10.0 * np.log10(n))))
    else:
        if int(order_max) != order_max or int(order_max) < 0:
            raise MethodIncompatibility(
                f"sp.ar_yw: order_max={order_max!r} is not a non-negative integer.",
                recovery_hint="Pass e.g. order_max=8, or leave it to the default.",
            )
        top = int(order_max)
    if top >= n - 1:
        raise DataInsufficient(
            f"sp.ar_yw: order_max={top} needs more than {top + 1} observations; "
            f"the series has {n}.",
            recovery_hint="Lower order_max or use a longer series.",
        )
    x_mean = float(x.mean()) if demean else 0.0
    xc = x - x_mean
    # _yule_walker removes the mean itself; feed it the centred series and,
    # without demeaning, compute the raw autocovariances here
    if demean:
        phi, v, acov = _yule_walker(xc, top)
    else:
        acov = np.array([xc[: n - k] @ xc[k:] / n for k in range(top + 1)])
        phi = np.zeros((top + 1, top + 1))
        v = np.zeros(top + 1)
        v[0] = acov[0]
        for k in range(1, top + 1):
            prev = phi[k - 1, 1:k]
            kappa = (acov[k] - prev @ acov[k - 1 : 0 : -1]) / v[k - 1]
            phi[k, 1:k] = prev - kappa * prev[::-1]
            phi[k, k] = kappa
            v[k] = v[k - 1] * (1.0 - kappa**2)
    if not acov[0] > 0.0:
        raise DataInsufficient(
            "sp.ar_yw: the series has no variation.",
            recovery_hint="Check the series.",
        )
    aic_tab: Optional[pd.Series] = None
    bic_tab: Optional[pd.Series] = None
    if aic:
        orders = np.arange(top + 1)
        crit = n * np.log(v) + 2.0 * orders
        crit_bic = n * np.log(v) + np.log(n) * orders
        p = int(np.argmin(crit if ic == "aic" else crit_bic))
        aic_tab = pd.Series(crit - crit.min(), index=pd.RangeIndex(top + 1))
        bic_tab = pd.Series(crit_bic - crit_bic.min(), index=pd.RangeIndex(top + 1))
    else:
        p = top
    coef = phi[p, 1 : p + 1].copy()
    var_pred = float(v[p] * n / (n - (p + 1)))
    names = [f"ar.L{i}" for i in range(1, p + 1)]
    if p:
        from scipy.linalg import toeplitz

        cov = np.linalg.inv(toeplitz(acov[:p])) * var_pred / n
    else:
        cov = np.zeros((0, 0))
    resid = np.full(n, np.nan)
    for t in range(p, n):
        resid[t] = xc[t] - float(coef @ xc[t - 1 :: -1][:p]) if p else xc[t]
    return ARYWResult(
        order=p,
        params=pd.Series(coef, index=names, dtype=float),
        var_pred=var_pred,
        x_mean=x_mean,
        aic=aic_tab,
        partial_acf=np.array([phi[k, k] for k in range(1, top + 1)]),
        vcov=pd.DataFrame(cov, index=names, columns=names),
        resid=resid,
        n=int(n),
        order_max=top,
        _x=x,
        bic=bic_tab,
        ic=ic if aic else None,
    )
