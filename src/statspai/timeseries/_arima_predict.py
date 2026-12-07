"""In-sample predictions of a fitted :func:`statspai.arima` model: one step
ahead, dynamic from a period on, with the recursions restarted at a period,
or the structural (regression) part alone; Stata's ``predict`` after
``arima`` with ``dynamic()``, ``t0()``, ``structural`` and ``mse``."""

from __future__ import annotations

import warnings
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from . import _arima_helpers as _lags


def _position(result: Any, when: Any, what: str) -> int:
    """0-based position of ``when``: a label of the series' index, or else
    an integer position."""
    n = int(result.n)
    idx = result._index
    pos: Optional[int] = None
    if idx is not None:
        try:
            loc = idx.get_loc(when)
            if isinstance(loc, (int, np.integer)):
                pos = int(loc)
        except (KeyError, TypeError, ValueError):
            pos = None
    if pos is None:
        if isinstance(when, (int, np.integer)) and not isinstance(when, bool):
            pos = int(when)
        else:
            raise MethodIncompatibility(
                f"ARIMAResult.predict: {what}={when!r} is neither a label of "
                "the series' index nor an integer position.",
                recovery_hint="Pass a date of the index, or a 0-based position.",
            )
    if not 0 <= pos < n:
        raise MethodIncompatibility(
            f"ARIMAResult.predict: {what}={when!r} is outside the sample "
            f"(positions 0 to {n - 1}).",
            recovery_hint="Predictions beyond the sample are forecast(h).",
        )
    return pos


def _level_regressors(result: Any) -> Optional[np.ndarray]:
    n = int(result.n)
    cols: List[np.ndarray] = []
    if result._det == "const":
        cols.append(np.ones(n))
    elif result._det == "drift":
        cols.append(np.arange(1, n + 1, dtype=float))
    exog = getattr(result, "_exog_fit", None)
    if exog is not None:
        cols.append(np.asarray(exog, dtype=float).reshape(n, -1))
    return np.column_stack(cols) if cols else None


def _reg_coefs(result: Any) -> np.ndarray:
    names = ([result._det] if result._det is not None else []) + list(result.exog_names)
    return np.array([float(result.params[nm]) for nm in names])


def _endog(result: Any) -> np.ndarray:
    model = result._model
    y = getattr(model, "y", None)
    if y is None:
        y = np.asarray(model.model.endog, dtype=float).ravel()
    return np.asarray(y, dtype=float)


def predict_frame(
    result: Any,
    dynamic: Any = None,
    t0: Any = None,
    structural: bool = False,
) -> pd.DataFrame:
    """Implementation of :meth:`ARIMAResult.predict`."""
    from ._arima_css import _ConditionalModel

    n = int(result.n)
    seas = result.seasonal_order
    d = int(result.order[1])
    D, s = (int(seas[1]), int(seas[3])) if seas else (0, 0)
    nd = d + D * s
    if sum(v is not None and v is not False for v in (dynamic, t0)) > 1 or (
        structural and (dynamic is not None or t0 is not None)
    ):
        raise MethodIncompatibility(
            "ARIMAResult.predict: dynamic=, t0= and structural=True are "
            "alternatives; give one.",
            recovery_hint="Call predict once for each kind of prediction.",
        )
    conditional = isinstance(result._model, _ConditionalModel)
    y = _endog(result)
    pred: np.ndarray
    mse: Optional[np.ndarray] = np.full(n, np.nan)
    if structural:
        if nd:
            raise MethodIncompatibility(
                "ARIMAResult.predict: structural=True predicts the regression "
                "part of the level equation; with differencing the level has "
                "no such prediction.",
                recovery_hint="Fit the differenced series with d=0 to predict "
                "its structural part.",
            )
        X = _level_regressors(result)
        pred = X @ _reg_coefs(result) if X is not None else np.zeros(n)
        mse = None
    elif dynamic is not None:
        k0 = _position(result, dynamic, "dynamic")
        if k0 < int(result.model_info.get("n_conditioned", nd)):
            raise MethodIncompatibility(
                f"ARIMAResult.predict: dynamic={dynamic!r} falls among the "
                "first observations, which have no prediction.",
                recovery_hint="Start the dynamic predictions later.",
            )
        if conditional:
            pred = np.array(result.fitted_values, dtype=float)
            if result.boxcox is not None:
                pred = y - result.residuals
            dyn, dyn_mse = result._model.dynamic_prediction(k0)
            pred[k0:] = dyn
            mse = np.where(np.isnan(result.residuals), np.nan, result.sigma2)
            mse[k0:] = dyn_mse
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr = result._model.get_prediction(start=0, end=n - 1, dynamic=k0)
            pred = np.asarray(pr.predicted_mean, dtype=float).ravel()
            mse = np.asarray(pr.var_pred_mean, dtype=float).ravel()
            pred[:nd] = np.nan
            mse[:nd] = np.nan
    elif t0 is not None:
        if conditional:
            raise MethodIncompatibility(
                "ARIMAResult.predict: t0= restarts the Kalman filter; it is "
                "not defined for a conditional-sum-of-squares fit.",
                recovery_hint="Use dynamic=, or fit by exact likelihood.",
            )
        k0 = _position(result, t0, "t0")
        if k0 < nd:
            raise MethodIncompatibility(
                f"ARIMAResult.predict: t0={t0!r} falls among the first {nd} "
                "observations, which the differencing uses up.",
                recovery_hint=f"Use a position of at least {nd}.",
            )
        pred, mse = _restarted(result, y, k0, nd, d, D, s)
    else:
        pred = np.asarray(result.fitted_values, dtype=float).copy()
        if result.boxcox is not None:
            pred = y - result.residuals
        if conditional:
            mse = np.where(np.isnan(result.residuals), np.nan, result.sigma2)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr = result._model.get_prediction(start=0, end=n - 1)
            mse = np.asarray(pr.var_pred_mean, dtype=float).ravel()
            mse[:nd] = np.nan
    out = {"prediction": pred}
    if result.boxcox is not None:
        from ._forecast_common import boxcox_inverse

        out = {"prediction": boxcox_inverse(pred, result.boxcox)}
        if mse is not None:
            out["mse_transformed"] = mse
    elif mse is not None:
        out["mse"] = mse
    frame = pd.DataFrame(out)
    if result._index is not None:
        frame.index = result._index
    return frame


def _restarted(
    result: Any, y: np.ndarray, k0: int, nd: int, d: int, D: int, s: int
) -> Any:
    """One-step predictions with the filter of the differenced model
    started afresh at ``k0`` from the stationary distribution."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    n = int(result.n)
    w = y.copy()
    X = _level_regressors(result)
    for _ in range(d):
        w = np.diff(w)
        X = np.diff(X, axis=0) if X is not None else None
    for _ in range(D):
        w = w[s:] - w[:-s]
        X = X[s:] - X[:-s] if X is not None else None
    u = w - X @ _reg_coefs(result) if X is not None else w
    seas = result.seasonal_order
    ar, ma = result.order[0], result.order[2]
    sm_order = (
        _lags.lag_list(ar) if _lags.is_subset(ar) else int(ar),
        0,
        _lags.lag_list(ma) if _lags.is_subset(ma) else int(ma),
    )
    sm_seas = (int(seas[0]), 0, int(seas[2]), int(seas[3])) if seas else (0, 0, 0, 0)
    arma_names = [
        nm
        for nm in result.params.index
        if str(nm).startswith(("ar.", "ma.")) or nm == "sigma2"
    ]
    params = np.array([float(result.params[nm]) for nm in arma_names])
    model = SARIMAX(
        u[k0 - nd :],
        order=sm_order,
        seasonal_order=sm_seas,
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.filter(params)
    u_hat = np.asarray(res.fittedvalues, dtype=float).ravel()
    var = np.asarray(res.get_prediction().var_pred_mean, dtype=float).ravel()
    pred = np.full(n, np.nan)
    mse = np.full(n, np.nan)
    # the level prediction differs from the observation by the same error
    # as the prediction of the differenced series
    pred[k0:] = y[k0:] - (u[k0 - nd :] - u_hat)
    mse[k0:] = var
    return pred, mse
