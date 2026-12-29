"""Conditional-sum-of-squares estimation of (seasonal) ARIMA models with
regressors, for :func:`statspai.arima`.

Two conventions:

``'css'`` (R ``arima(method = "CSS")``)
    The first ``p + P s`` observations of the differenced series are
    conditioned on: the residual recursion starts after them, with the
    earlier innovations set to zero. ``sigma2`` is the residual sum of
    squares over the ``n_w - p - P s`` residuals; the log-likelihood is
    ``-n_w / 2 (log(2 pi sigma2) + 1)``, ``n_w`` the length of the
    differenced series.

``'condition'`` (Stata ``arima, condition``)
    Presample disturbances and innovations are set to zero and every
    observation of the differenced series has a residual; ``sigma2`` is
    the mean squared residual.

The estimates minimise the residual sum of squares (a Levenberg-Marquardt
search on the residual vector, whose Jacobian is computed by complex-step
differentiation of the filter, exact to rounding).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _arima_helpers as _lags


class _Spec:
    """Lag structure of the model and the layout of the coefficient vector
    ``[regressors, ar, ma, seasonal ar, seasonal ma]``."""

    def __init__(
        self,
        ar: Any,
        ma: Any,
        seasonal: Optional[Tuple[int, int, int, int]],
        k_x: int,
    ) -> None:
        self.ar_lags = _lags.lag_list(ar)
        self.ma_lags = _lags.lag_list(ma)
        self.P, self.D, self.Q, self.s = seasonal if seasonal else (0, 0, 0, 0)
        self.k_x = int(k_x)
        self.p_max = _lags.max_lag(ar)
        self.q_max = _lags.max_lag(ma)
        self.n_cond = self.p_max + self.P * self.s
        self.k_arma = len(self.ar_lags) + len(self.ma_lags) + self.P + self.Q
        self.k = self.k_x + self.k_arma

    def polys(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """AR polynomial ``[1, -phi..]`` and MA polynomial ``[1, theta..]``
        in powers of the lag operator, seasonal parts multiplied in."""
        v = z[self.k_x :]
        i = 0
        ar = np.zeros(self.p_max + 1, dtype=v.dtype)
        ar[0] = 1.0
        for lag in self.ar_lags:
            ar[lag] = -v[i]
            i += 1
        ma = np.zeros(self.q_max + 1, dtype=v.dtype)
        ma[0] = 1.0
        for lag in self.ma_lags:
            ma[lag] = v[i]
            i += 1
        if self.P:
            sar = np.zeros(self.P * self.s + 1, dtype=v.dtype)
            sar[0] = 1.0
            sar[self.s :: self.s] = -v[i : i + self.P]
            ar = np.convolve(ar, sar)
            i += self.P
        if self.Q:
            sma = np.zeros(self.Q * self.s + 1, dtype=v.dtype)
            sma[0] = 1.0
            sma[self.s :: self.s] = v[i : i + self.Q]
            ma = np.convolve(ma, sma)
        return ar, ma

    def names(self, reg_names: Sequence[str]) -> List[str]:
        out = list(reg_names)
        out += [f"ar.L{lag}" for lag in self.ar_lags]
        out += [f"ma.L{lag}" for lag in self.ma_lags]
        out += [f"ar.S.L{self.s * j}" for j in range(1, self.P + 1)]
        out += [f"ma.S.L{self.s * j}" for j in range(1, self.Q + 1)]
        return out


def _difference(a: np.ndarray, d: int, D: int, s: int) -> np.ndarray:
    for _ in range(d):
        a = np.diff(a, axis=0)
    for _ in range(D):
        a = a[s:] - a[:-s]
    return a


def _residuals(
    z: np.ndarray,
    w: np.ndarray,
    Xw: Optional[np.ndarray],
    spec: _Spec,
    convention: str,
) -> np.ndarray:
    """Residuals of the conditional recursion (complex ``z`` allowed)."""
    from scipy.signal import lfilter, lfiltic

    dtype = np.result_type(z.dtype, w.dtype)
    u = (w - Xw @ z[: spec.k_x]) if Xw is not None and spec.k_x else w.astype(dtype)
    ar, ma = spec.polys(z)
    if convention == "condition" or spec.n_cond == 0:
        return np.asarray(lfilter(ar, ma, u))
    nc = spec.n_cond
    zi = lfiltic(ar, ma, y=np.zeros(len(ma) - 1, dtype=u.dtype), x=u[nc - 1 :: -1])
    return np.asarray(lfilter(ar, ma, u[nc:], zi=zi)[0])


def _jacobian(
    z: np.ndarray,
    w: np.ndarray,
    Xw: Optional[np.ndarray],
    spec: _Spec,
    convention: str,
) -> np.ndarray:
    """Exact Jacobian of the residual vector by complex-step derivatives."""
    h = 1e-30
    if z.shape[0] == 0:
        return np.zeros((_residuals(z, w, Xw, spec, convention).shape[0], 0))
    cols = []
    for j in range(z.shape[0]):
        zc = z.astype(complex)
        zc[j] += 1j * h
        cols.append(_residuals(zc, w, Xw, spec, convention).imag / h)
    return np.column_stack(cols)


def _sse_hessian(
    z: np.ndarray,
    w: np.ndarray,
    Xw: Optional[np.ndarray],
    spec: _Spec,
    convention: str,
) -> np.ndarray:
    """Hessian of the residual sum of squares: central differences of its
    exact gradient ``2 J'e``."""

    def grad(v: np.ndarray) -> np.ndarray:
        e = _residuals(v, w, Xw, spec, convention).real
        return np.asarray(2.0 * _jacobian(v, w, Xw, spec, convention).T @ e)

    k = z.shape[0]
    H = np.empty((k, k))
    for j in range(k):
        step = 1e-5 * max(1.0, abs(float(z[j])))
        zp, zm = z.copy(), z.copy()
        zp[j] += step
        zm[j] -= step
        H[:, j] = (grad(zp) - grad(zm)) / (2.0 * step)
    return 0.5 * (H + H.T)


def _minimise(
    w: np.ndarray,
    Xw: Optional[np.ndarray],
    spec: _Spec,
    convention: str,
) -> Tuple[np.ndarray, bool]:
    from scipy.optimize import least_squares

    beta0 = _lstsq(Xw, w, rcond=None)[0] if Xw is not None and spec.k_x else np.empty(0)
    starts = [np.r_[beta0, np.zeros(spec.k_arma)]]
    if spec.k_arma:
        starts.append(np.r_[beta0, np.full(spec.k_arma, 0.1)])
        starts.append(np.r_[beta0, np.full(spec.k_arma, -0.1)])

    def fun(z: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            e = _residuals(z, w, Xw, spec, convention)
        return np.where(np.isfinite(e), e, 1e150)

    def jac(z: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            J = _jacobian(z, w, Xw, spec, convention)
        return np.where(np.isfinite(J), J, 0.0)

    best: Optional[Any] = None
    for z0 in starts:
        try:
            res = least_squares(
                fun,
                z0,
                jac=jac,
                method="lm",
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
                max_nfev=2000,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(res.cost):
            continue
        if best is None or res.cost < best.cost - 1e-12 * max(1.0, best.cost):
            best = res
    if best is None:
        raise MethodIncompatibility(
            "arima: the conditional-sum-of-squares search failed from every "
            "starting point.",
            recovery_hint="Try a lower order, or method='statespace' (exact "
            "maximum likelihood).",
        )
    x = np.asarray(best.x, dtype=float)
    # the sum of squares changes by less than its rounding within 1e-6
    # standard errors of the minimum; its exact gradient does not
    for _ in range(3 if x.size and best.cost > 0.0 else 0):
        J = jac(x)
        g = 2.0 * J.T @ fun(x)
        try:
            H = _sse_hessian(x, w, Xw, spec, convention)
            np.linalg.cholesky(H)
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        gain = float(-g @ step) / (2.0 * best.cost)  # relative to the SSE
        if not (np.isfinite(step).all() and 0.0 <= gain < 1e-8):
            break
        x = x + step
        if gain < 1e-24:
            break
    return x, bool(best.status > 0)


class _ConditionalModel:
    """Forecasts and predictions of a conditionally estimated ARIMA model,
    with the interface :class:`ARIMAResult` uses (``get_forecast``,
    ``get_prediction``, ``model.endog``)."""

    def __init__(
        self,
        y: np.ndarray,
        X_level: Optional[np.ndarray],
        coef: np.ndarray,
        sigma2: float,
        spec: _Spec,
        d: int,
        e_level: np.ndarray,
    ) -> None:
        self.y = y
        self.X_level = X_level
        self.coef = coef
        self.sigma2 = float(sigma2)
        self.spec = spec
        self.d = int(d)
        self.e_level = e_level  # innovations on the level index, 0 presample
        ar, ma = spec.polys(coef)
        full = ar
        for _ in range(self.d):
            full = np.convolve(full, [1.0, -1.0])
        if spec.D:
            seas = np.zeros(spec.s + 1)
            seas[0], seas[-1] = 1.0, -1.0
            for _ in range(spec.D):
                full = np.convolve(full, seas)
        self.ar_full = full
        self.ma = ma
        self.model = SimpleNamespace(endog=y)

    def _xb(self, X: Optional[np.ndarray]) -> np.ndarray:
        if X is None or not self.spec.k_x:
            return np.zeros(0 if X is None else X.shape[0])
        return np.asarray(X @ self.coef[: self.spec.k_x], dtype=float)

    def psi(self, h: int) -> np.ndarray:
        from scipy.signal import lfilter

        imp = np.zeros(h)
        imp[0] = 1.0
        return np.asarray(lfilter(self.ma, self.ar_full, imp))

    def _recursion(self, u: np.ndarray, e: np.ndarray, start: int, stop: int) -> None:
        """Fill ``u[start:stop]`` with forecasts, innovations ``e`` there 0."""
        a, m = self.ar_full, self.ma
        for t in range(start, stop):
            val = 0.0
            for i in range(1, a.shape[0]):
                if t - i >= 0:
                    val -= a[i] * u[t - i]
            for j in range(1, m.shape[0]):
                if t - j >= 0:
                    val += m[j] * e[t - j]
            u[t] = val
            e[t] = 0.0

    def get_forecast(self, steps: int, exog: Optional[np.ndarray] = None) -> Any:
        n, h = self.y.shape[0], int(steps)
        xb_in = self._xb(self.X_level) if self.X_level is not None else np.zeros(n)
        if xb_in.size == 0:
            xb_in = np.zeros(n)
        u = np.r_[self.y - xb_in, np.zeros(h)]
        e = np.r_[self.e_level, np.zeros(h)]
        self._recursion(u, e, n, n + h)
        xb_out = self._xb(np.asarray(exog, dtype=float)) if exog is not None else None
        pred = u[n:] + (xb_out if xb_out is not None and xb_out.size else 0.0)
        se = np.sqrt(self.sigma2 * np.cumsum(self.psi(h) ** 2))
        return SimpleNamespace(predicted_mean=pred, se_mean=se)

    def dynamic_prediction(self, t0: int) -> Tuple[np.ndarray, np.ndarray]:
        """Predictions of every period from ``t0`` on, made with the data
        up to ``t0 - 1`` only (Stata ``predict, dynamic(t0)``), and their
        mean squared errors."""
        n = self.y.shape[0]
        xb = self._xb(self.X_level) if self.X_level is not None else np.zeros(n)
        if xb.size == 0:
            xb = np.zeros(n)
        u = self.y - xb
        e = self.e_level.copy()
        u = u.copy()
        self._recursion(u, e, t0, n)
        h = n - t0
        mse = self.sigma2 * np.cumsum(self.psi(h) ** 2) if h > 0 else np.empty(0)
        return u[t0:] + xb[t0:], mse


def fit_conditional(
    *,
    y: np.ndarray,
    exog: Optional[np.ndarray],
    exog_names: Tuple[str, ...],
    order: Tuple[Any, int, Any],
    seasonal_order: Optional[Tuple[int, int, int, int]],
    det: Optional[str],
    convention: str,
    vce: str,
) -> Dict[str, Any]:
    """Estimate the model; returns the pieces :func:`statspai.arima` puts
    into an :class:`ARIMAResult`."""
    n = y.shape[0]
    d = int(order[1])
    D, s = (
        (int(seasonal_order[1]), int(seasonal_order[3])) if seasonal_order else (0, 0)
    )
    nd = d + D * s
    cols: List[np.ndarray] = []
    reg_names: List[str] = []
    if det == "const":
        cols.append(np.ones(n))
        reg_names.append("const")
    elif det == "drift":
        cols.append(np.arange(1, n + 1, dtype=float))
        reg_names.append("drift")
    if exog is not None:
        cols.extend(np.asarray(exog, dtype=float).T)
        reg_names.extend(exog_names)
    X_level = np.column_stack(cols) if cols else None
    w = _difference(y, d, D, s)
    Xw = _difference(X_level, d, D, s) if X_level is not None else None
    spec = _Spec(order[0], order[2], seasonal_order, len(reg_names))
    n_w = w.shape[0]
    m = n_w - (spec.n_cond if convention == "css" else 0)
    if m <= spec.k + 1:
        raise DataInsufficient(
            f"arima: {m} residual(s) for {spec.k + 1} parameters in the "
            "conditional sum of squares.",
            recovery_hint="Use a longer series or a lower order.",
            diagnostics={"n_residuals": int(m), "n_params": int(spec.k + 1)},
        )
    if spec.k:
        z, converged = _minimise(w, Xw, spec, convention)
    else:
        z, converged = np.empty(0), True
    e = _residuals(z, w, Xw, spec, convention)
    sse = float(e @ e)
    sigma2 = sse / m
    n_ll = n_w if convention == "css" else m
    llf = -0.5 * n_ll * (np.log(2.0 * np.pi * sigma2) + 1.0)
    if not converged:
        warnings.warn(
            "arima: the conditional-sum-of-squares search did not report "
            "convergence; the estimates may not minimise the sum of squares.",
            ConvergenceWarning,
            stacklevel=3,
        )
    # Information of the conditional likelihood over the m residuals, at
    # sigma2 = SSE / m: coefficients H_sse / (2 sigma2), sigma2 m / (2
    # sigma2^2), no cross term at the minimum.
    k = spec.k
    A = np.zeros((k + 1, k + 1))
    A[:k, :k] = _sse_hessian(z, w, Xw, spec, convention) / (2.0 * sigma2)
    A[k, k] = m / (2.0 * sigma2**2)
    J = _jacobian(z, w, Xw, spec, convention)
    scores = np.column_stack(
        [-(e[:, None] * J) / sigma2, -0.5 / sigma2 + e**2 / (2.0 * sigma2**2)]
    )
    B = scores.T @ scores
    try:
        A_inv = np.linalg.inv(A)
        if vce == "oim":
            cov = A_inv
            if convention == "css":
                # R's var.coef: inverse Hessian of (n_w / 2) log SSE
                cov = cov * (m / n_w)
        elif vce == "opg":
            cov = np.linalg.inv(B)
        else:
            # Stata's vce(robust): N/(N - 1), N the differenced series
            cov = A_inv @ B @ A_inv * (n_w / (n_w - 1.0))
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "arima: the information matrix of the conditional fit is "
            "singular; a coefficient is not identified.",
            recovery_hint="Lower the order or drop a regressor.",
        ) from exc
    names = spec.names(reg_names) + ["sigma2"]
    params = pd.Series(np.r_[z, sigma2], index=names, dtype=float)
    se = pd.Series(np.sqrt(np.clip(np.diag(cov), 0.0, None)), index=names)
    vcov = pd.DataFrame(cov, index=names, columns=names)
    lead = nd + (spec.n_cond if convention == "css" else 0)
    resid = np.full(n, np.nan)
    resid[lead:] = e
    e_level = np.zeros(n)
    e_level[lead:] = e
    model = _ConditionalModel(y, X_level, z, sigma2, spec, d, e_level)
    return {
        "params": params,
        "se": se,
        "vcov": vcov,
        "llf": float(llf),
        "k": int(k + 1),
        "n_eff": int(n_w),
        "resid": resid,
        "fitted": y - resid,
        "model": model,
        "n_cond": int(lead),
        "converged": converged,
        "det": det,
    }


def build_result(
    *,
    y: np.ndarray,
    exog: Optional[np.ndarray],
    exog_names: Tuple[str, ...],
    order: Tuple[Any, int, Any],
    seasonal_order: Optional[Tuple[int, int, int, int]],
    det: Optional[str],
    convention: str,
    vce: str,
    n: int,
    index: Optional[pd.Index],
    boxcox: Optional[float],
    biasadj: bool,
    omitted: List[Dict[str, Any]],
    exog_layout: Any,
) -> Any:
    """Fit by conditional sum of squares and wrap as an ``ARIMAResult``."""
    from .arima import ARIMAResult, _lag_root_moduli, _unit_root_violation

    fit = fit_conditional(
        y=y,
        exog=exog,
        exog_names=exog_names,
        order=order,
        seasonal_order=seasonal_order,
        det=det,
        convention=convention,
        vce=vce,
    )
    params: pd.Series = fit["params"]
    k, n_eff, llf = fit["k"], fit["n_eff"], fit["llf"]
    aic = -2.0 * llf + 2.0 * k
    bic = -2.0 * llf + k * float(np.log(n_eff))
    aicc = aic + 2.0 * k * (k + 1) / max(n_eff - k - 1, 1)
    period = int(seasonal_order[3]) if seasonal_order else 1
    moduli = _lag_root_moduli(params, period)
    info: Dict[str, Any] = {
        "vce": vce,
        "method": convention,
        "omitted": omitted,
        "root_moduli": {key: round(v, 10) for key, v in moduli.items()},
        "estimator": convention,
        "n_conditioned": fit["n_cond"],
        "n_diffuse": fit["n_cond"],
        "n_used": int(n_eff),
        "converged": fit["converged"],
    }
    flag = _unit_root_violation(moduli, order, vce)
    info["near_unit_root"] = flag is not None
    if flag is not None:
        from ..exceptions import AssumptionWarning

        info["design_violations"] = [flag]
        warnings.warn(
            AssumptionWarning(
                "arima: " + flag["message"],
                recovery_hint=flag["recovery_hint"],
                diagnostics={"root_moduli": info["root_moduli"]},
                alternative_functions=list(flag["alternatives"]),
            ),
            stacklevel=3,
        )
    fitted = fit["fitted"]
    if boxcox is not None:
        from ._forecast_common import boxcox_inverse

        fitted = boxcox_inverse(fitted, boxcox)
    result = ARIMAResult(
        order=(  # type: ignore[arg-type]  # subset lags are tuples, as arima
            _lags.normalise_lags(order[0], "AR"),
            int(order[1]),
            _lags.normalise_lags(order[2], "MA"),
        ),
        seasonal_order=(
            tuple(int(v) for v in seasonal_order)  # type: ignore[arg-type]
            if seasonal_order
            else None
        ),
        params=params,
        se=fit["se"],
        aic=float(aic),
        bic=float(bic),
        aicc=float(aicc),
        log_likelihood=float(llf),
        residuals=fit["resid"],
        fitted_values=fitted,
        n=int(n),
        _model=fit["model"],
        exog_names=tuple(exog_names),
        candidates=None,
        _index=index,
        _det=det,
        boxcox=boxcox,
        biasadj=biasadj,
        model_info=info,
        vcov=fit["vcov"],
        n_used=int(n_eff),
    )
    if omitted:
        setattr(result, "_exog_layout", exog_layout)
    setattr(result, "_exog_fit", exog)
    return result
