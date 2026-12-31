"""MIDAS regression: a low-frequency outcome on many high-frequency lags.

``y_t = c + z_t' g + sum_j b_j sum_{i=1}^{d_j} w(i; theta_j) x_{j, t, i} + e_t``

where ``x_{j, t, 1}, ..., x_{j, t, d}`` are the high-frequency observations
of regressor ``j`` dated in or before period ``t``, most recent first. The
weights are a parsimonious function of a few parameters and sum to one, so
``b_j`` is the total effect. Estimated by nonlinear least squares, with the
conventions of R's ``midasr::midas_r`` (``nealmon`` and ``nbeta`` weights).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import optimize, stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._units import column_scales, unit_scale, unscale_matrix
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

__all__ = ["midas", "midas_lags", "MIDASResult"]

_WEIGHTS = ("nealmon", "nbeta", "umidas")


# --------------------------------------------------------------- weights
def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    out: np.ndarray = e / e.sum()
    return out


def _nealmon(theta: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    """Weights ``exp(sum_k theta_k i^k) / sum``, ``i = 1..d``, and their
    Jacobian ``d w / d theta`` (d x q)."""
    i = np.arange(1, d + 1, dtype=float)
    powers = np.column_stack([i ** (k + 1) for k in range(theta.size)])
    w = _softmax(powers @ theta)
    jac = w[:, None] * (powers - w @ powers)
    return w, jac


def _beta_grid(d: int) -> np.ndarray:
    eps = np.finfo(float).eps
    x = np.arange(d, dtype=float) / (d - 1)
    x[0], x[-1] = eps, 1.0 - eps
    return x


def _nbeta(theta: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalised beta weights ``x_i^(a-1) (1-x_i)^(b-1) / sum`` on
    ``x_i = (i-1)/(d-1)`` with the end points moved in by machine epsilon
    (``midasr::nbeta``), and the Jacobian with respect to ``(a, b)``."""
    x = _beta_grid(d)
    logs = np.column_stack([np.log(x), np.log1p(-x)])
    w = _softmax(logs @ (theta - 1.0))
    jac = w[:, None] * (logs - w @ logs)
    return w, jac


def _weights(kind: str, theta: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    if kind == "nealmon":
        return _nealmon(theta, d)
    return _nbeta(theta, d)


# ---------------------------------------------------------------- result
class MIDASResult(ResultProtocolMixin):
    """Fitted MIDAS regression (:func:`midas`).

    Attributes
    ----------
    params, std_errors, tvalues, pvalues : pandas.Series
        Intercept, low-frequency regressors, then for each high-frequency
        regressor ``x``: ``x`` (its total effect ``b``) and ``x:theta1`` ...
        (the weight parameters; none for ``'umidas'``, whose rows are the
        lag coefficients ``x:lag1`` ...). Standard errors are the
        nonlinear-least-squares ones, ``s^2 (J'J)^{-1}`` with
        ``s^2 = SSR / (n - k)``; p-values from ``t(n - k)``.
    vcov : pandas.DataFrame
    lag_weights : dict of pandas.DataFrame
        For each high-frequency regressor: ``weight`` and ``coef = b *
        weight`` by lag (lag 1 = most recent).
    ssr, sigma, r2, adj_r2, aic, bic : float
        ``aic = n ln(SSR / n) + 2 k`` and ``bic = n ln(SSR / n) + k ln n``.
    n_obs : int
    fitted, residuals : pandas.Series

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> lags = sp.midas_lags(rng.normal(size=600), m=3, lags=6, name="x")
    >>> w = np.exp(-0.4 * np.arange(1, 7)); w /= w.sum()
    >>> y = 1 + 2 * lags.fillna(0).to_numpy() @ w + 0.3 * rng.normal(size=200)
    >>> fit = sp.midas(lags.assign(y=y), "y", list(lags.columns), n_theta=1)
    >>> isinstance(fit, sp.MIDASResult), bool(abs(fit.params["x"] - 2) < 0.2)
    (True, True)
    """

    def __init__(self, **f: Any) -> None:
        self.params: pd.Series = f["params"]
        self.vcov: pd.DataFrame = f["vcov"]
        self.std_errors = pd.Series(
            np.sqrt(np.clip(np.diag(self.vcov.to_numpy()), 0.0, None)),
            index=self.params.index,
        )
        self.lag_weights: Dict[str, pd.DataFrame] = f["lag_weights"]
        self.weights_kind: Dict[str, str] = f["weights_kind"]
        self.ssr: float = f["ssr"]
        self.n_obs: int = f["n_obs"]
        self.df_resid: int = f["df_resid"]
        self.sigma = float(np.sqrt(self.ssr / self.df_resid))
        self.r2: float = f["r2"]
        self.adj_r2 = 1.0 - (1.0 - self.r2) * (self.n_obs - 1) / self.df_resid
        k = self.params.size
        n = self.n_obs
        self.aic = float(n * np.log(self.ssr / n) + 2 * k)
        self.bic = float(n * np.log(self.ssr / n) + k * np.log(n))
        self.fitted: pd.Series = f["fitted"]
        self.residuals: pd.Series = f["residuals"]
        self.converged: bool = f["converged"]
        self._spec: Dict[str, Any] = f["spec"]

    @property
    def tvalues(self) -> pd.Series:
        """``params / std_errors``."""
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values from ``t(n - k)`` (as ``midasr``)."""
        t = self.tvalues.abs().to_numpy(dtype=float)
        return pd.Series(2.0 * stats.t.sf(t, self.df_resid), index=self.params.index)

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """Fitted values for new rows holding the same columns."""
        spec = self._spec
        X = _design(
            data, spec["exog"], spec["hf"], spec["intercept"], "MIDASResult.predict"
        )
        return pd.Series(
            _mean(self.params.to_numpy(float), X, spec)[0], index=data.index
        )

    def summary(self) -> str:
        """Coefficient table and fit statistics."""
        tab = pd.DataFrame(
            {
                "coef": self.params,
                "se": self.std_errors,
                "t": self.tvalues,
                "p": self.pvalues,
            }
        )
        kinds = ", ".join(f"{x}: {k}" for x, k in self.weights_kind.items())
        lines = [
            f"MIDAS regression ({kinds})",
            f"n = {self.n_obs}, residual s.e. = {self.sigma:.6g} on "
            f"{self.df_resid} df, R2 = {self.r2:.4f}",
            tab.to_string(float_format=lambda v: f"{v:.6g}"),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"MIDASResult(n_obs={self.n_obs}, ssr={self.ssr:.6g})"


# ----------------------------------------------------------- estimation
def _design(
    data: pd.DataFrame,
    exog: List[str],
    hf: List[Tuple[str, List[str], str, int]],
    intercept: bool,
    who: str,
) -> Dict[str, np.ndarray]:
    cols = list(exog) + [c for _, cs, _, _ in hf for c in cs]
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{who}: column(s) {missing} are not in the data.",
            recovery_hint="Build the lag columns with sp.midas_lags.",
        )
    n = len(data)
    Z = data[exog].to_numpy(dtype=float) if exog else np.empty((n, 0))
    if intercept:
        Z = np.column_stack([np.ones(n), Z])
    out = {"Z": Z}
    for name, cs, _, _ in hf:
        out[name] = data[cs].to_numpy(dtype=float)
    return out


def _mean(
    p: np.ndarray, X: Dict[str, np.ndarray], spec: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Fitted values and their Jacobian with respect to ``p``."""
    Z = X["Z"]
    n = Z.shape[0]
    pos = Z.shape[1]
    mean = Z @ p[:pos]
    jac = [Z]
    for name, cs, kind, q in spec["hf"]:
        Xh = X[name]
        if kind == "umidas":
            mean = mean + Xh @ p[pos : pos + len(cs)]
            jac.append(Xh)
            pos += len(cs)
            continue
        b, theta = p[pos], p[pos + 1 : pos + 1 + q]
        w, dw = _weights(kind, theta, len(cs))
        agg = Xh @ w
        mean = mean + b * agg
        jac.append(agg[:, None])
        jac.append(b * (Xh @ dw))
        pos += 1 + q
    return mean, (np.column_stack(jac) if jac else np.empty((n, 0)))


def _default_starts(kind: str, q: int) -> List[np.ndarray]:
    if kind == "nealmon":
        base = [np.zeros(q)]
        if q >= 1:
            for t1 in (-0.5, 0.5):
                s = np.zeros(q)
                s[0] = t1
                base.append(s)
        return base
    return [np.array([1.0, 1.0]), np.array([1.0, 5.0]), np.array([2.0, 2.0])]


def midas(
    data: pd.DataFrame,
    y: str,
    x: Union[Sequence[str], Mapping[str, Sequence[str]]],
    *,
    weights: Union[str, Mapping[str, str]] = "nealmon",
    n_theta: int = 2,
    exog: Optional[Sequence[str]] = None,
    intercept: bool = True,
    start: Optional[Mapping[str, Sequence[float]]] = None,
) -> MIDASResult:
    """MIDAS regression of a low-frequency outcome on high-frequency lags.

    ============================================  ===============================
    Call                                          R ``midasr``
    ============================================  ===============================
    ``sp.midas(df, 'y', lags, weights='nealmon')``  ``midas_r(y ~ mls(x, 0:11, 3,
                                                  nealmon), start=...)``
    ``weights='nbeta'``                           ``mls(x, ..., nbeta)``
    ``weights='umidas'``                          ``lm(y ~ mls(x, 0:11, 3))``
    ============================================  ===============================

    Parameters
    ----------
    data : pandas.DataFrame
        One row per low-frequency period, with the outcome and the
        high-frequency lags as columns (:func:`midas_lags` builds them).
        Rows with a missing value in any column used are dropped.
    y : str
        The outcome.
    x : list of str, or dict of name to list of str
        The lag columns of one high-frequency regressor, **most recent
        first** (lag 1 is the last high-frequency observation of the
        period, ``mls`` lag 0 in ``midasr``); or a dict mapping a name to
        such a list for several regressors.
    weights : {'nealmon', 'nbeta', 'umidas'} or dict, default 'nealmon'
        ``'nealmon'``: normalised exponential Almon, ``w_i proportional
        to exp(theta_1 i + ... + theta_q i^q)``; ``'nbeta'``: normalised
        beta, ``w_i proportional to x_i^(a-1) (1 - x_i)^(b-1)`` on
        ``x_i = (i - 1)/(d - 1)``; ``'umidas'``: one free coefficient per
        lag (ordinary least squares). A dict sets it per regressor.
    n_theta : int, default 2
        Order ``q`` of the exponential Almon polynomial (``'nbeta'`` always
        has two parameters).
    exog : list of str, optional
        Low-frequency regressors (e.g. lags of ``y``) entering linearly.
    intercept : bool, default True
    start : dict, optional
        Starting values per regressor name: ``[b, theta_1, ...]``. The
        default tries a few shapes (flat, declining, rising) and keeps the
        smallest sum of squares.

    Returns
    -------
    MIDASResult

    Raises
    ------
    MethodIncompatibility
        Unknown weights, fewer than three lags for a weighted regressor,
        bad ``start``.
    DataInsufficient
        No more observations than parameters.
    ConvergenceFailure
        No start converged.
    IdentificationFailure
        A singular Jacobian at the estimate (e.g. a total effect ``b = 0``,
        at which the weight parameters are not identified).

    Notes
    -----
    The objective is the sum of squared residuals; it is minimised by
    Levenberg-Marquardt with analytic derivatives and very tight
    tolerances, so the estimate is the least-squares point that
    ``midasr::midas_r(..., Ofunction = "nls")`` reports. Beta weights put
    (almost) zero weight on the last lag by construction, and when ``a`` is
    near one the first lag sits at the boundary of the grid, so their
    standard errors can be small or unstable; compare the fit with
    ``'umidas'`` before reading them.

    .. versionchanged:: 1.62.0
        The fit and the identification check no longer depend on the units of
        the outcome and the regressors; a model in other units could be refused
        as not identified.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x_hf = rng.normal(size=600)                     # monthly
    >>> lags = sp.midas_lags(x_hf, m=3, lags=6, name="x")  # 200 quarters
    >>> w = np.exp(-0.4 * np.arange(1, 7)); w /= w.sum()
    >>> y = 1 + 2 * lags.fillna(0).to_numpy() @ w + 0.3 * rng.normal(size=200)
    >>> df = lags.assign(y=y)
    >>> fit = sp.midas(df, "y", list(lags.columns), weights="nealmon", n_theta=1)
    >>> bool(abs(fit.params["x"] - 2) < 0.2)
    True
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "midas: data must be a pandas DataFrame.",
            recovery_hint="Build the lag columns with sp.midas_lags.",
        )
    if isinstance(x, str):
        raise MethodIncompatibility(
            "midas: x is the list of lag columns, not one column name.",
            recovery_hint="x=['x_1', 'x_2', ...], most recent first.",
        )
    hf_cols = (
        {"x": list(x)}
        if not isinstance(x, Mapping)
        else {str(k): list(v) for k, v in x.items()}
    )
    if int(n_theta) != n_theta or n_theta < 1:
        raise MethodIncompatibility(
            f"midas: n_theta must be a positive integer, got {n_theta!r}.",
            recovery_hint="n_theta=2 is the usual exponential Almon.",
        )
    hf: List[Tuple[str, List[str], str, int]] = []
    for name, cols in hf_cols.items():
        kind = weights.get(name, "nealmon") if isinstance(weights, Mapping) else weights
        kind = str(kind).lower()
        if kind not in _WEIGHTS:
            raise MethodIncompatibility(
                f"midas: weights={kind!r} is not one of {list(_WEIGHTS)}.",
                recovery_hint="'nealmon' is the exponential Almon polynomial.",
            )
        if kind != "umidas" and len(cols) < 3:
            raise MethodIncompatibility(
                f"midas: regressor {name!r} has {len(cols)} lag(s); weighted "
                "MIDAS needs at least three.",
                recovery_hint="Use weights='umidas' for one or two lags.",
            )
        q = int(n_theta) if kind == "nealmon" else (2 if kind == "nbeta" else 0)
        hf.append((name, cols, kind, q))
    exog_l = [str(c) for c in (exog or [])]
    used = [y] + exog_l + [c for _, cs, _, _ in hf for c in cs]
    missing = [c for c in used if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"midas: column(s) {missing} are not in the data.",
            recovery_hint="Check the names in y, x and exog.",
        )
    sample = data[used].dropna()
    yv = sample[y].to_numpy(dtype=float)
    X = _design(sample, exog_l, hf, bool(intercept), "midas")
    spec = {"hf": hf, "exog": exog_l, "intercept": bool(intercept)}
    # The weight parameters have no units but the other coefficients do, so
    # least squares and the rank check run on data of size one (powers of
    # two; 1 for ordinary data). ``back`` takes the estimates to data units.
    y_unit = unit_scale(float(np.std(yv)), 2.0**-4, 2.0**4)
    yv = yv / y_unit
    z_unit = column_scales(X["Z"])
    X["Z"] = X["Z"] / z_unit
    back = [y_unit / z_unit]
    for name, cs, kind, q in hf:
        rms = float(np.sqrt(np.mean(X[name] ** 2)))
        x_unit = unit_scale(rms, 2.0**-4, 2.0**4)
        X[name] = X[name] / x_unit
        back.append(np.full(len(cs) if kind == "umidas" else 1, y_unit / x_unit))
        back.append(np.ones(0 if kind == "umidas" else q))
    names = (["(Intercept)"] if intercept else []) + exog_l
    for name, cs, kind, q in hf:
        if kind == "umidas":
            names += [f"{name}:lag{i + 1}" for i in range(len(cs))]
        else:
            names += [name] + [f"{name}:theta{i + 1}" for i in range(q)]
    n, k = yv.size, len(names)
    if n <= k:
        raise DataInsufficient(
            f"midas: {n} complete observation(s) for {k} parameters.",
            recovery_hint="Use fewer lags or a smaller polynomial.",
        )

    def linear_part(shapes: Dict[str, np.ndarray]) -> np.ndarray:
        # given the weight parameters the model is linear: solve it
        cols = [X["Z"]]
        for name, cs, kind, q in hf:
            if kind == "umidas":
                cols.append(X[name])
            else:
                cols.append(
                    (X[name] @ _weights(kind, shapes[name], len(cs))[0])[:, None]
                )
        coef = _lstsq(np.column_stack(cols), yv, rcond=None)[0]
        out = list(coef[: X["Z"].shape[1]])
        pos = X["Z"].shape[1]
        for name, cs, kind, q in hf:
            if kind == "umidas":
                out += list(coef[pos : pos + len(cs)])
                pos += len(cs)
            else:
                out += [coef[pos]] + list(shapes[name])
                pos += 1
        return np.asarray(out, dtype=float)

    starts: List[np.ndarray] = []
    weighted = [(nm, kd, q) for nm, _, kd, q in hf if kd != "umidas"]
    if start is not None:
        unknown = [s for s in start if s not in hf_cols]
        if unknown:
            raise MethodIncompatibility(
                f"midas: start names {unknown}, which are not regressors.",
                recovery_hint=f"Regressors: {list(hf_cols)}.",
            )
        shapes = {}
        for nm, kd, q in weighted:
            if nm in start:
                s = np.asarray(start[nm], dtype=float)
                if s.size != q + 1:
                    raise MethodIncompatibility(
                        f"midas: start[{nm!r}] has {s.size} values; it needs "
                        f"{q + 1} (b and {q} weight parameter(s)).",
                        recovery_hint="start={'x': [b, theta1, ...]}.",
                    )
                shapes[nm] = s[1:]
            else:
                shapes[nm] = _default_starts(kd, q)[0]
        starts.append(linear_part(shapes))
    else:
        grids = [_default_starts(kd, q) for _, kd, q in weighted]
        import itertools

        for combo in itertools.product(*grids) if grids else [()]:
            starts.append(
                linear_part({nm: c for (nm, _, _), c in zip(weighted, combo)})
            )

    def resid(p: np.ndarray) -> np.ndarray:
        out: np.ndarray = _mean(p, X, spec)[0] - yv
        return out

    def jac(p: np.ndarray) -> np.ndarray:
        return _mean(p, X, spec)[1]

    best = None
    if not weighted:
        p_hat = starts[0]
        best_ok = True
    else:
        for p0 in starts:
            sol = optimize.least_squares(
                resid,
                p0,
                jac=jac,
                method="lm",
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
                max_nfev=20000,
            )
            if not np.all(np.isfinite(sol.x)):
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        if best is None:
            raise ConvergenceFailure(
                "midas: nonlinear least squares failed from every start.",
                recovery_hint="Pass start={'x': [b, theta1, ...]}.",
            )
        p_hat = best.x
        best_ok = bool(best.status > 0)
    e = -resid(p_hat)
    J = jac(p_hat)
    ssr = float(e @ e)
    JtJ = J.T @ J
    if np.linalg.matrix_rank(JtJ, tol=1e-10 * max(1.0, float(np.abs(JtJ).max()))) < k:
        raise IdentificationFailure(
            "midas: the Jacobian is singular at the estimate, so the weight "
            "parameters are not identified (a total effect near zero, or "
            "redundant lag columns).",
            recovery_hint="Try weights='umidas' or fewer weight parameters.",
        )
    unscale = np.concatenate(back)
    V = unscale_matrix(ssr / (n - k) * np.linalg.inv(JtJ), unscale)
    p_hat = p_hat * unscale
    e, yv, ssr = e * y_unit, yv * y_unit, ssr * y_unit**2
    tss = float(((yv - yv.mean()) ** 2).sum()) if intercept else float(yv @ yv)
    lag_weights: Dict[str, pd.DataFrame] = {}
    pos = X["Z"].shape[1]
    for name, cs, kind, q in hf:
        if kind == "umidas":
            coef = p_hat[pos : pos + len(cs)]
            tot = coef.sum()
            wts = coef / tot if tot != 0 else np.full(len(cs), np.nan)
            pos += len(cs)
        else:
            wts = _weights(kind, p_hat[pos + 1 : pos + 1 + q], len(cs))[0]
            coef = p_hat[pos] * wts
            pos += 1 + q
        lag_weights[name] = pd.DataFrame(
            {"column": cs, "weight": wts, "coef": coef},
            index=pd.Index(range(1, len(cs) + 1), name="lag"),
        )
    return MIDASResult(
        params=pd.Series(p_hat, index=names),
        vcov=pd.DataFrame(V, index=names, columns=names),
        lag_weights=lag_weights,
        weights_kind={nm: kd for nm, _, kd, _ in hf},
        ssr=ssr,
        n_obs=int(n),
        df_resid=int(n - k),
        r2=1.0 - ssr / tss,
        fitted=pd.Series(yv - e, index=sample.index),
        residuals=pd.Series(e, index=sample.index),
        converged=best_ok,
        spec=spec,
    )


def midas_lags(
    x: Any,
    m: int,
    lags: int,
    *,
    n_low: Optional[int] = None,
    name: str = "x",
) -> pd.DataFrame:
    """High-frequency lags aligned to low-frequency periods (``midasr::mls``).

    Parameters
    ----------
    x : array-like
        The high-frequency series in time order; its length is ``m`` times
        the number of low-frequency periods (the last high-frequency value
        is the last sub-period of the last low-frequency period).
    m : int
        High-frequency observations per low-frequency period (3 for months
        in a quarter).
    lags : int
        Number of lags; column ``<name>_<i>`` holds the ``i``-th most
        recent value (``i = 1`` is the last sub-period of the period).
    n_low : int, optional
        Number of low-frequency periods; default ``len(x) // m`` (``len(x)``
        must then be a multiple of ``m``).
    name : str, default 'x'

    Returns
    -------
    pandas.DataFrame
        ``n_low`` rows, ``lags`` columns, NaN where a lag precedes the data.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> sp.midas_lags(np.arange(1.0, 7.0), m=3, lags=4).iloc[1].tolist()
    [6.0, 5.0, 4.0, 3.0]
    """
    v = np.asarray(x, dtype=float).ravel()
    if int(m) != m or m < 1 or int(lags) != lags or lags < 1:
        raise MethodIncompatibility(
            "midas_lags: m and lags must be positive integers, "
            f"got m={m!r}, lags={lags!r}.",
            recovery_hint="m=3 for monthly data in quarters.",
        )
    m, lags = int(m), int(lags)
    if n_low is None:
        if v.size % m:
            raise MethodIncompatibility(
                f"midas_lags: {v.size} high-frequency values are not a multiple "
                f"of m={m}.",
                recovery_hint="Trim the series to whole low-frequency periods "
                "or pass n_low.",
            )
        n_low = v.size // m
    if n_low * m > v.size:
        raise DataInsufficient(
            f"midas_lags: n_low={n_low} periods need {n_low * m} values, got {v.size}.",
            recovery_hint="Pass the full high-frequency series.",
        )
    out = np.full((int(n_low), lags), np.nan)
    for t in range(int(n_low)):
        last = (t + 1) * m - 1
        for i in range(lags):
            if last - i >= 0:
                out[t, i] = v[last - i]
    return pd.DataFrame(out, columns=[f"{name}_{i + 1}" for i in range(lags)])
