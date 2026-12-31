"""Missing values of a vector ARMA process with known coefficients, and
regression with vector autoregressive errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from . import _varma_core as core
from .varma import _prepare, _start_rows

__all__ = [
    "varma_impute",
    "VARMAImputeResult",
    "reg_var_errors",
    "RegVARErrorsResult",
]


# ------------------------------------------------------------- missing values
@dataclass
class VARMAImputeResult(ResultProtocolMixin):
    """Missing values estimated by :func:`statspai.varma_impute`.

    Attributes
    ----------
    estimates : pandas.DataFrame
        ``row``, ``variable``, ``estimate`` and ``se`` of every missing value.
    vcov : numpy.ndarray
        Their joint error covariance, in the order of ``estimates``.
    data : pandas.DataFrame
        The series with the estimates filled in.
    log_likelihood : float
        Gaussian log likelihood of the observed values.
    method : {'exact', 'conditional'}

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> y = np.array([1.0, 0.5, np.nan, 0.5, 1.0])
    >>> out = sp.varma_impute(y, {"ar": [0.5], "sigma": 1.0})
    >>> round(float(out.estimates["estimate"].iloc[0]), 6)
    0.4
    """

    estimates: pd.DataFrame
    vcov: np.ndarray = field(repr=False)
    data: pd.DataFrame = field(repr=False)
    log_likelihood: float
    method: str

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsay2014multivariate",)

    def summary(self) -> str:
        return "\n".join(
            [
                f"Missing values given the model ({self.method})",
                self.estimates.to_string(index=False),
            ]
        )


def _stack(value: Any, k: int, what: str) -> Tuple[np.ndarray, np.ndarray]:
    """Coefficient matrices and their lags from a list, a ``{lag: matrix}``
    mapping or one matrix."""
    if value is None:
        value = []
    if isinstance(value, Mapping):
        lags, mats = [int(v) for v in value], list(value.values())
    else:
        if isinstance(value, np.ndarray) and value.ndim == 2:
            value = [value]
        mats = list(value)
        lags = list(range(1, len(mats) + 1))
    out = np.zeros((len(mats), k, k))
    for g, mat in enumerate(mats):
        arr = np.asarray(mat, dtype=float)
        if arr.size != k * k:
            raise MethodIncompatibility(
                f"sp.varma_impute: {what} has a matrix of shape {arr.shape}; "
                f"({k}, {k}) is needed.",
                recovery_hint="One K x K matrix per lag, row = equation.",
            )
        out[g] = arr.reshape(k, k)
    if lags and min(lags) < 1:
        raise MethodIncompatibility(
            f"sp.varma_impute: {what} has lag {min(lags)}.",
            recovery_hint="Lags start at 1.",
        )
    order = np.argsort(lags)
    return out[order], np.asarray(lags, dtype=np.int64)[order]


def _known_model(model: Any, k: int) -> Tuple[core.Reduced, np.ndarray]:
    names = getattr(model, "var_names", None)
    if names is not None and len(names) != k:
        raise MethodIncompatibility(
            f"sp.varma_impute: the model has {len(names)} series, the data {k}.",
            recovery_hint="Pass the same variables in the same order.",
        )
    red = getattr(model, "_red", None)
    if isinstance(red, core.Reduced):
        return red, np.asarray(model._sigma, dtype=float)
    B = getattr(model, "_B", None)
    if B is not None and names is not None:
        if getattr(model, "_exog", None) or model._trend == "ct":
            raise MethodIncompatibility(
                "sp.varma_impute: the VAR has exogenous variables or a trend.",
                recovery_hint="Remove them from the series first and fit the "
                "VAR to what is left.",
            )
        p = int(model._lags)
        B = np.asarray(B, dtype=float)
        ar = B[: k * p].T.reshape(k, p, k).transpose(1, 0, 2)
        c = B[k * p] if model._trend == "c" else np.zeros(k)
        lags = np.arange(1, p + 1)
        none, no_lag = np.zeros((0, k, k)), np.zeros(0, dtype=np.int64)
        red = core.Reduced(c, ar.copy(), lags, none, no_lag)
        return red, np.asarray(model.sigma_u, dtype=float)
    if not isinstance(model, Mapping):
        raise MethodIncompatibility(
            f"sp.varma_impute: cannot read a model from {type(model).__name__}.",
            recovery_hint="Pass a result of sp.varma or sp.var, or a dict with "
            "'ar', 'ma', 'const' and 'sigma'.",
        )
    extra = sorted(set(model) - {"ar", "ma", "const", "sigma"})
    if extra or "sigma" not in model:
        raise MethodIncompatibility(
            "sp.varma_impute: the model dict needs 'sigma' and may have 'ar', "
            f"'ma' and 'const'; unknown: {extra}.",
            recovery_hint="{'ar': [A1, A2], 'const': c, 'sigma': S}.",
        )
    sigma = np.asarray(model["sigma"], dtype=float).reshape(k, k)
    if np.linalg.eigvalsh((sigma + sigma.T) / 2).min() <= 0:
        raise MethodIncompatibility(
            "sp.varma_impute: sigma is not positive definite.",
            recovery_hint="Pass the innovation covariance matrix.",
        )
    const = model.get("const")
    c = np.zeros(k) if const is None else np.asarray(const, dtype=float).reshape(k)
    ar, ar_lags = _stack(model.get("ar"), k, "'ar'")
    ma, ma_lags = _stack(model.get("ma"), k, "'ma'")
    return core.Reduced(c, ar, ar_lags, ma, ma_lags), sigma


def varma_impute(
    data: Any,
    model: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    method: str = "auto",
) -> VARMAImputeResult:
    """Best linear estimates of the missing values of a vector ARMA process
    whose coefficients are known (R ``MTS::Vmiss`` and ``MTS::Vpmiss``).

    Each missing value is replaced by its conditional mean given every
    observed value before and after it, with its standard error. Whole rows
    and single components can be missing. ``sp.varma(...,
    missing='ml')`` estimates the coefficients and the missing values
    together; this function takes the coefficients as given.

    Parameters
    ----------
    data : DataFrame or array
        The series in time order, NaN where missing.
    model : VARMAResult, VARResult or dict
        Coefficients: a fit of :func:`statspai.varma` or
        :func:`statspai.var`, or a dict with ``'sigma'`` and any of ``'ar'``
        and ``'ma'`` (a list of matrices for lags 1, 2, ..., or ``{lag:
        matrix}``) and ``'const'``. The moving average has a plus sign:
        ``z_t = c + sum A_l z_{t-l} + a_t + sum M_l a_{t-l}``.
    variables : sequence of str, optional
        Columns of ``data``, in the order of the model.
    method : {'auto', 'exact', 'conditional'}, default 'auto'
        ``'exact'`` uses the stationary distribution at the start of the
        sample. ``'conditional'`` takes the first ``max(p, q)`` rows as
        given, which must be complete, with shocks of zero (or the
        ``startup`` a fit of :func:`statspai.varma` used); it also covers
        unit roots. ``'auto'`` is exact for a stationary autoregression and
        conditional otherwise.

    Returns
    -------
    VARMAImputeResult

    Examples
    --------
    An AR(1) with one gap: the estimate is ``phi (y_1 + y_3) / (1 + phi^2)``
    with variance ``sigma^2 / (1 + phi^2)``.

    >>> import numpy as np, statspai as sp
    >>> y = np.array([1.0, 0.5, np.nan, 0.5, 1.0])
    >>> out = sp.varma_impute(y, {"ar": [0.5], "sigma": 1.0})
    >>> out.estimates[["estimate", "se"]].round(4).to_numpy().tolist()
    [[0.4, 0.8944]]

    References
    ----------
    [@tsay2014multivariate]
    """
    try:
        values, names, index = _prepare(data, variables, "ml")
    except (MethodIncompatibility, DataInsufficient) as err:
        raise type(err)(
            str(err).split("\n")[0].replace("sp.varma:", "sp.varma_impute:"),
            recovery_hint=err.recovery_hint,
        ) from err
    red, sigma = _known_model(model, values.shape[1])
    if method not in ("auto", "exact", "conditional"):
        raise MethodIncompatibility(
            f"sp.varma_impute: method must be 'auto', 'exact' or "
            f"'conditional', got {method!r}.",
            recovery_hint="Use the default 'auto'.",
        )
    radius = core.ar_radius(red)
    if method == "auto":
        method = "exact" if radius < 1.0 - 1e-8 else "conditional"
    elif method == "exact" and radius >= 1.0:
        raise MethodIncompatibility(
            f"sp.varma_impute: the autoregression is not stationary (largest "
            f"root {radius:.4f}), so it has no stationary start.",
            recovery_hint="Use method='conditional'.",
        )
    gap = np.isnan(values)
    if not gap.any():
        raise MethodIncompatibility(
            "sp.varma_impute: no missing value between the first and the last "
            "observed row.",
            recovery_hint="Use .forecast() for values after the sample.",
        )
    m = 0 if method == "exact" else max(red.max_ar, red.max_ma)
    if gap[:m].any():
        raise MethodIncompatibility(
            f"sp.varma_impute: method='conditional' takes the first {m} rows "
            "as given and one of them has a missing value.",
            recovery_hint="Start the sample at a complete stretch, or use "
            "method='exact' if the process is stationary.",
        )
    # the shocks of those rows: what the model was fitted with, zero otherwise
    a_start = None
    if method == "conditional":
        fitted = getattr(model, "_options", None) or {}
        a_start = _start_rows(fitted.get("startup", "zero"), m, len(names))
    lay = core.Layout(
        np.where(gap, 0.0, values),
        np.nonzero(gap)[0],
        np.nonzero(gap)[1],
        method == "exact",
        m,
        a_start,
    )
    post = core.gaussian(red, sigma, lay)
    n_pre = post.start.size
    cov = post.cov[n_pre:, n_pre:]
    full = np.where(gap, 0.0, values)
    full[lay.miss_t, lay.miss_j] = post.missing
    return VARMAImputeResult(
        estimates=pd.DataFrame(
            {
                "row": index[lay.miss_t],
                "variable": [names[j] for j in lay.miss_j],
                "estimate": post.missing,
                "se": np.sqrt(np.clip(np.diag(cov), 0.0, None)),
            }
        ),
        vcov=cov,
        data=pd.DataFrame(full, index=index, columns=names),
        log_likelihood=float(post.loglik),
        method=method,
    )


# ------------------------------------------------- regression with VAR errors
@dataclass
class RegVARErrorsResult(ResultProtocolMixin):
    """Fit of :func:`statspai.reg_var_errors`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``'<y>:<x>'`` for the regression, ``'<y>:L<l>.u.<y2>'`` for the
        error autoregression.
    vcov : pandas.DataFrame
    coef : pandas.DataFrame
        Regression coefficients, dependent variables in the rows.
    ar : dict
        ``{lag: matrix}`` of the errors.
    sigma_u : pandas.DataFrame
        Innovation covariance.
    residuals, errors : pandas.DataFrame
        Innovations ``a_t`` and regression errors ``u_t``.
    log_likelihood, aic, bic, hqic : float
    n_obs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, u = rng.normal(size=200), np.zeros(200)
    >>> for t in range(1, 200):
    ...     u[t] = 0.7 * u[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": 1 + 2 * x + u, "x": x})
    >>> fit = sp.reg_var_errors(df, ["y"], ["x"], lags=1)
    >>> fit.ar[1].shape
    (1, 1)
    """

    params: pd.Series
    vcov: pd.DataFrame = field(repr=False)
    coef: pd.DataFrame
    ar: Dict[int, pd.DataFrame]
    sigma_u: pd.DataFrame
    residuals: pd.DataFrame = field(repr=False)
    errors: pd.DataFrame = field(repr=False)
    log_likelihood: float
    n_obs: int
    alpha: float
    iterations: int
    max_ar_root: float

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsay2014multivariate",)

    @property
    def std_errors(self) -> pd.Series:
        se = np.sqrt(np.clip(np.diag(self.vcov), 0.0, None))
        return pd.Series(se, index=self.params.index)

    @property
    def tvalues(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(
            2.0 * stats.norm.sf(np.abs(self.tvalues)), index=self.params.index
        )

    def _ic(self, penalty: float) -> float:
        return (-2.0 * self.log_likelihood + penalty * len(self.params)) / self.n_obs

    @property
    def aic(self) -> float:
        return self._ic(2.0)

    @property
    def bic(self) -> float:
        return self._ic(float(np.log(self.n_obs)))

    @property
    def hqic(self) -> float:
        return self._ic(2.0 * float(np.log(np.log(self.n_obs))))

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        level = 1.0 - self.alpha if conf_level is None else conf_level
        z = stats.norm.ppf(0.5 + level / 2.0)
        se = self.std_errors
        return pd.DataFrame(
            {
                "term": self.params.index,
                "estimate": self.params.to_numpy(),
                "std_error": se.to_numpy(),
                "statistic": self.tvalues.to_numpy(),
                "p_value": self.pvalues.to_numpy(),
                "conf_low": (self.params - z * se).to_numpy(),
                "conf_high": (self.params + z * se).to_numpy(),
            }
        )

    def summary(self) -> str:
        return "\n".join(
            [
                f"Regression with VAR({len(self.ar)}) errors, conditional ML",
                f"N obs: {self.n_obs}   Log-lik: {self.log_likelihood:.4f}   "
                f"AIC: {self.aic:.4f}   BIC: {self.bic:.4f}",
                self.tidy().to_string(index=False, float_format=lambda v: f"{v:.4f}"),
                "Innovation covariance",
                self.sigma_u.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )


def reg_var_errors(
    data: pd.DataFrame,
    y: Sequence[str],
    x: Sequence[str],
    lags: int = 1,
    *,
    intercept: bool = True,
    alpha: float = 0.05,
    maxiter: int = 500,
    tol: float = 1e-10,
) -> RegVARErrorsResult:
    """Multivariate regression whose errors follow a vector autoregression,
    by conditional maximum likelihood (R ``MTS::REGts``).

    ``y_t = c + B x_t + u_t``, ``u_t = A_1 u_{t-1} + ... + A_p u_{t-p} +
    a_t``. The likelihood is that of rows ``p + 1, ..., T`` given the first
    ``p`` errors. The coefficients ``B`` are effects of ``x`` on the level
    of ``y``; in ``sp.var(..., exog=x)`` the effect of ``x`` also feeds
    through the lagged dependent variables.

    Parameters
    ----------
    data : DataFrame
        In time order, without gaps.
    y : sequence of str
        Dependent variables.
    x : sequence of str
        Regressors, the same in every equation.
    lags : int, default 1
        Order of the error autoregression, 0 for independent errors.
    intercept : bool, default True
    alpha : float, default 0.05
    maxiter : int, default 500
        Limit on the iterations between the two blocks of coefficients.
    tol : float, default 1e-10
        Stop when the Newton decrement of the log likelihood is below this.

    Returns
    -------
    RegVARErrorsResult

    Notes
    -----
    Given the autoregression, ``B`` is generalised least squares; given
    ``B``, the autoregression is least squares on the errors. The two steps
    alternate until the gradient of the likelihood vanishes. Standard errors
    come from the observed information of the concentrated likelihood.
    ``MTS::REGts`` restricts the optimiser to 1.3 to 1.5 standard errors
    around its two-step start, so its estimates can stop at a bound where
    the maximum is outside.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, u = rng.normal(size=400), np.zeros(400)
    >>> for t in range(1, 400):
    ...     u[t] = 0.7 * u[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": 1 + 2 * x + u, "x": x})
    >>> fit = sp.reg_var_errors(df, ["y"], ["x"], lags=1)
    >>> bool(abs(fit.params["y:x"] - 2) < 3 * fit.std_errors["y:x"])
    True

    References
    ----------
    [@tsay2014multivariate]
    """
    from .._input_validation import check_columns
    from .ardl import _check_alpha
    from .var import _consecutive_rows, _require_independent_series

    who = "sp.reg_var_errors"
    _check_alpha(alpha, who)
    y = [y] if isinstance(y, str) else list(y)
    x = [x] if isinstance(x, str) else list(x)
    check_columns(data, {"y": y, "x": x}, function=who)
    if not y or set(y) & set(x) or len(set(y + x)) != len(y + x):
        raise MethodIncompatibility(
            f"{who}: y and x must be different columns, each named once.",
            recovery_hint="Check the two lists.",
        )
    if isinstance(lags, bool) or int(lags) != lags or lags < 0:
        raise MethodIncompatibility(
            f"{who}: lags must be a non-negative integer, got {lags!r}.",
            recovery_hint="lags=1.",
        )
    p = int(lags)
    frame = _consecutive_rows(data[y + x], who)
    Z = frame[y].to_numpy(dtype=float)
    X = frame[x].to_numpy(dtype=float)
    terms = [str(v) for v in x]
    T, k = Z.shape
    if intercept:
        X = np.column_stack([np.ones(T), X])
        terms = ["_cons"] + terms
    kx = X.shape[1]
    if T - p <= kx + k * p + k:
        raise DataInsufficient(
            f"{who}: {T} observations are too few for {kx + k * p} "
            "coefficients per equation.",
            recovery_hint="Lower lags or drop regressors.",
        )
    if kx == 0:
        raise MethodIncompatibility(
            f"{who}: no regressor.", recovery_hint="Use sp.var instead."
        )
    _require_independent_series(Z, y, who, constant=intercept)
    if _matrix_rank(X / np.linalg.norm(X, axis=0)) < kx:
        raise MethodIncompatibility(
            f"{who}: the regressors are collinear.",
            recovery_hint="Drop the redundant column (a constant regressor "
            "duplicates the intercept).",
        )
    n, q = T - p, k * kx

    def lagged(U: np.ndarray) -> np.ndarray:
        parts = [U[p - j : T - j] for j in range(1, p + 1)]
        return np.hstack(parts) if parts else np.empty((n, 0))

    def innovations(B: np.ndarray, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        U = Z - X @ B.T
        return U, U[p:] - lagged(U) @ A.T

    def jacobian(U: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Minus the derivative of ``a_t``: ``(n_par, n, k)``."""
        out = np.zeros((q + k * k * p, n, k))
        for i in range(k):
            for r in range(kx):
                g = out[i * kx + r]
                g[:, i] = X[p:, r]
                for j in range(p):
                    g -= np.outer(X[p - 1 - j : T - 1 - j, r], A[:, j * k + i])
        L = lagged(U)
        for i in range(k):
            for r in range(k * p):
                out[q + i * k * p + r, :, i] = L[:, r]
        return out

    def unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return theta[:q].reshape(k, kx), theta[q:].reshape(k, k * p)

    def gradient(theta: np.ndarray) -> np.ndarray:
        B, A = unpack(theta)
        U, a = innovations(B, A)
        w = np.linalg.solve(a.T @ a / n, a.T).T
        return np.asarray(np.einsum("ptk,tk->p", jacobian(U, A), w))

    def information(J: np.ndarray, S: np.ndarray) -> np.ndarray:
        W = np.linalg.solve(S, J.transpose(2, 0, 1).reshape(k, -1)).reshape(
            k, J.shape[0], n
        )
        return np.asarray(np.einsum("ptk,krt->pr", J, W, optimize=True))

    def value(theta: np.ndarray) -> float:
        return core.concentrated(innovations(*unpack(theta))[1], k)[0]

    from ._varma_fit import numerical_hessian

    B = _lstsq(X, Z, rcond=None)[0].T
    U = Z - X @ B.T
    A = _lstsq(lagged(U), U[p:], rcond=None)[0].T if p else np.zeros((k, 0))
    theta = np.concatenate([B.ravel(), A.ravel()])
    ll, decrement = value(theta), np.inf
    for step in range(1, maxiter + 1):
        # Gauss-Newton on both blocks together, halved until it climbs
        B, A = unpack(theta)
        U, a = innovations(B, A)
        g = gradient(theta)
        info = information(jacobian(U, A), a.T @ a / n)
        move = np.linalg.solve(info, g)
        decrement = float(g @ move)
        if decrement < tol:
            break
        size = 1.0
        while size > 1e-8 and value(theta + size * move) < ll:
            size /= 2.0
        theta = theta + size * move
        ll = value(theta)
    else:
        raise ConvergenceFailure(
            f"{who}: no convergence after {maxiter} iterations "
            f"(decrement {decrement:.2g}).",
            recovery_hint="Raise maxiter, lower lags, or rescale the series.",
        )
    B, A = unpack(theta)
    U, a = innovations(B, A)
    ll, S = core.concentrated(a, k)
    scale = 1.0 / np.sqrt(np.diag(information(jacobian(U, A), S)))
    H, _ = numerical_hessian(gradient, theta, scale)
    # Gauss-Newton converges linearly and stops within 1e-5 standard errors;
    # Newton steps on the observed information finish the search
    for _ in range(3):
        try:
            trial = theta - np.linalg.solve((H + H.T) / 2.0, gradient(theta))
        except np.linalg.LinAlgError:
            break
        if not value(trial) >= ll - 1e-11 * (1.0 + abs(ll)):
            break
        theta = trial
    B, A = unpack(theta)
    U, a = innovations(B, A)
    ll, S = core.concentrated(a, k)
    V = np.linalg.inv(-(H + H.T) / 2.0)
    if np.diag(V).min() <= 0:
        raise ConvergenceFailure(
            f"{who}: the observed information is not positive definite.",
            recovery_hint="Lower lags: the error autoregression may be "
            "over-parameterised.",
        )
    # The decrement of the last scoring step still leaves 1e-6 standard
    # errors; steps with the observed information take the rest.
    for _ in range(3):
        trial = theta + V @ gradient(theta)
        if not value(trial) >= ll - 1e-13 * abs(ll):
            break
        theta = trial
    B, A = unpack(theta)
    U, a = innovations(B, A)
    ll, S = core.concentrated(a, k)
    ys = [str(v) for v in y]
    labels = [f"{e}:{t}" for e in ys for t in terms] + [
        f"{e}:L{j + 1}.u.{v}" for e in ys for j in range(p) for v in ys
    ]
    none = np.zeros((0, k, k))
    ar = A.reshape(k, p, k).transpose(1, 0, 2) if p else none
    red = core.Reduced(
        np.zeros(k), ar, np.arange(1, p + 1), none, np.zeros(0, dtype=np.int64)
    )
    return RegVARErrorsResult(
        params=pd.Series(theta, index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        coef=pd.DataFrame(B, index=ys, columns=terms),
        ar={j + 1: pd.DataFrame(ar[j], index=ys, columns=ys) for j in range(p)},
        sigma_u=pd.DataFrame(S, index=ys, columns=ys),
        residuals=pd.DataFrame(a, index=frame.index[p:], columns=ys),
        errors=pd.DataFrame(U, index=frame.index, columns=ys),
        log_likelihood=ll,
        n_obs=n,
        alpha=float(alpha),
        iterations=step,
        max_ar_root=core.ar_radius(red) if p else 0.0,
    )
