"""Generalised linear autoregressive moving-average (GLARMA) models.

An observation-driven regression for counts: the linear predictor adds to
``x_t' b`` an ARMA recursion in past standardised errors (Davis, Dunsmuir
and Streett 2003; Dunsmuir and Scott 2015). Checked against the R package
``glarma``, run as a black box.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import logit

from .._deferred import stats
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._projection import recentre
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _count_ts_core as core
from ._forecast_common import Levels, read_series
from ._nlts_common import check_choice, check_int

__all__ = ["glarma", "GLARMAResult"]


@dataclass
class GLARMAResult(core.CountSeriesResult):
    """Fitted GLARMA model returned by :func:`glarma`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        Regression coefficients, then ``L<j>.ar`` and ``L<j>.ma`` and,
        for the negative binomial, ``alpha``: the variance is ``mu + mu^2
        / alpha``.
    vcov : pandas.DataFrame
    family, residual_type : str
    log_likelihood, aic, bic : float
    lr_stat, lr_df, lr_pvalue : float, int, float
        Likelihood-ratio test of no serial dependence, against the
        regression without the ARMA terms.
    fitted : pandas.Series
        Conditional means (expected successes for the binomial).
    linear_predictor : pandas.Series
    residuals : pandas.Series
        The standardised errors of the recursion.
    converged : bool

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.random.default_rng(0).poisson(3.0, size=200)
    >>> fit = sp.glarma(y, ma=1)
    >>> isinstance(fit, sp.GLARMAResult), list(fit.params.index)
    (True, ['_cons', 'L1.ma'])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    family: str
    residual_type: str
    ar: List[int]
    ma: List[int]
    shape: Optional[float]
    log_likelihood: float
    aic: float
    bic: float
    lr_stat: float
    lr_df: int
    lr_pvalue: float
    n_obs: int
    vce: str
    converged: bool
    fitted: pd.Series = field(repr=False)
    linear_predictor: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "davis2003observation",
        "dunsmuir2015glarma",
    )

    def forecast(
        self,
        horizon: int = 1,
        level: Levels = (80, 95),
        *,
        exog: Any = None,
        offset: Optional[Sequence[float]] = None,
        trials: Optional[Sequence[float]] = None,
        n_paths: int = 5000,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Forecasts of the mean and prediction intervals of the counts.

        Parameters
        ----------
        horizon : int, default 1
        level : float or tuple, default (80, 95)
        exog : array-like, optional
            Future regressors, one row per period; needed when the model
            has any.
        offset, trials : sequence of float, optional
            Future offset and number of trials; needed when the model has
            them (a constant number of trials carries over).
        n_paths : int, default 5000
        seed : int, optional

        Returns
        -------
        pandas.DataFrame
            ``forecast``: exact for the first period, the mean over the
            simulated histories after it. The bounds are quantiles of the
            simulated counts, with the estimates taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        st = self._state
        eta = np.zeros(horizon)
        if st["constant"]:
            eta += float(self.params["_cons"])
        if st["names"]:
            if exog is None:
                raise MethodIncompatibility(
                    f"forecast: exog= must give the future values of {st['names']}.",
                    recovery_hint="One row per period of the horizon.",
                )
            if isinstance(exog, pd.DataFrame) and set(st["names"]) <= set(exog.columns):
                exog = exog[st["names"]]
            X = np.asarray(exog, dtype=float).reshape(-1, len(st["names"]))
            if X.shape[0] < horizon or not np.all(np.isfinite(X[:horizon])):
                raise MethodIncompatibility(
                    f"forecast: exog has {X.shape[0]} usable rows for horizon="
                    f"{horizon}.",
                    recovery_hint="One row per period of the horizon.",
                )
            eta += X[:horizon] @ self.params[st["names"]].to_numpy(float)
        eta += self._future(offset, st["offset"], "offset", horizon, 0.0)
        m = self._future(trials, st["trials"], "trials", horizon, None)
        lags = self.ar + self.ma
        L = max(lags) if lags else 0
        Z = np.zeros((n_paths, L + horizon))
        e = np.zeros((n_paths, L + horizon))
        if L:
            z0 = np.concatenate([np.zeros(L), st["Z"]])[-L:]
            e0 = np.concatenate([np.zeros(L), self.residuals.to_numpy(float)])[-L:]
            Z[:, :L], e[:, :L] = z0, e0
        rng = np.random.default_rng(seed)
        means = np.empty(horizon)
        paths = np.empty((n_paths, horizon))
        shape = float(self.shape or 1.0)
        for h in range(horizon):
            t = L + h
            for j in self.ar:
                Z[:, t] += float(self.params[f"L{j}.ar"]) * (Z[:, t - j] + e[:, t - j])
            for j in self.ma:
                Z[:, t] += float(self.params[f"L{j}.ma"]) * e[:, t - j]
            mt = np.full(n_paths, m[h])
            mu = core.logit_or_log(np.minimum(eta[h] + Z[:, t], 50.0), self.family, mt)
            y = core.draw(rng, mu, self.family, shape, mt)
            e[:, t] = core.scaled_error(
                y, mu, self.family, shape, mt, self.residual_type
            )
            means[h], paths[:, h] = mu.mean(), y
        return self._forecast_table(paths, means, level)

    def _future(
        self, given: Any, past: np.ndarray, name: str, horizon: int, default: Any
    ) -> np.ndarray:
        if given is None:
            if np.all(past == past[0]) and default is None:
                return np.full(horizon, float(past[0]))
            if default is not None and np.all(past == default):
                return np.full(horizon, float(default))
            raise MethodIncompatibility(
                f"forecast: {name}= must give its future values.",
                recovery_hint="One value per period of the horizon.",
            )
        out = (
            np.broadcast_to(np.asarray(given, dtype=float).ravel(), (horizon,))
            if (np.size(given) == 1)
            else np.asarray(given, dtype=float).ravel()[:horizon]
        )
        if out.size < horizon or not np.all(np.isfinite(out)):
            raise MethodIncompatibility(
                f"forecast: {name} needs {horizon} finite value(s).",
                recovery_hint="One value per period of the horizon.",
            )
        return np.asarray(out)

    def summary(self) -> str:
        """Fit, the test of serial dependence and the coefficients."""
        lines = [
            f"GLARMA, {self.family} counts, {self.residual_type} residuals, "
            f"AR lags {self.ar}, MA lags {self.ma}",
            f"n = {self.n_obs}, log-likelihood {self.log_likelihood:.4f}, "
            f"AIC {self.aic:.4f}, BIC {self.bic:.4f}",
            f"LR test of no serial dependence: chi2({self.lr_df}) = "
            f"{self.lr_stat:.4f}, p = {self.lr_pvalue:.4g}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"GLARMAResult(family={self.family!r}, ar={self.ar}, ma={self.ma}, "
            f"log_likelihood={self.log_likelihood:.6g}, n_obs={self.n_obs})"
        )


def _lags(lags: Any, name: str) -> List[int]:
    if np.isscalar(lags):
        return list(range(1, check_int(lags, name, "glarma") + 1))
    return sorted({check_int(v, name, "glarma", 1) for v in lags})


@records_call("glarma")
def glarma(
    y: Any,
    exog: Any = None,
    *,
    data: Optional[pd.DataFrame] = None,
    family: str = "poisson",
    ar: Union[int, Sequence[int]] = (),
    ma: Union[int, Sequence[int]] = (),
    residuals: str = "pearson",
    trials: Any = None,
    offset: Any = None,
    constant: bool = True,
    vce: str = "oim",
) -> GLARMAResult:
    """Regression for a series of counts with ARMA dependence.

    ``W_t = x_t' b + offset_t + Z_t`` is the log mean (the logit for the
    binomial) and ``Z_t = sum_i phi_i (Z_{t-i} + e_{t-i}) + sum_j theta_j
    e_{t-j}`` with ``e_t`` the standardised error of the count.

    =============================================  ==========================
    Call                                           R ``glarma``
    =============================================  ==========================
    ``sp.glarma("y", ["x"], data=df, ma=[1, 2])``  ``glarma(y, cbind(1, x),
                                                   thetaLags=c(1,2),
                                                   type="Poi", method="NR")``
    ``family="negbin"``                            ``type="NegBin"``
    ``family="binomial", trials=m``                ``type="Bin"`` with ``y =
                                                   cbind(y, m - y)``
    =============================================  ==========================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        Counts in time order, or a column name with ``data=``.
    exog : array-like or list of str, optional
        Regressors without the constant: columns of ``data`` or a matrix.
    data : pandas.DataFrame, optional
    family : {'poisson', 'negbin', 'binomial'}, default 'poisson'
        Log link for the first two, logit for the binomial.
    ar, ma : int or list of int
        Lags of ``phi`` and ``theta``; an int ``p`` means 1 to ``p``.
        Default none.
    residuals : {'pearson', 'score', 'identity'}, default 'pearson'
        The error ``y - mu`` divided by the conditional standard
        deviation, by ``d mu / d W`` (``mu`` with the log link, the
        variance for the binomial: the score over the information) or not
        divided.
    trials : int, array-like or str, optional
        Number of trials of the binomial; default 1.
    offset : array-like or str, optional
        Known part of the linear predictor, such as log exposure.
    constant : bool, default True
    vce : {'oim', 'opg', 'robust'}, default 'oim'
        ``'oim'`` inverts the observed information (``method="NR"`` in R,
        whose matrix is not the Hessian of its own likelihood with
        ``residuals="Score"`` and the log link), ``'opg'`` the outer
        product of the scores, ``'robust'`` combines them.

    Returns
    -------
    GLARMAResult
        ``fitted``, ``pit()``, ``forecast()`` and the test of serial
        dependence.

    Raises
    ------
    MethodIncompatibility
        ``y`` that is not a count, options that do not fit together.
    DataInsufficient
        Too few observations.

    Notes
    -----
    The recursion starts from zero. With both ``ar`` and ``ma`` at the same
    lag the two coefficients are hard to tell apart when the dependence is
    weak. With Pearson residuals in a Poisson model the recursion can
    explode for large coefficients; such values have zero likelihood here.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(4)
    >>> x, e, y = rng.normal(size=400), 0.0, np.zeros(400)
    >>> for t in range(400):
    ...     mu = np.exp(0.5 + 0.3 * x[t] + 0.4 * e)
    ...     y[t] = rng.poisson(mu)
    ...     e = (y[t] - mu) / np.sqrt(mu)
    >>> fit = sp.glarma("y", ["x"], data=pd.DataFrame({"y": y, "x": x}), ma=1)
    >>> bool(abs(fit.params["L1.ma"] - 0.4) < 0.15)
    True

    References
    ----------
    [@davis2003observation], [@dunsmuir2015glarma]
    """
    fn = "glarma"
    check_choice(family, "family", fn, ("poisson", "negbin", "binomial"))
    check_choice(residuals, "residuals", fn, tuple(core.RESIDUALS))
    check_choice(vce, "vce", fn, ("oim", "opg", "robust"))
    ar_l, ma_l = _lags(ar, "ar"), _lags(ma, "ma")
    values, index, name = read_series(y, data, fn=fn)
    core.check_counts(values, fn)
    n = values.size
    X, names = core.read_exog(exog, data, index, n, fn)
    if trials is not None and family != "binomial":
        raise MethodIncompatibility(
            "glarma: trials= belongs to family='binomial'.",
            recovery_hint="Use offset=np.log(exposure) for rates.",
        )
    m = _column(trials, data, index, n, "trials", 1.0)
    off = _column(offset, data, index, n, "offset", 0.0)
    if family == "binomial" and (np.any(values > m) or np.any(m != np.round(m))):
        raise MethodIncompatibility(
            "glarma: y exceeds the number of trials, or trials are not whole "
            "numbers.",
            recovery_hint="Pass trials= with the binomial denominators.",
        )
    if constant:
        X = np.column_stack([np.ones(n), X])
    labels = (["_cons"] if constant else []) + names
    k, p, q = X.shape[1], len(ar_l), len(ma_l)
    nb = family == "negbin"
    size = k + p + q + int(nb)
    if n <= size + max(ar_l + ma_l + [0]) + 2:
        raise DataInsufficient(
            f"glarma: {n} observations for {size} parameters.",
            recovery_hint="Use fewer lags or regressors.",
        )
    # far from zero, a regressor and the constant are nearly the same column
    # and the numeric second derivatives lose their digits
    X, shift = recentre(X, far=1.0)
    core.check_rank(X, labels, fn)
    if p + q + int(nb) == 0 and k == 0:
        raise MethodIncompatibility(
            "glarma: the model has no parameters.",
            recovery_hint="Use constant=True or give lags.",
        )
    loop = core.kernel("glarma")
    code, kind = core.FAMILIES[family], core.RESIDUALS[residuals]
    al, ml = np.asarray(ar_l, dtype=np.int64), np.asarray(ma_l, dtype=np.int64)

    def predictor(theta: np.ndarray, dep: bool = True) -> np.ndarray:
        eta = X @ theta[:k] + off
        ph = theta[k : k + p] if dep else np.zeros(p)
        th = theta[k + p : k + p + q] if dep else np.zeros(q)
        sh = float(theta[-1]) if nb else 1.0
        return np.asarray(loop(values, eta, ph, al, th, ml, code, kind, sh, m))

    def terms(theta: np.ndarray, dep: bool = True) -> np.ndarray:
        mu = core.logit_or_log(predictor(theta, dep), family, m)
        return core.log_density(values, mu, family, float(theta[-1]) if nb else 1.0, m)

    # the regression without dependence gives the start and the LR test
    g0 = (
        logit((values + 0.5) / (m + 1.0))
        if family == "binomial"
        else np.log(values + 0.5)
    )
    b0 = _lstsq(X, g0 - off, rcond=None)[0] if k else np.zeros(0)
    spread = np.sqrt(np.mean(X * X, axis=0)) if k else np.ones(0)
    shape0 = [max(values.mean() ** 2 / max(values.var() - values.mean(), 0.1), 0.2)]
    head = np.concatenate([b0, shape0 if nb else []])
    sc0 = np.concatenate([1.0 / spread, np.ones(int(nb))])
    tail = [(1e-6, 1e7)] if nb else []
    free = [(-np.inf, np.inf)]

    def place(h: np.ndarray, dep: np.ndarray) -> np.ndarray:
        return np.concatenate([h[:k], dep, h[k:]])

    zero = np.zeros(p + q)
    if head.size:
        h_hat, ll0, _ = core.maximise(
            lambda h: terms(place(h, zero), False), [head], sc0, free * k + tail
        )
    else:
        h_hat, ll0 = head, float(terms(zero, False).sum())
    starts = [place(h_hat, zero)]
    if p + q:
        starts.append(place(h_hat, np.full(p + q, 0.2 / (p + q))))
    if p:  # the likelihood of mixed models often has several maxima
        for a, b in ((0.8, -0.5), (0.5, -0.2), (-0.5, 0.3), (0.5, 0.2)):
            dep = np.concatenate([np.full(p, a / p), np.full(q, b / max(q, 1))])
            starts.append(place(h_hat, dep))
    scale = np.concatenate([1.0 / spread, np.ones(p + q + int(nb))])
    theta, ll, at = core.maximise(terms, starts, scale, free * (k + p + q) + tail)
    g = core._gn.numeric_scores(terms, theta, scale).sum(axis=0) * scale
    ok = bool(np.all(np.isfinite(g)) and np.abs(g[~at]).max() < 1e-3 * max(n, 1))
    if not ok:
        warnings.warn(
            "glarma: the likelihood was not maximised to the tolerance; the "
            "ARMA terms may not be identified.",
            ConvergenceWarning,
            stacklevel=3,
        )
    if nb and core.no_overdispersion(terms, theta, ll, fn):
        at = at.copy()
        at[-1] = True
    V = core.covariance(terms, theta, at, scale, vce, fn)
    W = predictor(theta)
    eta = X @ theta[:k] + off
    if shift is not None:
        back = np.eye(theta.size)
        back[:k, :k] = shift
        theta, V = back @ theta, back @ V @ back.T
    labels += [f"L{j}.ar" for j in ar_l] + [f"L{j}.ma" for j in ma_l]
    labels += ["alpha"] if nb else []
    mu = core.logit_or_log(W, family, m)
    sh = float(theta[-1]) if nb else None
    e = core.scaled_error(values, mu, family, sh or 1.0, m, residuals)
    idx = index if index is not None else pd.RangeIndex(n)
    lr = max(2.0 * (ll - ll0), 0.0)
    return GLARMAResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        family=family,
        residual_type=residuals,
        ar=ar_l,
        ma=ma_l,
        shape=sh,
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * theta.size),
        bic=float(-2.0 * ll + np.log(n) * theta.size),
        lr_stat=float(lr),
        lr_df=p + q,
        lr_pvalue=float(stats.chi2.sf(lr, p + q)) if p + q else float("nan"),
        n_obs=int(n),
        vce=vce,
        converged=ok,
        fitted=pd.Series(mu, index=idx, name=name),
        linear_predictor=pd.Series(W, index=idx, name=name),
        residuals=pd.Series(e, index=idx, name=name),
        _state={
            "y": values,
            "index": index,
            "first": 0,
            "trials": m,
            "offset": off,
            "names": names,
            "constant": bool(constant),
            "Z": W - eta,
        },
    )


def _column(
    value: Any,
    data: Optional[pd.DataFrame],
    index: Any,
    n: int,
    name: str,
    default: float,
) -> np.ndarray:
    """``trials`` or ``offset`` as a vector of length ``n``."""
    if value is None:
        return np.full(n, default)
    if isinstance(value, str):
        if data is None or value not in data.columns:
            raise MethodIncompatibility(
                f"glarma: {name}={value!r} is not a column of data.",
                recovery_hint="Pass data= with that column.",
            )
        value = data[value]
    if isinstance(value, pd.Series):
        if index is not None and len(value) != n and index.isin(value.index).all():
            value = value.loc[index]
        value = value.to_numpy(dtype=float)
    arr = np.asarray(value, dtype=float).ravel()
    arr = np.full(n, arr[0]) if arr.size == 1 else arr
    if (
        arr.size != n
        or not np.all(np.isfinite(arr))
        or (default == 1.0 and arr.min() < 1)
    ):
        raise MethodIncompatibility(
            f"glarma: {name} must hold {n} finite value(s)"
            f"{' of at least 1' if default == 1.0 else ''}.",
            recovery_hint="Align it with y.",
        )
    return arr
