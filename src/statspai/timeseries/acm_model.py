"""Autoregressive conditional mean models for counts (ACP, INGARCH).

``E(y_t | past) = exp(x_t' b) lam_t`` with ``lam_t = omega + sum alpha_i
y_{t-i} / exp(x_{t-i}' b) + sum gamma_j lam_{t-j}``: the autoregressive
conditional Poisson model of Heinen (2003) and its negative binomial and
double Poisson forms. Checked against R ``NTS::ACMx``, run as a black
box.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _count_ts_core as core
from ._forecast_common import Levels, read_series
from ._nlts_common import check_choice, check_int

__all__ = ["acm", "ACMResult"]


@dataclass
class ACMResult(core.CountSeriesResult):
    """Fitted autoregressive conditional mean model returned by
    :func:`acm`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        Regression coefficients, ``omega``, ``alpha[i]``, ``gamma[j]`` and
        the dispersion: ``theta`` with variance ``mu + mu^2 / theta``
        (negative binomial) or about ``mu / theta`` (double Poisson).
    vcov : pandas.DataFrame
    persistence : float
        ``sum alpha + sum gamma``; the mean is finite when it is below
        one.
    log_likelihood, aic, bic : float
    fitted : pandas.Series
        Conditional means.
    intensity : pandas.Series
        ``lam_t``.
    residuals, std_residuals : pandas.Series

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(300)
    >>> for t in range(1, 300):
    ...     y[t] = rng.poisson(1.0 + 0.5 * y[t - 1])
    >>> fit = sp.acm(y, order=(1, 0))
    >>> isinstance(fit, sp.ACMResult), list(fit.params.index)
    (True, ['omega', 'alpha[1]'])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    family: str
    order: Tuple[int, int]
    shape: Optional[float]
    persistence: float
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int
    vce: str
    converged: bool
    fitted: pd.Series = field(repr=False)
    intensity: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    std_residuals: pd.Series = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("heinen2003modelling",)

    def forecast(
        self,
        horizon: int = 1,
        level: Levels = (80, 95),
        *,
        exog: Any = None,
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
        n_paths : int, default 5000
        seed : int, optional

        Returns
        -------
        pandas.DataFrame
            ``forecast`` is exact (the recursion is linear); the bounds
            are quantiles of simulated counts, with the estimates taken as
            known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        st = self._state
        names = st["names"]
        mult = np.ones(horizon)
        if names:
            if isinstance(exog, pd.DataFrame) and set(names) <= set(exog.columns):
                exog = exog[names]
            X = (
                np.empty((0, len(names)))
                if exog is None
                else np.asarray(exog, dtype=float).reshape(-1, len(names))
            )
            if X.shape[0] < horizon or not np.all(np.isfinite(X[:horizon])):
                raise MethodIncompatibility(
                    f"forecast: exog must give {horizon} finite row(s) of {names}.",
                    recovery_hint="One row per period of the horizon.",
                )
            mult = np.exp(X[:horizon] @ self.params[names].to_numpy(float))
        p, q = self.order
        m = max(p, q)
        al = self.params[[f"alpha[{i + 1}]" for i in range(p)]].to_numpy(float)
        ga = self.params[[f"gamma[{j + 1}]" for j in range(q)]].to_numpy(float)
        w = float(self.params["omega"])
        r = np.empty((n_paths, m + horizon))
        lam = np.empty((n_paths, m + horizon))
        r[:, :m] = st["ratio"][st["ratio"].size - m :]
        lam[:, :m] = st["lam"][st["lam"].size - m :]
        er, el = r[0].copy(), lam[0].copy()  # exact means
        rng = np.random.default_rng(seed)
        paths = np.empty((n_paths, horizon))
        means = np.empty(horizon)
        shape = float(self.shape or 1.0)
        for h in range(horizon):
            t = m + h
            past = slice(None)
            lam[:, t] = w
            el[t] = w
            for i in range(p):
                lam[:, t] += al[i] * r[past, t - 1 - i]
                el[t] += al[i] * er[t - 1 - i]
            for j in range(q):
                lam[:, t] += ga[j] * lam[past, t - 1 - j]
                el[t] += ga[j] * el[t - 1 - j]
            er[t] = el[t]
            mu = mult[h] * lam[:, t]
            y = core.draw(rng, mu, self.family, shape, np.ones(n_paths))
            r[:, t] = y / mult[h]
            paths[:, h], means[h] = y, mult[h] * el[t]
        return self._forecast_table(paths, means, level)

    def summary(self) -> str:
        """Fit, persistence and the coefficients."""
        lines = [
            f"Autoregressive conditional mean model {self.order}, "
            f"{self.family} counts",
            f"n = {self.n_obs}, log-likelihood {self.log_likelihood:.4f}, "
            f"AIC {self.aic:.4f}, BIC {self.bic:.4f}",
            f"persistence {self.persistence:.4f}, variance of the standardised "
            f"residuals {float(self.std_residuals.var(ddof=0)):.4f}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"ACMResult(family={self.family!r}, order={self.order}, "
            f"log_likelihood={self.log_likelihood:.6g}, n_obs={self.n_obs})"
        )


@records_call("acm")
def acm(
    y: Any,
    order: Tuple[int, int] = (1, 1),
    exog: Any = None,
    *,
    data: Optional[pd.DataFrame] = None,
    family: str = "poisson",
    vce: str = "oim",
) -> ACMResult:
    """Autoregressive conditional mean model for a series of counts.

    ==============================================  =======================
    Call                                            R ``NTS``
    ==============================================  =======================
    ``sp.acm(y, (1, 1))``                           ``ACMx(y, c(1, 1),
                                                    cond.dist="po")``
    ``sp.acm(y, (1, 1), x, family="negbin")``       ``ACMx(y, c(1, 1), x,
                                                    cond.dist="nb")``
    ``family="double_poisson"``                     ``cond.dist="dp"``
    ==============================================  =======================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        Counts in time order, or a column name with ``data=``.
    order : tuple of int, default (1, 1)
        ``(p, q)``: lagged counts and lagged conditional means.
    exog : array-like or list of str, optional
        Regressors that multiply the mean by ``exp(x' b)``, without a
        constant (``omega`` sets the level).
    data : pandas.DataFrame, optional
    family : {'poisson', 'negbin', 'double_poisson'}, default 'poisson'
        ``'double_poisson'`` can have less dispersion than the Poisson; it
        uses Efron's approximation of the normalising constant.
    vce : {'oim', 'opg', 'robust'}, default 'oim'

    Returns
    -------
    ACMResult
        ``fitted``, ``pit()``, ``forecast()``.

    Raises
    ------
    MethodIncompatibility
        ``y`` that is not a count, orders that cannot be used.
    DataInsufficient
        Too few observations.

    Notes
    -----
    ``omega``, ``alpha`` and ``gamma`` are kept at zero or above, which
    keeps the mean positive. A coefficient that ends at zero has no
    standard error, and the others hold it fixed. The likelihood
    conditions on the first ``max(p, q)`` counts, and ``lam`` starts at the
    mean of ``y / exp(x' b)``.

    With regressors ``NTS::ACMx`` (1.1.3) does not divide the lagged counts
    by ``exp(x' b)``, although its manual does, so its estimates differ;
    without them the likelihoods are the same.

    Without regressors the Poisson model is the INGARCH(p, q) of the
    literature on integer-valued series.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(5)
    >>> y, lam = np.zeros(1000), 2.0
    >>> for t in range(1, 1000):
    ...     lam = 0.4 + 0.3 * y[t - 1] + 0.5 * lam
    ...     y[t] = rng.poisson(lam)
    >>> fit = sp.acm(y)
    >>> bool(abs(fit.persistence - 0.8) < 0.1)
    True

    References
    ----------
    [@heinen2003modelling]
    """
    fn = "acm"
    check_choice(family, "family", fn, ("poisson", "negbin", "double_poisson"))
    check_choice(vce, "vce", fn, ("oim", "opg", "robust"))
    try:
        p, q = order
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            f"acm: order={order!r} must be a pair (p, q).",
            recovery_hint="order=(1, 1) is the usual choice.",
        ) from None
    p, q = check_int(p, "order", fn, 1), check_int(q, "order", fn)
    values, index, name = read_series(y, data, fn=fn)
    core.check_counts(values, fn)
    n = values.size
    X, names = core.read_exog(exog, data, index, n, fn)
    k, m = X.shape[1], max(p, q)
    disp = family != "poisson"
    size = k + 1 + p + q + int(disp)
    if n <= size + m + 2:
        raise DataInsufficient(
            f"acm: {n} observations for {size} parameters.",
            recovery_hint="Use a lower order or fewer regressors.",
        )
    if k:
        core.check_rank(np.column_stack([np.ones(n), X]), ["_cons"] + names, fn)
    centre = X.mean(axis=0)
    loop = core.kernel("acm")
    ones = np.ones(n)

    def mean(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mult = np.exp(np.clip(X @ theta[:k], -300, 300)) if k else ones
        r = values / mult
        a, g = theta[k + 1 : k + 1 + p], theta[k + 1 + p : k + 1 + p + q]
        lam = loop(r, float(theta[k]), a, g, float(r.mean()))
        return mult * lam, lam, r

    def terms(theta: np.ndarray) -> np.ndarray:
        mu = mean(theta)[0][m:]
        sh = float(theta[-1]) if disp else 1.0
        return core.log_density(values[m:], mu, family, sh, ones[m:])

    b0 = np.zeros(k)
    if k:
        Z = np.column_stack([np.ones(n), X - centre])
        b0 = _lstsq(Z, np.log(values + 0.5), rcond=None)[0][1:]
    level = float((values / np.exp(X @ b0)).mean()) if k else float(values.mean())
    over = values.var() - values.mean()
    sh0 = (
        max(values.mean() ** 2 / max(over, 0.1), 0.2)
        if family == "negbin"
        else float(np.clip(values.mean() / values.var(), 0.1, 5.0))
    )
    starts = []
    for a, g in ((0.2, 0.6), (0.4, 0.2), (0.1, 0.85), (0.1, 0.0)):
        g = g if q else 0.0
        dep = [np.full(p, a / p), np.full(q, g / max(q, 1))]
        starts.append(
            np.concatenate([b0, [level * (1.0 - a - g)], *dep, [sh0] if disp else []])
        )
    sx = X.std(axis=0) if k else np.ones(0)
    scale = np.concatenate(
        [1.0 / sx, [max(level, 1e-3)], np.ones(p + q), [1.0] if disp else []]
    )
    bounds = [(-np.inf, np.inf)] * k + [(1e-10, np.inf)] + [(0.0, np.inf)] * (p + q)
    bounds += [(1e-6, 1e7)] if disp else []
    theta, ll, at = core.maximise(terms, starts, scale, bounds)
    g_all = core._gn.numeric_scores(terms, theta, scale).sum(axis=0) * scale
    ok = bool(np.all(np.isfinite(g_all)) and np.abs(g_all[~at]).max() < 1e-3 * n)
    labels = names + ["omega"]
    labels += [f"alpha[{i + 1}]" for i in range(p)]
    labels += [f"gamma[{j + 1}]" for j in range(q)] + (["theta"] if disp else [])
    if at.any() or not ok:
        where = [labels[i] for i in np.flatnonzero(at)]
        warnings.warn(
            "acm: "
            + (
                f"the maximum has {where} at the limit of its range; no standard "
                "error is given for it."
                if where
                else "the likelihood was not maximised to the tolerance."
            ),
            ConvergenceWarning,
            stacklevel=3,
        )
    if family == "negbin" and core.no_overdispersion(terms, theta, ll, fn):
        at = at.copy()
        at[-1] = True
    V = core.covariance(terms, theta, at, scale, vce, fn)
    mu, lam, r = mean(theta)
    sh = float(theta[-1]) if disp else None
    e = values[m:] - mu[m:]
    v = core.variance(mu[m:], family, sh or 1.0, ones[m:])
    idx = index[m:] if index is not None else pd.RangeIndex(m, n)
    n_used = n - m
    return ACMResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        family=family,
        order=(p, q),
        shape=sh,
        persistence=float(theta[k + 1 : k + 1 + p + q].sum()),
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * theta.size),
        bic=float(-2.0 * ll + np.log(n_used) * theta.size),
        n_obs=int(n_used),
        vce=vce,
        converged=ok,
        fitted=pd.Series(mu[m:], index=idx, name=name),
        intensity=pd.Series(lam[m:], index=idx, name=name),
        residuals=pd.Series(e, index=idx, name=name),
        std_residuals=pd.Series(e / np.sqrt(v), index=idx, name=name),
        _state={
            "y": values,
            "index": index,
            "first": m,
            "trials": ones,
            "names": names,
            "lam": lam,
            "ratio": r,
        },
    )
