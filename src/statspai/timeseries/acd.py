"""Autoregressive conditional duration (ACD) models.

The duration between events ``x_t > 0`` is ``x_t = psi_t eps_t`` with
``eps_t`` independent, positive and of mean one, and the expected
duration follows a GARCH-like recursion

    psi_t = omega + sum_{i=1}^{r} alpha_i x_{t-i} + sum_{j=1}^{s} beta_j psi_{t-j}.

``omega > 0``, ``alpha, beta >= 0`` and ``sum(alpha) + sum(beta) < 1``
make ``psi`` positive and the durations stationary with mean ``omega /
(1 - sum(alpha) - sum(beta))``. The innovation is exponential, Weibull
or generalized gamma, each scaled to mean one, as in Tsay's ``acd()``
programs and the R package ACDm.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, loggamma

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._units import unit_scale
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _garch_complex as _gx
from . import _garch_numerics as _gn
from . import _smooth_derivs as _sd

__all__ = ["acd", "ACDResult"]

_DISTS = ("exponential", "weibull", "gengamma")


@dataclass
class ACDResult(ResultProtocolMixin):
    """Fitted ACD model returned by :func:`acd`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        Estimates and standard errors, named ``omega``, ``alpha[i]``,
        ``beta[j]`` and the distribution's ``shape`` (Weibull), or
        ``power`` and ``shape`` (generalized gamma).
    vcov : pandas.DataFrame or None
        Covariance matrix of ``params`` (of the kind ``vce`` names).
    psi : numpy.ndarray
        Expected durations ``psi_t``, one per duration (length ``n``); the
        first ``max(r, s)`` are the presample values, the sample mean.
    residuals : numpy.ndarray
        Standardized durations ``x_t / psi_t`` (mean one under the
        model), one per duration (length ``n``). The first ``max(r, s)``
        divide by the presample ``psi``; with ``presample='tsay'`` they
        are not part of the likelihood (``n_used = n - max(r, s)``), so
        test the residuals the model was fitted to with
        ``residuals[n - n_used:]`` (Tsay's ``acd()`` returns only those).
        With ``presample='acdm'`` all ``n`` enter the likelihood.
    log_likelihood, aic, bic : float
        Over the observations that enter the likelihood (``n_used``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.empty(800)
    >>> psi = 1.0
    >>> prev = 1.0
    >>> for t in range(800):
    ...     psi = 0.1 + 0.1 * prev + 0.8 * psi
    ...     prev = x[t] = psi * rng.exponential()
    >>> fit = sp.acd(x)
    >>> list(fit.params.index)
    ['omega', 'alpha[1]', 'beta[1]']
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: Optional[pd.DataFrame]
    psi: np.ndarray
    residuals: np.ndarray
    log_likelihood: float
    aic: float
    bic: float
    n: int
    n_used: int
    order: Tuple[int, int]
    dist: str
    vce: str
    presample: str
    durations: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def tvalues(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        z = self.tvalues.to_numpy(float)
        return pd.Series(2.0 * stats.norm.sf(np.abs(z)), index=self.params.index)

    @property
    def persistence(self) -> float:
        """``sum(alpha) + sum(beta)``."""
        r, s = self.order
        v = self.params.to_numpy(float)
        return float(v[1 : 1 + r].sum() + v[1 + r : 1 + r + s].sum())

    @property
    def unconditional_mean(self) -> float:
        """``omega / (1 - sum(alpha) - sum(beta))``."""
        return float(self.params["omega"] / (1.0 - self.persistence))

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """Expected durations ``E[x_{T+h}]``, ``h = 1..horizon``; a future
        duration enters the recursion at its expectation ``psi``."""
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise MethodIncompatibility(
                f"ACDResult.forecast: horizon={horizon!r} must be a positive integer."
            )
        r, s = self.order
        v = self.params.to_numpy(float)
        omega, alpha, beta = v[0], v[1 : 1 + r], v[1 + r : 1 + r + s]
        xs = list(np.asarray(self.durations, float))
        ps = list(np.asarray(self.psi, float))
        out = np.empty(int(horizon))
        for h in range(int(horizon)):
            val = omega
            for i in range(r):
                val += alpha[i] * xs[-1 - i]
            for j in range(s):
                val += beta[j] * ps[-1 - j]
            xs.append(val)
            ps.append(val)
            out[h] = val
        return out

    def summary(self) -> str:
        r, s = self.order
        lines = [
            f"ACD({r},{s}), {self.dist} innovations",
            "-" * 40,
            f"n (used)       : {self.n} ({self.n_used})",
            f"Log-Lik        : {self.log_likelihood:.4f}",
            f"AIC            : {self.aic:.4f}",
            f"BIC            : {self.bic:.4f}",
            f"Persistence    : {self.persistence:.4f}",
            "",
            f"  {'':<10s}{'coef':>11s}{'std err':>11s}{'z':>9s}{'P>|z|':>9s}",
        ]
        tv, pv = self.tvalues, self.pvalues
        for nm in self.params.index:
            lines.append(
                f"  {nm:<10s}{self.params[nm]:11.6f}{self.std_errors[nm]:11.6f}"
                f"{tv[nm]:9.3f}{pv[nm]:9.4f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _psi_path(
    x: np.ndarray,
    omega: float,
    alpha: np.ndarray,
    beta: np.ndarray,
    r0: int,
    start: float,
) -> np.ndarray:
    """Expected durations; the first ``r0`` equal ``start``."""
    from scipy.signal import lfilter, lfiltic

    T = x.shape[0]
    r, s = alpha.shape[0], beta.shape[0]
    kind = np.result_type(alpha, beta, float)  # complex for the complex step
    psi = np.empty(T, kind)
    psi[:r0] = start
    if T <= r0:
        return psi
    c = np.full(T - r0, omega, kind)
    for i in range(r):
        c += alpha[i] * x[r0 - 1 - i : T - 1 - i]
    if s == 0:
        psi[r0:] = c
        return psi
    a = np.concatenate([[1.0], -beta])
    prev = psi[max(r0 - s, 0) : r0][::-1]
    prev = np.concatenate([prev, np.full(s - prev.size, start)])
    zi = lfiltic([1.0], a, y=prev)
    psi[r0:] = lfilter([1.0], a, c, zi=zi)[0]
    return psi


def _log_density(e: np.ndarray, dist: str, extra: np.ndarray) -> np.ndarray:
    """Log density of the mean-one innovation at ``e > 0``; analytic in
    complex arguments."""
    lgam: Any = loggamma if np.iscomplexobj(extra) else gammaln
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if dist == "exponential":
            out: np.ndarray = -e
            return out
        if dist == "weibull":
            k = extra[0]
            c = np.exp(lgam(1.0 + 1.0 / k))
            out = np.log(k) + k * np.log(c) + (k - 1.0) * np.log(e) - (c * e) ** k
            return out
        power, shape = extra[0], extra[1]
        lam = np.exp(lgam(shape) - lgam(shape + 1.0 / power))
        out = (
            np.log(power)
            - lgam(shape)
            + (shape * power - 1.0) * np.log(e)
            - shape * power * np.log(lam)
            - (e / lam) ** power
        )
        return out


@records_call("acd")
def acd(
    x: Any,
    order: Tuple[int, int] = (1, 1),
    dist: str = "exponential",
    vce: str = "oim",
    presample: str = "tsay",
) -> ACDResult:
    """Fit an autoregressive conditional duration model by maximum
    likelihood.

    Parameters
    ----------
    x : array-like or pandas.Series
        Positive durations (time between events, in time order).
        Zero durations must be removed or adjusted first.
    order : tuple of int, default (1, 1)
        ``(r, s)``: lags of the duration (``alpha``) and of the expected
        duration (``beta``), Tsay's ``order=c(r, s)`` and ACDm's
        ``order``. ``s = 0`` gives a pure ``ACD(r, 0)``.
    dist : {'exponential', 'weibull', 'gengamma'}, default 'exponential'
        Distribution of ``eps = x / psi``, scaled to mean one.
        ``'weibull'`` estimates the shape ``k`` (``k < 1``: a hazard that
        falls with the elapsed time); ``'gengamma'`` the generalized gamma
        with ``power`` and ``shape`` (Tsay's ``'gamma'``; ``power = 1`` is
        the gamma distribution, ``shape = 1`` the Weibull).
    vce : {'oim', 'opg', 'robust'}, default 'oim'
        Covariance of the estimates: inverse observed information, outer
        product of the scores, or the sandwich (quasi-maximum likelihood,
        valid for any mean-one innovation when ``dist='exponential'``).
    presample : {'tsay', 'acdm'}, default 'tsay'
        The first ``max(r, s)`` expected durations equal the sample mean
        in both. ``'tsay'``: the likelihood conditions on those
        observations (Tsay's ``acd()``); ``'acdm'``: they enter it too
        (R ``ACDm::acdFit``).

    Returns
    -------
    ACDResult

    Notes
    -----
    The exponential likelihood is a quasi-likelihood: its maximiser is
    consistent for the parameters of ``psi`` whatever the distribution
    of the mean-one innovation, and ``vce='robust'`` gives valid standard
    errors then. The search is bounded quasi-Newton from several starts,
    finished by Newton steps on numerical derivatives; standard errors use
    the exact scores and their derivative.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.empty(1000)
    >>> psi = 1.0
    >>> prev = 1.0
    >>> for t in range(1000):
    ...     psi = 0.1 + 0.1 * prev + 0.8 * psi
    ...     prev = x[t] = psi * rng.weibull(0.9) / 1.0522
    >>> fit = sp.acd(x, dist="weibull")
    >>> bool(0.6 < fit.persistence < 1.0)
    True
    >>> fit.forecast(2).shape
    (2,)
    """
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise MethodIncompatibility("acd: pass one series of durations.")
        x = x.iloc[:, 0]
    dur: np.ndarray = np.asarray(x, float).ravel()
    if not np.all(np.isfinite(dur)):
        raise MethodIncompatibility(
            "acd: the durations contain missing or infinite values.",
            recovery_hint="Drop them before fitting.",
        )
    if np.any(dur <= 0):
        raise MethodIncompatibility(
            "acd: every duration must be positive; "
            f"{int(np.sum(dur <= 0))} are zero or negative.",
            recovery_hint="Drop zero durations or aggregate simultaneous "
            "events (Tsay adjusts them before fitting).",
        )
    try:
        r, s = (int(v) for v in order)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"acd: order={order!r} must be a pair (r, s) of lag counts."
        ) from exc
    if r < 1 or s < 0:
        raise MethodIncompatibility(
            f"acd: order={order!r} needs r >= 1 lagged durations and s >= 0.",
            recovery_hint="ACD(1,1) is order=(1, 1).",
        )
    if dist not in _DISTS:
        raise MethodIncompatibility(
            f"acd: dist={dist!r} is not one of {_DISTS}.",
        )
    if vce not in ("oim", "opg", "robust"):
        raise MethodIncompatibility(
            f"acd: vce={vce!r} is not 'oim', 'opg' or 'robust'."
        )
    if presample not in ("tsay", "acdm"):
        raise MethodIncompatibility(
            f"acd: presample={presample!r} is not 'tsay' or 'acdm'."
        )
    T = dur.size
    r0 = max(r, s)
    if T < r0 + 20:
        raise DataInsufficient(f"acd: {T} durations are too few for ACD({r},{s}).")
    # The search for omega is in the units of the durations; at 1e12 it ended
    # at another point, with standard errors of zero.
    unit = unit_scale(float(dur.mean()), 2.0**-10, 2.0**10)
    dur = dur / unit
    start = float(dur.mean())
    t0 = r0 if presample == "tsay" else 0
    n_extra = {"exponential": 0, "weibull": 1, "gengamma": 2}[dist]
    K = 1 + r + s + n_extra

    def terms(theta: np.ndarray) -> np.ndarray:
        th = np.asarray(theta)
        psi = _psi_path(dur, th[0], th[1 : 1 + r], th[1 + r : 1 + r + s], r0, start)
        with np.errstate(divide="ignore", invalid="ignore"):
            out: np.ndarray = (
                _log_density(dur / psi, dist, th[1 + r + s :]) - np.log(psi)
            )[t0:]
        return out

    def feasible(th: np.ndarray) -> bool:
        a, b = th[1 : 1 + r], th[1 + r : 1 + r + s]
        ok = th[0] > 0 and np.all(a >= 0) and np.all(b >= 0) and a.sum() + b.sum() < 1
        return bool(ok and np.all(th[1 + r + s :] > 0))

    def objective(th: np.ndarray) -> float:
        th = np.asarray(th, float)
        if not feasible(th):
            return 1e15
        ll = terms(th)
        return float(-ll.sum()) if np.all(np.isfinite(ll)) else 1e15

    def raw(th: np.ndarray) -> float:
        ll = terms(th)
        return float(-ll.sum()) if np.all(np.isfinite(ll)) else np.nan

    tail = {"exponential": [], "weibull": [1.0], "gengamma": [1.0, 1.0]}[dist]
    starts = []
    for a_tot, b_tot in ((0.1, 0.8), (0.05, 0.9), (0.2, 0.6), (0.3, 0.3)):
        if s == 0:
            a_tot, b_tot = a_tot + b_tot / 2.0, 0.0
        om = start * (1.0 - a_tot - b_tot)
        starts.append(np.array([om] + [a_tot / r] * r + [b_tot / max(s, 1)] * s + tail))
    bounds: List[Tuple[Optional[float], Optional[float]]] = [(1e-10 * start, None)]
    bounds += [(0.0, 0.9999)] * (r + s) + [(0.01, 50.0)] * n_extra
    scale = np.ones(K)
    scale[0] = start
    best: Optional[np.ndarray] = None
    best_f = np.inf
    for th0 in starts:
        res = minimize(
            objective,
            th0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 3000, "ftol": 1e-15, "gtol": 1e-9},
        )
        if np.isfinite(res.fun) and res.fun < best_f - 1e-10:
            best_f, best = float(res.fun), np.asarray(res.x, float)
    if best is None:
        raise MethodIncompatibility("acd: no starting value gives a finite likelihood.")
    theta = _gn.newton_polish(objective, raw, terms, best, scale)
    theta = _sd.polish(objective, raw, terms, theta, scale)
    names = (
        ["omega"]
        + [f"alpha[{i + 1}]" for i in range(r)]
        + [f"beta[{j + 1}]" for j in range(s)]
        + {"exponential": [], "weibull": ["shape"], "gengamma": ["power", "shape"]}[
            dist
        ]
    )
    H = _sd.information(raw, theta, scale)
    # With 40,000 durations the rounding error of the log-likelihood, small in
    # each second difference, is magnified by near-collinear betas: 6e-4 of
    # the standard errors of an ACD(1,2). The complex step has none.
    rough = np.diag(H)
    width = np.where(rough > 0, 1.0 / np.sqrt(np.abs(rough) + 1e-300), scale)
    exact = _gx.complex_step(terms, theta, np.eye(K), width, -raw(theta))
    if exact is not None:
        scores, H = exact
    else:
        scores = _sd.scores(raw, terms, theta, scale)
    V: Optional[np.ndarray] = None
    se = np.full(K, np.nan)
    try:
        H_inv = np.linalg.inv(H)
        if vce == "oim":
            V = H_inv
        elif vce == "opg":
            V = np.linalg.inv(scores.T @ scores)
        else:
            V = H_inv @ (scores.T @ scores) @ H_inv
        V = (V + V.T) / 2.0
        by = np.concatenate([[unit], np.ones(K - 1)])
        V = by[:, None] * V * by
        se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    except np.linalg.LinAlgError:
        V = None
        warnings.warn(
            "acd: the information matrix is singular; standard errors set to NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
    at_edge = [
        nm for nm, v in zip(names[1 : 1 + r + s], theta[1 : 1 + r + s]) if v <= 1e-8
    ]
    if at_edge:
        warnings.warn(
            "acd: the estimate of " + ", ".join(at_edge) + " is at zero, the "
            "edge of the parameter space; its standard error is not valid "
            "there and a lower-order model fits as well.",
            RuntimeWarning,
            stacklevel=2,
        )
    psi = _psi_path(
        dur, theta[0], theta[1 : 1 + r], theta[1 + r : 1 + r + s], r0, start
    )
    n_used = T - t0
    ll = float(terms(theta).sum()) - n_used * float(np.log(unit))
    residuals = dur / psi
    if unit != 1.0:  # back to the units of the data
        theta, psi, dur = theta * np.r_[unit, np.ones(K - 1)], psi * unit, dur * unit
    return ACDResult(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se, index=names),
        vcov=None if V is None else pd.DataFrame(V, index=names, columns=names),
        psi=psi,
        residuals=residuals,
        log_likelihood=ll,
        aic=-2.0 * ll + 2.0 * K,
        bic=-2.0 * ll + K * np.log(n_used),
        n=T,
        n_used=n_used,
        order=(r, s),
        dist=dist,
        vce=vce,
        presample=presample,
        durations=dur,
    )
