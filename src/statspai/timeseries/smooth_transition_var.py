"""Smooth-transition vector autoregression by maximum likelihood.

``y_t = (c_1 + A_11 y_{t-1} + ...) (1 - G_t) + (c_2 + A_21 y_{t-1} + ...)
G_t + e_t`` with one transition function ``G_t = G(z_{t-d}; gamma, c)``,
logistic or exponential, for all equations. The errors are normal with
one covariance matrix, or with one for each regime mixed by the same
``G_t`` (Auerbach and Gorodnichenko).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _st_core as core
from . import _stvar_core as rc
from ._forecast_common import future_index
from ._nlts_common import CoefMixin, check_choice, check_int, check_trim

__all__ = ["stvar", "STVARResult"]


@dataclass
class STVARResult(CoefMixin):
    """Fitted smooth-transition VAR returned by :func:`stvar`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``<equation>:low:_cons``, ``<equation>:low:L1.<variable>`` ...,
        then ``gamma``, ``c`` and, with a covariance per regime, its
        elements ``sigma_low[i,j]`` and ``sigma_high[i,j]``.
    vcov : pandas.DataFrame
    coefs : dict
        ``{'low': DataFrame, 'high': DataFrame}``: rows the regressors,
        columns the equations. ``low`` is ``G = 0``, ``high`` is ``G = 1``.
    sigma : dict or pandas.DataFrame
        Error covariance (divisor ``n``), or one per regime.
    gamma_scaled : float
        ``gamma`` times the standard deviation of the transition variable
        (its variance for the exponential form).
    transition : pandas.Series
        ``G_t``.
    residuals : pandas.DataFrame
    log_likelihood, aic, bic : float
    converged : bool

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros((400, 2))
    >>> for t in range(1, 400):
    ...     G = 1 / (1 + np.exp(-3 * y[t - 1, 0]))
    ...     y[t] = (0.8 * (1 - G) - 0.5 * G) * y[t - 1] + rng.normal(size=2)
    >>> fit = sp.stvar(pd.DataFrame(y, columns=["a", "b"]))
    >>> isinstance(fit, sp.STVARResult), sorted(fit.coefs)
    (True, ['high', 'low'])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    coefs: Dict[str, pd.DataFrame]
    sigma: Any
    model: str
    covariance: str
    lags: int
    delay: int
    threshold_var: str
    var_names: List[str]
    gamma: float
    c: float
    gamma_scaled: float
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int
    n_params: int
    vce: str
    converged: bool
    transition: pd.Series = field(repr=False)
    residuals: pd.DataFrame = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "camacho2004vector",
        "auerbach2012measuring",
    )

    def _sigmas(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.covariance == "regime":
            return (
                self.sigma["low"].to_numpy(float),
                self.sigma["high"].to_numpy(float),
            )
        s = self.sigma.to_numpy(float)
        return s, s

    def _lag_arrays(self, regime: str) -> Tuple[np.ndarray, np.ndarray]:
        """Constants (k,) and lag matrices (p, k, k), equation by row."""
        frame = self.coefs[regime].to_numpy(float)
        k = len(self.var_names)
        c0 = int(self._state["trend"] == "c")
        const = frame[0] if c0 else np.zeros(k)
        A = frame[c0:].reshape(self.lags, k, k).transpose(0, 2, 1)
        return const, A

    def _paths(self, start: np.ndarray, shocks: np.ndarray) -> np.ndarray:
        """Iterate many paths; ``start`` (paths or 1, m, k), ``shocks``
        (paths, steps, k) standard normal, coloured by the Cholesky factor
        of the covariance at each ``G_t``."""
        if self._state["z_col"] < 0:
            raise MethodIncompatibility(
                "STVARResult: the transition variable is outside the VAR, so "
                "its future path is not defined.",
                recovery_hint="Put it in variables=, or use irf(regime=...).",
            )
        paths, steps, k = shocks.shape
        m = start.shape[1]
        y = np.empty((paths, m + steps, k))
        y[:, :m] = start
        c1, A1 = self._lag_arrays("low")
        c2, A2 = self._lag_arrays("high")
        S1, S2 = self._sigmas()
        same = self.covariance != "regime"
        L = np.linalg.cholesky(S1) if same else None
        col = self._state["z_col"]
        for t in range(m, m + steps):
            G = core.transition(
                self.model, y[:, t - self.delay, col], self.gamma, self.c
            )[0]
            mu1 = np.tile(c1, (paths, 1))
            mu2 = np.tile(c2, (paths, 1))
            for j in range(1, self.lags + 1):
                mu1 += y[:, t - j] @ A1[j - 1].T
                mu2 += y[:, t - j] @ A2[j - 1].T
            if L is not None:
                e = shocks[:, t - m] @ L.T
            else:
                Om = (1.0 - G)[:, None, None] * S1 + G[:, None, None] * S2
                e = np.einsum("pij,pj->pi", np.linalg.cholesky(Om), shocks[:, t - m])
            y[:, t] = mu1 * (1.0 - G)[:, None] + mu2 * G[:, None] + e
        return y[:, m:]

    def irf(self, regime: str = "low", horizon: int = 20) -> pd.DataFrame:
        """Orthogonalised impulse responses with the regime held fixed.

        Parameters
        ----------
        regime : {'low', 'high'}, default 'low'
            ``G = 0`` or ``G = 1`` for the whole horizon, with that
            regime's covariance (Cholesky, in the order of the variables).
        horizon : int, default 20

        Returns
        -------
        pandas.DataFrame
            Rows ``0 .. horizon``; columns ``(impulse, response)``.
        """
        check_choice(regime, "regime", "irf", ("low", "high"))
        horizon = check_int(horizon, "horizon", "irf")
        _, A = self._lag_arrays(regime)
        S = self._sigmas()[0 if regime == "low" else 1]
        k = len(self.var_names)
        psi = [np.eye(k)]
        for h in range(1, horizon + 1):
            psi.append(
                sum(A[j] @ psi[h - 1 - j] for j in range(min(h, self.lags)))
                + np.zeros((k, k))
            )
        P = np.linalg.cholesky(S)
        resp = np.stack([m @ P for m in psi])
        cols = pd.MultiIndex.from_product(
            [self.var_names, self.var_names], names=["impulse", "response"]
        )
        data = resp.transpose(0, 2, 1).reshape(horizon + 1, k * k)
        return pd.DataFrame(data, columns=cols)

    def girf(
        self,
        impulse: str,
        size: float = 1.0,
        horizon: int = 20,
        *,
        regime: Optional[str] = None,
        reps: int = 100,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Generalised impulse responses, with the regime free to change.

        Parameters
        ----------
        impulse : str
            The variable whose orthogonalised shock is set.
        size : float, default 1.0
            Size of the shock in standard deviations, with its sign.
        horizon : int, default 20
        regime : {'low', 'high'}, optional
            Average over the sample histories with ``G`` at most 0.5, or
            above it; default all of them.
        reps : int, default 100
            Simulated futures per history; the same draws with and
            without the shock.
        seed : int, optional

        Returns
        -------
        pandas.DataFrame
            Mean difference between the two sets of paths, rows ``0 ..
            horizon``, columns the variables.
        """
        check_choice(impulse, "impulse", "girf", tuple(self.var_names))
        horizon = check_int(horizon, "horizon", "girf")
        reps = check_int(reps, "reps", "girf", 1)
        Y = self._state["levels"]
        m = self.lags if self.lags >= self.delay else self.delay
        G = self.transition.to_numpy(float)
        times = np.arange(m, Y.shape[0])
        if regime is not None:
            check_choice(regime, "regime", "girf", ("low", "high"))
            times = times[(G <= 0.5) if regime == "low" else (G > 0.5)]
        if times.size == 0:
            raise DataInsufficient(
                f"girf: no period of the sample is in the {regime} regime.",
                recovery_hint="Use regime=None.",
            )
        k = len(self.var_names)
        rng = np.random.default_rng(seed)
        j = self.var_names.index(impulse)
        total = np.zeros((horizon + 1, k))
        hist = np.stack([Y[t - m : t] for t in times])
        for _ in range(reps):
            e = rng.standard_normal((times.size, horizon + 1, k))
            hit = e.copy()
            hit[:, 0, j] = e[:, 0, j] + float(size)
            total += (self._paths(hist, hit) - self._paths(hist, e)).mean(axis=0)
        return pd.DataFrame(total / reps, columns=self.var_names)

    def simulate(
        self, n: int = 500, burnin: int = 200, seed: Optional[int] = 0
    ) -> pd.DataFrame:
        """One sample of length ``n`` from the fitted model."""
        n = check_int(n, "n", "simulate", 1)
        burnin = check_int(burnin, "burnin", "simulate")
        m = max(self.lags, self.delay)
        e = np.random.default_rng(seed).standard_normal(
            (1, n + burnin, len(self.var_names))
        )
        path = self._paths(self._state["levels"][None, :m], e)[0, burnin:]
        return pd.DataFrame(path, columns=self.var_names)

    def forecast(
        self,
        horizon: int = 10,
        level: float = 95.0,
        *,
        n_paths: int = 2000,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Forecasts and prediction intervals by simulation.

        Returns
        -------
        pandas.DataFrame
            Columns ``(variable, forecast / lower / upper)``: mean and
            quantiles of simulated futures, with the estimates taken as
            known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        pct = float(level) * (100.0 if 0.0 < float(level) < 1.0 else 1.0)
        if not 0.0 < pct < 100.0:
            raise MethodIncompatibility(
                f"forecast: level={level!r} is not a coverage in percent.",
                recovery_hint="Use level=95.",
            )
        k = len(self.var_names)
        m = max(self.lags, self.delay)
        Y = self._state["levels"]
        e = np.random.default_rng(seed).standard_normal((n_paths, horizon, k))
        paths = self._paths(Y[None, Y.shape[0] - m :], e)
        a = 0.5 - pct / 200.0
        out = {}
        for i, v in enumerate(self.var_names):
            out[(v, "forecast")] = paths[:, :, i].mean(axis=0)
            out[(v, "lower")] = np.quantile(paths[:, :, i], a, axis=0)
            out[(v, "upper")] = np.quantile(paths[:, :, i], 1.0 - a, axis=0)
        index = future_index(self._state["index"], Y.shape[0], horizon)
        return pd.DataFrame(out, index=index)

    def summary(self) -> str:
        """Transition, fit and the coefficients of both regimes."""
        lines = [
            f"Smooth-transition VAR({self.lags}), {self.model} transition on "
            f"{self.threshold_var} lagged {self.delay}",
            f"covariance: {self.covariance}; n = {self.n_obs}, log-likelihood "
            f"{self.log_likelihood:.4f}, AIC {self.aic:.4f}, BIC {self.bic:.4f}",
            f"mean of G {float(self.transition.mean()):.3f}; gamma in units of "
            f"z's spread {self.gamma_scaled:.4g}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"STVARResult(lags={self.lags}, gamma={self.gamma:.6g}, "
            f"c={self.c:.6g}, covariance={self.covariance!r}, n_obs={self.n_obs})"
        )


@records_call("stvar")
def stvar(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    threshold_var: Optional[str] = None,
    delay: int = 1,
    model: str = "logistic",
    covariance: str = "constant",
    trend: str = "c",
    trim: Union[float, Tuple[float, float]] = 0.1,
    start: Optional[Tuple[float, float]] = None,
    vce: str = "oim",
) -> STVARResult:
    """Two-regime smooth-transition VAR by maximum likelihood.

    ==============================================  =========================
    Call                                            Reference
    ==============================================  =========================
    ``sp.stvar(df, ["a", "b"])``                    Stata ``nlsur ..., ifgnls``
    ``sp.stvar(df, covariance="regime")``           R ``sstvars::STVAR(...,
                                                    weight_function="logistic",
                                                    cond_dist="Gaussian")``
    ==============================================  =========================

    Parameters
    ----------
    data : pandas.DataFrame
        The series in time order.
    variables : list of str, optional
        The endogenous series; default every numeric column.
    lags : int, default 1
    threshold_var : str, optional
        The column whose lagged value drives the transition; default the
        first variable. It may be a column outside ``variables``.
    delay : int, default 1
        Its lag, at most ``lags``.
    model : {'logistic', 'exponential'}, default 'logistic'
        ``1 / (1 + exp(-gamma (z - c)))`` or ``1 - exp(-gamma (z -
        c)^2)``.
    covariance : {'constant', 'regime'}, default 'constant'
        One error covariance matrix, or ``(1 - G_t) S_low + G_t S_high``.
    trend : {'c', 'n'}, default 'c'
        A constant in each regime, or none.
    trim : float or pair, default 0.1
        The starting grid for ``c`` runs between these quantiles of the
        transition variable.
    start : tuple of float, optional
        ``(gamma, c)`` to start from in place of the grid search.
    vce : {'oim', 'robust'}, default 'oim'
        With ``covariance='constant'``: ``(sum J_t' S^-1 J_t)^-1`` from
        the Jacobian of the conditional means, the form of Stata
        ``nlsur``, or its sandwich. With ``'regime'``: inverse observed
        information, or the sandwich.

    Returns
    -------
    STVARResult
        Estimates, ``irf(regime=)``, ``girf()``, ``forecast()``,
        ``simulate()``.

    Raises
    ------
    MethodIncompatibility
        Unknown columns or options.
    DataInsufficient
        Too few observations for the number of coefficients.
    IdentificationFailure
        No transition on the grid identifies both regimes.

    Notes
    -----
    Test linearity first (``sp.star_test`` takes several series). The
    likelihood conditions on the first ``lags`` observations. ``gamma`` is
    hard to estimate when the transition is steep; :func:`statspai.tvar`
    is the limit as it grows. ``start`` only sets where the search begins:
    ``gamma`` and ``c`` are always estimated.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> y = np.zeros((400, 2))
    >>> for t in range(1, 400):
    ...     G = 1 / (1 + np.exp(-3 * y[t - 1, 0]))
    ...     y[t] = (0.8 * (1 - G) - 0.5 * G) * y[t - 1] + rng.normal(size=2)
    >>> fit = sp.stvar(pd.DataFrame(y, columns=["a", "b"]), lags=1)
    >>> bool(abs(fit.c) < 0.6)
    True

    References
    ----------
    [@camacho2004vector], [@auerbach2012measuring]
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "stvar: data must be a pandas DataFrame.",
            recovery_hint="Pass the series as columns of a DataFrame.",
        )
    check_choice(model, "model", "stvar", ("logistic", "exponential"))
    check_choice(covariance, "covariance", "stvar", ("constant", "regime"))
    check_choice(trend, "trend", "stvar", ("c", "n"))
    check_choice(vce, "vce", "stvar", ("oim", "robust"))
    lags = check_int(lags, "lags", "stvar", 1)
    delay = check_int(delay, "delay", "stvar", 1)
    trim_ab = check_trim(trim, "stvar")
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [str(v) for v in variables]
    zname = names[0] if threshold_var is None and names else str(threshold_var)
    missing = [c for c in names + [zname] if c not in data.columns]
    if missing or len(set(names)) != len(names) or not names:
        raise MethodIncompatibility(
            f"stvar: variables {names} with threshold_var={zname!r}: "
            f"{sorted(set(missing)) or 'repeated or no names'} cannot be used.",
            recovery_hint="Check variables= and threshold_var=.",
        )
    if delay > lags:
        raise MethodIncompatibility(
            f"stvar: delay={delay} exceeds lags={lags}.",
            recovery_hint="Use delay <= lags.",
        )
    from .var import _consecutive_rows

    external = zname not in names
    frame = _consecutive_rows(data[names + ([zname] if external else [])], "stvar")
    levels = frame[names].to_numpy(dtype=float)
    zs = frame[zname].to_numpy(dtype=float)
    n, k = levels.shape
    if not np.all(np.isfinite(levels)) or not np.all(np.isfinite(zs)):
        raise MethodIncompatibility(
            "stvar: the series contain infinite values.",
            recovery_hint="Replace or drop them first.",
        )
    T = n - lags
    q = 2 * (k * lags + int(trend == "c"))
    if T <= q + k + 2:
        raise DataInsufficient(
            f"stvar: {T} observations for {q} coefficients in each equation.",
            recovery_hint="Use fewer lags or variables, or a longer sample.",
        )
    Y = levels[lags:]
    # by lag, then by variable (the order of sp.tvar)
    X = np.hstack([levels[lags - j : n - j] for j in range(1, lags + 1)])
    if trend == "c":
        X = np.hstack([np.ones((T, 1)), X])
    z = zs[lags - delay : n - delay]
    if np.ptp(z) == 0:
        raise DataInsufficient(
            "stvar: the transition variable is constant.",
            recovery_hint="Check threshold_var=.",
        )
    if start is not None:
        g0, c0 = float(start[0]), float(start[1])
        if not (g0 > 0 and z.min() <= c0 <= z.max()):
            raise MethodIncompatibility(
                f"stvar: start={start!r} needs gamma > 0 and c inside the range "
                "of the transition variable.",
                recovery_hint="Drop start= to use the grid search.",
            )
        start = (g0, c0)
    prof = core.Profile(Y, X, X, z, model)
    opt = core.search(prof, trim_ab, start=start)
    if not opt["ok"]:
        raise IdentificationFailure(
            "stvar: no smoothness and location on the grid identify the "
            "coefficients of both regimes.",
            recovery_hint="Use fewer lags.",
        )
    regs = (["_cons"] if trend == "c" else []) + [
        f"L{j}.{v}" for j in range(1, lags + 1) for v in names
    ]
    labels = [
        f"{v}:{reg}:{r}" for v in names for reg in ("low", "high") for r in regs
    ] + ["gamma", "c"]
    h = k * (k + 1) // 2
    if covariance == "constant":
        p = prof.parts(opt["gamma"], opt["c"])
        J = core.jacobian(p)
        sinv = np.linalg.inv(p["S"])
        Js = np.einsum("ij,tjp->tip", np.linalg.cholesky(sinv).T, J)
        es = p["E"] @ np.linalg.cholesky(sinv)
        A = np.einsum("tip,tiq->pq", Js, Js)
        sc = np.einsum("tip,ti->tp", Js, es)
        V = _invert(A, sc if vce == "robust" else None)
        ll = -0.5 * T * (k * (1.0 + np.log(2.0 * np.pi)) + p["value"])
        B, E, G = p["B"], p["E"], p["G"]
        sigma: Any = pd.DataFrame(p["S"], index=names, columns=names)
        theta = np.concatenate([B.T.ravel(), [opt["gamma"], opt["c"]]])
        n_par = theta.size + h
        info = opt
    else:
        starts = [(opt["gamma"], opt["c"])]
        if start is None:
            for mult in (1.5, 5.0, 20.0):
                for share in (0.3, 0.5, 0.7):
                    starts.append((mult / prof.scale, float(np.quantile(z, share))))
        lik = rc.RegimeCovLikelihood(Y, X, X, z, model)
        info = rc.fit_regime_covariance(lik, starts, prof)
        if not info["ok"]:
            raise IdentificationFailure(
                "stvar: the likelihood could not be evaluated at any start.",
                recovery_hint="Use covariance='constant' or fewer lags.",
            )
        ev = lik.evaluate(info["gamma"], info["c"], info["S1"], info["S2"])
        B, E, G = ev["B"], ev["E"], ev["G"]
        ll = float(ev["terms"].sum())
        rows, cols = rc.vech_index(k)
        theta = np.concatenate(
            [
                B.T.ravel(),
                [info["gamma"], info["c"]],
                info["S1"][rows, cols],
                info["S2"][rows, cols],
            ]
        )
        sy = Y.std(axis=0, ddof=1)
        natural = np.concatenate(
            [
                np.tile(np.maximum(np.abs(B).max(), 1e-3), k * q),
                [1.0 / prof.scale, float(np.std(z, ddof=1))],
                (sy[rows] * sy[cols]),
                (sy[rows] * sy[cols]),
            ]
        )
        H = rc.score_hessian(lik, theta, q, natural)
        sc = lik.score_terms(theta, q) if vce == "robust" else None
        V = _invert(H, sc)
        for reg in ("low", "high"):
            labels += [
                f"sigma_{reg}[{names[i]},{names[j]}]" for i, j in zip(rows, cols)
            ]
        sigma = {
            "low": pd.DataFrame(info["S1"], index=names, columns=names),
            "high": pd.DataFrame(info["S2"], index=names, columns=names),
        }
        n_par = theta.size
    converged = info["gradient"] < 1e-5
    if info["edge_gamma_high"]:
        warnings.warn(
            "stvar: gamma ran to the top of its search range; the transition "
            "is a step and gamma has no finite estimate. Use sp.tvar."
            + (core.interior_hint(opt) if covariance == "constant" else ""),
            ConvergenceWarning,
            stacklevel=3,
        )
    elif info["edge_gamma_low"] or info["edge_c"] or not converged:
        warnings.warn(
            "stvar: the maximum is at the edge of the search range or was not "
            "reached; the transition is not identified by these data. Test "
            "linearity with sp.star_test.",
            ConvergenceWarning,
            stacklevel=3,
        )
        converged = False
    if np.isnan(V).any():
        warnings.warn(
            "stvar: the information matrix is not positive definite; standard "
            "errors set to NaN.",
            ConvergenceWarning,
            stacklevel=3,
        )
    q1 = q // 2
    index = frame.index[lags:]
    return STVARResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        coefs={
            "low": pd.DataFrame(B[:q1], index=regs, columns=names),
            "high": pd.DataFrame(B[q1:], index=regs, columns=names),
        },
        sigma=sigma,
        model=model,
        covariance=covariance,
        lags=lags,
        delay=delay,
        threshold_var=zname,
        var_names=names,
        gamma=float(info["gamma"]),
        c=float(info["c"]),
        gamma_scaled=float(info["gamma_scaled"]),
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * n_par),
        bic=float(-2.0 * ll + np.log(T) * n_par),
        n_obs=int(T),
        n_params=int(n_par),
        vce=vce,
        converged=bool(converged),
        transition=pd.Series(G, index=index),
        residuals=pd.DataFrame(E, index=index, columns=names),
        _state={
            "levels": levels,
            "index": frame.index,
            "trend": trend,
            "z_col": -1 if external else names.index(zname),
        },
    )


def _invert(A: np.ndarray, scores: Optional[np.ndarray]) -> np.ndarray:
    """Inverse of an information matrix (scaled first), or the sandwich
    with the given scores; NaN when it is not positive definite."""
    d = np.sqrt(np.abs(np.diag(A)))
    bad = np.full(A.shape, np.nan)
    if not (np.all(np.isfinite(A)) and np.all(d > 0)):
        return bad
    S = A / np.outer(d, d)
    try:
        np.linalg.cholesky(S)
        inv = np.linalg.inv(S) / np.outer(d, d)
    except np.linalg.LinAlgError:
        return bad
    if scores is not None:
        inv = inv @ (scores.T @ scores) @ inv
    return np.asarray((inv + inv.T) / 2.0)
