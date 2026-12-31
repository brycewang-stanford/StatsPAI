"""Bayesian VAR with Minnesota (Litterman) prior.

The Minnesota prior shrinks towards a random-walk model: each variable's
own first lag coefficient is centred at 1, all other coefficients at 0,
with tightness controlled by hyperparameter λ₁ (overall tightness) and
λ₂ (cross-variable shrinkage).

With the error covariance fixed at an OLS estimate (Litterman's original
treatment; Stata ``bayes, minnfixedcovprior: var``) the coefficient
posterior is normal and is computed in closed form -- no MCMC required for
the posterior mean and credible intervals.

References
----------
Litterman, R.B. (1986). "Forecasting with Bayesian Vector Autoregressions."
  *JBE&S*, 4(1), 25–38.
Doan, T., Litterman, R. & Sims, C. (1984). "Forecasting and Conditional
  Projection Using Realistic Prior Distributions."
  *ECREV*, 3(1), 1–100.
Kilian, L. & Lütkepohl, H. (2017). *Structural Vector Autoregressive
  Analysis*. Cambridge. [@litterman1986forecasting]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility


@dataclass
class BVARResult(ResultProtocolMixin):
    """Posterior summary of a Bayesian VAR with Minnesota prior.

    Produced by :func:`bvar`. Holds the posterior-mean coefficient matrix
    and residual covariance, and exposes ``.forecast()``, ``.irf()`` and
    ``.summary()``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> T = 120
    >>> y1 = np.zeros(T); y2 = np.zeros(T)
    >>> for t in range(1, T):
    ...     y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.normal()
    ...     y2[t] = 0.3 * y2[t - 1] + 0.1 * y1[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"gdp": y1, "inflation": y2})
    >>> res = sp.bvar(df, lags=2)
    >>> type(res).__name__
    'BVARResult'
    >>> res.coef.shape
    (5, 2)
    >>> res.lags
    2
    >>> isinstance(res.summary(), str)
    True
    """

    coef: np.ndarray  # (K*p + 1, K)  posterior mean B
    sigma: np.ndarray  # (K, K) posterior mean of Sigma
    fitted: np.ndarray  # (T-p, K)
    residuals: np.ndarray  # (T-p, K)
    var_names: list[str]
    lags: int
    n: int
    lambda1: float
    lambda2: float
    coef_sd: Optional[np.ndarray] = None  # posterior SD, same shape as coef
    prior: str = "minnesota"
    # independent normal-Wishart: the Gibbs draws (draws, m, K) / (draws, K, K)
    coef_draws: Optional[np.ndarray] = None
    sigma_draws: Optional[np.ndarray] = None
    # conjugate normal-Wishart: log p(Y | first lags) and the matrix-t
    # degrees of freedom of the coefficient marginals
    log_marginal_likelihood: Optional[float] = None
    t_df: Optional[float] = None
    # prior='ssvs': posterior inclusion probabilities of the coefficients and,
    # with ssvs_covariance, of the Cholesky factor of the precision matrix
    inclusion: Optional[pd.DataFrame] = None
    covariance_inclusion: Optional[pd.DataFrame] = None
    # volatility='sv': posterior mean and sd of the error standard deviations
    # by date, and the draws of the innovation variances of the log variances
    volatility: Optional[pd.DataFrame] = None
    volatility_sd: Optional[pd.DataFrame] = None
    volatility_var_draws: Optional[np.ndarray] = None

    def forecast(self, horizon: int = 8) -> pd.DataFrame:
        K = self.sigma.shape[0]
        p = self.lags
        B = self.coef
        # gather last p observations
        history = np.zeros((p, K))
        T_data = self.fitted.shape[0]
        for lag in range(p):
            idx = T_data - 1 - lag
            if idx >= 0:
                history[lag] = self.fitted[idx] + self.residuals[idx]
        fc = np.empty((horizon, K))
        for h in range(horizon):
            x = np.concatenate([history.ravel(), [1.0]])
            fc[h] = x @ B
            history = np.roll(history, 1, axis=0)
            history[0] = fc[h]
        cols = self.var_names
        return pd.DataFrame(fc, columns=cols, index=np.arange(1, horizon + 1))

    def irf(self, shock_var: int = 0, horizon: int = 20) -> np.ndarray:
        """Orthogonalised impulse responses (Cholesky decomposition)."""
        K = self.sigma.shape[0]
        p = self.lags
        B = self.coef[:-1]  # exclude constant row
        # Companion form
        A_mats = [B[k * K : (k + 1) * K].T for k in range(p)]
        chol = np.linalg.cholesky(self.sigma)
        irfs = np.zeros((horizon, K))
        irfs[0] = chol[:, shock_var]
        for h in range(1, horizon):
            # Simplified: multiply lag coefficients
            contrib = np.zeros(K)
            for j in range(min(h, p)):
                contrib += A_mats[j] @ irfs[h - 1 - j]
            irfs[h] = contrib
        return irfs

    def credible_interval(
        self,
        level: float = 0.90,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Posterior credible interval for every coefficient.

        Returns ``(lower, upper)`` matrices the same shape as ``coef``. With
        the error covariance fixed at ``Sigma0`` (Minnesota) the coefficient
        posterior is exactly normal; ``coef_sd`` holds its marginal standard
        deviations. Under the conjugate prior the marginals are Student t
        (exact); under the independent normal-Wishart prior the interval
        is the equal-tailed quantile interval of the Gibbs draws.
        """
        from .._deferred import stats

        if self.coef_draws is not None:
            lo = (1.0 - level) / 2.0
            return (
                np.quantile(self.coef_draws, lo, axis=0),
                np.quantile(self.coef_draws, 1.0 - lo, axis=0),
            )
        if self.coef_sd is None:
            raise ValueError("posterior SD unavailable for this result")
        if self.t_df is not None:
            q = float(stats.t.ppf(0.5 + level / 2.0, self.t_df))
            # t scale = sd * sqrt((df - 2) / df)
            half = q * self.coef_sd * np.sqrt((self.t_df - 2.0) / self.t_df)
            return self.coef - half, self.coef + half
        z = float(stats.norm.ppf(0.5 + level / 2.0))
        return self.coef - z * self.coef_sd, self.coef + z * self.coef_sd

    @property
    def coef_names(self) -> list:
        """Row labels of ``coef``: ``L<lag>.<variable>`` then ``_cons``."""
        return [
            f"L{lag}.{name}"
            for lag in range(1, self.lags + 1)
            for name in self.var_names
        ] + ["_cons"]

    def coef_table(self) -> pd.DataFrame:
        """Posterior means, one column per equation, rows labelled."""
        return pd.DataFrame(self.coef, index=self.coef_names, columns=self.var_names)

    def summary(self) -> str:
        K = len(self.var_names)
        rows = self.coef_names
        show = len(rows) if len(rows) <= 12 else 12
        note = "" if show == len(rows) else f" (first {show} of {len(rows)} rows)"
        title = {
            "minnesota": "Minnesota prior",
            "conjugate": "conjugate normal-Wishart prior",
            "normal-wishart": "independent normal-Wishart prior, Gibbs",
            "ssvs": "stochastic search variable selection, Gibbs",
        }.get(self.prior, self.prior)
        if self.volatility is not None:
            title = {
                "minnesota": "Minnesota prior",
                "normal-wishart": "independent normal prior",
                "ssvs": "stochastic search variable selection",
            }.get(self.prior, self.prior) + ", stochastic volatility, Gibbs"
        lines = [
            f"Bayesian VAR ({title})",
            f"  lags = {self.lags}, K = {K}, T = {self.n}",
            (
                f"  λ₁ = {self.lambda1}, λ₂ = {self.lambda2}"
                if self.prior == "minnesota"
                else (
                    f"  {self.coef_draws.shape[0]} draws"
                    if self.coef_draws is not None
                    else f"  log marginal likelihood = "
                    f"{self.log_marginal_likelihood:.4f}"
                )
            ),
            "",
            f"Posterior mean coefficients, one column per equation{note}:",
            str(self.coef_table().head(show).round(3)),
        ]
        if self.coef_sd is not None:
            sd = pd.DataFrame(self.coef_sd, index=rows, columns=self.var_names)
            lines += ["", f"Posterior SD{note}:", str(sd.head(show).round(3))]
        if self.inclusion is not None:
            lines += [
                "",
                f"Posterior inclusion probabilities{note}:",
                str(self.inclusion.head(show).round(3)),
            ]
        if self.volatility is not None:
            at = [0, len(self.volatility) // 2, len(self.volatility) - 1]
            lines += [
                "",
                "Error standard deviations, first, middle and last date:",
                str(self.volatility.iloc[at].round(4)),
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _own_lag_means(prior_mean: Any, names: List[Any]) -> np.ndarray:
    """The prior means of the own first-lag coefficients, one per variable."""
    K = len(names)
    if isinstance(prior_mean, dict):
        unknown = [key for key in prior_mean if key not in names]
        if unknown:
            raise MethodIncompatibility(
                f"bvar: prior_mean names {unknown} that are not columns of data.",
                recovery_hint=f"Use names from {list(names)}.",
            )
        out = np.array([float(prior_mean.get(v, 1.0)) for v in names])
    elif np.ndim(prior_mean) == 0:
        out = np.full(K, float(prior_mean))
    else:
        out = np.asarray(prior_mean, dtype=float).ravel()
        if out.size != K:
            raise MethodIncompatibility(
                f"bvar: prior_mean has {out.size} values for {K} variables.",
                recovery_hint="Pass one value per column of data, a scalar, "
                "or a dict keyed by column name.",
            )
    if not np.all(np.isfinite(out)):
        raise MethodIncompatibility(
            "bvar: prior_mean must be finite.", recovery_hint="Use prior_mean=1.0."
        )
    return out


def _minnesota_posterior(
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    v0: np.ndarray,
    Sigma0: np.ndarray,
    var_names: List[Any],
    lags: int,
    lambda1: float,
    lambda2: float,
) -> "BVARResult":
    """Normal coefficient posterior with ``Sigma`` fixed at ``Sigma0``."""
    n, K = Y.shape
    m = X.shape[1]
    # Posterior with Sigma0 known:
    #   precision = Omega0^{-1} + Sigma0^{-1} (x) X'X
    #   mean      = precision^{-1} (Omega0^{-1} beta0 + vec(X'Y Sigma0^{-1}))
    # Before 1.28.x one prior-variance vector (the LAST equation's) was used
    # for every equation -- estimates depended on the column order -- and
    # the prior was scaled by the residual variance a second time.
    Sinv = np.linalg.inv(Sigma0)
    prec = np.diag(1.0 / v0.ravel(order="F")) + np.kron(Sinv, X.T @ X)
    rhs = b0.ravel(order="F") / v0.ravel(order="F") + (X.T @ Y @ Sinv).ravel(order="F")
    cov = np.linalg.inv(prec)
    B_post = (cov @ rhs).reshape((m, K), order="F")
    coef_sd = np.sqrt(np.clip(np.diag(cov), 0.0, None)).reshape((m, K), order="F")
    E_post = Y - X @ B_post
    Sigma_post = E_post.T @ E_post / n

    return BVARResult(
        coef=B_post,
        sigma=Sigma_post,
        fitted=X @ B_post,
        residuals=E_post,
        var_names=var_names,
        lags=lags,
        n=n,
        lambda1=lambda1,
        lambda2=lambda2,
        coef_sd=coef_sd,
    )


def bvar(
    data: pd.DataFrame,
    lags: int = 4,
    lambda1: float = 0.1,
    lambda2: float = 0.5,
    lambda3: float = 1.0,
    lambda4: float = 100.0,
    sigma: str = "ar",
    prior_mean: Any = None,
    prior: str = "minnesota",
    coef_prior_var: Any = None,
    sigma_df: Optional[float] = None,
    sigma_scale: Any = None,
    draws: int = 5000,
    burnin: int = 1000,
    seed: Optional[int] = None,
    volatility: str = "constant",
    volatility_prior: Any = None,
    ssvs_scales: Any = (0.1, 10.0),
    ssvs_prob: float = 0.5,
    ssvs_covariance: bool = False,
) -> BVARResult:
    """Bayesian VAR with the original Minnesota (Litterman) prior, or a
    normal-Wishart prior with ``Sigma`` estimated.

    The error covariance is fixed at an estimate ``Sigma0`` and the VAR
    coefficients get independent normal priors centred on a random walk:

    * own lag l of variable i in equation i: mean ``m_i`` (``prior_mean``,
      1 by default: a random walk) if l = 1 else 0,
      variance ``(lambda1 / l**lambda3)**2``;
    * lag l of variable j in equation i (j != i): mean 0, variance
      ``(s_i^2 / s_j^2) * (lambda1 * lambda2 / l**lambda3)**2``;
    * constant of equation i: mean 0, variance ``s_i^2 * (lambda1*lambda4)**2``,

    where ``s_i^2`` is the i-th diagonal element of ``Sigma0`` (see
    ``sigma``; by default the residual variance, divisor n, of a univariate
    AR(lags) with constant for variable i). With ``Sigma0`` known the posterior of the
    coefficients is exactly normal (closed form, no MCMC). This is the
    formulation of Stata's ``bayes, minnfixedcovprior: var`` (same
    defaults); ``sigma='var'`` is its ``minnfixedcovprior(varcov)``.

    Parameters
    ----------
    data : pd.DataFrame
        Columns are the endogenous variables, in time order. As in
        :func:`statspai.var`, rows with a missing value at the start or the
        end are dropped and a missing value inside the sample raises
        ``MethodIncompatibility``.
    lags : int, default 4
    lambda1 : float, default 0.1
        Overall (self) tightness (smaller = stronger shrinkage toward RW).
    lambda2 : float, default 0.5
        Cross-variable tightness relative to own lags.
    lambda3 : float, default 1.0
        Lag decay.
    lambda4 : float, default 100.0
        Tightness of the constant (exogenous) terms.
    sigma : {'ar', 'var'}, default 'ar'
        ``Sigma0``: diagonal of the univariate AR(lags) residual variances
        (Litterman's original; Stata ``arcov``), or the diagonal of the OLS
        VAR residual variances ``diag(U'U) / n`` (Stata ``varcov``). The
        prior-variance scales ``s_i^2`` follow the same choice.
    prior_mean : float, sequence of float or dict, optional
        Prior mean ``m_i`` of each variable's own first lag; every other
        coefficient has prior mean 0. Default 1, and 0 with
        ``prior='ssvs'``, where the spike says "this lag is not needed". A
        scalar applies to every variable (0 for stationary series, as in
        Koop and Korobilis' code; 1, the random walk, is Litterman's), a
        sequence gives one value per
        column of ``data``, a dict maps column names to values (missing
        names keep 1). Stata's ``minnfixedcovprior(mean(m_1, ..., m_K))``.
        It applies to every ``prior``.
    prior : {'minnesota', 'conjugate', 'normal-wishart', 'ssvs'}, default \
'minnesota'
        ``'minnesota'``: the prior above with ``Sigma`` fixed at
        ``Sigma0``. ``'conjugate'``: ``B | Sigma ~ MN(B0, V0, Sigma)`` and
        ``Sigma ~ IW(sigma_df, sigma_scale)``, posterior in closed form
        (exact matrix-t intervals and the marginal likelihood).
        ``'normal-wishart'``: the independent normal-Wishart prior
        ``vec(B) ~ N(vec(B0), diag(coef_prior_var))`` independently of
        ``Sigma ~ IW(sigma_df, sigma_scale)``, sampled by Gibbs (R
        ``bvartools`` with ``coef = list(v_i = 1 / coef_prior_var)`` and
        ``sigma = list(df = sigma_df, scale = sigma_scale)``). For both,
        ``B0`` is 0 except the own first lags (``prior_mean``), and
        ``lambda1`` to ``lambda4`` are not used.
        ``'ssvs'``: stochastic search variable selection [@george2008bayesian].
        Every lag coefficient is ``N(m, (c0 se)^2)`` with probability
        ``1 - ssvs_prob`` and ``N(m, (c1 se)^2)`` with probability
        ``ssvs_prob``, ``se`` being its least squares standard error and
        ``(c0, c1) = ssvs_scales``; the constants always have the wide prior.
        ``.inclusion`` has the posterior inclusion probabilities.
    coef_prior_var : float or array, optional
        Prior variance of the coefficients under the two normal-Wishart
        priors, default 100. A scalar, or one value per row of ``coef``
        (the lags of each variable, then the constant); with
        ``'normal-wishart'`` also an array shaped like ``coef``. Under
        ``'conjugate'`` it is the row covariance ``V0`` (the variance of a
        coefficient of equation ``i`` is ``Sigma_ii`` times it). Must be
        left out with ``'minnesota'``.
    sigma_df, sigma_scale : optional
        Inverse-Wishart prior of ``Sigma`` for the two normal-Wishart
        priors: degrees of freedom (default ``K + 2``) and scale (a scalar
        ``s`` is ``s I``; default ``Sigma0`` from ``sigma=``, so the prior
        mean of ``Sigma`` is ``Sigma0``).
    draws, burnin, seed : optional
        Gibbs settings for ``prior='normal-wishart'``, ``prior='ssvs'`` and
        ``volatility='sv'``.
    volatility : {'constant', 'sv'}, default 'constant'
        ``'sv'``: time-varying error covariances, ``L u_t = e_t`` with ``L``
        unit lower triangular and ``e_it ~ N(0, exp(h_it))``, each ``h_i`` a
        random walk. The log variances are drawn from their exact
        conditional (no mixture approximation). With every prior except
        ``'conjugate'``; ``prior='minnesota'`` then keeps its coefficient
        prior, and the covariances are estimated. ``.sigma`` is the
        covariance at the last date and ``.volatility`` the error standard
        deviations by date.
    volatility_prior : dict, optional
        ``initial_mean`` (default ``log s_i^2``) and ``initial_var`` (10) of
        the log variance before the sample; ``shape`` (3) and ``scale``
        (0.02) of the inverse gamma prior of the innovation variance of the
        log variances; ``covariance_var`` (10) of the elements of ``L``.
    ssvs_scales, ssvs_prob : optional
        Spike and slab standard deviations in units of the least squares
        standard error, default ``(0.1, 10)``, and the prior inclusion
        probability, default 0.5.
    ssvs_covariance : bool, default False
        Also select the elements of the upper triangular ``Psi`` in
        ``Sigma^{-1} = Psi Psi'``, with standard deviations 0.1 and 6 and
        ``Gamma(0.01, 0.01)`` priors of the squared diagonal, instead of the
        inverse-Wishart prior. See ``.covariance_inclusion``.

    Returns
    -------
    BVARResult
        Object with ``.forecast()``, ``.irf()`` and ``.summary()``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> T = 120
    >>> y1 = np.zeros(T); y2 = np.zeros(T)
    >>> for t in range(1, T):
    ...     y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.normal()
    ...     y2[t] = 0.3 * y2[t - 1] + 0.1 * y1[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"gdp": y1, "inflation": y2})
    >>> res = sp.bvar(df, lags=2)
    >>> res.sigma.shape
    (2, 2)
    >>> fc = res.forecast(horizon=4)
    >>> list(fc.columns)
    ['gdp', 'inflation']
    >>> fc.shape
    (4, 2)
    >>> conj = sp.bvar(df, lags=1, prior="conjugate", prior_mean=0.0)
    >>> bool(conj.log_marginal_likelihood < 0)
    True
    >>> sel = sp.bvar(df, lags=2, prior="ssvs", draws=300, burnin=100, seed=1)
    >>> bool(sel.inclusion.loc["L1.gdp", "gdp"] > 0.9)
    True
    >>> sv = sp.bvar(df, lags=1, volatility="sv", draws=100, burnin=50, seed=1)
    >>> sv.volatility.shape
    (119, 2)

    References
    ----------
    [@litterman1986forecasting], [@george2008bayesian]
    """
    from .var import _consecutive_rows

    # as sp.var: rows with a missing value at the start or the end are
    # trimmed, one inside the sample is refused (it would join the rows on
    # either side of the gap as if they were consecutive)
    frame = _consecutive_rows(data, "bvar")
    Y_raw = frame.to_numpy(dtype=float)
    var_names = list(frame.columns)
    T, K = Y_raw.shape

    # Build VAR design: Y = X B + E
    Y = Y_raw[lags:]  # (T-p, K)
    n = Y.shape[0]
    X_parts = []
    for lag in range(1, lags + 1):
        X_parts.append(Y_raw[lags - lag : T - lag])
    X = np.column_stack(X_parts + [np.ones(n)])  # (n, K*p + 1)
    m = X.shape[1]

    if sigma not in ("ar", "var"):
        raise MethodIncompatibility("sigma must be 'ar' or 'var'")
    prior = str(prior).lower().replace("_", "-")
    if prior not in ("minnesota", "conjugate", "normal-wishart", "ssvs"):
        raise MethodIncompatibility(
            "bvar: prior must be 'minnesota', 'conjugate', 'normal-wishart' or "
            "'ssvs'.",
            recovery_hint="Use prior='minnesota' (Sigma fixed), 'conjugate' "
            "(closed form), 'normal-wishart' or 'ssvs' (Gibbs).",
        )
    if volatility not in ("constant", "sv") or (
        volatility == "sv" and prior == "conjugate"
    ):
        raise MethodIncompatibility(
            f"bvar: volatility={volatility!r} with prior={prior!r} is not "
            "available.",
            recovery_hint="volatility is 'constant' or 'sv'; 'sv' works with "
            "prior='minnesota', 'normal-wishart' and 'ssvs'.",
        )
    if ssvs_covariance and prior != "ssvs":
        raise MethodIncompatibility(
            "bvar: ssvs_covariance needs prior='ssvs'.",
            recovery_hint="Pass prior='ssvs' or drop ssvs_covariance.",
        )
    if prior != "ssvs" and (ssvs_prob != 0.5 or tuple(ssvs_scales) != (0.1, 10.0)):
        raise MethodIncompatibility(
            "bvar: ssvs_scales and ssvs_prob belong to prior='ssvs'.",
            recovery_hint="Pass prior='ssvs' or drop them.",
        )
    if volatility == "constant" and volatility_prior is not None:
        raise MethodIncompatibility(
            "bvar: volatility_prior needs volatility='sv'.",
            recovery_hint="Add volatility='sv' or drop volatility_prior.",
        )
    if prior_mean is None:
        prior_mean = 0.0 if prior == "ssvs" else 1.0
    if prior == "minnesota" and (
        coef_prior_var is not None or sigma_df is not None or sigma_scale is not None
    ):
        raise MethodIncompatibility(
            "bvar: coef_prior_var, sigma_df and sigma_scale belong to the "
            "normal-Wishart priors; the Minnesota prior is set by lambda1 "
            "to lambda4 and sigma=.",
            recovery_hint="Pass prior='conjugate' or prior='normal-wishart'.",
        )
    own_mean = _own_lag_means(prior_mean, var_names)

    # Univariate AR(lags) residual variances on the VAR estimation sample
    s2 = np.empty(K)
    for k in range(K):
        Xk = np.column_stack(
            [Y_raw[lags - l_ : T - l_, k] for l_ in range(1, lags + 1)] + [np.ones(n)]
        )
        bk = _lstsq(Xk, Y[:, k], rcond=None)[0]
        ek = Y[:, k] - Xk @ bk
        s2[k] = float(ek @ ek) / n
    if sigma == "ar":
        Sigma0 = np.diag(s2)
    else:
        B_ols = _lstsq(X, Y, rcond=None)[0]
        E_ols = Y - X @ B_ols
        Sigma0 = np.diag(np.diag(E_ols.T @ E_ols) / n)

    # Prior mean / variance, equation by equation (beta = vec(B)); the
    # variance scales s_i^2 are the diagonal of Sigma0.
    s2_ar = s2
    s2 = np.diag(Sigma0).copy()
    b0 = np.zeros((m, K))
    v0 = np.empty((m, K))
    for i in range(K):
        for lag in range(1, lags + 1):
            for j in range(K):
                idx = (lag - 1) * K + j
                if j == i:
                    v0[idx, i] = (lambda1 / lag**lambda3) ** 2
                    if lag == 1:
                        b0[idx, i] = own_mean[i]
                else:
                    v0[idx, i] = (s2[i] / s2[j]) * (
                        lambda1 * lambda2 / lag**lambda3
                    ) ** 2
        v0[m - 1, i] = s2[i] * (lambda1 * lambda4) ** 2

    if prior == "ssvs" or volatility == "sv":
        from ._bvar_ssvs_sv import fit

        _result = fit(
            prior,
            Y,
            X,
            b0,
            v0,
            Sigma0,
            coef_prior_var=coef_prior_var,
            sigma_df=sigma_df,
            sigma_scale=sigma_scale,
            volatility=volatility,
            volatility_prior=volatility_prior,
            ssvs_scales=ssvs_scales,
            ssvs_prob=ssvs_prob,
            ssvs_covariance=bool(ssvs_covariance),
            draws=draws,
            burnin=burnin,
            seed=seed,
            index=frame.index[lags:],
            var_names=var_names,
            lags=lags,
            lambda1=lambda1,
            lambda2=lambda2,
        )
    elif prior != "minnesota":
        from ._bvar_priors import fit_normal_wishart

        _result = fit_normal_wishart(
            prior,
            Y,
            X,
            b0,
            Sigma0,
            coef_prior_var,
            sigma_df,
            sigma_scale,
            draws,
            burnin,
            seed,
            var_names=var_names,
            lags=lags,
            lambda1=lambda1,
            lambda2=lambda2,
        )
    else:
        _result = _minnesota_posterior(
            Y, X, b0, v0, Sigma0, var_names, lags, lambda1, lambda2
        )
    _result.sigma0 = Sigma0
    _result.ar_variances = s2_ar

    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.timeseries.bvar",
            params={
                "lags": lags,
                "lambda1": lambda1,
                "lambda2": lambda2,
                "lambda3": lambda3,
                "lambda4": lambda4,
                "sigma": sigma,
                "prior_mean": prior_mean,
                "prior": prior,
                "volatility": volatility,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
