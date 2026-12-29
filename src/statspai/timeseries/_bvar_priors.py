"""Normal-Wishart priors for ``sp.bvar``: conjugate (closed form) and
independent (Gibbs).

The VAR is the multivariate regression ``Y = X B + U`` with ``X`` the
lagged values and a constant, rows of ``U`` ~ ``N(0, Sigma)``.

* ``prior='conjugate'``: ``B | Sigma ~ MN(B0, V0, Sigma)``,
  ``Sigma ~ IW(nu0, S0)``. The posterior is of the same form and is
  computed exactly by :func:`statspai.mcmc.conjugate_mvreg.mniw_posterior`.
* ``prior='normal-wishart'`` (independent normal-Wishart):
  ``vec(B) ~ N(vec(B0), diag(v0))`` independently of
  ``Sigma ~ IW(nu0, S0)``. Gibbs sampling from the two full conditionals,
  ``vec(B) | Sigma`` normal with precision
  ``diag(1 / v0) + Sigma^-1 (x) X'X`` and ``Sigma | B ~ IW(nu0 + n,
  S0 + E'E)`` -- the sampler of R ``bvartools`` (Koop and Korobilis'
  algorithm), whose ``sigma = list(df, scale)`` are ``nu0`` and the
  diagonal of ``S0``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ..mcmc._core import rinvwishart, rmvnorm_prec

if TYPE_CHECKING:
    from .bvar import BVARResult


def coef_variances(value: Any, m: int, K: int, per_equation: bool) -> np.ndarray:
    """Prior variances of the coefficients as an ``(m, K)`` array.

    A scalar applies to every coefficient, an ``m``-vector to every
    equation; with ``per_equation`` an ``(m, K)`` array is also accepted.
    """
    arr = np.asarray(100.0 if value is None else value, dtype=float)
    out: np.ndarray
    if arr.ndim == 0:
        out = np.full((m, K), float(arr))
    elif arr.ndim == 1 and arr.size == m:
        out = np.repeat(arr[:, None], K, axis=1)
    elif per_equation and arr.shape == (m, K):
        out = arr.copy()
    else:
        shapes = f"a scalar, a {m}-vector" + (
            f" or an ({m}, {K}) array" if per_equation else ""
        )
        raise MethodIncompatibility(
            f"bvar: coef_prior_var must be {shapes} (rows: the lags of each "
            "variable, then the constant)."
            + (
                ""
                if per_equation
                else " The conjugate prior has one variance per regressor, "
                "shared by every equation (B | Sigma ~ MN(B0, V0, Sigma))."
            )
        )
    if not np.all(np.isfinite(out)) or (out <= 0).any():
        raise MethodIncompatibility("bvar: coef_prior_var must be positive.")
    return out


def sigma_prior(
    sigma_df: Optional[float], sigma_scale: Any, Sigma0: np.ndarray
) -> tuple:
    """``(nu0, S0)``; by default ``nu0 = K + 2`` and ``S0 = Sigma0``, so the
    prior mean of ``Sigma`` is ``Sigma0``."""
    K = Sigma0.shape[0]
    nu0 = float(K + 2) if sigma_df is None else float(sigma_df)
    if not nu0 > K - 1:
        raise MethodIncompatibility(
            f"bvar: sigma_df must exceed K - 1 = {K - 1} for a proper "
            "inverse-Wishart prior."
        )
    if sigma_scale is None:
        S0 = np.array(Sigma0, dtype=float)
    else:
        sc = np.asarray(sigma_scale, dtype=float)
        S0 = np.eye(K) * float(sc) if sc.ndim == 0 else 0.5 * (sc + sc.T)
        if S0.shape != (K, K) or np.linalg.eigvalsh(S0).min() <= 0:
            raise MethodIncompatibility(
                f"bvar: sigma_scale must be a positive scalar or a {K} x {K} "
                "positive definite matrix."
            )
    return nu0, S0


def independent_nw_gibbs(
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    v0: np.ndarray,
    nu0: float,
    S0: np.ndarray,
    draws: int,
    burnin: int,
    rng: np.random.Generator,
    start_sigma: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Gibbs sampler of the independent normal-Wishart VAR posterior.

    Parameters
    ----------
    Y : (n, K); X : (n, m); b0, v0 : (m, K) prior means and variances.
    nu0, S0 : inverse-Wishart prior of ``Sigma``.

    Returns
    -------
    dict
        ``coef`` (draws, m, K) and ``sigma`` (draws, K, K).
    """
    n, K = Y.shape
    m = X.shape[1]
    XtX, XtY = X.T @ X, X.T @ Y
    prior_prec = 1.0 / v0.ravel(order="F")
    prior_rhs = b0.ravel(order="F") * prior_prec
    if start_sigma is None:
        B_ols = _lstsq(X, Y, rcond=None)[0]
        E = Y - X @ B_ols
        start_sigma = E.T @ E / n
    Sigma = np.array(start_sigma, dtype=float)
    out_b = np.empty((draws, m, K))
    out_s = np.empty((draws, K, K))
    for it in range(burnin + draws):
        Sinv = np.linalg.inv(Sigma)
        prec = np.diag(prior_prec) + np.kron(Sinv, XtX)
        rhs = prior_rhs + (XtY @ Sinv).ravel(order="F")
        beta, _ = rmvnorm_prec(rng, rhs, prec)
        B = beta.reshape((m, K), order="F")
        E = Y - X @ B
        Sigma = rinvwishart(rng, nu0 + n, S0 + E.T @ E)
        if it >= burnin:
            out_b[it - burnin] = B
            out_s[it - burnin] = Sigma
    return {"coef": out_b, "sigma": out_s}


def fit_normal_wishart(
    prior: str,
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    Sigma0: np.ndarray,
    coef_prior_var: Any,
    sigma_df: Optional[float],
    sigma_scale: Any,
    draws: int,
    burnin: int,
    seed: Any,
    *,
    var_names: list,
    lags: int,
    lambda1: float,
    lambda2: float,
) -> "BVARResult":
    """The ``BVARResult`` of ``sp.bvar(prior='conjugate' | 'normal-wishart')``."""
    from ..mcmc.conjugate_mvreg import mniw_moments, mniw_posterior
    from .bvar import BVARResult

    n, K = Y.shape
    m = X.shape[1]
    nu0, S0 = sigma_prior(sigma_df, sigma_scale, Sigma0)
    common = dict(var_names=var_names, lags=lags, n=n, lambda1=lambda1, lambda2=lambda2)
    if prior == "conjugate":
        V0 = np.diag(coef_variances(coef_prior_var, m, K, per_equation=False)[:, 0])
        post = mniw_posterior(Y, X, b0, V0, nu0, S0)
        mom = mniw_moments(post, K)
        B = post["Bn"]
        res = BVARResult(
            coef=B,
            sigma=mom["sigma_mean"],
            fitted=X @ B,
            residuals=Y - X @ B,
            coef_sd=mom["b_sd"],
            prior="conjugate",
            log_marginal_likelihood=post["log_ml"],
            t_df=float(mom["t_df"]),
            **common,
        )
        res.posterior = {  # type: ignore[attr-defined]
            k: v for k, v in post.items() if k != "log_ml"
        }
        res.prior_params = {  # type: ignore[attr-defined]
            "B0": b0,
            "V0": V0,
            "nu0": nu0,
            "S0": S0,
        }
        return res
    if int(draws) < 2 or int(burnin) < 0:
        raise MethodIncompatibility("bvar: draws must be >= 2 and burnin >= 0.")
    v0 = coef_variances(coef_prior_var, m, K, per_equation=True)
    rng = np.random.default_rng(seed)
    out = independent_nw_gibbs(Y, X, b0, v0, nu0, S0, int(draws), int(burnin), rng)
    B = out["coef"].mean(axis=0)
    res = BVARResult(
        coef=B,
        sigma=out["sigma"].mean(axis=0),
        fitted=X @ B,
        residuals=Y - X @ B,
        coef_sd=out["coef"].std(axis=0, ddof=1),
        prior="normal-wishart",
        coef_draws=out["coef"],
        sigma_draws=out["sigma"],
        **common,
    )
    res.prior_params = {  # type: ignore[attr-defined]
        "B0": b0,
        "v0": v0,
        "nu0": nu0,
        "S0": S0,
    }
    return res
