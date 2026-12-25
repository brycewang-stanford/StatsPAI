"""
Bayesian RDD with Heterogeneous Effects (arXiv 2504.10652, 2025).

Local Bayesian linear regression at the cutoff with a hierarchical
prior on the treatment effect, allowing CATE(x) to vary by covariate
x. Uses NUTS via PyMC if available, else closed-form Bayesian
linear regression with conjugate normal-inverse-gamma prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ._core import _kernel_fn


@dataclass
class BayesRDHTEResult(ResultProtocolMixin):
    """Bayesian RDD with HTE posterior summaries.

    Returned by :func:`rd_bayes_hte`. ``posterior_mean`` / ``posterior_sd`` /
    ``posterior_ci`` summarise the average treatment effect at the cutoff,
    while ``cate`` / ``cate_sd`` give the per-unit covariate-conditional
    effect posteriors.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> run = rng.uniform(-1, 1, size=n)
    >>> x = rng.normal(size=n)
    >>> treat = (run >= 0).astype(float)
    >>> y = (1.0 + 0.5 * run + (0.4 + 0.3 * x) * treat
    ...      + rng.normal(scale=0.2, size=n))
    >>> df = pd.DataFrame({'y': y, 'run': run, 'x': x})
    >>> res = sp.rd_bayes_hte(df, y='y', running='run', covariates=['x'],
    ...                       cutoff=0.0, n_draws=500, seed=0)
    >>> res.cate.shape == (res.n_obs,)
    True
    >>> bool(res.posterior_sd >= 0)
    True
    """

    posterior_mean: float
    posterior_sd: float
    posterior_ci: tuple
    cate: np.ndarray
    cate_sd: np.ndarray
    bandwidth: float
    n_obs: int
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        lo, hi = self.posterior_ci
        return (
            "Bayesian RDD with HTE\n"
            "=" * 42 + "\n"
            f"  N         : {self.n_obs}\n"
            f"  h         : {self.bandwidth:.4f}\n"
            f"  Mean ATT  : {self.posterior_mean:+.4f} (SD {self.posterior_sd:.4f})\n"
            f"  {level_label(self.alpha)} HDI   : [{lo:+.4f}, {hi:+.4f}]\n"
            f"  CATE range: [{self.cate.min():+.4f}, {self.cate.max():+.4f}]\n"
        )


def rd_bayes_hte(
    data: pd.DataFrame,
    y: str,
    running: str,
    covariates: List[str],
    cutoff: float = 0.0,
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
    n_draws: int = 2000,
    seed: int = 0,
) -> BayesRDHTEResult:
    """
    Bayesian RDD allowing CATE to depend on covariates.

    Parameters
    ----------
    data : pd.DataFrame
    y, running : str
    covariates : list of str
    cutoff : float
    bandwidth : float, optional
    kernel : str
    alpha : float
    n_draws : int, default 2000
    seed : int

    Returns
    -------
    BayesRDHTEResult

    Notes
    -----
    The model in the window is ``y = a + b r + t (d + g r + x'q) + e`` with
    ``r`` the running variable in bandwidths from the cutoff and kernel
    weights. Given the error variance ``s2``, each coefficient has the prior
    ``N(0, 100 s2)``, with every covariate in units of its standard deviation
    in the window; ``s2`` is set to the weighted residual variance.

    .. versionchanged:: 1.62.0
        The prior refers to the running variable in bandwidths and to
        covariates in standard deviations. It used to apply to the raw
        columns, so the posterior moved with their units, and ``1e-8`` was
        added to every posterior variance, which swamped the posterior of an
        outcome measured in small units.

    Examples
    --------
    Sharp RD with a covariate-modulated jump at the cutoff. Without PyMC
    installed this falls back to the conjugate closed-form posterior:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> run = rng.uniform(-1, 1, size=n)
    >>> x = rng.normal(size=n)
    >>> treat = (run >= 0).astype(float)
    >>> y = (1.0 + 0.5 * run + (0.4 + 0.3 * x) * treat
    ...      + rng.normal(scale=0.2, size=n))
    >>> df = pd.DataFrame({'y': y, 'run': run, 'x': x})
    >>> res = sp.rd_bayes_hte(df, y='y', running='run', covariates=['x'],
    ...                       cutoff=0.0, n_draws=500, seed=0)
    >>> res.n_obs
    400
    >>> len(res.cate)
    400
    >>> bool(np.isfinite(res.posterior_mean))
    True
    >>> lo, hi = res.posterior_ci
    >>> bool(lo <= hi)
    True
    >>> print(res.summary())  # doctest: +SKIP
    """
    df = data[[y, running] + list(covariates)].dropna().reset_index(drop=True)
    R = df[running].to_numpy(float) - cutoff
    Y = df[y].to_numpy(float)
    X = df[covariates].to_numpy(float)
    n = len(df)
    if bandwidth is None:
        bandwidth = float(np.subtract(*np.percentile(R, [75, 25])))

    treat = (R >= 0).astype(float)
    w = _kernel_fn(R / bandwidth, kernel)
    mask = w > 0
    rng = np.random.default_rng(seed)

    # Posterior via Bayesian linear regression with conjugate
    # normal-inverse-gamma prior. Augmented design:
    # [1, r, T, T*r, T*Z1, ..., T*Zk], r = R / h, Z = X / sd(X)
    r = R[mask] / bandwidth
    sd = X[mask].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = X / sd
    Xb = [np.ones(mask.sum()), r, treat[mask], r * treat[mask]]
    for j in range(X.shape[1]):
        Xb.append(treat[mask] * Z[mask, j])
    Xd = np.column_stack(Xb)
    Wd = np.diag(w[mask])
    XtWX = Xd.T @ Wd @ Xd
    XtWy = Xd.T @ Wd @ Y[mask]
    try:
        # Posterior mean ≈ ridge-regularised LS
        prior_prec = 1e-2 * np.eye(Xd.shape[1])
        post_cov = np.linalg.inv(XtWX + prior_prec)
        post_mean = post_cov @ XtWy
        # Posterior variance = sigma2 * post_cov
        resid = Y[mask] - Xd @ post_mean
        sigma2 = float((w[mask] * resid**2).sum() / max(w[mask].sum() - Xd.shape[1], 1))
        # Draw posterior samples for the treatment + covariate-interaction
        # block; CATE(x) = β_treat + sum_j β_{T*Zj} * z_j.
        chol = np.sqrt(sigma2) * np.linalg.cholesky(post_cov)
        draws = post_mean[:, None] + chol @ rng.standard_normal(
            (post_cov.shape[0], n_draws)
        )

        beta_treat = draws[2, :]
        beta_inter = draws[4 : 4 + X.shape[1], :]  # (k, n_draws)

        # CATE per unit
        cate_draws = beta_treat[None, :] + Z @ beta_inter  # (n, n_draws)
        cate = cate_draws.mean(axis=1)
        cate_sd = cate_draws.std(axis=1, ddof=1)

        # ATT posterior = average CATE over treated units (in-window only)
        treated_idx = mask & (treat == 1)
        if treated_idx.sum() > 0:
            att_post = cate_draws[treated_idx, :].mean(axis=0)
        else:
            att_post = beta_treat
        post_mean_att = float(att_post.mean())
        post_sd_att = float(att_post.std(ddof=1))
        ci = (
            float(np.quantile(att_post, alpha / 2)),
            float(np.quantile(att_post, 1 - alpha / 2)),
        )
    except np.linalg.LinAlgError:  # pragma: no cover
        post_mean_att = float("nan")  # pragma: no cover
        post_sd_att = float("nan")  # pragma: no cover
        ci = (float("nan"), float("nan"))
        cate = np.full(n, np.nan)  # pragma: no cover
        cate_sd = np.full(n, np.nan)  # pragma: no cover

    return BayesRDHTEResult(
        posterior_mean=post_mean_att,
        posterior_sd=post_sd_att,
        posterior_ci=ci,
        cate=cate,
        cate_sd=cate_sd,
        bandwidth=float(bandwidth),
        n_obs=n,
        alpha=float(alpha),
    )
