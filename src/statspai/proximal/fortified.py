"""
``sp.fortified_pci``: the average of proximal 2SLS and OLS.

The function returns

    0.5 * (treatment coefficient of the linear outcome bridge, by 2SLS
           with Z instrumenting W)
  + 0.5 * (treatment coefficient of OLS of Y on (D, Z, X)).

It is not the estimator of Yu, Shi & Tchetgen Tchetgen (2025,
arXiv 2506.13152) [@yu2025fortified]. That paper handles many candidate
treatment proxies of which only some are valid. It solves "fortified"
bridge functions that hold when at least gamma of the K proxies are valid
and builds multiply robust estimating equations on them. None of that is
done here.

The OLS term does not remove unobserved confounding, so under the
confounding proximal methods are for, the average is biased toward the
confounded regression.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..core._bootstrap import bootstrap_se as _bootstrap_se
from ..core.results import CausalResult
from ..exceptions import ConvergenceWarning


def fortified_pci(
    data: pd.DataFrame,
    y: str,
    treat: str,
    proxy_z: List[str],
    proxy_w: List[str],
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
    n_boot: int = 200,
    seed: int = 0,
) -> CausalResult:
    """
    Equal-weight average of proximal 2SLS and OLS on ``(D, Z, X)``.

    This is not the fortified estimator of Yu, Shi & Tchetgen Tchetgen
    (2025), which solves bridge functions that stay valid when some of many
    treatment proxies are invalid and is multiply robust. The function
    averages the 2SLS treatment coefficient of a linear outcome bridge with
    the treatment coefficient of an OLS regression on the treatment, the
    treatment proxies and the covariates.

    The result is not doubly robust. With an unobserved confounder the OLS
    term is biased and the average keeps half of that bias. If 2SLS is right
    at 1.50 and OLS gives 1.80, the function returns 1.65. Use
    :func:`statspai.proximal` for the 2SLS estimate alone.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
    proxy_z : list of str
        Treatment-side proxies (instruments for W).
    proxy_w : list of str
        Outcome-side proxies (endogenous bridge regressors).
    covariates : list of str, optional
    alpha : float
    n_boot : int
        Bootstrap reps for SE.
    seed : int

    Returns
    -------
    CausalResult
        The average of the two coefficients, with a bootstrap standard
        error (row resampling, normal interval).

    Notes
    -----
    If the OLS step fails on the point-estimate sample, the function
    returns the 2SLS estimate alone (``tau_outcome`` is set to ``tau_bridge``); a
    :class:`~statspai.exceptions.ConvergenceWarning` is emitted and
    ``model_info['outcome_augmentation_fallback']`` is set to True
    together with the error type.

    Examples
    --------
    Smoking and lung cancer, with occupation (Z) and secondhand-smoke
    exposure (W) as proxies for an unmeasured confounder ``u``:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> u = rng.normal(size=n)                       # unmeasured confounder
    >>> smoker = (rng.normal(0.6 * u, 1, n) > 0).astype(float)
    >>> occupation = u + rng.normal(0, 1, n)         # treatment-side proxy Z
    >>> shs_exposure = u + rng.normal(0, 1, n)       # outcome-side proxy W
    >>> age = rng.normal(50, 8, n)
    >>> lung_cancer = 0.4 * smoker + 0.8 * u + 0.01 * age + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({
    ...     "lung_cancer": lung_cancer, "smoker": smoker,
    ...     "occupation": occupation, "shs_exposure": shs_exposure, "age": age,
    ... })
    >>> res = sp.fortified_pci(df, y="lung_cancer", treat="smoker",
    ...                        proxy_z=["occupation"], proxy_w=["shs_exposure"],
    ...                        covariates=["age"], n_boot=50, seed=0)
    >>> res.estimand
    'ATE'
    >>> bool(np.isfinite(res.estimate))
    True

    References
    ----------
    Related work, not implemented here: Yu, Shi & Tchetgen Tchetgen (2025).
    Fortified Proximal Causal Inference with Many Invalid Proxies.
    arXiv 2506.13152. [@yu2025fortified]
    """
    cov = list(covariates or [])
    df = (
        data[[y, treat] + list(proxy_z) + list(proxy_w) + cov]
        .dropna()
        .reset_index(drop=True)
    )
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(float)
    Z = df[list(proxy_z)].to_numpy(float)
    W = df[list(proxy_w)].to_numpy(float)
    X = df[cov].to_numpy(float) if cov else np.zeros((len(df), 0))
    n = len(df)

    # Filled by _fortified_estimate on the point-estimate call only
    # (record=True); the bootstrap replicates reuse the closure silently.
    fallback_info: Dict[str, Any] = {"outcome_augmentation_fallback": False}

    def _fortified_estimate(
        Yi: np.ndarray,
        Di: np.ndarray,
        Zi: np.ndarray,
        Wi: np.ndarray,
        Xi: np.ndarray,
        record: bool = False,
    ) -> float:
        # Bridge estimate via 2SLS
        const = np.ones((len(Yi), 1))
        X_exog = np.hstack([const, Di.reshape(-1, 1), Xi])
        instruments = np.hstack([X_exog, Zi])
        regressors = np.hstack([X_exog, Wi])
        try:
            ZZ_inv = np.linalg.pinv(instruments.T @ instruments)
            Pi = ZZ_inv @ instruments.T @ regressors
            X_hat = instruments @ Pi
            beta_bridge = np.linalg.pinv(X_hat.T @ X_hat) @ X_hat.T @ Yi
            tau_bridge = float(beta_bridge[1])  # treatment coefficient
        except np.linalg.LinAlgError:
            tau_bridge = float(np.mean(Yi[Di == 1]) - np.mean(Yi[Di == 0]))
            beta_bridge = None

        # OLS of Y on (D, Z, X): its average contrast is the D coefficient
        try:
            from sklearn.linear_model import LinearRegression

            outcome_X = np.hstack([Di.reshape(-1, 1), Zi, Xi])
            m = LinearRegression().fit(outcome_X, Yi)
            X_d1 = np.hstack([np.ones((len(Yi), 1)), Zi, Xi])
            X_d0 = np.hstack([np.zeros((len(Yi), 1)), Zi, Xi])
            mu1 = m.predict(X_d1)
            mu0 = m.predict(X_d0)
            tau_outcome = float(np.mean(mu1 - mu0))
        except Exception as exc:
            tau_outcome = tau_bridge
            if record:
                warnings.warn(
                    "fortified_pci: the outcome-regression step failed "
                    f"({type(exc).__name__}: {exc}); the estimate "
                    "degraded to the bridge-only (plain 2SLS) estimate.",
                    ConvergenceWarning,
                    stacklevel=3,
                )
                fallback_info["outcome_augmentation_fallback"] = True
                fallback_info["outcome_augmentation_error"] = type(exc).__name__

        # Equal weights, whatever the precision of the two terms
        tau = 0.5 * tau_bridge + 0.5 * tau_outcome
        return tau

    tau = _fortified_estimate(Y, D, Z, W, X, record=True)

    # Bootstrap SE
    rng = np.random.default_rng(seed)
    boot = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boot[b] = _fortified_estimate(Y[idx], D[idx], Z[idx], W[idx], X[idx])
        except Exception:
            pass
    se = _bootstrap_se(boot, label="proximal.fortified")

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci = (tau - z_crit * se, tau + z_crit * se)
    z = tau / se if se > 0 else 0.0
    pvalue = float(2 * stats.norm.sf(abs(z)))

    return CausalResult(
        method="Fortified PCI (mean of the linear-bridge and OLS estimates)",
        estimand="ATE",
        estimate=tau,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        model_info={
            "estimator": "fortified_pci",
            "computes": "0.5 * proximal 2SLS + 0.5 * OLS of y on (treat, Z, X)",
            "reference": (
                "Related work, not implemented: Yu, Shi & Tchetgen Tchetgen "
                "(2025), arXiv 2506.13152"
            ),
            **fallback_info,
        },
        _citation_key="fortified_pci",
    )


CausalResult._CITATIONS["fortified_pci"] = (
    "@article{yu2025fortified,\n"
    "  title={Fortified Proximal Causal Inference with "
    "Many Invalid Proxies},\n"
    "  author={Yu, Myeonghun and Shi, Xu and "
    "Tchetgen Tchetgen, Eric J.},\n"
    "  journal={arXiv preprint arXiv:2506.13152},\n"
    "  year={2025}\n"
    "}"
)
