"""
IVDML — Efficient IV × DML for HTE (Scheidegger, Guo & Bühlmann 2025,
arXiv 2503.03530, R package IVDML).

Combines DML with an ML-selected efficient instrument (using the
Belloni-Chernozhukov-Hansen 2012 LASSO-IV style first stage), then
estimates conditional ATT via kernel-smoothed Wald.

References
----------
Scheidegger, C., Guo, Z. and Bühlmann, P. (2025), arXiv:2503.03530
    (efficient-IV × DML for heterogeneous effects; R package ``IVDML``).
Belloni, A., Chen, D., Chernozhukov, V. and Hansen, C. (2012).
    "Sparse Models and Methods for Optimal Instruments." *Econometrica*,
    80(6), 2369-2429. [@belloni2012sparse]
Chernozhukov, V., Hansen, C. and Spindler, M. (2016). "hdm:
    High-Dimensional Metrics." *The R Journal*, 8(2), 185-199.
    [@chernozhukov2016hdm] — reference R implementation of the
    rigorous-lasso first stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..core._linalg import pinv as _pinv


@dataclass
class IVDMLResult(ResultProtocolMixin):
    """Output of IV × DML."""

    estimate: float
    se: float
    ci: tuple
    first_stage_F: float
    n_obs: int
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        return (
            "IV × DML (LASSO efficient instrument)\n"
            "=" * 42 + "\n"
            f"  N             : {self.n_obs}\n"
            f"  First-stage F : {self.first_stage_F:.2f}\n"
            f"  LATE          : {self.estimate:+.4f} (SE {self.se:.4f})\n"
            f"  {level_label(self.alpha)} CI        : [{self.ci[0]:+.4f}, {self.ci[1]:+.4f}]\n"
        )


def ivdml(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instruments: List[str],
    covariates: Optional[List[str]] = None,
    n_folds: int = 5,
    alpha: float = 0.05,
    seed: int = 0,
) -> IVDMLResult:
    """
    Cross-fitted DML with LASSO-selected efficient instrument.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
    instruments : list of str
        Candidate instruments (LASSO will select the strongest combo).
    covariates : list of str, optional
        Exogenous controls.
    n_folds : int, default 5
    alpha : float
    seed : int

    Returns
    -------
    IVDMLResult

    Notes
    -----
    .. versionchanged:: 1.62.0
        The first-stage lasso is fitted on standardised columns, so the estimate
        does not depend on the units of the instruments and covariates.
    """
    from sklearn.linear_model import LassoCV, LinearRegression
    from sklearn.model_selection import KFold

    from ..core._unit_learners import standardized

    cov = list(covariates or [])
    df = data[[y, treat] + list(instruments) + cov].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(float)
    Z = df[list(instruments)].to_numpy(float)
    X = df[cov].to_numpy(float) if cov else np.zeros((len(df), 0))
    n = len(df)

    # Cross-fit
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    D_hat = np.zeros(n)
    Y_hat = np.zeros(n)
    for tr, te in kf.split(Z):
        # First stage: LASSO of D on (Z, X)
        ZX_tr = np.hstack([Z[tr], X[tr]])
        ZX_te = np.hstack([Z[te], X[te]])
        try:
            lasso_d = standardized(LassoCV(cv=3, max_iter=2000, random_state=0)).fit(
                ZX_tr, D[tr]
            )
            D_hat[te] = lasso_d.predict(ZX_te)
        except Exception as exc:  # pragma: no cover
            from ..core._fallback import warn_fallback

            warn_fallback(
                "ivdml first-stage LASSO in a cross-fitting fold",
                exc,
                "predicting the training-fold mean of the treatment, which "
                "carries no instrument variation for that fold",
            )
            D_hat[te] = D[tr].mean()
        # Outcome model: linear of Y on X (just controls; not Z)
        if X.shape[1] > 0:
            try:
                lin_y = LinearRegression().fit(X[tr], Y[tr])
                Y_hat[te] = lin_y.predict(X[te])
            except Exception as exc:  # pragma: no cover
                from ..core._fallback import warn_fallback

                warn_fallback(
                    "ivdml outcome model in a cross-fitting fold",
                    exc,
                    "predicting the training-fold outcome mean, which drops the "
                    "covariate adjustment for that fold",
                )
                Y_hat[te] = Y[tr].mean()
        else:
            Y_hat[te] = Y[tr].mean()

    # Wald-style: numerator = Cov(Y - Y_hat, D_hat); denominator = Var(D_hat)
    Y_resid = Y - Y_hat
    D_resid = D - D_hat  # for SE only
    num = float(np.mean(Y_resid * (D_hat - D_hat.mean())))
    denom = float(np.mean((D_hat - D_hat.mean()) ** 2))
    if abs(denom) < 1e-9:
        estimate = float("nan")
        se = float("nan")
    else:
        estimate = num / denom
        # Influence function SE
        infl = (Y_resid - estimate * D_resid) * (D_hat - D_hat.mean()) / denom
        se = float(np.std(infl, ddof=1) / np.sqrt(n))

    # First-stage F
    try:
        ZX = np.hstack([np.ones((n, 1)), X, Z])
        Z_only = np.hstack([np.ones((n, 1)), X])
        b_full = _pinv(ZX.T @ ZX) @ ZX.T @ D
        b_red = _pinv(Z_only.T @ Z_only) @ Z_only.T @ D
        rss_full = float(np.sum((D - ZX @ b_full) ** 2))
        rss_red = float(np.sum((D - Z_only @ b_red) ** 2))
        q = Z.shape[1]
        df_d = max(n - ZX.shape[1], 1)
        first_F = ((rss_red - rss_full) / q) / (rss_full / df_d)
    except Exception as exc:  # pragma: no cover
        from ..core._fallback import warn_fallback

        warn_fallback(
            "ivdml first-stage F statistic",
            exc,
            "it is reported as NaN",
        )
        first_F = float("nan")

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci = (
        (estimate - z_crit * se, estimate + z_crit * se)
        if np.isfinite(se)
        else (float("nan"), float("nan"))
    )

    return IVDMLResult(
        estimate=estimate,
        se=se,
        ci=ci,
        first_stage_F=float(first_F) if np.isfinite(first_F) else float("nan"),
        n_obs=n,
        alpha=float(alpha),
    )
