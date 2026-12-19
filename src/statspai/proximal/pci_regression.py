"""
Regression-based proximal causal inference with an IPW residual term.

Identification
--------------
Proximal causal inference identifies treatment effects in the presence
of an *unmeasured* confounder :math:`U` using two proxies:

* :math:`Z` — a *treatment* proxy (Z ⊥ Y | D, U, X)
* :math:`W` — an *outcome* proxy (W ⊥ D | U, X)

Estimator
---------
With a linear outcome bridge the effect comes from two regressions
(proximal two-stage least squares, Tchetgen Tchetgen et al. 2024). This
module adds a weighted residual term to them:

1. Fit the outcome bridge :math:`h(W, D, X) = \\alpha_0 + \\alpha_D D + \\alpha_W W + \\alpha_X X`
   via IV with :math:`Z` instrumenting for :math:`W`.
2. Fit a logistic propensity :math:`\\pi(Z, X) = P(D = 1 \\mid Z, X)`.
3. Combine them as

.. math::

   \\hat\\psi = E_n[\\,(h(W, 1, X) - h(W, 0, X))
                  + (D / \\pi - (1 - D) / (1 - \\pi)) (Y - h(W, D, X))\\,].

This has the form of the proximal doubly robust estimator of Cui et al.
(2024) but is not that estimator. Their weight is a treatment confounding
bridge :math:`q(Z, D, X)`, the solution of
:math:`E[q(Z, d, X) \\mid W, D = d, X] = 1 / P(D = d \\mid W, X)`. The
weight here is an ordinary inverse propensity score given
:math:`(Z, X)`, which does not solve that equation.

The estimate is therefore consistent when the linear outcome bridge is
right. A correct propensity does not protect it when the bridge is wrong.

The standard error is the sample standard deviation of the terms above
over :math:`\\sqrt{n}`. It ignores that the bridge was estimated, and it
is too small by about 6% to 11% in simulations with a correct bridge.

References
----------
Tchetgen Tchetgen, E. J., Ying, A., Cui, Y., Shi, X., & Miao, W. (2024).
"An introduction to proximal causal inference." *arXiv*:2009.10982. [@tchetgentchetgen2024introduction]

Cui, Y., Pu, H., Shi, X., Miao, W. & Tchetgen Tchetgen, E. (2024).
"Semiparametric proximal causal inference." *JASA*, 119(547), 1348-1359. [@cui2024semiparametric]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .._input_validation import clean_frame
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning

# sklearn is imported lazily inside the functions that need it so that
# ``import statspai`` doesn't pull ~245 sklearn submodules through this
# file when the user never touches proximal_regression.


@dataclass
class ProximalRegResult(ResultProtocolMixin):
    """Result of the regression-based proximal causal inference estimator.

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> U = rng.normal(size=n)
    >>> D = (0.5 * U + rng.normal(size=n) > 0).astype(int)
    >>> df = pd.DataFrame({
    ...     "Y": 1.5 * D + 1.0 * U + rng.normal(size=n),
    ...     "D": D,
    ...     "Z": 0.7 * U + rng.normal(size=n) * 0.5,
    ...     "W": 0.7 * U + rng.normal(size=n) * 0.5,
    ... })
    >>> res = sp.proximal_regression(df, y="Y", treat="D", z_proxy="Z",
    ...                              w_proxy="W")
    >>> ate = float(res.ate)
    """

    _citation_keys = ("tchetgentchetgen2024introduction", "cui2024semiparametric")

    ate: float
    se: float
    ci: tuple
    pvalue: float
    bridge_coefs: Dict[str, float]
    propensity_coefs: Dict[str, float]
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:  # pragma: no cover
        lo, hi = self.ci
        return (
            "Regression-based Proximal Causal Inference\n"
            "------------------------------------------\n"
            f"  N     : {self.n_obs}\n"
            f"  ATE   : {self.ate:.4f}  (SE={self.se:.4f})\n"
            f"  CI    : [{lo:.4f}, {hi:.4f}]\n"
            f"  p     : {self.pvalue:.4f}\n"
            f"  bridge coefs     : {self.bridge_coefs}\n"
            f"  propensity coefs : {self.propensity_coefs}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"ProximalRegResult(ATE={self.ate:.4f})"


def proximal_regression(
    data: pd.DataFrame,
    y: str,
    treat: str,
    z_proxy: str,
    w_proxy: str,
    covariates: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    propensity_bounds: tuple = (0.02, 0.98),
) -> ProximalRegResult:
    """
    Linear-bridge proximal estimate of the ATE plus an IPW residual term.

    This is not a doubly robust proximal estimator. Cui et al. (2024) weight
    the bridge residual by a treatment confounding bridge. This function
    weights it by an inverse propensity score ``P(D = 1 | Z, X)``. The
    estimate is consistent when the linear outcome bridge is right and has
    no protection when it is wrong.

    The standard error treats the fitted bridge as known. In simulations
    with a correct bridge it was 6% to 11% below the sampling standard
    deviation, and the nominal 95% interval covered about 93%.
    :func:`statspai.proximal` gives two-stage least squares with standard
    errors that account for the first stage.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome column.
    treat : str
        Binary treatment column.
    z_proxy : str
        Treatment-inducing confounding proxy Z.
    w_proxy : str
        Outcome-inducing confounding proxy W.
    covariates : sequence of str, optional
        Measured covariates X.
    alpha : float, default 0.05
    propensity_bounds : (float, float)
        The propensity score is clipped to this range.

    Returns
    -------
    ProximalRegResult
        ``ate``, ``se``, ``ci``, ``pvalue``, the bridge coefficients
        (``bridge_coefs``, equal to proximal two-stage least squares) and
        the logit coefficients (``propensity_coefs``).

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> U = rng.normal(size=n)
    >>> D = (0.5 * U + rng.normal(size=n) > 0).astype(int)
    >>> df = pd.DataFrame({
    ...     "Y": 1.5 * D + 1.0 * U + rng.normal(size=n),
    ...     "D": D,
    ...     "X": rng.normal(size=n),
    ...     "Z": 0.7 * U + rng.normal(size=n) * 0.5,
    ...     "W": 0.7 * U + rng.normal(size=n) * 0.5,
    ... })
    >>> res = sp.proximal_regression(df, y="Y", treat="D", z_proxy="Z",
    ...                              w_proxy="W", covariates=["X"])
    >>> ate = float(res.ate)

    Notes
    -----
    If the logistic regression fails, the propensity is set to the constant
    marginal :math:`P(D=1)` and a
    :class:`~statspai.exceptions.ConvergenceWarning` is emitted with
    ``detail['propensity_fallback']`` set to True.
    """
    X_cols = list(covariates or [])
    df = clean_frame(
        data,
        [y, treat, z_proxy, w_proxy] + X_cols,
        function="proximal_regression",
        n_params=3 + len(X_cols),  # intercept + D + W/Z + covariates (per stage)
    )
    n = len(df)

    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=float)
    Zp = df[z_proxy].to_numpy(dtype=float)
    Wp = df[w_proxy].to_numpy(dtype=float)
    Xc = df[X_cols].to_numpy(dtype=float) if X_cols else np.zeros((n, 0))
    if not np.isin(np.unique(D), (0.0, 1.0)).all():
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            "proximal_regression: the treatment must be 0/1; the estimator "
            f"contrasts D=1 with D=0 and weights by P(D=1 | Z, X). {treat!r} "
            f"has {len(np.unique(D))} distinct values.",
            recovery_hint=(
                "For a continuous treatment use sp.proximal, which estimates "
                "the coefficient of the linear outcome bridge."
            ),
        )

    # --- Outcome bridge via 2SLS: Y on (D, W, X) using (D, Z, X) ---
    # First stage: W ~ D, Z, X
    stage1_design = np.column_stack([np.ones(n), D, Zp, Xc])
    beta_fs = np.linalg.lstsq(stage1_design, Wp, rcond=None)[0]
    W_hat = stage1_design @ beta_fs

    # Second stage: Y ~ D, W_hat, X
    stage2_design = np.column_stack([np.ones(n), D, W_hat, Xc])
    beta_ss = np.linalg.lstsq(stage2_design, Y, rcond=None)[0]
    intercept = float(beta_ss[0])
    alpha_D = float(beta_ss[1])
    alpha_W = float(beta_ss[2])
    alpha_X = beta_ss[3:].tolist()

    # Predicted h(W, d, X) under counterfactual d = 0/1
    h_obs = intercept + alpha_D * D + alpha_W * Wp + Xc @ np.array(alpha_X)
    h1 = intercept + alpha_D * 1.0 + alpha_W * Wp + Xc @ np.array(alpha_X)
    h0 = intercept + alpha_D * 0.0 + alpha_W * Wp + Xc @ np.array(alpha_X)

    # --- Logistic propensity P(D=1 | Z, X); not a treatment bridge ---
    prop_design = np.column_stack([Zp, Xc])
    propensity_fallback = False
    lr = None
    try:
        from ..core._sklearn_compat import logistic_regression

        lr = logistic_regression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(prop_design, D.astype(int))
        pi_hat = lr.predict_proba(prop_design)[:, 1]
    except Exception as exc:
        pi_hat = np.full(n, float(D.mean()))
        propensity_fallback = True
        warnings.warn(
            "proximal_regression: the propensity logistic regression "
            f"failed ({type(exc).__name__}: {exc}); propensity set to the "
            "constant marginal P(D=1) in the weighted residual term.",
            ConvergenceWarning,
            stacklevel=2,
        )
    pi_hat = np.clip(pi_hat, *propensity_bounds)

    # AIPW form with the bridge in place of the outcome regression:
    dr = (h1 - h0) + (D / pi_hat - (1 - D) / (1 - pi_hat)) * (Y - h_obs)

    ate = float(np.mean(dr))
    se = float(np.std(dr, ddof=1) / np.sqrt(n))
    z_stat = ate / se if se > 0 else 0.0
    pval = float(2 * stats.norm.sf(abs(z_stat)))
    crit = float(stats.norm.ppf(1 - alpha / 2))
    ci = (ate - crit * se, ate + crit * se)

    bridge_coefs = {"intercept": intercept, "D": alpha_D, "W": alpha_W}
    for name, c in zip(X_cols, alpha_X):
        bridge_coefs[name] = float(c)

    # ``lr`` is None when the logistic fit fell back above; guard so the
    # graceful-degradation path the docstring promises cannot itself raise
    # a NameError when sklearn is absent.
    prop_dict = {}
    if lr is not None and hasattr(lr, "intercept_"):
        prop_dict["intercept"] = float(lr.intercept_[0])
    if lr is not None and hasattr(lr, "coef_"):
        names = ["Z"] + X_cols
        for name, c in zip(names, lr.coef_[0]):
            prop_dict[name] = float(c)

    return ProximalRegResult(
        ate=ate,
        se=se,
        ci=ci,
        pvalue=pval,
        bridge_coefs=bridge_coefs,
        propensity_coefs=prop_dict,
        n_obs=n,
        detail={
            "pi_range": (float(pi_hat.min()), float(pi_hat.max())),
            "propensity_fallback": propensity_fallback,
        },
    )


__all__ = ["proximal_regression", "ProximalRegResult"]
