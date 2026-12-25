"""
Multi-Score RDD (arXiv 2508.15692, 2025).

When eligibility is determined by multiple thresholds applied to
multiple running variables (e.g. SAT-math AND SAT-verbal must each
exceed a cutoff), the boundary is a multi-dimensional manifold.
This module estimates the local average treatment effect on the
boundary curve using a multivariate local linear estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._critical import normal_crit
from ._core import _kernel_fn, _kernel_wls_hc1


@dataclass
class MultiScoreRDResult(ResultProtocolMixin):
    """Multi-score RDD effect on the eligibility boundary.

    Attributes
    ----------
    boundary_effect : float
        Local average treatment effect on the boundary manifold.
    se : float
        Standard error of ``boundary_effect``.
    n_obs : int
        Number of observations used (after dropping missing rows).
    boundary_share : float
        Fraction of observations inside the kernel window.
    bandwidth : float
        Bandwidth applied to the (max-) distance to the boundary.
    alpha : float
        ``ci`` has level ``1 - alpha``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> m = rng.uniform(400, 800, n)
    >>> v = rng.uniform(400, 800, n)
    >>> treat = ((m >= 600) & (v >= 600)).astype(int)
    >>> y = 10.0 + 0.01 * m + 0.01 * v + 5.0 * treat + rng.normal(0, 2, n)
    >>> df = pd.DataFrame({"y": y, "math": m, "verbal": v})
    >>> res = sp.rd_multi_score(
    ...     df, y="y", running_vars=["math", "verbal"], cutoffs=[600.0, 600.0])
    >>> isinstance(res, sp.MultiScoreRDResult)
    True
    >>> res.n_obs
    2000
    >>> bool(res.se >= 0.0)
    True
    """

    boundary_effect: float
    se: float
    n_obs: int
    boundary_share: float
    bandwidth: float
    alpha: float = 0.05

    @property
    def ci(self) -> tuple[float, float]:
        """Normal interval of ``boundary_effect`` at level ``1 - alpha``."""
        half = normal_crit(self.alpha) * self.se
        return self.boundary_effect - half, self.boundary_effect + half

    def summary(self) -> str:
        lo, hi = self.ci
        return (
            "Multi-Score RDD\n"
            "=" * 42 + "\n"
            f"  N           : {self.n_obs}\n"
            f"  Boundary sh : {self.boundary_share:.3f}\n"
            f"  h           : {self.bandwidth:.4f}\n"
            f"  Effect      : {self.boundary_effect:+.4f} (SE {self.se:.4f})\n"
            f"  {100 * (1 - self.alpha):g}% CI      : [{lo:+.4f}, {hi:+.4f}]\n"
        )


def rd_multi_score(
    data: pd.DataFrame,
    y: str,
    running_vars: List[str],
    cutoffs: List[float],
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
) -> MultiScoreRDResult:
    """
    Multi-score RDD: treatment if all running variables exceed cutoffs.

    .. versionchanged:: 1.61.0
       The standard error is the heteroskedasticity-robust (HC1) sandwich of
       the kernel-weighted fit, ``(X'WX)^-1 X'W diag(e^2) W X (X'WX)^-1``
       times ``n/(n-k)`` with ``n`` the rows of positive weight. It equals
       R ``sandwich::vcovHC(type = "HC1")`` on ``lm(weights =)`` and Stata
       ``regress [aw], vce(robust)``. Earlier versions used
       ``sum(w e^2) / (sum(w) - k) * (X'WX)^-1``, which treats kernel
       weights as precision weights and overstated the standard error.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    running_vars : list of str
        Multiple running variables.
    cutoffs : list of float
        One cutoff per running variable (same length).
    bandwidth : float, optional
        Defaults to median IQR across running vars.
    kernel : str
    alpha : float, default 0.05
        The interval of the result has level ``1 - alpha``.

    Returns
    -------
    MultiScoreRDResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> sat_math = rng.uniform(400, 800, n)
    >>> sat_verbal = rng.uniform(400, 800, n)
    >>> treat = ((sat_math >= 600) & (sat_verbal >= 600)).astype(int)
    >>> y = (10.0 + 0.01 * sat_math + 0.01 * sat_verbal
    ...      + 5.0 * treat + rng.normal(0, 2, n))
    >>> df = pd.DataFrame({"y": y, "math": sat_math, "verbal": sat_verbal})
    >>> res = sp.rd_multi_score(
    ...     df, y="y", running_vars=["math", "verbal"],
    ...     cutoffs=[600.0, 600.0])
    >>> res.n_obs
    2000
    >>> isinstance(res.boundary_effect, float)
    True
    >>> print(res.summary())  # doctest: +SKIP
    """
    if len(running_vars) != len(cutoffs):
        raise ValueError(
            f"len(running_vars)={len(running_vars)} != " f"len(cutoffs)={len(cutoffs)}"
        )
    df = data[[y] + list(running_vars)].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(float)
    R = df[list(running_vars)].to_numpy(float) - np.array(cutoffs)
    n = len(df)

    if bandwidth is None:
        bandwidth = float(
            np.median(
                [
                    np.subtract(*np.percentile(R[:, j], [75, 25]))
                    for j in range(R.shape[1])
                ]
            )
        )

    # Signed distance to the treatment boundary: the binding (smallest)
    # centred score. It is non-negative exactly when every running variable
    # has crossed its cutoff, which is the assignment rule documented above.
    #
    # correctness fix (2026-10): this used np.max, which is non-negative as
    # soon as ANY score crosses. Units that crossed one cutoff but not all
    # were coded as treated, and the kernel weighted distance to the wrong
    # frontier. On a design with a 0.8 jump the estimate was 0.14.
    dist = np.min(R, axis=1)
    treat = (dist >= 0).astype(int)
    weights = _kernel_fn(np.abs(dist) / bandwidth, kernel)
    mask = weights > 0
    if mask.sum() < 5:
        raise ValueError(  # pragma: no cover
            f"Bandwidth {bandwidth:.4f} too small — only "
            f"{mask.sum()} obs in window."
        )

    # Local linear design: (1, R1, ..., Rk, treat, treat*R1, ..., treat*Rk).
    Xb = [np.ones(mask.sum())]
    for j in range(R.shape[1]):
        Xb.append(R[mask, j])
    Xb.append(treat[mask])
    for j in range(R.shape[1]):
        Xb.append(R[mask, j] * treat[mask])
    Xd = np.column_stack(Xb)
    try:
        beta, cov = _kernel_wls_hc1(Xd, Y[mask], weights[mask])
        # Treatment coefficient is at index 1 + R.shape[1]
        idx_treat = 1 + R.shape[1]
        effect = float(beta[idx_treat])
        se = float(np.sqrt(max(cov[idx_treat, idx_treat], 0.0)))
    except np.linalg.LinAlgError:  # pragma: no cover
        effect = float("nan")  # pragma: no cover
        se = float("nan")  # pragma: no cover

    return MultiScoreRDResult(
        boundary_effect=effect,
        se=se,
        n_obs=n,
        boundary_share=float(mask.mean()),
        bandwidth=float(bandwidth),
        alpha=float(alpha),
    )
