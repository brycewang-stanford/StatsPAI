"""
Two local-linear discontinuities for RD designs with spillovers.

Standard RDD assumes SUTVA. When units are connected through a
network, treatment of unit i can affect outcome of unit j. This module
runs two separate one-dimensional sharp local-linear regressions: one
at the cutoff of the unit's own running variable (direct effect) and
one at the cutoff of a neighbour-score column the caller supplies
(spillover effect).

It is motivated by, but does not implement, the estimator of Dal
Torrione, Arduini and Forastiere (2024, arXiv 2410.02727), which
builds effective-treatment boundaries from a network and an exposure
mapping and estimates effects on those boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ._core import _kernel_fn, _kernel_wls_hc1


@dataclass
class RDInterferenceResult(ResultProtocolMixin):
    """Jumps of the outcome at two cutoffs, own score and neighbour score.

    Returned by :func:`rd_interference`. ``direct_effect`` is the jump at
    the cutoff of the own score and ``spillover_effect`` the jump at the
    cutoff of the neighbour score, each from its own local-linear fit with
    an HC1 standard error.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> r = rng.uniform(-1, 1, size=n)
    >>> rn = rng.uniform(-1, 1, size=n)
    >>> y = (0.5 * (r >= 0) + 0.3 * (rn >= 0)
    ...      + 0.2 * r + 0.1 * rn + rng.normal(scale=0.3, size=n))
    >>> df = pd.DataFrame({"y": y, "run": r, "nbr_run": rn})
    >>> res = sp.rd_interference(df, y="y", running="run",
    ...                          neighbour_running="nbr_run")
    >>> isinstance(res, sp.RDInterferenceResult)
    True
    >>> isinstance(res.summary(), str)
    True
    """

    direct_effect: float
    direct_se: float
    spillover_effect: float
    spillover_se: float
    n_obs: int
    bandwidth: float

    def summary(self) -> str:
        z_crit = 1.96
        return (
            "Own and neighbour-score discontinuities (two local-linear fits)\n"
            "=" * 42 + "\n"
            f"  N = {self.n_obs},  h = {self.bandwidth:.4f}\n"
            f"  Direct    : {self.direct_effect:+.4f} (SE {self.direct_se:.4f})\n"
            "             95% CI "
            f"[{self.direct_effect - z_crit * self.direct_se:+.4f}, "
            f"{self.direct_effect + z_crit * self.direct_se:+.4f}]\n"
            f"  Spillover : {self.spillover_effect:+.4f} (SE {self.spillover_se:.4f})\n"
            "             95% CI "
            f"[{self.spillover_effect - z_crit * self.spillover_se:+.4f}, "
            f"{self.spillover_effect + z_crit * self.spillover_se:+.4f}]\n"
        )


def rd_interference(
    data: pd.DataFrame,
    y: str,
    running: str,
    neighbour_running: str,
    cutoff: float = 0.0,
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
) -> RDInterferenceResult:
    """
    Direct and spillover discontinuities from two local-linear fits.

    The direct effect is the jump in ``y`` at the cutoff of ``running``;
    the spillover effect is the jump in ``y`` at the cutoff of
    ``neighbour_running``. Each comes from its own kernel-weighted
    regression of ``y`` on (1, score, treated, treated x score) inside
    the bandwidth; neither fit conditions on the other score. This is a
    simple reduced form, not the boundary estimator of Dal Torrione,
    Arduini and Forastiere (2024), whose effects are defined on
    effective-treatment boundaries built from a network and an exposure
    mapping.

    .. versionchanged:: 1.61.0
       Standard errors are the heteroskedasticity-robust (HC1) sandwich of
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
    running : str
        Own running variable.
    neighbour_running : str
        Average running variable across neighbours (precomputed).
    cutoff : float, default 0.0
    bandwidth : float, optional
        Defaults to IQR of own running variable.
    kernel : str, default 'triangular'
    alpha : float

    Returns
    -------
    RDInterferenceResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> r = rng.uniform(-1, 1, size=n)    # own running variable
    >>> rn = rng.uniform(-1, 1, size=n)   # avg neighbour running variable
    >>> y = (0.5 * (r >= 0) + 0.3 * (rn >= 0)
    ...      + 0.2 * r + 0.1 * rn + rng.normal(scale=0.3, size=n))
    >>> df = pd.DataFrame({"y": y, "run": r, "nbr_run": rn})
    >>> res = sp.rd_interference(df, y="y", running="run",
    ...                          neighbour_running="nbr_run")
    >>> type(res).__name__
    'RDInterferenceResult'
    >>> res.n_obs
    600
    >>> bool(np.isfinite(res.direct_effect))
    True
    """
    df = data[[y, running, neighbour_running]].dropna().reset_index(drop=True)
    R = df[running].to_numpy(float) - cutoff
    Rn = df[neighbour_running].to_numpy(float) - cutoff
    Y = df[y].to_numpy(float)
    if bandwidth is None:
        bandwidth = float(np.subtract(*np.percentile(R, [75, 25])))

    # Direct effect: standard local linear at own boundary
    treat_dir = (R >= 0).astype(int)
    weights = _kernel_fn(R / bandwidth, kernel)
    mask = weights > 0
    Xd = np.column_stack(
        [np.ones(mask.sum()), R[mask], treat_dir[mask], R[mask] * treat_dir[mask]]
    )
    try:
        beta, cov = _kernel_wls_hc1(Xd, Y[mask], weights[mask])
        direct = float(beta[2])
        se_direct = float(np.sqrt(max(cov[2, 2], 0.0)))
    except np.linalg.LinAlgError:  # pragma: no cover
        direct = float("nan")  # pragma: no cover
        se_direct = float("nan")  # pragma: no cover

    # Spillover effect: local linear at neighbour-running boundary
    treat_spill = (Rn >= 0).astype(int)
    weights_n = _kernel_fn(Rn / bandwidth, kernel)
    mask_n = weights_n > 0
    Xn = np.column_stack(
        [
            np.ones(mask_n.sum()),
            Rn[mask_n],
            treat_spill[mask_n],
            Rn[mask_n] * treat_spill[mask_n],
        ]
    )
    try:
        beta_n, cov_n = _kernel_wls_hc1(Xn, Y[mask_n], weights_n[mask_n])
        spillover = float(beta_n[2])
        se_spillover = float(np.sqrt(max(cov_n[2, 2], 0.0)))
    except np.linalg.LinAlgError:  # pragma: no cover
        spillover = float("nan")  # pragma: no cover
        se_spillover = float("nan")  # pragma: no cover

    return RDInterferenceResult(
        direct_effect=direct,
        direct_se=se_direct,
        spillover_effect=spillover,
        spillover_se=se_spillover,
        n_obs=len(df),
        bandwidth=float(bandwidth),
    )
