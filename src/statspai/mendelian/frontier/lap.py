"""MR-Lap: sample-overlap-corrected IVW.

Reference
---------
Burgess, S., Davies, N.M. & Thompson, S.G. (2016).
"Bias due to participant overlap in two-sample Mendelian
randomization." *Genetic Epidemiology*, 40(7), 597-608.

Mounier, N. & Kutalik, Z. (2023).
"Bias correction for inverse variance weighting Mendelian
randomization." *Genetic Epidemiology*, 47(4), 314-331.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..._result_serialize import ResultProtocolMixin
from ...exceptions import MethodIncompatibility
from ._common import (
    as_float_arrays,
    harmonize_signs,
    mean_f_statistic,
    require_valid_summary,
)

__all__ = ["MRLapResult", "mr_lap"]


@dataclass
class MRLapResult(ResultProtocolMixin):
    """Output of :func:`mr_lap`.

    Attributes
    ----------
    estimate : float
        Overlap-corrected causal estimate.
    se : float
        First-order SE (identical to IVW SE; overlap correction does not
        change the variance under the Burgess-Davies-Thompson 2016
        approximation).
    ci_lower, ci_upper : float
    p_value : float
    estimate_ivw : float
        The uncorrected IVW point estimate (for comparison).
    bias_correction : float
        ``estimate_ivw - estimate``, i.e. the amount subtracted from IVW.
    overlap_fraction : float
    overlap_rho : float
    f_mean : float
        Mean first-stage F-statistic across SNPs.
    n_snps : int

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(8)
    >>> bx = rng.uniform(0.1, 0.5, 25)
    >>> sx = rng.uniform(0.02, 0.05, 25)
    >>> sy = rng.uniform(0.02, 0.05, 25)
    >>> by = 0.3 * bx + rng.normal(0, sy)
    >>> res = sp.mr_lap(bx, by, sx, sy, overlap_fraction=0.5, overlap_rho=0.1)
    >>> type(res).__name__
    'MRLapResult'
    >>> res.n_snps
    25
    >>> bool(np.isfinite(res.estimate))
    True
    """

    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    p_value: float
    estimate_ivw: float
    bias_correction: float
    overlap_fraction: float
    overlap_rho: float
    f_mean: float
    n_snps: int

    def summary(self) -> str:
        ci = f"[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}]"
        lines = [
            "MR-Lap (sample-overlap-corrected IVW)",
            "=" * 62,
            f"  n SNPs          : {self.n_snps}",
            f"  overlap fraction: {self.overlap_fraction:.3f}",
            f"  overlap rho     : {self.overlap_rho:+.4f}",
            f"  mean F-stat     : {self.f_mean:.2f}"
            + ("  (weak; F<10)" if self.f_mean < 10 else ""),
            "",
            f"  IVW (naive)     : {self.estimate_ivw:+.4f}",
            f"  bias correction : {self.bias_correction:+.4f}",
            f"  MR-Lap estimate : {self.estimate:+.4f}   SE = {self.se:.4f}",
            f"  95% CI          : {ci}",
            f"  p-value         : {self.p_value:.4g}",
        ]
        return "\n".join(lines)


def mr_lap(
    beta_exposure: np.ndarray,
    beta_outcome: np.ndarray,
    se_exposure: np.ndarray,
    se_outcome: np.ndarray,
    *,
    overlap_fraction: float = 1.0,
    overlap_rho: float = 0.0,
    alpha: float = 0.05,
) -> MRLapResult:
    """Sample-overlap-corrected inverse-variance-weighted MR.

    Corrects the first-order bias introduced when the exposure and
    outcome GWAS share participants.  Under Burgess, Davies & Thompson
    (2016) Eq. 8, the bias in two-sample IVW satisfies

    .. math::

       E[\\hat\\beta_{IVW}] - \\beta \\approx
       \\frac{p \\, \\rho_{obs}}{F_{mean}}

    where :math:`p` is the overlap fraction (share of samples appearing in
    both GWAS), :math:`\\rho_{obs}` is the phenotypic correlation of
    exposure and outcome in the overlapping sub-sample, and
    :math:`F_{mean}` is the mean first-stage F-statistic of the SNPs.

    When ``overlap_fraction=0`` (clean two-sample design) the correction
    vanishes and the estimate equals standard IVW.

    Parameters
    ----------
    beta_exposure, beta_outcome : ndarray
        Per-SNP GWAS effect sizes.
    se_exposure, se_outcome : ndarray
        Per-SNP GWAS standard errors.
    overlap_fraction : float, default 1.0
        Share of the outcome sample that also appears in the exposure
        sample.  0 = clean two-sample; 1 = full overlap; in between =
        partial overlap.  Must be in [0, 1].
    overlap_rho : float, default 0.0
        Phenotypic correlation between exposure and outcome measurements
        in the overlapping sub-sample.  In practice estimated by LD-score
        regression (``ldsc --rg``).  Must be in [-1, 1].
    alpha : float, default 0.05
        Two-sided significance level for the CI and p-value.

    Returns
    -------
    :class:`MRLapResult`

    Notes
    -----
    This implements the closed-form Burgess-Davies-Thompson (2016)
    correction.  The more elaborate MR-Lap of Mounier & Kutalik (2023)
    additionally regresses bias on a non-linear function of
    ``(F_mean, overlap_fraction)`` to absorb weak-instrument curvature;
    that refinement is deferred to a future release.  When the user-
    supplied ``overlap_rho`` is obtained from LD-score regression this
    simplified correction captures most of the overlap bias on
    real-world GWAS scales (F > 30).

    The correction ``p * rho / F`` is a slope between standardised traits.
    The associations must therefore be per standard deviation of the
    exposure and of the outcome, the usual scale of GWAS summary
    statistics. For a trait in other units divide its betas and standard
    errors by the trait's standard deviation first; otherwise the
    correction has the wrong size.

    The SE is kept equal to the naive-IVW SE: the correction shifts the
    point estimate only.  Monte-Carlo studies (Burgess 2016 Figs. 2-3)
    show coverage remains nominal under this conservative choice because
    the correction itself has second-order variance.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(8)
    >>> bx = rng.uniform(0.1, 0.5, 25)
    >>> sx = rng.uniform(0.02, 0.05, 25)
    >>> sy = rng.uniform(0.02, 0.05, 25)
    >>> by = 0.3 * bx + rng.normal(0, sy)
    >>> res = sp.mr_lap(bx, by, sx, sy,
    ...                 overlap_fraction=0.4, overlap_rho=0.18)
    >>> type(res).__name__
    'MRLapResult'
    >>> bool(np.isfinite(res.estimate))
    True
    """
    bx, by, sx, sy = as_float_arrays(
        beta_exposure, beta_outcome, se_exposure, se_outcome
    )
    require_valid_summary(bx, by, sx, sy, function="sp.mr_lap", positive_sx=True)
    bx, by = harmonize_signs(bx, by)

    if not 0.0 <= overlap_fraction <= 1.0:
        raise MethodIncompatibility(
            f"overlap_fraction must be in [0, 1]; got {overlap_fraction}",
            recovery_hint="Pass the share of the outcome sample in the exposure GWAS.",
        )
    if not -1.0 <= overlap_rho <= 1.0:
        raise MethodIncompatibility(
            f"overlap_rho must be in [-1, 1]; got {overlap_rho}",
            recovery_hint="Pass a correlation, e.g. from LD-score regression.",
        )

    # Naive IVW slope via weighted regression through the origin.
    w = 1.0 / sy**2
    denom = float(np.sum(w * bx**2))
    if denom <= 0:
        raise MethodIncompatibility(
            "mr_lap: sum(w * bx^2) is zero; every beta_exposure is zero.",
            recovery_hint="Use variants associated with the exposure.",
        )
    b_ivw = float(np.sum(w * bx * by) / denom)
    se_ivw = float(np.sqrt(1.0 / denom))

    F_mean = mean_f_statistic(bx, sx)
    if F_mean <= 0:
        raise MethodIncompatibility(
            "mr_lap: mean F-statistic is zero.",
            recovery_hint="Use variants associated with the exposure.",
        )

    # Burgess-Davies-Thompson 2016 Eq. 8 closed-form bias approximation.
    bias = overlap_fraction * overlap_rho / F_mean
    b_corrected = b_ivw - bias

    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"alpha must be in (0, 1); got {alpha}",
            recovery_hint="Use a significance level such as alpha=0.05.",
        )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    z = b_corrected / se_ivw
    p_value = 2.0 * stats.norm.sf(abs(z))

    return MRLapResult(
        estimate=b_corrected,
        se=se_ivw,
        ci_lower=b_corrected - z_crit * se_ivw,
        ci_upper=b_corrected + z_crit * se_ivw,
        p_value=float(p_value),
        estimate_ivw=b_ivw,
        bias_correction=float(bias),
        overlap_fraction=float(overlap_fraction),
        overlap_rho=float(overlap_rho),
        f_mean=F_mean,
        n_snps=len(bx),
    )
