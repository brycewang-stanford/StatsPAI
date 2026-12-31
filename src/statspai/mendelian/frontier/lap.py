"""MR-Lap: sample-overlap-corrected IVW.

Two corrections.  ``method="bdt2016"`` (the default) subtracts the
closed-form first-order bias of Burgess, Davies & Thompson (2016).
``method="mrlap"`` is the correction of Mounier & Kutalik (2023), as in
the R package MRlap: it also corrects winner's curse and weak-instrument
bias, from the cross-trait LD-score intercept and the exposure's
heritability; the engine is in :mod:`._mrlap`.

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

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np

from ..._deferred import stats
from ..._result_serialize import ResultProtocolMixin
from ...core._critical import level_label
from ...exceptions import MethodIncompatibility
from . import _mrlap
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
        With ``method="bdt2016"`` the IVW SE (the correction does not
        change the variance under the Burgess-Davies-Thompson 2016
        approximation); with ``method="mrlap"`` the parametric-bootstrap
        SE of the corrected effect.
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
    method : str
        ``"bdt2016"`` or ``"mrlap"``.
    se_ivw : float
        SE of the uncorrected IVW estimate.  With ``method="mrlap"`` this
        is MRlap's observed-effect SE: fixed-effect SE times
        ``max(1, residual SE)``.
    cov_ivw_corrected, test_difference, p_difference : float
        ``method="mrlap"`` only (NaN otherwise): bootstrap covariance of
        the IVW and corrected effects and the z-test of their difference.
    polygenicity, per_snp_h2 : float
        ``method="mrlap"`` only: the exposure's genetic architecture
        (``pi_x``, ``sigma_x^2``) solved from the IVs.
    n_sim, n_sim_dropped : int
        ``method="mrlap"`` only: bootstrap draws used and dropped.
    diagnostics : dict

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
    method: str = "bdt2016"
    se_ivw: float = float("nan")
    cov_ivw_corrected: float = float("nan")
    test_difference: float = float("nan")
    p_difference: float = float("nan")
    polygenicity: float = float("nan")
    per_snp_h2: float = float("nan")
    n_sim: int = 0
    n_sim_dropped: int = 0
    diagnostics: dict = field(default_factory=dict)
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        ci = f"[{self.ci_lower:+.4f}, {self.ci_upper:+.4f}]"
        if self.method == "mrlap":
            return "\n".join(
                [
                    "MRlap (Mounier & Kutalik 2023 corrected IVW)",
                    "=" * 62,
                    f"  n SNPs          : {self.n_snps}",
                    f"  mean F-stat     : {self.f_mean:.2f}",
                    f"  polygenicity    : {self.polygenicity:.4g}",
                    f"  per-SNP h2      : {self.per_snp_h2:.4g}",
                    "",
                    f"  IVW (observed)  : {self.estimate_ivw:+.4f}   SE = {self.se_ivw:.4f}",
                    f"  MRlap estimate  : {self.estimate:+.4f}   SE = {self.se:.4f}"
                    f"  ({self.n_sim} draws)",
                    f"  {level_label(self.alpha)} CI          : {ci}",
                    f"  p-value         : {self.p_value:.4g}",
                    f"  difference test : z = {self.test_difference:+.3f}, "
                    f"p = {self.p_difference:.4g}",
                ]
            )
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
            f"  {level_label(self.alpha)} CI          : {ci}",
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
    method: Literal["bdt2016", "mrlap"] = "bdt2016",
    n_exposure: Optional[float] = None,
    n_outcome: Optional[float] = None,
    ldsc_intercept: Optional[float] = None,
    ldsc_intercept_se: Optional[float] = None,
    h2_exposure: Optional[float] = None,
    h2_exposure_se: Optional[float] = None,
    threshold: float = 5e-8,
    n_markers: int = _mrlap.N_MARKERS_MRLAP,
    n_sim: Optional[int] = None,
    seed: Optional[int] = 0,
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
    method : {"bdt2016", "mrlap"}, default "bdt2016"
        ``"bdt2016"``: the closed-form correction below.  ``"mrlap"``: the
        correction of Mounier & Kutalik (2023), as R ``MRlap``; it needs
        the six inputs that follow and ignores ``overlap_fraction`` and
        ``overlap_rho`` (the LD-score intercept carries the overlap).
    n_exposure, n_outcome : float, optional
        ``method="mrlap"`` (this and the arguments below; ``"bdt2016"``
        refuses them): GWAS sample sizes.  Associations are put on
        MRlap's standardised scale, ``z / sqrt(n)`` with SE ``1 / sqrt(n)``.
    ldsc_intercept, ldsc_intercept_se : float, optional
        ``method="mrlap"``: intercept of cross-trait LD-score regression
        of the two GWAS (and its SE), e.g. ``LDSC$int_crosstrait`` of
        MRlap or ``ldsc --rg``.
    h2_exposure, h2_exposure_se : float, optional
        ``method="mrlap"``: LD-score heritability of the exposure (and its
        SE).
    threshold : float, default 5e-8
        ``method="mrlap"``: the p-value threshold at which the variants
        were selected.  Variants weaker than it trigger a warning.
    n_markers : int, default 1150000
        ``method="mrlap"``: number of genome-wide markers ``M`` in the
        genetic-architecture equation; 1,150,000 is MRlap's value.
    n_sim : int, optional
        ``method="mrlap"``: number of bootstrap draws for the SE.  Default:
        MRlap's rule, 1,000 at a time until the variance and covariance
        are stable (coefficients of variation over ten subsets <= 5%).
    seed : int, optional, default 0
        ``method="mrlap"``: seed of the bootstrap.

    Returns
    -------
    :class:`MRLapResult`

    Notes
    -----
    ``method="bdt2016"`` implements the closed-form Burgess-Davies-Thompson
    (2016) correction.

    ``method="mrlap"`` implements the correction of Mounier & Kutalik
    (2023), Supplementary Eqs. S33 and S50-S62.  With ``lambda' =
    ldsc_intercept / sqrt(n_exposure n_outcome)`` and the exposure's
    architecture ``(pi_x, sigma_x^2 = h2 / (M pi_x))`` solved so that the
    expected sum of squared IV effects after selection at ``threshold``
    equals the observed one (S54), the corrected effect is S53.  The SE
    is MRlap's parametric bootstrap (S55-S58) with its rule for the number
    of draws (S60-S62); the test of IVW against corrected is S59.  The
    IVs must already be selected and pruned as MRlap does (p below
    ``threshold``, reverse filter, distance pruning); the LD-score
    regressions are inputs here, not run.  Against R MRlap 0.0.3.3 on a
    frozen genome-wide fixture: the IVW estimate and SE agree to 1e-15;
    given MRlap's ``pi_x`` the corrected effect agrees to 1e-15; the
    ``pi_x`` solved here is the exact root of S54, while MRlap's stops an
    optimiser about 1e-5 (relative) short of it, which moves the
    corrected effect by about 1e-6 (relative); the bootstrap SE agrees in
    distribution (it is random in both).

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

    References
    ----------
    burgess2016bias
    mounier2023bias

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
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"alpha must be in (0, 1); got {alpha}",
            recovery_hint="Use a significance level such as alpha=0.05.",
        )
    if method == "mrlap":
        return _mr_lap_mrlap(
            bx,
            by,
            sx,
            sy,
            overlap_fraction=overlap_fraction,
            overlap_rho=overlap_rho,
            alpha=alpha,
            n_exposure=n_exposure,
            n_outcome=n_outcome,
            ldsc_intercept=ldsc_intercept,
            ldsc_intercept_se=ldsc_intercept_se,
            h2_exposure=h2_exposure,
            h2_exposure_se=h2_exposure_se,
            threshold=threshold,
            n_markers=n_markers,
            n_sim=n_sim,
            seed=seed,
        )
    if method != "bdt2016":
        raise MethodIncompatibility(
            f"method must be 'bdt2016' or 'mrlap'; got {method!r}",
            recovery_hint="Use method='bdt2016' (closed form) or method='mrlap'.",
        )
    only_mrlap = {
        "n_exposure": n_exposure is not None,
        "n_outcome": n_outcome is not None,
        "ldsc_intercept": ldsc_intercept is not None,
        "ldsc_intercept_se": ldsc_intercept_se is not None,
        "h2_exposure": h2_exposure is not None,
        "h2_exposure_se": h2_exposure_se is not None,
        "threshold": threshold != 5e-8,
        "n_markers": n_markers != _mrlap.N_MARKERS_MRLAP,
        "n_sim": n_sim is not None,
    }
    unused = [k for k, is_set in only_mrlap.items() if is_set]
    if unused:
        raise MethodIncompatibility(
            f"mr_lap: {', '.join(unused)} would not be used by method='bdt2016'.",
            recovery_hint="Add method='mrlap' for the correction with LD-score "
            f"inputs, or drop {', '.join(unused)}.",
            diagnostics={"unused": unused},
        )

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
        se_ivw=se_ivw,
        alpha=float(alpha),
    )


def _mr_lap_mrlap(
    bx: np.ndarray,
    by: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    *,
    overlap_fraction: Any,
    overlap_rho: Any,
    alpha: float,
    n_exposure: Any,
    n_outcome: Any,
    ldsc_intercept: Any,
    ldsc_intercept_se: Any,
    h2_exposure: Any,
    h2_exposure_se: Any,
    threshold: Any,
    n_markers: Any,
    n_sim: Any,
    seed: Any,
) -> MRLapResult:
    """``sp.mr_lap(method="mrlap")``: Mounier & Kutalik (2023)."""
    needed = {
        "n_exposure": n_exposure,
        "n_outcome": n_outcome,
        "ldsc_intercept": ldsc_intercept,
        "ldsc_intercept_se": ldsc_intercept_se,
        "h2_exposure": h2_exposure,
        "h2_exposure_se": h2_exposure_se,
    }
    missing = [k for k, v in needed.items() if v is None]
    if missing:
        raise MethodIncompatibility(
            f"sp.mr_lap(method='mrlap') needs {', '.join(missing)}.",
            recovery_hint=(
                "Pass the GWAS sample sizes and the cross-trait LD-score "
                "intercept and exposure heritability with their SEs."
            ),
            diagnostics={"missing": missing},
        )
    if overlap_fraction != 1.0 or overlap_rho != 0.0:
        raise MethodIncompatibility(
            "sp.mr_lap(method='mrlap') takes the overlap from the LD-score "
            "intercept; overlap_fraction and overlap_rho do not apply.",
            recovery_hint="Drop overlap_fraction / overlap_rho, or use method='bdt2016'.",
        )
    vals = {k: float(v) for k, v in needed.items()}
    for k in ("n_exposure", "n_outcome", "h2_exposure"):
        if not (np.isfinite(vals[k]) and vals[k] > 0):
            raise MethodIncompatibility(
                f"sp.mr_lap(method='mrlap'): {k} must be positive; got {vals[k]}",
                recovery_hint="Check the GWAS sample sizes and the LD-score heritability.",
            )
    for k in ("ldsc_intercept", "ldsc_intercept_se", "h2_exposure_se"):
        if not np.isfinite(vals[k]) or (k.endswith("_se") and vals[k] < 0):
            raise MethodIncompatibility(
                f"sp.mr_lap(method='mrlap'): {k} must be finite"
                + (" and non-negative" if k.endswith("_se") else "")
                + f"; got {vals[k]}",
                recovery_hint="Pass the LD-score regression output.",
            )
    if not 0.0 < threshold < 1.0:
        raise MethodIncompatibility(
            f"threshold must be in (0, 1); got {threshold}",
            recovery_hint="Pass the p-value threshold used to select the IVs, e.g. 5e-8.",
        )
    if int(n_markers) < 1:
        raise MethodIncompatibility(
            f"n_markers must be a positive integer; got {n_markers}",
            recovery_hint="Use MRlap's 1150000 unless you have a reason to change it.",
        )
    if n_sim is not None and int(n_sim) < 100:
        raise MethodIncompatibility(
            f"n_sim must be at least 100; got {n_sim}",
            recovery_hint="Leave n_sim=None for MRlap's adaptive number of draws.",
        )
    n_a, n_b = vals["n_exposure"], vals["n_outcome"]
    m = float(int(n_markers))
    t = float(-stats.norm.ppf(threshold / 2.0))

    # MRlap's standardised scale: z / sqrt(n), SE 1 / sqrt(n).
    zx, zy = bx / sx, by / sy
    std_bx = zx / np.sqrt(n_a)
    std_by = zy / np.sqrt(n_b)
    std_sy = np.full_like(std_by, 1.0 / np.sqrt(n_b))
    diagnostics: dict = {"scale": "z / sqrt(n)", "n_markers": int(m), "T": t}
    n_weak = int(np.sum(np.abs(zx) < t))
    if n_weak:
        warnings.warn(
            f"sp.mr_lap(method='mrlap'): {n_weak} of {len(bx)} variants are "
            f"weaker than the selection threshold {threshold:g}; the "
            "correction assumes every IV passed it.",
            UserWarning,
            stacklevel=3,
        )
        diagnostics["n_below_threshold"] = n_weak

    alpha_obs, alpha_obs_se = _mrlap.ivw_observed(std_bx, std_by, std_sy)
    sum_bx2 = float(np.sum(std_bx**2))
    pi_x = float(_mrlap.solve_polygenicity(sum_bx2, vals["h2_exposure"], t, n_a, m)[0])
    if not np.isfinite(pi_x):
        raise MethodIncompatibility(
            "sp.mr_lap(method='mrlap'): no polygenicity reproduces the IV "
            "effects given h2_exposure (Eq. S54 has no root).",
            recovery_hint=(
                "Check that h2_exposure, n_exposure and threshold belong to "
                "the GWAS the IVs come from."
            ),
            diagnostics={"sum_std_bx2": sum_bx2, "h2_exposure": vals["h2_exposure"]},
        )
    sigma2_x = vals["h2_exposure"] / (m * pi_x)
    lam_prime = vals["ldsc_intercept"] / np.sqrt(n_a * n_b)
    est = float(_mrlap.corrected_effect(alpha_obs, lam_prime, pi_x, sigma2_x, t, n_a))

    rng = np.random.default_rng(seed)
    try:
        var_c, cov, n_kept, n_dropped, converged = _mrlap.bootstrap(
            alpha_ivw=alpha_obs,
            alpha_ivw_se=alpha_obs_se,
            lam=vals["ldsc_intercept"],
            lam_se=vals["ldsc_intercept_se"],
            h2=vals["h2_exposure"],
            h2_se=vals["h2_exposure_se"],
            bx=std_bx,
            n_a=n_a,
            n_b=n_b,
            t=t,
            m=m,
            rng=rng,
            n_sim=None if n_sim is None else int(n_sim),
        )
    except ValueError as exc:
        raise MethodIncompatibility(
            f"sp.mr_lap(method='mrlap'): bootstrap failed: {exc}.",
            recovery_hint="Check h2_exposure_se; most draws gave h2 <= 0 or no architecture.",
        ) from exc
    if not converged:
        warnings.warn(
            "sp.mr_lap(method='mrlap'): the bootstrap SE did not stabilise "
            f"after {n_kept + n_dropped} draws; it is reported anyway.",
            UserWarning,
            stacklevel=3,
        )
    diagnostics["bootstrap_converged"] = bool(converged)
    if n_dropped:
        diagnostics["bootstrap_dropped"] = int(n_dropped)
    se = float(np.sqrt(var_c))
    denom = alpha_obs_se**2 + var_c - 2.0 * cov
    test = float((alpha_obs - est) / np.sqrt(denom)) if denom > 0 else float("nan")
    p_diff = (
        float(2.0 * stats.norm.sf(abs(test))) if np.isfinite(test) else float("nan")
    )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return MRLapResult(
        estimate=est,
        se=se,
        ci_lower=est - z_crit * se,
        ci_upper=est + z_crit * se,
        p_value=float(2.0 * stats.norm.sf(abs(est / se))),
        estimate_ivw=alpha_obs,
        bias_correction=float(alpha_obs - est),
        overlap_fraction=float("nan"),
        overlap_rho=float("nan"),
        f_mean=mean_f_statistic(bx, sx),
        n_snps=len(bx),
        method="mrlap",
        se_ivw=alpha_obs_se,
        cov_ivw_corrected=float(cov),
        test_difference=test,
        p_difference=p_diff,
        polygenicity=pi_x,
        per_snp_h2=float(sigma2_x),
        n_sim=int(n_kept),
        n_sim_dropped=int(n_dropped),
        diagnostics=diagnostics,
        alpha=float(alpha),
    )
