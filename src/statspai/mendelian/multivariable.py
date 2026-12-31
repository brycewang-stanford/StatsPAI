"""
Multivariable MR, Mediation MR and MR-BMA (Bayesian Model Averaging).

Three extensions to the single-exposure MR suite:

1. **Multivariable MR** (Sanderson, Davey Smith, Windmeijer & Bowden 2019)
   — estimate direct effects of multiple correlated exposures by regressing
   outcome SNP-associations on *all* exposure SNP-associations jointly.
2. **Mediation MR (two-step MR)** (Burgess et al. 2015) — decompose the
   total effect of an exposure into direct and mediator-mediated paths
   using two IVW regressions.
3. **MR-BMA** (Zuber, Colijn, Klaver & Burgess 2020) — Bayesian model
   averaging over the 2^k subsets of exposures to identify which are
   causal when many correlated risk factors are considered.

These satisfy the v0.9.17 road-map's response to the Yao et al. 2026
MR estimand / identification / inference framework review (arXiv:2509.11519).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability

__all__ = [
    "mr_multivariable",
    "mr_mediation",
    "mr_bma",
    "MVMRResult",
    "MediationMRResult",
    "MRBMAResult",
]


# -------------------------------------------------------------------------
# Result containers
# -------------------------------------------------------------------------


@dataclass
class MVMRResult(ResultProtocolMixin):
    """Multivariable MR output.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> bx1 = rng.uniform(0.1, 0.5, 30); bx2 = rng.uniform(0.1, 0.5, 30)
    >>> snp = pd.DataFrame({"beta_x1": bx1, "beta_x2": bx2,
    ...                     "beta_y": 0.4 * bx1 + rng.normal(0, 0.02, 30),
    ...                     "se_y": rng.uniform(0.01, 0.05, 30)})
    >>> res = sp.mr_multivariable(snp)
    >>> isinstance(res, sp.MVMRResult)
    True
    """

    exposures: List[str]
    # Columns: exposure, estimate, se, ci_low, ci_high, p_value.
    direct_effect: pd.DataFrame
    conditional_f_stats: Dict[str, float]
    n_snps: int

    def summary(self) -> str:
        lines = [
            "Multivariable Mendelian Randomization",
            "=" * 60,
            f"  n SNPs : {self.n_snps}",
            f"  exposures : {self.exposures}",
            "",
            self.direct_effect.to_string(index=False, float_format="%.4f"),
            "",
            "Conditional F-statistics (strength of each exposure):",
        ]
        for exp, f in self.conditional_f_stats.items():
            if np.isnan(f):
                lines.append(f"  {exp}: not computed (pass exposure_se=)")
                continue
            flag = " (weak)" if f < 10 else ""
            lines.append(f"  {exp}: {f:.2f}{flag}")
        return "\n".join(lines)


@dataclass
class MediationMRResult(ResultProtocolMixin):
    """Two-step MR output.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> bx = rng.uniform(0.1, 0.5, 30); bm = 0.5 * bx + rng.normal(0, 0.02, 30)
    >>> se = lambda: rng.uniform(0.01, 0.05, 30)
    >>> snp = pd.DataFrame({"beta_x": bx, "se_x": se(), "beta_m": bm, "se_m": se(),
    ...     "beta_y": 0.2 * bx + 0.6 * bm + rng.normal(0, 0.02, 30), "se_y": se()})
    >>> res = sp.mr_mediation(snp)
    >>> isinstance(res, sp.MediationMRResult)
    True
    """

    exposure: str
    mediator: str
    outcome: str
    total_effect: float
    total_effect_se: float
    direct_effect: float
    direct_effect_se: float
    indirect_effect: float
    indirect_effect_se: float
    proportion_mediated: float

    def summary(self) -> str:
        return (
            f"Two-Step MR Mediation Analysis\n"
            f"{'=' * 60}\n"
            f"  Exposure : {self.exposure}\n"
            f"  Mediator : {self.mediator}\n"
            f"  Outcome  : {self.outcome}\n"
            f"\n"
            f"  Total effect     = {self.total_effect:+.4f} "
            f"(SE {self.total_effect_se:.4f})\n"
            f"  Direct effect    = {self.direct_effect:+.4f} "
            f"(SE {self.direct_effect_se:.4f})\n"
            f"  Indirect effect  = {self.indirect_effect:+.4f} "
            f"(SE {self.indirect_effect_se:.4f})\n"
            f"  % mediated       = {100 * self.proportion_mediated:.1f}%"
        )


@dataclass
class MRBMAResult(ResultProtocolMixin):
    """MR-BMA (Bayesian Model Averaging) output.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> bx1 = rng.uniform(0.1, 0.5, 30); bx2 = rng.uniform(0.1, 0.5, 30)
    >>> snp = pd.DataFrame({"beta_x1": bx1, "beta_x2": bx2,
    ...                     "beta_y": 0.4 * bx1 + rng.normal(0, 0.02, 30),
    ...                     "se_y": rng.uniform(0.01, 0.05, 30)})
    >>> res = sp.mr_bma(snp)
    >>> isinstance(res, sp.MRBMAResult)
    True
    """

    exposures: List[str]
    marginal_inclusion: pd.Series  # P(exposure in the causal set)
    best_models: pd.DataFrame
    model_priors: np.ndarray  # posterior model probabilities (all models)
    model_averaged_estimate: Optional[pd.Series] = None  # BMA causal effects
    method: str = "bf"

    def summary(self) -> str:
        lines = [
            "MR-BMA — Bayesian Model Averaging over Exposures",
            "=" * 60,
            "",
            "Marginal inclusion probabilities:",
        ]
        for exp in self.exposures:
            lines.append(f"  {exp}: {self.marginal_inclusion[exp]:.4f}")
        lines += ["", "Top models (by posterior probability):"]
        lines.append(self.best_models.head(10).to_string(index=False))
        return "\n".join(lines)


# -------------------------------------------------------------------------
# Internals
# -------------------------------------------------------------------------


def _ivw(
    beta_outcome: np.ndarray,
    se_outcome: np.ndarray,
    beta_exposure: np.ndarray,
) -> float:
    """Inverse-variance-weighted estimator for a single exposure."""
    w = 1.0 / (se_outcome**2)
    numerator = np.sum(w * beta_exposure * beta_outcome)
    denominator = np.sum(w * beta_exposure**2)
    return float(numerator / denominator)


def _conditional_f(X: np.ndarray, SX: np.ndarray) -> List[float]:
    """Two-sample conditional F of each exposure (Sanderson, Spiller &
    Bowden 2021, eqs. 4-7), exposure associations taken as uncorrelated.

    ``X`` / ``SX``: variants x exposures associations and standard errors.
    For exposure ``k``, ``d`` is the least-squares regression (no intercept,
    unweighted) of ``X[:, k]`` on the other columns, as the authors' R
    package ``MVMR::strength_mvmr`` estimates it (matched on its outputs);
    ``Q_k = sum_j (X_jk - X_j,-k d)^2 / s2_j`` with
    ``s2_j = SX_jk^2 + sum_m d_m^2 SX_jm^2``; ``F_k = Q_k / (L - K + 1)``.
    """
    L, K = X.shape
    if not (np.isfinite(SX).all() and (SX > 0).all()):
        raise MethodIncompatibility(
            "mr_multivariable: exposure standard errors must be finite and "
            "positive.",
            recovery_hint="Drop the variants with missing or zero standard errors.",
        )
    out: List[float] = []
    for k in range(K):
        others = [m for m in range(K) if m != k]
        y = X[:, k]
        Z = X[:, others]
        d = _lstsq(Z, y, rcond=None)[0]
        s2 = SX[:, k] ** 2 + (SX[:, others] ** 2) @ (d**2)
        q = float(np.sum((y - Z @ d) ** 2 / s2))
        out.append(q / (L - K + 1))
    return out


# -------------------------------------------------------------------------
# 1) Multivariable MR
# -------------------------------------------------------------------------


@accepts_aliases(y="outcome")
def mr_multivariable(
    snp_associations: pd.DataFrame,
    *,
    outcome: str = "beta_y",
    outcome_se: str = "se_y",
    exposures: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    exposure_se: Optional[Sequence[str]] = None,
) -> MVMRResult:
    """Multivariable Mendelian Randomization (Sanderson et al. 2019).

    Parameters
    ----------
    snp_associations : DataFrame
        One row per SNP. Must contain:

        - ``outcome`` — outcome-SNP association (β_Y).
        - ``outcome_se`` — its standard error.
        - exposure columns ``beta_X1, beta_X2, ...`` (configurable via
          the ``exposures`` argument).
    outcome, outcome_se : str
    exposures : sequence of str, optional
        Exposure-beta column names. If omitted, all ``beta_*`` columns
        other than the outcome are used.
    alpha : float, default 0.05
    exposure_se : sequence of str, optional
        Columns of the variant-exposure standard errors, in the order of
        ``exposures``. Needed for the conditional F-statistics; without
        them those are NaN.

    Returns
    -------
    MVMRResult
        Contains direct-effect estimates for each exposure and the
        two-sample conditional F-statistics of Sanderson, Spiller & Bowden
        (2021): for exposure ``k``, ``Q_k = sum_j (b_kj - d' b_-k,j)^2 /
        s2_kj`` with ``d`` the least-squares regression (no intercept)
        of ``b_k`` on the other exposures' associations,
        ``s2_kj = se_kj^2 + sum_m d_m^2 se_mj^2`` (the exposure
        associations taken as uncorrelated, as from separate samples), and
        ``F_k = Q_k / (L - K + 1)`` for ``L`` variants and ``K``
        exposures: R ``MVMR::strength_mvmr(gencov = 0)``. Values below 10
        flag weak instruments conditional on the other exposures.

        .. versionchanged:: 1.41
            ``conditional_f_stats`` used to be the F of regressing ``b_k``
            on the other exposures (with an intercept and outcome weights),
            which is large, or infinite, exactly when the exposures are
            collinear and the conditional F should be small. It is now the
            statistic above, and NaN without ``exposure_se``.

    Notes
    -----
    Model:

        β_Y = Σ_j α_j β_{X_j} + ε,  ε ~ Normal(0, σ_Y²)

    fitted by weighted least squares with weights ``1 / se_y²``. The α_j
    are the direct causal effects, holding other exposures fixed.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n_snps = 30
    >>> bx1 = rng.uniform(0.1, 0.5, n_snps)
    >>> bx2 = rng.uniform(0.1, 0.5, n_snps)
    >>> # True direct effects: X1 -> Y = 0.4, X2 -> Y = 0.0.
    >>> by = 0.4 * bx1 + 0.0 * bx2 + rng.normal(0, 0.02, n_snps)
    >>> snp = pd.DataFrame({
    ...     "beta_x1": bx1, "beta_x2": bx2, "beta_y": by,
    ...     "se_y": rng.uniform(0.01, 0.05, n_snps),
    ... })
    >>> res = sp.mr_multivariable(snp, outcome="beta_y", outcome_se="se_y")
    >>> isinstance(res, sp.MVMRResult)
    True
    >>> res.exposures
    ['beta_x1', 'beta_x2']

    References
    ----------
    Sanderson, E., Davey Smith, G., Windmeijer, F. & Bowden, J. (2019).
    "An examination of multivariable Mendelian randomization in the
    single-sample and two-sample summary data settings." IJE 48(3).
    [@sanderson2019examination]
    """
    if exposures is None:
        exposures = [
            c
            for c in snp_associations.columns
            if c.startswith("beta_") and c != outcome
        ]
    exposures = list(exposures)
    if len(exposures) < 2:
        raise ValueError(
            "MVMR requires >= 2 exposures. For a single exposure use "
            "sp.mendelian_randomization() or sp.mr_ivw()."
        )
    check_columns(
        snp_associations,
        {"outcome": outcome, "outcome_se": outcome_se, "exposures": exposures},
        function="sp.mr_multivariable",
    )
    se_cols: List[str] = []
    if exposure_se is not None:
        se_cols = [exposure_se] if isinstance(exposure_se, str) else list(exposure_se)
        if len(se_cols) != len(exposures):
            raise MethodIncompatibility(
                f"mr_multivariable: exposure_se has {len(se_cols)} column(s) "
                f"for {len(exposures)} exposures.",
                recovery_hint="Give one standard-error column per exposure, "
                "in the order of exposures=.",
                diagnostics={"exposures": exposures, "exposure_se": se_cols},
            )
        check_columns(
            snp_associations,
            {"exposure_se": se_cols},
            function="sp.mr_multivariable",
        )
        exposure_se = se_cols

    df = snp_associations.dropna(
        subset=[outcome, outcome_se] + exposures + se_cols
    ).reset_index(drop=True)
    n = len(df)
    if n < len(exposures) + 5:
        raise ValueError(
            f"Need at least {len(exposures) + 5} SNPs for MVMR with "
            f"{len(exposures)} exposures; got {n}."
        )

    Y = df[outcome].to_numpy(dtype=float)
    se_y = df[outcome_se].to_numpy(dtype=float)
    X = df[list(exposures)].to_numpy(dtype=float)
    w = 1.0 / (se_y**2)
    W = np.diag(w)
    # WLS: alpha_hat = (X' W X)^-1 X' W Y
    XtWX = X.T @ W @ X
    XtWY = X.T @ W @ Y
    alpha_hat = np.linalg.solve(XtWX, XtWY)
    # Sandwich SE
    resid = Y - X @ alpha_hat
    sigma2 = float(np.sum(w * resid**2) / max(n - len(exposures), 1))
    # Multiplicative random effects, as MendelianRandomization::mr_mvivw's
    # default model: the residual standard error scales the fixed-effect SE
    # only when it exceeds 1 (under-dispersion is not rewarded). Before
    # 1.30 an RSE below 1 shrank the SE below the fixed-effect SE.
    sigma2 = max(sigma2, 1.0)
    var_alpha = sigma2 * np.linalg.inv(XtWX)
    se_alpha = np.sqrt(np.diag(var_alpha))
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for j, exp in enumerate(exposures):
        est = float(alpha_hat[j])
        se = float(se_alpha[j])
        rows.append(
            {
                "exposure": exp,
                "estimate": est,
                "se": se,
                "ci_low": est - z * se,
                "ci_high": est + z * se,
                "p_value": (
                    float(2 * stats.norm.sf(abs(est) / se)) if se > 0 else np.nan
                ),
            }
        )
    direct = pd.DataFrame(rows)

    # Two-sample conditional F-statistics (Sanderson, Spiller & Bowden
    # 2021, eqs. 4-7). They need the variant-exposure standard errors.
    # Until 1.40.2 this reported, under the same name, the F of regressing
    # beta_Xj on the OTHER exposures: large (inf) when the exposures are
    # collinear, the opposite of what the statistic measures.
    if exposure_se is None:
        f_stats: Dict[str, float] = {exp: float("nan") for exp in exposures}
    else:
        SX = df[list(exposure_se)].to_numpy(dtype=float)
        f_stats = dict(zip(exposures, _conditional_f(X, SX)))

    return MVMRResult(
        exposures=exposures,
        direct_effect=direct,
        conditional_f_stats=f_stats,
        n_snps=n,
    )


# -------------------------------------------------------------------------
# 2) Mediation MR (two-step MR)
# -------------------------------------------------------------------------


def mr_mediation(
    snp_associations: pd.DataFrame,
    *,
    beta_exposure: str = "beta_x",
    se_exposure: str = "se_x",
    beta_mediator: str = "beta_m",
    se_mediator: str = "se_m",
    beta_outcome: str = "beta_y",
    se_outcome: str = "se_y",
    exposure_name: str = "exposure",
    mediator_name: str = "mediator",
    outcome_name: str = "outcome",
) -> MediationMRResult:
    """Two-step MR mediation: decompose total effect into direct + indirect.

    Parameters
    ----------
    snp_associations : DataFrame
        One row per SNP. Must contain SNP-associations with the exposure,
        mediator and outcome (both beta and SE).
    beta_exposure, se_exposure, beta_mediator, se_mediator,
    beta_outcome, se_outcome : str

    Returns
    -------
    MediationMRResult

    Notes
    -----
    Two-step approach (Burgess et al. 2015):

    1. **Step 1 — total effect (IVW)**: α_total = IVW(β_Y ~ β_X)
       (``sp.mr_ivw``'s default model: multiplicative random effects).
    2. **Step 2a — exposure → mediator**: α_XM = IVW(β_M ~ β_X).
    3. **Step 2b — direct effect via MVMR**:
       α_direct = MVMR(β_Y ~ β_X, β_M).
    4. **Indirect**: α_indirect = α_total − α_direct.

    The direct effect is ``sp.mr_multivariable`` (``mr_mvivw``). The SE of
    the indirect effect combines the SEs of steps 1 and 3 as if they were
    independent (they are not; treat it as approximate).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n_snps = 30
    >>> bx = rng.uniform(0.1, 0.5, n_snps)
    >>> # exposure -> mediator (0.5), mediator -> outcome (0.6),
    >>> # direct (0.2).
    >>> bm = 0.5 * bx + rng.normal(0, 0.02, n_snps)
    >>> by = 0.2 * bx + 0.6 * bm + rng.normal(0, 0.02, n_snps)
    >>> snp = pd.DataFrame({
    ...     "beta_x": bx, "se_x": rng.uniform(0.01, 0.05, n_snps),
    ...     "beta_m": bm, "se_m": rng.uniform(0.01, 0.05, n_snps),
    ...     "beta_y": by, "se_y": rng.uniform(0.01, 0.05, n_snps),
    ... })
    >>> res = sp.mr_mediation(snp)
    >>> isinstance(res, sp.MediationMRResult)
    True
    >>> bool(res.indirect_effect > 0)  # positive mediated path X -> M -> Y
    True

    References
    ----------
    Burgess, S., Daniel, R. M., Butterworth, A. S. & Thompson, S. G. (2015).
    "Network Mendelian randomization: using genetic variants as
    instrumental variables to investigate mediation in causal pathways."
    IJE 44(2). [@burgess2015network]
    """
    cols = [
        beta_exposure,
        se_exposure,
        beta_mediator,
        se_mediator,
        beta_outcome,
        se_outcome,
    ]
    check_columns(
        snp_associations,
        {
            "beta_exposure": beta_exposure,
            "se_exposure": se_exposure,
            "beta_mediator": beta_mediator,
            "se_mediator": se_mediator,
            "beta_outcome": beta_outcome,
            "se_outcome": se_outcome,
        },
        function="sp.mr_mediation",
    )
    df = snp_associations.dropna(subset=cols).reset_index(drop=True)
    n = len(df)
    if n < 5:
        raise ValueError(f"Need >= 5 SNPs for two-step MR; got {n}.")

    bX = df[beta_exposure].to_numpy(dtype=float)
    # β_M enters the direct-effect MVMR via the dataframe columns
    # below; no standalone ndarray needed here.
    bY = df[beta_outcome].to_numpy(dtype=float)
    seY = df[se_outcome].to_numpy(dtype=float)

    # Total effect: IVW with MendelianRandomization's default model
    # (multiplicative random effects, SE * max(1, RSE)), i.e. sp.mr_ivw.
    # Before 1.30 this was a local IVW with the fixed-effect SE, which
    # round-1 of the parity campaign had already removed from sp.mr_ivw.
    from .mr import mr_ivw as _mr_ivw

    seX = df[se_exposure].to_numpy(dtype=float)
    _tot = _mr_ivw(bX, bY, seX, seY)
    total = float(_tot["estimate"])
    total_se = float(_tot["se"])

    # Direct effect via MVMR on [β_X, β_M]
    # (a new frame: the caller's columns may carry these names themselves)
    mvmr_df = pd.DataFrame(
        {
            "beta_x": bX,
            "beta_m": df[beta_mediator].to_numpy(dtype=float),
            "beta_y": bY,
            "se_y": seY,
        }
    )
    mv = mr_multivariable(mvmr_df, exposures=["beta_x", "beta_m"])
    direct = float(
        mv.direct_effect.loc[
            mv.direct_effect["exposure"] == "beta_x",
            "estimate",
        ].iloc[0]
    )
    direct_se = float(
        mv.direct_effect.loc[
            mv.direct_effect["exposure"] == "beta_x",
            "se",
        ].iloc[0]
    )

    indirect = total - direct
    # Difference method; the SE treats the total and direct estimates as
    # independent (no reference implementation computes this quantity).
    indirect_se = float(np.sqrt(total_se**2 + direct_se**2))
    prop_mediated = (indirect / total) if abs(total) > 1e-12 else np.nan

    return MediationMRResult(
        exposure=exposure_name,
        mediator=mediator_name,
        outcome=outcome_name,
        total_effect=total,
        total_effect_se=total_se,
        direct_effect=direct,
        direct_effect_se=direct_se,
        indirect_effect=indirect,
        indirect_effect_se=indirect_se,
        proportion_mediated=prop_mediated,
    )


# -------------------------------------------------------------------------
# 3) MR-BMA (Zuber et al. 2020)
# -------------------------------------------------------------------------

# Exhaustive-search ceiling: every subset of 14 exposures (2^14 - 1 models).
_MR_BMA_MAX_MODELS = 2**14 - 1


@accepts_aliases(y="outcome")
def mr_bma(
    snp_associations: pd.DataFrame,
    *,
    outcome: str = "beta_y",
    outcome_se: str = "se_y",
    exposures: Optional[Sequence[str]] = None,
    max_model_size: Optional[int] = None,
    prior_inclusion: float = 0.5,
    prior_sd: float = 0.5,
    method: str = "bf",
) -> MRBMAResult:
    """Mendelian Randomization with Bayesian Model Averaging.

    Parameters
    ----------
    snp_associations : DataFrame
    outcome, outcome_se, exposures : see :func:`mr_multivariable`
    max_model_size : int, optional
        Maximum number of exposures in any one model (Zuber et al.'s
        ``kmax``), an integer from 1 to ``len(exposures)``. Defaults to
        ``len(exposures)``. The search is exhaustive over the models of
        size up to this cap and is refused beyond 16,383 models (all
        subsets of 14 exposures); with more exposures, cap the model size.
    prior_inclusion : float, default 0.5
        Prior probability that each exposure is in the true causal model
        (``prior_prob``); a model of size ``s`` has prior
        ``p^s (1 - p)^(k - s)``.
    prior_sd : float, default 0.5
        Standard deviation ``sigma`` of the independent normal prior on
        each causal effect (Zuber et al.'s ``sigma``). Refused with
        ``method='bic'``, which has no such prior.
    method : {'bf', 'bic'}, default 'bf'
        ``'bf'`` is MR-BMA as Zuber, Colijn, Klaver & Burgess (2020) define
        and implement it (their ``summary_mvMR_BF``): the IVW-scaled
        regression ``beta_Y / se_Y ~ beta_X / se_Y`` without intercept, a
        closed-form Bayes factor under the normal prior, posterior-mean
        effects averaged over models. ``'bic'`` is the pre-1.30 behaviour:
        posterior weights ``exp(-BIC/2)`` from weighted least squares.

    Returns
    -------
    MRBMAResult
        ``marginal_inclusion`` (posterior inclusion probabilities),
        ``model_averaged_estimate`` (BMA causal effects), ``best_models``
        (top 20; ``log10_bf`` or ``bic``), ``model_priors`` (posterior
        probability of every model, in enumeration order).

    Notes
    -----
    With ``X = beta_X / se_Y``, ``Y = beta_Y / se_Y`` and a model ``g``,
    ``Omega^-1 = sigma^-2 I + X_g'X_g``, ``B = Omega X_g'Y`` and

        log10 BF_g = -0.5 log10 det(Omega^-1) - |g| log10 sigma
                     - (n/2) [log10(Y'Y - B' Omega^-1 B) - log10(Y'Y)].

    Before 1.30 this function returned BIC-weighted BMA under the MR-BMA
    name (``method='bic'``); its inclusion probabilities differ from
    Zuber et al.'s and it reported no averaged effect.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> n_snps = 40
    >>> bx1 = rng.uniform(0.1, 0.5, n_snps)
    >>> bx2 = rng.uniform(0.1, 0.5, n_snps)
    >>> bx3 = rng.uniform(0.1, 0.5, n_snps)
    >>> by = 0.4 * bx1 + rng.normal(0, 0.02, n_snps)  # only X1 is causal
    >>> snp = pd.DataFrame({
    ...     "beta_x1": bx1, "beta_x2": bx2, "beta_x3": bx3, "beta_y": by,
    ...     "se_y": rng.uniform(0.01, 0.05, n_snps),
    ... })
    >>> res = sp.mr_bma(snp, outcome="beta_y", outcome_se="se_y")
    >>> isinstance(res, sp.MRBMAResult)
    True
    >>> # X1 carries the most posterior inclusion mass.
    >>> bool(
    ...     res.marginal_inclusion["beta_x1"]
    ...     > res.marginal_inclusion["beta_x2"]
    ... )
    True

    References
    ----------
    Zuber, V., Colijn, J. M., Klaver, C. & Burgess, S. (2020).
    "Selecting likely causal risk factors from high-throughput
    experiments using multivariable Mendelian randomization."
    Nature Communications 11, 29. [@zuber2020selecting]
    """
    if method not in ("bf", "bic"):
        raise MethodIncompatibility(
            f"method must be 'bf' or 'bic'; got {method!r}",
            recovery_hint="Use method='bf' (Zuber et al.) or method='bic'.",
        )
    if not 0 < prior_inclusion < 1:
        raise MethodIncompatibility(
            f"prior_inclusion must be in (0, 1); got {prior_inclusion}",
            recovery_hint="Pass a prior inclusion probability such as 0.5.",
        )
    if not prior_sd > 0:
        raise MethodIncompatibility(
            f"prior_sd must be positive; got {prior_sd}",
            recovery_hint="Pass a positive prior standard deviation such as 0.5.",
        )
    if method == "bic" and prior_sd != 0.5:
        raise MethodIncompatibility(
            "mr_bma: method='bic' has no prior on the effects, so prior_sd "
            "would not be used.",
            recovery_hint="Drop prior_sd, or use method='bf'.",
        )
    if exposures is None:
        exposures = [
            c
            for c in snp_associations.columns
            if c.startswith("beta_") and c != outcome
        ]
    exposures = list(exposures)
    k = len(exposures)
    if k < 2:
        raise MethodIncompatibility(
            "MR-BMA requires >= 2 exposures.",
            recovery_hint="Use sp.mr_ivw for a single exposure.",
            diagnostics={"exposures": exposures},
        )
    if len(set(exposures)) < k:
        dup = sorted({e for e in exposures if exposures.count(e) > 1})
        raise MethodIncompatibility(
            f"MR-BMA: exposure(s) {dup} listed more than once.",
            recovery_hint="List each exposure column once.",
            diagnostics={"duplicates": dup},
        )
    if max_model_size is None:
        max_model_size = k
    elif (
        isinstance(max_model_size, (bool, np.bool_))
        or not isinstance(max_model_size, (int, np.integer))
        or not 1 <= max_model_size <= k
    ):
        # Until 1.40.2 0 or a negative cap fitted no model (RuntimeError),
        # and a cap above k was silently read as k.
        raise MethodIncompatibility(
            f"max_model_size must be an integer from 1 to {k}; "
            f"got {max_model_size!r}.",
            recovery_hint=f"Pass an integer between 1 and {k}, or None for all.",
            diagnostics={"max_model_size": repr(max_model_size), "k": k},
        )
    max_model_size = int(max_model_size)
    # The cap is on the number of models enumerated, not on k: until 1.40.2
    # more than 14 exposures were refused even with a small max_model_size,
    # although the message said to use it.
    n_models = sum(comb(k, s_) for s_ in range(1, max_model_size + 1))
    if n_models > _MR_BMA_MAX_MODELS:
        raise MethodIncompatibility(
            f"MR-BMA exhaustive search over {n_models} models (k={k}, "
            f"max_model_size={max_model_size}) exceeds the limit of "
            f"{_MR_BMA_MAX_MODELS} models.",
            recovery_hint=(
                "Lower max_model_size (Zuber et al.'s kmax), or screen the "
                "exposures first."
            ),
            diagnostics={"n_models": n_models, "k": k},
        )
    check_columns(
        snp_associations,
        {"outcome": outcome, "outcome_se": outcome_se, "exposures": exposures},
        function="sp.mr_bma",
    )
    df = snp_associations.dropna(subset=[outcome, outcome_se] + exposures).reset_index(
        drop=True
    )
    n = len(df)
    if n < k + 5:
        raise DataInsufficient(
            f"Need >= {k + 5} SNPs for MR-BMA with k={k}.",
            recovery_hint="Add variants or reduce the number of exposures.",
            diagnostics={"n_snps": n, "k": k},
        )
    Y = df[outcome].to_numpy(dtype=float)
    se_y = df[outcome_se].to_numpy(dtype=float)
    X_all = df[list(exposures)].to_numpy(dtype=float)
    if not (np.isfinite(se_y).all() and (se_y > 0).all()):
        # A zero SE turned every posterior into NaN; a negative one was
        # silently squared away.
        raise MethodIncompatibility(
            f"MR-BMA: {outcome_se!r} must be finite and positive.",
            recovery_hint="Drop or correct variants with a non-positive SE.",
            diagnostics={"n_bad": int((~(np.isfinite(se_y) & (se_y > 0))).sum())},
        )
    if not (np.isfinite(Y).all() and np.isfinite(X_all).all()):
        raise MethodIncompatibility(
            "MR-BMA: outcome and exposure associations must be finite.",
            recovery_hint="Drop variants with infinite associations.",
        )
    w = 1.0 / se_y**2
    log_n = float(np.log(n))
    # Zuber et al.: IVW scaling, summary statistics of the scaled regression.
    Xs = X_all / se_y[:, None]
    Ys = Y / se_y
    XtX = Xs.T @ Xs
    XtY = Xs.T @ Ys
    YtY = float(Ys @ Ys)

    posterior_scores: List[Tuple[Tuple[int, ...], float, float]] = []
    thetas: List[np.ndarray] = []
    # Each entry: (model index tuple, score, log_prior); score is log10 BF
    # ('bf') or BIC ('bic').
    for size in range(1, max_model_size + 1):
        for combo in combinations(range(k), size):
            idx = list(combo)
            if method == "bf":
                inv_omega = XtX[np.ix_(idx, idx)] + np.eye(size) / prior_sd**2
                B = np.linalg.solve(inv_omega, XtY[idx])
                resid_ss = YtY - float(B @ inv_omega @ B)
                score = float(
                    -0.5 * np.log10(np.linalg.det(inv_omega))
                    - size * np.log10(prior_sd)
                    - (n / 2.0) * (np.log10(resid_ss) - np.log10(YtY))
                )
                log_prior = size * np.log10(prior_inclusion) + (k - size) * np.log10(
                    1.0 - prior_inclusion
                )
                theta = np.zeros(k)
                theta[idx] = B
            else:
                X_m = X_all[:, idx]
                XtWX = X_m.T @ (w[:, None] * X_m)
                XtWY = X_m.T @ (w * Y)
                try:
                    alpha = np.linalg.solve(XtWX, XtWY)
                except np.linalg.LinAlgError:
                    continue
                resid = Y - X_m @ alpha
                rss = float(np.sum(w * resid**2))
                score = n * np.log(rss / n) + size * log_n
                log_prior = size * np.log(prior_inclusion) + (k - size) * np.log(
                    1.0 - prior_inclusion
                )
                theta = np.zeros(k)
                theta[idx] = alpha
            posterior_scores.append((combo, score, log_prior))
            thetas.append(theta)

    if not posterior_scores:
        raise NumericalInstability(
            "MR-BMA: no models could be fit.",
            recovery_hint="Check the exposures for exact collinearity.",
        )

    if method == "bf":
        log_scores = np.array([s_[1] + s_[2] for s_ in posterior_scores]) * np.log(10.0)
    else:
        log_scores = np.array([-s_[1] / 2.0 + s_[2] for s_ in posterior_scores])
    log_scores -= log_scores.max()
    probs = np.exp(log_scores)
    probs /= probs.sum()
    bma = pd.Series(np.asarray(thetas).T @ probs, index=exposures)

    # Marginal inclusion
    marginal = np.zeros(k)
    for (combo, _, _), p in zip(posterior_scores, probs):
        marginal[list(combo)] += p
    marginal_series = pd.Series(marginal, index=exposures)

    # Top models table
    best_idx = np.argsort(-probs)[:20]
    rows = []
    for i in best_idx:
        combo = posterior_scores[i][0]
        rows.append(
            {
                "model": "+".join(exposures[j] for j in combo),
                "size": len(combo),
                ("log10_bf" if method == "bf" else "bic"): posterior_scores[i][1],
                "posterior_prob": float(probs[i]),
            }
        )
    best_models = pd.DataFrame(rows)

    return MRBMAResult(
        exposures=exposures,
        marginal_inclusion=marginal_series,
        best_models=best_models,
        model_priors=probs,
        model_averaged_estimate=bma,
        method=method,
    )
