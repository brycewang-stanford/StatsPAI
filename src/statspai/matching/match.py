"""
Matching estimators for observational causal inference.

Unified interface supporting orthogonal design choices:

- **distance**: how to measure unit similarity
  - ``'propensity'`` — logit propensity score (Rosenbaum & Rubin 1983)
  - ``'mahalanobis'`` — Mahalanobis distance (Rubin 1980)
  - ``'euclidean'`` — normalized Euclidean distance
  - ``'exact'`` — exact covariate values (no approximation)

- **method**: how to use those distances
  - ``'nearest'`` — k-nearest-neighbor matching
  - ``'stratify'`` — subclassification / stratification
  - ``'cem'`` — coarsened exact matching (Iacus, King & Porro 2012)

- **bias_correction**: Abadie-Imbens (2011) regression adjustment for
  matching discrepancies in nearest-neighbor matching.

Backward compatible: ``method='psm'``, ``method='mahalanobis'``, and
``method='cem'`` still work and map to the new parameter space.

References
----------
Rosenbaum, P.R. and Rubin, D.B. (1983). Biometrika, 70(1), 41-55.
Abadie, A. and Imbens, G.W. (2006). Econometrica, 74(1), 235-267.
Abadie, A. and Imbens, G.W. (2011). JBES, 29(1), 1-11.
Iacus, S.M., King, G., and Porro, G. (2012). Political Analysis, 20(1), 1-24.
King, G. and Nielsen, R. (2019). Political Analysis, 27(4), 435-454.
Cunningham, S. (2021). *Causal Inference: The Mixtape*. Yale University Press.
    Ch. 5: Matching and Subclassification. https://mixtape.scunning.com/
    [@rosenbaum1983central]
"""

import contextvars
import math
import operator
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

from .._input_validation import check_columns, weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._linalg import lstsq as _lstsq
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility, StatsPAIError
from . import _metric_tree
from . import _pair_constraints as _pc
from ._ai2016 import abadie_imbens_2016_ate_se, abadie_imbens_2016_se, caliper_deficient
from ._binary_fit import fit_binary_index
from ._matched_frame import (
    COL_WEIGHT,
    abadie_imbens_linear_se,
    abadie_imbens_se,
    attach_matched_frame,
    build_ate_matched_frame,
    build_matched_frame,
    build_stratum_matched_frame,
    common_support_mask,
    every_row_in_matched_data,
    matched_columns,
    neighbor_columns_in,
    psmatch2_se,
)
from ._neighbor_order import match_distances
from ._stata_lpoly import psmatch2_llr_smoothed_outcome
from ._subclass import COL_SUBCLASS, matched_set_ids

# ======================================================================
# Legacy method aliases → (distance, method) pairs
# ======================================================================
_LEGACY_MAP = {
    "psm": ("propensity", "nearest"),
    "mahalanobis": ("mahalanobis", "nearest"),
    "cem": (None, "cem"),
}

_VALID_DISTANCES = ("propensity", "mahalanobis", "euclidean", "exact")

#: A common-support rule that replaces ``common_support`` for the score-based
#: nearest / kernel / radius / llr paths: ``rule(pscore, treated) -> bool
#: mask`` (False = off support; only treated units may be set off). Set by
#: ``sp.psmatch2(trim=...)`` around its ``sp.match`` call, so the rule is
#: re-applied to the re-estimated score of every bootstrap replication.
_SupportRule = Callable[[np.ndarray, np.ndarray], np.ndarray]
_SUPPORT_RULE: "contextvars.ContextVar[Optional[_SupportRule]]" = (
    contextvars.ContextVar("statspai_match_support_rule", default=None)
)
_VALID_METHODS = ("nearest", "stratify", "cem", "kernel", "radius", "llr")

#: Local linear regression matching needs the kernel-weighted gaps
#: ``p_j - p_i`` to vary, or no slope is identified. A treated unit whose
#: weighted variance of the gaps is below this floor is set off support
#: and left out of the estimate (docs/dev/cleanroom/psmatch2.md, s. 3).
_LLR_MIN_VARIANCE = 1e-24
#: The same test relative to the weighted mean square of the gaps. The
#: variance is a difference of two mean squares, so when every control in
#: the window has the same score it comes out as rounding error of about
#: 1e-16 times their size rather than zero, which an absolute floor misses.
_LLR_MIN_RELATIVE_VARIANCE = 1e-10

#: Kernels for kernel / radius / LLR matching on the propensity score
#: (``_kernel_weight``). They are the usual compact kernels on [-1, 1] plus
#: the normal density, without normalising constants: each treated unit's
#: weights are divided by their sum, so a constant factor cancels.
_VALID_KERNELS = ("epan", "normal", "biweight", "uniform", "tricube")


def _positive_int(value: Any, *, name: str, context: str) -> int:
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise MethodIncompatibility(
            f"{context}: {name} must be a positive integer"
        ) from exc
    if isinstance(value, bool) or parsed < 1:
        raise MethodIncompatibility(f"{context}: {name} must be a positive integer")
    return int(parsed)


def _cem_bins(value: Any, covariates: List[str], *, context: str) -> Any:
    """Validate ``n_bins``: one count for every covariate, one per covariate
    (a sequence, or a mapping from name to a count or to the cut edges)."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        unknown = [k for k in value if k not in covariates]
        if unknown:
            raise MethodIncompatibility(
                f"{context}: n_bins names {unknown}, which are not covariates"
            )
        out: Dict[str, Any] = {}
        for name, spec in value.items():
            if isinstance(spec, (list, tuple, np.ndarray)):
                edges = np.asarray(spec, dtype=float)
                if edges.ndim != 1 or edges.size < 1 or np.any(np.diff(edges) <= 0):
                    raise MethodIncompatibility(
                        f"{context}: n_bins[{name!r}] must be increasing cut edges"
                    )
                out[name] = edges
            else:
                out[name] = _positive_int(
                    spec, name=f"n_bins[{name!r}]", context=context
                )
        return out
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != len(covariates):
            raise MethodIncompatibility(
                f"{context}: n_bins has {len(value)} entries for "
                f"{len(covariates)} covariates"
            )
        return {
            name: _positive_int(v, name=f"n_bins[{name!r}]", context=context)
            for name, v in zip(covariates, value)
        }
    return _positive_int(value, name="n_bins", context=context)


def _open_unit_float(value: Any, *, name: str, context: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: {name} must be finite and in the open interval (0, 1)"
        ) from exc
    if not np.isfinite(parsed) or not (0.0 < parsed < 1.0):
        raise MethodIncompatibility(
            f"{context}: {name} must be finite and in the open interval (0, 1)"
        )
    return parsed


def _positive_float(value: Any, *, name: str, context: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: {name} must be finite and positive"
        ) from exc
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise MethodIncompatibility(f"{context}: {name} must be finite and positive")
    return parsed


def _coerce_column_list(value: Any, *, name: str, context: str) -> List[str]:
    if isinstance(value, str):
        return [value]
    try:
        cols = list(value)
    except TypeError as exc:
        raise MethodIncompatibility(
            f"{context}: {name} must be a column name or a list of column names"
        ) from exc
    if not all(isinstance(col, str) for col in cols):
        raise MethodIncompatibility(
            f"{context}: {name} must contain only column-name strings"
        )
    return cols


def _kernel_weight(u: np.ndarray, kernel: str) -> np.ndarray:
    """Un-normalised kernel weight K(u); 0 outside [-1, 1] (save 'normal').

    The compact kernels are written without their normalising constants,
    which cancel once the weights of a treated unit are scaled to sum one
    (see ``docs/dev/cleanroom/psmatch2.md``).  The window is closed:
    ``|u| = 1`` is inside, where the uniform kernel weighs 1 and the other
    compact kernels weigh 0.  ``'normal'`` is the standard normal density
    and has unbounded support.

    Raises
    ------
    MethodIncompatibility
        For a kernel name outside :data:`_VALID_KERNELS`.
    """
    z = np.abs(np.asarray(u, dtype=float))
    inside = z <= 1.0
    if kernel == "normal":
        return np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    if kernel == "uniform":
        return np.where(inside, 1.0, 0.0)
    if kernel == "epan":
        return np.where(inside, 1.0 - z**2, 0.0)
    if kernel == "biweight":
        return np.where(inside, (1.0 - z**2) ** 2, 0.0)
    if kernel == "tricube":
        return np.where(inside, (1.0 - z**3) ** 3, 0.0)
    raise MethodIncompatibility(f"unknown kernel '{kernel}'")


# ======================================================================
# Public API
# ======================================================================


@_expands_categorical("covariates")
@every_row_in_matched_data
@weight_rule("match", weights=("sampling_weights", "weights"))
def match(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    *,
    # --- new orthogonal API ---
    distance: Optional[str] = None,
    method: str = "nearest",
    # --- matching parameters ---
    estimand: str = "ATT",
    n_matches: int = 1,
    caliper: Optional[float] = None,
    caliper_scale: str = "raw",
    replace: bool = True,
    ties: str = "all",
    tie_tolerance: float = 0.0,
    m_order: str = "smallest_min_dist",
    mahalanobis_cov: str = "pooled",
    exact: Optional[Union[str, Sequence[str]]] = None,
    covariate_calipers: Optional[Mapping[str, float]] = None,
    mahvars: Optional[Union[str, Sequence[str]]] = None,
    bias_correction: bool = False,
    # --- propensity score specification ---
    ps_poly: int = 1,
    ps_model: str = "logit",
    pscore: Optional[str] = None,
    strata: Optional[str] = None,
    # --- common support ---
    common_support: str = "none",
    # --- kernel / radius matching ---
    kernel: str = "epan",
    bwidth: float = 0.06,
    se_method: str = "auto",
    ai_matches: int = 1,
    bootstrap_reps: int = 200,
    bootstrap_seed: Optional[int] = None,
    llr_stata_compat: bool = False,
    # --- stratification parameters ---
    n_strata: int = 5,
    # --- CEM parameters ---
    n_bins: Optional[Union[int, Sequence[int], Mapping[str, Any]]] = None,
    # --- inference ---
    alpha: float = 0.05,
    # --- design ---
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    sampling_weights: Optional[str] = None,
    k2k: bool = False,
    design: Any = None,
    ratio_order: str = "unit",
) -> CausalResult:
    """
    Estimate treatment effect using matching.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Binary treatment variable (0/1).
    covariates : list of str
        Variables to match on.
    distance : str, optional
        Distance metric: 'propensity', 'mahalanobis', 'euclidean', 'exact'.
        Default is 'propensity' for method='nearest'/'stratify'.
    method : str, default 'nearest'
        Matching algorithm: 'nearest', 'stratify', 'cem', 'kernel',
        'radius', 'llr'.  Legacy values 'psm', 'mahalanobis' also accepted.

        ``'llr'`` is local linear regression matching (Heckman, Ichimura &
        Todd 1997): each treated unit's counterfactual is the intercept of a
        kernel-weighted degree-1 regression of the control outcome on the
        propensity gap.  Note that Stata ``psmatch2 ..., llr`` with its
        *default* Epanechnikov kernel does not run this estimator — it
        substitutes nearest-neighbour matching on an ``lpoly``-smoothed
        outcome.  Pass ``kernel='tricube'`` to reproduce psmatch2's own LLR
        routine; ``kernel='epan'`` runs genuine LLR here and warns about the
        divergence.
    estimand : str, default 'ATT'
        Target estimand: 'ATT' or 'ATE'. The ATE is available for
        nearest-neighbour matching (both arms are matched), for
        ``method='stratify'`` and for ``method='cem'`` (cells weighted by
        their size rather than by their number of treated units).
    n_matches : int, default 1
        Number of nearest-neighbor matches per unit.
    caliper : float, optional
        Maximum distance for a valid match. Units left without a match are
        excluded with a warning; if no unit at all finds one the call
        raises ``DataInsufficient``. Not read by ``method='kernel'`` or
        ``method='llr'`` (the kernel bandwidth is ``bwidth``), as in Stata
        ``psmatch2``; passing it there warns and sets
        ``model_info['caliper_ignored']``.
    caliper_scale : {'raw', 'sd'}, default 'raw'
        ``'raw'`` reads ``caliper`` on the scale of the distance (Stata
        ``psmatch2 , caliper()``); ``'sd'`` in standard deviations of the
        propensity score over the full sample (``MatchIt``'s
        ``std.caliper = TRUE``), which needs ``distance='propensity'``.
        It applies to nearest-neighbour matching and to the radius of
        ``method='radius'`` (Stata has no SD caliper; the result equals
        ``psmatch2 , radius caliper()`` at the width ``caliper * sd``).
    replace : bool, default True
        Match with replacement (nearest-neighbor only).
    ties : {'all', 'first', 'matchit'}, default 'all'
        What to do, under matching with replacement, when more units are
        exactly as close as the ``n_matches``-th nearest. ``'all'`` keeps
        every one of them and splits the weight, as Stata ``teffects`` and
        R ``Matching::Match`` do, so the estimate does not depend on the
        order of the rows. ``'first'`` keeps the lowest row label in
        ``data.index`` (the first in data order on a frame with a fresh
        index, also when the rows are sorted afterwards), the
        rule of Stata ``psmatch2`` without its ``ties`` option; a warning
        then says how many units were affected. With continuous covariates
        there are no exact ties and the two agree. Before 1.39 the default
        was ``'first'``. Without replacement both take the first free
        control in that order; it is also the rule of ``arm::matching``
        (with ``m_order='data'``) and of ``MatchIt`` on a distance matrix.
        ``'matchit'`` picks the control that R ``MatchIt::matchit(method =
        "nearest")`` picks on a propensity score, with or without
        replacement. MatchIt lists all units by score, equal scores in data
        order, and compares the closest control on either side of the
        treated unit: at equal distance the one fewer places away in the list
        wins, then the left one. It is not the first or the last control of
        a tie. Use it to reproduce a MatchIt sample (with
        ``m_order='largest'``, its default order, and ``ratio_order='rounds'``
        for several matches); it needs ``estimand='ATT'`` and the score as
        the distance.
    tie_tolerance : float, default 0
        With ``ties='all'``, how far apart two scaled squared distances may
        be and still count as tied.
    exact : str or list of str, optional
        Nearest-neighbour matching only: a unit may be matched only to units
        with the same values of these columns (R ``MatchIt::matchit(exact =
        ~ ...)``). The distance (propensity score, Mahalanobis, ...) then
        picks the nearest unit inside each cell. A treated unit whose cell
        holds no control goes unmatched and is left out of the estimate,
        with the warning for incomplete coverage;
        ``model_info['n_treated_without_exact_control']`` counts them. The
        columns need not be among ``covariates``; the propensity score is
        fitted on ``covariates`` only.
    covariate_calipers : dict, optional
        Nearest-neighbour matching only: ``{column: width}``. A pair is
        allowed only when the two units are within ``width`` of each other
        on every listed column -- the named entries of MatchIt's
        ``caliper = c(age = 0.25)``. ``caliper_scale='sd'`` reads the widths
        in standard deviations of each column over the matching sample
        (MatchIt's default ``std.caliper = TRUE``); ``'raw'`` on the
        column's own scale. ``caliper`` still applies to the distance.
    mahvars : str or list of str, optional
        Nearest-neighbour propensity-score matching only: match on the
        Mahalanobis distance of these columns (pooled within-arm
        covariance), and use the propensity score fitted on ``covariates``
        only through ``caliper``, which then applies to the score -- R
        ``matchit(..., mahvars = ~ ...)``. ``m_order='largest'`` /
        ``'smallest'`` still order the treated units by the score. The
        Abadie-Imbens conditional variances keep using the score to find
        same-arm neighbours, and ``se_method='abadie_imbens_2016'`` (which
        assumes matching on the score alone) is refused with any of
        ``exact`` / ``covariate_calipers`` / ``mahvars``.

        With any of these three options the distance matrix is searched
        row by row instead of through the sorted-score or k-d tree search,
        which is slower on large samples but gives the same matches as the
        unconstrained search would on the allowed pairs.
    bias_correction : bool, default False
        Apply Abadie-Imbens (2011) bias correction via regression
        adjustment on the matching discrepancy. The regression of the
        outcome on ``covariates`` is fitted on the units used as matches,
        weighted by the number of times each is used, as in
        ``Matching::Match(BiasAdjust = TRUE)``; through 1.39.6 it was an
        unweighted fit on the whole pool. The standard error is the
        conditional one of ``se_method`` and does not change.
    ps_model : {'logit', 'probit'}, default 'logit'
        The binary model for the propensity score. ``'probit'`` is the
        treatment model of Stata ``teffects psmatch (y) (d x, probit)`` and
        the default of Stata ``psmatch2``.
    pscore : str, optional
        A column that already holds the propensity score (or any index the
        matching should run on, such as the linear predictor): Stata
        ``psmatch2 d, pscore(varname)``. No treatment model is fitted;
        ``covariates`` are used for the balance table only, and
        ``ps_model`` / ``ps_poly`` are ignored. The standard error treats
        the score as known, so ``se_method='abadie_imbens_2016'``, which
        charges for the estimation of the score, is refused.
    strata : str, optional
        With ``method='stratify'``: a column that holds the stratum of
        every row (the blocks of :func:`sp.pscore`), used in place of the
        ``n_strata`` quantiles of the score. Rows where it is missing are
        left out. This is Becker and Ichino's ``atts``.
    ps_poly : int, default 1
        Polynomial degree for the propensity score model.
        ``ps_poly=1`` uses linear terms only.
        ``ps_poly=2`` adds all squared terms and pairwise interactions.
        ``ps_poly=3`` adds cubic terms as well.
        Higher-order specifications are standard practice; see
        Cunningham (2021, Ch. 5) for worked examples with
        ``age + age^2 + age^3 + educ + educ^2 + educ*re74``.
    common_support : {'none', 'minmax'}, default 'none'
        Common-support trimming for nearest-neighbor matching.
        ``'none'`` (default) matches every treated unit and leaves the
        point estimate unchanged.  ``'minmax'`` mirrors Stata
        ``psmatch2 , common``: treated units whose propensity score falls
        outside the [min, max] range of the control scores are dropped
        before matching and the ATT is taken over the on-support treated.
        The matched-sample frame (``result.matched_data``) records the
        common-support flag in ``_support`` either way. The rule trims
        treated units only, so it is refused with ``estimand='ATE'``.
    kernel : str, default 'epan'
        Kernel type for ``method='kernel'`` — one of ``'epan'``,
        ``'normal'``, ``'biweight'``, ``'uniform'``, ``'tricube'`` (matches
        Stata ``psmatch2 , kerneltype()``).  Ignored for other methods.
    bwidth : float, default 0.06
        Kernel bandwidth on the propensity score for ``method='kernel'``
        (Stata's ``bwidth()`` default).  For ``method='radius'`` the
        bandwidth is taken from ``caliper`` instead.
    se_method : str, default 'auto'
        Standard-error estimator: one of ``'auto'``, ``'ai'``,
        ``'psmatch2'``, ``'abadie_imbens'``, ``'abadie_imbens_2016'``,
        ``'bootstrap'``.  Measured over 36 designs x 1000 replications by
        ``benchmarks/matching_se_coverage.py`` (the ratios below are
        reported SE / true sampling SD; 1.00 is correctly sized):

        ========================  ===========  ==================
        option                    SE ratio     coverage (nom. .95)
        ========================  ===========  ==================
        ``'ai'``                  0.56 - 0.91  0.71 - 0.92
        ``'psmatch2'``            1.50 - 1.69  0.994 - 1.000
        ``'abadie_imbens'``       0.95 - 1.04  0.905 - 0.956
        ``'abadie_imbens_2016'``  not on the grid (see below)
        ``'bootstrap'``           0.95 - 1.23  0.933 - 1.000
        ========================  ===========  ==================

        ``'ai'`` is the simple matched-pair SE (the historical default for
        nearest-neighbour matching). **It is anti-conservative**: it treats
        matched pairs as independent and ignores the extra variance from
        reusing controls under matching with replacement, and never reaches
        nominal coverage on the grid above. ``'psmatch2'`` is Stata
        psmatch2's homoskedastic analytic ATT SE
        ``sqrt(var1/N1 + var0*Σw²/N1²)``; it errs the other way, so use it
        to reproduce Stata rather than to size a test. ``'abadie_imbens'``
        is the Abadie-Imbens (2006) heteroskedasticity-robust SE (Stata
        ``psmatch2 , ai(J)``), with ``J = ai_matches`` within-arm matches.
        It is the only option measured to be correctly sized across the
        grid and is the recommended choice for nearest-neighbour
        inference.
        ``'abadie_imbens_2016'`` is the Abadie-Imbens (2016) variance for
        matching on an *estimated* propensity score: the Abadie-Imbens
        (2006) population-ATT variance corrected for the sampling
        variability of the logit coefficients,
        ``sigma^2 - c'V_gamma c + d'V_gamma d``.  It is what Stata
        ``teffects psmatch (y) (t x, logit), atet vce(robust, nn(J+1))``
        reports (StatsPAI's ``ai_matches=J`` same-arm neighbours *plus the
        unit itself* is Stata's ``nn(J+1)``; the default ``J=1`` is Stata's
        default ``nn(2)``) and reproduces it at rel 7e-8 on
        ``sp.datasets.nsw_dw()``: 621.79 against 643.35 for
        ``'abadie_imbens'``.  The two differ for two documented reasons --
        this one targets the population rather than the sample ATT, and
        only this one charges for the estimated score (on NSW-DW the score
        term ``-c'Vc + d'Vd`` is *negative*, which is why the corrected SE
        is the smaller one).  It requires ``distance='propensity'``,
        nearest-neighbour matching and ``bias_correction=False``; the
        formula's terms are returned in
        ``model_info['ai2016_components']``.  With ``estimand='ATE'`` it is
        the ATE counterpart ``sigma^2 - c'V_gamma c`` that ``teffects
        psmatch, ate`` reports (estimating the score can only lower the
        variance of the ATE); that needs ``ties='all'`` and matching with
        replacement. For the ATT and the ATE alike a caliper is a
        condition every unit of either arm has to meet --
        ``max(n_matches, ai_matches + 1)`` opposite-arm units and
        ``ai_matches + 1`` other same-arm units within it -- and, as in
        Stata, the call stops when one does not.  Not on the coverage grid
        above.
        ``'bootstrap'`` is an arm-stratified nonparametric bootstrap that
        re-estimates the propensity score in every replication, so unlike the
        analytic options it accounts for the sampling variability of the
        fitted score.  It is the default (and the only valid choice) for
        ``method='llr'``, where local linear weights can be negative and
        Stata psmatch2 itself reports no standard error.  Abadie & Imbens
        (2008) show the bootstrap is *not* valid for nearest-neighbour
        matching with a fixed number of matches; requesting it there warns.
        ``'auto'`` (the default) resolves to ``'abadie_imbens'`` for
        nearest-neighbour matching, ``'psmatch2'`` for kernel / radius, and
        ``'bootstrap'`` for ``'llr'``. For kernel and radius matching the
        ``'psmatch2'`` default is the number Stata reports, not a sized
        one: in a design where the covariates explain half of the outcome
        variance it averaged 1.5 times the sampling standard deviation
        (95% intervals covered 99.6%), while ``se_method='bootstrap'`` was
        within 4% (``tests/reliability/se_screen/causal/matching.py``).

        Every analytic option takes the propensity score as given. A score
        estimated on the same sample balances the covariates better than
        the true one, so these standard errors are conservative for
        score-based matching, stratification and full matching (1.2 to 1.5
        times the sampling standard deviation in the same design; in band
        when the true score is supplied through ``pscore=``).
        ``'abadie_imbens_2016'`` and ``'bootstrap'`` account for the
        estimation of the score.

        With ``estimand='ATE'`` (nearest-neighbour matching) the options
        are the ATE counterparts, all symmetric in the two arms:
        ``'abadie_imbens'`` (and ``'auto'``) is the Abadie-Imbens (2006)
        conditional variance ``sum_i c_i^2 sigma^2(X_i)`` of the estimator
        written as ``sum_i c_i Y_i`` (``c_i = (2 D_i - 1)(1 + K_M(i)) / N``
        when every unit is matched), with ``sigma^2(X_i)`` estimated from
        the ``ai_matches`` nearest same-arm units in the metric the
        matching runs on. With ``ai_matches=1`` it is what
        ``Matching::Match(estimand = "ATE", sample = TRUE, Var.calc = 1)``
        reports (reproduced to 12 digits on the score and on a Mahalanobis
        distance). It takes the matching variable as given: on an
        *estimated* propensity score it is conservative, because
        estimating the score lowers the variance of the ATE (Abadie and
        Imbens 2016), and ``'abadie_imbens_2016'`` is the variance that
        accounts for it. ``'abadie_imbens_pop'`` is the population variance
        of ``Matching::Match``'s default (``sample = FALSE``,
        ``Var.calc = 0``; needs every unit matched); ``'ai'`` combines the
        matched-pair variances of the two legs; ``'bootstrap'`` is as
        above. ``'psmatch2'`` is defined for the ATT only.

        ``method='stratify'`` and ``method='cem'`` accept ``'auto'`` (the
        within-cell variance, recorded as ``'analytic'``; for the CEM ATT
        each arm's variance is pooled over the cells, and through 1.43.1
        it was taken around the arm's overall mean, which made the
        standard error about 1.4 times too large when the cells predict
        the outcome) and ``'bootstrap'``; ``distance='exact'`` accepts
        ``'auto'`` / ``'ai'`` (the matched-pair SE) and ``'bootstrap'``.
        Other values are refused there rather than ignored.

        A standard error that cannot be estimated (a single matched unit,
        a stratum with one unit in an arm) is ``NaN``, with ``NaN`` p-value
        and interval and a warning that names the reason.

        Through 1.39.3 the standard error of the ATE was the matched-pair
        SE of the treated-to-control leg alone (the ATT's ``'ai'``),
        whatever ``se_method`` said, and it changed when the arms were
        relabelled.

        The default treats the matching variable as given. When that
        variable is a propensity score estimated on the same data, this is
        conservative for the ATE: in one simulated design the default
        standard error averaged 1.3 times the sampling standard deviation
        (95% intervals covered 99%), while ``'abadie_imbens_2016'``, which
        adds the correction for the estimated score and is what Stata
        ``teffects psmatch`` reports, averaged 1.02 times (coverage
        94.7%). Pass ``se_method='abadie_imbens_2016'`` for propensity
        score matching with replacement when its conditions hold
        (``ties='all'``, no bias correction, no user-supplied ``pscore``,
        no binding caliper). The default is kept the same for the ATT and
        the ATE, and for every distance, so that one rule applies.

        The default estimates each unit's conditional variance from its
        ``J`` nearest same-arm units. Same-arm units tied with the ``J``-th
        nearest follow ``ties``, as the matches do: under ``ties='all'``
        (the default) every tied unit counts, which is ``psmatch2 , ai(J)
        ties``, and the standard error does not depend on row order
        (1178.209 on ``MatchIt::lalonde`` in any order, Stata's number under
        ``set type double``; under Stata's default ``float`` storage of the
        conditional variance it differs by 1e-8). Under ``ties='first'``
        the earliest rows are kept, which is ``psmatch2 , ai(J)`` without
        ``ties``.

        .. versionchanged:: 1.39.7
           Through 1.39.6 the same-arm units were always taken in row
           order, even under ``ties='all'``, so the default standard error
           changed with the order of the rows (1174 to 1198 on Lalonde).

        .. versionchanged:: 1.22
           ``'auto'`` resolved to ``'ai'`` before 1.22, so **default
           nearest-neighbour standard errors change** (they get larger, by
           roughly 1/0.56 to 1/0.91). Point estimates are untouched. Pass
           ``se_method='ai'`` to recover the old numbers.
    ai_matches : int, default 1
        Number of within-arm matches ``J`` used by the
        ``se_method='abadie_imbens'`` conditional-variance estimate
        (Stata's ``ai(J)``).  Under ``se_method='abadie_imbens_2016'`` the
        same-arm set is the unit plus its ``J`` nearest same-arm units,
        ties included -- Stata ``teffects ..., vce(robust, nn(J+1))``.
    bootstrap_reps : int, default 200
        Number of bootstrap replications for ``se_method='bootstrap'``.
    bootstrap_seed : int, optional
        Seed for the bootstrap resampler.  Pass one for reproducible
        standard errors.
    n_strata : int, default 5
        Number of strata for method='stratify'.
    n_bins : int, sequence or dict, optional
        Coarsening for method='cem'. An integer is the number of
        equal-width bins used for every covariate. The default follows
        the ``cem`` packages for R and Stata: Sturges' rule gives
        ``ceil(log2(n) + 1)`` cut points from the minimum to the maximum,
        hence one bin fewer, and a bin is closed on the right. A sequence
        gives the number per covariate, in the order of ``covariates``; a
        dict maps a covariate to its number of bins or to its increasing
        cut edges (``{'age': [25, 40, 65], 'female': 2}``), and covariates
        it does not name use Sturges' rule. A 0/1 covariate needs two bins
        to be matched exactly. ``cem`` itself counts cut points, not bins:
        its ``x(#k)`` is ``n_bins=k - 1``, and ``x(#2)`` does not split
        ``x`` at all.
    alpha : float, default 0.05
        Significance level.
    weights : str, optional
        Frequency weights (Stata ``[fw=]``): positive integers, each row
        standing for that many identical observations.
    cluster : str, optional
        Not supported; raises with pointers to estimators that are.
    sampling_weights : str, optional
        Sampling (survey) weights, R ``MatchIt``'s ``s.weights``, for
        nearest-neighbour matching (ATT / ATC). The propensity score is the
        logit weighted by them (unless ``pscore=`` is given), matching is
        unchanged, and the effect is the weighted difference in means of
        the matched sample with weights ``matching weight * sampling
        weight``. Its standard error is the one MatchIt's documentation
        prescribes: cluster-robust on matched sets
        (``sandwich::vcovCL``) without replacement, ``HC3`` with
        replacement; it does not account for estimating the score.
        Equals MatchIt 4.7.2 + sandwich to 1e-9
        (``tests/reference_parity/test_match_sweights_parity.py``). To
        reproduce MatchIt's matches pass ``m_order='largest'``.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows), for nearest-neighbour matching (ATT / ATC).
        The design weights play the role of ``sampling_weights=`` (weighted
        propensity score, effect = weighted difference in means of the
        matched sample with weights ``matching weight * design weight``);
        the standard error is the survey linearisation of that regression
        over strata / PSUs / fpc, with the matched rows as a domain of the
        full design and the matching weights treated as fixed -- R
        ``svyglm(y ~ d, subset(design, matched))`` after ``MatchIt`` with
        ``s.weights``, the recipe of MatchIt's documentation (equal to it,
        ``tests/reference_parity/test_match_design_parity.py``). t
        intervals on the design df. Like ``sampling_weights=``, it does
        not account for estimating the score or for the matching. Other
        methods have no influence function here and are refused; use
        ``sp.ipw`` / ``sp.aipw`` / ``sp.tmle`` with ``design=``.

        .. versionadded:: 1.40.0
    k2k : bool, default False
        ``method='cem'`` only: after the coarsening, match 1:1 without
        replacement inside each cell on the Mahalanobis distance of the
        original covariates, in data order, and drop unmatched units (R
        ``MatchIt``'s ``method = "cem", k2k = TRUE``). The pairs equal
        MatchIt's given the same cells
        (``tests/reference_parity/test_cem_k2k_parity.py``). Balance on
        the coarsened distribution is measured by :func:`sp.l1_imbalance`.
    ratio_order : {'unit', 'rounds'}, default 'unit'
        Nearest-neighbour matching without replacement with
        ``n_matches=k > 1`` only: how the ``k`` controls are handed out.
        ``'unit'`` visits the treated units once, in the ``m_order``
        order, and each takes its ``k`` nearest unused controls at its
        turn. ``'rounds'`` is R ``MatchIt``'s ``ratio = k``: ``k`` passes
        over the treated units in the ``m_order`` order, each taking one
        control per pass, so a unit's second control is chosen only after
        every unit has had its first; a treated unit left unmatched in the
        first pass is dropped, one that finds no control in a later pass
        keeps the ones it has. The two agree for ``k = 1``. They differ
        when controls are contested, most of all when there are fewer than
        ``k`` per treated unit. Not available with the dynamic orders
        ``m_order='closest'`` / ``'farthest'``. Equal distances are broken
        by data order in both; MatchIt's tie order is an artefact of its
        sorted scan, so the matched sets equal MatchIt's only when the
        distances have no ties.

        .. versionadded:: 1.48.0

    Returns
    -------
    CausalResult

    Notes
    -----
    The default estimand is the ATT. Stata ``teffects psmatch`` defaults
    to the ATE: pass ``estimand='ATE'`` for the same point estimate, and
    see the standard-error options above for the variance that charges
    for the estimated score, which is the one ``teffects psmatch``
    reports.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> df = pd.DataFrame({'age': rng.integers(20, 60, n),
    ...                    'edu': rng.integers(8, 18, n),
    ...                    'exp': rng.normal(10, 5, n)})
    >>> logit = -3 + 0.03 * df['age'] + 0.1 * df['edu']
    >>> df['training'] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    >>> df['wage'] = (5 + 1.5 * df['training'] + 0.05 * df['age']
    ...               + 0.3 * df['edu'] + 0.1 * df['exp'] + rng.normal(size=n))

    >>> # Propensity score matching (default)
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu', 'exp'])
    >>> type(result).__name__
    'CausalResult'

    >>> # Mahalanobis distance + bias correction
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu', 'exp'],
    ...                   distance='mahalanobis', bias_correction=True)

    >>> # Exact matching
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu'],
    ...                   distance='exact')

    >>> # Propensity score stratification (5 strata)
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu', 'exp'],
    ...                   method='stratify', n_strata=5)

    >>> # CEM
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu'],
    ...                   method='cem')

    >>> # Quadratic PS model (Cunningham 2021, Ch. 5 style)
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu', 'exp'],
    ...                   ps_poly=2)

    >>> # Without-replacement matching
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu'],
    ...                   replace=False)

    >>> # Legacy API still works
    >>> result = sp.match(df, y='wage', treat='training',
    ...                   covariates=['age', 'edu'], method='psm')
    """
    if cluster is not None:
        raise MethodIncompatibility(
            "sp.match: cluster-robust matching inference is not available. "
            "Abadie-Imbens matching variances assume independent units, and "
            "neither Stata's teffects nnmatch / psmatch nor R's Matching "
            "offers a cluster option to check one against.",
            recovery_hint=(
                "For clustered data use a weighting estimator with verified "
                "cluster SEs: sp.aipw(..., cluster=), sp.ipw(..., cluster=, "
                "se_method='sandwich') or sp.tmle(..., cluster=)."
            ),
            alternative_functions=["sp.aipw", "sp.ipw", "sp.tmle"],
        )
    spec: Dict[str, Any] = dict(
        y=y,
        treat=treat,
        covariates=covariates,
        distance=distance,
        method=method,
        estimand=estimand,
        n_matches=n_matches,
        caliper=caliper,
        caliper_scale=caliper_scale,
        replace=replace,
        ties=ties,
        tie_tolerance=tie_tolerance,
        m_order=m_order,
        mahalanobis_cov=mahalanobis_cov,
        exact=exact,
        covariate_calipers=covariate_calipers,
        mahvars=mahvars,
        bias_correction=bias_correction,
        ps_poly=ps_poly,
        ps_model=ps_model,
        pscore=pscore,
        strata=strata,
        common_support=common_support,
        kernel=kernel,
        bwidth=bwidth,
        se_method=se_method,
        bootstrap_reps=bootstrap_reps,
        ai_matches=ai_matches,
        bootstrap_seed=bootstrap_seed,
        llr_stata_compat=llr_stata_compat,
        n_strata=n_strata,
        n_bins=n_bins,
        alpha=alpha,
    )
    if ratio_order != "unit":
        # only when set, so the provenance record of a default call is as before
        spec["ratio_order"] = ratio_order
    if k2k:
        if str(method).lower() != "cem":
            raise MethodIncompatibility(
                "sp.match: k2k=True applies to method='cem'.",
                recovery_hint="Use method='cem', k2k=True.",
            )
        if weights is not None or sampling_weights is not None:
            raise MethodIncompatibility(
                "sp.match: k2k=True is not combined with weights.",
            )
        from ._cem_extras import match_cem_k2k

        def _fit_k2k(frame: pd.DataFrame, sp_: Dict[str, Any]) -> CausalResult:
            return MatchEstimator(data=frame, **sp_).fit()

        return match_cem_k2k(data, spec, _fit_k2k)
    if design is not None:
        from ..survey.linearization import check_design
        from ._sampling_weights import match_sampling_weighted

        svy = check_design(
            design, data, function="sp.match", weights=weights, cluster=cluster
        )
        if sampling_weights is not None or k2k:
            raise MethodIncompatibility(
                "sp.match: design= already carries the sampling weights; "
                "sampling_weights= / k2k= cannot be given as well.",
                recovery_hint="Drop sampling_weights= (the design weights "
                "are used as MatchIt s.weights).",
            )
        if not data.index.is_unique:
            raise MethodIncompatibility(
                "sp.match: design= needs a unique data index to place the "
                "matched rows in the design.",
                recovery_hint="reset_index() the data before sp.svydesign.",
            )

        def _fit_d(frame: pd.DataFrame, sp_: Dict[str, Any]) -> CausalResult:
            return MatchEstimator(data=frame, **sp_).fit()

        return match_sampling_weighted(
            data.assign(__svy_weight__=svy.weights),
            "__svy_weight__",
            spec,
            _fit_d,
            design=svy,
        )
    if sampling_weights is not None:
        if weights is not None:
            raise MethodIncompatibility(
                "sp.match: pass frequency weights (weights=) or sampling "
                "weights (sampling_weights=), not both.",
                recovery_hint="Survey data: use sampling_weights= alone.",
            )
        from ._sampling_weights import match_sampling_weighted

        def _fit(frame: pd.DataFrame, sp_: Dict[str, Any]) -> CausalResult:
            est = MatchEstimator(data=frame, **sp_)
            return est.fit()

        return match_sampling_weighted(data, sampling_weights, spec, _fit)
    if weights is not None:
        return _match_frequency_weighted(data, weights, **spec)
    estimator = MatchEstimator(data=data, **spec)
    return _with_provenance(estimator.fit(), estimator, data, spec)


#: Arguments left out of the provenance record.
_NOT_IN_PROVENANCE = ("pscore", "strata", "bootstrap_seed", "llr_stata_compat")


def _with_provenance(
    _result: CausalResult,
    estimator: "MatchEstimator",
    data: pd.DataFrame,
    spec: Dict[str, Any],
) -> CausalResult:
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        params = {k: v for k, v in spec.items() if k not in _NOT_IN_PROVENANCE}
        params["covariates"] = list(estimator.covariates)
        _attach_prov(
            _result,
            function="sp.matching.match",
            params=params,
            data=data,
            overwrite=False,
        )
    except (AttributeError, TypeError, KeyError, ValueError):  # pragma: no cover
        # Provenance is decoration: a result object that cannot carry it is
        # still a valid estimate. Narrow rather than bare so a genuine bug
        # inside attach_provenance still surfaces.
        pass
    return _result


# ======================================================================
# MatchEstimator
# ======================================================================


class _LazyDistance:
    """Row access to a distance matrix computed in cached blocks."""

    #: Cells per cached block (~128 MB of float64), so the block holds
    #: fewer rows as the control pool grows.
    _CELLS = 1 << 24

    def __init__(
        self,
        compute: Any,
        shape: Tuple[int, int],
        points: Any = None,
        cache_rows: Optional[int] = None,
    ) -> None:
        self._compute = compute
        self.shape = shape
        #: Builds the k-d tree search over the same distances
        #: (:mod:`._metric_tree`); returns ``None`` where it does not apply.
        self.points = points
        self._BLOCK = max(1, min(2048, self._CELLS // max(shape[1], 1)))
        #: Rows computed per ``dist[i]`` miss. Rows read in sequence share a
        #: block; rows read in an arbitrary order (matching without
        #: replacement) are computed one at a time (``cache_rows=1``).
        self._CACHE = self._BLOCK if cache_rows is None else max(1, int(cache_rows))
        self._start = -1
        self._rows: Optional[np.ndarray] = None

    def __getitem__(self, i: int) -> np.ndarray:
        i = int(i)
        if self._rows is None or not (self._start <= i < self._start + len(self._rows)):
            self._start = (i // self._CACHE) * self._CACHE
            stop = min(self._start + self._CACHE, self.shape[0])
            self._rows = self._compute(np.arange(self._start, stop))
        row: np.ndarray = self._rows[i - self._start]
        return row

    def blocks(self) -> Iterator[np.ndarray]:
        """The matrix as consecutive row blocks, none of them cached."""
        for start in range(0, self.shape[0], self._BLOCK):
            stop = min(start + self._BLOCK, self.shape[0])
            yield self._compute(np.arange(start, stop))


def _match_frequency_weighted(
    data: pd.DataFrame, weights: str, **kwargs: Any
) -> CausalResult:
    """Frequency weights: each row stands for ``w`` identical observations.

    This is Stata's ``[fw=]`` -- the only weight ``teffects nnmatch`` /
    ``psmatch`` accept -- and it is exactly an expansion of the data, which
    is how it is computed. Non-integer weights are refused here; sampling
    weights go to ``sampling_weights=`` (:mod:`._sampling_weights`).
    """
    check_columns(
        data,
        {"weights": weights},
        function="sp.match",
        extra_diagnostics={"weights": weights},
    )
    w = data[weights].to_numpy(dtype=float)
    ok = np.isfinite(w)
    if np.any(w[ok] < 1) or np.any(w[ok] != np.round(w[ok])):
        raise MethodIncompatibility(
            "sp.match: weights= are frequency weights (Stata [fw=]) and must "
            "be positive integers (teffects nnmatch / psmatch refuse "
            "[pw=]).",
            recovery_hint=(
                "For survey weights pass them as sampling_weights= (MatchIt "
                "s.weights; nearest-neighbour ATT), or use sp.ipw(..., "
                "weights=, se_method='sandwich'), sp.aipw(..., weights=) or "
                "sp.tmle(..., weights=)."
            ),
            alternative_functions=["sp.ipw", "sp.aipw", "sp.tmle"],
        )
    keep = data.loc[ok]
    reps = w[ok].astype(int)
    expanded = keep.loc[keep.index.repeat(reps)].reset_index(drop=True)
    # Which observation each row is a copy of. A copy has the same outcome
    # as its original, so it cannot serve as the same-arm neighbour from
    # which the Abadie-Imbens variance estimates sigma^2(X): every squared
    # gap would be zero.
    origin = np.repeat(np.arange(len(keep)), reps)
    estimator = MatchEstimator(data=expanded, **kwargs)
    estimator._origin = origin
    result = _with_provenance(estimator.fit(), estimator, expanded, kwargs)
    if isinstance(getattr(result, "model_info", None), dict):
        result.model_info["frequency_weights"] = weights
        result.model_info["n_rows_before_expansion"] = int(len(keep))
    return result


#: A covariance matrix is rank deficient when an eigenvalue of the
#: corresponding correlation matrix is below this fraction of the largest.
_MAHALANOBIS_RANK_TOL = 1e-10


def _mahalanobis_inverse(cov: np.ndarray) -> np.ndarray:
    """Inverse of the covariance defining the Mahalanobis metric.

    ``numpy.linalg.inv`` raises only when a pivot is exactly zero. With a
    covariate that is a linear function of the others the covariance is
    singular up to rounding (condition number 1e16) and the "inverse" is
    noise of size 1e15, so the redundant column changed the matches. Rank
    is therefore judged on the eigenvalues of the correlation matrix, which
    do not depend on the units of the covariates, and a deficient matrix
    gets the generalised inverse ``D^-1/2 R^+ D^-1/2``: the distance is
    then the Mahalanobis distance on any maximal set of independent
    covariates. A full-rank matrix is inverted as before.
    """
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    scale = np.where(sd > 0, sd, 1.0)
    corr = cov / np.outer(scale, scale)
    if np.all(np.isfinite(corr)):
        eig = np.linalg.eigvalsh((corr + corr.T) / 2.0)
        if eig[0] > _MAHALANOBIS_RANK_TOL * eig[-1]:
            try:
                return np.asarray(np.linalg.inv(cov), dtype=float)
            except np.linalg.LinAlgError:  # pragma: no cover - rank checked
                pass
    pinv = np.linalg.pinv(
        (corr + corr.T) / 2.0, rcond=_MAHALANOBIS_RANK_TOL, hermitian=True
    )
    return np.asarray(pinv / np.outer(scale, scale), dtype=float)


#: The denominator of every SMD ``sp.match`` reports, before and after
#: matching: ``sqrt((s_t^2 + s_c^2) / 2)`` with the two arms' sample
#: variances taken in the raw (unmatched, unweighted) estimation sample.
#: ``cobalt::bal.tab(s.d.denom = "pooled")`` standardizes the same way.
_SMD_DENOMINATOR = "pooled SD of the two arms in the raw sample"


def _standardized_difference(mean_t: float, mean_c: float, sd_pool: float) -> float:
    """``(mean_t - mean_c) / sd_pool``, with a constant covariate handled.

    A covariate that is constant within each arm has a pooled standard
    deviation of zero up to rounding (1e-16 of its size, or exactly 0,
    depending on the values), so "zero" is judged against the size of the
    means. If the two constants are equal there is no difference; if they
    differ the covariate separates the arms and the standardized difference
    is infinite, not 0.
    """
    size = max(abs(mean_t), abs(mean_c))
    if np.isfinite(sd_pool) and sd_pool > 1e-12 * size:
        return float((mean_t - mean_c) / sd_pool)
    if not np.isfinite(sd_pool):
        return float("nan")
    if abs(mean_t - mean_c) <= 1e-12 * size:
        return 0.0
    return float(np.copysign(np.inf, mean_t - mean_c))


def _score_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between scalar scores as ``cdist(..., 'euclidean')`` forms it.

    The root of the squared difference, not ``abs``: the two agree except
    where the square under- or overflows, and matches found on the score
    directly must carry the distances a distance matrix would.
    """
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(np.sqrt((a - b) ** 2), dtype=float)


def _index_by_row(X_aug: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """``X_aug @ beta`` evaluated once per distinct row.

    A matrix product rounds each row on its own, so two units with the same
    covariates can come out one unit in the last place apart. Matching on
    the score keeps every control tied at the smallest distance, and that
    rounding would decide which of several identical controls is kept.
    Evaluating the index per distinct row gives identical units identical
    scores.
    """
    uniq, inverse = np.unique(X_aug, axis=0, return_inverse=True)
    return np.asarray((uniq @ beta)[np.ravel(inverse)], dtype=float)


def _probit_propensity_fit(
    X_aug: np.ndarray, X_poly: np.ndarray, T: np.ndarray
) -> dict[str, np.ndarray]:
    """Probit propensity fit by Newton-Raphson on the observed Hessian.

    Returns the same pieces as ``MatchEstimator._logit_propensity_fit``.
    The fit itself is :func:`._binary_fit.fit_binary_index`.
    """
    from scipy.stats import norm

    fit = fit_binary_index(X_poly, T, "probit")
    beta = fit["beta"]
    index = np.clip(_index_by_row(X_aug, beta), -37.0, 37.0)
    p_raw = norm.cdf(index)
    return {
        "pscore": np.asarray(p_raw, dtype=float),
        "p_raw": np.asarray(p_raw, dtype=float),
        "beta": beta,
        "design": X_aug,
        "covariates": X_poly,
        "vcov": fit["vcov"],
        "density": np.asarray(norm.pdf(index), dtype=float),
    }


class MatchEstimator:
    """Unified matching estimator supporting multiple distance × method combinations.

    This is the object-oriented backend behind :func:`match`. Most users
    should call :func:`sp.match`; construct ``MatchEstimator`` directly only
    when you want to hold the configured estimator and call ``.fit()``
    yourself. ``.fit()`` returns a ``CausalResult``.

    Parameters
    ----------
    data : pandas.DataFrame
        Input data.
    y : str
        Outcome column.
    treat : str
        Binary (0/1) treatment column.
    covariates : list of str
        Variables to match on.
    distance : str, optional
        ``'propensity'``, ``'mahalanobis'``, ``'euclidean'`` or ``'exact'``.
    method : str, default 'nearest'
        ``'nearest'``, ``'stratify'`` or ``'cem'`` (legacy ``'psm'`` /
        ``'mahalanobis'`` are also accepted).
    estimand : str, default 'ATT'
        ``'ATT'`` or ``'ATE'``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> age = rng.normal(40, 8, n)
    >>> edu = rng.normal(12, 2, n)
    >>> ps = 1 / (1 + np.exp(-(0.05 * (age - 40) + 0.1 * (edu - 12))))
    >>> training = rng.binomial(1, ps)
    >>> wage = 20 + 0.3 * age + 0.5 * edu + 4.0 * training + rng.normal(0, 3, n)
    >>> df = pd.DataFrame({"wage": wage, "training": training,
    ...                    "age": age, "edu": edu})
    >>> est = sp.MatchEstimator(df, y="wage", treat="training",
    ...                         covariates=["age", "edu"], distance="propensity")
    >>> result = est.fit()
    >>> type(result).__name__
    'CausalResult'
    """

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        treat: str,
        covariates: List[str],
        *,
        distance: Optional[str] = None,
        method: str = "nearest",
        estimand: str = "ATT",
        n_matches: int = 1,
        caliper: Optional[float] = None,
        caliper_scale: str = "raw",
        replace: bool = True,
        ties: str = "all",
        tie_tolerance: float = 0.0,
        m_order: str = "smallest_min_dist",
        mahalanobis_cov: str = "pooled",
        exact: Optional[Union[str, Sequence[str]]] = None,
        covariate_calipers: Optional[Mapping[str, float]] = None,
        mahvars: Optional[Union[str, Sequence[str]]] = None,
        bias_correction: bool = False,
        ps_poly: int = 1,
        ps_model: str = "logit",
        pscore: Optional[str] = None,
        strata: Optional[str] = None,
        common_support: str = "none",
        kernel: str = "epan",
        bwidth: float = 0.06,
        se_method: str = "auto",
        ai_matches: int = 1,
        bootstrap_reps: int = 200,
        bootstrap_seed: Optional[int] = None,
        llr_stata_compat: bool = False,
        n_strata: int = 5,
        n_bins: Optional[Union[int, Sequence[int], Mapping[str, Any]]] = None,
        alpha: float = 0.05,
        ratio_order: str = "unit",
    ):
        context = "match"
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                "match: data must be a pandas DataFrame",
                recovery_hint=(
                    "Pass a pandas DataFrame with named outcome, treatment, "
                    "and covariate columns."
                ),
                diagnostics={"type": type(data).__name__},
            )
        self.data = data.copy()
        self.y = y
        self.treat = treat
        self.covariates = _coerce_column_list(
            covariates,
            name="covariates",
            context=context,
        )
        self.estimand = str(estimand).upper()
        self.n_matches = _positive_int(
            n_matches,
            name="n_matches",
            context=context,
        )
        self.caliper = (
            None
            if caliper is None
            else _positive_float(caliper, name="caliper", context=context)
        )
        self.caliper_scale = str(caliper_scale).lower()
        if self.caliper_scale not in ("raw", "sd"):
            raise ValueError(
                f"match: caliper_scale must be 'raw' or 'sd', got " f"{caliper_scale!r}"
            )
        if not (
            isinstance(replace, (bool, np.bool_))
            or (isinstance(replace, (int, np.integer)) and replace in (0, 1))
        ):
            # a string such as "no" is truthy and would match with replacement
            raise MethodIncompatibility(
                f"{context}: replace must be True or False, got {replace!r}"
            )
        self.replace = bool(replace)
        self.ties = str(ties).lower()
        if self.ties not in ("first", "all", "matchit"):
            raise MethodIncompatibility(
                f"match: ties must be 'first', 'all' or 'matchit', got {ties!r}"
            )
        self.tie_tolerance = float(tie_tolerance)
        if self.tie_tolerance < 0:
            raise ValueError("match: tie_tolerance must be >= 0")
        self._pscore_cache: Optional[np.ndarray] = None
        self.m_order = str(m_order).lower()
        _VALID_M_ORDER = (
            "smallest_min_dist",
            "data",
            "closest",
            "farthest",
            "smallest",
            "largest",
        )
        if self.m_order not in _VALID_M_ORDER:
            raise ValueError(
                f"match: m_order must be one of {_VALID_M_ORDER}, got " f"{m_order!r}"
            )
        self.ratio_order = str(ratio_order).lower()
        if self.ratio_order not in ("unit", "rounds"):
            raise MethodIncompatibility(
                f"{context}: ratio_order must be 'unit' or 'rounds', got "
                f"{ratio_order!r}",
                diagnostics={"ratio_order": ratio_order},
            )
        if self.ratio_order == "rounds" and self.replace:
            raise MethodIncompatibility(
                f"{context}: ratio_order='rounds' applies to matching without "
                "replacement; with replacement every treated unit takes its "
                "nearest controls independently of the others.",
                recovery_hint="Pass replace=False, or drop ratio_order=.",
            )
        if self.ratio_order == "rounds" and self.m_order in ("closest", "farthest"):
            raise MethodIncompatibility(
                f"{context}: ratio_order='rounds' needs a static m_order; "
                f"m_order={self.m_order!r} re-orders the treated units after "
                "every match.",
                recovery_hint=(
                    "Use m_order='largest' (MatchIt's default for a "
                    "propensity score), 'smallest', 'data' or "
                    "'smallest_min_dist'."
                ),
                diagnostics={"m_order": self.m_order},
            )
        self.mahalanobis_cov = str(mahalanobis_cov).lower()
        if self.mahalanobis_cov not in ("pooled", "total"):
            raise ValueError(
                f"match: mahalanobis_cov must be 'pooled' or 'total', got "
                f"{mahalanobis_cov!r}"
            )
        self.exact_vars = _pc.column_list(exact, name="exact")
        self.covariate_calipers = _pc.caliper_map(covariate_calipers)
        self.mahvars = _pc.column_list(mahvars, name="mahvars")
        self._pairs: Optional[_pc.PairConstraints] = None
        self._X_mah: Optional[np.ndarray] = None
        self.bias_correction = bias_correction
        self.ps_poly = _positive_int(ps_poly, name="ps_poly", context=context)
        if self.ps_poly > 3:
            # _expand_poly stops at cubic terms
            raise MethodIncompatibility(
                f"{context}: ps_poly must be 1, 2 or 3, got {ps_poly!r}",
                recovery_hint=(
                    "Add higher-order terms to the data as columns and list "
                    "them in covariates."
                ),
            )
        self.pscore_col = pscore
        self.strata_col = strata
        self._given_strata: Optional[np.ndarray] = None
        self._given_pscore: Optional[np.ndarray] = None
        self.ps_model = str(ps_model).lower()
        if self.ps_model not in ("logit", "probit"):
            raise MethodIncompatibility(
                f"{context}: ps_model must be 'logit' or 'probit', got {ps_model!r}"
            )
        self.common_support = str(common_support).lower()
        self.kernel = str(kernel).lower()
        self.bwidth = _positive_float(bwidth, name="bwidth", context=context)
        self.se_method = str(se_method).lower()
        self.ai_matches = _positive_int(
            ai_matches,
            name="ai_matches",
            context=context,
        )
        self.bootstrap_reps = _positive_int(
            bootstrap_reps,
            name="bootstrap_reps",
            context=context,
        )
        self.bootstrap_seed = bootstrap_seed
        self.llr_stata_compat = bool(llr_stata_compat)
        # Set by fit() before the SE stage so _bootstrap_se can report bias.
        self._point_estimate: float = float("nan")
        self.n_strata = _positive_int(
            n_strata,
            name="n_strata",
            context=context,
        )
        self.n_bins = _cem_bins(n_bins, self.covariates, context=context)
        self.alpha = _open_unit_float(alpha, name="alpha", context=context)
        # Filled by _fit_nearest so fit() can build the matched-sample frame.
        self._assignment: Optional[dict[str, Any]] = None
        # ATE only: the control->treated matching leg, needed for the
        # Abadie-Imbens ATE weight 1 + K_M(i).
        self._ate_reverse: Optional[Tuple[List[Any], List[Any]]] = None
        # Filled by _fit_stratify / _fit_cem so fit() can build the cell-based
        # matched frame (pscore, cell label, and which cells were retained).
        self._stratum_assignment: Optional[dict[str, Any]] = None
        # Frequency weights: the observation each (replicated) row of
        # ``data`` is a copy of, by position. Set by _match_frequency_weighted.
        self._origin: Optional[np.ndarray] = None
        self._treat_fit: Optional[np.ndarray] = None
        # Why the standard error is undefined, when it is.
        self._se_undefined: Optional[str] = None
        # psmatch2 llr-compat: treated units whose match has no smoothed
        # outcome (they leave the counterfactual mean only).
        self._llr_undefined_counterfactuals = 0

        # Resolve legacy method names
        method_lower = str(method).lower()
        if method_lower in _LEGACY_MAP:
            resolved_dist, resolved_method = _LEGACY_MAP[method_lower]
            if None not in (resolved_dist, distance) and (
                str(distance).lower() != resolved_dist
            ):
                # The distance wins, as it always did, but not in silence.
                warnings.warn(
                    f"match: method={method!r} means matching on the "
                    f"{resolved_dist} distance, but distance={distance!r} was "
                    "given too and is used. Write method='nearest' with the "
                    "distance you want.",
                    UserWarning,
                    stacklevel=3,
                )
            self.distance = resolved_dist if distance is None else str(distance).lower()
            self.method = resolved_method
        else:
            self.method = method_lower
            self.distance = str(distance).lower() if distance else None

        # Set default distance for methods that need one
        if self.distance is None:
            if self.method in ("nearest", "stratify", "kernel", "radius", "llr"):
                self.distance = "propensity"
            elif self.method == "cem":
                self.distance = None  # CEM doesn't use distance

        self._validate()
        self._validate_matchit_ties()

    def _validate(self) -> None:
        if self.strata_col is not None and self.method != "stratify":
            raise MethodIncompatibility(
                "match: strata= names the strata of method='stratify'; "
                f"got method={self.method!r}.",
                recovery_hint="Pass method='stratify', or drop strata=.",
            )
        check_columns(
            self.data,
            {
                "y": self.y,
                "treat": self.treat,
                "covariates": self.covariates,
                "pscore": self.pscore_col,
                "strata": self.strata_col,
            },
            function="sp.match",
        )

        if self.method not in _VALID_METHODS:
            raise MethodIncompatibility(
                f"match: method must be one of {_VALID_METHODS} "
                f"(or legacy: 'psm', 'mahalanobis'), got '{self.method}'",
                recovery_hint="Weighting, optimal, full and genetic matching are "
                "methods of sp.match(); ATT / ATE goes in estimand=.",
            )
        if self.distance is not None and self.distance not in _VALID_DISTANCES:
            raise MethodIncompatibility(
                f"match: distance must be one of {_VALID_DISTANCES}, "
                f"got '{self.distance}'"
            )
        if self.estimand not in ("ATT", "ATE"):
            raise MethodIncompatibility(
                f"match: estimand must be 'ATT' or 'ATE', got '{self.estimand}'"
            )

        if self.common_support not in ("none", "minmax"):
            raise MethodIncompatibility(
                "match: common_support must be 'none' or 'minmax', "
                f"got '{self.common_support}'"
            )

        treat_vals = self.data[self.treat].dropna().unique()
        if not set(treat_vals).issubset({0, 1, 0.0, 1.0}):
            raise MethodIncompatibility(
                "Treatment must be binary (0/1), got "
                f"{len(treat_vals)} distinct values: "
                + ", ".join(map(str, list(treat_vals[:5])))
                + (", ..." if len(treat_vals) > 5 else ""),
                recovery_hint=(
                    "Matching assumes a binary treatment. For multi-valued "
                    "treatments use sp.multi_treatment; for continuous use "
                    "sp.dose_response."
                ),
                diagnostics={"treat_values": sorted(map(str, treat_vals))[:10]},
                alternative_functions=["sp.multi_treatment", "sp.dose_response"],
            )

        # Exact matching only supports ATT
        if self.distance == "exact" and self.estimand == "ATE":
            raise MethodIncompatibility(
                "match: exact matching only supports estimand='ATT'"
            )

        # Stratification only works with propensity distance
        if self.method == "stratify" and self.distance != "propensity":
            raise MethodIncompatibility(
                "match: method='stratify' requires distance='propensity'"
            )

        # Kernel / radius matching are propensity-score based.
        if self.method in ("kernel", "radius", "llr") and self.distance != "propensity":
            raise MethodIncompatibility(
                f"match: method='{self.method}' requires distance='propensity'"
            )
        if self.method in ("kernel", "radius", "llr") and self.estimand != "ATT":
            raise MethodIncompatibility(
                f"match: method='{self.method}' currently supports "
                "estimand='ATT' only"
            )
        if self.method == "kernel" and self.kernel not in _VALID_KERNELS:
            raise MethodIncompatibility(
                f"match: kernel must be one of {_VALID_KERNELS}, "
                f"got '{self.kernel}'"
            )
        if self.method == "radius" and self.caliper is None:
            raise MethodIncompatibility(
                "match: radius matching requires caliper > 0 " "(the radius bandwidth)"
            )
        # Kernel and local linear matching weight every control by the
        # kernel at bandwidth ``bwidth``; a caliper is not read (Stata
        # psmatch2 behaves the same: test_psm_options_parity.py). Say so
        # rather than let the option look as if it trimmed anything.
        self.caliper_ignored = self.caliper is not None and (
            self.method == "kernel"
            or (self.method == "llr" and not self.llr_stata_compat)
        )
        if self.caliper_ignored:
            warnings.warn(
                f"match: caliper has no effect with method={self.method!r} "
                "matching, as in Stata psmatch2; every control is weighted by "
                f"the kernel at bandwidth bwidth={self.bwidth}. Use bwidth to "
                "change the window, or method='radius' for a caliper-bounded "
                "kernel.",
                UserWarning,
                stacklevel=3,
            )

        if self.se_method not in (
            "auto",
            "ai",
            "psmatch2",
            "abadie_imbens",
            "abadie_imbens_pop",
            "abadie_imbens_2016",
            "bootstrap",
        ):
            raise MethodIncompatibility(
                "match: se_method must be 'auto', 'ai', 'psmatch2', "
                "'abadie_imbens', 'abadie_imbens_pop', 'abadie_imbens_2016', "
                f"or 'bootstrap', got '{self.se_method}'"
            )
        if self.pscore_col is not None:
            if not pd.api.types.is_numeric_dtype(self.data[self.pscore_col]):
                raise MethodIncompatibility(
                    f"match: pscore={self.pscore_col!r} is not a numeric column",
                    recovery_hint="Pass the column holding the fitted score.",
                )
            if self.se_method == "abadie_imbens_2016":
                raise MethodIncompatibility(
                    "match: se_method='abadie_imbens_2016' corrects the "
                    "variance for the estimation of the propensity score; "
                    "with pscore= no score is estimated here.",
                    recovery_hint="Drop pscore= and pass the covariates of "
                    "the treatment model, or use se_method='abadie_imbens'.",
                )
        if self.se_method == "abadie_imbens_2016":
            # The estimated-score correction is defined for the estimated-score
            # ATT matching estimator that Stata teffects psmatch implements;
            # every other path has no estimated score to charge for.
            problems = []
            if self.distance != "propensity":
                problems.append(f"distance={self.distance!r} (needs 'propensity')")
            if self.method != "nearest":
                problems.append(f"method={self.method!r} (needs 'nearest')")
            if self.estimand not in ("ATT", "ATE"):
                problems.append(f"estimand={self.estimand!r} (needs ATT or ATE)")
            if self.bias_correction:
                problems.append("bias_correction=True")
            if self.estimand == "ATE":
                # the ATE variance is computed on the matches teffects
                # psmatch makes: every tied unit, with replacement, no caliper
                if self.ties != "all":
                    problems.append(f"ties={self.ties!r} (the ATE needs 'all')")
                if not self.replace:
                    problems.append("replace=False (not with the ATE)")
            if problems:
                raise MethodIncompatibility(
                    "match: se_method='abadie_imbens_2016' is the Abadie-"
                    "Imbens (2016) variance for nearest-neighbour "
                    "matching on an estimated logit or probit propensity score "
                    "(Stata teffects psmatch); incompatible with "
                    + ", ".join(problems)
                    + ".",
                    recovery_hint=(
                        "Use distance='propensity', method='nearest' and "
                        "bias_correction=False (for the ATE also ties='all', "
                        "no caliper), or pick se_method='abadie_imbens'."
                    ),
                )
        if self._is_cell_method() or self.distance == "exact":
            # These compare arms within cells: there are no ordered matches
            # for the neighbour-based variances to be computed on, and the
            # option used to be read and ignored.
            allowed = ("auto", "bootstrap") + (
                () if self._is_cell_method() else ("ai",)
            )
            if self.se_method not in allowed:
                what = (
                    f"method={self.method!r}"
                    if self._is_cell_method()
                    else "distance='exact'"
                )
                raise MethodIncompatibility(
                    f"match: se_method={self.se_method!r} is not defined for "
                    f"{what}; its standard error is "
                    + (
                        "the within-cell (stratified) one"
                        if self._is_cell_method()
                        else "the matched-pair one ('ai')"
                    )
                    + ", or the bootstrap.",
                    recovery_hint="Use se_method='auto' or se_method='bootstrap'.",
                    diagnostics={"se_method": self.se_method, "allowed": allowed},
                )
        if (
            self.estimand == "ATE"
            and self.common_support == "minmax"
            and self.method == "nearest"
            and self.distance != "exact"
        ):
            # 'minmax' drops the treated units outside the range of the
            # control scores (psmatch2's `common`), which defines an ATT
            # over the treated on support. For the ATE those units would
            # be dropped as targets and kept as donors for the controls,
            # which is no estimand.
            raise MethodIncompatibility(
                "match: common_support='minmax' trims treated units only "
                "and is defined for estimand='ATT'; with estimand='ATE' the "
                "trimmed units would still serve as matches for the "
                "controls.",
                recovery_hint=(
                    "Use estimand='ATT', or trim both arms beforehand "
                    "(sp.trimming) and pass common_support='none'."
                ),
                alternative_functions=["sp.trimming"],
            )
        if (
            self.caliper is not None
            and self.caliper_scale == "sd"
            and self.method == "nearest"
            and self.distance in ("mahalanobis", "euclidean")
        ):
            raise MethodIncompatibility(
                "match: caliper_scale='sd' scales the caliper by the "
                "standard deviation of the propensity score, which "
                f"distance={self.distance!r} does not match on.",
                recovery_hint=(
                    "Use caliper_scale='raw' with a non-propensity "
                    "distance, or set distance='propensity'."
                ),
                diagnostics={"distance": self.distance},
            )
        self._validate_pair_options()
        if self.llr_stata_compat and self.method != "llr":
            raise MethodIncompatibility(
                "match: llr_stata_compat=True only applies to method='llr'; "
                f"got method={self.method!r}.",
                recovery_hint="Pass method='llr', or drop llr_stata_compat.",
            )
        if (
            self.method == "llr"
            and self.se_method == "psmatch2"
            and not self.llr_stata_compat
        ):
            raise MethodIncompatibility(
                "match: se_method='psmatch2' is not defined for "
                "method='llr'. Local linear weights can be negative, which "
                "the analytic formula sqrt(var1/N1 + var0*sum(w^2)/N1^2) "
                "assumes away; Stata psmatch2 itself reports seatt = . for "
                "llr. Use se_method='bootstrap' (the default for llr).",
                recovery_hint="Use se_method='bootstrap' for method='llr'.",
            )
        if self.estimand != "ATT" and self.se_method == "psmatch2":
            raise MethodIncompatibility(
                "match: se_method='psmatch2' is only defined for estimand='ATT'"
            )

    def _validate_matchit_ties(self) -> None:
        """``ties='matchit'`` is a rule for a scalar score, one way round."""
        if self.ties != "matchit":
            return
        problems = []
        if self.method != "nearest" or self.distance != "propensity":
            problems.append("a distance other than the propensity score")
        if self.estimand != "ATT":
            problems.append("estimand='ATE'")
        if self._has_pair_options:
            problems.append("exact= / covariate_calipers= / mahvars=")
        if not self.replace and self.m_order in ("closest", "farthest"):
            problems.append(f"m_order={self.m_order!r}")
        if not self.replace and self.n_matches > 1 and self.ratio_order != "rounds":
            problems.append("ratio_order='unit' with several matches")
        if problems:
            raise MethodIncompatibility(
                "match: ties='matchit' reproduces nearest-neighbour matching on "
                f"a propensity score in R MatchIt; not with {', '.join(problems)}.",
                recovery_hint="Use ties='all' (with replacement) or ties='first', "
                "or pass ratio_order='rounds' and m_order='largest', MatchIt's "
                "defaults.",
                diagnostics={"problems": problems},
            )

    @property
    def _has_pair_options(self) -> bool:
        return bool(self.exact_vars or self.covariate_calipers or self.mahvars)

    def _validate_pair_options(self) -> None:
        """``exact`` / ``covariate_calipers`` / ``mahvars`` (MatchIt nearest)."""
        if not self._has_pair_options:
            return
        given = [
            name
            for name, on in (
                ("exact", self.exact_vars),
                ("covariate_calipers", self.covariate_calipers),
                ("mahvars", self.mahvars),
            )
            if on
        ]
        if self.method != "nearest" or self.distance == "exact":
            raise MethodIncompatibility(
                f"match: {', '.join(given)} restrict nearest-neighbour "
                f"matching; got method={self.method!r}, "
                f"distance={self.distance!r}.",
                recovery_hint=(
                    "Use method='nearest' with a propensity, Mahalanobis or "
                    "Euclidean distance; for matching on cells alone use "
                    "distance='exact' or method='cem'."
                ),
                diagnostics={"options": given, "method": self.method},
            )
        check_columns(
            self.data,
            {
                "exact": self.exact_vars or None,
                "covariate_calipers": list(self.covariate_calipers) or None,
                "mahvars": self.mahvars or None,
            },
            function="sp.match",
        )
        if self.mahvars and self.distance != "propensity":
            raise MethodIncompatibility(
                "match: mahvars= matches on a Mahalanobis distance inside a "
                "propensity-score caliper, so it needs distance='propensity'; "
                f"got distance={self.distance!r}.",
                recovery_hint=(
                    "Drop distance= (or pass 'propensity'), or use "
                    "distance='mahalanobis' with covariates= the variables "
                    "to match on."
                ),
            )
        if self.se_method == "abadie_imbens_2016":
            raise MethodIncompatibility(
                "match: se_method='abadie_imbens_2016' is the variance of "
                "matching on the estimated propensity score alone; with "
                f"{', '.join(given)} the matches depend on other variables.",
                recovery_hint="Use se_method='abadie_imbens' (the default).",
            )

    def _pair_frame_columns(self) -> List[str]:
        return list(
            dict.fromkeys(
                self.exact_vars + list(self.covariate_calipers) + self.mahvars
            )
        )

    # ==================================================================
    # Main fit
    # ==================================================================

    def fit(self) -> CausalResult:
        """Fit matching estimator and return results."""
        cols = [self.y, self.treat] + self.covariates
        if self.pscore_col is not None and self.pscore_col not in cols:
            cols = cols + [self.pscore_col]
        cols = cols + [c for c in self._pair_frame_columns() if c not in cols]
        clean = self.data[cols].dropna()
        if self._has_pair_options:
            if self.mahvars:
                self._X_mah = clean[self.mahvars].to_numpy(dtype=float)
            self._pairs = _pc.build_constraints(
                clean,
                exact=self.exact_vars,
                calipers=self.covariate_calipers,
                caliper_scale=self.caliper_scale,
            )
        if self.strata_col is not None and self.strata_col not in cols:
            cols = cols + [self.strata_col]
            clean = self.data[cols].dropna()
        self._kept = self.data[cols].notna().all(axis=1).to_numpy()
        if self.strata_col is not None:
            self._given_strata = clean[self.strata_col].to_numpy()
        if self.pscore_col is not None:
            self._given_pscore = clean[self.pscore_col].to_numpy(dtype=float)
        T = clean[self.treat].values.astype(int)
        Y = clean[self.y].values.astype(float)
        X = clean[self.covariates].values.astype(float)
        # the treatment of the rows that are matched (rows with a missing
        # value are not), for the pooled Mahalanobis covariance
        self._treat_fit = T
        origin = None
        if self._origin is not None:
            origin = np.asarray(self._origin)[self._kept]
        row_order = self._stable_index_order(clean.index)

        idx_t = np.where(T == 1)[0]
        idx_c = np.where(T == 0)[0]

        if len(idx_t) == 0 or len(idx_c) == 0:
            from statspai.exceptions import DataInsufficient

            raise DataInsufficient(
                "Need both treated and control observations",
                recovery_hint=(
                    "All observations have the same treatment value; "
                    "re-check the treatment column."
                ),
                diagnostics={
                    "n_treated": int(len(idx_t)),
                    "n_control": int(len(idx_c)),
                },
                alternative_functions=[],
            )

        # Dispatch — each returns (att, se, balance, extra_info)
        extra_info: dict[str, Any] = {}
        if self.method == "cem":
            att, se, balance, extra_info = self._fit_cem(Y, X, T, idx_t, idx_c)
            method_label = "Matching (CEM)"
        elif self.method == "stratify":
            att, se, balance, extra_info = self._fit_stratify(Y, X, T, idx_t, idx_c)
            method_label = "Matching (PS Stratification)"
        elif self.method == "llr" and self.llr_stata_compat:
            # Stata compatibility: psmatch2 does not run LLR here, it runs
            # nearest-neighbour matching on an lpoly-smoothed outcome.
            att, se, balance = self._fit_nearest(Y, X, T, idx_t, idx_c, row_order)
            method_label = "Matching (psmatch2 llr-compat: lpoly + nearest)"
        elif self.method in ("kernel", "radius", "llr"):
            att, se, balance, extra_info = self._fit_kernel(Y, X, T, idx_t, idx_c)
            kt = "Radius" if self.method == "radius" else f"Kernel:{self.kernel}"
            method_label = f"Matching ({kt})"
        elif self.distance == "exact":
            att, se, balance, extra_info = self._fit_exact(Y, X, T, idx_t, idx_c)
            method_label = "Matching (Exact)"
        else:
            att, se, balance = self._fit_nearest(Y, X, T, idx_t, idx_c, row_order)
            dist_name = str(self.distance).capitalize()
            bc_tag = ", BC" if self.bias_correction else ""
            method_label = f"Matching ({dist_name}{bc_tag})"

        # PSM warning
        if self.distance == "propensity" and self.method == "nearest":
            warnings.warn(
                "PSM can increase imbalance and bias (King & Nielsen 2019). "
                "Consider distance='mahalanobis' or method='cem'.",
                UserWarning,
                stacklevel=3,
            )

        model_info = {
            "distance": self.distance,
            "method": self.method,
            "estimand": self.estimand,
            "n_treated": int(len(idx_t)),
            "n_control": int(len(idx_c)),
            "n_matches": self.n_matches,
            "caliper": self.caliper,
            "replace": self.replace,
            "bias_correction": self.bias_correction,
            "ps_poly": self.ps_poly,
            "ps_model": self.ps_model,
            "pscore_source": (
                "given"
                if self.pscore_col is not None
                else (
                    "none"
                    if self.method == "stratify"
                    and not self.covariates
                    and self.strata_col is not None
                    else "estimated"
                )
            ),
            "common_support": self.common_support,
            "balance": balance,
            **extra_info,
        }
        if self.caliper_ignored:
            model_info["caliper_ignored"] = True
        if self._llr_undefined_counterfactuals:
            model_info["n_treated_undefined_counterfactual"] = (
                self._llr_undefined_counterfactuals
            )
        if self._has_pair_options:
            model_info["exact"] = list(self.exact_vars)
            model_info["covariate_calipers"] = dict(self.covariate_calipers)
            model_info["mahvars"] = list(self.mahvars)
            if self._pairs is not None:
                model_info.update(self._pairs.summary(T, idx_t))

        # Assemble the Stata psmatch2-style matched-sample frame for the
        # assignment-producing paths (nearest / kernel / radius).  This is
        # pure bookkeeping over the assignment already used for the point
        # estimate.  When ``se_method`` resolves to ``'psmatch2'`` the
        # analytic Lechner SE is read back off this frame.
        self._point_estimate = float(att)
        matched_data = None
        se_warned = False
        if self._assignment is not None and self.estimand == "ATT":
            a = self._assignment
            emit_neighbors = a.get("neighbors", True)
            frame = build_matched_frame(
                index=clean.index,
                treated=a["treated"],
                pscore=a["pscore"],
                idx_t=a["idx_t"],
                idx_c=a["idx_c"],
                matches=a["matches"],
                weights=a["weights"],
                n_matches=self.n_matches,
                support=a["support"],
                outcome=a.get("outcome_frame", a["outcome"]),
                neighbors=emit_neighbors,
                distances=a.get("distances"),
            )
            with_subclass = emit_neighbors and not self.replace
            if with_subclass:
                frame[COL_SUBCLASS] = matched_set_ids(
                    len(frame), a["idx_t"], a["idx_c"], a["matches"]
                )
            matched_data = attach_matched_frame(self.data, frame, self._kept)
            model_info["matched_columns"] = matched_columns(
                neighbor_columns_in(frame) if emit_neighbors else self.n_matches,
                with_outcome=True,
                neighbors=emit_neighbors,
            ) + ([COL_SUBCLASS] if with_subclass else [])
            model_info["matched_frame_estimand"] = "ATT"
            model_info["matched_frame_weight_kind"] = "att_frequency"
            # n_on_support = all on-support obs; n_treated_on_support = the
            # treated subset (what the psmatch2 summary reports).
            model_info["n_on_support"] = int(np.sum(a["support"]))
            model_info["n_treated_on_support"] = int(np.sum(a["support"][a["idx_t"]]))
            model_info["n_matched_treated"] = int(
                np.sum([len(m) > 0 for m in a["matches"]])
            )

            # The reported ATT averages over the treated units that actually
            # found a match. When some did not, that average is over a
            # *non-random* subset -- selected by matching order, caliper
            # width, or an exhausted control pool -- and saying so is the
            # difference between a documented restriction and a silent one.
            self._warn_incomplete_treated_coverage(a, model_info)
            self._warn_arbitrary_ties(a, model_info)

            # Resolve and (optionally) override the SE with the digit-exact
            # Stata psmatch2 analytic / Abadie-Imbens robust standard error.
            se_method = self._resolve_se_method()
            model_info["se_method"] = se_method
            # The estimate averages over the treated units that found a
            # match; a treated unit the caliper (or an exhausted pool) left
            # without one is not in it, and psmatch2 sets its _support to 0.
            # Through 1.39.6 the standard errors below still counted it, in
            # N1 and with a variance term of its own.
            se_support = np.asarray(a["support"], dtype=bool).copy()
            no_match = [len(m) == 0 for m in a["matches"]]
            se_support[np.asarray(a["idx_t"])[np.asarray(no_match, dtype=bool)]] = False
            if se_method == "psmatch2":
                se_p = psmatch2_se(
                    a["outcome"],
                    a["treated"],
                    se_support,
                    frame[COL_WEIGHT].to_numpy(dtype=float),
                )
                if np.isfinite(se_p):
                    se = se_p
            elif se_method == "abadie_imbens":
                model_info["ai_matches"] = self.ai_matches
                se_ai = abadie_imbens_se(
                    a["outcome"],
                    a["treated"],
                    a["pscore"],
                    se_support,
                    frame[COL_WEIGHT].to_numpy(dtype=float),
                    n_ai_matches=self.ai_matches,
                    origin=origin,
                    ties=self.ties,
                    # sigma^2(X_i) is estimated from the nearest same-arm
                    # units in the metric the matching ran on. On a
                    # covariate distance the neighbours used to be taken on
                    # the propensity score all the same, where two close
                    # units need not have close covariates: the SE came out
                    # about 30% above Matching::Match's.
                    self_outcome=(
                        None
                        if self.distance == "propensity"
                        else self._same_arm_outcome(Y, X, T, a["pscore"], origin)
                    ),
                )
                if np.isfinite(se_ai):
                    se = se_ai
                elif int(np.sum(T == 1)) < 2 or int(np.sum(T == 0)) < 2:
                    # no second unit in the arm to estimate sigma^2(X) from
                    self._se_undefined = (
                        "an arm with a single unit, whose outcome variance "
                        "cannot be estimated"
                    )
                    se = float("nan")
            elif se_method == "abadie_imbens_pop":
                se_pop = self._ai_population_se(
                    a["outcome"], a["matches"], a["weights"]
                )
                if np.isfinite(se_pop):
                    se = se_pop
            elif se_method == "abadie_imbens_2016":
                model_info["ai_matches"] = self.ai_matches
                ps_fit = a["ps_fit"]
                cal = self._resolve_caliper(a["pscore"])
                n_short = (
                    0
                    if cal is None
                    else caliper_deficient(
                        ps_fit["p_raw"],
                        a["treated"],
                        cal,
                        self.n_matches,
                        self.ai_matches + 1,
                    )
                )
                if n_short:
                    # As for the ATE: teffects psmatch reads caliper() as a
                    # condition on every observation of either arm, not as
                    # a restriction on the matches, and stops when it fails.
                    # Through 1.39.6 the ATT variance was computed anyway.
                    raise MethodIncompatibility(
                        f"match: {n_short} observation(s) have too few "
                        f"propensity-score matches within caliper "
                        f"{self.caliper} (max(n_matches, ai_matches + 1) in "
                        "the opposite arm, ai_matches + 1 others in its "
                        "own). The Abadie-Imbens (2016) variance is the one "
                        "of Stata teffects psmatch, which stops here too.",
                        recovery_hint="Widen the caliper, drop it, or use "
                        "se_method='abadie_imbens'.",
                        diagnostics={"caliper_deficient": n_short},
                    )
                se_2016, comps = abadie_imbens_2016_se(
                    a["outcome"],
                    a["treated"],
                    ps_fit["p_raw"],
                    ps_fit["design"],
                    ps_fit["vcov"],
                    ps_fit["covariates"],
                    a["idx_t"],
                    a["idx_c"],
                    a["matches"],
                    a["weights"],
                    n_matches=self.n_matches,
                    h=self.ai_matches + 1,
                    density=ps_fit["density"],
                )
                model_info["ai2016_components"] = comps
                if np.isfinite(se_2016):
                    se = se_2016
                else:
                    warnings.warn(
                        "sp.match: the Abadie-Imbens (2016) variance is "
                        f"undefined here (var = {comps['var']!r}); the "
                        "estimated-score correction can exceed the base "
                        "variance in small or poorly overlapping samples. "
                        "Reporting se=nan; use se_method='abadie_imbens'.",
                        UserWarning,
                        stacklevel=3,
                    )
                    se = float("nan")
                    se_warned = True
            elif se_method == "bootstrap":
                se_bs, bs_info = self._bootstrap_se(clean)
                model_info.update(bs_info)
                if np.isfinite(se_bs):
                    se = se_bs
        elif self._assignment is not None and self._ate_reverse is not None:
            # ATE: both arms are matched, so the frame carries the
            # Abadie-Imbens weight 1 + K_M(i) rather than a control frequency.
            a = self._assignment
            m_ct, w_ct = self._ate_reverse
            frame = build_ate_matched_frame(
                index=clean.index,
                treated=a["treated"],
                pscore=a["pscore"],
                idx_t=a["idx_t"],
                idx_c=a["idx_c"],
                matches_tc=a["matches"],
                weights_tc=a["weights"],
                matches_ct=m_ct,
                weights_ct=w_ct,
                n_matches=self.n_matches,
                support=a["support"],
                outcome=a["outcome"],
                distances_tc=a.get("distances"),
                distances_ct=getattr(self, "_ate_reverse_distances", None),
            )
            matched_data = attach_matched_frame(self.data, frame, self._kept)
            model_info["matched_columns"] = matched_columns(
                neighbor_columns_in(frame), with_outcome=True, neighbors=True
            )
            model_info["matched_frame_estimand"] = "ATE"
            model_info["matched_frame_weight_kind"] = "ate_signed"
            self._warn_arbitrary_ties(a, model_info)
            model_info["matched_data_note"] = (
                "estimand='ATE' matches both arms, so _weight is the "
                "Abadie-Imbens (2006) weight 1 + K_M(i) and enters the "
                "estimator with the sign (2*treated - 1): "
                "ATE = mean((2*_treated - 1) * _weight * y). It is NOT a "
                "frequency weight -- do not pass it to a [fweight=] "
                "regression. Use estimand='ATT' for the psmatch2 frequency "
                "semantics."
            )
            n_none_t = int(np.sum([len(m) == 0 for m in a["matches"]]))
            n_none_c = int(np.sum([len(m) == 0 for m in m_ct]))
            model_info["n_treated_unmatched"] = n_none_t
            model_info["n_control_unmatched"] = n_none_c
            if n_none_t or n_none_c:
                # the ATT branch says so; the ATE loses units of both arms
                warnings.warn(
                    f"sp.match: {n_none_t} of {len(a['idx_t'])} treated and "
                    f"{n_none_c} of {len(a['idx_c'])} control units found no "
                    "match at all and are EXCLUDED from the matched effects "
                    "(the caliper, or replace=False with too few partners, "
                    "left them without an admissible one). Each arm's "
                    "average matched effect stands in for its unmatched "
                    "units, so the reported effect is not the ATE of the "
                    "full sample. Widen the caliper, or accept the "
                    "restricted estimand.",
                    UserWarning,
                    stacklevel=3,
                )
            se_method = self._resolve_se_method()
            model_info["se_method"] = se_method
            if se_method == "abadie_imbens":
                # Abadie-Imbens (2006, Theorem 6 and eq. 14): given the
                # matches the estimator is sum_i c_i Y_i and its conditional
                # variance is sum_i c_i^2 sigma^2(X_i). Without a caliper
                # c_i = (2 D_i - 1)(1 + K_M(i)) / N; in general each leg is
                # the mean over its matched units, weighted by the arm's
                # share, exactly as the point estimate is formed.
                model_info["ai_matches"] = self.ai_matches
                se = abadie_imbens_linear_se(
                    a["outcome"],
                    a["treated"],
                    a["pscore"],
                    self._ate_coefficients(a, m_ct, w_ct),
                    n_ai_matches=self.ai_matches,
                    origin=origin,
                    ties=self.ties,
                    self_outcome=(
                        None
                        if self.distance == "propensity"
                        else self._same_arm_outcome(Y, X, T, a["pscore"], origin)
                    ),
                )
                if not np.isfinite(se):
                    self._se_undefined = (
                        "an arm with a single unit, whose outcome variance "
                        "cannot be estimated"
                    )
            elif se_method == "abadie_imbens_pop":
                se = self._ai_population_ate_se(a, m_ct, w_ct)
            elif se_method == "bootstrap":
                se_bs, bs_info = self._bootstrap_se(clean)
                model_info.update(bs_info)
                if np.isfinite(se_bs):
                    se = se_bs
            if self.se_method == "abadie_imbens_2016":
                ps_fit = a["ps_fit"]
                se_2016, comps = abadie_imbens_2016_ate_se(
                    a["outcome"],
                    a["treated"],
                    ps_fit["p_raw"],
                    ps_fit["design"],
                    ps_fit["vcov"],
                    n_matches=self.n_matches,
                    h=self.ai_matches + 1,
                    density=ps_fit["density"],
                    caliper=self._resolve_caliper(a["pscore"]),
                )
                if comps.get("caliper_deficient"):
                    raise MethodIncompatibility(
                        f"match: {comps['caliper_deficient']} observation(s) "
                        "have too few propensity-score matches within "
                        f"caliper {self.caliper} (max(n_matches, ai_matches "
                        "+ 1) in the opposite arm, ai_matches + 1 others in "
                        "its own). Stata teffects psmatch stops here too.",
                        recovery_hint="Widen the caliper, drop it, or drop "
                        "the observations without a match.",
                    )
                model_info["se_method"] = "abadie_imbens_2016"
                model_info["ai_matches"] = self.ai_matches
                model_info["ai2016_components"] = comps
                scale = max(abs(float(att)), float(np.std(a["outcome"])), 1e-12)
                if not np.isfinite(se_2016) or abs(comps["ate"] - att) > 1e-8 * scale:
                    warnings.warn(
                        "sp.match: the Abadie-Imbens (2016) ATE variance is "
                        "not available here (it is undefined, or the matches "
                        "it is computed on are not the ones behind the "
                        "estimate). Reporting se=nan; use "
                        "se_method='abadie_imbens'.",
                        UserWarning,
                        stacklevel=3,
                    )
                    se = float("nan")
                    se_warned = True
                else:
                    se = se_2016
        elif self._stratum_assignment is not None:
            # Stratification / CEM: cell comparisons, not ordered neighbours.
            s = self._stratum_assignment
            frame = build_stratum_matched_frame(
                index=clean.index,
                treated=s["treated"],
                pscore=s["pscore"],
                stratum=s["stratum"],
                keep=s["keep"],
                outcome=s["outcome"],
            )
            matched_data = attach_matched_frame(self.data, frame, self._kept)
            model_info["matched_columns"] = matched_columns(
                self.n_matches, with_outcome=True, stratum=True
            )
            if self.method == "cem":
                # Stata / R ``cem``'s weights: treated 1, a control in cell
                # s ``(m_C / m_T) * (m_T^s / m_C^s)``, unmatched 0, so the
                # control weights sum to the number of matched controls
                # (``_weight`` sums to the number of matched treated).
                att_w = matched_data["_weight"].fillna(0.0).to_numpy(dtype=float)
                is_t = matched_data["_treated"].to_numpy() == 1
                on = att_w > 0
                m_t, m_c = int(np.sum(on & is_t)), int(np.sum(on & ~is_t))
                cem_w = np.where(is_t, att_w, att_w * (m_c / m_t if m_t else 0.0))
                matched_data["cem_weights"] = cem_w
                model_info["matched_columns"] = list(model_info["matched_columns"]) + [
                    "cem_weights"
                ]
            model_info["matched_frame_estimand"] = self.estimand
            model_info["matched_frame_weight_kind"] = "att_frequency"
            model_info["n_on_support"] = int(np.sum(s["keep"]))
            model_info["n_treated_on_support"] = int(
                np.sum(s["keep"] & (s["treated"] == 1))
            )
            if self.estimand != "ATT":
                model_info["matched_data_note"] = (
                    "_weight encodes the ATT cell weighting (treated = 1, "
                    "control = n_treated_in_cell / n_control_in_cell); the "
                    "reported estimate uses the ATE cell weighting, so the "
                    "two will not agree. Use estimand='ATT' to have them "
                    "match."
                )
        else:  # pragma: no cover - every fitted path is covered above
            model_info["matched_data_note"] = (
                f"No matched-sample frame is available for method="
                f"{self.method!r} with estimand={self.estimand!r}. This "
                "combination does not produce a unit-level matching weight."
            )

        if self._is_cell_method() or self.distance == "exact":
            # 'auto' is the analytic standard error of the method (for exact
            # matching that is the matched-pair one, 'ai'); _validate has
            # refused everything but it and the bootstrap.
            if self.se_method == "bootstrap":
                model_info["se_method"] = "bootstrap"
                se_bs, bs_info = self._bootstrap_se(clean)
                model_info.update(bs_info)
                if np.isfinite(se_bs):
                    se = se_bs
                    self._se_undefined = None
            else:
                model_info["se_method"] = "analytic" if self._is_cell_method() else "ai"

        # An explicit ``se_method='ai'`` is the caller's own choice, but it
        # is the one option measured never to reach nominal coverage, so it
        # does not pass silently.
        if self.se_method == "ai" and self.method == "nearest":
            warnings.warn(
                "sp.match: se_method='ai' is the simple matched-pair SE. It "
                "treats matched pairs as independent and ignores the extra "
                "variance from reusing controls under matching with "
                "replacement. Measured over 36 designs x 1000 replications "
                "(benchmarks/matching_se_coverage.py) it runs 0.56-0.91x the "
                "true sampling SD and never reaches nominal coverage: 0.71 "
                "to 0.92 against a nominal 0.95. The default "
                "se_method='auto' now resolves to 'abadie_imbens', which is "
                "correctly sized over the same grid.",
                UserWarning,
                stacklevel=2,
            )

        # Inference (after the SE is finalized)
        z = stats.norm.ppf(1 - self.alpha / 2)
        # A standard error that is zero only up to rounding (an outcome
        # with no variation among the matched units) comes out as exactly 0
        # or as 1e-17 depending on the BLAS, so it is judged against the
        # size of the outcome rather than against 0.
        se_floor = 1e-10 * float(np.max(np.abs(Y)))
        if not np.isfinite(se):
            # an undefined standard error has no test and no interval
            if not se_warned:
                warnings.warn(
                    "sp.match: the standard error is undefined ("
                    + (self._se_undefined or "it could not be computed")
                    + "); reporting se, p-value and interval as NaN.",
                    UserWarning,
                    stacklevel=3,
                )
            se = float("nan")
            pvalue = float("nan")
            ci = (float("nan"), float("nan"))
        elif se > se_floor:
            pvalue = float(2 * stats.norm.sf(abs(att / se)))
            ci = (att - z * se, att + z * se)
        else:
            warnings.warn(
                "sp.match: the standard error is zero up to rounding (the "
                "outcome does not vary among the matched units), so the "
                "test statistic is undefined; reporting the p-value as NaN.",
                UserWarning,
                stacklevel=3,
            )
            pvalue = float("nan")
            ci = (att - z * se, att + z * se)

        result = CausalResult(
            method=method_label,
            estimand=self.estimand,
            estimate=att,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=len(clean),
            detail=balance,
            model_info=model_info,
            _citation_key="matching",
        )
        # Expose the matched frame both as a convenience attribute and in
        # model_info (the latter survives serialisation / provenance).
        setattr(result, "matched_data", matched_data)
        # ``detail`` / ``model_info['balance']`` is the balance of the raw
        # sample. Say so, and give the matched sample's next to it: an
        # agent reading the only table reported the pre-matching SMDs
        # (age -1.20, re75 -2.17 on nsw_dw) as the balance after matching.
        if isinstance(balance, pd.DataFrame):
            balance.attrs["stage"] = "before matching"
            balance.attrs["smd_denominator"] = _SMD_DENOMINATOR
            result.model_info["balance_before"] = balance
            result.model_info["smd_denominator"] = _SMD_DENOMINATOR
            covs = balance[balance["variable"] != "propensity_score"]
            if len(covs):
                result.model_info["max_abs_smd_before"] = float(covs["smd"].abs().max())
        if matched_data is not None:
            result.model_info["matched_data"] = matched_data
            # What sp.love_plot / sp.balanceplot need to redo the balance
            # table on the matched sample.
            result.model_info["treat"] = self.treat
            result.model_info["covariates"] = list(self.covariates)
            after = _matched_balance(matched_data, list(self.covariates))
            if after is not None:
                result.model_info["balance_after"] = after
                result.model_info["max_abs_smd_after"] = float(after["smd"].abs().max())
        return result

    # ==================================================================
    # Nearest-neighbor matching (propensity / mahalanobis / euclidean)
    # ==================================================================

    def _support_mask(self, pscore: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Common-support flag: the ``common_support`` rule, or the rule set
        through :data:`_SUPPORT_RULE` (psmatch2's ``trim()``)."""
        rule = _SUPPORT_RULE.get()
        if rule is None:
            return common_support_mask(pscore, T, rule=self.common_support)
        return np.asarray(rule(pscore, T), dtype=bool)

    def _psmatch2_llr_att(
        self,
        Y: np.ndarray,
        Y_eff: np.ndarray,
        idx_target: np.ndarray,
        idx_pool: np.ndarray,
        matches: List[np.ndarray],
        weights: List[np.ndarray],
    ) -> float:
        """psmatch2's ATT when some smoothed control outcomes are undefined.

        ``psmatch2`` (``_mktab``) takes the ATT as ``mean(y)`` over the
        matched treated minus ``mean(_y)`` over the matched treated whose
        ``_y`` is defined: Stata's ``summarize`` skips the missing ``_y`` of
        a unit matched to a control whose ``lpoly`` value is missing, while
        that unit's own outcome stays in the first mean. Reproduced as is
        (``llr_stata_compat`` exists to reproduce psmatch2's number).
        """
        has = np.flatnonzero([len(m) > 0 for m in matches])
        if has.size == 0:
            raise DataInsufficient(
                "match: no treated unit found a match, so there is nothing "
                "to average.",
                recovery_hint="Widen or drop the caliper.",
            )
        own = Y[idx_target[has]]
        cf = np.array(
            [np.average(Y_eff[idx_pool[matches[i]]], weights=weights[i]) for i in has]
        )
        defined = np.isfinite(cf)
        if not defined.any():
            raise DataInsufficient(
                "match(llr_stata_compat=True): every matched control has an "
                "undefined smoothed outcome, so the ATT is undefined.",
                recovery_hint="Increase bwidth.",
                diagnostics={"bwidth": float(self.bwidth)},
            )
        self._llr_undefined_counterfactuals = int((~defined).sum())
        return float(np.mean(own) - np.mean(cf[defined]))

    def _fit_nearest(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
        row_order: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, pd.DataFrame]:
        """Nearest-neighbor matching with configurable distance metric."""
        if row_order is None:
            row_order = np.arange(len(T), dtype=float)

        # Estimate the PS once with the actual treatment.  It is always
        # needed downstream (balance table + matched frame + common-support
        # flag), even when the distance metric is not PS; the full fit is
        # kept because the Abadie-Imbens (2016) SE charges for it.
        ps_fit = self._score_fit(X, T)
        pscore = ps_fit["pscore"]

        # Common-support flag over the full estimation sample.  With
        # common_support='none' every unit is on support and the matching
        # below is byte-identical to the historical implementation.
        support = self._support_mask(pscore, T)

        # psmatch2 llr-compat: Stata replaces the *control* outcome with an
        # lpoly(deg 1) fit on the on-support controls, then matches on the
        # propensity score as usual.  A treated unit's counterfactual is the
        # SMOOTHED outcome of its match, while its own outcome stays raw --
        # so the estimator compares a raw level to a smoothed one.  Y_eff
        # carries that mix; the raw Y is kept for the analytic SE, which
        # psmatch2 also computes off the unsmoothed outcome.
        Y_eff = Y
        if self.llr_stata_compat:
            smoothed = psmatch2_llr_smoothed_outcome(
                Y, pscore, T, support, bandwidth=float(self.bwidth), degree=1
            )
            Y_eff = np.where(T == 1, Y, smoothed)
            if not np.all(np.isfinite(Y_eff[T == 0])):
                bad = int(np.sum(~np.isfinite(Y_eff[T == 0])))
                warnings.warn(
                    f"sp.match(llr_stata_compat=True): the lpoly smoother "
                    f"left {bad} control outcome(s) undefined (no other "
                    f"control inside the bandwidth). As in psmatch2 they "
                    f"are still matched; a treated unit matched to one has "
                    f"no counterfactual and leaves the mean of the matched "
                    f"outcomes but stays in the mean of the treated "
                    f"outcomes. Increase bwidth to avoid this.",
                    UserWarning,
                    stacklevel=3,
                )

        # Targets actually fed to the matcher.  Under 'minmax' we drop the
        # off-support treated *before* matching so the ATT is taken over the
        # on-support treated (Stata psmatch2 `common`).
        if self.common_support == "minmax" or _SUPPORT_RULE.get() is not None:
            t_use = idx_t[support[idx_t]]
        else:
            t_use = idx_t

        # A caliper given in 'sd' units is expressed in standard deviations
        # of the distance measure (the MatchIt `std.caliper = TRUE`
        # convention); 'raw' leaves it on the distance scale (Stata
        # psmatch2). Resolve it once, against the full-sample distance
        # measure, so both matching directions use the same width.
        self._pscore_cache = pscore
        caliper = self._resolve_caliper(pscore)
        self._tie_stats = {"targets": 0, "left_out": 0}
        if self._pairs is not None and self.mahvars:
            # MatchIt mahvars: the caliper is on the score, the matching on
            # the Mahalanobis distance of mahvars. Set before any distance
            # block is built (without replacement it is built at once).
            self._pairs.ps_caliper = caliper
            self._pairs.pscore = None if caliper is None else pscore
            caliper = None

        # Build distance matrix for the (used-treated × control) block
        dist_mat = self._compute_distance_matrix(X, t_use, idx_c, pscore)

        if self.estimand == "ATT":
            matches, weights = self._nn_match_from_dist(
                dist_mat,
                caliper,
                target_order=row_order[t_use],
                pool_order=row_order[idx_c],
                pscore_target=None if pscore is None else pscore[t_use],
                pscore_pool=None if pscore is None else pscore[idx_c],
            )
            if self.llr_stata_compat and not np.all(np.isfinite(Y_eff[idx_c])):
                att = self._psmatch2_llr_att(Y, Y_eff, t_use, idx_c, matches, weights)
            else:
                att = self._compute_effect(Y_eff, t_use, idx_c, X, matches, weights)
            se = self._ai_se(Y, X, T, t_use, idx_c, matches, weights)
            assign_matches, assign_weights = matches, weights
        else:
            # ATE: match both directions, reuse the same propensity scores.
            # Common-support trimming is ATT-specific; ATE uses all units.
            dist_ct = self._compute_distance_matrix(X, idx_c, idx_t, pscore)
            m_tc, w_tc = self._nn_match_from_dist(
                dist_mat,
                caliper,
                target_order=row_order[t_use],
                pool_order=row_order[idx_c],
                pscore_target=None if pscore is None else pscore[t_use],
                pscore_pool=None if pscore is None else pscore[idx_c],
            )
            m_ct, w_ct = self._nn_match_from_dist(
                dist_ct,
                caliper,
                target_order=row_order[idx_c],
                pool_order=row_order[idx_t],
                pscore_target=None if pscore is None else pscore[idx_c],
                pscore_pool=None if pscore is None else pscore[idx_t],
            )
            att_part = self._compute_effect(Y, t_use, idx_c, X, m_tc, w_tc)
            atc_part = self._compute_effect(Y, idx_c, idx_t, X, m_ct, w_ct)
            n_t, n_c = len(t_use), len(idx_c)
            att = (n_t * att_part + n_c * (-atc_part)) / (n_t + n_c)
            # Matched-pair SE of the two legs combined as the estimate
            # combines them, pairs taken as independent within and across
            # legs (the assumption of 'ai'):
            #   Var = [n_t^2 Var(mean_t) + n_c^2 Var(mean_c)] / N^2.
            # The treated->control leg alone, which this used to report, is
            # the SE of the ATT and changes when the arms are relabelled.
            se_t = self._ai_se(Y, X, T, t_use, idx_c, m_tc, w_tc)
            se_c = self._ai_se(Y, X, T, idx_c, idx_t, m_ct, w_ct)
            se = float(np.sqrt((n_t * se_t) ** 2 + (n_c * se_c) ** 2) / (n_t + n_c))
            assign_matches, assign_weights = m_tc, w_tc
            # Keep the control->treated leg too: the ATE matched frame needs
            # both directions to form the Abadie-Imbens weight 1 + K_M(i).
            self._ate_reverse = (m_ct, w_ct)

        # Distance from each unit to its matches, for the order in which
        # the matched frame lists them (_n1 is the nearest). Bookkeeping:
        # the estimate above does not read it.
        def pair_block(pos_from: np.ndarray, pos_to: np.ndarray) -> np.ndarray:
            if self.mahvars and self._X_mah is not None:
                return self._mahvars_block(pos_from, pos_to)
            return self._distance_block(X, pos_from, pos_to, pscore)

        assign_distances = match_distances(pair_block, t_use, idx_c, assign_matches)
        self._ate_reverse_distances = (
            None
            if self.estimand == "ATT"
            else match_distances(pair_block, idx_c, idx_t, self._ate_reverse[0])  # type: ignore[index]  # noqa: E501
        )

        balance = self._balance_table(X, T, pscore)

        # Record the treated→control assignment so fit() can assemble the
        # psmatch2-style matched-sample frame.  Expand back to the full
        # treated index: off-support / unmatched treated get empty matches.
        full_matches = [np.array([], dtype=int)] * len(idx_t)
        full_weights = [np.array([], dtype=float)] * len(idx_t)
        full_distances = [np.array([], dtype=float)] * len(idx_t)
        pos_in_full = {int(p): k for k, p in enumerate(idx_t)}
        for j, t_pos in enumerate(t_use):
            k = pos_in_full[int(t_pos)]
            full_matches[k] = assign_matches[j]
            full_weights[k] = assign_weights[j]
            full_distances[k] = assign_distances[j]

        self._assignment = {
            "pscore": pscore,
            "treated": T,
            "idx_t": idx_t,
            "idx_c": idx_c,
            "matches": full_matches,
            "weights": full_weights,
            "distances": full_distances,
            "support": support,
            "outcome": Y,
            # `_y` is the matched partner's outcome as psmatch2 records it,
            # which under llr-compat is the smoothed value.
            "outcome_frame": Y_eff,
            "neighbors": True,
            # Treatment-model fit (unclipped score, design, OIM covariance)
            # for the estimated-score variance correction.
            "ps_fit": ps_fit,
        }

        return att, se, balance

    def _is_cell_method(self) -> bool:
        """Stratification and CEM compare arms within cells."""
        return self.method in ("stratify", "cem")

    def _ate_coefficients(
        self,
        assignment: dict[str, Any],
        matches_ct: List[np.ndarray],
        weights_ct: List[np.ndarray],
    ) -> np.ndarray:
        """``c`` with ``ATE estimate = sum_i c_i Y_i`` (no bias correction).

        The estimate is ``(n_t * mean_t + n_c * mean_c) / N`` where
        ``mean_t`` averages ``Y_i - sum_j w_ij Y_j`` over the matched
        treated and ``mean_c`` averages ``sum_i w_ji Y_i - Y_j`` over the
        matched controls (see :meth:`_fit_nearest`). With every unit matched
        this is ``c_i = (2 D_i - 1)(1 + K_M(i)) / N``.
        """
        idx_t = np.asarray(assignment["idx_t"], dtype=int)
        idx_c = np.asarray(assignment["idx_c"], dtype=int)
        n = len(assignment["treated"])
        coef = np.zeros(n, dtype=float)
        for own, other, matches, weights, sign in (
            (idx_t, idx_c, assignment["matches"], assignment["weights"], 1.0),
            (idx_c, idx_t, matches_ct, weights_ct, -1.0),
        ):
            n_matched = sum(1 for m in matches if len(m) > 0)
            if n_matched == 0:  # pragma: no cover - _compute_effect raised
                continue
            leg = sign * len(own) / (len(idx_t) + len(idx_c)) / n_matched
            for i, (m, w) in enumerate(zip(matches, weights)):
                if len(m) == 0:
                    continue
                coef[own[i]] += leg
                np.add.at(coef, other[np.asarray(m, dtype=int)], -leg * np.asarray(w))
        return coef

    def _warn_incomplete_treated_coverage(
        self,
        assignment: dict[str, Any],
        model_info: dict[str, Any],
    ) -> None:
        """Warn when the ATT does not cover every on-support treated unit.

        Three mechanisms drop treated units, and all three are silent
        without this: a caliper that excludes every donor, common-support
        trimming, and -- for ``replace=False`` -- an exhausted control pool.
        The last is the dangerous one, because nothing about the returned
        number hints that most of the treated sample never entered it.
        """
        matches = assignment["matches"]
        support = np.asarray(assignment["support"], dtype=bool)
        idx_t = np.asarray(assignment["idx_t"], dtype=int)
        idx_c = np.asarray(assignment["idx_c"], dtype=int)

        on_support = support[idx_t]
        n_target = int(np.sum(on_support))
        if n_target == 0:
            return

        n_full = 0
        n_none = 0
        for i, m in enumerate(matches):
            if not on_support[i]:
                continue
            got = len(m)
            if got == 0:
                n_none += 1
            elif got >= self.n_matches:
                n_full += 1

        n_partial = n_target - n_full - n_none
        model_info["n_treated_unmatched"] = n_none
        model_info["n_treated_partially_matched"] = n_partial

        if n_none == 0 and n_partial == 0:
            return

        n_control = int(np.sum(support[idx_c]))
        needed = self.n_matches * n_target
        pool_exhausted = (not self.replace) and needed > n_control

        parts = []
        if n_none:
            parts.append(
                f"{n_none} of {n_target} on-support treated units found no "
                f"match at all and are EXCLUDED from the reported ATT "
                f"({100.0 * n_none / n_target:.0f}% of the treated sample)"
            )
        if n_partial:
            parts.append(
                f"{n_partial} matched fewer than the requested "
                f"n_matches={self.n_matches}"
            )
        cause = (
            (
                f" Cause: replace=False needs n_matches x n_treated = "
                f"{needed} control units but only {n_control} are on "
                f"support, so the pool is exhausted and the units matched "
                f"last get the worst partners (or none). Use replace=True, "
                f"reduce n_matches, or accept the restricted estimand."
            )
            if pool_exhausted
            else (
                " Cause: the caliper or common-support rule left those "
                "treated units without an admissible donor. Widen the "
                "caliper, or accept the restricted estimand."
            )
        )
        warnings.warn(
            "sp.match: "
            + "; ".join(parts)
            + "."
            + cause
            + " The reported effect is an ATT over the matched subset, which "
            "is selected non-randomly.",
            UserWarning,
            stacklevel=3,
        )

    def _warn_arbitrary_ties(
        self,
        assignment: dict[str, Any],
        model_info: dict[str, Any],
    ) -> None:
        """Warn when ``ties='first'`` chose among equally close matches.

        With discrete covariates, or a propensity score that takes few
        distinct values, many units sit at exactly the same distance. The
        default keeps the one with the lowest row label, so the estimate
        is a function of the labels and every unit with that score is
        matched to the same partner. Nothing in the returned number shows
        it; the count does.
        """
        stats = getattr(self, "_tie_stats", None)
        if not stats or not self.replace or self.ties == "matchit":
            return
        n_tied = int(stats["targets"])
        model_info["n_units_with_tied_matches"] = n_tied
        model_info["n_tied_matches_left_out"] = int(stats["left_out"])
        if n_tied == 0 or self.ties != "first":
            return
        n_target = len(assignment["idx_t"])
        if self.estimand != "ATT":
            n_target += len(assignment["idx_c"])
        used = {int(j) for m in assignment["matches"] for j in np.asarray(m)}
        warnings.warn(
            f"sp.match: {n_tied} of {n_target} matched units "
            f"({100.0 * n_tied / max(n_target, 1):.0f}%) had more equally "
            f"close matches than the n_matches={self.n_matches} requested; "
            f"ties='first' kept the lowest row label in data.index and left out "
            f"{stats['left_out']} tied candidates"
            + (
                f", so the ATT rests on {len(used)} distinct control units"
                if self.estimand == "ATT"
                else ""
            )
            + ". The estimate therefore depends on the row labels. "
            "Pass ties='all' to average over every tied match (what Stata "
            "`teffects` and R `Matching::Match` do), or match on a distance "
            "that separates the units.",
            UserWarning,
            stacklevel=3,
        )

    def _bootstrap_se(self, clean: pd.DataFrame) -> Tuple[float, dict[str, Any]]:
        """Arm-stratified nonparametric bootstrap standard error.

        Each replication resamples units **with replacement within treatment
        arm** (so both arms stay non-empty and the arm sizes are fixed at
        their observed values), then re-runs the *whole* pipeline on the
        draw — including re-estimating the propensity score.  Re-estimating
        the score is the point: the analytic matching standard errors all
        condition on the fitted propensity score and so ignore the sampling
        variability it contributes.

        This is the estimator Stata users reach for via ``psmatch2``'s
        bootstrap prefix, and the only inference psmatch2 itself offers for
        local linear regression matching (it reports ``seatt = .`` there).

        .. warning::

           Abadie & Imbens (2008) show the nonparametric bootstrap is *not*
           generally valid for nearest-neighbour matching with a fixed
           number of matches, because the estimator is not smooth in the
           sampling distribution.  It is used here for the smooth
           kernel-class estimators (``kernel``, ``radius``, ``llr``), where
           that objection does not bite.  Requesting it for
           ``method='nearest'`` emits a warning.

        Returns
        -------
        (float, dict)
            The bootstrap SE and a ``model_info`` fragment recording the
            number of successful replications.

        References
        ----------
        Abadie, A. and Imbens, G.W. (2008). On the Failure of the Bootstrap
            for Matching Estimators. *Econometrica*, 76(6), 1537-1557.
        """
        if self.method == "nearest" and self.distance != "exact":
            warnings.warn(
                "sp.match: the nonparametric bootstrap is not generally "
                "valid for nearest-neighbour matching with a fixed number "
                "of matches (Abadie & Imbens 2008) -- the estimator is not "
                "smooth enough in the sampling distribution. Prefer "
                "se_method='abadie_imbens'.",
                UserWarning,
                stacklevel=3,
            )

        rng = np.random.default_rng(self.bootstrap_seed)
        t_rows = np.where(clean[self.treat].to_numpy() == 1)[0]
        c_rows = np.where(clean[self.treat].to_numpy() == 0)[0]

        estimates: List[float] = []
        n_failed = 0
        for _ in range(int(self.bootstrap_reps)):
            take = np.concatenate(
                [
                    rng.choice(t_rows, size=len(t_rows), replace=True),
                    rng.choice(c_rows, size=len(c_rows), replace=True),
                ]
            )
            draw = clean.iloc[take].reset_index(drop=True)
            try:
                with warnings.catch_warnings():
                    # A replication that trips a data warning is not itself
                    # noteworthy; a replication that *fails* is counted below.
                    warnings.simplefilter("ignore")
                    rep = MatchEstimator(
                        data=draw,
                        y=self.y,
                        treat=self.treat,
                        covariates=self.covariates,
                        distance=self.distance,
                        method=self.method,
                        estimand=self.estimand,
                        n_matches=self.n_matches,
                        caliper=self.caliper,
                        caliper_scale=self.caliper_scale,
                        replace=self.replace,
                        ties=self.ties,
                        tie_tolerance=self.tie_tolerance,
                        m_order=self.m_order,
                        ratio_order=self.ratio_order,
                        mahalanobis_cov=self.mahalanobis_cov,
                        exact=self.exact_vars or None,
                        covariate_calipers=self.covariate_calipers or None,
                        mahvars=self.mahvars or None,
                        bias_correction=self.bias_correction,
                        ps_poly=self.ps_poly,
                        ps_model=self.ps_model,
                        pscore=self.pscore_col,
                        strata=self.strata_col,
                        common_support=self.common_support,
                        kernel=self.kernel,
                        bwidth=self.bwidth,
                        llr_stata_compat=self.llr_stata_compat,
                        # never recurse into the bootstrap
                        se_method=(
                            "auto"
                            if self._is_cell_method() or self.distance == "exact"
                            else "ai"
                        ),
                        ai_matches=self.ai_matches,
                        n_strata=self.n_strata,
                        n_bins=self.n_bins,
                        alpha=self.alpha,
                    ).fit()
                est = float(rep.estimate)
            except (StatsPAIError, np.linalg.LinAlgError, ValueError):
                # A resample can legitimately be degenerate -- no control
                # inside the bandwidth, an arm that lost every unit, a
                # singular propensity design. Those raise StatsPAI's typed
                # errors or a linear-algebra failure; count them and carry
                # on, and let the diagnostics below expose a systematic
                # problem. Anything else is a bug in the estimator and must
                # not be swallowed by a bootstrap loop.
                n_failed += 1
                continue
            if np.isfinite(est):
                estimates.append(est)
            else:
                n_failed += 1

        info: dict[str, Any] = {
            "bootstrap_reps": int(self.bootstrap_reps),
            "bootstrap_reps_successful": len(estimates),
            "bootstrap_reps_failed": n_failed,
            "bootstrap_seed": self.bootstrap_seed,
        }
        if len(estimates) < 2:
            warnings.warn(
                f"sp.match: the bootstrap produced only {len(estimates)} "
                f"usable replication(s) out of {self.bootstrap_reps}; the "
                "standard error is left at its analytic fallback. Check "
                "common support and the bandwidth.",
                UserWarning,
                stacklevel=3,
            )
            return float("nan"), info

        if n_failed > 0.1 * self.bootstrap_reps:
            warnings.warn(
                f"sp.match: {n_failed} of {self.bootstrap_reps} bootstrap "
                "replications failed to produce an estimate. The standard "
                "error is computed from the survivors and may be optimistic.",
                UserWarning,
                stacklevel=3,
            )

        arr = np.asarray(estimates, dtype=float)
        info["bootstrap_bias"] = float(np.mean(arr)) - float(self._point_estimate)
        sd = float(np.std(arr, ddof=1))
        # A scale that a few wild replications cannot move: the
        # interquartile range over its value for a normal distribution.
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        robust = float((q75 - q25) / 1.3489795003921634)
        info["bootstrap_se_iqr"] = robust
        if len(arr) >= 20 and robust > 0 and sd > 2.0 * robust:
            # Local linear weights are unbounded when a treated unit has few
            # distinct controls inside the bandwidth, and resampling makes
            # that more likely; one such replication can dominate the
            # standard deviation.
            info["bootstrap_heavy_tails"] = True
            warnings.warn(
                f"sp.match: the bootstrap distribution has heavy tails: its "
                f"standard deviation ({sd:.4g}) is more than twice the scale "
                f"its interquartile range implies ({robust:.4g}), so a few "
                "replications dominate the reported standard error. For "
                "method='llr' this usually means the bandwidth leaves some "
                "treated units with too few controls; try a larger bwidth. "
                "The interquartile scale is in "
                "model_info['bootstrap_se_iqr'].",
                UserWarning,
                stacklevel=3,
            )
        return sd, info

    def _resolve_se_method(self) -> str:
        """Resolve ``se_method='auto'`` to a concrete estimator.

        Nearest-neighbour matching keeps the historical Abadie-Imbens
        matched-pair SE; kernel / radius matching (which has no matched-pair
        structure) uses Stata psmatch2's analytic SE.
        """
        if self.se_method != "auto":
            return self.se_method
        if self.method == "nearest":
            # Abadie-Imbens (2006) is the only estimator measured to be
            # correctly sized here (0.95-1.04x the sampling SD, coverage
            # 0.905-0.956 over 36 designs x 1000 reps; see
            # benchmarks/matching_se_coverage.py). The historical default
            # 'ai' never reached nominal coverage on that grid.
            return "abadie_imbens"
        if self.method == "llr":
            if self.llr_stata_compat:
                # The compat path is ordinary nearest-neighbour matching on a
                # smoothed outcome, so the weights are non-negative and the
                # analytic formula applies -- which is what Stata reports.
                return "psmatch2"
            # Stata psmatch2 reports seatt = . for genuine LLR: the analytic
            # formula assumes non-negative matching weights, which local
            # linear weights violate. Bootstrap is the honest default.
            return "bootstrap"
        if self.method in ("kernel", "radius"):
            return "psmatch2"
        return "ai"

    # ==================================================================
    # Kernel / radius / local linear regression matching on the score
    # ==================================================================

    def _fit_kernel(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
    ) -> Tuple[float, float, pd.DataFrame, dict[str, Any]]:
        """Kernel, radius and local linear regression matching on the score.

        Clean-room implementation (specification:
        ``docs/dev/cleanroom/psmatch2.md``).  For every treated unit ``i``
        on support, the counterfactual is a weighted mean of the control
        outcomes, ``m_i = sum_j w_ij Y_j``, with weights that sum to one:

        * ``method='kernel'``: ``w_ij`` proportional to ``K((p_j - p_i)/h)``;
        * ``method='radius'``: the same with the uniform kernel and
          ``h = caliper``, i.e. the plain mean of the controls within the
          radius;
        * ``method='llr'``: the intercept of the kernel-weighted regression
          of the control outcome on ``p_j - p_i`` evaluated at zero gap,
          written as the linear smoother ``w_ij = k_j (S2 - D d_j) / V``
          with ``k`` the kernel weights normalised to sum one,
          ``d_j = p_j - p_i``, ``D = sum k_j d_j``, ``S2 = sum k_j d_j^2``
          and ``V = S2 - D^2``.

        A treated unit without a control of positive kernel weight, or
        (LLR) whose controls do not identify a slope, is set off support
        and left out of the average.  The returned standard error is the
        matched-difference one, ``sd(Y_i - m_i) / sqrt(N1)`` (it backs
        ``se_method='ai'``); :meth:`fit` replaces it with the analytic or
        bootstrap one the caller asked for.
        """
        pscore = self._score(X, T)
        support = self._support_mask(pscore, T)

        if self.method == "radius":
            kernel_name = "uniform"
            # caliper_scale='sd' reads the radius in standard deviations of
            # the full-sample score, as nearest-neighbour matching does.
            bandwidth = float(self._resolve_caliper(pscore))
        else:
            kernel_name = self.kernel
            bandwidth = float(self.bwidth)
        local_linear = self.method == "llr"

        if local_linear and kernel_name == "epan":
            warnings.warn(
                "sp.match(method='llr', kernel='epan'): Stata psmatch2 does "
                "not perform local linear regression matching for this "
                "combination. It answers with nearest-neighbour matching on "
                "an lpoly-smoothed control outcome instead, so its ATT is a "
                "different number. StatsPAI estimates the local linear "
                "regression matching estimator. Pass llr_stata_compat=True "
                "to reproduce Stata's number, or a non-Epanechnikov kernel "
                "(e.g. kernel='tricube') to compare like with like.",
                UserWarning,
                stacklevel=3,
            )

        p_control = pscore[idx_c]
        y_control = Y[idx_c]
        matches: List[np.ndarray] = []
        weights: List[np.ndarray] = []
        gaps: List[float] = []
        for t_pos in idx_t:
            empty = (np.array([], dtype=int), np.array([], dtype=float))
            if not support[t_pos]:
                matches.append(empty[0])
                weights.append(empty[1])
                continue
            dist = p_control - pscore[t_pos]
            k_all = _kernel_weight(dist / bandwidth, kernel_name)
            used = np.flatnonzero(k_all > 0)
            total = float(np.sum(k_all[used])) if used.size else 0.0
            if used.size == 0 or not total > 0:
                support[t_pos] = False
                matches.append(empty[0])
                weights.append(empty[1])
                continue
            k = k_all[used] / total
            if local_linear:
                d = dist[used]
                mean_gap = float(np.average(d, weights=k_all[used]))
                mean_sq = float(np.dot(k, d * d))
                spread = mean_sq - mean_gap * mean_gap
                if (
                    spread < _LLR_MIN_VARIANCE
                    or spread < _LLR_MIN_RELATIVE_VARIANCE * mean_sq
                ):
                    support[t_pos] = False
                    matches.append(empty[0])
                    weights.append(empty[1])
                    continue
                w = k * (mean_sq - mean_gap * d) / spread
            else:
                w = k
            matches.append(used.astype(int))
            weights.append(np.asarray(w, dtype=float))
            gaps.append(float(Y[t_pos] - np.dot(w, y_control[used])))

        n_matched = len(gaps)
        if n_matched == 0:
            raise DataInsufficient(
                f"match: {self.method} matching found no treated unit with a "
                f"control within bandwidth {bandwidth}.",
                recovery_hint="Increase bwidth/caliper or inspect common support.",
                diagnostics={"method": self.method, "bandwidth": bandwidth},
            )
        diffs = np.asarray(gaps, dtype=float)
        att = float(np.mean(diffs))
        if n_matched < 2:
            self._se_undefined = (
                "fewer than two treated units with a control inside the " "bandwidth"
            )
            se = float("nan")
        else:
            se = float(np.std(diffs, ddof=1) / np.sqrt(n_matched))

        balance = self._balance_table(X, T, pscore)
        self._assignment = {
            "pscore": pscore,
            "treated": T,
            "idx_t": idx_t,
            "idx_c": idx_c,
            "matches": matches,
            "weights": weights,
            "support": support,
            "outcome": Y,
            # many controls per treated unit with fractional weights: no
            # discrete-neighbour columns in the matched frame
            "neighbors": False,
        }
        extra_info: dict[str, Any] = {
            "kernel": kernel_name,
            "bwidth": bandwidth,
            "n_on_support": int(np.sum(support)),
            "n_matched_treated": int(n_matched),
        }
        return att, se, balance, extra_info

    @staticmethod
    def _stable_index_order(index: Any) -> np.ndarray:
        """Numeric rank of DataFrame index labels for deterministic tie-breaking."""
        labels = np.asarray(pd.Index(index))
        n = len(labels)
        try:
            order = np.argsort(labels, kind="mergesort")
        except TypeError:
            order = np.array(
                sorted(
                    range(n),
                    key=lambda i: (
                        type(labels[i]).__name__,
                        repr(labels[i]),
                        i,
                    ),
                ),
                dtype=int,
            )
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(n, dtype=float)
        return np.asarray(ranks, dtype=float)

    def _compute_distance_matrix(
        self,
        X: np.ndarray,
        idx_from: np.ndarray,
        idx_to: np.ndarray,
        pscore: Optional[np.ndarray] = None,
    ) -> Any:
        """Distances between two groups: a matrix, or row blocks on demand.

        With-replacement matching reads the matrix one target row at a time,
        so for it the rows are computed lazily in blocks (same ``cdist``
        call, bit-identical values): the full ``n_treated x n_control``
        matrix was ~0.8 GB at n = 20,000 and grows quadratically.

        Without replacement the rows are read in the processing order, one
        target at a time, so they are computed one at a time as well (the
        ``'smallest_min_dist'`` order takes its row minima from blocks
        first). Only the dynamic orders (``'closest'`` / ``'farthest'``),
        which re-read every remaining row at every step, still build the
        matrix in full.
        """
        lazy_rows = not self.replace and self.m_order not in ("closest", "farthest")
        if self._pairs is not None and self.method == "nearest":
            pairs = self._pairs

            def block(rows: np.ndarray) -> np.ndarray:
                base = (
                    self._mahvars_block(idx_from[rows], idx_to)
                    if self.mahvars
                    else self._distance_block(X, idx_from[rows], idx_to, pscore)
                )
                return pairs.apply(base, idx_from[rows], idx_to)

            if self.replace:
                # no ``points``: the k-d tree does not see the constraints
                return _LazyDistance(block, (len(idx_from), len(idx_to)))
            if lazy_rows:
                return _LazyDistance(block, (len(idx_from), len(idx_to)), cache_rows=1)
            self._warn_dense_distance(len(idx_from), len(idx_to))
            return block(np.arange(len(idx_from)))
        if self.replace and self.method not in ("kernel", "radius", "llr"):
            return _LazyDistance(
                lambda rows: self._distance_block(X, idx_from[rows], idx_to, pscore),
                (len(idx_from), len(idx_to)),
                points=lambda: self._metric_points(X, idx_from, idx_to),
            )
        if lazy_rows and self.method == "nearest":
            return _LazyDistance(
                lambda rows: self._distance_block(X, idx_from[rows], idx_to, pscore),
                (len(idx_from), len(idx_to)),
                cache_rows=1,
            )
        if not self.replace:
            self._warn_dense_distance(len(idx_from), len(idx_to))
        return self._distance_block(X, idx_from, idx_to, pscore)

    #: Size of a dense distance matrix (bytes) from which it is announced.
    _DENSE_WARN_BYTES = 1 << 30

    def _warn_dense_distance(self, n_from: int, n_to: int) -> None:
        """Say how large the full distance matrix is before allocating it."""
        nbytes = 8 * int(n_from) * int(n_to)
        if nbytes < self._DENSE_WARN_BYTES:
            return
        warnings.warn(
            f"sp.match(replace=False, m_order={self.m_order!r}) builds the "
            f"full {n_from:,} x {n_to:,} distance matrix "
            f"({nbytes / 2**30:.1f} GiB) and rescans it at every step. The "
            "static orders ('largest', 'smallest', 'data', "
            "'smallest_min_dist') match in memory proportional to the "
            "sample size.",
            UserWarning,
            stacklevel=5,
        )

    def _mahvars_block(self, idx_from: np.ndarray, idx_to: np.ndarray) -> np.ndarray:
        """Mahalanobis distances on ``mahvars`` (pooled within-arm covariance)."""
        X_m = self._X_mah
        assert X_m is not None
        cov = self._mahalanobis_cov_matrix(X_m)
        if cov.ndim == 0:
            cov = np.array([[cov]])
        VI = _mahalanobis_inverse(cov)
        return np.asarray(
            cdist(X_m[idx_from], X_m[idx_to], metric="mahalanobis", VI=VI),
            dtype=float,
        )

    def _metric_points(
        self, X: np.ndarray, idx_from: np.ndarray, idx_to: np.ndarray
    ) -> Optional[_metric_tree.MetricPoints]:
        """The k-d tree search over :meth:`_distance_block`'s distances.

        ``None`` for the propensity score (searched on the sorted score) and
        wherever :func:`._metric_tree.metric_points` cannot guarantee the
        same matches.
        """
        if self.distance == "mahalanobis":
            cov = self._mahalanobis_cov_matrix(X)
            if cov.ndim == 0:
                cov = np.array([[cov]])
            return _metric_tree.metric_points(
                X[idx_from], X[idx_to], "mahalanobis", VI=_mahalanobis_inverse(cov)
            )
        if self.distance == "euclidean":
            sd = np.std(X, axis=0, ddof=1)
            sd[sd == 0] = 1.0
            return _metric_tree.metric_points(
                X[idx_from], X[idx_to], "euclidean", sd=sd
            )
        return None

    def _distance_block(
        self,
        X: np.ndarray,
        idx_from: np.ndarray,
        idx_to: np.ndarray,
        pscore: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute the distance matrix between two groups."""
        X_from = X[idx_from]
        X_to = X[idx_to]

        if self.distance == "propensity":
            # Use pre-estimated propensity scores (estimated once with actual T)
            if pscore is None:
                raise ValueError("pscore is required when distance='propensity'")
            ps_from = pscore[idx_from].reshape(-1, 1)
            ps_to = pscore[idx_to].reshape(-1, 1)
            return np.asarray(cdist(ps_from, ps_to, metric="euclidean"), dtype=float)

        elif self.distance == "mahalanobis":
            cov = self._mahalanobis_cov_matrix(X)
            if cov.ndim == 0:
                cov = np.array([[cov]])
            VI = _mahalanobis_inverse(cov)
            return np.asarray(
                cdist(X_from, X_to, metric="mahalanobis", VI=VI),
                dtype=float,
            )

        else:  # euclidean (normalized)
            sd = np.std(X, axis=0, ddof=1)
            sd[sd == 0] = 1.0
            return np.asarray(
                cdist(X_from / sd, X_to / sd, metric="euclidean"),
                dtype=float,
            )

    # ==================================================================
    # Exact matching
    # ==================================================================

    def _fit_exact(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
    ) -> Tuple[float, float, pd.DataFrame, dict[str, Any]]:
        """Exact matching: only match units with identical covariate values."""
        # Build string keys for each observation
        keys_t = self._covariate_keys(X, idx_t)
        keys_c = self._covariate_keys(X, idx_c)

        # Index control units by key
        control_map: dict[Tuple[Any, ...], List[int]] = {}
        for i, key in enumerate(keys_c):
            control_map.setdefault(key, []).append(i)

        effects = []
        n_matched = 0
        for i, key in enumerate(keys_t):
            if key not in control_map:
                continue
            c_indices = control_map[key]
            y_t = Y[idx_t[i]]
            y_c_mean = np.mean(Y[idx_c[c_indices]])
            effects.append(y_t - y_c_mean)
            n_matched += 1

        if n_matched == 0:
            raise DataInsufficient(
                "match: exact matching found no treated units with exact matches.",
                recovery_hint=(
                    "Consider distance='mahalanobis', method='cem', or coarser "
                    "covariates."
                ),
            )

        att = float(np.mean(effects))
        if n_matched > 1:
            se = float(np.std(effects, ddof=1) / np.sqrt(n_matched))
        else:
            se = float("nan")
            self._se_undefined = (
                "one treated unit with an exact match, so the spread of "
                "the matched effects cannot be estimated"
            )

        pscore = self._score(X, T)
        balance = self._balance_table(X, T, pscore)
        extra = {
            "n_matched_treated": n_matched,
            "n_unmatched_treated": len(keys_t) - n_matched,
        }
        return att, se, balance, extra

    @staticmethod
    def _covariate_keys(
        X: np.ndarray,
        indices: np.ndarray,
    ) -> List[Tuple[Any, ...]]:
        """Create hashable keys for exact matching."""
        return [tuple(X[i]) for i in indices]

    # ==================================================================
    # Subclassification / propensity score stratification
    # ==================================================================

    def _fit_stratify(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
    ) -> Tuple[float, float, pd.DataFrame, dict[str, Any]]:
        """
        Propensity score stratification (Rosenbaum & Rubin 1984).

        Partition the sample into strata by propensity score quantiles,
        compute within-stratum treatment effects, then weight by the
        proportion of treated (ATT) or total (ATE) units per stratum.
        """
        no_score = (
            X.shape[1] == 0
            and self._given_pscore is None
            and self._given_strata is not None
        )
        # Given strata and nothing to fit a score on (Becker and Ichino's
        # atts with blockid() only): there is no score to report.
        pscore = np.full(len(T), np.nan) if no_score else self._score(X, T)

        if self._given_strata is not None:
            # the strata as given (the blocks of sp.pscore)
            labels, strata = np.unique(self._given_strata, return_inverse=True)
            strata = np.ravel(strata)
            n_strata = len(labels)
        else:
            # Create strata from propensity score quantiles
            n_strata = self.n_strata
            boundaries = np.quantile(pscore, np.linspace(0, 1, n_strata + 1))
            boundaries[0] -= 1e-6
            boundaries[-1] += 1e-6
            strata = np.digitize(pscore, boundaries) - 1
            strata = np.clip(strata, 0, n_strata - 1)

        # Collect per-stratum effects, weights, and variance components
        strata_results = []  # list of (tau, weight, var_t, var_c)

        single_strata: List[str] = []
        given = self._given_strata is not None
        counted = "" if given else " (numbered from the lowest score)"

        def stratum_name(s: int) -> str:
            # the caller's own label, or the rank of a score quantile
            return repr(labels[s]) if given else str(s + 1)

        for s in range(n_strata):
            in_s = strata == s
            t_in = in_s & (T == 1)
            c_in = in_s & (T == 0)
            n_t_s = t_in.sum()
            n_c_s = c_in.sum()

            if n_t_s == 0 or n_c_s == 0:
                continue

            tau_s = Y[t_in].mean() - Y[c_in].mean()

            if self.estimand == "ATT":
                w_s = float(n_t_s)
            else:
                w_s = float(n_t_s + n_c_s)

            # Within-stratum variance components. With a single unit in
            # an arm the variance of that arm's mean is not estimable; it
            # is not zero.
            vt = np.var(Y[t_in], ddof=1) / n_t_s if n_t_s >= 2 else np.nan
            vc = np.var(Y[c_in], ddof=1) / n_c_s if n_c_s >= 2 else np.nan

            strata_results.append((tau_s, w_s, vt, vc))
            if n_t_s < 2 or n_c_s < 2:
                single_strata.append(
                    f"stratum {stratum_name(s)} ({int(n_t_s)} treated, "
                    f"{int(n_c_s)} control)"
                )

        if len(strata_results) == 0:
            raise DataInsufficient(
                "match: no strata contain both treated and control units"
            )

        effects = np.array([r[0] for r in strata_results])
        raw_weights = np.array([r[1] for r in strata_results])
        weights = raw_weights / raw_weights.sum()

        att = float(effects @ weights)

        # SE: sum of weighted within-stratum sampling variances
        within_var = 0.0
        for (_, _, vt, vc), w_s in zip(strata_results, weights):
            within_var += w_s**2 * (vt + vc)

        se = float(np.sqrt(within_var))
        if not np.isfinite(se):
            n_single = sum(
                1 for _, _, vt, vc in strata_results if not np.isfinite(vt + vc)
            )
            named = ", ".join(single_strata[:5]) + (
                ", ..." if len(single_strata) > 5 else ""
            )
            self._se_undefined = (
                f"{n_single} of {len(strata_results)} strata hold a single "
                "treated or a single control unit, whose outcome variance "
                f"cannot be estimated: {named}{counted}; use fewer strata "
                "or se_method='bootstrap'"
            )

        balance = self._balance_table(X, T, None if no_score else pscore)
        if no_score:
            balance = pd.DataFrame(
                columns=["variable", "mean_treated", "mean_control", "smd"]
            )

        # Record the cell structure so fit() can build the matched frame.
        # A unit is "kept" iff its stratum contained both arms, i.e. iff it
        # entered one of the within-stratum comparisons above.
        keep = np.zeros(len(T), dtype=bool)
        for s in range(n_strata):
            in_s = strata == s
            if (in_s & (T == 1)).any() and (in_s & (T == 0)).any():
                keep |= in_s
        self._stratum_assignment = {
            "pscore": pscore,
            "treated": T,
            "stratum": strata,
            "keep": keep,
            "outcome": Y,
        }

        extra = {
            "n_strata": n_strata,
            "n_effective_strata": len(strata_results),
            "strata_source": "given" if self._given_strata is not None else "quantiles",
            "n_treated_in_strata": int((keep & (T == 1)).sum()),
            "n_control_in_strata": int((keep & (T == 0)).sum()),
        }
        n_t_out = int((~keep & (T == 1)).sum())
        n_c_out = int((~keep & (T == 0)).sum())
        extra["n_treated_outside_strata"] = n_t_out
        if self.estimand == "ATT" and n_t_out:
            warnings.warn(
                f"sp.match(method='stratify'): {n_t_out} of "
                f"{int((T == 1).sum())} treated units are in strata with no "
                "control unit and do not enter the estimate. The estimand "
                "is the ATT over the strata that hold both arms.",
                UserWarning,
                stacklevel=4,
            )
        elif self.estimand != "ATT" and (n_t_out or n_c_out):
            warnings.warn(
                f"sp.match(method='stratify'): {n_t_out + n_c_out} of "
                f"{len(T)} units ({n_t_out} treated, {n_c_out} control) are "
                "in strata that hold one arm only and do not enter the "
                "estimate. The estimand is the "
                f"{self.estimand} over the strata that hold both arms.",
                UserWarning,
                stacklevel=4,
            )
        return att, se, balance, extra

    # ==================================================================
    # CEM
    # ==================================================================

    def _fit_cem(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
    ) -> Tuple[float, float, pd.DataFrame, dict[str, Any]]:
        """Coarsened Exact Matching (Iacus, King & Porro 2012)."""
        n, k = X.shape

        # Coarsen each covariate. The conventions are those of the `cem`
        # packages for R and Stata (Iacus, King and Porro): Sturges' rule
        # gives the number of cut *points* from the minimum to the maximum,
        # hence one bin fewer, and a bin is closed on the right (the first
        # one on both sides).
        sturges = max(int(np.ceil(np.log2(n) + 1)) - 1, 2)
        per_covariate = self.n_bins if isinstance(self.n_bins, dict) else {}
        n_bins = self.n_bins if isinstance(self.n_bins, int) else sturges
        used: Dict[str, Any] = {}

        strata = np.zeros(n, dtype=object)
        for j in range(k):
            col = X[:, j]
            spec = per_covariate.get(self.covariates[j], n_bins)
            if isinstance(spec, np.ndarray):
                # explicit cut edges; values beyond the outer edges form
                # cells of their own
                bins = spec
                used[self.covariates[j]] = spec.tolist()
            else:
                bins = np.linspace(col.min(), col.max(), spec + 1)
                used[self.covariates[j]] = int(spec)
            digitized = (col >= bins[0]).astype(int) + np.searchsorted(
                bins[1:], col, side="left"
            )
            if j == 0:
                strata = digitized.astype(str)
            else:
                strata = np.char.add(np.char.add(strata, "_"), digitized.astype(str))

        # Match within strata
        matched_t = []
        matched_c = []
        weights_c = []
        # per matched cell: (size, difference in means, variance of it)
        cells: List[Tuple[int, float, float]] = []
        # per matched cell: (treated count, control count), and each arm's
        # sum of squared deviations from its own cell mean
        cell_counts: List[Tuple[int, int]] = []
        ss_within = {1: 0.0, 0: 0.0}

        for s in np.unique(strata):
            in_s = strata == s
            t_in = np.where(in_s & (T == 1))[0]
            c_in = np.where(in_s & (T == 0))[0]
            if len(t_in) > 0 and len(c_in) > 0:
                matched_t.extend(t_in.tolist())
                matched_c.extend(c_in.tolist())
                w = len(t_in) / len(c_in)
                weights_c.extend([w] * len(c_in))
                cell_counts.append((len(t_in), len(c_in)))
                ss_within[1] += float(np.sum((Y[t_in] - Y[t_in].mean()) ** 2))
                ss_within[0] += float(np.sum((Y[c_in] - Y[c_in].mean()) ** 2))
                if self.estimand == "ATE":
                    vt = (
                        np.var(Y[t_in], ddof=1) / len(t_in) if len(t_in) > 1 else np.nan
                    )
                    vc = (
                        np.var(Y[c_in], ddof=1) / len(c_in) if len(c_in) > 1 else np.nan
                    )
                    cells.append(
                        (
                            len(t_in) + len(c_in),
                            float(Y[t_in].mean() - Y[c_in].mean()),
                            float(vt + vc),
                        )
                    )

        if len(matched_t) == 0:
            raise DataInsufficient(
                "match: CEM found no strata with both treated and control units"
            )

        Y_t = Y[matched_t]
        Y_c = Y[matched_c]
        w_c = np.array(weights_c)

        att = float(np.mean(Y_t) - np.average(Y_c, weights=w_c))

        # Within-cell variance. The ATT is sum_s (n_ts / N_t) (mean_ts -
        # mean_cs) over the matched cells, so its variance is
        #   sum_s (n_ts / N_t)^2 (sigma_t^2 / n_ts + sigma_c^2 / n_cs),
        # with each arm's outcome variance pooled over the cells (the
        # residual variance of a regression on cell indicators): a fine
        # coarsening leaves many cells with one unit of an arm, where a
        # cell's own variance is not estimable. Through 1.43.1 the two
        # variances were taken around the arms' overall means, which adds
        # the outcome variation between cells -- the variation exact
        # matching on the cells removes from the estimate.
        n_t_cells = np.array([c[0] for c in cell_counts], dtype=float)
        n_c_cells = np.array([c[1] for c in cell_counts], dtype=float)
        df_t = n_t_cells.sum() - len(cell_counts)
        df_c = n_c_cells.sum() - len(cell_counts)
        if df_t > 0 and df_c > 0:
            sig_t = ss_within[1] / df_t
            sig_c = ss_within[0] / df_c
            share_t = n_t_cells / n_t_cells.sum()
            se = float(
                np.sqrt(np.sum(share_t**2 * (sig_t / n_t_cells + sig_c / n_c_cells)))
            )
        else:
            se = float("nan")
            self._se_undefined = (
                "every matched cell holds a single treated or a single "
                "control unit, so the outcome variance within cells cannot "
                "be estimated; use coarser bins or se_method='bootstrap'"
            )

        if self.estimand == "ATE":
            # The ATT above weights a cell by its number of treated units.
            # The ATE of the matched cells weights it by its size,
            #   tau = sum_s (n_s / n) tau_s,
            # and the cells are independent, so with the within-cell
            # (Neyman) variance of a difference in means
            #   Var = sum_s (n_s / n)^2 (s_t^2 / n_ts + s_c^2 / n_cs)
            # (Imbens and Rubin 2015, ch. 9, stratified experiments; the
            # same formula as method='stratify'). It is undefined when a
            # cell holds a single unit of an arm.
            size = np.array([c[0] for c in cells], dtype=float)
            share = size / size.sum()
            att = float(share @ np.array([c[1] for c in cells]))
            se = float(np.sqrt(share**2 @ np.array([c[2] for c in cells])))
            if not np.isfinite(se):
                n_single = sum(1 for c in cells if not np.isfinite(c[2]))
                self._se_undefined = (
                    f"{n_single} of {len(cells)} matched cells hold a single "
                    "treated or a single control unit, whose outcome "
                    "variance cannot be estimated; use coarser bins or "
                    "se_method='bootstrap'"
                )

        pscore = self._score(X, T)
        balance = self._balance_table(X, T, pscore)

        # Record the coarsened cells so fit() can build the matched frame.
        # `keep` marks the units in cells that held both arms — exactly the
        # units that entered the comparison above.
        keep = np.zeros(n, dtype=bool)
        keep[np.asarray(matched_t, dtype=int)] = True
        keep[np.asarray(matched_c, dtype=int)] = True
        self._stratum_assignment = {
            "pscore": pscore,
            "treated": T,
            "stratum": strata,
            "keep": keep,
            "outcome": Y,
        }

        n_matched_t = len(set(matched_t))
        extra = {
            "n_matched_treated": n_matched_t,
            "n_matched_control": len(set(matched_c)),
            "n_unmatched_treated": len(idx_t) - n_matched_t,
            "n_bins": n_bins if not per_covariate else used,
        }
        return att, se, balance, extra

    # ==================================================================
    # Propensity score estimation
    # ==================================================================

    @staticmethod
    def _expand_poly(X: np.ndarray, degree: int) -> np.ndarray:
        """
        Expand covariate matrix with polynomial and interaction terms.

        - degree=1: linear terms only (identity).
        - degree=2: add X^2 and all pairwise X_i * X_j interactions.
        - degree=3: add X^3 as well.

        This follows the common practice in propensity score estimation
        of including higher-order terms (Cunningham 2021, Ch. 5;
        Dehejia & Wahba 1999).
        """
        if degree <= 1:
            return X
        cols = [X]
        n, k = X.shape
        # Squared terms
        cols.append(X**2)
        # Pairwise interactions
        if k > 1:
            for i in range(k):
                for j in range(i + 1, k):
                    cols.append((X[:, i] * X[:, j]).reshape(-1, 1))
        # Cubic terms
        if degree >= 3:
            cols.append(X**3)
        return np.asarray(np.column_stack(cols), dtype=float)

    def _score(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """The score the matching runs on: the given column, or the fit."""
        return np.asarray(self._score_fit(X, T)["pscore"], dtype=float)

    def _score_fit(self, X: np.ndarray, T: np.ndarray) -> dict[str, Any]:
        """:meth:`_logit_propensity_fit`, or the column named by ``pscore``."""
        given = self._given_pscore
        if given is None:
            return self._logit_propensity_fit(
                X, T, poly=self.ps_poly, model=self.ps_model
            )
        if len(given) != len(T):
            # a caller resampled the rows; the score moves with them
            raise MethodIncompatibility(
                "match: the pscore= column does not line up with the sample"
            )
        return {"pscore": given, "p_raw": given}

    @staticmethod
    def _logit_propensity(
        X: np.ndarray,
        T: np.ndarray,
        poly: int = 1,
        model: str = "logit",
    ) -> np.ndarray:
        """
        Logit (or probit) propensity score via Newton-Raphson (IRLS).

        Parameters
        ----------
        X : ndarray, shape (n, k)
        T : ndarray, shape (n,)
        poly : int, default 1
            Polynomial expansion degree for the design matrix.
            ``poly=2`` adds squared terms and pairwise interactions,
            following the standard specification in Cunningham (2021, Ch. 5)
            and Dehejia & Wahba (1999).
        """
        fit = MatchEstimator._logit_propensity_fit(X, T, poly=poly, model=model)
        return fit["pscore"]

    @staticmethod
    def _logit_propensity_fit(
        X: np.ndarray,
        T: np.ndarray,
        poly: int = 1,
        model: str = "logit",
    ) -> dict[str, np.ndarray]:
        """Logit propensity fit with the pieces the variance corrections need.

        The maximum-likelihood fit of :func:`._binary_fit.fit_binary_index`;
        :meth:`_logit_propensity` is this method's ``"pscore"`` entry, byte
        for byte.

        Returns
        -------
        dict
            ``pscore`` -- the fitted score, what the matching runs on (it
            is not clipped: two controls with scores 1e-7 and 1e-9 are not
            at the same distance from a treated unit); ``p_raw`` -- the
            same array, kept under its earlier name;
            ``beta`` -- coefficients, constant first; ``design`` -- the
            design matrix ``[1, X_poly]``; ``covariates`` -- ``X_poly``
            without the constant; ``vcov`` -- the observed-information
            covariance ``inv(design' diag(p(1-p)) design)`` at ``beta``;
            ``density`` -- the derivative of the score with respect to the
            index, ``p(1-p)``.

        With ``model='probit'`` the score is the normal cdf of the index,
        ``density`` the normal pdf and ``vcov`` the inverse of the probit's
        observed information.
        """
        X_poly = MatchEstimator._expand_poly(X, poly)
        n = X_poly.shape[0]
        X_aug = np.column_stack([np.ones(n), X_poly])
        if model == "probit":
            return _probit_propensity_fit(X_aug, X_poly, np.asarray(T, dtype=float))

        # redundant covariates are left out and the Newton steps run on
        # the standardised design (see _binary_fit)
        fit = fit_binary_index(X_poly, T, "logit")
        beta = fit["beta"]
        vcov = fit["vcov"]
        linear = np.clip(_index_by_row(X_aug, beta), -500, 500)
        p_raw = 1 / (1 + np.exp(-linear))
        return {
            "pscore": np.asarray(p_raw, dtype=float),
            "p_raw": np.asarray(p_raw, dtype=float),
            "beta": beta,
            "design": X_aug,
            "covariates": X_poly,
            "vcov": vcov,
            "density": np.asarray(p_raw * (1.0 - p_raw), dtype=float),
        }

    # ==================================================================
    # NN matching helpers
    # ==================================================================

    def _ai_population_se(
        self,
        Y: np.ndarray,
        matches: List[np.ndarray],
        weights: List[np.ndarray],
    ) -> float:
        """Abadie-Imbens (2006) *population* ATT variance.

        This is the estimand ``Matching::Match`` reports by default
        (``Var.calc = 0``, ``sample = FALSE``). Writing ``tau_i`` for the
        matched effect of treated unit *i*, ``K_j`` for the total matching
        weight control *j* receives and ``KK_j`` for the sum of its squared
        weights::

            sigma2 = 0.5 * sum_ik w_ik (Y_i - Y_c_ik - tau)^2 / sum_ik w_ik
            V      = [ sigma2 * sum_j (K_j^2 - KK_j)
                       + sum_i (tau_i - tau)^2 ] / N_1^2

        The first term is the penalty for re-using controls (it vanishes when
        every control is used at most once); the second is the contribution of
        treatment-effect heterogeneity, which is what makes this a
        *population* rather than a *sample* variance.

        This is a different estimand from ``se_method='abadie_imbens'``, which
        reproduces Stata's ``psmatch2 , ai()``: that one targets the *sample*
        ATT and lets sigma^2(X) vary with the covariates. Neither is more
        correct; they answer different questions, and on ``MatchIt::lalonde``
        they differ by ~9%.

        References
        ----------
        Abadie, A. and Imbens, G.W. (2006). Large Sample Properties of
            Matching Estimators for Average Treatment Effects.
            *Econometrica*, 74(1), 235-267.
        """
        if self._assignment is None:  # pragma: no cover - defensive
            return float("nan")
        idx_target = np.asarray(self._assignment["idx_t"], dtype=int)
        idx_pool = np.asarray(self._assignment["idx_c"], dtype=int)
        Y = np.asarray(Y, dtype=float)

        K = np.zeros(len(idx_pool))
        KK = np.zeros(len(idx_pool))
        tau_i: List[float] = []
        pair_resid: List[np.ndarray] = []
        pair_w: List[np.ndarray] = []

        for i, (m, w) in enumerate(zip(matches, weights)):
            if len(m) == 0:
                continue
            w = np.asarray(w, dtype=float)
            y_t = Y[idx_target[i]]
            y_c = Y[idx_pool[m]]
            tau_i.append(float(y_t - np.sum(w * y_c)))
            np.add.at(K, m, w)
            np.add.at(KK, m, w**2)
            pair_resid.append(y_t - y_c)
            pair_w.append(w)

        n1 = len(tau_i)
        if n1 < 2:
            return float("nan")
        tau = np.asarray(tau_i, dtype=float)
        tau_hat = float(tau.mean())

        resid = np.concatenate(pair_resid) - tau_hat
        wcat = np.concatenate(pair_w)
        sigma2 = 0.5 * float(np.sum(wcat * resid**2) / np.sum(wcat))

        reuse = float(np.sum(K**2 - KK))
        hetero = float(np.sum((tau - tau_hat) ** 2))
        var = (sigma2 * reuse + hetero) / (n1**2)
        return float(np.sqrt(var)) if var >= 0 else float("nan")

    def _same_arm_outcome(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        pscore: np.ndarray,
        origin: Optional[np.ndarray],
    ) -> np.ndarray:
        """Mean outcome of each unit's ``ai_matches`` nearest same-arm units.

        The neighbours are found in the metric the matching runs on, which
        is what the Abadie-Imbens (2006, eq. 14) estimate of
        ``sigma^2(X_i)`` asks for: two units close in a Mahalanobis metric
        have close covariates, two units close on the propensity score need
        not, and the squared gap between their outcomes then carries the
        covariate differences as well. Units tied with the ``J``-th nearest
        all count under ``ties='all'`` and go to the earlier row under
        ``ties='first'``; under frequency weights a copy of the same
        observation is not a neighbour (``origin``).
        """
        j = self.ai_matches
        self_y = np.full(len(Y), np.nan)
        for g in (0, 1):
            idx = np.flatnonzero(T == g)
            points = None if origin is not None else self._metric_points(X, idx, idx)
            if points is not None:
                for pos, near in _metric_tree.same_arm_neighbours(
                    points, j, self.ties == "all"
                ):
                    self_y[idx[pos]] = float(np.mean(Y[idx[near]]))
                continue
            for start in range(0, len(idx), 512):
                rows = idx[start : start + 512]
                d = self._distance_block(X, rows, idx, pscore)
                d[np.arange(len(rows)), start + np.arange(len(rows))] = np.inf
                if origin is not None:
                    d[origin[rows][:, None] == origin[idx][None, :]] = np.inf
                for r, row in enumerate(rows):
                    k = min(j, int(np.sum(np.isfinite(d[r]))))
                    if k == 0:
                        continue
                    kth = np.partition(d[r], k - 1)[k - 1]
                    cand = np.flatnonzero(d[r] <= kth)
                    if self.ties != "all":
                        cand = cand[np.argsort(d[r][cand], kind="stable")][:k]
                    self_y[row] = float(np.mean(Y[idx[cand]]))
        return self_y

    def _ai_population_ate_se(
        self,
        assignment: dict[str, Any],
        matches_ct: List[np.ndarray],
        weights_ct: List[np.ndarray],
    ) -> float:
        """Abadie-Imbens (2006) *population* ATE variance.

        The ATE counterpart of :meth:`_ai_population_se`, and what
        ``Matching::Match(estimand = "ATE")`` reports by default
        (``Var.calc = 0``, ``sample = FALSE``; reproduced to 12 digits).
        With ``tau_i`` the matched effect of unit *i* (its own outcome
        against the mean of its matches, signed so that it estimates
        ``Y(1) - Y(0)``), ``K_i`` the total weight unit *i* receives as a
        match and ``KK_i`` the sum of its squared weights::

            sigma2 = 0.5 * sum_il w_il (tau_il - tau)^2 / sum_il w_il
            V      = [ sigma2 * sum_i (K_i^2 + 2 K_i - KK_i)
                       + sum_i (tau_i - tau)^2 ] / N^2

        where ``tau_il`` is the effect of unit *i* against its single match
        *l*. Both arms are matched, so the sums run over every unit and
        relabelling the arms changes nothing. Defined when every unit has
        a match; with a caliper that leaves some without one it is ``nan``.

        References
        ----------
        abadie2006large
        """
        Y = np.asarray(assignment["outcome"], dtype=float)
        idx_t = np.asarray(assignment["idx_t"], dtype=int)
        idx_c = np.asarray(assignment["idx_c"], dtype=int)
        n = len(Y)
        K = np.zeros(n)
        KK = np.zeros(n)
        tau_i: List[float] = []
        pair_resid: List[np.ndarray] = []
        pair_w: List[np.ndarray] = []
        for own, other, matches, weights, sign in (
            (idx_t, idx_c, assignment["matches"], assignment["weights"], 1.0),
            (idx_c, idx_t, matches_ct, weights_ct, -1.0),
        ):
            for i, (m, w) in enumerate(zip(matches, weights)):
                if len(m) == 0:
                    self._se_undefined = (
                        "se_method='abadie_imbens_pop' for the ATE needs "
                        "every unit to have a match, and the caliper left "
                        "some without one; use se_method='abadie_imbens'"
                    )
                    return float("nan")
                w = np.asarray(w, dtype=float)
                rows = other[np.asarray(m, dtype=int)]
                tau_i.append(float(sign * (Y[own[i]] - np.sum(w * Y[rows]))))
                np.add.at(K, rows, w)
                np.add.at(KK, rows, w**2)
                pair_resid.append(sign * (Y[own[i]] - Y[rows]))
                pair_w.append(w)
        tau = np.asarray(tau_i, dtype=float)
        tau_hat = float(tau.mean())
        resid = np.concatenate(pair_resid) - tau_hat
        wcat = np.concatenate(pair_w)
        sigma2 = 0.5 * float(np.sum(wcat * resid**2) / np.sum(wcat))
        reuse = float(np.sum(K**2 + 2.0 * K - KK))
        hetero = float(np.sum((tau - tau_hat) ** 2))
        return float(np.sqrt((sigma2 * reuse + hetero) / n**2))

    def _tie_scale(self) -> float:
        """Variance the squared distances are divided by in the tie test.

        For a propensity-score distance this is ``var(pscore)``, which makes
        ``tie_tolerance`` directly comparable to ``Matching::Match``'s
        ``distance.tolerance`` (that package weights the squared distance by
        the inverse covariance of the matching variables). Other distances are
        already standardised, so the scale is 1.
        """
        if (
            self.distance == "propensity"
            and not self.mahvars
            and self._pscore_cache is not None
        ):
            v = float(np.var(np.asarray(self._pscore_cache, dtype=float), ddof=1))
            return v if v > 0 else 1.0
        return 1.0

    def _resolve_caliper(self, pscore: Optional[np.ndarray]) -> Optional[float]:
        """Caliper width on the distance scale.

        ``caliper_scale='raw'`` (default, Stata ``psmatch2 , caliper()``)
        uses the value as given. ``'sd'`` multiplies it by the standard
        deviation of the distance measure, which is the ``MatchIt``
        ``std.caliper = TRUE`` convention.
        """
        if self.caliper is None:
            return None
        if self.caliper_scale == "raw":
            return float(self.caliper)
        if pscore is None:
            raise MethodIncompatibility(
                "match: caliper_scale='sd' scales the caliper by the "
                "standard deviation of the propensity score, which "
                f"distance={self.distance!r} does not produce.",
                recovery_hint=(
                    "Use caliper_scale='raw' with a non-propensity "
                    "distance, or set distance='propensity'."
                ),
                diagnostics={"distance": self.distance},
            )
        sd = float(np.std(np.asarray(pscore, dtype=float), ddof=1))
        return float(self.caliper) * sd

    def _mahalanobis_cov_matrix(self, X: np.ndarray) -> np.ndarray:
        """Covariance matrix defining the Mahalanobis metric.

        ``'pooled'`` (default) is the pooled *within-group* covariance
        ``S_w = [(n1-1)S1 + (n0-1)S0] / (n1 + n0 - 2)``, i.e. the metric of
        Rubin (1980) that ``MatchIt`` also uses. ``'total'`` is the
        full-sample covariance.

        The distinction matters: the full-sample covariance is inflated
        along the direction in which the groups' means differ, which is
        exactly the direction matching needs to resolve most finely, so
        using it shrinks the distances that should discriminate most.
        """
        T = self._treat_fit
        if T is None or len(T) != len(X):
            T = self.data[self.treat].to_numpy()
        if self.mahalanobis_cov == "total":
            return np.atleast_2d(np.cov(X.T))
        x1 = X[T == 1]
        x0 = X[T == 0]
        n1, n0 = len(x1), len(x0)
        if n1 < 2 or n0 < 2:  # pragma: no cover - guarded upstream
            return np.atleast_2d(np.cov(X.T))
        s1 = np.atleast_2d(np.cov(x1.T))
        s0 = np.atleast_2d(np.cov(x0.T))
        return ((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2)

    def _target_processing_order(
        self,
        dist: np.ndarray,
        target_order: np.ndarray,
        pscore_target: Optional[np.ndarray],
    ) -> np.ndarray:
        """Static processing order for without-replacement greedy matching.

        Returns ``None`` for the dynamic orders ('closest' / 'farthest'),
        which cannot be precomputed because each assignment changes which
        controls remain available.
        """
        mo = self.m_order
        if mo in ("closest", "farthest"):
            return None
        if mo == "data":
            return np.argsort(target_order, kind="stable")
        if mo == "smallest_min_dist":
            if isinstance(dist, _LazyDistance):
                parts = [np.min(b, axis=1) for b in dist.blocks() if b.shape[1]]
                row_min = (
                    np.concatenate(parts) if parts else np.full(dist.shape[0], np.inf)
                )
            else:
                row_min = np.min(dist, axis=1)
            return np.lexsort((target_order, row_min))
        if mo in ("smallest", "largest"):
            if pscore_target is None:
                raise MethodIncompatibility(
                    f"match: m_order={mo!r} orders treated units by the "
                    "propensity score, which requires distance='propensity'.",
                    recovery_hint=(
                        "Use m_order='closest'/'farthest'/'data' with a "
                        "non-propensity distance, or set distance='propensity'."
                    ),
                    diagnostics={"m_order": mo, "distance": self.distance},
                )
            key = pscore_target if mo == "smallest" else -pscore_target
            return np.lexsort((target_order, key))
        raise ValueError(f"match: unknown m_order {mo!r}")  # pragma: no cover

    def _nn_match_from_dist(
        self,
        dist: np.ndarray,
        caliper: Optional[float] = None,
        target_order: Optional[np.ndarray] = None,
        pool_order: Optional[np.ndarray] = None,
        pscore_target: Optional[np.ndarray] = None,
        pscore_pool: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        k-NN matching from a precomputed distance matrix.

        When ``self.replace=False``, each control unit can be used at most
        once across all treated units.  Treated units are processed in
        order of their minimum distance (best match first) so the greedy
        assignment favours the closest pairs.

        Equal-distance ties are resolved by the source DataFrame index:
        lower-index pool units are selected first, and without-replacement
        target processing falls back to target index order. This makes
        matching deterministic across BLAS/NumPy backends and independent of
        incidental row order when index labels preserve unit identity.

        References: Cunningham (2021, Ch. 5) discusses with- vs.
        without-replacement matching and the bias–variance trade-off.
        """
        n_target = dist.shape[0]
        matches: List[np.ndarray] = [np.array([], dtype=int) for _ in range(n_target)]
        weights: List[np.ndarray] = [np.array([], dtype=float) for _ in range(n_target)]
        if target_order is None:
            target_order = np.arange(n_target, dtype=float)
        if pool_order is None:
            pool_order = np.arange(dist.shape[1], dtype=float)
        if self.ties == "matchit" and dist.shape[1] > 0:
            return self._nn_match_matchit(
                dist, caliper, target_order, pool_order, pscore_target, pscore_pool
            )

        def _nearest_indices(d: np.ndarray, k: int) -> np.ndarray:
            finite = np.isfinite(d)
            if not np.any(finite):
                return np.array([], dtype=int)
            candidates = np.where(finite)[0]
            if 0 < k < candidates.size:
                # Only units at or below the k-th smallest distance can be
                # among the first k of the (distance, index) sort, ties at
                # the boundary included, so sorting that subset gives the
                # same selection as sorting every candidate -- which was
                # the whole cost of matching (12 s of 12.5 s at n = 30,000).
                dc = d[candidates]
                kth = np.partition(dc, k - 1)[k - 1]
                candidates = candidates[dc <= kth]
            order = np.lexsort((pool_order[candidates], d[candidates]))
            return np.asarray(candidates[order[:k]], dtype=int)

        # Without replacement each control can be used once, so the result
        # depends on the order treated units are processed in -- materially
        # so (see the `m_order` documentation on `sp.match`). The order is
        # a user choice, not an implementation detail.
        if not self.replace:
            if (
                self.distance == "propensity"
                and self._pairs is None
                and self.m_order not in ("closest", "farthest")
                and pscore_target is not None
                and pscore_pool is not None
                and dist.shape[1] > 0
                and bool(np.all(np.isfinite(pscore_target)))
                and bool(np.all(np.isfinite(pscore_pool)))
            ):
                return self._nn_match_noreplace_score(
                    np.asarray(pscore_target, dtype=float),
                    np.asarray(pscore_pool, dtype=float),
                    caliper,
                    np.asarray(target_order, dtype=float),
                    np.asarray(pool_order, dtype=float),
                )
            used = np.zeros(dist.shape[1], dtype=bool)
            static_order = self._target_processing_order(
                dist, target_order, pscore_target
            )

            def _assign(i: int) -> None:
                d = dist[i].copy()
                if caliper is not None:
                    d[d > caliper] = np.inf
                d[used] = np.inf
                k = min(self.n_matches, int(np.sum(np.isfinite(d))))
                if k == 0:
                    matches[i] = np.array([], dtype=int)
                    weights[i] = np.array([], dtype=float)
                    return
                idx = _nearest_indices(d, k)
                matches[i] = idx
                weights[i] = np.ones(k, dtype=float) / k
                used[idx] = True

            if static_order is not None and self.ratio_order == "rounds":
                # MatchIt's ratio: k passes, one control per treated unit
                # per pass; a unit unmatched in the first pass is dropped.
                got: List[List[int]] = [[] for _ in range(n_target)]
                for r in range(self.n_matches):
                    for i in static_order:
                        i = int(i)
                        if r > 0 and not got[i]:
                            continue
                        d = dist[i].copy()
                        if caliper is not None:
                            d[d > caliper] = np.inf
                        d[used] = np.inf
                        idx = _nearest_indices(d, 1)
                        if idx.size:
                            got[i].append(int(idx[0]))
                            used[idx] = True
                for i, g in enumerate(got):
                    matches[i] = np.asarray(g, dtype=int)
                    weights[i] = np.ones(len(g), dtype=float) / max(len(g), 1)
                    if not g:
                        weights[i] = np.array([], dtype=float)
                return matches, weights
            if static_order is not None:
                for i in static_order:
                    _assign(int(i))
                return matches, weights

            # Dynamic orders: at every step re-evaluate which *remaining*
            # treated unit currently has the closest (or farthest) available
            # control, and match that one next.
            remaining = set(range(n_target))
            take_min = self.m_order == "closest"
            while remaining:
                best_i = None
                best_d = None
                for i in sorted(remaining):
                    d = dist[i].copy()
                    if caliper is not None:
                        d[d > caliper] = np.inf
                    d[used] = np.inf
                    if not np.any(np.isfinite(d)):
                        continue
                    dv = float(np.min(d))
                    if best_d is None or (dv < best_d if take_min else dv > best_d):
                        best_d, best_i = dv, i
                if best_i is None:
                    break
                _assign(best_i)
                remaining.discard(best_i)
            for i in remaining:
                matches[i] = np.array([], dtype=int)
                weights[i] = np.array([], dtype=float)

            return matches, weights

        # With replacement (default): every target is matched on its own,
        # so the search runs over all of them at once.
        return self._nn_match_replace(
            dist, caliper, pool_order, pscore_target, pscore_pool
        )

    def _nn_match_matchit(
        self,
        dist: np.ndarray,
        caliper: Optional[float],
        target_order: np.ndarray,
        pool_order: np.ndarray,
        pscore_target: Optional[np.ndarray],
        pscore_pool: Optional[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Matches with R ``MatchIt``'s choice among equally close controls."""
        from ._matchit_ties import matchit_neighbors

        found = matchit_neighbors(
            np.asarray(pscore_target, dtype=float),
            np.asarray(pscore_pool, dtype=float),
            target_order,
            pool_order,
            int(self.n_matches),
            (
                np.arange(dist.shape[0])
                if self.replace
                else self._target_processing_order(dist, target_order, pscore_target)
            ),
            self.replace,
            caliper,
        )
        return found, [np.full(len(m), 1.0 / max(len(m), 1)) for m in found]

    def _nn_match_noreplace_score(
        self,
        target: np.ndarray,
        pool: np.ndarray,
        caliper: Optional[float],
        target_order: np.ndarray,
        pool_order: np.ndarray,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Greedy matching without replacement on a scalar score.

        The same rule as the row loop of :meth:`_nn_match_from_dist` (each
        target, in the ``m_order`` order, takes its ``n_matches`` nearest
        unused pool units inside the caliper, ties by pool order), found on
        the sorted pool instead of a distance row. Distance is monotone in
        the score gap, so a target's nearest unused units are the first
        unused ones on either side of its place in the sorted pool; each
        side is walked through ``n_matches`` units and on through any unit
        at the same distance as the last, which is every unit the
        (distance, pool order) sort can select. Used units are skipped
        with path-compressed pointers, so the search needs memory
        proportional to the sample, not ``n_target x n_pool`` distances.
        """
        n_target, n_pool = len(target), len(pool)
        k_max = int(self.n_matches)
        order = np.lexsort((pool_order, pool))
        ps_arr = pool[order]
        pos_all = np.searchsorted(ps_arr, target, side="left")

        mo = self.m_order
        if mo == "data":
            proc = np.argsort(target_order, kind="stable")
        elif mo == "smallest_min_dist":
            left = _score_distance(target, ps_arr[np.clip(pos_all - 1, 0, n_pool - 1)])
            left[pos_all == 0] = np.inf
            right = _score_distance(target, ps_arr[np.clip(pos_all, 0, n_pool - 1)])
            right[pos_all == n_pool] = np.inf
            proc = np.lexsort((target_order, np.minimum(left, right)))
        else:  # 'smallest' / 'largest'
            key = target if mo == "smallest" else -target
            proc = np.lexsort((target_order, key))

        ps = ps_arr.tolist()
        rank = pool_order[order].tolist()
        col = order.tolist()
        tgt = target.tolist()
        pos_list = pos_all.tolist()
        cal = None if caliper is None else float(caliper)
        # nxt[j]: first unused sorted position >= j (n_pool: none);
        # prv[j + 1] - 1: last unused sorted position <= j (-1: none).
        nxt = list(range(n_pool + 1))
        prv = list(range(n_pool + 1))
        sqrt = math.sqrt

        def _next(j: int) -> int:
            r = j
            while nxt[r] != r:
                r = nxt[r]
            while nxt[j] != r:
                nxt[j], j = r, nxt[j]
            return r

        def _prev(j: int) -> int:
            j += 1
            r = j
            while prv[r] != r:
                r = prv[r]
            while prv[j] != r:
                prv[j], j = r, prv[j]
            return r - 1

        matches: List[np.ndarray] = [np.array([], dtype=int) for _ in range(n_target)]
        weights: List[np.ndarray] = [np.array([], dtype=float) for _ in range(n_target)]

        def _take(i: int, kk: int) -> List[int]:
            """The ``kk`` nearest unused pool columns of target ``i``,
            marked used."""
            p = tgt[i]
            cand: List[Tuple[float, float, int, int]] = []
            for step in (1, -1):
                j = _next(pos_list[i]) if step == 1 else _prev(pos_list[i] - 1)
                taken = 0
                d_last = 0.0
                while 0 <= j < n_pool:
                    gap = p - ps[j]
                    # as `_score_distance` forms it: a product, then a root
                    d = sqrt(gap * gap)
                    if cal is not None and d > cal:
                        break
                    if taken >= kk and d > d_last:
                        break
                    cand.append((d, rank[j], col[j], j))
                    taken += 1
                    if taken <= kk:
                        d_last = d
                    j = _next(j + 1) if step == 1 else _prev(j - 1)
            if not cand:
                return []
            cand.sort()
            chosen = cand[:kk]
            for _, _, _, j in chosen:
                nxt[j] = j + 1
                prv[j + 1] = j
            return [c[2] for c in chosen]

        if self.ratio_order == "rounds":
            # MatchIt's ratio: k passes, one control per treated unit per
            # pass; a unit unmatched in the first pass is dropped.
            got: List[List[int]] = [[] for _ in range(n_target)]
            order_list = proc.tolist()
            for r in range(k_max):
                for i in order_list:
                    if r > 0 and not got[i]:
                        continue
                    got[i].extend(_take(i, 1))
            for i, g in enumerate(got):
                if g:
                    matches[i] = np.array(g, dtype=int)
                    weights[i] = np.ones(len(g), dtype=float) / len(g)
            return matches, weights

        for i in proc.tolist():
            chosen_cols = _take(i, k_max)
            if not chosen_cols:
                continue
            matches[i] = np.array(chosen_cols, dtype=int)
            weights[i] = np.ones(len(chosen_cols), dtype=float) / len(chosen_cols)
        return matches, weights

    def _nn_match_row(
        self, d: np.ndarray, caliper: Optional[float], pool_order: np.ndarray
    ) -> np.ndarray:
        """Matches of one target from its full distance row: the definition.

        The vectorised search in :meth:`_nn_match_replace` reproduces this
        rule; it is what runs when a block of distances is not finite.
        """
        d = d.copy()
        if caliper is not None:
            d[d > caliper] = np.inf
        candidates = np.flatnonzero(np.isfinite(d))
        k = min(self.n_matches, int(candidates.size))
        if k == 0:
            return np.array([], dtype=int)
        if k < candidates.size:
            dc = d[candidates]
            kth = np.partition(dc, k - 1)[k - 1]
            candidates = candidates[dc <= kth]
        order = np.lexsort((pool_order[candidates], d[candidates]))
        idx = np.asarray(candidates[order[:k]], dtype=int)
        with_ties = self._extend_with_ties(d, idx)
        if with_ties.size > idx.size:
            self._tie_stats["targets"] += 1
            if self.ties == "all":
                idx = with_ties
            else:
                # ties='first' kept the lowest-index unit(s) and left
                # out others at exactly the same distance.
                self._tie_stats["left_out"] += int(with_ties.size - idx.size)
        return idx

    def _nn_match_replace(
        self,
        dist: Any,
        caliper: Optional[float],
        pool_order: np.ndarray,
        pscore_target: Optional[np.ndarray],
        pscore_pool: Optional[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """With-replacement matches of every target, without a row loop.

        Both searches first collect, per target, a superset of the pool
        units that can enter its match set, then apply the rule of
        :meth:`_nn_match_row` to those candidates only. The candidates'
        distances are the values the row would hold (same expression, same
        bits), so which units count as tied is decided exactly as before.
        """
        n_target, n_pool = dist.shape
        scale = self._tie_scale()
        flat: List[np.ndarray] = []
        counts: List[np.ndarray] = []
        on_score = (
            self.distance == "propensity"
            and self._pairs is None
            and pscore_target is not None
            and pscore_pool is not None
            and n_pool > 0
            and bool(np.all(np.isfinite(pscore_target)))
            and bool(np.all(np.isfinite(pscore_pool)))
        )
        points = None
        if not on_score and getattr(dist, "points", None) is not None:
            points = dist.points()
        if on_score:
            chunks = self._score_candidates(
                np.asarray(pscore_target, dtype=float),
                np.asarray(pscore_pool, dtype=float),
                caliper,
                scale,
            )
        elif points is not None:
            chunks = _metric_tree.nearest_candidates(
                points,
                self.n_matches,
                self._kth_distance,
                lambda kth: self._candidate_radius(kth, caliper, scale),
                caliper,
            )
        else:
            chunks = self._block_candidates(dist, caliper, scale)
        for n_rows, rows, cols, dv, kth, k, block in chunks:
            if block is not None:
                # a non-finite distance: the row-by-row definition
                found = [self._nn_match_row(row, caliper, pool_order) for row in block]
                flat.extend(found)
                counts.append(np.array([len(m) for m in found], dtype=np.intp))
                continue
            out, cnt = self._select_matches(
                n_rows, rows, cols, dv, kth, k, pool_order, scale, not on_score
            )
            flat.append(out)
            counts.append(cnt)

        size = (
            np.concatenate(counts).astype(np.intp)
            if counts
            else np.zeros(0, dtype=np.intp)
        )
        cols_all = (
            np.concatenate(flat).astype(int, copy=False)
            if flat
            else np.zeros(0, dtype=int)
        )
        w_all = np.repeat(1.0 / np.maximum(size, 1), size)
        stop = np.cumsum(size)
        bounds = list(zip((stop - size).tolist(), stop.tolist()))
        # Each target gets arrays of its own, not views into the long ones:
        # a BLAS dot product rounds differently on memory that is not
        # aligned as a fresh allocation is.
        matches = [cols_all[a:b].copy() for a, b in bounds]
        weights = [w_all[a:b].copy() for a, b in bounds]
        return matches, weights

    #: Flat candidate entries handled at a time by the score search.
    _CANDIDATE_CHUNK = 1 << 21

    def _candidate_radius(
        self, kth: np.ndarray, caliper: Optional[float], scale: float
    ) -> np.ndarray:
        """Distance no unit tied with the k-th nearest can exceed.

        The tie test compares rounded squared distances, so the bound is
        loosened by far more than that rounding (and by an absolute amount
        covering squares that underflow); the test itself is then applied
        to the candidates unchanged.
        """
        with np.errstate(over="ignore", invalid="ignore"):
            radius = np.sqrt(kth * kth + self.tie_tolerance * scale)
            radius = radius * (1.0 + 1e-9) + 1e-140
        radius = np.where(np.isnan(radius), np.inf, radius)
        if caliper is not None:
            radius = np.minimum(radius, caliper)
        return np.asarray(radius, dtype=float)

    def _block_candidates(
        self, dist: Any, caliper: Optional[float], scale: float
    ) -> Iterator[Tuple[Any, ...]]:
        """Candidates read off blocks of the distance matrix."""
        n_pool = dist.shape[1]
        kk = min(self.n_matches, n_pool)
        if isinstance(dist, _LazyDistance):
            blocks = dist.blocks()
        else:
            step = max(1, _LazyDistance._CELLS // max(n_pool, 1))
            blocks = (
                np.asarray(dist[a : a + step]) for a in range(0, dist.shape[0], step)
            )
        for block in blocks:
            n_rows = block.shape[0]
            if kk == 0:
                yield n_rows, None, None, None, None, None, block
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                all_finite = bool(np.isfinite(block.sum()))
            if not all_finite:
                yield n_rows, None, None, None, None, None, block
                continue
            if kk == 1:
                nearest = block.min(axis=1)[:, None]
            else:
                nearest = np.sort(np.partition(block, kk - 1, axis=1)[:, :kk], axis=1)
            k, kth = self._kth_distance(nearest, caliper)
            radius = self._candidate_radius(kth, caliper, scale)
            radius[k == 0] = -1.0
            rows, cols = np.nonzero(block <= radius[:, None])
            yield n_rows, rows, cols, block[rows, cols], kth, k, None

    @staticmethod
    def _kth_distance(
        nearest: np.ndarray, caliper: Optional[float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Matches available to each target and the distance of the last.

        ``nearest`` holds each target's smallest distances in ascending
        order (``inf`` where the pool has no further unit).
        """
        if caliper is None:
            k = np.sum(np.isfinite(nearest), axis=1)
        else:
            k = np.sum(nearest <= caliper, axis=1)
        kth = np.zeros(len(nearest))
        has = k > 0
        kth[has] = nearest[has, k[has] - 1]
        return k.astype(np.intp), kth

    def _score_candidates(
        self,
        target: np.ndarray,
        pool: np.ndarray,
        caliper: Optional[float],
        scale: float,
    ) -> Iterator[Tuple[Any, ...]]:
        """Candidates on a scalar score: a sort and a neighbourhood search.

        In one dimension the units nearest a target are next to it in the
        sorted pool, so the k-th smallest distance is found among the ``k``
        pool scores on either side and the candidates are a contiguous run.
        """
        n_pool = len(pool)
        kk = min(self.n_matches, n_pool)
        order = np.argsort(pool, kind="stable")
        ps = pool[order]
        window = np.arange(-kk, kk)
        step = max(1, (1 << 20) // (2 * kk))
        for start in range(0, len(target), step):
            pt = target[start : start + step]
            pos = np.searchsorted(ps, pt, side="left")
            j = pos[:, None] + window[None, :]
            inside = (j >= 0) & (j < n_pool)
            near = _score_distance(pt[:, None], ps[np.clip(j, 0, n_pool - 1)])
            near[~inside] = np.inf
            near.sort(axis=1)
            k, kth = self._kth_distance(near[:, :kk], caliper)
            radius = self._candidate_radius(kth, caliper, scale)
            # the run is located by adding to and subtracting from the
            # score, which rounds at the size of the score
            reach = radius + 1e-15 * (np.abs(pt) + radius)
            lo = np.searchsorted(ps, pt - reach, side="left")
            hi = np.searchsorted(ps, pt + reach, side="right")
            hi[k == 0] = lo[k == 0]
            width = hi - lo
            done = np.cumsum(width)
            a = 0
            while a < len(pt):
                base = int(done[a - 1]) if a else 0
                b = int(np.searchsorted(done, base + self._CANDIDATE_CHUNK, "right"))
                b = min(max(b, a + 1), len(pt))
                w = width[a:b]
                rows = np.repeat(np.arange(b - a), w)
                first = np.cumsum(w) - w
                jj = lo[a:b][rows] + (np.arange(int(w.sum())) - first[rows])
                dv = _score_distance(pt[a:b][rows], ps[jj])
                cols = order[jj]
                if caliper is not None:
                    ok = dv <= caliper
                    rows, cols, dv = rows[ok], cols[ok], dv[ok]
                yield b - a, rows, cols, dv, kth[a:b], k[a:b], None
                a = b

    def _select_matches(
        self,
        n_rows: int,
        rows: np.ndarray,
        cols: np.ndarray,
        dv: np.ndarray,
        kth: np.ndarray,
        k: np.ndarray,
        pool_order: np.ndarray,
        scale: float,
        cols_ascending: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply the matching rule to candidate (target, pool) pairs.

        ``rows`` is non-decreasing. Returns the matched pool positions of
        all targets end to end and the number each target received, in the
        order :meth:`_nn_match_row` returns them: by (distance, pool order)
        when the nearest ``k`` are kept as they are, ascending position
        when tied units were added.
        """
        with np.errstate(over="ignore"):
            d2 = (dv**2) / scale
            d2_kth = (kth**2) / scale
            tied = d2 <= d2_kth[rows] + self.tie_tolerance
        rows, cols, dv = rows[tied], cols[tied], dv[tied]
        cnt = np.bincount(rows, minlength=n_rows).astype(np.intp)
        extended = cnt > k
        by_distance = ~extended if self.ties == "all" else np.ones(n_rows, dtype=bool)
        if np.any(extended):
            self._tie_stats["targets"] += int(np.sum(extended))
            if self.ties != "all":
                # ties='first' keeps the lowest-index unit(s) and leaves
                # out others at exactly the same distance.
                self._tie_stats["left_out"] += int(np.sum((cnt - k)[extended]))

        perm = np.arange(len(rows))
        kept: Optional[np.ndarray] = None
        sub = np.flatnonzero(by_distance[rows] & (cnt[rows] > 1))
        if sub.size:
            c = cols[sub]
            perm[sub] = sub[np.lexsort((c, pool_order[c], dv[sub], rows[sub]))]
            if self.ties != "all":
                r = rows[sub]
                new = np.flatnonzero(np.concatenate(([True], r[1:] != r[:-1])))
                run = np.diff(np.concatenate((new, [len(r)])))
                rank = np.arange(len(r)) - np.repeat(new, run)
                kept = np.ones(len(rows), dtype=bool)
                kept[sub] = rank < k[r]
        if not cols_ascending:
            sub = np.flatnonzero(~by_distance[rows])
            if sub.size:
                perm[sub] = sub[np.lexsort((cols[sub], rows[sub]))]
        out = cols[perm]
        if kept is not None:
            out = out[kept]
            cnt = np.minimum(cnt, k)
        return out, cnt

    def _extend_with_ties(self, d: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Add every control tied with the k-th nearest already selected.

        Dropping a control equidistant with one that was kept makes the
        estimate depend on row order, which is why ``Matching::Match`` pools
        them by default. The comparison is on *squared* distances scaled by
        ``_tie_scale`` (the variance of the distance measure), and the pooled
        units share the target's weight equally.
        """
        if idx.size == 0:
            return idx
        cutoff = float(d[idx[-1]])
        if not np.isfinite(cutoff):  # pragma: no cover - defensive
            return idx
        scale = self._tie_scale()
        d2 = (d**2) / scale
        # the cut-off is read from the same array: squaring the scalar on
        # its own (`cutoff**2`, the C library's pow) can land one unit in
        # the last place away from numpy's product, and a control at
        # exactly the same distance would then not count as tied
        tied = np.flatnonzero(
            np.isfinite(d) & (d2 <= float(d2[idx[-1]]) + self.tie_tolerance)
        )
        if tied.size <= idx.size:
            return idx
        return np.asarray(np.union1d(idx, tied), dtype=int)

    # ==================================================================
    # Effect computation (with optional bias correction)
    # ==================================================================

    @staticmethod
    def _matched_effects(
        Y: np.ndarray,
        idx_target: np.ndarray,
        idx_pool: np.ndarray,
        matches: List[np.ndarray],
        weights: List[np.ndarray],
    ) -> np.ndarray:
        """Own outcome less the weighted mean of the matches, per target.

        Targets without a match are left out. A target with one match is
        the common case and is computed for all such targets at once, with
        the arithmetic ``np.average`` performs on a single value.
        """
        Y = np.asarray(Y)
        size = np.fromiter((len(m) for m in matches), dtype=np.intp, count=len(matches))
        has = np.flatnonzero(size > 0)
        effects = np.empty(len(has), dtype=float)
        one = size[has] == 1
        if np.any(one):
            rows = has[one]
            m_one = np.fromiter(
                (matches[i][0] for i in rows), dtype=np.intp, count=len(rows)
            )
            w_one = np.fromiter(
                (weights[i][0] for i in rows), dtype=float, count=len(rows)
            )
            if np.all(w_one != 0.0):
                y_one = (Y[idx_pool[m_one]] * w_one) / w_one
                effects[one] = Y[idx_target[rows]] - y_one
            else:
                one = np.zeros(len(has), dtype=bool)
        for at in np.flatnonzero(~one):
            i = has[at]
            y_matched = Y[idx_pool[matches[i]]]
            effects[at] = Y[idx_target[i]] - np.average(y_matched, weights=weights[i])
        return effects

    def _compute_effect(
        self,
        Y: np.ndarray,
        idx_target: np.ndarray,
        idx_pool: np.ndarray,
        X: np.ndarray,
        matches: List[np.ndarray],
        weights: List[np.ndarray],
    ) -> float:
        """
        Compute matching estimate, optionally with Abadie-Imbens (2011)
        bias correction.

        Bias correction estimates mu_0(x) by least squares on the matched
        pool units, each weighted by the number of times it is used as a
        match (``K_M``; Abadie and Imbens 2011, Section 3), then adjusts
        each matched pair:
            tau_i^BC = (Y_i - Y_j) - (mu_hat(X_i) - mu_hat(X_j))
        This is the regression of R ``Matching::Match(BiasAdjust = TRUE)``
        and of Stata ``teffects nnmatch, biasadj()``. Through 1.39.6 it was
        an unweighted regression on every pool unit, matched or not.
        """
        effects = self._matched_effects(Y, idx_target, idx_pool, matches, weights)

        if len(effects) == 0:
            # an average over no pairs is not an effect of zero
            raise DataInsufficient(
                "match: no unit found a match, so there is nothing to "
                "average"
                + (
                    f" (caliper {self.caliper}, common_support="
                    f"{self.common_support!r})."
                    if self.caliper is not None or self.common_support != "none"
                    else "."
                ),
                recovery_hint=(
                    "Widen or drop the caliper, drop common_support, or "
                    "inspect the overlap of the scores with sp.overlap_plot."
                ),
                diagnostics={
                    "caliper": self.caliper,
                    "common_support": self.common_support,
                    "n_targets": int(len(idx_target)),
                },
            )

        raw_att = float(np.mean(effects))

        if not self.bias_correction:
            return raw_att

        # --- Abadie-Imbens (2011) bias correction ---
        # mu(x) on the pool units that serve as matches, each weighted by
        # K_M, the number of times it is used (a target's matches share a
        # unit of weight).
        K = np.zeros(len(idx_pool))
        for m, w in zip(matches, weights):
            if len(m):
                w = np.asarray(w, dtype=float)
                np.add.at(K, m, w / w.sum())
        used = K > 0
        if int(used.sum()) <= X.shape[1]:
            raise DataInsufficient(
                f"match: bias_correction=True regresses the outcome on "
                f"{X.shape[1]} covariate(s) over the matched units, but only "
                f"{int(used.sum())} distinct unit(s) serve as matches.",
                recovery_hint=(
                    "Use fewer covariates, more matches (n_matches), or "
                    "bias_correction=False."
                ),
                diagnostics={
                    "n_matched_pool": int(used.sum()),
                    "n_covariates": int(X.shape[1]),
                },
            )
        sw = np.sqrt(K[used])
        X_pool_aug = np.column_stack([np.ones(int(used.sum())), X[idx_pool[used]]])
        beta_pool = _lstsq(
            X_pool_aug * sw[:, None], Y[idx_pool[used]] * sw, rcond=None
        )[0]

        # Compute bias correction for each matched pair
        corrections = []
        for i, (m, w) in enumerate(zip(matches, weights)):
            if len(m) == 0:
                continue
            x_target = np.concatenate([[1], X[idx_target[i]]])
            x_matched = np.column_stack([np.ones(len(m)), X[idx_pool[m]]])
            mu_target = x_target @ beta_pool
            mu_matched = np.average(x_matched @ beta_pool, weights=w)
            corrections.append(mu_target - mu_matched)

        if len(corrections) == 0:
            return raw_att

        bias = float(np.mean(corrections))
        return raw_att - bias

    # ==================================================================
    # Standard errors
    # ==================================================================

    def _ai_se(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        idx_t: np.ndarray,
        idx_c: np.ndarray,
        matches: List[np.ndarray],
        weights: List[np.ndarray],
    ) -> float:
        """Simple matched-pair standard error.

        Returns ``std(per-pair treatment effects, ddof=1) / sqrt(n_pairs)``.

        NOTE: despite the historical ``'ai'`` label this is NOT the
        Abadie-Imbens (2006) variance -- it treats matched pairs as
        independent and ignores the extra variance from reusing controls
        under matching *with replacement*, so it is anti-conservative
        (empirically ~0.68x the true sampling SD; ~81% coverage at a nominal
        95% level). For the rigorous Abadie-Imbens (2006) conditional-variance
        standard error pass ``se_method='abadie_imbens'`` (implemented in
        ``matching/_matched_frame.py``).
        """
        effects = self._matched_effects(Y, idx_t, idx_c, matches, weights)

        if len(effects) < 2:
            # one matched unit: the spread of the effects is undefined
            self._se_undefined = (
                "fewer than two matched units, so the spread of the matched "
                "effects cannot be estimated"
            )
            return float("nan")

        effects_arr = np.asarray(effects, dtype=float)
        n_eff = len(effects_arr)
        return float(np.std(effects_arr, ddof=1) / np.sqrt(n_eff))

    # ==================================================================
    # Balance diagnostics
    # ==================================================================

    def _balance_table(
        self,
        X: np.ndarray,
        T: np.ndarray,
        pscore: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Standardized mean differences (SMD) before matching."""
        idx_t = T == 1
        idx_c = T == 0
        rows = []

        for j, name in enumerate(self.covariates):
            x_t = X[idx_t, j]
            x_c = X[idx_c, j]
            mean_t = np.mean(x_t)
            mean_c = np.mean(x_c)
            sd_pool = np.sqrt((np.var(x_t, ddof=1) + np.var(x_c, ddof=1)) / 2)
            smd = _standardized_difference(mean_t, mean_c, sd_pool)
            rows.append(
                {
                    "variable": name,
                    "mean_treated": mean_t,
                    "mean_control": mean_c,
                    "smd": smd,
                }
            )

        if pscore is not None:
            ps_t = pscore[idx_t]
            ps_c = pscore[idx_c]
            sd_ps = np.sqrt((np.var(ps_t, ddof=1) + np.var(ps_c, ddof=1)) / 2)
            smd_ps = _standardized_difference(np.mean(ps_t), np.mean(ps_c), sd_ps)
            rows.append(
                {
                    "variable": "propensity_score",
                    "mean_treated": float(np.mean(ps_t)),
                    "mean_control": float(np.mean(ps_c)),
                    "smd": float(smd_ps),
                }
            )

        return pd.DataFrame(rows)


def _matched_balance(
    matched: pd.DataFrame, covariates: List[str]
) -> Optional[pd.DataFrame]:
    """SMD of each covariate in the matched sample.

    Means are weighted by the matched-frame weights (``_weight``: how often
    a control is used, or the kernel / stratum weight). The denominator is
    the pooled standard deviation of the *raw* sample, the one the
    before-matching table uses, so the two tables are comparable
    (``cobalt::bal.tab(s.d.denom = "pooled")``; cobalt's own default for
    an ATT is the treated group's standard deviation, which is what
    ``sp.bal_tab(estimand='ATT')`` uses). The convention is recorded in
    ``attrs['smd_denominator']``.
    """
    if not {"_weight", "_treated"} <= set(matched.columns):
        return None
    w = pd.to_numeric(matched["_weight"], errors="coerce").fillna(0.0).to_numpy()
    t = matched["_treated"].to_numpy().astype(bool)
    rows = []
    for name in covariates:
        if name not in matched.columns:
            continue
        x = pd.to_numeric(matched[name], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x)
        xt, xc = x[ok & t], x[ok & ~t]
        if xt.size < 2 or xc.size < 2:
            continue
        sd_pool = np.sqrt((np.var(xt, ddof=1) + np.var(xc, ddof=1)) / 2)
        wt, wc = w[ok & t], w[ok & ~t]
        if wt.sum() <= 0 or wc.sum() <= 0:
            continue
        mean_t = float(np.average(xt, weights=wt))
        mean_c = float(np.average(xc, weights=wc))
        rows.append(
            {
                "variable": name,
                "mean_treated": mean_t,
                "mean_control": mean_c,
                "smd": _standardized_difference(mean_t, mean_c, sd_pool),
            }
        )
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out.attrs["stage"] = "after matching"
    out.attrs["smd_denominator"] = _SMD_DENOMINATOR
    return out


# ======================================================================
# Citation
# ======================================================================

# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------


def balanceplot(
    result: CausalResult,
    threshold: float = 0.1,
    ax: Any = None,
    figsize: tuple = (8, None),
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Love plot: covariate balance visualization (SMD dot plot).

    Displays standardized mean differences (SMD) for each covariate.
    The standard threshold for good balance is |SMD| < 0.1.

    Parameters
    ----------
    result : CausalResult
        Result from ``match()`` or ``ebalance()``.
    threshold : float, default 0.1
        SMD threshold lines.
    ax : matplotlib Axes, optional
    figsize : tuple
        Height auto-scales with number of covariates if None.
    title : str, optional

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> age = rng.normal(40, 8, n)
    >>> edu = rng.normal(12, 2, n)
    >>> ps = 1 / (1 + np.exp(-(0.05 * (age - 40) + 0.1 * (edu - 12))))
    >>> training = rng.binomial(1, ps)
    >>> wage = 20 + 0.3 * age + 0.5 * edu + 4.0 * training + rng.normal(0, 3, n)
    >>> df = pd.DataFrame({"wage": wage, "training": training,
    ...                    "age": age, "edu": edu})
    >>> result = sp.match(df, y="wage", treat="training",
    ...                   covariates=["age", "edu"])
    >>> fig, ax = sp.balanceplot(result)
    >>> fig.savefig("balance.png")  # doctest: +SKIP
    >>> type(ax).__name__
    'Axes'
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required.")

    balance = result.detail
    if balance is None or "smd" not in balance.columns:
        raise ValueError("No balance table. Use match() result.")

    n_vars = len(balance)
    if figsize[1] is None:
        figsize = (figsize[0], max(4, n_vars * 0.4 + 1))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    variables = balance["variable"].values
    smd = balance["smd"].values
    y_pos = np.arange(n_vars)

    # Color by balance quality
    colors = ["#27AE60" if abs(s) < threshold else "#E74C3C" for s in smd]

    ax.scatter(smd, y_pos, c=colors, s=60, zorder=5, edgecolors="white", linewidth=0.5)
    ax.barh(y_pos, smd, height=0.02, color="#BDC3C7", zorder=2)

    # Threshold lines
    ax.axvline(x=threshold, color="#E74C3C", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(x=-threshold, color="#E74C3C", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(variables, fontsize=10)
    ax.set_xlabel("Standardized Mean Difference (SMD)", fontsize=11)
    ax.set_title(title or "Covariate Balance (Love Plot)", fontsize=13)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig, ax


def psplot(
    data: pd.DataFrame,
    treat: str,
    covariates: List[str],
    *,
    n_bins: int = 40,
    ax: Any = None,
    figsize: tuple = (8, 5),
    title: Optional[str] = None,
    labels: tuple = ("Control", "Treated"),
    colors: tuple = ("#3498DB", "#E74C3C"),
    trim: Optional[float] = None,
) -> Tuple[Any, Any]:
    """
    Propensity score distribution plot (common support diagnostic).

    Overlays histograms of the estimated propensity score for treated
    and control groups, so the user can visually assess whether the
    common support (overlap) assumption holds.

    Parameters
    ----------
    data : pd.DataFrame
    treat : str
        Binary treatment column.
    covariates : list of str
        Covariates used to estimate the propensity score.
    n_bins : int, default 40
        Number of histogram bins.
    ax : matplotlib Axes, optional
    figsize : tuple
    title : str, optional
    labels : tuple of str
        Labels for (control, treated).
    colors : tuple of str
        Colors for (control, treated).
    trim : float, optional
        If set, draw vertical lines at (trim, 1-trim) to show
        the recommended trimming region.

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import statspai as sp, numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> D = rng.binomial(1, 1 / (1 + np.exp(-(x1 + 0.5 * x2))))
    >>> df = pd.DataFrame({"D": D, "x1": x1, "x2": x2})
    >>> fig, ax = sp.psplot(df, treat="D", covariates=["x1", "x2"])
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required.")

    df = data[[treat] + covariates].dropna()
    T = df[treat].values.astype(int)
    X = df[covariates].values.astype(float)

    pscore = MatchEstimator._logit_propensity(X, T)
    ps_c = pscore[T == 0]
    ps_t = pscore[T == 1]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    bins = np.linspace(0, 1, n_bins + 1)

    # Control: mirrored downward
    ax.hist(
        ps_c,
        bins=bins,
        alpha=0.6,
        color=colors[0],
        label=labels[0],
        density=True,
        edgecolor="white",
        linewidth=0.3,
    )
    # Treated: upward
    ax.hist(
        ps_t,
        bins=bins,
        alpha=0.6,
        color=colors[1],
        label=labels[1],
        density=True,
        edgecolor="white",
        linewidth=0.3,
    )

    # Trimming region
    if trim is not None:
        ax.axvline(
            x=trim,
            color="#8E44AD",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label=f"Trim [{trim:.2f}, {1 - trim:.2f}]",
        )
        ax.axvline(x=1 - trim, color="#8E44AD", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_xlabel("Propensity Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(title or "Propensity Score Distribution (Common Support)", fontsize=13)
    ax.set_xlim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig, ax


CausalResult._CITATIONS["matching"] = (
    "@article{abadie2006large,\n"
    "  title={Large Sample Properties of Matching Estimators for "
    "Average Treatment Effects},\n"
    "  author={Abadie, Alberto and Imbens, Guido W},\n"
    "  journal={Econometrica},\n"
    "  volume={74},\n"
    "  number={1},\n"
    "  pages={235--267},\n"
    "  year={2006},\n"
    "  publisher={Wiley}\n"
    "}"
)
