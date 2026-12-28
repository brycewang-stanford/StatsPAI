"""
Matching module for StatsPAI.

Unified interface for matching estimators:

- Nearest-neighbor matching (propensity score, Mahalanobis, Euclidean)
- Exact matching
- Coarsened Exact Matching (CEM)
- Propensity score stratification / subclassification
- Abadie-Imbens (2011) bias correction
- Entropy balancing (Hainmueller 2012)
- Covariate Balancing Propensity Score (Imai-Ratkovic 2014)
- Genetic Matching (Diamond-Sekhon 2013)
- Stable Balancing Weights (Zubizarreta 2015)
- Optimal pair / full / cardinality matching (Rosenbaum 1989, 2012)
- Overlap weights (Li-Morgan-Zaslavsky 2018)

The single entry point is :func:`match` — a method-aware dispatcher
that routes ``method=`` to the correct estimator.  Standalone
functions (``ebalance``, ``cbps``, ``genmatch``, ``sbw``,
``optimal_match``, ``cardinality_match``, ``overlap_weights``) remain
fully accessible for power users who need their estimator-specific
parameters.

References
----------
Rosenbaum, P.R. and Rubin, D.B. (1983). Biometrika, 70(1), 41-55.
Abadie, A. and Imbens, G.W. (2006). Econometrica, 74(1), 235-267.
Abadie, A. and Imbens, G.W. (2011). JBES, 29(1), 1-11.
Iacus, S.M., King, G., and Porro, G. (2012). Political Analysis, 20(1), 1-24.
Hainmueller, J. (2012). Political Analysis, 20(1), 25-46.
Imai, K. and Ratkovic, M. (2014). JRSS-B, 76(1), 243-263.
Diamond, A. and Sekhon, J.S. (2013). REStat, 95(3), 932-945.
Zubizarreta, J.R. (2015). JASA, 110(511), 910-922.
Li, F., Morgan, K.L., and Zaslavsky, A.M. (2018). JASA, 113(521), 390-400.
Rosenbaum, P.R. (2012). JASA, 107(498), 691-700.
Cunningham, S. (2021). *Causal Inference: The Mixtape*. Yale University
Press. [@rosenbaum1983central]
"""

from typing import Any, Dict, List, Optional

from .._aliases import accepts_aliases
from .._input_validation import MissingPolicy, checks_input, weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import MethodIncompatibility
from ._cem_extras import l1_imbalance
from ._matched_frame import every_row_in_matched_data
from .bal_tab import BalTabResult, bal_tab
from .balance_randomization import BalanceRandomizationResult, balance_vs_randomization
from .cbps import cbps
from .ebalance import ebalance
from .full import FullMatchResult, full_match
from .genmatch import GenMatchResult, genmatch

# Underlying estimators — the dispatcher delegates here.
from .match import MatchEstimator, balanceplot
from .match import match as _match_classical
from .match import psplot
from .nnmatch import nnmatch as _nnmatch
from .optimal import (
    CardinalityMatchResult,
    OptimalMatchResult,
    cardinality_match,
    optimal_match,
)
from .overlap_weights import overlap_weights
from .ps_diagnostics import (
    BalanceDiagnosticsResult,
    PSBalanceResult,
    balance_diagnostics,
    love_plot,
    overlap_plot,
    propensity_score,
    ps_balance,
    trimming,
)
from .ps_weights import energy_distance, ess, implied_weights, ps_weights
from .pscore import PScoreResult, pscore
from .psmatch2 import PSMatch2Result, PSTestResult, psmatch2
from .residual_balance import residual_balance
from .sbw import SBWResult, sbw
from .two_criteria import TwoCriteriaMatchResult, tighten_blocks, two_criteria_match
from .weightit import WeightItResult, weightit

# ═══════════════════════════════════════════════════════════════════════
#  Unified dispatcher — sp.match(..., method=...)
# ═══════════════════════════════════════════════════════════════════════
#
# ``sp.match`` was historically a function with built-in
# ``method=`` for `nearest` / `stratify` / `cem` / `psm` /
# `mahalanobis`.  v1.10 expands that to cover every advanced
# matching/weighting estimator in this subpackage:
#
#   classical  → nearest, stratify, cem, psm, mahalanobis
#   weighting  → ebalance, cbps, sbw, overlap
#   genetic    → genmatch
#   optimization-based → optimal, cardinality
#
# The classical methods retain their full kwarg surface
# (caliper / replace / bias_correction / ps_poly / n_strata /
# n_bins).  Advanced methods accept their own kwargs which we
# forward verbatim — see each estimator's docstring for details.

# These are the keyword args meaningful only to the classical
# match() implementation.  We strip them before forwarding to
# advanced estimators so a user explicitly invoking
# ``method='ebalance'`` doesn't get blamed for unknown kwargs.
_CLASSICAL_ONLY_KWARGS = frozenset(
    {
        "distance",
        "n_matches",
        "caliper",
        "replace",
        "bias_correction",
        "ps_poly",
        "n_strata",
        "n_bins",
        "common_support",
        "kernel",
        "bwidth",
        "se_method",
        "bootstrap_reps",
        "bootstrap_seed",
        "llr_stata_compat",
    }
)


class _MatchArgumentError(MethodIncompatibility, TypeError):
    """A keyword the chosen ``sp.match`` method does not take.

    Also a ``TypeError``, which is what the call raised before 1.40, so
    code that caught that keeps working.
    """


#: Spellings that belong to a sibling method: ``{method: {given: wanted}}``.
_KWARG_SYNONYMS: Dict[str, Dict[str, str]] = {
    "nnmatch": {"bias_correction": "bias_adjust", "distance": "metric"},
    "classical": {"bias_adjust": "bias_correction", "metric": "distance"},
}


def _check_method_kwargs(
    func: Any, kwargs: Dict[str, Any], method: str, kind: str
) -> None:
    """Refuse keywords ``func`` does not accept, with the right spelling."""
    import difflib
    import inspect

    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    accepted = set(params) | set(getattr(func, "__statspai_aliases__", {}) or {})
    accepted -= {"data", "y", "treat", "covariates", "treatment", "outcome"}
    unknown = [k for k in kwargs if k not in accepted]
    if not unknown:
        return
    synonyms = _KWARG_SYNONYMS.get(kind, {})
    hints = []
    for k in unknown:
        if k in synonyms and synonyms[k] in accepted:
            hints.append(f"{k}= is spelled {synonyms[k]}= for method={method!r}")
            continue
        close = difflib.get_close_matches(k, sorted(accepted), n=1, cutoff=0.75)
        if close:
            hints.append(f"did you mean {close[0]}=?")
    raise _MatchArgumentError(
        f"sp.match(method={method!r}) got unexpected keyword argument(s) "
        f"{unknown}" + (f" ({'; '.join(hints)})" if hints else "") + ".",
        recovery_hint=(
            (("; ".join(hints) + " ") if hints else "")
            + f"The keywords method={method!r} accepts are listed in "
            f"sp.describe_function('{getattr(func, '__name__', kind)}')."
        ),
        diagnostics={"unknown": unknown, "accepted": sorted(accepted)},
    )


_CLASSICAL_METHODS = frozenset(
    {
        "nearest",
        "stratify",
        "cem",
        "psm",
        "mahalanobis",
        "kernel",
        "radius",
        "llr",
    }
)

_MATCH_METHOD_ALIASES: Dict[str, str] = {
    # Classical (delegate to original match.py)
    "nearest": "nearest",
    "stratify": "stratify",
    "stratification": "stratify",
    "subclass": "stratify",
    "subclassification": "stratify",
    "cem": "cem",
    "coarsened_exact": "cem",
    "psm": "psm",  # legacy alias for nearest+propensity
    "mahalanobis": "mahalanobis",  # legacy alias for nearest+mahalanobis
    "kernel": "kernel",  # kernel propensity-score matching (psmatch2)
    "radius": "radius",  # radius matching = uniform kernel, bw=caliper
    # Local linear regression matching (Heckman, Ichimura & Todd 1997).
    "llr": "llr",
    "local_linear": "llr",
    "local_linear_regression": "llr",
    # Abadie-Imbens covariate matching (Stata teffects nnmatch)
    "nnmatch": "nnmatch",
    "teffects_nnmatch": "nnmatch",
    # Weighting
    "ebalance": "ebalance",
    "entropy_balancing": "ebalance",
    "entropy": "ebalance",
    "cbps": "cbps",
    "sbw": "sbw",
    "stable_balancing": "sbw",
    "overlap": "overlap",
    "overlap_weights": "overlap",
    "ow": "overlap",
    # Genetic
    "genmatch": "genmatch",
    "genetic": "genmatch",
    # Optimization
    "optimal": "optimal",
    "optimal_match": "optimal",
    "cardinality": "cardinality",
    "cardinality_match": "cardinality",
    "full": "full",
    "full_match": "full",
    "fullmatch": "full",
}


@accepts_aliases(_strict=True, controls="covariates")
@checks_input("match", outcome=("y",))
@_expands_categorical("covariates")
@every_row_in_matched_data
@weight_rule("match", weights=("sampling_weights", "weights"))
def match(
    data: Any = None,
    y: Optional[str] = None,
    treat: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    *,
    method: str = "nearest",
    missing: MissingPolicy = "drop",
    **kwargs: Any,
) -> Any:
    """Unified matching/weighting dispatcher.

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome column.
    treat : str
        Binary treatment indicator (0/1).
    covariates : list of str
        Pre-treatment covariates to balance/match on.
    method : str, default ``'nearest'``
        Estimator family:

        - **Classical:** ``'nearest'`` (default), ``'stratify'``,
          ``'cem'``, ``'psm'``, ``'mahalanobis'``. ``'stratify'`` with
          ``strata=`` (given block ids) or ``pscore=`` needs no
          ``covariates`` (Stata ``atts``).
        - **Covariate matching:** ``'nnmatch'`` -- Abadie-Imbens
          nearest-neighbour matching on covariates with all ties kept,
          the Abadie-Imbens (2006) variance and optional bias adjustment;
          reproduces Stata ``teffects nnmatch`` (point estimates and
          standard errors to 1e-13 on the NSW-CPS sample). Keywords:
          ``estimand`` (``'ATE'`` / ``'ATT'`` / ``'ATC'``), ``n_matches``,
          ``metric``, ``exact``, ``caliper``, ``bias_adjust``, ``vce``,
          ``vce_nn``, ``se_type`` (``'population'`` / ``'sample'``).
        - **Weighting:** ``'ebalance'``, ``'cbps'``, ``'sbw'``,
          ``'overlap'``.
        - **Genetic:** ``'genmatch'``.
        - **Optimization:** ``'optimal'`` (pairs), ``'full'`` (optimal
          full matching: every unit is used, in sets of one treated and
          several comparison units or the reverse), ``'cardinality'``.
    **kwargs
        Forwarded to the chosen estimator.  Classical methods accept
        ``distance`` / ``estimand`` / ``n_matches`` / ``caliper`` /
        ``replace`` / ``bias_correction`` / ``ps_poly`` /
        ``n_strata`` / ``n_bins`` / ``alpha``.  Advanced methods see
        their own docstring for kwargs.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    Result object whose type depends on ``method``.

    Notes
    -----
    The default estimand is the ATT. Stata ``teffects psmatch`` and
    ``teffects nnmatch`` default to the ATE: pass ``estimand='ATE'``.
    The standard error ``teffects psmatch`` reports, which charges for
    the estimated score, is selected by ``se_method=`` (see
    :class:`MatchEstimator`).

    References
    ----------
    Rosenbaum, P. R. and Rubin, D. B. (1983). The central role of the
    propensity score in observational studies for causal effects.
    *Biometrika*, 70(1), 41-55. [@rosenbaum1983central]

    Abadie, A. and Imbens, G. W. (2006). Large Sample Properties of
    Matching Estimators for Average Treatment Effects. *Econometrica*,
    74(1), 235-267. [@abadie2006large]

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> # Default: nearest-neighbour propensity-score matching
    >>> r = sp.match(df, y='log_wage', treat='union',
    ...              covariates=['education', 'experience', 'tenure'])

    >>> # Abadie-Imbens covariate matching (Stata `teffects nnmatch`)
    >>> r = sp.match(df, y='log_wage', treat='union',
    ...              covariates=['education', 'experience', 'tenure'],
    ...              method='nnmatch', bias_adjust=True)

    >>> # Entropy balancing
    >>> r = sp.match(df, y='log_wage', treat='union',
    ...              covariates=['education', 'experience'], method='ebalance')

    >>> # Genetic matching (small donor pool / population for speed)
    >>> r = sp.match(df.head(300), y='log_wage', treat='union',
    ...              covariates=['education', 'experience'], method='genmatch',
    ...              population_size=20)

    >>> # Cardinality matching
    >>> r = sp.match(df.head(300), y='log_wage', treat='union',
    ...              covariates=['education', 'experience'], method='cardinality',
    ...              smd_tolerance=0.1)
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    key = method.lower().strip().replace("-", "_")
    canon = _MATCH_METHOD_ALIASES.get(key)
    if canon is None:
        # Wording note: keep "method must be" in the message — older
        # tests grep for it (tests/test_matching.py).
        raise MethodIncompatibility(
            f"Unknown method '{method}' for sp.match — method must be "
            f"one of: {sorted(set(_MATCH_METHOD_ALIASES.values()))}",
            diagnostics={
                "method": method,
                "supported_methods": sorted(set(_MATCH_METHOD_ALIASES.values())),
            },
        )

    if (
        covariates is None
        and canon == "stratify"
        and (kwargs.get("strata") is not None or kwargs.get("pscore") is not None)
    ):
        # Becker and Ichino's atts: the blocks (or the score they are cut
        # from) are given, so no treatment model is fitted and no
        # covariate is needed; the balance table is then empty.
        covariates = []
    if y is None or treat is None or covariates is None:
        missing = [
            name
            for name, value in (
                ("y", y),
                ("treat", treat),
                ("covariates", covariates),
            )
            if value is None
        ]
        raise MethodIncompatibility(
            "sp.match requires y, treat, and covariates.",
            diagnostics={"missing": missing, "method": method},
        )

    # ── Classical: delegate to match.py:match ────────────────────────
    if canon in _CLASSICAL_METHODS:
        # Pass the canonical method name (already lowercased) plus all
        # original kwargs.  match.py knows the legacy aliases too.
        _check_method_kwargs(_match_classical, kwargs, method, "classical")
        return _match_classical(
            data=data,
            y=y,
            treat=treat,
            covariates=covariates,
            method=canon,
            **kwargs,
        )

    # ── Abadie-Imbens covariate matching: its own keyword set ─────────
    if canon == "nnmatch":
        _check_method_kwargs(_nnmatch, kwargs, method, "nnmatch")
        return _nnmatch(data=data, y=y, treat=treat, covariates=covariates, **kwargs)

    # ── Optimal full matching: shares distance= / caliper= ───────────
    if canon == "full":
        _check_method_kwargs(full_match, kwargs, method, "full")
        return full_match(data=data, y=y, treat=treat, covariates=covariates, **kwargs)

    # ── Advanced: strip classical-only kwargs and forward ────────────
    bad = [k for k in kwargs if k in _CLASSICAL_ONLY_KWARGS]
    if bad:
        raise _MatchArgumentError(
            f"method='{method}' does not accept these classical-matching "
            f"kwargs: {bad}.  See sp.{canon}() docstring for the supported "
            f"parameter list.",
            recovery_hint=(
                f"Drop {bad}, or use method='nearest' for nearest-neighbour "
                "matching options."
            ),
            diagnostics={"unknown": bad, "method": method},
        )
    _advanced = {
        "ebalance": ebalance,
        "cbps": cbps,
        "sbw": sbw,
        "overlap": overlap_weights,
        "genmatch": genmatch,
        "optimal": optimal_match,
        "cardinality": cardinality_match,
    }
    if canon in _advanced:
        _check_method_kwargs(_advanced[canon], kwargs, method, canon)

    if canon == "ebalance":
        return ebalance(data=data, y=y, treat=treat, covariates=covariates, **kwargs)
    if canon == "cbps":
        return cbps(data=data, y=y, treat=treat, covariates=covariates, **kwargs)
    if canon == "sbw":
        return sbw(data=data, y=y, treat=treat, covariates=covariates, **kwargs)
    if canon == "overlap":
        return overlap_weights(
            data=data,
            y=y,
            treat=treat,
            covariates=covariates,
            **kwargs,
        )
    if canon == "genmatch":
        return genmatch(
            data=data,
            y=y,
            treat=treat,
            covariates=covariates,
            **kwargs,
        )

    # optimal_match / cardinality_match use ``treatment``/``outcome``
    # rather than ``treat``/``y``.  Translate.
    if canon == "optimal":
        return optimal_match(
            data=data,
            treatment=treat,
            outcome=y,
            covariates=covariates,
            **kwargs,
        )
    if canon == "cardinality":
        return cardinality_match(
            data=data,
            treatment=treat,
            outcome=y,
            covariates=covariates,
            **kwargs,
        )

    raise AssertionError(  # pragma: no cover
        f"Unreachable match dispatcher branch: canonical='{canon}'."
    )


__all__ = [
    "match",
    "MatchEstimator",
    "ebalance",
    "balanceplot",
    "psplot",
    "propensity_score",
    "overlap_plot",
    "trimming",
    "love_plot",
    "ps_balance",
    "PSBalanceResult",
    "balance_diagnostics",
    "BalanceDiagnosticsResult",
    "optimal_match",
    "full_match",
    "FullMatchResult",
    "cardinality_match",
    "OptimalMatchResult",
    "CardinalityMatchResult",
    "two_criteria_match",
    "tighten_blocks",
    "TwoCriteriaMatchResult",
    "balance_vs_randomization",
    "BalanceRandomizationResult",
    "ps_weights",
    "ess",
    "energy_distance",
    "implied_weights",
    "overlap_weights",
    "cbps",
    "genmatch",
    "GenMatchResult",
    "sbw",
    "SBWResult",
    "weightit",
    "WeightItResult",
    "bal_tab",
    "l1_imbalance",
    "BalTabResult",
    "residual_balance",
    "psmatch2",
    "PSMatch2Result",
    "pscore",
    "PScoreResult",
    "PSTestResult",
]
