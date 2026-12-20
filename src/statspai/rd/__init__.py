"""
Regression Discontinuity (RD) module for StatsPAI.

Regression-discontinuity tools exposed through the StatsPAI API:

**Core estimation:**
- Sharp, Fuzzy, and Kink RD estimation with robust bias-corrected inference (CCT 2014)
- Covariate-adjusted local polynomial estimation (Calonico et al. 2019)
- Donut-hole RD for manipulation near cutoff
- Regression Discontinuity in Time (Hausman-Rapson 2018)
- Multi-cutoff and multi-score RD (Cattaneo et al. 2024)
- Boundary discontinuity / 2D RD designs (Cattaneo-Titiunik-Yu 2025)

**Bandwidth selection:**
- MSE-optimal: mserd, msetwo, msecomb1, msecomb2
- CER-optimal: cerrd, certwo, cercomb1, cercomb2 (Calonico-Cattaneo-Farrell 2020)
- Fuzzy-specific and covariate-adjusted bandwidth selection

**Inference:**
- Honest confidence intervals (Armstrong-Kolesar 2018, 2020)
- Local randomization inference with Fisher exact tests (Cattaneo-Titiunik-VB 2016)
- Window selection and sensitivity analysis
- Rosenbaum sensitivity bounds

**Treatment effect heterogeneity:**
- CATE estimation via fully interacted local linear (Calonico et al. 2025)
- ML + RD: Causal Forest, Gradient Boosting, LASSO-assisted RD

**External validity:**
- Extrapolation away from cutoff (Angrist-Rokkanen 2015)
- Multi-cutoff extrapolation (Cattaneo et al. 2024)
- External validity diagnostics

**Diagnostics & visualization:**
- Diagnostic dashboard (rdsummary)
- IMSE-optimal binned scatter with pointwise CI bands
- Density manipulation testing (CJM 2020)
- Bandwidth sensitivity, covariate balance, placebo cutoff tests
- Power analysis and sample size calculations

Examples
--------
``sp.rd`` is a callable dispatcher: the default path is the CCT
robust bias-corrected estimator (``method="rdrobust"``), and every
other RD variant is one ``method=`` away.

>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(42)
>>> n = 1000
>>> x = rng.uniform(-1, 1, n)
>>> y = 0.8 * (x >= 0) + 0.5 * x + rng.normal(0, 0.3, n)
>>> df = pd.DataFrame({"x": x, "y": y})
>>> res = sp.rd(df, y="y", x="x", c=0)          # CCT robust bias-corrected
>>> type(res).__name__
'CausalResult'
>>> round(float(res.estimate), 3)
0.738
>>> honest = sp.rd(df, y="y", x="x", c=0, method="honest")
>>> round(float(honest.estimate), 3)            # Armstrong-Kolesar honest CI
0.745
"""

import inspect as _inspect
import sys as _sys
from types import ModuleType as _ModuleType
from typing import Any as _Any
from typing import Callable as _Callable
from typing import Dict as _Dict
from typing import Optional as _Optional

from ..exceptions import MethodIncompatibility

# User-friendly aliases
from ._aliases import boundary_rd, geographic_rd, multi_cutoff_rd, multi_score_rd
from .bandwidth import rdbwselect
from .bayes_hte import BayesRDHTEResult, rd_bayes_hte
from .bias_aware import rd_bias_aware_fuzzy
from .dashboard import rd_compare, rd_dashboard, rd_robustness_table
from .diagnostics import rdbalance, rdbwsensitivity, rdplacebo, rdsummary
from .diff_in_disc import rd_diff_in_disc
from .distribution_valued import DistRDResult, rd_distribution
from .distributional_design import DDDResult, rd_distributional_design
from .extrapolate import rd_external_validity, rd_extrapolate, rd_multi_extrapolate
from .honest_ci import rd_honest
from .hte import rdbwhte, rdhte, rdhte_lincom

# v0.10 RDD frontier
from .interference import RDInterferenceResult, rd_interference
from .locrand import rdrandinf, rdrbounds, rdsensitivity, rdwinselect
from .multi_score import MultiScoreRDResult, rd_multi_score
from .optimized import rd_optimized
from .rd2d import rd2d, rd2d_bw, rd2d_plot
from .rd_discrete import rd_discrete

# v1.15 RDD polish — recent literature
from .rd_flex import rd_flex
from .rdit import rdit
from .rdmcplot import rdmcplot
from .rdml import rd_boost, rd_cate_summary, rd_forest, rd_lasso
from .rdmulti import RDMultiResult, rdmc, rdms
from .rdpower import RDPowerResult, RDSampSiResult, rdpower, rdsampsi
from .rdrobust import rdplot, rdplotdensity, rdrobust
from .rkd import rkd

# ``import statspai.rd.rdrobust as m`` binds this package's attribute, which
# the import above set to the *function*: ``m.rdplot`` then failed (top-5
# replication list, API friction). The attribute is the module itself,
# made callable as the function, so both ``statspai.rd.rdrobust(...)`` and
# ``statspai.rd.rdrobust.<helper>`` work. ``sp.rdrobust`` stays the plain
# function.
_rdrobust_fn = rdrobust


class _CallableRdrobustModule(_ModuleType):
    """The ``rdrobust`` module, callable as :func:`rdrobust`."""

    def __call__(self, *args: _Any, **kwargs: _Any) -> _Any:
        return _rdrobust_fn(*args, **kwargs)


_rdrobust_module = _sys.modules[__name__ + ".rdrobust"]
_rdrobust_module.__class__ = _CallableRdrobustModule
_sig = _inspect.signature(_rdrobust_fn)
_rdrobust_module.__signature__ = _sig  # type: ignore[attr-defined]
_rdrobust_module.__wrapped__ = _rdrobust_fn  # type: ignore[attr-defined]
rdrobust = _rdrobust_module  # type: ignore[assignment]

# ═══════════════════════════════════════════════════════════════════════
#  Unified dispatcher — sp.rd(..., method=...)
# ═══════════════════════════════════════════════════════════════════════
#
# Mirrors the IV pattern: ``sp.rd`` is the callable subpackage so
# users can write ``sp.rd(data, y, x, c)`` for the default rdrobust
# path, or ``sp.rd(..., method="honest")`` for any of the 18 estimator
# variants below — without giving up ``sp.rd.rdplot`` and friends.
#
# Diagnostics-only functions (``rdbwselect``, ``rdbwsensitivity``,
# ``rdbalance``, ``rdplacebo``, ``rdsummary``, ``rdplotdensity``,
# ``rdpower``, ``rdsampsi``, ``rdwinselect``, ``rdsensitivity``,
# ``rdrbounds``) are intentionally NOT in the ``method=`` table —
# they are not estimators of treatment effects.


_RD_METHOD_ALIASES: _Dict[str, str] = {
    # Local-polynomial bias-corrected (default, CCT 2014)
    "rdrobust": "rdrobust",
    "local_poly": "rdrobust",
    "default": "rdrobust",
    "rd": "rdrobust",
    "robust": "rdrobust",
    # Honest CIs (Armstrong-Kolesar 2018, 2020)
    "honest": "honest",
    "armstrong_kolesar": "honest",
    "optimized": "optimized",
    "rd_optimized": "optimized",
    "optrdd": "optimized",
    "imbens_wager": "optimized",
    "minimax": "optimized",
    "ak": "honest",
    # Local randomization (Cattaneo-Titiunik-VB 2016)
    "randinf": "randinf",
    "random": "randinf",
    "local_randomization": "randinf",
    "rdrandinf": "randinf",
    # CATE / heterogeneous effects (Calonico et al. 2025)
    "hte": "hte",
    "rdhte": "hte",
    "cate": "hte",
    # ML + RD
    "forest": "forest",
    "causal_forest": "forest",
    "rd_forest": "forest",
    "boost": "boost",
    "gbm": "boost",
    "rd_boost": "boost",
    "lasso": "lasso",
    "rd_lasso": "lasso",
    # Bayesian HTE
    "bayes_hte": "bayes_hte",
    "bayes": "bayes_hte",
    "rd_bayes_hte": "bayes_hte",
    # 2D / boundary RD
    "rd2d": "rd2d",
    "2d": "rd2d",
    "boundary": "rd2d",
    # Multi-cutoff
    "rdmc": "rdmc",
    "multi_cutoff": "rdmc",
    # Multi-score
    "rdms": "rdms",
    "multi_score": "rdms",
    "geographic": "rdms",
    # Kink (RKD)
    "rkd": "rkd",
    "kink": "rkd",
    # RD in time
    "rdit": "rdit",
    "time": "rdit",
    # Extrapolation
    "extrapolate": "extrapolate",
    "rd_extrapolate": "extrapolate",
    "multi_extrapolate": "multi_extrapolate",
    "rd_multi_extrapolate": "multi_extrapolate",
    # Spillover / interference
    "interference": "interference",
    "spillover": "interference",
    "rd_interference": "interference",
    # Distributional treatment effects
    "distribution": "distribution",
    "distributional": "distribution",
    "rd_distribution": "distribution",
    "distributional_design": "distributional_design",
    "rd_distributional_design": "distributional_design",
    # External validity
    "external_validity": "external_validity",
    "rd_external_validity": "external_validity",
    # v1.15: Flexible covariate adjustment (Noack-Olma-Rothe 2025)
    "flex": "flex",
    "rd_flex": "flex",
    "flexible": "flex",
    "ml_adjust": "flex",
    # v1.15: Bias-aware fuzzy CI (Noack-Rothe 2024 ECTA)
    "bias_aware": "bias_aware_fuzzy",
    "bias_aware_fuzzy": "bias_aware_fuzzy",
    "noack_rothe": "bias_aware_fuzzy",
    # v1.15: Discrete running variable (Kolesár-Rothe 2018 AER)
    "discrete": "discrete",
    "rd_discrete": "discrete",
    "kolesar_rothe": "discrete",
    "discrete_rv": "discrete",
}


_RD_ALTERNATIVES = [
    "sp.rd",
    "sp.rdrobust",
    "sp.rd.rd_honest",
    "sp.rd.rd_optimized",
    "sp.rd.rd_flex",
    "sp.rd.rd_discrete",
]


def _rd_error(
    message: str,
    *,
    diagnostics: _Optional[_Dict[str, _Any]] = None,
    recovery_hint: str = "Check the RD dispatcher method and options.",
) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=recovery_hint,
        diagnostics=diagnostics,
        alternative_functions=_RD_ALTERNATIVES,
    )


def _rd_rename(kwargs: _Dict[str, _Any], mapping: _Dict[str, str]) -> None:
    """Translate alias kwargs to the underlying estimator's expected
    names.  Mutates ``kwargs`` in place.  Raises if both alias and
    target are present (ambiguous).
    """
    for alias, target in mapping.items():
        if alias in kwargs:
            if target in kwargs:
                raise TypeError(  # pragma: no cover
                    f"Got both '{alias}' and '{target}' — pick one. "
                    f"For this method '{target}' is canonical."
                )
            kwargs[target] = kwargs.pop(alias)


def _rd_dispatch(
    data: _Any = None,
    y: _Any = None,
    x: _Any = None,
    c: _Any = 0,
    *,
    method: str = "rdrobust",
    **kwargs: _Any,
) -> _Any:
    """Unified RD dispatcher.

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome column.
    x : str
        Running variable column.  Methods that internally call it
        ``running`` accept the canonical ``x`` here too.
    c : float, default 0
        Cutoff.  Methods that call it ``cutoff`` accept ``c`` here too.
    method : str, default ``'rdrobust'``
        See :data:`_RD_METHOD_ALIASES` for the full alias table.  Aliases
        are case-insensitive and ``-``/``_`` are interchangeable.
    **kwargs
        Method-specific options forwarded to the underlying estimator.

    Returns
    -------
    Result object whose type depends on ``method``.

    Raises
    ------
    ValueError
        Unknown ``method``.
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    # ``cutoff=`` / ``running=`` are the spellings rdrobust's own decorator
    # accepts, but they used to arrive here inside ``**kwargs`` and were
    # forwarded *alongside* ``c=c`` / ``x=x`` — so ``sp.rd(..., cutoff=0)``
    # died with "received both 'cutoff' and its canonical target 'c'".
    # Fold them into the canonical slots before dispatch.
    if "cutoff" in kwargs:
        c = kwargs.pop("cutoff")
    if "running" in kwargs:
        if x is not None:
            raise TypeError("sp.rd() received both 'running' and 'x'; pass only one.")
        x = kwargs.pop("running")
    key = method.lower().strip().replace("-", "_")
    canon = _RD_METHOD_ALIASES.get(key)
    if canon is None:
        valid = sorted(set(_RD_METHOD_ALIASES.values()))
        raise _rd_error(
            f"Unknown method '{method}' for sp.rd. " f"Choose from: {valid}",
            diagnostics={"method": method, "valid_methods": valid},
            recovery_hint="Choose one of the supported RD method strings.",
        )

    # ── Methods that take (data, y, x, c) directly ───────────────────
    _passthrough_xc: _Dict[str, _Callable[..., _Any]] = {
        "rdrobust": rdrobust,
        "honest": rd_honest,
        "optimized": rd_optimized,
        "randinf": rdrandinf,
        "hte": rdhte,
        "forest": rd_forest,
        "boost": rd_boost,
        "lasso": rd_lasso,
        "rkd": rkd,
        "extrapolate": rd_extrapolate,
        "external_validity": rd_external_validity,
        # v1.15 additions
        "flex": rd_flex,
        "discrete": rd_discrete,
    }
    if canon in _passthrough_xc:
        return _passthrough_xc[canon](data=data, y=y, x=x, c=c, **kwargs)

    # ── Bias-aware fuzzy: requires ``fuzzy=`` ─────────────────────────
    if canon == "bias_aware_fuzzy":
        fuzzy = kwargs.pop("fuzzy", None)
        if fuzzy is None:
            raise _rd_error(
                "method='bias_aware_fuzzy' requires fuzzy=<treatment column>.",
                diagnostics={"method": method, "missing_argument": "fuzzy"},
                recovery_hint=(
                    "Pass fuzzy='<treatment column>' for bias-aware fuzzy RD."
                ),
            )
        return rd_bias_aware_fuzzy(
            data=data,
            y=y,
            x=x,
            c=c,
            fuzzy=fuzzy,
            **kwargs,
        )

    # ── Methods that use ``running``/``cutoff`` instead of ``x``/``c``
    if canon == "bayes_hte":
        _rd_rename(kwargs, {"x": "running", "c": "cutoff"})
        return rd_bayes_hte(
            data=data,
            y=y,
            running=x,
            cutoff=c,
            **kwargs,
        )
    if canon == "interference":
        _rd_rename(kwargs, {"x": "running", "c": "cutoff"})
        return rd_interference(
            data=data,
            y=y,
            running=x,
            cutoff=c,
            **kwargs,
        )
    if canon == "distribution":
        _rd_rename(kwargs, {"x": "running", "c": "cutoff"})
        return rd_distribution(
            data=data,
            y=y,
            running=x,
            cutoff=c,
            **kwargs,
        )
    if canon == "distributional_design":
        _rd_rename(kwargs, {"x": "running", "c": "cutoff"})
        return rd_distributional_design(
            data=data,
            y=y,
            running=x,
            cutoff=c,
            **kwargs,
        )

    # ── Multi-cutoff: ``cutoffs`` (plural) replaces ``c`` ────────────
    if canon == "rdmc":
        # Allow user to pass either ``c=[...]`` or ``cutoffs=[...]``.
        cutoffs = kwargs.pop("cutoffs", None)
        if cutoffs is None:
            cutoffs = c
        return rdmc(data=data, y=y, x=x, cutoffs=cutoffs, **kwargs)

    # ── Multi-score: needs (x1, x2, cutoff1, cutoff2) ────────────────
    if canon == "rdms":
        return rdms(data=data, y=y, **kwargs)

    # ── 2D RD: needs (x1, x2, treatment, boundary) ───────────────────
    if canon == "rd2d":
        return rd2d(data=data, y=y, **kwargs)

    # ── Multi-extrapolate: ``cutoffs`` plural ────────────────────────
    if canon == "multi_extrapolate":
        cutoffs = kwargs.pop("cutoffs", None)
        if cutoffs is None and "cutoff_var" not in kwargs:
            cutoffs = c
        return rd_multi_extrapolate(data=data, y=y, x=x, cutoffs=cutoffs, **kwargs)

    # ── RD-in-time: ``time`` and ``cutoff`` ──────────────────────────
    if canon == "rdit":
        # Accept ``x`` as the time axis alias for callers used to RDD.
        if "time" not in kwargs and x is not None:
            kwargs["time"] = x
        if "cutoff" not in kwargs and c is not None:
            kwargs["cutoff"] = c
        return rdit(data=data, y=y, **kwargs)

    raise AssertionError(  # pragma: no cover
        f"Unreachable RD dispatcher branch: canonical='{canon}'."
    )


# Public alias — ``sp.rd.fit`` mirrors ``sp.rd(...)``.
def fit(
    data: _Any = None,
    y: _Any = None,
    x: _Any = None,
    c: _Any = 0,
    *,
    method: str = "rdrobust",
    **kwargs: _Any,
) -> _Any:
    """Alias for :func:`_rd_dispatch`.  See ``sp.rd.__doc__`` for usage."""
    return _rd_dispatch(data=data, y=y, x=x, c=c, method=method, **kwargs)


class _CallableRDModule(_ModuleType):
    """ModuleType subclass that delegates ``sp.rd(...)`` calls to
    :func:`_rd_dispatch` while preserving submodule/attribute access.
    """

    def __call__(self, *args: _Any, **kwargs: _Any) -> _Any:  # noqa: D401
        return _rd_dispatch(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableRDModule
# Report ``sp.rd(data, y, x, c, *, method, ...)`` rather than
# ``(*args, **kwargs)`` to ``inspect.signature`` / ``help``.
_sys.modules[__name__].__signature__ = _inspect.signature(fit)


__all__ = [
    # callable + alias
    "fit",
    # v1.15 polish
    "rd_flex",
    "rd_bias_aware_fuzzy",
    "rd_discrete",
    "rd_dashboard",
    "rd_compare",
    "rd_robustness_table",
    # core estimators
    "rdrobust",
    "rdplot",
    "rdplotdensity",
    "rdbwselect",
    "rdbwsensitivity",
    "rdbalance",
    "rdplacebo",
    "rd_diff_in_disc",
    "rdsummary",
    "rkd",
    "rd_honest",
    "rd_optimized",
    "rdit",
    "rdmc",
    "rdmcplot",
    "rdms",
    "RDMultiResult",
    "rdpower",
    "rdsampsi",
    "RDPowerResult",
    "RDSampSiResult",
    "rdrandinf",
    "rdwinselect",
    "rdsensitivity",
    "rdrbounds",
    "rdhte",
    "rdbwhte",
    "rdhte_lincom",
    "rd2d",
    "rd2d_bw",
    "rd2d_plot",
    "rd_forest",
    "rd_boost",
    "rd_lasso",
    "rd_cate_summary",
    "rd_extrapolate",
    "rd_multi_extrapolate",
    "rd_external_validity",
    # v0.10 frontier
    "rd_interference",
    "RDInterferenceResult",
    "rd_multi_score",
    "MultiScoreRDResult",
    "rd_distribution",
    "DistRDResult",
    "rd_bayes_hte",
    "BayesRDHTEResult",
    "rd_distributional_design",
    "DDDResult",
    # User-friendly aliases
    "multi_cutoff_rd",
    "geographic_rd",
    "boundary_rd",
    "multi_score_rd",
]
