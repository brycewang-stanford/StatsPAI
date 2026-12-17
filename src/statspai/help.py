"""Unified help system for StatsPAI.

Aggregates four help layers:
    1. Registry metadata (sp.describe_function, sp.search_functions)
    2. Python docstrings (help(sp.xxx))
    3. Smart recommender pointers (sp.recommend, sp.compare_estimators)
    4. Submodule method catalogs (sp.decomposition.available_methods)

Usage
-----
>>> import statspai as sp
>>> overview = sp.help()                          # top-level overview
>>> "QUICK START" in overview.text
True
>>> print(sp.help('did').text.splitlines()[0])    # function detail
sp.did  —  [causal]
>>> print(sp.help('causal').text.splitlines()[0]) # category listing
Category: causal
>>> print(sp.help('causal.did').text.splitlines()[0])  # scoped detail
sp.did  —  [causal]
>>> print(sp.help(sp.regress).text.splitlines()[0])    # docstring fallback
sp.regress  —  [regression]
>>> hits = sp.help(search='treatment')            # keyword search
>>> hits.text.startswith("Search: 'treatment'")
True
>>> info = sp.help('did', format='dict')          # programmatic access
>>> info['name'], info['category']
('did', 'causal')
"""

from __future__ import annotations

import inspect
import textwrap
from typing import Any, Dict, List, Optional, Union

# ====================================================================== #
#  Category index — groups of related functions for hierarchical help.
# ====================================================================== #
#
# This block is the *only* place that maps a submodule to a category.
# - ``CATEGORY_DESCRIPTIONS`` provides the human-readable blurb shown by
#   :func:`help` next to each category header.
# - ``_MODULE_CATEGORY_PREFIXES`` is consulted by
#   :func:`registry._auto_spec_from_callable` to assign a category to
#   every auto-registered function. Hand-written ``FunctionSpec`` entries
#   in :mod:`statspai.registry` always win, so this table only kicks in
#   for the auto-pass tail.
#
# When you add a new top-level submodule, add a prefix entry here so its
# functions don't fall through to the ``"other"`` bucket. Categories
# referenced by hand-written specs but absent from
# ``CATEGORY_DESCRIPTIONS`` will still render — they just won't get a
# blurb in ``sp.help()``.

CATEGORY_DESCRIPTIONS: Dict[str, str] = {
    "regression": ("OLS / IV / GLM / quantile / Tobit / Heckman / count / survival"),
    "causal": (
        "DID, RD, Synth, Matching, DML, IPW, Causal Forest, "
        "Meta-learners, DAG, g-methods"
    ),
    "panel": (
        "Fixed/random effects, dynamic panel GMM, HDFE, interactive FE, " "unit roots"
    ),
    "timeseries": (
        "VAR, ARIMA, GARCH, local projections, cointegration, " "structural breaks"
    ),
    "spatial": (
        "SAR/SEM/SDM/SAC, GWR, spatial panels, LISA, Moran's I, " "spatial weights"
    ),
    "survey": "svydesign, svymean/glm, raking, calibration",
    "survival": "Cox, Kaplan-Meier, AFT, frailty, logrank",
    "decomposition": ("Oaxaca, RIF, DFL, Machado-Mata, Kitagawa, Shapley, Gelbach"),
    "diagnostics": (
        "Sensitivity (Oster, sensemakr, E-value), specification tests, " "heterogeneity"
    ),
    "robustness": "Spec curve, subgroup analysis, sensitivity dashboards",
    "inference": ("Bootstrap, wild cluster, Romano-Wolf, conformal, CR2/CR3, Conley"),
    "output": "outreg2, modelsummary, regtable, paper_tables, coefplot",
    "plots": "binscatter, event-study plots, theme management",
    "smart": (
        "Recommender, compare_estimators, assumption_audit, pub_ready, " "workflow"
    ),
    "power": "Power analysis for RCT/DID/RD/IV/cluster-RCT and MDE",
    "experimental": (
        "Randomization, balance checks, attrition, optimal design; factorial, "
        "space-filling and model-based designs, sensitivity analysis"
    ),
    "missing": "MICE, multiple imputation, mi_estimate",
    "bayes": ("bayes_did / bayes_rd / bayes_iv / bayes_mte / BCF / " "policy weights"),
    "postestimation": "margins, contrast, pwcompare, test, lincom",
    "agent": "LLM tool-definition surface + JSON schema export",
    "validation": (
        "JSS reproducibility reports, coverage matrices, table regeneration"
    ),
    "utils": "Labels, winsor, DGP simulators, read_data, describe, pwcorr",
    "datasets": ("Canonical datasets (Prop99, German reunification, CPS wage, ...)"),
    "epi": (
        "Epidemiology — diagnostic tests, kappa, ROC/AUC, NNT, " "prevalence ratio"
    ),
    "target_trial": (
        "Target-trial emulation — protocol, CCW, immortal-time diagnostics"
    ),
    "transport": ("Transportability — identification, weighting, generalization"),
    "longitudinal": (
        "Longitudinal regimes, sequential strategies, time-varying treatment"
    ),
    "censoring": "Inverse-probability-of-censoring weighting (IPCW)",
    "gformula": "Parametric g-formula (ICE, MC) for time-varying confounding",
    "bridge": "Bridging functions for transportability and shrinkage",
    "assimilation": "Causal assimilation / data fusion across studies",
    "interference": "Spillover / partial-interference / network exposure",
    "network": "Social network analysis — centrality, communities, QAP, ERGM",
    "mendelian": ("Mendelian randomization — IVW / Egger / median / MR-PRESSO / MVMR"),
    "mediation": "Direct / indirect effects + sensitivity (E-value)",
    "frontier": "Stochastic frontier analysis (SFA, xtfrontier)",
    "structural": "Production functions, markups, demand systems",
    "nonparametric": "Kernel density / regression, local polynomial smoothers",
    "causal_discovery": "NOTEARS / PC / LiNGAM / GES + deep variants",
    "causal_llm": "LLM-based causal extraction, MAS discovery, LLM-DAG",
    "causal_rl": "Causal reinforcement learning (off-policy, batch)",
    "causal_text": "Text-treatment effects, annotator-bias correction",
    "ope": "Off-policy evaluation (IPS, DR, switch)",
    "dag": ("DAG inference — d-separation, identification, backdoor / frontdoor"),
    "fairness": "Counterfactual / causal fairness diagnostics",
    "surrogate": "Surrogate-endpoint / proximal-outcome estimators",
    "core": "CausalResult, exception taxonomy, infrastructure primitives",
    "bartik": "Bartik / shift-share instruments",
    "conformal_causal": "Conformal predictive intervals for ITE / CATE",
    "neural_causal": "TARNet / CFRNet / DragonNet / CEVAE",
}

# Module-path-prefix → category.  First-match wins; order matters for
# overlapping prefixes (e.g. 'causal_discovery' before 'causal'). Keep
# the labels here aligned with the categories used by hand-written
# ``FunctionSpec`` entries in :mod:`statspai.registry` so the two passes
# produce a single coherent taxonomy.
_MODULE_CATEGORY_PREFIXES: List[tuple[str, str]] = [
    ("statspai.regression", "regression"),
    ("statspai.fixest", "panel"),
    ("statspai.panel", "panel"),
    ("statspai.gmm", "panel"),
    ("statspai.multilevel", "panel"),
    ("statspai.timeseries", "timeseries"),
    ("statspai.spatial", "spatial"),
    ("statspai.network", "network"),
    ("statspai.survey", "survey"),
    ("statspai.survival", "survival"),
    ("statspai.decomposition", "decomposition"),
    ("statspai.diagnostics", "diagnostics"),
    ("statspai.robustness", "robustness"),
    ("statspai.inference", "inference"),
    ("statspai.output", "output"),
    ("statspai.plots", "plots"),
    ("statspai.smart", "smart"),
    ("statspai.workflow", "smart"),
    ("statspai.power", "power"),
    ("statspai.experimental", "experimental"),
    ("statspai.doe", "experimental"),
    ("statspai.imputation", "missing"),
    ("statspai.bayes", "bayes"),
    ("statspai.mcmc", "bayes"),
    ("statspai.postestimation", "postestimation"),
    ("statspai.agent", "agent"),
    ("statspai.ledger", "agent"),
    ("statspai.protocol", "agent"),
    ("statspai.utils", "utils"),
    ("statspai.datasets", "datasets"),
    # Causal inference families (broad fallback)
    ("statspai.did", "causal"),
    ("statspai.rd", "causal"),
    ("statspai.synth", "causal"),
    ("statspai.matching", "causal"),
    ("statspai.dml", "causal"),
    ("statspai.rlasso", "causal"),
    ("statspai.deepiv", "causal"),
    ("statspai.iv", "causal"),
    ("statspai.metalearners", "causal"),
    ("statspai.neural_causal", "neural_causal"),
    ("statspai.tmle", "causal"),
    ("statspai.bcf", "causal"),
    ("statspai.policy_learning", "causal"),
    ("statspai.conformal_causal", "conformal_causal"),
    ("statspai.dose_response", "causal"),
    ("statspai.bounds", "causal"),
    ("statspai.dtr", "causal"),
    ("statspai.multi_treatment", "causal"),
    ("statspai.msm", "causal"),
    ("statspai.proximal", "causal"),
    ("statspai.principal_strat", "causal"),
    ("statspai.causal_impact", "causal"),
    ("statspai.matrix_completion", "causal"),
    ("statspai.bunching", "causal"),
    ("statspai.qte", "causal"),
    ("statspai.forest", "causal"),
    ("statspai.mht", "inference"),
    ("statspai.dag", "dag"),
    ("statspai.selection", "regression"),
    ("statspai.nonparametric", "nonparametric"),
    ("statspai.structural", "structural"),
    ("statspai.frontier", "frontier"),
    ("statspai.causal", "causal"),
    ("statspai.core", "core"),
    # Three-school + frontier modules that previously fell through to
    # the ``other`` bucket.  Specific labels (rather than collapsing
    # into "causal") so sp.help() surfaces them as their own families.
    ("statspai.epi", "epi"),
    ("statspai.target_trial", "target_trial"),
    ("statspai.transport", "transport"),
    ("statspai.longitudinal", "longitudinal"),
    ("statspai.censoring", "censoring"),
    ("statspai.gformula", "gformula"),
    ("statspai.bridge", "bridge"),
    ("statspai.assimilation", "assimilation"),
    ("statspai.interference", "interference"),
    ("statspai.mendelian", "mendelian"),
    ("statspai.mediation", "mediation"),
    ("statspai.causal_discovery", "causal_discovery"),
    ("statspai.causal_llm", "causal_llm"),
    ("statspai.causal_rl", "causal_rl"),
    ("statspai.causal_text", "causal_text"),
    ("statspai.ope", "ope"),
    ("statspai.fairness", "fairness"),
    ("statspai.surrogate", "surrogate"),
    ("statspai.bartik", "bartik"),
    ("statspai.question", "smart"),
    # Module helpers (registry / help / exception taxonomy / agent docs
    # / article aliases) — these used to land in "other" and pollute
    # sp.help() listings. Route them to the closest semantic bucket.
    ("statspai.registry", "agent"),
    ("statspai.help", "agent"),
    ("statspai._agent_docs", "agent"),
    ("statspai.validation", "validation"),
    ("statspai._auto_estimators", "smart"),
    ("statspai._article_aliases", "causal"),
    ("statspai._citation", "output"),
    ("statspai.exceptions", "core"),
]


def _infer_category(obj: Any) -> str:
    """Guess category from an object's __module__."""
    mod = getattr(obj, "__module__", "") or ""
    for prefix, cat in _MODULE_CATEGORY_PREFIXES:
        if mod.startswith(prefix):
            return cat
    return "other"


# ====================================================================== #
#  HelpResult — REPL-friendly output wrapper
# ====================================================================== #


class HelpResult:
    """Rich-ish help payload: prints as text, exposes data as dict.

    Returned by :func:`help` unless ``format='dict'`` is requested,
    in which case the underlying mapping is returned directly.

    Examples
    --------
    >>> import statspai as sp
    >>> hr = sp.HelpResult("overview text", data={'kind': 'demo'})
    >>> str(hr)
    'overview text'
    >>> hr.data['kind']
    'demo'
    >>> type(sp.help('did')).__name__
    'HelpResult'
    """

    __slots__ = ("text", "data")

    def __init__(self, text: str, data: Optional[Dict[str, Any]] = None):
        self.text = text
        self.data = data or {}

    def __repr__(self) -> str:
        return self.text

    def __str__(self) -> str:
        return self.text

    def _repr_html_(self) -> str:
        # Minimal Jupyter rendering: wrap text in <pre> for monospace.
        import html

        return f"<pre>{html.escape(self.text)}</pre>"


# ====================================================================== #
#  Section builders
# ====================================================================== #

_TOP_BANNER = r"""
╔══════════════════════════════════════════════════════════════════════╗
║  StatsPAI — Validation-Tiered Causal Inference for Python            ║
║  Version {version}                                                         ║
╚══════════════════════════════════════════════════════════════════════╝
"""


def _top_overview() -> str:
    """Top-level overview when sp.help() is called with no argument."""
    # Local import to avoid circular during module load.
    import statspai as sp

    lines: List[str] = []
    lines.append(_TOP_BANNER.format(version=sp.__version__).rstrip())
    lines.append("")
    lines.append("QUICK START")
    lines.append("-----------")
    lines.append("  >>> import statspai as sp")
    lines.append("  >>> result = sp.regress('y ~ x1 + x2', data=df)")
    lines.append("  >>> result = sp.did(df, y='wage', treat='treated', time='post')")
    lines.append("  >>> cf = sp.causal_forest('y ~ treat | x1 + x2', data=df)")
    lines.append("")

    # The frozen core first: ~30 names a newcomer (or an agent with a small
    # context) can start from, each with a signature that will not break.
    from .registry import CORE_FUNCTION_GROUPS  # noqa: WPS433

    lines.append(
        "CORE API  (frozen signatures; start here; sp.list_functions(core=True))"
    )
    lines.append("--------")
    gwidth = max(len(g) for g, _ in CORE_FUNCTION_GROUPS)
    for group, names in CORE_FUNCTION_GROUPS:
        lines.append(f"  {group:<{gwidth}}  {', '.join(names)}")
    lines.append("")

    lines.append("CATEGORIES  (use sp.help('<category>') for details)")
    lines.append("----------")
    from .registry import _ensure_full_registry  # noqa: WPS433

    _ensure_full_registry()
    cats = _categories_with_counts()
    width = max(len(c) for c in cats) if cats else 12
    for cat, count in sorted(cats.items()):
        desc = CATEGORY_DESCRIPTIONS.get(cat, "")
        lines.append(f"  {cat:<{width}}  ({count:>3} fns)  {desc}")
    lines.append("")

    # Stability = API lifecycle. Validation = numerical evidence tier.
    tiers = _stability_with_counts()
    if tiers:
        lines.append(
            "STABILITY  (API lifecycle; " "use sp.list_functions(stability='<tier>'))"
        )
        lines.append("---------")
        order = ["stable", "experimental", "deprecated"]
        for tier in order:
            n = tiers.get(tier, 0)
            if n == 0:
                continue
            badge = _stability_badge(tier, prefix="  ")
            blurb = _STABILITY_BLURBS[tier]
            lines.append(f"{badge} ({n:>3} fns)  {blurb}")
        lines.append("")

    validation = _validation_with_counts()
    if validation:
        lines.append(
            "VALIDATION  (evidence; "
            "use sp.list_functions(validation_status='<tier>'))"
        )
        lines.append("----------")
        order = [
            "certified",
            "validated",
            "api_stable",
            "experimental",
            "deprecated",
        ]
        for tier in order:
            n = validation.get(tier, 0)
            if n == 0:
                continue
            badge = _validation_badge(tier, prefix="  ")
            blurb = _VALIDATION_BLURBS[tier]
            lines.append(f"{badge} ({n:>3} fns)  {blurb}")
        lines.append("")

    lines.append("HELP ENTRY POINTS")
    lines.append("-----------------")
    lines.append("  sp.help()                      — this overview")
    lines.append(
        "  sp.help('<name>')              — function detail " "(e.g. sp.help('did'))"
    )
    lines.append("  sp.help('<category>')          — list functions in a category")
    lines.append("  sp.help('<category>.<name>')   — scoped function detail")
    lines.append("  sp.help(sp.regress)            — Python docstring for a callable")
    lines.append("  sp.help(search='treatment')    — keyword search")
    lines.append("  sp.help('<name>', verbose=True)— include full param schema")
    lines.append("  sp.help('<name>', format='dict')— return dict for programmatic use")
    lines.append("")

    lines.append("OTHER HELP LAYERS")
    lines.append("-----------------")
    lines.append("  sp.list_functions(category=None)   Machine-readable function index")
    lines.append("  sp.describe_function(name)         Full metadata for one function")
    lines.append(
        "  sp.search_functions(query)         Keyword / research-question search"
    )
    lines.append("  sp.function_schema(name)           OpenAI/Anthropic tool schema")
    lines.append(
        "  sp.all_schemas()                   " "Bulk schema export for LLM agents"
    )
    lines.append("  sp.recommend(data=df, y=..., treat=...)  Method advisor")
    lines.append("  from statspai.decomposition import available_methods")
    lines.append("                                     Sub-module method catalogs")
    lines.append("")
    lines.append("CLI")
    lines.append("---")
    lines.append(
        "  $ statspai list [--category <cat>] "
        "[--stability stable|experimental|deprecated]"
    )
    lines.append("  $ statspai list --validation certified")
    lines.append("  $ statspai describe <name>")
    lines.append("  $ statspai search <query>")
    lines.append("  $ statspai help [<name>]")
    lines.append("")
    return "\n".join(lines)


def _categories_with_counts() -> Dict[str, int]:
    """Count functions per category in the (expanded) registry."""
    from .registry import _REGISTRY  # noqa: WPS433

    counts: Dict[str, int] = {}
    for spec in _REGISTRY.values():
        counts[spec.category] = counts.get(spec.category, 0) + 1
    return counts


# --- Stability rendering helpers --------------------------------------- #
#
# Kept in this module (not in registry.py) because they are presentation
# concerns — the registry stores the raw tier; help.py decides how it
# looks in text.  No emoji, by CLAUDE.md house rule.

_STABILITY_BLURBS: Dict[str, str] = {
    "stable": (
        "breaking changes only after a DeprecationWarning release; "
        "the CORE API is snapshot-tested"
    ),
    "experimental": "method/API may shift across minor versions",
    "deprecated": ("scheduled for removal — see MIGRATION.md for the replacement"),
}

_STABILITY_BADGES: Dict[str, str] = {
    "stable": "[stable]      ",
    "experimental": "[experimental]",
    "deprecated": "[deprecated]  ",
}


def _stability_badge(tier: str, *, prefix: str = "") -> str:
    """Render the per-tier badge used in listings (fixed-width)."""
    return f"{prefix}{_STABILITY_BADGES.get(tier, f'[{tier}]')}"


def _stability_with_counts() -> Dict[str, int]:
    """Count functions per stability tier in the (expanded) registry."""
    from .registry import _REGISTRY  # noqa: WPS433

    counts: Dict[str, int] = {}
    for spec in _REGISTRY.values():
        counts[spec.stability] = counts.get(spec.stability, 0) + 1
    return counts


_VALIDATION_BLURBS: Dict[str, str] = {
    "certified": "cross-language or published-reference parity evidence",
    "validated": "analytic/reference parity tests in this checkout",
    "api_stable": "stable public API; parity evidence not yet attached",
    "experimental": "frontier implementation; lower evidence tier",
    "deprecated": "deprecated implementation",
}

_VALIDATION_BADGES: Dict[str, str] = {
    "certified": "[certified]  ",
    "validated": "[validated]  ",
    "api_stable": "[api_stable] ",
    "experimental": "[experimental]",
    "deprecated": "[deprecated]  ",
}


def _validation_badge(tier: str, *, prefix: str = "") -> str:
    return f"{prefix}{_VALIDATION_BADGES.get(tier, f'[{tier}]')}"


def _validation_with_counts() -> Dict[str, int]:
    """Count functions per validation tier in the expanded registry."""
    from .registry import _REGISTRY  # noqa: WPS433

    counts: Dict[str, int] = {}
    for spec in _REGISTRY.values():
        status = getattr(spec, "validation_status", "api_stable")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _category_listing(category: str) -> Optional[str]:
    """List functions in a category. Returns None if category unknown."""
    from .registry import (  # noqa: WPS433
        _REGISTRY,
        _ensure_full_registry,
        list_functions,
    )

    _ensure_full_registry()

    names = list_functions(category=category)
    if not names:
        return None

    lines: List[str] = []
    header = f"Category: {category}"
    lines.append(header)
    lines.append("=" * len(header))
    desc = CATEGORY_DESCRIPTIONS.get(category)
    if desc:
        lines.append(desc)
    lines.append("")
    lines.append(f"{len(names)} function(s):")
    lines.append("")

    width = max(len(n) for n in names)
    for name in sorted(names):
        spec = _REGISTRY[name]
        short = spec.description.split(".")[0][:80]
        # Show a stability prefix only for non-stable entries so the
        # ~85% of stable functions stay visually quiet; experimental and
        # deprecated entries jump out.
        markers: List[str] = []
        if spec.stability != "stable":
            markers.append(_stability_badge(spec.stability).strip())
        if spec.validation_status in {"certified", "validated"}:
            markers.append(_validation_badge(spec.validation_status).strip())
        marker = f" {' '.join(markers)}" if markers else ""
        lines.append(f"  {name:<{width}}  {short}{marker}")

    lines.append("")
    lines.append(f"Use sp.help('{category}.<name>') or sp.help('<name>') for details.")
    return "\n".join(lines)


def _function_detail(name: str, verbose: bool = False) -> Optional[str]:
    """Render function detail from registry. Returns None if unknown."""
    from .registry import _REGISTRY, _ensure_full_registry  # noqa: WPS433

    _ensure_full_registry()

    if name not in _REGISTRY:
        return None

    spec = _REGISTRY[name]
    lines: List[str] = []
    header = f"sp.{spec.name}  —  [{spec.category}]"
    lines.append(header)
    lines.append("=" * len(header))
    # Stability line — always shown.  We print this *before* the
    # description so a reader landing on an experimental entry knows
    # the trust bar before reading the first sentence.
    blurb = _STABILITY_BLURBS.get(spec.stability, "")
    lines.append(f"Stability : {spec.stability}  ({blurb})")
    from .registry import api_contract  # noqa: WPS433

    contract = api_contract(spec.name, spec.stability)
    if contract == "frozen":
        lines.append(
            "API       : frozen (core API; signature snapshot-tested, "
            "tests/core_api_snapshot.json)"
        )
    vstatus = getattr(spec, "validation_status", "api_stable")
    vblurb = _VALIDATION_BLURBS.get(vstatus, "")
    lines.append(f"Validation: {vstatus}  ({vblurb})")
    if getattr(spec, "validation_notes", None):
        shown = "; ".join(spec.validation_notes[:3])
        if len(spec.validation_notes) > 3:
            shown += f"; +{len(spec.validation_notes) - 3} more"
        lines.append(f"Evidence  : {shown}")
    lines.append("")
    lines.append(textwrap.fill(spec.description, width=78))
    lines.append("")
    if spec.limitations:
        lines.append("Known limitations")
        lines.append("-----------------")
        for lim in spec.limitations:
            lines.append(f"  - {lim}")
        lines.append("")

    if spec.params:
        lines.append("Parameters")
        lines.append("----------")
        for p in spec.params:
            req = "required" if p.required else f"default={p.default!r}"
            enum = f"  ∈ {p.enum}" if p.enum else ""
            lines.append(f"  {p.name} : {p.type}  ({req}){enum}")
            if p.description:
                lines.append(f"      {p.description}")
        lines.append("")

    if spec.returns:
        lines.append(f"Returns : {spec.returns}")
        lines.append("")

    if spec.example:
        lines.append("Example")
        lines.append("-------")
        for ln in spec.example.splitlines():
            lines.append(f"  {ln}")
        lines.append("")

    if spec.tags:
        lines.append(f"Tags      : {', '.join(spec.tags)}")
    if spec.reference:
        lines.append(f"Reference : {spec.reference}")

    if verbose:
        # Append live docstring from the Python object when available.
        import statspai as sp

        obj = getattr(sp, name, None)
        if obj is not None and getattr(obj, "__doc__", None):
            lines.append("")
            lines.append("Docstring")
            lines.append("---------")
            lines.append(textwrap.dedent(obj.__doc__).strip())

    return "\n".join(lines)


def _search_results(query: str) -> str:
    """Render keyword-search hits."""
    from .registry import _ensure_full_registry, search_functions  # noqa: WPS433

    _ensure_full_registry()

    hits = search_functions(query, limit=None)
    lines: List[str] = []
    header = f"Search: {query!r}  →  {len(hits)} match(es)"
    if hits and all(h.get("match") == "partial" for h in hits):
        header += " (partial: no function matched most of the query)"
    lines.append(header)
    lines.append("=" * len(header))
    if not hits:
        lines.append(
            "(no matches — try sp.search_functions(query) with different " "words)"
        )
        return "\n".join(lines)

    width = max(len(h["name"]) for h in hits)
    for h in hits[:50]:
        short = h["description"].split(".")[0][:80]
        v = h.get("validation_status", "")
        suffix = f" [{v}]" if v in {"certified", "validated", "experimental"} else ""
        if h.get("alias_of"):
            suffix += f" (alias of {h['alias_of']})"
        lines.append(f"  {h['name']:<{width}}  [{h['category']}]  " f"{short}{suffix}")
    if len(hits) > 50:
        lines.append(
            f"  ... and {len(hits) - 50} more. " "Use sp.search_functions(query)."
        )
    return "\n".join(lines)


def _callable_docstring(obj: Any) -> str:
    """Fallback: render a callable's own docstring + signature."""
    name = getattr(obj, "__name__", repr(obj))
    lines: List[str] = []
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = "(?)"
    header = f"{name}{sig}"
    lines.append(header)
    lines.append("=" * min(len(header), 78))
    doc = inspect.getdoc(obj)
    if doc:
        lines.append(doc)
    else:
        lines.append("(no docstring)")
    return "\n".join(lines)


# ====================================================================== #
#  Public API
# ====================================================================== #


def help(  # noqa: A001 (shadow builtin by design; sp.help is our public API)
    topic: Union[str, Any, None] = None,
    *,
    search: Optional[str] = None,
    verbose: bool = False,
    format: str = "text",  # noqa: A002
) -> Union[HelpResult, Dict[str, Any], None]:
    """Unified help entry point for StatsPAI.

    Parameters
    ----------
    topic : str or callable, optional
        - ``None`` → top-level overview.
        - ``'<function_name>'`` → function detail (from registry + docstring).
        - ``'<category>'`` → list functions in category.
        - ``'<category>.<function_name>'`` → scoped function detail.
        - any callable (e.g. ``sp.regress``) → docstring fallback.
    search : str, optional
        Keyword search across names, descriptions, and tags.
    verbose : bool, default False
        If True, append live docstring after registry metadata.
    format : {'text', 'dict'}, default 'text'
        ``'text'`` returns a ``HelpResult`` that prints nicely.
        ``'dict'`` returns the underlying data mapping, suitable
        for programmatic consumers.

    Returns
    -------
    HelpResult | dict | None

    Examples
    --------
    >>> import statspai as sp
    >>> r = sp.help('did')
    >>> type(r).__name__
    'HelpResult'
    >>> isinstance(r.text, str)
    True
    >>> d = sp.help('did', format='dict')
    >>> isinstance(d, dict)
    True
    """
    if format not in ("text", "dict"):
        raise ValueError(f"format must be 'text' or 'dict', got {format!r}")

    if search is not None:
        text = _search_results(search)
        if format == "dict":
            from .registry import search_functions

            return {"query": search, "results": search_functions(search, limit=None)}
        return HelpResult(text, data={"kind": "search", "query": search})

    # No topic → top-level overview
    if topic is None:
        text = _top_overview()
        if format == "dict":
            return {
                "kind": "overview",
                "version": __import__("statspai").__version__,
                "categories": _categories_with_counts(),
            }
        return HelpResult(text, data={"kind": "overview"})

    # Callable → docstring fallback
    if callable(topic) and not isinstance(topic, str):
        text = _callable_docstring(topic)
        name = getattr(topic, "__name__", None)
        # Prefer registry detail when available.
        if name is not None:
            detail = _function_detail(name, verbose=verbose)
            if detail is not None:
                text = detail
                if verbose:
                    text += "\n\n" + _callable_docstring(topic)
        if format == "dict":
            from .registry import _REGISTRY, _ensure_full_registry

            _ensure_full_registry()
            spec = _REGISTRY.get(name) if name else None
            return (
                spec.to_dict()
                if spec
                else {"kind": "docstring", "name": name, "text": text}
            )
        return HelpResult(text, data={"kind": "callable", "name": name})

    # String topic: category / function / scoped name
    if isinstance(topic, str):
        t = topic.strip()
        # scoped: 'causal.did'
        if "." in t:
            _cat, _, fn = t.partition(".")
            detail = _function_detail(fn, verbose=verbose)
            if detail is not None:
                if format == "dict":
                    from .registry import _REGISTRY

                    return _REGISTRY[fn].to_dict()
                return HelpResult(
                    detail,
                    data={"kind": "function", "name": fn},
                )
            # scoped but unknown → fall through to suggestion

        # function name?
        detail = _function_detail(t, verbose=verbose)
        if detail is not None:
            if format == "dict":
                from .registry import _REGISTRY

                return _REGISTRY[t].to_dict()
            return HelpResult(detail, data={"kind": "function", "name": t})

        # category name?
        listing = _category_listing(t)
        if listing is not None:
            if format == "dict":
                from .registry import list_functions

                return {
                    "kind": "category",
                    "category": t,
                    "functions": list_functions(t),
                }
            return HelpResult(
                listing,
                data={"kind": "category", "category": t},
            )

        # Unknown — suggest nearest matches
        from difflib import get_close_matches

        from .registry import _ensure_full_registry, list_functions

        _ensure_full_registry()
        all_names = list_functions()
        suggestions = get_close_matches(t, all_names, n=5, cutoff=0.6)
        cats = list(CATEGORY_DESCRIPTIONS.keys())
        cat_suggestions = get_close_matches(t, cats, n=3, cutoff=0.6)

        lines = [f"No match for {topic!r}."]
        if suggestions:
            lines.append(f"  Did you mean: {', '.join(suggestions)}?")
        if cat_suggestions:
            lines.append(f"  Or category:  {', '.join(cat_suggestions)}?")
        lines.append("")
        lines.append(
            "Try sp.help() for the top-level overview, "
            "or sp.help(search='<keyword>') for keyword search."
        )
        text = "\n".join(lines)
        if format == "dict":
            return {
                "kind": "not_found",
                "query": topic,
                "function_suggestions": suggestions,
                "category_suggestions": cat_suggestions,
            }
        return HelpResult(text, data={"kind": "not_found", "query": topic})

    raise TypeError(
        "sp.help() topic must be str, callable, or None; " f"got {type(topic).__name__}"
    )
