"""Canonical specification and its key, for the specification ledger.

A ``spec`` restates an estimation call in a fixed vocabulary, so that two
tools (or two programs) that ran the same specification can be matched
without reading their code. :func:`spec_from_arguments` builds it from
the arguments of the hand-maintained estimator tools, :func:`spec_label`
turns it into one line of text and :func:`spec_key` hashes that line.

Conventions
-----------
* A regression formula has no marked treatment. The first right-hand-side
  term is ``treatment`` and the remaining terms are ``controls``. With an
  instrument block the endogenous regressor is ``treatment``.
* ``a:b`` and ``a*b`` become ``a#b`` with the parts sorted. ``log(y)`` on
  the outcome or the treatment becomes the ``log`` transform of ``y``.
* Staggered difference-in-differences: ``treatment`` is the
  first-treatment-period column, and ``options`` always carries ``time``,
  ``id``, ``control_group`` and, for Callaway-Sant'Anna, ``est_method``.
* Regression discontinuity: ``options`` always carries ``running``,
  ``cutoff`` and ``kernel``.
* ``vce.type`` is ``engine_default`` when the caller chose nothing and
  the estimator's own default is not one of the named types.
* Every other argument the caller passed goes into ``options``. Seeds do
  not: they belong to the call, not to the specification.

Standard library only.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Tuple

KEY_PREFIX = "sk1:"

#: Tools with their own rule for a canonical ``spec``, so that the same
#: specification gets the same key from different tools.
SPEC_TOOLS = frozenset(
    {
        "regress",
        "feols",
        "iv",
        "ivreg",
        "did",
        "callaway_santanna",
        "sun_abraham",
        "rdrobust",
    }
)

#: Arguments the server consumes itself. They name data sources or
#: output controls and never enter ``call.code`` or ``spec``.
_SERVER_ARGS = frozenset(
    {
        "data_path",
        "data_id",
        "data_records",
        "data_csv",
        "data_columns",
        "data_sample_n",
        "result_id",
        "max_output_bytes",
        "as_handle",
        "detail",
    }
)

_SEED_ARGS = ("seed", "random_state")

_TOKEN = re.compile(r"^[^\s|+;=]+$")


class _NoSpec(Exception):
    """The arguments cannot be restated in the fixed vocabulary."""


def _tok(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _join(names: Any) -> str:
    return "+".join(sorted(str(n) for n in (names or []))) or "none"


def spec_label(spec: Dict[str, Any]) -> str:
    """Canonical label of a specification, grammar ``sk1``.

    Ten parts joined by ``" | "``. Lists are sorted by code point and
    joined with ``+``; an empty list is ``none``::

        est=<estimator> | y=<outcome>:<transform> | d=<treatment>:<transform>
         | x=<controls> | fe=<fixed_effects> | iv=<instruments>
         | vce=<type>[/<cluster>] | w=<weights> | s=<sample> | o=<k=v;...>
    """
    vce = spec.get("vce") or {}
    v = str(vce.get("type") or "iid")
    if vce.get("cluster"):
        v += "/" + _join(vce["cluster"])
    opts = spec.get("options") or {}
    o = ";".join(f"{k}={_tok(opts[k])}" for k in sorted(opts)) or "none"
    return " | ".join(
        [
            f"est={spec['estimator']}",
            f"y={spec['outcome']}:{spec.get('outcome_transform') or 'level'}",
            f"d={spec.get('treatment') or 'none'}:"
            f"{spec.get('treatment_transform') or 'level'}",
            f"x={_join(spec.get('controls'))}",
            f"fe={_join(spec.get('fixed_effects'))}",
            f"iv={_join(spec.get('instruments'))}",
            f"vce={v}",
            f"w={spec.get('weights') or 'none'}",
            f"s={spec.get('sample') or 'full'}",
            f"o={o}",
        ]
    )


def spec_key(spec: Dict[str, Any]) -> str:
    """``sk1:`` plus the first 16 hex digits of SHA-256 of the label."""
    digest = hashlib.sha256(spec_label(spec).encode("utf-8")).hexdigest()
    return KEY_PREFIX + digest[:16]


def _name(value: Any, what: str) -> str:
    """A variable name as one token, or :class:`_NoSpec`."""
    if not isinstance(value, str):
        raise _NoSpec(f"{what} is not a column name")
    text = re.sub(r"\s+", "", value)
    if not text or not _TOKEN.match(text):
        raise _NoSpec(f"{what} {value!r} cannot be written as one token")
    return text


def _names(value: Any, what: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise _NoSpec(f"{what} is not a list of column names")
    out: List[str] = []
    for item in value:
        name = _name(item, what)
        if name not in out:
            out.append(name)
    return out


def _split_top(text: str, sep: str) -> List[str]:
    """Split ``text`` on ``sep`` outside brackets."""
    parts, depth, start = [], 0, 0
    for pos, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:pos])
            start = pos + 1
    parts.append(text[start:])
    return parts


_LOG = re.compile(r"^(?:np\.|numpy\.|math\.)?(?:log|ln)\(([^()]+)\)$")


def _transform(term: str) -> Tuple[str, str]:
    m = _LOG.match(term)
    if m:
        return m.group(1), "log"
    return term, "level"


def _rhs_terms(rhs: str, options: Dict[str, Any]) -> List[str]:
    """Terms of a formula right-hand side, in the order written."""
    out: List[str] = []
    for piece in _split_top(re.sub(r"\s+", "", rhs), "+"):
        minus = _split_top(piece, "-")
        if len(minus) > 1:
            if [m for m in minus[1:] if m != "1"]:
                raise _NoSpec("the formula removes a term with '-'")
            options["intercept"] = False
            piece = minus[0]
        if piece in ("", "1"):
            continue
        if piece == "0":
            options["intercept"] = False
            continue
        star = _split_top(piece, "*")
        if len(star) == 2:
            terms = [star[0], star[1], "#".join(sorted(star))]
        elif len(star) > 2:
            raise _NoSpec("a three-way '*' term is not expanded")
        else:
            colon = _split_top(piece, ":")
            terms = ["#".join(sorted(colon))] if len(colon) > 1 else [piece]
        for term in terms:
            term = _name(term, "formula term")
            if term not in out:
                out.append(term)
    return out


def _formula_sides(formula: Any) -> Tuple[str, str]:
    if not isinstance(formula, str) or "~" not in formula:
        raise _NoSpec("no formula")
    lhs, rhs = formula.split("~", 1)
    return lhs.strip(), rhs.strip()


def _cluster_vce(cluster: Any) -> Optional[Dict[str, Any]]:
    if cluster is None or cluster == "":
        return None
    if isinstance(cluster, str):
        cluster = [c for c in _split_top(cluster, "+") if c.strip()]
    names = sorted(_names(cluster, "cluster"))
    if not names:
        return None
    return {"type": "twoway" if len(names) == 2 else "cluster", "cluster": names}


_VCE_WORDS = {
    "nonrobust": "iid",
    "iid": "iid",
    "classical": "iid",
    "unadjusted": "iid",
    "ols": "iid",
    "robust": "hc1",
    "hetero": "hc1",
    "hc0": "hc0",
    "hc1": "hc1",
    "hc2": "hc2",
    "hc3": "hc3",
    "hac": "hac",
    "bootstrap": "bootstrap",
}


def _vce_word(word: Any) -> Dict[str, Any]:
    if isinstance(word, bool):
        return {"type": "hc1" if word else "iid"}
    if not isinstance(word, str):
        raise _NoSpec("the variance argument is not a string")
    text = word.strip().lower()
    if text.startswith("cluster "):
        found = _cluster_vce(word.strip()[len("cluster ") :].strip())
        if found is None:
            raise _NoSpec("cluster without a column")
        return found
    if text in _VCE_WORDS:
        return {"type": _VCE_WORDS[text]}
    return {"type": _name(text, "variance")}


def _regression_vce(args: Dict[str, Any], options: Dict[str, Any]) -> Dict[str, Any]:
    """``robust=`` / ``vce=`` / ``vcov=`` / ``cluster=`` as one ``vce``."""
    cluster = _cluster_vce(args.pop("cluster", None))
    robust = args.pop("robust", None)
    vce = args.pop("vce", None)
    vcov = args.pop("vcov", None)
    if isinstance(vcov, dict):
        if len(vcov) != 1:
            raise _NoSpec("vcov has more than one entry")
        ((kind, column),) = vcov.items()
        found = _cluster_vce(column)
        if found is None:
            raise _NoSpec("vcov names no cluster column")
        if str(kind).upper() != "CRV1":
            options["crv"] = _name(str(kind).upper(), "vcov")
        return found
    if cluster is not None:
        return cluster
    for word in (vce, vcov, robust):
        if word is not None and word != "":
            found = _vce_word(word)
            if found["type"] == "cluster" and not found.get("cluster"):
                raise _NoSpec("cluster variance without a cluster column")
            return found
    return {"type": "iid"}


def _other_vce(args: Dict[str, Any], *cluster_keys: str) -> Dict[str, Any]:
    """Estimators whose default variance is their own: say so."""
    found = None
    for key in cluster_keys:
        found = found or _cluster_vce(args.pop(key, None))
    word = args.pop("vce", None)
    if found is not None:
        return found
    if isinstance(word, str) and word.strip():
        return _vce_word(word)
    return {"type": "engine_default"}


def _option(key: str, value: Any) -> Any:
    """An option value as a string, an integer or a boolean."""
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _NoSpec(f"argument {key} is not finite")
        return int(value) if value == int(value) else repr(value)
    if isinstance(value, str):
        return _name(value, f"argument {key}")
    if isinstance(value, (list, tuple)) and value:
        return _name(",".join(str(_option(key, v)) for v in value), f"argument {key}")
    raise _NoSpec(f"argument {key} cannot be written as an option")


def _finish(
    spec: Dict[str, Any], args: Dict[str, Any], options: Dict[str, Any]
) -> Dict[str, Any]:
    """Weights, then every remaining argument as an option: it may change
    the estimate."""
    weights = args.pop("weights", None)
    if weights is not None:
        spec["weights"] = _name(weights, "weights")
    for key in sorted(args):
        value = args[key]
        if value is None or key in _SEED_ARGS:
            continue
        options[_name(key, "argument name")] = _option(key, value)
    if options:
        spec["options"] = dict(sorted(options.items()))
    return spec


def _spec_ols(args: Dict[str, Any], formula_key: str) -> Dict[str, Any]:
    """``regress`` and ``feols``."""
    options: Dict[str, Any] = {}
    formula = args.pop(formula_key, None)
    if not isinstance(formula, str):
        raise _NoSpec("no formula")
    if re.search(r"\b(?:mvsw|csw0?|sw0?)\(", formula) or re.match(r"\s*c\(", formula):
        raise _NoSpec("the formula asks for several estimations")
    parts = [p.strip() for p in _split_top(formula, "|")]
    if formula_key == "formula" and len(parts) > 1:
        raise _NoSpec("a '|' block in a regress formula")
    lhs, rhs = _formula_sides(parts[0])
    fixed: List[str] = []
    endog: List[str] = []
    instruments: List[str] = []
    for extra in parts[1:]:
        if "~" in extra:
            left, right = extra.split("~", 1)
            endog = _rhs_terms(left, {})
            instruments = _rhs_terms(right, {})
        else:
            fixed = [
                "#".join(sorted(t.split("^"))) if "^" in t else t
                for t in _rhs_terms(extra, {})
            ]
    if len(parts) > 3 or len(endog) > 1:
        raise _NoSpec("more than one endogenous regressor")
    outcome, y_transform = _transform(_name(lhs, "outcome"))
    terms = _rhs_terms(rhs, options)
    spec: Dict[str, Any] = {"estimator": "iv2sls" if endog else "ols"}
    spec["outcome"] = _name(outcome, "outcome")
    if y_transform != "level":
        spec["outcome_transform"] = y_transform
    head: Optional[str]
    if endog:
        head, controls = endog[0], terms
    else:
        head, controls = (terms[0], terms[1:]) if terms else (None, [])
    if head is not None:
        head, d_transform = _transform(head)
        if d_transform != "level":
            spec["treatment_transform"] = d_transform
    spec["treatment"] = head
    spec["controls"] = sorted(controls)
    spec["fixed_effects"] = sorted(fixed)
    spec["instruments"] = sorted(instruments)
    spec["vce"] = _regression_vce(args, options)
    return _finish(spec, args, options)


_IV_ESTIMATORS = {"2sls": "iv2sls", "tsls": "iv2sls", "liml": "liml"}


def _spec_iv(args: Dict[str, Any], tool: str) -> Dict[str, Any]:
    """``iv`` and ``ivreg``: ``y ~ exog + (endog ~ instruments)``."""
    options: Dict[str, Any] = {}
    lhs, rhs = _formula_sides(args.pop("formula", None))
    exog: List[str] = []
    block = None
    for piece in _split_top(rhs, "+"):
        text = piece.strip()
        if text.startswith("(") and text.endswith(")") and "~" in text:
            if block is not None:
                raise _NoSpec("more than one instrument block")
            block = text[1:-1]
        elif text:
            exog.append(text)
    if block is None:
        raise _NoSpec("no (endogenous ~ instruments) block")
    left, right = block.split("~", 1)
    endog = _rhs_terms(left, {})
    if len(endog) != 1:
        raise _NoSpec("more than one endogenous regressor")
    method = str(args.pop("method", None) or "2sls").lower()
    estimator = _IV_ESTIMATORS.get(method) or "x-iv_" + _name(method, "method")
    outcome, y_transform = _transform(_name(lhs, "outcome"))
    spec: Dict[str, Any] = {"estimator": estimator if tool == "iv" else "iv2sls"}
    spec["outcome"] = _name(outcome, "outcome")
    if y_transform != "level":
        spec["outcome_transform"] = y_transform
    spec["treatment"] = endog[0]
    spec["controls"] = sorted(_rhs_terms("+".join(exog), options))
    spec["fixed_effects"] = []
    spec["instruments"] = sorted(_rhs_terms(right, {}))
    spec["vce"] = _regression_vce(args, options)
    return _finish(spec, args, options)


_DID_METHODS = {
    "2x2": "x-did_2x2",
    "ddd": "x-ddd",
    "cs": "did_cs",
    "callaway_santanna": "did_cs",
    "sa": "did_sa",
    "sun_abraham": "did_sa",
    "bjs": "x-did_bjs",
    "sdid": "x-sdid",
    "staggered_rollout": "x-did_staggered_rollout",
}

#: What ``sp.did(method='auto')`` resolved to, read from the result label.
_DID_LABELS = (
    ("Callaway", "did_cs"),
    ("Sun and Abraham", "did_sa"),
    ("(2x2)", "x-did_2x2"),
)


def _spec_did(args: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """``did``: the staggered methods use the same fields as the
    ``callaway_santanna`` / ``sun_abraham`` tools, so the keys match."""
    options: Dict[str, Any] = {}
    method = str(args.pop("method", None) or "auto").lower()
    estimator = _DID_METHODS.get(method)
    if estimator is None and method == "auto":
        label = str(payload.get("method") or "")
        estimator = next((e for mark, e in _DID_LABELS if mark in label), "x-did_auto")
    if estimator is None:
        estimator = "x-did_" + _name(method, "method")
    spec: Dict[str, Any] = {"estimator": estimator}
    spec["outcome"] = _name(args.pop("y", None), "y")
    spec["treatment"] = _name(args.pop("treat", None), "treat")
    spec["controls"] = sorted(_names(args.pop("covariates", None), "covariates"))
    spec["fixed_effects"] = []
    spec["instruments"] = []
    options["time"] = _name(args.pop("time", None), "time")
    unit = args.pop("id", None)
    if unit is not None:
        options["id"] = _name(unit, "id")
    control = args.pop("control_group", None)
    est_method = args.pop("estimator", None)
    if estimator == "did_cs":
        options["control_group"] = _name(control or "nevertreated", "control_group")
        options["est_method"] = _name(est_method or "dr", "estimator")
    elif estimator == "did_sa":
        options["control_group"] = _name(control or "nevertreated", "control_group")
    else:
        if control is not None:
            options["control_group"] = _name(control, "control_group")
        if est_method is not None:
            options["est_method"] = _name(est_method, "estimator")
    if args.get("aggregation") == "simple":
        args.pop("aggregation")
    spec["vce"] = _other_vce(args, "cluster")
    return _finish(spec, args, options)


def _spec_staggered(args: Dict[str, Any], tool: str) -> Dict[str, Any]:
    """``callaway_santanna`` and ``sun_abraham`` (``y``, ``g``, ``t``, ``i``)."""
    options: Dict[str, Any] = {}
    spec: Dict[str, Any] = {
        "estimator": "did_cs" if tool == "callaway_santanna" else "did_sa"
    }
    spec["outcome"] = _name(args.pop("y", None), "y")
    spec["treatment"] = _name(args.pop("g", None), "g")
    covariates = args.pop("x" if tool == "callaway_santanna" else "covariates", None)
    spec["controls"] = sorted(_names(covariates, "covariates"))
    spec["fixed_effects"] = []
    spec["instruments"] = []
    options["time"] = _name(args.pop("t", None), "t")
    unit = args.pop("i", None)
    if unit is not None:
        options["id"] = _name(unit, "i")
    options["control_group"] = _name(
        args.pop("control_group", None) or "nevertreated", "control_group"
    )
    if tool == "callaway_santanna":
        options["est_method"] = _name(args.pop("estimator", None) or "dr", "estimator")
    spec["vce"] = _other_vce(args, "cluster", "clustervars")
    return _finish(spec, args, options)


def _spec_rd(args: Dict[str, Any]) -> Dict[str, Any]:
    """``rdrobust``: the running variable, cutoff and kernel are options."""
    options: Dict[str, Any] = {}
    spec: Dict[str, Any] = {"estimator": "rd_llr"}
    spec["outcome"] = _name(args.pop("y", None), "y")
    fuzzy = args.pop("fuzzy", None)
    spec["treatment"] = _name(fuzzy, "fuzzy") if fuzzy is not None else None
    spec["controls"] = sorted(_names(args.pop("covs", None), "covs"))
    spec["fixed_effects"] = []
    spec["instruments"] = []
    options["running"] = _name(args.pop("x", None), "x")
    cutoff = args.pop("c", None)
    options["cutoff"] = _option("c", 0 if cutoff is None else cutoff)
    options["kernel"] = _name(args.pop("kernel", None) or "triangular", "kernel")
    spec["vce"] = _other_vce(args, "cluster")
    return _finish(spec, args, options)


_WORKFLOW_ESTIMATORS = {"cs": "did_cs", "sa": "did_sa", "bjs": "x-did_bjs"}

#: Arguments of ``did_workflow`` that choose which checks run around the
#: headline, or how they are simulated. They do not change the headline.
_WORKFLOW_CHECKS = ("through", "skip", "jackknife")


def _spec_did_workflow(args: Dict[str, Any]) -> Dict[str, Any]:
    """``did_workflow``: the estimator that produced its headline, in the
    fields ``callaway_santanna`` / ``sun_abraham`` use. The workflow
    clusters on the unit unless told otherwise, and the spec says so."""
    options: Dict[str, Any] = {}
    for key in _WORKFLOW_CHECKS:
        args.pop(key, None)
    absorb = args.get("absorb")
    word = str(args.pop("estimator", None) or ("bjs" if absorb else "cs")).lower()
    estimator = _WORKFLOW_ESTIMATORS.get(word) or "x-did_" + _name(word, "estimator")
    spec: Dict[str, Any] = {"estimator": estimator}
    spec["outcome"] = _name(args.pop("y", None), "y")
    cohort, treat = args.pop("cohort", None), args.pop("treat", None)
    spec["treatment"] = _name(cohort if cohort is not None else treat, "cohort")
    spec["controls"] = sorted(_names(args.pop("covariates", None), "covariates"))
    spec["fixed_effects"] = sorted(_names(args.pop("absorb", None), "absorb"))
    spec["instruments"] = []
    unit = _name(args.pop("id", None), "id")
    options["time"] = _name(args.pop("time", None), "time")
    options["id"] = unit
    control = args.pop("control_group", None)
    default = "notyettreated" if estimator == "x-did_bjs" else "nevertreated"
    options["control_group"] = _name(control or default, "control_group")
    extra = dict(args.pop("estimator_options", None) or {})
    if estimator == "did_cs":
        options["est_method"] = _name(extra.pop("estimator", None) or "dr", "estimator")
    args.update(extra)
    if args.get("target") == "overall":
        args.pop("target")
    if args.get("anticipation") == 0:
        args.pop("anticipation")
    args.setdefault("cluster", None)
    if args["cluster"] is None:
        args["cluster"] = unit
    spec["vce"] = _other_vce(args, "cluster")
    return _finish(spec, args, options)


_OUTCOME_ARGS = ("y", "outcome", "depvar")
_TREATMENT_ARGS = ("treat", "treatment", "d", "first_treat", "cohort", "g")
_CONTROL_ARGS = ("covariates", "controls", "covs")
_CLUSTER_ARGS = ("cluster", "clustervars")


def _pop_first(args: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    for key in keys:
        if args.get(key) is not None:
            return args.pop(key)
    return None


def _spec_generic(args: Dict[str, Any], function: str) -> Dict[str, Any]:
    """Any other function, from its argument names.

    The estimator is ``x-<function>``: the key identifies repeated calls
    of one function with the same arguments, and links them to a plan. It
    does not claim that two functions ran the same specification, and an
    argument passed at its default value is not the same key as one left
    out. A function without an outcome argument (a density test on a
    running variable) gets the outcome ``none``.
    """
    options: Dict[str, Any] = {}
    spec: Dict[str, Any] = {"estimator": "x-" + _name(function, "function")}
    formula = next((k for k in ("formula", "fml") if args.get(k) is not None), None)
    if formula is not None:
        text = args.pop(formula)
        if isinstance(text, str) and ("|" in text or text.count("~") > 1):
            raise _NoSpec("the formula has a block this function's spec cannot name")
        lhs, rhs = _formula_sides(text)
        outcome, y_transform = _transform(_name(lhs, "outcome"))
        spec["outcome"] = outcome
        if y_transform != "level":
            spec["outcome_transform"] = y_transform
        terms = _rhs_terms(rhs, options)
        spec["treatment"] = terms[0] if terms else None
        spec["controls"] = sorted(terms[1:])
    else:
        outcome_arg = _pop_first(args, _OUTCOME_ARGS)
        spec["outcome"] = (
            "none" if outcome_arg is None else _name(outcome_arg, "outcome")
        )
        treatment = _pop_first(args, _TREATMENT_ARGS)
        spec["treatment"] = None if treatment is None else _name(treatment, "treatment")
        spec["controls"] = sorted(_names(_pop_first(args, _CONTROL_ARGS), "covariates"))
    spec["fixed_effects"] = []
    spec["instruments"] = sorted(_names(args.pop("instruments", None), "instruments"))
    spec["vce"] = _other_vce(args, *_CLUSTER_ARGS)
    return _finish(spec, args, options)


def spec_from_arguments(
    tool: str, arguments: Dict[str, Any], payload: Optional[Dict[str, Any]] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Canonical ``spec`` of an estimation call.

    Returns ``(spec, None)``, or ``(None, reason)`` when the arguments
    cannot be restated (a formula that asks for several estimations, two
    endogenous regressors, a name that contains one of ``| + ; =``, an
    array or a nested object as an option).

    The tools in :data:`SPEC_TOOLS` and ``did_workflow`` have their own
    rules. Any other function is restated from its argument names with
    the estimator ``x-<function>`` (:func:`_spec_generic`).

    The same specification gets the same ``spec`` from different tools:
    ``regress("y ~ d + x")`` and ``feols("y ~ d + x")``, or
    ``did(method="cs")`` and ``callaway_santanna``. ``payload`` is the
    tool's reply; only ``did(method="auto")`` reads it, to learn which
    estimator ran.
    """
    args = {k: v for k, v in arguments.items() if k not in _SERVER_ARGS and k != "data"}
    try:
        if tool == "did_workflow":
            spec = _spec_did_workflow(args)
        elif tool not in SPEC_TOOLS:
            spec = _spec_generic(args, tool)
        elif tool == "regress":
            spec = _spec_ols(args, "formula")
        elif tool == "feols":
            spec = _spec_ols(args, "fml")
        elif tool in ("iv", "ivreg"):
            spec = _spec_iv(args, tool)
        elif tool == "did":
            spec = _spec_did(args, payload or {})
        elif tool in ("callaway_santanna", "sun_abraham"):
            spec = _spec_staggered(args, tool)
        else:
            spec = _spec_rd(args)
        spec_label(spec)
    except _NoSpec as exc:
        return None, str(exc)
    return spec, None
