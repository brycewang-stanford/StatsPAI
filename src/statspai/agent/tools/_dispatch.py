"""Dispatch + manifest assembly for the curated TOOL_REGISTRY.

Splits cleanly from the spec data so the spec files stay declarative
and this module owns the runtime concerns (kwargs filtering, error
envelopes, result-handle caching, output enrichment, manifest merge).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, cast

import pandas as pd

from ._helpers import _default_serializer
from ._specs import TOOL_REGISTRY

# ---------------------------------------------------------------------------
# Manifest assembly
# ---------------------------------------------------------------------------


def _description_with_validation_tier(
    description: str,
    statspai_fn: str,
) -> str:
    """Append the registry validation tier to curated tool descriptions."""
    if "Validation:" in description or "Validation status:" in description:
        return description
    try:
        from ...registry import describe_function

        spec = describe_function(statspai_fn)
    except (ImportError, TypeError, ValueError, AttributeError, KeyError):
        return description

    status = spec.get("validation_status", "api_stable")
    limitations = [
        str(item).strip().rstrip(".;")
        for item in spec.get("limitations", [])
        if str(item).strip()
    ]
    if status == "validated":
        description = (
            f"{description} Validation: validated evidence tier "
            "(known-truth, reference, external-parity, or Monte Carlo artifact)."
        )
    elif status == "certified":
        if limitations:
            description = (
                f"{description} Validation: certified evidence with "
                "scoped limitations."
            )
        else:
            description = f"{description} Validation: certified parity evidence."
    elif status in {"experimental", "deprecated"}:
        description = f"{description} Validation status: {status}."

    if limitations:
        description = f"{description} Known limitations: {'; '.join(limitations)}."
    return description


def tool_manifest(*, curated_only: bool = False) -> List[Dict[str, Any]]:
    """Return the list of tool specifications for an LLM agent.

    Each spec conforms to the Anthropic / OpenAI tool-use JSON schema
    format.  Drop directly into ``client.messages.create(tools=...)``
    (Anthropic) or ``client.chat.completions.create(tools=[...])``
    (OpenAI).

    Parameters
    ----------
    curated_only : bool, default False
        If True, return only the hand-curated tools (the bespoke 13 +
        the workflow / handle / bibtex tools registered by
        :mod:`statspai.agent.workflow_tools` + the pipeline composites
        from :mod:`statspai.agent.pipeline_tools`). The default merges
        them with the auto-generated manifest covering every
        agent-safe registered function so the caller sees the full
        catalogue (~580 tools).

    Returns
    -------
    list of dict
        Each with keys ``'name'``, ``'description'``, ``'input_schema'``.
    """
    curated: List[Dict[str, Any]] = [
        {
            "name": t["name"],
            "description": _description_with_validation_tier(
                t["description"],
                t.get("statspai_fn", t["name"]),
            ),
            "input_schema": t["input_schema"],
        }
        for t in TOOL_REGISTRY
    ]
    # Workflow tools (audit_result / brief_result / sensitivity_from_result
    # / honest_did_from_result / audit / preflight / detect_design /
    # brief / bibtex / plot_from_result) are first-class hand-curated
    # entries — they're what the prompt templates reference and what
    # closes the chained "fit → audit → sensitivity" loop. Append
    # before the auto-merge so collisions on auto-generated stubs of
    # the same name resolve to the hand-curated version.
    from ..pipeline_tools import pipeline_tool_manifest
    from ..workflow_tools import workflow_tool_manifest

    # Curated workflow/pipeline tools carry a hand-written description but,
    # like the TOOL_REGISTRY entries above, must still advertise their
    # registry validation tier so the manifest wording stays consistent with
    # `describe_function(...)['validation_status']` (a "validated" tool such
    # as `bibtex` otherwise silently omits its tier line).
    def _with_tier(entry: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(entry)
        out["description"] = _description_with_validation_tier(
            entry.get("description", ""), entry["name"]
        )
        return out

    seen = {t["name"] for t in curated}
    for wt in workflow_tool_manifest():
        if wt["name"] not in seen:
            curated.append(_with_tier(wt))
            seen.add(wt["name"])
    for pt in pipeline_tool_manifest():
        if pt["name"] not in seen:
            curated.append(_with_tier(pt))
            seen.add(pt["name"])

    if curated_only:
        return curated

    # Lazy import: auto_tools walks the registry, which can trigger
    # submodule imports — best deferred until someone actually asks.
    from ..auto_tools import merged_tool_manifest

    try:
        return merged_tool_manifest(curated)
    except (ImportError, TypeError, ValueError, AttributeError, RuntimeError) as e:
        # Loud degradation: silently dropping the auto-tools is exactly
        # the kind of failure CLAUDE.md §3 #7 prohibits ("失败要响亮").
        # Emit a warning the operator (or CI log scraper) can spot.
        import warnings

        warnings.warn(
            f"auto_tool_manifest failed; falling back to curated tools. "
            f"Reason: {type(e).__name__}: {e}",
            RuntimeWarning,
            stacklevel=2,
        )
        return curated


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def _resolve_fn(fn_name: str) -> Callable[..., Any]:
    """Import and return the statspai callable for the given name."""
    import statspai as sp

    fn = getattr(sp, fn_name, None)
    if fn is None:
        raise ValueError(f"Tool {fn_name!r} not found on statspai.")
    return cast(Callable[..., Any], fn)


def _filter_to_signature(
    fn: Callable[..., Any],
    kwargs: Dict[str, Any],
) -> "tuple[Dict[str, Any], List[str]]":
    """Split kwargs into those ``fn`` can bind and those it cannot.

    A name binds when it is a parameter of the live signature or one of
    the function's ``@accepts_aliases`` spellings (``id=`` for ``i=``,
    ``cluster=`` for ``clustervars=``): the alias wrapper renames them
    before the estimator runs. Before 2026-10-16 the aliases were not
    consulted here, so ``callaway_santanna(cluster=...)`` was dropped and
    the fit came back with unclustered standard errors.

    Returns the bindable kwargs plus the sorted list of names that do not
    bind; :func:`execute_tool` turns the latter into an
    ``unknown_argument`` error rather than running without them.

    Functions whose signature cannot be introspected, or that declare
    ``**kwargs``, are left untouched (they accept anything).
    """
    accepted = _bindable_names(fn)
    if accepted is None:
        return kwargs, []
    kept = {k: v for k, v in kwargs.items() if k in accepted}
    dropped = sorted(k for k in kwargs if k not in accepted)
    return kept, dropped


def _bindable_names(fn: Callable[..., Any]) -> "Optional[set]":
    """Keyword names ``fn`` binds (parameters + aliases); ``None`` = any."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    names = set(params)
    names.update(getattr(fn, "__statspai_aliases__", {}) or {})
    return names


def unknown_argument_error(
    tool: str,
    unknown: List[str],
    vocabulary: "Any",
    *,
    arguments: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Error envelope for arguments the target function cannot bind.

    Running the call without them would answer a different question than
    the one asked (a misspelt ``cluster=`` silently gives unclustered
    standard errors), so the call is refused. ``did_you_mean`` maps each
    unknown name to its closest accepted spellings (difflib), and
    ``accepted_parameters`` lists every name the function binds.
    """
    import difflib

    vocab = sorted(str(v) for v in vocabulary if str(v) != "data")
    did_you_mean: Dict[str, List[str]] = {}
    for name in unknown:
        close = difflib.get_close_matches(name, vocab, n=3, cutoff=0.6)
        if not close:
            # ``cluster_var`` -> ``clustervars``: compare without separators.
            squashed = {v.replace("_", ""): v for v in vocab}
            close = [
                squashed[c]
                for c in difflib.get_close_matches(
                    name.replace("_", ""), list(squashed), n=3, cutoff=0.6
                )
            ]
        if close:
            did_you_mean[name] = close
    fixes = "; ".join(f"{k} -> {v[0]}" for k, v in did_you_mean.items())
    envelope: Dict[str, Any] = {
        "error": (
            f"{tool} does not accept argument(s) {unknown}; the call was " "not run."
        ),
        "error_kind": "unknown_argument",
        "tool": tool,
        "unknown_arguments": list(unknown),
        "did_you_mean": did_you_mean,
        "accepted_parameters": vocab,
        "hint": (
            (f"Rename: {fixes}. " if fixes else "")
            + f"describe_function(name={tool!r}) lists the accepted "
            "parameters; arguments are never dropped silently."
        ),
    }
    if arguments is not None:
        envelope["arguments"] = {
            k: v for k, v in arguments.items() if not isinstance(v, pd.DataFrame)
        }
    return envelope


#: Arguments the MCP server consumes itself (data source, handles, output
#: controls). A Python / CLI caller that leaves one inside ``arguments``
#: is not refused for it: the name is reported under ``_unsupported_args``.
_SERVER_HANDLED_ARGS = frozenset(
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


#: Functions that state what the analyst decided. An agent that is being
#: checked must not answer for the person who checks it, so ``tools/call``
#: and ``call_function`` refuse them; Python and the command line run them.
ANALYST_ONLY: Dict[str, str] = {
    "approve_step": "statspai protocol approve <folder> <step> --by <name>",
    "ledger_plan": "sp.ledger_plan(ledger, plan)",
    "ledger_seal": "sp.ledger_seal(ledger)",
}


def _analyst_only(name: str) -> Dict[str, Any]:
    return {
        "error": (
            f"{name} records a decision of the analyst and cannot be called "
            "through the MCP server."
        ),
        "error_kind": "analyst_only",
        "tool": name,
        "remediation": {
            "category": "analyst_decision",
            "fix": "Ask the analyst to run it: " + ANALYST_ONLY[name],
        },
    }


def known_tool_names() -> List[str]:
    """Every name ``tools/call`` / ``call_function`` can dispatch."""
    names = {t["name"] for t in TOOL_REGISTRY}
    try:
        from ..pipeline_tools import PIPELINE_TOOL_NAMES
        from ..workflow_tools import WORKFLOW_TOOL_NAMES

        names |= set(WORKFLOW_TOOL_NAMES) | set(PIPELINE_TOOL_NAMES)
    except ImportError:  # pragma: no cover - same package
        pass
    try:
        from ...registry import _REGISTRY, _ensure_full_registry

        _ensure_full_registry()
        names |= set(_REGISTRY)
    except (ImportError, AttributeError):  # pragma: no cover - defensive
        pass
    return sorted(names)


def suggest_tool_names(name: str, n: int = 5) -> List[str]:
    """Closest dispatchable names to ``name`` (difflib), best first."""
    import difflib

    return difflib.get_close_matches(str(name), known_tool_names(), n=n, cutoff=0.6)


def _accepts_param(fn: Callable[..., Any], name: str) -> bool:
    """True if ``fn`` can bind a keyword ``name`` (named param or **kwargs)."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def execute_tool(
    name: str,
    arguments: Dict[str, Any],
    data: Optional[pd.DataFrame] = None,
    *,
    detail: str = "agent",
    result_id: Optional[str] = None,
    as_handle: bool = False,
) -> Dict[str, Any]:
    """Dispatch a tool call to the right StatsPAI function.

    Parameters
    ----------
    name : str
        Tool name (must match a ``TOOL_REGISTRY`` entry, an
        auto-registered registry function, or a built-in ``*_result`` /
        ``bibtex`` workflow tool).
    arguments : dict
        Tool-call arguments as provided by the LLM (JSON object).
    data : pd.DataFrame, optional
        Dataset the estimator runs on. Required by most tools.
    detail : {"minimal", "standard", "agent"}, default ``"agent"``
        Payload depth requested by the caller. Forwarded to the
        default serializer's ``r.to_dict(detail=...)``.
    result_id : str, optional
        Handle to a previously-fitted result cached by the server. When
        supplied, ``*_from_result`` tools resolve it from the result
        cache; other tools merge selected fields from the cached result
        (e.g. ``betas`` / ``sigma`` for ``honest_did_from_result``).
    as_handle : bool, default False
        If True, cache the fitted result and inject ``result_id`` /
        ``result_uri`` into the returned dict so a subsequent
        ``execute_tool`` call can reference it without re-fitting.

    Returns
    -------
    dict
        JSON-serialisable result, suitable for returning to the LLM as
        tool output. On error, returns ``{'error': <str>,
        'remediation': <dict>}`` — the agent can use ``remediation``
        to repair its next call.
    """
    if name in ANALYST_ONLY:
        return _analyst_only(name)
    if name == "run_protocol" and not arguments.get("actor"):
        # the run's ledger says who made the estimates
        from .._ledger import _actor

        arguments = {**arguments, "actor": _actor()}

    # Workflow / result-handle tools live outside the curated
    # TOOL_REGISTRY (they're synthesised) but must be dispatched here so
    # the MCP layer never needs to know about a separate registry.
    from ..workflow_tools import WORKFLOW_TOOL_NAMES, execute_workflow_tool

    if name in WORKFLOW_TOOL_NAMES:
        return execute_workflow_tool(
            name,
            arguments,
            data=data,
            detail=detail,
            result_id=result_id,
            as_handle=as_handle,
        )

    # Composite pipeline tools (pipeline_did / pipeline_iv / pipeline_rd
    # — multi-stage end-to-end workflows). They embed result-cache
    # writes themselves, so we don't re-cache here.
    from ..pipeline_tools import PIPELINE_TOOL_NAMES, execute_pipeline_tool

    if name in PIPELINE_TOOL_NAMES:
        return execute_pipeline_tool(
            name,
            arguments,
            data=data,
            detail=detail,
            as_handle=as_handle,
        )

    spec = next((t for t in TOOL_REGISTRY if t["name"] == name), None)
    if spec is None:
        # Fall back to a registry-driven dispatch so auto-generated
        # tools (the 100+ from auto_tool_manifest) are callable too.
        from ..auto_dispatch import dispatch_registry_tool

        try:
            return dispatch_registry_tool(
                name,
                arguments,
                data=data,
                detail=detail,
                as_handle=as_handle,
                result_id=result_id,
            )
        except KeyError:
            suggestions = suggest_tool_names(name)
            return {
                "error": f"Unknown tool: {name!r}"
                + (f"; did you mean {suggestions[0]!r}?" if suggestions else ""),
                "error_kind": "unknown_tool",
                "did_you_mean": suggestions,
                "available_tools": [t["name"] for t in TOOL_REGISTRY],
                "hint": (
                    "search_functions(query=...) finds a function by task; "
                    "statspai://functions is the full machine-readable index."
                ),
            }

    # Look ``_resolve_fn`` up via the parent package so test fixtures
    # that ``monkeypatch.setattr(agent.tools, '_resolve_fn', …)`` still
    # take effect. Pre-1.11 ``tools`` was a single module; the v1.11
    # split would otherwise force every existing fixture to retarget
    # ``agent.tools._dispatch`` instead.
    from . import _resolve_fn as _public_resolve_fn  # re-export pointer

    try:
        fn = _public_resolve_fn(spec["statspai_fn"])
    except (ValueError, ImportError, AttributeError) as e:
        # A curated spec whose ``statspai_fn`` no longer resolves to a
        # public callable (rename / removal) must not crash the dispatch
        # loop — an agent following the advertised manifest would get an
        # unhandled JSON-RPC ``-32000`` instead of an actionable hint.
        from ..remediation import remediate as _remediate

        return {
            "error": f"{type(e).__name__}: {e}",
            "tool": name,
            "remediation": _remediate(e, context={"tool": name}),
            "hint": (
                f"Tool {name!r} is registered but its implementation "
                f"({spec['statspai_fn']!r}) is not available on the "
                "statspai package. Read statspai://functions for the "
                "current machine-readable callable index."
            ),
        }
    serialize = spec.get("serializer", _default_serializer)

    # A seed argument left unset would make the call unrepeatable; the fill
    # goes into ``arguments`` so the replay and the cached record carry it.
    from .._default_seed import inject_default_seed, seed_uses, settle_injected_seed

    seed_injected = inject_default_seed(fn, arguments)
    seed_marker = seed_uses()

    # Most tools take `data=` as first positional (or kwarg).
    # Formula-based ones (regress, ivreg) also take data.
    kwargs = dict(arguments)
    if data is not None:
        kwargs["data"] = data

    # Result-handle input. If a ``result_id`` was supplied and the
    # function operates on a fitted ``result`` (e.g. honest_did,
    # unified_sensitivity), resolve the cached object and inject it. This
    # extends the result-handle chaining contract (fit ``as_handle`` →
    # ``result_id`` → downstream tool) to curated estimators that consume
    # a result, not just the dedicated ``*_from_result`` workflow tools.
    #
    # A handle that does not resolve is an error, never silently ignored:
    # the call would otherwise run without the fit the agent pointed at.
    # A handle passed to a tool that cannot consume a result is reported
    # under ``_unsupported_args`` like any other argument it cannot bind.
    result_ignored = False
    if result_id:
        from .._result_cache import RESULT_CACHE, missing_result_error

        if RESULT_CACHE.get_entry(result_id) is None:
            return dict(missing_result_error(result_id), tool=name)
        if "result" not in kwargs and _accepts_param(fn, "result"):
            kwargs["result"] = RESULT_CACHE.get(result_id)
        elif "result" not in kwargs:
            result_ignored = True

    # An argument the function cannot bind is refused (``unknown_argument``
    # with did_you_mean), never dropped: running without a misspelt
    # ``cluster=`` returns standard errors the caller did not ask for.
    # ``data`` is a server-side injection, so dropping it (for tools that
    # take a ``result`` handle instead of a frame) is not an error; nor is
    # a server-handled argument left in ``arguments`` by a Python caller,
    # which is reported under ``_unsupported_args``.
    kwargs, _dropped = _filter_to_signature(fn, kwargs)
    _unknown = [k for k in _dropped if k != "data" and k not in _SERVER_HANDLED_ARGS]
    if _unknown:
        return unknown_argument_error(
            name, _unknown, _bindable_names(fn) or (), arguments=arguments
        )
    _unsupported_args = [k for k in _dropped if k != "data"]
    if result_ignored:
        _unsupported_args = sorted(_unsupported_args + ["result_id"])

    def _serialize(result_obj: Any) -> Any:
        """Invoke ``serialize`` with ``detail=`` when supported.

        Custom serializers in TOOL_REGISTRY (e.g. for ``causal``,
        ``recommend``) emit a fixed shape and don't accept ``detail`` —
        forwarding the kwarg would crash them. We use
        ``inspect.signature`` to decide rather than catching
        ``TypeError``; the latter would silently swallow genuine
        ``TypeError`` bugs raised inside the serializer body.
        """
        if serialize is _default_serializer:
            # the report may need the estimation frame (wild bootstrap)
            from ...core._report import report_data

            with report_data(data):
                return serialize(result_obj, detail=detail)
        import inspect

        try:
            params = inspect.signature(serialize).parameters
        except (TypeError, ValueError):
            # Built-in / C-extension callable without an introspectable
            # signature — assume it takes only the result.
            return serialize(result_obj)
        if "detail" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return serialize(result_obj, detail=detail)
        return serialize(result_obj)

    # Estimator call. Any failure here is attributed to the estimator
    # itself — that's where structured StatsPAIError instances come from.
    try:
        result = fn(**kwargs)
    except Exception as e:
        from ..remediation import remediate as _remediate

        settle_injected_seed(seed_injected, seed_marker, arguments, kwargs)
        envelope: Dict[str, Any] = {
            "error": f"{type(e).__name__}: {e}",
            "tool": name,
            "arguments": {
                k: v for k, v in arguments.items() if not isinstance(v, pd.DataFrame)
            },
            "remediation": _remediate(
                e,
                context={"tool": name, "arguments": arguments},
            ),
        }
        # If the call failed after we dropped advertised-but-unaccepted
        # args, tell the agent — the failure may be because a parameter
        # it relied on never reached the estimator (schema drift), not a
        # genuine data problem.
        if _unsupported_args:
            envelope["_unsupported_args"] = _unsupported_args
        # Surface the structured StatsPAIError payload alongside the
        # legacy fields so MCP-mediated agents can branch on
        # ``error_kind`` (e.g. ``"assumption_violation"``,
        # ``"identification_failure"``) without parsing free-text
        # messages, and read ``recovery_hint`` / ``diagnostics`` /
        # ``alternative_functions`` directly from ``error_payload``.
        from ...exceptions import StatsPAIError

        if isinstance(e, StatsPAIError):
            try:
                envelope["error_kind"] = e.code
                envelope["error_payload"] = e.to_dict()
            except Exception:
                # Defensive fallback: a malformed diagnostics dict (e.g.
                # a live DataFrame) or a user-overridden ``to_dict`` that
                # raises any exception shouldn't crash the error handler
                # and lose the original exception. ``e.code`` is a
                # class attribute with a string default on every
                # ``StatsPAIError`` subclass, so reading it cannot fail.
                envelope["error_kind"] = e.code
                envelope["error_payload"] = {
                    "kind": e.code,
                    "class": type(e).__name__,
                    "message": str(e),
                }
        return envelope

    # The specification ledger reads the fitted object (no-op when off).
    from .._ledger import note_result

    note_result(result)

    # The filled seed is reported only if the estimator seeded a generator
    # with it; otherwise it leaves the recorded arguments (and the replay).
    seed_injected = settle_injected_seed(
        seed_injected, seed_marker, arguments, kwargs, result=result
    )

    # Result serialization. A failure here is a *serializer* bug, not
    # an estimator failure — attribute it accordingly so agents don't
    # see misleading ``remediation`` advice for working call args.
    try:
        out = _serialize(result)
    except Exception as e:
        return {
            "error": f"serializer_error: {type(e).__name__}: {e}",
            "tool": name,
            "arguments": {
                k: v for k, v in arguments.items() if not isinstance(v, pd.DataFrame)
            },
            "stage": "serializer",
        }

    if not isinstance(out, dict):
        out = {"value": out}

    # Surface any advertised-but-unaccepted args we dropped, so the
    # caller can see the call ran with a reduced argument set rather than
    # silently assuming every advertised parameter took effect.
    if _unsupported_args:
        out["_unsupported_args"] = _unsupported_args
    if seed_injected:
        out["seed_injected"] = seed_injected

    # Problems in the data the fit ran on (missing-value codes left as
    # numbers, duplicate records): an estimate on such data is wrong
    # whatever the estimator, so every reply that used a frame says so.
    if isinstance(data, pd.DataFrame) and "error" not in out:
        try:
            from ...smart.preflight import data_hygiene_warnings

            _hyg = data_hygiene_warnings(data)
        except Exception as exc:
            from ...workflow._degradation import record_degradation

            _hyg = []
            record_degradation(
                out.setdefault("degradations", []), section="data_warnings", exc=exc
            )
        if _hyg:
            out = {"data_warnings": _hyg, **out}

    # Result-handle caching. When ``as_handle=True`` we stash the live
    # fitted result in the process-local LRU cache and surface a handle
    # so the next tools/call can reach it without re-loading the CSV
    # and re-fitting. This is the foundational primitive for chained
    # workflows (did → audit → sensitivity → honest_did_from_result).
    from .._replay import build_replay

    replay = build_replay(spec["statspai_fn"], kwargs, result_id=result_id)
    out["replay"] = replay

    rid: Optional[str] = None
    if as_handle:
        from .._result_cache import RESULT_CACHE

        rid = RESULT_CACHE.put(
            result,
            tool=name,
            arguments={
                k: v for k, v in arguments.items() if not isinstance(v, pd.DataFrame)
            },
            replay=replay,
        )
        out["result_id"] = rid
        out["result_uri"] = f"statspai://result/{rid}"

    # Result card: the same estimand / sample / inference / provenance /
    # evidence-scope summary sp.result_card returns in Python, so an agent
    # never has to reassemble it (skipped at detail='minimal').
    if detail != "minimal" and (
        hasattr(result, "params") or hasattr(result, "estimate")
    ):
        from ...result_card import result_card as _result_card
        from ...workflow._degradation import record_degradation
        from .._default_seed import reconcile_card_seed

        try:
            out["result_card"] = dict(_result_card(result))
            reconcile_card_seed(out["result_card"], seed_injected)
        except Exception as e:  # noqa: BLE001 — the fit itself succeeded
            degr: List[Dict[str, Any]] = []
            record_degradation(degr, section="result_card", exc=e, detail=name)
            out["result_card_error"] = degr[0] if degr else repr(e)

    # Output enrichment: pre-built next_calls + verified citations +
    # short narrative. Agents on per-call billing get more value per
    # roundtrip; agents on per-token billing can request
    # detail='minimal' to skip these or strip them client-side.
    from .._enrichment import enrich_payload

    enrich_payload(
        out,
        tool_name=name,
        result_id=rid,
        base_args={
            k: v for k, v in arguments.items() if not isinstance(v, pd.DataFrame)
        },
        result=result,
    )

    return out


__all__ = ["tool_manifest", "execute_tool", "_resolve_fn"]
