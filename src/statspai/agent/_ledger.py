"""Opt-in specification ledger for the MCP server.

With ``STATSPAI_LEDGER=<path to a .jsonl file>`` in the server's
environment, every estimation call the server answers is appended to
that file as one JSON object on one line. Successful, failed and refused
calls are all written. Without the variable nothing here runs and no
response changes.

The file format, draft 0.3
--------------------------
UTF-8, one JSON object per line, each line ended by a single newline.
Lines are only ever appended. A line written here has ``record_type``
``"estimate"`` and these blocks.

``seq``, ``record_id``, ``timestamp``
    1-based line number, a UUID, and the UTC time the call finished.
``actor``
    ``type`` (``"agent"``), ``id`` (the client name and version from the
    MCP ``initialize`` request), ``session``, and ``model`` when
    ``STATSPAI_LEDGER_MODEL`` is set. The server cannot see the model.
``engine``
    ``statspai``, its version, the Python runtime, and the MCP server as
    ``adapter``.
``call``
    ``code`` (the replay line, without the comment that names the data
    source), ``language``, ``entrypoint`` and ``seed``.
``spec``, ``spec_key``
    The specification in a fixed vocabulary and a key computed from it,
    for the tools in :data:`SPEC_TOOLS` only. See :func:`spec_label`.
``data``
    SHA-256, row and column counts and the base name of the input file.
    Never a directory, never a data value.
``sample``
    ``n_obs``, ``n_clusters``, ``restrictions``.
``result``
    ``status`` (``ok`` / ``failed`` / ``refused``), the headline
    ``estimate``, ``std_error``, ``ci``, ``p_value``, the ``inference``
    rule, the tool's own ``reporting`` advice, or ``error``.
``plan``
    ``null`` until a plan is registered in the file
    (:func:`statspai.ledger_plan`). After that, a record with a ``spec``
    carries the plan's hash and its ``relation`` to it: ``primary``,
    ``declared_variation`` or ``deviation``. The server is given no
    reason for a deviation, so it writes ``"not stated"``.
``parent``
    The ``record_id`` of the earlier record whose result this call read
    (``result_id``), else ``null``.
``ext.statspai``
    Everything specific to this server.

A write that fails never changes the tool's result. The caller gets the
failure back as a degradation entry and the server prints one line to
stderr (:func:`record_call`).

Standard library only, and nothing heavy at import.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._ledger_spec import (
    _SEED_ARGS,
    _SERVER_ARGS,
    SPEC_TOOLS,
    spec_from_arguments,
    spec_key,
    spec_label,
)

__all__ = [
    "ENV_PATH",
    "ENV_MODEL",
    "SCHEMA_VERSION",
    "SPEC_TOOLS",
    "LedgerError",
    "enabled",
    "ledger_path",
    "spec_from_arguments",
    "spec_label",
    "spec_key",
    "record_from_call",
    "append",
    "record_call",
]

ENV_PATH = "STATSPAI_LEDGER"
ENV_MODEL = "STATSPAI_LEDGER_MODEL"
#: Carries the client identity to an isolated worker process, which never
#: sees the ``initialize`` request. Internal.
_ENV_CLIENT = "_STATSPAI_LEDGER_CLIENT"
_ENV_SESSION = "_STATSPAI_LEDGER_SESSION"
ENV_SEAL_ON_EXIT = "STATSPAI_LEDGER_SEAL_ON_EXIT"

SCHEMA_VERSION = "0.3"

#: Hand-maintained estimator tools. A call to one of them is always an
#: estimation call, whether it succeeds or not.
_ESTIMATOR_TOOLS = SPEC_TOOLS | frozenset(
    {"nbreg", "xtnbreg", "match", "ebalance", "dml", "synth", "sdid"}
)

#: Registry result classes that mark a function as an estimator when a
#: call to it fails before any result object exists.
_ESTIMATION_RESULT_CLASSES = frozenset({"CausalResult", "EconometricResults"})

#: Error kinds that mean the call was declined on a stated rule, as
#: opposed to an estimator that started and broke.
_REFUSED_KINDS = frozenset(
    {
        "unknown_argument",
        "invalid_arguments",
        "missing_data",
        "method_incompatibility",
        "assumption_violation",
        "identification_failure",
    }
)

#: Top-level field order of a written line.
_FIELD_ORDER = (
    "schema_version",
    "record_type",
    "seq",
    "record_id",
    "timestamp",
    "actor",
    "engine",
    "call",
    "spec",
    "spec_key",
    "data",
    "sample",
    "result",
    "plan",
    "parent",
    "duration_ms",
    "plan_file",
    "decision",
    "seal",
    "ext",
)

_ERROR_MAX = 500
_MAX_COEFFICIENTS = 50
_MAX_DIAGNOSTICS = 40


class LedgerError(ValueError):
    """A record could not be built or written as the format requires."""


# --------------------------------------------------------------------------
# Switch
# --------------------------------------------------------------------------


def ledger_path() -> Optional[str]:
    """The ledger file named by ``STATSPAI_LEDGER``, or ``None``."""
    raw = (os.environ.get(ENV_PATH) or "").strip()
    return raw or None


def enabled() -> bool:
    return ledger_path() is not None


# --------------------------------------------------------------------------
# Live result capture (the dispatcher hands over the fitted object)
# --------------------------------------------------------------------------

_CAPTURE = threading.local()


def begin_capture() -> None:
    """Start collecting fitted objects on this thread."""
    _CAPTURE.items = []


def note_result(obj: Any) -> None:
    """Called by the dispatchers after an estimator returned. A no-op
    unless :func:`begin_capture` ran on this thread."""
    items = getattr(_CAPTURE, "items", None)
    if items is not None:
        items.append(obj)


def end_capture() -> List[Any]:
    items = getattr(_CAPTURE, "items", None) or []
    _CAPTURE.items = None
    return list(items)


# --------------------------------------------------------------------------
# Actor
# --------------------------------------------------------------------------

_CLIENT: Dict[str, str] = {}
#: A worker process started for one isolated call inherits the session id
#: of the server that started it, so one server run is one session.
_IS_CHILD = bool((os.environ.get(_ENV_SESSION) or "").strip())
_SESSION = (os.environ.get(_ENV_SESSION) or "").strip() or uuid.uuid4().hex[:12]


def export_session() -> None:
    """Hand this server's session id to the workers it starts."""
    os.environ[_ENV_SESSION] = _SESSION


def _client_id(info: Any) -> Optional[str]:
    if not isinstance(info, dict):
        return None
    name = info.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    version = info.get("version")
    out = name.strip()
    if isinstance(version, (str, int, float)) and str(version).strip():
        out += "/" + str(version).strip()
    return out[:120]


def remember_client(info: Any) -> None:
    """Keep the ``clientInfo`` of an ``initialize`` request."""
    cid = _client_id(info)
    if cid is None:
        return
    _CLIENT["id"] = cid
    if enabled():
        # an isolated worker is a fresh server with no handshake
        os.environ[_ENV_CLIENT] = cid


def _actor(meta_client: Any = None) -> Dict[str, Any]:
    actor: Dict[str, Any] = {"type": "agent"}
    cid = _client_id(meta_client) or _CLIENT.get("id") or os.environ.get(_ENV_CLIENT)
    if cid:
        actor["id"] = cid
    model = (os.environ.get(ENV_MODEL) or "").strip()
    if model:
        actor["model"] = model[:200]
    actor["session"] = _SESSION
    return actor


# --------------------------------------------------------------------------
# Record assembly
# --------------------------------------------------------------------------


def _num(value: Any) -> Optional[float]:
    """A finite JSON number, or ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        return None
    return int(value) if int(value) >= 0 else None


def _basename(source: Any) -> Optional[str]:
    if not isinstance(source, str) or not source:
        return None
    text = source.split("?", 1)[0].split("#", 1)[0].rstrip("/\\")
    name = re.split(r"[/\\]", text)[-1]
    return name or None


def _scrub(text: str, paths: List[str]) -> str:
    """Remove directories and URL query strings from free text."""
    for path in sorted({p for p in paths if p}, key=len, reverse=True):
        text = text.replace(path, _basename(path) or "")
        folder = re.split(r"[/\\][^/\\]*$", path)[0]
        if folder and folder != path and len(folder) > 1:
            text = text.replace(folder, "")
    home = os.path.expanduser("~")
    if len(home) > 1:
        text = text.replace(home, "~")
    return re.sub(r"(\w+://[^\s'\"?]+)\?[^\s'\"]*", r"\1", text)


def _paths_of(arguments: Dict[str, Any], prov: Optional[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    if isinstance(arguments.get("data_path"), str):
        out.append(arguments["data_path"])
    for block in (prov, (prov or {}).get("root")):
        if isinstance(block, dict) and isinstance(block.get("source"), str):
            if block.get("source_type") in ("local", "remote"):
                out.append(block["source"])
    return out


def _literal(value: Any) -> str:
    return repr(value) if not isinstance(value, float) else repr(float(value))


def _call_code(function: str, arguments: Dict[str, Any], had_data: bool) -> str:
    """The call as Python, for a call that produced no replay line."""
    parts = ["data=data"] if had_data else []
    for key, value in arguments.items():
        if key in _SERVER_ARGS or key == "data":
            continue
        parts.append(f"{key}={_literal(value)}")
    return f"sp.{function}({', '.join(parts)})"


def _hash_block(prov: Dict[str, Any]) -> Dict[str, Any]:
    status = str(prov.get("hash_status") or "")
    digest = prov.get("sha256")
    ok = isinstance(digest, str) and re.match(r"^[0-9a-f]{64}$", digest) is not None
    if status == "sha256" and ok:
        return {"sha256": digest, "hash_status": "sha256", "hash_basis": "file_bytes"}
    if status == "hashed_inline" and ok:
        return {
            "sha256": digest,
            "hash_status": "sha256",
            "hash_basis": "engine_defined",
        }
    note = {
        "not_hashed_remote": "remote source, not downloaded again to hash",
        "": "no hash was recorded for this source",
    }.get(status, status)
    return {"sha256": None, "hash_status": "not_hashed", "note": note[:200]}


def _lineage(prov: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Transforms from the hashed source to the estimation frame, oldest
    first. Only operation names and row counts: an operation's arguments
    can hold data values."""
    steps: List[Dict[str, Any]] = []
    chain = prov.get("lineage")
    for item in reversed(chain if isinstance(chain, list) else []):
        if not isinstance(item, dict):
            continue
        step: Dict[str, Any] = {"op": str(item.get("tool") or "load_data")}
        ops = item.get("operations")
        if isinstance(ops, list):
            names = [str(o.get("op")) for o in ops if isinstance(o, dict)]
            if names:
                step["detail"] = ", ".join(names)[:200]
        step["n_rows"] = _int(item.get("n_rows"))
        steps.append(step)
    if prov.get("columns_requested"):
        steps.append(
            {
                "op": "select_columns",
                "detail": f"{len(prov['columns_requested'])} columns",
            }
        )
    if prov.get("sample_n") is not None:
        steps.append(
            {
                "op": "sample",
                "detail": f"method {prov.get('sample_method')}, "
                f"seed {prov.get('sample_seed')}",
                "n_rows": _int(prov.get("sample_n")),
            }
        )
    return steps


def _named_source(arguments: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Source type and file name of a call whose data never loaded."""
    path = arguments.get("data_path")
    if isinstance(path, str) and path:
        remote = re.match(r"^(?:s3|gs|https?)://", path) is not None
        return ("remote" if remote else "local"), _basename(path)
    if arguments.get("data_id"):
        return "handle", None
    if arguments.get("data_records") is not None or arguments.get("data_csv"):
        return "inline", None
    return "none", None


def _data_block(
    prov: Optional[Dict[str, Any]],
    shape: Optional[Tuple[int, int]],
    arguments: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``data`` and the server-specific leftovers for ``ext``."""
    extra: Dict[str, Any] = {}
    if not isinstance(prov, dict):
        source_type, name = _named_source(arguments)
        data: Dict[str, Any] = {
            "sha256": None,
            "hash_status": "not_hashed",
            "source_type": "memory" if shape is not None else source_type,
            "note": (
                "the call named no dataset"
                if source_type == "none"
                else "the call ended before the dataset was read"
            ),
        }
        if name and shape is None:
            data["name"] = name
    else:
        source_type = str(prov.get("source_type") or "memory")
        if source_type not in ("local", "remote", "inline", "handle", "memory"):
            source_type = "memory"
        root = prov.get("root") if isinstance(prov.get("root"), dict) else None
        origin = root if source_type == "handle" and root else prov
        data = _hash_block(origin)
        data["source_type"] = source_type
        if origin.get("source_type") in ("local", "remote"):
            name = _basename(origin.get("source"))
            if name:
                data["name"] = name
        steps = _lineage(prov)
        if steps:
            data["lineage"] = steps
        for key in ("format", "size_bytes", "scheme"):
            if origin.get(key) is not None:
                extra[key] = origin[key]
        if prov.get("data_id"):
            extra["data_id"] = str(prov["data_id"])
    rows = shape[0] if shape is not None else (prov or {}).get("n_rows")
    cols = shape[1] if shape is not None else (prov or {}).get("n_cols")
    data["n_rows"] = _int(rows)
    data["n_cols"] = _int(cols)
    return data, extra


def _inference(obj: Any) -> Dict[str, Any]:
    """``inference_rule()`` of the fitted object, when it has one."""
    rule_fn = getattr(obj, "inference_rule", None)
    if not callable(rule_fn):
        return {}
    try:
        rule = rule_fn()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        # The fit did not record its convention: the record says so.
        return {"_error": f"{type(exc).__name__}: {exc}"[:200]}
    return rule if isinstance(rule, dict) else {}


def _coefficients(table: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not isinstance(table, dict):
        return rows
    for term, cell in table.items():
        if not isinstance(cell, dict) or len(rows) >= _MAX_COEFFICIENTS:
            continue
        rows.append(
            {
                "term": str(term),
                "estimate": _num(cell.get("estimate")),
                "std_error": _num(cell.get("std_error")),
                "p_value": _num(cell.get("p_value")),
            }
        )
    return rows


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pair(value: Any) -> Optional[List[Optional[float]]]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [_num(value[0]), _num(value[1])]
    return None


def _fitted_term(obj: Any, term: str) -> Optional[Dict[str, Any]]:
    """One coefficient read from the fitted object, in the shape of a row
    of the reply's ``coefficients`` table."""
    cell: Dict[str, Any] = {}
    for key, attr in (
        ("estimate", "params"),
        ("std_error", "std_errors"),
        ("p_value", "pvalues"),
    ):
        table = getattr(obj, attr, None)
        try:
            cell[key] = float(table[term]) if table is not None else None
        except (KeyError, IndexError, TypeError, ValueError):
            cell[key] = None
    return cell if cell.get("estimate") is not None else None


def _ok_result(
    payload: Dict[str, Any],
    spec: Optional[Dict[str, Any]],
    rule: Dict[str, Any],
    obj: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``result`` of a call that returned, and notes for ``ext``."""
    notes: Dict[str, Any] = {}
    report: Dict[str, Any] = _as_dict(payload.get("report"))
    conventional = _as_dict(report.get("conventional"))
    table = _as_dict(payload.get("coefficients"))
    term = (
        payload.get("focal_term")
        if isinstance(payload.get("focal_term"), str)
        else None
    )
    estimate = _num(payload.get("estimate"))
    std_error = _num(payload.get("se"))
    interval = _pair(payload.get("ci"))
    p_value = _num(payload.get("pvalue"))
    cell = table.get(term) if term else None
    wanted = spec.get("treatment") if spec else None
    if estimate is None and isinstance(wanted, str):
        # The reply names no focal term. The ledger's headline is the
        # term its spec calls the treatment, and the record says so.
        head = payload.get("coef_head")
        short = head.get(wanted) if isinstance(head, dict) else None
        if isinstance(table.get(wanted), dict):
            cell = table[wanted]
        elif obj is not None and _fitted_term(obj, wanted):
            cell = _fitted_term(obj, wanted)
        elif isinstance(short, (list, tuple)) and len(short) >= 2:
            cell = {"estimate": short[0], "std_error": short[1]}
    if estimate is None and isinstance(cell, dict) and wanted:
        term = wanted
        estimate = _num(cell.get("estimate"))
        std_error = _num(cell.get("std_error"))
        interval = _pair([cell.get("conf_low"), cell.get("conf_high")])
        if interval == [None, None]:
            interval = None
        p_value = _num(cell.get("p_value"))
        notes["headline_rule"] = "the spec's treatment term, read from coefficients"
    result: Dict[str, Any] = {"status": "ok"}
    estimand = payload.get("estimand")
    if not isinstance(estimand, str) and "headline_rule" in notes:
        estimand = f"coefficient on {term}"
    result["estimand"] = estimand if isinstance(estimand, str) else None
    result["term"] = term
    result["estimate"] = estimate
    result["std_error"] = std_error
    result["ci"] = interval
    alpha = _num(payload.get("alpha"))
    level = _num(report.get("level"))
    if level is None and alpha is not None and 0 < alpha < 1:
        level = 1 - alpha
    result["ci_level"] = level if level is not None and 0 < level < 1 else None
    method = conventional.get("ci_method") or report.get("ci_method")
    result["ci_method"] = method if isinstance(method, str) else None
    result["p_value"] = p_value if p_value is not None and 0 <= p_value <= 1 else None
    distribution = rule.get("distribution")
    if isinstance(cell, dict) and _num(cell.get("t_statistic")) is not None:
        result["statistic"] = {
            "name": distribution if distribution in ("t", "z") else "t",
            "value": _num(cell.get("t_statistic")),
        }
    inference: Dict[str, Any] = {}
    if isinstance(rule.get("vcov"), str):
        inference["vce"] = rule["vcov"][:200]
    if spec and (spec.get("vce") or {}).get("cluster"):
        inference["cluster"] = list(spec["vce"]["cluster"])
    if "df" in rule:
        inference["df"] = _num(rule.get("df"))
    if distribution is not None:
        inference["distribution"] = (
            distribution if distribution in ("t", "z") else "other"
        )
    if inference:
        inference["sided"] = "two"
        result["inference"] = inference
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, dict):
        scalars = [
            {"name": str(k), "value": v if not isinstance(v, float) else _num(v)}
            for k, v in diagnostics.items()
            if isinstance(v, (bool, int, float, str)) and len(str(v)) <= 200
        ]
        if scalars:
            result["diagnostics"] = scalars[:_MAX_DIAGNOSTICS]
    if report.get("status") in ("conventional", "adjusted", "caution", "refuse"):
        reporting: Dict[str, Any] = {"status": report["status"]}
        reporting["ci"] = _pair(report.get("ci"))
        how = report.get("ci_method")
        reporting["ci_method"] = how if isinstance(how, str) else None
        basis = report.get("basis")
        if isinstance(basis, list):
            reporting["basis"] = [str(b)[:_ERROR_MAX] for b in basis[:10]]
        result["reporting"] = reporting
        if report.get("refuse"):
            notes["report_refuse"] = str(report["refuse"])[:_ERROR_MAX]
    rows = _coefficients(table)
    if rows:
        result["coefficients"] = rows
    if estimate is None:
        notes["headline_note"] = str(
            payload.get("headline_note")
            or "the reply carries no single headline estimate"
        )[:_ERROR_MAX]
    return result, notes


def _error_result(kind: Any, message: Any, paths: List[str]) -> Dict[str, Any]:
    kind = str(kind or "error")
    text = _scrub(str(message or kind), paths).strip() or kind
    return {
        "status": "refused" if kind in _REFUSED_KINDS else "failed",
        "estimate": None,
        "error": {"kind": kind, "message": text[:_ERROR_MAX]},
    }


def _registry_result_class(function: str) -> Optional[str]:
    try:
        from ..registry import _REGISTRY
    except ImportError:  # pragma: no cover - same package
        return None
    spec = _REGISTRY.get(function)
    found = getattr(spec, "result_class", None)
    return found if isinstance(found, str) else None


def is_estimation_call(
    function: str, payload: Optional[Dict[str, Any]], obj: Any
) -> bool:
    """Whether a ``tools/call`` belongs in the ledger.

    A call to a hand-maintained estimator tool always does. Any other
    library function does when it returned a fitted result (an object
    with a headline ``estimate`` or a ``params`` table), or when it
    failed and the registry says it returns one of the two standard
    estimation result classes. Discovery, data, plotting, citation and
    ``*_from_result`` tools never do.
    """
    if function in _ESTIMATOR_TOOLS:
        return True
    if obj is not None:
        own = getattr(obj, "_ledger_estimation", None)
        if isinstance(own, bool):
            # A workflow object says itself whether it got as far as
            # estimating (sp.did_workflow(through="design") did not).
            return own
        return callable(getattr(obj, "inference_rule", None)) or (
            type(obj).__name__.endswith(("Result", "Results"))
            and (hasattr(obj, "estimate") or hasattr(obj, "params"))
        )
    if isinstance(payload, dict) and payload.get("error"):
        return _registry_result_class(function) in _ESTIMATION_RESULT_CLASSES
    return False


def _now() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return stamp[:-3] + "Z"


def record_from_call(
    name: str,
    arguments: Dict[str, Any],
    payload: Dict[str, Any],
    data_prov: Optional[Dict[str, Any]] = None,
    *,
    result_obj: Any = None,
    data_shape: Optional[Tuple[int, int]] = None,
    result_id: Optional[str] = None,
    meta_client: Any = None,
    duration_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """One ``estimate`` record from a ``tools/call``.

    ``payload`` is the tool's reply (or its error envelope) and
    ``result_obj`` the fitted object when the dispatcher handed one over.
    The record has no ``seq`` yet: :func:`append` assigns it.
    """
    from .. import __version__

    inner = arguments.get("arguments") if name == "call_function" else None
    function = str(arguments.get("function")) if name == "call_function" else name
    call_args = dict(inner) if isinstance(inner, dict) else dict(arguments)
    if name == "call_function":
        call_args = {
            **{
                k: v for k, v in arguments.items() if k not in ("function", "arguments")
            },
            **call_args,
        }
    paths = _paths_of(arguments, data_prov)
    refusal = getattr(result_obj, "_ledger_refusal", None)
    if isinstance(refusal, str) and not payload.get("error"):
        # A workflow that returned an object but declined to estimate.
        payload = {
            **payload,
            "error": refusal,
            "error_kind": "identification_failure",
        }
    failed = bool(payload.get("error"))
    statspai: Dict[str, Any] = {"tool": name}
    if name == "call_function":
        statspai["function"] = function

    spec, why = spec_from_arguments(function, call_args, payload)
    if why:
        statspai["spec_note"] = why[:200]

    had_data = data_shape is not None or data_prov is not None
    replay = payload.get("replay")
    if isinstance(replay, str) and replay:
        code = replay.split("  # data = ", 1)[0]
    else:
        code = _call_code(function, call_args, had_data)
    call: Dict[str, Any] = {
        "code": _scrub(code, paths),
        "language": "python",
        "entrypoint": f"sp.{function}",
    }
    seed = payload.get("seed_injected")
    seed = seed.get("value") if isinstance(seed, dict) else None
    for key in _SEED_ARGS:
        if seed is None:
            seed = call_args.get(key)
    if isinstance(seed, int) and not isinstance(seed, bool):
        call["seed"] = seed

    data, data_extra = _data_block(data_prov, data_shape, arguments)
    if data_extra:
        statspai["data"] = data_extra

    rule = {} if failed else _inference(result_obj)
    if rule.get("_error"):
        statspai["inference_rule_error"] = rule["_error"]
    if failed:
        result = _error_result(payload.get("error_kind"), payload.get("error"), paths)
        notes: Dict[str, Any] = {}
    else:
        result, notes = _ok_result(payload, spec, rule, result_obj)
    statspai.update(notes)

    sample: Dict[str, Any] = {"n_obs": None if failed else _int(payload.get("n_obs"))}
    groups = _int(rule.get("n_clusters"))
    clusters = (spec or {}).get("vce", {}).get("cluster") or []
    if groups is not None and len(clusters) == 1:
        sample["n_clusters"] = {clusters[0]: groups}
    elif groups is not None:
        statspai["n_clusters"] = groups
    sample["restrictions"] = []

    for key in ("method", "result_id"):
        if isinstance(payload.get(key), str):
            statspai[key] = payload[key]
    completeness = payload.get("replay_completeness")
    if isinstance(completeness, dict) and isinstance(completeness.get("level"), str):
        statspai["replay_level"] = completeness["level"]
    if isinstance(result_id, str):
        statspai["reads_result_id"] = result_id

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "estimate",
        "record_id": str(uuid.uuid4()),
        "timestamp": _now(),
        "actor": _actor(meta_client),
        "engine": {
            "name": "statspai",
            "version": str(__version__),
            "language": "python",
            "runtime": "Python " + sys.version.split()[0],
            "adapter": {"name": "statspai-mcp", "version": str(__version__)},
        },
        "call": call,
    }
    if spec is not None:
        record["spec"] = spec
        record["spec_key"] = spec_key(spec)
    record["data"] = data
    record["sample"] = sample
    record["result"] = result
    record["plan"] = None
    record["parent"] = None
    if duration_ms is not None and math.isfinite(duration_ms) and duration_ms >= 0:
        record["duration_ms"] = round(float(duration_ms), 3)
    record["ext"] = {"statspai": statspai}
    return record


# --------------------------------------------------------------------------
# Appending
# --------------------------------------------------------------------------


_WINDOWS = os.name == "nt"


class _Lock:
    """Exclusive lock file next to the ledger, so two writers cannot read
    the same last ``seq``. A lock older than 60 s is taken as abandoned.

    On Windows a lock file whose holder is deleting it answers "access
    denied" instead of "exists" until the deletion completes, so that error
    is retried for ``denied_grace`` seconds there. A directory the process
    may not write to gives the same error and is reported after that."""

    denied_grace = 2.0

    def __init__(self, path: str, timeout: float = 10.0) -> None:
        self.path, self.timeout = path + ".lock", timeout

    def __enter__(self) -> "_Lock":
        deadline = time.monotonic() + self.timeout
        denied_since: Optional[float] = None
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except PermissionError:
                now = time.monotonic()
                denied_since = now if denied_since is None else denied_since
                if not _WINDOWS or now - denied_since > self.denied_grace:
                    raise
            except FileExistsError:
                denied_since = None
                try:
                    if time.time() - os.path.getmtime(self.path) > 60:
                        os.unlink(self.path)
                        continue
                except OSError:
                    pass  # the holder released it between the two calls
            if time.monotonic() > deadline:
                raise LedgerError(f"could not lock {os.path.basename(self.path)}")
            time.sleep(0.02)

    def __exit__(self, *exc: Any) -> None:
        try:
            os.unlink(self.path)
        except OSError as err:
            print(
                f"statspai-mcp: specification ledger: lock file not removed: {err}",
                file=sys.stderr,
            )


def _count_lines(path: str) -> int:
    """Number of lines in the file. Refuses a file whose last line is
    torn, so a new record is never glued onto half of an old one."""
    if not os.path.exists(path):
        return 0
    lines, last = 0, b"\n"
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        raise LedgerError(
            f"{os.path.basename(path)} does not end with a newline; "
            "its last record may be torn"
        )
    return lines


def _dump(record: Dict[str, Any]) -> bytes:
    ordered = {k: record[k] for k in _FIELD_ORDER if k in record}
    ordered.update({k: record[k] for k in sorted(record) if k not in ordered})
    line = json.dumps(
        ordered, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return line.encode("utf-8") + b"\n"


def append(
    path: str,
    record: Dict[str, Any],
    fill: Optional[Callable[[Dict[str, Any], List[bytes]], None]] = None,
) -> Dict[str, Any]:
    """Append ``record`` to the ledger at ``path`` as one line.

    ``fill(record, lines)``, when given, completes the record from the
    lines already in the file. It runs under the lock, after ``seq`` is
    set, so what it reads is exactly what precedes the new line. Whatever
    it raises leaves the file untouched.

    ``seq`` is the line number, assigned under a lock file so that two
    processes writing the same ledger never share one. The line goes out
    in a single ``write`` on a descriptor opened with ``O_APPEND`` and is
    synced before the lock is released. Raises :class:`LedgerError` or
    ``OSError`` and writes nothing when the record is not serialisable or
    the file cannot be extended.
    """
    record = dict(record)
    with _Lock(path):
        record["seq"] = _count_lines(path) + 1
        if fill is not None:
            before = b""
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    before = fh.read()
            fill(record, before.split(b"\n")[:-1])
        try:
            line = _dump(record)
        except (TypeError, ValueError) as exc:
            raise LedgerError(f"record is not valid JSON: {exc}") from exc
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            written = os.write(fd, line)
            if written != len(line):
                raise LedgerError(
                    f"short write to {os.path.basename(path)}: "
                    f"{written} of {len(line)} bytes"
                )
            os.fsync(fd)
        finally:
            os.close(fd)
    return record


def record_call(
    name: str,
    arguments: Dict[str, Any],
    payload: Dict[str, Any],
    data_prov: Optional[Dict[str, Any]] = None,
    *,
    captured: Optional[List[Any]] = None,
    data_shape: Optional[Tuple[int, int]] = None,
    result_id: Optional[str] = None,
    meta_client: Any = None,
    duration_ms: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Write the record of one ``tools/call``, if it is an estimation call.

    Never raises. Returns ``None`` when the record was written or the
    call is not an estimation call. When the write fails it returns the
    degradation entry for the caller to put in the tool's reply, after
    :func:`statspai.workflow._degradation.record_degradation` has warned
    and one line has gone to stderr.
    """
    path = ledger_path()
    if path is None:
        return None
    try:
        function = str(arguments.get("function")) if name == "call_function" else name
        obj = captured[-1] if captured else None
        if not is_estimation_call(function, payload, obj):
            return None
        record = record_from_call(
            name,
            arguments,
            payload,
            data_prov,
            result_obj=obj,
            data_shape=data_shape,
            result_id=result_id,
            meta_client=meta_client,
            duration_ms=duration_ms,
        )
        from ._ledger_file import link

        append(path, record, fill=link(path))
        return None
    except Exception as exc:  # the ledger must never fail a tool call
        from ..workflow._degradation import record_degradation

        entry = record_degradation(
            None,
            section="specification ledger",
            exc=exc,
            detail=(
                f"this call was not recorded in {os.path.basename(path)} "
                f"(env {ENV_PATH}); the tool result is unaffected"
            ),
        )
        print(
            "statspai-mcp: specification ledger: record not written: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return entry


def seal_on_exit() -> Optional[Dict[str, Any]]:
    """Seal the ledger as the server shuts down, when asked to.

    With ``STATSPAI_LEDGER_SEAL_ON_EXIT=1`` one ``seal`` record is
    appended if this server session wrote at least one estimate record
    after the file's last seal. A worker process started for one isolated
    call never seals. Never raises: a seal that could not be written is
    reported on stderr. A server that is killed leaves no seal.
    """
    flag = (os.environ.get(ENV_SEAL_ON_EXIT) or "").strip().lower()
    path = ledger_path()
    if _IS_CHILD or path is None or flag not in ("1", "true", "yes", "on"):
        return None
    try:
        from ._ledger_file import read_lines, seal

        if not os.path.exists(path):
            return None
        mine = json.dumps({"session": _SESSION}, separators=(",", ":"))[1:-1]
        wrote = False
        for line in reversed(read_lines(path)):
            if b'"record_type":"seal"' in line:
                break
            if b'"record_type":"estimate"' in line and mine.encode() in line:
                wrote = True
                break
        if not wrote:
            return None
        return seal(path, note="server exit")
    except Exception as exc:  # shutting down: report, never raise
        from ..workflow._degradation import record_degradation

        record_degradation(
            None,
            section="specification ledger",
            exc=exc,
            detail=f"no seal written to {os.path.basename(path)} at server exit",
        )
        print(
            "statspai-mcp: specification ledger: seal on exit not written: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None
