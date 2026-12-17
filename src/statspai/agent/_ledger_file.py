"""Plans, seals and checks for a specification ledger file.

:mod:`statspai.agent._ledger` writes one ``estimate`` record per
estimation call. This module adds the two other record types of the
format and everything that reads a ledger back.

``plan`` record
    The SHA-256 of an analysis plan file, written before the estimates it
    governs. Every later ``estimate`` record that has a ``spec`` is then
    linked to that plan as ``primary``, ``declared_variation`` or
    ``deviation`` (:func:`link`).
``decision`` record
    What a study protocol decided at one step: the outcome of a ``gate``
    (a number against its declared threshold) or of a ``checkpoint`` (a
    person's answer, with who gave it). Kind ``run`` closes a run with the
    SHA-256 of its account, so that the seal after it covers that account
    too. Written by
    :func:`statspai.run_protocol` and :func:`statspai.approve_step`.
``seal`` record
    The SHA-256 of every byte before the seal line. A reader recomputes
    it from the file (:func:`verify`). A seal is evidence only against a
    copy of its digest kept where the author cannot change it.

The plan file is JSON, or YAML when PyYAML is installed. It needs a
``primary`` block with a ``spec``; ``variations`` (each a ``set`` of
replaced fields) and ``grid.axes`` (a Cartesian product) declare the
rest. A specification is identified by its key, so two calls that differ
only in spelling are one declared specification. A study protocol
(:func:`statspai.analysis_protocol`) and a preregistration that contains
one are plans too: they list the calls themselves under ``steps``, and the
specifications are derived from those calls (:func:`plan_from_steps`).

The MCP server finds the plan by the name in the last ``plan`` record,
in the ledger's own directory. A plan file that is missing there, or
whose bytes no longer hash to the registered digest, links nothing: the
record keeps ``plan: null`` and says why under ``ext.statspai``.

Standard library only, apart from the optional YAML reader.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import _ledger
from ._ledger import LedgerError
from ._ledger_spec import spec_key

#: The reason written on a deviation nobody explained.
NOT_STATED = "not stated"

RECORD_TYPES = ("estimate", "plan", "seal", "decision")
DECISION_KINDS = ("gate", "checkpoint", "run")
DECISION_OUTCOMES = (
    "pass",
    "caution",
    "stop",
    "approved",
    "rejected",
    "complete",
    "stopped",
)
ACTOR_TYPES = ("human", "agent", "script")
STATUSES = ("ok", "failed", "refused", "unsupported")
RELATIONS = ("primary", "declared_variation", "deviation")
HASH_STATUSES = ("sha256", "not_hashed")

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")
_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

_PLAN_MARK = b'"record_type":"plan"'

Declared = Dict[str, Tuple[str, Optional[str]]]


# --------------------------------------------------------------------------
# Plan files
# --------------------------------------------------------------------------


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_plan(plan_path: str) -> Dict[str, Any]:
    """Read an analysis plan. JSON always; YAML when PyYAML is installed."""
    with open(plan_path, "rb") as fh:
        raw = fh.read()
    name = os.path.basename(str(plan_path))
    try:
        plan = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise LedgerError(
                f"{name} is not JSON, and reading a YAML plan needs PyYAML "
                "(pip install pyyaml). Write the plan as JSON or install it."
            ) from exc
        try:
            plan = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise LedgerError(f"{name} is neither JSON nor YAML: {exc}") from exc
    steps = _steps_of(plan)
    if steps is not None:
        return plan_from_steps(steps, name)
    primary = plan.get("primary") if isinstance(plan, dict) else None
    if not isinstance(primary, dict) or not isinstance(primary.get("spec"), dict):
        hint = ""
        if isinstance(plan, dict) and "question" in plan:
            hint = (
                ". It is a preregistered question that does not say which call "
                "is the primary analysis; write it again with "
                "sp.preregister(question, path, protocol=sp.analysis_protocol(...))"
            )
        raise LedgerError(
            f"{name} is not an analysis plan: it has no 'primary' block with a "
            f"'spec' and no protocol 'steps'{hint}"
        )
    out: Dict[str, Any] = plan
    return out


def _steps_of(plan: Any) -> Optional[List[Any]]:
    """The ``steps`` of a study protocol, or of the one a preregistration
    file carries under ``protocol``."""
    if not isinstance(plan, dict):
        return None
    inner = plan.get("protocol")
    for block in (plan, inner):
        if isinstance(block, dict) and isinstance(block.get("steps"), list):
            found: List[Any] = block["steps"]
            return found
    return None


def step_spec(step: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The specification of one protocol step, as the recorder of its call
    will write it, or ``None`` and the reason there is none."""
    from ._ledger_spec import spec_from_arguments

    args = {
        k: v
        for k, v in (step.get("args") or {}).items()
        if not (isinstance(v, dict) and "step" in v)
    }
    spec, why = spec_from_arguments(str(step.get("call")), args)
    if spec is not None and step.get("sample"):
        spec["sample"] = sample_label(step["sample"])
    return spec, why


_OP_WORDS = {
    "==": "eq",
    "!=": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
}


def sample_label(conditions: List[Dict[str, Any]]) -> str:
    """Row restrictions as one token, e.g. ``year.le.2006,state.ne.6``."""
    parts = []
    for cond in conditions:
        value = cond.get("value")
        text = (
            "(" + ",".join(str(v) for v in value) + ")"
            if isinstance(value, (list, tuple))
            else str(value)
        )
        op = _OP_WORDS.get(str(cond.get("op")), str(cond.get("op")))
        parts.append(f"{cond.get('column')}.{op}.{text}")
    return re.sub(r"[\s|+;=]", "_", ",".join(sorted(parts)))


def plan_from_steps(steps: List[Any], name: str = "protocol") -> Dict[str, Any]:
    """The plan a protocol declares: its ``primary`` step is the primary
    specification and every other step that has one is a declared variation
    whose id is the step's."""
    primary = [s for s in steps if isinstance(s, dict) and s.get("role") == "primary"]
    if len(primary) != 1:
        raise LedgerError(
            f"{name} must have exactly one step with role 'primary', "
            f"found {len(primary)}"
        )
    spec, why = step_spec(primary[0])
    if spec is None:
        raise LedgerError(
            f"{name}: the primary step {primary[0].get('id')!r} cannot be written "
            f"as a specification ({why})"
        )
    blank: Dict[str, Any] = {
        "outcome_transform": None,
        "treatment": None,
        "treatment_transform": None,
        "controls": [],
        "fixed_effects": [],
        "instruments": [],
        "vce": None,
        "weights": None,
        "sample": None,
        "options": None,
    }
    variations = []
    for s in steps:
        if not isinstance(s, dict) or s is primary[0]:
            continue
        other, _ = step_spec(s)
        if other is not None:
            variations.append({"id": s.get("id"), "set": {**blank, **other}})
    return {
        "primary": {"id": primary[0].get("id"), "spec": spec},
        "variations": variations,
    }


def _key(spec: Dict[str, Any], where: str) -> str:
    try:
        return spec_key(spec)
    except (KeyError, TypeError, AttributeError) as exc:
        raise LedgerError(
            f"{where}: not a specification ({type(exc).__name__}: {exc}); "
            "'estimator' and 'outcome' are required"
        ) from exc


def declared_keys(plan: Dict[str, Any]) -> Declared:
    """Map each declared specification key to its relation and id.

    The primary specification maps to ``("primary", None)``. Each entry
    of ``variations`` is the primary specification with the fields in
    its ``set`` replaced. ``grid.axes`` declares the full Cartesian
    product of its levels. A key declared twice keeps its first relation.
    """
    base = plan["primary"]["spec"]
    out: Declared = {_key(base, "primary.spec"): ("primary", None)}
    for i, var in enumerate(plan.get("variations") or []):
        if not isinstance(var, dict) or not isinstance(var.get("set"), dict):
            raise LedgerError(f"variations[{i}] needs an 'id' and a 'set' object")
        spec = copy.deepcopy(base)
        spec.update(copy.deepcopy(var["set"]))
        vid = None if var.get("id") is None else str(var["id"])
        out.setdefault(_key(spec, f"variations[{i}]"), ("declared_variation", vid))
    grid = plan.get("grid") or {}
    axes = grid.get("axes") or {}
    names = sorted(axes)
    if names:
        gid = str(grid.get("id") or "grid")
        for combo in itertools.product(*(axes[n] for n in names)):
            spec = copy.deepcopy(base)
            spec.update({n: copy.deepcopy(v) for n, v in zip(names, combo)})
            out.setdefault(_key(spec, "grid"), ("declared_variation", gid))
    return out


def classify(spec: Dict[str, Any], declared: Declared) -> Dict[str, Any]:
    """``relation`` and ``variation_id`` of ``spec`` under a declared set."""
    relation, vid = declared.get(_key(spec, "spec"), ("deviation", None))
    return {"relation": relation, "variation_id": vid}


def _relation(
    spec: Dict[str, Any], declared: Declared
) -> Optional[Tuple[str, Optional[str]]]:
    """As :func:`classify`, or ``None`` for a spec that has no key (the
    record check reports that one)."""
    try:
        out = classify(spec, declared)
    except LedgerError:
        return None
    return out["relation"], out["variation_id"]


# --------------------------------------------------------------------------
# Record checks
# --------------------------------------------------------------------------


def _need(obj: Any, fields: Tuple[str, ...], where: str, errs: List[str]) -> None:
    if not isinstance(obj, dict):
        errs.append(f"{where}: not an object")
        return
    for name in fields:
        if name not in obj:
            errs.append(f"{where}: missing '{name}'")


def _check_estimate(rec: Dict[str, Any], errs: List[str]) -> None:
    _need(
        rec,
        ("actor", "engine", "call", "data", "sample", "result", "plan", "parent"),
        "estimate",
        errs,
    )
    if errs:
        return
    _need(rec["engine"], ("name", "version"), "engine", errs)
    _need(rec["call"], ("code", "language"), "call", errs)
    data = rec["data"] if isinstance(rec["data"], dict) else {}
    _need(rec["data"], ("sha256", "hash_status", "source_type", "n_rows"), "data", errs)
    if data.get("hash_status") not in HASH_STATUSES:
        errs.append(f"data.hash_status must be one of {HASH_STATUSES}")
    hashed = data.get("hash_status") == "sha256"
    if hashed != bool(_SHA256.match(str(data.get("sha256")))):
        errs.append(
            "data.sha256 must be a 64-hex digest exactly when hash_status is 'sha256'"
        )
    _need(rec["sample"], ("n_obs", "restrictions"), "sample", errs)
    res = rec["result"] if isinstance(rec["result"], dict) else {}
    _need(rec["result"], ("status",), "result", errs)
    status = res.get("status")
    if status not in STATUSES:
        errs.append(f"result.status must be one of {STATUSES}")
    elif status == "ok":
        est = res.get("estimate")
        if "estimate" not in res:
            errs.append("result.estimate is required when status is 'ok'")
        elif est is not None and (
            isinstance(est, bool) or not isinstance(est, (int, float))
        ):
            errs.append("result.estimate must be a number or null")
        ci = res.get("ci")
        if ci is not None and not (isinstance(ci, list) and len(ci) == 2):
            errs.append("result.ci must be [low, high] or null")
    else:
        if res.get("estimate") is not None:
            errs.append(f"result.estimate must be null when status is {status!r}")
        err = res.get("error")
        if not isinstance(err, dict) or not err.get("kind") or not err.get("message"):
            errs.append("result.error {kind, message} is required when not 'ok'")
    if "spec" in rec:
        try:
            want = spec_key(rec["spec"])
        except (KeyError, TypeError, AttributeError) as exc:
            errs.append(f"spec: {type(exc).__name__}: {exc}")
        else:
            if rec.get("spec_key") != want:
                errs.append(
                    f"spec_key {rec.get('spec_key')!r} does not match the spec "
                    f"(expected {want})"
                )
    elif "spec_key" in rec:
        errs.append("spec_key without spec")
    link = rec["plan"]
    if link is not None:
        _need(link, ("sha256", "relation"), "plan", errs)
        link = link if isinstance(link, dict) else {}
        if link.get("relation") not in RELATIONS:
            errs.append(f"plan.relation must be one of {RELATIONS}")
        if (
            link.get("relation") == "deviation"
            and not str(link.get("reason") or "").strip()
        ):
            errs.append(
                "plan.reason is required for a deviation; "
                f"write {NOT_STATED!r} when none was given"
            )
        if "spec" not in rec:
            errs.append("a record linked to a plan needs spec and spec_key")
    if rec["parent"] is not None and not _ID.match(str(rec["parent"])):
        errs.append("parent must be null or a record_id")


def check_record(rec: Any) -> List[str]:
    """Structural problems of one record. An empty list means none found."""
    if not isinstance(rec, dict):
        return ["record is not a JSON object"]
    errs: List[str] = []
    _need(
        rec,
        ("schema_version", "record_type", "seq", "record_id", "timestamp"),
        "record",
        errs,
    )
    if errs:
        return errs
    if not str(rec["schema_version"]).startswith("0."):
        errs.append(f"schema_version {rec['schema_version']!r} is not a 0.x draft")
    kind = rec["record_type"]
    if kind not in RECORD_TYPES:
        return errs + [f"record_type {kind!r} unknown"]
    seq = rec["seq"]
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        errs.append("seq must be an integer >= 1")
    if not _ID.match(str(rec["record_id"])):
        errs.append("record_id must be 8-64 characters of [A-Za-z0-9_-]")
    if not _TS.match(str(rec["timestamp"])):
        errs.append("timestamp must be UTC, e.g. 2026-11-03T09:00:00Z")
    if kind == "seal":
        seal_block = rec.get("seal")
        if not isinstance(seal_block, dict):
            return errs + ["seal: missing 'seal' object"]
        _need(
            seal_block,
            ("algorithm", "covers_lines", "covers_bytes", "digest"),
            "seal",
            errs,
        )
        if seal_block.get("algorithm") != "sha256" or not _SHA256.match(
            str(seal_block.get("digest"))
        ):
            errs.append("seal: algorithm must be sha256 with a 64-hex digest")
        return errs
    actor = rec.get("actor")
    if not isinstance(actor, dict) or actor.get("type") not in ACTOR_TYPES:
        errs.append(f"actor.type must be one of {ACTOR_TYPES}")
    if kind == "decision":
        block = rec.get("decision")
        if not isinstance(block, dict):
            return errs + ["decision: missing 'decision' object"]
        _need(block, ("step", "kind", "outcome"), "decision", errs)
        if block.get("kind") not in DECISION_KINDS:
            errs.append(f"decision.kind must be one of {DECISION_KINDS}")
        if block.get("outcome") not in DECISION_OUTCOMES:
            errs.append(f"decision.outcome must be one of {DECISION_OUTCOMES}")
        return errs
    if kind == "plan":
        pf = rec.get("plan_file")
        if not isinstance(pf, dict):
            return errs + ["plan: missing 'plan_file' object"]
        _need(
            pf,
            ("name", "sha256", "primary_spec_key", "n_declared", "supersedes"),
            "plan_file",
            errs,
        )
        if not _SHA256.match(str(pf.get("sha256"))):
            errs.append("plan_file.sha256 must be 64 hex characters")
        if pf.get("supersedes") is not None and not pf.get("reason"):
            errs.append("plan_file.reason is required when a plan supersedes another")
        return errs
    _check_estimate(rec, errs)
    return errs


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_lines(path: str) -> List[bytes]:
    """The file's lines without their newline. Refuses a torn last line."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw and not raw.endswith(b"\n"):
        raise LedgerError(
            f"{os.path.basename(path)} does not end with a newline; "
            "its last record may be torn"
        )
    return raw.split(b"\n")[:-1] if raw else []


def read(path: str) -> List[Dict[str, Any]]:
    """Every record of the ledger, in file order."""
    if not os.path.exists(path):
        raise LedgerError(f"no ledger file at {os.path.basename(str(path))}")
    out = []
    for i, line in enumerate(read_lines(path), 1):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise LedgerError(f"line {i} is not JSON: {exc}") from exc
        if not isinstance(rec, dict):
            raise LedgerError(f"line {i} is not a JSON object")
        out.append(rec)
    return out


def _plan_in_force(lines: List[bytes]) -> Optional[Dict[str, Any]]:
    """``plan_file`` of the last plan record, parsing only plan lines."""
    for line in reversed(lines):
        if _PLAN_MARK not in line:
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(rec, dict) and rec.get("record_type") == "plan":
            pf = rec.get("plan_file")
            if isinstance(pf, dict):
                return pf
    return None


# --------------------------------------------------------------------------
# Writing plan and seal records
# --------------------------------------------------------------------------


def _human_actor(actor: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if actor is None:
        return {"type": "human", "id": "analyst"}
    if not isinstance(actor, dict) or actor.get("type") not in ACTOR_TYPES:
        raise LedgerError(f"actor must be a dict whose 'type' is one of {ACTOR_TYPES}")
    return dict(actor)


def _header(kind: str) -> Dict[str, Any]:
    import uuid

    return {
        "schema_version": _ledger.SCHEMA_VERSION,
        "record_type": kind,
        "record_id": str(uuid.uuid4()),
        "timestamp": _ledger._now(),
    }


def register_plan(
    path: str,
    plan_path: str,
    *,
    reason: Optional[str] = None,
    actor: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a ``plan`` record with the SHA-256 of the plan file's bytes.

    A second registration supersedes the first and needs ``reason``.
    Registering the plan already in force is refused, since it would add
    a record that says nothing.
    """
    plan = load_plan(plan_path)
    declared = declared_keys(plan)
    sha = file_sha256(plan_path)
    record = _header("plan")
    record["actor"] = _human_actor(actor)

    def fill(rec: Dict[str, Any], lines: List[bytes]) -> None:
        prev = _plan_in_force(lines)
        if prev is not None and prev.get("sha256") == sha:
            raise LedgerError(
                f"{os.path.basename(str(plan_path))} is already the plan in force"
            )
        if prev is not None and not str(reason or "").strip():
            raise LedgerError(
                "the ledger already has a plan; registering another one "
                "supersedes it and needs reason="
            )
        rec["plan_file"] = {
            "name": os.path.basename(str(plan_path)),
            "sha256": sha,
            "primary_spec_key": spec_key(plan["primary"]["spec"]),
            "n_declared": len(declared),
            "supersedes": None if prev is None else prev.get("sha256"),
            "reason": None if prev is None else str(reason).strip(),
        }

    return _ledger.append(path, record, fill=fill)


def decide(
    path: str,
    decision: Dict[str, Any],
    *,
    actor: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a ``decision`` record, tied to the plan in force."""
    record = _header("decision")
    record["actor"] = _human_actor(actor)
    record["decision"] = dict(decision)

    def fill(rec: Dict[str, Any], lines: List[bytes]) -> None:
        pf = _plan_in_force(lines)
        if pf is not None:
            rec["decision"]["plan_sha256"] = pf.get("sha256")
        problems = check_record(rec)
        if problems:
            raise LedgerError("; ".join(problems))

    return _ledger.append(path, record, fill=fill)


def seal(path: str, note: Optional[str] = None) -> Dict[str, Any]:
    """Append a ``seal`` record: the SHA-256 of every byte before it."""
    if not os.path.exists(path):
        raise LedgerError(
            f"no ledger file at {os.path.basename(str(path))}; nothing to seal"
        )

    def fill(rec: Dict[str, Any], lines: List[bytes]) -> None:
        if not lines:
            raise LedgerError("the ledger is empty; nothing to seal")
        body = b"".join(line + b"\n" for line in lines)
        rec["seal"] = {
            "algorithm": "sha256",
            "covers_lines": len(lines),
            "covers_bytes": len(body),
            "digest": hashlib.sha256(body).hexdigest(),
        }
        if note:
            rec["seal"]["note"] = str(note)

    return _ledger.append(path, _header("seal"), fill=fill)


# --------------------------------------------------------------------------
# Linking an estimate record to the plan in force
# --------------------------------------------------------------------------

_DECLARED_CACHE: Dict[Tuple[str, str], Declared] = {}


def _declared_for(plan_path: str, sha: str) -> Declared:
    cached = _DECLARED_CACHE.get((plan_path, sha))
    if cached is None:
        cached = declared_keys(load_plan(plan_path))
        _DECLARED_CACHE.clear()
        _DECLARED_CACHE[(plan_path, sha)] = cached
    return cached


def _note(rec: Dict[str, Any], key: str, text: str) -> None:
    ext = rec.setdefault("ext", {})
    ext.setdefault("statspai", {})[key] = text[:200]


def _parent_of(rec: Dict[str, Any], lines: List[bytes]) -> Optional[str]:
    """The record that produced the result this call read, if any."""
    reads = ((rec.get("ext") or {}).get("statspai") or {}).get("reads_result_id")
    if not isinstance(reads, str) or not reads:
        return None
    mark = json.dumps(reads, ensure_ascii=False).encode("utf-8")
    for line in reversed(lines):
        if mark not in line:
            continue
        try:
            old = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        made = ((old.get("ext") or {}).get("statspai") or {}).get("result_id")
        if made == reads and isinstance(old.get("record_id"), str):
            return str(old["record_id"])
    return None


def _unlike_step(rec: Dict[str, Any], lines: List[bytes], sha: str) -> Optional[str]:
    """Why a call with a declared specification is still not the declared
    analysis: a protocol step with that specification has already run and
    this call did not reproduce it. A specification names columns and
    options, so the same call on a subset of the rows has the same one."""
    if _step_of(rec) is not None or rec["result"].get("status") != "ok":
        return None
    key = str(rec.get("spec_key")).encode()
    found = None
    for line in lines:
        if key not in line:
            continue
        try:
            old = json.loads(line)
        except ValueError:
            continue
        if (
            _step_of(old) is None
            or old.get("spec_key") != rec.get("spec_key")
            or (old.get("plan") or {}).get("sha256") != sha
            or (old.get("result") or {}).get("status") != "ok"
        ):
            continue
        gaps = []
        rows = [(r.get("data") or {}).get("n_rows") for r in (old, rec)]
        if None not in rows and rows[0] != rows[1]:
            gaps.append(f"{rows[1]} rows instead of {rows[0]}")
        for field in ("estimate", "std_error"):
            a, b = (r["result"].get(field) for r in (old, rec))
            if None not in (a, b) and not math.isclose(a, b, rel_tol=1e-8):
                gaps.append(f"another {field}")
        if not gaps:
            return None
        found = f"written like step {_step_of(old)!r}, but with " + ", ".join(gaps)
    return found


def _step_of(rec: Dict[str, Any]) -> Optional[str]:
    step = ((rec.get("ext") or {}).get("statspai") or {}).get("step")
    return None if step is None else str(step)


def link(
    path: str, reason: Optional[str] = None
) -> Callable[[Dict[str, Any], List[bytes]], None]:
    """Completion step for an ``estimate`` record about to be appended.

    ``reason`` is written on the record if it turns out to be a deviation.

    Sets ``parent`` when the call read a result an earlier record
    produced, and ``plan`` when a plan is in force and its file can be
    read. Runs under the ledger's lock, so the plan in force is the one
    registered before this line.
    """
    folder = os.path.dirname(os.path.abspath(path))

    def fill(rec: Dict[str, Any], lines: List[bytes]) -> None:
        if rec.get("parent") is None:
            rec["parent"] = _parent_of(rec, lines)
        pf = _plan_in_force(lines)
        if pf is None:
            return
        if "spec" not in rec:
            _note(rec, "plan_note", "no spec for this call, so no relation to the plan")
            return
        name, sha = str(pf.get("name") or ""), str(pf.get("sha256") or "")
        plan_path = os.path.join(folder, os.path.basename(name))
        if not name or not os.path.isfile(plan_path):
            _note(rec, "plan_note", "registered plan file not found beside the ledger")
            return
        if file_sha256(plan_path) != sha:
            _note(rec, "plan_note", "plan file changed since it was registered")
            return
        try:
            relation = classify(rec["spec"], _declared_for(plan_path, sha))
        except LedgerError as exc:
            _note(rec, "plan_note", f"plan not usable: {exc}")
            return
        if relation["relation"] != "deviation":
            unlike = _unlike_step(rec, lines, sha)
            if unlike:
                _note(rec, "plan_note", unlike)
                relation = {"relation": "deviation", "variation_id": None}
        rec["plan"] = {"sha256": sha, **relation}
        if relation["relation"] == "deviation":
            rec["plan"]["reason"] = str(reason or "").strip() or NOT_STATED

    return fill


# --------------------------------------------------------------------------
# Verify and summarise
# --------------------------------------------------------------------------

_READS = (
    "ok=true means the file is well formed and every seal matches the bytes "
    "before it. It does not show that no estimation happened outside the "
    "ledger, that the recorded numbers are what the engine produced, or that "
    "the design identifies anything. A seal is evidence only against a copy "
    "of its digest kept where the author cannot change it."
)


def verify(path: str, plan_path: Optional[str] = None) -> Dict[str, Any]:
    """Check a ledger file and report its conformance level.

    With ``plan_path`` the plan file is hashed and each linked record's
    relation is recomputed from it.
    """
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    base = {"path": os.path.basename(str(path)), "reads": _READS}
    try:
        if not os.path.exists(path):
            raise LedgerError("no such file")
        lines = read_lines(path)
    except (LedgerError, OSError) as exc:
        add("file:readable", False, str(exc))
        return {"ok": False, "level": 0, "n_records": 0, "checks": checks, **base}

    recs: List[Any] = []
    bad: List[str] = []
    for i, line in enumerate(lines, 1):
        try:
            if not line.strip():
                raise ValueError("blank line")
            recs.append(json.loads(line.decode("utf-8")))
        except (ValueError, UnicodeDecodeError) as exc:
            bad.append(f"line {i}: {exc}")
            recs.append(None)
    add("lines:json", not bad, "; ".join(bad[:5]) or f"{len(lines)} lines parse")

    declared: Optional[Declared] = None
    plan_sha = ""
    if plan_path is not None:
        try:
            declared = declared_keys(load_plan(plan_path))
            plan_sha = file_sha256(plan_path)
        except (LedgerError, OSError) as exc:
            add("plan:readable", False, f"{type(exc).__name__}: {exc}")

    errs: List[str] = []
    seen: Dict[Any, int] = {}
    plans: List[Any] = []
    seal_fail: List[str] = []
    link_err: List[str] = []
    relation_err: List[str] = []
    offset = sealed_through = n_seals = n_est = n_linked = n_hashed = n_ok = 0
    last_digest: Optional[str] = None
    running = hashlib.sha256()
    for i, (line, rec) in enumerate(zip(lines, recs), 1):
        if isinstance(rec, dict):
            errs.extend(f"line {i}: {e}" for e in check_record(rec))
            if rec.get("seq") != i:
                errs.append(f"line {i}: seq is {rec.get('seq')}")
            rid = rec.get("record_id")
            if rid in seen:
                errs.append(f"line {i}: record_id repeats line {seen[rid]}")
            seen.setdefault(rid, i)
            kind = rec.get("record_type")
            if kind == "plan" and isinstance(rec.get("plan_file"), dict):
                plans.append(rec["plan_file"].get("sha256"))
            elif kind == "seal" and isinstance(rec.get("seal"), dict):
                n_seals += 1
                block = rec["seal"]
                if (
                    block.get("covers_lines") == i - 1
                    and block.get("covers_bytes") == offset
                    and block.get("digest") == running.hexdigest()
                ):
                    sealed_through = i
                    last_digest = str(block.get("digest"))
                else:
                    seal_fail.append(
                        f"seal at line {i} does not match the {i - 1} lines before it"
                    )
            elif kind == "estimate":
                n_est += 1
                par = rec.get("parent")
                if par is not None and seen.get(par, i) >= i:
                    errs.append(f"line {i}: parent {par} is not an earlier record")
                if (rec.get("result") or {}).get("status") == "ok":
                    n_ok += 1
                    if (rec.get("data") or {}).get("hash_status") == "sha256":
                        n_hashed += 1
                plink = rec.get("plan")
                if isinstance(plink, dict):
                    n_linked += 1
                    if not plans or plink.get("sha256") != plans[-1]:
                        link_err.append(
                            f"line {i}: plan.sha256 is not the plan in force"
                        )
                    if (
                        declared is not None
                        and isinstance(rec.get("spec"), dict)
                        and plink.get("sha256") == plan_sha
                    ):
                        got = (plink.get("relation"), plink.get("variation_id"))
                        want = _relation(rec["spec"], declared)
                        # a writer may be stricter than the plan when it
                        # says why (see _unlike_step), never looser
                        stricter = got[0] == "deviation" and bool(
                            ((rec.get("ext") or {}).get("statspai") or {}).get(
                                "plan_note"
                            )
                        )
                        if want is not None and got != want and not stricter:
                            relation_err.append(
                                f"line {i}: recorded {got[0]}, plan implies {want[0]}"
                            )
        elif rec is not None:
            errs.append(f"line {i}: record is not a JSON object")
        running.update(line + b"\n")
        offset += len(line) + 1

    add(
        "records:well_formed",
        not errs,
        "; ".join(errs[:8])
        or "every record has the required fields and seq equals its line number",
    )
    add(
        "plan:linkage",
        not link_err,
        "; ".join(link_err[:5])
        or f"{n_linked} of {n_est} estimate records link to a registered plan",
    )
    if declared is not None:
        same = bool(plans) and plans[-1] == plan_sha
        add(
            "plan:file_hash",
            same,
            (
                "plan file matches the last registered plan"
                if same
                else "plan file differs from the last registered plan"
            ),
        )
        add(
            "plan:relations",
            not relation_err,
            "; ".join(relation_err[:5]) or "recorded relations match the plan",
        )
    add(
        "seals:digests",
        not seal_fail,
        "; ".join(seal_fail[:5])
        or f"{n_seals} seal(s) match; sealed through line {sealed_through} "
        f"of {len(lines)}",
    )

    ok = all(c["ok"] for c in checks)
    level = 0
    if ok and lines:
        level = 1
        if n_est and n_linked == n_est and plans:
            level = 2
            if n_seals and sealed_through == len(lines) and n_hashed == n_ok:
                level = 3
    return {
        "ok": ok,
        "level": level,
        "n_records": len(lines),
        "n_estimates": n_est,
        "n_seals": n_seals,
        "sealed_through": sealed_through,
        "unsealed_records": len(lines) - sealed_through,
        "last_seal_digest": last_digest,
        "n_failed": sum(not c["ok"] for c in checks),
        "checks": checks,
        **base,
    }


def summarise(path: str) -> Dict[str, Any]:
    """Counts by relation to the plan, status, engine and actor."""
    recs = [r for r in read(path) if r.get("record_type") == "estimate"]

    def count(fn: Callable[[Dict[str, Any]], Any]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in recs:
            key = str(fn(r))
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    def relation(r: Dict[str, Any]) -> str:
        return str((r.get("plan") or {}).get("relation") or "no_plan")

    def status(r: Dict[str, Any]) -> Any:
        return (r.get("result") or {}).get("status")

    deviations = [r for r in recs if relation(r) == "deviation"]
    keys: Dict[str, int] = {}
    for r in recs:
        if isinstance(r.get("spec_key"), str):
            keys[r["spec_key"]] = keys.get(r["spec_key"], 0) + 1
    return {
        "n_estimates": len(recs),
        "by_relation": count(relation),
        "by_status": count(status),
        "by_engine": count(lambda r: (r.get("engine") or {}).get("name")),
        "by_actor": count(lambda r: (r.get("actor") or {}).get("type")),
        "n_distinct_spec_keys": len(keys),
        "n_repeated_spec_keys": sum(1 for n in keys.values() if n > 1),
        "n_without_spec": sum(1 for r in recs if "spec" not in r),
        "deviations": [
            {
                "seq": r.get("seq"),
                "spec_key": r.get("spec_key"),
                "reason": r["plan"].get("reason"),
            }
            for r in deviations
        ],
        "n_unexplained_deviations": sum(
            1
            for r in deviations
            if str(r["plan"].get("reason") or "").strip().lower() == NOT_STATED
        ),
        "n_without_headline": sum(
            1
            for r in recs
            if status(r) == "ok" and (r.get("result") or {}).get("estimate") is None
        ),
    }
