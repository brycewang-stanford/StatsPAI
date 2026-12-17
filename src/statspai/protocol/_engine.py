"""Running the steps of a study protocol and writing down what happened."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
import time
import warnings as _warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..agent import _ledger_file
from ..agent._ledger_script import LedgerRecording
from . import _gates
from ._spec import _error, is_reference, resolve_function

_MAX_VALUES = 60
#: Who wrote a line of the ledger when the caller does not say.
ENGINE_ACTOR = {"type": "script", "id": "protocol"}


def _number(value: Any) -> Optional[float]:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def values_of(result: Any) -> Dict[str, Any]:
    """The numbers of a diagnostic's result, flat, for the record and for
    comparing a rerun with it."""
    out: Dict[str, Any] = {}

    def put(name: str, value: Any) -> None:
        found = _number(value)
        if found is not None and len(out) < _MAX_VALUES:
            out[name] = found

    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, (tuple, list)) and len(value) <= 4:
                for i, item in enumerate(value):
                    put(f"{key}[{i}]", item)
            else:
                put(str(key), value)
    elif isinstance(result, pd.DataFrame):
        for i, row in enumerate(result.to_dict("records")):
            for key, value in row.items():
                put(f"{key}[{i}]", value)
    else:
        for key in ("estimate", "se", "statistic", "pvalue", "p_value"):
            try:
                put(key, getattr(result, key, None))
            except (TypeError, ValueError):
                continue
    return out


def _headline(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if record is None or record["result"].get("status") != "ok":
        return None
    res = record["result"]
    return {
        "estimand": res.get("estimand"),
        "term": res.get("term"),
        "estimate": res.get("estimate"),
        "std_error": res.get("std_error"),
        "ci": res.get("ci"),
        "p_value": res.get("p_value"),
        "n_obs": record["sample"].get("n_obs"),
    }


def call_step(
    step: Dict[str, Any],
    frame: pd.DataFrame,
    results: Dict[str, Any],
    ledger: str,
    provenance: Optional[Dict[str, Any]],
    actor: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run one step's call with ``ledger`` recording. Never raises for an
    error inside the estimator: the outcome says ``failed`` and why."""
    out: Dict[str, Any] = {
        "id": step["id"],
        "role": step["role"],
        "call": f"sp.{step['call']}",
    }
    recording = LedgerRecording(ledger, actor)
    recording.step = step["id"]
    table = frame
    started = time.monotonic()
    result: Any = None
    error: Optional[BaseException] = None
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        try:
            if step.get("sample"):
                table, text = _gates.restrict(frame, step["sample"])
                label = _ledger_file.sample_label(step["sample"])
                recording.restriction = (label, text)
                out["sample"] = text
            recording.data_provenance = provenance
            args = {}
            for key, value in step["args"].items():
                if is_reference(value):
                    value = (
                        results[value["step"]]
                        if "attr" not in value
                        else (_attribute(results[value["step"]], value["attr"]))
                    )
                args[key] = value
            fn = resolve_function(step["call"])
            if "data" in inspect.signature(fn).parameters:
                args["data"] = table
            with recording:
                import statspai as sp

                result = getattr(sp, step["call"])(**args)
        except Exception as exc:  # the outcome reports it; see run()
            error = exc
    out["seconds"] = round(time.monotonic() - started, 3)
    messages: List[str] = []
    for w in caught:
        text_w = " ".join(str(w.message).split())
        if issubclass(w.category, UserWarning) and text_w not in messages:
            messages.append(text_w)
    if messages:
        out["warnings"] = messages[:10]
    record = recording.last
    out["record"] = record
    if error is not None:
        out["status"] = "failed"
        message = " ".join(f"{type(error).__name__}: {error}".split())
        out["error"] = message[:500]
        out["_exception"] = error
        return out
    refused = record is not None and record["result"].get("status") != "ok"
    out["status"] = "refused" if refused else "done"
    if refused and record is not None:
        out["error"] = record["result"]["error"]["message"]
    head = _headline(record)
    if head is not None:
        out["headline"] = head
    values = values_of(result)
    if record is None and values:
        out["values"] = values
    results[step["id"]] = result
    out["gates"] = [_gates.evaluate(g, result) for g in step.get("gate") or []]
    return out


def _attribute(result: Any, path: str) -> Any:
    value = result
    for part in str(path).split("."):
        if part.startswith("_"):
            raise _error(f"{part!r} is private.", "Refer to a public attribute.")
        value = value[part] if isinstance(value, dict) else getattr(value, part)
    return value


# --------------------------------------------------------------------------
# The record in the ledger
# --------------------------------------------------------------------------


def plan_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in records if r.get("record_type") == "plan"]


def plan_history(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every version of the protocol, with the number of estimates the
    ledger already held when it was registered."""
    out = []
    seen = 0
    for r in records:
        if r.get("record_type") == "estimate":
            seen += 1
        elif r.get("record_type") == "plan":
            pf = r["plan_file"]
            out.append(
                {
                    "seq": r["seq"],
                    "at": r["timestamp"],
                    "sha256": pf["sha256"],
                    "reason": pf.get("reason"),
                    "estimates_before": seen,
                }
            )
    return out


def in_force(records: List[Dict[str, Any]], sha: str) -> List[Dict[str, Any]]:
    """The records written after the plan ``sha`` was last registered, or
    none when another plan is in force."""
    plans = plan_records(records)
    if not plans or plans[-1]["plan_file"]["sha256"] != sha:
        return []
    start = records.index(plans[-1])
    return records[start + 1 :]


def step_estimate(
    records: List[Dict[str, Any]], sid: str, data_sha: Optional[str]
) -> Optional[Dict[str, Any]]:
    """The first recorded estimate of step ``sid`` on this data. A call
    that broke is not one: it is tried again, and both lines stay."""
    for r in records:
        if r.get("record_type") != "estimate" or r["result"]["status"] == "failed":
            continue
        ext = (r.get("ext") or {}).get("statspai") or {}
        if ext.get("step") == sid and (r.get("data") or {}).get("sha256") == data_sha:
            return r
    return None


def step_decisions(
    records: List[Dict[str, Any]], sid: str, kind: str
) -> List[Dict[str, Any]]:
    return [
        r
        for r in records
        if r.get("record_type") == "decision"
        and r["decision"].get("step") == sid
        and r["decision"].get("kind") == kind
    ]


def close(a: Any, b: Any, rtol: float) -> bool:
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return x is None and y is None
    return math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12)


def differences(
    old: Optional[Dict[str, Any]], new: Optional[Dict[str, Any]], rtol: float
) -> List[str]:
    """Where two headlines differ, as text. Empty when they agree."""
    if old is None or new is None:
        return [] if old is None and new is None else ["only one of the two estimated"]
    out = []
    for key in ("estimate", "std_error", "p_value"):
        if not close(old.get(key), new.get(key), rtol):
            out.append(f"{key} {old.get(key)} vs {new.get(key)}")
    for side, (a, b) in enumerate(
        zip(old.get("ci") or [None, None], new.get("ci") or [None, None])
    ):
        if not close(a, b, rtol):
            out.append(f"ci[{side}] {a} vs {b}")
    if old.get("n_obs") != new.get("n_obs"):
        out.append(f"n_obs {old.get('n_obs')} vs {new.get('n_obs')}")
    return out


def execute(
    protocol: Dict[str, Any],
    frame: pd.DataFrame,
    *,
    ledger: str,
    plan_sha: str,
    provenance: Optional[Dict[str, Any]],
    actor: Optional[Dict[str, Any]],
    rtol: float = 1e-8,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Run the steps in order against a ledger whose plan is registered.

    A step already in the ledger under this plan and data is computed
    again without a new line and compared with the recorded numbers, so a
    run can be continued after a checkpoint, or repeated, without adding
    estimates to the count. Returns the run's status, the step outcomes
    and the live results.
    """
    from ..workflow._degradation import record_degradation

    results: Dict[str, Any] = {}
    outcomes: List[Dict[str, Any]] = []
    status = "complete"
    data_sha = (provenance or {}).get("sha256")
    for step in protocol["steps"]:
        base = declared(step)
        if status != "complete":
            outcomes.append({**base, "status": "not_run"})
            continue
        records = in_force(_ledger_file.read(ledger), plan_sha)
        if step.get("checkpoint"):
            answers = step_decisions(records, step["id"], "checkpoint")
            last = answers[-1]["decision"] if answers else None
            if last is None or last["outcome"] != "approved":
                status = "waiting" if last is None else "stopped"
                base["checkpoint"] = {"question": step["checkpoint"]}
                if last is not None:
                    base["checkpoint"].update(_answer(answers[-1]))
                outcomes.append(
                    {**base, "status": "waiting" if last is None else "rejected"}
                )
                continue
            base["checkpoint"] = {
                "question": step["checkpoint"],
                **_answer(answers[-1]),
            }
        earlier = step_estimate(records, step["id"], data_sha)
        with tempfile.TemporaryDirectory(prefix="statspai-protocol-") as scratch:
            target = ledger
            if earlier is not None:
                target = os.path.join(scratch, _SCRATCH)
            out = call_step(step, frame, results, target, provenance, actor)
        out = {**base, **out}
        record, exc = out.pop("record", None), out.pop("_exception", None)
        if earlier is not None:
            gap = differences(_headline(earlier), _headline(record), rtol)
            if gap:
                raise _error(
                    f"step {step['id']!r} gives other numbers than the ledger "
                    f"holds for the same protocol and data: {'; '.join(gap)}.",
                    "Something outside the protocol changed, usually the StatsPAI "
                    "version. sp.verify_protocol lists every difference; a new "
                    "folder starts a new record.",
                    step=step["id"],
                )
            record = earlier
            out["repeated"] = True
        if record is not None:
            out["record_id"] = record["record_id"]
            out["relation"] = (record.get("plan") or {}).get("relation")
        if exc is not None:
            record_degradation(
                None,
                section=f"protocol step {step['id']}",
                exc=exc,
                detail=f"step {step['id']!r} ({out['call']}) did not finish",
            )
        _write_gates(out, records, ledger, actor)
        outcomes.append(out)
        stopped = any(g["outcome"] == "stop" for g in out.get("gates") or [])
        lost = step["role"] == "primary" and out["status"] != "done"
        if stopped or lost:
            status = "stopped"
    return status, outcomes, results


_SCRATCH = "scratch.jsonl"


def declared(step: Dict[str, Any]) -> Dict[str, Any]:
    """What an outcome repeats from the protocol, so that the report can
    show the call and the check can compare it."""

    def shown(value: Any) -> str:
        if is_reference(value):
            tail = f".{value['attr']}" if "attr" in value else ""
            return f"<{value['step']}{tail}>"
        return repr(value)

    args = ", ".join(f"{k}={shown(v)}" for k, v in step["args"].items())
    return {
        "id": step["id"],
        "role": step["role"],
        "call": f"sp.{step['call']}",
        "code": f"sp.{step['call']}({args})",
    }


#: Fields of run.json that come from the ledger itself or follow from the
#: rest. They are compared with the ledger, not hashed.
_OUTSIDE_HASH = ("seal_digest", "ledger", "plan_history", "verdict")


def content_sha256(state: Dict[str, Any]) -> str:
    """SHA-256 of what run.json says, for the seal to cover."""
    core = {k: v for k, v in state.items() if k not in _OUTSIDE_HASH}
    text = json.dumps(core, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sealed_hash(records: List[Dict[str, Any]], key: str) -> Optional[str]:
    """``run_sha256`` or ``report_sha256`` as the closing seal covers it, or
    ``None`` when the ledger does not end with a closed run."""
    if len(records) < 2 or records[-1].get("record_type") != "seal":
        return None
    found: Optional[str] = (records[-2].get("decision") or {}).get(key)
    return found


def report_sha256(text: str, digest: Optional[str]) -> str:
    """SHA-256 of report.md for the seal to cover.

    The report names the seal, which does not exist yet when the hash is
    taken, so the hash is of the text with ``None`` in that place. Checking
    the stored hash, and not the text this version of the package would
    write, keeps an old study valid after the wording here has changed.
    """
    plain = text.replace(f"seal `{digest}`", "seal `None`") if digest else text
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def _answer(record: Dict[str, Any]) -> Dict[str, Any]:
    d = record["decision"]
    return {
        "outcome": d["outcome"],
        "by": (record.get("actor") or {}).get("id"),
        "note": d.get("note"),
        "at": record["timestamp"],
    }


def _write_gates(
    out: Dict[str, Any],
    records: List[Dict[str, Any]],
    ledger: str,
    actor: Optional[Dict[str, Any]],
) -> None:
    """One ``decision`` line per gate, once per plan."""
    known = {
        json.dumps(r["decision"].get("metric")) + str(r["decision"].get("op"))
        for r in step_decisions(records, out["id"], "gate")
    }
    for gate in out.get("gates") or []:
        if json.dumps(gate["metric"]) + str(gate["op"]) in known:
            continue
        _ledger_file.decide(
            ledger,
            {"step": out["id"], "kind": "gate", **gate},
            actor=actor or ENGINE_ACTOR,
        )


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")


__all__ = ["execute", "call_step", "differences", "values_of"]
