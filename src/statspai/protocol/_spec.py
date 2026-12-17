"""What a study protocol file says, and whether it says it correctly.

A protocol is one file that is at once the analysis plan, the procedure
and the decision rules of a study. It is JSON or YAML, meant to be read
and edited by a person, and it contains calls, not code: each step names
a public ``sp`` function and its arguments.

.. code-block:: yaml

    format: statspai.protocol/1
    title: Minimum wage and teen employment
    design: did
    question: {outcome: lemp, treatment: first_treat, estimand: ATT}
    data: {file: panel.csv, sha256: "..."}
    steps:
      - id: main
        role: primary
        call: callaway_santanna
        args: {y: lemp, g: first_treat, t: year, i: countyreal}
        sample: [{column: year, op: ">=", value: 2003}]
        checkpoint: Is the never-treated group a credible comparison?
        gate:
          - {metric: pretrend_test.pvalue, op: ">=", value: 0.05,
             on_fail: caution, because: conventional 5% level}

``role`` is ``primary`` for exactly one step and ``variation`` or
``diagnostic`` for the others. A ``gate`` compares one number of the
step's result with a threshold; ``because`` is required, so a threshold
without a reason cannot be written down. ``on_fail`` is ``stop`` or
``caution``. A ``checkpoint`` is a question a person answers before the
step runs. An argument may be the result of an earlier step,
``{step: main}`` or ``{step: main, attr: event_study_result}``.

Nothing in the file is executed. Functions come from an allow-list of
modules (no file, output, agent or translation functions) and row
restrictions are column-operator-value triples, so a protocol received
from someone else can be run without reading it as code.
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Callable, Dict, List, Tuple

from ..exceptions import MethodIncompatibility, MissingDependencyError

FORMAT = "statspai.protocol/1"
ROLES = ("primary", "variation", "diagnostic")
ON_FAIL = ("stop", "caution")
OPS = ("==", "!=", "<", "<=", ">", ">=", "in", "not_in")
LEDGER_NAME = "specification-history.jsonl"

_TOP_KEYS = ("format", "title", "design", "question", "data", "steps", "notes")
_STEP_KEYS = ("id", "role", "call", "args", "sample", "gate", "checkpoint", "note")
_GATE_KEYS = ("metric", "op", "value", "on_fail", "because")
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")

#: A step may call functions of these packages. Everything else (file
#: output, agents, translators, datasets, this module) is refused.
_REFUSED_MODULES = (
    "statspai.agent",
    "statspai.cli",
    "statspai.compat",
    "statspai.datasets",
    "statspai.help",
    "statspai.ledger",
    "statspai.output",
    "statspai.plots",
    "statspai.protocol",
    "statspai.question",
    "statspai.registry",
    "statspai.replay",
    "statspai.smart",
    "statspai.stata",
    "statspai.utils",
    "statspai.workflow",
)
#: Argument names that make a library function write or read a file.
_FILE_ARGS = re.compile(r"(^|_)(path|file|filename|filepath|save|output|out|dir)(_|$)")


def _error(message: str, hint: str, **diagnostics: Any) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"study protocol: {message}", recovery_hint=hint, diagnostics=diagnostics
    )


def resolve_function(name: Any) -> Callable[..., Any]:
    """The public function a step names, if a protocol may call it."""
    import statspai as sp

    text = str(name)
    text = text[3:] if text.startswith("sp.") else text
    fn = getattr(sp, text, None) if not text.startswith("_") else None
    if fn is None or not callable(fn) or isinstance(fn, type):
        raise _error(
            f"there is no function sp.{text}.",
            "sp.search_functions('...') finds functions by topic.",
            call=str(name),
        )
    module = str(getattr(fn, "__module__", ""))
    if not module.startswith("statspai.") or any(
        module == m or module.startswith(m + ".") or module.startswith(m + "_")
        for m in _REFUSED_MODULES
    ):
        raise _error(
            f"sp.{text} is not an estimator or a diagnostic, so a step may not "
            "call it.",
            "Steps call estimators and tests. Make tables and files from the "
            "results after the run.",
            call=str(name),
            module=module,
        )
    out: Callable[..., Any] = fn
    return out


def is_reference(value: Any) -> bool:
    return isinstance(value, dict) and "step" in value


def _plain(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _plain(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise _error(f"{where} has a key that is not text.", "Quote the key.")
            _plain(item, where)
        return
    raise _error(
        f"{where} is a {type(value).__name__}; a protocol holds numbers, text, "
        "lists and mappings.",
        "Name a column of the data instead of passing an array.",
    )


def _unknown(given: Any, allowed: Tuple[str, ...], where: str) -> None:
    extra = sorted(set(given) - set(allowed))
    if extra:
        raise _error(
            f"{where} has unknown field(s) {', '.join(map(repr, extra))}.",
            f"Known fields: {', '.join(allowed)}.",
            unknown=extra,
        )


def _check_conditions(conditions: Any, where: str) -> None:
    if not isinstance(conditions, list) or not conditions:
        raise _error(
            f"{where}.sample must be a list of conditions.",
            'sample: [{column: year, op: ">=", value: 2003}]',
        )
    for cond in conditions:
        if not isinstance(cond, dict) or set(cond) != {"column", "op", "value"}:
            raise _error(
                f"{where}.sample: each condition has column, op and value.",
                'sample: [{column: year, op: ">=", value: 2003}]',
            )
        if cond["op"] not in OPS:
            raise _error(
                f"{where}.sample: unknown operator {cond['op']!r}.",
                f"Use one of {', '.join(OPS)}.",
            )
        _plain(cond["value"], f"{where}.sample")


def _check_gate(gate: Any, where: str) -> None:
    if not isinstance(gate, dict):
        raise _error(
            f"{where}.gate must be a list of mappings.",
            "gate: [{metric: ..., op: ..., value: ..., on_fail: ..., because: ...}]",
        )
    _unknown(gate, _GATE_KEYS, f"{where}.gate")
    for key in ("metric", "op", "value"):
        if key not in gate:
            raise _error(f"{where}.gate is missing {key!r}.", f"Add {key}.")
    if gate["op"] not in OPS:
        raise _error(
            f"{where}.gate: unknown operator {gate['op']!r}.",
            f"Use one of {', '.join(OPS)}.",
        )
    if gate.get("on_fail", "caution") not in ON_FAIL:
        raise _error(
            f"{where}.gate: on_fail must be 'stop' or 'caution', "
            f"got {gate.get('on_fail')!r}.",
            "stop ends the run; caution records it and goes on.",
        )
    if not str(gate.get("because") or "").strip():
        raise _error(
            f"{where}.gate states a threshold without a reason.",
            "Add because: <where the threshold comes from>.",
        )


def validate(raw: Any) -> Dict[str, Any]:
    """A normalised copy of a protocol, or an error that names the field."""
    if not isinstance(raw, dict):
        raise _error(
            f"expected a mapping, got {type(raw).__name__}.",
            "Start from sp.analysis_protocol('did', ...).",
        )
    out = copy.deepcopy(raw)
    _unknown(out, _TOP_KEYS, "the protocol")
    if out.get("format") != FORMAT:
        raise _error(
            f"format is {out.get('format')!r}, expected {FORMAT!r}.",
            f"Set format: {FORMAT}.",
        )
    steps = out.get("steps")
    if not isinstance(steps, list) or not steps:
        raise _error("there are no steps.", "Add at least a step with role: primary.")
    seen: List[str] = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise _error(f"steps[{i}] is not a mapping.", "Give it id, role, call.")
        sid = step.get("id")
        where = f"step {sid!r}" if sid else f"steps[{i}]"
        _unknown(step, _STEP_KEYS, where)
        if not isinstance(sid, str) or not _ID.match(sid):
            raise _error(
                f"{where} needs an id of letters, digits, - and _.", "id: main"
            )
        if sid in seen:
            raise _error(f"two steps are called {sid!r}.", "Step ids are unique.")
        if step.get("role") not in ROLES:
            raise _error(
                f"{where}: role is {step.get('role')!r}.",
                f"Use one of {', '.join(ROLES)}.",
            )
        resolve_function(step.get("call"))
        step["call"] = str(step["call"]).replace("sp.", "", 1)
        args = step.setdefault("args", {})
        if not isinstance(args, dict):
            raise _error(f"{where}: args must be a mapping.", "args: {y: lemp}")
        for key, value in args.items():
            if key == "data":
                raise _error(
                    f"{where} passes data=.",
                    "The run supplies the data. Use sample: to restrict rows.",
                )
            if _FILE_ARGS.search(str(key)):
                raise _error(
                    f"{where}: argument {key!r} names a file.",
                    "Steps do not read or write files.",
                )
            if is_reference(value):
                _unknown(value, ("step", "attr"), f"{where}.{key}")
                if value["step"] not in seen:
                    raise _error(
                        f"{where}.{key} refers to step {value['step']!r}, which "
                        "does not come before it.",
                        "Refer to the id of an earlier step.",
                    )
                if str(value.get("attr") or "").startswith("_"):
                    raise _error(f"{where}.{key}: private attribute.", "Use a public.")
                continue
            _plain(value, f"{where}.{key}")
        if step.get("sample") is not None:
            _check_conditions(step["sample"], where)
        gates = step.get("gate")
        if isinstance(gates, dict):
            gates = step["gate"] = [gates]
        if gates is not None and not isinstance(gates, list):
            raise _error(f"{where}.gate must be a list.", "gate: [{metric: ...}]")
        for gate in gates or []:
            _check_gate(gate, where)
            gate.setdefault("on_fail", "caution")
        if step.get("checkpoint") is not None and not isinstance(
            step["checkpoint"], str
        ):
            raise _error(
                f"{where}.checkpoint must be the question to answer.",
                "checkpoint: Is the comparison group credible?",
            )
        seen.append(sid)
    n_primary = sum(s["role"] == "primary" for s in steps)
    if n_primary != 1:
        raise _error(
            f"{n_primary} steps have role 'primary'.",
            "Exactly one step is the primary analysis. Decide which, before "
            "looking at the results.",
        )
    from ..agent._ledger_file import LedgerError, plan_from_steps

    try:
        plan_from_steps(steps, "this protocol")
    except LedgerError as exc:
        raise _error(
            str(exc), "Write the primary step with column names as text."
        ) from exc
    return out


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def _is_yaml(path: str) -> bool:
    return path.lower().endswith((".yaml", ".yml"))


def _yaml() -> Any:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        # Not a ValueError: a check that could not be made is not a failed one.
        raise MissingDependencyError.for_package(
            "yaml", pip_name="pyyaml", purpose="protocols written as YAML"
        ) from exc
    return yaml


def dumps(protocol: Dict[str, Any], path: str) -> str:
    """The text of a protocol in the format ``path`` asks for."""
    if _is_yaml(path):
        text: str = _yaml().safe_dump(
            protocol, sort_keys=False, allow_unicode=True, width=78
        )
        return text
    return json.dumps(protocol, indent=2, ensure_ascii=False) + "\n"


def read(path: str) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        text = fh.read().decode("utf-8")
    name = os.path.basename(path)
    if _is_yaml(path):
        yaml = _yaml()
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise _error(f"{name} is not valid YAML: {exc}", "Fix the line.") from exc
    else:
        try:
            raw = json.loads(text)
        except ValueError as exc:
            raise _error(f"{name} is not valid JSON: {exc}", "Fix the line.") from exc
    if isinstance(raw, dict) and isinstance(raw.get("protocol"), dict):
        raw = raw["protocol"]  # a preregistration that carries one
    return validate(raw)
