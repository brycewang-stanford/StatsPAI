"""The written account of a protocol run: plain text and Markdown."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

LIMITS = (
    "What this record shows: which calls were declared before they ran, every "
    "estimate made through this protocol's ledger, and whether the numbers come "
    "out again from the same data. What it does not show: analyses run outside "
    "the ledger, whether the data had been looked at before the protocol was "
    "written, who typed the name on a checkpoint, or whether the identifying "
    "assumption is true."
)

_MARK = {"pass": "PASS", "caution": "CAUTION", "stop": "STOP"}


def num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:.{digits}g}"


def interval(ci: Any) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "-"
    return f"[{num(ci[0])}, {num(ci[1])}]"


def late_changes(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Versions of the protocol registered when estimates already existed."""
    return [p for p in state.get("plan_history") or [] if p["estimates_before"]]


def change_text(change: Dict[str, Any]) -> str:
    return (
        f"protocol registered at ledger line {change['seq']}, when "
        f"{change['estimates_before']} estimate(s) had already been made; "
        f"reason: {change['reason'] or 'none given'}"
    )


def verdict(state: Dict[str, Any]) -> str:
    """``fail`` / ``caution`` / ``pass``, or ``waiting``."""
    if state["status"] == "waiting":
        return "waiting"
    if state["status"] == "stopped":
        return "fail"
    if late_changes(state):
        return "caution"
    for s in state["steps"]:
        if s["status"] != "done" or any(
            g["outcome"] != "pass" for g in s.get("gates") or []
        ):
            return "caution"
    return "pass"


def gate_text(gate: Dict[str, Any]) -> str:
    value = gate.get("note") or num(gate.get("value"))
    return (
        f"{gate['metric']} = {value} (rule: {gate['op']} {num(gate['threshold'])}; "
        f"{gate['because']})"
    )


def counts_text(counts: Dict[str, Any]) -> str:
    rel = counts["by_relation"]
    text = (
        f"{counts['n_estimates']} estimation call(s) in the ledger: "
        f"{rel.get('primary', 0)} primary, "
        f"{rel.get('declared_variation', 0)} declared variation(s), "
        f"{rel.get('deviation', 0)} not declared"
    )
    if rel.get("no_plan"):
        text += f", {rel['no_plan']} without a link to the plan"
    if counts["n_unexplained_deviations"]:
        text += f" ({counts['n_unexplained_deviations']} with no reason given)"
    return text + "."


def _steps_rows(state: Dict[str, Any]) -> List[List[str]]:
    rows = []
    for s in state["steps"]:
        h = s.get("headline") or {}
        worst = next(
            (
                _MARK[k]
                for k in ("stop", "caution")
                if any(g["outcome"] == k for g in s.get("gates") or [])
            ),
            "PASS" if s.get("gates") else "-",
        )
        rows.append(
            [
                s["id"],
                s["role"],
                s["call"],
                s["status"],
                num(h.get("estimate")),
                num(h.get("std_error")),
                interval(h.get("ci")),
                num(h.get("p_value")),
                worst,
            ]
        )
    return rows


def text(state: Dict[str, Any]) -> str:
    lines = [
        "Study protocol: " + (state.get("title") or state["protocol_file"]),
        f"status {state['status']}, verdict {verdict(state)}",
        "",
    ]
    head = ["step", "role", "call", "status", "estimate", "se", "95% CI", "p", "gate"]
    rows = [head] + _steps_rows(state)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows:
        lines.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    read = [s for s in state["steps"] if s.get("values")]
    if read:
        lines += [""] + [f"{s['id']}: {values_text(s['values'], 6)}" for s in read]
    notes: List[str] = []
    for s in state["steps"]:
        if s.get("status") == "waiting":
            notes.append(f"waiting at {s['id']}: {s['checkpoint']['question']}")
            notes.append(
                f"a person answers with: statspai protocol approve <folder> {s['id']} "
                "--by <name> --note <why>; then run it again"
            )
        if s.get("error"):
            notes.append(f"{s['id']}: {s['error']}")
        for g in s.get("gates") or []:
            if g["outcome"] != "pass":
                notes.append(f"{s['id']}: {g['outcome']}: {gate_text(g)}")
    notes += [change_text(c) for c in late_changes(state)]
    if notes:
        lines += [""] + [f"! {n}" for n in notes]
    lines += ["", counts_text(state["ledger"])]
    if state.get("seal_digest"):
        lines.append(f"seal {state['seal_digest']}")
    return "\n".join(lines)


def _primary(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return next((s for s in state["steps"] if s["role"] == "primary"), None)


def values_text(values: Dict[str, Any], most: int = 12) -> str:
    """A diagnostic's numbers in a line. ``x[0]`` and ``x[1]`` of one name
    are an interval."""
    parts: List[str] = []
    for key, value in values.items():
        stem, _, index = key.partition("[")
        if index == "0]" and f"{stem}[1]" in values and f"{stem}[2]" not in values:
            parts.append(f"{stem} = {interval([value, values[f'{stem}[1]']])}")
        elif index == "1]" and f"{stem}[0]" in values and f"{stem}[2]" not in values:
            continue
        else:
            parts.append(f"{key} = {num(value)}")
    more = len(parts) - most
    text = ", ".join(parts[:most])
    return text + (f", and {more} more in run.json" if more > 0 else "")


def _call_lines(step: Dict[str, Any]) -> List[str]:
    out = ["```python", step["code"], "```", ""]
    if step.get("sample"):
        out += ["Rows: " + " and ".join(step["sample"]) + ".", ""]
    return out


def _deviation_lines(deviations: List[Dict[str, Any]]) -> List[str]:
    """One bullet per reason given, with the ledger lines it covers."""
    by_reason: Dict[str, List[int]] = {}
    for d in deviations:
        by_reason.setdefault(str(d["reason"]), []).append(int(d["seq"]))
    out = []
    for reason, seqs in by_reason.items():
        spans: List[List[int]] = []
        for seq in sorted(seqs):
            if spans and seq == spans[-1][1] + 1:
                spans[-1][1] = seq
            else:
                spans.append([seq, seq])
        where = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)
        noun = "line" if len(seqs) == 1 else "lines"
        out.append(
            f"- {len(seqs)} not declared, ledger {noun} {where}; reason: {reason}"
        )
    return out


def markdown(state: Dict[str, Any]) -> str:
    question = state.get("question") or {}
    out = [f"# {state.get('title') or 'Study protocol run'}", ""]
    if question:
        out += [f"- **{k}**: {v}" for k, v in question.items() if v] + [""]
    main = _primary(state)
    head = (main or {}).get("headline")
    out += ["## Result", ""]
    if main and head and state["status"] == "complete":
        out += [
            f"The primary analysis of the protocol (step `{main['id']}`) gives "
            f"{num(head['estimate'])}, standard error "
            f"{num(head['std_error'])}, interval {interval(head['ci'])}, "
            f"p = {num(head['p_value'])}. Verdict of the protocol's own checks: "
            f"**{verdict(state)}**.",
            "",
            *_call_lines(main),
        ]
        late = late_changes(state)
        if late:
            out += [
                "**This was not fixed in advance.** The protocol was registered "
                f"when the ledger already held {late[-1]['estimates_before']} "
                "estimate(s).",
                "",
            ]
    else:
        out += [
            f"No result is reported: the run is **{state['status']}**.",
            "",
        ]
    out += [
        "## Steps",
        "",
        "| Step | Role | Call | Status | Estimate | SE | 95% CI | p | Checks |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    out += ["| " + " | ".join(r) + " |" for r in _steps_rows(state)]
    read = [s for s in state["steps"] if s.get("values")]
    if read:
        out += ["", "## Diagnostics", ""]
        out += [f"- `{s['id']}`: {values_text(s['values'])}" for s in read]
    gates = [(s["id"], g) for s in state["steps"] for g in s.get("gates") or []]
    if gates:
        out += ["", "## Checks", ""]
        out += [
            f"- **{_MARK[g['outcome']]}** `{sid}`: {gate_text(g)}" for sid, g in gates
        ]
    others = [s for s in state["steps"] if s is not main]
    if others:
        out += ["", "## Calls beside the primary one", ""]
        out += [
            f"- `{s['id']}`: `{s['code']}`"
            + (f", rows {' and '.join(s['sample'])}" if s.get("sample") else "")
            for s in others
        ]
    history = state.get("plan_history") or []
    if len(history) > 1 or late_changes(state):
        out += ["", "## Versions of the protocol", ""]
        out += [
            f"- ledger line {p['seq']}, {p['at']}, SHA-256 `{p['sha256'][:12]}`: "
            f"{p['reason'] or 'first version'}; {p['estimates_before']} estimate(s) "
            "already in the ledger"
            for p in history
        ]
    points = [s for s in state["steps"] if s.get("checkpoint")]
    if points:
        out += ["", "## Human checkpoints", ""]
        for s in points:
            c = s["checkpoint"]
            answer = (
                f"{c['outcome']} by {c['by']} at {c['at']}"
                + (f". {c['note']}" if c.get("note") else "")
                if c.get("outcome")
                else "not answered"
            )
            out.append(f"- `{s['id']}`: {c['question']} **{answer}**")
    trouble = [(s["id"], m) for s in state["steps"] for m in s.get("warnings") or []]
    trouble += [(s["id"], s["error"]) for s in state["steps"] if s.get("error")]
    if trouble:
        out += ["", "## Warnings and failures", ""]
        out += [f"- `{sid}`: {m}" for sid, m in trouble]
    counts = state["ledger"]
    out += ["", "## Everything that was estimated", "", counts_text(counts)]
    if counts["deviations"]:
        out.append("")
        out += _deviation_lines(counts["deviations"])
    data = state["data"]
    out += [
        "",
        "## Record",
        "",
        f"- protocol `{state['protocol_file']}`, SHA-256 `{state['plan_sha256']}`",
        f"- data `{data['file']}`, {data['n_rows']} rows, SHA-256 `{data['sha256']}`",
        f"- ledger `{state['ledger_file']}`, seal `{state.get('seal_digest')}`",
        f"- StatsPAI {state['statspai_version']}",
        "",
        "Check it with `statspai protocol verify <this folder>`.",
        "",
        LIMITS,
        "",
    ]
    return "\n".join(out)
