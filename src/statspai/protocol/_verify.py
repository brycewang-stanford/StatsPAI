"""``sp.verify_protocol``: check a study folder someone hands you."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional

from ..agent import _ledger_file
from . import _engine, _report
from ._spec import LEDGER_NAME, validate
from ._study import (
    REPORT_FILE,
    PathLike,
    find_protocol,
    load_protocol,
    read_table,
    recorded_data,
    recorded_state,
    sha256_of,
)

__all__ = ["ProtocolVerification", "verify_protocol"]


class ProtocolVerification(dict):
    """Outcome of :func:`verify_protocol` (a ``dict`` that prints itself).

    Keys: ``ok``, ``status`` (``'verified'``, ``'failed'`` or
    ``'not_rerun'``), ``checks``, ``counts`` and ``reads``.

    Examples
    --------
    >>> import statspai as sp
    >>> v = sp.ProtocolVerification(
    ...     {"status": "failed", "ok": False,
    ...      "checks": [{"check": "data", "ok": False, "detail": "hash differs"}]})
    >>> print(v.summary().splitlines()[0])
    Study protocol check: failed
    """

    __slots__ = ()

    def summary(self) -> str:
        lines = [f"Study protocol check: {self.get('status')}"]
        for c in self.get("checks") or []:
            mark = {True: "ok  ", False: "FAIL", None: "-   "}[c["ok"]]
            lines.append(f"  {mark} {c['check']}: {c['detail']}")
        if self.get("counts"):
            lines.append("  " + _report.counts_text(self["counts"]))
        if self.get("reads"):
            lines += ["", self["reads"]]
        return "\n".join(lines)

    __str__ = summary

    def __repr__(self) -> str:
        return self.summary()


def verify_protocol(
    folder: PathLike,
    data: Optional[PathLike] = None,
    *,
    digest: Optional[str] = None,
    rtol: float = 1e-8,
) -> ProtocolVerification:
    """Check a study folder: the record, the report and the numbers.

    Recomputes everything from the folder and the data. The protocol is
    the one registered before the estimates; the ledger is intact; the
    numbers in ``run.json`` and ``report.md`` are the ones in the ledger;
    the data file is the one that was used; and running the protocol again
    gives the same estimates and the same decisions. Nothing in the folder
    is changed.

    Parameters
    ----------
    folder : path
        The study folder.
    data : path, optional
        The data file, when it is not where the run found it.
    digest : str, optional
        A seal digest kept somewhere else (a registry, a commit message,
        an email to the editor). The check then also shows that the ledger
        up to that seal is the one the digest was taken from. Without it,
        a folder rewritten as a whole cannot be told from an original.
    rtol : float, default 1e-8
        Relative tolerance for each rerun number.

    Returns
    -------
    ProtocolVerification
        ``status`` is ``'verified'`` when every check passed,
        ``'not_rerun'`` when the record is sound but the data file is not
        available, and ``'failed'`` otherwise. ``ok`` is true only for
        ``'verified'``.

    Examples
    --------
    >>> import tempfile
    >>> import statspai as sp
    >>> df = sp.dgp_rct(n=200, seed=0)
    >>> p = sp.analysis_protocol("regression", y="y", treat="treatment")
    >>> folder = tempfile.mkdtemp()
    >>> run = sp.run_protocol(p, df, folder=folder)
    >>> check = sp.verify_protocol(folder, digest=run.digest)
    >>> check["ok"]
    True
    """
    home = os.path.abspath(os.fspath(folder))
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: Optional[bool], detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    def finish(counts: Optional[Dict[str, Any]] = None) -> ProtocolVerification:
        failed = any(c["ok"] is False for c in checks)
        skipped = any(c["ok"] is None for c in checks)
        status = "failed" if failed else "not_rerun" if skipped else "verified"
        return ProtocolVerification(
            {
                "status": status,
                "ok": status == "verified",
                "checks": checks,
                "counts": counts,
                "reads": _report.LIMITS,
            }
        )

    ledger = os.path.join(home, LEDGER_NAME)
    try:
        path = find_protocol(home)
        protocol = load_protocol(path).to_dict()
        state = recorded_state(home)
    except (ValueError, OSError) as exc:
        add("protocol", False, str(exc))
        return finish()
    if not state:
        add("run", False, "no run.json: the protocol has not been run here")
        return finish()

    found = _ledger_file.verify(ledger, path)
    broken = [c["detail"] for c in found["checks"] if not c["ok"]]
    add(
        "ledger",
        bool(found["ok"]),
        "; ".join(broken) or f"{found['n_records']} lines, numbering and seals intact",
    )
    if not found["ok"]:
        return finish()
    records = _ledger_file.read(ledger)
    unsealed = found["unsealed_records"]
    add(
        "seal",
        unsealed == 0 and found["last_seal_digest"] == state.get("seal_digest"),
        (
            "the ledger ends with the seal run.json names"
            if unsealed == 0 and found["last_seal_digest"] == state.get("seal_digest")
            else f"{unsealed} line(s) after the last seal, or run.json names another"
        ),
    )
    if digest is not None:
        known = [r["seal"]["digest"] for r in records if r["record_type"] == "seal"]
        add(
            "digest",
            digest in known,
            (
                "the digest you kept is a seal of this ledger"
                if digest in known
                else "the digest you kept is not in this ledger"
            ),
        )
    plan_sha = sha256_of(path)
    mine = _engine.in_force(records, plan_sha)
    history = _engine.plan_history(records)
    had = history[-1]["estimates_before"] if history else 0
    add(
        "protocol",
        bool(mine) and state.get("plan_sha256") == plan_sha,
        (
            "the protocol file is the one the run used, registered "
            + (
                f"when {had} estimate(s) had already been made"
                if had
                else "before any estimate"
            )
            if mine and state.get("plan_sha256") == plan_sha
            else "the protocol file is not the version the run used"
        ),
    )
    counts = _ledger_file.summarise(ledger)
    data_sha = (state.get("data") or {}).get("sha256")
    add(
        "run.json",
        *_against_ledger(state, protocol, mine, records, data_sha, counts, history),
    )
    add("report.md", *_report_matches(home, state, records))
    if any(c["ok"] is False for c in checks):
        return finish(counts)

    table = (
        os.path.abspath(os.fspath(data)) if data is not None else recorded_data(home)
    )
    if not table or not os.path.isfile(table):
        add(
            "data",
            None,
            f"{state['data']['file']} is not here (SHA-256 {data_sha}); "
            "the numbers were not recomputed",
        )
        return finish(counts)
    same = sha256_of(table) == data_sha
    add(
        "data",
        same,
        (
            "the data file is the one the run used"
            if same
            else "another file: hash differs"
        ),
    )
    if same:
        add("rerun", *_rerun(protocol, path, table, state, mine, rtol))
    return finish(counts)


def _against_ledger(
    state: Dict[str, Any],
    protocol: Dict[str, Any],
    records: List[Dict[str, Any]],
    whole: List[Dict[str, Any]],
    data_sha: Optional[str],
    counts: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> tuple:
    """Whether every number and decision in run.json is the ledger's, and
    everything it repeats from the protocol is the protocol's."""
    bad: List[str] = []
    if _engine.sealed_hash(whole, "run_sha256") != _engine.content_sha256(state):
        bad.append("not the content the last seal covers")
    for key in ("title", "design", "question"):
        if (state.get(key) or None) != (protocol.get(key) or None):
            bad.append(f"the {key} is not the protocol's")
    want = [_engine.declared(s) for s in protocol["steps"]]
    have = [{k: s.get(k) for k in want[0]} for s in state.get("steps") or []]
    if want != have:
        bad.append("the steps are not the protocol's")
    n = 0
    for s in state.get("steps") or []:
        entry = _engine.step_estimate(records, s["id"], data_sha)
        if s.get("headline") is not None or entry is not None:
            n += 1
            gap = _engine.differences(_engine._headline(entry), s.get("headline"), 0.0)
            bad += [f"{s['id']}: {g}" for g in gap]
        logged = {
            (json.dumps(r["decision"].get("metric")), r["decision"].get("op")): r
            for r in _engine.step_decisions(records, s["id"], "gate")
        }
        for gate in s.get("gates") or []:
            match = logged.get((json.dumps(gate["metric"]), gate["op"]))
            if match is None or any(
                match["decision"].get(k) != gate.get(k)
                for k in ("value", "threshold", "outcome")
            ):
                bad.append(f"{s['id']}: check {gate['metric']} differs")
        answers = _engine.step_decisions(records, s["id"], "checkpoint")
        told = {k: v for k, v in (s.get("checkpoint") or {}).items() if k != "question"}
        if told != (_engine._answer(answers[-1]) if answers else {}):
            bad.append(f"{s['id']}: the checkpoint's answer differs")
    if state.get("ledger") != counts:
        bad.append("the number of estimates differs")
    if state.get("plan_history") != history:
        bad.append("the versions of the protocol differ")
    if state.get("verdict") != _report.verdict(state):
        bad.append("the verdict does not follow from the steps")
    return not bad, "; ".join(bad[:5]) or f"{n} estimate(s) equal the ledger's lines"


def _report_matches(
    home: str, state: Dict[str, Any], records: List[Dict[str, Any]]
) -> tuple:
    path = os.path.join(home, REPORT_FILE)
    if not os.path.isfile(path):
        return False, "missing"
    with open(path, "r", encoding="utf-8") as fh:
        found = _engine.report_sha256(fh.read(), state.get("seal_digest"))
    same = found == _engine.sealed_hash(records, "report_sha256")
    return same, (
        "the report the run wrote" if same else "not the report the last seal covers"
    )


def _rerun(
    protocol: Dict[str, Any],
    path: str,
    table: str,
    state: Dict[str, Any],
    records: List[Dict[str, Any]],
    rtol: float,
) -> tuple:
    """Run the protocol in a scratch folder and compare with run.json."""
    with tempfile.TemporaryDirectory(prefix="statspai-verify-") as scratch:
        copy = os.path.join(scratch, os.path.basename(path))
        shutil.copyfile(path, copy)
        ledger = os.path.join(scratch, LEDGER_NAME)
        _ledger_file.register_plan(ledger, copy)
        for r in records:
            if r["record_type"] == "decision" and (
                r["decision"]["kind"] == "checkpoint"
            ):
                _ledger_file.decide(ledger, r["decision"], actor=r["actor"])
        status, steps, _ = _engine.execute(
            validate(protocol),
            read_table(table),
            ledger=ledger,
            plan_sha=sha256_of(copy),
            provenance={
                "source": table,
                "source_type": "local",
                "sha256": state["data"]["sha256"],
                "hash_status": "sha256",
            },
            actor=None,
        )
    bad: List[str] = []
    if status != state["status"]:
        bad.append(f"the run is now {status}, recorded {state['status']}")
    n = 0
    for old, new in zip(state["steps"], steps):
        if old["status"] != new["status"]:
            bad.append(f"{old['id']}: now {new['status']}, recorded {old['status']}")
            continue
        if old.get("headline"):
            n += 1
        gap = _engine.differences(old.get("headline"), new.get("headline"), rtol)
        bad += [f"{old['id']}: {g}" for g in gap]
        was, now = old.get("values") or {}, new.get("values") or {}
        for key in sorted(set(was) | set(now)):
            if not _engine.close(was.get(key), now.get(key), rtol):
                bad.append(f"{old['id']}: {key} {was.get(key)} vs {now.get(key)}")
        for a, b in zip(old.get("gates") or [], new.get("gates") or []):
            if a["outcome"] != b["outcome"]:
                bad.append(f"{old['id']}: check {a['metric']} now {b['outcome']}")
    detail = "; ".join(bad[:6])
    return not bad, detail or (
        f"{n} estimate(s) and every decision came out the same (rtol {rtol:g})"
    )
