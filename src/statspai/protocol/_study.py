"""Public interface of study protocols."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from ..agent import _ledger_file
from . import _engine, _report, _spec, _templates
from ._spec import LEDGER_NAME, _error

__all__ = [
    "AnalysisProtocol",
    "ProtocolRun",
    "analysis_protocol",
    "approve_step",
    "load_protocol",
    "run_protocol",
]

RUN_FILE = "run.json"
REPORT_FILE = "report.md"
DATA_FILE = "data.csv"
PathLike = Union[str, "os.PathLike[str]"]


def sha256_of(path: str) -> str:
    return _ledger_file.file_sha256(path)


class AnalysisProtocol:
    """A study written down as calls, checks and decisions, before it runs.

    Made by :func:`analysis_protocol` or :func:`load_protocol`. The object
    is a view of one dictionary (``.to_dict()``), and the methods that
    change it return a new protocol, so a draft can be adapted in a chain.

    Attributes
    ----------
    steps : list of dict
        The steps in order: ``id``, ``role``, ``call``, ``args`` and, when
        given, ``sample``, ``gate`` and ``checkpoint``.
    primary : dict
        The one step whose estimate is the result of the study.

    Examples
    --------
    >>> import statspai as sp
    >>> p = sp.analysis_protocol("rd", y="vote", running="margin", cutoff=0)
    >>> [s["id"] for s in p.steps][:2]
    ['density', 'main']
    >>> p = p.without("quadratic").with_step(
    ...     "donut", call="rdrobust", role="variation",
    ...     args={"y": "vote", "x": "margin", "c": 0, "donut": 0.5})
    >>> p.steps[-1]["id"]
    'donut'
    """

    def __init__(self, raw: Dict[str, Any], path: Optional[str] = None) -> None:
        self._raw = _spec.validate(raw)
        #: The file this protocol was read from or last saved to.
        self.path = path

    @property
    def steps(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = copy.deepcopy(self._raw["steps"])
        return out

    @property
    def primary(self) -> Dict[str, Any]:
        return next(s for s in self.steps if s["role"] == "primary")

    def to_dict(self) -> Dict[str, Any]:
        """The protocol as a plain dictionary, the content of its file."""
        return copy.deepcopy(self._raw)

    def step(self, step_id: str) -> Dict[str, Any]:
        """One step by its id."""
        for s in self.steps:
            if s["id"] == step_id:
                return s
        raise _error(
            f"no step {step_id!r}.",
            f"Steps: {', '.join(s['id'] for s in self.steps)}.",
        )

    def with_step(
        self,
        step_id: str,
        *,
        call: str,
        role: str = "variation",
        args: Optional[Dict[str, Any]] = None,
        before: Optional[str] = None,
        **fields: Any,
    ) -> "AnalysisProtocol":
        """A new protocol with one step added (last, or ``before`` another).

        ``fields`` are ``sample``, ``gate``, ``checkpoint`` and ``note``.
        """
        new = {"id": step_id, "role": role, "call": call, "args": args or {}, **fields}
        raw = self.to_dict()
        at = len(raw["steps"])
        if before is not None:
            self.step(before)
            at = [s["id"] for s in raw["steps"]].index(before)
        raw["steps"].insert(at, new)
        return AnalysisProtocol(raw)

    def without(self, *step_ids: str) -> "AnalysisProtocol":
        """A new protocol without the named steps."""
        for sid in step_ids:
            self.step(sid)
        raw = self.to_dict()
        raw["steps"] = [s for s in raw["steps"] if s["id"] not in step_ids]
        return AnalysisProtocol(raw)

    def change(self, step_id: str, **fields: Any) -> "AnalysisProtocol":
        """A new protocol with fields of one step replaced.

        ``args`` is merged into the step's arguments (an argument set to
        ``None`` is removed); every other field is replaced, or removed
        when it is ``None``.
        """
        self.step(step_id)
        raw = self.to_dict()
        for s in raw["steps"]:
            if s["id"] != step_id:
                continue
            merged = {**s["args"], **(fields.pop("args", None) or {})}
            s["args"] = {k: v for k, v in merged.items() if v is not None}
            for key, value in fields.items():
                if value is None:
                    s.pop(key, None)
                else:
                    s[key] = value
        return AnalysisProtocol(raw)

    def save(self, path: PathLike) -> str:
        """Write the protocol to ``path`` (``.yaml``, ``.yml`` or ``.json``).

        A path without an extension is the study folder; the file in it is
        ``protocol.yaml``, or ``protocol.json`` without PyYAML. Returns the
        path written.
        """
        target = os.fspath(path)
        if os.path.isdir(target) or not os.path.splitext(target)[1]:
            target = os.path.join(target, default_name())
        folder = os.path.dirname(os.path.abspath(target))
        os.makedirs(folder, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_spec.dumps(self._raw, target))
        self.path = target
        return target

    def summary(self) -> str:
        """The steps, their checks and their checkpoints as text."""
        lines = [f"Study protocol ({self._raw.get('design') or 'custom'})"]
        if self._raw.get("title"):
            lines[0] += f": {self._raw['title']}"
        for key, value in (self._raw.get("question") or {}).items():
            lines.append(f"  {key}: {value}")
        for i, s in enumerate(self.steps, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in s["args"].items())
            lines.append(f"{i}. [{s['role']}] {s['id']}: sp.{s['call']}({args})")
            if s.get("sample"):
                rows = " and ".join(
                    f"{c['column']} {c['op']} {c['value']}" for c in s["sample"]
                )
                lines.append(f"     rows: {rows}")
            if s.get("checkpoint"):
                lines.append(f"     ask a person first: {s['checkpoint']}")
            for g in s.get("gate") or []:
                lines.append(
                    f"     check: {g['metric']} {g['op']} {g['value']}, else "
                    f"{g['on_fail']} ({g['because']})"
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def analysis_protocol(
    design: Optional[str] = None,
    *,
    y: Optional[str] = None,
    treat: Optional[str] = None,
    covariates: Optional[Sequence[str]] = None,
    cluster: Optional[str] = None,
    id: Optional[str] = None,
    time: Optional[str] = None,
    cohort: Optional[str] = None,
    control_group: Optional[str] = None,
    instruments: Optional[Sequence[str]] = None,
    running: Optional[str] = None,
    cutoff: Optional[float] = None,
    fuzzy: Optional[str] = None,
    question: Any = None,
    steps: Optional[List[Dict[str, Any]]] = None,
    data: Optional[PathLike] = None,
    checkpoint: bool = False,
    title: str = "",
) -> AnalysisProtocol:
    """Draft a study protocol: the plan, the procedure and the checks in one file.

    A protocol says, before anything is estimated, which call is the
    primary analysis, which other calls will be reported beside it, which
    numbers decide whether to go on, and where a person has to agree.
    Save it, edit it like any text file, and run it with
    :func:`run_protocol`. Every step is a call to a public ``sp``
    function; the protocol adds no estimator.

    Parameters
    ----------
    design : {'did', 'iv', 'rd', 'regression'}, optional
        The template to start from. Leave it out with ``question=`` (the
        design is taken from there) or with ``steps=`` (no template).
    y, treat, covariates, cluster : str or list of str, optional
        Column roles used by the templates. Without ``cluster`` the
        ``'did'`` template clusters on the unit and the others use
        heteroskedasticity-robust errors.
    id, time, cohort, control_group : str, optional
        For ``'did'``: the unit, the period, each unit's first treated
        period (0 or missing for never treated), and the comparison group
        (``'nevertreated'``, the default, or ``'notyettreated'``).
    instruments : list of str, optional
        For ``'iv'``.
    running, cutoff, fuzzy : optional
        For ``'rd'``: the running variable, the cutoff (default 0) and,
        for a fuzzy design, the treatment column.
    question : CausalQuestion, optional
        Take the design and the columns from :func:`causal_question`.
    steps : list of dict, optional
        Write the steps yourself. Each has ``id``, ``role``
        (``'primary'`` for exactly one, else ``'variation'`` or
        ``'diagnostic'``), ``call``, ``args`` and optionally ``sample``,
        ``gate``, ``checkpoint`` and ``note``.
    data : path, optional
        Fix the data file: its name and SHA-256 go into the protocol, and
        a run on other bytes is refused.
    checkpoint : bool, default False
        Put a question before the primary step. The run then waits there
        until :func:`approve_step` records an answer.
    title : str, default ''
        A title for the protocol and its report.

    Returns
    -------
    AnalysisProtocol
        With ``.save(path)``, ``.with_step(...)``, ``.change(...)``,
        ``.without(...)`` and ``.summary()``.

    Notes
    -----
    The thresholds in the templates come from the literature each gate
    names in ``because``; change them when your field uses others. A gate
    without a reason is refused.

    Examples
    --------
    >>> import statspai as sp
    >>> p = sp.analysis_protocol("iv", y="wage", treat="educ",
    ...                          instruments=["nearc4"], covariates=["exper"])
    >>> p.primary["args"]["formula"]
    'wage ~ exper + (educ ~ nearc4)'
    >>> [s["id"] for s in p.steps]
    ['first_stage', 'main', 'weak_iv_robust', 'reduced_form', 'ols']
    """
    columns: Dict[str, Any] = {
        "y": y,
        "treat": treat,
        "covariates": covariates,
        "cluster": cluster,
        "id": id,
        "time": time,
        "cohort": cohort,
        "control_group": control_group,
        "instruments": instruments,
        "running": running,
        "cutoff": cutoff,
        "fuzzy": fuzzy,
    }
    if question is not None:
        found = _templates.columns_from_question(question)
        if found is None:
            raise _error(
                "the question does not fix enough to name the primary call.",
                "Give the question its design and columns (id, time and cohort "
                "for did), or pass them here.",
            )
        design = design or found["design"]
        for key, value in found.items():
            if key != "design" and columns.get(key) is None:
                columns[key] = value
    if steps is not None:
        raw: Dict[str, Any] = {
            "format": _spec.FORMAT,
            "title": "",
            "design": design or "custom",
            "question": {k: v for k, v in (("outcome", y), ("treatment", treat)) if v},
            "steps": copy.deepcopy(steps),
        }
    elif design in _templates.DESIGNS:
        raw = _templates.build(str(design), columns, checkpoint)
    else:
        raise _error(
            f"there is no template for design {design!r}.",
            f"Templates: {', '.join(_templates.DESIGNS)}. For anything else pass "
            "steps=[...].",
        )
    raw["title"] = title
    if data is not None:
        path = os.fspath(data)
        raw["data"] = {"file": os.path.basename(path), "sha256": sha256_of(path)}
    return AnalysisProtocol(raw)


def load_protocol(path: PathLike) -> AnalysisProtocol:
    """Read a study protocol, or the one inside a preregistration file.

    Parameters
    ----------
    path : path
        A ``.yaml``, ``.yml`` or ``.json`` file, or a study folder. YAML
        needs PyYAML.

    Returns
    -------
    AnalysisProtocol
        Checked: an unknown field, a function a step may not call, a gate
        without a reason or a second primary step is an error that names
        the field.

    Examples
    --------
    >>> import os, tempfile
    >>> import statspai as sp
    >>> p = sp.analysis_protocol("regression", y="lwage", treat="union")
    >>> path = p.save(os.path.join(tempfile.mkdtemp(), "protocol.json"))
    >>> sp.load_protocol(path).primary["call"]
    'regress'
    """
    target = os.fspath(path)
    if os.path.isdir(target):
        target = find_protocol(target)
    return AnalysisProtocol(_spec.read(target), path=target)


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def read_table(path: str) -> pd.DataFrame:
    from ..agent._data_loader import load_dataframe

    return load_dataframe(os.path.abspath(path)).copy()


def recorded_state(folder: str) -> Dict[str, Any]:
    """``run.json`` of a study folder, or an empty dict before the first run."""
    path = os.path.join(folder, RUN_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        out: Dict[str, Any] = json.load(fh)
    return out


def find_protocol(folder: str) -> str:
    used = recorded_state(folder).get("protocol_file")
    for name in (
        *([os.path.basename(str(used))] if used else []),
        "protocol.yaml",
        "protocol.yml",
        "protocol.json",
    ):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise _error(
        f"no protocol.yaml or protocol.json in {os.path.basename(folder) or folder}.",
        "sp.analysis_protocol(...).save('<folder>/protocol.yaml')",
    )


class ProtocolRun:
    """What running a study protocol produced.

    Attributes
    ----------
    status : str
        ``'complete'``; ``'waiting'`` at a checkpoint nobody has answered;
        ``'stopped'`` by a gate, a rejected checkpoint or a primary step
        that did not estimate.
    verdict : str
        ``'pass'``, ``'caution'`` (a check was not met, a step failed, or
        the protocol was registered when the ledger already held
        estimates), ``'fail'`` (stopped) or ``'waiting'``.
    estimate, se, ci, pvalue
        The primary step's result. Not available unless the run is
        complete.
    results : dict
        The fitted result of each step that ran, by step id.
    folder : str
        Where the protocol, the ledger, ``run.json`` and ``report.md`` are.
    digest : str or None
        The seal's SHA-256. Keep a copy where you cannot change it later.

    Examples
    --------
    >>> import tempfile
    >>> import statspai as sp
    >>> df = sp.dgp_rct(n=200, seed=0)
    >>> p = sp.analysis_protocol("regression", y="y", treat="treatment")
    >>> run = sp.run_protocol(p, df, folder=tempfile.mkdtemp())
    >>> run.status, run.verdict
    ('complete', 'pass')
    """

    def __init__(
        self, state: Dict[str, Any], folder: str, results: Dict[str, Any]
    ) -> None:
        self._state = state
        self.folder = folder
        self.results = results

    @property
    def status(self) -> str:
        return str(self._state["status"])

    @property
    def verdict(self) -> str:
        return _report.verdict(self._state)

    @property
    def digest(self) -> Optional[str]:
        return self._state.get("seal_digest")

    @property
    def steps(self) -> pd.DataFrame:
        """One row per step: status, estimate, interval and worst check."""
        rows = []
        for s in self._state["steps"]:
            h = s.get("headline") or {}
            ci = h.get("ci") or [None, None]
            rows.append(
                {
                    "step": s["id"],
                    "role": s["role"],
                    "call": s["call"],
                    "status": s["status"],
                    "relation": s.get("relation"),
                    "estimate": h.get("estimate"),
                    "se": h.get("std_error"),
                    "ci_lower": ci[0],
                    "ci_upper": ci[1],
                    "pvalue": h.get("p_value"),
                    "checks_not_met": sum(
                        g["outcome"] != "pass" for g in s.get("gates") or []
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _headline(self) -> Dict[str, Any]:
        main = next(s for s in self._state["steps"] if s["role"] == "primary")
        if self.status != "complete" or not main.get("headline"):
            from ..core._result_access import ResultAccessorUnavailable

            raise ResultAccessorUnavailable(
                f"the run is {self.status}, so it reports no estimate.",
                recovery_hint="Read run.summary() for what stopped it.",
                diagnostics={"status": self.status},
            )
        out: Dict[str, Any] = main["headline"]
        return out

    @property
    def estimate(self) -> float:
        return float(self._headline()["estimate"])

    @property
    def se(self) -> float:
        return float(self._headline()["std_error"])

    @property
    def ci(self) -> tuple:
        return tuple(self._headline()["ci"])

    @property
    def pvalue(self) -> float:
        return float(self._headline()["p_value"])

    def to_dict(self) -> Dict[str, Any]:
        """The content of ``run.json``."""
        return copy.deepcopy(self._state)

    def summary(self) -> str:
        return _report.text(self._state)

    def __repr__(self) -> str:
        return self.summary()

    def report(self) -> str:
        """The content of ``report.md``."""
        return _report.markdown(self._state)

    def pack(self, path: PathLike, *, include_data: bool = True) -> Any:
        """Write the study to one archive a third party can check.

        The archive holds the protocol, the ledger, ``run.json``,
        ``report.md``, the data file, the frozen environment and a script
        that verifies the run. ``sp.verify_replication_pack(path)`` reruns
        it. ``include_data=False`` leaves restricted data out; the script
        then says which file, by hash, has to be put in ``data/``.
        """
        from ..output._replication_pack import replication_pack

        if self.status != "complete":
            raise _error(
                f"the run is {self.status}; only a complete run is packed.",
                "Finish the run first.",
            )
        files: Dict[str, bytes] = {}
        names = (self._state["protocol_file"], LEDGER_NAME, RUN_FILE, REPORT_FILE)
        for name in names:
            with open(os.path.join(self.folder, name), "rb") as fh:
                files[f"study/{name}"] = fh.read()
        data = self._state["data"]
        if include_data:
            with open(os.path.join(self.folder, data["path"]), "rb") as fh:
                files[f"data/{data['file']}"] = fh.read()
        return replication_pack(
            [r for r in self.results.values() if hasattr(r, "_provenance")],
            path,
            code=_SCRIPT.format(file=data["file"], sha=data["sha256"]),
            title=self._state.get("title") or "Study protocol run",
            extra_files=files,
            include_git_sha=False,
        )


_SCRIPT = '''"""Check this study: rerun its protocol and compare every number."""

import sys
from pathlib import Path

import statspai as sp

root = Path(__file__).resolve().parent.parent
data = root / "data" / {file!r}
if not data.exists():
    sys.exit(
        "Put the data file {file} in data/. Its SHA-256 is {sha}"
    )
check = sp.verify_protocol(root / "study", data=data)
print(check)
sys.exit(0 if check["ok"] else 1)
'''


def run_protocol(
    protocol: Any,
    data: Any = None,
    *,
    folder: Optional[PathLike] = None,
    reason: Optional[str] = None,
    actor: Optional[Dict[str, Any]] = None,
) -> ProtocolRun:
    """Run a study protocol and record every estimate it makes.

    The protocol file is registered in the folder's ledger before anything
    is estimated. The steps then run in order. Each estimation call adds
    one line to the ledger, linked to the protocol, and each gate adds a
    line with the number it read and the decision. At the end the ledger
    is sealed and ``run.json`` and ``report.md`` are written.

    Parameters
    ----------
    protocol : AnalysisProtocol or path
        A protocol, its file, or a folder that contains ``protocol.yaml``
        or ``protocol.json``.
    data : path or DataFrame, optional
        The data file. A DataFrame is first written to ``data.csv`` in the
        folder and read back, so that the numbers come from a file someone
        else can be given. Leave it out to use the file the folder's last
        run used.
    folder : path, optional
        Where the study lives. Default: the protocol file's folder.
    reason : str, optional
        Why the protocol changed. Required when the folder's ledger holds
        an earlier version of it.
    actor : dict, optional
        Who runs it, ``{"type": "script" | "agent" | "human", "id": ...}``,
        with ``"model"`` for an agent.

    Returns
    -------
    ProtocolRun
        ``.status``, ``.verdict``, ``.estimate``, ``.steps``,
        ``.summary()``, ``.report()`` and ``.pack(path)``.

    Notes
    -----
    Running the same protocol on the same data again adds no estimates to
    the ledger: the steps are computed again and compared with what it
    holds. That is also how a run goes on after a checkpoint.

    An error inside a step does not raise. The step is recorded as failed
    with its message; the run goes on unless it was the primary step.

    The ledger covers calls made through it. Estimates made elsewhere on
    the same data are not in it; use :func:`ledger_record` with
    ``reason=`` on the same file to add an analysis the protocol does not
    declare.

    Examples
    --------
    >>> import tempfile
    >>> import statspai as sp
    >>> df = sp.dgp_rct(n=200, seed=0)
    >>> p = sp.analysis_protocol("regression", y="y", treat="treatment")
    >>> folder = tempfile.mkdtemp()
    >>> run = sp.run_protocol(p, df, folder=folder)
    >>> run.status
    'complete'
    >>> sp.verify_protocol(folder)["status"]
    'verified'
    """
    protocol, path, home, content = _place(protocol, folder)
    plan_sha = hashlib.sha256(content).hexdigest()
    ledger = os.path.join(home, LEDGER_NAME)
    plans = (
        _engine.plan_records(_ledger_file.read(ledger))
        if os.path.exists(ledger)
        else []
    )
    new_plan = not plans or plans[-1]["plan_file"]["sha256"] != plan_sha
    if plans and new_plan and not str(reason or "").strip():
        raise _error(
            f"{os.path.basename(path)} changed since it was registered in this "
            "folder's ledger.",
            "Pass reason='...' to register the new version beside the old one, "
            "or use a new folder.",
        )
    data_path, frame, stored = _data_for(data, home, protocol)
    sha = sha256_of(data_path)
    pinned = (protocol.to_dict().get("data") or {}).get("sha256")
    if pinned and pinned != sha:
        raise _error(
            f"{os.path.basename(data_path)} is not the data this protocol fixes "
            f"(SHA-256 {sha[:12]}..., protocol says {str(pinned)[:12]}...).",
            "Use the original file, or change the protocol's data block and give "
            "reason=.",
        )
    _keep_or_write(path, content)
    protocol.path = path
    if new_plan:
        _ledger_file.register_plan(
            ledger, path, reason=reason, actor=actor or _engine.ENGINE_ACTOR
        )
    size = os.stat(data_path)
    provenance = {
        "source": data_path,
        "source_type": "local",
        "format": os.path.splitext(data_path)[1].lstrip(".").lower(),
        "sha256": sha,
        "hash_status": "sha256",
        "size_bytes": size.st_size,
        "n_rows": int(len(frame)),
        "n_cols": int(frame.shape[1]),
    }
    status, outcomes, results = _engine.execute(
        protocol.to_dict(),
        frame,
        ledger=ledger,
        plan_sha=plan_sha,
        provenance=provenance,
        actor=actor,
    )
    raw = protocol.to_dict()
    from .. import __version__

    state: Dict[str, Any] = {
        "format": "statspai.protocol-run/1",
        "title": raw.get("title") or "",
        "design": raw.get("design"),
        "question": raw.get("question") or {},
        "status": status,
        "protocol_file": os.path.basename(path),
        "plan_sha256": plan_sha,
        "data": {
            "file": os.path.basename(data_path),
            "path": stored,
            "sha256": sha,
            "n_rows": int(len(frame)),
        },
        "ledger_file": LEDGER_NAME,
        "statspai_version": str(__version__),
        "steps": outcomes,
    }
    state = json.loads(json.dumps(state, allow_nan=False))
    before = recorded_state(home)
    records = _ledger_file.read(ledger)
    sealed = _engine.sealed_hash(records, "run_sha256")
    stands = bool(sealed and before and sealed == _engine.content_sha256(before))
    if stands:
        state = before  # nothing happened since: the sealed account stands
    state["seal_digest"] = None
    state["ledger"] = _ledger_file.summarise(ledger)
    state["plan_history"] = _engine.plan_history(records)
    state["verdict"] = _report.verdict(state)
    written = _engine.report_sha256(_report.markdown(state), None)
    stands = stands and written == _engine.sealed_hash(records, "report_sha256")
    if status != "waiting" and not stands:
        _ledger_file.decide(
            ledger,
            {
                "step": "run",
                "kind": "run",
                "outcome": status,
                "run_sha256": _engine.content_sha256(state),
                "report_sha256": written,
            },
            actor=actor or _engine.ENGINE_ACTOR,
        )
        _ledger_file.seal(ledger, note=f"protocol run {status}")
    last = _ledger_file.read(ledger)[-1]
    state["seal_digest"] = last["seal"]["digest"] if "seal" in last else None
    run = ProtocolRun(state, home, results)
    _engine.write_json(os.path.join(home, RUN_FILE), state)
    with open(
        os.path.join(home, REPORT_FILE), "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(run.report())
    return run


def default_name() -> str:
    """The file name of a protocol nobody named."""
    try:
        import yaml  # type: ignore[import-untyped]  # noqa: F401
    except ImportError:
        return "protocol.json"
    return "protocol.yaml"


def _place(protocol: Any, folder: Optional[PathLike]) -> tuple:
    """The protocol, its file inside the study folder, that folder and the
    bytes the file has (or will have once the run is allowed to start)."""
    if isinstance(protocol, dict):
        protocol = AnalysisProtocol(protocol)
    if isinstance(protocol, AnalysisProtocol):
        if folder is None and protocol.path is None:
            raise _error(
                "this protocol has no file yet.",
                "Pass folder='study', or protocol.save('study/protocol.yaml').",
            )
        source = protocol.path
    elif isinstance(protocol, (str, os.PathLike)):
        source = os.fspath(protocol)
        if os.path.isdir(source):
            source = find_protocol(source)
        protocol = load_protocol(source)
    else:
        raise _error(
            f"cannot run a {type(protocol).__name__}.",
            "Pass an AnalysisProtocol, its file or its folder.",
        )
    home = os.path.abspath(
        os.fspath(folder)
        if folder is not None
        else os.path.dirname(os.path.abspath(str(source)))
    )
    os.makedirs(home, exist_ok=True)
    if source is not None:
        on_disk = load_protocol(source)
        if on_disk.to_dict() != protocol.to_dict():
            raise _error(
                f"{os.path.basename(source)} no longer says what this object says.",
                "Load the file again, or save the object.",
            )
        inside = os.path.join(home, os.path.basename(source))
        if os.path.abspath(source) != inside:  # leave the caller's object alone
            protocol = AnalysisProtocol(protocol.to_dict())
        with open(source, "rb") as fh:
            return protocol, inside, home, fh.read()
    inside = os.path.join(home, default_name())
    text = _spec.dumps(protocol.to_dict(), inside)
    return protocol, inside, home, text.encode("utf-8")


def _keep_or_write(path: str, content: bytes) -> None:
    """Write the protocol copy. An earlier version is kept next to it,
    named by its hash, so every registered plan can still be read."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            old = fh.read()
        if old == content:
            return
        stem, ext = os.path.splitext(path)
        with open(
            f"{stem}.{hashlib.sha256(old).hexdigest()[:12]}{ext}", "wb"
        ) as fh_old:
            fh_old.write(old)
    with open(path, "wb") as fh_new:
        fh_new.write(content)


def _data_for(data: Any, home: str, protocol: AnalysisProtocol) -> tuple:
    """Path of the data file, the table, and the path stored in run.json."""
    if isinstance(data, pd.DataFrame):
        path = os.path.join(home, DATA_FILE)
        text = data.to_csv(index=False).encode("utf-8")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                if fh.read() != text:
                    raise _error(
                        f"the folder already has a different {DATA_FILE}.",
                        "Use a new folder for new data.",
                    )
        else:
            with open(path, "wb") as fh_new:
                fh_new.write(text)
    elif data is not None:
        path = os.path.abspath(os.fspath(data))
    else:
        path = recorded_data(home) or ""
        name = (protocol.to_dict().get("data") or {}).get("file")
        if not path and name:
            path = os.path.join(home, os.path.basename(str(name)))
        if not path or not os.path.isfile(path):
            raise _error(
                "no data was given and none is recorded for this folder.",
                "Pass data='panel.csv' or a DataFrame.",
            )
    if not os.path.isfile(path):
        raise _error(f"no data file {os.path.basename(path)}.", "Check the path.")
    try:
        stored = os.path.relpath(path, home)
    except ValueError:  # another drive on Windows
        stored = path
    return path, read_table(path), stored


def recorded_data(home: str) -> Optional[str]:
    """The data file the folder's last run used, if it is still there."""
    stored = (recorded_state(home).get("data") or {}).get("path")
    if not stored:
        return None
    path = os.path.normpath(os.path.join(home, stored))
    return path if os.path.isfile(path) else None


def approve_step(
    folder: PathLike,
    step: str,
    *,
    by: str,
    note: str = "",
    approve: bool = True,
) -> Dict[str, Any]:
    """Answer a checkpoint of a study protocol.

    A step with a ``checkpoint`` does not run until a person has answered
    its question. The answer goes into the ledger with the name given and
    the time, tied to the protocol as it stands: if the protocol changes
    later, the question is open again.

    Parameters
    ----------
    folder : path
        The study folder, after :func:`run_protocol` reached the checkpoint.
    step : str
        The step's id.
    by : str
        Who answers. This is a statement, not an authentication.
    note : str, default ''
        The reason, kept with the answer and printed in the report.
    approve : bool, default True
        ``False`` rejects: the run then stops there.

    Returns
    -------
    dict
        The ledger record.

    Examples
    --------
    >>> import tempfile
    >>> import statspai as sp
    >>> df = sp.dgp_rct(n=200, seed=0)
    >>> p = sp.analysis_protocol("regression", y="y", treat="treatment",
    ...                          checkpoint=True)
    >>> folder = tempfile.mkdtemp()
    >>> sp.run_protocol(p, df, folder=folder).status
    'waiting'
    >>> _ = sp.approve_step(folder, "main", by="PI", note="randomised")
    >>> sp.run_protocol(folder).status
    'complete'
    """
    if not str(by or "").strip():
        raise _error("an approval needs a name.", "by='your name'")
    home = os.path.abspath(os.fspath(folder))
    path = find_protocol(home)
    ledger = os.path.join(home, LEDGER_NAME)
    if not os.path.isfile(ledger):
        raise _error(
            "this folder has no ledger yet.",
            "Run the protocol first; it stops at the checkpoint.",
        )
    target = load_protocol(path).step(step)
    if not target.get("checkpoint"):
        raise _error(f"step {step!r} has no checkpoint.", "Nothing to answer.")
    plans = _engine.plan_records(_ledger_file.read(ledger))
    if not plans or plans[-1]["plan_file"]["sha256"] != sha256_of(path):
        raise _error(
            "the protocol file is not the version in the ledger.",
            "Run it again with reason= first, then answer.",
        )
    decision: Dict[str, Any] = {
        "step": step,
        "kind": "checkpoint",
        "outcome": "approved" if approve else "rejected",
        "question": target["checkpoint"],
    }
    if note:
        decision["note"] = str(note)
    return _ledger_file.decide(
        ledger, decision, actor={"type": "human", "id": str(by).strip()}
    )
