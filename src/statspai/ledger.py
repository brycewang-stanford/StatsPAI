"""Read, plan, seal and check a specification ledger file.

A specification ledger is the append-only file the MCP server writes
when ``STATSPAI_LEDGER`` names a path: one JSON line per estimation call,
whether it succeeded, failed or was refused. It answers a question a
results table cannot: out of everything that was estimated, how was the
reported specification chosen?

The functions here are the analyst's side of that file.

* :func:`ledger_plan` registers an analysis plan, so that every later
  call is recorded as the primary specification, a declared variation,
  or a deviation.
* :func:`ledger_seal` appends a digest of the file so far.
* :func:`ledger_verify` checks a file: well-formed records, unbroken
  numbering, plan links, and every seal against the bytes before it.
* :func:`ledger_summary` counts what the file holds.
* :func:`ledger_record` records direct ``sp.<function>(...)`` calls made
  in a script or a notebook, which the server never sees.

The format is a draft (``schema_version`` 0.3) and may still change.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

__all__ = [
    "ledger_plan",
    "ledger_seal",
    "ledger_verify",
    "ledger_summary",
    "ledger_record",
]


def _path(value: Any, what: str) -> str:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{what} must be a path, got {type(value).__name__}")
    return os.fspath(value)


def ledger_plan(
    path: Any,
    plan: Any,
    *,
    reason: Optional[str] = None,
    actor: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Register an analysis plan in a specification ledger.

    Appends one ``plan`` record holding the SHA-256 of the plan file's
    bytes. Estimation calls recorded after it are linked to the plan:
    ``primary`` when the call is the plan's primary specification,
    ``declared_variation`` when it is one of the declared variations or
    grid cells, ``deviation`` otherwise. Because the record precedes the
    estimates in the file, the ledger shows the plan was registered
    before they ran.

    Keep the plan file in the same directory as the ledger and do not
    edit it afterwards. The MCP server looks for it there by name, and
    links nothing once its bytes no longer match the registered digest.
    To change the plan, edit the file and register it again with
    ``reason``.

    Parameters
    ----------
    path : str or path-like
        The ledger file (``.jsonl``). Created if it does not exist.
    plan : str or path-like
        The plan file, JSON or YAML (YAML needs PyYAML). A study protocol
        (:func:`analysis_protocol`) or a preregistration that contains one
        (:func:`preregister`) works as it is. A hand-written plan needs a
        ``primary`` block with a ``spec``. Optional ``variations``, a
        list of ``{"id", "set"}`` where ``set`` replaces fields of the
        primary specification, and ``grid``, ``{"axes": {field:
        [levels]}}``, which declares the full Cartesian product.
    reason : str, optional
        Why the plan changed. Required when the ledger already has a
        plan, since the new one supersedes it.
    actor : dict, optional
        Who registers the plan, ``{"type": "human" | "agent" | "script",
        "id": ...}``. Defaults to ``{"type": "human", "id": "analyst"}``.

    Returns
    -------
    dict
        The record as written, with its ``seq`` and a ``plan_file`` block
        (``name``, ``sha256``, ``primary_spec_key``, ``n_declared``,
        ``supersedes``, ``reason``).

    Raises
    ------
    ValueError
        The file is not a plan, a declared specification has no
        ``estimator`` or ``outcome``, the same plan is already in force,
        or a second plan comes without ``reason``. Nothing is written.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import statspai as sp
    >>> folder = tempfile.mkdtemp()
    >>> plan = os.path.join(folder, "analysis-plan.json")
    >>> spec = {"estimator": "ols", "outcome": "lemp", "treatment": "treat",
    ...         "fixed_effects": ["county", "year"],
    ...         "vce": {"type": "cluster", "cluster": ["county"]}}
    >>> with open(plan, "w", encoding="utf-8") as fh:
    ...     json.dump({"primary": {"term": "treat", "spec": spec},
    ...                "variations": [{"id": "V1", "set": {"controls": ["lpop"]}}]},
    ...               fh)
    >>> rec = sp.ledger_plan(os.path.join(folder, "history.jsonl"), plan)
    >>> rec["record_type"], rec["plan_file"]["n_declared"]
    ('plan', 2)
    """
    from .agent._ledger_file import register_plan

    return register_plan(
        _path(path, "path"), _path(plan, "plan"), reason=reason, actor=actor
    )


def ledger_seal(path: Any, note: Optional[str] = None) -> Dict[str, Any]:
    """Append a seal to a specification ledger.

    A seal record holds the SHA-256 of every byte of the file before it.
    Anyone can later recompute it from the file (:func:`ledger_verify`),
    so a matching seal shows the history up to that line is unchanged.

    The seal protects nothing by itself: whoever can rewrite the file can
    rewrite its seals. Copy the returned digest somewhere you cannot
    change afterwards (a commit message, a registry entry, the journal's
    submission system). Lines appended after the last seal are not
    covered until the next one.

    Parameters
    ----------
    path : str or path-like
        The ledger file.
    note : str, optional
        Free text stored with the seal, for example ``"before
        submission"``.

    Returns
    -------
    dict
        The record as written. ``record["seal"]["digest"]`` is the value
        to keep elsewhere; ``covers_lines`` and ``covers_bytes`` say what
        it covers.

    Raises
    ------
    ValueError
        The file does not exist, is empty, or ends in a torn line.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import statspai as sp
    >>> folder = tempfile.mkdtemp()
    >>> plan = os.path.join(folder, "analysis-plan.json")
    >>> with open(plan, "w", encoding="utf-8") as fh:
    ...     json.dump({"primary": {"spec": {"estimator": "ols",
    ...                                     "outcome": "y"}}}, fh)
    >>> ledger = os.path.join(folder, "history.jsonl")
    >>> _ = sp.ledger_plan(ledger, plan)
    >>> seal = sp.ledger_seal(ledger, note="before submission")
    >>> seal["seal"]["covers_lines"], len(seal["seal"]["digest"])
    (1, 64)
    """
    from .agent._ledger_file import seal

    return seal(_path(path, "path"), note=note)


def ledger_verify(path: Any, plan: Any = None) -> Dict[str, Any]:
    """Check a specification ledger file.

    Recomputes everything that can be recomputed from the file: each
    line parses, each record has its required fields, ``seq`` equals the
    line number (a deleted line leaves a gap), record ids are unique,
    each ``parent`` is an earlier record, each plan link names the plan
    in force at that line, and each seal equals the SHA-256 of the bytes
    before it. With ``plan``, the plan file is hashed and every linked
    record's relation is recomputed from it.

    Parameters
    ----------
    path : str or path-like
        The ledger file.
    plan : str or path-like, optional
        The plan file. Adds the checks ``plan:file_hash`` and
        ``plan:relations``.

    Returns
    -------
    dict
        ``ok`` (every check passed), ``level``, ``checks`` (a list of
        ``{"check", "ok", "detail"}``), ``n_records``, ``n_estimates``,
        ``n_seals``, ``sealed_through``, ``unsealed_records``,
        ``last_seal_digest`` and ``reads``, a sentence on what a passing
        result does and does not show. ``level`` is 0 for a file that
        fails or is empty, 1 for well-formed records, 2 when every
        estimate is also linked to a registered plan, 3 when in addition
        the file ends with a matching seal and every successful estimate
        names its data by SHA-256.

    Notes
    -----
    A passing check does not show that no estimation happened outside
    the ledger, that the recorded numbers are what the estimator
    produced, or that a design identifies anything. A missing or
    damaged file is reported as a failed check, not raised.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import statspai as sp
    >>> folder = tempfile.mkdtemp()
    >>> plan = os.path.join(folder, "analysis-plan.json")
    >>> with open(plan, "w", encoding="utf-8") as fh:
    ...     json.dump({"primary": {"spec": {"estimator": "ols",
    ...                                     "outcome": "y"}}}, fh)
    >>> ledger = os.path.join(folder, "history.jsonl")
    >>> _ = sp.ledger_plan(ledger, plan)
    >>> _ = sp.ledger_seal(ledger)
    >>> out = sp.ledger_verify(ledger, plan)
    >>> out["ok"], out["sealed_through"], out["unsealed_records"]
    (True, 2, 0)
    """
    from .agent._ledger_file import verify

    return verify(_path(path, "path"), None if plan is None else _path(plan, "plan"))


def ledger_summary(path: Any) -> Dict[str, Any]:
    """Count what a specification ledger holds.

    The counts are the denominator behind a reported estimate: how many
    estimation calls were made, how many were planned, and how many were
    not and went unexplained.

    Parameters
    ----------
    path : str or path-like
        The ledger file.

    Returns
    -------
    dict
        ``n_estimates``; ``by_relation`` (``primary``,
        ``declared_variation``, ``deviation``, and ``no_plan`` for
        records not linked to a plan); ``by_status``; ``by_engine``;
        ``by_actor``; ``n_distinct_spec_keys`` and
        ``n_repeated_spec_keys``; ``n_without_spec`` (calls the writer
        could not restate as a specification); ``deviations``, a list of
        ``{"seq", "spec_key", "reason"}``; ``n_unexplained_deviations``
        (reason ``"not stated"``); and ``n_without_headline`` (successful
        calls with no headline estimate).

    Raises
    ------
    ValueError
        The file does not exist or a line is not a JSON object.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import statspai as sp
    >>> folder = tempfile.mkdtemp()
    >>> plan = os.path.join(folder, "analysis-plan.json")
    >>> with open(plan, "w", encoding="utf-8") as fh:
    ...     json.dump({"primary": {"spec": {"estimator": "ols",
    ...                                     "outcome": "y"}}}, fh)
    >>> ledger = os.path.join(folder, "history.jsonl")
    >>> _ = sp.ledger_plan(ledger, plan)
    >>> sp.ledger_summary(ledger)["n_estimates"]
    0
    """
    from .agent._ledger_file import summarise

    return summarise(_path(path, "path"))


def ledger_record(
    path: Any,
    *,
    actor: Optional[Dict[str, Any]] = None,
    reason: Optional[str] = None,
) -> Any:
    """Record direct library calls in a specification ledger.

    The MCP server records what an agent runs through it. A script or a
    notebook that calls ``sp.feols(...)`` leaves no line. Inside a
    ``with sp.ledger_record(path):`` block every estimation call made as
    ``sp.<function>(...)`` is appended to the ledger as one ``estimate``
    record, in the format the server writes, and linked to the registered
    plan the same way (:func:`ledger_plan`). Outside the block nothing is
    recorded and no library code path is touched.

    Recording never changes what a call returns and never makes it fail.
    A record that cannot be written raises a ``WorkflowDegradedWarning``
    and is counted in ``n_failed``.

    Parameters
    ----------
    path : str or path-like
        The ledger file (``.jsonl``). Created on the first record.
    actor : dict, optional
        The ``actor`` block of each record, ``{"type": "script" |
        "human" | "agent", "id": ...}``. Defaults to ``{"type":
        "script", "id": "script"}``. A session id is added.
    reason : str, optional
        Why the calls in this block are run when the registered plan does
        not declare them, for example ``"asked for by referee 2"``. It is
        written on each record that is a ``deviation``, which otherwise
        says ``"not stated"``. It is a statement, not a check.

    Returns
    -------
    LedgerRecording
        A context manager, not yet started. It also has ``start()`` and
        ``stop()`` for a notebook, and ``n_written`` / ``n_failed``.

    Raises
    ------
    ValueError
        ``actor`` is malformed, or, on start, another recording is
        already active.

    Notes
    -----
    * Only calls spelled ``sp.<function>(...)`` are seen. A name bound
      earlier with ``from statspai import feols`` is not, and neither
      are methods of result objects.
    * One public call is one record. If a recorded function calls
      another public function, the outer call is the record.
    * A call that raises is recorded as failed and the exception is
      raised again unchanged. Failures are recorded for the estimators
      the ledger knows by name and for functions the loaded registry
      lists as returning an estimation result.
    * A table in memory has no file to hash, so ``data.hash_status`` is
      ``not_hashed`` and the file cannot reach verification level 3 on
      these records. Only the table's shape is written.
    * Arguments are written by value when they are plain scalars, lists
      of names, or lists of up to 10 other scalars. A longer list of
      numbers counts as data and is written as its type and length, as
      are arrays, frames, callables and other objects.
    * The switch is process-wide: calls from other threads are recorded
      too while it is on.

    Examples
    --------
    >>> import os, tempfile
    >>> import statspai as sp
    >>> df = sp.datasets.mpdta()
    >>> ledger = os.path.join(tempfile.mkdtemp(), "history.jsonl")
    >>> with sp.ledger_record(ledger) as rec:
    ...     fit = sp.regress("lemp ~ treat", data=df, cluster="countyreal")
    >>> rec.n_written
    1
    >>> sp.ledger_summary(ledger)["n_estimates"]
    1
    """
    from .agent._ledger_script import LedgerRecording

    return LedgerRecording(_path(path, "path"), actor, reason)
