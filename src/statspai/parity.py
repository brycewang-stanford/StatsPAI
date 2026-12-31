"""Queryable cross-language parity status for every StatsPAI function.

This module turns StatsPAI's parity evidence from prose scattered across
three test subsystems into a **first-class, queryable property**: for any
public function you can ask *what was it aligned against, to what
tolerance, on which test, and how closely did it match?*

    >>> import statspai as sp
    >>> sp.parity_status("feols")["status"]
    'bit-exact'

The data is a frozen snapshot (``_parity_index.json``) regenerated from
committed parity artifacts by ``scripts/build_parity_index.py`` and
drift-checked in CI, so it works identically from a source checkout and an
installed wheel, and can never silently drift from the underlying tests.

Status taxonomy
---------------
``bit-exact``
    Matches a named R/Stata reference to the machine tolerance tier
    (headline relative error ``<= 1e-6``).
``aligned``
    Matches a named R/Stata reference within a documented, pre-registered
    looser tolerance (iterative / moderate / methodological tier — e.g. a
    cross-fit estimator, or a documented convention disagreement).
``analytical-only``
    Recovers a known population parameter on a deterministic DGP, or a
    closed-form identity — verified, but with no cross-package reference.
``external-replication``
    Reproduces published paper numbers on a calibrated replica.
``unverified``
    Registered public API with no qualifying numerical-parity evidence
    attached yet. Honestly surfaced — *this is the auditable gap map.*
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from ._parity_taxonomy import (
    CROSS_LANGUAGE_STATUSES,
    INFRASTRUCTURE_CATEGORIES,
    INTERNAL_EVIDENCE_STATUSES,
    NON_NUMERIC_CALLABLES,
    count_reference_languages,
)

_SNAPSHOT = Path(__file__).resolve().parent / "_parity_index.json"

TAXONOMY = (
    "bit-exact",
    "aligned",
    "analytical-only",
    "external-replication",
    "unverified",
)

#: Ranking from strongest to weakest evidence (for sorting / matrix order).
_GRADE_RANK = {name: i for i, name in enumerate(TAXONOMY)}


@lru_cache(maxsize=1)
def _load_index() -> Dict[str, Any]:
    """Load the frozen parity snapshot (empty skeleton if absent)."""
    if not _SNAPSHOT.exists():  # pragma: no cover - packaging guard
        return {"schema_version": 1, "taxonomy": list(TAXONOMY), "records": []}
    try:
        return json.loads(_SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - defensive
        return {"schema_version": 1, "taxonomy": list(TAXONOMY), "records": []}


@lru_cache(maxsize=1)
def _records_by_function() -> Dict[str, Dict[str, Any]]:
    return {rec["function"]: rec for rec in _load_index().get("records", [])}


@lru_cache(maxsize=1)
def _no_cross_language() -> Dict[str, Dict[str, str]]:
    return dict(_load_index().get("no_cross_language", {}))


def _registered_functions() -> List[str]:
    """Full public surface; falls back to the index keys off-tree."""
    try:
        import statspai as sp

        return list(sp.list_functions())
    except (AttributeError, ImportError):  # pragma: no cover - registry unavailable
        return list(_records_by_function())


class ParityStatus(dict):
    """Dict-compatible parity record with a human-readable rendering.

    Behaves as an ordinary ``dict`` for agents/JSON, but prints a compact
    summary for humans at the REPL and in notebooks.

    Examples
    --------
    >>> import statspai as sp
    >>> status = sp.parity_status("regress")
    >>> isinstance(status, dict)          # plain dict for agents / JSON
    True
    >>> "function" in status
    True
    >>> isinstance(status.summary(), str)  # one-line human rendering
    True
    """

    def summary(self) -> str:
        """One line a reader cannot mistake for a stronger claim.

        Cross-language rows name the reference implementation and the
        observed deviation. Rows with no external software reference say so
        in words instead of rendering an empty ``vs`` and a headline of
        ``n/a``, which read like a comparison that had been attempted and
        failed rather than one that was never possible.
        """
        fn = self.get("function", "?")
        status = self.get("status", "unverified")
        why = self.get("no_cross_language") or {}
        why_s = (
            f" No R / Stata grade ({why.get('kind')}): {why.get('reason')}"
            if why
            else ""
        )
        if status == "unverified":
            return f"{fn}: unverified — no numerical evidence attached yet.{why_s}"

        ref = str(self.get("reference", "") or "").strip()
        tol = str(self.get("tolerance", "") or "").strip()
        sides = "/".join(self.get("sides", []) or [])

        if status not in CROSS_LANGUAGE_STATUSES:
            tail = f"; tolerance {tol}" if tol else ""
            if ref:
                # A known value can come from software (an independent
                # solver, an R routine used as ground truth) without the row
                # being a same-bytes cross-language comparison. Saying "no
                # external software reference" and then naming one read as
                # a contradiction.
                kind = (
                    "known-value check"
                    if status == "analytical-only"
                    else "published-reference replication"
                )
                return (
                    f"{fn}: {status} — {kind} against {ref}; not graded as "
                    f"cross-language parity{tail}.{why_s}"
                )
            kind = (
                "known-truth recovery on a deterministic DGP"
                if status == "analytical-only"
                else "published-reference replication"
            )
            return (
                f"{fn}: {status} — {kind}, no external software reference{tail}."
                f"{why_s}"
            )

        head = self.get("headline", {}) or {}
        rels = [head.get("rel_vs_R"), head.get("rel_vs_Stata")]
        worst = max([r for r in rels if isinstance(r, (int, float))], default=None)
        worst_s = f"{worst:.1e}" if isinstance(worst, (int, float)) else "n/a"
        return (
            f"{fn}: {status} vs {ref} [{sides}] "
            f"(headline {head.get('metric', 'rel')} {worst_s} within {tol})"
        )

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:  # pragma: no cover - notebook nicety
        rows = "".join(
            f"<tr><td><b>{k}</b></td><td><code>{v}</code></td></tr>"
            for k, v in self.items()
        )
        return f"<table>{rows}</table>"


def parity_status(name: str) -> ParityStatus:
    """Return the cross-language parity record for one function.

    Parameters
    ----------
    name : str
        A registered ``sp.*`` function name (e.g. ``"feols"``).

    Returns
    -------
    ParityStatus
        Dict-compatible record. For a verified function it carries
        ``status`` / ``reference`` / ``reference_versions`` / ``tolerance``
        / ``headline`` (statistic, metric, relative error vs R & Stata) /
        ``test`` / ``module_id``. For a registered-but-unverified function
        it returns ``{"function": name, "status": "unverified", ...}``.
        A function with no R / Stata grade also carries
        ``no_cross_language``: the ``kind`` of reason, the ``reason`` in
        words and what was ``checked`` to establish it. ``residual`` explains
        a comparison looser than 1e-6 (``kind``, ``worst`` gap, ``reason``,
        the ``switch`` that gives the reference's number, the ``evidence``
        test). ``second_side`` says what the other of R and Stata gives for
        a function first compared with one of them.

    Raises
    ------
    KeyError
        If ``name`` is not a registered StatsPAI function.

    Examples
    --------
    >>> import statspai as sp
    >>> rec = sp.parity_status("regress")
    >>> rec["status"]
    'bit-exact'
    >>> rec["reference"]
    'lm + sandwich::vcovHC'
    >>> sp.parity_status("nonexistent_fn_xyz")  # doctest: +SKIP
    KeyError: ...
    """
    records = _records_by_function()
    why = _no_cross_language().get(name)
    if name in records:
        rec = dict(records[name])
        if why:
            rec["no_cross_language"] = dict(why)
        for key in ("residuals", "second_side"):
            entry = _load_index().get(key, {}).get(name)
            if entry:
                rec["residual" if key == "residuals" else key] = dict(entry)
        return ParityStatus(rec)

    registered = set(_registered_functions())
    if name not in registered and registered:
        raise KeyError(
            f"'{name}' is not a registered StatsPAI function "
            f"(see sp.list_functions())."
        )
    return ParityStatus(
        {
            **({"no_cross_language": dict(why)} if why else {}),
            "function": name,
            "status": "unverified",
            "source": "none",
            "reference": "",
            "reference_versions": {},
            "tolerance": "",
            "sides": [],
            "headline": {},
            "test": [],
            "notes": [
                "No cross-language (R/Stata) or published-reference parity "
                "evidence is attached to this function yet."
            ],
        }
    )


def parity_matrix(
    *,
    status: Optional[str] = None,
    source: Optional[str] = None,
    fmt: str = "records",
) -> Any:
    """Return the full parity matrix over every registered function.

    This is the auditable asset map: one row per public function, each
    carrying its parity ``status`` (including ``unverified`` rows, which are
    the honest coverage gaps).

    Parameters
    ----------
    status : str, optional
        Filter to one taxonomy grade (see :data:`TAXONOMY`).
    source : str, optional
        Filter by evidence source (``"track_a"``, ``"reference_parity"``,
        ``"external_parity"``, or ``"none"``).
    fmt : {"records", "dataframe", "markdown"}, default "records"
        Output format. ``"dataframe"`` / ``"markdown"`` need pandas.

    Examples
    --------
    >>> import statspai as sp
    >>> rows = sp.parity_matrix(status="bit-exact")
    >>> all(r["status"] == "bit-exact" for r in rows)
    True
    >>> isinstance(rows, list)
    True
    """
    if status is not None and status not in TAXONOMY:
        raise ValueError(f"status={status!r} must be one of {list(TAXONOMY)} or None")

    records = _records_by_function()
    rows: List[Dict[str, Any]] = []
    for fn in sorted(_registered_functions()):
        rec = records.get(fn)
        if rec is None:
            rec = {"function": fn, "status": "unverified", "source": "none"}
        rows.append(rec)

    if status is not None:
        rows = [r for r in rows if r.get("status") == status]
    if source is not None:
        rows = [r for r in rows if r.get("source") == source]

    rows.sort(key=lambda r: (_GRADE_RANK.get(r.get("status"), 99), r["function"]))

    if fmt == "records":
        return rows
    import pandas as pd

    flat = [
        {
            "function": r["function"],
            "status": r.get("status", "unverified"),
            "source": r.get("source", "none"),
            "reference": r.get("reference", ""),
            "tolerance": r.get("tolerance", ""),
            "module_id": r.get("module_id", ""),
        }
        for r in rows
    ]
    df = pd.DataFrame(flat)
    if fmt == "dataframe":
        return df
    if fmt == "markdown":
        return df.to_markdown(index=False)
    raise ValueError("fmt must be one of 'records', 'dataframe', or 'markdown'")


def _stratum(name: str) -> str:
    """``estimator``, ``infrastructure`` or ``classes``."""
    import inspect

    import statspai as sp
    from statspai import registry as _registry

    if inspect.isclass(getattr(sp, name, None)):
        return "classes"
    spec = _registry._REGISTRY.get(name)
    if (spec is not None and spec.category in INFRASTRUCTURE_CATEGORIES) or (
        name in NON_NUMERIC_CALLABLES
    ):
        return "infrastructure"
    return "estimator"


def _denominator_strata(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Split the registered surface into parity-applicable strata.

    ``verified / total_functions`` over the whole registry is not a coverage
    metric anyone should quote: about a quarter of the registered surface is
    result and exception classes, which can never carry a parity grade, and
    another sixth is infrastructure that renders tables, draws plots, builds
    agent schemas or loads data (the infrastructure categories, plus the
    plots, datasets, exporters, language-model helpers and catalogues that
    live in estimator modules and are listed by name in
    ``_parity_taxonomy.NON_NUMERIC_CALLABLES``). Reporting the strata keeps the estimator
    fraction — the number worth driving release over release — visible next
    to the diluted one instead of leaving readers to recompute it.
    """
    strata = {
        key: {"cross_language": 0, "verified": 0, "total": 0}
        for key in ("estimator", "infrastructure", "classes", "all")
    }
    for row in rows:
        name = row.get("function", "")
        status = row.get("status", "unverified")
        key = _stratum(name)
        for target in (key, "all"):
            strata[target]["total"] += 1
            if status != "unverified":
                strata[target]["verified"] += 1
            if status in CROSS_LANGUAGE_STATUSES:
                strata[target]["cross_language"] += 1
    for bucket in strata.values():
        total = bucket["total"]
        bucket["cross_language_fraction"] = (
            round(bucket["cross_language"] / total, 4) if total else 0.0
        )
    return strata


def _ceiling_kind_counts() -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for meta in _no_cross_language().values():
        kind = meta.get("kind", "")
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def build_claim(
    rows: List[Dict[str, Any]],
    basis: Dict[str, Any],
    reasons: Dict[str, Any],
) -> Dict[str, Any]:
    """The sentence StatsPAI may say about its alignment with R and Stata.

    Counted from the ledgers. While an entry is open (an estimator without a
    comparison and without a reason, a difference above 1e-6 without an
    explanation, a second program not looked at) there is no sentence, only
    the list of what is open.
    """
    import datetime as dt

    from . import __version__

    estimators = [r for r in rows if _stratum(r["function"]) == "estimator"]
    compared = [r for r in estimators if r.get("status") in CROSS_LANGUAGE_STATUSES]
    silent = [
        r["function"]
        for r in estimators
        if r.get("status") not in CROSS_LANGUAGE_STATUSES
        and r["function"] not in reasons
    ]
    waiting = sorted({*basis.get("open", ()), *silent})
    searched = basis.get("searched_on")
    out: Dict[str, Any] = {
        "holds": bool(searched) and not waiting,
        "as_of": searched,
        "version": __version__,
        "open": waiting,
        "statement": None,
        "statement_zh": None,
        "limit": (
            "A comparison covers the data and the options it ran, not every "
            "input. That a function has no counterpart rests on a search of "
            "SSC, CRAN and the Stata repositories on GitHub on that date."
        ),
    }
    if not out["holds"]:
        return out
    total = len(estimators)
    sides = count_reference_languages(r.get("sides") or () for r in compared)
    n = sides["R_or_Stata"]
    day = dt.date.fromisoformat(str(searched))
    out["statement"] = (
        f"As of {day.day} {day:%B} {day.year}, {n:,} of the {total:,} estimators "
        f"in StatsPAI {__version__} have been compared with a run of R or Stata, "
        f"and each of the other {total - n:,} has a recorded reason. Every "
        "difference above one part in a million is explained."
    )
    out["statement_zh"] = (
        f"截至 {day.year} 年 {day.month} 月 {day.day} 日，StatsPAI {__version__} 的 "
        f"{total:,} 个估计量中，{n:,} 个与 R 或 Stata 实跑对照过，"
        f"其余 {total - n:,} 个逐个写明原因；每一处超过百万分之一的差异都有解释。"
    )
    return out


def parity_summary() -> Dict[str, Any]:
    """Headline counts of the parity matrix — the honest coverage snapshot.

    ``verified`` sums two evidence kinds that answer different questions, so
    it is reported alongside ``by_evidence_kind`` rather than on its own:
    ``cross_language`` functions were compared against a named R or Stata
    implementation, while ``internal_evidence`` functions recover a known
    population parameter or reproduce published numbers, which is the only
    evidence available for a method with no Stata/R sibling. ``denominators``
    splits the registered surface into estimators, infrastructure and result
    classes, because the all-registered fraction dilutes coverage with
    symbols that can never carry a parity grade.
    ``estimators_by_reference_language`` says which language the reference
    of a compared estimator is in: ``R`` and ``Stata`` overlap in ``both``,
    and ``other_only`` were compared only with a Python package (or
    Octave code), which says nothing about agreement with R or Stata.
    ``cross_language_composed_reference`` counts the cross-language rows
    whose reference is a script of standard R / Stata commands rather than a
    package that ships the estimator.
    ``no_cross_language_by_kind`` counts the recorded reasons a function has
    no R / Stata grade (no implementation exists, the method is random by
    construction, the comparison is still open, and so on).
    ``claim`` is the sentence these counts allow, in English and Chinese,
    with the date of the last search for new R and Stata packages. While a
    ledger entry is open, ``claim["holds"]`` is false, ``claim["open"]`` names
    the entries and there is no sentence.

    Examples
    --------
    >>> import statspai as sp
    >>> s = sp.parity_summary()
    >>> s["total_functions"] > 1000
    True
    >>> sorted(s["by_status"]) == sorted(set(s["by_status"]))
    True
    >>> s["by_status"]["bit-exact"] >= 50
    True
    >>> s["by_evidence_kind"]["cross_language"] >= 100
    True
    >>> s["denominators"]["estimator"]["total"] < s["total_functions"]
    True
    >>> lang = s["estimators_by_reference_language"]
    >>> lang["R_or_Stata"] == lang["R"] + lang["Stata"] - lang["both"]
    True
    >>> s["claim"]["holds"] == (s["claim"]["statement"] is not None)
    True
    """
    rows = parity_matrix(fmt="records")
    by_status: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    for r in rows:
        by_status[r.get("status", "unverified")] = (
            by_status.get(r.get("status", "unverified"), 0) + 1
        )
        src = r.get("source", "none")
        by_source[src] = by_source.get(src, 0) + 1
    cross = sum(by_status.get(g, 0) for g in CROSS_LANGUAGE_STATUSES)
    internal = sum(by_status.get(g, 0) for g in INTERNAL_EVIDENCE_STATUSES)
    verified = cross + internal
    total = len(rows)
    return {
        "total_functions": total,
        "verified": verified,
        "unverified": by_status.get("unverified", 0),
        "verified_fraction": round(verified / total, 4) if total else 0.0,
        "by_evidence_kind": {
            "cross_language": cross,
            "internal_evidence": internal,
        },
        "cross_language_composed_reference": sum(
            1 for r in rows if r.get("reference_kind") == "composed"
        ),
        "denominators": _denominator_strata(rows),
        "estimators_by_reference_language": count_reference_languages(
            r.get("sides") or ()
            for r in rows
            if r.get("status") in CROSS_LANGUAGE_STATUSES
            and _stratum(r.get("function", "")) == "estimator"
        ),
        "no_cross_language_by_kind": _ceiling_kind_counts(),
        "by_status": dict(sorted(by_status.items())),
        "by_source": dict(sorted(by_source.items())),
        "claim": build_claim(
            rows, _load_index().get("claim", {}), _no_cross_language()
        ),
    }
