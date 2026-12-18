"""Audit generic exceptions versus the StatsPAI exception taxonomy.

The public package now exposes agent-native exceptions such as
``DataInsufficient`` and ``IdentificationFailure``.  This static audit makes
the migration measurable by counting:

* raises of taxonomy exceptions,
* raises of generic built-ins such as ``ValueError`` / ``RuntimeError``,
* broad ``except Exception`` handlers, and
* error messages repeated word for word at call sites in different files
  (rOpenSci G5.2a: a user or an agent reading one cannot tell which
  function raised it, nor a test which site it pins).

``--messages`` prints that inventory. A message counts as repeated when the
same literal text, with no ``{...}`` placeholder that would carry the
offending value, is raised from two or more files. One shared helper raising
a generic message is a single site and is not counted.

The script parses source with ``ast`` and does not import ``statspai``.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "statspai"

TAXONOMY_EXCEPTIONS = {
    "StatsPAIError",
    "AssumptionViolation",
    "IdentificationFailure",
    "DataInsufficient",
    "ConvergenceFailure",
    "NumericalInstability",
    "MethodIncompatibility",
    "ColumnNotFound",
    "MissingDependencyError",
}

GENERIC_EXCEPTIONS = {
    "ValueError",
    "RuntimeError",
    "TypeError",
    "KeyError",
    "IndexError",
    "NotImplementedError",
    "Exception",
}

# Ratchet thresholds.  Generic/broad counts should trend down as domain
# failures migrate to the package exception hierarchy; taxonomy raises should
# increase.  The generic ceiling tracks *idiomatic* input/argument validation
# (``ValueError``/``TypeError`` for bad args), which is correctly generic and
# not migratable to the domain taxonomy.  The native sdid/augsynth/gsynth/
# rddensity ports added such validation, so the ceiling is bumped to the
# current count to keep catching unjustified future growth (taxonomy raises
# rose in tandem, so the migration trend is intact).  The recent correctness
# fixes (diagnostics/did/bartik/results clean-error guards) added a further 5
# idiomatic arg-validation / defensive raises, so the ceiling moves 1842 -> 1847
# while taxonomy raises held at 62 (>> the 42 floor) — migration trend intact.
# v1.17.0: the drdid traditional-method correctness fix added one idiomatic
# arg-validation raise (`ValueError` on a `method` other than 'imp'/'trad'),
# so the ceiling moves 1847 -> 1848 while taxonomy raises stayed >> the floor.
# v1.17.0 (#21): the public-health validation modules (evalue rewrite,
# survival/competing_risks, inference/meta_analysis, power/study_designs) added
# 26 idiomatic arg-validation / defensive raises, so the ceiling moves
# 1848 -> 1874 while taxonomy raises rose 62 -> 65 (still >> the 42 floor) —
# the migration trend is intact.
# v1.17.x parity hardening adds generic argument/shape/convention guards across
# RIF dineq matching, DML explicit folds, fixest SSC, SCM shape checks, ARIMA
# method selection, and adjacent parity-harness validation. Domain failures in
# the same batch were migrated to StatsPAI taxonomy exceptions, raising taxonomy
# sites to 76. Keep this as a ratchet baseline for the hardened parity surface.
# v1.17.x doc/API-surface hardening adds one more idiomatic defensive raise.
# Keep the ratchet at the current audited count while taxonomy raises remain 76.
GENERIC_RAISE_MAX = 1902
# v1.19.x pandas-3.0 hardening: the agent error-envelope builder
# (agent/tools/_dispatch.py) widened its ``to_dict`` fallback from three
# specific exception types to ``except Exception`` so a user-overridden
# ``to_dict`` raising any error degrades gracefully instead of crashing the
# dispatcher (the fallback only reads ``e.code`` / ``str(e)``, which cannot
# fail). That is a justified best-effort error path, so the broad-handler
# ceiling moves 586 -> 587.
# v1.20.x paper Methods-and-Formulas appendix: paper() and
# paper_from_question() each gained a record_degradation-guarded best-effort
# ``except Exception`` around the optional ``result.to_appendix()`` section
# (§7: orchestration paths catch broadly and record the degradation rather
# than crash the draft), alongside one further best-effort orchestration
# catch in the same release. Ceiling moves 587 -> 590.
# Baker et al. (2026) forward-engineering workflow: cs_report gained three
# record_degradation-guarded best-effort catches — covariate balance, the
# Roth-Sant'Anna functional-form test, and the RA/IPW/DR triangulation
# loop. Each is optional step-2/step-3 *evidence*: a failure there must
# not abort the estimate, but it must also not vanish, so every one warns
# and lands in ``report.degradations`` (§7). Ceiling moves 590 -> 593.
# MCP 2026-07-28 support: the per-request dispatcher
# (agent/mcp_server._handle_modern_request) mirrors the handshake path's
# top-level catch in handle_request, turning any handler failure into a
# JSON-RPC error (-32603, traceback only with STATSPAI_MCP_DEBUG) instead of
# killing the stdio loop. A protocol boundary, not a swallowed error.
# Ceiling moves 593 -> 594.
# Specification ledger (2026-12-11): sp.ledger_record's per-call settle and
# the MCP server's seal on exit each catch broadly and call
# record_degradation, because recording must never fail the user's call or
# the server's shutdown (§7). The recording wrapper's own catch re-raises
# unchanged after writing the failed call. Ceiling moves 594 -> 596.
# sp.match_analyses (2026-12-13) runs analyses the caller passes in, which
# can raise anything. One that fails is kept out of every group, its error
# text is in ``.table["error"]``, a warning counts the failures, and the
# call raises when none can be computed. Ceiling moves 596 -> 597.
# Study protocols (2026-12-17): a step calls any public estimator, which can
# raise anything. The outcome says ``failed`` with the message, the ledger
# keeps the failed call, the report prints it and the engine calls
# record_degradation. A primary step that fails stops the run. 597 -> 598.
# sp.guard (2026-12-18) runs sp.preflight before and sp.audit after an
# estimator call. Either check failing must never fail the user's call, so
# each catches broadly and calls record_degradation (§7). The wrapper's third
# catch records which exception the estimator raised, prints the preflight
# that may explain it, and re-raises unchanged. 598 -> 601.
BROAD_EXCEPT_MAX = 601
# Floor for structured (StatsPAIError-family) raises. The original 42 was
# set when the taxonomy was introduced and never ratcheted; with ~2,680
# structured raises in the tree it let almost all of them regress to bare
# ``ValueError`` unnoticed. Ratchet upward only.
TAXONOMY_RAISE_MIN = 2600
# Ceiling on literal error messages raised word for word from two or more
# files (see the module docstring). 2026-11-06: 135 such messages at 396
# sites before the first pass. That pass made about 160 raise sites name
# their function and, where cheap, the offending value (``sp.qte: quantiles
# must lie strictly inside (0, 1); got [0.5, 1.5].``), leaving 72 at 210
# sites. Most of the rest sit in files on a Track A estimation path (a
# change there means re-recording parity traces), in Stata-translation code
# that mirrors Stata's own wording, or in "matplotlib required" messages.
# Lower it as messages are made specific; a new raise should say which
# function failed and on what, not reuse another file's text.
DUPLICATE_MESSAGE_MAX = 72


def _name(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Subscript):
        return _name(node.value)
    if isinstance(node, ast.Tuple):
        names = [_name(elt) for elt in node.elts]
        return ",".join(n for n in names if n)
    return None


def _message(node: ast.AST | None) -> str | None:
    """Literal text of an exception message, ``{}`` for interpolated parts."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            str(v.value) if isinstance(v, ast.Constant) else "{}" for v in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        left = _message(node.left)
        if isinstance(node.op, ast.Mod):
            return left
        right = _message(node.right)
        if left is None and right is None:
            return None
        return (left or "{}") + (right or "{}")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        return _message(node.func.value)
    return None


def _raise_message(exc: ast.AST | None) -> str | None:
    if not isinstance(exc, ast.Call):
        return None
    if exc.args:
        return _message(exc.args[0])
    for kw in exc.keywords:
        if kw.arg in ("message", "msg"):
            return _message(kw.value)
    return None


class ExceptionVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.raises: list[dict[str, Any]] = []
        self.broad_handlers: list[dict[str, Any]] = []

    def visit_Raise(self, node: ast.Raise) -> None:  # noqa: N802
        exc_name = _name(node.exc)
        # ``raise ColumnNotFound.from_missing(...)``: an alternate
        # constructor on a taxonomy class is a taxonomy raise.
        if (
            isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Attribute)
            and _name(node.exc.func.value) in TAXONOMY_EXCEPTIONS
        ):
            exc_name = _name(node.exc.func.value)
        category = "other"
        if exc_name in TAXONOMY_EXCEPTIONS:
            category = "taxonomy"
        elif exc_name in GENERIC_EXCEPTIONS:
            category = "generic"
        message = _raise_message(node.exc)
        self.raises.append(
            {
                "path": self.path.relative_to(REPO_ROOT).as_posix(),
                "line": node.lineno,
                "exception": exc_name or "<bare>",
                "category": category,
                "message": " ".join(message.split()) if message else None,
            }
        )
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:  # noqa: N802
        exc_name = _name(node.type)
        names = set((exc_name or "").split(","))
        if node.type is None or names.intersection({"Exception", "BaseException"}):
            self.broad_handlers.append(
                {
                    "path": self.path.relative_to(REPO_ROOT).as_posix(),
                    "line": node.lineno,
                    "exception": exc_name or "<bare>",
                }
            )
        self.generic_visit(node)


def _scan_file(path: Path) -> ExceptionVisitor:
    visitor = ExceptionVisitor(path)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return visitor
    visitor.visit(tree)
    return visitor


def collect(src_root: Path = SRC_ROOT) -> dict[str, Any]:
    raises: list[dict[str, Any]] = []
    broad_handlers: list[dict[str, Any]] = []
    for path in sorted(src_root.rglob("*.py")):
        visitor = _scan_file(path)
        raises.extend(visitor.raises)
        broad_handlers.extend(visitor.broad_handlers)

    by_exception = Counter(row["exception"] for row in raises)
    by_category = Counter(row["category"] for row in raises)
    duplicates = duplicate_messages(raises)

    return {
        "totals": {
            "raise_statements": len(raises),
            "taxonomy_raises": by_category.get("taxonomy", 0),
            "generic_raises": by_category.get("generic", 0),
            "other_raises": by_category.get("other", 0),
            "broad_exception_handlers": len(broad_handlers),
            "raises_with_literal_message": sum(1 for r in raises if r["message"]),
            "distinct_messages": len({r["message"] for r in raises if r["message"]}),
            "duplicate_messages": len(duplicates),
            "duplicate_message_sites": sum(len(v) for v in duplicates.values()),
        },
        "duplicates": duplicates,
        "by_exception": dict(sorted(by_exception.items())),
        "raises": raises,
        "broad_handlers": broad_handlers,
        "thresholds": {
            "generic_raise_max": GENERIC_RAISE_MAX,
            "broad_except_max": BROAD_EXCEPT_MAX,
            "taxonomy_raise_min": TAXONOMY_RAISE_MIN,
            "duplicate_message_max": DUPLICATE_MESSAGE_MAX,
        },
    }


def duplicate_messages(raises: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Messages with no placeholder raised word for word from 2+ files."""
    sites: dict[str, list[str]] = {}
    for row in raises:
        msg = row.get("message")
        if not msg or "{}" in msg:
            continue
        sites.setdefault(msg, []).append(f"{row['path']}:{row['line']}")
    return {
        msg: locs
        for msg, locs in sorted(sites.items())
        if len({loc.rsplit(":", 1)[0] for loc in locs}) > 1
    }


def check(report: dict[str, Any]) -> int:
    totals = report["totals"]
    failures: list[str] = []
    if totals["generic_raises"] > GENERIC_RAISE_MAX:
        failures.append(
            "generic_raises: "
            f"observed={totals['generic_raises']} max={GENERIC_RAISE_MAX}"
        )
    if totals["broad_exception_handlers"] > BROAD_EXCEPT_MAX:
        failures.append(
            "broad_exception_handlers: "
            f"observed={totals['broad_exception_handlers']} max={BROAD_EXCEPT_MAX}"
        )
    if totals["taxonomy_raises"] < TAXONOMY_RAISE_MIN:
        failures.append(
            "taxonomy_raises: "
            f"observed={totals['taxonomy_raises']} min={TAXONOMY_RAISE_MIN}"
        )
    if totals["duplicate_messages"] > DUPLICATE_MESSAGE_MAX:
        failures.append(
            "duplicate_messages: "
            f"observed={totals['duplicate_messages']} max={DUPLICATE_MESSAGE_MAX}"
            " (an error message is raised word for word from another file; "
            "name the function and the offending input, see --messages)"
        )
    if failures:
        print("[error_taxonomy_audit] REGRESSION", file=sys.stderr)
        for item in failures:
            print(f"  {item}", file=sys.stderr)
        return 1
    print(
        "[error_taxonomy_audit] OK - "
        f"{totals['taxonomy_raises']} taxonomy raises, "
        f"{totals['generic_raises']} generic raises."
    )
    return 0


def render(report: dict[str, Any]) -> str:
    totals = report["totals"]
    lines: list[str] = []
    lines.append("StatsPAI error taxonomy audit")
    lines.append("=" * 50)
    lines.append(f"Raise statements          : {totals['raise_statements']}")
    lines.append(f"  taxonomy exceptions     : {totals['taxonomy_raises']}")
    lines.append(f"  generic built-ins       : {totals['generic_raises']}")
    lines.append(f"  other/custom exceptions : {totals['other_raises']}")
    lines.append(f"Broad except handlers     : {totals['broad_exception_handlers']}")
    lines.append(
        f"Messages repeated across files: {totals['duplicate_messages']} "
        f"({totals['duplicate_message_sites']} sites)"
    )
    lines.append("")
    lines.append("Most common raised exceptions")
    lines.append("-" * 50)
    ranked = sorted(
        report["by_exception"].items(),
        key=lambda item: (-item[1], item[0]),
    )
    for name, count in ranked[:20]:
        lines.append(f"  {name:24s}: {count:4d}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit JSON.")
    parser.add_argument("--check", action="store_true", help="Run CI ratchet.")
    parser.add_argument(
        "--messages",
        action="store_true",
        help="List the messages raised word for word from two or more files.",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Include every raise/except site in --json output.",
    )
    args = parser.parse_args(argv)

    report = collect()
    if args.check:
        return check(report)
    if args.messages:
        dups = report["duplicates"]
        for msg, locs in sorted(dups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"{len(locs):4d}  {msg}")
            for loc in locs:
                print(f"        {loc}")
        return 0
    if args.json:
        payload = dict(report)
        if not args.details:
            payload.pop("raises", None)
            payload.pop("broad_handlers", None)
            payload.pop("duplicates", None)
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        print()
        return 0
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
