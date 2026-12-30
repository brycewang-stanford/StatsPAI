#!/usr/bin/env python
"""Acceptance standard for new public functions and new options.

A function registered after 2026-12-24 enters StatsPAI only with an acceptance
card, ``scripts/parity_cards/<name>.json``. If R or Stata can compute what
it computes, the card has to show agreement to 1e-6 relative. An estimator that
is older needs a card for the arguments and choices added to it since. The rules and a
worked card are in ``docs/dev/handbook/parity_acceptance.md``.

    python scripts/parity_acceptance.py --new NAME      # write a blank card
    python scripts/parity_acceptance.py --measure NAME  # run its evidence
    python scripts/parity_acceptance.py --stale         # re-measure what moved
    python scripts/parity_acceptance.py --check         # the gate

``measured`` is written by ``--measure`` from a run of the tests. The parity
index reads the card, so a carded function needs no entry in
``parity_promotions``, ``parity_ceiling``, ``parity_residuals`` or
``parity_second_side``. An older function keeps its entries there; its card
speaks for the new options only.
"""

from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CARD_DIR = ROOT / "scripts" / "parity_cards"
#: Names registered when the standard took effect. Nothing is ever added.
BASELINE = CARD_DIR / "_predates_standard.txt"
BASELINE_SHA256 = "596c8989f57e23996ff5d71bf8a3f95ea4e9a9ddf7471dda26f2349680df0a7b"

#: The arguments of the older estimators and their choices on the same day.
OLD_OPTIONS = CARD_DIR / "_predates_standard_options.txt"
OLD_OPTIONS_SHA256 = "adbd2ee6bbdabded5e1c04b19107de48e0d2bea42c7de0836299562efea95516"

TARGET = 1e-6
PROGRAMS = ("R", "Stata")
QUANTITIES = ("estimate", "std_error", "interval", "p_value")
#: status -> the fields it must fill in.
STATUSES: Dict[str, Tuple[str, ...]] = {
    "compared": ("reference", "version", "evidence", "fixtures", "generator"),
    "reference_numerics": (
        "reference",
        "version",
        "evidence",
        "fixtures",
        "generator",
        "reason",
    ),
    "stochastic": (
        "reference",
        "version",
        "evidence",
        "fixtures",
        "generator",
        "reason",
    ),
    "not_comparable": ("reference", "reason", "searched"),
    "no_reference": ("searched",),
    "waived": ("reason", "approved_by", "approved_on"),
}
RUN = ("compared", "reference_numerics", "stochastic")
EXCEPTION_KINDS = ("convention", "reference_numerics", "stochastic")
#: Where a search has to have looked before "no implementation" is a finding.
SEARCHED_IN = {"R": ("cran", "github"), "Stata": ("ssc", "search")}
_SEEDS = {"seed", "random_state", "rng", "random_seed"}
_LOOSE_CALLS = {
    "allclose",
    "isclose",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "assert_approx_equal",
}


def _sha(path: Path) -> str:
    # Line endings differ between checkouts on Windows and elsewhere.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def baseline() -> set:
    if _sha(BASELINE) != BASELINE_SHA256:
        raise ValueError(
            f"{BASELINE.name} was edited. It is the closed list of functions that "
            "predate the acceptance standard. A new function needs a card."
        )
    return set(BASELINE.read_text(encoding="utf-8").split())


@functools.lru_cache(maxsize=None)
def _old_options() -> Dict[str, Dict[str, List[str]]]:
    """function -> argument -> the choices it had, as ``repr`` strings."""
    if _sha(OLD_OPTIONS) != OLD_OPTIONS_SHA256:
        raise ValueError(
            f"{OLD_OPTIONS.name} was edited. It is the closed list of options that "
            "predate the acceptance standard. A new option needs a card."
        )
    out: Dict[str, Dict[str, List[str]]] = {}
    for line in OLD_OPTIONS.read_text(encoding="utf-8").splitlines():
        name, param, *choices = line.split("\t")
        out.setdefault(name, {})[param] = choices
    return out


def new_options(name: str) -> Dict[str, Dict[str, Any]]:
    """What an older estimator accepts today and did not on 2026-12-24.

    A new argument comes with all its choices, an old one with the added ones,
    whether they were added to the schema, the documentation or the code.
    """
    before = _old_options().get(name, {})
    out: Dict[str, Dict[str, Any]] = {}
    for param, info in _parameters(name).items():
        if param not in before:
            out[param] = info
        else:
            added = [c for c in info["choices"] if repr(c) not in before[param]]
            if added:
                out[param] = {**info, "choices": added}
    return out


def load_cards(directory: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((directory or CARD_DIR).glob("*.json"))
    }


def _split(ids: Any) -> List[str]:
    return [ids] if isinstance(ids, str) else list(ids or [])


def _filled(value: Any) -> bool:
    text = " ".join(map(str, value)) if isinstance(value, list) else str(value or "")
    return bool(text.strip()) and "TODO" not in text


def _test_node(test_id: str) -> Optional[ast.AST]:
    """The function behind ``file::test`` or ``file::Class::test``."""
    file, *names = test_id.partition("[")[0].split("::")
    path = ROOT / file
    if not names or not path.is_file():
        return None
    node: Any = ast.parse(path.read_text(encoding="utf-8"))
    for name in names:
        node = next(
            (n for n in node.body if getattr(n, "name", None) == name),
            None,
        )
        if node is None:
            return None
    return node if isinstance(node, ast.FunctionDef) else None


def _loose_checks(node: ast.AST) -> List[str]:
    """Comparisons the probe cannot measure, which could hide a gap."""
    found = []
    for item in ast.walk(node):
        if isinstance(item, ast.Call):
            name = getattr(item.func, "attr", getattr(item.func, "id", ""))
            if name in _LOOSE_CALLS:
                found.append(f"line {item.lineno}: {name}")
        elif isinstance(item, ast.Compare) and isinstance(
            item.ops[0], (ast.Lt, ast.LtE)
        ):
            right = item.comparators[0]
            if isinstance(right, ast.Constant) and isinstance(right.value, float):
                if TARGET < right.value < 0.5:
                    found.append(f"line {item.lineno}: < {right.value:g}")
    return found


def _entries(card: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any], bool]]:
    """(where, entry with evidence, whether it must agree to 1e-6)."""
    for program in PROGRAMS:
        meta = (card.get("programs") or {}).get(program) or {}
        if meta.get("status") in RUN:
            yield program, meta, meta["status"] == "compared"
        for i, exc in enumerate(meta.get("exceptions") or []):
            yield f"{program}.exceptions[{i}]", exc, exc.get("kind") == "convention"
    if card.get("known_truth"):
        yield "known_truth", {"evidence": card["known_truth"]}, False


def _evidence_ids(card: Dict[str, Any]) -> List[str]:
    ids: List[str] = []
    for _, entry, _ in _entries(card):
        ids += [i for i in _split(entry.get("evidence")) if i not in ids]
    return ids


def _input_files(card: Dict[str, Any]) -> List[str]:
    files = {i.partition("::")[0] for i in _evidence_ids(card)}
    for program in PROGRAMS:
        meta = (card.get("programs") or {}).get(program) or {}
        files |= set(_split(meta.get("fixtures")) + _split(meta.get("generator")))
    return sorted(files)


def _results(measured: Dict[str, Any], test_id: str) -> List[Dict[str, Any]]:
    """The record of one id, all its parametrised cases included."""
    return [
        rec
        for node, rec in measured.get("tests", {}).items()
        if node == test_id or node.startswith((test_id + "[", test_id + "::"))
    ]


_QUOTED = re.compile(
    r"""(?<![\w'"])(['"])([A-Za-z][\w.+-]*(?: [a-z][\w-]*| <\w+>)?)\1(?!\w)"""
)
_DOC_ENTRY = re.compile(r"^(\*{0,2}\w+(?:, \*{0,2}\w+)*)\s*:")


def _doc_entries(doc: str) -> Dict[str, str]:
    """Argument -> its entry in the ``Parameters`` section of a docstring."""
    out: Dict[str, List[str]] = {}
    current: List[str] = []
    for line in doc.splitlines():
        entry = _DOC_ENTRY.match(line)
        if entry:
            current = []
            for param in entry.group(1).split(","):
                out[param.strip(" *")] = current
            current.append(line[entry.end() :])
        elif line[:1].isspace() or not line.strip():
            current.append(line)
        else:
            current = []
    return {param: "\n".join(lines) for param, lines in out.items()}


def _compared_literals(func: Any) -> Dict[str, set]:
    """Name -> the strings the function's own source compares it with."""
    out: Dict[str, set] = {}
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            values = {
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            }
            for name in names:
                out.setdefault(name, set()).update(v for v in values if v)
    return out


def _schema_choices(prop: Dict[str, Any]) -> List[Any]:
    """Every ``enum`` of a schema, those of its alternatives included."""
    out = list(prop.get("enum", []))
    for part in [*prop.get("anyOf", []), prop.get("items")]:
        if isinstance(part, dict):
            out += [c for c in _schema_choices(part) if c not in out]
    return [c for c in out if c is not None]


def _takes_text(prop: Dict[str, Any]) -> bool:
    types = [prop, *prop.get("anyOf", [])]
    return any("string" in str(t.get("type")) for t in types)


def _parameters(name: str) -> Dict[str, Dict[str, Any]]:
    """Argument -> its default and its choices.

    ``listed`` says whether the schema lists the choices. Where it does not (a
    bandwidth is a number or a rule's name, a grammar, a value checked deep in
    a helper), they are the words its documentation quotes and the strings the
    function compares it with. Column names have no choices.
    """
    import statspai as sp

    schema = sp.function_schema(name).get("parameters", {}).get("properties", {})
    try:
        signature = inspect.signature(getattr(sp, name)).parameters
    except (TypeError, ValueError):
        signature = {}
    func = inspect.unwrap(getattr(sp, name))
    docs, literals = _doc_entries(inspect.getdoc(func) or ""), _compared_literals(func)
    out: Dict[str, Dict[str, Any]] = {}
    for param in dict.fromkeys([*signature, *schema]):
        sig = signature.get(param)
        if sig is not None and sig.kind in (sig.VAR_POSITIONAL, sig.VAR_KEYWORD):
            continue
        prop = schema.get(param, {})
        choices = _schema_choices(prop)
        default = sig.default if sig is not None else prop.get("default")
        if not choices and (prop.get("type") == "boolean" or isinstance(default, bool)):
            choices = [True, False]
        listed = bool(choices)
        text = isinstance(default, str) or _takes_text(prop)
        if not listed and text and "x-statspai-role" not in prop:
            quoted = _QUOTED.findall(prop.get("description", ""))
            quoted += _QUOTED.findall(docs.get(param, ""))
            choices = sorted({word for _, word in quoted} | literals.get(param, set()))
        out[param] = {
            "listed": listed,
            "default": None if default is inspect.Parameter.empty else default,
            "required": default is inspect.Parameter.empty,
            "choices": choices,
        }
    return out


def _used(choice: Any, seen: set) -> bool:
    """Whether a call passed ``choice``; ``'cluster <column>'`` is a pattern."""
    if isinstance(choice, str) and " <" in choice:
        stem = repr(choice.partition("<")[0])[:-1]
        return any(value.startswith(stem) for value in seen)
    return repr(choice) in seen


def uncovered_options(
    params: Dict[str, Dict[str, Any]], calls: List[Dict[str, str]], exempt: Dict
) -> List[str]:
    """Arguments and choices no compared call used and no line excuses."""
    missing = []
    for param, info in params.items():
        if param in exempt:
            continue
        default = repr(info["default"])
        seen = {c.get(param, default) for c in calls}
        if info["choices"]:
            for choice in info["choices"]:
                key = f"{param}={choice}"
                if not _used(choice, seen) and key not in exempt:
                    missing.append(key)
        elif not info["required"] and seen <= {default}:
            missing.append(param)
    return missing


def _check_program(name: str, program: str, meta: Dict[str, Any]) -> List[str]:
    status = meta.get("status")
    if status not in STATUSES:
        return [f"{program}: status {status!r}, expected one of {sorted(STATUSES)}"]
    problems = [
        f"{program}: {key!r} is empty"
        for key in STATUSES[status]
        if not _filled(meta.get(key))
    ]
    if "searched" in STATUSES[status]:
        looked = str(meta.get("searched", "")).lower()
        problems += [
            f"{program}: 'searched' does not say what {place} returned"
            for place in SEARCHED_IN[program]
            if place not in looked
        ]
    if status in RUN:
        suffix = {"R": (".r",), "Stata": (".do",)}[program]
        for gen in _split(meta.get("generator")):
            if not gen.lower().endswith(suffix):
                problems.append(f"{program}: {gen} is not a {program} script")
    kinds = [status] if status in RUN else []
    for i, exc in enumerate(meta.get("exceptions") or []):
        where = f"{program}.exceptions[{i}]"
        kinds.append(exc.get("kind"))
        if status != "compared":
            problems.append(f"{where}: exceptions belong to a 'compared' program")
        if exc.get("kind") not in EXCEPTION_KINDS:
            problems.append(f"{where}: kind {exc.get('kind')!r}")
        problems += [
            f"{where}: {key!r} is empty"
            for key in ("quantity", "reason", "evidence")
            if not _filled(exc.get(key))
        ]
        if exc.get("kind") == "convention" and "=" not in str(exc.get("switch", "")):
            problems.append(
                f"{where}: no 'switch' argument to the {program} convention"
            )
    if "stochastic" in kinds and not _SEEDS & set(_parameters(name)):
        problems.append(
            f"{program}: 'stochastic', but the function takes no seed and so draws "
            "nothing at random"
        )
    return problems


def check_card(
    name: str,
    card: Dict[str, Any],
    options: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
    """Everything that keeps ``name`` from being accepted.

    ``options`` limits the card to the new options of an older function.
    """
    from statspai.parity import _stratum

    if "not_numeric" in card:
        if _stratum(name) == "estimator":
            return [
                "'not_numeric', but the registry counts it as an estimator. Compare "
                "it, or list it with its reason in "
                "_parity_taxonomy.NON_NUMERIC_CALLABLES"
            ]
        return [] if _filled(card["not_numeric"]) else ["'not_numeric' gives no reason"]

    problems: List[str] = []
    exempt = card.get("options_not_compared") or {}
    empty = sorted(k for k, v in exempt.items() if not _filled(v))
    if empty:
        return [f"options_not_compared gives no reason for {empty}"]
    if options is not None and not uncovered_options(options, [], exempt):
        return []  # every new option is excused, so nothing is left to compare
    programs = card.get("programs") or {}
    for program in PROGRAMS:
        problems += _check_program(name, program, programs.get(program) or {})
    if problems:
        return problems

    compared = [p for p in PROGRAMS if programs[p]["status"] in RUN]
    if not compared and not _filled(card.get("known_truth")):
        problems.append(
            "neither program computes this, so 'known_truth' must name a test "
            "against a known answer"
        )
    if compared:
        ids = set(_evidence_ids(card))
        for quantity in QUANTITIES:
            value = str((card.get("quantities") or {}).get(quantity) or "")
            if value.startswith("none:") and _filled(value[5:]):
                continue
            if value not in ids:
                problems.append(
                    f"quantities.{quantity}: name the evidence test that compares it, "
                    "or 'none: <why the function reports none>'"
                )

    for test_id in _evidence_ids(card):
        if _test_node(test_id) is None:
            problems.append(f"{test_id} is not a test function")
    for rel in _input_files(card):
        if not (ROOT / rel).is_file():
            problems.append(f"{rel} does not exist")
    if problems:
        return problems

    measured = card.get("measured") or {}
    hint = f"run `python scripts/parity_acceptance.py --measure {name}`"
    if not measured:
        return [f"never measured; {hint}"]
    now = {rel: _sha(ROOT / rel) for rel in _input_files(card)}
    moved = sorted(k for k, v in now.items() if measured.get("inputs", {}).get(k) != v)
    if moved:
        return [f"changed since it was measured: {moved}; {hint}"]

    calls = measured.get("calls", [])
    if not calls:
        problems.append(f"no evidence test calls sp.{name} and compares a number")
    for where, entry, strict in _entries(card):
        for test_id in _split(entry["evidence"]):
            runs = _results(measured, test_id)
            if not runs or any(r.get("outcome") != "passed" for r in runs):
                problems.append(f"{where}: {test_id} did not pass (a skip is no pass)")
                continue
            if not any(r["n"] for r in runs):
                problems.append(
                    f"{where}: {test_id} compares no number through assert_allclose "
                    "or pytest.approx"
                )
            worst = max(r["worst"] for r in runs)
            if strict and worst > TARGET:
                problems.append(
                    f"{where}: {test_id} is off by {worst:.1e}, above {TARGET:g}"
                )
            loose = _loose_checks(_test_node(test_id)) if strict else []
            if loose:
                problems.append(
                    f"{where}: {test_id} has checks that hide the size of a gap "
                    f"({'; '.join(loose)}); use assert_allclose"
                )
        if entry.get("kind") == "convention":
            arg = entry["switch"].partition("=")[0].strip()
            if not any(arg in call for call in calls):
                problems.append(f"{where}: no evidence call passes {arg}=")
    unread = sorted(set(measured.get("unread", [])))
    if unread:
        problems.append(f"no evidence test reads {unread}")
    if compared or options is not None:
        wanted = _parameters(name) if options is None else options
        missing = uncovered_options(wanted, calls, exempt)
        if missing:
            problems.append(
                "no compared call uses these arguments or choices, and "
                f"options_not_compared does not excuse them: {missing}"
            )
    return problems


def _listed(options: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        text
        for param, info in options.items()
        for text in ([f"{param}={c}" for c in info["choices"]] or [param])
    ]


def gaps(names: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
    """Every function that fails the standard, with the reasons."""
    import statspai as sp
    from statspai.parity import _stratum

    old, cards = baseline(), load_cards()
    registered = set(sp.list_functions())
    out: Dict[str, List[str]] = {}
    for name in sorted(cards):
        if name not in registered:
            out[name] = ["has a card but is not registered"]
    for name in sorted(names if names is not None else registered):
        if inspect.isclass(getattr(sp, name, None)):
            # a class needs no card, but the one it has must hold
            if name in cards:
                problems = check_card(
                    name, cards[name], new_options(name) if name in old else None
                )
                if problems:
                    out[name] = problems
            continue
        if name in old:
            if _stratum(name) != "estimator":
                continue
            options = new_options(name)
            if not options:
                if name in cards:
                    out[name] = ["has a card but no option newer than the standard"]
                continue
            problems = (
                check_card(name, cards[name], options)
                if name in cards
                else [
                    f"new options {_listed(options)} without an acceptance card; run "
                    f"`python scripts/parity_acceptance.py --new {name}`"
                ]
            )
            if problems:
                out[name] = problems
            continue
        if name not in cards:
            out[name] = [
                f"no acceptance card; run `python scripts/parity_acceptance.py "
                f"--new {name}`"
            ]
            continue
        problems = check_card(name, cards[name])
        if problems:
            out[name] = problems
    return out


# --------------------------------------------------------------------------- #
#  Measuring
# --------------------------------------------------------------------------- #
def measure(name: str, card: Dict[str, Any]) -> Dict[str, Any]:
    """Run the evidence tests under the probe and return ``measured``."""
    ids = _evidence_ids(card)
    if not ids:
        raise SystemExit(f"{name}: the card names no evidence test")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "probe.json"
        env = dict(os.environ, STATSPAI_SKIP_RUST="1")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), str(ROOT / "scripts"), env.get("PYTHONPATH", "")]
        )
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", "-o", "addopts="]
            + ["-p", "no:cacheprovider", "-p", "no:xdist", "-p", "_parity_probe"]
            + ["--probe-function", name, "--probe-out", str(out), *ids],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        if not out.is_file():
            raise SystemExit(run.stdout[-3000:] + run.stderr[-3000:])
        if run.returncode:
            print(run.stdout[-3000:])
        raw = json.loads(out.read_text(encoding="utf-8"))
    fixtures = {
        f
        for p in PROGRAMS
        for f in _split(((card.get("programs") or {}).get(p) or {}).get("fixtures"))
    }
    calls = [json.loads(c) for c in sorted({json.dumps(c) for c in raw["calls"]})]
    return {
        "tests": {k: raw["tests"][k] for k in sorted(raw["tests"])},
        "calls": calls,
        "unread": sorted(fixtures - set(raw["opened"])),
        "inputs": {
            rel: _sha(ROOT / rel)
            for rel in _input_files(card)
            if (ROOT / rel).is_file()
        },
    }


def write_card(name: str, card: Dict[str, Any]) -> Path:
    path = CARD_DIR / f"{name}.json"
    path.write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def blank_card() -> Dict[str, Any]:
    program = {
        "status": "compared",
        "reference": "TODO package::function or command",
        "version": "TODO",
        "evidence": ["TODO tests/reference_parity/test_x.py::test_y"],
        "fixtures": ["TODO tests/reference_parity/_fixtures/x_R.json"],
        "generator": "TODO the script that wrote the fixture",
    }
    return {
        "programs": {p: dict(program) for p in PROGRAMS},
        "quantities": {q: "TODO evidence id, or none: why" for q in QUANTITIES},
        "options_not_compared": {},
    }


# --------------------------------------------------------------------------- #
#  What the parity index reads
# --------------------------------------------------------------------------- #
def _worst(card: Dict[str, Any]) -> float:
    return max(
        (
            r["worst"]
            for _, entry, strict in _entries(card)
            if strict
            for test_id in _split(entry["evidence"])
            for r in _results(card["measured"], test_id)
        ),
        default=0.0,
    )


def new_function_cards() -> Dict[str, Dict[str, Any]]:
    """The cards the ledgers read; older functions have entries already."""
    old = baseline()
    return {n: c for n, c in load_cards().items() if n not in old}


def ledger_entries(cards: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The four ledgers' entries for carded functions, keyed by ledger."""
    out: Dict[str, Dict[str, Any]] = {
        "promotions": {},
        "ceiling": {},
        "residuals": {},
        "second_side": {},
    }
    for name, card in cards.items():
        if "not_numeric" in card:
            continue
        progs = card["programs"]
        run = [p for p in PROGRAMS if progs[p]["status"] in RUN]
        if not run:
            statuses = {progs[p]["status"] for p in PROGRAMS}
            kind = "no_reference"
            if "waived" in statuses:
                kind = "reference_unavailable"
            elif "not_comparable" in statuses:
                kind = "different_estimand"
            out["ceiling"][name] = {
                "kind": kind,
                "reason": " ".join(
                    progs[p].get("reason") or f"No {p} implementation was found."
                    for p in PROGRAMS
                ),
                "checked": " ".join(
                    f"{p}: {progs[p].get('searched') or progs[p].get('reason')}"
                    for p in PROGRAMS
                ),
                "evidence": "; ".join(_split(card["known_truth"])),
            }
            continue
        if "measured" not in card:
            raise ValueError(
                f"the acceptance card of {name!r} was never measured; run "
                f"`python scripts/parity_acceptance.py --measure {name}`"
            )
        # Differences that no argument removes, with the test that shows why.
        open_ends = [
            {**progs[p], "kind": progs[p]["status"]}
            for p in run
            if progs[p]["status"] != "compared"
        ] + [
            e
            for p in run
            for e in progs[p].get("exceptions") or []
            if e["kind"] != "convention"
        ]
        only_random = all(progs[p]["status"] == "stochastic" for p in run)
        entry = {
            "status": "aligned" if open_ends else "bit-exact",
            "reference": "; ".join(f"{p} {progs[p]['reference']}" for p in run),
            "reference_versions": {p: progs[p]["version"] for p in run},
            "tolerance": f"1e-6 relative (observed {_worst(card):.1e})",
            "sides": ["py", *run],
            "test": sorted(
                (f for f in _input_files(card) if f.startswith("tests/")),
                key=lambda f: (not f.endswith(".py"), f),
            ),
            "note": card.get("note", "Accepted under the 2026-12-24 standard."),
        }
        if only_random:
            entry["evidence_grade"] = "T3"
        out["promotions"][name] = entry
        if open_ends and not only_random:
            out["residuals"][name] = {
                "kind": open_ends[0]["kind"],
                "worst": None,
                "reason": " ".join(e["reason"] for e in open_ends),
                "evidence": "; ".join(
                    i for e in open_ends for i in _split(e["evidence"])
                ),
            }
        for p in PROGRAMS:
            if p in run:
                continue
            found_none = progs[p]["status"] == "no_reference"
            out["second_side"][name] = {
                "side": p,
                "status": "no_reference" if found_none else "not_comparable",
                "reason": progs[p].get("reason") or f"No {p} implementation was found.",
                **({"searched": progs[p]["searched"]} if found_none else {}),
            }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--new", metavar="NAME")
    group.add_argument("--measure", metavar="NAME", nargs="+")
    group.add_argument("--stale", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))

    if args.new:
        if (CARD_DIR / f"{args.new}.json").exists():
            parser.error(f"{args.new} already has a card")
        if args.new in baseline():
            options = new_options(args.new)
            if not options:
                parser.error(f"{args.new} has no option newer than the standard")
            print(f"compare the new options: {_listed(options)}")
        print(f"wrote {write_card(args.new, blank_card())}")
        return 0

    cards = load_cards()
    names = args.measure or []
    if args.stale:
        names = [
            n
            for n, c in cards.items()
            if _evidence_ids(c)
            and any(
                not (ROOT / rel).is_file()
                or (c.get("measured") or {}).get("inputs", {}).get(rel)
                != _sha(ROOT / rel)
                for rel in _input_files(c)
            )
        ]
    for name in names:
        if name not in cards:
            parser.error(f"no card for {name}")
        cards[name]["measured"] = measure(name, cards[name])
        write_card(name, cards[name])

    failed = gaps(names if args.measure else None)
    for name, problems in failed.items():
        print(f"NOT ACCEPTED {name}")
        for problem in problems:
            print(f"  - {problem}")
    if not failed:
        print("parity acceptance: every new function and option meets the standard")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
