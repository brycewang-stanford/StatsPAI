"""Which options of the older estimators has no comparison test ever used?

New functions and options need an acceptance card (``parity_acceptance.py``).
What was there on 2026-12-24 is only graded by function. This script lists, for
those functions, the arguments and choices that no passing test mentioning R or
Stata has ever passed. Nothing found here is known to be wrong: it is unchecked.

    python scripts/option_coverage.py --run OUT      # run the tests (long)
    python scripts/option_coverage.py --report OUT   # list the gaps

A call through a dispatcher (``sp.did(method="cs")``) is credited to the
dispatcher only, and an option that a script outside pytest compares (Track A)
is not seen, so the list can name an option that is covered. Once an option is
judged, its verdict goes into ``scripts/parity_options`` and it leaves the list.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import parity_acceptance as pa  # noqa: E402
import parity_options_ledger as ledger  # noqa: E402

#: Arguments that cannot change a number, or only name a column or the output.
PLUMBING = re.compile(
    r"^(data|df|verbose|progress\w*|show_progress|n_jobs|cores|quiet|title|name|"
    r"label\w*|ax|figsize|color\w*|backend|engine|missing|seed|random_state|rng|"
    r"output|filename|path|digits|fmt|threads|callback|print\w*|plot\w*)$"
)


def watched() -> List[str]:
    return sorted(pa._old_options())


def test_files() -> List[str]:
    out = []
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        if "coverage_monte_carlo" in path.parts:
            continue
        if re.search(r"Stata|\bR\b", path.read_text(encoding="utf-8")):
            out.append(path.relative_to(ROOT).as_posix())
    return out


def run(out: Path, workers: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPTION_SCAN_NAMES=json.dumps(watched()))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts")])
    listing = out / "files.txt"
    listing.write_text("\n".join(test_files()), encoding="utf-8")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "_option_scan_plugin"]
    cmd += ["--scan-out", str(out), "-n", str(workers), "--dist", "loadfile"]
    return subprocess.call(cmd + [f"@{listing}"], cwd=ROOT, env=env)


def load(out: Path, key: str) -> Dict[str, Dict[str, Set[str]]]:
    """function -> argument -> values, over all workers and files."""
    seen: Dict[str, Dict[str, Set[str]]] = {}
    for file in out.glob("*.json"):
        payload = json.loads(file.read_text(encoding="utf-8"))
        for name, files in payload[key].items():
            slot = seen.setdefault(name, {})
            for params in files.values():
                for param, values in params.items():
                    slot.setdefault(param, set()).update(values)
    return seen


def compared_functions() -> Set[str]:
    """Estimators with an R or Stata comparison of their own."""
    import statspai as sp

    out = set()
    for name in watched():
        record = sp.parity_status(name)
        text = json.dumps(record, default=str)
        if record.get("status") not in (None, "unverified") and not record.get(
            "no_cross_language"
        ):
            if re.search(r"Stata|\bR\b", text):
                out.add(name)
    return out


def gaps(seen: Dict[str, Dict[str, Set[str]]]) -> Dict[str, List[str]]:
    out = {}
    judged = ledger.load()
    for name in sorted(compared_functions()):
        used, missing = seen.get(name, {}), []
        for param, info in pa._parameters(name).items():
            if PLUMBING.match(param) or info["required"]:
                continue
            values = used.get(param, set()) | used.get(f"{param}[]", set())
            default = repr(info["default"])
            if info["choices"]:
                have = values | ({default} if name in seen else set())
                missing += [
                    f"{param}={c}" for c in info["choices"] if not pa._used(c, have)
                ]
            elif not (values - {default}):
                missing.append(param)
        out[name] = [m for m in missing if m not in judged.get(name, {})]
    return out


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if args.run:
        return run(args.run, args.workers)
    if not args.report:
        parser.error("give --run or --report")
    found = gaps(load(args.report, "called"))
    if args.json:
        args.json.write_text(json.dumps(found, indent=1), encoding="utf-8")
    for name, missing in sorted(found.items(), key=lambda kv: -len(kv[1])):
        if missing:
            print(f"{name} ({len(missing)}): {', '.join(missing)}")
    sizes = Counter(bool(m) for m in found.values())
    total = sum(map(len, found.values()))
    print(
        f"{sizes[False]} functions without a gap, {sizes[True]} with one, {total} gaps"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
