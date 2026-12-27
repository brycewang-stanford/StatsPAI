"""Read and check ``scripts/parity_options``: one verdict per option.

python scripts/parity_options_ledger.py          # check, print the counts
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts" / "parity_options"

NEEDS = {
    "compared": ("reference", "worst", "evidence"),
    "convention": ("reference", "worst", "switch", "evidence"),
    "reference_numerics": ("reference", "reason", "evidence"),
    "equals": ("reason", "evidence"),
    "known_truth": ("reason", "evidence"),
    "refused": ("evidence",),
    "stochastic": ("reason",),
    "no_reference": ("reason",),
    "different": ("reference", "reason"),
    "not_numeric": ("reason",),
}
FIELDS = {"status", "reference", "worst", "switch", "reason", "evidence"}


def load(folder: Path = FOLDER) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """function -> option -> verdict, over all files."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.json")):
        for name, options in json.loads(path.read_text(encoding="utf-8")).items():
            slot = out.setdefault(name, {})
            for key, verdict in options.items():
                if key in slot:
                    raise ValueError(f"{path.name}: {name} {key} is judged twice")
                slot[key] = verdict
    return out


def _test_exists(node: str, sources: Dict[str, str]) -> bool:
    file, _, rest = node.partition("::")
    if file not in sources:
        path = ROOT / file
        sources[file] = path.read_text(encoding="utf-8") if path.is_file() else ""
    if not rest:
        return False
    return all(
        re.search(rf"^\s*(def|class) {re.escape(part)}\b", sources[file], re.M)
        for part in re.sub(r"\[.*", "", rest).split("::")
    )


def problems(
    ledger: Dict[str, Dict[str, Dict[str, Any]]], parameters: Any
) -> List[str]:
    """What is wrong with the entries. ``parameters(name)`` gives the arguments."""
    out: List[str] = []
    sources: Dict[str, str] = {}
    for name, options in ledger.items():
        known = parameters(name)
        if not known:
            out.append(f"{name}: not a public function")
            continue
        for key, v in options.items():
            where = f"{name} {key}"
            if key.partition("=")[0] not in known:
                out.append(f"{where}: no such argument")
            status = v.get("status")
            if status not in NEEDS:
                out.append(f"{where}: unknown status {status!r}")
                continue
            for field in NEEDS[status]:
                if v.get(field) is None or not str(v[field]).strip():
                    out.append(f"{where}: {status} needs {field}")
            if set(v) - FIELDS:
                out.append(f"{where}: unknown fields {sorted(set(v) - FIELDS)}")
            if status in ("compared", "convention"):
                worst = v.get("worst")
                if not isinstance(worst, (int, float)) or not 0 <= worst <= 1e-6:
                    out.append(f"{where}: worst must be a number <= 1e-6")
                if not re.search(r"\bR\b|Stata", str(v.get("reference"))):
                    out.append(f"{where}: reference must name R or Stata")
            for node in filter(None, re.split(r";\s*", v.get("evidence") or "")):
                if not _test_exists(node, sources):
                    out.append(f"{where}: no such test {node}")
    return out


def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import parity_acceptance as pa

    def parameters(name: str) -> Any:
        try:
            return pa._parameters(name)
        except Exception:
            return {}

    ledger = load()
    found = problems(ledger, parameters)
    print("\n".join(found))
    counts = Counter(v.get("status") for o in ledger.values() for v in o.values())
    print(f"{sum(counts.values())} verdicts on {len(ledger)} functions: {dict(counts)}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
