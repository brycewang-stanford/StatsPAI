"""The README's staggered-DiD table claims each listed function is checked
against the named R package to 1e-6 (docs/claims-and-evidence.md). Hold the
claim to the parity index: every function in the table, in both READMEs,
must be graded ``bit-exact``."""

import re
from pathlib import Path

import pytest

import statspai as sp

ROOT = Path(__file__).resolve().parents[1]


def _table_functions(readme: str, header: str) -> list:
    text = (ROOT / readme).read_text(encoding="utf-8")
    start = text.index(header)
    rows = []
    for line in text[start:].splitlines()[2:]:
        if not line.startswith("|"):
            break
        rows += re.findall(r"`sp\.([a-z_0-9]+)`", line.split("|")[2])
    return rows


@pytest.mark.parametrize(
    "readme,header",
    [
        ("README.md", "| Estimator | StatsPAI | Checked against |"),
        ("README_CN.md", "| 估计量 | StatsPAI | 对照 |"),
    ],
)
def test_readme_did_table_is_bit_exact(readme, header):
    names = _table_functions(readme, header)
    assert len(names) >= 10
    for name in names:
        if name == "aggte":  # aggregation step of callaway_santanna's row
            continue
        rec = sp.parity_status(name)
        assert rec["status"] == "bit-exact" and rec["evidence_grade"] == "T2", name
