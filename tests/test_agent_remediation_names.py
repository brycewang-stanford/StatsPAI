"""Remediation hints must name functions StatsPAI has.

An agent that hits an error is told what to call next. A hint that names a
missing function (``sp.cem``, ``sp.synthdid`` and five others did until
2026-12-16) sends the agent on a dead call.
"""

from __future__ import annotations

import re

import statspai as sp
from statspai.agent import REMEDIATIONS


def test_remediation_hints_name_functions_that_exist():
    missing = set()
    for rule in REMEDIATIONS:
        text = " ".join(str(rule.get(k, "")) for k in ("diagnosis", "fix"))
        for name in re.findall(r"\bsp\.([A-Za-z_][A-Za-z0-9_]*)", text):
            if not hasattr(sp, name):
                missing.add(name)
    assert not missing, sorted(missing)
