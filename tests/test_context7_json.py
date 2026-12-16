"""context7.json tells coding agents how to call StatsPAI; keep it true."""

import json
import re
from pathlib import Path

import statspai as sp

CONFIG = Path(__file__).resolve().parents[1] / "context7.json"


def _config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_context7_fields_within_limits():
    cfg = _config()
    assert len(cfg["projectTitle"]) <= 100
    assert len(cfg["description"]) <= 500


def test_context7_rules_name_real_functions():
    names = set()
    for rule in _config()["rules"]:
        names.update(re.findall(r"\bsp\.([A-Za-z_][A-Za-z0-9_]*)", rule))
    assert names
    missing = sorted(n for n in names if not callable(getattr(sp, n, None)))
    assert missing == []
