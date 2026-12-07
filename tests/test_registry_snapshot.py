"""Registry fields without the full registry build.

``describe_function`` builds the whole registry first (~20 s in a fresh
interpreter). ``sp.result_card`` and the MCP citation block read
``schemas/registry_views.json`` instead while the registry is unbuilt;
these tests pin that the snapshot answers exactly what the live registry
would, and that it steps aside when it should.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

import statspai as sp
from statspai import _registry_snapshot as snap


def _fresh(code: str, **env: str) -> dict:
    """Run ``code`` in a new interpreter; it prints one JSON line."""
    import os

    full = dict(os.environ)
    full.update(env)
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=full,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


_CARD = """
    import json, warnings
    import numpy as np, pandas as pd
    import statspai as sp
    from statspai import registry
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "y": 1 + 2 * x + rng.normal(size=200)})
    fit = sp.regress("y ~ x", data=df)
    card = sp.result_card(fit)
    built = registry._FULL_REGISTRY_BUILT
    live = sp.describe_function("regress")
    print(json.dumps({
        "built_by_card": built,
        "card_assumptions": card["assumptions"].get("identifying"),
        "live_assumptions": list(live["assumptions"]),
        "card_limitations": card["limitations"],
        "card_after_build": sp.result_card(fit)["limitations"],
    }))
"""


def test_card_reads_the_snapshot_without_building_the_registry():
    out = _fresh(_CARD)
    assert out["built_by_card"] is False
    assert out["card_assumptions"] == out["live_assumptions"]
    assert out["card_limitations"] == out["card_after_build"]


def test_switching_the_snapshot_off_builds_the_registry():
    out = _fresh(_CARD, STATSPAI_MCP_SCHEMA_SNAPSHOT="0")
    assert out["built_by_card"] is True
    assert out["card_assumptions"] == out["live_assumptions"]


def test_snapshot_steps_aside_once_the_registry_is_built():
    from statspai import registry

    registry._ensure_full_registry()
    assert snap.snapshot_view("regress") is None


def test_snapshot_of_another_version_is_ignored(tmp_path, monkeypatch):
    real = snap._load.__wrapped__()
    assert real is not None  # the shipped file matches this version
    fake = tmp_path / "statspai"
    (fake / "schemas").mkdir(parents=True)
    (fake / "schemas" / snap.SNAPSHOT_FILE).write_text(
        json.dumps({"statspai_version": "0.0.1", "functions": {"regress": {}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(snap, "__file__", str(fake / "_registry_snapshot.py"))
    assert snap._load.__wrapped__() is None


@pytest.mark.parametrize("name", ["regress", "callaway_santanna", "rdrobust"])
def test_snapshot_matches_describe_function(name):
    """Spot check; ``dump_schemas.py --check`` compares every entry."""
    views = snap._load.__wrapped__()
    assert views is not None
    live = sp.describe_function(name)
    expected = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in ((k, live.get(k)) for k in snap.SNAPSHOT_FIELDS)
        if v not in (None, "", [], ())
    }
    assert views[name] == expected


def test_batched_lazy_exports_keep_one_object_per_function():
    """``sp.f`` and its defining module's ``f`` stay the same wrapper."""
    import importlib
    import inspect

    from statspai import _frame_input

    sp._resolve_lazy_attrs()
    checked = 0
    for name, (modpath, attr) in sp._LAZY_ATTRS.items():
        obj = vars(sp).get(name)
        if not inspect.isfunction(obj):
            continue
        module = importlib.import_module(f"statspai.{modpath}")
        assert getattr(module, attr) is obj, name
        assert getattr(obj, _frame_input.ATTR, None) is not None, name
        checked += 1
    assert checked > 100


def test_citation_keys_are_the_same_from_the_snapshot():
    out = _fresh("""
        import json
        from statspai import registry
        from statspai.agent._enrichment import _bib_keys_from_reference
        names = ["callaway_santanna", "rdrobust", "synth", "regress"]
        before = {n: _bib_keys_from_reference(n) for n in names}
        built = registry._FULL_REGISTRY_BUILT
        registry._ensure_full_registry()
        after = {n: _bib_keys_from_reference(n) for n in names}
        print(json.dumps({"built": built, "before": before, "after": after}))
        """)
    assert out["built"] is False
    assert out["before"] == out["after"]
    assert any(out["after"].values())  # the check compares real keys
