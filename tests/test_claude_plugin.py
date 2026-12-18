"""The Claude Code plugin in ``plugins/statspai``.

* The generated files (manifests, the MCP pin, the skill copy) match what
  ``scripts/build_claude_plugin.py`` writes: an edit to the packaged skill
  or a version bump fails here until the script is rerun.
* The hook script uses the standard library only (it runs on whatever
  ``python3`` the machine has) and always exits 0.
* ``session-start`` exports ``STATSPAI_GUARD`` through ``CLAUDE_ENV_FILE``
  and keeps a value the user set.
* ``post-tool-use`` reads the lines ``sp.guard`` prints: the format the
  library writes is the format the hook parses (checked end to end).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "statspai"
HOOK = PLUGIN / "hooks" / "statspai_hook.py"
BUILD = ROOT / "scripts" / "build_claude_plugin.py"

if not (HOOK.exists() and BUILD.exists()):  # an sdist ships tests/ without them
    pytest.skip("the plugin sources are not in this tree", allow_module_level=True)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load(BUILD, "_build_claude_plugin")
hook = _load(HOOK, "_statspai_hook")


def _hook(event, payload, env=None):
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("STATSPAI_GUARD", "CLAUDE_ENV_FILE")
    }
    base.update(env or {})
    done = subprocess.run(
        [sys.executable, str(HOOK), event],
        input=payload if isinstance(payload, str) else json.dumps(payload),
        capture_output=True,
        text=True,
        env=base,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    if not done.stdout.strip():
        return None
    out = json.loads(done.stdout)["hookSpecificOutput"]
    return out["additionalContext"]


# ------------------------------------------------------------ generated files


def test_generated_files_are_in_sync():
    assert build.drift() == [], "run python scripts/build_claude_plugin.py"


def test_versions_pin_the_package_version():
    version = build.package_version()
    manifest = json.loads(
        (PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == version
    # The statspai-plugin marketplace lists this directory as plugin
    # "statspai"; the install command is /plugin install statspai@statspai.
    assert manifest["name"] == "statspai"
    # One marketplace only: users add brycewang-stanford/statspai-plugin.
    assert not (ROOT / ".claude-plugin" / "marketplace.json").exists()


def test_mcp_server_runs_from_the_lockfile():
    """The directory refuses ``uvx statspai==X``: uv run from uv.lock instead."""
    server = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))[
        "mcpServers"
    ]["statspai"]
    args = server["args"]
    assert server["command"] == "uv" and args[0] == "run"
    assert {"--frozen", "--isolated", "--no-build", "--no-config"} <= set(args)
    assert args[-1] == "${CLAUDE_PLUGIN_ROOT}/server.py"
    assert not any("==" in a for a in args)
    # Every variable in the command is CLAUDE_PLUGIN_ROOT (others block).
    for arg in args:
        assert "$" not in arg.replace("${CLAUDE_PLUGIN_ROOT}", "")
    assert "env" not in server
    # pyproject.toml and uv.lock pin the same release, and a lock exists
    # for a release no later than the package (the bump precedes --lock).
    pinned = build.locked_version()
    assert pinned is not None and build._lock_pins(ROOT) == pinned
    assert build.lock_issues() == []
    as_tuple = lambda v: tuple(int(x) for x in v.split(".")[:3])  # noqa: E731
    assert as_tuple(pinned) <= as_tuple(build.package_version())
    pyproject = (PLUGIN / "pyproject.toml").read_text(encoding="utf-8")
    assert "[build-system]" not in pyproject and "[tool" not in pyproject
    for banned in (".python-version", "requirements.txt", "setup.py", "uv.toml"):
        assert not (PLUGIN / banned).exists()


def test_plugin_files_fit_the_directory_limits():
    files = [
        p
        for p in PLUGIN.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
    ]
    assert len(files) <= 512
    for path in files:
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
            assert path.stat().st_size < 256 * 1024, path
    manifest = json.loads(
        (PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    icon = PLUGIN / manifest["icon"]
    assert icon.is_file() and icon.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for key in ("documentationUrl", "supportUrl", "privacyPolicyUrl"):
        assert manifest[key].startswith("https://")


def test_hooks_json_runs_the_bundled_script():
    hooks = json.loads((PLUGIN / "hooks" / "hooks.json").read_text(encoding="utf-8"))[
        "hooks"
    ]
    assert set(hooks) == {"SessionStart", "PostToolUse"}
    events = {"SessionStart": "session-start", "PostToolUse": "post-tool-use"}
    for event, groups in hooks.items():
        for group in groups:
            for entry in group["hooks"]:
                assert entry["type"] == "command"
                assert (
                    '"${CLAUDE_PLUGIN_ROOT}/hooks/statspai_hook.py"' in entry["command"]
                )
                assert entry["command"].count(events[event]) == 2  # python3 || python
    assert hooks["PostToolUse"][0]["matcher"] == "Bash|PowerShell"


def test_hook_script_uses_the_standard_library_only():
    tree = ast.parse(HOOK.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "json", "os", "shutil", "subprocess", "sys"}


# -------------------------------------------------------------- session-start


def test_session_start_exports_the_guard_once(tmp_path):
    env_file = tmp_path / "env.sh"
    env = {"CLAUDE_ENV_FILE": str(env_file), "CLAUDE_PROJECT_DIR": str(tmp_path)}
    text = _hook("session-start", {"cwd": str(tmp_path)}, env)
    assert "StatsPAI guard is on for this session (STATSPAI_GUARD=warn)" in text
    assert env_file.read_text(encoding="utf-8") == "export STATSPAI_GUARD=warn\n"
    _hook("session-start", {"cwd": str(tmp_path)}, env)  # resume / compact
    assert env_file.read_text(encoding="utf-8") == "export STATSPAI_GUARD=warn\n"


def test_session_start_keeps_the_users_value(tmp_path):
    env_file = tmp_path / "env.sh"
    env = {"CLAUDE_ENV_FILE": str(env_file), "STATSPAI_GUARD": "strict"}
    text = _hook("session-start", {}, env)
    assert "STATSPAI_GUARD=strict" in text and "refused" in text
    assert not env_file.exists()
    off = _hook(
        "session-start", {}, {"CLAUDE_ENV_FILE": str(env_file), "STATSPAI_GUARD": "off"}
    )
    assert "guard is off" in off
    bad = _hook("session-start", {}, {"STATSPAI_GUARD": "loud"})
    assert "not one of warn, strict or off" in bad


def test_session_start_without_env_file_says_how_to_switch_on(tmp_path):
    text = _hook(
        "session-start", {"cwd": str(tmp_path)}, {"CLAUDE_PROJECT_DIR": str(tmp_path)}
    )
    assert "could not set STATSPAI_GUARD" in text and "sp.guard()" in text


def test_probe_finds_this_interpreters_statspai():
    info = hook._probe(sys.executable)
    import statspai

    assert info["version"] is not None
    # The probe reads files, it does not import: the guard module is there.
    assert info["guard"] is True
    assert Path(statspai.__file__).parent.joinpath("smart", "guard.py").exists()


# -------------------------------------------------------------- post-tool-use


def _bash(stdout="", stderr=""):
    return {"tool_name": "Bash", "tool_response": {"stdout": stdout, "stderr": stderr}}


CLEAN = "[statspai guard] sp.feols | preflight PASS | audit report | checks 3/3"
FLAGGED = [
    "[statspai guard] sp.ivreg | preflight WARN | audit do_not_report | checks 0/2",
    "[statspai guard] sp.regress | preflight FAIL | raised ColumnNotFound",
    "[statspai guard] sp.did | preflight FAIL | refused (strict mode)",
    "[statspai guard] sp.regress | preflight WARN | data issues 2 | audit report"
    " | checks 3/3",
    "[statspai guard] sp.feols | preflight PASS | audit report_adjusted | checks 2/3",
]


def test_post_tool_use_is_silent_without_guard_lines_or_problems():
    assert _hook("post-tool-use", _bash("hello")) is None
    assert _hook("post-tool-use", _bash(stderr=CLEAN)) is None


@pytest.mark.parametrize("header", FLAGGED)
def test_post_tool_use_repeats_flagged_fits(header):
    text = _hook(
        "post-tool-use",
        _bash(stderr=CLEAN + "\n" + header + "\n[statspai guard]   detail"),
    )
    assert text.startswith("The StatsPAI guard flagged 1 of the 2 estimator call(s)")
    assert "- " + header[len("[statspai guard] ") :] in text
    assert "sp.feols | preflight PASS | audit report |" not in text


def test_post_tool_use_reminds_to_report_every_specification():
    lines = "\n".join([CLEAN] * (hook.MANY_FITS + 1))
    text = _hook("post-tool-use", _bash(lines))
    assert "fitted 11 models" in text and "sp.spec_curve" in text


def test_hook_never_fails_on_bad_input():
    assert _hook("post-tool-use", "not json") is None
    assert _hook("no-such-event", {}) is None


def test_library_output_is_what_the_hook_parses(tmp_path):
    """End to end: a guarded fit in a fresh process, its stderr to the hook."""
    script = tmp_path / "fit.py"
    script.write_text(
        "import numpy as np, pandas as pd, statspai as sp\n"
        "rng = np.random.default_rng(1)\n"
        "n = 300\n"
        "df = pd.DataFrame({'z': rng.normal(size=n), 'x': rng.normal(size=n)})\n"
        "df['d'] = 0.05 * df.z + rng.normal(size=n)\n"
        "df['y'] = 1 + 0.5 * df.d + 0.3 * df.x + rng.normal(size=n)\n"
        "sp.ivreg('y ~ x + (d ~ z)', data=df)\n"
        "sp.regress('y ~ x', data=df, robust='hc1')\n",
        encoding="utf-8",
    )
    env = dict(os.environ, STATSPAI_GUARD="warn")
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    headers = hook.guard_headers(done.stderr)
    assert [h.split(" | ")[0] for h in headers] == [
        "[statspai guard] sp.ivreg",
        "[statspai guard] sp.regress",
    ]
    text = _hook("post-tool-use", _bash(done.stdout, done.stderr))
    assert "flagged 1 of the 2" in text
    assert "sp.ivreg | preflight WARN | audit do_not_report" in text
