"""Claude Code hooks of the StatsPAI plugin.

Two events, both read as JSON on standard input:

``session-start``
    Switches the StatsPAI guard on for every command the agent runs, by
    appending ``export STATSPAI_GUARD=warn`` to the file Claude Code names in
    ``CLAUDE_ENV_FILE``. A value the user set already is kept. Then tells the
    agent what the guard prints and how to act on it, and which Python on
    this machine has a StatsPAI that has the guard.

``post-tool-use``
    Reads the output of a shell command. When the guard flagged a fit (a
    failed preflight, a refused or failing call, an audit that says not to
    report the conventional result), repeats those lines to the agent as
    context it must act on.

The work around each estimator call (preflight on the data, audit of the
result) happens inside the user's Python process, in ``statspai`` itself:
see ``sp.guard``. This script only switches it on and reads what it printed,
so it needs nothing but the standard library and runs on any ``python3``
from 3.8. It always exits 0 and never blocks a tool call.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

PREFIX = "[statspai guard]"
ENV = "STATSPAI_GUARD"
#: Audit actions that need the agent's attention before it reports.
ATTENTION_ACTIONS = (
    "do_not_report",
    "report_adjusted",
    "report_with_caveat",
    "review_failed_checks",
)
#: Fits in one command above which the agent is reminded to report them all.
MANY_FITS = 10
MAX_SCAN = 400_000
MAX_LINES = 12
PROBE_TIMEOUT = 6.0

_PROBE = r"""
import importlib.util, json, os, re, sys
out = {"python": sys.executable, "version": None, "guard": False}
spec = importlib.util.find_spec("statspai")
if spec is not None and spec.origin:
    here = os.path.dirname(spec.origin)
    out["guard"] = os.path.exists(os.path.join(here, "smart", "guard.py"))
    try:
        with open(spec.origin, encoding="utf-8") as fh:
            m = re.search(r'^__version__ = ["\']([^"\']+)', fh.read(), re.M)
        out["version"] = m.group(1) if m else None
    except OSError:
        pass
    if out["version"] is None:
        try:
            import importlib.metadata as md
            out["version"] = md.version("statspai")
        except Exception:
            out["version"] = "unknown"
print(json.dumps(out))
"""

_MODES = {
    "1": "warn",
    "on": "warn",
    "true": "warn",
    "yes": "warn",
    "warn": "warn",
    "strict": "strict",
    "0": "off",
    "off": "off",
    "false": "off",
    "no": "off",
    "": "off",
}


# --------------------------------------------------------------------------
# session-start
# --------------------------------------------------------------------------


def _candidates(project_dir):
    """Interpreters the agent's commands are likely to run, best first."""
    seen = []
    roots = [project_dir] if project_dir else []
    for root in roots:
        for rel in (
            (".venv", "bin", "python"),
            ("venv", "bin", "python"),
            (".venv", "Scripts", "python.exe"),
            ("venv", "Scripts", "python.exe"),
        ):
            path = os.path.join(root, *rel)
            if os.path.isfile(path):
                seen.append(path)
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        for rel in (("bin", "python"), ("Scripts", "python.exe")):
            path = os.path.join(venv, *rel)
            if os.path.isfile(path):
                seen.append(path)
    for name in ("python3", "python"):
        path = shutil.which(name)
        if path:
            seen.append(path)
    out = []
    for path in seen:
        if path not in out:
            out.append(path)
    return out[:4]


def _probe(python):
    try:
        done = subprocess.run(
            [python, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        lines = done.stdout.strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _found(project_dir):
    """First interpreter with statspai, and whether its statspai has the guard."""
    for python in _candidates(project_dir):
        info = _probe(python)
        if info and info.get("version"):
            info["python"] = python
            return info
    return None


def _export(env_file, mode):
    """Append the export line unless the file has it already."""
    line = "export {}={}\n".format(ENV, mode)
    try:
        existing = ""
        if os.path.exists(env_file):
            with open(env_file, encoding="utf-8") as fh:
                existing = fh.read()
        if line not in existing:
            with open(env_file, "a", encoding="utf-8") as fh:
                if existing and not existing.endswith("\n"):
                    fh.write("\n")
                fh.write(line)
        return True
    except OSError:
        return False


def _guard_text(mode):
    strict = (
        " Under strict mode a call whose preflight fails is refused with "
        "sp.PreflightFailed before it runs."
        if mode == "strict"
        else ""
    )
    return (
        "StatsPAI guard is on for this session ({env}={mode}). In Python run "
        "from Bash, each call of the main StatsPAI estimators (sp.regress, "
        "sp.feols, sp.panel, sp.did, sp.callaway_santanna, sp.sun_abraham, "
        "sp.did_imputation, sp.rdrobust, sp.rd, sp.ivreg, sp.iv, sp.match, "
        "sp.ebalance, sp.dml, sp.synth, sp.sdid and a few others) first runs "
        "sp.preflight on the data it was given, then audits the fitted "
        "result. It prints lines starting with '{prefix}' to stderr, and the "
        "fit holds the same as result.guard. Estimates are never changed."
        "{strict}\n"
        "Before you report an estimate, read those lines. 'preflight FAIL' "
        "means the call does not fit this data: fix the call, do not report "
        "its number. Then follow the audit action: do_not_report means give "
        "the reason and no number; report_adjusted means report the interval "
        "from result.report(), not the conventional one; report_with_caveat "
        "means state the caveat; review_failed_checks means read the failed "
        "checks first. For 'missing <check> -> sp.<fn>' lines, run the check "
        "or tell the user it was not run. If you fit several specifications, "
        "report all of them, not the one you like best.\n"
        "A Jupyter kernel or any process not started from Bash does not see "
        "{env}: call sp.guard() once after import statspai as sp. "
        "{env}=strict refuses calls whose preflight fails; off turns it off."
    ).format(env=ENV, mode=mode, prefix=PREFIX, strict=strict)


def session_start(payload):
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ""
    user_value = os.environ.get(ENV)
    if user_value is not None:
        mode = _MODES.get(user_value.strip().lower())
        if mode is None:
            return (
                "{env}={value!r} is set in this environment but is not one of "
                "warn, strict or off, so StatsPAI leaves its guard off. Tell "
                "the user if they meant to switch it on."
            ).format(env=ENV, value=user_value)
        exported = True  # the user's own variable reaches every command
    else:
        mode = "warn"
        env_file = os.environ.get("CLAUDE_ENV_FILE")
        exported = bool(env_file) and _export(env_file, mode)
    if mode == "off":
        return (
            "The StatsPAI guard is off ({env}=off is set in this environment). "
            "sp.preflight and sp.audit can still be called directly."
        ).format(env=ENV)
    parts = []
    if exported:
        parts.append(_guard_text(mode))
    else:
        parts.append(
            "The StatsPAI plugin could not set {env} for this session's "
            "commands. Start Python scripts that use StatsPAI with "
            "{env}={mode} in their environment, or call sp.guard() after "
            "import statspai as sp, to run sp.preflight before each estimator "
            "call and sp.audit after it.".format(env=ENV, mode=mode)
        )
    info = _found(project_dir)
    if info is None:
        parts.append(
            "No Python on this machine that the plugin checked has statspai "
            "installed (checked: {}). Ask the user before installing it with "
            "pip install statspai.".format(
                ", ".join(_candidates(project_dir)) or "none found"
            )
        )
    elif info.get("guard"):
        parts.append(
            "statspai {} with the guard is installed for {}.".format(
                info.get("version"), info.get("python")
            )
        )
    else:
        parts.append(
            "The statspai installed for {} ({}) predates the guard, so the "
            "guard lines will not appear. Ask the user before upgrading with "
            "pip install -U statspai.".format(info.get("python"), info.get("version"))
        )
    return "\n".join(parts)


# --------------------------------------------------------------------------
# post-tool-use
# --------------------------------------------------------------------------


def _output_text(response):
    if isinstance(response, dict):
        pieces = []
        for key in ("stdout", "stderr", "output"):
            value = response.get(key)
            if isinstance(value, str):
                pieces.append(value)
        text = "\n".join(pieces)
    elif isinstance(response, str):
        text = response
    else:
        text = ""
    return text[-MAX_SCAN:]


def _needs_attention(header):
    for mark in ("preflight FAIL", "| data issues", "| refused", "| raised "):
        if mark in header:
            return True
    for action in ATTENTION_ACTIONS:
        if "| audit {}".format(action) in header:
            return True
    return False


def guard_headers(text):
    """The header line of each guard report in ``text``, in order."""
    return [
        line.strip()
        for line in text.splitlines()
        if line.startswith(PREFIX + " sp.") and " | " in line
    ]


def post_tool_use(payload):
    text = _output_text(payload.get("tool_response"))
    if PREFIX not in text:
        return None
    headers = guard_headers(text)
    flagged = [h for h in headers if _needs_attention(h)]
    notes = []
    if flagged:
        shown = flagged[:MAX_LINES]
        notes.append(
            "The StatsPAI guard flagged {} of the {} estimator call(s) in this "
            "command. Act on the guard lines in the output above before you "
            "report any of these results (fix a failed preflight; clean the data "
            "issues; follow the audit action; run or disclose the missing "
            "checks):".format(len(flagged), len(headers))
        )
        notes.extend("- " + h[len(PREFIX) :].strip() for h in shown)
        if len(flagged) > len(shown):
            notes.append("- ... {} more".format(len(flagged) - len(shown)))
    if len(headers) > MANY_FITS:
        notes.append(
            "This command fitted {} models. If they are alternative "
            "specifications of one question, report them all (sp.spec_curve "
            "shows them together), not only the one that came out best.".format(
                len(headers)
            )
        )
    return "\n".join(notes) if notes else None


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def _emit(event_name, context):
    if not context:
        return
    sys.stdout.write(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": event_name,
                    "additionalContext": context,
                }
            }
        )
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    event = argv[0] if argv else ""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        if event == "session-start":
            _emit("SessionStart", session_start(payload))
        elif event == "post-tool-use":
            _emit("PostToolUse", post_tool_use(payload))
    except Exception as exc:  # a hook must never get in the agent's way
        sys.stderr.write(
            "statspai hook {}: {}: {}\n".format(event, type(exc).__name__, exc)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
