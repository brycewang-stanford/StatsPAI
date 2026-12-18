"""Generate the parts of the Claude Code plugin that copy something else.

The plugin lives in ``plugins/statspai/`` and its marketplace entry in
``.claude-plugin/marketplace.json``, so ``/plugin marketplace add
brycewang-stanford/StatsPAI`` installs it straight from the repository.
Hand-written there: ``README.md``, ``hooks/hooks.json`` and
``hooks/statspai_hook.py``. Generated here, never edited by hand:

* ``.claude-plugin/marketplace.json`` and the plugin's
  ``.claude-plugin/plugin.json``, which carry the package version;
* ``.mcp.json``, which starts the MCP server pinned to that version;
* ``skills/statspai-analysis/``, a copy of the packaged skill
  (``src/statspai/agent/_skill``: ``SKILL.md`` and ``references/*.md``);
* ``LICENSE``, a copy of the repository's.

Usage::

    python scripts/build_claude_plugin.py           # write
    python scripts/build_claude_plugin.py --check   # exit 1 on drift

``scripts/release_gate.py --fix-census`` runs the write after a version bump
and ``--check`` runs the check; ``tests/test_claude_plugin.py`` runs it on
every test run, so an edit to the packaged skill fails until this is rerun.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN = Path("plugins") / "statspai"
SKILL_SRC = Path("src") / "statspai" / "agent" / "_skill"
SKILL_DST = PLUGIN / "skills" / "statspai-analysis"

DESCRIPTION = (
    "Econometrics and causal inference with StatsPAI: runs sp.preflight on the "
    "data before each estimator call and sp.audit on the result, in every "
    "Python command the agent runs, plus the statspai-analysis skill and the "
    "StatsPAI MCP server."
)
AUTHOR = {
    "name": "Biaoyue (Bryce) Wang",
    "url": "https://github.com/brycewang-stanford",
}
KEYWORDS = [
    "econometrics",
    "causal-inference",
    "statistics",
    "difference-in-differences",
    "preflight",
    "audit",
    "stata",
    "mcp",
]


def package_version(root: Path = REPO_ROOT) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise RuntimeError("no version in pyproject.toml")
    return match.group(1)


def _json(data: object) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def expected_files(root: Path = REPO_ROOT) -> Dict[Path, str]:
    """Every generated file, by path relative to the repository root."""
    version = package_version(root)
    files: Dict[Path, str] = {}
    files[Path(".claude-plugin") / "marketplace.json"] = _json(
        {
            "name": "statspai",
            "owner": AUTHOR,
            "metadata": {
                "description": "StatsPAI plugins for Claude Code.",
                "version": version,
            },
            "plugins": [
                {
                    "name": "statspai",
                    "source": "./" + PLUGIN.as_posix(),
                    "description": DESCRIPTION,
                    "version": version,
                    "category": "data-science",
                    "tags": KEYWORDS,
                }
            ],
        }
    )
    files[PLUGIN / ".claude-plugin" / "plugin.json"] = _json(
        {
            "name": "statspai",
            "version": version,
            "description": DESCRIPTION,
            "author": AUTHOR,
            "homepage": "https://brycewang-stanford.github.io/StatsPAI/",
            "repository": "https://github.com/brycewang-stanford/StatsPAI",
            "license": "MIT",
            "keywords": KEYWORDS,
            # Declared for review; nothing restricts it. The hooks and the
            # skill reach no host; uvx fetches the MCP server from PyPI.
            "network": {"hosts": ["pypi.org", "files.pythonhosted.org"]},
        }
    )
    files[PLUGIN / ".mcp.json"] = _json(
        {
            "mcpServers": {
                "statspai": {
                    "command": "uvx",
                    "args": [f"statspai=={version}", "mcp"],
                }
            }
        }
    )
    files[PLUGIN / "LICENSE"] = (root / "LICENSE").read_text(encoding="utf-8")
    src = root / SKILL_SRC
    for path in [src / "SKILL.md", *sorted((src / "references").glob("*.md"))]:
        rel = path.relative_to(src)
        files[SKILL_DST / rel] = path.read_text(encoding="utf-8")
    return files


def drift(root: Path = REPO_ROOT, *, fix: bool = False) -> List[str]:
    """Generated files that differ from what this script writes.

    With ``fix=True`` they are rewritten, and files in the skill copy that
    the packaged skill no longer has are deleted.
    """
    files = expected_files(root)
    issues: List[str] = []
    for rel, text in files.items():
        path = root / rel
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current != text:
            issues.append(
                f"{rel.as_posix()} is {'missing' if current is None else 'stale'}"
            )
            if fix:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    skill_dir = root / SKILL_DST
    if skill_dir.exists():
        for path in sorted(p for p in skill_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(root)
            if rel not in files:
                issues.append(f"{rel.as_posix()} is not in the packaged skill")
                if fix:
                    path.unlink()
    return issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on drift")
    args = parser.parse_args(argv)
    issues = drift(fix=not args.check)
    if args.check:
        if issues:
            print(
                "[build_claude_plugin] out of date; run scripts/build_claude_plugin.py"
            )
            for issue in issues:
                print("  " + issue)
            return 1
        print("[build_claude_plugin] in sync")
        return 0
    print(f"[build_claude_plugin] wrote {len(issues)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
