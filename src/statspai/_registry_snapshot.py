"""Per-function registry fields without building the full registry.

``describe_function`` first builds the whole registry: it imports every
submodule and parses ~3,500 docstrings, about 20 s in a fresh interpreter.
The result card and the MCP citation block need a few fields of one
entry, and every isolated MCP call runs in a fresh interpreter, so they
read ``schemas/registry_views.json`` instead. ``scripts/dump_schemas.py``
writes that file from ``describe_function`` and its ``--check`` keeps it
current.

The snapshot is used only while the full registry has not been built;
after that, and for names it does not hold (functions registered at run
time), callers read the live registry. ``STATSPAI_MCP_SCHEMA_SNAPSHOT=0``
turns it off, as for the MCP tool list.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

#: The ``describe_function`` fields the snapshot holds.
SNAPSHOT_FIELDS = (
    "assumptions",
    "limitations",
    "reference",
    "stability",
    "support_tier",
)
SNAPSHOT_FILE = "registry_views.json"


@functools.lru_cache(maxsize=1)
def _load() -> Optional[Dict[str, Any]]:
    from . import __version__

    raw = os.environ.get("STATSPAI_MCP_SCHEMA_SNAPSHOT", "")
    if raw.strip().lower() in {"0", "false", "no", "off"}:
        return None
    path = Path(__file__).parent / "schemas" / SNAPSHOT_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # not shipped or unreadable: the live registry answers
    if payload.get("statspai_version") != __version__:
        return None
    functions = payload.get("functions")
    return functions if isinstance(functions, dict) else None


def snapshot_view(name: str) -> Optional[Dict[str, Any]]:
    """``name``'s snapshot fields, or None when the live registry should answer.

    Fields that are empty in the registry are absent from the view; read
    them with ``.get``.
    """
    from . import registry

    if registry._FULL_REGISTRY_BUILT:
        return None
    functions = _load()
    if functions is None:
        return None
    view = functions.get(name)
    return dict(view) if isinstance(view, dict) else None
