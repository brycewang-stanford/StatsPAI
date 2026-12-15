"""Hand-written registry specs kept in one module per family.

``registry.py`` grew past 50,000 lines because every curated
:class:`~statspai.registry.FunctionSpec` was appended to the same function.
New families go here instead. A module of this package may define

``SPECS``
    ``list[FunctionSpec]`` -- the curated specs, exactly as they would be
    passed to ``register()`` in ``registry.py``.
``EVIDENCE``
    ``dict[str, list[str]]`` -- function name to the test files that hold its
    known-truth or reference evidence (what ``_VALIDATED_TEST_SEED_FUNCTIONS``
    is for the older specs).

The public names themselves are still declared in ``statspai/__init__.py``
(``__all__`` and ``_register_lazy``). Modules are loaded in name order the
first time the registry is built, never by ``import statspai``.
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Iterator

__all__ = ["iter_spec_modules"]


def iter_spec_modules() -> Iterator[ModuleType]:
    """Yield every family module of this package, in name order."""
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        yield importlib.import_module(f"{__name__}.{info.name}")
