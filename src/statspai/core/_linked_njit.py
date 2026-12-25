"""Compile numba kernels that call one another, so that the disk cache works.

A compiled function handed to another one as an argument becomes part of the
type signature the cache is keyed by, and that part is new in every process.
The entry written by one process is never found by the next: each session
compiles again and leaves another file behind, and the growing index can end in
``ReferenceError: underlying object has vanished`` when it is read. A kernel
that finds its helpers among its globals has a signature of arrays and numbers
only.
"""

from __future__ import annotations

from types import FunctionType
from typing import Any, Callable, Dict


def linked_njit(*functions: Callable[..., Any]) -> Dict[str, Any]:
    """Compile ``functions`` in order; each one sees those before it.

    The functions refer to each other by their module-level names and are not
    changed, so they still run as plain Python. Returns name -> compiled.
    """
    from numba import njit  # type: ignore[import-untyped]

    compiled: Dict[str, Any] = {}
    for fn in functions:
        source = getattr(fn, "__code__")
        namespace = {**getattr(fn, "__globals__"), **compiled}
        clone = FunctionType(source, namespace, fn.__name__)
        clone.__qualname__ = fn.__qualname__
        clone.__module__ = fn.__module__
        compiled[fn.__name__] = njit(cache=True)(clone)
    return compiled
