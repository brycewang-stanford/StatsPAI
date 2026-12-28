"""Compiled scan behind ``split_step=`` of the exact tree search.

In a module of its own because it loads ``numba``, which ``import statspai``
does not pay for: :mod:`._exact_tree` imports it when a step is asked for.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:  # numba is a core dependency; the fallback keeps imports safe.
    from numba import njit  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - numba missing

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return lambda fn: fn


@njit(cache=True)
def thin(ok: np.ndarray, SC: np.ndarray, step: int) -> np.ndarray:
    """``policytree``'s ``split.step``: going up a covariate, look at the first
    split that has at least ``step`` rows between it and the last one looked at
    (or the start). Found from the trees ``policytree`` returns."""
    out = np.zeros_like(ok)
    for k in range(ok.shape[0]):
        last = 0
        for r in range(ok.shape[1]):
            if ok[k, r] and SC[k, r] - last >= step:
                out[k, r] = True
                last = SC[k, r]
    return out
