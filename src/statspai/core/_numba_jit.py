"""numba when it is installed, a no-op decorator otherwise.

Importing this module imports numba (0.1 s), so import it inside the function
that needs a compiled kernel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import numpy as np

_DecoratedFn = TypeVar("_DecoratedFn", bound=Callable[..., Any])

# --------------------------------------------------------------------------- #
#  Numba availability detection
# --------------------------------------------------------------------------- #

try:
    from numba import njit, prange  # type: ignore[import-untyped]

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    # Transparent no-op decorator so the pure-Python definitions below
    # compile without any change in call signature.
    def njit(
        *args: Any,
        **kwargs: Any,
    ) -> Callable[[_DecoratedFn], _DecoratedFn] | _DecoratedFn:
        """Identity decorator when numba is absent."""

        def _wrap(fn: _DecoratedFn) -> _DecoratedFn:
            return fn

        if args and callable(args[0]):
            return cast(_DecoratedFn, args[0])
        return _wrap

    def prange(*args: Any, **kwargs: Any) -> range:
        """Mimic ``numba.prange`` as a plain ``range``."""
        return range(*args, **kwargs)


_NUMBA_CACHE = HAS_NUMBA and Path(__file__).exists()


@njit(cache=_NUMBA_CACHE)
def _cluster_meat_sorted(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_starts: np.ndarray,
    cluster_ends: np.ndarray,
) -> np.ndarray:
    """
    Compute cluster-robust meat matrix when data is pre-sorted by cluster.

    Parameters
    ----------
    cluster_starts, cluster_ends : 1-d int arrays of length G
        cluster_starts[g] is the first row of cluster g;
        cluster_ends[g] is one-past-the-last row.
    """
    k = X.shape[1]
    G = cluster_starts.shape[0]
    meat = np.zeros((k, k))
    score_g = np.zeros(k)

    for g in range(G):
        # zero out
        for j in range(k):
            score_g[j] = 0.0
        for i in range(cluster_starts[g], cluster_ends[g]):
            for j in range(k):
                score_g[j] += X[i, j] * residuals[i]
        for j in range(k):
            for m in range(j, k):
                meat[j, m] += score_g[j] * score_g[m]
    # symmetrise
    for j in range(k):
        for m in range(j + 1, k):
            meat[m, j] = meat[j, m]
    return meat
