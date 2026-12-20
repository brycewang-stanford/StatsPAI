"""Powers of two that bring a quantity to order one.

Dividing by a power of two changes the exponent of a floating point number
and nothing else, so a solver that works on ``x / binary_scale(x.std())``
does the same arithmetic whatever power of two the data were multiplied by,
and data of ordinary size (scale factor 1) are left as they are.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["binary_scale"]


def binary_scale(size: Any) -> np.ndarray:
    """The power of two nearest (in ratio) to each positive entry of ``size``.

    Entries that are zero or not finite give 1.

    Examples
    --------
    >>> from statspai.core._binary_scale import binary_scale
    >>> binary_scale([0.9, 1000.0, 0.0]).tolist()
    [1.0, 1024.0, 1.0]
    """
    s = np.asarray(size, dtype=float)
    ok = np.isfinite(s) & (s > 0)
    k = np.rint(np.log2(np.where(ok, s, 1.0)))
    return np.asarray(np.ldexp(1.0, np.clip(k, -1000, 1000).astype(int)))
