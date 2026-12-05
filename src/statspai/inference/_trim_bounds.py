"""Bounds of the propensity-score clipping of ``sp.ipw`` / ``sp.aipw``.

``trim=t`` clips the fitted scores to ``[t, 1 - t]``; ``trim=(lo, hi)``
clips them to ``[lo, hi]`` (``(0, 0.9)`` is the one-sided ``pmin(0.9, e)``).
Clipping replaces a score by the bound; no unit is dropped.
"""

from __future__ import annotations

import numbers
from typing import Any, Tuple

from ..exceptions import MethodIncompatibility

__all__ = ["trim_bounds", "threshold_of"]


def _is_real(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def trim_bounds(trim: Any, context: str, *, hint: str) -> Tuple[float, float]:
    """``(lo, hi)`` from ``trim``, a number in ``[0, 0.5)`` or a pair.

    Raises
    ------
    MethodIncompatibility
        For anything else, or a pair with ``lo >= hi`` or outside [0, 1].
    """
    if _is_real(trim):
        t = float(trim)
        if 0.0 <= t < 0.5:
            return t, 1.0 - t
        # at trim >= 0.5 the interval [trim, 1 - trim] is empty or a point
        raise MethodIncompatibility(
            f"{context}: trim must lie in [0, 0.5), got {trim!r}.",
            recovery_hint=hint,
        )
    if (
        isinstance(trim, (tuple, list))
        and len(trim) == 2
        and all(_is_real(v) for v in trim)
    ):
        lo, hi = float(trim[0]), float(trim[1])
        if 0.0 <= lo < hi <= 1.0:
            return lo, hi
        raise MethodIncompatibility(
            f"{context}: trim=(lower, upper) needs 0 <= lower < upper <= 1, "
            f"got {tuple(trim)!r}.",
            recovery_hint="For example trim=(0, 0.9) clips only from above.",
        )
    raise MethodIncompatibility(
        f"{context}: trim must be a number in [0, 0.5) or a pair "
        f"(lower, upper), got {trim!r}.",
        recovery_hint=hint,
    )


def threshold_of(lo: float, hi: float) -> float:
    """The scalar overlap bound recorded as ``trimming_threshold``: the
    symmetric ``t`` itself, otherwise the bound nearer 0 or 1."""
    return float(min(lo, 1.0 - hi))
