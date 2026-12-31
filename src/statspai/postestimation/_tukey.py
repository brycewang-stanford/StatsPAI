"""Tukey's honestly-significant-difference adjustment for ``sp.pwcompare``.

All pairwise differences among ``k`` margins are compared with the
studentized range distribution: a pair with ``t = diff / se`` has the
adjusted p-value ``P(Q(k, df) > sqrt(2) |t|)`` and the simultaneous interval
``diff +/- q(1 - alpha; k, df) / sqrt(2) * se``. Each pair uses its own
standard error from the full covariance, which is the Tukey-Kramer form for
unequal group sizes and what Stata's ``pwcompare ..., mcompare(tukey)``
reports. ``df`` is the fit's residual degrees of freedom (``inf`` after a
likelihood fit, the large-sample studentized range).
"""

from __future__ import annotations

from typing import List

import numpy as np

from .._deferred import stats
from ..exceptions import MethodIncompatibility

__all__ = ["tukey_pvalues", "tukey_critical"]


def _check(n_levels: int, df: float) -> None:
    if n_levels < 2:
        raise MethodIncompatibility(
            "pwcompare(adjust='tukey') needs at least two levels to compare."
        )
    if not df > 0:
        raise MethodIncompatibility(
            f"pwcompare(adjust='tukey'): the residual degrees of freedom "
            f"({df}) must be positive."
        )


def tukey_pvalues(t_stats: List[float], n_levels: int, df: float) -> List[float]:
    """Tukey-adjusted p-values of pairwise t (or z) statistics."""
    _check(n_levels, df)
    q = np.sqrt(2.0) * np.abs(np.asarray(t_stats, dtype=float))
    p = stats.studentized_range.sf(q, n_levels, df)
    return [float(v) for v in np.clip(p, 0.0, 1.0)]


def tukey_critical(alpha: float, n_levels: int, df: float) -> float:
    """Half-width multiplier of Tukey's simultaneous ``1 - alpha`` intervals."""
    _check(n_levels, df)
    return float(stats.studentized_range.ppf(1.0 - alpha, n_levels, df) / np.sqrt(2.0))
