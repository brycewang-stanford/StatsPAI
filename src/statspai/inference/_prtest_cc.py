"""Continuity-corrected proportion tests (R ``prop.test(correct = TRUE)``).

Used by :func:`statspai.prtest` when ``correct=True``. The statistic is
the Yates-corrected Pearson chi-squared, the one-sample interval is the
continuity-corrected Wilson interval and the two-sample interval widens
the Wald interval by the correction, all as R's ``stats::prop.test``.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .._deferred import stats


def yates_one_sample(n: float, phat: float, p0: float, alpha: float) -> Dict[str, Any]:
    """Yates statistic and Wilson-cc interval for one proportion.

    Returns ``z`` (signed square root of the chi-squared), ``chi2`` and the
    interval ``(lo, hi)`` as R ``prop.test(x, n, p0, correct = TRUE)``.
    """
    x = phat * n
    yates = min(0.5, abs(x - n * p0))
    z = float(stats.norm.ppf(1 - alpha / 2))
    z22n = z * z / (2 * n)

    def _bound(pc: float, sign: float) -> float:
        root = np.sqrt(pc * (1 - pc) / n + z22n / (2 * n))
        return float((pc + z22n + sign * z * root) / (1 + 2 * z22n))

    pc_hi = phat + yates / n
    pc_lo = phat - yates / n
    hi = 1.0 if pc_hi >= 1 else _bound(pc_hi, 1.0)
    lo = 0.0 if pc_lo <= 0 else _bound(pc_lo, -1.0)
    observed = np.array([x, n - x])
    expected = np.array([n * p0, n * (1 - p0)])
    chi2 = float(np.sum((np.abs(observed - expected) - yates) ** 2 / expected))
    return {
        "chi2": chi2,
        "z": float(np.sign(phat - p0) * np.sqrt(chi2)),
        "ci": (max(lo, 0.0), min(hi, 1.0)),
    }


def yates_two_sample(
    n1: float, p1: float, n2: float, p2: float, alpha: float
) -> Dict[str, Any]:
    """Yates statistic and corrected interval for ``p1 - p2``.

    As R ``prop.test(c(x1, x2), c(n1, n2), correct = TRUE)``.
    """
    delta = p1 - p2
    inv = 1.0 / n1 + 1.0 / n2
    yates = min(0.5, abs(delta) / inv)
    z = float(stats.norm.ppf(1 - alpha / 2))
    width = z * np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) + yates * inv
    pooled = (n1 * p1 + n2 * p2) / (n1 + n2)
    x = np.array([[n1 * p1, n1 * (1 - p1)], [n2 * p2, n2 * (1 - p2)]])
    e = np.array([[n1 * pooled, n1 * (1 - pooled)], [n2 * pooled, n2 * (1 - pooled)]])
    chi2 = float(np.sum((np.abs(x - e) - yates) ** 2 / e))
    ci: Tuple[float, float] = (
        float(max(delta - width, -1.0)),
        float(min(delta + width, 1.0)),
    )
    return {
        "chi2": chi2,
        "z": float(np.sign(delta) * np.sqrt(chi2)),
        "ci": ci,
    }
