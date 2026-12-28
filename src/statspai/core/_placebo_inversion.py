"""Test and interval read off a placebo distribution.

Shared by ``sp.did_few_treated`` and ``sp.sdid(ci_method='placebo')``: the
estimate is compared with the same statistic computed on units that were
not treated ([@conley2011inference]).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def invert_placebo_test(
    estimate: float,
    draws: Any,
    alpha: float,
    *,
    null_value: float = 0.0,
    tie_tol: float = 0.0,
) -> Dict[str, Any]:
    """Two-sided placebo p-value and the interval that inverts it.

    ``p(a) = (1 + #{|W| >= |estimate - a|}) / (n + 1)`` over the ``n``
    placebo statistics ``W``. The interval is ``{a : p(a) > alpha}``, the
    estimate plus or minus the ``m``-th largest ``|W|`` with
    ``m = floor(alpha (n + 1))``; it is the whole line when ``m = 0``, that
    is when ``1 / (n + 1)``, the smallest attainable p-value, exceeds
    ``alpha``. If the error of the estimate and the ``W`` are exchangeable
    it covers with probability at least ``1 - alpha`` for any ``n``.

    ``tie_tol`` is relative to the largest statistic: a ``|W|`` that close
    below ``|estimate - null_value|`` counts as a tie, so that the last bit
    of a sum does not decide the rank.
    """
    size = np.abs(np.asarray(draws, dtype=float))
    n = int(size.size)
    gap = abs(float(estimate) - float(null_value))
    slack = tie_tol * max(gap, float(size.max(initial=0.0)))
    pvalue = float((1 + np.sum(size >= gap - slack)) / (1 + n))
    m = int(np.floor(alpha * (n + 1) + 1e-12))
    half = float(np.sort(size)[::-1][m - 1]) if m >= 1 else float("inf")
    return {
        "pvalue": pvalue,
        "half_width": half,
        "ci": (float(estimate) - half, float(estimate) + half),
        "n_draws": n,
        "smallest_pvalue": 1.0 / (n + 1),
    }
