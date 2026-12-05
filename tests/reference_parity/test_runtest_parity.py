"""Reference parity of ``sp.runtest`` against Stata 18 ``runtest``.

Series: ``y`` of the 80-observation ``ts1`` (an AR(1) with drift, rounded
to 4 decimals) and ``k = round(y)``, which has many ties at its median.
Stata read them with ``import delimited ..., asdouble``; the statistics
are double-precision closed forms, compared at ``rel=1e-12``.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _y() -> np.ndarray:
    rng = np.random.default_rng(20261205)
    e = rng.normal(size=80)
    y = np.zeros(80)
    for t in range(1, 80):
        y[t] = 0.3 + 0.85 * y[t - 1] + e[t]
    return np.round(y, 4)


@pytest.mark.parametrize(
    "series, kwargs, ref",
    [
        # Stata: runtest y -> N 80, runs 20, below 40, above 40,
        #   r(z) -4.72574780407210415, r(p) 2.2927005228000e-06
        ("y", {}, (80, 20, 40, 40, -4.72574780407210415, 2.2927005228000e-06)),
        # Stata: runtest y, mean continuity
        (
            "y",
            {"threshold": "mean", "continuity": True},
            (80, 18, 43, 37, -5.04138959788445185, 4.6216346058000e-07),
        ),
        # Stata: runtest k (ties at the median count as below)
        ("k", {}, (80, 14, 46, 34, -6.01039737902955729, 1.8506912763700e-09)),
        # Stata: runtest k, threshold(2)
        (
            "k",
            {"threshold": 2},
            (80, 10, 60, 20, -6.32809825984133312, 2.4820107974000e-10),
        ),
        # Stata: runtest k, drop
        (
            "k",
            {"ties": "drop"},
            (64, 12, 30, 34, -5.28163249568548032, 1.2803783564700e-07),
        ),
    ],
)
def test_runtest_matches_stata(series, kwargs, ref):
    y = _y()
    x = y if series == "y" else np.round(y)
    res = sp.runtest(x, **kwargs)
    n, runs, below, above, z, p = ref
    assert (res.n_obs, res.n_runs, res.n_below, res.n_above) == (n, runs, below, above)
    assert res.statistic == pytest.approx(z, rel=1e-12)
    # Stata prints p with 11 significant digits
    assert res.pvalue == pytest.approx(p, rel=1e-9)


def test_runtest_closed_form_on_alternating_series():
    # 1, 0, 1, 0, ...: N runs = N, mean 1 + N/2, var N (N - 2) / (4 (N - 1))
    x = np.tile([1.0, 0.0], 10)
    res = sp.runtest(x, threshold=0.5)
    n = 20
    assert res.n_runs == n
    assert res.statistic == pytest.approx(
        (n - (1 + n / 2)) / np.sqrt(n * (n - 2) / (4 * (n - 1))), rel=1e-12
    )


def test_runtest_edge_cases():
    with pytest.raises(DataInsufficient):
        sp.runtest(np.ones(10))  # everything at or below the median
    with pytest.raises(MethodIncompatibility):
        sp.runtest(np.array([1.0, np.nan, 2.0, 3.0]))
    with pytest.raises(MethodIncompatibility):
        sp.runtest(_y(), threshold="mode")
    # leading / trailing missing values are trimmed
    y = _y()
    padded = np.concatenate([[np.nan], y, [np.nan]])
    assert sp.runtest(padded).statistic == sp.runtest(y).statistic
