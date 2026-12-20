"""Seed-replicated comparison of ``sp.causal_survival_forest`` with
``grf::causal_survival_forest`` (evidence grade T3).

``sp.causal_survival`` is the same callable. The design is that of
``test_grf_family_seed_mc_equivalence.py``: the data are fixed (the first
1,000 rows of the ``csf`` design of ``grf_family_stat_data.csv``: exponential
event times, confounded treatment, independent censoring), and only the
forest's own randomness varies, by refitting under well-separated seeds at
the defaults of both engines (2,000 trees), horizon 1.5, for both targets.

**Plan, written before either side was run.**

* 200 seeds per engine and target, ``1000 + 100000 k``, k = 1..200. The
  size comes from two pilot fits per engine on other seeds: a test-point
  prediction moves by about 0.1 to 0.2 sampling SD from seed to seed, which
  at 200 seeds leaves a half-width near 0.03 of the sampling SD.
* Statistics: the doubly robust average effect, its reported standard
  error, and the conditional effect at five points (the origin, and plus or
  minus one on ``x1`` and ``x2``).
* Margins: 0.1 of the sampling standard error for the average effect
  (grf's own, averaged over seeds) and for every test-point effect (the SD
  of grf's prediction over 40 independent datasets drawn from the design);
  5% for the mean reported standard error.
* Two one-sided tests at 5% with Welch degrees of freedom; every statistic
  has to pass.

This is equivalence, not parity: no pair of forests agrees tree by tree.
The deterministic step after the forest (nuisances to doubly robust scores,
average effect) is pinned against grf in
``test_grf_family_operator_parity.py``.

Fixtures: ``_generate_csf_seed_mc_{py.py,R.R}``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "py": "csf_seed_mc_py.json",
    "R": "csf_seed_mc_R.json",
    "data": "grf_family_stat_data.csv",
}
K_SEEDS = 200
MARGIN_SAMPLING_SE = 0.1
MARGIN_SE_RATIO = 0.05
TARGETS = ("RMST", "survival_probability")
POINTS = np.zeros((5, 5))
POINTS[1, 0], POINTS[2, 0], POINTS[3, 1], POINTS[4, 1] = 1.0, -1.0, 1.0, -1.0


@pytest.fixture(scope="module")
def sides():
    return {
        s: json.loads((_FIX / FILES[s]).read_text(encoding="utf-8"))
        for s in ("py", "R")
    }


def _column(side, target, name):
    return np.array([run[name] for run in side[target]], dtype=float)


def tost_upper(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Upper end of the 90% Welch interval for |mean(a) - mean(b)|."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return np.asarray(gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb))


def test_the_study_is_the_planned_one(sides):
    planned = [1000 + 100_000 * k for k in range(1, K_SEEDS + 1)]
    for side in sides.values():
        for target in TARGETS:
            assert [run["seed"] for run in side[target]] == planned
    assert sides["R"]["meta"]["grf"] == "2.6.1"


@pytest.mark.parametrize("target", TARGETS)
def test_average_effect_equivalent_within_a_tenth_of_its_se(sides, target):
    ours, ref = (_column(sides[s], target, "ate") for s in ("py", "R"))
    sampling_se = _column(sides["R"], target, "ate_se").mean()
    upper = float(tost_upper(ours, ref)) / sampling_se
    assert upper < MARGIN_SAMPLING_SE, upper


@pytest.mark.parametrize("target", TARGETS)
def test_reported_standard_error_equivalent_within_five_percent(sides, target):
    ours, ref = (_column(sides[s], target, "ate_se") for s in ("py", "R"))
    upper = float(tost_upper(np.log(ours), np.log(ref)))
    assert upper < np.log1p(MARGIN_SE_RATIO), upper


@pytest.mark.parametrize("target", TARGETS)
def test_conditional_effects_equivalent_within_a_tenth_of_sampling_sd(sides, target):
    ours, ref = (_column(sides[s], target, "points") for s in ("py", "R"))
    sampling_sd = np.asarray(sides["R"][f"{target}_sampling_sd"], dtype=float)
    upper = tost_upper(ours, ref) / sampling_sd
    assert upper.max() < MARGIN_SAMPLING_SE, np.round(upper, 3)


@pytest.mark.parametrize("name", ["causal_survival_forest", "causal_survival"])
def test_one_live_fit_belongs_to_the_seed_distribution(sides, name):
    """A few seconds of the public function: one fit, on any platform, lies
    within 4.5 seed-to-seed SD of grf's seed mean."""
    data = pd.read_csv(_FIX / FILES["data"])
    d = data[data.design == "csf"].iloc[:1000]
    kw = dict(
        time=d.Y,
        event=d.D,
        treat=d.W,
        covariates=d[[f"x{j}" for j in range(1, 6)]].to_numpy(),
        horizon=1.5,
        random_state=424242,
    )
    with warnings.catch_warnings():
        # numba's array-layout performance note
        warnings.simplefilter("ignore")
        if name == "causal_survival":
            fit = sp.causal_survival(**kw)
        else:
            fit = sp.causal_survival_forest(**kw)
    ref = _column(sides["R"], "RMST", "ate")
    assert abs(fit.ate - ref.mean()) < 4.5 * ref.std(ddof=1)
    ref_se = _column(sides["R"], "RMST", "ate_se")
    assert fit.se == pytest.approx(ref_se.mean(), rel=MARGIN_SE_RATIO)
