"""Seed-replicated comparison of ``sp.romano_wolf`` with Stata ``rwolf``,
and of ``sp.westfall_young`` with Stata ``wyoung``.

The adjusted p-values of both Stata commands are Monte Carlo estimates
(bootstrap resamples in ``rwolf``, random re-randomizations in ``wyoung``).
A single run of each side agrees "within Monte Carlo error" by
construction of the error band and proves little. The fixtures therefore
repeat every command under many seeds on the same bytes, and the tests
compare the seed distributions.

Fixtures
--------
* ``mht_seed_study_rw_iid_Stata.txt``,
  ``mht_seed_study_rw_cluster_Stata.txt``
  (``_generate_mht_seed_study_Stata.do``): ``rwolf`` 3.1.0, three outcomes
  of ``inference_dec20.csv``, 1,000 bootstrap replications, 20 seeds spaced
  100,000 apart. ``rw_iid`` resamples rows with ``vce(robust)``;
  ``rw_cluster`` resamples the 12 groups with ``vce(cluster g)``.
* ``mht_seed_study_py.json`` (``_generate_mht_seed_study_py.py``):
  ``sp.romano_wolf`` on the same two designs, 1,000 replications, 40 seeds
  spaced 100,000 apart.
* ``mht_seed_study_wy_strata_Stata.txt``: ``wyoung`` 2.0 on
  ``wyoung_strata.csv``, 1,000 re-randomizations, 20 seeds.
  ``sp.westfall_young`` enumerates all 4,900 assignments of that design,
  so its side has no seed.

What is tested
--------------
1. **Deterministic part, strict.** The unadjusted p-values (the regression
   of each outcome, HC1 or cluster-robust) agree with the Stata commands
   at 1e-10: the statistic that is resampled is the same number.
2. **Adjusted p-values, equivalence (T3).** Two one-sided tests at 5%
   establish ``|mean_statspai - mean_stata| < DELTA`` for every outcome,
   with ``DELTA = 0.015`` on the p-value scale. The margin was fixed before
   any of the seed runs was read: it is the Monte Carlo standard error of
   one 1,000-replication run at ``p = 0.5`` (0.0158), i.e. "closer than a
   single run of either program can resolve". Welch degrees of freedom.
   One known systematic difference sits inside the margin: ``rwolf``
   reports ``(c + 1) / (B + 1)`` and ``sp.romano_wolf`` ``c / B``, which
   differ by ``(1 - p) / (B + 1) <= 0.001``.
3. **No claim of identity.** The two programs draw from different random
   number generators; nothing here says a given seed reproduces Stata's
   run.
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

FIX = Path(__file__).parent / "_fixtures"
DELTA = 0.015
OUTCOMES = ["y", "y2", "w"]
RW_DESIGNS = {
    "rw_iid": dict(x="d"),
    "rw_cluster": dict(x="dc", cluster="g"),
}


def _stata_runs(study: str) -> np.ndarray:
    """(seeds, outcomes, 3): unadjusted p, middle column, adjusted p."""
    text = (FIX / f"mht_seed_study_{study}_Stata.txt").read_text(encoding="utf-8")
    rows = np.array([[float(v) for v in line.split()] for line in text.splitlines()])
    assert rows.shape == (60, 5)
    assert len(np.unique(rows[:, 0])) == 20
    assert np.min(np.diff(np.unique(rows[:, 0]))) == 100000
    return rows[:, 2:].reshape(20, 3, 3)


@pytest.fixture(scope="module")
def py_runs():
    return json.loads((FIX / "mht_seed_study_py.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "inference_dec20.csv", float_precision="round_trip")


def _tost_upper(a: np.ndarray, b: np.ndarray) -> float:
    """Upper end of the 90% Welch interval for ``|mean(a) - mean(b)|``:
    equivalence at 5% within ``delta`` holds when this is below ``delta``."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    diff = abs(a.mean() - b.mean())
    if se <= 1e-12 * max(abs(a.mean()), abs(b.mean()), 1.0):
        return float(diff)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return float(diff + stats.t.ppf(0.95, df) * se)


@pytest.mark.parametrize("study", sorted(RW_DESIGNS))
def test_romano_wolf_unadjusted_p_values_match_rwolf(data, study):
    ref = _stata_runs(study)
    # the model p-value does not depend on the seed
    assert np.ptp(ref[:, :, 0], axis=0).max() == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.romano_wolf(
            data, y=OUTCOMES, controls=["x"], n_boot=50, seed=1, **RW_DESIGNS[study]
        )
    table = res.table.set_index("outcome").loc[OUTCOMES]
    np.testing.assert_allclose(table["p_value"], ref[0, :, 0], rtol=1e-10)


@pytest.mark.parametrize("study", sorted(RW_DESIGNS))
def test_romano_wolf_adjusted_p_values_are_equivalent_to_rwolf(py_runs, study):
    ours = np.asarray(py_runs[study])
    assert ours.shape == (40, 3) and py_runs["n_boot"] == 1000
    assert np.min(np.diff(py_runs["seeds"])) == 100000
    theirs = _stata_runs(study)[:, :, 2]
    for j in range(3):
        assert _tost_upper(ours[:, j], theirs[:, j]) < DELTA, (study, OUTCOMES[j])


@pytest.mark.parametrize("study", sorted(RW_DESIGNS))
def test_romano_wolf_seed_noise_is_comparable_to_rwolf(py_runs, study):
    """A bound on the ratio of the seed-to-seed standard deviations (a
    factor of two with 40 and 20 seeds), not a test that they are equal."""
    ours = np.asarray(py_runs[study]).std(axis=0, ddof=1)
    theirs = _stata_runs(study)[:, :, 2].std(axis=0, ddof=1)
    ratio = ours / theirs
    assert np.all((ratio > 0.5) & (ratio < 2.0)), ratio


def test_westfall_young_exact_p_values_are_the_centre_of_wyoung_runs():
    ref = _stata_runs("wy_strata")
    frame = pd.read_csv(FIX / "wyoung_strata.csv", float_precision="round_trip")
    out = sp.westfall_young(
        frame,
        y=["y1", "y2", "y3"],
        treat="treat",
        covariates=["x"],
        strata="stratum",
        n_perms=100_000,
    )
    assert out.attrs["exact"] is True and out.attrs["n_perms"] == 4900
    # deterministic part: the analytic p-value of each regression
    assert np.ptp(ref[:, :, 0], axis=0).max() == 0.0
    np.testing.assert_allclose(out["p_analytic"], ref[0, :, 0], rtol=1e-10)
    # adjusted p-values: one-sample equivalence of wyoung's seed mean with
    # the exact value
    exact = out["p_wy"].to_numpy()
    for j in range(3):
        runs = ref[:, j, 2]
        se = runs.std(ddof=1) / np.sqrt(len(runs))
        upper = abs(runs.mean() - exact[j]) + stats.t.ppf(0.95, len(runs) - 1) * se
        assert upper < DELTA, (j, runs.mean(), exact[j])
