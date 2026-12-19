"""Seed screen: ``sp.dml_sequence`` against R ``causalweight::dyntreatDML``.

Tier S (a stochastic screen, reported and not graded), not parity and not a
seed-replication equivalence study.

``dyntreatDML`` (causalweight 1.1.6) is the reference implementation of the
estimator. It cross-fits on folds it draws itself, takes neither a fold nor
a seed argument, and returns the same numbers whatever ``set.seed`` was
called before it: the thirty R runs in
``_fixtures/dml_sequence_seed_mc_R.json``
(``_generate_dml_sequence_seed_mc_R.R``, seeds ``1000 + 100000 k``) are
identical to 1e-13, which the first test asserts. The R side is therefore a
single draw of the fold split whose own Monte Carlo spread cannot be
measured from outside, and a two-sided equivalence test is not available.
The study was designed as one (margin 0.1 sampling standard errors, fixed
before the runs) and is reported as what it turned out to be.

What can be said: across thirty well-separated fold seeds of
``sp.dml_sequence(`` (``_generate_dml_sequence_seed_mc_py.py``: cross-
validated lasso for the outcome regressions, logistic regression for the
treatment models, three folds, the configuration of
``test_dml_sequence_parity.py``) the R draw lies inside the range of the
Python draws, and the Python seed mean is within 0.1 sampling standard
errors of it (observed 0.027, 0.030 and 0.058 for the effect and the two
mean potential outcomes; the Python seed SDs are 0.12, 0.07 and 0.11
sampling standard errors). The learners are not the same arithmetic on the
two sides (glmnet against scikit-learn).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

_FIX = Path(__file__).parent / "_fixtures"
_PY = json.loads((_FIX / "dml_sequence_seed_mc_py.json").read_text(encoding="utf-8"))
_R = json.loads((_FIX / "dml_sequence_seed_mc_R.json").read_text(encoding="utf-8"))

SEEDS = [1000 + 100000 * k for k in range(1, 31)]
KEYS = ["effect", "mean_treat", "mean_control"]
# screen bound, in sampling standard errors (the margin the study fixed)
BOUND_SAMPLING_SE = 0.1


def _col(side, key):
    return np.array([run[key] for run in side["runs"]], dtype=float)


def test_dyntreatdml_does_not_respond_to_the_seed():
    assert [run["seed"] for run in _R["runs"]] == SEEDS
    assert _R["versions"]["causalweight"] == "1.1.6"
    for key in KEYS + ["se"]:
        values = _col(_R, key)
        assert np.ptp(values) <= 1e-12 * np.abs(values).max()


def test_python_side_varies_with_well_separated_seeds():
    assert [run["seed"] for run in _PY["runs"]] == SEEDS
    assert not _col(_PY, "n_trimmed").any() and not _col(_R, "n_trimmed").any()
    for key in KEYS:
        assert np.unique(_col(_PY, key)).size == len(SEEDS)


@pytest.mark.parametrize("key", KEYS)
def test_r_draw_lies_inside_the_python_seed_distribution(key):
    py, r = _col(_PY, key), _col(_R, key)[0]
    assert py.min() <= r <= py.max()
    assert abs(py.mean() - r) <= BOUND_SAMPLING_SE * _col(_R, "se")[0]


def test_reported_standard_errors_are_within_five_percent():
    ratio = _col(_PY, "se").mean() / _col(_R, "se")[0]
    assert 0.95 <= ratio <= 1.05
