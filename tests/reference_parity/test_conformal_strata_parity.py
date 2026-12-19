"""Group-wise and stage-wise conformal effect intervals against R ``cfcausal``.

``cfcausal`` (Lei and Candes; MIT licence, commit e4ca670) is the authors'
implementation of Lei & Candes (2021) [@lei2021conformal]. The reference
numbers are in ``_fixtures/conformal_strata_R.json``, written by
``_fixtures/_generate_conformal_strata_R.R`` on the data and splits of
``_fixtures/_generate_conformal_strata_data.py``.

Both functions are assembled from one primitive, the unweighted split
conformal band of an outcome regression at level ``alpha / 2`` in each arm,
turned into an interval for ``Y(1) - Y(0)`` as ``[L1 - U0, U1 - L0]``
(``cfcausal``'s naive rule):

* ``sp.conformal_fair_ite`` calibrates the two bands separately in each
  protected group; a group with fewer than five calibration rows in an arm
  takes the largest half-width among the others (group 2 here).
* ``sp.conformal_ite_multidp`` does it at each of ``K`` decision points at
  ``alpha / K`` and adds the stage intervals.

The primitive is ``cfcausal::conformal`` + ``predict`` on the supplied rows
(least squares on both sides, ``useInf = FALSE``); the stratification is a
few lines of R in the generator, because no R package has these two
procedures as functions. Everything is deterministic: the splits are the
rows StatsPAI draws for the seeds used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "conformal_strata_R.json").read_text(encoding="utf-8"))
# Order statistics of |y - x'b| with b from least squares on about 100 rows
# (QR in R, SVD in LAPACK gelsd here): rounding only.
TOL = 1e-11


def _num(values) -> np.ndarray:
    return np.array(values, dtype=float)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FX / name, float_precision="round_trip")


@pytest.mark.parametrize("key", sorted(REF["fair"]))
def test_conformal_fair_ite_equals_cfcausal_by_group(key):
    ref = REF["fair"][key]
    seed = int(key.split("_")[0])
    res = sp.conformal_fair_ite(
        _csv("conformal_strata_fair.csv"),
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        protected="grp",
        alpha=ref["alpha"],
        seed=seed,
    )
    np.testing.assert_allclose(
        res.point_estimate, _num(ref["point"]), rtol=TOL, atol=TOL
    )
    np.testing.assert_allclose(
        res.intervals[:, 0], _num(ref["lower"]), rtol=TOL, atol=TOL
    )
    np.testing.assert_allclose(
        res.intervals[:, 1], _num(ref["upper"]), rtol=TOL, atol=TOL
    )
    assert sorted(res.group_widths) == sorted(ref["group_widths"])
    for g, width in ref["group_widths"].items():
        np.testing.assert_allclose(res.group_widths[g], float(width), rtol=TOL)
    # the group too small to calibrate takes the widest of the others
    assert ref["small_groups"] == ["2"]
    assert res.group_widths["2"] == max(res.group_widths["0"], res.group_widths["1"])


@pytest.mark.parametrize("key", sorted(REF["multidp"]))
def test_conformal_ite_multidp_equals_cfcausal_by_stage(key):
    ref = REF["multidp"][key]
    seed = int(key.split("_")[0])
    res = sp.conformal_ite_multidp(
        _csv("conformal_strata_multidp.csv"),
        y_per_stage=["y1", "y2"],
        treat_per_stage=["d1", "d2"],
        history_per_stage=[["x1", "x2"], ["x1", "x2", "y1", "d1"]],
        alpha=ref["alpha"],
        seed=seed,
    )
    assert res.n_stages == len(ref["stages"]) == 2
    for got, stage in zip(res.intervals_per_stage, ref["stages"]):
        np.testing.assert_allclose(got[:, 0], _num(stage["lower"]), rtol=TOL, atol=TOL)
        np.testing.assert_allclose(got[:, 1], _num(stage["upper"]), rtol=TOL, atol=TOL)
    cum = ref["cumulative"]
    np.testing.assert_allclose(
        res.cumulative_interval[:, 0], _num(cum["lower"]), rtol=TOL, atol=TOL
    )
    np.testing.assert_allclose(
        res.cumulative_interval[:, 1], _num(cum["upper"]), rtol=TOL, atol=TOL
    )
