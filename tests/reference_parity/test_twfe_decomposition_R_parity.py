"""``sp.twfe_decomposition`` headline against ``fixest``, weights against R.

``sp.twfe_decomposition`` reports three things on a staggered panel: the
two-way fixed-effects coefficient with its unit-clustered standard error,
its Goodman-Bacon 2x2 decomposition, and the count and sum of negative
de Chaisemartin-D'Haultfoeuille weights. Data: Track A module 16's CSV
(mpdta, 500 counties, 2003-2007).

References
----------
* ``_fixtures/twfe_decomposition_se_R.json``
  (``_generate_twfe_decomposition_se_R.R``, fixest): the coefficient and
  its standard error from ``feols(lemp ~ D | countyreal + year, cluster =
  ~countyreal)``. Tolerance 1e-9 relative; observed 1.3e-15 and 4.4e-16.
* ``_fixtures/did_synth_twfew_R.json`` (``_generate_did_synth_twfew_R.R``,
  bacondecomp 0.1.1 and TwoWayFEWeights 2.1.0): every 2x2 estimate and
  weight (1e-8, bacondecomp's own arithmetic) and the negative dCDH weights
  (count exact, sum 1e-10).

Convention, pinned below: the p-value and the confidence interval use the
normal distribution. fixest (and Stata ``xtreg, fe vce(cluster)``) refer the
same t statistic to t(G - 1); with 500 clusters the reference p-value is
2.14e-10 against 8.89e-11 here.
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

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "_fixtures"


@pytest.fixture(scope="module")
def fe():
    return json.loads(
        (_FIX / "twfe_decomposition_se_R.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def tw():
    return json.loads((_FIX / "did_synth_twfew_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def res():
    mp = pd.read_csv(_HERE.parent / "r_parity" / "data" / "16_bjs.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.twfe_decomposition(
            mp, y="lemp", group="countyreal", time="year", first_treat="first_treat"
        )


def test_coefficient_and_clustered_se_match_fixest(res, fe):
    assert res.model_info["n_units"] == fe["n_clusters"]
    assert res.estimate == pytest.approx(fe["beta"], rel=1e-9)
    assert res.model_info["twfe_beta"] == pytest.approx(fe["beta"], rel=1e-9)
    assert res.se == pytest.approx(fe["se"], rel=1e-9)


def test_pvalue_and_interval_use_the_normal_reference(res, fe):
    """Same t statistic as fixest, referred to N(0, 1) instead of t(G - 1)."""
    assert res.estimate / res.se == pytest.approx(fe["t"], rel=1e-9)
    assert res.pvalue == pytest.approx(2 * stats.norm.sf(abs(fe["t"])), rel=1e-7)
    z = stats.norm.ppf(0.975)
    np.testing.assert_allclose(
        res.ci, (fe["beta"] - z * fe["se"], fe["beta"] + z * fe["se"]), rtol=1e-9
    )
    # the reference's own p-value is the t(G - 1) tail of that statistic
    assert fe["p"] == pytest.approx(
        2 * stats.t.sf(abs(fe["t"]), fe["n_clusters"] - 1), rel=1e-9
    )


def test_two_by_two_rows_match_bacondecomp(res, tw):
    ref = pd.DataFrame(tw["bacon_mpdta"])
    ref["control"] = ref["untreated"].where(ref["untreated"] != 99999, -1)
    det = res.detail.copy()
    det["control"] = pd.to_numeric(det["control_cohort"], errors="coerce").fillna(-1)
    got = det.set_index(["treated_cohort", "control"]).sort_index()
    exp = ref.set_index(["treated", "control"]).sort_index()
    assert len(got) == len(exp) == res.model_info["n_comparisons"]
    np.testing.assert_allclose(got["estimate"], exp["estimate"], rtol=1e-8)
    np.testing.assert_allclose(got["weight"], exp["weight"], rtol=1e-8)
    assert res.model_info["bacon_att"] == pytest.approx(
        tw["bacon_mpdta"]["weighted_sum"], rel=1e-8
    )


def test_negative_dcdh_weights_match_twowayfeweights(res, tw):
    ref = tw["twfew_mpdta"]
    assert res.model_info["n_negative_weights_dcdh"] == ref["nr_minus"]
    assert res.model_info["sum_negative_weights_dcdh"] == pytest.approx(
        ref["sum_minus"], rel=1e-10
    )
