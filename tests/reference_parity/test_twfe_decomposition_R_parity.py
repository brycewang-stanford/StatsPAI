"""``sp.twfe_decomposition`` headline against ``fixest`` / Stata, weights against R.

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

* ``_fixtures/twfe_decomposition_se_Stata.json``
  (``_generate_twfe_decomposition_se_Stata.do``): ``xtreg lemp D i.year, fe
  vce(cluster countyreal)`` on all 500 counties and on 24 of them:
  coefficient, standard error, p-value and interval.

The t statistic is referred to t(G - 1) on all three sides. Until 1.60
StatsPAI used the normal: with 24 counties the p-value was 0.025 where
Stata reports 0.035.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def test_pvalue_matches_fixest(res, fe):
    """The p-value of 2e-10 amplifies the gap in t about 40 times."""
    assert res.pvalue == pytest.approx(fe["p"], rel=1e-7)
    assert res.model_info["df_inference"] == fe["n_clusters"] - 1


@pytest.mark.parametrize("sample", ["all", "few"])
def test_inference_matches_stata_xtreg(sample):
    ref = json.loads(
        (_FIX / "twfe_decomposition_se_Stata.json").read_text(encoding="utf-8")
    )[sample]
    mp = pd.read_csv(_HERE.parent / "r_parity" / "data" / "16_bjs.csv")
    if sample == "few":
        rank = mp["countyreal"].rank(method="dense").astype(int)
        mp = mp[rank % 21 == 5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.twfe_decomposition(
            mp, y="lemp", group="countyreal", time="year", first_treat="first_treat"
        )
    assert r.n_obs == ref["n"]
    assert r.model_info["df_inference"] == ref["df"] == ref["n_clusters"] - 1
    assert r.estimate == pytest.approx(ref["b"], rel=1e-9)
    assert r.se == pytest.approx(ref["se"], rel=1e-9)
    assert r.pvalue == pytest.approx(ref["pvalue"], rel=1e-7)
    np.testing.assert_allclose(r.ci, (ref["ll"], ref["ul"]), rtol=1e-8)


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
