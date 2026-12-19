"""``sp.did`` (the dispatcher) against R ``did`` and ``fixest``.

``sp.did`` chooses an estimator from ``method=`` and forwards the arguments.
The estimators have their own reference tests; what was never checked is the
entry point itself: that ``estimator=``, ``control_group=``, ``base_period=``,
``anticipation=``, ``weights=``, ``cluster=``, ``panel=`` and ``covariates=``
reach the estimator and that the number coming back is the reference's. A
dropped argument still returns a plausible estimate (``weights=`` and
``cluster=`` were both dropped on the staggered branch at one time), so the
cases below vary every forwarded argument.

References (frozen, read from committed fixtures)
-------------------------------------------------
* ``_fixtures/cs_options_R.json``: R ``did`` 2.5.1 / ``DRDID`` 1.3.0 on
  ``did::mpdta`` (``tests/orig_parity/data/02_mpdta_original.csv``), written
  by ``_generate_cs_options_R.R``. Group-time cells, their analytic standard
  errors and the four ``aggte`` aggregates, for seven option sets.
* ``_fixtures/sunab_event_time_R.json``: ``fixest`` 0.14.0 on
  ``tests/r_parity/data/05_sunab.csv``, written by
  ``_generate_sunab_event_time_R.R``.

Not compared: the standard error of ``sp.did(aggregation=...)`` on the
Callaway-Sant'Anna branch. The dispatcher leaves ``aggte`` at its default
multiplier bootstrap (as ``did::aggte`` does), which is random; the analytic
aggregate standard errors are compared through ``sp.aggte(bstrap=False)`` in
``test_cs_options_R_parity.py``. The point estimates of the aggregates do not
depend on the bootstrap and are compared here.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_ROOT = Path(__file__).resolve().parents[2]
_FIX = Path(__file__).parent / "_fixtures"
_CS = json.loads((_FIX / "cs_options_R.json").read_text(encoding="utf-8"))
_SA = json.loads((_FIX / "sunab_event_time_R.json").read_text(encoding="utf-8"))

# Same budget as test_cs_options_R_parity.py, which compares the estimator
# these calls dispatch to with the same fixture: measured worst case 2.1e-8
# (a standard error of the improved doubly-robust estimator, whose nuisance
# fits are iterative on both sides).
_RTOL = 1e-7

#: R est_method -> the ``estimator=`` value sp.did forwards.
_EST = {
    "drimp": "drimp",
    "drimp_rc": "drimp",
    "ipw_abadie": "ipw_abadie",
    "ipw": "ipw",
    "dr": "dr",
    "reg": "reg",
}
_CASE_IDS = [
    "drimp_nev_universal",  # estimator, covariates
    "drimp_nyt_varying",  # control_group, base_period
    "ipw_abadie_nev_universal",
    "ipw_cluster",  # cluster -> clustervars
    "ant1_dr_weighted",  # anticipation, weights
    "ant1_reg_cluster_nyt",
    "drimp_rcs",  # panel=False
]


@pytest.fixture(scope="module")
def mpdta() -> pd.DataFrame:
    df = pd.read_csv(_ROOT / "tests" / "orig_parity" / "data" / "02_mpdta_original.csv")
    df["state"] = df["countyreal"] // 1000
    df["w"] = 1 + (df["countyreal"] % 7) / 7
    return df


def _did(df: pd.DataFrame, cid: str, **extra):
    case = _CS["cases"][cid]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.did(
            df,
            y="lemp",
            treat="first_treat",
            time="year",
            id="countyreal",
            method="cs",
            covariates=["lpop"] if case["x"] else None,
            estimator=_EST[case["est"]],
            control_group=case["control_group"],
            base_period=case["base_period"],
            anticipation=case.get("anticipation", 0),
            weights=case.get("weights"),
            cluster=case.get("clustervars"),
            panel=case["panel"],
            **extra,
        )


def test_fixture_versions():
    assert _CS["meta"]["did_version"] == "2.5.1"
    assert _SA["fixest"] == "0.14.0"
    assert set(_CASE_IDS) <= set(_CS["cases"])


@pytest.mark.parametrize("cid", _CASE_IDS)
def test_group_time_cells_match_r_did(mpdta, cid):
    case = _CS["cases"][cid]
    fit = _did(mpdta, cid)
    ref = pd.DataFrame({k: case[k] for k in ("group", "time", "att", "se")}).set_index(
        ["group", "time"]
    )
    got = fit.detail.set_index(["group", "time"])[["att", "se"]]
    assert set(got.index) == set(ref.index)
    ref = ref.loc[got.index]
    np.testing.assert_allclose(got["att"], ref["att"], rtol=_RTOL, atol=1e-12)
    np.testing.assert_allclose(got["se"], ref["se"], rtol=_RTOL)


@pytest.mark.parametrize("cid", _CASE_IDS)
def test_headline_is_r_simple_aggregate_with_its_analytic_se(mpdta, cid):
    ref = _CS["cases"][cid]["agg"]["simple"]
    fit = _did(mpdta, cid)
    assert fit.estimate == pytest.approx(ref["att"], rel=_RTOL)
    assert fit.se == pytest.approx(ref["se"], rel=_RTOL)


@pytest.mark.parametrize("agg", ["simple", "dynamic", "group", "calendar"])
@pytest.mark.parametrize("cid", _CASE_IDS)
def test_aggregation_argument_returns_r_aggte_estimate(mpdta, cid, agg):
    ref = _CS["cases"][cid]["agg"][agg]
    out = _did(mpdta, cid, aggregation=agg, n_boot=20, random_state=1)
    assert out.estimate == pytest.approx(ref["att"], rel=_RTOL)
    if agg == "simple":
        return
    key = {"dynamic": "relative_time", "group": "group", "calendar": "time"}[agg]
    want = pd.DataFrame({"att": ref["att_egt"], "se": ref["se_egt"]}, index=ref["egt"])
    want = want.dropna()
    want = want[want["se"] > 0]  # R lists the normalised reference event time
    got = out.detail.set_index(key)["att"].loc[want.index]
    np.testing.assert_allclose(got, want["att"], rtol=_RTOL, atol=1e-12)


def test_sun_abraham_branch_matches_fixest():
    data = pd.read_csv(_ROOT / "tests" / "r_parity" / "data" / "05_sunab.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.did(
            data,
            y="lemp",
            treat="first_treat",
            time="year",
            id="countyreal",
            method="sun_abraham",
            aggregation="event_time",
        )
    # Same budget as test_sunab_event_time_aggregate_parity.py (1e-8).
    assert fit.estimate == pytest.approx(_SA["att_event_time"], rel=1e-8)
    assert fit.se == pytest.approx(_SA["se_event_time"], rel=1e-8)
    assert int(fit.n_obs) == _SA["n"]
