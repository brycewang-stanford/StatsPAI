"""``sp.didregress`` against Stata 18 ``didregress`` / ``xtdidregress``.

Reference: ``_fixtures/didregress_mpdta_Stata.json``, written by
``_fixtures/_generate_didregress_mpdta_Stata.do`` on
``_fixtures/didregress_mpdta.csv`` (``_generate_didregress_mpdta_data.py``:
the bundled mpdta replica with ``d`` and a deterministic covariate ``x``).
This is the frozen-fixture form of ``test_didregress_stata.py``, whose
constants were typed in from the same commands.

Eight fits: {never-treated + 2006 cohort, all cohorts} x {didregress,
xtdidregress} x {no covariate, x}. Compared: the ATET, its standard error,
p-value, confidence bounds and degrees of freedom, N, and on the
one-treatment-date sample ``estat granger`` (F, p) and ``estat ptrends``.

Tolerances
----------
* ATET, SE, bounds, p-value, Granger F and p: 1e-9 relative. Observed
  2e-13 or better on estimates and standard errors.
* The linear-trend test: 1e-9 against the centred regression that the
  generator also runs (``areg`` / ``xtreg, fe`` with time measured from the
  last pre-treatment year), and 1e-5 against ``estat ptrends`` itself.
  ``estat ptrends`` puts the trend on raw years near 2005, which are nearly
  collinear with the treatment dummy; its F differs from the centred one
  by 3e-6, inside Stata. Registered as reference numerics.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).resolve().parent / "_fixtures"
RTOL = 1e-9


@pytest.fixture(scope="module")
def ref():
    payload = json.loads(
        (_FIX / "didregress_mpdta_Stata.json").read_text(encoding="utf-8")
    )
    return {k: v for k, v in payload.items() if not k.startswith("_")}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(_FIX / "didregress_mpdta.csv", float_precision="round_trip")


def _fit(data, key):
    sample, cmd, covs = key.split("|")
    d = data[data.first_treat.isin([0, 2006])] if sample == "two_group" else data
    kwargs = {}
    if cmd == "xtdidregress":
        kwargs["id"] = "countyreal"
    if covs != "none":
        kwargs["covariates"] = [covs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.didregress(d, "lemp", "d", group="countyreal", time="year", **kwargs)


def test_grid_is_the_declared_one(ref):
    assert sorted(ref) == sorted(
        f"{s}|{c}|{x}"
        for s in ("two_group", "staggered")
        for c in ("didregress", "xtdidregress")
        for x in ("none", "x")
    )


@pytest.mark.parametrize(
    "key",
    [
        f"{s}|{c}|{x}"
        for s in ("two_group", "staggered")
        for c in ("didregress", "xtdidregress")
        for x in ("none", "x")
    ],
)
def test_atet_and_inference_match_stata(ref, data, key):
    want = ref[key]
    res = _fit(data, key)
    assert res.n_obs == want["N"]
    assert res.model_info["df"] == want["df"]
    assert res.estimate == pytest.approx(want["atet"], rel=RTOL)
    assert res.se == pytest.approx(want["se"], rel=RTOL)
    assert res.pvalue == pytest.approx(want["p"], rel=RTOL)
    assert res.ci[0] == pytest.approx(want["ll"], rel=RTOL)
    assert res.ci[1] == pytest.approx(want["ul"], rel=RTOL)


@pytest.mark.parametrize("cmd", ["didregress", "xtdidregress"])
@pytest.mark.parametrize("covs", ["none", "x"])
def test_ptrends_and_granger_match_stata(ref, data, cmd, covs):
    key = f"two_group|{cmd}|{covs}"
    want = ref[key]
    res = _fit(data, key)
    granger = sp.estat(res, "granger", print_results=False)
    assert granger["statistic"] == pytest.approx(want["granger_F"], rel=RTOL)
    assert granger["pvalue"] == pytest.approx(want["granger_p"], rel=RTOL)
    assert granger["statistic_label"] == (
        f"F({want['granger_df']}, {want['granger_df_r']})"
    )
    ptrends = sp.estat(res, "ptrends", print_results=False)
    assert ptrends["statistic_label"] == f"F(1, {want['ptrends_df_r']})"
    assert ptrends["statistic"] == pytest.approx(want["ptrends_F_centred"], rel=RTOL)
    # Stata's own estat ptrends: raw-year conditioning, see the docstring
    assert ptrends["statistic"] == pytest.approx(want["ptrends_F"], rel=1e-5)
    assert ptrends["pvalue"] == pytest.approx(want["ptrends_p"], rel=1e-5)
