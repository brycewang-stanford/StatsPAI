"""``sp.lp_did(n_boot=)`` against Stata ``lpdid`` 1.0.2 with ``bootstrap()``.

Fixture: ``_fixtures/_generate_lp_did_bootstrap_Stata.do``. Twelve clusters
and 9,999 draws, so ``boottest`` and StatsPAI both use each of the 4,096 sign
vectors once and nothing is random. ``lpdid`` stores p to four digits.
``boottest`` interpolates interval ends between grid points and ours are the
exact jumps, hence 2% of a standard error (largest gap seen: 1.7%).
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
SPECS = {
    "stab4": dict(nonabsorbing=4),
    "first": dict(first_treatment=True),
    "stab4_rw": dict(nonabsorbing=4, reweight=True),
    "stab4_w": dict(nonabsorbing=4, weights="w"),
    "stab4_ylags2": dict(nonabsorbing=4, y_lags=2),
}


def _fit(**kw):
    df = pd.read_csv(FIX / "lp_did_nonabsorbing_panel.csv")
    df = df[df["unit"] <= 72]
    df = df.assign(w=1 + ((df["unit"] * 5 + df["time"] * 3) % 7) / 2)
    return sp.lp_did(df, "y", "unit", "time", "d", horizons=(-3, 3), cluster="st", **kw)


@pytest.mark.parametrize("spec", sorted(SPECS))
def test_matches_lpdid_bootstrap(spec):
    rows = json.loads((FIX / "lp_did_bootstrap_Stata.json").read_text(encoding="utf-8"))
    ref = [r for r in rows if r["spec"] == spec]
    assert len(ref) == 8  # leads 3 and 2, lags 0..3, two pooled windows
    fit = _fit(n_boot=9999, **SPECS[spec])
    es = fit.model_info["event_study"].set_index("relative_time")
    for r in ref:
        if r["h"] in fit.model_info["horizons_fitted_exactly"]:
            continue  # the lags fit this lead exactly; lpdid tests round-off
        if r["kind"] == "event":
            got = es.loc[r["h"]]
        else:
            got = fit.model_info["pooled"][r["kind"].split("_")[1]]
        assert got["pvalue"] == pytest.approx(r["p"], abs=5.1e-5)
        assert got["ci_lower"] == pytest.approx(r["lo"], abs=0.02 * got["se"])
        assert got["ci_upper"] == pytest.approx(r["hi"], abs=0.02 * got["se"])


def test_bootstrap_leaves_estimates_and_standard_errors_alone():
    a, b = _fit(nonabsorbing=4), _fit(nonabsorbing=4, n_boot=199, seed=1)
    cols = ["att", "se", "n_obs"]
    pd.testing.assert_frame_equal(
        a.model_info["event_study"][cols], b.model_info["event_study"][cols]
    )
    assert (
        b.pvalue
        == b.model_info["event_study"].query("relative_time == 0")["pvalue"].item()
    )


def test_unusable_requests_are_refused():
    with pytest.raises(MethodIncompatibility, match="at least 99"):
        _fit(nonabsorbing=4, n_boot=10)
    with pytest.raises(MethodIncompatibility, match="regression adjustment"):
        _fit(nonabsorbing=4, n_boot=999, reweight=True, controls=["st"])
