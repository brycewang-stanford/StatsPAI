"""``sp.lp_did(reweight=True)`` against Stata ``lpdid`` 1.0.2 with ``rw``.

Fixture: ``_fixtures/_generate_lp_did_reweight_Stata.do``. Without covariates
``lpdid`` agrees with the closed form to about 1e-7 (relative), so the
tolerance is 5e-7; with a covariate (regression adjustment) 1e-9. On the panel
with gaps only the sample sizes are compared: ``lpdid``'s weights there are not
``n_t / n0_t`` of the regression sample. The identity test states what we report.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp
from statspai.did._lp_did_nonabsorbing import NonabsorbingDesign

from ._intervals import check_lpdid_limits

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
SPECS = {
    "stab4": dict(nonabsorbing=4),
    "first_notyet": dict(first_treatment=True),
    "stab4_cluster_st": dict(nonabsorbing=4, cluster="st"),
    "absorbing": dict(treatment="entered"),
    "absorbing_never": dict(treatment="entered", clean_controls="never_treated"),
    "absorbing_x": dict(treatment="entered", controls=["x"]),
}
ROWS = json.loads((FIX / "lp_did_reweight_Stata.json").read_text(encoding="utf-8"))[1:]
CASES = sorted({(r["panel"], r["spec"]) for r in ROWS})


def _panel(name):
    df = pd.read_csv(FIX / f"lp_did_{name}.csv").sort_values(["unit", "time"])
    df["entered"] = df.groupby("unit")["d"].cummax()
    df["x"] = ((df["unit"] * 7) % 11) / 11 + df["time"] * (df["unit"] % 3) / 30
    return df


@pytest.mark.parametrize("panel, spec", CASES)
def test_matches_lpdid_rw(panel, spec):
    kw = {"treatment": "d", "one_off": panel == "one_off_panel", **SPECS[spec]}
    fit = sp.lp_did(
        _panel(panel),
        y="y",
        unit="unit",
        time="time",
        horizons=(-4, 6),
        reweight=True,
        **kw,
    )
    es = fit.model_info["event_study"].set_index("relative_time")
    rel = 1e-9 if spec == "absorbing_x" else 5e-7
    ref = [r for r in ROWS if (r["panel"], r["spec"]) == (panel, spec)]
    assert len(ref) == 12
    for r in ref:
        if r["kind"] == "event":
            row = es.loc[r["h"]]
            got = (row["att"], row["se"], row["n_obs"])
        else:
            p = fit.model_info["pooled"][r["kind"].split("_")[1]]
            got = (p["estimate"], p["se"], p["n_obs"])
        assert int(got[2]) == int(r["n"]), (r["kind"], r["h"])
        if panel != "nonabsorbing_gaps_clean":
            assert got[0] == pytest.approx(r["estimate"], rel=rel, abs=2e-7)
            assert got[1] == pytest.approx(r["se"], rel=rel)
    if panel != "nonabsorbing_gaps_clean":
        assert check_lpdid_limits(fit, ref) >= 27


def test_is_the_plain_mean_over_treated_rows():
    df = _panel("nonabsorbing_gaps_clean")
    fit = sp.lp_did(
        df, "y", "unit", "time", "d", nonabsorbing=4, reweight=True, horizons=(0, 3)
    )
    s = NonabsorbingDesign(
        df,
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        stabilization=4,
        first_treatment=False,
        clean_controls="stabilized",
        carry=["unit"],
    ).sample(3)
    control_mean = s[s["_delta_d"] == 0].groupby("time")["_dy"].mean()
    t = s[s["_delta_d"] == 1]
    want = (t["_dy"] - t["time"].map(control_mean)).mean()
    es = fit.model_info["event_study"].set_index("relative_time")
    assert es.loc[3, "att"] == pytest.approx(want, rel=1e-12)
