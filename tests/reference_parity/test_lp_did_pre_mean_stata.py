"""``sp.lp_did(pre_mean=)`` against Stata ``lpdid`` 1.0.2 with ``pmd()``.

Fixture: ``_fixtures/_generate_lp_did_pmd_Stata.do``. Sample sizes are
identical, estimates and standard errors agree to 1e-9. ``lpdid`` does not
estimate horizon -1; we do.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

from ._intervals import check_lpdid_limits

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
SPECS = {
    "stab4_k4": dict(nonabsorbing=4, pre_mean=4),
    "stab4_k2": dict(nonabsorbing=4, pre_mean=2),
    "first_max": dict(first_treatment=True, pre_mean="max"),
    "first_k3": dict(first_treatment=True, pre_mean=3),
    "absorbing_max": dict(treatment="entered", pre_mean="max"),
    "absorbing_k3": dict(treatment="entered", pre_mean=3),
}
ROWS = json.loads((FIX / "lp_did_pmd_Stata.json").read_text(encoding="utf-8"))[1:]


def _fit(panel, **spec):
    df = pd.read_csv(FIX / f"lp_did_{panel}.csv").sort_values(["unit", "time"])
    df["entered"] = df.groupby("unit")["d"].cummax()
    kw = {"treatment": "d", "one_off": panel == "one_off_panel", **spec}
    return sp.lp_did(df, y="y", unit="unit", time="time", horizons=(-4, 6), **kw)


@pytest.mark.parametrize("panel, spec", sorted({(r["panel"], r["spec"]) for r in ROWS}))
def test_matches_lpdid_pmd(panel, spec):
    fit = _fit(panel, **SPECS[spec])
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = [r for r in ROWS if (r["panel"], r["spec"]) == (panel, spec)]
    assert len(ref) == 12
    for r in ref:
        if r["kind"] == "event":
            got = es.loc[r["h"], ["att", "se", "n_obs"]].tolist()
        else:
            p = fit.model_info["pooled"][r["kind"].split("_")[1]]
            got = (p["estimate"], p["se"], p["n_obs"])
        assert int(got[2]) == int(r["n"]), (r["kind"], r["h"])
        assert got[0] == pytest.approx(r["estimate"], rel=1e-9, abs=1e-11)
        assert got[1] == pytest.approx(r["se"], rel=1e-9)
    assert check_lpdid_limits(fit, ref) >= 27


def test_one_baseline_period_is_the_default():
    a = _fit("nonabsorbing_panel", first_treatment=True)
    b = _fit("nonabsorbing_panel", first_treatment=True, pre_mean=1)
    pd.testing.assert_frame_equal(
        a.model_info["event_study"], b.model_info["event_study"]
    )


def test_bad_baselines_are_refused():
    for bad in (0, 2.5, "all"):
        with pytest.raises(MethodIncompatibility, match="positive integer"):
            _fit("nonabsorbing_panel", first_treatment=True, pre_mean=bad)
    with pytest.raises(MethodIncompatibility, match="earlier spell"):
        _fit("nonabsorbing_panel", nonabsorbing=4, pre_mean="max")
