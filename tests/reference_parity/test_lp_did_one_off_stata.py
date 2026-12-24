"""``sp.lp_did(one_off=True)`` against Stata ``lpdid`` 1.0.2 with ``oneoff``.

Fixture: ``_fixtures/_generate_lp_did_one_off_Stata.do`` on the panels of
``_generate_lp_did_one_off_data.py`` (balanced, and with rows removed).
Estimates and standard errors agree to 1e-9 and sample sizes are identical.
The fixture also holds ``stab4_first`` (``firsttreat`` with stabilized
controls), which ``sp.lp_did`` refuses: no rule we tried rebuilds its samples.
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
    "stab4": dict(nonabsorbing=4),
    "stab2": dict(nonabsorbing=2),
    "stab4_notyet": dict(nonabsorbing=4, clean_controls="not_yet_treated"),
    "first_notyet": dict(first_treatment=True),
    "stab4_never": dict(nonabsorbing=4, clean_controls="never_treated"),
    "first_never": dict(first_treatment=True, clean_controls="never_treated"),
}


def _fit(df, **kw):
    return sp.lp_did(
        df, y="y", unit="unit", time="time", treatment="d", one_off=True, **kw
    )


def _panel(name):
    return pd.read_csv(FIX / f"lp_did_one_off_{name}.csv")


@pytest.mark.parametrize("panel", ["panel", "gaps"])
@pytest.mark.parametrize("spec", sorted(SPECS))
def test_matches_lpdid_oneoff(panel, spec):
    rows = json.loads((FIX / "lp_did_one_off_Stata.json").read_text(encoding="utf-8"))
    ref = [r for r in rows if r["panel"] == panel and r["spec"] == spec]
    assert len(ref) == 12  # leads 4..2, lags 0..6, two pooled windows
    fit = _fit(_panel(panel), horizons=(-4, 6), **SPECS[spec])
    es = fit.model_info["event_study"].set_index("relative_time")
    for r in ref:
        if r["kind"] == "event":
            row = es.loc[r["h"]]
            got = (row["att"], row["se"], row["n_obs"])
        else:
            p = fit.model_info["pooled"][r["kind"].split("_")[1]]
            got = (p["estimate"], p["se"], p["n_obs"])
        assert int(got[2]) == int(r["n"]), (r["kind"], r["h"])
        assert got[0] == pytest.approx(r["estimate"], rel=1e-9, abs=1e-11)
        assert got[1] == pytest.approx(r["se"], rel=1e-9)
    assert check_lpdid_limits(fit, ref) >= 27


def test_combinations_without_a_rule_are_refused():
    df = _panel("panel")
    with pytest.raises(MethodIncompatibility, match="one_off=True needs"):
        _fit(df)
    with pytest.raises(MethodIncompatibility, match="first shock"):
        _fit(df, nonabsorbing=4, first_treatment=True)


def test_spells_marked_as_shocks_warn():
    df = pd.read_csv(FIX / "lp_did_nonabsorbing_panel.csv")
    with pytest.warns(UserWarning, match="follow a treated row"):
        _fit(df, first_treatment=True)
