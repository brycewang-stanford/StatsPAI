"""``sp.lp_did(fixed_sample=True)`` against Stata ``lpdid`` 1.0.2, ``nocomp``.

Fixture: ``_fixtures/_generate_lp_did_nocomp_Stata.do``. Sample sizes are
identical and estimates agree to 1e-9 for an absorbing treatment, a first
entry, a first entry against stabilized controls, and one-period shocks.
With ``nonabsorbing(4)`` on spells ``lpdid`` lets observations near the end of
the panel drop out as the horizon grows; ours are the same at every horizon,
so only the last horizon is compared.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp

from ._intervals import check_lpdid_limits

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
SPECS = {
    "stab4": dict(nonabsorbing=4),
    "stab4_notyet": dict(nonabsorbing=4, clean_controls="not_yet_treated"),
    "stab4_first": dict(nonabsorbing=4, first_treatment=True),
    "first_notyet": dict(first_treatment=True),
    "first_never": dict(first_treatment=True, clean_controls="never_treated"),
    "absorbing": dict(treatment="entered"),
    "absorbing_never": dict(treatment="entered", clean_controls="never_treated"),
}
ROWS = json.loads((FIX / "lp_did_nocomp_Stata.json").read_text(encoding="utf-8"))[1:]


def _departs(panel, spec):
    return panel.startswith("nonabsorbing") and spec in ("stab4", "stab4_notyet")


CASES = [
    (p, s)
    for p, s in sorted({(r["panel"], r["spec"]) for r in ROWS})
    if not _departs(p, s)
    and not (p == "nonabsorbing_gaps_clean" and s.startswith("absorbing"))
]


def _fit(panel, spec):
    df = pd.read_csv(FIX / f"lp_did_{panel}.csv").sort_values(["unit", "time"])
    df["entered"] = df.groupby("unit")["d"].cummax()
    kw = {"treatment": "d", "one_off": panel.startswith("one_off"), **SPECS[spec]}
    fit = sp.lp_did(
        df,
        y="y",
        unit="unit",
        time="time",
        horizons=(-4, 6),
        fixed_sample=True,
        **kw,
    )
    return fit.model_info["event_study"].set_index("relative_time"), fit


def _close(got, r):
    assert int(got[2]) == int(r["n"]), (r["kind"], r["h"])
    assert got[0] == pytest.approx(r["estimate"], rel=1e-9, abs=1e-11)
    assert got[1] == pytest.approx(r["se"], rel=1e-9)


@pytest.mark.parametrize("panel, spec", CASES)
def test_matches_lpdid_nocomp(panel, spec):
    es, fit = _fit(panel, spec)
    assert es.loc[0:, "n_obs"].nunique() == 1
    ref = [r for r in ROWS if (r["panel"], r["spec"]) == (panel, spec)]
    assert len(ref) == 12
    for r in ref:
        if r["kind"] == "event":
            _close(es.loc[r["h"], ["att", "se", "n_obs"]].tolist(), r)
        else:
            p = fit.model_info["pooled"][r["kind"].split("_")[1]]
            _close((p["estimate"], p["se"], p["n_obs"]), r)
    assert check_lpdid_limits(fit, ref) >= 27


def test_spells_with_a_window_meet_lpdid_at_the_last_horizon():
    es, _ = _fit("nonabsorbing_panel", "stab4")
    assert es["n_obs"].nunique() == 1
    ref = [r for r in ROWS if r["panel"] == "nonabsorbing_panel" and r["h"] == 6]
    r = next(r for r in ref if r["spec"] == "stab4")
    _close(es.loc[6, ["att", "se", "n_obs"]].tolist(), r)
