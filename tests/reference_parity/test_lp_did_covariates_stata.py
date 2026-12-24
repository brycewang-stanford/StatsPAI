"""``sp.lp_did`` with covariates, lags, absorbed effects, weights and pooled
windows against Stata ``lpdid`` 1.0.2.

Fixtures: ``_fixtures/_generate_lp_did_covariates_Stata.do`` and
``_generate_lp_did_weights_Stata.do``. Sample sizes are identical, estimates
and standard errors agree to 1e-9. Two exceptions, each tested for what we
report instead: leads that the outcome lags fit exactly (``lpdid`` prints a
zero with a standard error near 1e-16, we print NaN), and ``rw`` with weights
and no covariates (``lpdid`` uses head counts in its weights).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

from ._intervals import check_lpdid_limits

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
MODES = {
    "stab4": dict(treatment="d", nonabsorbing=4),
    "first": dict(treatment="d", first_treatment=True),
    "absorbing": dict(treatment="entered"),
}
OPTIONS = {
    "x": dict(controls=["x"]),
    "ylags2": dict(y_lags=2),
    "dylags2": dict(dy_lags=2),
    "absorb": dict(absorb="region"),
    "all": dict(absorb=["region", "size"], controls=["x"], y_lags=1),
    "rw_ylags2": dict(y_lags=2, reweight=True),
    "rw_absorb": dict(absorb="region", reweight=True),
    "rw_absorb_x": dict(absorb="region", controls=["x"], reweight=True),
    "pmd2_ylags2": dict(y_lags=2, pre_mean=2),
    "w": dict(weights="w"),
    "w_x": dict(weights="w", controls=["x"]),
    "w_rw_x": dict(weights="w", controls=["x"], reweight=True),
    "pool14": dict(pooled_post=(1, 4), pooled_pre=(-4, -3)),
    "pool3": dict(pooled_post=(0, 3), pooled_pre=(-3, -2)),
}


def _rows(name):
    return json.loads((FIX / f"lp_did_{name}_Stata.json").read_text(encoding="utf-8"))


ROWS = _rows("covariates")[1:] + _rows("weights")[1:]
CASES = sorted({(r["panel"], r["spec"]) for r in ROWS if r["spec"][-5:] != "_w_rw"})


def _panel(name="panel"):
    df = pd.read_csv(FIX / f"lp_did_nonabsorbing_{name}.csv")
    df = df.sort_values(["unit", "time"]).reset_index(drop=True)
    df["entered"] = df.groupby("unit")["d"].cummax()
    df["x"] = ((df["unit"] * 7) % 11) / 11 + df["time"] * (df["unit"] % 3) / 30
    df["region"] = (df["unit"] % 4).map(lambda k: f"r{k}")
    df["size"] = df["unit"] % 3
    df["w"] = 1 + ((df["unit"] * 5 + df["time"] * 3) % 7) / 2
    return df


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.lp_did(df, y="y", unit="unit", time="time", **kw)


@pytest.mark.parametrize("panel, spec", CASES)
def test_matches_lpdid(panel, spec):
    mode, _, option = spec.partition("_")
    fit = _fit(_panel(panel), horizons=(-4, 6), **MODES[mode], **OPTIONS[option])
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = [r for r in ROWS if (r["panel"], r["spec"]) == (panel, spec)]
    assert len(ref) == 12
    exact = fit.model_info["horizons_fitted_exactly"]
    for r in ref:
        if r["kind"] == "event":
            got = es.loc[r["h"], ["att", "se", "n_obs"]].tolist()
        else:
            p = fit.model_info["pooled"][r["kind"].split("_")[1]]
            got = (p["estimate"], p["se"], p["n_obs"])
        assert int(got[2]) == int(r["n"]), (r["kind"], r["h"])
        if r["h"] in exact:
            assert np.isnan(got[0])
            assert abs(r["estimate"]) < 1e-12 and r["se"] < 1e-12
            continue
        assert got[0] == pytest.approx(r["estimate"], rel=1e-9, abs=1e-11)
        assert got[1] == pytest.approx(r["se"], rel=1e-9)
    assert check_lpdid_limits(fit, ref) >= 27


def test_leads_fitted_by_outcome_lags_warn():
    with pytest.warns(UserWarning, match="fit the long difference"):
        fit = sp.lp_did(_panel(), "y", "unit", "time", "d", nonabsorbing=4, y_lags=2)
    assert fit.model_info["horizons_fitted_exactly"] == [-2]


def test_weighted_reweight_is_the_weighted_mean_effect():
    """Both forms are sum w (y - control mean) / sum w over treated rows."""
    df = _panel("gaps_clean").assign(zero=0)
    kw = dict(treatment="d", nonabsorbing=4, weights="w", reweight=True)
    closed = _fit(df, **kw)
    adjusted = _fit(df, absorb="zero", **kw)
    assert closed.estimate == pytest.approx(adjusted.estimate, rel=1e-12)
    flat = _fit(df.assign(w=3.0), **kw)
    plain = _fit(df, **{**kw, "weights": None})
    assert flat.estimate == pytest.approx(plain.estimate, rel=1e-12)
    assert flat.se == pytest.approx(plain.se, rel=1e-12)


def test_zero_weight_drops_the_row():
    df = _panel()
    out = df["unit"] <= 30
    kw = dict(treatment="d", first_treatment=True)
    a = _fit(df.assign(w=np.where(out, 0.0, 2.0)), weights="w", **kw)
    b = _fit(df[~out], **kw)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-12)
    assert a.se == pytest.approx(b.se, rel=1e-12)


def test_effects_that_determine_treatment_are_refused():
    df = _panel()
    entry = df.groupby("unit")["entered"].diff().fillna(0)
    with pytest.raises(DataInsufficient, match="reproduce the treatment"):
        _fit(df.assign(entry=entry), treatment="entered", absorb="entry")


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(y_lags=0), "y_lags must be"),
        (dict(dy_lags=1.5), "dy_lags must be"),
        (dict(pooled_post=(4, 1)), "pooled_post must be"),
        (dict(pooled_pre=(-3, 0)), "pooled_pre must be"),
        (dict(weights="neg"), "finite numbers"),
        (dict(n_boot=999, reweight=True, y_lags=1), "regression adjustment"),
    ],
)
def test_bad_requests_are_refused(kw, match):
    with pytest.raises(MethodIncompatibility, match=match):
        _fit(_panel().assign(neg=-1.0), treatment="d", first_treatment=True, **kw)
