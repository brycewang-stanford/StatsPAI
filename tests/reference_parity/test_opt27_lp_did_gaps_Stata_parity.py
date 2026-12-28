"""``sp.lp_did`` when units skip periods, against Stata ``lpdid`` 1.0.2.

Fixture: ``_fixtures/_generate_opt27_lp_did_gaps_Stata.do`` on the unbalanced
panel ``opt27_did_panel.csv`` with a few more missing values. Until 1.66 the
default (absorbing) mode counted the rows of a unit, so a change over a
skipped period stood in for a one-period change: at horizon 0 the estimate was
0.730 where ``lpdid`` has 0.690.

Sample sizes are identical; estimates and standard errors are held to 1e-9
(largest seen 1.4e-13: every regression absorbs at most two small factors).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
SPECS = {
    "plain": {},
    "x1": dict(controls=["x1"]),
    "weights": dict(weights="wt"),
    "never": dict(clean_controls="never_treated"),
    "ylag": dict(y_lags=1),
    "dylag": dict(dy_lags=1),
    "absorb": dict(absorb="region"),
}


@pytest.fixture(scope="module")
def panel():
    df = pd.read_csv(FIX / "opt27_did_panel.csv")
    key = df["id"] * 10000 + df["year"]
    for col, keys in {
        "state": [81352003, 78842004],
        "wt": [74892003, 11222002],
        "d": [60252003, 46332006, 24782009, 24662003],
    }.items():
        df[col] = df[col].astype(float).mask(key.isin(keys))
    assert df[["state", "wt", "d"]].isna().sum().tolist() == [2, 2, 4]
    return df


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(FIX / "opt27_lp_did_gaps_Stata.csv")


def _fit(df, **kw):
    # Units that skip a period around their entry leave thin samples behind.
    return sp.lp_did(
        df, "y", "id", "year", "d", cluster="state", horizons=(-3, 2), **kw
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("spec", list(SPECS))
def test_horizons_and_pooled_post_match_lpdid(panel, stata, spec):
    fit = _fit(panel, **SPECS[spec])
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = stata[stata["spec"] == spec]
    checked = 0
    for r in ref[ref["kind"] == "event"].itertuples():
        assert int(es.loc[r.h, "n_obs"]) == r.n
        if spec == "dylag" and r.h == -2:
            # The lagged change is the long difference: nothing to estimate.
            assert np.isnan(es.loc[r.h, "att"]) and abs(r.b) < 1e-10
            continue
        got = es.loc[r.h, ["att", "se"]].astype(float)  # object in pandas 2
        np.testing.assert_allclose(got, [r.b, r.se], rtol=1e-9)
        checked += 1
    assert checked >= 4
    post = ref[ref["kind"] == "post"].iloc[0]
    got = fit.model_info["pooled"]["post"]
    assert got["n_obs"] == post["n"]
    np.testing.assert_allclose(
        [got["estimate"], got["se"]], [post["b"], post["se"]], rtol=1e-9
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pooled_leads_do_not_ask_for_the_outcome_at_entry(panel, stata):
    """``lpdid`` drops a row from the pooled leads when ``y_t`` is missing.

    ``y_t`` is in none of the differences those leads average, and the leads
    one by one keep the row in both programs. Dropping it reproduces lpdid.
    """
    ref = stata[(stata["spec"] == "plain") & (stata["kind"] == "pre")].iloc[0]
    got = _fit(panel).model_info["pooled"]["pre"]
    grid = pd.MultiIndex.from_product([panel["id"].unique(), range(2001, 2010)])
    wide = panel.set_index(["id", "year"]).reindex(grid)
    y, d = wide["y"].unstack(), wide["d"].unstack()

    def lag(m, j):
        return m.shift(j, axis=1)

    rows = pd.DataFrame(
        {
            "dy": ((lag(y, 2) + lag(y, 3)) / 2 - lag(y, 1)).stack(),
            "entry": (d - lag(d, 1)).stack(),
            "d": d.stack(),
            "y": y.stack(),
        }
    )
    rows["state"] = wide["state"]
    rows["year"] = rows.index.get_level_values(1)
    rows = rows.dropna(subset=["dy", "entry", "d", "state"])
    rows = rows[(rows["entry"] == 1) | (rows["d"] == 0)]
    for sample, want in (
        (rows, (got["estimate"], got["se"], got["n_obs"])),
        (rows.dropna(subset=["y"]), (ref["b"], ref["se"], ref["n"])),
    ):
        fit = sp.feols("dy ~ entry | year", sample, vcov={"CRV1": "state"})
        assert len(sample) == want[2]
        np.testing.assert_allclose(
            [fit.params["entry"], fit.std_errors["entry"]], want[:2], rtol=1e-9
        )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("spec", ["rw", "rww"])
def test_equally_weighted_effect_is_lpdids_regression_adjustment(panel, stata, spec):
    """``lpdid, rw`` has two routes to one estimand, and they part on holes.

    Without covariates it reweights a regression; with covariates it takes the
    period means of the clean controls off the treated changes. Handing it a
    constant as the covariate selects the second route, whose estimate is ours.
    The first is up to 5% away when units skip periods (its weights are not
    those of the rows in the regression), and equal without holes
    (``test_lp_did_reweight_stata.py``). The standard errors of the second
    route are of another kind and are not compared.
    """
    fit = _fit(panel, reweight=True, weights="wt" if spec == "rww" else None)
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = stata[stata["kind"] == "event"].set_index(["spec", "h"])["b"]
    ours = [es.loc[h, "att"] for h in (-3, -2, 0, 1, 2)]
    np.testing.assert_allclose(ours, ref[f"{spec}_ra"].loc[[-3, -2, 0, 1, 2]], 1e-9)
    assert np.abs(ref[spec] / ref[f"{spec}_ra"] - 1).max() > 1e-3
    post = stata[stata["kind"] == "post"].set_index("spec")["b"]
    got = fit.model_info["pooled"]["post"]["estimate"]
    np.testing.assert_allclose(got, post[f"{spec}_ra"], rtol=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("spec", ["pmdmax", "pmd2", "pmd3"])
def test_pre_period_means_on_a_panel_with_holes(panel, stata, spec):
    mean = "max" if spec == "pmdmax" else int(spec[-1])
    es = _fit(panel.dropna(subset=["y"]), pre_mean=mean).model_info["event_study"]
    es = es.set_index("relative_time")
    ref = stata[(stata["spec"] == spec) & (stata["kind"] == "event")]
    assert len(ref) == 5 and es.loc[ref["h"], "n_obs"].tolist() == ref["n"].tolist()
    np.testing.assert_allclose(es.loc[ref["h"], ["att", "se"]], ref[["b", "se"]], 1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_missing_outcome_is_no_zero_in_the_pre_period_mean(panel, stata, monkeypatch):
    """``lpdid, pmd(max)`` divides the sum of the earlier outcomes by the number
    of earlier *rows*: a row without an outcome counts as a zero. Doing the
    same gives its numbers to 1e-9. Our mean is over the outcomes there are."""
    df = panel.sort_values(["id", "year"]).reset_index(drop=True)
    earlier = df.groupby("id")["y"].shift(1).fillna(0).groupby(df["id"]).cumsum()
    rows = df.groupby("id").cumcount()
    as_lpdid = pd.Series(
        (earlier / rows).where(rows > 0).to_numpy(),
        index=pd.MultiIndex.from_frame(df[["id", "year"]]),
    )
    ref = stata[(stata["spec"] == "pmdmax_blank") & (stata["kind"] == "event")]

    def effects():
        es = _fit(df, pre_mean="max").model_info["event_study"]
        return es.set_index("relative_time").loc[ref["h"], ["att", "se"]].to_numpy()

    assert np.abs(effects()[:, 0] / ref["b"].to_numpy() - 1).max() > 0.01

    def baseline(frame, *_):
        at = pd.MultiIndex.from_frame(frame[["id", "year"]])
        return pd.Series(as_lpdid.reindex(at).to_numpy(), index=frame.index)

    for name in ("lp_did", "_lp_did_core"):
        module = sys.modules[f"statspai.did.{name}"]
        monkeypatch.setattr(module, "_baseline", baseline, raising=True)
    np.testing.assert_allclose(effects(), ref[["b", "se"]], rtol=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_skipped_period_is_a_row_of_missing_values(panel):
    """Leaving a row out and leaving its cells empty are the same data."""
    grid = pd.MultiIndex.from_product(
        [panel["id"].unique(), range(2001, 2010)], names=["id", "year"]
    )
    filled = panel.set_index(["id", "year"]).reindex(grid).reset_index()
    assert len(filled) > len(panel)
    a, b = (_fit(d, controls=["x1"], weights="wt") for d in (panel, filled))
    pd.testing.assert_frame_equal(
        a.model_info["event_study"], b.model_info["event_study"], rtol=1e-12
    )


def test_duplicate_rows_are_refused(panel):
    with pytest.raises(MethodIncompatibility, match="one row per unit"):
        _fit(pd.concat([panel, panel.iloc[[5]]]))
