"""``sp.lp_did`` when units skip periods, against Stata ``lpdid`` 1.1.0.

Fixture: ``_fixtures/_generate_opt27_lp_did_gaps_Stata.do`` on the unbalanced
panel ``opt27_did_panel.csv`` with a few more missing values. Until 1.66 the
default (absorbing) mode counted the rows of a unit, so a change over a
skipped period stood in for a one-period change: at horizon 0 the estimate was
0.730 where ``lpdid`` has 0.690.

``lpdid`` 1.0.2 differed from these numbers in three places. Its pooled leads
asked for the outcome at entry and ``pmd(max)`` counted a missing outcome as a
zero; 1.1.0 corrected both. ``rw`` without covariates took its weights from
other rows than those of the regression, by up to 5% in the estimate; 1.1.0
still does for rows whose treatment is blank, by up to 0.1%. For
``pre_mean='max'`` 1.1.0 also keeps a row whose outcome one period earlier is
missing, and so do we.

Sample sizes are identical; estimates and standard errors are held to 1e-9
(largest seen 1.4e-13: every regression absorbs at most two small factors).
"""

from __future__ import annotations

import pathlib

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
    "rw_kept": dict(reweight=True),
    "rww_kept": dict(reweight=True, weights="wt"),
    "pmdmax_blank": dict(pre_mean="max"),
    "pmdmax": dict(pre_mean="max"),
    "pmd2": dict(pre_mean=2),
    "pmd3": dict(pre_mean=3),
}
# these are run on the panel without the rows that lack one of these
DROPPED = {
    **dict.fromkeys(["pmdmax", "pmd2", "pmd3"], ["y"]),
    **dict.fromkeys(["rw_kept", "rww_kept"], ["y", "d"]),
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
def test_horizons_and_pooled_windows_match_lpdid(panel, stata, spec):
    data = panel.dropna(subset=DROPPED.get(spec, []))
    fit = _fit(data, **SPECS[spec])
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
    for window in ("pre", "post"):
        want = ref[ref["kind"] == window].iloc[0]
        got = fit.model_info["pooled"][window]
        assert got["n_obs"] == want["n"]
        np.testing.assert_allclose(
            [got["estimate"], got["se"]], [want["b"], want["se"]], rtol=1e-9
        )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("spec", ["rw", "rww"])
def test_equally_weighted_effect_with_blank_treatment(panel, stata, spec):
    """With a blank treatment the two routes of ``lpdid, rw`` part.

    Handing it a constant as the covariate takes the period means of the clean
    controls off the treated changes; that estimate is ours. The reweighted
    regression is up to 1e-3 away, and equal once those four rows are left out
    (``rw_kept`` above). The standard errors of the first route are of another
    kind and are not compared.
    """
    fit = _fit(panel, reweight=True, weights="wt" if spec == "rww" else None)
    es = fit.model_info["event_study"].set_index("relative_time")
    ref = stata[stata["kind"] == "event"].set_index(["spec", "h"])["b"]
    hs = [-3, -2, 0, 1, 2]
    ours = es.loc[hs, "att"].astype(float)
    np.testing.assert_allclose(ours, ref[f"{spec}_ra"].loc[hs], rtol=1e-9)
    assert 1e-5 < np.abs(ref[spec] / ref[f"{spec}_ra"] - 1).max() < 2e-3
    pooled = stata[stata["spec"] == f"{spec}_ra"].set_index("kind")["b"]
    for window in ("pre", "post"):
        got = fit.model_info["pooled"][window]["estimate"]
        np.testing.assert_allclose(got, pooled[window], rtol=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_max_baseline_is_the_mean_of_the_outcomes_there_are(panel):
    """Horizon 0 by hand: the mean of every earlier observed outcome."""
    es = _fit(panel, pre_mean="max").model_info["event_study"]
    es = es.set_index("relative_time")
    d = panel.sort_values(["id", "year"]).copy()
    unit = d.groupby("id")
    earlier = unit["y"].transform(lambda s: s.expanding().mean().shift(1))
    consecutive = unit["year"].diff() == 1
    d["dy"] = d["y"] - earlier
    d["entry"] = unit["d"].diff().where(consecutive)
    d = d.dropna(subset=["dy", "entry", "d", "state"])
    d = d[(d["entry"] == 1) | (d["d"] == 0)]
    fit = sp.feols("dy ~ entry | year", d, vcov={"CRV1": "state"})
    assert len(d) == es.loc[0, "n_obs"]
    assert fit.params["entry"] == pytest.approx(es.loc[0, "att"], rel=1e-9)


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
