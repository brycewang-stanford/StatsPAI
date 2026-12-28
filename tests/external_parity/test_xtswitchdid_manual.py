"""``sp.did_multiplegt_dyn`` against the StataNow manual entry for ``xtswitchdid``.

Reference numbers: https://www.stata.com/manuals/causalxtswitchdid.pdf,
examples 1, 4, 5 and 6, read off the printed output (2026-12-19). The command
needs StataNow, so nothing here comes from running it.

Two conventions separate the printed table from ``normalized=True``:

* ``xtswitchdid`` drops incomplete rows but keeps the calendar. 2020 has no
  outcome and no covariates for any team, so its rows stay in, with the outcome
  missing and the covariates set to zero, where no difference uses them. Left
  missing, the covariates would take 2020 out of the calendar: that is what the
  authors' ``did_multiplegt_dyn`` does (last test, run in Stata 18).
* The dose that normalizes an effect sums the treatment over *complete* rows
  only, so 2020 adds nothing to it. ``did_multiplegt_dyn`` counts the known
  2020 treatment. The test rebuilds that dose and divides the raw effect and
  standard error by it.

The manual prints seven significant digits; ``REL`` allows for that and for
the single-precision outcome and covariates in the file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.datasets import _fetch
from tests._remote_data import load_or_skip

REL = 2e-6

HOCKEY = _fetch.RemoteFile(
    filename="stata_r19_hockey.dta",
    url="https://www.stata-press.com/data/r19/hockey.dta",
    sha256="09f5edc7d4b5c26488af2f6f5cc0fa3c11ca5a4e330ea015912ddef328968c1e",
    size=177838,
    licence="not stated; downloaded, never redistributed",
    origin="Stata Press, example data of [CAUSAL] xtswitchdid",
)
COVARIATES = ["lwinpct", "schedule"]

# fmt: off
EFFECTS = [-6.871766, -2.75066, -3.061524, -1.038777, -.9033563, -1.140814,
           -.9005077, -1.239846, .7121286, -1.615785, -1.405509, -1.613272,
           -1.213585, -.3144064]
SE_TEAM = [2.679854, 1.380428, .8162018, .7065305, .5854862, .4573033,
           .4021147, .4123365, .9774432, .3346074, .457877, .430911,
           .3641668, .3203691]
SE_LEAGUE_CLUSTER = [2.731872, .9620966, 1.264431, .6633062, .7267021,
                     .3921218, .213569, .2984216, .8880673, .6452509,
                     1.287507, 1.357707, .9524794, .3302621]
LEAGUE_EFFECTS = [-5.272442, -2.330813, -2.911389, -1.00979, -.7906042,
                  -.9883763, -.7840238, -.8602774, .775594, -1.339494,
                  -1.249448, -1.611414, -1.067826, -.2887542]
LEAGUE_SE = [2.456315, .8055745, 1.066263, .6159314, .6420756, .4369299,
             .3195645, .4150936, .848628, .4164269, 1.324925, 1.386344,
             .9374129, .383987]
# Placebos -1 to -4, whose windows do not span 2020.
PLACEBO = {-1: (-4.016654, 3.185429), -2: (-.3029398, 1.40519),
           -3: (1.016594, .7035227), -4: (-.4558745, .6090937)}
# supergroup(region); exposure 9 is omitted.
SUPERGROUP = {1: -6.155398, 2: -2.284206, 3: -2.285472, 4: -.8643861,
              5: -1.110083, 6: -1.896084, 7: -1.172279, 8: -1.248924,
              10: -1.792667}
# fmt: on


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    if not _fetch.is_cached(HOCKEY) and not _fetch.fetch_allowed_in_tests():
        pytest.skip("hockey.dta is not cached; set STATSPAI_FETCH_DATASETS=1")
    path = load_or_skip(lambda: _fetch.fetch(HOCKEY))
    return pd.read_stata(path, convert_categoricals=False)


@pytest.fixture(scope="module")
def complete(raw) -> pd.Series:
    return raw[["injdays", *COVARIATES]].notna().all(axis=1)


@pytest.fixture(scope="module")
def panel(raw, complete) -> pd.DataFrame:
    out = raw[complete | (raw["year"] == 2020)].copy()
    out[COVARIATES] = out[COVARIATES].fillna(0.0)
    return out


def _fit(data, **kwargs):
    call = dict(
        group="team",
        time="year",
        treatment="safety",
        controls=COVARIATES,
        dynamic=13,
    )
    call.update(kwargs)
    return sp.did_multiplegt_dyn(data, "injdays", **call)


def _effects(result) -> pd.DataFrame:
    d = result.detail
    return d[d["horizon"] >= 0].set_index("horizon")


def _changes(raw, complete):
    """Treatment minus its initial value on complete rows, and switch years."""
    years = range(2010, 2026)
    wide = raw[complete].pivot(index="team", columns="year", values="safety")
    wide = wide.reindex(columns=years)
    base = wide.bfill(axis=1)[2010]
    change = wide.sub(base, axis=0)
    first = change.where(change != 0).apply(pd.Series.first_valid_index, axis=1)
    return wide, change, first


def _mean_dose(raw, complete) -> np.ndarray:
    """Average |treatment change| over complete rows, per exposure 1..14."""
    wide, change, first = _changes(raw, complete)
    switchers = first.dropna().astype(int)
    out = []
    for exposure in range(1, 15):
        doses = [
            abs(change.loc[g, f : f - 1 + exposure].sum())
            for g, f in switchers.items()
            if f - 1 + exposure <= 2025
            and pd.notna(wide.loc[g, f - 1 + exposure])
            and pd.notna(wide.loc[g, f - 1])
        ]
        out.append(np.mean(doses))
    return np.array(out)


def test_effects_and_standard_errors(raw, complete, panel):
    d = _effects(_fit(panel))
    dose = _mean_dose(raw, complete)
    np.testing.assert_allclose(d["delta_l"] / dose, EFFECTS, rtol=REL)
    np.testing.assert_allclose(d["se"] / dose, SE_TEAM, rtol=REL)


def test_standard_errors_clustered_by_league(raw, complete, panel):
    d = _effects(_fit(panel, cluster="league"))
    dose = _mean_dose(raw, complete)
    np.testing.assert_allclose(d["se"] / dose, SE_LEAGUE_CLUSTER, rtol=REL)


def test_average_total_effect_and_placebos(panel):
    r = _fit(panel, placebo=6)
    # estat total
    assert r.estimate == pytest.approx(-8.65764, rel=REL)
    assert r.se == pytest.approx(2.281467, rel=REL)
    # estat ptrends: chi2(6) = 6.55, Prob > chi2 = 0.3647
    joint = r.model_info["joint_placebo_test"]
    assert joint["df"] == 6
    assert joint["statistic"] == pytest.approx(6.55, abs=0.005)
    assert joint["pvalue"] == pytest.approx(0.3647, abs=5e-5)

    d = _fit(panel, placebo=4, normalized=True).detail.set_index("horizon")
    for h, (b, se) in PLACEBO.items():
        assert d.loc[h, "delta_l"] == pytest.approx(b, rel=REL)
        assert d.loc[h, "se"] == pytest.approx(se, rel=REL)


def test_league_level_groups(panel):
    """``group(league)``: cell means weighted by the number of teams.

    The manual's effects and standard errors share one divisor per exposure,
    so their ratio is free of the dose convention.
    """
    cells = (
        panel.groupby(["league", "year"])
        .agg(
            injdays=("injdays", "mean"),
            lwinpct=("lwinpct", "mean"),
            schedule=("schedule", "mean"),
            safety=("safety", "first"),
            teams=("injdays", "count"),
        )
        .reset_index()
    )
    cells.loc[cells["year"] == 2020, "teams"] = 1
    d = _effects(_fit(cells, group="league", weights="teams"))
    z = np.array(LEAGUE_EFFECTS) / np.array(LEAGUE_SE)
    np.testing.assert_allclose(d["delta_l"] / d["se"], z, rtol=REL)


def test_supergroups_pool_the_covariate_slopes(raw, complete, panel):
    """``supergroup(region)``: one slope vector per initial treatment.

    The first differences are regressed on the covariate changes and
    region-by-year effects, over consecutive years before any switch, in the
    regions that have both switchers and controls (2, 3 and 4 for the only
    initial treatment that does, zero). ``trends_nonparam=`` with
    ``controls=`` follows the authors' command instead and fits the slopes
    within each region, so the adjustment is made here and the DID is ours.
    """
    _, change, first = _changes(raw, complete)
    start = raw.sort_values("year").groupby("team")["safety"].first()
    df = panel[(panel["team"].map(start) == 0) & panel["region"].isin([2, 3, 4])]
    df = df.sort_values(["team", "year"]).reset_index(drop=True)
    by_team = df.groupby("team")
    diffs = by_team[["injdays", *COVARIATES]].diff()
    keep = by_team["year"].diff().eq(1) & diffs.notna().all(axis=1)
    switch = df["team"].map(first)
    keep &= switch.isna() | (df["year"] < switch)
    within = diffs[keep] - diffs[keep].groupby(
        [df.loc[keep, "region"], df.loc[keep, "year"]]
    ).transform("mean")
    slopes = np.linalg.lstsq(
        within[COVARIATES].to_numpy(float),
        within["injdays"].to_numpy(float),
        rcond=None,
    )[0]
    df["adjusted"] = df["injdays"] - df[COVARIATES].to_numpy(float) @ slopes
    fit = sp.did_multiplegt_dyn(
        df,
        "adjusted",
        group="team",
        time="year",
        treatment="safety",
        dynamic=9,
        trends_nonparam=["region"],
    )
    effects = _effects(fit)["delta_l"]
    # Switchers of region 3 and 4 have no control after 2019, so the last
    # exposure rests on region 2.
    for exposure, printed in SUPERGROUP.items():
        regions = [2] if exposure == 10 else [2, 3, 4]
        teams = df.loc[df["region"].isin(regions), "team"].unique()
        doses = []
        for g, f in first.reindex(teams).dropna().astype(int).items():
            last = f - 1 + exposure
            if last > (2021 if exposure == 10 else 2019) and f == 2012:
                continue
            if f != 2012 and f != 2013:
                continue  # region 2's 2022 switchers: no controls left
            if pd.isna(change.loc[g].get(last)) or pd.isna(change.loc[g, f - 1]):
                continue
            doses.append(change.loc[g, f:last].sum())
        assert effects[exposure - 1] / np.mean(doses) == pytest.approx(
            printed, rel=REL
        )


def test_dropping_2020_warns_about_the_gap(raw, complete):
    with pytest.warns(UserWarning, match="gap: 2019 to 2021"):
        _fit(raw[complete], dynamic=2)


def test_a_year_without_covariates_leaves_the_calendar(raw, complete):
    """``did_multiplegt_dyn injdays team year safety, effects(5) placebo(2)
    controls(lwinpct schedule) cluster(league)`` in Stata 18 (2026-12-28)."""
    rows = raw[complete | (raw["year"] == 2020)]
    with pytest.warns(UserWarning, match="gap: 2019 to 2021"):
        fit = _fit(rows, dynamic=4, placebo=2, cluster="league")
    printed = [
        (-11.216165454979, 4.450608532779),
        (-8.986854968889, 3.125584502250),
        (-15.075529988759, 6.207957830426),
        (-6.692237265944, 4.253171044833),
        (-7.385516848834, 5.683338084338),
    ]
    # the file holds the outcome in single precision
    d = _effects(fit)[["delta_l", "se"]]
    np.testing.assert_allclose(d, printed, rtol=1e-7)
    total = [fit.estimate, fit.se]
    np.testing.assert_allclose(total, [-6.039044030941, 2.436097038367], rtol=1e-7)
