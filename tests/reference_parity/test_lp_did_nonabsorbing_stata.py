"""``sp.lp_did`` on a treatment that switches off and on again, against Stata.

Reference: ``lpdid`` 1.0.2 (Busch and Girardi, SSC S459273), the authors'
companion to Dube, Girardi, Jorda and Taylor (2025), with its
``nonabsorbing()`` option. Fixture written by
``_fixtures/_generate_lp_did_nonabsorbing_Stata.do`` on three panels from
``_fixtures/_generate_lp_did_nonabsorbing_data.py``:

* ``panel``: balanced, with entries, exits, late and quick re-entries;
* ``gaps_clean``: rows removed, no change of status inside a gap;
* ``unbalanced``: rows removed, some units change status inside a gap.

On the first two every horizon and both pooled windows agree with ``lpdid``:
identical sample sizes, estimates and standard errors to 1e-9 (observed
below 1e-12; ``reghdfe`` solves to 1e-8 by default but these designs absorb one
factor, which it does in closed form).

On ``unbalanced`` the two differ on purpose. ``lpdid`` counts a change of
status only between consecutive observed periods, so a unit that entered
during a gap never "enters" and its treated periods are used as
not-yet-treated controls. ``sp.lp_did`` counts the switch. The tests rebuild
``lpdid``'s samples from its rule to show that this is the whole difference.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.did._lp_did_nonabsorbing import NonabsorbingDesign

from ._intervals import check_lpdid_limits

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
HORIZONS = (-4, 6)

SPECS = {
    "stab4": dict(nonabsorbing=4),
    "stab2": dict(nonabsorbing=2),
    "stab4_notyet": dict(nonabsorbing=4, clean_controls="not_yet_treated"),
    "first_notyet": dict(first_treatment=True),
    "stab4_first": dict(nonabsorbing=4, first_treatment=True),
    "stab4_never": dict(nonabsorbing=4, clean_controls="never_treated"),
    "first_never": dict(first_treatment=True, clean_controls="never_treated"),
    "stab4_cluster_st": dict(nonabsorbing=4, cluster="st"),
}


@pytest.fixture(scope="module")
def stata():
    rows = json.loads(
        (FIX / "lp_did_nonabsorbing_Stata.json").read_text(encoding="utf-8")
    )
    return pd.DataFrame([r for r in rows if r["kind"] != "meta"])


def _panel(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"lp_did_nonabsorbing_{name}.csv")


def _fit(name: str, spec: str):
    return sp.lp_did(
        _panel(name),
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        horizons=HORIZONS,
        **SPECS[spec],
    )


@pytest.mark.parametrize("panel", ["panel", "gaps_clean"])
@pytest.mark.parametrize("spec", sorted(SPECS))
def test_event_study_and_pooled_match_lpdid(stata, panel, spec):
    fit = _fit(panel, spec)
    ref = stata[(stata["panel"] == panel) & (stata["spec"] == spec)]
    es = fit.model_info["event_study"].set_index("relative_time")
    events = ref[ref["kind"] == "event"]
    assert len(events) == 10  # leads 4..2, lags 0..6
    for r in events.itertuples():
        h = int(r.h)
        assert int(es.loc[h, "n_obs"]) == int(r.n), (h, "n")
        assert es.loc[h, "att"] == pytest.approx(r.estimate, rel=1e-9, abs=1e-11)
        assert es.loc[h, "se"] == pytest.approx(r.se, rel=1e-9)
    for key in ("pre", "post"):
        r = ref[ref["kind"] == f"pooled_{key}"].iloc[0]
        got = fit.model_info["pooled"][key]
        assert got["n_obs"] == int(r.n)
        assert got["estimate"] == pytest.approx(r.estimate, rel=1e-9, abs=1e-11)
        assert got["se"] == pytest.approx(r.se, rel=1e-9)
    assert check_lpdid_limits(fit, ref.to_dict("records")) >= 27


@pytest.mark.parametrize(
    "spec, L, clean",
    [
        ("stab4", 4, "stabilized"),
        ("stab2", 2, "stabilized"),
        ("stab4_notyet", 4, "not_yet_treated"),
        ("stab4_never", 4, "never_treated"),
    ],
)
def test_lpdid_samples_on_hidden_switches_follow_from_its_rule(stata, spec, L, clean):
    """With switches hidden in gaps, lpdid's sample is ours under its rule."""
    df = _panel("unbalanced").sort_values(["unit", "time"]).reset_index(drop=True)
    ref = stata[
        (stata["panel"] == "unbalanced")
        & (stata["spec"] == spec)
        & (stata["kind"] == "event")
    ]

    def sizes(hidden: bool):
        d = NonabsorbingDesign(
            df,
            y="y",
            unit="unit",
            time="time",
            treatment="d",
            stabilization=L,
            first_treatment=False,
            clean_controls=clean,
            carry=["unit"],
            hidden_changes=hidden,
        )
        return {int(r.h): len(d.sample(int(r.h))) for r in ref.itertuples()}

    lpdid_n = {int(r.h): int(r.n) for r in ref.itertuples()}
    assert sizes(hidden=False) == lpdid_n
    ours = sizes(hidden=True)
    if clean == "never_treated":
        # never-treated controls are unaffected; only the treated arm's
        # stabilization window sees the hidden switches
        assert all(ours[h] <= lpdid_n[h] for h in ours)
    else:
        # the units lpdid takes for clean are not clean
        assert all(ours[h] < lpdid_n[h] for h in ours)


def test_unit_that_entered_in_a_gap_is_not_a_not_yet_treated_control():
    """0 0 0 . 1 1 1: treated from the gap on, never a not-yet-treated row."""
    rows = []
    for i in range(6):
        for t in range(1, 11):
            rows.append({"unit": i, "time": t, "d": 0, "y": float(i + t)})
    for t in range(1, 11):  # unit 6 enters at t=5 and stays
        rows.append({"unit": 6, "time": t, "d": int(t >= 5), "y": float(t)})
    for t in range(1, 11):  # unit 7 enters at t=4, which is not observed
        if t != 4:
            rows.append({"unit": 7, "time": t, "d": int(t >= 4), "y": float(t)})
    df = pd.DataFrame(rows).sort_values(["unit", "time"]).reset_index(drop=True)
    kw = dict(
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        stabilization=None,
        first_treatment=True,
        clean_controls="not_yet_treated",
        carry=["unit"],
    )
    ours = NonabsorbingDesign(df, **kw).sample(0)
    theirs = NonabsorbingDesign(df, hidden_changes=False, **kw).sample(0)
    late = ours[ours["unit"] == 7]
    assert set(late["time"]) == {2, 3}  # only while still untreated
    assert set(theirs[theirs["unit"] == 7]["time"]) == {2, 3, 6, 7, 8, 9, 10}


def _on_off_on(n=300, T=14, effect=1.5, seed=0):
    """A third never treated, a third enters at 4, a third is on in 4-6, off
    in 7-9 and on again from 10. Constant effect, gone the period after exit."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a = rng.normal()
        for t in range(1, T + 1):
            if i % 3 == 0:
                d = 0
            elif i % 3 == 1:
                d = int(t >= 4)
            else:
                d = int(4 <= t <= 6 or t >= 10)
            y = a + 0.3 * t + effect * d + rng.normal(scale=0.5)
            rows.append({"unit": i, "time": t, "d": d, "y": y})
    return pd.DataFrame(rows)


def test_known_effect_is_recovered_at_every_horizon():
    """Without carry-over the effect of staying treated is 1.5 at each lag."""
    df = _on_off_on()
    fit = sp.lp_did(
        df,
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        horizons=(-3, 4),
        nonabsorbing=2,
    )
    es = fit.model_info["event_study"].set_index("relative_time")
    for h in range(0, 5):
        assert abs(es.loc[h, "att"] - 1.5) < 4 * es.loc[h, "se"]
        assert es.loc[h, "se"] < 0.15
    for h in (-3, -2):
        assert abs(es.loc[h, "att"]) < 4 * es.loc[h, "se"]
    assert fit.model_info["pooled"]["post"]["estimate"] == pytest.approx(1.5, abs=0.2)


def test_absorbing_rule_on_a_reversing_panel_warns_and_is_biased():
    """The default rule keeps exits in the treated arm: lag 3+ is pulled to 0."""
    df = _on_off_on()
    with pytest.warns(UserWarning, match="switches back off"):
        plain = sp.lp_did(
            df, y="y", unit="unit", time="time", treatment="d", horizons=(-2, 4)
        )
    es = plain.model_info["event_study"].set_index("relative_time")
    # at lag 3 half the entrants of period 4 have left (their effect is 0),
    # so the estimate sits well below the 1.5 of staying treated
    assert es.loc[3, "att"] < 1.5 - 4 * es.loc[3, "se"]
    assert es.loc[0, "att"] == pytest.approx(1.5, abs=4 * es.loc[0, "se"])


def test_absorbing_panel_is_untouched_by_the_new_arguments():
    """On a staggered panel first entry against the not-yet-treated at lags is
    the absorbing estimator, and no warning is raised."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(120):
        g = [5, 8, 10**6][i % 3]
        a = rng.normal()
        for t in range(1, 13):
            d = int(t >= g)
            rows.append(
                {
                    "unit": i,
                    "time": t,
                    "d": d,
                    "y": a + 0.2 * t + 1.0 * d + rng.normal(scale=0.4),
                }
            )
    df = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = sp.lp_did(
            df, y="y", unit="unit", time="time", treatment="d", horizons=(0, 3)
        )
    first = sp.lp_did(
        df,
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        horizons=(0, 3),
        first_treatment=True,
    )
    a = base.model_info["event_study"].set_index("relative_time")
    b = first.model_info["event_study"].set_index("relative_time")
    np.testing.assert_allclose(a["att"], b["att"], rtol=1e-12)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-12)
    assert list(a["n_obs"]) == list(b["n_obs"])


def test_cluster_other_than_unit_matches_lpdid_and_no_longer_raises(stata):
    """cluster='st' used to raise KeyError: the sample dropped the column."""
    df = _panel("panel")
    df = df[df.groupby("unit")["d"].transform(lambda s: (s.diff() == -1).sum()) == 0]
    fit = sp.lp_did(
        df,
        y="y",
        unit="unit",
        time="time",
        treatment="d",
        horizons=(-2, 2),
        cluster="st",
    )
    by_unit = sp.lp_did(
        df, y="y", unit="unit", time="time", treatment="d", horizons=(-2, 2)
    )
    assert fit.estimate == pytest.approx(by_unit.estimate, rel=1e-12)
    assert np.isfinite(fit.se) and fit.se != pytest.approx(by_unit.se, rel=1e-6)
    assert fit.model_info["cluster_var"] == "st"


def test_invalid_combinations_raise():
    df = _on_off_on(n=30)
    kw = dict(y="y", unit="unit", time="time", treatment="d")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="positive integer"):
        sp.lp_did(df, nonabsorbing=0, **kw)
    with pytest.raises(
        sp.exceptions.MethodIncompatibility, match="stabilization window"
    ):
        sp.lp_did(df, clean_controls="stabilized", **kw)
    dup = pd.concat([df, df.iloc[:1]])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="one row per unit"):
        sp.lp_did(dup, nonabsorbing=2, **kw)


# ---------------------------------------------------------------------------
# Horizons with no treated-versus-control comparison
# ---------------------------------------------------------------------------


def _two_cohorts(n=200, T=12, effect=2.0, seed=3):
    """Absorbing panel: half the units enter at 5, the other half at 8."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        start = 5 if i < n // 2 else 8
        a = rng.normal()
        for t in range(T):
            d = int(t >= start)
            rows.append((i, t, d, a + 0.3 * t + effect * d + rng.normal(0, 0.5)))
    return pd.DataFrame(rows, columns=["i", "t", "d", "y"])


def test_horizon_without_a_clean_control_is_nan_not_a_number():
    # Entrants at 5 have the later cohort as a control for horizons 0 to 2
    # only; entrants at 8 never have one. From horizon 3 on no period holds
    # both a treated observation and a control, so nothing is identified.
    df = _two_cohorts()
    with pytest.warns(UserWarning, match="not estimable"):
        r = sp.lp_did(df, y="y", unit="i", time="t", treatment="d", horizons=(-3, 5))
    es = r.model_info["event_study"].set_index("relative_time")
    assert r.model_info["horizons_without_comparison"] == [3, 4, 5]
    assert es.loc[[3, 4, 5], "att"].isna().all()
    assert es.loc[[3, 4, 5], "se"].isna().all()
    # The rows are counted even though they support no estimate. Horizon 3
    # holds 200 entries (at 5 and at 8) and 500 control rows from periods
    # with no entry (the early cohort at 1, the late one at 1 to 4).
    assert es.loc[3, "n_obs"] == 700
    assert np.isnan(r.model_info["pooled"]["post"]["estimate"])
    for h in (0, 1, 2):
        assert abs(es.loc[h, "att"] - 2.0) < 4 * es.loc[h, "se"]
        assert es.loc[h, "se"] < 0.2


def test_no_control_at_horizon_zero_raises():
    # No unit is never treated, so 'never_treated' leaves no comparison.
    df = _two_cohorts()
    with pytest.raises(sp.exceptions.DataInsufficient, match="horizon 0"):
        sp.lp_did(
            df,
            y="y",
            unit="i",
            time="t",
            treatment="d",
            clean_controls="never_treated",
        )


def test_empty_sample_at_horizon_zero_raises_in_every_mode():
    # Every unit treated throughout: no entry is ever observed.
    df = _two_cohorts(n=40).assign(d=1)
    for kwargs in ({}, {"first_treatment": True}, {"nonabsorbing": 2}):
        with pytest.raises(sp.exceptions.DataInsufficient, match="horizon 0"):
            sp.lp_did(df, y="y", unit="i", time="t", treatment="d", **kwargs)


def test_reversal_across_a_missing_treatment_is_seen():
    from statspai.did._lp_did_nonabsorbing import has_reversal

    df = pd.DataFrame({"i": [1, 1, 1, 2, 2, 2], "d": [1, np.nan, 0, 0, 1, 1]})
    assert has_reversal(df, "i", "d")
    assert not has_reversal(df[df["i"] == 2], "i", "d")


def test_rows_without_a_period_are_dropped_not_gridded():
    df = _on_off_on()
    df["time"] = df["time"].astype(float)
    with_nan = pd.concat([df, df.iloc[[5, 50]].assign(time=np.nan)])
    kw = dict(y="y", unit="unit", time="time", treatment="d", nonabsorbing=2)
    a = sp.lp_did(df, **kw)
    b = sp.lp_did(with_nan.reset_index(drop=True), **kw)
    assert a.estimate == b.estimate
    assert a.se == b.se


@pytest.mark.parametrize("kwargs", [{}, {"nonabsorbing": 2}])
def test_rows_with_no_cluster_leave_the_regression(kwargs):
    # A unit whose cluster is missing equals that unit dropped: estimate,
    # standard error and sample size, on the absorbing path as well.
    df = _two_cohorts(n=60, seed=5)
    df["g"] = (df["i"] % 10).astype(float)
    holed = df.copy()
    holed.loc[holed["i"] == 3, "g"] = np.nan
    kw = dict(y="y", unit="i", time="t", treatment="d", cluster="g")
    kw.update(horizons=(0, 2), **kwargs)
    a = sp.lp_did(holed, **kw)
    b = sp.lp_did(df[df["i"] != 3], **kw)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-12)
    assert a.se == pytest.approx(b.se, rel=1e-12)
    assert (
        a.model_info["event_study"]["n_obs"].tolist()
        == b.model_info["event_study"]["n_obs"].tolist()
    )
