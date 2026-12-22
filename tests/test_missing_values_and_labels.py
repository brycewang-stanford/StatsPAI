"""Rows are looked up by position, and a missing value never becomes a number.

Known truth throughout: a call on a frame with holes, or with index labels
that repeat, equals the call on the same rows with a clean index; a refusal
names the column. The library-wide version is ``test_frame_contract.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai._input_validation import require_complete, require_complete_panel
from statspai.exceptions import DataInsufficient

pytestmark = pytest.mark.filterwarnings("ignore")


def _cross_section(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x", "z", "w"])
    df["d"] = (df["x"] + rng.normal(size=n) > 0).astype(int)
    df["y"] = 1 + df["x"] + 0.5 * df["d"] + rng.normal(size=n)
    df["period"] = np.arange(n) % 6
    return df


def _holes(df: pd.DataFrame, **cells: int) -> pd.DataFrame:
    out = df.copy()
    for column, row in cells.items():
        out.loc[row, column] = np.nan
    return out


def _twice(df: pd.DataFrame) -> pd.DataFrame:
    """The same rows with every label used twice, as after ``pd.concat``."""
    return df.set_axis(np.arange(len(df)) % (len(df) // 2), axis=0)


# ------------------------------------------------- labels that repeat


def test_nnest_intersects_the_samples_by_row():
    df = _holes(_cross_section(), x=5, z=40)
    clean = df.dropna()
    want = sp.nnest("y ~ x", "y ~ z", data=clean)
    got = sp.nnest("y ~ x", "y ~ z", data=_twice(df))
    np.testing.assert_allclose(got["estimate"], want["estimate"], rtol=1e-12)
    assert got.attrs["n"] == len(clean)


def test_fama_macbeth_reads_the_period_of_the_row():
    df = _holes(_cross_section(), x=5, period=40)
    want = sp.fama_macbeth("y ~ x", df.dropna(), time="period")
    got = sp.fama_macbeth("y ~ x", _twice(df), time="period")
    np.testing.assert_allclose(got.params, want.params, rtol=1e-12)
    np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-12)


def test_pscore_returns_one_value_per_row_under_the_callers_labels():
    df = _holes(_cross_section(), x=5)
    want = sp.pscore(df, "d", ["x", "z"])
    got = sp.pscore(_twice(df), "d", ["x", "z"])
    assert list(got.pscore.index) == list(_twice(df).index)
    np.testing.assert_array_equal(got.pscore.to_numpy(), want.pscore.to_numpy())
    np.testing.assert_array_equal(got.block.to_numpy(), want.block.to_numpy())
    assert np.isnan(got.pscore.to_numpy()[5])


def test_ps_balance_puts_the_score_on_its_row():
    df = _holes(_cross_section(), x=5)
    want = sp.ps_balance(df.dropna(), treatment="d", covariates=["x", "z"])
    got = sp.ps_balance(_twice(df), treatment="d", covariates=["x", "z"])
    score = got.ps.to_numpy()
    assert np.isnan(score[5]) and np.isnan(score).sum() == 1
    np.testing.assert_allclose(np.delete(score, 5), want.ps.to_numpy(), rtol=1e-12)


def test_the_matched_frame_leaves_the_dropped_row_empty():
    df = _holes(_cross_section(), x=5)
    plain = sp.psmatch2(df, treat="d", covariates=["x"], outcome="y")
    twice = sp.psmatch2(_twice(df), treat="d", covariates=["x"], outcome="y")
    a, b = plain.matched_data, twice.matched_data
    assert len(a) == len(b) == len(df)
    np.testing.assert_allclose(
        a["_pscore"].to_numpy(), b["_pscore"].to_numpy(), rtol=1e-12
    )
    assert np.isnan(b["_pscore"].to_numpy()[5])


def test_bayes_cox_with_a_missing_covariate_and_repeated_labels():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=80), "event": rng.integers(0, 2, 80)})
    df["time"] = rng.exponential(np.exp(-0.5 * df["x"]))
    df = _holes(df, x=3)
    kw = dict(draws=200, burnin=100, chains=1, seed=3)
    want = sp.bayes_cox("time + event ~ x", df.dropna(), **kw)
    got = sp.bayes_cox("time + event ~ x", _twice(df), **kw)
    np.testing.assert_allclose(got.params, want.params, rtol=1e-12)


def test_bal_tab_follows_weights_to_a_sorted_frame():
    df = _cross_section()
    w = sp.weightit(df, "d", ["x", "z"], method="glm")
    want = sp.bal_tab(df, "d", ["x", "z"], weights=w).table
    got = sp.bal_tab(df.sort_values("x"), "d", ["x", "z"], weights=w).table
    np.testing.assert_allclose(got["diff_adj"], want["diff_adj"], rtol=1e-10)


# ------------------------------------------------- rows left out


def _ddd_panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for u in range(90):
        g = [0, 2012, 2014][u % 3]
        fe = rng.normal()
        for b in (0, 1):
            for yr in range(2010, 2016):
                effect = 4.0 * (g != 0 and yr >= g and b == 1)
                rows.append((f"{u}_{b}", yr, g, b, fe + effect + rng.normal(0, 0.3)))
    return pd.DataFrame(rows, columns=["i", "year", "g", "b", "y"])


def test_ddd_heterogeneous_does_not_count_a_missing_cell_as_zero():
    df = _ddd_panel()
    kw = dict(y="y", unit="i", time="year", cohort="g", subgroup="b", n_boot=20, seed=0)
    holed = _holes(df, y=2)
    with pytest.warns(UserWarning, match="dropped 1 of"):
        got = sp.ddd_heterogeneous(holed, **kw)
    want = sp.ddd_heterogeneous(holed.dropna(), **kw)
    assert got.estimate == pytest.approx(want.estimate, rel=1e-12)
    assert got.estimate == pytest.approx(4.0, abs=0.3)  # the planted effect


def test_rdmc_leaves_out_rows_as_rdrobust_does():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 800)
    y = 0.02 * x + 2.0 * ((x >= 30) & (x < 45) | (x >= 60)) + rng.normal(size=800)
    df = _holes(pd.DataFrame({"y": y, "x": x}), y=3, x=9)
    got = sp.rdmc(df, "y", "x", cutoffs=[30, 60])
    want = sp.rdmc(df.dropna(), "y", "x", cutoffs=[30, 60])
    assert got.pooled_estimate == pytest.approx(want.pooled_estimate, rel=1e-12)
    assert np.isfinite(got.pooled_se)


def test_rdplacebo_places_its_cutoffs_on_the_observed_scores():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 500)
    y = 0.5 * (x >= 0) + x + rng.normal(0, 0.3, 500)
    df = _holes(pd.DataFrame({"y": y, "x": x}), x=9)
    got = sp.rdplacebo(df, y="y", x="x", n_placebo=4)
    want = sp.rdplacebo(df.dropna(), y="y", x="x", n_placebo=4)
    np.testing.assert_allclose(got["cutoff"], want["cutoff"], rtol=1e-12)
    np.testing.assert_allclose(got["estimate"], want["estimate"], rtol=1e-10)


def test_panel_fgls_and_ges_on_the_complete_rows():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": np.repeat(range(8), 20), "t": np.tile(range(20), 8)})
    df["x"] = rng.normal(size=160)
    df["y"] = 1 + 0.4 * df["x"] + rng.normal(size=160)
    df = _holes(df, x=7)
    got = sp.panel_fgls(df, y="y", x=["x"], id="id", time="t")
    want = sp.panel_fgls(df.dropna(), y="y", x=["x"], id="id", time="t")
    np.testing.assert_allclose(got.params, want.params, rtol=1e-12)

    cross = _holes(_cross_section()[["x", "z", "y"]], z=4)
    with pytest.warns(UserWarning, match="1 of 300 rows"):
        graph = sp.ges(cross)
    np.testing.assert_array_equal(graph.to_frame(), sp.ges(cross.dropna()).to_frame())


def test_cgs_continuous_did_leaves_out_the_missing_outcome():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(200):
        g = 2 if i < 100 else 0
        d = float(rng.uniform(0.1, 1.0)) if g else 0.0
        for t in (1, 2):
            rows.append((i, t, g, d, 2.0 * d * (g == t) + 0.5 * t + rng.normal(0, 0.3)))
    df = pd.DataFrame(rows, columns=["id", "t", "g", "dose", "y"])
    df = _holes(df, y=11)
    kw = dict(y="y", dose="dose", time="t", unit="id", cohort="g", degree=1)
    got = sp.cgs_continuous_did(df, **kw)
    want = sp.cgs_continuous_did(df[df["id"] != 5], **kw)  # row 11 is unit 5
    assert got.overall_acrt == pytest.approx(want.overall_acrt, rel=0.05)
    assert got.overall_att == pytest.approx(want.overall_att, rel=0.05)


# ------------------------------------------------- refusals that name the column


def _panel(units: int = 8, periods: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"u": np.repeat(range(units), periods), "t": np.tile(range(periods), units)}
    )
    df["y"] = df["u"] + 0.3 * df["t"] + rng.normal(0, 0.1, len(df))
    df["y2"] = 2 * df["u"] + rng.normal(0, 0.1, len(df))
    df["s"] = np.exp(-0.05 * (1 + 0.1 * df["u"]) * df["t"])
    return df


SYNTH = {
    "augsynth": lambda d: sp.augsynth(
        d, outcome="y", unit="u", time="t", treated_unit=0, treatment_time=8
    ),
    "multi_outcome_synth": lambda d: sp.multi_outcome_synth(
        d,
        outcomes=["y", "y2"],
        unit="u",
        time="t",
        treated_unit=0,
        treatment_time=8,
        placebo=False,
    ),
    "sequential_sdid": lambda d: sp.sequential_sdid(
        d.assign(g=np.where(d["u"] < 2, 6, 0)),
        outcome="y",
        unit="u",
        time="t",
        cohort="g",
        n_reps=5,
        seed=0,
    ),
    "synth_survival": lambda d: sp.synth_survival(
        d.assign(u="arm" + d["u"].astype(str)),
        unit="u",
        time="t",
        survival="s",
        treated="arm0",
        treat_time=8,
    ),
}


@pytest.mark.parametrize("name", sorted(SYNTH))
@pytest.mark.parametrize("how", ["missing value", "absent row"])
def test_synthetic_control_refuses_an_empty_cell(name, how):
    df = _panel()
    SYNTH[name](df)  # the complete panel is fine
    row = 2 * 12 + 3  # unit 2, period 3: a donor before the treatment
    column = "s" if name == "synth_survival" else "y"
    holed = _holes(df, **{column: row}) if how == "missing value" else df.drop(row)
    with pytest.raises(DataInsufficient, match="1 unit-period cell") as info:
        SYNTH[name](holed)
    assert info.value.diagnostics["n_missing"] == 1


def _stages(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 2)), columns=["x1", "x2"])
    df["a1"], df["a2"] = rng.integers(0, 2, n), rng.integers(0, 2, n)
    df["y"] = df["x1"] + df["a1"] * df["x1"] + df["a2"] + rng.normal(size=n)
    return df


STAGES = dict(y="y", actions=["a1", "a2"], stage_covariates=[["x1"], ["x2"]])
LONG = dict(id="u", time="t", treatment="a", outcome="y")


def _long(**kw):
    def call(df):
        d = _panel(40, 3)
        d["a"] = (d["u"] % 2).astype(float)
        d["x1"] = df["x1"].to_numpy()[: len(d)]
        return sp.longitudinal_analyze(d, **LONG, **kw)

    return call


REFUSE = {
    "q_learning": lambda d: sp.q_learning(d, **STAGES),
    "a_learning": lambda d: sp.a_learning(d, **STAGES),
    "snmm": lambda d: sp.snmm(d, **STAGES),
    "counterfactual_policy_optimization": (
        lambda d: sp.counterfactual_policy_optimization(
            d, state="x1", action="x2", reward="y", target_policy=lambda s: s + 1
        )
    ),
    "structural_mdp": lambda d: sp.structural_mdp(
        d, state_cols=["x1"], action_cols=["a1"], reward="y", next_state_cols=["x2"]
    ),
    "ltmle": lambda d: sp.ltmle(
        d, y="y", treatments=["a1", "a2"], covariates_time=[["x1"], ["x2"]]
    ),
    "longitudinal_analyze": _long(time_varying=["x1"], method="g-formula", seed=0),
}


@pytest.mark.parametrize("name", sorted(REFUSE))
def test_a_missing_history_is_refused_by_name(name):
    df = _stages()
    REFUSE[name](df)
    with pytest.raises(DataInsufficient, match="'x1' \\(1\\)") as info:
        REFUSE[name](_holes(df, x1=4))
    assert info.value.diagnostics["missing_by_column"] == {"x1": 1}


def test_ltmle_does_not_ask_for_the_history_after_censoring():
    df = _stages(400)
    df["c1"], df["c2"] = 1, 1
    gone = df.index[:40]
    df.loc[gone, "c1"] = 0
    df.loc[gone, "c2"] = 0
    full = dict(
        y="y",
        treatments=["a1", "a2"],
        covariates_time=[["x1"], ["x2"]],
        censoring=["c1", "c2"],
    )
    want = sp.ltmle(df, **full)
    df.loc[gone, "y"] = np.nan  # unobserved once censored
    got = sp.ltmle(df, **full)
    assert got.ate == pytest.approx(want.ate, rel=1e-6)


def test_longitudinal_ipw_reads_only_the_last_outcome():
    df = _panel(40, 3)
    df["a"] = (df["u"] % 2).astype(float)
    want = sp.longitudinal_analyze(df, **LONG)
    first = df.index[df["t"] == 0]
    df.loc[first, "y"] = np.nan  # an end-of-follow-up outcome
    assert sp.longitudinal_analyze(df, **LONG).estimate == want.estimate
    df.loc[df.index[df["t"] == 2][:1], "y"] = np.nan
    with pytest.raises(DataInsufficient, match="'y' \\(1\\)"):
        sp.longitudinal_analyze(df, **LONG)


def test_the_helpers_say_what_is_missing():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, np.nan]})
    require_complete(df.dropna(), ["a", "b"], function="f", why="w")
    with pytest.raises(DataInsufficient) as info:
        require_complete(df, ["a", "b", None, "absent"], function="f", why="w")
    assert info.value.diagnostics["missing_by_column"] == {"a": 1, "b": 1}
    require_complete_panel(df.dropna(), function="f", value="a")
    with pytest.raises(DataInsufficient) as info:
        require_complete_panel(df, function="f", value="a")
    assert info.value.diagnostics == {"n_missing": 2, "units": [1, 2]}


def test_a_complete_frame_raises_no_note():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sp.ges(_cross_section()[["x", "z", "y"]])
