"""``sp.match_analyses`` and ``sp.replay_correction``.

The matcher is checked on analyses whose sameness is known: equal by an
algebraic identity, or different by construction.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility, StatsPAIWarning


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(float)
    y = 1 + 0.4 * t + 0.8 * x + rng.normal(size=n)
    d = pd.DataFrame({"y": y, "t": t, "x": x, "unit": np.repeat(np.arange(40), 10)})
    # Stores 0-9: closed (0) or refused (1). A refusal has no outcome.
    d["status"] = np.where(d.index < 10, 1, np.where(d.index < 30, 0, 2))
    d.loc[d["status"] == 1, "y"] = np.nan
    return d


def slope(d, y="y", rhs="t + x"):
    return sp.regress(f"{y} ~ {rhs}", data=d).params["t"]


# -- matching ---------------------------------------------------------------


def test_two_wordings_of_one_sample_rule_are_one_analysis(df):
    m = sp.match_analyses(
        {
            "complete cases": lambda d: slope(d[d["y"].notna()]),
            "closed or interviewed": lambda d: slope(d[d["status"].isin([0, 2])]),
            "interviewed only": lambda d: slope(d[d["status"] == 2]),
        },
        df,
        reference="complete cases",
    )
    assert m.matches.tolist() == [True, True, False]
    assert m.n_groups == 2
    assert m.table["group"].tolist() == [1, 1, 2]
    assert m.separation > 1e-4


def test_frisch_waugh_lovell_is_one_analysis(df):
    def residualized(d):
        d = d.dropna()
        z = np.column_stack([np.ones(len(d)), d["x"]])
        e = d["t"] - z @ np.linalg.lstsq(z, d["t"], rcond=None)[0]
        return float(e @ d["y"] / (e @ e))

    m = sp.match_analyses([slope, residualized], df)
    assert m.n_groups == 1


def test_agreement_on_the_full_data_alone_is_not_enough(df):
    full = slope(df)
    m = sp.match_analyses({"real": slope, "constant": lambda d: full}, df)
    assert m.estimates.loc["constant", "full"] == m.estimates.loc["real", "full"]
    assert m.n_groups == 2


def test_up_to_sign_and_scale(df):
    runs = {
        "base": slope,
        "control minus treated": lambda d: -slope(d),
        "cents": lambda d: slope(d.assign(y=100 * d["y"])),
        "no control": lambda d: slope(d, rhs="t"),
    }
    groups = {
        u: sp.match_analyses(runs, df, reference="base", up_to=u).matches.tolist()
        for u in ("nothing", "sign", "scale")
    }
    assert groups["nothing"] == [True, False, False, False]
    assert groups["sign"] == [True, True, False, False]
    assert groups["scale"] == [True, True, True, False]


def test_a_factor_that_varies_over_subsets_is_not_a_rescaling(df):
    runs = {"base": slope, "standardized": lambda d: slope(d) / d["y"].std()}
    assert sp.match_analyses(runs, df, up_to="scale").n_groups == 2


def test_same_estimate_with_other_standard_errors(df):
    m = sp.match_analyses(
        {
            "classical": "sp.regress('y ~ t + x', data=df)",
            "again": "sp.regress('y ~ x + t', data=df)",
            "hc1": "sp.regress('y ~ t + x', data=df, robust='hc1')",
        },
        df,
        reference="classical",
        term="t",
    )
    assert m.matches.all()
    assert m.table["same_inference"].tolist() == [True, True, False]


def test_cluster_keeps_units_whole(df):
    sizes = []

    def probe(d):
        sizes.append(set(d.groupby("unit").size()))
        return slope(d)

    sp.match_analyses([probe, slope], df, cluster="unit")
    assert all(s == {10} for s in sizes)


def test_failures_and_random_analyses_are_reported_not_matched(df):
    rng = np.random.default_rng(0)

    def needs_all_rows(d):
        if len(d) < 400:
            raise ValueError("expected 400 rows")
        return slope(d)

    with pytest.warns(StatsPAIWarning, match="2 of 4 analyses"):
        m = sp.match_analyses(
            {
                "base": slope,
                "same": slope,
                "strict": needs_all_rows,
                "random": lambda d: slope(d) + rng.normal(),
            },
            df,
            reference="base",
        )
    assert m.table["status"].tolist() == [
        "computed",
        "computed",
        "failed",
        "not_reproducible",
    ]
    assert "subset 1: ValueError: expected 400 rows" in m.table.loc["strict", "error"]
    assert m.matches.isna().tolist() == [False, False, True, True]
    assert json.loads(json.dumps(m.to_dict()))["table"][2]["group"] is None


def test_the_callers_table_is_not_changed(df):
    def rude(d):
        d["y"] = 0.0
        d["y"] = d["t"] + d["x"] ** 2
        return slope(d)

    before = df.copy()
    sp.match_analyses([rude, slope], df)
    pd.testing.assert_frame_equal(df, before)


def test_recognition_scores_another_judge(df):
    runs = {f"same{i}": slope for i in range(4)}
    runs |= {"other": lambda d: slope(d, rhs="t"), "orig": slope}
    m = sp.match_analyses(runs, df, reference="orig")
    said = {"same0": True, "same1": False, "same2": True, "same3": True, "other": True}
    strata = {"same0": "tail", "same1": "tail", "same2": "body", "same3": "body"}
    r = m.recognition(said, strata)
    assert r.loc["all", ["matches", "recognized", "false_matches"]].tolist() == [
        4,
        3,
        1,
    ]
    assert r.loc["tail", "recognition_rate"] == 0.5
    assert r.loc["body", "recognition_rate"] == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "sp.regress('y ~ t', data=df).params['t']",
        "sp.regress('y ~ t', data=open('x'))",
        "sp._frame_input.install(df)",
        "sp.datasets.mpdta()",
        "sp.regress('y ~ t')",
        "sp.regress(",
    ],
)
def test_text_is_parsed_and_never_evaluated(df, text):
    with pytest.raises(MethodIncompatibility):
        sp.match_analyses({"a": text, "b": slope}, df)


def test_ambiguous_coefficient_is_refused(df):
    text = "sp.regress('y ~ t + x', data=df)"
    with pytest.raises(DataInsufficient) as err:
        sp.match_analyses({"a": text, "b": text}, df)
    assert "2 coefficients" in err.value.diagnostics["errors"]["a"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reference": "zzz"},
        {"n_subsets": 0},
        {"n_subsets": 1, "up_to": "scale"},
        {"subset_frac": 1.0},
        {"tol": 0.5},
        {"cluster": "nope"},
        {"up_to": "units"},
    ],
)
def test_unusable_options_are_refused(df, kwargs):
    with pytest.raises(MethodIncompatibility):
        sp.match_analyses([slope, slope], df, **kwargs)


# -- correction -------------------------------------------------------------


def test_equal_selection_rates_leave_the_p_value_alone():
    r = sp.replay_correction(0.03, 20, 100, 40, 200)
    assert r.p_value == pytest.approx(0.03, rel=1e-12)
    assert r.multiplier == pytest.approx(1.0, rel=1e-12)


def test_bound_covers_at_its_nominal_rate():
    """Simulated counts with a known corrected p-value of 0.0755."""
    u, a1, a0 = 0.02, 0.4, 0.1
    truth = u * a1 / (u * a1 + (1 - u) * a0)
    rng = np.random.default_rng(3)
    draws = zip(rng.binomial(20, a1, 40), rng.binomial(60, a0, 40))
    covered = [
        sp.replay_correction(u, int(x1), 20, int(x0), 60).upper_bound >= truth
        for x1, x0 in draws
    ]
    # 95 percent nominal; 0.82 is 3.8 binomial standard errors below it.
    assert np.mean(covered) >= 0.82


def test_tipping_ratio_and_recognition_are_inverse():
    r = sp.replay_correction(0.0123, 79, 500, 32, 500)
    # Recognition 1/tipping in the tail relative to the body puts it at alpha.
    assert r.with_recognition(1 / r.tipping_ratio) == pytest.approx(0.05, rel=1e-12)
    assert r.with_recognition(1.0) == pytest.approx(r.p_value, rel=1e-12)


def test_a_judge_who_misses_evenly_does_not_move_the_estimate():
    full = sp.replay_correction(0.02, 80, 400, 40, 400)
    half = sp.replay_correction(0.02, 40, 400, 20, 400)
    assert half.p_value == pytest.approx(full.p_value, rel=1e-12)
    assert half.upper_bound > full.upper_bound


@pytest.mark.parametrize(
    "args, status",
    [
        ((0.02, 0, 40, 0, 200), "no_match"),
        ((0.02, 0, 40, 5, 200), "no_tail_match"),
        ((0.02, 0, 0, 5, 200), "missing_stratum"),
        ((0.0, 3, 40, 5, 200), "boundary"),
    ],
)
def test_undetermined_cases_warn_and_give_no_number(args, status):
    with pytest.warns(StatsPAIWarning, match="not determined"):
        r = sp.replay_correction(*args)
    assert r.status == status and np.isnan(r.p_value) and not r.rejects
    assert r.to_dict()["p_value"] is None


@pytest.mark.parametrize(
    "args",
    [(1.2, 1, 2, 1, 2), (0.1, 3, 2, 1, 2), (0.1, 0.5, 2, 1, 2), (0.1, -1, 2, 1, 2)],
)
def test_impossible_inputs_are_refused(args):
    with pytest.raises(MethodIncompatibility):
        sp.replay_correction(*args)


def test_summaries_show_the_counts(df):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (
            "143 of 1135"
            in sp.replay_correction(0.0252, 143, 1135, 133, 1850).summary()
        )
        assert (
            "same as '0': 1 of 1"
            in sp.match_analyses([slope, slope], df, reference="0").summary()
        )
