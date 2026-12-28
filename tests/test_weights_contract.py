"""One rule for observation weights, held by every function that takes them.

* a row with a **missing** weight leaves the sample, with a warning (R model
  frames, Stata's ``marksample``);
* a row of **zero** weight changes no number: the result is that of the data
  without the row, ``N`` and the degrees of freedom included, and a warning
  says so (Stata for every weighted command but ``svy``, R ``lm``, ``glm``,
  ``fixest``). On a panel this is asked of whole units;
* a **negative** or infinite weight, and weights without a positive one, are
  refused.

``tests/_weights_calls.py`` has one call per function; ``tests/_weights_scan.py``
runs it with a few bad weights and compares every number with the call on the
rows deleted; a warning counts when that call does not give it as well.
``EXCEPTIONS`` names what does otherwise and why. An exception
that no longer holds fails as well, so the list cannot go stale. New functions
get the rule from ``statspai._input_validation.weight_rule``.
"""

from __future__ import annotations

import functools
import inspect
import re
from typing import Any, Callable, Dict, NamedTuple, Tuple

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from tests._weights_calls import CALLS, NOT_ROW_WEIGHTS, SAME_AS, SHARES, SHOCKS, frame
from tests._weights_scan import scan, takes_values

KINDS = ("missing", "zero", "negative", "infinite", "all_zero")
#: every one of them a ValueError as well
REFUSALS = {"MethodIncompatibility", "DataInsufficient", "ValueError"}


class Other(NamedTuple):
    """``does``: 'refuses'; 'silent' (as deleted, without a warning); or
    'differs', then only the numbers matching ``moves`` may differ."""

    does: str
    why: str
    moves: str = ""


# ------------------------------------------------------------------ reasons
PER_ROW = "one value per row comes back, so the row stays and has no part in a sum"
AVERAGE = "a zero weight takes the row out of the average; no count is reported"
MISSING_PER_ROW = "one value per row comes back: a row to leave out has weight zero"
SURVEY_MISSING = "R survey refuses missing design weights"
SVY = "R survey and Stata svy count the row in N and in the design df"
GRF = (
    "grf can draw the row for a subsample and counts it towards min.node.size; "
    "tests/reference_parity/test_forest_zero_weights_R_parity.py"
)
UNMATCHED = (
    "a zero or missing matching weight marks an unmatched unit, which belongs to "
    "the sample before matching (cobalt bal.tab)"
)
CS = (
    "R did 2.5 counts the units too; ATT(g, t), standard errors and aggregates "
    "do not move"
)
KEPT = "tests/reference_parity/test_zero_weights_parity.py"
TMLE_N = (
    f"R tmle and ltmle count the row in the n of sd(IC) / sqrt(n); {KEPT}. The fits "
    "are those of the deleted rows unless a Super Learner draws folds"
)
ORCHESTRATES = (
    "an engine that refuses is reported, with its message, next to the others; "
    "spec.n_obs counts the rows handed over"
)

EXCEPTIONS: Dict[str, Dict[str, Other]] = {
    # -------------------------------------------------- one value per row
    **{
        name: {"zero": Other("silent", PER_ROW)}
        for name in ("orthog", "orthpoly", "leave_out_mean")
    },
    **{
        name: {
            "zero": Other("silent", PER_ROW),
            "missing": Other("refuses", MISSING_PER_ROW),
        }
        for name in ("absorb_ols", "demean", "Absorber")
    },
    **{
        name: {
            "zero": Other("silent", "the row keeps a calibrated weight of zero (R)"),
            "missing": Other("refuses", SURVEY_MISSING),
        }
        for name in ("rake", "linear_calibration")
    },
    "ess": {
        "missing": Other("refuses", "a sum of all the weights, as WeightIt ESS()"),
        "zero": Other("silent", "a row of zero adds nothing to either sum"),
        "negative": Other("differs", "documented: calibrated weights may be negative"),
        "all_zero": Other("differs", "NaN for the empty group, with a warning"),
    },
    # ---------------------------------------------------- weighted averages
    **{
        name: {"zero": Other("silent", AVERAGE)}
        for name in (
            "avg_predictions",
            "avg_slopes",
            "avg_comparisons",
            "predictions",
            "slopes",
            "comparisons",
            "collapse",
        )
    },
    # ------------------------------------------- the reference keeps the row
    "kdensity": {"zero": Other("differs", "R density() counts it in the bandwidth")},
    "loess": {"zero": Other("differs", "R loess() counts it in the span")},
    "rdrobust": {
        "zero": Other("differs", "R rdrobust counts it in N and in the bandwidth")
    },
    "rdplot": {"zero": Other("differs", "R rdplot counts it in the bins")},
    "svydesign": {
        "missing": Other("refuses", SURVEY_MISSING),
        "zero": Other(
            "differs", SVY, r"nobs|dof|std_error|var_cov|ci_lower|ci_upper|deff"
        ),
    },
    "svrepdesign": {
        "missing": Other("refuses", SURVEY_MISSING),
        "zero": Other(
            "refuses", "the replicate factors are the ratio of two weights: 0 / 0"
        ),
    },
    **{
        name: {"zero": Other("differs", GRF, moves)}
        for name, moves in {
            "regression_forest": r"\.n_obs$",
            "multi_regression_forest": r"\.n_obs$",
            "probability_forest": r"\.n_obs$",
            "quantile_forest": r"\.n_obs$",
            "lm_forest": r"\.n_obs$",
            "survival_forest": r"\.n_obs$|n_events",
            # these fit nuisance forests on random subsamples of the rows
            "causal_survival_forest": "",
            "multi_arm_forest": "",
            "iv_forest": "",
            "instrumental_forest": "",
        }.items()
    },
    "callaway_santanna": {
        "zero": Other(
            "differs",
            CS,
            r"_unit_|cohort_sizes|n_treated_units|n_units|n_obs|pretrend_test\."
            r"(f_df|pvalue)",
        )
    },
    "cs_report": {"zero": Other("differs", CS + "; the bootstrap draws them too")},
    **{
        name: {"zero": Other("differs", f"didFF: all units, bins and count; {KEPT}")}
        for name in ("functional_form_test", "distributional_did")
    },
    "interflex": {
        "zero": Other("differs", f"interflex: cut points and grid of all rows; {KEPT}")
    },
    "noisy_covariates": {
        "zero": Other("differs", f"the cleaning step has no weights; {KEPT}")
    },
    "kitagawa_decompose": {
        "zero": Other(
            "differs",
            f"DasGuptR: a cell without population keeps its rate; {KEPT}",
            r"composition_effect|rate_effect|interaction|per_cell\."
            r"(rate_[ab]|rate_contrib|comp_contrib)",
        )
    },
    **{name: {"zero": Other("differs", TMLE_N)} for name in ("tmle", "TMLE")},
    "ltmle": {"zero": Other("differs", TMLE_N, r"\.n_obs$|\.se$|pvalue|ci|influence")},
    "ltmle_msm": {
        "zero": Other(
            "differs",
            TMLE_N + "; msm_weights='empirical' is a share of all rows",
        )
    },
    "portfolio_sort": {
        kind: Other(
            "differs",
            "a stock without a market value has a part in the breakpoints and "
            "the counts, not in the value-weighted mean (tidyfinance)",
        )
        for kind in ("missing", "zero")
    },
    "simex": {
        "zero": Other(
            "differs",
            "R simex draws a simulated error for the row too, so every draw after "
            "it moves; with the errors held fixed the numbers are those of the "
            "deleted rows (tests/reference_parity/test_opt27_measurement_R_parity.py)",
        )
    },
    "summary_index": {
        "missing": Other("refuses", MISSING_PER_ROW),
        "zero": Other("differs", PER_ROW, r"n_nonmissing|n_complete|n_obs"),
    },
    # -------------------------------------------------- balance of a match
    "did_balance": {
        "zero": Other(
            "differs",
            "the unweighted columns stand next to the weighted ones and describe "
            "every unit",
            r"\.(mean_treated|mean_comparison|(abs_)?norm_diff)$|n_treated$"
            r"|n_comparison$",
        )
    },
    **{
        name: {
            "missing": Other("differs", UNMATCHED),
            "zero": Other("differs", UNMATCHED),
        }
        for name in ("balance_diagnostics", "ps_balance", "love_plot")
    },
    "bal_tab": {
        "missing": Other("silent", "left out of every column"),
        "zero": Other("differs", UNMATCHED),
    },
    "l1_imbalance": {
        "missing": Other("silent", UNMATCHED),
        "zero": Other("silent", UNMATCHED),
    },
    "energy_distance": {
        "missing": Other("refuses", "a distance between two whole samples"),
        "zero": Other("differs", "the full sample keeps the row, as cobalt"),
    },
    # ------------------------------------------------------------- the rest
    "spautolm": {
        "missing": Other("refuses", "a dropped area would change the weights matrix"),
        "zero": Other("refuses", "the variance of an area is sigma^2 / w"),
    },
    "synth_experimental_design": {
        "missing": Other("refuses", "a dropped unit would leave the population"),
        "zero": Other("refuses", "a dropped unit would leave the donor pool"),
    },
    "target_trial_emulate": {
        "missing": Other("refuses", "a weight model that failed for the row"),
        "zero": Other(
            "differs", "n_eligible counts the eligible persons", r"n_eligible"
        ),
    },
    "weighted_conformal_prediction": {
        "all_zero": Other("differs", "no calibration mass: the interval is infinite")
    },
    "cross_validate": {
        "missing": Other("differs", ORCHESTRATES, r"spec\.n_obs"),
        "zero": Other("differs", ORCHESTRATES, r"spec\.n_obs"),
        "negative": Other("differs", ORCHESTRATES),
        "infinite": Other("differs", ORCHESTRATES),
        "all_zero": Other("differs", ORCHESTRATES),
    },
}

#: minutes of forests, samplers and workflows on a slow runner
SLOW = {
    "did_workflow",
    "causal_survival_forest",
    "survival_forest",
    "multi_arm_forest",
    "iv_forest",
    "instrumental_forest",
    "probability_forest",
    "quantile_forest",
    "multi_regression_forest",
    "lm_forest",
}


def _params() -> Any:
    return [
        pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n
        for n in sorted(CALLS)
    ]


def _broken(name: str, found: Dict[str, Any]) -> str:
    """What ``scan`` found that is neither the rule nor a named exception."""
    assert not found["base"], found["base"]
    assert found["n_numbers"] > 0
    wrong = []
    for kind in KINDS:
        got = found[kind]
        rule = EXCEPTIONS.get(name, {}).get(kind)
        does = got["does"]
        if does == "drops" and not got["warns"]:
            does = "silent"
        plain = "drops" if kind in ("missing", "zero") else "refuses"
        want = rule.does if rule else plain
        if does != want:
            detail = got.get("text") or got.get("moved", [])[:4]
            wrong.append(f"{kind}: {does}, not {want}: {detail}")
        elif does == "refuses" and got["error"] not in REFUSALS:
            wrong.append(f"{kind}: {got['error']}: {got['text']}")
        elif does == "differs" and rule and rule.moves:
            other = [m for m in got["moved"] if not re.search(rule.moves, _path(m))]
            if other:
                wrong.append(f"{kind}: also moves {other[:4]}")
    return "".join(f"\n{w}" for w in wrong)


@pytest.mark.parametrize("name", _params())
def test_missing_zero_negative_and_infinite_weights(name: str) -> None:
    if name.endswith("_jax"):
        pytest.importorskip("jax")
    assert not _broken(name, scan(name))


#: the functions whose call works with the weights as an array too
BY_VALUE = """avg_predictions avg_slopes bal_tab balance_diagnostics bayes_regress
dfl_decompose dml dml_model_averaging dml_panel energy_distance ffl_decompose
hdfe_ols iv ivreg l1_imbalance nls pooled_price_ratio predictions qreg regress
shapley_inequality shapley_r2 slopes source_decompose spautolm subgroup_decompose
svrepdesign svydesign""".split()


@pytest.mark.parametrize("form", ["array", "series"])
@pytest.mark.parametrize("name", BY_VALUE)
def test_weights_given_as_values(name: str, form: str) -> None:
    """The same rule for ``weights=d["w"]`` as for ``weights="w"``."""
    assert not _broken(name, scan(name, np.asarray if form == "array" else _same))


def _same(column: Any) -> Any:
    return column


@pytest.mark.slow
def test_the_list_of_functions_that_take_values_is_complete() -> None:
    names = [n for n in CALLS if n not in SLOW and not n.endswith("_jax")]
    assert [n for n in sorted(names) if takes_values(n)] == BY_VALUE


def _path(moved: str) -> str:
    return re.sub(r"\[\d+\]$", "", moved.split(":")[0])


# --------------------------------------------------------------- the table


@functools.lru_cache(maxsize=None)
def _weight_arguments() -> Tuple[Tuple[str, str], ...]:
    """``(function, argument)`` for every public argument called a weight."""
    out = []
    for name in sorted(set(sp.__all__) | set(sp.list_functions())):
        f = getattr(sp, name, None)
        if f is None or inspect.isclass(f) or not callable(f):
            continue
        try:
            parameters = inspect.signature(f).parameters
        except (TypeError, ValueError):
            continue
        out += [
            (name, p) for p in parameters if re.search(r"weight|(^|_)wts?$", p, re.I)
        ]
    return tuple(out)


def test_every_function_with_weights_has_a_call_here() -> None:
    """A new ``weights=`` gets a call, or a word on what the argument is."""
    left: Dict[str, list] = {}
    for name, arg in _weight_arguments():
        if arg == "weights_as" or f"{name}.{arg}" in NOT_ROW_WEIGHTS:
            continue
        if name in SAME_AS or f"{name}[{arg}]" in CALLS:
            continue
        left.setdefault(name, []).append(arg)
    assert not [f"{n}({', '.join(a)})" for n, a in left.items() if n not in CALLS]
    # one call is one argument; a second one needs its own ``name[argument]``
    assert not {n: a for n, a in left.items() if len(a) > 1}


def test_the_tables_have_no_stale_entry() -> None:
    arguments = {f"{n}.{a}" for n, a in _weight_arguments()}
    assert not set(NOT_ROW_WEIGHTS) - arguments
    assert not set(EXCEPTIONS) - set(CALLS)
    assert not SLOW - set(CALLS)
    for name, other in SAME_AS.items():
        one, two = (inspect.unwrap(getattr(sp, n)) for n in (name, other))
        assert one is two, name


def test_functions_that_cannot_weight_say_so() -> None:
    """The three functions whose ``weights=`` is refused whatever it holds."""
    d = frame("rows")
    calls = {
        "causal_impact": lambda: sp.causal_impact(
            d, y="y", time="id", intervention_time=200, weights="w"
        ),
        "mean_comparison": lambda: sp.mean_comparison(d, ["x"], "d", weights="w"),
        "sar": lambda: sp.sar(np.eye(len(d))[::-1], d, "y ~ x", weights="w"),
    }
    refused = {k for k, v in NOT_ROW_WEIGHTS.items() if v.startswith("always refused")}
    assert refused == {f"{name}.weights" for name in calls}
    for call in calls.values():
        with pytest.raises(MethodIncompatibility, match="weights"):
            call()


# ------------------------------------------- what is given or returned per row


@pytest.mark.parametrize("bad", [np.nan, 0.0])
@pytest.mark.parametrize("name", ["match", "psm", "psmatch2"])
def test_matched_data_lines_up_with_the_data_passed_in(name: str, bad: float) -> None:
    d = frame("rows").copy()
    gone = [3, 50, 111]
    d.loc[gone, "w"] = bad
    call = CALLS[name][1]
    with pytest.warns(UserWarning, match="dropped 3 row"):
        got = _matched(call(d))
    want = _matched(call(d.drop(index=gone)))
    new = [c for c in want.columns if c not in d.columns and c not in ("_id", "_n1")]
    assert new and got.index.equals(d.index)
    assert got.loc[gone, new].isna().all(axis=None)
    weight = [c for c in new if "weight" in c]
    np.testing.assert_allclose(
        got.drop(index=gone)[weight].to_numpy(float),
        want[weight].to_numpy(float),
        rtol=1e-12,
    )


def _matched(result: Any) -> Any:
    held = getattr(result, "matched_data", None)
    return result.model_info["matched_data"] if held is None else held


@pytest.mark.parametrize("bad", [np.nan, 0.0])
def test_pscore_returns_one_score_per_row_passed_in(bad: float) -> None:
    d = frame("rows").copy()
    gone = [3, 50, 111]
    d.loc[gone, "w"] = bad
    with pytest.warns(UserWarning, match="dropped 3 row"):
        got = sp.pscore(d, "d", ["x", "x1"], weights="w")
    want = sp.pscore(d.drop(index=gone), "d", ["x", "x1"], weights="w")
    score, reference = (getattr(r, "pscore", r) for r in (got, want))
    assert len(score) == len(d)
    np.testing.assert_allclose(
        np.delete(np.asarray(score, float), gone), np.asarray(reference), rtol=1e-12
    )


@pytest.mark.parametrize("bad", [np.nan, 0.0])
@pytest.mark.parametrize("name", ["metalearner", "noisy_covariates", "dml_sequence"])
def test_folds_given_per_row_follow_the_rows_that_stay(name: str, bad: float) -> None:
    folds = np.random.default_rng(4).integers(0, 3, 240)
    call: Dict[str, Callable[..., Any]] = {
        "metalearner": lambda d, f: sp.metalearner(
            d,
            "y",
            "d",
            ["x", "x1"],
            learner="t",
            n_folds=3,
            fold_indices=f,
            weights="w",
        ),
        "noisy_covariates": lambda d, f: sp.noisy_covariates(
            d, "y", "d", ["x", "x1", "x2"], folds=f, weights="w"
        ),
        "dml_sequence": lambda d, f: sp.dml_sequence(
            d, "y", ["d", "d2"], [["x"], ["x1"]], fold_indices=f, weights="w"
        ),
    }
    d = frame("rows").copy()
    assert len(d) == len(folds)
    gone = [3, 50, 111]
    keep = np.delete(np.arange(len(d)), gone)
    d.loc[gone, "w"] = bad
    if name == "noisy_covariates" and bad == 0:
        # the row stays: it informs the cleaning step (see EXCEPTIONS)
        assert call[name](d, folds).n_obs == len(d)
        return
    with pytest.warns(UserWarning, match="dropped 3 row"):
        got = call[name](d, folds)
    want = call[name](d.iloc[keep], folds[keep])
    for one, two in ((got.estimate, want.estimate), (got.se, want.se)):
        np.testing.assert_allclose(
            np.asarray(one, float), np.asarray(two, float), rtol=1e-12
        )


# ------------------------------------------------------ found by a review


@pytest.mark.parametrize("bad", [np.nan, 0.0])
def test_rows_of_another_argument_go_with_the_weights(bad: float) -> None:
    """``p`` as an array, and shares the function matches to the data by label."""
    d = frame("rows")
    gone = [3, 50, 111]
    keep = np.delete(np.arange(len(d)), gone)
    p, w = d.p01.to_numpy(), d.w.to_numpy().copy()
    want = sp.pooled_price_ratio(p[keep], weights=w[keep])
    w[gone] = bad
    for call in (
        lambda: sp.pooled_price_ratio(p, weights=w),
        lambda: sp.pooled_price_ratio(p, data=d.assign(w=w), weights="w"),
    ):
        with pytest.warns(UserWarning, match="dropped 3 row"):
            got = call()
        assert got.estimate == want.estimate and got.n_obs == want.n_obs == len(keep)

    r = frame("regions").copy()
    r.index = [f"r{i}" for i in range(len(r))]
    kept = r.drop(index=[f"r{i}" for i in gone])
    r.iloc[gone, r.columns.get_loc("w")] = bad
    shuffled = r[SHARES].iloc[np.random.default_rng(1).permutation(len(r))]
    # by label in any order; without labels of its own, by position
    for shares in (r[SHARES], shuffled, r[SHARES].reset_index(drop=True)):
        with pytest.warns(UserWarning, match="dropped 3 row"):
            got = sp.bartik(r, "y", "b", shares, SHOCKS, weights="w")
        want = sp.bartik(kept, "y", "b", kept[SHARES], SHOCKS, weights="w")
        np.testing.assert_allclose(got.params, want.params, rtol=1e-12)
        np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-12)
        assert got.data_info["nobs"] == want.data_info["nobs"]
    with pytest.warns(UserWarning, match="dropped 3 row"):
        got = sp.ssaggregate(r, "y", "b", shuffled, shocks=SHOCKS, weights="w")
    want = sp.ssaggregate(kept, "y", "b", kept[SHARES], shocks=SHOCKS, weights="w")
    np.testing.assert_allclose(got.params, want.params, rtol=1e-12)
    np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-12)


def test_shares_of_other_regions_are_still_refused() -> None:
    r = frame("regions").copy()
    r.index = [f"r{i}" for i in range(len(r))]
    r.iloc[[3, 50], r.columns.get_loc("w")] = 0.0
    shares = r[SHARES].rename(index={"r7": "elsewhere"}).iloc[::-1]
    with pytest.warns(UserWarning, match="dropped 2 row"):
        with pytest.raises(MethodIncompatibility, match="cannot be matched"):
            sp.bartik(r, "y", "b", shares, SHOCKS, weights="w")


@pytest.mark.parametrize("bad, what", [(np.nan, "missing"), (0.0, "zero")])
@pytest.mark.parametrize("name", ["lp_did", "did_multiplegt_dyn", "did_balance"])
def test_single_periods_without_a_weight_are_reported(
    name: str, bad: float, what: str
) -> None:
    """No unit leaves, the numbers are those of the call, and a warning counts."""
    d = frame("panel").copy()
    rows = np.flatnonzero(~d.duplicated("id"))[[2, 9, 30]] + 1
    d.iloc[rows, d.columns.get_loc("w")] = bad
    with pytest.warns(UserWarning, match=f"3 row\\(s\\) with (a )?{what}.* unit"):
        CALLS[name][1](d)


def test_weights_array_drops_the_rows_of_the_other_arrays() -> None:
    """An array of clusters loses the same rows as the data and the weights."""
    d = frame("rows")
    gone = [4, 13, 80]
    kept = d.drop(index=gone)
    w = d.w.to_numpy().copy()
    w[gone] = [np.nan, 0.0, 0.0]
    want = sp.regress("y ~ x + x1", kept, weights="w", cluster="g")
    with pytest.warns(UserWarning, match="1 row.* missing weight and 2 row.* zero"):
        got = sp.regress("y ~ x + x1", d, weights=w, cluster="g")
    np.testing.assert_allclose(got.params, want.params, rtol=1e-12)
    np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-12)
    assert got.data_info["nobs"] == want.data_info["nobs"] == len(kept)
    assert got.data_info["n_zero_weight_dropped"] == 2


def test_cs_report_is_the_report_on_the_fitted_result() -> None:
    """Units of weight zero count in both or in neither."""
    d = frame("panel").copy()
    d.loc[d.id.isin([5, 6]), "w"] = 0.0
    kw = dict(g="first", t="t", i="id", weights="w")
    options = dict(n_boot=30, random_state=3, verbose=False)
    a = sp.cs_report(d, "y", **kw, **options)
    b = sp.cs_report(sp.callaway_santanna(d, "y", **kw), **options)
    for one, two in ((a.dynamic, b.dynamic), (a.group, b.group)):
        np.testing.assert_allclose(
            one.select_dtypes("number"), two.select_dtypes("number"), rtol=1e-12
        )
    assert a.pretrend["pvalue"] == b.pretrend["pvalue"]
