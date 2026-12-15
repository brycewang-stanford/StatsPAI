"""The marginal-effects toolkit against R marginaleffects 0.32.0.

Formula hypotheses, equivalence tests, every named comparison,
cross-contrasts, data grids and conformal prediction, on the same 400 rows
(``_fixtures/marginaleffects_data.csv``; values written by
``_fixtures/_generate_me_toolkit_R.R``). R differentiates numerically
(Richardson extrapolation here), StatsPAI analytically, which sets the 1e-6
tolerance; the observed gaps are below 1e-7 unless a comment says otherwise.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "me_toolkit_R.json").read_text(encoding="utf-8"))
STATS = {
    "estimate": "estimate",
    "std.error": "std_error",
    "statistic": "statistic",
    "p.value": "p_value",
    "conf.low": "conf_low",
    "conf.high": "conf_high",
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "marginaleffects_data.csv")


@pytest.fixture(scope="module")
def logit(data):
    return sp.logit("y ~ x * b + z + C(g)", data=data)


@pytest.fixture(scope="module")
def poisson(data):
    return sp.poisson("cnt ~ x + z + C(g)", data=data)


def same(ours, ref, keys=(), rtol=1e-6, names=STATS, rows=None):
    """Compare the statistics; ``keys`` map our id columns to R's."""
    ours = ours.reset_index(drop=True)
    ref = pd.DataFrame(ref)
    if rows is not None:
        ref = ref[rows(ref)].reset_index(drop=True)
    assert len(ours) == len(ref)
    if keys:
        left = ours[list(keys)].astype(str).apply(tuple, axis=1)
        right = ref[[keys[k] for k in keys]].astype(str).apply(tuple, axis=1)
        assert sorted(left) == sorted(right)
        assert left.is_unique
        ref = ref.iloc[[list(right).index(v) for v in left]].reset_index(drop=True)
    for theirs, mine in names.items():
        if theirs not in ref:
            continue
        # atol: an estimate that is zero up to cancellation
        np.testing.assert_allclose(
            ours[mine], ref[theirs], rtol=rtol, atol=1e-9, err_msg=theirs
        )


# -- formula hypotheses -----------------------------------------------------

FORMULAS = [k for k in REF["hypothesis"] if "~" in k]


@pytest.mark.parametrize("formula", FORMULAS)
def test_formula_hypotheses(logit, formula):
    grouped = "|" in formula
    table = sp.avg_predictions(
        logit, by=["g", "b"] if grouped else "g", hypothesis=formula
    )
    ref = REF["hypothesis"][formula]
    assert list(table["hypothesis"]) == ref["hypothesis"]
    if grouped:
        assert list(table["b"]) == ref["b"]
    same(table, ref)
    # the same through sp.hypotheses on the stored table
    base = sp.avg_predictions(logit, by=["g", "b"] if grouped else "g")
    same(sp.hypotheses(base, formula), ref)


def test_formula_on_rows_of_a_grid_and_within_terms(logit):
    grid = sp.datagrid(model=logit, x=[0, 1], b=[0, 1])
    table = sp.predictions(logit, newdata=grid, hypothesis="~ reference")
    ref = REF["hypothesis"]["grid"]
    assert list(table["hypothesis"]) == ref["hypothesis"]
    same(table, ref)
    table = sp.avg_comparisons(
        logit, ["b", "x"], by="g", hypothesis="~ pairwise | term"
    )
    ref = REF["hypothesis"]["term"]
    assert list(table["term"]) == ref["term"]
    same(table, ref)


def test_numeric_null_and_weight_matrix(logit):
    same(sp.avg_predictions(logit, hypothesis=0.5), REF["hypothesis"]["null"])
    weights = pd.DataFrame({"first": [1, -1, 0], "second": [1, 1, -2]})
    table = sp.avg_predictions(logit, by="g", hypothesis=weights)
    assert list(table["term"]) == ["first", "second"]
    same(table, REF["hypothesis"]["matrix"])


# -- equivalence ------------------------------------------------------------

TOST = {
    **STATS,
    "statistic.noninf": "statistic_noninf",
    "statistic.nonsup": "statistic_nonsup",
    "p.value.noninf": "p_value_noninf",
    "p.value.nonsup": "p_value_nonsup",
    "p.value.equiv": "p_value_equiv",
}


def test_equivalence(logit):
    ref = REF["equivalence"]
    assert all(set(TOST) <= set(v) for v in ref.values())
    out = sp.avg_predictions(logit, by="g", equivalence=[0.55, 0.7])
    same(out, ref["predictions"], names=TOST)
    out = sp.avg_predictions(
        logit, by="g", hypothesis="difference ~ reference", equivalence=[-0.1, 0.1]
    )
    same(out, ref["difference"], names=TOST)
    # t distribution; the null of a ratio is one
    out = sp.avg_predictions(
        logit,
        by="g",
        hypothesis="ratio ~ reference",
        equivalence=[0.8, 1.25],
        df=30,
    )
    same(out, ref["ratio_t"], names=TOST)
    out = sp.hypotheses(sp.avg_slopes(logit, "x"), equivalence=[0.1, 0.25])
    same(out, ref["slope"], names=TOST)
    out = sp.hypotheses(logit, equivalence=[-0.5, 0.5])
    ref = dict(ref["coefficients"])
    names = {"(Intercept)": "Intercept", "g1": "C(g)[T.1]", "g2": "C(g)[T.2]"}
    ref["term"] = [names.get(t, t) for t in ref["term"]]
    out["term"] = out["term"].replace({"_cons": "Intercept"})
    same(out, ref, keys={"term": "term"}, names=TOST)


# -- comparison names -------------------------------------------------------

NAMED = [k for k in REF["comparison"] if k != "custom"]


@pytest.mark.parametrize("case", NAMED)
def test_comparison_names(request, case):
    model, name, where = case.split(" ", 2)
    fit = request.getfixturevalue(model)
    ref = REF["comparison"][case]
    slope = name.startswith(("dydx", "ey", "dye", "expd"))
    # R's slopes are difference quotients over 1e-5 (StatsPAI: the analytic
    # derivative); its Jacobian differentiates them numerically once more,
    # which leaves noise of 1e-5 in the standard error.
    rtol = 5e-5 if slope else 1e-6
    if where == "unit":
        same(sp.comparisons(fit, "x", comparison=name).head(5), ref)
    elif where == "unit call":
        ours = sp.comparisons(fit, "x", comparison=name)
        same(ours, ref)
    elif where == "by":
        ours = sp.avg_comparisons(fit, "x", comparison=name, by="g", wts="w")
        same(ours, ref, keys={"g": "g"})
    elif slope:
        ours = sp.avg_comparisons(fit, ["x", "b"], comparison=name)
        same(ours, ref, keys={"term": "term"}, rtol=rtol)
    else:
        ours = sp.avg_comparisons(fit, ["x", "g"], comparison=name)
        x = ours[ours["term"] == "x"]
        same(x, ref, rows=lambda r: r["term"] == "x")
        g = ours[ours["term"] == "g"]
        theirs = pd.DataFrame(ref)
        theirs = theirs[theirs["term"] == "g"]
        assert len(g) == 2
        if name == "lift":
            # R labels both lifts "liftavg" and so returns them averaged over
            # one another; StatsPAI keeps a row per level.
            np.testing.assert_allclose(g["estimate"].mean(), theirs["estimate"])
        else:
            same(g, theirs)


@pytest.mark.parametrize("name", sorted(REF["slopes_at"]))
def test_unit_slopes_are_the_limit_of_the_difference_quotients(logit, name):
    """R at steps h and h/2 (h = 0.01), extrapolated to zero: the error of a
    centred quotient is of order h^2 and cancels. R's standard error has the
    rounding noise of a numerical Jacobian of that quotient, which grows as
    1/h: 1e-5 at R's default step, up to 1.2e-6 here."""
    ref = REF["slopes_at"][name]
    ours = sp.comparisons(logit, "x", comparison=name).head(5)
    for theirs, mine, rtol in (
        ("estimate", "estimate", 1e-7),
        ("std.error", "std_error", 2e-6),
    ):
        f, half = (np.array(ref[k][theirs]) for k in ("h", "h2"))
        if name == "expdydx":
            # R multiplies by exp(-step), which vanishes in the limit
            f, half = f * np.exp(0.01), half * np.exp(0.005)
        limit = (4 * half - f) / 3
        np.testing.assert_allclose(ours[mine], limit, rtol=rtol, err_msg=theirs)


def test_comparison_function(logit):
    def odds_like(hi, lo):
        return np.mean(hi) / (1 - np.mean(lo))

    out = sp.avg_comparisons(logit, "b", by="g", comparison=odds_like)
    assert list(out["contrast"]) == ["1, 0"] * 3
    same(out, REF["comparison"]["custom"], keys={"g": "g"})


# -- cross-contrasts --------------------------------------------------------


def test_cross_contrasts(logit):
    ref = REF["cross"]
    out = sp.avg_comparisons(logit, ["b", "g"], cross=True)
    assert set(out["term"]) == {"cross"}
    keys = {"contrast_b": "contrast_b", "contrast_g": "contrast_g"}
    same(out, ref["factors"], keys=keys)
    out = sp.avg_comparisons(
        logit, {"x": 2, "g": "pairwise"}, cross=True, comparison="ratio"
    )
    r = pd.DataFrame(ref["ratio"])
    order = [int(np.argmin(np.abs(r["estimate"] - e))) for e in out["estimate"]]
    assert sorted(order) == [0, 1, 2]
    same(out, r.iloc[order].reset_index(drop=True))
    out = sp.avg_comparisons(logit, {"x": 2, "b": (0, 1)}, cross=True, by="g")
    same(out, ref["by"], keys={"g": "g"})
    out = sp.comparisons(logit, ["x", "b"], cross=True).head(5)
    same(out, ref["unit"])
    # again two lifts under one label in R, returned as their average
    out = sp.avg_comparisons(logit, ["b", "g"], cross=True, comparison="lift", wts="w")
    assert len(out) == 2
    np.testing.assert_allclose(
        out["estimate"].mean(), ref["lift_weighted"]["estimate"], rtol=1e-8
    )


# -- data grids -------------------------------------------------------------


def toy():
    return pd.DataFrame(
        {
            "num": [1.5, 2.5, 3.5, 10, 11, 12.25],
            "int": [1, 2, 2, 7, 9, 9],
            "bin": [0, 1, 1, 0, 1, 0],
            "bin1": [0, 1, 1, 1, 1, 0],
            "chr": ["b", "a", "b", "a", "c", "c"],
            "lgl": [True, False, True, True, False, False],
            "grp": ["u", "u", "u", "v", "v", "v"],
            "dbl": [3.0, 4, 4, 5, 5, 9],
            "fac": pd.Categorical(list("zyzyyx"), categories=["z", "y", "x"]),
        }
    )


GRIDS = {
    "default": {},
    "values": {"num": "range", "chr": "unique"},
    "balanced": {"grid_type": "balanced"},
    "counterfactual": {
        "num": [1, 2],
        "bin": [0, 1],
        "grid_type": "counterfactual",
    },
    "dataframe": {"num": [1, 2], "bin": [0, 1], "grid_type": "dataframe"},
    "by": {"by": "grp"},
    "by_values": {"by": "grp", "num": "mean", "chr": ["a", "c"]},
    "fun": {"FUN_numeric": "median", "FUN_character": "unique"},
    "fun_integer": {"FUN_integer": "max", "FUN_binary": "mean"},
}


@pytest.mark.parametrize("case", sorted(GRIDS))
def test_datagrid(case):
    ours = sp.datagrid(newdata=toy(), **GRIDS[case])
    ref = pd.DataFrame(REF["datagrid"][case]).drop(columns="rowid")
    if "rowidcf" in ref:
        ref["rowidcf"] -= 1  # R counts rows from one
    assert list(ours.columns) == list(ref.columns)
    assert len(ours) == len(ref)
    for c in ref:
        if pd.api.types.is_numeric_dtype(ref[c]):
            np.testing.assert_allclose(ours[c].astype(float), ref[c].astype(float))
        else:
            assert list(ours[c].astype(str)) == list(ref[c].astype(str))


def test_datagrid_of_a_model(data, logit):
    ref = pd.DataFrame(REF["datagrid"]["fivenum"])
    ours = sp.datagrid(newdata=data, x="fivenum", b=[0, 1])
    np.testing.assert_allclose(ours["x"], ref["x"], rtol=1e-12)
    np.testing.assert_allclose(ours["z"], ref["z"], rtol=1e-12)
    assert list(ours["b"]) == list(ref["b"])
    grid = sp.datagrid(model=logit, x=[0, 1], g="unique")
    same(sp.predictions(logit, newdata=grid), REF["datagrid"]["predictions"])
