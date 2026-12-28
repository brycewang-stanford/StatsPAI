"""R's classic tests and its packages for causal designs through ``sp.from_r``.

Same idea as ``test_r_calls_parity.py``: ``_generate_r_calls_designs_R.R`` runs
each call in R; here the translation is run on the same data and compared.
"""

import csv
import math
import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._r_formals import FORMALS

FIX = Path(__file__).parent / "_fixtures"


def _reference():
    calls = OrderedDict()
    with open(FIX / "r_calls_designs_R.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            se = float(row["se"]) if row["se"].strip() else None
            calls.setdefault(row["call"], {})[row["term"]] = (float(row["b"]), se)
    return calls


REFERENCE = _reference()
MODELS = ("did2s(", "did_imputation(", "drdid(", "bacon(", "gsynth(")
TESTS = [c for c in REFERENCE if not c.startswith(MODELS)]
DESIGNS = [c for c in REFERENCE if c.startswith(MODELS)]


@pytest.fixture(scope="module")
def frames():
    out = {k: pd.read_csv(FIX / f"r_calls_{k}.csv") for k in ("panel", "two", "sim")}
    out["rdd"] = pd.read_csv(FIX / "r_calls_rdd.csv")
    df = pd.read_csv(FIX / "stata_more_commands_data.csv")
    out["df"] = df.merge(pd.read_csv(FIX / "r_calls_extra.csv"), on="tt")
    return out


def _run(call, frames):
    out = sp.from_r(call)
    assert out["ok"], out.get("error")
    bare = re.sub(r'"[^"]*"', "", call)
    name = next(
        (
            k
            for k in ("panel", "two", "sim", "rdd")
            if re.search(rf"\b{k}\b(?! =)", bare)
        ),
        "df",
    )
    df = frames[name]
    if "<= 60" in call:
        df = df[df["tt"] <= 60]
    return out, eval(out["python_code"], {"sp": sp, "df": df})


def _near(value, reference, rel=1e-6):
    assert float(value) == pytest.approx(reference, rel=rel, abs=1e-300)


@pytest.mark.parametrize("call", TESTS)
def test_statistic_pvalue_interval(call, frames):
    out, res = _run(call, frames)
    ref = {k: v[0] for k, v in REFERENCE[call].items()}
    one_sided = re.search(r'alternative = "(\w+)"', call)
    if one_sided:
        # reported as left out, with the name of the field that has it
        assert out["dropped"] == ["alternative"] and not out["complete"]
        _near(getattr(res, f"pvalue_{one_sided.group(1)}"), ref["p"])
        assert any(f"pvalue_{one_sided.group(1)}" in n for n in out["notes"])
    elif "data = df[" in call:
        assert out["dropped"] == ["data"] and not out["complete"]
    else:
        assert out["complete"], out["dropped"]
    fn = call.split("(", 1)[0]
    if fn == "shapiro.test":
        _near(res["W"].iloc[0], ref["statistic"])
        _near(res["pvalue"].iloc[0], ref["p"])
        return
    if fn == "rddensity":
        _near(res.estimate, ref["statistic"])
        _near(res.pvalue, ref["p"])
        _near(res.model_info["bandwidth_left"], ref["h_left"])
        _near(res.model_info["bandwidth_right"], ref["h_right"])
        return
    if not one_sided:
        _near(res.pvalue, ref["p"])
    estimates = getattr(res, "estimates", None) or {}
    statistic = {
        "wilcox.test": estimates.get("w", estimates.get("v")),
        "cor.test": estimates.get("t"),
        "prop.test": res.statistic**2,
    }.get(fn, res.statistic)
    _near(statistic, ref["statistic"])
    if "low" in ref:
        if fn == "cor.test":
            ci = estimates["ci_lower"], estimates["ci_upper"]
        elif fn == "var.test":
            ci = res.ci[0] ** 2, res.ci[1] ** 2
        else:
            ci = res.ci
        _near(ci[0], ref["low"])
        _near(ci[1], ref["high"])


@pytest.mark.parametrize("call", DESIGNS)
@pytest.mark.filterwarnings("ignore")
def test_design_estimates(call, frames):
    out, res = _run(call, frames)
    assert out["complete"], out["dropped"]
    ref = REFERENCE[call]
    fn = call.split("(", 1)[0]
    if fn == "bacon":
        _near(res.estimate, ref["twfe"][0])
        return
    if fn == "gsynth":
        _near(res.estimate, ref["att"][0])
        assert res.model_info["n_factors"] == ref["factors"][0]
        if "beta" in ref:
            beta = res.model_info["beta"]
            _near(list(dict(beta).values())[0], ref["beta"][0])
        return
    if len(ref) == 1:
        ((b, se),) = ref.values()
        _near(res.estimate, b)
        if "wname" in call:
            # didimputation 0.5.1 under weights: see test_did_imputation_weights.py
            assert any("Stata" in n for n in out["notes"])
        else:
            _near(res.se, se)
        return
    detail = res.detail
    if fn == "did2s":
        rows = {f"rel::{t.split('.')[0]}": i for i, t in enumerate(detail["term"])}
        value = "estimate"
    else:
        rows = {str(t): i for i, t in enumerate(detail["relative_time"])}
        value = "att"
    assert set(rows) == set(ref)
    for term, (b, se) in ref.items():
        _near(detail[value].iloc[rows[term]], b)
        _near(detail["se"].iloc[rows[term]], se)


@pytest.mark.parametrize(
    "call, why",
    [
        ("t.test(y, x)", "needs columns"),
        ("t.test(df$y, df$x, mu = 1)", "mu="),
        ("wilcox.test(df$y, df$x)", "group column"),
        ("oneway.test(y ~ g, data = df)", "Welch"),
        ('cor.test(df$x, df$y, method = "spearman")', "spearman"),
        ("prop.test(5, 10)", "two counts"),
        ('gsynth(Y ~ D, data = d, index = c("id", "t"), r = 2, CV = FALSE)', "two-way"),
        (
            'gsynth(Y ~ D, d, index = c("id", "t"), force = "two-way", r = 1)',
            "CV = TRUE",
        ),
        ('bacon(y ~ d + x, df, id_var = "i", time_var = "t")', "controls"),
        (
            'did2s(df, "y", ~ 0 | i + t, ~ i(rel, ref = c(-1, Inf)), "d", "i")',
            "reference",
        ),
        ('did2s(df, "y", ~ 0 | i + t, ~ i(rel), "d", "i")', "reference level"),
        ("rddensity(x - 1)", "column"),
    ],
)
def test_what_is_refused(call, why):
    out = sp.from_r(call)
    assert not out["ok"]
    assert why in out["error"], out["error"]


# ------------------------------------------------- arguments without a name
def test_the_table_of_arguments_is_that_of_r():
    with open(FIX / "r_formals.csv", encoding="utf-8", newline="") as f:
        rows = {r["fn"]: r["formals"] for r in csv.DictReader(f)}
    assert set(rows) == set(FORMALS)
    for fn, names in rows.items():
        before_dots = names.split(" ...")[0].split()
        assert list(FORMALS[fn]) == before_dots, fn


@pytest.mark.parametrize(
    "short, named",
    [
        ("rq(y ~ x, 0.25, df)", "rq(y ~ x, tau = 0.25, data = df)"),
        ("glm(y ~ x, binomial, df)", "glm(y ~ x, family = binomial, data = df)"),
        ("glm(y ~ x, df, family = poisson)", "glm(y ~ x, family = poisson, data = df)"),
        ("lmer(y ~ x + (1 | g), df, FALSE)", "lmer(y ~ x + (1 | g), REML = FALSE)"),
        ("lm(df, formula = y ~ x)", "lm(y ~ x, data = df)"),
        ("coxph(Surv(t, e) ~ x, df, w)", "coxph(Surv(t, e) ~ x, df, weights = w)"),
        ("tobit(y ~ x, 0, 3, data = df)", "tobit(y ~ x, left = 0, right = 3)"),
        (
            'att_gt("y", "t", "i", "g", data = df)',
            'att_gt(yname = "y", tname = "t", idname = "i", gname = "g", data = df)',
        ),
        ("fit <- lm(y ~ x, data = df)", "lm(y ~ x, data = df)"),
    ],
)
def test_unnamed_arguments_are_matched_by_position(short, named):
    a, b = sp.from_r(short), sp.from_r(named)
    assert a["ok"] and a["complete"]
    assert (a["tool"], a["arguments"], a["python_code"]) == (
        b["tool"],
        b["arguments"],
        b["python_code"],
    )


def test_an_unnamed_argument_that_is_not_translated_is_reported():
    out = sp.from_r("lm(y ~ x, df, z > 0)")
    assert out["dropped"] == ["subset"] and not out["complete"]
    assert any("z > 0" in n for n in out["notes"])


def test_every_function_with_a_formula_has_its_arguments_listed():
    """A new handler without an entry would drop unnamed arguments silently."""
    from statspai.agent._translation._r import R_FUNCTION_MAP

    # did is not a function; distDD and synth take named arguments only
    assert set(R_FUNCTION_MAP) - set(FORMALS) <= {"did", "distDD"}


def test_reference_has_no_empty_cell():
    assert len(TESTS) >= 20 and len(DESIGNS) >= 14
    for call, rows in REFERENCE.items():
        assert all(math.isfinite(b) for b, _ in rows.values()), call
