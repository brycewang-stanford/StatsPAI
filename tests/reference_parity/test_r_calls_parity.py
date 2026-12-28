"""Every R call ``sp.from_r`` translates, run and compared with what R prints.

``_generate_r_calls_R.R`` evaluates each call in R and writes down all the
coefficients and standard errors. Here the same line goes through ``sp.from_r``,
the Python code it returns is run on the same rows, and every coefficient is
compared. A translation that drops a random slope, a second grouping factor, a
link or a dispersion cannot pass.
"""

import csv
import math
import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def _reference():
    calls = OrderedDict()
    with open(FIX / "r_calls_R.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            calls.setdefault(row["call"], []).append(row)
    return calls


REFERENCE = _reference()

# lme4 maximises a Laplace likelihood whose inner step stops at a finite
# tolerance and differentiates the deviance numerically for the standard errors;
# glmmTMB (automatic derivatives) gives the numbers of sp.melogit.
B_TOL = {"glmer": 1e-5}
SE_TOL = {"glmer": 1e-4}


@pytest.fixture(scope="module")
def data():
    df = pd.read_csv(FIX / "stata_more_commands_data.csv")
    df = df.merge(pd.read_csv(FIX / "r_calls_extra.csv"), on="tt")
    return df.assign(tf=df["ord"], n10=10)


def _plain(term):
    """R's name of a coefficient as the functions here write it."""
    term = re.sub(r"factor\((\w+)\)(\w+)", r"C(\1)[T.\2]", term)
    return re.sub(r"I\((\w+)\^(\d)\)", r"I(\1 ** \2)", term)


def _names(fn, terms):
    """Where each printed row of R is in the result; None: not reported."""
    out, seen = [], set()
    for term in terms:
        t = _plain(term)
        if fn == "multinom":
            level, name = t.split(":", 1)
            t = f"[{level}]" + name.replace("(Intercept)", "_cons")
        elif fn == "polr" and "|" in t:
            t = "/cut" + t.split("|")[0]
        elif fn in ("zeroinfl", "hurdle"):
            part, name = t.split("_", 1)
            lead = {
                ("zeroinfl", "count"): "",
                ("zeroinfl", "zero"): "inflate:",
                ("hurdle", "count"): "count:",
                ("hurdle", "zero"): "hurdle:",
            }[fn, part]
            t = lead + name.replace("(Intercept)", "Intercept")
        elif fn == "betareg" and t.startswith("(phi)_"):
            t = {"(phi)_(Intercept)": "_cons_phi"}.get(t, t.replace("(phi)_", "phi_"))
        elif fn in ("selection", "heckit"):
            # the selection equation is printed first, with the same names
            if t == "(Intercept)":
                first = t not in seen
            seen.add(t)
            if t == "invMillsRatio":
                t = "mills:lambda"
            elif t in ("sigma", "rho"):
                t = None if fn == "heckit" else t
            elif first:
                t = "select:" + t.strip("()") if fn == "selection" else None
        out.append(t)
    return out


def _find(params, name):
    if name in params:
        return name
    options = {"(Intercept)": ("Intercept", "_cons"), "Log(scale)": ("log(sigma)",)}
    for other in options.get(name, ()):
        if other in params:
            return other
    if name.startswith("fit_"):  # fixest marks the instrumented regressor
        return _find(params, name[4:])
    short = re.sub(r"C\((\w+)\)", r"\1", name)
    if short in params:
        return short
    raise AssertionError(f"{name!r} is not among {list(params)}")


def _expected(fn, name, b, se, params):
    """The scale parameters are reported in logs on one side only."""
    if fn == "tobit" and name == "Log(scale)":
        return "sigma", math.exp(b), se * math.exp(b)
    if fn == "truncreg" and name == "sigma":
        return "ln_sigma", math.log(b), se / b
    if fn == "betareg" and name == "(phi)":
        return "_cons_phi", math.log(b), se / b
    return _find(params, name), b, se


REFUSED = {
    'lm_robust(yy ~ x1 + x2, data = df, clusters = grp, se_type = "CR0")',
}


@pytest.mark.parametrize("call", [c for c in REFERENCE if c not in REFUSED])
@pytest.mark.filterwarnings("ignore")
def test_translation_gives_the_numbers_of_r(call, data):
    rows = REFERENCE[call]
    fn = call.split("(", 1)[0]
    out = sp.from_r(call)
    assert out["ok"], out.get("error")
    df = data
    if "subset(" in call:
        # the call reads df; the note has the filter that makes the rows R uses
        assert out["dropped"] == ["data"] and not out["complete"]
        rows_of = next(n for n in out["notes"] if "data = subset(" in n)
        code = rows_of.split("df = ", 1)[1].rstrip(".")
        df = eval(code, {"df": data})
        assert 0 < len(df) < len(data)
    else:
        assert out["complete"], out["dropped"]
    result = eval(out["python_code"], {"sp": sp, "df": df})
    params, ses = dict(result.params), dict(result.std_errors)
    compared = 0
    for row, name in zip(rows, _names(fn, [r["term"] for r in rows])):
        if name is None:
            continue
        se = float(row["se"]) if row["se"].strip() else float("nan")
        key, b, se = _expected(fn, name, float(row["b"]), se, params)
        assert float(params[key]) == pytest.approx(
            b, rel=B_TOL.get(fn, 1e-6), abs=1e-8
        ), (call, key)
        if se == se:
            assert float(ses[key]) == pytest.approx(se, rel=SE_TOL.get(fn, 1e-6)), (
                call,
                key,
            )
        compared += 1
    assert compared >= 1


@pytest.mark.parametrize("call", [c for c in REFERENCE if c not in REFUSED])
def test_the_arguments_are_the_same_call(call):
    """An agent runs ``tool`` with ``arguments``; a person runs the code."""
    import ast

    out = sp.from_r(call)
    node = ast.parse(out["python_code"], mode="eval").body
    assert node.func.attr == out["tool"]
    written = {
        k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg != "data"
    }
    given = {k: v for k, v in out["arguments"].items() if k != "data"}
    lead = [ast.literal_eval(a) for a in node.args if not isinstance(a, ast.Name)]
    assert list(given.values())[: len(lead)] == lead
    rest = dict(list(given.items())[len(lead) :])
    assert rest == written


@pytest.mark.parametrize(
    "call, why",
    [
        ("lmer(yy ~ x1, data = df)", "1 \\| group"),
        ("lmer(yy ~ x1 - 1 + (1 | g), data = df)", "without intercept"),
        ("glmer(bb ~ x1 + (1 | g), data = df)", "family"),
        ("glmer(t ~ x1 + (1 | g), data = df, family = Gamma)", "not translated"),
        (
            'glmer(bb ~ x1 + (1 | g), data = df, family = binomial("probit"))',
            "nAGQ = 9",
        ),
        (
            "glmer(cbind(s, 10 - s) ~ x1 + (1 | g), data = df, family = binomial)",
            "column",
        ),
        ("glmer(bb ~ x1 + (1 | g), df, family = binomial, nAGQ = 0)", "nAGQ"),
        ('polr(ord ~ x1, data = df, method = "cloglog")', "cloglog"),
        ('clogit(bb ~ x1 + strata(g), data = df, method = "efron")', "exact"),
        ('survreg(Surv(t, e) ~ x1, data = df, dist = "gaussian")', "weibull"),
        ("rq(yy ~ x1, tau = c(0.25, 0.75), data = df)", "one tau"),
        ('zeroinfl(nb ~ x1 | x2, data = df, dist = "geometric")', "poisson"),
        ("zeroinfl(nb ~ log(x1) | x2, data = df)", "columns"),
        ('betareg(frac ~ x1, data = df, link = "cauchit")', "cauchit"),
        (
            'geeglm(yy ~ x1, id = g, data = df, corstr = "ar1")',
            "adjacent",
        ),
        ('plm(yy ~ x1, data = df, index = c("g", "t"), model = "fd")', "constant"),
        (
            'plm(yy ~ x1, data = df, index = c("g", "t"), effect = "time")',
            "time effects",
        ),
        ("coxph(Surv(t, e) ~ x1 + frailty(g), data = df)", "frailty"),
        *((c, "not translated") for c in sorted(REFUSED)),
    ],
)
def test_what_has_no_equal_is_refused(call, why):
    out = sp.from_r(call)
    assert not out["ok"]
    assert re.search(why, out["error"]), out["error"]


def test_an_option_that_changes_the_estimate_is_not_silent():
    out = sp.from_r("lmer(yy ~ x1 + (1 | g), data = df, weights = w)")
    assert out["dropped"] and not out["complete"]
    out = sp.from_r("glm.nb(nb ~ x1, data = df, subset = x1 > 0)")
    assert out["dropped"] and not out["complete"]
