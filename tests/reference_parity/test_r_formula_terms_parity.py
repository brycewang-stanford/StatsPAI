"""Expressions inside a formula: ``sp.from_r`` and the formulas of ``sp`` against R.

``_generate_r_formula_terms_R.R`` fits every call in R 4.5.2 (stats, fixest 0.14.0,
lfe, AER, estimatr, sandwich). Here the same line goes through ``sp.from_r`` and the
code it returns is run on the same rows. Each call either gives R's coefficients and
standard errors, or is refused, or says which argument it left out: never a
different number under ``complete``.
"""

import csv
import pickle
import re
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._formula_missing import undecided_rows

FIX = Path(__file__).parent / "_fixtures"
TOL = 1e-6


def _reference():
    calls = OrderedDict()
    path = FIX / "r_formula_terms_R.csv"
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pair = (float(row["b"]), float(row["se"]))
            calls.setdefault((row["set"], row["call"]), []).append(pair)
    return calls


REFERENCE = _reference()
FITTED = [k for k in REFERENCE if k[0] in ("full", "gaps")]

# Written in R, no counterpart in a formula of sp: refused with what to do instead
REFUSED = (
    "cut(x1, 3)",
    "factor(g):factor(bb)",
    "round(x1, 1)",
    "interaction(",
    "cbind(",
    "l(x1, 1:2)",
    "g^sup)",
    "x1 %in% c(1, 2), d",
    "i.bb",
    "I(scale(x1))",
    "ivreg(yy ~ x1 + I(g",
)
REFUSED_FIXEST = ("cut(", "ns(")
# R's default lag, a restricted sample, a variance the target does not have
REPORTED = {
    "lm(yy ~ x1, d, subset = g == 1)": "subset",
    'feols(yy ~ x1 | grp, d, vcov = "twoway")': "vcov",
    'feols(yy ~ x1 | grp, d, vcov = "HC3")': "vcov",
    'feols(yy ~ x1 | grp, d, vcov = "NW", panel.id = ~grp + ti)': "vcov",
    'feols(yy ~ x1, d, vcov = "HC2", weights=~t)': "vcov",
    'feols(yy ~ x1, d, vcov = "HC3", weights=~t)': "vcov",
}


@pytest.fixture(scope="module")
def frames():
    d = pd.read_csv(FIX / "stata_more_commands_data.csv")
    d = d.merge(pd.read_csv(FIX / "r_calls_extra.csv"), on="tt")
    return {"full": d, "gaps": pd.read_csv(FIX / "r_formula_terms_missing.csv")}


def _same(fit, rows):
    """Every printed pair (b, se) of R is in the fit, and nothing else is."""
    b = np.asarray(fit.params, dtype=float)
    se = np.asarray(fit.std_errors, dtype=float)
    assert len(b) == len(rows)
    left = list(range(len(b)))
    size = max(abs(r[1]) for r in rows)
    for want_b, want_se in rows:
        room = TOL * max(abs(want_b), 1e-6 * size)
        hit = [
            i
            for i in left
            if abs(b[i] - want_b) <= room and abs(se[i] - want_se) <= TOL * want_se
        ]
        assert hit, (want_b, want_se, dict(zip(fit.params.index, zip(b, se))))
        left.remove(hit[0])


@pytest.mark.parametrize("key", FITTED, ids=lambda k: k[1])
def test_the_call_gives_what_r_gives(key, frames):
    which, call = key
    line = call.replace(", control = tight", "")
    out = sp.from_r(line)
    fixest = call.startswith("feols")
    if any(t in call for t in REFUSED) or (
        fixest and any(t in call for t in REFUSED_FIXEST)
    ):
        assert not out["ok"], out
        return
    assert out["ok"], out
    if line in REPORTED:
        assert not out["complete"] and REPORTED[line] in out["dropped"]
        return
    assert out["complete"], out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = eval(out["python_code"], {"sp": sp, "df": frames[which]})
    _same(fit, REFERENCE[key])


# Written the way analysts write them, on the rows with missing values. The two lists
# are the ones refused; every other one gives R's numbers.
NO_COUNTERPART = (
    "scale(x, center=FALSE)",
    "1/x",
    "z %in% x",
    "I(x>0):factor(g)",
    "as.logical(z>0)",
    "cut(x,quantile(x,c(0,.5,1),na.rm=TRUE))",
    "C(factor(g),contr.treatment(3,2))",
    "pmin(x,z,na.rm=TRUE)",
    "round(z,1)",
    "signif(z,2)",
    "seq_along(z)",
    "as.numeric(factor(g))",
    "I(cbind(x,z))",
    "factor(g):factor(x>0)",
    "x%in%z",
)
NOT_IN_FEOLS = (
    "scale(x^2)",
    "scale(log(z+9))",
    "ns(I(x^2),3)",
    "ns(x^2,3)",
    "ns(x)",
    "bs(x, df=5, intercept=TRUE)",
    "ns(x, df=4, intercept=TRUE)",
    "ns(x, knots=c(-1,0,1))",
    "ns(x, knots=0.5)",
    "ns(z, df=3, Boundary.knots=c(-2,2))",
    "ns(x, df=6, knots=c(0,1))",
    "factor(g, levels=c(3,1,2))",
    'factor(g, labels=c("a","b","c"))',
    'factor(g, levels=c(2,1,3), labels=c("a","b","c")) + z',
    "ordered(g)",
    "as.ordered(g)",
    "x:(z>0)",
    "(x>0)*z",
    "x*(z>0)",
    "x%in%c(1,2)",
    "factor(ifelse(g==1,1,0))",
    "cut(z,breaks=c(-Inf,0,Inf))",
    "cut(z,breaks=c(-Inf,-1,1,Inf),labels=FALSE)",
)


@pytest.mark.parametrize(
    "key", [k for k in REFERENCE if k[0] == "more"], ids=lambda k: k[1]
)
def test_other_spellings_of_a_term(key, frames):
    call = key[1]
    term = re.match(r"\w+\(y ~ (.*), data = m", call).group(1)
    refused = NO_COUNTERPART + (NOT_IN_FEOLS if call.startswith("feols") else ())
    out = sp.from_r(call)
    assert out["ok"] == (term not in refused), out
    if out["ok"]:
        assert out["complete"], out
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = eval(out["python_code"], {"sp": sp, "df": frames["gaps"]})
        _same(fit, REFERENCE[key])


def test_the_rows_of_a_removed_variable():
    """R's ``y ~ x + z - x`` has no ``x`` and still leaves out its missing rows."""
    out = sp.from_r("lm(y ~ x + z - x, data = m)")
    assert "df.dropna(subset=['x'])" in out["python_code"] and out["notes"]
    assert "dropna" not in sp.from_r("lm(y ~ x * z - x, data = m)")["python_code"]
    assert "dropna" not in sp.from_r("lm(y ~ x - 1, data = m)")["python_code"]


@pytest.mark.parametrize("smooth", ["bs(x, df=4)", "cr(x, df=4)", "cc(x, df=4)"])
def test_a_smooth_reads_its_knots_off_the_observed_rows(smooth, frames):
    d = frames["gaps"][["y", "x"]]
    fit = sp.regress(f"y ~ {smooth}", d)
    # the knots are those of every row with x, whatever is missing in y
    seen = d.dropna(subset=["x"])
    np.testing.assert_allclose(fit.params, sp.regress(f"y ~ {smooth}", seen).params)
    new = seen.head(7)
    again = pickle.loads(pickle.dumps(fit))
    np.testing.assert_allclose(again.predict(new), fit.predict(new))


def test_te_and_standardize_with_missing_values(frames):
    d = frames["gaps"]
    whole = sp.regress("y ~ standardize(x)", d)
    x = d["x"]
    by_hand = d.assign(s=(x - x.mean()) / x.std(ddof=0))
    np.testing.assert_allclose(whole.params, sp.regress("y ~ s", by_hand).params)
    fit = sp.regress("y ~ te(cr(x, df=3), cr(z, df=3)) - 1", d)
    assert fit.data_info["nobs"] == len(d.dropna(subset=["x", "y"]))


@pytest.mark.parametrize("backend", ["native", "pyfixest"])
def test_functions_without_a_prefix_in_feols(backend, frames):
    d = frames["gaps"].dropna().assign(p=lambda v: v["z"] + 5)
    for f in ("sqrt", "log1p", "expm1", "exp", "log"):
        fit = sp.feols(f"y ~ {f}(p) | g", d, vcov="iid", backend=backend)
        built = d.assign(q=getattr(np, f)(d["p"]))
        want = sp.feols("y ~ q | g", built, vcov="iid")
        assert list(fit.params.index) == [f"{f}(p)"]
        np.testing.assert_allclose(fit.params, want.params, rtol=1e-9)
        np.testing.assert_allclose(fit.std_errors, want.std_errors, rtol=1e-9)


def test_the_native_engine_does_not_multiply_two_crossed_terms(frames):
    """``np.log(p) * np.log(q)`` has two main effects; the native engine read it as
    the one product column."""
    d = frames["gaps"].dropna().assign(p=lambda v: v["z"] + 5, q=lambda v: v["x"] + 5)
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.feols("y ~ np.log(p) * np.log(q)", d, backend="native")


HC = {
    "lm(yy ~ x1 + x2, d)": lambda d, v: sp.feols("yy ~ x1 + x2", d, vcov=v),
    "lm(yy ~ x1 + x2, d, weights = t)": lambda d, v: sp.feols(
        "yy ~ x1 + x2", d, vcov=v, weights="t"
    ),
    "glm(cc ~ x1, poisson, d, control = tight)": lambda d, v: sp.fepois(
        "cc ~ x1", d, vcov=v
    ),
    "glm(bb ~ x1, binomial, d, control = tight)": lambda d, v: sp.feglm(
        "bb ~ x1", d, family="logit", vcov=v
    ),
}


@pytest.mark.parametrize("key", [k for k in REFERENCE if k[0] == "sandwich"])
def test_hc2_and_hc3_are_the_leverage_correction_alone(key, frames):
    kind, call = key[1].split(" ", 1)
    fit = HC[call](frames["full"], kind)
    got = np.asarray(fit.std_errors, dtype=float)
    # pyfixest stops the Poisson iterations at 1e-8
    np.testing.assert_allclose(got, [r[1] for r in REFERENCE[key]], rtol=TOL)


@pytest.mark.parametrize("key", [k for k in REFERENCE if k[0] == "table"])
def test_analysis_of_variance_tables(key, frames):
    out = sp.from_r(key[1])
    assert out["complete"], out
    table = eval(out["python_code"], {"sp": sp, "df": frames["full"]})
    table = table[table["F"].notna()]
    want = np.array(REFERENCE[key])
    # type II and III do not depend on the order, and car lists main effects first
    got = table.sort_values("F")
    want = want[np.argsort(want[:, 0])]
    np.testing.assert_allclose(got["F"], want[:, 0], rtol=1e-8)
    np.testing.assert_allclose(got["pvalue"], want[:, 1], rtol=1e-8)


@pytest.mark.parametrize("key", [k for k in REFERENCE if k[0] == "fisher"])
def test_fishers_exact_test(key, frames):
    out = sp.from_r(key[1])
    assert out["complete"], out
    res = eval(out["python_code"], {"sp": sp, "df": frames["full"]})
    p, low, high = (r[0] for r in REFERENCE[key])
    assert float(res.pvalue) == pytest.approx(p, rel=1e-6)
    # R looks for the limits with uniroot, tolerance 1.2e-4
    limits = (res.estimates["ci_lower"], res.estimates["ci_upper"])
    assert limits == pytest.approx((low, high), rel=1e-3)


@pytest.mark.parametrize("key", [k for k in REFERENCE if k[0] == "matched"])
def test_matching_on_terms(key, frames):
    out = sp.from_r(key[1])
    assert out["missing_arguments"] == ["y"]
    call = out["python_code"][:-1] + ", y='yy')"
    res = eval(call, {"sp": sp, "df": frames["full"]})
    assert float(res.estimate) == pytest.approx(REFERENCE[key][0][0], rel=1e-9)


@pytest.mark.parametrize(
    "call",
    [
        "matchit(bb ~ ., data = df)",
        "matchit(bb ~ poly(x1, 2), data = df)",
        "matchit(I(x1 > 0) ~ x2, data = df)",
    ],
)
def test_matching_on_what_is_no_column_is_refused(call):
    assert not sp.from_r(call)["ok"]


# ------------------------------------------------------- the rule behind the rows
def test_three_valued_logic():
    d = pd.DataFrame(
        {
            "x": [1.0, np.nan, np.nan, -1.0],
            "g": [1, 1, 2, 2],
            "s": ["a", None, "b", "a"],
        }
    )
    rows = {
        "I(x > 0)": [False, True, True, False],
        # NA & FALSE is FALSE, NA | TRUE is TRUE
        "I((x > 0) & (g == 1))": [False, True, False, False],
        "I((x > 0) | (g == 1))": [False, False, True, False],
        "I(~(x > 0))": [False, True, True, False],
        "I(s == 'a')": [False, True, False, False],
        "np.where(x > 0, 1, 0)": [False, True, True, False],
    }
    for code, want in rows.items():
        assert undecided_rows(d, [code]).tolist() == want, code
    # the author says what a missing value means
    for code in (
        "I(x.isna())",
        "I(x.isin([1]))",
        "I(x.fillna(0) > 0)",
        "np.where(x.isna(), 0, x > 0)",
        "I((x > 0) | x.isna())",
        "I(g > 1)",
        "x",
    ):
        assert undecided_rows(d, [code]) is None, code


def _panel():
    r = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame(
        {
            "x": r.normal(size=n),
            "z": r.normal(size=n),
            "w": r.normal(size=n),
            "g": r.integers(1, 5, n),
            "id": np.repeat(np.arange(40), 10),
            "t": np.tile(np.arange(10), 40),
        }
    )
    d["y"] = d.x + d.z + r.normal(size=n)
    d["b"] = (d.y > 0).astype(int)
    d["c"] = r.poisson(np.exp(0.2 * d.z))
    d["o"] = pd.cut(d.y, [-99, -1, 1, 99], labels=False)
    d["e"] = d.z + 0.5 * d.w + r.normal(size=n)
    d["dur"] = r.exponential(np.exp(-0.3 * d.z)) + 0.01
    d.loc[::7, "x"] = np.nan
    return d


RHS = "I(x > 0) + z"
ESTIMATORS = {
    "regress": lambda d: sp.regress(f"y ~ {RHS}", d),
    "feols": lambda d: sp.feols(f"y ~ {RHS} | id", d),
    "fepois": lambda d: sp.fepois(f"c ~ {RHS} | g", d),
    "feglm": lambda d: sp.feglm(f"b ~ {RHS} | g", d, family="logit"),
    "logit": lambda d: sp.logit(f"b ~ {RHS}", d),
    "probit": lambda d: sp.probit(f"b ~ {RHS}", d),
    "glm": lambda d: sp.glm(f"y ~ {RHS}", d),
    "poisson": lambda d: sp.poisson(f"c ~ {RHS}", d),
    "qreg": lambda d: sp.qreg(d, f"y ~ {RHS}"),
    "ivreg": lambda d: sp.ivreg(f"y ~ {RHS} + (e ~ w)", d),
    "panel": lambda d: sp.panel(d, f"y ~ {RHS}", id="id", time="t", method="fe"),
    "mlogit": lambda d: sp.mlogit(f"o ~ {RHS}", d),
    "ologit": lambda d: sp.ologit(f"o ~ {RHS}", d),
    "mixed": lambda d: sp.mixed(d, f"y ~ {RHS} + (1|g)"),
    "cox": lambda d: sp.cox(f"dur + b ~ {RHS}", d),
    "gee": lambda d: sp.gee(f"y ~ {RHS}", d, id="id"),
    "zip": lambda d: sp.zip_model(f"c ~ {RHS}", d, inflate=["z"]),
    "svyglm": lambda d: sp.svyglm(
        f"y ~ {RHS}", sp.svydesign(d.assign(pw=1.0 + d.g), weights="pw")
    ),
}


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_a_comparison_with_a_missing_value_drops_the_row(name):
    """The fit is the one on the complete rows, whatever the estimator."""
    d = _panel()
    fit = ESTIMATORS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got, want = (
            np.ravel(np.asarray(fit(k).params, dtype=float)) for k in (d, d.dropna())
        )
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)


def test_predict_follows_the_fit():
    """``scale`` keeps the mean and deviation of the estimation sample."""
    d = _panel().dropna()
    fit = sp.regress("y ~ scale(z)", d)
    new = pd.DataFrame({"z": [0.0, 1.0, 2.0]})
    want = fit.params["Intercept"] + fit.params["scale(z)"] * (
        (new["z"] - d["z"].mean()) / d["z"].std()
    )
    np.testing.assert_allclose(np.asarray(fit.predict(new)), want, rtol=1e-10)


def test_matchit_reads_names_that_are_not_ascii(frames):
    d = frames["full"].rename(columns={"x1": "收入", "bb": "处理"})
    out = sp.from_r("matchit(处理 ~ 收入 + factor(g), data = d)")
    same = sp.from_r("matchit(bb ~ x1 + factor(g), data = d)")
    assert out["ok"] and out["complete"] == same["complete"], out
    code = out["python_code"].replace("收入", "x1").replace("处理", "bb")
    assert code == same["python_code"]
