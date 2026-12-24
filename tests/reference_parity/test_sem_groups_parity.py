"""Multiple groups, sampling weights, clusters and Huber-White covariances in
``sp.path_analysis`` against lavaan 0.6-21 and Stata 18 ``sem``.

Same CSV bytes (``sem_groups.csv``). Regenerate with
``_fixtures/_generate_sem_groups.R`` and
``_fixtures/_generate_sem_groups_Stata.do``.

Tolerance. The models without latent variables have a closed form and agree
to 1e-8. For the others lavaan's default ``nlminb`` stops up to 6e-6 short of
the maximum, so the script fits with ``optim.method = "BFGS"`` run down to
rounding, which ends at a likelihood at least as high and agrees to 5e-7;
Stata agrees to 1e-6.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
LAVAAN = json.loads((FIX / "sem_groups_lavaan_R.json").read_text(encoding="utf-8"))
STATA = json.loads((FIX / "sem_groups_Stata.json").read_text(encoding="utf-8"))

CFA = "f1 =~ a1 + a2 + a3\n f2 =~ b1 + b2 + b3"
PATH = "a1 ~ x\n y ~ a1 + x"
LI = ["loadings", "intercepts"]
G = {"group": "g"}
CASES = {
    "configural": (CFA, G),
    "metric": (CFA, {**G, "group_equal": "loadings"}),
    "scalar": (CFA, {**G, "group_equal": LI}),
    "strict": (CFA, {**G, "group_equal": LI + ["residuals"]}),
    "all_equal": (
        CFA,
        {
            **G,
            "group_equal": LI
            + ["residuals", "means", "lv.variances", "lv.covariances"],
        },
    ),
    "metric_stdlv": (CFA, {**G, "group_equal": "loadings", "std_lv": True}),
    "full_regressions": (
        CFA + "\n f2 ~ f1 + x\n f1 ~ x",
        {**G, "group_equal": LI + ["regressions"]},
    ),
    "path_labels": (
        "a1 ~ c(p1, p2, p3)*x\n y ~ b*a1 + c(q, q, q3)*x\n"
        "gap := p2 - p1\n ind := p1*b",
        G,
    ),
    "path_oim": (PATH, {**G, "se": "oim"}),
    "path_mlr": (PATH, {**G, "se": "sandwich"}),
    "cfa_mlr": (CFA, {"se": "sandwich"}),
    "cfa_weights": (CFA, {"weights": "w"}),
    "path_weights": (PATH, {"weights": "w"}),
    "scalar_weights": (CFA, {**G, "weights": "w", "group_equal": LI}),
    "path_cluster": (PATH, {"cluster": "psu"}),
    "cfa_fiml": (
        "f1 =~ a1 + a2_mis + a3\n f1 ~ x\n y_mis ~ f1",
        {**G, "missing": "fiml", "group_equal": "loadings"},
    ),
}
CLOSED_FORM = {"path_oim", "path_mlr", "path_weights", "path_cluster"}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "sem_groups.csv")


def _key(group, lhs, op, rhs):
    return (group, *sorted([lhs, rhs]), op) if op == "~~" else (group, lhs, rhs, op)


def test_every_lavaan_case_is_tested():
    assert set(CASES) == set(LAVAAN["cases"])


@pytest.mark.parametrize("case", sorted(CASES))
def test_matches_lavaan(data, case):
    model, options = CASES[case]
    ref = LAVAAN["cases"][case]
    tol = 1e-8 if case in CLOSED_FORM else 5e-7
    fit = sp.path_analysis(model, data, **options)
    table = fit.params
    if "group" not in table:
        table = table.assign(group=1)
    ours = {
        _key(0 if r["op"] == ":=" else r["group"], r["lhs"], r["op"], r["rhs"]): r
        for _, r in table.iterrows()
    }
    assert len(ours) == len(ref["params"]), "no parameter more and none fewer"
    for r in ref["params"]:
        rhs = "" if r["op"] == "~1" else r["rhs"]
        row = ours[_key(r.get("group", 1), r["lhs"], r["op"], rhs)]
        assert abs(row["est"] - r["est"]) <= tol * max(1.0, abs(r["est"])), r
        assert abs(row["se"] - r["se"]) <= tol * max(r["se"], 1e-3), r
        if r.get("std.all") is not None:
            assert abs(row["std_all"] - r["std.all"]) <= tol, r
    names = {"chisq.scaling.factor": "scaling_factor"}
    for theirs, value in ref["fit"].items():
        if value is None:
            continue
        name = names.get(theirs, theirs.replace("chisq.scaled", "chisq_scaled"))
        name = name.replace(".", "_")
        if name not in fit.fit:  # no scaled test with clusters
            assert case == "path_cluster" or fit.fit["df"] == 0
            continue
        got = fit.fit[name]
        # chi-squared near zero in the saturated models
        assert abs(got - value) <= 1e-7 * max(1.0, abs(value)), (theirs, got, value)


def _stata_key(name):
    """``(group, lhs, op, rhs)`` of a Stata sem coefficient."""
    group = 1
    m = re.search(r"(\d)(?:bn)?\.g", name)
    if m:
        group = int(m.group(1))
        name = re.sub(r"#?\d(?:bn)?\.g#?", "", name)
    name = name.replace("c.", "")
    name = name.replace("F1", "f1").replace("F2", "f2")
    for pattern, op in ((r"/var\((?:e\.)?(\w+)\)", "~~"), (r"/mean\((\w+)\)", "~1")):
        m = re.fullmatch(pattern, name)
        if m:
            return _key(group, m.group(1), op, m.group(1) if op == "~~" else "")
    m = re.fullmatch(r"/cov\((\w+),(\w+)\)", name)
    if m:
        return _key(group, m.group(1), "~~", m.group(2))
    y, _, x = name.partition(":")
    if x in ("", "_cons"):
        return (group, y, "", "~1")
    if x.startswith("f"):
        return (group, x, y, "=~")
    return (group, y, x, "~")


STATA_CASES = {
    "scalar": (CFA, {**G, "group_equal": LI, "se": "oim"}),
    "configural": (CFA, {**G, "se": "oim"}),
    "metric": (CFA, {**G, "group_equal": "loadings", "se": "oim"}),
    "path_pw": (PATH + "\n a1 ~ 1", {"weights": "w"}),
    "path_robust": (PATH + "\n a1 ~ 1", {"se": "sandwich"}),
    "path_cluster": (PATH, {"cluster": "psu"}),
    "path_group_pw": (PATH, {**G, "weights": "w", "group_equal": "regressions"}),
    "cfa_pw": (CFA + "\n a1 ~ 1", {"weights": "w"}),
    "scalar_pw": (CFA, {**G, "weights": "w", "group_equal": LI}),
}


@pytest.mark.parametrize("case", sorted(STATA_CASES))
def test_matches_stata_sem(data, case):
    model, options = STATA_CASES[case]
    ref = STATA[case]
    fit = sp.path_analysis(model, data, rmsea_divisor="n-1", **options)
    table = fit.params
    if "group" not in table:
        table = table.assign(group=1)
    ours = {
        _key(r["group"], r["lhs"], r["op"], r["rhs"]): r for _, r in table.iterrows()
    }
    n = ref["N"]
    # vce(robust) has the factor N / (N - 1); clusters the same as here
    factor = np.sqrt(n / (n - 1)) if fit.se == "sandwich" else 1.0
    if "cluster" in options:
        factor = 1.0
    checked = 0
    for name, b, v in zip(ref["names"], ref["b"], ref["v"]):
        row = ours[_stata_key(name)]
        if v == 0:
            assert row["est"] == b
            continue
        se = np.sqrt(v)
        assert abs(row["est"] - b) <= 1e-6 * se, name
        assert abs(row["se"] * factor / se - 1) <= 1e-6, name
        checked += 1
    assert checked >= 7
    for theirs, name in {
        "chi2_ms": "chisq",
        "df_ms": "df",
        "rmsea": "rmsea",
        "cfi": "cfi",
        "tli": "tli",
        "chi2_bs": "baseline_chisq",
        "df_bs": "baseline_df",
    }.items():
        if theirs in ref:
            assert fit.fit[name] == pytest.approx(ref[theirs], abs=1e-6, rel=1e-8)


def test_invariance_test_is_the_difference_of_chi_squares(data):
    """Equal loadings and intercepts hold in the simulated data."""
    free = sp.path_analysis(CFA, data, group="g").fit
    tied = sp.path_analysis(CFA, data, group="g", group_equal=LI).fit
    stat, df = tied["chisq"] - free["chisq"], tied["df"] - free["df"]
    ref = LAVAAN["cases"]
    want = ref["scalar"]["fit"]["chisq"] - ref["configural"]["fit"]["chisq"]
    assert df == 16 and stat == pytest.approx(want, abs=1e-6)
