"""``sp.stata`` on ppmlhdfe options, ``bacondecomp`` with controls,
``did_multiplegt (mode)``, ``did_multiplegt_stat`` and ``estat`` after
``jwdid`` against Stata 18.

Every line of ``translator_2027_Stata.csv`` was run in Stata by
``_generate_translator_2027_Stata.do``; here the same line goes through the
translator, and the numbers of the resulting ``sp`` call are compared.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
FILES = {
    "ppml": "translator_2027_ppml.csv",
    "bacon": "bacon_controls.csv",
    "dyn": "multiplegt_dyn_panel.csv",
    "jwdid": "multiplegt_dyn_panel.csv",
    "dcdh_stat_dr": "dcdh_stat_dr.csv",
    "did_multiplegt_stat_panel": "did_multiplegt_stat_panel.csv",
}


def _reference():
    out = defaultdict(dict)
    with open(HERE / "translator_2027_Stata.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            out[row["data"], row["line"].strip()][row["term"]] = float(row["value"])
    return dict(out)


REF = _reference()


def _lines(*data):
    return [pytest.param(d, ln, id=f"{d}: {ln}") for d, ln in REF if d in data]


def _run(data, line, before=""):
    frame = pd.read_csv(HERE / FILES[data])
    out = sp.stata(before + line, data=frame)
    return out


@pytest.mark.parametrize("data, line", _lines("ppml"))
def test_ppmlhdfe_options(data, line):
    ref = REF[data, line]
    res = _run(data, line)
    assert res.data_info["nobs"] == ref["N"]
    for v in ("x1", "d"):
        assert res.params[v] == pytest.approx(ref[f"b_{v}"], rel=1e-6)
        assert res.std_errors[v] == pytest.approx(ref[f"se_{v}"], rel=1e-6)


@pytest.mark.parametrize("data, line", _lines("bacon"))
def test_bacondecomp_with_controls(data, line):
    ref = REF[data, line]
    res = _run(data, line, before="xtset id t\n")
    assert res["beta_twfe"] == pytest.approx(ref["b"], rel=1e-6)
    assert res["omega"] == pytest.approx(ref["weight_Within"], rel=1e-6)
    assert res["beta_within"] == pytest.approx(ref["beta_Within"], rel=1e-6)
    table = res["decomposition"]
    always = table["type"].eq("Treated vs Untreated") & table["treated"].eq(
        table["treated"].min()
    )
    row = table["type"].map(
        {
            "Both Treated": "Timing_groups",
            "Later vs Always Treated": "Always_v_timing",
            "Treated vs Untreated": "Never_v_timing",
        }
    )
    row = row.mask(always, "Always_v_never")
    assert row.nunique() == 4
    for name, part in table.groupby(row):
        weight = part["weight"].sum()
        beta = (part["weight"] * part["estimate"]).sum() / weight
        # the command's weights leave room for its Within row
        stata = ref[f"weight_{name}"]
        assert (1 - res["omega"]) * weight == pytest.approx(stata, rel=1e-6)
        assert beta == pytest.approx(ref[f"beta_{name}"], rel=1e-6)


@pytest.mark.parametrize("data, line", _lines("dyn"))
def test_did_multiplegt_modes(data, line):
    ref = REF[data, line]
    res = _run(data, line)
    study = res.model_info["event_study"]
    if "(dyn)" in line:
        study = study.set_index("relative_time")
        assert res.estimate == pytest.approx(ref["average"], rel=1e-6)
        assert res.se == pytest.approx(ref["se_average"], rel=1e-6)
        for k in (1, 2, 3):
            assert study.att[k - 1] == pytest.approx(ref[f"effect_{k}"], rel=1e-6)
            assert study.se[k - 1] == pytest.approx(ref[f"se_effect_{k}"], rel=1e-6)
        return
    # (old): bootstrap standard errors, so only the estimates are compared
    assert res.estimate == pytest.approx(ref["effect_0"], rel=1e-6)
    if "robust_dynamic" in line:
        average = res.model_info["effect_average"]["estimate"]
        assert average == pytest.approx(ref["average"], rel=1e-6)
        steps = res.model_info["dynamic"]
        effects = {h["horizon"]: h["estimate"] for h in steps}
        for k in (0, 1, 2):
            assert effects[k] == pytest.approx(ref[f"effect_{k}"], rel=1e-6)


@pytest.mark.parametrize(
    "data, line", _lines("dcdh_stat_dr", "did_multiplegt_stat_panel")
)
@pytest.mark.filterwarnings("ignore:did_multiplegt_stat")
def test_did_multiplegt_stat(data, line):
    ref = REF[data, line]
    table = _run(data, line).detail
    exact = "exact_match" in line
    seen = set()
    for (stat, lag), part in table.groupby(["estimator", "placebo"]):
        name = f"Placebo_{lag}_{stat}" if lag else stat
        seen.add(name)
        pooled = part[part.level == "aggregate"].iloc[0]
        by_period = part[part.level == "period"]
        assert pooled.n_switchers == ref[f"switchers_{name}"]
        if stat == "WAS" or exact:
            assert pooled.estimate == pytest.approx(ref[f"b_{name}"], rel=1e-6)
            assert pooled.se == pytest.approx(ref[f"se_{name}"], rel=1e-6)
            continue
        # without exact_match the command divides the sum of the slopes of a
        # period by its switchers and stayers (the note of the translation);
        # noextrapolation pools the periods by that share too
        used = by_period.n_switchers + by_period.n_stayers
        weight = by_period.n_switchers / (used if "noextra" in line else 1)
        theirs = by_period.estimate * by_period.n_switchers / used * weight
        theirs = theirs.sum() / weight.sum()
        assert theirs == pytest.approx(ref[f"b_{name}"], rel=1e-6)
    assert seen == {k[2:] for k in ref if k.startswith("b_")}


@pytest.mark.parametrize("data, line", _lines("jwdid"))
def test_estat_after_jwdid(data, line):
    ref = REF[data, line]
    fit, aggregate = line.split(" | ")
    frame = pd.read_csv(HERE / FILES[data])
    first = frame[frame.d == 1].groupby("id").t.min()
    frame["g"] = frame["id"].map(first).fillna(0)
    frame["yc"] = np.floor(np.exp(frame.y / 3) + 0.5)
    res = sp.stata(f"{fit}\n{aggregate}", data=frame)
    if "simple" in line:
        got = [(res.estimate, res.se)]
    else:
        got = list(zip(res.detail["att"], res.detail["se"]))
    # Stata's number 6 is the omitted period -1
    at = sorted(int(k[2:]) for k in ref if k.startswith("b_"))
    assert len(got) == len(at)
    for (att, se), i in zip(got, at):
        assert att == pytest.approx(ref[f"b_{i}"], rel=1e-6)
        assert se == pytest.approx(ref[f"se_{i}"], rel=1e-6)
    if "pre_chi2" in ref:
        joint = res.pretrend_test()
        assert joint["statistic"] == pytest.approx(ref["pre_chi2"], rel=1e-6)
        assert joint["pvalue"] == pytest.approx(ref["pre_p"], rel=1e-6)


def test_the_reference_has_every_command():
    lines = [line for _, line in REF]
    assert len(lines) == 40
    assert sum("pre_chi2" in ref for ref in REF.values()) == 3
    assert sum(ln.startswith("ppmlhdfe") for ln in lines) == 15


def _refused(line, *words):
    out = sp.from_stata(line)
    assert out.get("python_code") is None
    for word in words:
        assert word in out["error"]


def test_what_stays_refused():
    _refused("did_multiplegt_stat y g t d z", "instrument")
    _refused("did_multiplegt (stat) y g t d, estimator(iv-was)", "iv-was")
    _refused("did_multiplegt (ever) y g t d", "(dyn)", "(old)")
    # Stata: "only one of offset() or exposure() can be specified"
    _refused("ppmlhdfe y x, a(id) offset(a) exposure(b)", "offset", "exposure")
    _refused("bacondecomp y d i.x", "C(x)")


@pytest.mark.parametrize(
    "line, lost",
    [
        ("ppmlhdfe y x, a(id) sep(fe)", "separation"),
        ("ppmlhdfe y x, a(id) relu_tol(1e-3)", "relu_tol"),
        ("did_multiplegt_stat y g t d, controls(x)", "controls"),
        ("did_multiplegt_stat y g t d, estimation_method(ra)", "estimation_method"),
        ("did_multiplegt (stat) y g t d, cluster(s)", "cluster"),
    ],
)
def test_what_is_reported_as_left_out(line, lost):
    out = sp.from_stata(line)
    assert out["python_code"]
    assert out["complete"] is False
    assert lost in out["untranslated_options"]


def test_the_sum_of_the_effects_is_not_saved():
    out = sp.from_stata("ppmlhdfe y x, a(id) d(total)")
    assert out["complete"] is True
    assert any("(total) is not created" in n for n in out["notes"])


def test_a_script_from_before_the_modes():
    old = sp.from_stata("did_multiplegt y g t d, breps(20) cluster(g)")
    new = sp.from_stata("did_multiplegt (old) y g t d, breps(20) cluster(g)")
    assert old["python_code"] == new["python_code"]
    assert any("before its modes" in n for n in old["notes"])
