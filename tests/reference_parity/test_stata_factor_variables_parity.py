"""Factor variables in ``sp.stata`` against Stata 18, coefficient by coefficient.

Reference: ``_fixtures/_generate_stata_factor.do``. The commands cover what a
model formula spells differently from Stata: ``i.g`` omits its base level
without a constant too, one ``ibn.g`` gives ``g`` all its levels, ``ibn.g``
next to a constant loses the last one, a missing ``u`` leaves the sample of
``1.u``, and a product or a factor reaches estimators that take their
covariates as a list of columns.
"""

import csv
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._stata_run import StataSession

FIXTURES = Path(__file__).parent / "_fixtures"

SETUP = {
    "newey": "tsset tt",
    "xtreg": "xtset id",
    "streg": "stset t, failure(event)",
}
#: The ancillary parameters: not part of what is compared here.
ANCILLARY = re.compile(r"/|^ln_p|lnalpha|sigma|athrho|var\(", re.I)


def _reference():
    cases = {}
    path = FIXTURES / "stata_factor_Stata.csv"
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="|"):
            cases.setdefault(row["command"], []).append(row)
    return cases


CASES = _reference()


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIXTURES / "noconst_data.csv")
    row = np.arange(1, len(d) + 1)
    return d.assign(
        u=d["g"].where(row % 9 != 0),
        z1=d["x1"] ** 2 + d["yc"] / 3,
        tr=(d["y"] > d["x2"]).astype(int),
        sel=(d["x1"] + 1.5 * np.sin(row) > -0.5).astype(int),
        ys=(d["y"] + np.sin(row)).where(d["x1"] + 1.5 * np.sin(row) > -0.5),
        tt=row,
    )


def _key(name):
    """One spelling for a term: a set of ``level.variable`` pieces."""
    name = re.sub(r"_I(\w+?)_(\d+)$", r"\2.\1", name)
    name = re.sub(r"I\(1 \* \((\w+) == (\d+)\) \+ 0 \* \w+\)", r"\2.\1", name)
    name = re.sub(r"C\((\w+)[^)]*\)*\[(?:T\.)?(\d+)(?:\.0)?\]", r"\2.\1", name)
    name = name.replace("Intercept", "_cons").replace("c.", "").replace("bn.", ".")
    return frozenset(re.split(r"[:#]", name))


@pytest.mark.parametrize("command", list(CASES))
def test_factor_variables_match_stata(command, data):
    rows = CASES[command]
    lines = [SETUP[w] for w in [command.split()[0]] if w in SETUP] + [command]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stata("\n".join(lines), data=data)
    if command.startswith("teffects"):
        ate = rows[0]
        assert ate["term"].startswith("ATE:")
        np.testing.assert_allclose(fit.estimate, float(ate["b"]), rtol=1e-6)
        np.testing.assert_allclose(fit.se, float(ate["se"]), rtol=1e-6)
        return
    ours = {}
    for name in fit.params.index:
        equation, _, term = str(name).rpartition("select:")
        ours[(bool(equation or str(name).startswith("select:")), _key(term))] = name
    seen = 0
    for row in rows:
        equation, _, term = row["term"].rpartition(":")
        if ANCILLARY.search(row["term"]) or re.search(r"\d+o\.|^o\.|b\.", term):
            continue
        if float(row["b"]) == 0 and float(row["se"]) == 0:  # omitted by Stata
            continue
        name = ours[(equation == "sel", _key(term))]
        np.testing.assert_allclose(fit.params[name], float(row["b"]), rtol=1e-6)
        np.testing.assert_allclose(fit.std_errors[name], float(row["se"]), rtol=1e-6)
        seen += 1
    assert seen > 0


def test_stored_coefficients_answer_to_the_names_of_stata(data):
    session = StataSession(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for command, term in [
            ("regress y i.g x1, nocons", "3.g"),
            ("regress y ibn.g x1", "1.g"),
            ("regress y 1.u x1", "1.u"),
        ]:
            session.run(command)
            row = [
                r for r in CASES[command] if _key(r["term"].split(":")[-1]) == {term}
            ]
            b = float(session.value(f"_b[{term}]"))
            np.testing.assert_allclose(b, float(row[0]["b"]), rtol=1e-8)


def test_from_stata_alone_says_what_the_formula_cannot():
    out = sp.from_stata("regress y i.g x1, nocons")
    assert out["untranslated_options"] == ["noconstant"] and not out["complete"]
    assert sp.from_stata("regress y ibn.g x1, nocons")["complete"]
    assert sp.from_stata("logit y x1, nocons")["python_code"] == (
        "sp.logit('y ~ x1 - 1', data=df)"
    )
    for line in (
        "regress y i.g##i.h, nocons",
        "ivregress 2sls y x (d = i.g), nocons",
    ):
        out = sp.from_stata(line)
        assert not out["ok"] and "noconstant" in out["error"]


def test_teffects_aipw_reads_the_two_models_apart():
    # Stata: (y) (tr x1) gives 1.609669 and (y x1) (tr) 1.54884; one list for
    # both models gives 1.592089
    for line in ("(y) (tr x1)", "(y x1) (tr)", "(y x1) (tr x2)"):
        out = sp.from_stata("teffects aipw " + line)
        assert not out["ok"] and "different covariates" in out["error"]


def test_a_product_in_an_option_reaches_the_estimator(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built = sp.stata("psmatch2 tr c.x1##c.x2 i.g, outcome(y)", data=data)
        d = data.assign(p=data.x1 * data.x2, g2=data.g == 2, g3=data.g == 3)
        d = d.astype({"g2": float, "g3": float})
        by_hand = sp.stata("psmatch2 tr x1 x2 p g2 g3, outcome(y)", data=d)
    assert built.att == pytest.approx(by_hand.att, rel=1e-9)
