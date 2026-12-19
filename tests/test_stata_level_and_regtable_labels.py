"""Loud failures found in the 2026-12-18 GEO page check.

1. ``sp.stata("regress ..., level(90)")`` returned 95% intervals in
   silence: sp.regress takes no ``alpha``, so the level only became a note.
   The bounds below are Stata 18 MP ``r(table)`` rows ``ll`` / ``ul`` on
   ``b6_mle_auto.csv`` (= ``sysuse auto``), run 2026-12-18 with::

       import delimited using b6_mle_auto.csv, clear asdouble
       regress price mpg weight, level(90)
       ivregress 2sls price weight (mpg = displacement), level(80)
       jackknife, level(90): regress price mpg weight

2. ``sp.regtable(dep_var_labels=...)`` showed the labels in text / LaTeX /
   HTML but dropped them from the .docx and .xlsx exports.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.agent._translation._stata_run import _apply_report_level

_AUTO = pd.read_csv(
    Path(__file__).parent / "reference_parity" / "_fixtures" / "b6_mle_auto.csv"
)
_TERMS = ["mpg", "weight", "Intercept"]

# Stata 18 r(table) ll / ul, in the order mpg, weight, _cons
_REGRESS_90 = (
    [-193.099845605346, 0.677679152014017, -4048.77296431612],
    [94.075404272634, 2.81543916467749, 7940.91030024591],
)
_IVREGRESS_80 = (
    [-1606.19017756396, -7.61993956448623, -94549.3836449322],
    [2396.62493422363, 16.4575396339665, 63360.9980230362],
)
_JACKKNIFE_90 = (
    [-223.852121285674, 0.34273015301666, -5682.78781238383],
    [124.827679952962, 3.15038816367485, 9574.92514831362],
)


def _assert_bounds(result, expected):
    ci = result.conf_int().loc[_TERMS]
    lower, upper = expected
    # relative 1e-6: the project's cross-language parity bar
    np.testing.assert_allclose(ci.iloc[:, 0].to_numpy(), lower, rtol=1e-6)
    np.testing.assert_allclose(ci.iloc[:, 1].to_numpy(), upper, rtol=1e-6)


def test_regress_level_matches_stata():
    r = sp.stata("regress price mpg weight, level(90)", data=_AUTO)
    assert r.alpha == pytest.approx(0.1)
    _assert_bounds(r, _REGRESS_90)
    # the cached bounds and the summary follow the level too
    np.testing.assert_allclose(
        r.conf_int_lower.loc[_TERMS].to_numpy(), _REGRESS_90[0], rtol=1e-6
    )
    assert "[0.050" in r.summary()


def test_ivregress_level_matches_stata():
    r = sp.stata(
        "ivregress 2sls price weight (mpg = displacement), level(80)", data=_AUTO
    )
    _assert_bounds(r, _IVREGRESS_80)


@pytest.mark.parametrize(
    "line",
    [
        "jackknife, level(90): regress price mpg weight",
        "jackknife: regress price mpg weight, level(90)",
        "regress price mpg weight, vce(jackknife) level(90)",
    ],
)
def test_jackknife_level_matches_stata(line):
    _assert_bounds(sp.stata(line, data=_AUTO), _JACKKNIFE_90)


def test_bootstrap_level_sets_normal_critical_value():
    # Stata's bootstrap table is b -/+ z(1 - alpha/2) * se; the draws differ
    # from Stata's, the critical value must not
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.stata(
            "regress price mpg weight, vce(bootstrap, reps(30) seed(1)) level(90)",
            data=_AUTO,
        )
    ci = r.conf_int()
    crit = ((ci.iloc[:, 1] - r.params) / r.std_errors).to_numpy()
    np.testing.assert_allclose(crit, stats.norm.ppf(0.95), rtol=1e-12)


def test_default_level_unchanged():
    r = sp.stata("regress price mpg weight", data=_AUTO)
    ref = sp.regress("price ~ mpg + weight", data=_AUTO).conf_int()
    np.testing.assert_allclose(r.conf_int().to_numpy(), ref.to_numpy(), rtol=1e-12)


def test_from_stata_records_level_it_cannot_pass():
    out = sp.from_stata("regress y x, level(90)")
    assert out["report_alpha"] == pytest.approx(0.1)
    # a function that takes alpha gets it as an argument instead
    logit = sp.from_stata("logit y x, level(90)")
    assert logit["arguments"]["alpha"] == pytest.approx(0.1)
    assert "report_alpha" not in logit


def test_result_without_rescalable_intervals_warns():
    class Fixed:
        alpha = 0.05

        def __init__(self):
            self.diagnostics = {}

    fit = Fixed()
    with pytest.warns(UserWarning, match=r"level\(90\).*95%"):
        _apply_report_level(fit, 0.1, "somecmd y x, level(90)")
    assert "level_not_applied" in fit.diagnostics
    assert fit.alpha == 0.05


# ---------------------------------------------------------------------------
# regtable dep_var_labels in Word / Excel
# ---------------------------------------------------------------------------


def _table(**kw):
    m1 = sp.regress("price ~ mpg", data=_AUTO)
    m2 = sp.regress("weight ~ mpg", data=_AUTO)
    return sp.regtable(m1, m2, dep_var_labels=["Price", "Weight"], **kw)


@pytest.mark.parametrize("spanners", [None, [("Main", 2)]])
def test_dep_var_labels_in_docx(tmp_path, spanners):
    docx = pytest.importorskip("docx")
    kw = {"column_spanners": spanners} if spanners else {}
    path = tmp_path / "t.docx"
    _table(**kw).save(str(path))
    rows = [[c.text for c in r.cells] for r in docx.Document(str(path)).tables[0].rows]
    head = 1 if spanners else 0
    assert rows[head] == ["", "(1)", "(2)"]
    assert rows[head + 1] == ["", "Price", "Weight"]
    assert rows[head + 2][0] == "mpg" or rows[head + 2][0] == "Intercept"


@pytest.mark.parametrize("spanners", [None, [("Main", 2)]])
def test_dep_var_labels_in_xlsx(tmp_path, spanners):
    openpyxl = pytest.importorskip("openpyxl")
    kw = {"column_spanners": spanners} if spanners else {}
    path = tmp_path / "t.xlsx"
    _table(**kw).save(str(path))
    ws = openpyxl.load_workbook(str(path)).active
    rows = [[c.value for c in r] for r in ws.iter_rows(max_row=4)]
    head = 1 if spanners else 0
    assert rows[head][1:] == ["(1)", "(2)"]
    assert rows[head + 1][1:] == ["Price", "Weight"]


def test_no_dep_var_row_without_labels(tmp_path):
    docx = pytest.importorskip("docx")
    m1 = sp.regress("price ~ mpg", data=_AUTO)
    path = tmp_path / "t.docx"
    sp.regtable(m1).save(str(path))
    rows = [[c.text for c in r.cells] for r in docx.Document(str(path)).tables[0].rows]
    assert rows[0] == ["", "(1)"]
    assert rows[1][0] != ""


def test_save_tex_booktabs(tmp_path):
    table = _table()
    plain, ruled = tmp_path / "plain.tex", tmp_path / "ruled.tex"
    table.save(str(plain))
    table.save(str(ruled), booktabs=True)
    assert plain.read_text(encoding="utf-8") == table.to_latex()
    assert ruled.read_text(encoding="utf-8") == table.to_latex(booktabs=True)
    assert "\\toprule" in ruled.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="booktabs"):
        table.save(str(tmp_path / "t.docx"), booktabs=True)
