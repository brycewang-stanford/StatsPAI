"""``dep_var_labels`` must reach the Word and Excel exports.

``sp.regtable(..., dep_var_labels=[...])`` printed the dependent-variable row
in text, LaTeX and HTML (directly below the model labels, one label per model
column, in italics) but ``to_word`` / ``to_excel`` / ``save('.docx')`` /
``save('.xlsx')`` built their grid from ``to_dataframe()`` alone and dropped
it, as did ``Collection.to_docx`` / ``to_xlsx`` and ``PaperTables``. These
tests open the produced files and check that the row is there, in the same
place as in LaTeX, and that a label list of the wrong length fails the same
way whatever the output format.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.output.paper_tables import PaperTables
from statspai.output.regression_table import RegtableResult

docx = pytest.importorskip("docx")
openpyxl = pytest.importorskip("openpyxl")

DEP_VARS = ["Log wage", "Hours", "Hours"]
SPANNERS = [("OLS", 1), ("IV", 2)]


@pytest.fixture(scope="module")
def models():
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame({"z": rng.normal(size=n), "w": rng.normal(size=n)})
    df["d"] = 0.8 * df["z"] + rng.normal(size=n)
    df["y"] = 1.0 + 0.5 * df["d"] + rng.normal(size=n)
    df["h"] = 2.0 - 0.3 * df["d"] + 0.2 * df["w"] + rng.normal(size=n)
    m1 = sp.regress("y ~ d", data=df)
    m2 = sp.ivreg("h ~ (d ~ z)", data=df)
    m3 = sp.ivreg("h ~ (d ~ z) + w", data=df)
    return m1, m2, m3


def _docx_rows(path) -> list:
    table = docx.Document(str(path)).tables[0]
    return [[c.text for c in row.cells] for row in table.rows]


def _has_bottom_rule(cell) -> bool:
    from docx.oxml.ns import qn

    borders = cell._tc.tcPr.find(qn("w:tcBorders"))
    bottom = borders.find(qn("w:bottom"))
    return bottom is not None and bottom.get(qn("w:val")) == "single"


def _xlsx_rows(path) -> list:
    ws = openpyxl.load_workbook(str(path)).active
    return [list(r) for r in ws.iter_rows(values_only=True)]


# ── Word ────────────────────────────────────────────────────────────────


def test_word_dep_var_row_below_model_labels(models, tmp_path):
    tab = sp.regtable(
        *models, model_labels=["(1)", "(2)", "(3)"], dep_var_labels=DEP_VARS
    )
    out = tmp_path / "t.docx"
    tab.save(str(out))
    rows = _docx_rows(out)
    assert rows[0] == ["", "(1)", "(2)", "(3)"]
    assert rows[1] == [""] + DEP_VARS
    # body starts right after the dep-var row
    first_var = tab.to_dataframe().index[0]
    assert rows[2][0] == first_var
    # italic, not bold (the \textit of to_latex); the mid rule sits under it
    table = docx.Document(str(out)).tables[0]
    runs = [r for p in table.rows[1].cells[1].paragraphs for r in p.runs]
    assert runs and all(r.font.italic and not r.font.bold for r in runs)
    assert all(_has_bottom_rule(c) for c in table.rows[1].cells)
    assert not any(_has_bottom_rule(c) for c in table.rows[0].cells)


def test_word_dep_var_row_with_column_spanners(models, tmp_path):
    tab = sp.regtable(*models, dep_var_labels=DEP_VARS, column_spanners=SPANNERS)
    out = tmp_path / "t.docx"
    tab.to_word(str(out))
    rows = _docx_rows(out)
    # spanner row (IV merged over two columns), model labels, dep-var row
    assert rows[0] == ["", "OLS", "IV", "IV"]
    assert rows[1] == ["", "(1)", "(2)", "(3)"]
    assert rows[2] == [""] + DEP_VARS
    table = docx.Document(str(out)).tables[0]
    assert table.rows[0].cells[2]._tc is table.rows[0].cells[3]._tc  # merged


def test_word_without_dep_var_labels_has_no_extra_row(models, tmp_path):
    tab = sp.regtable(*models)
    out = tmp_path / "t.docx"
    tab.to_word(str(out))
    rows = _docx_rows(out)
    assert rows[0] == ["", "(1)", "(2)", "(3)"]
    assert rows[1][0] == tab.to_dataframe().index[0]
    assert len(rows) == len(tab.to_dataframe()) + 1


# ── Excel ───────────────────────────────────────────────────────────────


def test_excel_dep_var_row_matches_latex_position(models, tmp_path):
    tab = sp.regtable(
        *models, dep_var_labels=DEP_VARS, column_spanners=SPANNERS, title="Main results"
    )
    out = tmp_path / "t.xlsx"
    tab.save(str(out))
    rows = _xlsx_rows(out)
    assert rows[0][0] == "Main results"
    assert rows[1] == [None, "OLS", "IV", None]
    assert rows[2] == [None, "(1)", "(2)", "(3)"]
    assert rows[3] == [None] + DEP_VARS
    assert rows[4][0] == tab.to_dataframe().index[0]

    ws = openpyxl.load_workbook(str(out)).active
    assert "C2:D2" in {str(r) for r in ws.merged_cells.ranges}
    for col in "BCD":
        cell = ws[f"{col}4"]
        assert cell.font.italic and not cell.font.bold
        assert cell.border.bottom.style == "thin"  # mid rule under the row
    assert ws["B3"].border.bottom.style is None

    # LaTeX puts the same row in the same place: after the model labels
    tex = tab.to_latex().splitlines()
    i_hdr = next(i for i, ln in enumerate(tex) if "(1) & (2) & (3)" in ln)
    assert all(dv in tex[i_hdr + 1] for dv in DEP_VARS)


def test_excel_without_dep_var_labels_has_no_extra_row(models, tmp_path):
    tab = sp.regtable(*models)
    out = tmp_path / "t.xlsx"
    tab.to_excel(str(out))
    rows = _xlsx_rows(out)
    assert rows[0] == [None, "(1)", "(2)", "(3)"]
    assert rows[1][0] == tab.to_dataframe().index[0]


# ── multi-table writers that take regtable kwargs ───────────────────────


def test_collection_word_and_excel_keep_dep_var_row(models, tmp_path):
    coll = sp.collect("Paper")
    coll.add_regression(*models, title="Table 2", dep_var_labels=DEP_VARS)
    coll.to_docx(str(tmp_path / "c.docx"))
    rows = _docx_rows(tmp_path / "c.docx")
    assert rows[0] == ["", "(1)", "(2)", "(3)"]
    assert rows[1] == [""] + DEP_VARS

    coll.to_xlsx(str(tmp_path / "c.xlsx"))
    wb = openpyxl.load_workbook(str(tmp_path / "c.xlsx"))
    sheet = [list(r) for r in wb.worksheets[-1].iter_rows(values_only=True)]
    assert sheet[0][0] == "Table 2"
    assert sheet[1] == [None, "(1)", "(2)", "(3)"]
    assert sheet[2] == [None] + DEP_VARS


def test_paper_tables_word_and_excel_keep_dep_var_row(models, tmp_path):
    rt = sp.regtable(*models, dep_var_labels=DEP_VARS)
    pt = PaperTables(main=rt)
    pt.to_docx(str(tmp_path / "p.docx"))
    rows = _docx_rows(tmp_path / "p.docx")
    assert rows[1] == [""] + DEP_VARS

    pt.to_xlsx(str(tmp_path / "p.xlsx"))
    sheet = _xlsx_rows(tmp_path / "p.xlsx")
    assert sheet[1] == [None] + DEP_VARS


# ── wrong length: loud, and the same for every format ──────────────────


def test_too_few_dep_var_labels_raises(models):
    with pytest.raises(MethodIncompatibility, match="dep_var_labels has 2 entries"):
        sp.regtable(*models, dep_var_labels=DEP_VARS[:2])


def test_too_few_dep_var_labels_from_dict_raises(models):
    payload = sp.regtable(*models, dep_var_labels=DEP_VARS).to_dict()
    payload["dep_var_labels"] = DEP_VARS[:2]
    with pytest.raises(MethodIncompatibility, match="there are 3 models"):
        RegtableResult.from_dict(payload)
