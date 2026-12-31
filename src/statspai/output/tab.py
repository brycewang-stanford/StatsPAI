"""
Cross-tabulation with statistical tests.

Equivalent to Stata's ``tab var1 var2, chi2 exact``. The chi-squared
statistic is Pearson's, without a continuity correction.
Exports to text, LaTeX, Excel, Word.
"""

from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .._deferred import stats


def tab(
    data: pd.DataFrame,
    row: str,
    col: Optional[str] = None,
    output: str = "text",
    test: bool = True,
    margins: bool = True,
    normalize: Optional[str] = None,
    title: Optional[str] = None,
    labels: bool = True,
    exact: bool = False,
) -> Union[str, pd.DataFrame]:
    """
    Cross-tabulation with chi-squared / Fisher's exact test.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    row : str
        Row variable.
    col : str, optional
        Column variable. If None, produces a one-way frequency table.
    output : str, default 'text'
        'text', 'dataframe', 'latex', or filepath (.xlsx/.docx). A one-way
        table returned as a DataFrame has numeric ``Percent`` and ``Cum.``
        columns in percent (``50.0``, as Stata's ``tabulate``); the other
        outputs print them as ``50.0%``.
    test : bool, default True
        Include chi-squared test (and Fisher's exact for 2x2).
    margins : bool, default True
        Show row/column totals (the ``Total`` row of a one-way table).
    normalize : str, optional
        'row', 'col', 'all', or None. Normalize to proportions.
    title : str, optional
        Table title.
    labels : bool, default True
        Show value labels (``data.attrs['_value_labels']``, as attached by
        ``sp.read_data`` on a .dta file or by ``sp.label_values``) in place
        of the codes, as Stata's ``tabulate`` does.  The categories stay in
        the order of the codes.  ``False`` is Stata's ``nolabel``.  Without
        value labels the table is the same either way.
    exact : bool, default False
        Also report Fisher's exact p-value for a table of any size, as
        Stata's ``tabulate, exact`` (a 2 x 2 table reports it always). It
        is stored as ``attrs['test']['fisher_pvalue']``; see
        :func:`statspai.fisher_test` for the full test.

        .. versionadded:: 1.48

    Returns
    -------
    str or pd.DataFrame
        With ``output='dataframe'`` a two-way table carries its tests in
        ``df.attrs["test"]``, a dict with ``n``, ``df``, ``chi2`` and
        ``pvalue`` (Pearson), ``chi2_lr`` and ``pvalue_lr`` (likelihood
        ratio), ``cramers_v``, ``gamma`` and ``gamma_ase``, ``taub`` and
        ``taub_ase`` (Stata's ``tabulate, all``), plus ``fisher_pvalue``
        with ``exact=True``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({
    ...     'treatment': rng.integers(0, 2, size=200),
    ...     'outcome': rng.integers(0, 2, size=200),
    ... })
    >>> txt = sp.tab(df, 'treatment', 'outcome')
    >>> isinstance(txt, str)
    True
    >>> ct = sp.tab(df, 'treatment', 'outcome', output='dataframe')
    >>> isinstance(ct, pd.DataFrame)
    True
    >>> _ = sp.tab(df, 'treatment')  # one-way frequency
    >>> sp.tab(df, 'treatment', 'outcome', output='crosstab.docx')  # doctest: +SKIP

    Value labels are used when the data carry them:

    >>> sp.label_values(df, 'treatment', {0: 'control', 1: 'treated'})
    >>> list(sp.tab(df, 'treatment', output='dataframe').index)
    ['control', 'treated', 'Total']
    """
    if labels:
        data = _with_value_labels(data, [row] if col is None else [row, col])
    if col is None:
        return _one_way_tab(data, row, output, title, margins)

    # Two-way cross-tabulation
    ct = pd.crosstab(
        data[row],
        data[col],
        margins=margins,
        margins_name="Total",
    )

    if normalize:
        norm_map = {"row": "index", "col": "columns", "all": "all"}
        ct_norm = pd.crosstab(
            data[row],
            data[col],
            normalize=norm_map.get(normalize, normalize),
            margins=margins,
            margins_name="Total",
        )
        # Format as percentages
        ct_display = ct_norm.map(lambda x: f"{x:.1%}")
    else:
        ct_display = ct

    # Statistical test
    test_result = None
    if test:
        # Use raw counts (no margins)
        test_result = association_tests(pd.crosstab(data[row], data[col]))
    if exact:
        from ..inference.fisher_test import fisher_test

        if test_result is None:
            test_result = association_tests(pd.crosstab(data[row], data[col]))
        test_result["fisher_pvalue"] = fisher_test(data, row, col).pvalue

    if title is None:
        title = f"Tabulation: {row} × {col}"

    if test_result is not None and isinstance(ct_display, pd.DataFrame):
        ct_display.attrs["test"] = dict(test_result)
    return _format_tab(ct_display, test_result, output, title)


def association_tests(counts: pd.DataFrame) -> dict:
    """Tests of independence on a two-way table of counts (no margins).

    ``chi2`` is Pearson's statistic without a continuity correction, as
    Stata's ``tabulate, chi2`` and R's ``chisq.test(correct = FALSE)``
    report it; ``chi2_lr`` the likelihood-ratio statistic; ``cramers_v``
    Cramer's V (signed for a 2 x 2 table, as in Stata). A 2 x 2 table also
    gets Fisher's exact p-value.
    """
    obs = np.asarray(counts, dtype=float)
    chi2, p_chi2, dof, expected = stats.chi2_contingency(obs, correction=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(obs > 0, obs * np.log(obs / expected), 0.0)
    chi2_lr = float(2.0 * terms.sum())
    n = float(obs.sum())
    k = min(obs.shape) - 1
    v = float(np.sqrt(chi2 / (n * k))) if n > 0 and k > 0 else float("nan")
    out = {
        "chi2": float(chi2),
        "pvalue": float(p_chi2),
        "df": int(dof),
        "chi2_lr": chi2_lr,
        "pvalue_lr": float(stats.chi2.sf(chi2_lr, dof)) if dof > 0 else float("nan"),
        "cramers_v": v,
        "n": n,
    }
    out.update(_ordinal_association(obs))
    if obs.shape == (2, 2):
        if obs[0, 0] * obs[1, 1] < obs[0, 1] * obs[1, 0]:
            out["cramers_v"] = -v
        out["fisher_pvalue"] = float(stats.fisher_exact(obs)[1])
        out["fisher_pvalue_1sided"] = float(
            min(
                stats.fisher_exact(obs, alternative="less")[1],
                stats.fisher_exact(obs, alternative="greater")[1],
            )
        )
    return out


def _ordinal_association(obs: np.ndarray) -> dict:
    """Goodman and Kruskal's gamma and Kendall's tau-b for a table whose
    rows and columns are ordered, each with its asymptotic standard error
    (the ones Stata's ``tabulate, gamma taub`` prints; they do not assume
    independence).

    With ``A[i, j]`` the count in cells concordant with cell ``(i, j)`` and
    ``D[i, j]`` the count in discordant ones, ``P = sum(n A)`` and
    ``Q = sum(n D)`` are twice the numbers of concordant and discordant
    pairs; gamma is ``(P - Q) / (P + Q)`` and tau-b divides ``P - Q`` by
    ``sqrt(Dr Dc)``, where ``Dr = n^2 - sum(row totals^2)`` and ``Dc``
    likewise for columns.
    """
    n = float(obs.sum())
    below = np.cumsum(np.cumsum(obs, axis=0), axis=1)
    above = np.cumsum(np.cumsum(obs[::-1, ::-1], axis=0), axis=1)[::-1, ::-1]
    left_up = np.cumsum(np.cumsum(obs[:, ::-1], axis=0), axis=1)[:, ::-1]
    right_down = np.cumsum(np.cumsum(obs[::-1, :], axis=0), axis=1)[::-1, :]

    def shifted(a: np.ndarray, di: int, dj: int) -> np.ndarray:
        out = np.zeros_like(a)
        rows = slice(1, None) if di > 0 else slice(None, -1)
        cols = slice(1, None) if dj > 0 else slice(None, -1)
        src_rows = slice(None, -1) if di > 0 else slice(1, None)
        src_cols = slice(None, -1) if dj > 0 else slice(1, None)
        out[rows, cols] = a[src_rows, src_cols]
        return out

    conc = shifted(below, 1, 1) + shifted(above, -1, -1)
    disc = shifted(left_up, 1, -1) + shifted(right_down, -1, 1)
    p, q = float((obs * conc).sum()), float((obs * disc).sum())
    nan = float("nan")
    if p + q <= 0:
        return {"gamma": nan, "gamma_ase": nan, "taub": nan, "taub_ase": nan}
    gamma = (p - q) / (p + q)
    gamma_ase = 4.0 / (p + q) ** 2 * np.sqrt((obs * (q * conc - p * disc) ** 2).sum())
    row, col = obs.sum(axis=1), obs.sum(axis=0)
    d_r, d_c = n**2 - (row**2).sum(), n**2 - (col**2).sum()
    w = np.sqrt(d_r * d_c)
    if w <= 0:
        return {"gamma": gamma, "gamma_ase": float(gamma_ase), "taub": nan,
                "taub_ase": nan}  # fmt: skip
    taub = (p - q) / w
    v = row[:, None] * d_c + col[None, :] * d_r
    inner = (obs * (2 * w * (conc - disc) + taub * v) ** 2).sum()
    inner -= n**3 * taub**2 * (d_r + d_c) ** 2
    taub_ase = np.sqrt(max(inner, 0.0)) / w**2
    return {
        "gamma": float(gamma),
        "gamma_ase": float(gamma_ase),
        "taub": float(taub),
        "taub_ase": float(taub_ase),
    }


def _with_value_labels(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """``data`` with the value-labelled ``columns`` decoded, else ``data``."""
    from ..utils.labels import _decode_series

    value_labels = getattr(data, "attrs", {}).get("_value_labels") or {}
    todo = [
        c
        for c in dict.fromkeys(columns)
        if value_labels.get(c) and pd.api.types.is_numeric_dtype(data[c])
    ]
    if not todo:
        return data
    out = data[list(dict.fromkeys(columns))].copy()
    for c in todo:
        decoded = _decode_series(data[c], value_labels[c])
        # only the categories that occur, as a table of the codes would show
        out[c] = decoded.cat.remove_unused_categories()
    return out


def _one_way_tab(
    data: Any, var: str, output: str, title: Optional[str], margins: bool = True
) -> Any:
    """One-way frequency table (numeric percentages for a DataFrame)."""
    counts = data[var].value_counts().sort_index()
    pcts = data[var].value_counts(normalize=True).sort_index()
    if isinstance(counts.index, pd.CategoricalIndex):
        # plain labels, so that the Total row can be appended
        counts.index = counts.index.astype(object)
        pcts.index = pcts.index.astype(object)

    if output == "dataframe":
        df = pd.DataFrame(
            {"Freq": counts, "Percent": 100.0 * pcts, "Cum.": 100.0 * pcts.cumsum()}
        )
        if margins:
            df.loc["Total"] = [int(counts.sum()), 100.0, 100.0]
            df["Freq"] = df["Freq"].astype(int)
        return df
    df = pd.DataFrame(
        {
            "Freq": counts,
            "Percent": pcts.map(lambda x: f"{x:.1%}"),
            "Cum.": pcts.cumsum().map(lambda x: f"{x:.1%}"),
        }
    )
    if margins:
        df.loc["Total"] = [int(counts.sum()), "100.0%", "100.0%"]

    if title is None:
        title = f"Tabulation: {var}"

    return _format_tab(df, None, output, title)


def _format_tab(df: Any, test_result: Any, output: str, title: Optional[str]) -> Any:
    """Route to output format."""
    if output == "dataframe":
        return df

    if output.endswith(".xlsx"):
        _tab_to_excel(df, test_result, output, title)
        return f"Exported to: {output}"
    elif output.endswith(".docx"):
        _tab_to_word(df, test_result, output, title)
        return f"Exported to: {output}"
    elif output == "latex":
        return _tab_to_latex(df, test_result, title)

    # Default: text
    lines = []
    if title:
        lines.append(title)
    lines.append("=" * 60)
    lines.append(df.to_string())
    lines.append("=" * 60)

    if test_result:
        lines.append(
            f"  Pearson chi2({test_result['df']}) = "
            f"{test_result['chi2']:.4f}   Pr = {test_result['pvalue']:.4f}"
        )
        if "fisher_pvalue" in test_result:
            lines.append(
                f"  Fisher's exact                     "
                f"Pr = {test_result['fisher_pvalue']:.4f}"
            )

    return "\n".join(lines)


def _tab_to_latex(df: Any, test_result: Any, title: Optional[str]) -> str:
    latex = df.to_latex(caption=title)
    if test_result:
        latex += f"\n% chi2({test_result['df']}) = {test_result['chi2']:.4f}, p = {test_result['pvalue']:.4f}"
    return str(latex)


def _tab_to_excel(
    df: Any, test_result: Any, filename: str, title: Optional[str]
) -> Any:
    """Cross-tabulation -> book-tab xlsx.

    Layout follows the shared three-line convention. The chi-square /
    p-value test row is appended as an italic note below the table.
    """
    import openpyxl

    from ._excel_style import (
        apply_booktab_borders,
        apply_publication_sheet_defaults,
        autofit_columns,
        write_body,
        write_header,
        write_notes,
        write_title,
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Crosstab"

    n_cols = len(df.columns) + 1
    row = 1
    if title:
        row = write_title(ws, row, n_cols, title)

    header_top, header_bot = write_header(ws, row, df, index_label="")
    row = header_bot + 1
    body_top, body_bot = write_body(ws, row, df)

    apply_booktab_borders(
        ws,
        header_top_row=header_top,
        header_bot_row=header_bot,
        body_top_row=body_top,
        body_bot_row=body_bot,
        n_cols=n_cols,
    )

    notes = []
    if test_result:
        notes.append(
            f"chi2({test_result['df']}) = {test_result['chi2']:.4f}, "
            f"p = {test_result['pvalue']:.4f}"
        )
    next_row = body_bot + 1
    if notes:
        next_row = write_notes(ws, next_row, notes, n_cols=n_cols)

    autofit_columns(ws, n_cols)
    apply_publication_sheet_defaults(
        ws,
        header_top_row=header_top,
        header_bot_row=header_bot,
        final_row=max(next_row - 1, body_bot),
        n_cols=n_cols,
    )
    wb.save(filename)


def _tab_to_word(df: Any, test_result: Any, filename: str, title: Optional[str]) -> Any:
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Pt
    except ImportError:
        raise ImportError("python-docx required. Install: pip install python-docx")

    from ._aer_style import (
        add_word_notes_paragraph,
        apply_word_booktab_rules,
        apply_word_document_defaults,
        style_word_table_typography,
    )

    doc = Document()
    apply_word_document_defaults(doc)

    if title:
        p = doc.add_paragraph()
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(12)
        run.font.name = "Times New Roman"
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    n_rows = len(df) + 1
    n_cols = len(df.columns) + 1
    table = doc.add_table(rows=n_rows, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Header
    table.rows[0].cells[0].text = ""
    for j, col in enumerate(df.columns, 1):
        table.rows[0].cells[j].text = str(col)
    # Data
    for i, (idx, row) in enumerate(df.iterrows()):
        table.rows[i + 1].cells[0].text = str(idx)
        for j, val in enumerate(row, 1):
            table.rows[i + 1].cells[j].text = str(val)

    style_word_table_typography(
        table,
        header_rows=(0,),
        header_pt=10,
        body_pt=9,
        align_first_col="left",
        align_data_cols="center",
    )
    apply_word_booktab_rules(table, header_top_idx=0, header_bot_idx=0)

    if test_result:
        add_word_notes_paragraph(
            doc,
            f"Pearson chi2({test_result['df']}) = {test_result['chi2']:.4f}, "
            f"p = {test_result['pvalue']:.4f}",
        )

    doc.save(filename)
