"""``MeanComparisonResult`` and the ``mean_comparison()`` public API.

Extracted from ``regression_table.py`` (which had ballooned to 3,335
lines and held two unrelated result classes). This module is the single
home for two-group balance / mean-comparison tables; the regression
table renderer in ``regression_table.py`` no longer needs to keep this
~510-line block on its hot path.

The class is re-exported from ``regression_table`` for backwards
compatibility with code that did
``from statspai.output.regression_table import MeanComparisonResult``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._export_path import checks_export_path
from .._input_validation import require_choice
from .._result_serialize import attach_result_protocol
from ..exceptions import MethodIncompatibility
from ._format import AUTO
from ._format import fmt_val as _fmt_val
from ._format import format_stars as _format_stars
from ._format import latex_escape as _latex_escape
from ._format import resolve_digits
from .estimates import _html_escape

__all__ = ["MeanComparisonResult", "mean_comparison"]


@attach_result_protocol
class MeanComparisonResult:
    """Rich result object for balance / mean comparison tables.

    Returned by :func:`mean_comparison`. Holds per-variable group means,
    standard deviations, the mean difference, and the test ``p``-value, and
    renders to text, a :class:`pandas.DataFrame`, LaTeX, HTML, or Markdown.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> result = sp.mean_comparison(
    ...     df,
    ...     variables=["education", "experience", "log_wage"],
    ...     group="female",
    ... )
    >>> type(result).__name__
    'MeanComparisonResult'
    >>> table = result.to_dataframe()
    >>> bool("p-value" in table.columns)
    True
    """

    def __init__(
        self,
        data: pd.DataFrame,
        variables: List[str],
        group: str,
        group_labels: Tuple[str, str],
        test: str,
        fmt: str,
        title: str,
        weights: Optional[str],
        output: str = "text",
    ):
        self.variables = variables
        self.group = group
        self.group_labels = group_labels
        self.test = test
        self.fmt = fmt
        self.title = title
        self.weights = weights
        self._output = output

        # Compute all stats
        self._compute(data)

    def _compute(self, data: pd.DataFrame) -> None:
        g0_label, g1_label = self.group_labels
        mask0 = data[self.group] == 0
        mask1 = data[self.group] == 1

        # If not binary 0/1, use the two unique values
        unique_vals = sorted(data[self.group].dropna().unique())
        if len(unique_vals) == 2:
            mask0 = data[self.group] == unique_vals[0]
            mask1 = data[self.group] == unique_vals[1]

        d0 = data.loc[mask0]
        d1 = data.loc[mask1]
        self.n0 = len(d0)
        self.n1 = len(d1)

        rows: List[Dict[str, Any]] = []
        for var in self.variables:
            v0 = d0[var].dropna()
            v1 = d1[var].dropna()

            mean0, sd0 = v0.mean(), v0.std()
            mean1, sd1 = v1.mean(), v1.std()
            diff = mean1 - mean0

            # Test
            if self.test == "ranksum":
                try:
                    stat, pval = sp_stats.mannwhitneyu(v0, v1, alternative="two-sided")
                except Exception as exc:
                    from ..core._fallback import warn_fallback

                    warn_fallback(
                        f"rank-sum test for {var!r}",
                        exc,
                        "its p-value is reported as NaN",
                    )
                    pval = np.nan
            elif self.test == "chi2":
                try:
                    ct = pd.crosstab(data[self.group], data[var])
                    chi2, pval, _, _ = sp_stats.chi2_contingency(ct)
                except Exception as exc:
                    from ..core._fallback import warn_fallback

                    warn_fallback(
                        f"chi-squared test for {var!r}",
                        exc,
                        "its p-value is reported as NaN",
                    )
                    pval = np.nan
            else:
                # Default: Welch t-test
                try:
                    stat, pval = sp_stats.ttest_ind(v0, v1, equal_var=False)
                except Exception as exc:
                    from ..core._fallback import warn_fallback

                    warn_fallback(
                        f"Welch t test for {var!r}",
                        exc,
                        "its p-value is reported as NaN",
                    )
                    pval = np.nan

            stars = _format_stars(pval, (0.10, 0.05, 0.01))

            rows.append(
                {
                    "variable": var,
                    "mean0": mean0,
                    "sd0": sd0,
                    "mean1": mean1,
                    "sd1": sd1,
                    "diff": diff,
                    "pvalue": pval,
                    "stars": stars,
                }
            )

        self._rows = rows

    # ═══════════════════════════════════════════════════════════════════════
    # TEXT
    # ═══════════════════════════════════════════════════════════════════════

    def to_text(self) -> str:
        g0_label, g1_label = self.group_labels
        var_w = max(max(len(v) for v in self.variables), 10) + 2
        col_w = 16
        total_w = var_w + col_w * 4 + 2

        thick = "━" * total_w
        thin = "─" * total_w
        lines: List[str] = []

        lines.append(f"  {self.title}")
        lines.append(thick)

        # Header
        hdr = f"{'':>{var_w}}"
        hdr += f"{g0_label:>{col_w}}"
        hdr += f"{g1_label:>{col_w}}"
        hdr += f"{'Diff':>{col_w}}"
        hdr += f"{'p-value':>{col_w}}"
        lines.append(hdr)

        sub = f"{'':>{var_w}}"
        sub += f"{'Mean (SD)':>{col_w}}"
        sub += f"{'Mean (SD)':>{col_w}}"
        sub += " " * col_w
        sub += " " * col_w
        lines.append(sub)

        lines.append(thin)

        for row in self._rows:
            fmt_mean0 = _fmt_val(row["mean0"], self.fmt)
            fmt_sd0 = _fmt_val(row["sd0"], self.fmt)
            fmt_mean1 = _fmt_val(row["mean1"], self.fmt)
            fmt_sd1 = _fmt_val(row["sd1"], self.fmt)
            fmt_diff = (_fmt_val(row["diff"], self.fmt)) + row["stars"]
            fmt_pval = "%.3f" % row["pvalue"] if not np.isnan(row["pvalue"]) else ""

            col0 = f"{fmt_mean0} ({fmt_sd0})"
            col1 = f"{fmt_mean1} ({fmt_sd1})"

            line = f"{row['variable']:<{var_w}}"
            line += f"{col0:>{col_w}}"
            line += f"{col1:>{col_w}}"
            line += f"{fmt_diff:>{col_w}}"
            line += f"{fmt_pval:>{col_w}}"
            lines.append(line)

        lines.append(thin)
        lines.append(f"{'N':<{var_w}}{self.n0:>{col_w},}{self.n1:>{col_w},}")
        lines.append(thick)
        lines.append("* p<0.10, ** p<0.05, *** p<0.01")

        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # HTML
    # ═══════════════════════════════════════════════════════════════════════

    def to_html(self) -> str:
        g0_label, g1_label = self.group_labels
        lines: List[str] = []
        lines.append(
            '<table class="balance-table" style="border-collapse:collapse; '
            "font-family:'Times New Roman', serif; font-size:13px;\">"
        )
        lines.append(
            f'<caption style="font-weight:bold; font-size:14px; '
            f'margin-bottom:8px;">{_html_escape(self.title)}</caption>'
        )

        # Header
        lines.append("<thead>")
        lines.append("<tr>")
        for h in ["", g0_label, g1_label, "Diff", "p-value"]:
            border = "border-top:3px solid black; border-bottom:1px solid black; "
            align = "text-align:center;" if h else "text-align:left;"
            lines.append(
                f'<th style="{border}{align} padding:4px 10px;">{_html_escape(h)}</th>'
            )
        lines.append("</tr>")
        lines.append("<tr>")
        lines.append('<th style="text-align:left;"></th>')
        lines.append(
            '<th style="text-align:center; font-weight:normal; font-size:11px;">Mean '
            "(SD)</th>"
        )
        lines.append(
            '<th style="text-align:center; font-weight:normal; font-size:11px;">Mean '
            "(SD)</th>"
        )
        lines.append("<th></th><th></th>")
        lines.append("</tr>")
        lines.append("</thead>")
        lines.append("<tbody>")

        for row in self._rows:
            fmt_mean0 = _fmt_val(row["mean0"], self.fmt)
            fmt_sd0 = _fmt_val(row["sd0"], self.fmt)
            fmt_mean1 = _fmt_val(row["mean1"], self.fmt)
            fmt_sd1 = _fmt_val(row["sd1"], self.fmt)
            fmt_diff = (_fmt_val(row["diff"], self.fmt)) + row["stars"]
            fmt_pval = "%.3f" % row["pvalue"] if not np.isnan(row["pvalue"]) else ""

            lines.append("<tr>")
            lines.append(
                '<td style="text-align:left; padding:2px '
                f'10px;">{_html_escape(row["variable"])}</td>'
            )
            lines.append(
                f'<td style="text-align:center; padding:2px 10px;">{fmt_mean0} '
                f"({fmt_sd0})</td>"
            )
            lines.append(
                f'<td style="text-align:center; padding:2px 10px;">{fmt_mean1} '
                f"({fmt_sd1})</td>"
            )
            lines.append(
                f'<td style="text-align:center; padding:2px 10px;">{fmt_diff}</td>'
            )
            lines.append(
                f'<td style="text-align:center; padding:2px 10px;">{fmt_pval}</td>'
            )
            lines.append("</tr>")

        # N row
        lines.append(
            '<tr><td colspan="5" style="border-top:1px solid black; '
            'padding:0;"></td></tr>'
        )
        lines.append("<tr>")
        lines.append('<td style="text-align:left; padding:2px 10px;">N</td>')
        lines.append(
            f'<td style="text-align:center; padding:2px 10px;">{self.n0:,}</td>'
        )
        lines.append(
            f'<td style="text-align:center; padding:2px 10px;">{self.n1:,}</td>'
        )
        lines.append("<td></td><td></td>")
        lines.append("</tr>")
        lines.append(
            '<tr><td colspan="5" style="border-top:3px solid black; '
            'padding:0;"></td></tr>'
        )

        lines.append("</tbody>")
        lines.append("<tfoot>")
        lines.append(
            '<tr><td colspan="5" style="text-align:left; font-size:11px; padding:4px '
            '10px;">'
            "* p&lt;0.10, ** p&lt;0.05, *** p&lt;0.01</td></tr>"
        )
        lines.append("</tfoot>")
        lines.append("</table>")
        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # LaTeX
    # ═══════════════════════════════════════════════════════════════════════

    def to_latex(self) -> str:
        g0_label, g1_label = self.group_labels
        lines: List[str] = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append(f"\\caption{{{_latex_escape(self.title)}}}")
        lines.append("\\begin{tabular}{lcccc}")
        lines.append("\\hline\\hline")
        lines.append(
            f" & {_latex_escape(g0_label)} & {_latex_escape(g1_label)} "
            f"& Diff & p-value \\\\"
        )
        lines.append(" & Mean (SD) & Mean (SD) & & \\\\")
        lines.append("\\hline")

        for row in self._rows:
            fmt_mean0 = _fmt_val(row["mean0"], self.fmt)
            fmt_sd0 = _fmt_val(row["sd0"], self.fmt)
            fmt_mean1 = _fmt_val(row["mean1"], self.fmt)
            fmt_sd1 = _fmt_val(row["sd1"], self.fmt)
            diff_str = _fmt_val(row["diff"], self.fmt)
            stars_str = row["stars"]
            fmt_pval = "%.3f" % row["pvalue"] if not np.isnan(row["pvalue"]) else ""

            var_esc = _latex_escape(row["variable"])
            lines.append(
                f"{var_esc} & {fmt_mean0} ({fmt_sd0}) & "
                f"{fmt_mean1} ({fmt_sd1}) & "
                f"{diff_str}{stars_str} & {fmt_pval} \\\\"
            )

        lines.append("\\hline")
        lines.append(f"N & {self.n0:,} & {self.n1:,} & & \\\\")
        lines.append("\\hline\\hline")
        lines.append(
            "\\multicolumn{5}{l}{\\footnotesize * p<0.10, ** p<0.05, *** p<0.01} \\\\"
        )
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # Markdown
    # ═══════════════════════════════════════════════════════════════════════

    def to_markdown(self) -> str:
        g0_label, g1_label = self.group_labels
        lines: List[str] = []
        lines.append(f"**{self.title}**")
        lines.append("")
        lines.append(f"| | {g0_label} | {g1_label} | Diff | p-value |")
        lines.append("|---|---:|---:|---:|---:|")

        for row in self._rows:
            fmt_mean0 = _fmt_val(row["mean0"], self.fmt)
            fmt_sd0 = _fmt_val(row["sd0"], self.fmt)
            fmt_mean1 = _fmt_val(row["mean1"], self.fmt)
            fmt_sd1 = _fmt_val(row["sd1"], self.fmt)
            fmt_diff = (_fmt_val(row["diff"], self.fmt)) + row["stars"]
            fmt_pval = "%.3f" % row["pvalue"] if not np.isnan(row["pvalue"]) else ""

            lines.append(
                f"| {row['variable']} | {fmt_mean0} ({fmt_sd0}) | "
                f"{fmt_mean1} ({fmt_sd1}) | {fmt_diff} | {fmt_pval} |"
            )

        lines.append(f"| N | {self.n0:,} | {self.n1:,} | | |")
        lines.append("")
        lines.append("*\\* p<0.10, \\*\\* p<0.05, \\*\\*\\* p<0.01*")
        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════════
    # DataFrame
    # ═══════════════════════════════════════════════════════════════════════

    def to_dataframe(self) -> pd.DataFrame:
        g0_label, g1_label = self.group_labels
        records = []
        for row in self._rows:
            records.append(
                {
                    "Variable": row["variable"],
                    f"{g0_label} Mean": row["mean0"],
                    f"{g0_label} SD": row["sd0"],
                    f"{g1_label} Mean": row["mean1"],
                    f"{g1_label} SD": row["sd1"],
                    "Difference": row["diff"],
                    "p-value": row["pvalue"],
                    "Significance": row["stars"],
                }
            )
        df = pd.DataFrame(records)
        df = df.set_index("Variable")
        return df

    def _formatted_dataframe(self) -> pd.DataFrame:
        """Return the display DataFrame used by Word/Excel exports."""
        df = self.to_dataframe().copy()

        def _format_value(val: Any) -> Any:
            if isinstance(val, (float, np.floating)):
                return "" if np.isnan(val) else _fmt_val(val, self.fmt)
            return val

        return df.apply(lambda col: col.map(_format_value))

    # ═══════════════════════════════════════════════════════════════════════
    # Excel / Word / Save
    # ═══════════════════════════════════════════════════════════════════════

    @checks_export_path("excel")
    def to_excel(self, filename: str) -> None:
        """Export balance table to Excel as a book-tab three-line table."""
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            warnings.warn("openpyxl required for Excel export: pip install openpyxl")
            return
        from ._excel_style import render_dataframe_to_xlsx

        render_dataframe_to_xlsx(
            self._formatted_dataframe(),
            filename,
            title=getattr(self, "title", None),
            sheet_name="Balance Table",
            notes=["* p<0.10, ** p<0.05, *** p<0.01"],
            index_label="Variable",
        )

    @checks_export_path("word")
    def to_word(self, filename: str) -> None:
        """Export balance table to Word in AER/QJE book-tab style."""
        try:
            from docx import Document
        except ImportError:
            warnings.warn(
                "python-docx required for Word export: pip install python-docx"
            )
            return

        from ._aer_style import (
            apply_word_document_defaults,
            render_dataframe_to_word_table,
        )

        doc = Document()
        apply_word_document_defaults(doc)
        doc.add_heading(self.title, level=2)
        render_dataframe_to_word_table(
            doc,
            self._formatted_dataframe(),
            index_label="Variable",
            notes="* p<0.10, ** p<0.05, *** p<0.01",
        )
        doc.save(filename)

    def save(self, filename: str) -> None:
        """Auto-detect format from extension and save."""
        path = Path(filename)
        ext = path.suffix.lower()
        if ext in (".xlsx", ".xls"):
            self.to_excel(filename)
        elif ext == ".docx":
            self.to_word(filename)
        elif ext == ".tex":
            path.write_text(self.to_latex(), encoding="utf-8")
        elif ext in (".html", ".htm"):
            path.write_text(self.to_html(), encoding="utf-8")
        elif ext == ".md":
            path.write_text(self.to_markdown(), encoding="utf-8")
        elif ext == ".csv":
            self.to_dataframe().to_csv(filename)
        else:
            path.write_text(self.to_text(), encoding="utf-8")

    # ═══════════════════════════════════════════════════════════════════════
    # Dunder
    # ═══════════════════════════════════════════════════════════════════════

    def _render(self, fmt: str) -> str:
        return {
            "text": self.to_text,
            "latex": self.to_latex,
            "tex": self.to_latex,
            "html": self.to_html,
            "markdown": self.to_markdown,
            "md": self.to_markdown,
        }.get(fmt, self.to_text)()

    def __str__(self) -> str:
        return self._render(self._output)

    def __repr__(self) -> str:
        return self.__str__()

    def _repr_html_(self) -> str:
        return self.to_html()


# ═══════════════════════════════════════════════════════════════════════════
# mean_comparison() — public API
# ═══════════════════════════════════════════════════════════════════════════


def mean_comparison(
    data: pd.DataFrame,
    variables: List[str],
    group: str,
    *,
    weights: Optional[str] = None,
    test: str = "ttest",
    fmt: Union[str, int, None] = None,
    digits: Optional[int] = None,
    title: str = "Balance Table",
    group_labels: Optional[Tuple[str, str]] = None,
    output: str = "text",
    filename: Optional[str] = None,
) -> MeanComparisonResult:
    """
    Compare means across two groups with statistical tests.

    Creates a publication-quality balance table showing means, standard
    deviations, differences, and p-values for each variable.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    variables : list of str
        Column names to compare.
    group : str
        Binary grouping variable name.
    weights : str, optional
        Not supported: passing it raises ``MethodIncompatibility`` (it used
        to be accepted and ignored). Use ``sp.sumstats(..., by=, weights=)``
        for weighted group means.
    test : str, default ``"ttest"``
        Test type: ``"ttest"`` (Welch's), ``"ranksum"`` (Mann-Whitney),
        or ``"chi2"`` (chi-squared).
    fmt : str, default ``"%.2f"``
        Format string for numeric values.
    title : str, default ``"Balance Table"``
        Table title.
    group_labels : tuple of str, optional
        Labels for (control, treated) groups. Defaults to
        ``("Control", "Treated")``.
    output : str, default ``"text"``
        Output format: ``"text"``, ``"latex"``, ``"html"``, ``"markdown"``.
    filename : str, optional
        Save to file (format auto-detected from extension).

    Returns
    -------
    MeanComparisonResult
        Object with ``.to_text()``, ``.to_latex()``, ``.to_html()``,
        ``.to_markdown()``, ``.to_excel(filename)``, ``.to_word(filename)``,
        ``.to_dataframe()``, ``.save(filename)`` methods.
        Renders as rich HTML in Jupyter notebooks via ``_repr_html_()``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> result = sp.mean_comparison(
    ...     df, ["education", "experience", "log_wage"], group="female"
    ... )
    >>> type(result).__name__
    'MeanComparisonResult'
    >>> bool("p-value" in result.to_dataframe().columns)
    True
    """
    require_choice(
        test, ("ttest", "ranksum", "chi2"), argument="test", function="mean_comparison"
    )
    fmt = resolve_digits(fmt, digits, default=AUTO)
    if group_labels is None:
        group_labels = ("Control", "Treated")

    _VALID_OUTPUTS = {
        "text",
        "latex",
        "tex",
        "html",
        "markdown",
        "md",
        "word",
        "excel",
    }
    if output not in _VALID_OUTPUTS:
        raise ValueError(
            f"output={output!r} is invalid. Must be one of: "
            f"{sorted(_VALID_OUTPUTS)}"
        )
    if weights is not None:
        # Accepted and ignored until 1.41: the table printed unweighted
        # means and tests for a weighted request.
        raise MethodIncompatibility(
            "mean_comparison does not compute weighted means or tests; "
            f"weights={weights!r} would be ignored.",
            recovery_hint=(
                "For weighted group means use sp.sumstats(data, vars, by=group, "
                "weights=w); for a weighted difference with its test, "
                "sp.regress('x ~ group', data=data, weights=w, vce='hc1')."
            ),
            diagnostics={"weights": weights},
        )
    if group not in data.columns:
        raise MethodIncompatibility(
            f"mean_comparison: group column {group!r} not in data.",
            recovery_hint="Pass the name of a two-valued column as group=.",
            diagnostics={"group": group},
        )
    n_groups = int(data[group].dropna().nunique())
    if n_groups != 2:
        # A third value used to be dropped silently (0 / 1 were compared
        # and 2 ignored); with no 0 / 1 among three values both groups
        # were empty.
        raise MethodIncompatibility(
            f"mean_comparison compares two groups; {group!r} has "
            f"{n_groups} distinct non-missing values.",
            recovery_hint=(
                "Recode group= to two values, or subset the data to the two "
                "groups to compare."
            ),
            diagnostics={"group": group, "n_groups": n_groups},
        )

    result = MeanComparisonResult(
        data=data,
        variables=variables,
        group=group,
        group_labels=group_labels,
        test=test,
        fmt=fmt,
        title=title,
        weights=weights,
        output=output,
    )

    if filename:
        result.save(filename)

    # No auto-print: Jupyter uses _repr_html_, REPL uses __repr__.
    # Scripts: explicit `print(mean_comparison(...))`.
    return result
