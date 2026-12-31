"""Exports of results that are tables rather than one estimate.

``ResultProtocolMixin`` writes a result's scalar fields. The results of
``sp.listcoef``, ``sp.mchange`` and ``sp.countfit`` are tables, so their
LaTeX, Markdown, Word and Excel exports write those instead.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._export_path import checks_export_path
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility

__all__ = ["TableExports", "with_interval"]


def _cell(value: Any, digits: int) -> str:
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{value:.{digits}f}"
    return "" if value is None else str(value)


def with_interval(
    table: pd.DataFrame, value: str, conf_level: Optional[float], df: float
) -> pd.DataFrame:
    """Copy of ``table`` with the Wald interval of the column ``value``."""
    from .._deferred import stats

    out = table.copy()
    if conf_level is None:
        return out
    if not 0.0 < conf_level < 1.0:
        raise MethodIncompatibility(
            f"tidy: conf_level must lie in (0, 1), got {conf_level!r}.",
            recovery_hint="conf_level=0.95 is usual.",
        )
    q = 0.5 * (1.0 + conf_level)
    crit = stats.t.ppf(q, df) if np.isfinite(df) else stats.norm.ppf(q)
    out["conf_low"] = out[value] - crit * out["std_error"]
    out["conf_high"] = out[value] + crit * out["std_error"]
    return out


def _digits(digits: Optional[int], fmt: Any) -> int:
    if fmt is not None:
        raise MethodIncompatibility(
            "This table is formatted with digits=, not fmt=.",
            recovery_hint="Pass digits=3, or format the DataFrames yourself.",
        )
    return 3 if digits is None else int(digits)


class TableExports(ResultProtocolMixin):
    """Writes the frames of :meth:`_tables`, the first one where only one
    fits (LaTeX, Markdown, Word)."""

    method: str = ""

    def _tables(self) -> Dict[str, pd.DataFrame]:
        raise NotImplementedError

    def _main(self, digits: int) -> List[List[str]]:
        """Header and rows of the first table, as text."""
        frame = next(iter(self._tables().values()))
        rows = [[_cell(v, digits) for v in row] for row in frame.to_numpy(object)]
        return [[str(c) for c in frame.columns], *rows]

    def to_latex(
        self,
        *,
        caption: Optional[str] = None,
        label: Optional[str] = None,
        digits: Optional[int] = None,
        fmt: Any = None,
    ) -> str:
        """The main table as a booktabs table."""
        from ..output._format import latex_escape

        head, *rows = self._main(_digits(digits, fmt))

        def line(cells: List[str]) -> str:
            return " & ".join(latex_escape(c) for c in cells) + " \\\\"

        out = ["\\begin{table}[htbp]", "\\centering"]
        out.append(f"\\caption{{{latex_escape(caption or self.method)}}}")
        if label:
            out.append(f"\\label{{{label}}}")
        out += [f"\\begin{{tabular}}{{{'l' * len(head)}}}", "\\toprule", line(head)]
        out += ["\\midrule", *map(line, rows), "\\bottomrule"]
        return "\n".join([*out, "\\end{tabular}", "\\end{table}"])

    def to_markdown(self, digits: Optional[int] = None, fmt: Any = None) -> str:
        """The main table in GitHub-flavoured markdown."""
        head, *rows = self._main(_digits(digits, fmt))
        lines = [head, ["---"] * len(head), *rows]
        return "\n".join(
            "| " + " | ".join(c.replace("|", r"\|") for c in cells) + " |"
            for cells in lines
        )

    def to_docx(self, filename: str, title: Optional[str] = None) -> str:
        """The main table in a Word document."""
        from docx import Document

        lines = self._main(3)
        doc = Document()
        doc.add_heading(title or self.method, level=1)
        grid = doc.add_table(rows=len(lines), cols=len(lines[0]))
        grid.style = "Light Grid Accent 1"
        for row, cells in zip(grid.rows, lines):
            for target, text in zip(row.cells, cells):
                target.text = text
        doc.save(filename)
        return filename

    @checks_export_path("excel")
    def to_excel(self, path: str, **kwargs: Any) -> str:
        """A workbook with one sheet per table, unrounded."""
        kwargs.setdefault("index", False)
        with pd.ExcelWriter(path) as book:
            for name, frame in self._tables().items():
                frame.to_excel(book, sheet_name=name, **kwargs)
        return path
