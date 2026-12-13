"""Result object of :func:`statspai.portfolio_sort`."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .._export_path import checks_export_path
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility

#: Labels of the spread portfolio and of the mean over control groups.
SPREAD = "high-low"
AVERAGE = "average"


class PortfolioSortResult(ResultProtocolMixin):
    """Outcome of :func:`portfolio_sort`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per portfolio and for ``'high-low'``: ``mean`` with ``se``,
        ``tstat``, ``pvalue``, ``ci_lower``, ``ci_upper``; with ``factors``
        also ``alpha``, ``alpha_se``, ``alpha_tstat``, ``alpha_pvalue``; the
        number of periods ``n_periods`` and the average number of units
        ``n_units`` behind them. In a two-way sort the index is (control
        group, portfolio), with control group ``'average'`` for the equal
        average over the control groups and, when the two sorts are
        independent, ``'high-low'`` for the difference between the extreme
        control groups.
    returns : pd.DataFrame
        The return series themselves: periods by the rows of ``table``.
    counts : pd.DataFrame
        Units behind each portfolio return.
    breakpoints : pd.DataFrame
        Breakpoints of the sort variable by period (and control group, when
        ``control_sort='dependent'``).
    control_breakpoints : pd.DataFrame or None
    characteristics : pd.DataFrame or None
        Time-series mean of the cross-sectional mean of each requested
        column, by portfolio.
    loadings : pd.DataFrame or None
        Factor loadings by portfolio.
    estimate, se, pvalue : float
        Mean of the ``'high-low'`` series (over the average control group in
        a two-way sort), its standard error and p-value.
    ci : tuple of float
    lags : int
        Newey-West lags used.
    diagnostics : dict
        Rows left out and empty cells.

    Examples
    --------
    >>> import statspai as sp
    >>> isinstance(sp.PortfolioSortResult._citation_keys, tuple)
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("fama1992cross", "newey1987simple")

    def __init__(
        self,
        *,
        table: pd.DataFrame,
        returns: pd.DataFrame,
        counts: pd.DataFrame,
        breakpoints: pd.DataFrame,
        control_breakpoints: Optional[pd.DataFrame],
        characteristics: Optional[pd.DataFrame],
        loadings: Optional[pd.DataFrame],
        lags: int,
        alpha: float,
        spec: Dict[str, Any],
        diagnostics: Dict[str, Any],
    ) -> None:
        kind = "Two-way" if spec["control"] else "One-way"
        self.method = f"{kind} portfolio sort"
        self.estimand = "mean return of the high-minus-low portfolio"
        self.table = table
        self.returns = returns
        self.counts = counts
        self.breakpoints = breakpoints
        self.control_breakpoints = control_breakpoints
        self.characteristics = characteristics
        self.loadings = loadings
        self.lags = lags
        self.alpha = alpha
        self.spec = spec
        self.diagnostics = diagnostics
        row = table.loc[(AVERAGE, SPREAD) if spec["control"] else SPREAD]
        self.estimate = float(row["mean"])
        self.se = float(row["se"])
        self.pvalue = float(row["pvalue"])
        self.ci = (float(row["ci_lower"]), float(row["ci_upper"]))
        self.n_periods = int(row["n_periods"])
        self.n_obs = int(diagnostics["n_rows_used"])

    def grid(self, stat: str = "mean") -> pd.DataFrame:
        """One column of ``table`` laid out as a grid.

        Control groups in the rows and portfolios in the columns; a one-way
        sort has a single row, ``'all'``.
        """
        check_columns(self.table, {"stat": stat}, function="grid")
        column = self.table[stat]
        if not self.spec["control"]:
            return column.to_frame("all").T
        rows = list(dict.fromkeys(self.table.index.get_level_values(0)))
        cols = list(dict.fromkeys(self.table.index.get_level_values(1)))
        out = pd.DataFrame(
            [[column.loc[(r, c)] for c in cols] for r in rows], index=rows, columns=cols
        )
        out.index.name, out.columns.name = self.spec["control"], self.spec["by"]
        return out

    def _cells(self, digits: int) -> pd.DataFrame:
        """Printed table: estimates with t statistics in parentheses."""

        def show(value: float, stat: float) -> str:
            if np.isnan(value):
                return ""
            return f"{value:.{digits}f} ({stat:.2f})"

        pairs = [("mean", "tstat", "Mean")]
        if "alpha" in self.table:
            pairs.append(("alpha", "alpha_tstat", "Alpha"))
        blocks = []
        for value, stat, label in pairs:
            v, t = self.grid(value), self.grid(stat)
            cells = [
                [show(float(a), float(b)) for a, b in zip(x, y)]
                for x, y in zip(v.to_numpy(), t.to_numpy())
            ]
            rows = [
                label if not self.spec["control"] else f"{label}, {r}" for r in v.index
            ]
            blocks.append(pd.DataFrame(cells, index=rows, columns=map(str, v.columns)))
        return pd.concat(blocks)

    def _notes(self) -> str:
        s = self.spec
        weight = f"weighted by {s['weights']}" if s["weights"] else "equal-weighted"
        text = (
            f"Sort variable {s['by']}, {weight} returns of {s['ret']}; "
            f"t statistics in parentheses, Newey-West with {self.lags} lag(s)."
        )
        if s["control"]:
            how = (
                "within control groups"
                if s["control_sort"] == "dependent"
                else "independent"
            )
            text += f" Control variable {s['control']} in rows, sorts {how}."
        if s["factors"]:
            text += f" Alpha against {', '.join(s['factors'])}."
        return text

    def summary(self, digits: int = 4) -> str:
        lo, hi = self.ci
        lines = [
            self.method,
            "=" * len(self.method),
            f"Periods: {self.n_periods}   rows used: {self.n_obs}",
            f"High-low: {self.estimate:.{digits}f}   se {self.se:.{digits}f}   "
            f"p = {self.pvalue:.4f}   "
            f"{100 * (1 - self.alpha):g}% CI [{lo:.{digits}f}, {hi:.{digits}f}]",
            "",
            self._cells(digits).to_string(),
            "",
            self._notes(),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"PortfolioSortResult(high_low={self.estimate:.5g}, se={self.se:.4g}, "
            f"p={self.pvalue:.4g}, n_periods={self.n_periods})"
        )

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Mean return by portfolio with confidence intervals.

        One line per control group in a two-way sort. Returns the axes.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=kwargs.pop("figsize", (7, 4.5)))
        stats = {k: self.grid(k) for k in ("mean", "ci_lower", "ci_upper")}
        ports = [c for c in stats["mean"].columns if c != SPREAD]
        groups = [g for g in stats["mean"].index if g not in (SPREAD, AVERAGE)]
        for g in groups:
            mean, lo, hi = (stats[k].loc[g, ports].to_numpy(dtype=float) for k in stats)
            label = f"{self.spec['control']} {g}" if self.spec["control"] else None
            ax.errorbar(
                ports,
                mean,
                yerr=[mean - lo, hi - mean],
                marker="o",
                capsize=3,
                label=label,
                **kwargs,
            )
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.set_xticks(ports)
        ax.set_xlabel(f"Portfolio sorted on {self.spec['by']}")
        ax.set_ylabel(f"Mean {self.spec['ret']}")
        if self.spec["control"]:
            ax.legend(frameon=False)
        return ax

    def to_latex(
        self,
        *,
        caption: Optional[str] = None,
        label: Optional[str] = None,
        digits: Optional[int] = None,
        fmt: Any = None,
    ) -> str:
        """The portfolio table as a booktabs table."""
        from ..output._format import latex_escape

        cells = self._cells(_digits(digits, fmt))
        head = " & ".join(["", *(latex_escape(c) for c in cells.columns)])
        lines = ["\\begin{table}[htbp]", "\\centering"]
        lines.append(f"\\caption{{{latex_escape(caption or self.method)}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines += [
            f"\\begin{{tabular}}{{l{'c' * cells.shape[1]}}}",
            "\\toprule",
            head + " \\\\",
            "\\midrule",
        ]
        for row, values in zip(cells.index, cells.to_numpy()):
            lines.append(" & ".join([latex_escape(str(row)), *values]) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\par\\smallskip"]
        lines += [f"\\footnotesize {latex_escape(self._notes())}", "\\end{table}"]
        return "\n".join(lines)

    def to_markdown(self, digits: Optional[int] = None, fmt: Any = None) -> str:
        """The portfolio table in GitHub-flavoured markdown."""
        cells = self._cells(_digits(digits, fmt))
        lines = [
            "| " + " | ".join(["", *cells.columns]) + " |",
            "| " + " | ".join(["---"] * (cells.shape[1] + 1)) + " |",
        ]
        for row, values in zip(cells.index, cells.to_numpy()):
            lines.append(
                "| " + " | ".join([str(row).replace("|", r"\|"), *values]) + " |"
            )
        return "\n".join([*lines, "", self._notes()])

    def to_docx(self, filename: str, title: Optional[str] = None) -> str:
        """The portfolio table in a Word document."""
        from docx import Document

        cells = self._cells(4)
        doc = Document()
        doc.add_heading(title or self.method, level=1)
        grid = doc.add_table(rows=len(cells) + 1, cols=cells.shape[1] + 1)
        grid.style = "Light Grid Accent 1"
        for j, column in enumerate(cells.columns, start=1):
            grid.rows[0].cells[j].text = str(column)
        for i, (row, values) in enumerate(zip(cells.index, cells.to_numpy()), start=1):
            grid.rows[i].cells[0].text = str(row)
            for j, value in enumerate(values, start=1):
                grid.rows[i].cells[j].text = value
        doc.add_paragraph(self._notes())
        doc.save(filename)
        return filename

    @checks_export_path("excel")
    def to_excel(self, path: str, **kwargs: Any) -> str:
        """A workbook with the table, the return series and the breakpoints."""
        sheets = {
            "table": self.table,
            "returns": self.returns,
            "counts": self.counts,
            "breakpoints": self.breakpoints,
            "control_breakpoints": self.control_breakpoints,
            "characteristics": self.characteristics,
            "loadings": self.loadings,
        }
        with pd.ExcelWriter(path) as book:
            for name, frame in sheets.items():
                if frame is not None:
                    frame.to_excel(book, sheet_name=name, **kwargs)
        return path


def _digits(digits: Optional[int], fmt: Any) -> int:
    if digits is not None and fmt is not None:
        raise MethodIncompatibility(
            "Give digits= or fmt=, not both.", recovery_hint="digits=3 is enough."
        )
    if digits is not None:
        return int(digits)
    if isinstance(fmt, int):
        return fmt
    if isinstance(fmt, str) and fmt.strip("%.f").isdigit():
        return int(fmt.strip("%.f"))
    return 4
