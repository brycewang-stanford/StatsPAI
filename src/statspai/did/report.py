"""
One-call staggered-DID report.

``cs_report()`` composes the full Callaway-Sant'Anna workflow —
ATT(g,t) estimation, all four :func:`aggte` aggregations with Mammen
multiplier-bootstrap uniform bands, the pre-trend Wald test, and a
Rambachan-Roth breakdown-value row for every post-treatment event
time — into a single function call, and pretty-prints the result.

The design mirrors the one-screen summaries that practitioners expect
from ``did::summary()`` + ``HonestDiD`` + ``ggdid`` in R, so that a
user can interpret a staggered-DID study at a glance.

References
----------
Callaway, B. and Sant'Anna, P.H.C. (2021).
    "Difference-in-Differences with Multiple Time Periods."
    *Journal of Econometrics*, 225(2), 200-230.
Rambachan, A. and Roth, J. (2023).
    "A More Credible Approach to Parallel Trends."
    *Review of Economic Studies*, 90(5), 2555-2591. [@callaway2021difference]
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._export_path import checks_export_path
from .._input_validation import weight_rule
from ..core._critical import level_label
from ..core.results import CausalResult
from . import _cs_conventions as _conv
from .aggte import aggte
from .callaway_santanna import callaway_santanna
from .honest_did import breakdown_m

# ======================================================================
# Container
# ======================================================================


@dataclass
class CSReport:
    """Structured output of :func:`cs_report`.

    Attributes are plain pandas objects so downstream users can export
    to LaTeX, Markdown, or Excel without any custom converters.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for u in range(60):
    ...     g = rng.choice([3, 4, 0])  # cohort: treated at t=3, t=4, or never
    ...     ui = rng.normal(0, 1)
    ...     for t in range(1, 7):
    ...         post = 1 if (g != 0 and t >= g) else 0
    ...         y = ui + 0.3 * t + 2.0 * post + rng.normal(0, 0.5)
    ...         rows.append({"id": u, "t": t, "g": g, "y": y})
    >>> df = pd.DataFrame(rows)
    >>> rpt = sp.cs_report(
    ...     df, y="y", g="g", t="t", i="id",
    ...     n_boot=50, random_state=42, verbose=False)
    >>> isinstance(rpt, sp.CSReport)
    True
    >>> isinstance(rpt.dynamic, pd.DataFrame)
    True
    >>> isinstance(rpt.breakdown, pd.DataFrame)
    True
    """

    overall: Dict[str, float]
    simple: pd.DataFrame
    dynamic: pd.DataFrame
    group: pd.DataFrame
    calendar: pd.DataFrame
    pretrend: Dict[str, Any]
    breakdown: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    # --- Baker et al. (2026) forward-engineering evidence ------------
    # Step 2 ("state the assumptions and generate evidence about them")
    # and step 3 ("determine the estimation method") ask for artefacts
    # the original report did not produce. They are optional so an
    # existing caller that reads only the aggregations still works.
    balance: Optional[Any] = None
    overlap: Dict[str, Any] = field(default_factory=dict)
    functional_form: Dict[str, Any] = field(default_factory=dict)
    estimator_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    degradations: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Forward-engineering checklist
    # ------------------------------------------------------------------
    def forward_engineering_checklist(self) -> pd.DataFrame:
        """The eight steps of Baker et al. (2026, §6), with what was run.

        The paper closes with an eight-step recipe for any DiD study.
        Steps 1-6 are things this report can execute or record; steps 7-8
        are judgement calls it can only prompt. Returning them as a frame
        makes the checklist machine-readable for agent consumers, which
        is the point of running the workflow rather than eyeballing it.
        """
        pt = self.meta.get("parallel_trends") or {}
        bal = self.balance
        n_flagged = len(bal.flagged) if bal is not None else None
        ff = self.functional_form or {}
        ov = self.overlap or {}
        cmp_df = self.estimator_comparison

        rows = [
            {
                "step": 1,
                "title": "Define target parameters",
                "status": "done",
                "detail": (
                    f"ATT(g,t) building blocks aggregated to "
                    f"{'omega-weighted ' if self.meta.get('weighted') else ''}"
                    f"simple / dynamic / group / calendar summaries."
                ),
            },
            {
                "step": 2,
                "title": "State identification assumptions",
                "status": "done" if pt else "unknown",
                "detail": (
                    f"{pt.get('label', '?')}: {pt.get('name', 'not recorded')}"
                    + (
                        f" | covariate balance: {n_flagged} covariate(s) "
                        f"over threshold"
                        if n_flagged is not None
                        else " | covariate balance: not run"
                    )
                    + (
                        f" | functional form p = {ff['pvalue']:.3f}"
                        if ff.get("pvalue") is not None
                        else ""
                    )
                ),
            },
            {
                "step": 3,
                "title": "Determine the estimation method",
                "status": "done",
                "detail": (
                    f"{self.meta.get('estimator', '?')}"
                    + (
                        f"; triangulated across {len(cmp_df)} estimators"
                        if len(cmp_df)
                        else "; single estimator (no triangulation)"
                    )
                    + (
                        f"; overlap max p(X) among controls = "
                        f"{ov['max_pscore_control']:.3f}"
                        if ov.get("max_pscore_control") is not None
                        else ""
                    )
                ),
            },
            {
                "step": 4,
                "title": "Discuss sources of uncertainty",
                "status": "done",
                "detail": (
                    "sampling-based; multiplier bootstrap over "
                    f"{self.meta.get('n_boot')} draws; units resampled, "
                    "potential outcomes treated as random."
                ),
            },
            {
                "step": 5,
                "title": "Estimate",
                "status": "done",
                "detail": (
                    f"overall ATT = {self.overall.get('estimate', float('nan')):.4f} "
                    f"(se {self.overall.get('se', float('nan')):.4f})"
                ),
            },
            {
                "step": 6,
                "title": "Conduct sensitivity analysis",
                "status": "done" if len(self.breakdown) else "not run",
                "detail": (
                    f"Rambachan-Roth breakdown M* at "
                    f"{len(self.breakdown)} post-treatment event time(s), "
                    f"method={self.meta.get('rr_method')}"
                    if len(self.breakdown)
                    else "no post-treatment event times available"
                ),
            },
            {
                "step": 7,
                "title": "Conduct heterogeneity analysis",
                "status": "user",
                "detail": (
                    "Not automatic — the relevant partition is a policy "
                    "question. Partition the data and re-run, or use "
                    "sp.cate_by_group / sp.subgroup_analysis."
                ),
            },
            {
                "step": 8,
                "title": "Keep learning",
                "status": "user",
                "detail": (
                    "If PT is implausible ex ante or refuted here, DiD may "
                    "be the wrong design; see sp.recommend / sp.detect_design."
                ),
            },
        ]
        return pd.DataFrame(rows)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self._format()

    def to_text(self) -> str:
        """Return the human-readable report as a single string."""
        return self._format()

    # ------------------------------------------------------------------
    # Plot: 2×2 summary panel
    # ------------------------------------------------------------------
    def plot(self, figsize: Any = (14, 10), suptitle: Optional[str] = None) -> Any:
        """Render a 2×2 summary figure of the report.

        The four quadrants show:

        - **Top-left**: event study (dynamic) with uniform confidence band
        - **Top-right**: θ(g) per-cohort aggregation with uniform band
        - **Bottom-left**: θ(t) per-calendar-time aggregation
        - **Bottom-right**: Rambachan–Roth breakdown M* across post event times

        Requires matplotlib.  Returns ``(fig, axes)``.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - env check
            raise ImportError(
                "matplotlib is required for CSReport.plot(). "
                "Install: pip install matplotlib"
            ) from exc

        # Local import to avoid a circular statspai.did.__init__ dependency.
        from .plots import ggdid

        cs_like = _CSReportLike(
            self.dynamic,
            {"aggregation": "dynamic"},
            self.overall.get("estimate", 0.0),
            self.overall.get("se", 0.0),
            self.meta,
        )
        cs_like_group = _CSReportLike(
            self.group, {"aggregation": "group"}, 0.0, 0.0, self.meta
        )
        cs_like_cal = _CSReportLike(
            self.calendar, {"aggregation": "calendar"}, 0.0, 0.0, self.meta
        )

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        ggdid(cs_like, ax=axes[0, 0])
        ggdid(cs_like_group, ax=axes[0, 1])
        ggdid(cs_like_cal, ax=axes[1, 0])
        self._plot_breakdown(axes[1, 1])

        if suptitle is not None:
            fig.suptitle(suptitle, fontsize=14, y=1.00)
        fig.tight_layout()
        return fig, axes

    def _plot_breakdown(self, ax: Any) -> None:
        """Render the R-R breakdown M* panel (horizontal bars)."""
        import matplotlib.pyplot as plt  # noqa: F401 — caller loaded it

        df = self.breakdown
        if len(df) == 0:
            ax.text(
                0.5,
                0.5,
                "No post-treatment event times",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Rambachan–Roth breakdown M*")
            return
        y = np.arange(len(df))
        ax.barh(y, df["breakdown_M_star"].values, color="#2E86AB", alpha=0.85)
        # Reference: one pointwise SE (robust at 1σ threshold).
        ses = df["se"].values
        ax.plot(ses, y, "o", color="#E74C3C", label="1 × SE", markersize=7, zorder=5)
        ax.set_yticks(y)
        ax.set_yticklabels([f"e = {int(e)}" for e in df["relative_time"]])
        ax.set_xlabel("Breakdown M* (smoothness bound)")
        ax.set_title("Rambachan–Roth breakdown M*")
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.legend(frameon=False, fontsize=9)

    # ------------------------------------------------------------------
    # Export: Markdown
    # ------------------------------------------------------------------
    def to_markdown(self, float_format: str = "%.4f") -> str:
        """Render the report as GitHub-Flavoured Markdown.

        Suitable for pasting directly into a pull request, blog post,
        or Jupyter notebook Markdown cell.
        """
        m = self.meta
        o = self.overall
        alpha = m.get("alpha", 0.05)
        ci_pct = f"{100 * (1 - alpha):g}"

        lines: List[str] = []
        lines.append("## Callaway–Sant'Anna Staggered-DID Report")
        lines.append("")
        lines.append(
            f"- **Units / Periods / Cohorts**: "
            f"{m.get('n_units', '?')} / {m.get('n_periods', '?')} / "
            f"{m.get('n_cohorts', '?')}"
        )
        lines.append(
            f"- **Estimator**: {m.get('estimator', '?')} · "
            f"**Control group**: {m.get('control_group', '?')} · "
            f"**Anticipation**: {m.get('anticipation', 0)}"
        )
        lines.append(
            f"- **Multiplier bootstrap**: B = {m.get('n_boot', '?')}, "
            f"seed = {m.get('random_state', '—')}"
        )
        lines.append(
            f"- **Overall ATT** = {o['estimate']:.4f} "
            f"(SE = {o['se']:.4f}) · "
            f"{ci_pct}% CI [{o['ci_lower']:.4f}, {o['ci_upper']:.4f}] · "
            f"p = {o['pvalue']:.4g}"
        )
        pt = self.pretrend or {}
        if pt:
            lines.append(
                f"- **Pre-trend Wald**: χ²({pt.get('df', 0)}) = "
                f"{pt.get('statistic', float('nan')):.3f}, "
                f"{_pretrend_p_text(pt)}"
            )
        lines.append("")

        def _md(df: pd.DataFrame, cols: List[str]) -> str:
            present = [c for c in cols if c in df.columns]
            sub = _format_numeric_columns(df[present], float_format)
            try:
                return str(sub.to_markdown(index=False))
            except ImportError:  # tabulate missing — fall back to plain
                return str(sub.to_string(index=False))

        lines.append("### Event study (dynamic aggregation)")
        lines.append("")
        lines.append(
            _md(
                self.dynamic,
                [
                    "relative_time",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )
        lines.append("")
        lines.append("### θ(g) — per-cohort aggregation")
        lines.append("")
        lines.append(
            _md(
                self.group,
                [
                    "group",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )
        lines.append("")
        lines.append("### θ(t) — per-calendar-time aggregation")
        lines.append("")
        lines.append(
            _md(
                self.calendar,
                [
                    "time",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )
        lines.append("")
        lines.append("### Rambachan–Roth breakdown M\\*")
        lines.append("")
        if len(self.breakdown):
            lines.append(
                _md(
                    self.breakdown,
                    [
                        "relative_time",
                        "att",
                        "se",
                        "breakdown_M_star",
                        "robust_at_1_SE",
                    ],
                )
            )
        else:
            lines.append("_No post-treatment event times._")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Export: Excel workbook (multi-sheet)
    # ------------------------------------------------------------------
    @checks_export_path("excel")
    def to_excel(
        self,
        path: Any,
        float_format: Optional[str] = "%.6f",
        engine: Optional[str] = None,
    ) -> str:
        """Dump the report to a multi-sheet Excel workbook.

        Creates one sheet per block — ``Summary``, ``Dynamic``,
        ``Group``, ``Calendar``, ``Breakdown``, ``Meta`` — so
        downstream Excel consumers (policy briefs, regulatory reports)
        can link to or copy from the individual tables directly.

        Parameters
        ----------
        path : str | Path
            Destination ``.xlsx`` path.
        float_format : str, optional
            Passed through to :meth:`pandas.DataFrame.to_excel`.
            Pass ``None`` to preserve full precision.
        engine : str, optional
            Excel writer engine (``'openpyxl'`` or ``'xlsxwriter'``).
            If ``None`` pandas picks an installed one; raises a clear
            ImportError here if none is available.

        Returns
        -------
        str
            The path written.
        """
        try:
            import openpyxl  # noqa: F401 — most common default engine
        except ImportError:
            try:
                import xlsxwriter  # noqa: F401
            except ImportError as exc:  # pragma: no cover - env check
                raise ImportError(
                    "CSReport.to_excel requires either 'openpyxl' or "
                    "'xlsxwriter'. Install one: pip install openpyxl"
                ) from exc

        path = str(path)

        # Header block as a two-column Summary sheet.
        m = self.meta
        o = self.overall
        summary_rows = [
            ("n_units", m.get("n_units")),
            ("n_periods", m.get("n_periods")),
            ("n_cohorts", m.get("n_cohorts")),
            ("estimator", m.get("estimator")),
            ("control_group", m.get("control_group")),
            ("anticipation", m.get("anticipation", 0)),
            ("alpha", m.get("alpha", 0.05)),
            ("n_boot", m.get("n_boot")),
            ("random_state", m.get("random_state")),
            ("overall_att", o["estimate"]),
            ("overall_se", o["se"]),
            ("overall_ci_lower", o["ci_lower"]),
            ("overall_ci_upper", o["ci_upper"]),
            ("overall_pvalue", o["pvalue"]),
        ]
        pt = self.pretrend or {}
        if pt:
            summary_rows.extend(
                [
                    ("pretrend_chi2", pt.get("statistic")),
                    ("pretrend_df", pt.get("df")),
                    ("pretrend_pvalue", pt.get("pvalue")),
                ]
            )
        summary = pd.DataFrame(summary_rows, columns=["key", "value"])

        meta_df = pd.DataFrame(
            list(m.items()),
            columns=["key", "value"],
        )

        writer_kwargs = {"engine": engine} if engine else {}
        with pd.ExcelWriter(path, **writer_kwargs) as w:
            summary.to_excel(
                w, sheet_name="Summary", index=False, float_format=float_format
            )
            self.dynamic.to_excel(
                w, sheet_name="Dynamic", index=False, float_format=float_format
            )
            self.group.to_excel(
                w, sheet_name="Group", index=False, float_format=float_format
            )
            self.calendar.to_excel(
                w, sheet_name="Calendar", index=False, float_format=float_format
            )
            self.breakdown.to_excel(
                w, sheet_name="Breakdown", index=False, float_format=float_format
            )
            meta_df.to_excel(
                w, sheet_name="Meta", index=False, float_format=float_format
            )
        return str(path)

    # ------------------------------------------------------------------
    # Export: LaTeX (booktabs)
    # ------------------------------------------------------------------
    def to_latex(
        self,
        float_format: str = "%.4f",
        caption: Optional[str] = None,
        label: Optional[str] = None,
    ) -> str:
        """Render the report as a LaTeX fragment.

        Uses the ``booktabs`` package for each sub-table and wraps the
        result in a single ``table`` float.  Requires ``\\usepackage{booktabs}``
        in the preamble of the consuming document.
        """
        m = self.meta
        o = self.overall
        alpha = m.get("alpha", 0.05)
        ci_pct = f"{100 * (1 - alpha):g}"
        caption = caption or "Callaway--Sant'Anna staggered-DID report."
        label = label or "tab:cs_report"

        def _latex(df: pd.DataFrame, cols: List[str]) -> str:
            present = [c for c in cols if c in df.columns]
            return _df_to_booktabs(df[present], float_format)

        header = (
            f"Units / Periods / Cohorts: "
            f"{m.get('n_units', '?')} / {m.get('n_periods', '?')} / "
            f"{m.get('n_cohorts', '?')}. "
            f"Estimator: {m.get('estimator', '?')}; "
            f"Control group: {m.get('control_group', '?')}; "
            f"Anticipation: {m.get('anticipation', 0)}. "
            f"Multiplier bootstrap: $B = {m.get('n_boot', '?')}$, "
            f"seed $= {m.get('random_state', '—')}$. "
            f"Overall ATT $= {o['estimate']:.4f}$ "
            f"(SE $= {o['se']:.4f}$); "
            f"{ci_pct}\\% CI $[{o['ci_lower']:.4f}, {o['ci_upper']:.4f}]$; "
            f"$p = {o['pvalue']:.4g}$."
        )
        pt = self.pretrend or {}
        if pt:
            header += (
                f" Pre-trend Wald: $\\chi^2({pt.get('df', 0)}) = "
                f"{pt.get('statistic', float('nan')):.3f}$, "
                f"{_pretrend_p_text(pt, latex=True)}."
            )

        parts: List[str] = []
        parts.append("\\begin{table}[htbp]\\centering")
        parts.append(f"\\caption{{{caption}}}")
        parts.append(f"\\label{{{label}}}")
        parts.append("\\footnotesize")
        parts.append("\\par\\noindent" + header + "\\par\\medskip")

        parts.append("\\textbf{Event study (dynamic aggregation)}\\par")
        parts.append(
            _latex(
                self.dynamic,
                [
                    "relative_time",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )

        parts.append("\\textbf{$\\theta(g)$ --- per-cohort}\\par")
        parts.append(
            _latex(
                self.group,
                [
                    "group",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )

        parts.append("\\textbf{$\\theta(t)$ --- per-calendar-time}\\par")
        parts.append(
            _latex(
                self.calendar,
                [
                    "time",
                    "att",
                    "se",
                    "ci_lower",
                    "ci_upper",
                    "cband_lower",
                    "cband_upper",
                    "pvalue",
                ],
            )
        )

        parts.append("\\textbf{Rambachan--Roth breakdown $M^{*}$}\\par")
        if len(self.breakdown):
            parts.append(
                _latex(
                    self.breakdown,
                    [
                        "relative_time",
                        "att",
                        "se",
                        "breakdown_M_star",
                        "robust_at_1_SE",
                    ],
                )
            )
        else:
            parts.append("\\emph{No post-treatment event times.}")

        parts.append("\\end{table}")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    def _format(self) -> str:
        w = 78
        lines: List[str] = []
        title = " Callaway–Sant'Anna Staggered-DID Report "
        lines.append("=" * w)
        lines.append(title.center(w, "="))
        lines.append("=" * w)

        # Header block
        m = self.meta
        lines.append(
            f"Units: {m.get('n_units', '?')}    "
            f"Periods: {m.get('n_periods', '?')}    "
            f"Cohorts: {m.get('n_cohorts', '?')}    "
            f"α = {m.get('alpha', 0.05)}"
        )
        lines.append(
            f"Estimator: {m.get('estimator', '?')}    "
            f"Control group: {m.get('control_group', '?')}    "
            f"Anticipation: {m.get('anticipation', 0)}"
        )
        lines.append(
            f"Multiplier bootstrap: B = {m.get('n_boot', '?')}, "
            f"seed = {m.get('random_state', '—')}"
        )

        # --- Step 2: the identifying assumption, named ----------------
        pt = m.get("parallel_trends") or {}
        if pt.get("label"):
            lines.append("-" * w)
            lines.append(f"IDENTIFYING ASSUMPTION: {pt['label']} — {pt.get('name','')}")
            lines.append(f"  {pt.get('statement','')}")
            lines.append(
                f"  comparison group: {pt.get('comparison','?')}   |   "
                f"restricts pre-trends: {pt.get('restricts_pretrends','?')}"
            )
            if pt.get("conditional"):
                lines.append(f"  {pt.get('also_requires','')}")
            lines.append(f"  trade-off: {pt.get('tradeoff','')}")
        if m.get("weighted"):
            lines.append(
                f"  WEIGHTED by '{m.get('weights')}' — the estimand is the "
                "omega-weighted ATT."
            )

        # --- Step 2 evidence: balance / functional form / overlap -----
        bal = self.balance
        ff = self.functional_form or {}
        ov = self.overlap or {}
        if bal is not None or ff or ov:
            lines.append("-" * w)
            lines.append("EVIDENCE ON THE ASSUMPTION")
            if bal is not None:
                flagged = bal.flagged
                if flagged:
                    lines.append(
                        f"  Covariate balance: {len(flagged)} over "
                        f"|norm.diff| > {bal.threshold} -> {', '.join(flagged)}"
                    )
                    lines.append(
                        "    Unconditional PT is doubtful; the conditional "
                        "(CPT) estimates below are the relevant ones."
                    )
                else:
                    lines.append(
                        f"  Covariate balance: none over "
                        f"|norm.diff| > {bal.threshold} (levels and changes)"
                    )
                lines.append("    report.balance.summary() for the full table")
            if ff.get("pvalue") is not None:
                verdict = (
                    "REJECTED — parallel trends is sensitive to how the "
                    "outcome is scaled"
                    if ff.get("reject")
                    else "not rejected"
                )
                lines.append(
                    f"  Functional form (Roth–Sant'Anna 2023b): "
                    f"p = {ff['pvalue']:.3f}, {verdict}"
                )
            if ov.get("n_pscore_trimmed") is not None:
                lines.append(
                    f"  Overlap: {ov['n_pscore_trimmed']} control unit-cells "
                    f"trimmed at p(X) >= {ov.get('pscore_trim')}"
                )

        # --- Step 3: estimator triangulation --------------------------
        cmp_df = self.estimator_comparison
        if cmp_df is not None and len(cmp_df):
            lines.append("-" * w)
            lines.append(
                "COVARIATE STRATEGY (paper Table 7: RA / IPW / DR side by side)"
            )
            lines.append(
                f"  {'strategy':<26}{'ATT':>12}{'SE':>12}{level_label(self.meta.get('alpha')) + ' CI':>24}"
            )
            for _, r in cmp_df.iterrows():
                ci = f"[{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"
                lines.append(
                    f"  {r['label']:<26}{r['att']:>12.4f}{r['se']:>12.4f}{ci:>24}"
                )
            spread = float(cmp_df["att"].max() - cmp_df["att"].min())
            med_se = float(cmp_df["se"].median())
            if med_se > 0 and spread > med_se:
                lines.append(
                    f"  ! spread across strategies ({spread:.4f}) exceeds a "
                    f"typical SE ({med_se:.4f}):"
                )
                lines.append(
                    "    the nuisance models disagree. Prefer DR (§4.4) and "
                    "say so explicitly."
                )

        # Overall ATT
        lines.append("-" * w)
        o = self.overall
        lines.append(
            f"Overall ATT  =  {o['estimate']:.4f}   "
            f"SE = {o['se']:.4f}   "
            f"{level_label(m.get('alpha', 0.05))} CI = "
            f"[{o['ci_lower']:.4f}, {o['ci_upper']:.4f}]   "
            f"p = {o['pvalue']:.4g}"
        )

        # Pre-trend
        pt = self.pretrend or {}
        if pt:
            lines.append(
                f"Pre-trend Wald: χ²({pt.get('df', 0)}) = "
                f"{pt.get('statistic', float('nan')):.3f}, "
                f"{_pretrend_p_text(pt)}"
            )

        # Dynamic (event study)
        lines.append("-" * w)
        lines.append(" Event study (dynamic aggregation) ".center(w, "-"))
        lines.append(self._fmt_event_study(self.dynamic))

        # Group / calendar
        lines.append("-" * w)
        lines.append(" θ(g) — per-cohort aggregation ".center(w, "-"))
        lines.append(self._fmt_aggregation(self.group, id_col="group"))
        lines.append("-" * w)
        lines.append(" θ(t) — per-calendar-time aggregation ".center(w, "-"))
        lines.append(self._fmt_aggregation(self.calendar, id_col="time"))

        # Breakdown M*
        lines.append("-" * w)
        lines.append(" Rambachan–Roth breakdown M* (smoothness) ".center(w, "-"))
        if len(self.breakdown):
            lines.append(self.breakdown.to_string(index=False, float_format="%.4f"))
        else:
            lines.append("(no post-treatment event times)")

        # --- Forward-engineering checklist ----------------------------
        lines.append("-" * w)
        lines.append(
            " Forward-engineering checklist (Baker et al. 2026, §6) ".center(w, "-")
        )
        for _, r in self.forward_engineering_checklist().iterrows():
            mark = {"done": "[x]", "user": "[ ]", "not run": "[!]"}.get(
                str(r["status"]), "[?]"
            )
            lines.append(f"  {mark} {int(r['step'])}. {r['title']}")
            lines.extend(
                textwrap.wrap(
                    str(r["detail"]),
                    width=w - 8,
                    initial_indent="        ",
                    subsequent_indent="        ",
                )
            )

        if self.degradations:
            lines.append("-" * w)
            lines.append("DEGRADED STEPS (ran but did not complete):")
            for d in self.degradations:
                lines.append(
                    f"  - {d.get('section')}: {d.get('error_type')} "
                    f"{str(d.get('message', ''))[:50]}"
                )

        lines.append("=" * w)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    @staticmethod
    def _fmt_event_study(df: pd.DataFrame) -> str:
        cols = [
            "relative_time",
            "att",
            "se",
            "ci_lower",
            "ci_upper",
            "cband_lower",
            "cband_upper",
            "pvalue",
        ]
        present = [c for c in cols if c in df.columns]
        return str(df[present].to_string(index=False, float_format="%.4f"))

    @staticmethod
    def _fmt_aggregation(df: pd.DataFrame, id_col: str) -> str:
        cols = [
            id_col,
            "att",
            "se",
            "ci_lower",
            "ci_upper",
            "cband_lower",
            "cband_upper",
            "pvalue",
        ]
        present = [c for c in cols if c in df.columns]
        return str(df[present].to_string(index=False, float_format="%.4f"))


# ======================================================================
# Minimal ggdid-compatible shim
# ======================================================================


class _CSReportLike:
    """Adapter that lets ``ggdid`` draw directly from a CSReport slice.

    ``ggdid`` dispatches on ``result.model_info['aggregation']`` and reads
    ``result.detail``, ``result.alpha``; this shim exposes exactly those
    attributes without recomputing bootstrap draws.
    """

    __slots__ = ("detail", "model_info", "estimate", "se", "alpha")

    def __init__(
        self,
        detail: pd.DataFrame,
        model_info: Dict[str, Any],
        estimate: float,
        se: float,
        meta: Dict[str, Any],
    ) -> None:
        self.detail = detail
        self.model_info = {**meta, **model_info}
        self.estimate = float(estimate)
        self.se = float(se)
        self.alpha = float(meta.get("alpha", 0.05))


# ======================================================================
# Formatting helpers (Markdown / LaTeX)
# ======================================================================


def _format_numeric_columns(
    df: pd.DataFrame,
    float_format: str = "%.4f",
) -> pd.DataFrame:
    """Return a copy of ``df`` with every numeric column formatted as a string.

    Integer-typed columns (e.g. relative_time, group, time) are preserved as
    plain integers so they don't render as ``3.0000``.  Boolean columns are
    rendered as ``True`` / ``False`` verbatim.
    """
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_float_dtype(s):
            # relative_time / group / time come through as float when mixed
            # with NaN; keep them integer-looking if they truly are ints.
            if s.dropna().apply(lambda x: float(x).is_integer()).all() and col in {
                "relative_time",
                "group",
                "time",
            }:
                out[col] = s.astype("Int64")
                continue
            out[col] = s.apply(
                lambda v: "" if pd.isna(v) else (float_format % float(v))
            )
    return out


def _df_to_booktabs(df: pd.DataFrame, float_format: str = "%.4f") -> str:
    """Jinja2-free LaTeX booktabs rendering of ``df``.

    Produces a minimal ``tabular`` block suitable for inclusion in a
    ``table`` float — left-aligns string columns, right-aligns numerics.
    """
    formatted = _format_numeric_columns(df, float_format)
    aligns = []
    for col in formatted.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            aligns.append("r")
        else:
            aligns.append("l")
    col_spec = "".join(aligns)

    # This single-pass escape is now the package-wide one in
    # ``output._format`` — it also covers "<" / ">", which matters because
    # p-value cells read "<0.001" and a bare "<" typesets as an inverted
    # exclamation mark under OT1.
    from ..output._format import latex_escape as _escape

    header = " & ".join(_escape(c) for c in formatted.columns) + " \\\\"
    body_rows = [
        " & ".join(_escape(v) for v in row) + " \\\\"
        for row in formatted.itertuples(index=False, name=None)
    ]
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        header,
        "\\midrule",
        *body_rows,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lines)


def _record_degradation(
    bucket: List[Dict[str, Any]],
    *,
    section: str,
    exc: BaseException,
    detail: str,
) -> None:
    """Warn + record a best-effort step that failed (CLAUDE.md §3.7).

    ``cs_report`` is an orchestration path: a broken balance table must
    not abort the estimate. But a step that silently vanishes reads as a
    step that passed, so every skip is warned about and recorded in
    ``report.degradations``.
    """
    from ..workflow._degradation import record_degradation

    record_degradation(bucket, section=section, exc=exc, detail=detail)


# ======================================================================
# Public entry point
# ======================================================================


def _pretrend_p_text(pt: Dict[str, Any], latex: bool = False) -> str:
    """The pre-test p-value(s) of a CS fit, each with its distribution.

    The headline ``pvalue`` is the Hotelling-F one unless the fit used
    ``parity=``; R ``did`` and Stata ``csdid`` print the chi2 one, so both
    are shown when the fit carries both.
    """
    p_f, p_chi2 = pt.get("pvalue_f"), pt.get("pvalue_chi2")
    if p_f is None or p_chi2 is None:
        p = pt.get("pvalue", float("nan"))
        return f"$p = {p:.4g}$" if latex else f"p = {p:.4g}"
    if latex:
        parts = [f"$p_F = {p_f:.4g}$", f"$p_{{\\chi^2}} = {p_chi2:.4g}$"]
    else:
        parts = [f"p (Hotelling F) = {p_f:.4g}", f"p (χ²) = {p_chi2:.4g}"]
    if pt.get("pvalue_method") == "chi2":
        parts.reverse()
    return "; ".join(parts)


@accepts_aliases(id="i", time="t", seed="random_state", cohort="g", first_treat="g")
@_conv.track_explicit
@weight_rule(
    "cs_report", data_arg="data_or_result", unit="i", zero="keep", bad="refuse"
)
def cs_report(
    data_or_result: Union[pd.DataFrame, CausalResult],
    y: Optional[str] = None,
    g: Optional[str] = None,
    t: Optional[str] = None,
    i: Optional[str] = None,
    x: Optional[List[str]] = None,
    weights: Optional[str] = None,
    estimator: str = "dr",
    control_group: str = "nevertreated",
    anticipation: int = 0,
    alpha: float = 0.05,
    n_boot: int = 1000,
    random_state: Optional[int] = 0,
    min_e: float = -np.inf,
    max_e: float = np.inf,
    rr_method: str = "smoothness",
    balance: bool = True,
    triangulate: bool = True,
    functional_form: bool = True,
    verbose: bool = True,
    save_to: Optional[str] = None,
    parity: Optional[str] = None,
) -> CSReport:
    """One-call staggered-DID workflow following Baker et al. (2026).

    Runs the eight-step "forward-engineering" recipe the practitioner's
    guide closes with (§6): define the target parameter, state the
    identification assumption *and generate evidence about it*, choose an
    estimation method, declare the inference frame, estimate, and probe
    sensitivity. ``report.forward_engineering_checklist()`` returns the
    steps and what was actually run for each.

    Parameters
    ----------
    data_or_result : pd.DataFrame | CausalResult
        Either a long-format panel (then ``y, g, t, i`` are required and
        :func:`callaway_santanna` is run first), or an already-fitted
        :func:`callaway_santanna` result.
    y, g, t, i : str, optional
        Outcome / cohort / time / unit id columns (required when
        ``data_or_result`` is a DataFrame).
    x : list of str, optional
        Covariates for conditional parallel trends.
    weights : str, optional
        Unit weights ω (a unit of weight zero counts as in
        :func:`callaway_santanna`). Changes the target parameter, not just precision
        — see :func:`statspai.did.callaway_santanna`.
    balance : bool, default True
        Run :func:`did_balance` on ``x`` (step 2 evidence: covariate
        balance in levels *and* changes). Ignored when ``x`` is empty or
        when a pre-fitted result is passed without the source panel.
    triangulate : bool, default True
        Also fit the other covariate strategies (regression adjustment,
        IPW, doubly robust) and report them side by side, as in the
        paper's Table 7 / Figure 4. Only meaningful with covariates.
    functional_form : bool, default True
        Run :func:`functional_form_test` (Roth and Sant'Anna 2023b): is
        parallel trends insensitive to how the outcome is scaled?
    estimator : {'dr', 'ipw', 'reg'}, default 'dr'
    control_group : {'nevertreated', 'notyettreated'}, default 'nevertreated'
    anticipation : int, default 0
    alpha : float, default 0.05
    n_boot : int, default 1000
        Multiplier-bootstrap replications for :func:`aggte`.
    random_state : int, default 0
        Seed for the bootstrap (set to ``None`` for non-reproducibility).
    min_e, max_e : float, default (-inf, inf)
        Event-time window passed to the dynamic aggregation.
    rr_method : {'smoothness', 'relative_magnitude'}, default 'smoothness'
        Sensitivity restriction handed to :func:`breakdown_m`.
    verbose : bool, default True
        If ``True``, print the report before returning.
    save_to : str, optional
        When set, treats the value as a *path prefix* and writes the
        report in every supported format in one call:

        - ``<prefix>.txt``   — fixed-width plain-text report
        - ``<prefix>.md``    — GitHub-flavoured Markdown
        - ``<prefix>.tex``   — booktabs LaTeX fragment
        - ``<prefix>.xlsx``  — multi-sheet workbook
        - ``<prefix>.png``   — 2×2 summary figure (only if matplotlib
          is installed; silently skipped otherwise)

        Missing parent directories are created on the fly.
    parity : {'r', 'stata'}, optional
        Fit and aggregate with the conventions of R ``did`` or Stata
        ``csdid``: forwarded to every :func:`callaway_santanna` fit the
        report runs (the headline fit and the estimator triangulation)
        and to every :func:`aggte` call. With a pre-fitted result,
        ``None`` keeps the fit's parity and a different one raises. Under
        ``parity='stata'`` the aggregations report analytic standard
        errors, as ``csdid``'s ``estat`` does, unless ``n_boot`` /
        ``random_state`` are passed (which then raises, because they
        contradict it). The functional-form test and the covariate
        balance table do not depend on these conventions.

        .. versionadded:: 1.40.1

    Returns
    -------
    CSReport
        Structured container; call ``.to_text()`` to re-render.

    Examples
    --------
    >>> import statspai as sp, numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for unit in range(80):
    ...     g = 4 if unit < 40 else 0             # cohort; 0 = never treated
    ...     for t in range(8):
    ...         post = g > 0 and t >= g
    ...         y = 0.3 * t + (2.0 if post else 0.0) + (unit % 5) + rng.normal()
    ...         rows.append((unit, t, g, y))
    >>> df = pd.DataFrame(rows, columns=["id", "t", "g", "y"])
    >>> rpt = sp.cs_report(df, y="y", g="g", t="t", i="id",
    ...                    n_boot=199, random_state=42, verbose=False)
    >>> type(rpt).__name__
    'CSReport'
    >>> rpt.dynamic["relative_time"].tolist()  # event study w/ uniform bands
    [-4, -3, -2, 0, 1, 2, 3]
    """
    # parity= goes to every fit and aggregation. Stata csdid's estat reports
    # analytic SEs, so under parity='stata' the bootstrap is requested only
    # when n_boot / random_state were passed (aggte then refuses them).
    _explicit = _conv.explicit_args()
    _parity_kw: Dict[str, Any] = {} if parity is None else {"parity": parity}
    _agg_kw: Dict[str, Any] = dict(_parity_kw)
    for _k, _v in (("n_boot", n_boot), ("random_state", random_state)):
        if parity != "stata" or _k in _explicit:
            _agg_kw[_k] = _v
    if isinstance(data_or_result, CausalResult):
        cs = data_or_result
        # Warn if the caller also supplied estimation-time arguments that
        # would normally run a fresh fit — they are silently ignored when
        # a pre-fitted result is passed, which is easy to misread as
        # "the report re-estimated under my new settings".
        import warnings as _warnings

        _shadowed: List[str] = []
        if y is not None:
            _shadowed.append(f"y={y!r}")
        if g is not None:
            _shadowed.append(f"g={g!r}")
        if t is not None:
            _shadowed.append(f"t={t!r}")
        if i is not None:
            _shadowed.append(f"i={i!r}")
        if x is not None:
            _shadowed.append(f"x={x!r}")
        if estimator != "dr":
            _shadowed.append(f"estimator={estimator!r}")
        if control_group != "nevertreated":
            _shadowed.append(f"control_group={control_group!r}")
        if anticipation != 0:
            _shadowed.append(f"anticipation={anticipation}")
        if _shadowed:
            _warnings.warn(
                "cs_report() received a pre-fitted CausalResult together "
                "with estimation-time arguments ("
                + ", ".join(_shadowed)
                + ") — those arguments are ignored and the pre-fitted "
                "result is used as-is.  Pass raw data instead if you "
                "want to re-estimate under the new settings.",
                stacklevel=2,
            )
        # aggte requires (group, time) in detail — that is the CS schema.
        # SA / BJS / dCDH use a different layout (relative_time only), so
        # passing one of those here would later fail deep inside aggte with
        # a cryptic KeyError.  Fail fast with an actionable message.
        required = {"group", "time", "att", "se", "relative_time"}
        have = set(cs.detail.columns) if cs.detail is not None else set()
        if not required.issubset(have):
            raise ValueError(
                "cs_report() requires a Callaway–Sant'Anna result (with "
                "'group' and 'time' columns in its detail frame).  "
                f"Got a result of method {cs.method!r} with columns "
                f"{sorted(have)}.  For Sun–Abraham or BJS results use "
                "honest_did() directly on the event study."
            )
    else:
        if y is None or g is None or t is None or i is None:
            raise ValueError(
                "When passing raw data, the 'y', 'g', 't', and 'i' column "
                "names must all be specified."
            )
        y_col, g_col, t_col, i_col = y, g, t, i
        cs = callaway_santanna(
            data_or_result,
            y=y_col,
            g=g_col,
            t=t_col,
            i=i_col,
            x=x,
            weights=weights,
            estimator=estimator,
            control_group=control_group,
            anticipation=anticipation,
            alpha=alpha,
            **_parity_kw,
        )

    # ------------------------------------------------------------------
    # Step 2 / Step 3 evidence (Baker et al. 2026)
    #
    # Only reachable when the caller handed us the panel: a pre-fitted
    # CausalResult does not carry the source data.
    # ------------------------------------------------------------------
    _panel = data_or_result if isinstance(data_or_result, pd.DataFrame) else None
    balance_res: Optional[Any] = None
    overlap_info: Dict[str, Any] = {}
    ff_info: Dict[str, Any] = {}
    triangulation = pd.DataFrame()
    degradations: List[Dict[str, Any]] = []

    if _panel is not None:
        if balance and x:
            try:
                from .balance import did_balance as _did_balance

                balance_res = _did_balance(
                    _panel,
                    x,
                    g=g_col,
                    t=t_col,
                    i=i_col,
                    weights=weights,
                    control_group=control_group,
                )
            except Exception as exc:
                _record_degradation(
                    degradations,
                    section="covariate balance (step 2)",
                    exc=exc,
                    detail="did_balance failed; the report omits the "
                    "levels/changes balance panels.",
                )

        if functional_form:
            try:
                from .functional_form import functional_form_test as _fft

                ff = _fft(
                    _panel,
                    y_col,
                    g=g_col,
                    t=t_col,
                    i=i_col,
                    x=x,
                    estimator=estimator,
                    control_group=control_group,
                    anticipation=anticipation,
                    alpha=alpha,
                )
                ff_info = {
                    "pvalue": float(getattr(ff, "pvalue", float("nan"))),
                    "statistic": float(getattr(ff, "statistic", float("nan"))),
                    "reject": bool(getattr(ff, "reject", False)),
                }
            except Exception as exc:
                _record_degradation(
                    degradations,
                    section="functional-form test (step 2)",
                    exc=exc,
                    detail="Roth-Sant'Anna (2023b) test skipped.",
                )

        if triangulate and x:
            # The paper reports RA / IPW / DR side by side (Table 7,
            # Figure 4) precisely because they can disagree: their
            # unweighted IPW estimate is less than half the RA one. A
            # single number hides that.
            rows: List[Dict[str, Any]] = []
            for est_name, label in (
                ("reg", "Regression adjustment"),
                ("ipw", "IPW"),
                ("dr", "Doubly robust"),
            ):
                try:
                    fit = callaway_santanna(
                        _panel,
                        y=y_col,
                        g=g_col,
                        t=t_col,
                        i=i_col,
                        x=x,
                        weights=weights,
                        estimator=est_name,
                        control_group=control_group,
                        anticipation=anticipation,
                        alpha=alpha,
                        **_parity_kw,
                    )
                    agg = aggte(fit, type="simple", alpha=alpha, **_agg_kw)
                    rows.append(
                        {
                            "estimator": est_name,
                            "label": label,
                            "att": float(agg.estimate),
                            "se": float(agg.se),
                            "ci_lower": float(agg.ci[0]),
                            "ci_upper": float(agg.ci[1]),
                        }
                    )
                except Exception as exc:
                    _record_degradation(
                        degradations,
                        section=f"estimator triangulation ({est_name})",
                        exc=exc,
                        detail=f"{label} fit failed; omitted from the "
                        "comparison table.",
                    )
            triangulation = pd.DataFrame(rows)

    # Overlap diagnostic (paper Figure 1) is available from the fit itself.
    _trimmed = cs.model_info.get("n_pscore_trimmed")
    if _trimmed is not None:
        overlap_info["n_pscore_trimmed"] = int(_trimmed)
        overlap_info["pscore_trim"] = cs.model_info.get("pscore_trim")

    # Four aggregations sharing the same seed for internal consistency.
    simple = aggte(cs, type="simple", alpha=alpha, **_agg_kw)
    dynamic = aggte(
        cs,
        type="dynamic",
        alpha=alpha,
        min_e=min_e,
        max_e=max_e,
        **_agg_kw,
    )
    group = aggte(cs, type="group", alpha=alpha, **_agg_kw)
    calendar = aggte(cs, type="calendar", alpha=alpha, **_agg_kw)

    simple_detail = simple.detail if simple.detail is not None else pd.DataFrame()
    dynamic_detail = dynamic.detail if dynamic.detail is not None else pd.DataFrame()
    group_detail = group.detail if group.detail is not None else pd.DataFrame()
    calendar_detail = calendar.detail if calendar.detail is not None else pd.DataFrame()

    # Breakdown M* for every post-treatment event time in the dynamic frame.
    if "relative_time" in dynamic_detail.columns:
        post_es = dynamic_detail[dynamic_detail["relative_time"] >= 0]
    else:  # pragma: no cover - defensive result-protocol fallback
        post_es = dynamic_detail.iloc[0:0]
    rr_rows: List[Dict[str, Any]] = []
    for _, row in post_es.iterrows():
        e_int = int(row["relative_time"])
        try:
            m_star = breakdown_m(dynamic, e=e_int, method=rr_method, alpha=alpha)
        except Exception as exc:  # pragma: no cover - defensive
            from ..core._fallback import warn_fallback

            warn_fallback(
                f"breakdown M at event time {e_int}",
                exc,
                "it is reported as NaN in the robustness table",
            )
            m_star = float("nan")
        rr_rows.append(
            {
                "relative_time": e_int,
                "att": float(row["att"]),
                "se": float(row["se"]),
                "breakdown_M_star": m_star,
                "robust_at_1_SE": (
                    m_star >= float(row["se"]) if row["se"] > 0 else False
                ),
            }
        )
    breakdown_df = pd.DataFrame(rr_rows)

    overall = {
        "estimate": float(simple.estimate),
        "se": float(simple.se),
        "ci_lower": float(simple.ci[0]),
        "ci_upper": float(simple.ci[1]),
        "pvalue": float(simple.pvalue),
    }

    meta = {
        "n_units": cs.model_info.get("n_units"),
        "n_periods": cs.model_info.get("n_periods"),
        "n_cohorts": cs.model_info.get("n_cohorts"),
        "alpha": alpha,
        "estimator": cs.model_info.get("estimator"),
        "control_group": cs.model_info.get("control_group"),
        "anticipation": cs.model_info.get("anticipation", 0),
        "n_boot": n_boot,
        "random_state": random_state,
        "rr_method": rr_method,
        # Step 2 of the forward-engineering recipe: say which assumption
        # is being imposed, in the report rather than in the reader's head.
        "parallel_trends": cs.model_info.get("parallel_trends"),
        "weighted": bool(cs.model_info.get("weighted")),
        "weights": cs.model_info.get("weights"),
        "covariates": list(x) if x else [],
    }

    report = CSReport(
        overall=overall,
        simple=simple_detail,
        dynamic=dynamic_detail,
        group=group_detail,
        calendar=calendar_detail,
        pretrend=cs.model_info.get("pretrend_test") or {},
        breakdown=breakdown_df,
        meta=meta,
        balance=balance_res,
        overlap=overlap_info,
        functional_form=ff_info,
        estimator_comparison=triangulation,
        degradations=degradations,
    )

    if verbose:
        print(report.to_text())

    if save_to is not None:
        _save_report_bundle(report, save_to, verbose=verbose)

    return report


def _save_report_bundle(
    report: CSReport,
    prefix: str,
    verbose: bool = False,
) -> Dict[str, str]:
    """Write ``report`` to every supported format under the given prefix.

    Returns a ``{format: path}`` dictionary of the files actually written,
    skipping any format whose optional dependency is missing.
    """
    import os
    import sys

    def _sys_modules() -> Any:
        return sys.modules

    # Expand a leading "~" / "~user" so `save_to='~/study/cs_v1'` works,
    # otherwise os.makedirs would create a literal "./~/study" directory.
    prefix = os.path.expanduser(str(prefix))
    parent = os.path.dirname(prefix)
    if parent:
        os.makedirs(parent, exist_ok=True)

    written: Dict[str, str] = {}

    txt_path = f"{prefix}.txt"
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(report.to_text())
    written["txt"] = txt_path

    md_path = f"{prefix}.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(report.to_markdown())
    written["md"] = md_path

    tex_path = f"{prefix}.tex"
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(report.to_latex())
    written["tex"] = tex_path

    try:
        xlsx_path = f"{prefix}.xlsx"
        report.to_excel(xlsx_path)
        written["xlsx"] = xlsx_path
    except ImportError:
        pass  # openpyxl / xlsxwriter missing — skip silently

    try:
        import matplotlib

        # Only switch to a non-interactive backend if nothing has been
        # set yet — calling matplotlib.use() after pyplot has been
        # imported is a warning-only no-op in modern matplotlib but
        # can surprise users running inside Jupyter.
        if "matplotlib.pyplot" not in _sys_modules():
            try:
                matplotlib.use("Agg")
            except Exception:
                pass  # already set — honour caller's choice
        fig, _ = report.plot()
        png_path = f"{prefix}.png"
        fig.savefig(png_path, dpi=110, bbox_inches="tight")
        # Free the figure so callers in a long loop don't accumulate memory.
        import matplotlib.pyplot as plt

        plt.close(fig)
        written["png"] = png_path
    except ImportError:
        pass

    if verbose:
        print("\nSaved report bundle:")
        for kind, path in written.items():
            print(f"  [{kind}] {path}")

    return written
