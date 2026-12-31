"""
Subgroup Heterogeneity Analysis with Forest Plot

Run treatment-effect estimation across user-defined subgroups and
present results in a forest plot.

This solves a common pain point: researchers manually split samples,
re-run regressions, and hand-assemble forest plots.  Now one call
does it all and includes an interaction-based test for heterogeneity.

Usage
-----
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> n = 400
>>> df = pd.DataFrame({
...     "female": rng.integers(0, 2, size=n),
...     "region": rng.integers(0, 4, size=n),
...     "age": rng.integers(22, 60, size=n),
...     "education": rng.normal(12, 3, size=n),
...     "experience": rng.normal(10, 5, size=n),
... })
>>> df["wage"] = (5.0 + 0.4 * df["education"] + 0.1 * df["experience"]
...               - 0.5 * df["female"] + rng.normal(size=n))
>>> result = sp.subgroup_analysis(
...     data=df,
...     formula="wage ~ education + experience",
...     x='education',
...     by={'Gender': 'female', 'Region': 'region'},
... )
>>> sorted(result.het_tests)
['Gender', 'Region']
>>> fig, ax = result.plot()
>>> text = result.summary()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases, accepts_formula_first
from .._deferred import stats
from .._input_validation import missing_named_columns
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ColumnNotFound


@dataclass
class SubgroupResult(ResultProtocolMixin):
    """Container for subgroup heterogeneity analysis.

    Returned by :func:`sp.subgroup_analysis`. Holds one row per subgroup
    in ``results_df``, the pooled ``overall_estimate`` / ``overall_se``
    and per-grouping interaction Wald tests in ``het_tests``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> df = pd.DataFrame({
    ...     "education": rng.normal(12, 3, size=n),
    ...     "experience": rng.normal(10, 5, size=n),
    ...     "female": rng.integers(0, 2, size=n),
    ... })
    >>> df["wage"] = (5.0 + 0.4 * df["education"] + 0.1 * df["experience"]
    ...               + 0.3 * df["female"] * df["education"]
    ...               + rng.normal(size=n))
    >>> res = sp.subgroup_analysis(
    ...     data=df,
    ...     formula="wage ~ education + experience",
    ...     x="education",
    ...     by={"Gender": "female"},
    ... )
    >>> type(res).__name__
    'SubgroupResult'
    >>> res.x
    'education'
    >>> "Gender" in res.het_tests
    True
    """

    results_df: pd.DataFrame
    """Columns: group_var, group_val, estimate, se, ci_lower, ci_upper,
    pvalue, nobs, label, note. A subgroup whose regression cannot be run
    (too few rows, or ``x`` / a control constant or collinear within it)
    keeps its row with NaN estimates and the reason in ``note``; ``note``
    is empty for the others."""

    x: str
    overall_estimate: float
    overall_se: float
    het_tests: Dict[str, Dict[str, float]]
    """Per group_var: chi2, pvalue, df."""

    def summary(self) -> str:
        lines = [
            "=" * 72,
            "  Subgroup Heterogeneity Analysis",
            "=" * 72,
            "",
            f"  Key variable:       {self.x}",
            f"  Overall estimate:   {self.overall_estimate: .4f} "
            f"({self.overall_se:.4f})",
            "",
        ]

        for gvar in self.results_df["group_var"].unique():
            sub = self.results_df[self.results_df["group_var"] == gvar]
            lines.append("-" * 72)
            lines.append(f"  Subgroups by: {gvar}")
            lines.append(
                f"  {'Group':<25s} {'Estimate':>10s} {'SE':>10s} "
                f"{'95% CI':>22s} {'N':>8s}"
            )
            lines.append("-" * 72)
            for _, row in sub.iterrows():
                if row.get("note"):
                    lines.append(
                        f"  {str(row['group_val']):<25s} no estimate: "
                        f"{row['note']}  (N = {int(row['nobs'])})"
                    )
                    continue
                stars = _stars(row["pvalue"])
                lines.append(
                    f"  {str(row['group_val']):<25s} "
                    f"{row['estimate']:>9.4f}{stars:<3s} "
                    f"({row['se']:>8.4f}) "
                    f"[{row['ci_lower']:>7.4f}, {row['ci_upper']:>7.4f}]  "
                    f"{int(row['nobs']):>7d}"
                )
            # Heterogeneity test
            if gvar in self.het_tests:
                ht = self.het_tests[gvar]
                lines.append(
                    f"\n  Heterogeneity test: "
                    f"chi2({ht['df']:.0f}) = {ht['chi2']:.3f}, "
                    f"p = {ht['pvalue']:.4f}"
                )
                if ht["pvalue"] < 0.05:
                    lines.append("  → Significant heterogeneity detected (p<0.05)")
                else:
                    lines.append("  → No significant heterogeneity (p≥0.05)")
            lines.append("")

        lines.append("=" * 72)
        lines.append("  * p<0.1, ** p<0.05, *** p<0.01")
        return "\n".join(lines)

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_latex(  # type: ignore[override]
        self,
        *,
        caption: Optional[str] = "Subgroup Heterogeneity Analysis",
        label: Optional[str] = None,
    ) -> str:
        """Export to LaTeX."""
        df = self.results_df
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{{caption}}}",
            r"\label{tab:heterogeneity}",
            r"\begin{tabular}{llcccr}",
            r"\hline\hline",
            r"Dimension & Subgroup & Estimate & Std.\ Error " r"& 95\% CI & N \\",
            r"\hline",
        ]
        for gvar in df["group_var"].unique():
            sub = df[df["group_var"] == gvar]
            first = True
            for _, row in sub.iterrows():
                stars = _stars_latex(row["pvalue"])
                dim_col = gvar if first else ""
                first = False
                if row.get("note"):
                    lines.append(
                        f"{dim_col} & {row['group_val']} & -- & -- & -- & "
                        f"{int(row['nobs']):,d} \\\\"
                    )
                    continue
                lines.append(
                    f"{dim_col} & {row['group_val']} & "
                    f"{row['estimate']:.4f}{stars} & "
                    f"({row['se']:.4f}) & "
                    f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}] & "
                    f"{int(row['nobs']):,d} \\\\"
                )
            # Add het test row
            if gvar in self.het_tests:
                ht = self.het_tests[gvar]
                lines.append(
                    f"& \\multicolumn{{4}}{{l}}"
                    f"{{Heterogeneity: $\\chi^2({ht['df']:.0f})"
                    f"={ht['chi2']:.3f}$, $p={ht['pvalue']:.4f}$}} "
                    r"& \\"
                )
            lines.append(r"\hline")

        lines += [
            r"\hline",
            r"\end{tabular}",
            r"\begin{tablenotes}",
            r"\footnotesize",
            r"\item *** p<0.01; ** p<0.05; * p<0.1",
            r"\item Heterogeneity tested via interaction-based Wald test.",
            r"\end{tablenotes}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    def plot(
        self,
        figsize: Optional[Tuple[float, float]] = None,
        title: Optional[str] = None,
        color: str = "#2C3E50",
        overall_color: str = "#E74C3C",
    ) -> Any:
        """
        Forest plot of subgroup estimates.

        Returns
        -------
        fig, ax
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required. pip install matplotlib")

        df = self.results_df
        groups = df["group_var"].unique()

        # Build label list with section headers
        labels: List[Any] = []
        positions: List[Any] = []
        is_header: List[bool] = []
        estimates: List[Any] = []
        ci_lo: List[Any] = []
        ci_hi: List[Any] = []
        colors: List[Any] = []

        pos: float = 0
        for gvar in groups:
            # Section header
            labels.append(f"By {gvar}")
            positions.append(pos)
            is_header.append(True)
            estimates.append(None)
            ci_lo.append(None)
            ci_hi.append(None)
            colors.append(None)
            pos += 1

            sub = df[df["group_var"] == gvar]
            for _, row in sub.iterrows():
                if row.get("note"):
                    # No estimate: keep the label, draw nothing.
                    labels.append(f"  {row['group_val']} (no estimate)")
                    positions.append(pos)
                    is_header.append(False)
                    estimates.append(None)
                    ci_lo.append(None)
                    ci_hi.append(None)
                    colors.append(None)
                    pos += 1
                    continue
                labels.append(f"  {row['group_val']}")
                positions.append(pos)
                is_header.append(False)
                estimates.append(row["estimate"])
                ci_lo.append(row["ci_lower"])
                ci_hi.append(row["ci_upper"])
                colors.append(color)
                pos += 1
            pos += 0.5  # gap between groups

        # Add overall
        labels.append("Overall")
        positions.append(pos)
        is_header.append(False)
        estimates.append(self.overall_estimate)
        t_crit = 1.96
        ci_lo.append(self.overall_estimate - t_crit * self.overall_se)
        ci_hi.append(self.overall_estimate + t_crit * self.overall_se)
        colors.append(overall_color)

        n_rows = len(labels)
        if figsize is None:
            figsize = (8, max(3, n_rows * 0.4))

        fig, ax = plt.subplots(figsize=figsize)

        for i in range(n_rows):
            if is_header[i]:
                ax.text(
                    ax.get_xlim()[0] if ax.get_xlim()[0] != 0 else -0.5,
                    positions[i],
                    labels[i],
                    fontsize=9,
                    fontweight="bold",
                    va="center",
                )
            elif estimates[i] is not None:
                ax.errorbar(
                    estimates[i],
                    positions[i],
                    xerr=[[estimates[i] - ci_lo[i]], [ci_hi[i] - estimates[i]]],
                    fmt="D" if labels[i] == "Overall" else "o",
                    color=colors[i],
                    markersize=6 if labels[i] == "Overall" else 5,
                    capsize=3,
                    linewidth=1.2,
                )

        ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.axvline(
            self.overall_estimate,
            color=overall_color,
            linewidth=0.6,
            linestyle=":",
            alpha=0.5,
        )

        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(f"Estimate of '{self.x}'")
        ax.set_title(
            title or "Subgroup Heterogeneity Analysis",
            fontsize=12,
        )
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        return fig, ax


def _stars(p: float) -> str:
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.1:
        return "*"
    return ""


def _stars_latex(p: float) -> str:
    if p < 0.01:
        return "^{***}"
    elif p < 0.05:
        return "^{**}"
    elif p < 0.1:
        return "^{*}"
    return ""


#: SE kinds the subgroup regressions implement (Stata ``regress`` meanings).
_SUBGROUP_SE_KINDS = ("nonrobust", "robust", "hc0", "hc1", "hc2", "hc3")


def _ols_vcov(
    X: np.ndarray, resid: np.ndarray, XtX_inv: np.ndarray, kind: str
) -> np.ndarray:
    """OLS covariance for a canonical SE kind; ``robust`` is HC1, as in Stata."""
    n, k = X.shape
    if kind == "nonrobust":
        _ret: np.ndarray = XtX_inv * (resid @ resid) / (n - k)
        return _ret
    from ..core._vcov import hc_vcov

    return hc_vcov(
        X, resid, hc_type="hc1" if kind == "robust" else kind, XtX_inv=XtX_inv
    )


def _subgroup_failure(df: pd.DataFrame, x_col: str, control_cols: List[str]) -> str:
    """Why the regression of a subgroup cannot be run (``''`` if it can)."""
    if len(df) < len(control_cols) + 5:
        return (
            f"{len(df)} complete rows, fewer than the "
            f"{len(control_cols) + 5} the regression needs"
        )
    X_vars = [x_col] + control_cols
    vals = df[X_vars].to_numpy(dtype=float)
    constant = [c for c, col in zip(X_vars, vals.T) if np.ptp(col) == 0]
    if x_col in constant:
        return f"{x_col!r} is constant within the subgroup"
    if constant:
        return (
            f"control(s) {constant} constant within the subgroup "
            "(collinear with the intercept)"
        )
    X = np.column_stack([np.ones(len(df)), vals])
    if _matrix_rank(X) < X.shape[1]:
        return "the regressors are collinear within the subgroup"
    return ""


def _quick_ols_full(
    data: pd.DataFrame,
    y_col: str,
    x_col: str,
    control_cols: List[str],
    robust: str = "hc1",
) -> Optional[Dict[str, Any]]:
    """Quick OLS with the requested SE kind, return key variable stats.

    ``robust`` used to be accepted by ``subgroup_analysis`` and ignored:
    every subgroup regression reported HC1. When the regression cannot be
    run the dict has NaN statistics and the reason in ``note``.
    """
    all_cols = list(set([y_col, x_col] + control_cols))
    df = data[all_cols].dropna()
    reason = _subgroup_failure(df, x_col, control_cols)
    if reason:
        nan = float("nan")
        return {
            "estimate": nan,
            "se": nan,
            "ci_lower": nan,
            "ci_upper": nan,
            "pvalue": nan,
            "nobs": len(df),
            "note": reason,
        }

    Y = df[y_col].values.astype(float)
    X_vars = [x_col] + control_cols
    X = np.column_stack([np.ones(len(df)), df[X_vars].values.astype(float)])
    n, k = X.shape

    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None

    params = XtX_inv @ X.T @ Y
    resid = Y - X @ params

    vcov = _ols_vcov(X, resid, XtX_inv, robust)

    se = np.sqrt(np.diag(vcov))
    beta_x = params[1]
    se_x = se[1]
    df_resid = n - k
    t_crit = stats.t.ppf(0.975, df_resid)
    p_val = 2 * stats.t.sf(abs(beta_x / se_x), df_resid)

    return {
        "estimate": beta_x,
        "se": se_x,
        "ci_lower": beta_x - t_crit * se_x,
        "ci_upper": beta_x + t_crit * se_x,
        "pvalue": p_val,
        "nobs": n,
        "note": "",
    }


def _interaction_het_test(
    data: pd.DataFrame,
    y_col: str,
    x_col: str,
    control_cols: List[str],
    group_col: str,
    robust: str = "hc1",
) -> Optional[Dict[str, float]]:
    """
    Wald test for heterogeneity via interaction terms.

    Runs Y ~ x + controls + group_dummies + x * group_dummies
    and tests H0: all interaction coefficients = 0.
    """
    df = data[[y_col, x_col, group_col] + control_cols].dropna()
    if len(df) < 20:
        return None

    groups = sorted(df[group_col].unique(), key=str)
    if len(groups) < 2:
        return None

    # Create dummies (drop first)
    interaction_names = []
    for g in groups[1:]:
        col_d = f"_d_{g}"
        col_int = f"_int_{g}"
        df[col_d] = (df[group_col] == g).astype(float)
        df[col_int] = df[col_d] * df[x_col]
        interaction_names.append(col_int)

    dummy_names = [f"_d_{g}" for g in groups[1:]]
    all_x = [x_col] + control_cols + dummy_names + interaction_names

    Y = df[y_col].values.astype(float)
    X = np.column_stack([np.ones(len(df)), df[all_x].values.astype(float)])
    n, k = X.shape

    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None

    params = XtX_inv @ X.T @ Y
    resid = Y - X @ params

    vcov = _ols_vcov(X, resid, XtX_inv, robust)

    # Indices of interaction terms (last len(interaction_names) columns)
    n_int = len(interaction_names)
    int_idx = list(range(k - n_int, k))

    beta_int = params[int_idx]
    V_int = vcov[np.ix_(int_idx, int_idx)]

    chi2, df_test, _ = wald_or_drop(
        beta_int, V_int, "sp.subgroup_analysis: the heterogeneity test"
    )
    if not df_test:
        return None
    p_val = stats.chi2.sf(chi2, df_test)
    # Small-sample version, as Stata `testparm` after `regress` and R
    # car::linearHypothesis(test = "F") report it: F = W / q on (q, n - k).
    f_stat = chi2 / df_test
    df_resid = n - k

    return {
        "chi2": chi2,
        "pvalue": p_val,
        "df": float(df_test),
        "F": f_stat,
        "pvalue_F": float(stats.f.sf(f_stat, df_test, df_resid)),
        "df_resid": float(df_resid),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@records_call("subgroup_analysis")
@accepts_formula_first()
@accepts_aliases(vce="robust")
def subgroup_analysis(
    data: pd.DataFrame,
    formula: str,
    x: str,
    by: Dict[str, str],
    robust: str = "hc1",
) -> SubgroupResult:
    """
    Run subgroup heterogeneity analysis with forest plot.

    Estimate the effect of *x* on *y* within each subgroup defined
    by the variables in *by*, and test for heterogeneity using
    interaction-based Wald tests.

    Parameters
    ----------
    data : DataFrame
        Analysis dataset.
    formula : str
        Regression formula, e.g. ``"wage ~ education + experience"``.
    x : str
        Key explanatory variable.
    by : dict[str, str]
        Mapping of *display name* → *column name* for grouping.
        Example: ``{'Gender': 'female', 'Region': 'region'}``.
    robust : str, default 'hc1'
        Standard error type for subgroup regressions.

    Returns
    -------
    SubgroupResult
        Container with ``.plot()``, ``.summary()``, ``.to_latex()``,
        ``.results_df``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> df = pd.DataFrame({
    ...     "female": rng.integers(0, 2, size=n),
    ...     "region": rng.integers(0, 3, size=n),
    ...     "education": rng.normal(12, 3, size=n),
    ...     "experience": rng.normal(10, 5, size=n),
    ... })
    >>> df["wage"] = (
    ...     5 + 0.4 * df["education"] + 0.1 * df["experience"]
    ...     - 0.5 * df["female"] + rng.normal(size=n)
    ... )
    >>> result = sp.subgroup_analysis(
    ...     data=df,
    ...     formula="wage ~ education + experience",
    ...     x='education',
    ...     by={'Gender': 'female', 'Region': 'region'},
    ... )
    >>> fig = result.plot()  # doctest: +SKIP
    >>> type(result).__name__
    'SubgroupResult'
    """
    from ..core._vcov_spec import parse_se_request
    from ..core.utils import parse_formula

    # Stata grammar; robust= used to be accepted and ignored (always HC1).
    robust = parse_se_request(
        robust, None, function="subgroup_analysis", supported=_SUBGROUP_SE_KINDS
    ).kind

    from .robustness_report import _require_plain_formula

    _require_plain_formula(formula, data, "subgroup_analysis")
    parsed = parse_formula(formula)
    y_col = parsed["dependent"]
    all_rhs = parsed["exogenous"]
    controls_base = [v for v in all_rhs if v != x]
    named = missing_named_columns({"y": y_col, "x": x}, data.columns)
    for col in controls_base:
        if col not in data.columns:
            named.setdefault(col if col not in named else f"formula:{col}", col)
    for display_name, col_name in by.items():
        if col_name not in data.columns:
            named[f"by[{display_name!r}]"] = col_name
    if named:
        raise ColumnNotFound.from_missing(
            named, list(data.columns), context="subgroup_analysis"
        )

    # Overall estimate
    overall = _quick_ols_full(data, y_col, x, controls_base, robust)
    if overall is None or overall["note"]:
        raise ValueError(
            "Overall regression failed"
            + (f": {overall['note']}." if overall is not None else ".")
        )

    rows = []
    het_tests = {}
    failed: List[str] = []

    for display_name, col_name in by.items():
        # Remove group column from controls if present
        ctrl_clean = [c for c in controls_base if c != col_name]

        groups = sorted(data[col_name].dropna().unique(), key=str)

        for g in groups:
            mask = data[col_name] == g
            sub_data = data.loc[mask]
            res = _quick_ols_full(sub_data, y_col, x, ctrl_clean, robust)
            if res is not None:
                res["group_var"] = display_name
                res["group_val"] = str(g)
                res["label"] = f"{display_name}: {g}"
                res["note"] = res.pop("note")  # last column
                rows.append(res)
                if res["note"]:
                    failed.append(f"{display_name}: {g} ({res['note']})")

        # Heterogeneity test
        ht = _interaction_het_test(
            data,
            y_col,
            x,
            ctrl_clean,
            col_name,
            robust,
        )
        if ht is not None:
            het_tests[display_name] = ht

    if not rows or all(r["note"] for r in rows):
        raise ValueError("No valid subgroup regressions succeeded.")
    if failed:
        import warnings

        warnings.warn(
            "subgroup_analysis: no estimate for "
            + "; ".join(failed)
            + ". These rows are kept in results_df with NaN estimates and "
            "the reason in the 'note' column.",
            UserWarning,
            stacklevel=2,
        )

    results_df = pd.DataFrame(rows)

    return SubgroupResult(
        results_df=results_df,
        x=x,
        overall_estimate=overall["estimate"],
        overall_se=overall["se"],
        het_tests=het_tests,
    )
