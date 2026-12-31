"""
Specification Curve Analysis (Multiverse Analysis)

Run all "reasonable" specifications of a regression model and visualize
how the key estimate varies across analytical choices.

Reference
---------
Simonsohn, U., Simmons, J. P., & Nelson, L. D. (2020).
Specification curve analysis. *Nature Human Behaviour*, 4(11), 1208–1214.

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
>>> result = sp.spec_curve(
...     data=df,
...     y='wage',
...     x='education',
...     controls=[[], ['experience'], ['experience', 'female']],
...     se_types=['nonrobust', 'hc1'],
... )
>>> result.n_specs                  # 3 control sets x 2 SE types
6
>>> fig, axes = result.plot()
>>> text = result.summary()
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import AssumptionWarning, ColumnNotFound, MethodIncompatibility

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SpecCurveResult(ResultProtocolMixin):
    """Holds all specification curve outputs.

    Returned by :func:`sp.spec_curve`. Carries one row per specification
    in ``results_df`` plus summary statistics (``median_estimate``,
    ``share_significant``, ``share_positive``) and a ``.plot()`` method
    producing the two-panel Simonsohn-Simmons-Nelson figure.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({
    ...     "education": rng.normal(12, 3, size=n),
    ...     "experience": rng.normal(10, 5, size=n),
    ...     "female": rng.integers(0, 2, size=n),
    ... })
    >>> df["wage"] = (5.0 + 0.4 * df["education"] + 0.1 * df["experience"]
    ...               - 0.5 * df["female"] + rng.normal(size=n))
    >>> res = sp.spec_curve(
    ...     data=df, y="wage", x="education",
    ...     controls=[[], ["experience"], ["experience", "female"]],
    ...     se_types=["nonrobust", "hc1"],
    ... )
    >>> type(res).__name__
    'SpecCurveResult'
    >>> res.n_specs                     # 3 control sets x 2 SE types
    6
    >>> res.results_df.shape[0] == res.n_specs
    True

    References
    ----------
    simonsohn2020specification
    """

    results_df: pd.DataFrame
    """One row per specification with columns:
    spec_id, estimate, se, ci_lower, ci_upper, pvalue, significant,
    plus one column per choice dimension."""

    x: str
    y: str
    n_specs: int
    median_estimate: float
    share_significant: float
    share_positive: float
    choice_dims: List[str]
    model_info: Dict[str, Any] = field(default_factory=dict)
    """``multiplicity``: the session count of specifications of ``y``
    (this curve's included), see ``core/_spec_counter.py``.
    ``dropped_specs``: the specifications that could not be estimated
    (linearly dependent regressors, too few observations), one dict per
    specification with its choices, the redundant columns (``collinear``)
    and the ``reason``."""

    # ---- pretty-print --------------------------------------------------

    def summary(self, alpha: float = 0.05) -> str:
        """Return a formatted text summary."""
        lines = [
            "=" * 72,
            "  Specification Curve Analysis",
            "  (Simonsohn, Simmons & Nelson, 2020)",
            "=" * 72,
            "",
            f"  Key variable:        {self.x}",
            f"  Outcome:             {self.y}",
            f"  Total specifications: {self.n_specs}",
            "",
            f"  Median estimate:     {self.median_estimate: .4f}",
            f"  Mean estimate:       {self.results_df['estimate'].mean(): .4f}",
            f"  Min estimate:        {self.results_df['estimate'].min(): .4f}",
            f"  Max estimate:        {self.results_df['estimate'].max(): .4f}",
            f"  Std. dev:            {self.results_df['estimate'].std(): .4f}",
            "",
            f"  Share significant (p<{alpha}): "
            f"{self.share_significant:.1%}  "
            f"({int(self.share_significant * self.n_specs)}/{self.n_specs})",
            f"  Share positive:      {self.share_positive:.1%}",
            "",
        ]
        left_out = self.model_info.get("dropped_specs") or []
        if left_out:
            lines.append(f"  Left out (not estimable): {len(left_out)}")
            reasons: Dict[str, int] = {}
            for d in left_out:
                key = f"[{d['subset']}; controls: {d['controls']}] {d['reason']}"
                reasons[key] = reasons.get(key, 0) + 1
            for key, count in list(reasons.items())[:8]:
                lines.append(f"    {count} x {key}")
            if len(reasons) > 8:
                lines.append(f"    ... and {len(reasons) - 8} more reasons")
            lines.append("")

        # Per-dimension breakdown
        lines.append("-" * 72)
        lines.append("  Estimates by analytical choice")
        lines.append("-" * 72)
        for dim in self.choice_dims:
            lines.append(f"\n  Dimension: {dim}")
            grp = self.results_df.groupby(dim)["estimate"]
            tbl = grp.agg(["count", "mean", "median", "std"]).reset_index()
            tbl.columns = [dim, "n", "mean", "median", "std"]
            for _, row in tbl.iterrows():
                lines.append(
                    f"    {row[dim]:<30s}  "
                    f"n={int(row['n']):>4d}  "
                    f"mean={row['mean']:>8.4f}  "
                    f"med={row['median']:>8.4f}"
                )

        lines.append("")
        lines.append("=" * 72)
        lines.append("  * p<0.1, ** p<0.05, *** p<0.01")
        return "\n".join(lines)

    # ---- export ---------------------------------------------------------

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_latex(  # type: ignore[override]
        self,
        *args: Any,
        caption: Optional[str] = "Specification Curve Summary",
        label: Optional[str] = None,
    ) -> str:
        """Export summary to a LaTeX table."""
        if args:
            if len(args) > 1:
                raise MethodIncompatibility(
                    "SpecCurveResult.to_latex() accepts at most one "
                    "positional caption",
                )
            if caption != "Specification Curve Summary":
                raise MethodIncompatibility(
                    "SpecCurveResult.to_latex() received caption both "
                    "positionally and by keyword",
                )
            caption = str(args[0])
        caption_text = caption or "Specification Curve Summary"
        label_text = label or "tab:spec_curve"
        df = self.results_df
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{{caption_text}}}",
            f"\\label{{{label_text}}}",
            r"\begin{tabular}{lc}",
            r"\hline\hline",
            f"Key variable & {self.x} \\\\",
            f"Outcome & {self.y} \\\\",
            r"\hline",
            f"Total specifications & {self.n_specs} \\\\",
            f"Median estimate & {self.median_estimate:.4f} \\\\",
            f"Mean estimate & {df['estimate'].mean():.4f} \\\\",
            f"[Min, Max] & [{df['estimate'].min():.4f}, "
            f"{df['estimate'].max():.4f}] \\\\",
            f"Share significant (p<0.05) & {self.share_significant:.1%} \\\\",
            f"Share positive & {self.share_positive:.1%} \\\\",
            r"\hline\hline",
            r"\end{tabular}",
            r"\begin{tablenotes}",
            r"\footnotesize",
            r"\item Simonsohn, Simmons \& Nelson (2020). "
            r"Specification curve analysis. \textit{Nature Human Behaviour}.",
            r"\end{tablenotes}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the full results DataFrame."""
        return self.results_df.copy()

    # ---- citation -------------------------------------------------------

    def cite(self, format: str = "bibtex") -> Any:
        bibtex = (
            "@article{simonsohn2020specification,\n"
            "  title={Specification curve analysis},\n"
            "  author={Simonsohn, Uri and Simmons, Joseph P "
            "and Nelson, Leif D},\n"
            "  journal={Nature Human Behaviour},\n"
            "  volume={4},\n"
            "  number={11},\n"
            "  pages={1208--1214},\n"
            "  year={2020},\n"
            "  publisher={Nature Publishing Group}\n"
            "}"
        )
        if format == "json":
            return {
                "citation_keys": ["simonsohn2020specification"],
                "bibtex": bibtex,
            }
        return bibtex

    # ---- plotting -------------------------------------------------------

    def plot(
        self,
        alpha: float = 0.05,
        color_sig: str = "#2C3E50",
        color_nonsig: str = "#BDC3C7",
        figsize: Optional[Tuple[float, float]] = None,
        title: Optional[str] = None,
        sort_by: str = "estimate",
    ) -> Tuple[Any, Tuple[Any, Any]]:
        """
        Draw the canonical two-panel specification curve plot.

        Top panel:  sorted point estimates with 95 % CIs,
                    coloured by significance.
        Bottom panel: indicator matrix showing which analytical
                      choices produced each specification.

        Parameters
        ----------
        alpha : float
            Significance threshold for colouring.
        color_sig, color_nonsig : str
            Colours for significant / non-significant estimates.
        figsize : tuple, optional
            Figure size (width, height). Auto-sized if *None*.
        title : str, optional
            Title for the top panel.
        sort_by : str
            Column to sort specifications by. Default ``'estimate'``.

        Returns
        -------
        fig, axes : matplotlib Figure and array of Axes
        """
        try:
            import matplotlib.gridspec as gridspec
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib required for plotting.  pip install matplotlib"
            )

        df = self.results_df.sort_values(sort_by).reset_index(drop=True)
        n = len(df)
        n_dims = len(self.choice_dims)

        # Auto-size
        if figsize is None:
            w = max(8, n * 0.06)
            h = 4 + n_dims * 0.55
            figsize = (min(w, 18), h)

        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(
            2,
            1,
            height_ratios=[3, max(n_dims, 1)],
            hspace=0.05,
        )

        # ---- Top panel: estimates + CIs --------------------------------
        ax_top = fig.add_subplot(gs[0])
        sig_mask = df["pvalue"] < alpha

        xs = np.arange(n)
        for i in range(n):
            c = color_sig if sig_mask.iloc[i] else color_nonsig
            ax_top.plot(
                [i, i],
                [df["ci_lower"].iloc[i], df["ci_upper"].iloc[i]],
                color=c,
                linewidth=0.6,
                alpha=0.7,
            )
            ax_top.plot(i, df["estimate"].iloc[i], "o", color=c, markersize=2.0)

        ax_top.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax_top.axhline(
            self.median_estimate,
            color="#E74C3C",
            linewidth=0.8,
            linestyle=":",
            label=f"Median = {self.median_estimate:.4f}",
        )
        ax_top.set_ylabel(f"Estimate of '{self.x}'")
        ax_top.set_xlim(-0.5, n - 0.5)
        ax_top.set_xticks([])
        ax_top.legend(fontsize=8, loc="upper left")
        if title:
            ax_top.set_title(title, fontsize=12)
        else:
            ax_top.set_title("Specification Curve Analysis", fontsize=12)

        for spine in ["top", "right", "bottom"]:
            ax_top.spines[spine].set_visible(False)

        # ---- Bottom panel: indicator matrix ----------------------------
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

        # Build category mapping per dimension
        y_ticks = []
        y_labels = []
        y_offset = 0.0

        for dim_idx, dim in enumerate(self.choice_dims):
            categories = sorted(df[dim].unique(), key=str)
            for cat_idx, cat in enumerate(categories):
                row_y = y_offset + cat_idx
                mask = df[dim].astype(str) == str(cat)
                idxs = xs[mask]
                colors = [color_sig if sig_mask.iloc[i] else color_nonsig for i in idxs]
                ax_bot.scatter(
                    idxs,
                    [row_y] * len(idxs),
                    c=colors,
                    s=4,
                    marker="|",
                    linewidths=0.6,
                )
                y_ticks.append(row_y)
                y_labels.append(str(cat))
            y_offset += len(categories) + 0.5  # gap between dims

        ax_bot.set_yticks(y_ticks)
        ax_bot.set_yticklabels(y_labels, fontsize=7)
        ax_bot.set_ylim(-0.5, y_offset)
        ax_bot.invert_yaxis()
        ax_bot.set_xlabel(f"Specifications (sorted by {sort_by})")

        for spine in ["top", "right"]:
            ax_bot.spines[spine].set_visible(False)

        # Add dimension labels on the right
        y_offset_label = 0.0
        for dim in self.choice_dims:
            cats = sorted(df[dim].unique(), key=str)
            mid = y_offset_label + (len(cats) - 1) / 2
            ax_bot.text(
                n + n * 0.01,
                mid,
                dim,
                fontsize=8,
                fontweight="bold",
                va="center",
                ha="left",
                clip_on=False,
            )
            y_offset_label += len(cats) + 0.5

        try:
            fig.tight_layout()
        except Exception:
            pass  # sharex axes can conflict with tight_layout
        return fig, (ax_top, ax_bot)


# ---------------------------------------------------------------------------
# Internal: run a single OLS specification
# ---------------------------------------------------------------------------


_FACTOR = re.compile(r"^\s*C\(\s*([^()]+?)\s*\)\s*$")


def _control_column(control: str) -> str:
    """The data column behind a control: ``C(col)`` names ``col``."""
    match = _FACTOR.match(control)
    return match.group(1) if match else control


def _expand_controls(df_clean: pd.DataFrame, controls: List[str]) -> List[str]:
    """Design columns of the controls, adding the indicators of every
    ``C(col)`` control to ``df_clean`` in place: one per level present in
    the sample but the first in sorted order, as Stata's ``i.col`` and a
    formula's ``C(col)`` do."""
    out: List[str] = []
    for control in controls:
        match = _FACTOR.match(control)
        if match is None:
            out.append(control)
            continue
        column = df_clean[match.group(1)]
        levels = sorted(pd.unique(column), key=lambda v: (str(type(v)), v))
        for level in levels[1:]:
            name = f"{control}[T.{level}]"
            df_clean[name] = (column == level).astype(float)
            out.append(name)
    return out


def _run_one_spec(
    data: pd.DataFrame,
    y: str,
    x: str,
    controls: List[str],
    se_type: str,
    cluster_var: Optional[str],
    subset_mask: Optional[pd.Series],
    subset_label: str,
    model_type: str,
    transform_y: Optional[Callable[[pd.Series], Any]],
    transform_label: str,
    fe: Optional[List[str]] = None,
    alpha: float = 0.05,
    dropped: Optional[List[Dict[str, Any]]] = None,
    collinear: str = "drop",
) -> Optional[Dict[str, Any]]:
    """Run a single specification and return results dict.

    ``None`` when the specification cannot be estimated; the reason is
    recorded in ``dropped`` (when given). A specification whose regressors
    are linearly dependent is one of them unless ``collinear='omit'``,
    which leaves the redundant controls out and estimates the rest.
    """
    fe = list(fe or [])
    df = data.copy()
    label = ", ".join(controls) if controls else "(none)"

    def _left_out(reason: str, redundant: Sequence[str] = ()) -> None:
        if dropped is not None:
            dropped.append(
                {
                    "controls": label,
                    "fe": ", ".join(fe) if fe else "(none)",
                    "se_type": se_type,
                    "subset": subset_label,
                    "y_transform": transform_label,
                    "collinear": list(redundant),
                    "reason": reason,
                }
            )

    # Apply subset
    if subset_mask is not None:
        df = df.loc[subset_mask].copy()

    if len(df) < 10:
        _left_out(f"too few observations (n = {len(df)}, at least 10 needed)")
        return None

    # Apply y-transform
    y_col = y
    if transform_y is not None:
        y_col = f"__{y}_transformed"
        df[y_col] = transform_y(df[y])
        # Drop NaN/inf from transform
        valid = np.isfinite(df[y_col])
        df = df.loc[valid]

    if len(df) < 10:
        _left_out(
            f"too few observations with a finite {transform_label} outcome "
            f"(n = {len(df)}, at least 10 needed)"
        )
        return None

    all_vars = [y_col, x] + [
        c for c in dict.fromkeys(_control_column(c) for c in controls)
    ]
    # The cluster column limits the sample of the clustered variance only:
    # regress y x drops no row for a missing cluster id, vce(cluster) does.
    if cluster_var and se_type == "cluster" and cluster_var not in all_vars:
        all_vars.append(cluster_var)
    all_vars += [f for f in fe if f not in all_vars]
    df_clean = df[all_vars].dropna()
    controls = _expand_controls(df_clean, controls)

    if len(df_clean) < len(controls) + 3:
        _left_out(
            f"too few complete observations (n = {len(df_clean)}) for "
            f"{len(controls) + 2} coefficients"
        )
        return None

    if fe:
        return _run_one_fe_spec(
            df_clean,
            y_col,
            x,
            controls,
            se_type,
            cluster_var,
            fe,
            subset_label,
            model_type,
            transform_label,
            alpha=alpha,
            dropped=dropped,
            collinear=collinear,
            label=label,
        )

    Y = df_clean[y_col].values.astype(float)
    X_vars = [x] + controls
    X_mat = np.column_stack(
        [
            np.ones(len(df_clean)),
            df_clean[X_vars].values.astype(float),
        ]
    )

    n, k = X_mat.shape

    # Linearly dependent regressors: np.linalg.inv raises only on an exactly
    # singular X'X; a numerically singular one (a control equal to a + b in
    # floating point) used to be inverted into meaningless numbers.
    from ..core._collinear import independent_columns

    kept, omitted = independent_columns(X_mat, ["Intercept", x] + list(controls))
    omitted_controls: List[str] = []
    if omitted:
        redundant = [o["variable"] for o in omitted]
        reason = "; ".join(f"{o['variable']}: {o['reason']}" for o in omitted)
        if collinear != "omit" or x in redundant:
            _left_out(reason, redundant)
            return None
        # Stata regress / fixest: leave the redundant controls out and
        # estimate the coefficient of x on the rest.
        omitted_controls = redundant
        X_mat = X_mat[:, kept]
        k = X_mat.shape[1]

    # Estimate OLS
    try:
        XtX_inv = np.linalg.inv(X_mat.T @ X_mat)
    except np.linalg.LinAlgError:
        _left_out("singular cross-product matrix")
        return None

    params = XtX_inv @ X_mat.T @ Y
    resid = Y - X_mat @ params

    # Standard errors
    if se_type == "nonrobust":
        sigma2 = np.sum(resid**2) / (n - k)
        vcov = sigma2 * XtX_inv
    elif se_type in ("hc1", "robust"):
        # HC1 robust SE
        u2 = resid**2
        meat = (X_mat * (u2)[:, None]).T @ X_mat * n / (n - k)
        vcov = XtX_inv @ meat @ XtX_inv
    elif se_type == "cluster" and cluster_var:
        clusters = df_clean[cluster_var].values
        unique_c = np.unique(clusters)
        G = len(unique_c)
        meat = np.zeros((k, k))
        for c in unique_c:
            idx = clusters == c
            Xc = X_mat[idx]
            uc = resid[idx]
            score = Xc.T @ uc
            meat += np.outer(score, score)
        # Small-sample correction
        correction = (G / (G - 1)) * ((n - 1) / (n - k))
        vcov = correction * XtX_inv @ meat @ XtX_inv
    else:
        # Fallback to HC1
        u2 = resid**2
        meat = (X_mat * (u2)[:, None]).T @ X_mat * n / (n - k)
        vcov = XtX_inv @ meat @ XtX_inv

    se = np.sqrt(np.diag(vcov))

    # Key variable is index 1 (index 0 is intercept)
    beta_x = params[1]
    se_x = se[1]
    # Stata regress: t(n - k), or t(G - 1) with vce(cluster)
    df_resid = G - 1 if (se_type == "cluster" and cluster_var) else n - k
    t_stat = beta_x / se_x if se_x > 0 else np.inf
    p_val = 2 * stats.t.sf(abs(t_stat), df_resid)
    t_crit = stats.t.ppf(1 - alpha / 2, df_resid)

    # R-squared
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((Y - Y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    row = {
        "estimate": beta_x,
        "se": se_x,
        "ci_lower": beta_x - t_crit * se_x,
        "ci_upper": beta_x + t_crit * se_x,
        "pvalue": p_val,
        "tstat": t_stat,
        "nobs": n,
        "r_squared": r2,
        "controls": label,
        "se_type": se_type,
        "subset": subset_label,
        "model": model_type,
        "y_transform": transform_label,
        "fe": "(none)",
    }
    if collinear == "omit":
        row["omitted_controls"] = ", ".join(omitted_controls)
    return row


def _run_one_fe_spec(
    df_clean: pd.DataFrame,
    y_col: str,
    x: str,
    controls: List[str],
    se_type: str,
    cluster_var: Optional[str],
    fe: List[str],
    subset_label: str,
    model_type: str,
    transform_label: str,
    alpha: float = 0.05,
    dropped: Optional[List[Dict[str, Any]]] = None,
    collinear: str = "drop",
    label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """One specification with absorbed fixed effects, as Stata ``reghdfe``.

    Singletons are dropped and the absorbed levels charged to the degrees of
    freedom as ``reghdfe`` does; ``nonrobust`` is ``vce(unadjusted)``,
    ``hc1`` ``vce(robust)`` and ``cluster`` ``vce(cluster c)`` (fixed
    effects nested in the cluster not charged, t with G - 1 df).
    """
    from ..panel.hdfe import absorb_ols

    if label is None:
        label = ", ".join(controls) if controls else "(none)"
    Y = df_clean[y_col].to_numpy(dtype=float)
    X = df_clean[[x] + controls].to_numpy(dtype=float)
    fe_frame = df_clean[fe].reset_index(drop=True)
    cl = (
        df_clean[cluster_var].to_numpy()
        if se_type == "cluster" and cluster_var
        else None
    )
    try:
        out = absorb_ols(Y, X, fe_frame, cluster=cl, return_absorber=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if dropped is not None:
            dropped.append(
                {
                    "controls": label,
                    "fe": ", ".join(fe),
                    "se_type": se_type,
                    "subset": subset_label,
                    "y_transform": transform_label,
                    "collinear": [],
                    "reason": f"the absorbed regression failed ({exc})",
                }
            )
        return None
    if 0 in out["omitted"]:
        # x is collinear with the fixed effects
        if dropped is not None:
            dropped.append(
                {
                    "controls": label,
                    "fe": ", ".join(fe),
                    "se_type": se_type,
                    "subset": subset_label,
                    "y_transform": transform_label,
                    "collinear": [x],
                    "reason": f"{x}: collinear with the fixed effects",
                }
            )
        return None
    n = int(out["n"])
    resid = out["resid"]
    if se_type in ("hc1", "robust"):
        ab = out["absorber"]
        kept = [j for j in range(X.shape[1]) if j not in set(out["omitted"])]
        Xw = ab.demean(X)[:, kept]
        XtX_inv = np.linalg.inv(Xw.T @ Xw)
        meat = (Xw * (resid**2)[:, None]).T @ Xw
        V = (n / out["df_resid"]) * XtX_inv @ meat @ XtX_inv
        se_x = float(np.sqrt(V[0, 0]))
        dof = int(out["df_resid"])
    else:
        se_x = float(out["se"][0])
        if cl is not None:
            dof = len(np.unique(cl[out["absorber"].keep_mask])) - 1
        else:
            dof = int(out["df_resid"])
    beta_x = float(out["coef"][0])
    t_stat = beta_x / se_x if se_x > 0 else np.inf
    p_val = 2 * stats.t.sf(abs(t_stat), dof)
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    keep = out["absorber"].keep_mask
    Yk = Y[keep]
    ss_tot = float(np.sum((Yk - Yk.mean()) ** 2))
    r2 = 1 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else np.nan
    row = {
        "estimate": beta_x,
        "se": se_x,
        "ci_lower": beta_x - t_crit * se_x,
        "ci_upper": beta_x + t_crit * se_x,
        "pvalue": p_val,
        "tstat": t_stat,
        "nobs": n,
        "r_squared": r2,
        "controls": label,
        "se_type": se_type,
        "subset": subset_label,
        "model": model_type,
        "y_transform": transform_label,
        "fe": ", ".join(fe),
    }
    if collinear == "omit":
        # Controls the fixed effects absorb are always left out here (as
        # reghdfe does); this column names them.
        row["omitted_controls"] = ", ".join(
            controls[j - 1] for j in sorted(out["omitted"]) if j >= 1
        )
    return row


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_SE_TYPES = frozenset({"nonrobust", "hc1", "robust", "cluster"})
#: Spellings the rest of the package uses for the same variances.
_SE_ALIASES = {"classical": "nonrobust", "iid": "nonrobust"}


@accepts_aliases(cluster="cluster_var", covariates="controls")
def spec_curve(
    data: pd.DataFrame,
    y: str,
    x: str,
    controls: Optional[List[List[str]]] = None,
    se_types: Optional[List[str]] = None,
    subsets: Optional[Dict[str, Optional[pd.Series]]] = None,
    cluster_var: Optional[str] = None,
    y_transforms: Optional[Dict[str, Optional[Callable[[pd.Series], Any]]]] = None,
    alpha: float = 0.05,
    fe: Optional[List[List[str]]] = None,
    collinear: str = "drop",
) -> SpecCurveResult:
    """
    Run a specification curve analysis.

    Enumerate all combinations of analytical choices and estimate the
    effect of *x* on *y* under each.  Returns a :class:`SpecCurveResult`
    with a ``.plot()`` method producing the canonical two-panel figure
    from Simonsohn, Simmons & Nelson (2020).

    Parameters
    ----------
    data : DataFrame
        Analysis dataset.
    y : str
        Outcome variable column name.
    x : str
        Key explanatory variable of interest.
    controls : list of list of str, optional
        Each inner list is one control-set specification.
        Example: ``[[], ['age'], ['age', 'female']]``. ``'C(col)'`` enters
        the column as a factor: an indicator for each level present in the
        specification's sample but the first in sorted order (Stata's
        ``i.col``).
        If *None*, defaults to ``[[]]`` (no controls only).
    se_types : list of str, optional
        Standard-error types to iterate over.
        Options: ``'nonrobust'`` (or ``'classical'`` / ``'iid'``),
        ``'hc1'`` (or ``'robust'``),
        ``'cluster'`` (requires *cluster_var*).
        Default: ``['nonrobust', 'hc1']``.
    subsets : dict[str, Series | None], optional
        Named sub-samples.  Keys are labels; values are boolean
        ``pd.Series`` masks aligned with *data*.  ``None`` means the
        full sample.  Default: ``{'Full Sample': None}``.
    cluster_var : str, optional
        Column for clustered SEs.  Automatically adds ``'cluster'``
        to *se_types* if provided and not already present. Rows with a
        missing cluster id are left out of the clustered specifications
        only, as Stata ``regress, vce(cluster)`` does.
    y_transforms : dict[str, callable], optional
        Named outcome transformations.
        Example: ``{'Level': None, 'Log': np.log}``.
        Default: ``{'Level': None}``.
        ``None`` value means no transform.
    alpha : float, default 0.05
        Significance threshold; ``ci_lower`` / ``ci_upper`` are
        ``1 - alpha`` intervals.
    fe : list of list of str, optional
        Fixed-effect sets, one choice dimension like *controls*: each inner
        list names the columns absorbed in that specification (``[]`` = none),
        e.g. ``[[], ['firm'], ['firm', 'year']]``. Specifications with fixed
        effects are estimated as Stata ``reghdfe`` (singletons dropped,
        absorbed levels charged to the degrees of freedom, those nested in
        the cluster not). Default: ``[[]]``.
    collinear : {'drop', 'omit'}, default 'drop'
        What to do with a specification whose controls are linearly
        dependent in its sample, for instance a dummy that is constant in
        a subset. ``'drop'`` leaves the specification off the curve.
        ``'omit'`` leaves the redundant controls out and estimates the
        coefficient of ``x`` on the rest, as Stata ``regress`` and R
        ``fixest`` do; ``results_df['omitted_controls']`` names them.
        Either way a specification that cannot be estimated is listed in
        ``model_info['dropped_specs']`` with its reason, and a warning
        says so.

    Returns
    -------
    SpecCurveResult
        Container with ``.plot()``, ``.summary()``, ``.to_latex()``,
        ``.results_df`` (DataFrame of all specifications).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> df = pd.DataFrame({
    ...     "female": rng.integers(0, 2, size=n),
    ...     "education": rng.normal(12, 3, size=n),
    ...     "experience": rng.normal(10, 5, size=n),
    ... })
    >>> df["wage"] = (
    ...     5 + 0.4 * df["education"] + 0.1 * df["experience"]
    ...     - 0.5 * df["female"] + rng.normal(size=n)
    ... )
    >>> result = sp.spec_curve(
    ...     data=df,
    ...     y='wage',
    ...     x='education',
    ...     controls=[
    ...         [],
    ...         ['experience'],
    ...         ['experience', 'female'],
    ...     ],
    ...     se_types=['nonrobust', 'hc1'],
    ...     subsets={
    ...         'Full': None,
    ...         'Male': df['female'] == 0,
    ...     },
    ... )
    >>> fig = result.plot()  # doctest: +SKIP
    >>> type(result).__name__
    'SpecCurveResult'
    """
    # ---- defaults -------------------------------------------------------
    if controls is None:
        controls = [[]]
    elif isinstance(controls, str) or (
        len(controls) > 0 and all(isinstance(c, str) for c in controls)
    ):
        # A flat list of names has two plausible readings; neither is safe
        # to guess, and the old code crashed on it with a bare TypeError.
        flat = [controls] if isinstance(controls, str) else list(controls)
        raise MethodIncompatibility(
            "controls= takes a list of control *sets* (one per "
            f"specification), not a flat list of column names: got {flat!r}.",
            recovery_hint=(
                f"All together in one specification: controls=[{flat!r}]; "
                "each alone, plus none: controls="
                f"{[[]] + [[c] for c in flat]!r}."
            ),
            diagnostics={"controls": flat},
        )
    else:
        controls = [[c] if isinstance(c, str) else list(c) for c in controls]
    if se_types is None:
        se_types = ["nonrobust", "hc1"]
    if subsets is None:
        subsets = {"Full Sample": None}
    if y_transforms is None:
        y_transforms = {"Level": None}
    if fe is None:
        fe = [[]]
    fe = [[f] if isinstance(f, str) else list(f) for f in fe]
    named: Dict[str, Any] = {"y": y, "x": x, "cluster_var": cluster_var}
    for i, ctrl_set in enumerate(controls):
        ctrl_list = [ctrl_set] if isinstance(ctrl_set, str) else list(ctrl_set)
        for j, col in enumerate(ctrl_list):
            named[f"controls[{i}][{j}]"] = _control_column(col)
    check_columns(data, named, function="spec_curve")
    missing_fe = sorted({f for fs in fe for f in fs} - set(data.columns))
    if missing_fe:
        fe_named = {
            f"fe[{i}][{j}]": f
            for i, fs in enumerate(fe)
            for j, f in enumerate(fs)
            if f not in data.columns
        }
        raise ColumnNotFound.from_missing(
            fe_named,
            list(data.columns),
            context="spec_curve",
            extra_diagnostics={"missing": missing_fe},
        )

    se_types = [_SE_ALIASES.get(str(s).lower(), str(s).lower()) for s in se_types]
    unknown = sorted({s for s in se_types if s not in _SE_TYPES})
    if unknown:
        # An unknown name used to fall through to HC1 (classical with fe=).
        raise MethodIncompatibility(
            f"spec_curve: unknown se_types {unknown}.",
            diagnostics={"unknown": unknown, "allowed": sorted(_SE_TYPES)},
            recovery_hint=(
                "Use 'nonrobust' (or 'classical'), 'hc1' (or 'robust') or " "'cluster'."
            ),
        )
    if collinear not in ("drop", "omit"):
        raise MethodIncompatibility(
            f"spec_curve: collinear={collinear!r} is not recognised.",
            recovery_hint="Use collinear='drop' or collinear='omit'.",
            diagnostics={"collinear": collinear},
        )
    if "cluster" in se_types and not cluster_var:
        # It used to be dropped without a word.
        raise MethodIncompatibility(
            "spec_curve: se_types includes 'cluster' but cluster_var is not set.",
            recovery_hint="Pass cluster_var=<column>, or drop 'cluster'.",
        )

    # Auto-add cluster SE type
    if cluster_var and "cluster" not in se_types:
        se_types = list(se_types) + ["cluster"]

    # ---- enumerate all combinations -------------------------------------
    all_results = []
    dropped_specs: List[Dict[str, Any]] = []
    spec_id = 0

    for (
        ctrl_set,
        fe_set,
        se_type,
        (sub_label, sub_mask),
        (tf_label, tf_func),
    ) in product(
        controls,
        fe,
        se_types,
        subsets.items(),
        y_transforms.items(),
    ):
        res = _run_one_spec(
            data=data,
            y=y,
            x=x,
            controls=ctrl_set,
            se_type=se_type,
            cluster_var=cluster_var,
            subset_mask=sub_mask,
            subset_label=sub_label,
            model_type="OLS",
            transform_y=tf_func,
            transform_label=tf_label,
            fe=fe_set,
            alpha=alpha,
            dropped=dropped_specs,
            collinear=collinear,
        )
        if res is not None:
            res["spec_id"] = spec_id
            all_results.append(res)
            spec_id += 1

    if dropped_specs:
        # These used to vanish from the curve without a word, changing
        # n_specs and share_significant.
        shown = "; ".join(
            f"[controls: {d['controls']}, fe: {d['fe']}, subset: {d['subset']}] "
            f"{d['reason']}"
            for d in dropped_specs[:5]
        )
        more = f" (and {len(dropped_specs) - 5} more)" if len(dropped_specs) > 5 else ""
        only_dependence = all(d["collinear"] for d in dropped_specs)
        why = (
            " because their regressors are linearly dependent"
            if only_dependence
            else ""
        )
        warnings.warn(
            AssumptionWarning(
                f"spec_curve: {len(dropped_specs)} specification(s) left out"
                f"{why}: {shown}{more}.",
                recovery_hint=(
                    "Remove the redundant control from that control set, "
                    "pass collinear='omit' to estimate the specification "
                    "without it, or see result.model_info['dropped_specs']."
                ),
                diagnostics={"n_dropped": len(dropped_specs)},
            ),
            stacklevel=2,
        )

    if not all_results:
        raise ValueError(
            "No valid specification could be estimated. "
            "Check that your data, variable names, and subsets are correct."
        )

    results_df = pd.DataFrame(all_results)

    # Significance flag
    results_df["significant"] = results_df["pvalue"] < alpha

    # ---- determine which choice dimensions vary -------------------------
    choice_dims = []
    for col in ["controls", "fe", "se_type", "subset", "y_transform"]:
        if results_df[col].nunique() > 1:
            choice_dims.append(col)
    # Always show at least controls
    if not choice_dims:
        choice_dims = ["controls"]

    n_specs = len(results_df)

    out = SpecCurveResult(
        results_df=results_df,
        x=x,
        y=y,
        n_specs=n_specs,
        median_estimate=float(results_df["estimate"].median()),
        share_significant=float(results_df["significant"].mean()),
        share_positive=float((results_df["estimate"] > 0).mean()),
        choice_dims=choice_dims,
    )
    out.model_info["dropped_specs"] = dropped_specs
    from ..core._design_guardrails import record_search

    record_search(
        out,
        data,
        y,
        [
            "sp.spec_curve|" + "|".join(str(r[c]) for c in _SPEC_KEY_COLUMNS)
            for r in all_results
        ],
    )
    return out


#: The choice columns that identify one specification of the curve.
_SPEC_KEY_COLUMNS = ("controls", "fe", "se_type", "subset", "y_transform")
