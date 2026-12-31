"""
Oaxaca-Blinder and Gelbach decomposition estimators.

Implements:
- Threefold Oaxaca-Blinder decomposition (Blinder 1973, Oaxaca 1973)
  with Neumark (1988), Cotton (1988), and Reimers (1983) reference weights.
- Gelbach (2016) sequential decomposition of omitted variable bias.

All estimation uses numpy/scipy only (no statsmodels dependency).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._critical import wald_intervals
from ..core._linalg import lstsq as _lstsq
from ..core._vcov_spec import cluster_from_vce
from ..exceptions import MethodIncompatibility
from ._common import add_constant as _add_constant
from ._common import sig_stars as _significance_stars
from ._common import wls as _ols_wls
from ._results import DecompResultMixin

# ════════════════════════════════════════════════════════════════════════
# Internal OLS helper (delegates to _common.wls for HC1 + QR stability)
# ════════════════════════════════════════════════════════════════════════


def _ols(
    y: np.ndarray,
    X: np.ndarray,
    robust: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    OLS with HC1 robust variance (``robust=True``) or the classical
    ``s^2 (X'X)^{-1}``. Thin wrapper around ``_common.wls``.
    """
    return _ols_wls(y, X, w=None, robust=robust)


# ════════════════════════════════════════════════════════════════════════
# OaxacaResult
# ════════════════════════════════════════════════════════════════════════


class OaxacaResult(DecompResultMixin):
    """
    Result container for Oaxaca-Blinder decomposition.

    Attributes
    ----------
    overall : dict
        Keys: ``'gap'``, ``'explained'``, ``'unexplained'``,
        ``'explained_se'``, ``'unexplained_se'``,
        ``'unexplained_a'``, ``'unexplained_b'`` (the two halves of the
        unexplained part under ``reference``), and the threefold
        decomposition ``'endowments'`` / ``'coefficients'`` /
        ``'interaction'`` (with ``*_se``), which uses Group B's
        coefficients for the endowments and sums to ``'gap'``.
    detailed : pd.DataFrame
        Variable-level decomposition with columns ``contribution``,
        ``se``, ``pct_of_explained``.
    group_stats : dict
        Per-group means, coefficients, standard errors, sample sizes.
    reference : str or int
        Reference weight specification used.
    means : str
        ``'fixed'`` or ``'stochastic'``, the treatment of the covariate
        means in the standard errors.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.oaxaca(
    ...     data=sp.cps_wage(), y="log_wage", group="female",
    ...     x=["education", "experience", "tenure"], reference=0)
    >>> isinstance(res, sp.OaxacaResult)
    True
    >>> bool({"gap", "explained", "unexplained"}.issubset(res.overall))
    True
    >>> "contribution" in res.detailed.columns
    True
    >>> print(res.summary())  # doctest: +SKIP
    """

    #: level of the intervals in :attr:`group_means` (set by ``sp.oaxaca``)
    alpha: float = 0.05
    method_name = "Oaxaca-Blinder Decomposition"
    bib_keys = (
        "blinder1973wage",
        "oaxaca1973male",
        "neumark1988employers",
        "cotton1988estimation",
        "reimers1983labor",
        "jann2008blinder",
        "oaxaca2025meets",
    )

    def __init__(
        self,
        overall: Dict[str, float],
        detailed: pd.DataFrame,
        group_stats: Dict[str, Any],
        reference: Union[str, int],
        var_names: List[str],
        means: str = "fixed",
        vce: str = "robust",
    ):
        self.means = means
        self.vce = vce
        self.overall = overall
        self.detailed = detailed
        self.group_stats = group_stats
        self.reference = reference
        self.var_names = var_names

    def _group_labels(self) -> List[str]:
        """``<column>=<value>`` of Group A and Group B."""
        values = self.group_stats.get("group_values", (0, 1))
        return [f"{self.group_stats['group_var']}={v}" for v in values]

    @property
    def group_means(self) -> pd.DataFrame:
        """Mean outcome of each group and their difference, with the
        standard errors Stata's ``oaxaca`` prints on its ``group_1``,
        ``group_2`` and ``difference`` lines.

        The mean is the prediction ``xbar' b`` of the group's own
        regression. With ``means='fixed'`` its variance is ``xbar' V(b)
        xbar``; with ``means='stochastic'`` ``b' V(xbar) b`` is added.
        """
        gs, o = self.group_stats, self.overall
        est = np.array([gs["mean_a"], gs["mean_b"], o["gap"]], dtype=float)
        se = np.array([gs["mean_a_se"], gs["mean_b_se"], o["gap_se"]], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se > 0, est / se, np.nan)
        crit = float(stats.norm.ppf(1 - self.alpha / 2))
        return pd.DataFrame(
            {
                "estimate": est,
                "se": se,
                "z": z,
                "pvalue": 2 * stats.norm.sf(np.abs(z)),
                "ci_lower": est - crit * se,
                "ci_upper": est + crit * se,
            },
            index=[*self._group_labels(), "difference"],
        )

    # ── Pretty text summary ──────────────────────────────────────────

    def summary(self) -> str:
        """Return formatted decomposition summary."""
        o = self.overall
        gs = self.group_stats

        gap = o["gap"]
        expl = o["explained"]
        unex = o["unexplained"]
        expl_se = o["explained_se"]
        unex_se = o["unexplained_se"]

        expl_z = expl / expl_se if expl_se > 0 else 0.0
        unex_z = unex / unex_se if unex_se > 0 else 0.0
        expl_p = 2 * stats.norm.sf(abs(expl_z))
        unex_p = 2 * stats.norm.sf(abs(unex_z))

        expl_pct = (expl / gap * 100) if gap != 0 else float("nan")
        unex_pct = (unex / gap * 100) if gap != 0 else float("nan")

        ref_label = (
            f"Group {self.reference}"
            if isinstance(self.reference, int)
            else self.reference.capitalize()
        )

        lines: list[str] = []
        w = 58
        lines.append("━" * w)
        lines.append("  Oaxaca-Blinder Decomposition")
        lines.append("━" * w)
        lines.append(
            f"  Group A ({self._group_labels()[0]}): "
            f"mean {gs['y_var']} = {gs['mean_a']:.4f}"
            f" (SE {gs['mean_a_se']:.4f})    N = {gs['n_a']}"
        )
        lines.append(
            f"  Group B ({self._group_labels()[1]}): "
            f"mean {gs['y_var']} = {gs['mean_b']:.4f}"
            f" (SE {gs['mean_b_se']:.4f})    N = {gs['n_b']}"
        )
        lines.append(f"  Raw gap:            {gap:.4f}   SE={o['gap_se']:.4f}")
        lines.append("")
        lines.append(f"  Decomposition (reference: {ref_label}):")
        lines.append("  " + "─" * (w - 4))

        lines.append(
            f"  Explained:          {expl:>10.4f}{_significance_stars(expl_p):<4s}"
            f"  ({expl_pct:>5.1f}% of gap)   SE={expl_se:.4f}"
        )
        lines.append(
            f"  Unexplained:        {unex:>10.4f}{_significance_stars(unex_p):<4s}"
            f"  ({unex_pct:>5.1f}% of gap)   SE={unex_se:.4f}"
        )

        # The two halves of the unexplained part under this reference
        if "unexplained_a" in o and "unexplained_b" in o:
            ua = o["unexplained_a"]
            ub = o["unexplained_b"]
            lines.append("")
            lines.append("  Unexplained part, by group:")
            lines.append("  " + "─" * (w - 4))
            lines.append(f"  Group A vs reference: {ua:>8.4f}")
            lines.append(f"  Reference vs Group B: {ub:>8.4f}")

        # Threefold decomposition (Group B's coefficients price the
        # endowments; it does not depend on the reference)
        if all(k in o for k in ("endowments", "coefficients", "interaction")):
            lines.append("")
            lines.append("  Threefold decomposition:")
            lines.append("  " + "─" * (w - 4))
            for label, key in (
                ("Endowments", "endowments"),
                ("Coefficients", "coefficients"),
                ("Interaction", "interaction"),
            ):
                se_k = o.get(f"{key}_se")
                se_txt = f"   SE={se_k:.4f}" if se_k is not None else ""
                lines.append(f"  {label + ':':<20s}{o[key]:>10.4f}{se_txt}")

        lines.append("")
        vce_used = getattr(self, "vce", "robust")
        fixed = getattr(self, "means", "fixed") != "stochastic"
        opts = [
            o
            for o, on in (
                ("vce(robust)", vce_used != "analytic"),
                ("suest", vce_used == "suest"),
                ("fixed", fixed),
            )
            if on
        ]
        stata_cmd = "oaxaca ..., " + " ".join(opts) if opts else "oaxaca ..."
        state = "held fixed" if fixed else "treated as estimated"
        how = f"  {state} (Stata: {stata_cmd})."
        regs = {"analytic": "classical OLS", "suest": "suest-scaled robust"}.get(
            vce_used, "HC1"
        )
        lines.append(
            f"  SEs: delta method on {regs} group regressions, covariate means"
        )
        lines.append(how)

        # Detailed table
        if not self.detailed.empty:
            lines.append("")
            lines.append("  Detailed explained component:")
            lines.append("  " + "─" * (w - 4))
            lines.append(
                f"  {'Variable':<20s}{'Contribution':>14s}  {'% of Explained':>14s}"
            )
            for _, row in self.detailed.iterrows():
                pval_j = row.get("pvalue", 1.0)
                stars = _significance_stars(pval_j)
                pct_str = f"{row['pct_of_explained']:.1f}%"
                lines.append(
                    f"  {row['variable']:<20s}"
                    f"{row['contribution']:>12.4f}{stars:<3s}"
                    f"  {pct_str:>13s}"
                )

        lines.append("━" * w)
        text = "\n".join(lines)
        print(text)
        return text

    # ── Plotting ─────────────────────────────────────────────────────

    def plot(
        self,
        figsize: Any = (8, 5),
        kind: str = "waterfall",
        **kwargs: Any,
    ) -> Any:
        """Bar / forest chart of per-variable explained contributions.

        Parameters
        ----------
        kind : {"waterfall", "forest"}
            ``"waterfall"`` (default) is a sign-coloured bar chart with
            optional 95% CI whiskers; ``"forest"`` shows point estimates
            with CI lines and greys out non-significant rows.
        """
        if self.detailed.empty:
            raise ValueError(
                "No detailed decomposition available. "
                "Re-run oaxaca() with detail=True."
            )
        # Backwards-compat: in v1.14 OaxacaResult.plot accepted color_pos
        # / color_neg overrides. v1.15 unified the palette via
        # ``DECOMP_PALETTE``; we accept the legacy kwargs with a
        # DeprecationWarning rather than silently raising TypeError.
        legacy_keys = {"color_pos", "color_neg"}
        legacy = {k: kwargs.pop(k) for k in list(kwargs) if k in legacy_keys}
        if legacy:
            warnings.warn(
                "OaxacaResult.plot() no longer accepts color_pos / "
                "color_neg overrides — the v1.15 polish unified the "
                "palette via statspai.decomposition.plots.DECOMP_PALETTE "
                "(monkey-patch that mapping if you need a different "
                "scheme). Ignoring: " + ", ".join(legacy),
                DeprecationWarning,
                stacklevel=2,
            )
        from .plots import detailed_waterfall, forest_plot

        plot_fn = forest_plot if kind == "forest" else detailed_waterfall
        return plot_fn(
            self.detailed,
            value_col="contribution",
            label_col="variable",
            se_col="se",
            figsize=figsize,
            title="Oaxaca-Blinder: Detailed Decomposition",
            **kwargs,
        )

    # ── LaTeX ────────────────────────────────────────────────────────

    def to_latex(self) -> str:
        """Return a LaTeX-formatted decomposition table."""
        o = self.overall
        lines: list[str] = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\caption{Oaxaca-Blinder Decomposition}")
        lines.append(r"\begin{tabular}{lcc}")
        lines.append(r"\toprule")
        lines.append(r"Component & Estimate & Std.\ Error \\")
        lines.append(r"\midrule")
        lines.append(f"Raw gap & {o['gap']:.4f} & \\\\")
        lines.append(f"Explained & {o['explained']:.4f} & {o['explained_se']:.4f} \\\\")
        lines.append(
            f"Unexplained & {o['unexplained']:.4f} & {o['unexplained_se']:.4f} \\\\"
        )

        if not self.detailed.empty:
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{3}{l}{\textit{Detailed explained:}} \\")
            for _, row in self.detailed.iterrows():
                lines.append(
                    f"\\quad {row['variable']} & "
                    f"{row['contribution']:.4f} & {row['se']:.4f} \\\\"
                )

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    # ── Jupyter HTML repr ────────────────────────────────────────────

    def _repr_html_(self) -> str:
        o = self.overall
        gs = self.group_stats
        gap = o["gap"]
        expl = o["explained"]
        unex = o["unexplained"]
        expl_pct = (expl / gap * 100) if gap != 0 else float("nan")
        unex_pct = (unex / gap * 100) if gap != 0 else float("nan")

        html = (
            "<div style='font-family: monospace; padding: 10px;'>"
            "<h3>Oaxaca-Blinder Decomposition</h3>"
            "<table style='border-collapse: collapse;'>"
            f"<tr><td>Group A ({self._group_labels()[0]})</td>"
            f"<td>mean = {gs['mean_a']:.4f}, N = {gs['n_a']}</td></tr>"
            f"<tr><td>Group B ({self._group_labels()[1]})</td>"
            f"<td>mean = {gs['mean_b']:.4f}, N = {gs['n_b']}</td></tr>"
            f"<tr><td><b>Raw gap</b></td><td><b>{gap:.4f}</b></td></tr>"
            f"<tr><td>Explained</td>"
            f"<td>{expl:.4f} ({expl_pct:.1f}%)</td></tr>"
            f"<tr><td>Unexplained</td>"
            f"<td>{unex:.4f} ({unex_pct:.1f}%)</td></tr>"
            "</table>"
        )

        if not self.detailed.empty:
            html += (
                "<h4>Detailed Explained Component</h4>"
                "<table style='border-collapse: collapse;'>"
                "<tr><th style='text-align:left;'>Variable</th>"
                "<th>Contribution</th><th>SE</th>"
                "<th>% of Explained</th></tr>"
            )
            for _, row in self.detailed.iterrows():
                html += (
                    f"<tr><td style='text-align:left;'>{row['variable']}</td>"
                    f"<td>{row['contribution']:.4f}</td>"
                    f"<td>{row['se']:.4f}</td>"
                    f"<td>{row['pct_of_explained']:.1f}%</td></tr>"
                )
            html += "</table>"

        html += "</div>"
        return html

    def __repr__(self) -> str:
        return (
            f"OaxacaResult(gap={self.overall['gap']:.4f}, "
            f"explained={self.overall['explained']:.4f}, "
            f"unexplained={self.overall['unexplained']:.4f}, "
            f"reference={self.reference!r})"
        )


# ════════════════════════════════════════════════════════════════════════
# GelbachResult
# ════════════════════════════════════════════════════════════════════════


class GelbachResult(DecompResultMixin):
    """
    Result container for Gelbach (2016) decomposition.

    Attributes
    ----------
    total_change : float
        Total change in the base coefficient when added controls are
        included: beta_base - beta_full.
    decomposition : pd.DataFrame
        Per-variable contributions with columns ``delta``, ``se``,
        ``pct_of_change``.
    base_coef : float
        Coefficient of interest from the base (short) regression.
    full_coef : float
        Coefficient of interest from the full (long) regression.
    base_var : str
        Name of the variable of interest.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.gelbach(
    ...     data=sp.cps_wage(), y="log_wage",
    ...     base_x=["education"],
    ...     added_x=["experience", "tenure", "union"])
    >>> isinstance(res, sp.GelbachResult)
    True
    >>> res.base_var
    'education'
    >>> bool(abs((res.base_coef - res.full_coef) - res.total_change) < 1e-6)
    True
    >>> print(res.summary())  # doctest: +SKIP
    """

    method_name = "Gelbach Sequential Decomposition"
    bib_keys = ("gelbach2016covariates",)

    def __init__(
        self,
        total_change: float,
        decomposition: pd.DataFrame,
        base_coef: float,
        full_coef: float,
        base_var: str,
        vcov: Optional[pd.DataFrame] = None,
        total_se: Optional[float] = None,
        alpha: float = 0.05,
    ):
        self.alpha = alpha
        self.total_change = total_change
        self.decomposition = decomposition
        self.base_coef = base_coef
        self.full_coef = full_coef
        self.base_var = base_var
        self.vcov = vcov
        self.total_se = total_se

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Normal intervals of the contributions and of their total, as ``b1x2``.

        The level is ``1 - alpha``; left out, the ``alpha`` of the call.
        """
        t = self.decomposition
        names, est, se = list(t["variable"]), list(t["delta"]), list(t["se"])
        if self.total_se is not None:
            names, est, se = (
                names + ["total"],
                est + [self.total_change],
                se + [self.total_se],
            )
        return wald_intervals(names, est, se, self.alpha if alpha is None else alpha)

    def summary(self) -> str:
        """Return formatted Gelbach decomposition summary."""
        lines: list[str] = []
        w = 58
        lines.append("━" * w)
        lines.append("  Gelbach (2016) Decomposition")
        lines.append("━" * w)
        lines.append(f"  Base coefficient on '{self.base_var}':  {self.base_coef:.4f}")
        lines.append(f"  Full coefficient on '{self.base_var}':  {self.full_coef:.4f}")
        lines.append(f"  Total change (base - full):       {self.total_change:.4f}")
        lines.append("")
        lines.append("  Decomposition of the change:")
        lines.append("  " + "─" * (w - 4))
        lines.append(
            f"  {'Added variable':<22s}{'delta':>10s}{'SE':>10s}"
            f"{'% of change':>14s}"
        )
        lines.append("  " + "─" * (w - 4))
        for _, row in self.decomposition.iterrows():
            pval = row.get("pvalue", 1.0)
            stars = _significance_stars(pval)
            pct_str = f"{row['pct_of_change']:.1f}%"
            lines.append(
                f"  {row['variable']:<22s}"
                f"{row['delta']:>8.4f}{stars:<3s}"
                f"{row['se']:>9.4f}"
                f"{pct_str:>13s}"
            )
        lines.append("━" * w)
        text = "\n".join(lines)
        print(text)
        return text

    def plot(self, figsize: Any = (8, 5), color: str = "#4CAF50") -> Any:
        """
        Horizontal bar chart of Gelbach contributions.

        Returns
        -------
        (fig, ax)
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:  # pragma: no cover
            raise ImportError(
                "matplotlib is required for plotting. "
                "Install it with: pip install matplotlib"
            )

        df = self.decomposition.sort_values("delta")
        colors = [color if v >= 0 else "#FF5722" for v in df["delta"]]

        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(df["variable"], df["delta"], color=colors, edgecolor="white")
        ax.set_xlabel(f"Contribution to change in '{self.base_var}' coefficient")
        ax.set_title("Gelbach Decomposition")
        ax.axvline(0, color="black", linewidth=0.8)
        fig.tight_layout()
        return fig, ax

    def to_latex(self) -> str:
        """Return LaTeX table of the decomposition."""
        lines: list[str] = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\caption{Gelbach Decomposition}")
        lines.append(r"\begin{tabular}{lccc}")
        lines.append(r"\toprule")
        lines.append(r"Added Variable & $\hat\delta$ & SE & \% of Change \\")
        lines.append(r"\midrule")
        for _, row in self.decomposition.iterrows():
            lines.append(
                f"{row['variable']} & {row['delta']:.4f} & "
                f"{row['se']:.4f} & {row['pct_of_change']:.1f}\\% \\\\"
            )
        lines.append(r"\midrule")
        lines.append(f"Total & {self.total_change:.4f} & & 100.0\\% \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        html = (
            "<div style='font-family: monospace; padding: 10px;'>"
            "<h3>Gelbach (2016) Decomposition</h3>"
            f"<p>Base coef on <b>{self.base_var}</b>: {self.base_coef:.4f} "
            f"&rarr; Full coef: {self.full_coef:.4f} "
            f"(change = {self.total_change:.4f})</p>"
            "<table style='border-collapse: collapse;'>"
            "<tr><th style='text-align:left;'>Variable</th>"
            "<th>delta</th><th>SE</th><th>% of Change</th></tr>"
        )
        for _, row in self.decomposition.iterrows():
            html += (
                f"<tr><td style='text-align:left;'>{row['variable']}</td>"
                f"<td>{row['delta']:.4f}</td>"
                f"<td>{row['se']:.4f}</td>"
                f"<td>{row['pct_of_change']:.1f}%</td></tr>"
            )
        html += (
            f"<tr style='border-top: 1px solid #ccc;'>"
            f"<td><b>Total</b></td>"
            f"<td><b>{self.total_change:.4f}</b></td>"
            f"<td></td><td>100.0%</td></tr>"
            "</table></div>"
        )
        return html

    def __repr__(self) -> str:
        return (
            f"GelbachResult(base_var='{self.base_var}', "
            f"base_coef={self.base_coef:.4f}, "
            f"full_coef={self.full_coef:.4f}, "
            f"total_change={self.total_change:.4f})"
        )


# ════════════════════════════════════════════════════════════════════════
# oaxaca() — Main entry point
# ════════════════════════════════════════════════════════════════════════


@records_call("oaxaca")
def oaxaca(
    data: pd.DataFrame,
    y: str,
    group: str,
    x: Sequence[str],
    reference: Union[int, str] = 0,
    detail: bool = True,
    alpha: float = 0.05,
    means: str = "fixed",
    vce: str = "robust",
) -> OaxacaResult:
    """
    Oaxaca-Blinder decomposition of mean outcome gaps.

    Decomposes the mean difference in ``y`` between two groups defined
    by ``group`` into an "explained" (endowment) component and an
    "unexplained" (coefficient / discrimination) component.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    group : str
        Column with two distinct values. The lower one is Group A, the
        higher one Group B (0 and 1, 1 and 2, or two words in alphabetical
        order), as ``by()`` of Stata ``oaxaca``.
    x : list of str
        Covariate names.
    reference : {0, 1, 'pooled', 'cotton', 'reimers'}, default 0
        Reference coefficient vector beta*:

        - ``0`` — Group A coefficients (beta_A). The "explained" part
          uses Group A's returns as the benchmark.
        - ``1`` — Group B coefficients (beta_B).
        - ``'pooled'`` — Pooled OLS (Neumark 1988).
        - ``'cotton'`` — Sample-size weighted average (Cotton 1988).
        - ``'reimers'`` — Equal-weighted average (Reimers 1983).
    detail : bool, default True
        If True, compute variable-level contributions to the explained
        component.
    alpha : float, default 0.05
        Significance level for p-values.
    means : {'fixed', 'stochastic'}, default 'fixed'
        How the standard errors treat the covariate means.
        ``'fixed'`` holds them constant (Stata ``oaxaca ...,
        vce(robust) fixed``). ``'stochastic'`` adds their sampling
        variance (Jann 2008; the default of Stata ``oaxaca ...,
        vce(robust)``). Point estimates are the same.
    vce : {'robust', 'suest', 'analytic'}, default 'robust'
        Covariance of the group regressions. ``'robust'`` is HC1, each
        regression with its own factor ``n / (n - k)`` (Stata
        ``vce(robust)`` without a pooled model). ``'suest'`` is the same
        sandwich with the one factor ``N / (N - 1)``, ``N`` all
        observations, for every regression: Stata's
        ``oaxaca, omega vce(robust)`` and its ``suest`` option, which
        combine the regressions with ``suest``. ``'analytic'`` is the
        classical OLS covariance ``s^2 (X'X)^{-1}``, the default of Stata
        ``oaxaca``. Stata's default standard errors are therefore
        ``vce='analytic', means='stochastic'``. ``'analytic'`` is not
        available with ``reference='pooled'``.

    Returns
    -------
    OaxacaResult
        Result object with ``.summary()``, ``.plot()``, ``.to_latex()``.

    Notes
    -----
    With ``means='stochastic'`` each component ``g(xbar, beta)`` gets
    the delta-method variance ``g_b' V(beta) g_b + g_x' V(xbar) g_x``,
    where ``V(xbar)`` is the sample covariance of the covariates in a
    group divided by its size. Means and coefficients are treated as
    uncorrelated, and the two groups as independent. The term
    ``trace(V(xbar) V(beta))`` of the exact variance of a product is
    left out, as in Stata. ``overall['gap_se']`` is the standard error
    of the raw gap under the same rule, and ``result.group_means`` the
    table of the two group means and the gap with standard errors (the
    ``group_1``, ``group_2`` and ``difference`` lines of Stata's
    ``oaxaca``). With fixed means and OLS the standard error of a group
    mean is ``s_e / sqrt(n)`` up to the robust correction, not the raw
    ``sd(y) / sqrt(n)``; with stochastic means it is close to the latter.

    Examples
    --------
    >>> import statspai as sp
    >>> result = sp.oaxaca(
    ...     data=sp.cps_wage(), y="log_wage", group="female",
    ...     x=["education", "experience", "tenure"],
    ...     reference=0, detail=True,
    ... )
    >>> type(result).__name__
    'OaxacaResult'
    >>> bool({"gap", "explained", "unexplained"}.issubset(result.overall))
    True
    >>> "contribution" in result.detailed.columns
    True

    References
    ----------
    oaxaca1973male, blinder1973wage
    """
    # ── Validate inputs ──────────────────────────────────────────────
    if means not in ("fixed", "stochastic"):
        raise MethodIncompatibility(
            f"means={means!r} is not recognised.",
            recovery_hint="Use means='fixed' or means='stochastic'.",
            diagnostics={"means": means},
        )
    if vce not in ("robust", "suest", "analytic"):
        raise MethodIncompatibility(
            f"vce={vce!r} is not recognised.",
            recovery_hint=(
                "Use vce='robust' (HC1), vce='suest' (Stata oaxaca with a "
                "pooled reference) or vce='analytic' (classical OLS, the "
                "default of Stata oaxaca)."
            ),
            diagnostics={"vce": vce},
        )
    if vce == "analytic" and reference == "pooled":
        raise MethodIncompatibility(
            "vce='analytic' is not available with reference='pooled'.",
            recovery_hint=(
                "The pooled reference correlates three regressions; its "
                "variance is implemented for HC1 scores only. Use "
                "vce='robust', or reference=0, 1, 'cotton' or 'reimers'."
            ),
            diagnostics={"vce": vce, "reference": reference},
        )
    robust = vce != "analytic"
    stochastic = means == "stochastic"
    data = data.copy()
    x = list(x)

    required_cols = [y, group] + x
    check_columns(data, {"y": y, "group": group, "x": x}, function="sp.oaxaca")

    # Drop missing values
    data = data[required_cols].dropna()

    group_vals = sorted(data[group].unique().tolist())
    if len(group_vals) != 2:
        shown = group_vals if len(group_vals) <= 10 else [*group_vals[:10], "..."]
        raise MethodIncompatibility(
            f"Group variable '{group}' must be binary: two distinct values in "
            f"the complete rows. Found values: {shown}",
            recovery_hint="Keep the two groups to compare, or recode the column.",
            diagnostics={"n_values": len(group_vals)},
        )

    # ── Split into two groups ────────────────────────────────────────
    mask_a = data[group] == group_vals[0]
    mask_b = ~mask_a

    y_a = data.loc[mask_a, y].values.astype(float)
    y_b = data.loc[mask_b, y].values.astype(float)
    X_a_raw = data.loc[mask_a, x].values.astype(float)
    X_b_raw = data.loc[mask_b, x].values.astype(float)

    n_a, n_b = len(y_a), len(y_b)
    if n_a < 2 or n_b < 2:
        raise ValueError(
            f"Each group must have at least 2 observations. "
            f"Group A: {n_a}, Group B: {n_b}."
        )

    # Add constant
    X_a = _add_constant(X_a_raw)
    X_b = _add_constant(X_b_raw)

    # ── OLS for each group ───────────────────────────────────────────
    beta_a, vcov_a, resid_a = _ols(y_a, X_a, robust=robust)
    beta_b, vcov_b, resid_b = _ols(y_b, X_b, robust=robust)

    def _robust_factor(n_g: int, k_g: int) -> float:
        """Small-sample factor of a regression's sandwich."""
        if vce == "suest":
            return (n_a + n_b) / (n_a + n_b - 1.0)
        return n_g / max(n_g - k_g, 1)

    def _rescale(n_g: int, k_g: int) -> float:
        """From the HC1 factor of ``_ols`` to the one asked for."""
        return _robust_factor(n_g, k_g) / (n_g / max(n_g - k_g, 1))

    if vce == "suest":
        vcov_a = vcov_a * _rescale(n_a, X_a.shape[1])
        vcov_b = vcov_b * _rescale(n_b, X_b.shape[1])

    # Means (with constant = 1)
    mean_X_a = np.concatenate([[1.0], X_a_raw.mean(axis=0)])
    mean_X_b = np.concatenate([[1.0], X_b_raw.mean(axis=0)])

    mean_y_a = y_a.mean()
    mean_y_b = y_b.mean()
    gap = mean_y_a - mean_y_b

    # ── Reference coefficients (beta*) ───────────────────────────────
    if reference == 0:
        beta_star = beta_a.copy()
        vcov_star = vcov_a.copy()
    elif reference == 1:
        beta_star = beta_b.copy()
        vcov_star = vcov_b.copy()
    elif reference == "pooled":
        X_all = _add_constant(data[x].values.astype(float))
        y_all = data[y].values.astype(float)
        beta_star, vcov_star, resid_all = _ols(y_all, X_all)
        if vce == "suest":
            vcov_star = vcov_star * _rescale(*X_all.shape)
    elif reference == "cotton":
        w_a = n_a / (n_a + n_b)
        w_b = n_b / (n_a + n_b)
        beta_star = w_a * beta_a + w_b * beta_b
        vcov_star = w_a**2 * vcov_a + w_b**2 * vcov_b
    elif reference == "reimers":
        beta_star = 0.5 * beta_a + 0.5 * beta_b
        vcov_star = 0.25 * vcov_a + 0.25 * vcov_b
    else:
        raise ValueError(
            f"Invalid reference: {reference!r}. "
            "Choose from 0, 1, 'pooled', 'cotton', 'reimers'."
        )

    # ── Decomposition ────────────────────────────────────────────────
    diff_X = mean_X_a - mean_X_b  # (k,) including constant
    diff_beta_a = beta_a - beta_star
    diff_beta_b = beta_star - beta_b

    explained = diff_X @ beta_star
    unexplained_a = mean_X_a @ diff_beta_a
    unexplained_b = mean_X_b @ diff_beta_b
    unexplained = unexplained_a + unexplained_b

    # ── Standard errors (delta method) ───────────────────────────────
    # Var(explained) = diff_X' Var(beta*) diff_X
    var_explained = diff_X @ vcov_star @ diff_X

    # Var(unexplained): depends on reference
    # For reference=0 (beta*=beta_a): unexplained = X_a'(beta_a - beta_a) + X_b'(beta_a
    # - beta_b)
    #   = X_b'(beta_a - beta_b) → Var = X_b' (Vcov_a + Vcov_b) X_b
    # General approximation: use combined variance
    if reference == 0:
        var_unexplained = mean_X_b @ (vcov_a + vcov_b) @ mean_X_b
    elif reference == 1:
        var_unexplained = mean_X_a @ (vcov_a + vcov_b) @ mean_X_a
    elif reference in ("cotton", "reimers"):
        # beta* = w_a beta_a + w_b beta_b, so the unexplained part is
        # (w_b Xbar_a + w_a Xbar_b)'(beta_a - beta_b): one linear
        # combination of two independent coefficient vectors.
        w_ref = n_a / (n_a + n_b) if reference == "cotton" else 0.5
        c_ref = (1.0 - w_ref) * mean_X_a + w_ref * mean_X_b
        var_unexplained = c_ref @ (vcov_a + vcov_b) @ c_ref
    else:
        # Pooled beta* is estimated on the same rows as beta_a and beta_b,
        # so the three are correlated. The unexplained part is
        # Xbar_a' beta_a - Xbar_b' beta_b - (Xbar_a - Xbar_b)' beta*; its
        # variance is the sum of squares of its influence function, each
        # regression's scores carrying its own factor (the diagonal
        # blocks are then vcov_a, vcov_b and vcov_star exactly).
        def _scores(X_g: np.ndarray, e_g: np.ndarray, c_g: np.ndarray) -> np.ndarray:
            n_g, k_g = X_g.shape
            lin = np.linalg.solve(X_g.T @ X_g, c_g)
            factor = np.sqrt(_robust_factor(n_g, k_g))
            return np.asarray((X_g @ lin) * e_g * factor)

        pos_a = np.flatnonzero(mask_a.to_numpy())
        pos_b = np.flatnonzero(mask_b.to_numpy())
        infl = -_scores(X_all, resid_all, diff_X)
        infl[pos_a] += _scores(X_a, resid_a, mean_X_a)
        infl[pos_b] -= _scores(X_b, resid_b, mean_X_b)
        var_unexplained = float(infl @ infl)

    # ── Sampling variance of the covariate means (Jann 2008) ─────────
    # V(xbar_g) = S_g / n_g with the n - 1 divisor; the constant has none.
    k_full = len(x) + 1
    vx_a = np.zeros((k_full, k_full))
    vx_b = np.zeros((k_full, k_full))
    if stochastic:
        vx_a[1:, 1:] = np.atleast_2d(np.cov(X_a_raw, rowvar=False, ddof=1)) / n_a
        vx_b[1:, 1:] = np.atleast_2d(np.cov(X_b_raw, rowvar=False, ddof=1)) / n_b
        vx_ab = vx_a + vx_b
        # explained = (xbar_a - xbar_b)' beta*
        var_explained = var_explained + beta_star @ vx_ab @ beta_star
        # unexplained = xbar_a'(beta_a - beta*) + xbar_b'(beta* - beta_b)
        var_unexplained = (
            var_unexplained
            + diff_beta_a @ vx_a @ diff_beta_a
            + diff_beta_b @ vx_b @ diff_beta_b
        )

    se_explained = np.sqrt(max(var_explained, 0.0))
    se_unexplained = np.sqrt(max(var_unexplained, 0.0))

    # ── Detailed decomposition ───────────────────────────────────────
    detailed_df = pd.DataFrame()
    if detail:
        # Variable-level contributions (skip the constant at index 0)
        contributions = []
        for j, var in enumerate(x):
            idx = j + 1  # skip constant
            contrib_j = diff_X[idx] * beta_star[idx]
            var_j = diff_X[idx] ** 2 * vcov_star[idx, idx]
            if stochastic:
                var_j += beta_star[idx] ** 2 * (vx_a[idx, idx] + vx_b[idx, idx])
            se_j = float(np.sqrt(max(var_j, 0.0)))
            z_j = contrib_j / se_j if se_j > 0 else 0.0
            p_j = 2 * stats.norm.sf(abs(z_j))
            pct_j = (contrib_j / explained * 100) if explained != 0 else float("nan")
            contributions.append(
                {
                    "variable": var,
                    "contribution": contrib_j,
                    "se": se_j,
                    "zvalue": z_j,
                    "pvalue": p_j,
                    "pct_of_explained": pct_j,
                }
            )
        detailed_df = pd.DataFrame(contributions)

    # ── Group stats ──────────────────────────────────────────────────
    var_names_full = ["_cons"] + x
    group_stats = {
        "y_var": y,
        "group_var": group,
        "group_values": [
            int(v) if isinstance(v, (bool, float)) and v == int(v) else v
            for v in group_vals
        ],
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": mean_y_a,
        "mean_b": mean_y_b,
        "beta_a": pd.Series(beta_a, index=var_names_full),
        "beta_b": pd.Series(beta_b, index=var_names_full),
        "se_a": pd.Series(np.sqrt(np.diag(vcov_a)), index=var_names_full),
        "se_b": pd.Series(np.sqrt(np.diag(vcov_b)), index=var_names_full),
        "beta_star": pd.Series(beta_star, index=var_names_full),
        "mean_X_a": pd.Series(mean_X_a, index=var_names_full),
        "mean_X_b": pd.Series(mean_X_b, index=var_names_full),
    }

    # Threefold decomposition (Daymont-Andrisani; Stata oaxaca, threefold;
    # R oaxaca's $threefold), from the viewpoint of Group B: it does not
    # depend on `reference`. SEs hold the covariate means fixed, as above.
    diff_beta = beta_a - beta_b
    vcov_ab = vcov_a + vcov_b
    endowments = diff_X @ beta_b
    coefficients = mean_X_b @ diff_beta
    interaction = diff_X @ diff_beta

    var_endow = diff_X @ vcov_b @ diff_X
    var_coef = mean_X_b @ vcov_ab @ mean_X_b
    var_inter = diff_X @ vcov_ab @ diff_X
    # Raw gap = xbar_a' beta_a - xbar_b' beta_b (OLS with a constant).
    var_mean_a = mean_X_a @ vcov_a @ mean_X_a
    var_mean_b = mean_X_b @ vcov_b @ mean_X_b
    if stochastic:
        vx_ab = vx_a + vx_b
        var_endow = var_endow + beta_b @ vx_ab @ beta_b
        var_coef = var_coef + diff_beta @ vx_b @ diff_beta
        var_inter = var_inter + diff_beta @ vx_ab @ diff_beta
        var_mean_a = var_mean_a + beta_a @ vx_a @ beta_a
        var_mean_b = var_mean_b + beta_b @ vx_b @ beta_b
    # the groups are independent samples
    var_gap = var_mean_a + var_mean_b
    group_stats["mean_a_se"] = float(np.sqrt(max(var_mean_a, 0.0)))
    group_stats["mean_b_se"] = float(np.sqrt(max(var_mean_b, 0.0)))

    overall = {
        "gap": gap,
        "explained": explained,
        "unexplained": unexplained,
        "explained_se": se_explained,
        "unexplained_se": se_unexplained,
        "unexplained_a": unexplained_a,
        "unexplained_b": unexplained_b,
        "endowments": endowments,
        "coefficients": coefficients,
        "interaction": interaction,
        "endowments_se": float(np.sqrt(max(var_endow, 0.0))),
        "coefficients_se": float(np.sqrt(max(var_coef, 0.0))),
        "interaction_se": float(np.sqrt(max(var_inter, 0.0))),
        "gap_se": float(np.sqrt(max(var_gap, 0.0))),
    }

    result = OaxacaResult(
        overall=overall,
        detailed=detailed_df,
        group_stats=group_stats,
        reference=reference,
        var_names=x,
        means=means,
        vce=vce,
    )
    result.alpha = alpha
    return result


# ════════════════════════════════════════════════════════════════════════
# gelbach() — Gelbach (2016) decomposition
# ════════════════════════════════════════════════════════════════════════


def _shapley_shares(
    XX: np.ndarray, Xy: np.ndarray, *, k1_base: int, k2: int, voi_pos: int
) -> List[float]:
    """Shapley shares of ``b_short - b_long`` across the added variables.

    Columns of ``XX`` are (base, added, [constant]); the coefficient on the
    variable of interest for every subset of the added variables comes from
    the cross products, so each of the ``2^k2`` fits is a small solve.
    """
    from itertools import combinations
    from math import factorial

    base_idx = list(range(k1_base))
    tail = list(range(k1_base + k2, XX.shape[0]))  # the constant, if any

    def coef(subset: tuple) -> float:
        idx = base_idx + [k1_base + j for j in subset] + tail
        return float(np.linalg.solve(XX[np.ix_(idx, idx)], Xy[idx])[voi_pos])

    cache = {}
    for r in range(k2 + 1):
        for sub in combinations(range(k2), r):
            cache[sub] = coef(sub)
    shares = []
    for j in range(k2):
        others = [i for i in range(k2) if i != j]
        tot = 0.0
        for r in range(k2):
            w = factorial(r) * factorial(k2 - r - 1) / factorial(k2)
            for sub in combinations(others, r):
                with_j = tuple(sorted(sub + (j,)))
                tot += w * (cache[sub] - cache[with_j])
        shares.append(tot)
    return shares


@records_call("gelbach")
def gelbach(
    data: pd.DataFrame,
    y: str,
    base_x: Sequence[str],
    added_x: Sequence[str],
    var_of_interest: Optional[str] = None,
    alpha: float = 0.05,
    vce: str = "robust",
    absorb: Optional[Union[str, Sequence[str]]] = None,
    cluster: Optional[str] = None,
    shapley: bool = False,
) -> GelbachResult:
    """
    Gelbach (2016) decomposition of omitted variable bias.

    When controls are added to a regression, the coefficient on a
    variable of interest may change.  This function decomposes that
    change into contributions from each added variable, answering:
    "Which added controls explain the change, and by how much?"

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    base_x : list of str
        Variables in the base (short) specification.
    added_x : list of str
        Variables added to obtain the full (long) specification.
    var_of_interest : str, optional
        Which base variable's coefficient change to decompose.
        Defaults to the first element of ``base_x``.
    alpha : float, default 0.05
        ``conf_int()`` of the result has level ``1 - alpha``.
    vce : {"robust", "nonrobust"}, default "robust"
        Heteroskedasticity-robust or homoskedastic covariance, as
        ``b1x2 ..., robust`` and plain ``b1x2``.
    absorb : str or list of str, optional
        Fixed effects kept in both the base and the full regression, as
        ``reghdfe``'s ``absorb()``: column names, ``"a^b"`` for one effect
        per combination. They are swept out of every variable by the
        ``sp.hdfe_ols`` absorber (singletons dropped), so the decomposition
        is of the within coefficients -- the same numbers as ``b1x2`` with
        the FE dummies among ``x1all()``. The absorbed degrees of freedom
        enter the long-regression small-sample factor as in ``reghdfe``.
    cluster : str, optional
        Cluster-robust covariance, as ``b1x2 ..., cluster()``: Stata's
        ``_robust`` multipliers ``(N-1)/(N-K)·G/(G-1)`` for the long
        regression and ``G/(G-1)`` for the stacked auxiliary system.
    shapley : bool, default False
        Also report, in column ``shapley``, each added variable's Shapley
        share of the change: its effect on the coefficient averaged over all
        orders in which the added variables can enter (``2^k`` regressions,
        from the cross-product matrix; at most 12 added variables). Unlike
        Gelbach's contributions it depends on the order-free average, not on
        the full model alone. The shares also sum to the total change.

    Notes on inference
    ------------------
    The standard errors are those of Gelbach's own Stata command ``b1x2``
    (each added variable its own group): the covariance of the stacked
    long regression and auxiliary regressions, plus the part due to the
    long-regression coefficients on the added variables and both cross
    terms. The result also carries the joint ``vcov`` of the per-variable
    contributions and ``total_se``.

    .. versionchanged:: 1.28.0
       Standard errors were a two-term delta method that treated the
       auxiliary and long-regression estimates as independent; ``b1x2``
       keeps their covariance. On ``cps_wage`` that moved the SEs by
       0.03%, but the old formula has no guarantee of being that close.
       Point estimates are unchanged.

    Returns
    -------
    GelbachResult
        Result object with ``.summary()``, ``.plot()``, ``.to_latex()``.

    Notes
    -----
    The Gelbach identity:

    .. math::

        \\hat\\beta^{\\text{base}}_k - \\hat\\beta^{\\text{full}}_k
        = \\sum_{j \\in \\text{added}} \\tilde\\gamma_{kj} \\hat\\beta^{\\text{full}}_j

    where :math:`\\tilde\\gamma_{kj}` is the coefficient from regressing
    added variable *j* on all base variables (including constant).

    Examples
    --------
    >>> import statspai as sp
    >>> result = sp.gelbach(
    ...     data=sp.cps_wage(), y="log_wage",
    ...     base_x=["education"],
    ...     added_x=["experience", "tenure", "union"],
    ... )
    >>> type(result).__name__
    'GelbachResult'
    >>> result.base_var
    'education'
    >>> bool(abs((result.base_coef - result.full_coef) - result.total_change) < 1e-6)
    True

    References
    ----------
    gelbach2016covariates
    """
    vce, cluster = cluster_from_vce(vce, cluster, function="gelbach", native="robust")
    # ── Validate ─────────────────────────────────────────────────────
    data = data.copy()
    base_x = list(base_x)
    added_x = list(added_x)

    if var_of_interest is None:
        var_of_interest = base_x[0]
    if var_of_interest not in base_x:
        raise ValueError(f"var_of_interest='{var_of_interest}' is not in base_x.")
    if vce not in ("robust", "nonrobust"):
        raise ValueError(f"vce must be 'robust' or 'nonrobust', got {vce!r}.")

    overlap = set(base_x) & set(added_x)
    if overlap:
        raise ValueError(f"Variables appear in both base_x and added_x: {overlap}")
    if cluster is not None and vce != "robust":
        raise MethodIncompatibility(
            "cluster= needs vce='robust' (b1x2's cluster() is robust)."
        )
    if shapley and len(added_x) > 12:
        raise MethodIncompatibility("shapley=True supports at most 12 added variables.")

    fe_terms = [absorb] if isinstance(absorb, str) else list(absorb or [])
    fe_cols = [c for t in fe_terms for c in t.split("^")]
    all_x = base_x + added_x
    required_cols = list(
        dict.fromkeys([y] + all_x + fe_cols + ([cluster] if cluster else []))
    )
    check_columns(
        data,
        {
            "y": y,
            "base_x": base_x,
            "added_x": added_x,
            "absorb": fe_cols,
            "cluster": cluster,
        },
        function="sp.gelbach",
    )

    data = data[required_cols].dropna()
    n = len(data)
    if n < len(all_x) + 2:
        raise ValueError(f"Not enough observations ({n}) for {len(all_x)} variables.")

    y_vec = data[y].values.astype(float)
    X_base_raw = data[base_x].values.astype(float)
    X_full_raw = data[all_x].values.astype(float)
    cl_vec = data[cluster].to_numpy() if cluster else None

    # Absorbed fixed effects: sweep them out of every variable (FWL); the
    # constant goes with them and their degrees of freedom join K below.
    dof_absorbed = 0
    if fe_terms:
        from ..panel.hdfe import (
            Absorber,
            _absorbed_total_dof,
            _cluster_effective_fe_dof,
            _factorize_multi,
        )

        fe_mat = np.column_stack(
            [
                _factorize_multi([data[c].to_numpy() for c in t.split("^")])[0]
                for t in fe_terms
            ]
        )
        ab = Absorber(fe_mat, drop_singletons=True, tol=1e-12)
        swept = ab.demean(np.column_stack([y_vec, X_full_raw]))
        y_vec, X_full_raw = swept[:, 0], swept[:, 1:]
        X_base_raw = X_full_raw[:, : len(base_x)]
        n = int(ab.n_kept)
        if cl_vec is not None:
            cl_vec = cl_vec[ab.keep_mask]
            dof_absorbed = int(
                _cluster_effective_fe_dof(
                    ab.fe_codes, list(ab.n_fe), cl_vec, ab.slope_ops
                )[0]
            )
        else:
            dof_absorbed = int(
                _absorbed_total_dof(list(ab.n_fe), ab.slope_ops, fe_codes=ab.fe_codes)
            )
    const = np.empty((n, 0)) if fe_terms else np.ones((n, 1))

    # ── Contributions and their joint covariance (Gelbach 2016) ──────
    # The covariance is Gelbach's (2016) consistent estimator; the numbers
    # are checked against his Stata command b1x2 run as a black box.
    # Stata order: base variables, added variables, constant.
    X_b1 = np.column_stack([X_base_raw, const])  # x1 (k1 cols)
    X_long = np.column_stack([X_base_raw, X_full_raw[:, len(base_x) :], const])
    voi_pos = base_x.index(var_of_interest)
    base_coef = float(_lstsq(X_b1, y_vec, rcond=None)[0][voi_pos])
    k1 = X_b1.shape[1]
    k2 = len(added_x)
    K = k1 + k2
    XX = X_long.T @ X_long
    b_long = np.linalg.solve(XX, X_long.T @ y_vec)
    full_coef = float(b_long[voi_pos])
    total_change = base_coef - full_coef
    e_long = y_vec - X_long @ b_long
    K_dof = K + dof_absorbed  # absorbed FE parameters count as regressors
    XX_inv = np.linalg.inv(XX)
    x1x1 = X_b1.T @ X_b1
    x1x1_inv = np.linalg.inv(x1x1)
    idx2 = list(range(len(base_x), len(base_x) + k2))
    b2 = b_long[idx2]
    X2 = X_full_raw[:, len(base_x) :]
    Gamma = x1x1_inv @ X_b1.T @ X2  # k1 x k2
    # One group per added variable: H_g = x2_g b2_g, delta_g = (x1'x1)^-1 x1'H_g.
    H = X2 * b2[None, :]
    Dmat = x1x1_inv @ X_b1.T @ H  # k1 x k2
    Rres = H - X_b1 @ Dmat  # n x k2

    if vce == "robust":
        S = np.column_stack(
            [X_long * e_long[:, None]] + [X_b1 * Rres[:, [g]] for g in range(k2)]
        )
        if cl_vec is not None:
            # _robust, cluster(): sum the scores within clusters;
            # multipliers (N-1)/(N-K) G/(G-1) and G/(G-1) (minus(1))
            codes = pd.factorize(cl_vec)[0]
            n_cl = int(codes.max()) + 1
            Sg = np.zeros((n_cl, S.shape[1]))
            np.add.at(Sg, codes, S)
            S = Sg
            f_long = (n - 1) / (n - K_dof) * n_cl / (n_cl - 1)
            f_stack = n_cl / (n_cl - 1)
        else:
            f_long = n / (n - K_dof)
            f_stack = n / (n - 1)
        SK = S[:, :K]
        vu = XX_inv @ (SK.T @ SK) @ XX_inv * f_long
        big = np.zeros((K + k2 * k1, K + k2 * k1))
        big[:K, :K] = XX
        for g in range(k2):
            big[K + g * k1 : K + (g + 1) * k1, K + g * k1 : K + (g + 1) * k1] = x1x1
        big_inv = np.linalg.inv(big)
        C = big_inv @ (S.T @ S) @ big_inv * f_stack
    else:
        resid = np.column_stack([e_long, Rres])
        resid = resid - resid.mean(axis=0)
        acc = resid.T @ resid / (n - K_dof)
        vu = acc[0, 0] * XX_inv
        C = np.zeros((K + k2 * k1, K + k2 * k1))
        C[:K, :K] = vu
        sig = acc[1:, 0]
        block = np.hstack([np.eye(k1), Gamma]) @ XX_inv  # k1 x K
        low = np.kron(sig[:, None], block)
        C[K:, :K] = low
        C[:K, K:] = low.T
        C[K:, K:] = np.kron(acc[1:, 1:], x1x1_inv)

    aux = C[K:, K:]
    v2u = vu[np.ix_(idx2, idx2)]
    Big = np.zeros((k2 * k1, k2))
    cov = np.zeros((k2 * k1, k2 * k1))
    for g in range(k2):
        Big[g * k1 : (g + 1) * k1, g] = Gamma[:, g]
        for h in range(k2):
            cov[g * k1 : (g + 1) * k1, h * k1 : (h + 1) * k1] = np.outer(
                Gamma[:, g], C[idx2[g], K + h * k1 : K + (h + 1) * k1]
            )
    full = aux + Big @ v2u @ Big.T + cov + cov.T
    sel = [g * k1 + voi_pos for g in range(k2)]
    V_delta = full[np.ix_(sel, sel)]
    delta_vec = Dmat[voi_pos, :]

    # Total change: the variance of the sum of the contributions, 1' V 1,
    # which is what b1x2 reports for __TC when every added variable is
    # decomposed.
    total_se = float(np.sqrt(max(float(V_delta.sum()), 0.0)))

    decomp_rows = []
    for j, av in enumerate(added_x):
        delta_j = float(delta_vec[j])
        se_delta_j = float(np.sqrt(max(V_delta[j, j], 0.0)))
        z_stat = delta_j / se_delta_j if se_delta_j > 0 else 0.0
        p_val = 2 * stats.norm.sf(abs(z_stat))
        pct = (delta_j / total_change * 100) if total_change != 0 else float("nan")
        decomp_rows.append(
            {
                "variable": av,
                "delta": delta_j,
                "se": se_delta_j,
                "zvalue": z_stat,
                "pvalue": p_val,
                "pct_of_change": pct,
                "gamma_tilde": float(Gamma[voi_pos, j]),
                "beta_full": float(b2[j]),
            }
        )

    decomposition = pd.DataFrame(decomp_rows)
    if shapley:
        decomposition["shapley"] = _shapley_shares(
            XX, X_long.T @ y_vec, k1_base=len(base_x), k2=k2, voi_pos=voi_pos
        )

    # Sanity check: sum of deltas should ≈ total_change
    sum_delta = delta_vec.sum()
    if abs(sum_delta - total_change) > 1e-6 * (abs(total_change) + 1e-8):
        warnings.warn(  # pragma: no cover
            f"Sum of Gelbach deltas ({sum_delta:.6f}) does not match "
            f"total coefficient change ({total_change:.6f}). "
            f"Difference: {abs(sum_delta - total_change):.2e}. "
            "This may indicate collinearity or numerical issues.",
            stacklevel=2,
        )

    return GelbachResult(
        total_change=total_change,
        decomposition=decomposition,
        base_coef=base_coef,
        full_coef=full_coef,
        base_var=var_of_interest,
        vcov=pd.DataFrame(V_delta, index=added_x, columns=added_x),
        total_se=total_se,
        alpha=float(alpha),
    )
