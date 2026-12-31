"""
Modern IV reporting bundle — `sp.iv.iv_diag`.

This is the StatsPAI port of the post-2022 reporting standard for linear
IV in applied work, mirroring R `ivDiag` (Lal et al. 2024) and going a
step further by integrating the weak-IV-robust confidence sets
(:mod:`statspai.iv.weak_iv_ci`) and the Conley–Hansen–Rossi sensitivity
toolkit (:mod:`statspai.iv.plausibly_exogenous`) into a single object.

What it returns
---------------
:class:`IVDiagResult` — a structured bundle with:

- 2SLS (and optional OLS) point estimate with **analytic + bootstrap**
  standard errors (pairs and / or wild bootstrap; cluster-aware).
- Effective F (Olea–Pflueger 2013) and **tF-corrected critical value**
  (Lee–McCrary–Moreira–Porter 2022, AER 112, 3260–3290).
- Anderson–Rubin (1949) F at H0 and the AR confidence set; optional CLR
  / K confidence sets via :mod:`statspai.iv.weak_iv_ci`.
- Kleibergen–Paap (2006) rk LM and Wald F.
- Conley–Hansen–Rossi (2012) plausibly-exogenous LTZ sensitivity.
- A reading of the "TSLS-as-LATE" caveat
  (Blandhol–Bonney–Mogstad–Torgovitsky 2022/2025; Słoczyński 2024)
  when covariates are present and the endogenous regressor is binary.

The result object exposes ``.summary()``, ``.to_frame()``,
``.to_dict()``, ``.to_latex()``, ``.to_excel()``, ``.to_word()``, and
``.plot()`` for one-call report output.

References
----------
Anderson, T.W. and Rubin, H. (1949). [@anderson1949estimation]

Olea, J.L.M. and Pflueger, C. (2013). [@olea2013robust]

Conley, T.G., Hansen, C.B. and Rossi, P.E. (2012). [@conley2012plausibly]

Lee, D.S., McCrary, J., Moreira, M.J. and Porter, J. (2022).
    AER 112, 3260–3290. [@lee2022valid]

Young, A. (2022). EER 147, 104112. [@young2022consistency]

Keane, M.P. and Neal, T. (2024). Annual Review of Economics 16,
    185–212. [@keane2024practical]

Lal, A., Lockhart, M., Xu, Y. and Zu, Z. (2024). Political Analysis
    32(4), 521–540. [@lal2024much]

Blandhol, C., Bonney, J., Mogstad, M. and Torgovitsky, A. (2022/2025).
    NBER WP 29709. [@blandhol2025tsls]

Słoczyński, T. (2024). arXiv:2011.06695. [@sloczynski2024should]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._default_change import announce_default_change
from .._export_path import checks_export_path
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._projection import residualize, unit_lstsq
from ..diagnostics.weak_iv import _tf_level, anderson_rubin_test, tF_critical_value
from ..exceptions import IdentificationFailure, MethodIncompatibility

#: How the reports name the variance behind a test.
_VARIANCE_NAMES = {
    "classic": "homoskedastic",
    "HC0": "HC0 robust",
    "HC1": "HC1 robust",
    "robust": "heteroskedasticity-robust",
    "cluster": "cluster-robust",
}


@dataclass
class IVDiagResult(ResultProtocolMixin):
    """Container for :func:`iv_diag` output.

    Attributes
    ----------
    n : int
        Sample size after listwise deletion.
    n_endog, n_instruments, n_exog : int
        Counts of endogenous regressors, excluded instruments, included
        exogenous controls (excluding intercept).
    endog, instruments, exog : list[str]
        Variable names.
    beta_2sls, se_2sls, t_2sls, p_2sls : float
        2SLS point estimate, analytic SE, t-ratio, p-value (single
        endogenous regressor).
    ci_analytic_2sls : tuple[float, float]
        Analytic Wald CI based on ``se_2sls`` (level = ``1 - alpha``).
    beta_ols, se_ols, ci_ols : float, float, tuple[float, float]
        OLS counterpart (informative comparator; *not* causal).
    first_stage_F : float
        Classical first-stage F.
    effective_F : float
        Olea–Pflueger (2013) robust effective F.
    tF_critical_value : float
        Lee et al. (2022, AER) tF adjusted critical value at the
        effective F (the robust / cluster first-stage Wald F, matching the
        variance of ``se_2sls``), as R ``ivDiag`` computes it. ``inf`` if
        that F is below 4 (6.67 at ``alpha=0.01``); ``nan`` with more than
        one instrument, where the tF procedure is not defined, and with
        ``alpha`` other than 0.05 and 0.01, the levels Lee et al. tabulate.
    ar_stat, ar_pvalue : float
        Anderson–Rubin (1949) F-statistic and p-value at ``h0``.
    ar_ci : tuple[float, float]
        AR confidence set (grid-inverted). ``±inf`` flags a one-/two-
        sided unbounded set.
    clr_ci, k_ci : tuple[float, float] | None
        Hulls of the Moreira (2003) CLR and Kleibergen (2002) K confidence
        sets. ``None`` if not requested.
    clr_set, k_set : list of tuple | None
        The intervals that make up those sets; a K set often has two.
    kp_rk_lm, kp_rk_lm_pvalue, kp_rk_f : float | None
        Kleibergen–Paap (2006) rk LM, p-value, Wald F.
    bootstrap_ci_analytic, bootstrap_ci_pairs, bootstrap_ci_wild
        Pair-/wild-bootstrap CI tuples (or ``None``).
    bootstrap_se_pairs, bootstrap_se_wild : float | None
        Bootstrap standard errors (matching CI sources).
    bootstrap_n : int
        Number of bootstrap replications actually used.
    ltz_ci, ltz_warning : tuple[float, float] | None, str | None
        Conley–Hansen–Rossi LTZ sensitivity CI under
        ``gamma_var = (gamma_sd) ** 2``.
    tF_adjusted_ci : tuple[float, float] | None
        ``beta ± tF_critical_value × se``. ``±inf`` when the effective F
        is below 4 (6.67 at ``alpha=0.01``), ``nan`` with more than one
        instrument or ``alpha`` other than 0.05 and 0.01.
    test_vcov : dict
        The variance behind each reported test: ``'ar'``, ``'clr'``, ``'k'``
        (those computed), ``'kp_rk'``, ``'effective_F'`` and ``'se'`` (the
        2SLS and OLS standard errors). Values are ``'classic'`` (homoskedastic
        errors), ``'HC0'``, ``'HC1'``, ``'robust'`` or ``'cluster'``.
    tsls_late_caveat : str | None
        BBMT (2022/2025) / Słoczyński (2024) caveat text whenever the
        specification is at risk of negative-weight LATE pathologies.
    diagnostics : dict
        All numeric outputs in a flat dict (also returned by
        :meth:`to_dict`). Useful for downstream agent workflows.
    raw : dict
        Internal scratchpad with arrays (residuals, fitted values).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_iv(n=300, n_instruments=2, first_stage=0.6, seed=0)
    >>> r = sp.iv.iv_diag(df, y='y', endog='treatment',
    ...                   instruments=['instrument_1', 'instrument_2'],
    ...                   exog=['x1', 'x2'], n_boot=200, random_state=42)
    >>> isinstance(r, sp.IVDiagResult)
    True
    >>> bool(r.effective_F > 0)        # Olea-Pflueger robust F
    True
    >>> r.to_frame().shape[0] > 0      # tidy diagnostic table
    True
    """

    n: int
    n_endog: int
    n_instruments: int
    n_exog: int
    endog: str
    instruments: List[str]
    exog: List[str]
    alpha: float

    beta_2sls: float
    se_2sls: float
    t_2sls: float
    p_2sls: float
    ci_analytic_2sls: Tuple[float, float]

    beta_ols: float
    se_ols: float
    t_ols: float
    p_ols: float
    ci_ols: Tuple[float, float]

    first_stage_F: float
    effective_F: float
    tF_critical_value: float
    tF_adjusted_ci: Tuple[float, float]

    ar_stat: float
    ar_pvalue: float
    ar_ci: Tuple[float, float]

    kp_rk_lm: Optional[float]
    kp_rk_lm_pvalue: Optional[float]
    kp_rk_f: Optional[float]

    clr_ci: Optional[Tuple[float, float]] = None
    k_ci: Optional[Tuple[float, float]] = None
    clr_set: Optional[List[Tuple[float, float]]] = None
    k_set: Optional[List[Tuple[float, float]]] = None

    bootstrap_n: int = 0
    bootstrap_se_pairs: Optional[float] = None
    bootstrap_ci_pairs: Optional[Tuple[float, float]] = None
    bootstrap_se_wild: Optional[float] = None
    bootstrap_ci_wild: Optional[Tuple[float, float]] = None

    ltz_ci: Optional[Tuple[float, float]] = None
    ltz_warning: Optional[str] = None

    tsls_late_caveat: Optional[str] = None

    test_vcov: Dict[str, str] = field(default_factory=dict)

    diagnostics: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    # ---------- summary table ---------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy summary table — one row per estimator/metric.

        The last column names the variance behind the row.
        """
        used = {k: _VARIANCE_NAMES[v] for k, v in self.test_vcov.items()}
        rows: List[Tuple[Any, ...]] = []
        ci_lo, ci_hi = self.ci_analytic_2sls
        rows.append(
            (
                "2SLS (analytic)",
                self.beta_2sls,
                self.se_2sls,
                self.t_2sls,
                self.p_2sls,
                ci_lo,
                ci_hi,
                used["se"],
            )
        )
        if self.bootstrap_ci_pairs is not None:
            lo, hi = self.bootstrap_ci_pairs
            rows.append(
                (
                    "2SLS (pairs bootstrap)",
                    self.beta_2sls,
                    self.bootstrap_se_pairs,
                    np.nan,
                    np.nan,
                    lo,
                    hi,
                    "bootstrap",
                )
            )
        if self.bootstrap_ci_wild is not None:
            lo, hi = self.bootstrap_ci_wild
            rows.append(
                (
                    "2SLS (wild bootstrap)",
                    self.beta_2sls,
                    self.bootstrap_se_wild,
                    np.nan,
                    np.nan,
                    lo,
                    hi,
                    "bootstrap",
                )
            )
        lo, hi = self.tF_adjusted_ci
        rows.append(
            (
                "2SLS (LMMP tF-adjusted)",
                self.beta_2sls,
                self.se_2sls,
                np.nan,
                np.nan,
                lo,
                hi,
                used["se"],
            )
        )
        lo, hi = self.ar_ci
        rows.append(
            (
                "Anderson–Rubin set",
                np.nan,
                np.nan,
                self.ar_stat,
                self.ar_pvalue,
                lo,
                hi,
                used["ar"],
            )
        )
        if self.clr_ci is not None:
            lo, hi = self.clr_ci
            rows.append(
                ("Moreira CLR set", np.nan, np.nan, np.nan, np.nan, lo, hi, used["clr"])
            )
        if self.k_ci is not None:
            lo, hi = self.k_ci
            rows.append(
                ("Kleibergen K set", np.nan, np.nan, np.nan, np.nan, lo, hi, used["k"])
            )
        if self.ltz_ci is not None:
            lo, hi = self.ltz_ci
            rows.append(
                (
                    "CHR plausibly-exogenous LTZ",
                    self.beta_2sls,
                    np.nan,
                    np.nan,
                    np.nan,
                    lo,
                    hi,
                    used["se"],
                )
            )
        ci_lo, ci_hi = self.ci_ols
        rows.append(
            (
                "OLS (comparator, not causal)",
                self.beta_ols,
                self.se_ols,
                self.t_ols,
                self.p_ols,
                ci_lo,
                ci_hi,
                used["se"],
            )
        )
        return pd.DataFrame(
            rows,
            columns=[
                "estimator",
                "estimate",
                "SE",
                "stat",
                "p-value",
                "CI lower",
                "CI upper",
                "variance",
            ],
        )

    # ---------- summary text ----------------------------------------

    def summary(self) -> str:
        d = self
        lines: List[str] = []
        lines.append("Modern IV reporting bundle  (sp.iv.iv_diag)")
        lines.append("=" * 70)
        lines.append(f"  endog                       : {d.endog}")
        lines.append(f"  instruments                 : {', '.join(d.instruments)}")
        if d.exog:
            lines.append(f"  exogenous controls          : {', '.join(d.exog)}")
        lines.append(
            f"  N = {d.n}, k_endog = {d.n_endog}, k_instr = {d.n_instruments}, "
            f"k_exog = {d.n_exog}"
        )
        lines.append(f"  level                       : {100 * (1 - d.alpha):g} %")
        lines.append("-" * 70)
        lines.append("Strength:")
        lines.append(f"  First-stage F (classical)   : {d.first_stage_F:10.4f}")
        lines.append(f"  Olea–Pflueger effective F   : {d.effective_F:10.4f}")
        if d.kp_rk_f is not None:
            lines.append(
                f"  Kleibergen–Paap rk LM       : {d.kp_rk_lm:10.4f}"
                f"   p = {d.kp_rk_lm_pvalue:.4f}"
            )
            lines.append(f"  Kleibergen–Paap rk Wald F   : {d.kp_rk_f:10.4f}")
        tf_defined = not np.isnan(d.tF_critical_value)
        if tf_defined:
            lines.append(
                f"  LMMP 2022 tF adjusted crit. : {d.tF_critical_value:10.4f}"
                f"   (effective F = {d.effective_F:.2f})"
            )
        else:
            why = (
                "not defined with more than one instrument"
                if d.n_instruments > 1
                else "tabulated for 95% and 99% intervals only"
            )
            lines.append(f"  LMMP 2022 tF adjusted crit. : {why}")
        lines.append("-" * 70)
        lines.append("Point estimate:")
        lines.append(
            f"  2SLS                        : {d.beta_2sls:10.4f}"
            f"   SE = {d.se_2sls:.4f}"
            f"   t = {d.t_2sls:.3f}   p = {d.p_2sls:.4f}"
        )
        ci_lo, ci_hi = d.ci_analytic_2sls
        lines.append(
            f"  Wald  {100 * (1 - d.alpha):g}% CI                : "
            f"[{ci_lo:.4f}, {ci_hi:.4f}]"
        )
        if tf_defined:
            lo, hi = d.tF_adjusted_ci
            lines.append(f"  tF-corrected CI             : [{lo:.4f}, {hi:.4f}]")
        else:
            lines.append(
                "  tF-corrected CI             : n/a (use the Anderson-Rubin "
                "interval)"
            )
        if d.bootstrap_ci_pairs is not None:
            lo, hi = d.bootstrap_ci_pairs
            lines.append(
                f"  Pairs bootstrap (B={d.bootstrap_n})  : "
                f"SE = {d.bootstrap_se_pairs:.4f},  CI [{lo:.4f}, {hi:.4f}]"
            )
        if d.bootstrap_ci_wild is not None:
            lo, hi = d.bootstrap_ci_wild
            lines.append(
                f"  Wild bootstrap (B={d.bootstrap_n})    : "
                f"SE = {d.bootstrap_se_wild:.4f},  CI [{lo:.4f}, {hi:.4f}]"
            )
        lines.append("-" * 70)
        lines.append("Weak-IV-robust inference (size correct under any F):")
        kind, se_kind = d.test_vcov["ar"], d.test_vcov["se"]
        tests = ["AR"] + [q.upper() for q in ("clr", "k") if q in d.test_vcov]
        lines.append(f"  Variance of {' / '.join(tests):<16}: {_VARIANCE_NAMES[kind]}")
        if kind != se_kind:
            lines.append(
                f"  Note: the SE above is {_VARIANCE_NAMES[se_kind]}, these tests "
                "assume homoskedastic\n        errors. test_vcov='vcov' makes "
                "them follow vcov."
            )
        lo, hi = d.ar_ci
        lines.append(
            f"  Anderson–Rubin F            : {d.ar_stat:10.4f}"
            f"   p = {d.ar_pvalue:.4f}"
        )
        lines.append(
            f"  AR  {100 * (1 - d.alpha):g}% confidence set    : "
            f"[{lo:.4f}, {hi:.4f}]"
        )
        if d.clr_ci is not None:
            lo, hi = d.clr_ci
            lines.append(
                f"  Moreira CLR  {100 * (1 - d.alpha):g}% set    : "
                f"[{lo:.4f}, {hi:.4f}]"
            )
        if d.k_ci is not None:
            lo, hi = d.k_ci
            lines.append(
                f"  Kleibergen K  {100 * (1 - d.alpha):g}% set   : "
                f"[{lo:.4f}, {hi:.4f}]"
            )
        for label, pieces in (("CLR", d.clr_set), ("K", d.k_set)):
            if pieces and len(pieces) > 1:
                parts = " U ".join(f"[{a:.4f}, {b:.4f}]" for a, b in pieces)
                lines.append(f"  {label} set (the line above is its hull): {parts}")
        if d.ltz_ci is not None:
            lo, hi = d.ltz_ci
            lines.append("-" * 70)
            lines.append("Plausibly exogenous (Conley–Hansen–Rossi 2012, LTZ):")
            lines.append(
                f"  LTZ  {100 * (1 - d.alpha):g}% CI            : "
                f"[{lo:.4f}, {hi:.4f}]"
            )
            if d.ltz_warning:
                lines.append(f"  Note                        : {d.ltz_warning}")
        lines.append("-" * 70)
        lines.append("OLS comparator (NOT a causal estimate):")
        ci_lo, ci_hi = d.ci_ols
        lines.append(
            f"  OLS                         : {d.beta_ols:10.4f}"
            f"   SE = {d.se_ols:.4f}   p = {d.p_ols:.4f}"
        )
        lines.append(f"  CI                          : [{ci_lo:.4f}, {ci_hi:.4f}]")
        if d.tsls_late_caveat:
            lines.append("=" * 70)
            lines.append("⚠ Interpretation caveat:")
            lines.append("  " + d.tsls_late_caveat.replace("\n", "\n  "))
        lines.append("=" * 70)
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()

    # ---------- serialisation ---------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return all numeric diagnostics as a flat dict (jsonable)."""
        return dict(self.diagnostics)

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_latex(  # type: ignore[override]
        self,
        caption: Optional[str] = None,
        label: Optional[str] = None,
        float_format: str = "%.4f",
    ) -> str:
        """Render the summary table as a LaTeX ``tabular`` string."""
        df = self.to_frame()
        try:
            tex = df.to_latex(
                index=False, escape=False, na_rep="—", float_format=float_format
            )
        except TypeError:  # pragma: no cover
            # pandas < 1.4 fallback
            tex = df.to_latex(index=False, escape=False, na_rep="—")
        if caption or label:
            cap = f"\\caption{{{caption}}}\n" if caption else ""
            lab = f"\\label{{{label}}}\n" if label else ""
            tex = (
                "\\begin{table}[!htbp]\n\\centering\n"
                + cap
                + lab
                + tex
                + "\\end{table}"
            )
        return str(tex)

    @checks_export_path("excel")
    def to_excel(self, path: str) -> None:
        """Write the summary table to ``path`` (one sheet)."""
        self.to_frame().to_excel(path, index=False, sheet_name="iv_diag")

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    @checks_export_path("word")
    def to_word(  # type: ignore[override]
        self, path: str, title: Optional[str] = None
    ) -> None:
        """Write the summary table to a .docx file (requires python-docx)."""
        try:
            from docx import Document
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "to_word requires python-docx. Install with `pip install python-docx`."
            ) from exc
        doc = Document()
        if title:
            doc.add_heading(title, level=1)
        df = self.to_frame()
        table = doc.add_table(rows=1 + len(df), cols=len(df.columns))
        table.style = "Light List"
        for j, col in enumerate(df.columns):
            table.rows[0].cells[j].text = str(col)
        for i, row in df.iterrows():
            for j, col in enumerate(df.columns):
                v = row[col]
                cell_text = (
                    "—"
                    if (isinstance(v, float) and not np.isfinite(v))
                    else (f"{v:.4f}" if isinstance(v, float) else str(v))
                )
                table.rows[i + 1].cells[j].text = cell_text
        if self.tsls_late_caveat:
            doc.add_paragraph("Caveat: " + self.tsls_late_caveat, style="Intense Quote")
        doc.save(path)

    def plot(self, kind: str = "diagnostic", **kwargs: Any) -> Any:
        """Dispatch to :mod:`statspai.iv.plot` plotting helpers.

        Parameters
        ----------
        kind : {'diagnostic', 'forest', 'weak_iv', 'first_stage'}
            Which plot to render. ``'diagnostic'`` returns the 2x2 panel.
        """
        from . import plot as _ivplot  # lazy: matplotlib

        if kind == "diagnostic":
            return _ivplot.plot_iv_diagnostics(self, **kwargs)
        if kind == "forest":
            return _ivplot.plot_iv_forest_from_diag(self, **kwargs)
        if kind == "weak_iv":
            return _ivplot.plot_weak_iv_ci_overlay(self, **kwargs)
        if kind == "first_stage":
            raw = self.raw
            return _ivplot.plot_first_stage(
                endog=raw["D"],
                instruments=raw["Z"],
                exog=raw["W_no_const"],
                endog_name=self.endog,
                **kwargs,
            )
        raise ValueError(
            f"Unknown plot kind={kind!r}. Choose 'diagnostic', 'forest', "
            f"'weak_iv', or 'first_stage'."
        )


# ═══════════════════════════════════════════════════════════════════════
#  Internal helpers
# ═══════════════════════════════════════════════════════════════════════


def _prep_inputs(
    data: pd.DataFrame,
    y: str,
    endog: str,
    instruments: Sequence[str],
    exog: Optional[Sequence[str]] = None,
    cluster: Optional[Union[str, np.ndarray]] = None,
    absorb: Optional[Sequence[str]] = None,
) -> Tuple[
    pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]
]:
    """Listwise-drop, return (df_clean, Y, D, Z, W_with_const, cluster_arr)."""
    instruments = list(instruments)
    exog_l = list(exog) if exog else []
    cluster_col = cluster if isinstance(cluster, str) else None
    cols = [y, endog] + instruments + exog_l
    if cluster_col is not None:
        cols = cols + [cluster_col]
    cols = cols + list(absorb or [])
    cols = list(dict.fromkeys(cols))
    # Complete cases as a positional mask: an external cluster array is
    # aligned with the rows of ``data`` by position, whatever its index.
    # (Indexing the array with the surviving index *labels* gave rows other
    # rows' cluster ids on a shuffled frame and IndexError on an offset one.)
    ext_cluster = None
    if cluster_col is None and cluster is not None:
        if not isinstance(cluster, (np.ndarray, pd.Series, list, tuple)):
            raise MethodIncompatibility(
                "cluster must be a column name or an array with one id per row."
            )
        ext_cluster = np.asarray(cluster)
        if ext_cluster.ndim != 1 or len(ext_cluster) != len(data):
            raise MethodIncompatibility(
                f"cluster array length {len(ext_cluster)} does not match data "
                f"length {len(data)}."
            )
    frame = data[cols]
    keep_rows = frame.notna().all(axis=1).to_numpy()
    if ext_cluster is not None:
        # a row without a cluster id is dropped, as it is when the cluster
        # is a column of ``data``
        keep_rows = keep_rows & ~np.asarray(pd.isna(ext_cluster))
    df = frame.loc[keep_rows].reset_index(drop=True)
    Y = df[y].to_numpy(dtype=float)
    D = df[endog].to_numpy(dtype=float)
    Z = df[instruments].to_numpy(dtype=float)
    if exog_l:
        Wx = df[exog_l].to_numpy(dtype=float)
        W = np.column_stack([np.ones(len(df)), Wx])
    else:
        W = np.ones((len(df), 1))
    if cluster_col is not None:
        cluster_arr = df[cluster_col].to_numpy()
    elif ext_cluster is not None:
        cluster_arr = ext_cluster[keep_rows]
    else:
        cluster_arr = None
    return df, Y, D, Z, W, cluster_arr


def _omit_redundant(
    df: pd.DataFrame, exog: List[str], W: np.ndarray, absorbed: bool
) -> Tuple[List[str], np.ndarray]:
    """The independent controls and their columns of ``W``, with a note."""
    from ..core._collinear import drop_collinear

    if not exog:
        return exog, W
    if absorbed:
        # what demeaning leaves of a control the effects span is rounding
        raw = df[exog].to_numpy(dtype=float)
        spread = np.linalg.norm(raw - raw.mean(axis=0), axis=0)
        rounding = 1e-7 * spread + 1e-12 * np.linalg.norm(raw, axis=0)
        W = np.where(np.linalg.norm(W, axis=0) <= rounding, 0.0, W)
    design = np.column_stack([np.ones(len(W)), W]) if absorbed else W
    _, kept, _, at = drop_collinear(design, ["_cons", *exog], "iv_diag", stacklevel=6)
    return kept[1:], design[:, at[1:] if absorbed else at]


def _two_sls_point(
    Y: np.ndarray, D: np.ndarray, Z: np.ndarray, W: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return (beta_endog, full coefficient vector, residuals)."""
    Z_full = np.column_stack([Z, W])
    X = np.column_stack([D.reshape(-1, 1), W])
    coef = unit_lstsq(Z_full @ unit_lstsq(Z_full, X), Y)
    beta = float(coef[0])
    resid = Y - X @ coef  # 2SLS residuals computed at original X, not X_hat
    return beta, coef, resid


def _se_of_slope(
    d_hat: np.ndarray,
    d: np.ndarray,
    resid: np.ndarray,
    k: int,
    cluster: Optional[np.ndarray],
    vcov: str,
) -> float:
    """Standard error of ``d_hat'y / d_hat'd``, all net of the controls.

    By Frisch-Waugh this is the first diagonal element of the 2SLS sandwich
    of the full model (of the OLS one with ``d_hat = d``). Through 1.67.0 it
    was read off the pseudo-inverse of the full cross-product, which lost the
    regressor beside a control with a large mean, such as a Unix timestamp:
    the standard error came out as 1e-20. ``k`` counts every regressor.
    """
    n = len(resid)
    bread = float(d_hat @ d)
    if cluster is None and vcov == "classic":
        rss = float(resid @ resid)
        return float(np.sqrt(rss / max(n - k, 1) / float(d_hat @ d_hat)))
    scores = d_hat * resid
    scale = 1.0
    if cluster is not None:
        _, codes = np.unique(cluster, return_inverse=True)
        G = int(codes.max()) + 1
        scores = np.bincount(codes, weights=scores, minlength=G)
        scale = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    elif vcov == "HC1":
        scale = n / max(n - k, 1)
    return float(np.sqrt(scale * float(scores @ scores)) / abs(bread))


def _ols_point(
    Y: np.ndarray,
    D: np.ndarray,
    W: np.ndarray,
    cluster: Optional[np.ndarray] = None,
    vcov: str = "HC1",
    n_absorbed: int = 0,
) -> Tuple[float, float, np.ndarray]:
    """Return (beta_ols, se_ols, residuals).

    The standard error uses the same ``vcov`` / ``cluster`` choice and the
    same finite-sample factors as the 2SLS standard error it is printed
    beside (``_se_2sls_robust``), which is also what ``ivDiag`` reports.
    Through 1.28.0 it was always the homoskedastic SE, whatever ``vcov``
    and ``cluster`` said.
    """
    if cluster is None and vcov not in ("HC0", "HC1", "classic"):
        raise MethodIncompatibility(
            f"vcov must be 'HC0', 'HC1' or 'classic'; got {vcov!r}"
        )
    y, d = residualize(np.column_stack([Y, D]), W).T
    beta = float(d @ y / (d @ d))
    resid = y - beta * d
    k = 1 + W.shape[1] + n_absorbed
    return beta, _se_of_slope(d, d, resid, k, cluster, vcov), resid


def _se_2sls_robust(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    beta: float,
    cluster: Optional[np.ndarray] = None,
    vcov: str = "HC1",
    n_absorbed: int = 0,
) -> float:
    """Heteroskedasticity-/cluster-robust 2SLS SE for the endog coefficient.

    ``n_absorbed`` adds absorbed fixed-effect degrees of freedom to the
    regressor count in the finite-sample factor, as ``ivreghdfe`` does.
    """
    net = residualize(np.column_stack([Y, D, Z]), W)
    y, d, z = net[:, 0], net[:, 1], net[:, 2:]
    d_hat = z @ unit_lstsq(z, d)
    k = 1 + W.shape[1] + n_absorbed
    return _se_of_slope(d_hat, d, y - beta * d, k, cluster, vcov)


def _bootstrap_se(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    *,
    n_boot: int,
    cluster: Optional[np.ndarray],
    rng: np.random.Generator,
    method: str,
    alpha: float,
) -> Tuple[float, Tuple[float, float], int]:
    """Pairs (default) or wild bootstrap for the 2SLS coefficient.

    Returns (se_b, (lo, hi), B_used).
    """
    n = len(Y)
    betas = np.empty(n_boot)
    successes = 0
    if method == "pairs":
        if cluster is not None:
            groups = np.unique(cluster)
            for b in range(n_boot):
                draw = rng.choice(groups, size=len(groups), replace=True)
                idx = np.concatenate([np.where(cluster == g)[0] for g in draw])
                try:
                    bb, _, _ = _two_sls_point(Y[idx], D[idx], Z[idx], W[idx])
                except Exception:  # pragma: no cover
                    continue
                betas[successes] = bb
                successes += 1
        else:
            for b in range(n_boot):
                idx = rng.integers(0, n, size=n)
                try:
                    bb, _, _ = _two_sls_point(Y[idx], D[idx], Z[idx], W[idx])
                except Exception:  # pragma: no cover
                    continue
                betas[successes] = bb
                successes += 1
    elif method == "wild":
        # Davidson–MacKinnon (2010) wild bootstrap on 2SLS residuals.
        # y_star_i = X_i'β̂ + w_i · û_i, refit 2SLS.
        # Cluster-aware: one Rademacher weight per cluster.
        _, coef_hat, resid = _two_sls_point(Y, D, Z, W)
        X = np.column_stack([D.reshape(-1, 1), W])
        Yhat = X @ coef_hat
        for b in range(n_boot):
            if cluster is None:
                w = rng.choice([-1.0, 1.0], size=n)
            else:
                groups = np.unique(cluster)
                wg = rng.choice([-1.0, 1.0], size=len(groups))
                w = np.empty(n)
                for g_idx, g in enumerate(groups):
                    w[cluster == g] = wg[g_idx]
            Y_star = Yhat + w * resid
            try:
                bb, _, _ = _two_sls_point(Y_star, D, Z, W)
            except Exception:  # pragma: no cover
                continue
            betas[successes] = bb
            successes += 1
    else:
        raise ValueError(f"Unknown bootstrap method {method!r}.")

    if successes < max(50, n_boot // 4):
        return (
            float("nan"),
            (float("nan"), float("nan")),
            successes,
        )  # pragma: no cover
    sample = betas[:successes]
    se_b = float(np.std(sample, ddof=1))
    lo, hi = np.quantile(sample, [alpha / 2, 1 - alpha / 2])
    return (se_b, (float(lo), float(hi)), successes)


def _check_tsls_late_caveat(
    df: pd.DataFrame,
    endog: str,
    exog: Optional[Sequence[str]],
    instruments: Sequence[str],
) -> Optional[str]:
    """Return a caveat string when the spec is at risk of negative-weight LATE.

    Triggers when (a) covariates are present and (b) the endogenous regressor
    is binary 0/1 — the canonical Blandhol–Bonney–Mogstad–Torgovitsky and
    Słoczyński setup.
    """
    if not exog:
        return None
    d = df[endog].dropna()
    uniq = pd.unique(d)
    if len(uniq) > 2:
        return None
    if not set(np.unique(d.astype(float))).issubset({0.0, 1.0}):
        return None
    return (
        "TSLS with covariates and a binary endogenous regressor: linear 2SLS "
        "is in general NOT a positively-weighted average of conditional LATEs "
        "(Blandhol et al. 2022/2025; Słoczyński 2024). Negative weights on "
        "always-/never-takers are possible. To recover a properly weighted "
        "LATE / target-population effect, fit MTE bounds via "
        "`sp.iv(method='mte')` or `sp.iv(method='ivmte_bounds')`, or "
        "use a fully nonparametric (saturated) covariate specification."
    )


# ═══════════════════════════════════════════════════════════════════════
#  Public entry point
# ═══════════════════════════════════════════════════════════════════════


@records_call("iv_diag")
@accepts_aliases(vce="vcov", seed="random_state")
def iv_diag(
    data: pd.DataFrame,
    y: str,
    endog: str,
    instruments: Union[str, Sequence[str]],
    exog: Optional[Union[str, Sequence[str]]] = None,
    *,
    absorb: Optional[Union[str, Sequence[str]]] = None,
    cluster: Optional[Union[str, np.ndarray]] = None,
    h0: float = 0.0,
    alpha: float = 0.05,
    vcov: str = "HC1",
    n_boot: int = 1000,
    boot_methods: Sequence[str] = ("pairs",),
    include_clr_ci: bool = False,
    include_k_ci: bool = False,
    grid_size: int = 401,
    ltz_gamma_sd: Optional[float] = None,
    random_state: Optional[int] = None,
    test_vcov: Optional[Literal["classic", "vcov"]] = None,
) -> IVDiagResult:
    """
    Modern IV reporting bundle (single-endogenous, post-2022 standard).

    Returns a single :class:`IVDiagResult` containing:

    - 2SLS point estimate, analytic + bootstrap SEs, and Wald CI;
    - Olea–Pflueger effective F + Lee–McCrary–Moreira–Porter (2022) tF
      adjusted critical value and tF-corrected CI;
    - Anderson–Rubin (1949) F + AR confidence set; optional CLR / K
      confidence sets (Moreira 2003; Kleibergen 2002, 2005);
    - Kleibergen–Paap (2006) rk LM and Wald F;
    - Conley–Hansen–Rossi (2012) plausibly-exogenous LTZ sensitivity
      CI when ``ltz_gamma_sd`` is supplied;
    - the BBMT (2022/2025) / Słoczyński (2024) "TSLS-vs-LATE" caveat
      when covariates are present and the endogenous regressor is
      binary;
    - OLS comparator (informative; not causal).

    Parameters
    ----------
    data : DataFrame
    y : str
    endog : str
        Outcome and (single) endogenous regressor column names.
    instruments : str or list[str]
        Excluded instruments.
    exog : str or list[str], optional
        Included exogenous controls (intercept added automatically).
    cluster : str or array-like, optional
        Cluster variable for cluster-robust SEs and cluster bootstrap.
    h0 : float, default 0.0
        Null hypothesis value used by AR / CLR / K test.
    alpha : float, default 0.05
        Significance level for all CIs.
    vcov : {'HC0', 'HC1', 'classic'}
        Covariance type for the analytic SE and the Olea–Pflueger effective
        F. The Anderson-Rubin / CLR / K tests follow it only with
        ``test_vcov='vcov'``.
    n_boot : int, default 1000
        Bootstrap replications. Set to ``0`` to skip bootstrap.
    boot_methods : tuple of {'pairs', 'wild'}
        Which bootstraps to run.  Both can be requested.
    include_clr_ci, include_k_ci : bool
        Optionally invert CLR / K tests on a grid for the matching
        confidence set (slower; CLR critical values are the exact
        conditional quantiles). With ``cluster`` the tests are the
        cluster-robust ones of Stata ``weakiv``, as in
        ``sp.weakrobust(cluster=)``; without it ``test_vcov`` chooses
        their variance.
    grid_size : int
        Resolution of the AR / CLR / K grid inversion.
    ltz_gamma_sd : float, optional
        If supplied, run Conley–Hansen–Rossi LTZ sensitivity with prior
        ``γ ~ N(0, ltz_gamma_sd**2)``, independent across instruments, on
        top of the variance chosen by ``vcov`` / ``cluster`` (R
        ``ivDiag::ltz``). Otherwise, LTZ is skipped.
    random_state : int, optional
        Seed for bootstrap and CLR Monte-Carlo.
    test_vcov : {'classic', 'vcov'}, optional
        Variance behind the Anderson-Rubin, CLR and K tests.

        - ``None`` (default): cluster-robust with ``cluster``; otherwise the
          tests assume homoskedastic errors whatever ``vcov`` says, as R
          ``ivmodel`` does. StatsPAI 2.0 changes this default to
          ``'vcov'``. Until then a call without ``cluster`` whose ``vcov``
          is not ``'classic'`` warns; naming a value silences it.
        - ``'vcov'``: the tests use the variance of the standard error. With
          ``'HC0'`` / ``'HC1'`` the Anderson-Rubin test is the robust Wald F
          test of the instruments in the regression of ``y - b * endog`` (R
          ``ivDiag::AR_test``, which is HC1; Stata ``regress,
          vce(robust)`` and ``testparm``). The CLR and K sets are those of
          Stata ``weakiv ..., robust`` for ``'HC0'`` and ``weakiv ...,
          robust small`` for ``'HC1'``.
        - ``'classic'``: homoskedastic errors, stated explicitly. Not
          available with ``cluster``.

        ``result.test_vcov``, ``summary()`` and the last column of
        ``to_frame()`` name the variance each statistic used.

    Returns
    -------
    IVDiagResult

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_iv(n=300, n_instruments=2, first_stage=0.6, seed=0)
    >>> r = sp.iv.iv_diag(df, y='y', endog='treatment',
    ...                   instruments=['instrument_1', 'instrument_2'],
    ...                   exog=['x1', 'x2'],
    ...                   n_boot=200, ltz_gamma_sd=0.05,
    ...                   random_state=42)
    >>> isinstance(r, sp.IVDiagResult)
    True
    >>> bool(r.effective_F > 0)              # Olea-Pflueger robust F
    True
    >>> r.to_frame().shape[0] > 0            # tidy diagnostic table
    True
    >>> _ = r.summary()                      # human-readable report
    >>> _ = r.to_latex(caption='IV diagnostic bundle')
    >>> fig = r.plot('diagnostic')           # 2x2 diagnostic panel
    >>> fig.savefig('iv_diag.png')           # doctest: +SKIP

    Notes
    -----
    - The bundle is **single-endogenous** by design; for multiple
      endogenous regressors use :func:`sp.iv.weakrobust` plus
      :func:`sp.iv.sanderson_windmeijer` per regressor.
    - The tF-corrected CI follows LMMP 2022: it widens (vs. the Wald
      CI) by exactly the multiplicative ratio
      ``c(F) / 1.96`` and equals ``±∞`` when ``F < 4``; at ``alpha=0.01``
      the ratio is ``c(F) / 2.576`` and the bound 6.67. It is indexed
      by the effective F and reported only in the just-identified case,
      as in R ``ivDiag``.
    - ``se_ols`` follows ``vcov`` / ``cluster`` like ``se_2sls``.
    - With controls or absorbed effects R ``ivDiag::AR_test`` leaves them out
      of its degrees of freedom; with ``test_vcov='vcov'`` they are counted,
      as Stata and ``lmtest::waldtest`` do, so ``ar_stat`` is ``(n - k_w -
      k_z) / (n - 1 - k_z)`` times that of ivDiag (``k_w`` counts the
      constant, the controls and the absorbed effects).
    - The bootstrap is implemented as a pairs (or wild Rademacher)
      bootstrap; see Young (2022, EER 147, 104112) for why analytic SEs
      can be unreliable. Cluster-bootstrap is used automatically when
      ``cluster`` is supplied.
    """
    if isinstance(instruments, str):
        instruments = [instruments]
    instruments = list(instruments)
    if exog is not None and isinstance(exog, str):
        exog = [exog]
    exog_l = list(exog) if exog else []

    absorb_l = (
        [t.strip() for t in absorb.split("+") if t.strip()]
        if isinstance(absorb, str)
        else list(absorb or [])
    )
    from .weak_iv_ci import _check_instrument_rank, _check_level

    _check_level(alpha, "alpha")
    if test_vcov not in (None, "classic", "vcov"):
        raise MethodIncompatibility(
            f"test_vcov must be None, 'classic' or 'vcov'; got {test_vcov!r}.",
            recovery_hint="Name the variance in vcov ('HC0', 'HC1' or 'classic') "
            "and pass test_vcov='vcov' to make the tests follow it.",
        )
    if test_vcov == "classic" and cluster is not None:
        raise MethodIncompatibility(
            "test_vcov='classic' and cluster are alternatives: with cluster the "
            "Anderson-Rubin / CLR / K tests are cluster-robust.",
            recovery_hint="Drop test_vcov, or drop cluster.",
        )
    if test_vcov is None and cluster is None and str(vcov).lower() != "classic":
        announce_default_change(
            "iv_diag",
            "test_vcov",
            today="'classic'",
            later="'vcov'",
            why="The Anderson-Rubin, CLR and K tests then use the variance "
            f"named in vcov ({vcov!r}) instead of assuming homoskedastic "
            "errors. The estimate, its standard error and the first-stage F "
            "do not change.",
        )
    df_clean, Y, D, Z, W, cluster_arr = _prep_inputs(
        data, y, endog, instruments, exog_l, cluster, absorb_l
    )
    fe_dof = 0
    fe_rank = 0
    if absorb_l:
        from ..fast.demean import demean as _demean
        from ..inference._dof import absorbed_dof_charge

        k_z_pre = Z.shape[1]
        stacked = np.column_stack([Y.reshape(-1, 1), D.reshape(-1, 1), Z, W[:, 1:]])
        stacked, info = _demean(stacked, df_clean[absorb_l], drop_singletons=True)
        keep = info.keep_mask
        Y = stacked[:, 0]
        D = stacked[:, 1]
        Z = stacked[:, 2 : 2 + k_z_pre]
        # No constant: the absorbed fixed-effect block already spans it.
        W = stacked[:, 2 + k_z_pre :]
        if cluster_arr is not None:
            cluster_arr = np.asarray(cluster_arr)[keep]
        cl_frame = (
            pd.DataFrame({"__cl": cluster_arr}) if cluster_arr is not None else None
        )
        fe_dof, _nested = absorbed_dof_charge(
            df_clean[absorb_l].iloc[keep].reset_index(drop=True),
            absorb_l,
            list(info.n_fe),
            cl_frame,
        )
        df_clean = df_clean.iloc[keep].reset_index(drop=True)
        # dimension of the absorbed dummy block (it spans the constant;
        # each further effect loses one level to the previous ones)
        fe_rank = int(sum(info.n_fe)) - (len(absorb_l) - 1)

    # A control that the others (or the absorbed effects) already span is not
    # a regressor: Stata and R leave it out, as ``sp.iv`` does. Through 1.67.0
    # it was counted in the degrees of freedom of every statistic below.
    exog_l, W = _omit_redundant(df_clean, exog_l, W, bool(absorb_l))

    # Frisch-Waugh: everything below works on the columns net of the controls,
    # so that a control (or a regressor) whose mean is large beside its spread
    # costs no digits in the cross-products.
    _Yt, _Dt = residualize(np.column_stack([Y, D]), W).T
    _Zt = residualize(Z, W)
    _d = df_clean[endog].to_numpy(dtype=float)
    if np.linalg.norm(_Dt) <= (
        1e-9 * np.linalg.norm(_d - _d.mean()) + 1e-12 * np.linalg.norm(_d)
    ):
        # Through 1.67.0 its coefficient was shared out between it and them.
        raise IdentificationFailure(
            f"iv_diag: {endog!r} is constant or a linear combination of the "
            "controls (and absorbed effects), so its coefficient is not "
            "identified.",
            recovery_hint="Drop the control that determines it.",
            diagnostics={"endog": endog},
        )

    # A redundant instrument makes Z'Z singular; the rank statistics would
    # be computed from a rounding-level inverse (and their failure only
    # logged). Refused here, as the confidence-set routines refuse it.
    _check_instrument_rank(_Zt, instruments, what="the weak-instrument diagnostics")
    cluster_name: Optional[str] = cluster if isinstance(cluster, str) else None
    if cluster_arr is not None:
        n_clusters = int(pd.Series(cluster_arr).nunique())
        if n_clusters < 2:
            from ..exceptions import DataInsufficient

            raise DataInsufficient(
                "iv_diag: cluster-robust diagnostics need at least two "
                f"clusters; found {n_clusters}.",
                recovery_hint="Cluster on a variable with more than one "
                "value, or drop cluster=.",
                diagnostics={"n_clusters": n_clusters},
            )
        if cluster_name is None:
            # an array: hand it to the column-based routines below as a
            # column, so the AR test and the effective F are clustered too
            cluster_name = "__iv_diag_cluster__"
            df_clean = df_clean.assign(**{cluster_name: cluster_arr})

    n = len(Y)
    k_z = Z.shape[1]
    k_w = W.shape[1] - (0 if absorb_l else 1)  # exclude constant when present

    # ── 2SLS point + analytic SE ──────────────────────────────────────
    beta_2sls, _coef_2sls, resid_2sls = _two_sls_point(_Yt, _Dt, _Zt, W)
    se_2sls = _se_2sls_robust(
        _Yt, _Dt, _Zt, W, beta_2sls, cluster=cluster_arr, vcov=vcov, n_absorbed=fe_dof
    )
    from .._deferred import stats

    t_2sls = beta_2sls / se_2sls if se_2sls > 0 else np.nan
    p_2sls = float(2 * stats.norm.sf(abs(t_2sls))) if np.isfinite(t_2sls) else np.nan
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci_analytic_2sls = (beta_2sls - z_crit * se_2sls, beta_2sls + z_crit * se_2sls)

    # ── OLS comparator ────────────────────────────────────────────────
    beta_ols, se_ols, _ = _ols_point(
        _Yt, _Dt, W, cluster=cluster_arr, vcov=vcov, n_absorbed=fe_dof
    )
    t_ols = beta_ols / se_ols if se_ols > 0 else np.nan
    p_ols = float(2 * stats.norm.sf(abs(t_ols))) if np.isfinite(t_ols) else np.nan
    ci_ols = (beta_ols - z_crit * se_ols, beta_ols + z_crit * se_ols)

    # ── AR / effective F / tF ─────────────────────────────────────────
    se_kind = "cluster" if cluster_arr is not None else vcov
    test_kind = se_kind if cluster_arr is not None or test_vcov == "vcov" else "classic"
    ar_resid_df = int(n - W.shape[1] - k_z - fe_dof)
    ar = anderson_rubin_test(
        data=df_clean,
        y=y,
        endog=endog,
        instruments=instruments,
        exog=exog_l or None,
        h0=h0,
        alpha=alpha,
        vcov=vcov,
        absorb=absorb_l or None,
        cluster=cluster_name,
        ar_vcov="classic" if test_kind == "cluster" else test_kind,
    )
    first_stage_F = float(ar["first_stage_F"])
    effective_F = float(ar["effective_F"])
    # LMMP (2022) tF: just-identified only, tabulated for alpha 0.05 and 0.01.
    # The F it is indexed by must use the same variance estimator as the
    # t-ratio it adjusts -- the robust / cluster Wald F, which with one
    # instrument is the Olea-Pflueger effective F. That is what R ivDiag
    # passes to its tF(); through 1.28.0 this used the homoskedastic
    # first-stage F whatever ``vcov`` / ``cluster`` said.
    # Through 1.66.0 another alpha gave ``inf`` and an unbounded interval,
    # which is what an effective F below 4 looks like.
    if k_z != 1 or _tf_level(alpha) is None:
        tF_c = np.nan
        tF_ci = (np.nan, np.nan)
    elif not np.isfinite(effective_F):
        tF_c = np.inf
        tF_ci = (-np.inf, np.inf)
    else:
        tF_c = tF_critical_value(effective_F, alpha=alpha)
        if np.isfinite(tF_c):
            tF_ci = (beta_2sls - tF_c * se_2sls, beta_2sls + tF_c * se_2sls)
        else:
            tF_ci = (-np.inf, np.inf)

    # ── Kleibergen-Paap rk ────────────────────────────────────────────
    kp_rk_lm = kp_rk_lm_pvalue = kp_rk_f = None
    try:
        from .weak_identification import kleibergen_paap_rk

        _has_const = not absorb_l
        _exog_rf = (W[:, 1:] if _has_const else W) if W.shape[1] else None
        if _exog_rf is not None and _exog_rf.shape[1] == 0:
            _exog_rf = None
        kp = kleibergen_paap_rk(
            endog=_Dt.reshape(-1, 1),
            instruments=_Zt,
            exog=_exog_rf,
            add_const=_has_const,
            cov_type="cluster" if cluster_arr is not None else "robust",
            cluster=cluster_arr if cluster_arr is not None else None,
            n_absorbed=fe_dof,
        )
        kp_rk_lm = float(kp.rk_lm)
        kp_rk_lm_pvalue = float(kp.rk_lm_pvalue)
        kp_rk_f = float(kp.rk_f)
    except Exception as exc:  # pragma: no cover
        from ..core._fallback import warn_fallback

        warn_fallback(
            "iv_diag Kleibergen-Paap rk statistics",
            exc,
            "they are omitted from the report",
        )

    # ── Optional CLR / K confidence sets ──────────────────────────────
    clr_ci = k_ci = None
    clr_set = k_set = None
    if include_clr_ci or include_k_ci:
        try:
            from .weak_iv_ci import _clr_set, _k_set

            level = 1.0 - alpha
            # The sets describe the same model as the point estimate: the
            # outcome, regressor and instruments net of the controls and of
            # any absorbed fixed effects (Frisch-Waugh), with the absorbed
            # dummies counted in the residual degrees of freedom. Before
            # the 2026-10 fix they were computed from the raw columns, i.e. for the
            # model without the fixed effects.
            _kW = W.shape[1] + fe_rank
            if test_kind != "classic":
                # Robust or clustered: the LM forms of Stata weakiv, as
                # ``sp.weakrobust(test_vcov=)`` reports them; HC1 adds the
                # finite-sample factor of ``weakiv, robust small``. Through
                # 1.66.0 these two sets ignored the clusters while the
                # Anderson-Rubin set above used them.
                from ..diagnostics._weakiv_lm import WeakIVLM, invert_pvalues

                _lm = WeakIVLM(
                    _Yt,
                    _Dt,
                    _Zt,
                    vcov="cluster" if test_kind == "cluster" else "robust",
                    cluster_codes=(
                        pd.factorize(np.asarray(cluster_arr))[0]
                        if test_kind == "cluster"
                        else None
                    ),
                    scale=n / max(ar_resid_df, 1) if test_kind == "HC1" else 1.0,
                )
                _keys = ["clr_p"] * include_clr_ci + ["k_p"] * include_k_ci
                _sets = invert_pvalues(
                    lambda b: _lm.at([b], clr_alpha=alpha),
                    _keys,
                    alpha,
                    beta_2sls,
                    se_2sls,
                )
                _hull = {
                    q: (v[0][0], v[-1][1]) if v else (np.nan, np.nan)
                    for q, v in _sets.items()
                }
                clr_set, clr_ci = _sets.get("clr_p"), _hull.get("clr_p")
                k_set, k_ci = _sets.get("k_p"), _hull.get("k_p")
            elif include_clr_ci:
                clr_cs = _clr_set(
                    _Yt,
                    _Dt,
                    _Zt,
                    _kW,
                    n,
                    level=level,
                    n_grid=grid_size,
                    beta_grid=None,
                    n_sim=4000,
                    random_state=random_state,
                    method="exact",
                )
                clr_ci = (float(clr_cs.lower), float(clr_cs.upper))
                clr_set = clr_cs.as_intervals()
            if include_k_ci and test_kind == "classic":
                k_cs = _k_set(
                    _Yt, _Dt, _Zt, _kW, n, level=level, n_grid=grid_size, beta_grid=None
                )
                k_ci = (float(k_cs.lower), float(k_cs.upper))
                k_set = k_cs.as_intervals()
        except Exception as exc:  # pragma: no cover
            from ..core._fallback import warn_fallback

            warn_fallback(
                "iv_diag CLR / K confidence sets",
                exc,
                "the sets that did not complete are omitted from the report",
            )

    # ── Bootstrap ─────────────────────────────────────────────────────
    rng = np.random.default_rng(random_state)
    se_pairs = ci_pairs = se_wild = ci_wild = None
    boot_n_pairs = 0
    boot_n_wild = 0
    if n_boot > 0:
        for m in boot_methods:
            se_b, ci_b, used = _bootstrap_se(
                _Yt,
                _Dt,
                _Zt,
                W,
                n_boot=n_boot,
                cluster=cluster_arr,
                rng=rng,
                method=m,
                alpha=alpha,
            )
            if m == "pairs":
                se_pairs, ci_pairs, boot_n_pairs = se_b, ci_b, used
            elif m == "wild":
                se_wild, ci_wild, boot_n_wild = se_b, ci_b, used
    # Headline `bootstrap_n`: if both methods ran, return min so a
    # conservative reader knows the weakest CI's replication count.
    if boot_n_pairs and boot_n_wild:
        boot_used = min(boot_n_pairs, boot_n_wild)
    else:
        boot_used = boot_n_pairs or boot_n_wild

    # ── Plausibly exogenous (LTZ) ─────────────────────────────────────
    ltz_ci = None
    ltz_warning = None
    if ltz_gamma_sd is not None:
        # Conley-Hansen-Rossi (2012): the prior variance, carried into the
        # coefficient by the 2SLS projection (``_load``), is added to the
        # variance reported above. The interval keeps the vcov, the clusters
        # and the absorbed effects of the bundle, as R ``ivDiag::ltz``.
        # Through 1.66.0 it came from a classical 2SLS without any of them.
        _Dfit = _Zt @ unit_lstsq(_Zt, _Dt)
        _load = _Dfit @ _Zt / float(_Dfit @ _Dt)
        _sd = float(ltz_gamma_sd)
        _size = float(np.linalg.norm(_load))
        se_ltz = float(np.hypot(se_2sls, _sd * _size))
        ltz_ci = (
            float(beta_2sls - z_crit * se_ltz),
            float(beta_2sls + z_crit * se_ltz),
        )
        # Tipping point: the smallest |γ| with β̂ - load'γ = 0. Through
        # 1.66.0 |β̂| / σ_γ, which left the projection out and so depended
        # on the units of the instrument.
        gamma_tip = abs(beta_2sls) / _size
        tip_sigmas = gamma_tip / _sd if _sd > 0 else float("inf")
        ltz_warning = (
            f"Sensitivity prior γ ~ N(0, {_sd:g}^2). A direct effect of the "
            f"instrument(s) on the outcome of size |γ| = {gamma_tip:.4f} "
            f"({tip_sigmas:.1f} × σ_γ) would zero out the 2SLS estimate "
            f"{beta_2sls:.4f}."
        )

    # ── TSLS-as-LATE caveat ───────────────────────────────────────────
    tsls_caveat = _check_tsls_late_caveat(df_clean, endog, exog_l, instruments)

    variances = {"se": se_kind, "effective_F": se_kind, "ar": test_kind}
    if clr_ci is not None:
        variances["clr"] = test_kind
    if k_ci is not None:
        variances["k"] = test_kind
    if kp_rk_f is not None:
        variances["kp_rk"] = "cluster" if cluster_arr is not None else "robust"

    diagnostics: Dict[str, Any] = {
        "n": int(n),
        "n_endog": 1,
        "n_instruments": int(k_z),
        "n_exog": int(k_w),
        "alpha": float(alpha),
        "beta_2sls": float(beta_2sls),
        "se_2sls": float(se_2sls),
        "t_2sls": float(t_2sls) if np.isfinite(t_2sls) else None,
        "p_2sls": float(p_2sls) if np.isfinite(p_2sls) else None,
        "ci_analytic_2sls": [float(ci_analytic_2sls[0]), float(ci_analytic_2sls[1])],
        "beta_ols": float(beta_ols),
        "se_ols": float(se_ols),
        "ci_ols": [float(ci_ols[0]), float(ci_ols[1])],
        "first_stage_F": float(first_stage_F),
        "effective_F": float(effective_F),
        "tF_critical_value": float(tF_c),
        "tF_adjusted_ci": [float(tF_ci[0]), float(tF_ci[1])],
        "ar_stat": float(ar["ar_stat"]),
        "ar_pvalue": float(ar["ar_pvalue"]),
        "ar_ci": [float(ar["ar_ci"][0]), float(ar["ar_ci"][1])],
        "kp_rk_lm": kp_rk_lm,
        "kp_rk_lm_pvalue": kp_rk_lm_pvalue,
        "kp_rk_f": kp_rk_f,
        "clr_ci": list(clr_ci) if clr_ci else None,
        "k_ci": list(k_ci) if k_ci else None,
        "clr_set": [list(piece) for piece in clr_set] if clr_set else None,
        "k_set": [list(piece) for piece in k_set] if k_set else None,
        "bootstrap_n": int(boot_used),
        "bootstrap_se_pairs": se_pairs,
        "bootstrap_ci_pairs": list(ci_pairs) if ci_pairs else None,
        "bootstrap_se_wild": se_wild,
        "bootstrap_ci_wild": list(ci_wild) if ci_wild else None,
        "ltz_ci": list(ltz_ci) if ltz_ci else None,
        "tsls_late_caveat": tsls_caveat,
        "test_vcov": dict(variances),
    }

    # with absorbed effects W never had a constant to take off
    W_no_const = W if absorb_l else W[:, 1:]
    return IVDiagResult(
        n=n,
        n_endog=1,
        n_instruments=k_z,
        n_exog=k_w,
        endog=endog,
        instruments=instruments,
        exog=exog_l,
        alpha=alpha,
        beta_2sls=beta_2sls,
        se_2sls=se_2sls,
        t_2sls=float(t_2sls) if np.isfinite(t_2sls) else float("nan"),
        p_2sls=float(p_2sls) if np.isfinite(p_2sls) else float("nan"),
        ci_analytic_2sls=ci_analytic_2sls,
        beta_ols=beta_ols,
        se_ols=se_ols,
        t_ols=float(t_ols) if np.isfinite(t_ols) else float("nan"),
        p_ols=float(p_ols) if np.isfinite(p_ols) else float("nan"),
        ci_ols=ci_ols,
        first_stage_F=first_stage_F,
        effective_F=effective_F,
        tF_critical_value=tF_c,
        tF_adjusted_ci=tF_ci,
        ar_stat=float(ar["ar_stat"]),
        ar_pvalue=float(ar["ar_pvalue"]),
        ar_ci=tuple(ar["ar_ci"]),
        kp_rk_lm=kp_rk_lm,
        kp_rk_lm_pvalue=kp_rk_lm_pvalue,
        kp_rk_f=kp_rk_f,
        clr_ci=clr_ci,
        k_ci=k_ci,
        clr_set=clr_set,
        k_set=k_set,
        bootstrap_n=boot_used,
        bootstrap_se_pairs=se_pairs,
        bootstrap_ci_pairs=ci_pairs,
        bootstrap_se_wild=se_wild,
        bootstrap_ci_wild=ci_wild,
        ltz_ci=ltz_ci,
        ltz_warning=ltz_warning,
        tsls_late_caveat=tsls_caveat,
        test_vcov=variances,
        diagnostics=diagnostics,
        raw={
            "Y": Y,
            "D": D,
            "Z": Z,
            "W": W,
            "W_no_const": W_no_const if W_no_const.shape[1] else None,
            "resid_2sls": resid_2sls,
            "cluster": cluster_arr,
            # the variance and residual degrees of freedom of the AR test,
            # from which the diagnostic panel draws the same curve
            "ar_vcov": str(ar["ar_vcov"]),
            "ar_df": tuple(ar["ar_df"]),
            "ar_resid_df": ar_resid_df,
        },
    )


# ═══════════════════════════════════════════════════════════════════════
#  Compare-across-methods convenience
# ═══════════════════════════════════════════════════════════════════════


def iv_compare(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    *,
    methods: Sequence[str] = ("2sls", "liml", "fuller", "jive"),
    alpha: float = 0.05,
    endog_name: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Run several k-class / JIVE estimators and return a one-row-per-method
    comparison table — useful for quick sensitivity checks across estimators.

    Parameters
    ----------
    formula : str
        IV formula (``"y ~ (d ~ z) + x"``).
    data : DataFrame
    methods : sequence of str
        Methods to dispatch through :func:`sp.iv` (and therefore the
        unified IV dispatcher).
    alpha : float
        For Wald-CI columns.

    Returns
    -------
    DataFrame
        columns ``method``, ``estimate``, ``SE``, ``CI lower``, ``CI upper``,
        ``first_stage_F``, ``effective_F``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 500
    >>> x = rng.normal(size=n)
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> d = 0.6 * z1 + 0.4 * z2 + 0.3 * x + u + rng.normal(size=n)
    >>> y = 1.5 * d + 0.5 * x + u + rng.normal(size=n)
    >>> df = pd.DataFrame(
    ...     {'y': y, 'd': d, 'z1': z1, 'z2': z2, 'x': x})
    >>> tab = sp.iv_compare('y ~ (d ~ z1 + z2) + x', data=df)
    >>> list(tab['method'])
    ['2sls', 'liml', 'fuller', 'jive']
    >>> [round(b, 2) for b in tab['estimate']]  # true beta 1.5
    [1.41, 1.41, 1.42, 1.39]
    """
    from .._deferred import stats
    from . import _dispatch  # late import to avoid circulars

    z_crit = float(stats.norm.ppf(1 - alpha / 2))

    # Pre-resolve endog name from the formula so we can look it up
    # consistently across heterogeneous result classes.
    if formula is not None:
        from ..core.utils import refuse_bar_block
        from ..regression.iv import IV_BAR_HINT, _two_part_to_block_formula

        refuse_bar_block(
            _two_part_to_block_formula(formula), "sp.iv_compare", IV_BAR_HINT
        )

    canonical_endog = endog_name
    if canonical_endog is None and formula is not None and data is not None:
        try:
            from ..core.utils import parse_formula

            parsed = parse_formula(formula)
            ends = parsed.get("endogenous") or []
            if ends:
                canonical_endog = ends[0]
        except Exception:  # pragma: no cover
            pass

    rows = []
    for m in methods:
        try:
            res = _dispatch(formula=formula, data=data, method=m, **kwargs)
        except Exception as exc:  # pragma: no cover
            rows.append(
                (m, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, f"error: {exc}")
            )
            continue
        # Pull the endogenous-coefficient row
        try:
            params = res.params
            std_errors = res.std_errors
            diag = getattr(res, "diagnostics", {}) or {}
            local_endog = canonical_endog
            if local_endog is None or local_endog not in params.index:
                # Fall back: parse "First-stage F (<endog_name>)" diagnostic key.
                for key in diag.keys():
                    k_str = str(key)
                    if k_str.startswith("First-stage F (") and k_str.endswith(")"):
                        local_endog = k_str[len("First-stage F (") : -1]
                        if local_endog in params.index:
                            break
                        local_endog = None
            if (
                local_endog is None
                and hasattr(res, "model")
                and hasattr(res.model, "_endog_names")
            ):
                local_endog = res.model._endog_names[0]
            if local_endog is None:
                # last-resort: pick the LAST non-Intercept param name
                # (works for IVRegression; JIVEResult has endog FIRST,
                # but iv_compare really needs the canonical endog from
                # the formula — provide ``endog_name=`` to avoid ambiguity)
                for k in reversed(list(params.index)):
                    if "Intercept" not in str(k):
                        local_endog = k
                        break
            beta = float(params[local_endog])
            se = float(std_errors[local_endog])
            lo = beta - z_crit * se
            hi = beta + z_crit * se
            diag = getattr(res, "diagnostics", {}) or {}
            # sp.iv stores the first-stage F under a key that names the
            # endogenous regressor; the bare spellings are older ones.
            f_first = diag.get(
                f"First-stage F ({local_endog})",
                diag.get("First-stage F", diag.get("first_stage_F", np.nan)),
            )
            f_eff = diag.get(
                "Olea-Pflueger effective F", diag.get("effective_F", np.nan)
            )
            rows.append(
                (
                    m,
                    beta,
                    se,
                    lo,
                    hi,
                    float(f_first) if f_first not in (None, np.nan) else np.nan,
                    float(f_eff) if f_eff not in (None, np.nan) else np.nan,
                    "ok",
                )
            )
        except Exception as exc:  # pragma: no cover
            rows.append(
                (
                    m,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    f"summary error: {exc}",
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "method",
            "estimate",
            "SE",
            "CI lower",
            "CI upper",
            "first_stage_F",
            "effective_F",
            "status",
        ],
    )


__all__ = ["iv_diag", "iv_compare", "IVDiagResult"]
