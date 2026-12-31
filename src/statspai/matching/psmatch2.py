"""Stata ``psmatch2``-faithful propensity-score matching with a full
post-matching toolkit (balance, common-support plot, PSM-DID).

``sp.psmatch2`` is the migration-friendly front door for analysts coming
from Stata's ``psmatch2`` (Leuven & Sianesi 2003).  It wraps the supported
nearest-neighbour, kernel, and radius propensity-score matching paths in a
:class:`PSMatch2Result` that exposes the matched-sample variables
(``_pscore``, ``_treated``, ``_support``, ``_weight``, ``_y``; plus
``_n1`` … ``_nk``, ``_nn``, ``_pdif`` for nearest-neighbour matching) and the three
operations that ``sp.match`` alone could not previously support:

1. ``.balance()``  — covariate balance on the *matched, weighted* sample
   (the post-matching analogue of Stata ``pstest``).
2. ``.psplot()``   — propensity-score density before/after matching, with
   the controls reweighted by ``_weight`` (the common-support diagnostic).
3. ``.psm_did()``  — weighted PSM-DID: merge ``_weight`` into a panel, keep
   the matched sample, and run the weighted ``y ~ treat * post`` regression
   (Stata's ``reg y i.treat##i.post [aweight=_weight]``, with
   ``weight='fweight'`` available for the ``[fweight=]`` degrees of freedom).

For the pinned Stata 18 ``psmatch2`` paths (nearest-neighbour,
Epanechnikov kernel, and radius matching), the point estimate, analytic
SE, and emitted matched-frame columns match the reference fixtures — see
``tests/reference_parity``.

References
----------
Leuven, E. and Sianesi, B. (2003). PSMATCH2: Stata module to perform full
    Mahalanobis and propensity score matching, common support graphing, and
    covariate imbalance testing. Statistical Software Components S432001.
Rosenbaum, P.R. and Rubin, D.B. (1983). Biometrika, 70(1), 41-55.
Heckman, J.J., Ichimura, H. and Todd, P.E. (1997). Review of Economic
    Studies, 64(4), 605-654.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._frame_output import BoundaryFrame
from .._input_validation import require_choice, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult, SummaryText
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from . import _matched_frame as _mf
from ._psmatch2_options import check_noreplace_trim, trim_rule, weighted_score_column
from ._weight_modes import (
    expand_frequency_weights,
    resolve_weight_mode,
    weight_regime_info,
)

if TYPE_CHECKING:
    from .ps_diagnostics import BalanceDiagnosticsResult

_PSMATCH2_ALTERNATIVES = ["sp.psmatch2", "sp.match", "sp.psm"]


def _psmatch2_error(
    message: str,
    *,
    diagnostics: Optional[dict[str, Any]] = None,
    recovery_hint: str = "Check psmatch2 inputs and option names.",
) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=recovery_hint,
        diagnostics=diagnostics,
        alternative_functions=_PSMATCH2_ALTERNATIVES,
    )


def _require_dataframe(data: Any, context: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise _psmatch2_error(
            f"{context} must be a pandas DataFrame.",
            diagnostics={"context": context, "type": type(data).__name__},
            recovery_hint="Pass a pandas DataFrame.",
        )
    if data.empty:
        raise DataInsufficient(
            f"{context} is empty.",
            recovery_hint="Provide a non-empty matching sample.",
            diagnostics={"context": context, "n_rows": 0},
            alternative_functions=_PSMATCH2_ALTERNATIVES,
        )
    return data


def _missing_column_error(
    column: Any,
    available: Any,
    *,
    label: str,
    message: str,
    extra_diagnostics: Dict[str, Any],
    extra_hint: Optional[str] = None,
) -> ColumnNotFound:
    err = ColumnNotFound.from_missing(
        {label: column},
        list(available),
        message=message,
        extra_hint=extra_hint,
        extra_diagnostics=extra_diagnostics,
    )
    err.alternative_functions = list(_PSMATCH2_ALTERNATIVES)
    return err


def _require_column(
    data: pd.DataFrame, column: Any, role: str, label: Optional[str] = None
) -> str:
    """``column`` itself, or raise; ``label`` is the argument the user typed."""
    if not isinstance(column, str) or not column:
        raise _psmatch2_error(
            f"{role} must be a non-empty column-name string.",
            diagnostics={"role": role, "value": repr(column)},
            recovery_hint="Pass column names as strings.",
        )
    if column not in data.columns:
        raise _missing_column_error(
            column,
            data.columns,
            label=label or role,
            message=f"{role} column {column!r} not found in data.",
            extra_diagnostics={"role": role, "column": column},
        )
    return column


def _normalize_columns(columns: Any, role: str) -> List[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        raw = [columns]
    else:
        try:
            raw = list(columns)
        except TypeError as exc:
            raise _psmatch2_error(
                f"{role} must be a sequence of column-name strings.",
                diagnostics={"role": role, "type": type(columns).__name__},
                recovery_hint=f"Pass {role} as ['x1', 'x2'] or a single string.",
            ) from exc
    out: List[str] = []
    for idx, column in enumerate(raw):
        if not isinstance(column, str) or not column:
            raise _psmatch2_error(
                f"{role}[{idx}] must be a non-empty column-name string.",
                diagnostics={"role": role, "index": idx, "value": repr(column)},
                recovery_hint="Pass column names as strings.",
            )
        out.append(column)
    return out


# ======================================================================
# pstest result
# ======================================================================


class PSTestResult(ResultProtocolMixin):
    """Stata ``pstest``-shaped balance table (see :meth:`PSMatch2Result.pstest`).

    Attributes
    ----------
    table : DataFrame
        One row per covariate: unmatched / matched arm means, ``%bias``
        before and after, ``%reduct |bias|``, t and p, and V(T)/V(C).
    summary_stats : dict
        ``{'unmatched': {...}, 'matched': {...}}`` with ``ps_r2``,
        ``lr_chi2``, ``p_chi2``, ``mean_bias``, ``median_bias``, ``rubin_b``,
        ``rubin_r`` and ``rubin_balanced``.
    """

    def __init__(
        self,
        *,
        table: pd.DataFrame,
        summary_stats: dict,
        covariates: List[str],
    ) -> None:
        self.table = table
        self.summary_stats = summary_stats
        self.covariates = list(covariates)

    def summary(self) -> SummaryText:
        """Render the two blocks Stata's ``pstest ..., both`` prints."""
        lines = [
            "pstest — covariate balance before / after matching",
            "=" * 78,
            f"{'Variable':<14}{'Sample':<9}{'Treated':>10}{'Control':>10}"
            f"{'%bias':>9}{'%reduct':>9}{'t':>8}{'p>|t|':>8}",
            "-" * 78,
        ]
        for name, row in self.table.iterrows():
            lines.append(
                f"{str(name)[:13]:<14}{'Unmatched':<9}"
                f"{row['mean_treated_unmatched']:>10.4f}"
                f"{row['mean_control_unmatched']:>10.4f}"
                f"{row['pct_bias_unmatched']:>9.1f}{'':>9}"
                f"{row['t_unmatched']:>8.2f}{row['p_unmatched']:>8.3f}"
            )
            lines.append(
                f"{'':<14}{'Matched':<9}"
                f"{row['mean_treated_matched']:>10.4f}"
                f"{row['mean_control_matched']:>10.4f}"
                f"{row['pct_bias_matched']:>9.1f}"
                f"{row['pct_reduction_abs_bias']:>9.1f}"
                f"{row['t_matched']:>8.2f}{row['p_matched']:>8.3f}"
            )
        lines += [
            "-" * 78,
            "",
            f"{'Sample':<12}{'Ps R2':>8}{'LR chi2':>10}{'p>chi2':>9}"
            f"{'MeanBias':>10}{'MedBias':>9}{'B':>8}{'R':>7}",
            "-" * 78,
        ]
        for key, label in (("unmatched", "Unmatched"), ("matched", "Matched")):
            s = self.summary_stats[key]
            star_b = "*" if abs(s["rubin_b"]) >= 25 else ""
            star_r = "*" if not (0.5 <= s["rubin_r"] <= 2.0) else ""
            lines.append(
                f"{label:<12}{s['ps_r2']:>8.3f}{s['lr_chi2']:>10.2f}"
                f"{s['p_chi2']:>9.3f}{s['mean_bias']:>10.1f}"
                f"{s['median_bias']:>9.1f}"
                f"{s['rubin_b']:>7.1f}{star_b:<1}{s['rubin_r']:>6.2f}{star_r}"
            )
        lines += [
            "-" * 78,
            "* if B > 25%, or R outside [0.5; 2] (Rubin 2001).",
        ]
        return SummaryText("\n".join(lines))

    def __repr__(self) -> str:  # pragma: no cover - display only
        return str(self.summary())


# ======================================================================
# Result object
# ======================================================================


class PSMatch2Result(ResultProtocolMixin):
    """Container for a ``sp.psmatch2`` run.

    Attributes
    ----------
    matched_data : DataFrame
        The input data plus the psmatch2 columns (``_pscore``,
        ``_treated``, ``_support``, ``_weight``, ``_y``; plus ``_n1`` …,
        ``_nn``, ``_pdif`` for nearest-neighbour matching).  Also available
        as ``.data``.
    att, se, pvalue, ci : float / tuple
        Average treatment effect on the treated and its inference.
    estimand : str
        Always ``'ATT'`` for ``psmatch2``.
    result : CausalResult
        The underlying :func:`sp.match` result.

    Methods
    -------
    matched_sample(on_support=True)
        Rows that entered the matched sample (``_weight`` not missing).
    balance(covariates=None)
        Post-matching covariate balance on the weighted matched sample.
    psplot(...) / overlap_plot(...)
        Propensity-score density before/after matching.
    psm_did(panel, id, ...)
        Frequency-weighted PSM-DID regression.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> m = sp.psmatch2(df, outcome='log_wage', treat='union',
    ...                 covariates=['education', 'experience', 'tenure'])
    >>> '_weight' in m.matched_data.columns
    True
    >>> bal = m.balance()                      # post-matching balance
    >>> fig, ax = m.psplot()                   # doctest: +SKIP
    """

    #: Set in ``__init__``; polars for user code after
    #: ``sp.set_frame_output("polars")``.
    matched_data = BoundaryFrame()

    def __init__(
        self,
        *,
        result: CausalResult,
        matched_data: pd.DataFrame,
        treat: str,
        covariates: List[str],
        outcome: Optional[str],
        n_matches: int,
        common_support: str,
        method: str = "neighbor",
    ):
        self.result = result
        self.matched_data = matched_data
        self.data = matched_data  # alias
        self.treat = treat
        self.covariates = list(covariates)
        self.outcome = outcome
        self.n_matches = int(n_matches)
        self.common_support = common_support
        self.method = method

        self.estimand = result.estimand
        self.att = result.estimate
        self.se = result.se
        self.pvalue = result.pvalue
        self.ci = result.ci
        self.alpha = result.alpha
        mi = result.model_info or {}
        self.n_treated = int(mi.get("n_treated", 0))
        self.n_control = int(mi.get("n_control", 0))
        self.n_on_support = int(
            mi.get("n_treated_on_support", mi.get("n_on_support", self.n_treated))
        )
        self.n_total_on_support = int(mi.get("n_on_support", self.n_on_support))
        self.n_matched_treated = int(mi.get("n_matched_treated", 0))

    # ------------------------------------------------------------------
    # The common result interface (params / std_errors / nobs ...)
    # ------------------------------------------------------------------

    @property
    def params(self) -> pd.Series:
        """The ATT as a one-row Series labelled by the estimand."""
        return self.result.params

    @property
    def std_errors(self) -> pd.Series:
        """Standard error of :attr:`params`, labelled alike."""
        return self.result.std_errors

    @property
    def tvalues(self) -> pd.Series:
        """``params / std_errors`` (z statistic)."""
        return self.result.tvalues

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-value of :attr:`params`."""
        return self.result.pvalues

    @property
    def nobs(self) -> Optional[int]:
        """Rows of the matching sample (treated and controls, after
        listwise deletion), Stata's ``_treated < .``."""
        return self.result.nobs

    # ------------------------------------------------------------------
    # Matched sample extraction
    # ------------------------------------------------------------------

    def matched_sample(
        self,
        *,
        on_support: bool = True,
        drop_unmatched: bool = True,
    ) -> pd.DataFrame:
        """Return the rows that make up the matched sample.

        Parameters
        ----------
        on_support : bool, default True
            Keep only rows with ``_support == 1``.  Has no effect when
            matching was run with ``common_support='none'`` (every row is
            on support).
        drop_unmatched : bool, default True
            Drop rows with a missing ``_weight`` — i.e. controls never used
            as a match and treated units that found no match.  This is the
            estimation sample Stata restricts to before a weighted
            post-matching regression.

        Returns
        -------
        DataFrame
        """
        df = self.matched_data
        mask = pd.Series(True, index=df.index)
        if drop_unmatched:
            mask &= df[_mf.COL_WEIGHT].notna()
        if on_support:
            mask &= df[_mf.COL_SUPPORT] == 1
        return df.loc[mask].copy()

    # ------------------------------------------------------------------
    # Post-matching balance (post-match pstest)
    # ------------------------------------------------------------------

    def balance(
        self,
        covariates: Optional[Sequence[str]] = None,
        *,
        threshold: float = 0.1,
    ) -> BalanceDiagnosticsResult:
        """Covariate balance before vs after matching (StatsPAI conventions).

        Standardized mean differences are reported two ways:

        - ``smd_raw``      — *before* matching: unweighted SMD over the full
          treated vs control sample.
        - ``smd_weighted`` — *after* matching: SMD with the ``_weight``
          frequency weights, so a control used twice counts twice and
          unmatched / off-support units drop out (weight 0).

        .. warning::

           This is **not** Stata's ``pstest`` table, despite the family
           resemblance.  ``pstest`` keeps the *unmatched* pooled standard
           deviation in the denominator of the post-matching bias; this
           method uses the matched-sample standard deviation, the
           convention most non-Stata packages follow.  The two disagree by
           several percent on real data.  Use :meth:`pstest` when you need
           to reproduce a printed Stata table.

        Parameters
        ----------
        covariates : list of str, optional
            Variables to assess.  Defaults to the matching covariates.
        threshold : float, default 0.1
            |SMD| balance threshold.

        Returns
        -------
        BalanceDiagnosticsResult
            ``.table`` (per-covariate before vs after SMD, variance ratio,
            KS) and ``.summary_stats``.
        """
        from .ps_diagnostics import balance_diagnostics

        covs = list(covariates) if covariates is not None else self.covariates
        df = self.matched_data
        # Frequency weights: matched treated = 1, matched controls = their
        # accumulated share, everything else 0 (drops out of the "after").
        w = df[_mf.COL_WEIGHT].fillna(0.0).to_numpy(dtype=float)
        return balance_diagnostics(
            df,
            treatment=self.treat,
            covariates=covs,
            weights=w,
            ps=df[_mf.COL_PSCORE].to_numpy(dtype=float),
            threshold=threshold,
        )

    def pstest(
        self,
        covariates: Optional[Sequence[str]] = None,
    ) -> "PSTestResult":
        """Stata ``pstest <covariates>, both`` — the printed balance table.

        :meth:`balance` reports StatsPAI's own diagnostics.  This reports
        *Stata's*, digit for digit, so a ported result can be checked against
        a ``pstest`` table without translating conventions.  The two differ
        deliberately: ``pstest`` keeps the **unmatched** pooled standard
        deviation in the denominator of the post-matching bias (so the two
        rows are comparable), computes matched moments with Stata importance
        weights (variance divides by ``Σw - 1``), and forms Rubin's B and R
        on the *linear index* rather than the propensity score.

        Parameters
        ----------
        covariates : sequence of str, optional
            Variables to test.  Defaults to the matching covariates.

        Returns
        -------
        PSTestResult
            ``.table`` — per-covariate means, ``%bias`` before/after,
            ``%reduct |bias|``, t / p, and V(T)/V(C) before/after.
            ``.summary_stats`` — the ``Ps R2 / LR chi2 / p>chi2 / MeanBias /
            MedBias / B / R`` block for the unmatched and matched samples.

        Examples
        --------
        >>> import statspai as sp
        >>> df = sp.cps_wage()
        >>> m = sp.psmatch2(df, outcome='log_wage', treat='union',
        ...                 covariates=['education', 'experience'])
        >>> t = m.pstest()
        >>> bool(t.summary_stats['matched']['rubin_b']
        ...      < t.summary_stats['unmatched']['rubin_b'])
        True
        """
        from ._pstest import pstest_table

        covs = list(covariates) if covariates is not None else self.covariates
        if not covs:
            # an empty table has no 'variable' column to index on
            raise MethodIncompatibility(
                "pstest: no covariates to test (the match was run with "
                "covariates=[]).",
                recovery_hint="Pass pstest(covariates=[...]).",
            )
        table, summary = pstest_table(
            self.matched_data,
            treat=self.treat,
            covariates=covs,
            weight_col=_mf.COL_WEIGHT,
            support_col=_mf.COL_SUPPORT,
            pscore_col=_mf.COL_PSCORE,
            sample_col=_mf.COL_TREATED,
        )
        return PSTestResult(table=table, summary_stats=summary, covariates=covs)

    # ------------------------------------------------------------------
    # Common-support / propensity-score plot
    # ------------------------------------------------------------------

    def psplot(
        self,
        *,
        before: bool = True,
        n_grid: int = 300,
        ax: Any = None,
        figsize: tuple[float, float] = (8.0, 4.5),
        title: Optional[str] = None,
    ) -> tuple[Any, Any]:
        """Propensity-score density by treatment group, after matching.

        Controls are reweighted by ``_weight`` so the plotted control
        density reflects the matched sample, not the raw pool.  With
        ``before=True`` the raw (unweighted) densities are overlaid as
        dashed lines so the user can see how matching tightened overlap.

        Returns
        -------
        (fig, ax)
        """
        try:
            import matplotlib.pyplot as plt

            from .._deferred import stats as _stats
        except ImportError as exc:  # pragma: no cover
            raise ImportError("matplotlib + scipy required for psplot().") from exc

        df = self.matched_data
        ps = df[_mf.COL_PSCORE].to_numpy(dtype=float)
        treat = df[self.treat].to_numpy(dtype=float)
        w = df[_mf.COL_WEIGHT].to_numpy(dtype=float)
        finite = np.isfinite(ps)

        cw = np.where(np.isfinite(w), w, 0.0)
        t_mask = finite & (treat == 1)
        tmatched = t_mask & (cw > 0)
        c_mask = finite & (treat == 0)
        # Matched control sample: positive weight.
        cmatched = c_mask & (cw > 0)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        grid = np.linspace(0.0, 1.0, n_grid)

        def _kde(x: Any, weights: Optional[Any] = None) -> Optional[Any]:
            if len(x) < 2 or np.allclose(x, x[0]):
                return None
            kde = _stats.gaussian_kde(x, weights=weights)
            return kde(grid)

        # After-matching: both groups are restricted to rows with positive
        # matching weight, so caliper failures / off-support treated units do
        # not appear in the post-match density.
        d_t = _kde(ps[tmatched], weights=cw[tmatched])
        d_c = _kde(ps[cmatched], weights=cw[cmatched])
        if d_t is not None:
            ax.fill_between(
                grid,
                d_t,
                alpha=0.35,
                color="#2171b5",
                label=f"Matched treated (n={int(tmatched.sum())})",
            )
            ax.plot(grid, d_t, color="#2171b5", lw=1.2)
        if d_c is not None:
            ax.fill_between(
                grid,
                -d_c,
                alpha=0.35,
                color="#cb181d",
                label=f"Matched control (n={int(cmatched.sum())})",
            )
            ax.plot(grid, -d_c, color="#cb181d", lw=1.2)

        if before:
            d_t0 = _kde(ps[t_mask])  # treated unchanged
            d_c0 = _kde(ps[c_mask])  # all controls, unweighted
            if d_c0 is not None:
                ax.plot(
                    grid,
                    -d_c0,
                    color="#cb181d",
                    lw=1.0,
                    ls="--",
                    alpha=0.7,
                    label="Control (raw)",
                )
            if d_t0 is not None:
                ax.plot(grid, d_t0, color="#2171b5", lw=1.0, ls="--", alpha=0.4)

        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("Propensity score")
        ax.set_ylabel("Density")
        ax.set_title(title or "Propensity score: matched sample (psmatch2)")
        ax.legend(frameon=False, fontsize=9)
        ax.set_xlim(0, 1)
        fig.tight_layout()
        return fig, ax

    # overlap_plot is a common name for the same thing.
    overlap_plot = psplot

    # ------------------------------------------------------------------
    # PSM-DID
    # ------------------------------------------------------------------

    def psm_did(
        self,
        panel: pd.DataFrame,
        *,
        id: str,
        y: str,
        time: Optional[str] = None,
        post: Optional[str] = None,
        treat: Optional[str] = None,
        treat_time: Optional[Any] = None,
        covariates: Optional[Sequence[str]] = None,
        fixed_effects: Optional[Sequence[str]] = None,
        cluster: Optional[Union[str, List[str]]] = None,
        on_support: bool = True,
        weight: str = "aweight",
        alpha: float = 0.05,
    ) -> CausalResult:
        """Weighted PSM-DID on a panel.

        Implements the Stata workflow

        .. code-block:: stata

            psmatch2 d x1 x2, out(y) ...        // produces _weight
            // merge _weight back onto the panel by id, then
            reg y i.treat##i.post [aweight=_weight] if _support==1

        The matching ``_weight`` (and ``_support``) are merged onto ``panel``
        by ``id``, the matched sample is selected, and the weighted
        difference-in-differences regression

        ``y ~ treat + post + treat:post  (+ covariates | fixed_effects)``

        is fitted with :func:`sp.feols`.  The ``treat:post`` coefficient is
        the PSM-DID treatment effect.

        .. note::

           **Which Stata weight regime?**  ``aweight`` and ``fweight`` give
           the *same* coefficient but different standard errors, because
           ``fweight`` treats a control reused ``w`` times as ``w``
           independent observations and so uses ``df = sum(w) - k`` instead
           of ``df = n_rows - k``.  On the reference fixture the DiD SE is
           0.250051 under ``aweight`` and 0.214797 under ``fweight`` — the
           ``fweight`` interval is ~14% narrower purely from the degrees of
           freedom.

           Choosing between them is mostly a *reproducibility* question:
           match the Stata line you are reconciling against.  ``'aweight'``
           is the default because it is the more conservative of the two and
           the only one defined when ``k > 1`` makes ``_weight`` fractional.
           ``'fweight'`` is implemented by physically replicating rows —
           which is what a frequency weight means — and reproduces Stata
           bit-for-bit (see
           ``tests/reference_parity/test_psmdid_weight_parity.py``).

           **Neither regime gives correct inference under matching with
           replacement.**  Both condition on the realised match structure and
           treat the matched sample as independently drawn, while a control
           serving several treated units induces dependence across those
           comparisons that no degrees-of-freedom convention captures.
           ``'aweight'`` is the less optimistic of the two, not the correct
           one.  When the standard error is load-bearing, cluster on the
           matched control's identity or bootstrap the pipeline.

           .. versionchanged:: 1.22
              ``weight='fweight'`` now computes genuine Stata ``fweight``
              degrees of freedom.  Before 1.22 it silently computed
              ``aweight`` numbers.  The **default** changed from
              ``'fweight'`` to ``'aweight'``, so results from the default
              call are unchanged.

        Parameters
        ----------
        panel : DataFrame
            Long panel (one row per unit-period).
        id : str
            Unit identifier.  Must also exist in the matching data so the
            per-unit ``_weight`` can be merged in.
        y : str
            Outcome in the panel.
        time : str, optional
            Time variable.  Used with ``treat_time`` to build ``post`` if
            ``post`` is not supplied directly.
        post : str, optional
            Binary post-period indicator.  Provide this *or* ``time`` +
            ``treat_time``.
        treat : str, optional
            Time-invariant treated-group indicator in the panel.  Defaults
            to the matching treatment variable.
        treat_time : scalar, optional
            First treated period; ``post = time >= treat_time``.
        covariates : list of str, optional
            Additional time-varying controls.
        fixed_effects : list of str, optional
            Columns absorbed as fixed effects (e.g. ``[id, time]`` for TWFE).
        cluster : str or list, optional
            Cluster variable(s) for the standard errors.
        on_support : bool, default True
            Keep only matched units on common support.
        weight : {'aweight', 'fweight', 'none'}, default 'aweight'
            Weight regime for the DiD regression, following Stata:

            - ``'aweight'`` — WLS on the matched rows, ``df = n_rows - k``
              (Stata ``[aweight=_weight]``).  The default, and the right
              choice when ``_weight`` is fractional (k > 1 neighbours).
            - ``'fweight'`` — each row stands for ``_weight`` identical rows,
              ``df = sum(_weight) - k`` (Stata ``[fweight=_weight]``).
              Requires integer weights, exactly as Stata does; raises
              :class:`~statspai.exceptions.MethodIncompatibility` otherwise.
            - ``'none'`` — unweighted regression on the matched sample.
        alpha : float, default 0.05
            Significance level for the returned CI.

        Returns
        -------
        CausalResult
            ``.estimate`` is the DiD (``treat:post``) coefficient; the full
            weighted regression is stored in ``model_info['feols_result']``.
        """
        from ..panel.feols import feols

        weight_mode = resolve_weight_mode(weight)

        panel = _require_dataframe(panel, "psm_did panel")
        treat = treat or self.treat
        id = _require_column(panel, id, "id")
        y = _require_column(panel, y, "outcome", "y")
        treat = _require_column(panel, treat, "treat")
        covariates = _normalize_columns(covariates, "covariates")
        fixed_effects = _normalize_columns(fixed_effects, "fixed_effects")
        for i, covariate in enumerate(covariates):
            _require_column(panel, covariate, "covariate", f"covariates[{i}]")
        for i, fixed_effect in enumerate(fixed_effects):
            _require_column(panel, fixed_effect, "fixed effect", f"fixed_effects[{i}]")
        if cluster is not None:
            if isinstance(cluster, str):
                _require_column(panel, cluster, "cluster")
            else:
                for i, cluster_col in enumerate(_normalize_columns(cluster, "cluster")):
                    _require_column(panel, cluster_col, "cluster", f"cluster[{i}]")

        # --- merge per-unit _weight / _support onto the panel ---
        md = self.matched_data
        if id not in md.columns:
            raise _missing_column_error(
                id,
                md.columns,
                label="id",
                message=f"id column {id!r} not found in the matching data; "
                "psm_did needs it to merge _weight onto the panel.",
                extra_diagnostics={"id": id},
                extra_hint="Run sp.psmatch2() on data that includes the "
                "same unit id column as the panel.",
            )
        used_cols = set(panel.columns)
        psm_weight_col = _fresh_column("__statspai_psm_weight__", used_cols)
        used_cols.add(psm_weight_col)
        psm_support_col = _fresh_column("__statspai_psm_support__", used_cols)
        wmap = (
            md[[id, _mf.COL_WEIGHT, _mf.COL_SUPPORT]]
            .drop_duplicates(subset=[id])
            .rename(
                columns={
                    _mf.COL_WEIGHT: psm_weight_col,
                    _mf.COL_SUPPORT: psm_support_col,
                }
            )
        )
        merged = panel.merge(wmap, on=id, how="left")

        # --- build the post indicator ---
        if post is None:
            if time is None or treat_time is None:
                raise _psmatch2_error(
                    "Provide either post=<column> or both time=<column> and "
                    "treat_time=<scalar> so psm_did can build the post period.",
                    diagnostics={"post": post, "time": time, "treat_time": treat_time},
                    recovery_hint="Pass post='post' or pass both time= and "
                    "treat_time=.",
                )
            time = _require_column(panel, time, "time")
            post = "_post"
            merged[post] = (merged[time] >= treat_time).astype(float)
        else:
            post = _require_column(panel, post, "post")

        # --- restrict to the matched sample ---
        mask = merged[psm_weight_col].notna()
        if on_support:
            mask &= merged[psm_support_col] == 1
        samp = merged.loc[mask].copy()
        if samp.empty:
            raise DataInsufficient(
                "No matched panel rows after merging _weight.",
                recovery_hint="Check that the panel id overlaps the psmatch2 "
                "matched sample and relax common-support/caliper trimming if "
                "needed.",
                diagnostics={"on_support": on_support, "id": id},
                alternative_functions=_PSMATCH2_ALTERNATIVES,
            )

        # --- DiD interaction (feols needs a bare column) ---
        did_col = "_did"
        samp[treat] = samp[treat].astype(float)
        samp[post] = samp[post].astype(float)
        samp[did_col] = samp[treat] * samp[post]

        # Drop a main effect when a fixed effect already absorbs it (e.g.
        # the time-invariant treated indicator under unit FE, or post under
        # time FE) — otherwise the design matrix is singular.  The DiD
        # interaction is always kept.
        def _absorbed(col: str) -> bool:
            for fe in fixed_effects:
                if samp.groupby(fe)[col].nunique().max() <= 1:
                    return True
            return False

        mains = [c for c in (treat, post) if not _absorbed(c)]
        rhs = mains + [did_col] + covariates
        formula = f"{y} ~ " + " + ".join(rhs)
        if fixed_effects:
            formula += " | " + " + ".join(fixed_effects)

        # --- apply the weight regime -------------------------------------
        # 'aweight' hands the weights to feols (WLS, df = n_rows - k).
        # 'fweight' instead replicates rows, which *is* the definition of a
        # frequency weight and reproduces Stata's df = sum(w) - k exactly —
        # including the (N-1)/(N-k) factor inside the cluster sandwich, which
        # a weights= argument alone would leave at the row count.
        n_regression_rows = int(len(samp))
        if weight_mode == "aweight":
            fit_frame = samp
            w_arg: Optional[str] = psm_weight_col
        elif weight_mode == "fweight":
            fit_frame = expand_frequency_weights(
                samp,
                psm_weight_col,
                context="psm_did(weight='fweight')",
            )
            n_regression_rows = int(len(fit_frame))
            w_arg = None
        else:  # 'none'
            fit_frame = samp
            w_arg = None

        fres = feols(formula, fit_frame, weights=w_arg, cluster=cluster, alpha=alpha)

        # --- pull out the DiD coefficient as a CausalResult ---
        coef = fres.coef if hasattr(fres, "coef") else fres.params
        se_s = fres.se if hasattr(fres, "se") else fres.std_errors
        beta = float(coef[did_col])
        se = float(se_s[did_col])
        from .._deferred import stats as _stats

        z = _stats.norm.ppf(1 - alpha / 2)
        # An undefined standard error has no test (it used to be given
        # p = 1). One that is zero up to rounding is exactly 0 or 1e-17
        # depending on the BLAS, so it is judged against the size of the
        # outcome; the statistic is undefined there too.
        se_floor = 1e-10 * float(np.max(np.abs(fit_frame[y].to_numpy(dtype=float))))
        if np.isfinite(se) and se > se_floor:
            pval = float(2 * _stats.norm.sf(abs(beta / se)))
        else:
            warnings.warn(
                "psm_did: the standard error of the DiD term is "
                + ("undefined" if not np.isfinite(se) else "zero up to rounding")
                + "; reporting the p-value as NaN.",
                UserWarning,
                stacklevel=2,
            )
            pval = float("nan")
        ci = (beta - z * se, beta + z * se)

        out = CausalResult(
            method="PSM-DID (psmatch2 + weighted DiD)",
            estimand="ATT",
            estimate=beta,
            se=se,
            pvalue=pval,
            ci=ci,
            alpha=alpha,
            n_obs=n_regression_rows,
            detail=None,
            model_info={
                "did_term": did_col,
                "on_support": on_support,
                "formula": formula,
                "n_matched_rows": int(len(samp)),
                "n_regression_rows": n_regression_rows,
                "n_units_matched": int(samp[id].nunique()),
                "weight_column": (psm_weight_col if weight_mode != "none" else None),
                "support_column": psm_support_col,
                "feols_result": fres,
                **weight_regime_info(
                    weight_mode, samp[psm_weight_col].to_numpy(dtype=float)
                ),
            },
            _citation_key="matching",
        )
        return out

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary(self) -> SummaryText:
        """Stata-style text summary of the matched ATT."""
        mi = self.result.model_info or {}
        se_method = mi.get("se_method", "ai")
        if se_method == "abadie_imbens":
            se_method = f"AI-robust({mi.get('ai_matches', 1)})"
        if self.method in ("kernel", "radius"):
            design = (
                f"  Kernel            : {mi.get('kernel', '?')}"
                f"  (bwidth: {mi.get('bwidth', '?')})"
            )
            cols = "_pscore _treated _support _weight _y"
        else:
            design = f"  Neighbours (k)    : {self.n_matches}"
            cols = "_pscore _treated _support _weight _n1 through _nn _pdif _y"
        lines = [
            "Propensity Score Matching (psmatch2-style)",
            "=" * 62,
            f"  Outcome           : {self.outcome}",
            f"  Treatment         : {self.treat}",
            f"  Covariates        : {', '.join(self.covariates)}",
            f"  Method            : {self.method}",
            design,
            # ``common_support='none'`` means *no restriction was
            # imposed*, not "there is no common support" — the bare value
            # read as a diagnostic failure to more than one reader.
            f"  Common support    : "
            f"{'no restriction imposed' if str(self.common_support) == 'none' else self.common_support}",
            "-" * 62,
            f"  Treated           : {self.n_treated}"
            f"  (on support: {self.n_on_support},"
            f" matched: {self.n_matched_treated})",
            f"  Control           : {self.n_control}",
            "-" * 62,
            f"  ATT               : {self.att:.4f}",
            f"  Std. err. ({se_method:<8}): {self.se:.4f}",
            f"  p-value           : {self.pvalue:.4f}",
            f"  {(1 - self.alpha) * 100:g}% CI            : "
            f"[{self.ci[0]:.4f}, {self.ci[1]:.4f}]",
            "=" * 62,
            f"Matched-sample variables on .matched_data: {cols}",
        ]
        return SummaryText("\n".join(lines))

    def cite(self, format: str = "bibtex") -> Any:
        """Citation for the matching estimator (delegates to the result)."""
        return self.result.cite(format=format)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><td style='text-align:left'>{k}</td>"
            f"<td style='text-align:right'>{v}</td></tr>"
            for k, v in [
                ("ATT", f"{self.att:.4f}"),
                ("Std. err.", f"{self.se:.4f}"),
                ("p-value", f"{self.pvalue:.4f}"),
                (
                    f"{(1 - self.alpha) * 100:g}% CI",
                    f"[{self.ci[0]:.4f}, {self.ci[1]:.4f}]",
                ),
                ("Treated (matched)", f"{self.n_matched_treated} / {self.n_treated}"),
                ("Neighbours (k)", self.n_matches),
            ]
        )
        return (
            "<h4>Propensity Score Matching (psmatch2-style)</h4>"
            f"<table>{rows}</table>"
            "<p style='color:#888'>matched-sample variables on "
            "<code>.matched_data</code></p>"
        )


def _fresh_column(base: str, used: set) -> str:
    """Return a column name not present in *used*."""
    if base not in used:
        return base
    i = 1
    while f"{base}_{i}" in used:
        i += 1
    return f"{base}_{i}"


# ======================================================================
# Public function
# ======================================================================


def _apply_ties_ate(
    result: Any,
    matched: pd.DataFrame,
    model_info: Dict[str, Any],
    *,
    data: pd.DataFrame,
    treat: str,
    out_var: Optional[str],
    ties: bool,
    ate: bool,
    k: int,
    method: str,
    distance: str,
    replace: bool,
    se_method: str,
    common_support: str,
    caliper: Optional[float],
    alpha: float,
    refit: Optional[Any] = None,
    bootstrap_reps: int = 200,
    bootstrap_seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Redo the one-nearest-neighbour assignment with psmatch2 ties / ate.

    ``refit`` maps a vector of row positions (a bootstrap sample) to the
    score of those rows; it is what ``se='bootstrap'`` resamples with.
    """
    from .._deferred import stats as _stats
    from ._psmatch2_nn import psmatch2_nn

    if method not in ("neighbor", "nearest", "nn") or distance != "propensity":
        raise _psmatch2_error(
            "ties= / ate= are implemented for propensity-score "
            "nearest-neighbour matching (method='neighbor').",
            diagnostics={"method": method, "distance": distance},
            recovery_hint="Use method='neighbor' with the propensity score.",
        )
    if int(k) != 1 or not replace:
        raise _psmatch2_error(
            "ties= / ate= support neighbor=1 with replacement only.",
            diagnostics={"neighbor": k, "replace": replace},
            recovery_hint="Pass neighbor=1, replace=True.",
        )
    if se_method not in ("psmatch2", "bootstrap"):
        raise _psmatch2_error(
            "ties= / ate= report psmatch2's default analytic ATT SE or a "
            f"bootstrap one; se={se_method!r} is not available with them.",
            diagnostics={"se": se_method},
            recovery_hint="Use se='psmatch2' or se='bootstrap' (and ai=0).",
        )
    support_rule = str(common_support).lower()
    idx = matched.index
    pscore = matched[_mf.COL_PSCORE].to_numpy(dtype=float)
    treated = matched[_mf.COL_TREATED].to_numpy(dtype=float).astype(int)
    yv = None if out_var is None else data.loc[idx, out_var].to_numpy(dtype=float)
    res = psmatch2_nn(
        pscore,
        treated,
        yv,
        ties=ties,
        ate=ate,
        common_support=support_rule == "minmax",
        caliper=caliper,
        treated_range=support_rule == "treated",
    )
    matched = matched.copy()
    matched[_mf.COL_SUPPORT] = np.asarray(res["support"], dtype=float)
    matched[_mf.COL_WEIGHT] = res["weight"]
    matched[_mf.neighbor_col(1)] = res["n1"]
    matched[_mf.COL_NN] = res["nn"]
    matched[_mf.COL_PDIF] = res["pdif"]
    if _mf.COL_Y in matched.columns or yv is not None:
        matched[_mf.COL_Y] = res["matched_y"]
    info = dict(model_info)
    info.update({"ties": ties, "ate": ate})
    if yv is not None:
        att = float(res["att"])  # type: ignore[arg-type]
        se_att = float(res["se_att"])  # type: ignore[arg-type]
        if se_method == "bootstrap":
            info["se_analytic"] = se_att
            rng = np.random.default_rng(bootstrap_seed)
            draws = []
            n_rows = len(pscore)
            for _ in range(int(bootstrap_reps)):
                rows = rng.integers(0, n_rows, n_rows)
                if treated[rows].min() == treated[rows].max():
                    continue  # a resample with one arm only
                score = pscore[rows] if refit is None else refit(rows)
                rep = psmatch2_nn(
                    score,
                    treated[rows],
                    yv[rows],
                    ties=ties,
                    ate=ate,
                    common_support=support_rule == "minmax",
                    caliper=caliper,
                    treated_range=support_rule == "treated",
                )
                if np.isfinite(float(rep["att"])):  # type: ignore[arg-type]
                    draws.append(float(rep["att"]))  # type: ignore[arg-type]
            if len(draws) < 2:
                raise _psmatch2_error(
                    "psmatch2: the bootstrap produced fewer than two estimates.",
                    diagnostics={"bootstrap_reps": bootstrap_reps},
                    recovery_hint="Raise bootstrap_reps or use se='psmatch2'.",
                )
            se_att = float(np.std(draws, ddof=1))
            info["se_method"] = "bootstrap"
            info["bootstrap_reps_used"] = len(draws)
        z = att / se_att if se_att > 0 else float("nan")
        crit = float(_stats.norm.ppf(1 - alpha / 2))
        result.estimate = att
        result.se = se_att
        result.pvalue = float(2 * _stats.norm.sf(abs(z)))
        result.ci = (att - crit * se_att, att + crit * se_att)
        info["n_treated_on_support"] = res["n_treated_on_support"]
        if ate:
            info["atu"] = float(res["atu"])  # type: ignore[arg-type]
            info["ate"] = float(res["ate"])  # type: ignore[arg-type]
            info["n_controls_on_support"] = res["n_controls_on_support"]
    return matched, info


@accepts_aliases(_strict=True, controls="covariates")
@_expands_categorical("covariates")
@_mf.every_row_in_matched_data
@weight_rule("psmatch2")
def psmatch2(
    data: pd.DataFrame,
    *,
    treat: Optional[str] = None,
    covariates: Optional[Union[Sequence[str], str]] = None,
    outcome: Optional[str] = None,
    y: Optional[str] = None,
    neighbor: int = 1,
    n_matches: Optional[int] = None,
    caliper: Optional[float] = None,
    common_support: str = "none",
    method: str = "neighbor",
    kernel: str = "epan",
    bwidth: float = 0.06,
    se: str = "psmatch2",
    ai: int = 0,
    replace: bool = True,
    ps_poly: int = 1,
    ps_model: str = "logit",
    pscore: Optional[str] = None,
    radius_weights: str = "treated",
    distance: Optional[str] = None,
    bootstrap_reps: int = 200,
    bootstrap_seed: Optional[int] = None,
    llr_stata_compat: bool = False,
    alpha: float = 0.05,
    ties: bool = False,
    ate: bool = False,
    descending: bool = False,
    trim: Optional[float] = None,
    weights: Optional[str] = None,
) -> PSMatch2Result:
    """Stata ``psmatch2``-faithful supported propensity-score matching.

    Runs nearest-neighbour propensity-score matching and returns a
    :class:`PSMatch2Result` carrying the psmatch2 matched-sample variables
    (``_pscore`` ``_treated`` ``_support`` ``_weight`` ``_y``; plus
    ``_n1`` … ``_nn`` ``_pdif`` for nearest-neighbour matching) plus
    post-matching balance, common-support plotting, and PSM-DID helpers.

    This is the Stata-migration front door over :func:`sp.match`; the pinned
    Stata 18 nearest-neighbour, kernel, and radius paths are covered by
    reference fixtures for the point estimate, analytic SE, and emitted
    matched-frame columns (Leuven & Sianesi 2003).

    Parameters
    ----------
    data : DataFrame
        Cross-section with one row per unit (the matching sample).
    treat : str
        Binary treatment indicator (0/1).  Stata's ``treated``.
    covariates : list of str
        Pre-treatment covariates entering the propensity-score model.
        Optional when ``pscore`` names a fitted score.
    pscore : str, optional
        A column that already holds the propensity score: Stata
        ``psmatch2 d, pscore(varname) outcome(y)``. The matching runs on
        that column and no treatment model is fitted. ``covariates``, when
        also given, are used for the balance table only.
    outcome, y : str, optional
        Outcome variable (``outcome`` mirrors Stata's ``outcome()``; ``y``
        is accepted as an alias).  **Optional**, exactly like Stata: when
        omitted, the matched frame (``_weight`` etc.) is still produced for
        downstream PSM-DID, but the cross-sectional ATT is left ``NaN``.
    neighbor : int, default 1
        Number of nearest neighbours ``k`` (Stata ``neighbor(k)``).
        ``n_matches`` is accepted as an alias.
    caliper : float, optional
        Maximum propensity-score distance for a valid match
        (Stata ``caliper()``).
    common_support : {'none', 'minmax', 'treated'}, default 'none'
        ``'none'`` matches every treated unit (raw ``psmatch2``).
        ``'minmax'`` drops treated units outside the control PS range
        before matching (Stata ``common``) and the ATT is taken over the
        on-support treated.
        ``'treated'`` is the region of Becker and Ichino's ``pscore`` /
        ``attnd, comsup``: every unit whose score lies outside the range of
        the *treated* scores is set aside, so controls outside it cannot be
        matches. It is available with ``ties=True`` (or ``ate=True``), and
        with any method when ``pscore`` names a fitted score (the rows
        outside the region are then left out of the matched frame).
    method : {'neighbor', 'kernel', 'radius'}, default 'neighbor'
        Matching algorithm. ``'neighbor'`` is k-nearest-neighbour matching
        (Stata default; uses ``neighbor`` / ``caliper``). ``'kernel'`` is
        kernel matching (uses ``kernel`` + ``bwidth``). ``'radius'`` is
        radius matching (all controls within ``caliper``; a uniform kernel).
    radius_weights : {'treated', 'pairs'}, default 'treated'
        How radius matching weighs the controls. ``'treated'`` averages the
        controls within the radius of each treated unit, so every matched
        treated unit counts once (Stata ``psmatch2, radius``). ``'pairs'``
        counts every treated-control pair within the radius once, which
        weighs a control by the number of treated units near it and a
        treated unit by the number of controls near it: Becker and
        Ichino's ``attr``, kept for reproducing results obtained with that
        command. The two differ whenever treated units have different
        numbers of controls within the radius. With ``'pairs'`` a pair is
        within the radius when the scores differ by strictly less than
        ``caliper``, and the standard error is ``attr``'s.
    kernel : {'epan', 'normal', 'biweight', 'uniform', 'tricube'}, default 'epan'
        Kernel type for ``method='kernel'`` (Stata ``kerneltype()``).
    bwidth : float, default 0.06
        Kernel bandwidth on the propensity score for ``method='kernel'``
        (Stata ``bwidth()`` default).
    se : {'psmatch2', 'ai', 'abadie_imbens'}, default 'psmatch2'
        Standard-error estimator. ``'psmatch2'`` reproduces Stata's
        homoskedastic analytic ATT SE digit for digit; ``'ai'`` is the simple
        matched-pair SE; ``'abadie_imbens'`` is the Abadie-Imbens (2006)
        heteroskedasticity-robust SE (Stata ``psmatch2 , ai(J)``).
    llr_stata_compat : bool, default False
        Reproduce Stata's ``psmatch2 ..., llr`` *exactly*, including its
        substitution.  With its default Epanechnikov kernel psmatch2 does
        not run local linear regression matching: it smooths the outcome
        with ``lpoly, deg(1)`` fitted on the on-support controls and then
        runs nearest-neighbour matching, so a treated unit's raw outcome is
        compared with its match's **smoothed** one.  Set this only to
        reproduce a published psmatch2 number; leave it ``False`` for the
        estimator ``method='llr'`` actually names.
    ai : int, default 0
        Shorthand for the Abadie-Imbens (2006) robust SE with ``J = ai``
        within-arm matches (Stata's ``ai(J)``). Any ``ai > 0`` selects the
        robust SE and overrides ``se``. Reproduces Stata's ``r(seatt)``
        digit for digit.
    replace : bool, default True
        Match with replacement (psmatch2 default). ``replace=False`` is
        Stata's ``noreplacement``, with its rule: one pass over the
        on-support treated sorted on the score (ties in data order), each
        searching the unused controls in one direction from a running
        position and taking the first closest one; treated units left over
        when the controls run out are unmatched (off support). It is not
        the greedy "nearest unused control" of ``sp.match(replace=False)``.
        As in Stata it needs one neighbour, the propensity-score distance
        and the default standard error; other ``replace=False`` calls keep
        ``sp.match``'s greedy matching and warn.
    ps_poly : int, default 1
        Polynomial degree of the propensity-score model.
    ps_model : {'logit', 'probit'}, default 'logit'
        The binary model for the propensity score. Stata ``psmatch2``
        fits a probit unless its ``logit`` option is given, so
        ``ps_model='probit'`` is the counterpart of a Stata call without
        ``logit``; the default here stays the logit of earlier releases.
    distance : str, default 'propensity'
        Matching metric; ``'propensity'`` reproduces psmatch2.
    alpha : float, default 0.05
        Significance level for the ATT confidence interval.
    ties : bool, default False
        Stata ``ties``: every control at the minimal propensity-score
        distance is a match, each receiving ``1/m`` of the treated unit
        (instead of one arbitrary control). One nearest neighbour only.
        With ``False``, controls at the same distance are ranked by their
        row label in ``data.index``, lowest first. Sorting the rows keeps the
        answer, but ``reset_index`` after a sort can change it. A score with
        few distinct values has many such ties, and ``ties=True`` does not
        depend on the labels.
    ate : bool, default False
        Stata ``ate``: also match controls to treated units and report the
        ATU and ATE (``model_info['atu']`` / ``['ate']``). Common support
        becomes two-sided, and a treated row's ``_weight`` counts only its
        use as a control's match (it starts at 0, not 1), so
        ``matched_data['_weight'].notna()`` is the sample psmatch2's
        ``_weight != .`` selects for PSM-DID. The headline ``att`` stays the
        ATT. One nearest neighbour only.
    descending : bool, default False
        Stata ``descending``: with ``replace=False``, sweep the treated
        (and controls) from the largest score to the smallest.
    trim : float, optional
        Stata ``trim(#)``, a percentage in ``[0, 100]``: common support by
        the density of the control scores (Stata ``kdensity`` defaults,
        evaluated at each treated score). Treated units where it is zero,
        and those below the ``trim``-th percentile of it over the treated,
        are off support. It replaces ``common_support='minmax'``, as in
        Stata; ``trim=100`` (Stata's default) is no trimming. Not available
        with ``ties`` / ``ate`` or ``common_support='treated'``.
    weights : str, optional
        Sampling weights of the propensity-score model only (Becker and
        Ichino's ``attnd ... [pweight=]``): a weighted logit / probit;
        matching, the ATT and its standard error do not use them. Not
        allowed with ``pscore`` (the score is then given) or
        ``se='bootstrap'``.

    Returns
    -------
    PSMatch2Result

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> m = sp.psmatch2(df, outcome='log_wage', treat='union',
    ...                 covariates=['education', 'experience', 'tenure'])
    >>> round(float(m.att), 4) == round(float(m.result.estimate), 4)
    True
    >>> sorted(c for c in m.matched_data.columns if c.startswith('_'))[:4]
    ['_id', '_n1', '_nn', '_pdif']

    Post-matching balance (the analogue of Stata ``pstest`` — ``smd_raw`` is
    before matching, ``smd_weighted`` is the matched, ``_weight``-weighted
    sample):

    >>> bal = m.balance()
    >>> {'smd_raw', 'smd_weighted'} <= set(bal.table.columns)
    True
    """
    require_choice(
        str(kernel).lower(),
        ("epan", "normal", "biweight", "uniform", "tricube"),
        argument="kernel",
        function="psmatch2",
    )
    from .match import _SUPPORT_RULE
    from .match import match as _match

    if pscore is not None:
        data = _require_dataframe(data, "psmatch2 data")
        pscore = _require_column(data, pscore, "pscore")
        if covariates is None:
            covariates = [pscore]
    if treat is None or covariates is None:
        raise _psmatch2_error(
            "psmatch2 requires treat= and covariates= (or pscore=).",
            diagnostics={
                "has_treat": treat is not None,
                "has_covariates": covariates is not None,
            },
            recovery_hint="Pass treat='d' and covariates=['x1', 'x2'].",
        )
    data = _require_dataframe(data, "psmatch2 data")
    treat = _require_column(data, treat, "treat")
    covariates = _normalize_columns(covariates, "covariates")
    for i, covariate in enumerate(covariates):
        _require_column(data, covariate, "covariate", f"covariates[{i}]")
    out_var = outcome if outcome is not None else y
    if out_var is not None:
        out_label = "outcome" if outcome is not None else "y"
        out_var = _require_column(data, out_var, "outcome", out_label)
    if out_var is not None and out_var in covariates:
        raise _psmatch2_error(
            f"outcome={out_var!r} is also listed in covariates; pass a "
            f"distinct outcome (or outcome=None to only build _weight).",
            diagnostics={"outcome": out_var, "covariates": covariates},
            recovery_hint="Remove the outcome from covariates or set " "outcome=None.",
        )
    k = n_matches if n_matches is not None else neighbor

    # Map the psmatch2 method names onto sp.match's method space.
    method = str(method).lower()
    _method_map = {
        "neighbor": "psm",
        "nearest": "psm",
        "nn": "psm",
        "kernel": "kernel",
        "radius": "radius",
        "llr": "llr",
        "mahalanobis": "mahalanobis",
    }
    if method == "spline":
        # psmatch2's spline option delegates to the separate SSC package
        # -spline-, and it reports seatt = . even when that is installed.
        # Refusing outright beats shipping something we cannot pin.
        raise _psmatch2_error(
            "method='spline' is not implemented. Stata psmatch2 delegates it "
            "to the separate SSC package -spline- and reports no analytic "
            "standard error for it (seatt = .), so there is no reference "
            "path to align against.",
            diagnostics={"method": method, "valid_methods": list(_method_map)},
            recovery_hint=(
                "Use method='llr' for local linear regression matching, "
                "which targets the same smooth-counterfactual idea and is "
                "pinned to Stata psmatch2."
            ),
        )
    if method not in _method_map:
        raise _psmatch2_error(
            f"method must be one of {sorted(_method_map)}, got {method!r}.",
            diagnostics={"method": method, "valid_methods": sorted(_method_map)},
            recovery_hint=(
                "Use method='neighbor' (k-NN), 'kernel', 'radius', 'llr' "
                "(local linear regression), or 'mahalanobis'."
            ),
        )
    match_method = _method_map[method]
    # `sp.match` treats 'mahalanobis' as a legacy alias for
    # (distance='mahalanobis', method='nearest'), but an explicit `distance`
    # overrides the alias. Resolve the default here so method='mahalanobis'
    # actually matches on the Mahalanobis metric rather than the propensity
    # score, while still letting the caller override it.
    if distance is None:
        distance = "mahalanobis" if method == "mahalanobis" else "propensity"
    distance = str(distance).lower()
    if method == "radius" and not caliper:
        raise _psmatch2_error(
            "method='radius' requires caliper=<radius>.",
            diagnostics={"method": method, "caliper": caliper},
            recovery_hint="Pass a positive caliper for radius matching.",
        )
    se_key = str(se).lower()
    if se_key not in {
        "psmatch2",
        "stata",
        "ai",
        "abadie_imbens",
        "ai_robust",
        "bootstrap",
    }:
        raise _psmatch2_error(
            "se must be 'psmatch2' (or 'stata'), 'ai', 'abadie_imbens', or "
            "'bootstrap'.",
            diagnostics={"se": se},
            recovery_hint=(
                "Use se='psmatch2', se='ai', se='abadie_imbens', or " "se='bootstrap'."
            ),
        )
    if se_key == "bootstrap":
        se_method = "bootstrap"
    elif se_key in ("psmatch2", "stata"):
        se_method = "psmatch2"
    elif se_key in ("abadie_imbens", "ai_robust"):
        se_method = "abadie_imbens"
    else:
        se_method = "ai"
    if match_method == "llr" and se_method == "psmatch2" and not llr_stata_compat:
        # `se='psmatch2'` is this function's default, so an llr caller who
        # never touched `se` would otherwise hit the sp.match refusal. Stata
        # reports seatt = . here; we give a real number instead.  Under
        # llr_stata_compat the analytic SE *is* what Stata reports, so it
        # stays.
        se_method = "bootstrap"
    # ``ai=J`` (Stata's ai(J)) is shorthand for the Abadie-Imbens robust SE
    # with J within-arm matches; it overrides ``se``.
    ai_matches = 1
    if ai and int(ai) > 0:
        se_method = "abadie_imbens"
        ai_matches = int(ai)

    radius_weights = str(radius_weights).lower()
    if radius_weights not in ("treated", "pairs"):
        raise _psmatch2_error(
            f"radius_weights must be 'treated' or 'pairs', got {radius_weights!r}.",
            diagnostics={"radius_weights": radius_weights},
            recovery_hint="Leave it at 'treated' (psmatch2's radius matching).",
        )
    pairs = radius_weights == "pairs"
    if pairs and (method != "radius" or out_var is None or se_method != "psmatch2"):
        raise _psmatch2_error(
            "radius_weights='pairs' (Becker and Ichino's attr) needs "
            "method='radius', an outcome and the default standard error.",
            diagnostics={"method": method, "outcome": out_var, "se": se},
            recovery_hint="Pass method='radius', caliper=<radius>, outcome=...",
        )

    common_support = str(common_support).lower()
    if common_support not in ("none", "minmax", "treated"):
        raise _psmatch2_error(
            "common_support must be 'none', 'minmax' or 'treated', got "
            f"{common_support!r}.",
            diagnostics={"common_support": common_support},
            recovery_hint="'minmax' is psmatch2's `common`; 'treated' is the "
            "region of Becker and Ichino's pscore / attnd.",
        )
    sweep, trim_level = check_noreplace_trim(
        replace=replace,
        descending=descending,
        trim=trim,
        method=method,
        distance=distance,
        k=k,
        ties=ties,
        ate=ate,
        se_method=se_method,
        common_support=common_support,
    )
    weighted_score = False
    if weights is not None:
        data, pscore = weighted_score_column(
            data,
            treat=treat,
            covariates=covariates,
            weights=weights,
            outcome=out_var,
            pscore=pscore,
            ps_model=ps_model,
            ps_poly=ps_poly,
            se_method=se_method,
        )
        weighted_score = True

    treated_support = common_support == "treated"
    if treated_support and not (ties or ate):
        if pscore is None:
            raise _psmatch2_error(
                "common_support='treated' (the region of Becker and Ichino's "
                "pscore / attnd) is implemented for ties=True or ate=True, "
                "and for any method when pscore= names a fitted score.",
                diagnostics={"common_support": common_support, "ties": ties},
                recovery_hint="Pass ties=True, give the score with pscore=, "
                "or use common_support='minmax' (psmatch2's rule: treated "
                "outside the range of the controls).",
            )
        # the score is given: the region is a filter on the rows
        score = pd.to_numeric(data[pscore], errors="coerce")
        arm = pd.to_numeric(data[treat], errors="coerce")
        lo, hi = score[arm == 1].min(), score[arm == 1].max()
        data = data.loc[score.isna() | ((score >= lo) & (score <= hi))]
        common_support = "none"
        treated_support = False

    # Stata's outcome() is optional: when omitted we still produce the
    # matched frame (the PSM-DID use case needs only _weight), so match on a
    # synthetic constant outcome and leave the ATT undefined.
    if out_var is None:
        fit_data = data.copy()
        fit_y = "__psmatch2_no_outcome__"
        fit_data[fit_y] = 0.0
    else:
        fit_data = data
        fit_y = out_var

    # Deliberately do PSM (the user asked for psmatch2); silence the generic
    # King & Nielsen (2019) caveat that sp.match raises for PSM — we hand the
    # user the balance diagnostics to judge it themselves.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="PSM can increase imbalance", category=UserWarning
        )
        # sp.match's tie warning names sp.match's own option (ties='all');
        # psmatch2 re-issues it below in its own terms (ties=True), and
        # not at all when ties=True has already redone the assignment.
        warnings.filterwarnings(
            "ignore",
            message=r"sp\.match: \d+ of \d+ matched units",
            category=UserWarning,
        )
        if out_var is None:
            # the synthetic constant outcome has no variation by design,
            # and its "estimate" is replaced by NaN below
            warnings.filterwarnings(
                "ignore",
                message="sp.match: the standard error is zero up to rounding",
                category=UserWarning,
            )
        token = None
        if trim_level is not None:
            token = _SUPPORT_RULE.set(trim_rule(trim_level))
        try:
            result = _match(
                data=fit_data,
                y=fit_y,
                treat=treat,
                covariates=covariates,
                method=match_method,
                distance=distance,
                estimand="ATT",
                n_matches=k,
                caliper=caliper,
                replace=True if sweep else replace,
                # psmatch2 without its `ties` option keeps the first of several
                # equally close controls; `ties=True` is applied further down.
                ties="first",
                ps_poly=ps_poly,
                ps_model=ps_model,
                pscore=pscore,
                common_support="none" if treated_support else common_support,
                kernel=kernel,
                bwidth=bwidth,
                # with ties / ate the standard error is computed further down
                se_method="psmatch2" if (ties or ate) else se_method,
                ai_matches=ai_matches,
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed,
                llr_stata_compat=llr_stata_compat,
                alpha=alpha,
            )
        finally:
            if token is not None:
                _SUPPORT_RULE.reset(token)

    matched = getattr(result, "matched_data", None)
    if matched is None:  # pragma: no cover — nearest path always sets it
        raise _psmatch2_error(
            "psmatch2: matched frame was not produced.",
            diagnostics={"method": method},
            recovery_hint="Report this internal invariant failure with the "
            "matching inputs.",
        )
    model_info = dict(result.model_info or {})
    model_info.update(
        {
            "psmatch2_method": method,
            "propensity_model": (str(ps_model).lower() if pscore is None else "given"),
            "estimand_scope": "ATT",
            "outcome_status": "observed" if out_var is not None else "omitted",
            "att_defined": out_var is not None,
            "matched_frame_semantics": (
                "Stata psmatch2 ATT matched-frame columns; do not reuse as "
                "a generic ATE bookkeeping surface."
            ),
        }
    )
    if weighted_score:
        model_info["propensity_model"] = f"{str(ps_model).lower()} (weighted)"
        model_info["score_weights"] = weights
        matched = matched.drop(columns=[pscore], errors="ignore")
    if trim_level is not None:
        model_info["trim"] = trim_level
    if sweep:
        from ._psmatch2_noreplace import apply_noreplace

        p_m = matched[_mf.COL_PSCORE].to_numpy(dtype=float)
        t_m = matched[_mf.COL_TREATED].to_numpy(dtype=float)
        if trim_level is not None:
            from ._psmatch2_trim import trim_support

            support0 = trim_support(p_m, t_m, trim_level)
        else:
            support0 = _mf.common_support_mask(p_m, t_m, rule=common_support)
        matched, model_info = apply_noreplace(
            result,
            matched,
            model_info,
            y=(
                None
                if out_var is None
                else data.loc[matched.index, out_var].to_numpy(dtype=float)
            ),
            support=support0,
            descending=bool(descending),
            caliper=caliper,
            alpha=alpha,
        )
    n_tied = int(model_info.get("n_units_with_tied_matches", 0) or 0)
    if n_tied and not ties:
        warnings.warn(
            f"psmatch2: {n_tied} treated units had more equally close "
            f"controls than the neighbor={k} requested; without `ties` the "
            "one with the lowest row label in data.index was kept and "
            f"{int(model_info.get('n_tied_matches_left_out', 0) or 0)} tied "
            "controls were left out, so the estimate depends on the row "
            "labels. Pass ties=True (Stata's `ties` option) to use every "
            "tied control.",
            UserWarning,
            stacklevel=2,
        )
    if ties or ate:
        refit: Optional[Any] = None
        if se_method == "bootstrap" and pscore is None:
            from .match import MatchEstimator

            design = data.loc[matched.index, covariates].to_numpy(dtype=float)
            arm = matched[_mf.COL_TREATED].to_numpy(dtype=float)

            def _score_of(rows: np.ndarray) -> np.ndarray:
                return MatchEstimator._logit_propensity(
                    design[rows], arm[rows], poly=ps_poly, model=ps_model
                )

            refit = _score_of

        matched, model_info = _apply_ties_ate(
            result,
            matched,
            model_info,
            refit=refit,
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed,
            data=data,
            treat=treat,
            out_var=out_var,
            ties=bool(ties),
            ate=bool(ate),
            k=k,
            method=method,
            distance=distance,
            replace=replace,
            se_method=se_method,
            common_support=common_support,
            caliper=caliper,
            alpha=alpha,
        )
    if pairs:
        from .._deferred import stats as _stats
        from ._radius_pairs import radius_pairs

        pooled = radius_pairs(
            matched[_mf.COL_PSCORE].to_numpy(dtype=float),
            matched[_mf.COL_TREATED].to_numpy(dtype=float),
            data.loc[matched.index, out_var].to_numpy(dtype=float),
            float(caliper),  # type: ignore[arg-type]
        )
        matched = matched.copy()
        matched[_mf.COL_WEIGHT] = pooled["weight"]
        att, se_att = float(pooled["att"]), float(pooled["se"])
        crit = float(_stats.norm.ppf(1 - alpha / 2))
        result.estimate, result.se = att, se_att
        result.pvalue = float(2 * _stats.norm.sf(abs(att / se_att)))
        result.ci = (att - crit * se_att, att + crit * se_att)
        model_info.update(
            {
                "radius_weights": "pairs",
                "n_treated_matched": pooled["n_treated"],
                "n_control_used": pooled["n_control"],
            }
        )
    if out_var is None:
        # Drop the synthetic outcome and its matched-outcome column; the ATT
        # is meaningless without a real outcome.
        matched = matched.drop(columns=[fit_y, _mf.COL_Y], errors="ignore")
        result.estimate = float("nan")
        result.se = float("nan")
        result.pvalue = float("nan")
        result.ci = (float("nan"), float("nan"))
    result.model_info = model_info

    return PSMatch2Result(
        result=result,
        matched_data=matched,
        treat=treat,
        covariates=covariates,
        outcome=out_var,
        n_matches=k,
        common_support=common_support,
        method=method,
    )
