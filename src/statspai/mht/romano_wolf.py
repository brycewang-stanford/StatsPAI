"""
Romano-Wolf stepdown adjusted p-values and multiple testing corrections.

Implements the Romano & Wolf (2005, 2016) stepdown procedure for
familywise error rate (FWER) control that is *more powerful* than
Bonferroni / Holm because it accounts for the joint dependence
structure of test statistics via the bootstrap.

Also provides classical (non-resampling) corrections for comparison:
Bonferroni, Holm (1979), Benjamini-Hochberg (1995) FDR, and the
Westfall-Young (1993) single-step maxT procedure.

Only depends on numpy, scipy, and pandas.

References
----------
Romano, J.P. and Wolf, M. (2005).
"Exact and Approximate Stepdown Methods for Multiple Hypothesis Testing."
*Journal of the American Statistical Association*, 100(469), 94-108. [@romano2005exact]

Romano, J.P. and Wolf, M. (2016).
"Efficient computation of adjusted p-values for resampling-based
stepdown multiple testing." *Statistics & Probability Letters*, 113, 38-40. [@romano2016efficient]

Westfall, P.H. and Young, S.S. (1993).
*Resampling-Based Multiple Testing*. Wiley.

Holm, S. (1979).
"A Simple Sequentially Rejective Multiple Test Procedure."
*Scandinavian Journal of Statistics*, 6(2), 65-70.

Benjamini, Y. and Hochberg, Y. (1995).
"Controlling the False Discovery Rate." *JRSS-B*, 57(1), 289-300. [@benjamini1995controlling]

Clarke, D., Romano, J.P. and Wolf, M. (2020).
"The Romano-Wolf Multiple Hypothesis Correction."
*The Stata Journal*, 20(4), 812-843. [@clarke2020romano]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._vcov_spec import accepts_vce
from ..exceptions import MethodIncompatibility

# ──────────────────────────────────────────────────────────────────────
# Classical (non-resampling) adjustments
# ──────────────────────────────────────────────────────────────────────

PValueInput = Union[Sequence[float], np.ndarray]


def bonferroni(pvalues: PValueInput) -> np.ndarray:
    """
    Bonferroni correction: ``p_adj = min(p * S, 1)``.

    Parameters
    ----------
    pvalues : array-like
        Unadjusted p-values.

    Returns
    -------
    np.ndarray
        Bonferroni-adjusted p-values.

    Examples
    --------
    >>> import statspai as sp
    >>> sp.bonferroni([0.001, 0.01, 0.03, 0.2]).round(3).tolist()
    [0.004, 0.04, 0.12, 0.8]
    """
    p = np.asarray(pvalues, dtype=float)
    return np.asarray(np.minimum(p * len(p), 1.0), dtype=float)


def holm(pvalues: PValueInput) -> np.ndarray:
    """
    Holm (1979) step-down correction.

    Sort p-values ascending; for rank *i* (1-based):
    ``p_adj(i) = max(p_adj(i-1), min(p(i) * (S - i + 1), 1))``.

    Parameters
    ----------
    pvalues : array-like
        Unadjusted p-values.

    Returns
    -------
    np.ndarray
        Holm-adjusted p-values (in original order).

    Examples
    --------
    >>> import statspai as sp
    >>> sp.holm([0.001, 0.01, 0.03, 0.2]).round(3).tolist()
    [0.004, 0.03, 0.06, 0.2]
    """
    p = np.asarray(pvalues, dtype=float)
    S = len(p)
    order = np.argsort(p)
    sorted_p = p[order]

    adjusted = np.empty(S)
    for i in range(S):
        adjusted[i] = min(sorted_p[i] * (S - i), 1.0)
    # Enforce monotonicity (step-down: cumulative max)
    np.maximum.accumulate(adjusted, out=adjusted)

    # Map back to original order
    result = np.empty(S)
    result[order] = adjusted
    return result


def benjamini_hochberg(pvalues: PValueInput) -> np.ndarray:
    """
    Benjamini-Hochberg (1995) FDR correction.

    Sort p-values ascending; for rank *i* (1-based):
    ``p_adj(i) = min(p(i) * S / i, 1)``, with reverse-cumulative-min
    to enforce monotonicity.

    Parameters
    ----------
    pvalues : array-like
        Unadjusted p-values.

    Returns
    -------
    np.ndarray
        BH-adjusted p-values (in original order).

    Examples
    --------
    >>> import statspai as sp
    >>> sp.benjamini_hochberg([0.001, 0.01, 0.03, 0.2]).round(3).tolist()
    [0.004, 0.02, 0.04, 0.2]
    """
    p = np.asarray(pvalues, dtype=float)
    S = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, S + 1)

    adjusted = np.minimum(sorted_p * S / ranks, 1.0)
    # Enforce monotonicity from the bottom up (reverse cumulative min)
    for i in range(S - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])

    result = np.empty(S)
    result[order] = adjusted
    return result


def _sorted_with_missing_as_one(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order and sorted values, a missing p-value counting as 1.

    A test that returned no p-value is still a member of the family. Putting
    1 in its place keeps the family size and cannot lower any adjusted
    p-value; the caller puts the NaN back afterwards.
    """
    filled = np.where(np.isnan(p), 1.0, p)
    order = np.argsort(filled, kind="stable")
    return order, filled[order]


def _hochberg(pvalues: PValueInput) -> np.ndarray:
    """Hochberg (1988) step-up: ``min_{j >= i} (S - j + 1) p_(j)``, capped at 1.

    Uniformly at least as powerful as Holm; valid under independence or
    positive dependence of the test statistics (the Simes inequality).
    """
    p = np.asarray(pvalues, dtype=float)
    S = len(p)
    order, sp_ = _sorted_with_missing_as_one(p)
    adjusted = np.minimum(sp_ * (S - np.arange(S)), 1.0)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty(S)
    out[order] = adjusted
    out[np.isnan(p)] = np.nan
    return out


def _hommel(pvalues: PValueInput) -> np.ndarray:
    """Hommel (1988), by the algorithm of Wright (1992).

    The closed test built on Simes' global test: at least as powerful as
    Hochberg, under the same condition.
    """
    p = np.asarray(pvalues, dtype=float)
    S = len(p)
    if S <= 1:
        return p.copy()
    order, sp_ = _sorted_with_missing_as_one(p)
    ranks = np.arange(1, S + 1)
    q = np.full(S, float(np.min(S * sp_ / ranks)))
    adjusted = q.copy()
    for m in range(S - 1, 1, -1):
        head = S - m + 1  # the first `head` ordered p-values
        tail_bound = float(np.min(m * sp_[head:] / np.arange(2, m + 1)))
        q[:head] = np.minimum(m * sp_[:head], tail_bound)
        q[head:] = q[head - 1]
        adjusted = np.maximum(adjusted, q)
    adjusted = np.minimum(np.maximum(adjusted, sp_), 1.0)
    out = np.empty(S)
    out[order] = adjusted
    out[np.isnan(p)] = np.nan
    return out


def _benjamini_yekutieli(pvalues: PValueInput) -> np.ndarray:
    """Benjamini-Yekutieli (2001): BH times ``sum_{i<=S} 1/i``.

    Controls the false discovery rate under any dependence between the
    tests, at the price of that harmonic factor.
    """
    p = np.asarray(pvalues, dtype=float)
    S = len(p)
    order, sp_ = _sorted_with_missing_as_one(p)
    ranks = np.arange(1, S + 1)
    harmonic = float(np.sum(1.0 / ranks))
    adjusted = np.minimum(sp_ * S * harmonic / ranks, 1.0)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty(S)
    out[order] = adjusted
    out[np.isnan(p)] = np.nan
    return out


def _sidak(pvalues: PValueInput) -> np.ndarray:
    """Sidak: ``1 - (1 - p)^S``, exact for independent tests."""
    p = np.asarray(pvalues, dtype=float)
    return np.asarray(-np.expm1(len(p) * np.log1p(-p)), dtype=float)


# ──────────────────────────────────────────────────────────────────────
# OLS helper (no external dependency)
# ──────────────────────────────────────────────────────────────────────


def _independent_cols(X: np.ndarray, tol: float = 1e-12) -> List[int]:
    """Columns of ``X`` kept in order, dropping those spanned by earlier ones."""
    A = X.T @ X
    kept: List[int] = []
    for j in range(A.shape[0]):
        ajj = A[j, j]
        if not np.isfinite(ajj) or ajj <= 0:
            continue
        if kept:
            akj = A[kept, j]
            try:
                r = ajj - akj @ np.linalg.solve(A[np.ix_(kept, kept)], akj)
            except np.linalg.LinAlgError:  # pragma: no cover
                continue
        else:
            r = ajj
        if r > tol * ajj:
            kept.append(j)
    return kept


def _ols_fit(
    y: np.ndarray,
    X: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
) -> tuple:
    """
    Run OLS and return (coef_on_first_x, se, t_stat, pvalue).

    The coefficient of interest is the *first* column of X (the
    treatment variable); remaining columns are controls + intercept.

    Standard errors are heteroskedasticity-robust (HC1) or
    cluster-robust (Liang-Zeger) when ``cluster_ids`` is provided.
    """
    # Columns aliased with earlier ones (a village dummy that is all zero in
    # a bootstrap sample) are omitted, as Stata's regress does; the
    # treatment is column 0 and is kept unless it is itself unidentified.
    live = _independent_cols(X)
    if not live or live[0] != 0:
        raise np.linalg.LinAlgError("treatment coefficient not identified")
    X = X[:, live]
    n, k = X.shape
    # QR-based OLS for numerical stability
    Q, R = np.linalg.qr(X)
    beta = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ beta
    # Sandwich bread (X'X)^{-1} = R^{-1} R^{-ᵀ} from the same QR factor — avoids
    # the extra inv(X'X) (which squares cond(X)); identical on well-conditioned X.
    R_inv = np.linalg.solve(R, np.eye(k))
    XtX_inv = R_inv @ R_inv.T

    if cluster_ids is not None:
        # Cluster-robust (Liang-Zeger) variance
        unique_clusters = np.unique(cluster_ids)
        G = len(unique_clusters)
        meat = np.zeros((k, k))
        for g in unique_clusters:
            mask = cluster_ids == g
            Xg_e = X[mask] * resid[mask, np.newaxis]
            s = Xg_e.sum(axis=0, keepdims=True)  # (1, k)
            meat += s.T @ s
        dfc = G / (G - 1) * (n - 1) / (n - k)
        bread = XtX_inv
        V = dfc * bread @ meat @ bread
    else:
        # HC1 robust variance
        leverage_factor = n / (n - k)
        e2 = resid**2
        XtDX = (X.T * e2) @ X
        bread = XtX_inv
        V = leverage_factor * bread @ XtDX @ bread

    se = np.sqrt(np.diag(V))
    t_stat = beta / se
    # Two-sided p-value using t-distribution
    if cluster_ids is not None:
        df = len(np.unique(cluster_ids)) - 1
    else:
        df = n - k
    pvalue = 2.0 * sp_stats.t.sf(np.abs(t_stat), df=df)

    return beta[0], se[0], t_stat[0], pvalue[0]


# ──────────────────────────────────────────────────────────────────────
# Romano-Wolf stepdown & Westfall-Young maxT
# ──────────────────────────────────────────────────────────────────────


def _build_design(
    data: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    control_cols: Optional[List[str]],
) -> tuple:
    """Return (y_vec, X_matrix) with treatment first, then controls, then intercept."""
    y_vec = data[y_col].values.astype(float)
    parts = [data[x_cols].values.astype(float)]
    if control_cols:
        parts.append(data[control_cols].values.astype(float))
    parts.append(np.ones((len(data), 1)))
    X = np.column_stack(parts)
    return y_vec, X


def _resample_indices(
    n: int,
    cluster_ids: Optional[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Row indices of one bootstrap draw and the cluster of each drawn row.

    A cluster drawn ``k`` times enters the draw as ``k`` clusters: each
    copy gets its own id (the position of the draw). With the original
    labels the copies would be scored as one cluster by the draw's
    cluster-robust variance, which understates the spread of ``t*``.
    """
    if cluster_ids is not None:
        unique = np.unique(cluster_ids)
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices: list = []
        drawn: list = []
        for position, c in enumerate(chosen):
            rows = np.where(cluster_ids == c)[0]
            indices.extend(rows.tolist())
            drawn.extend([position] * len(rows))
        return np.array(indices), np.array(drawn)
    return rng.choice(n, size=n, replace=True), None


@dataclass
class RomanoWolfResult(ResultProtocolMixin):
    """
    Container for Romano-Wolf multiple hypothesis testing results.

    Attributes
    ----------
    table : pd.DataFrame
        One row per outcome with columns: outcome, coef, se, t,
        p_value, p_rw, p_bonf, p_holm, p_bh.
    n_outcomes : int
    n_boot : int
    n_obs : int

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> results = sp.romano_wolf(
    ...     data=df,
    ...     y=["log_wage", "tenure", "experience"],
    ...     x="union",
    ...     controls=["education"],
    ...     n_boot=200,
    ...     seed=42,
    ... )
    >>> type(results).__name__
    'RomanoWolfResult'
    >>> results.n_outcomes
    3
    >>> bool("p_rw" in results.table.columns)  # stepdown-adjusted p-values
    True
    """

    _citation_keys = (
        "romano2005exact",
        "romano2016efficient",
        "benjamini1995controlling",
        "clarke2020romano",
    )
    table: pd.DataFrame
    n_outcomes: int
    n_boot: int
    n_obs: int

    # ── Display helpers ────────────────────────────────────────────

    @staticmethod
    def _stars(p: float) -> str:
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    def summary(self) -> str:
        """Pretty-print the results table."""
        bar = "\u2501" * 79
        thin = "\u2500" * 75

        lines: list[str] = []
        lines.append(bar)
        lines.append(
            f"  Romano-Wolf Multiple Hypothesis Testing "
            f"({self.n_boot} bootstrap replications)"
        )
        lines.append(bar)
        header = (
            f"  {'Outcome':<14s} {'Coef':>8s} {'SE':>8s} {'t':>8s} "
            f"{'p-value':>9s}  {'RW adj.':>8s} {'Bonf.':>8s} "
            f"{'Holm':>8s} {'BH(FDR)':>8s}"
        )
        lines.append(header)
        lines.append(f"  {thin}")

        for _, row in self.table.iterrows():
            p_orig = row["p_value"]
            stars = self._stars(p_orig)
            rw_stars = self._stars(row["p_rw"])
            bonf_stars = self._stars(row["p_bonf"])
            holm_stars = self._stars(row["p_holm"])
            bh_stars = self._stars(row["p_bh"])

            line = (
                f"  {row['outcome']:<14s} "
                f"{row['coef']:>8.4f} {row['se']:>8.4f} "
                f"{row['t']:>8.2f} "
                f"{p_orig:>7.3f}{stars:<2s} "
                f"{row['p_rw']:>7.3f}{rw_stars:<1s} "
                f"{row['p_bonf']:>7.3f}{bonf_stars:<1s} "
                f"{row['p_holm']:>7.3f}{holm_stars:<1s} "
                f"{row['p_bh']:>7.3f}{bh_stars:<1s}"
            )
            lines.append(line)

        lines.append(bar)
        lines.append("  * p<0.05, ** p<0.01, *** p<0.001 (unadjusted)")
        lines.append("  FWER controlled at 5% via Romano-Wolf stepdown")
        lines.append(
            f"  Observations: {self.n_obs:,}  |  Outcomes tested: {self.n_outcomes}"
        )
        lines.append(bar)
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Jupyter-friendly HTML rendering."""
        rows_html: list[str] = []
        for _, row in self.table.iterrows():
            stars = self._stars(row["p_value"])
            cells = (
                f"<td>{row['outcome']}</td>"
                f"<td style='text-align:right'>{row['coef']:.4f}</td>"
                f"<td style='text-align:right'>{row['se']:.4f}</td>"
                f"<td style='text-align:right'>{row['t']:.2f}</td>"
                f"<td style='text-align:right'>{row['p_value']:.3f}{stars}</td>"
                f"<td style='text-align:right'>{row['p_rw']:.3f}</td>"
                f"<td style='text-align:right'>{row['p_bonf']:.3f}</td>"
                f"<td style='text-align:right'>{row['p_holm']:.3f}</td>"
                f"<td style='text-align:right'>{row['p_bh']:.3f}</td>"
            )
            rows_html.append(f"<tr>{cells}</tr>")

        return (
            "<div>"
            f"<h4>Romano-Wolf Multiple Hypothesis Testing "
            f"({self.n_boot} bootstrap replications)</h4>"
            "<table style='border-collapse:collapse;'>"
            "<thead><tr>"
            "<th>Outcome</th><th>Coef</th><th>SE</th><th>t</th>"
            "<th>p-value</th><th>RW adj.</th><th>Bonf.</th>"
            "<th>Holm</th><th>BH(FDR)</th>"
            "</tr></thead>"
            "<tbody>" + "\n".join(rows_html) + "</tbody></table>"
            f"<p><em>Obs: {self.n_obs:,} &middot; "
            f"Outcomes: {self.n_outcomes} &middot; "
            f"FWER controlled via Romano-Wolf stepdown</em></p>"
            "</div>"
        )

    def __repr__(self) -> str:
        return self.summary()

    def plot(
        self,
        figsize: tuple[float, float] = (8, 5),
    ) -> tuple[Any, Any]:
        """
        Dot-plot comparing unadjusted and adjusted p-values.

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        import matplotlib.pyplot as plt

        outcomes = self.table["outcome"].values
        y_pos = np.arange(len(outcomes))

        fig, ax = plt.subplots(figsize=figsize)

        ax.scatter(
            self.table["p_value"],
            y_pos,
            marker="o",
            s=70,
            label="Unadjusted",
            zorder=3,
            color="#2196F3",
        )
        ax.scatter(
            self.table["p_rw"],
            y_pos,
            marker="s",
            s=70,
            label="Romano-Wolf",
            zorder=3,
            color="#E91E63",
        )
        ax.scatter(
            self.table["p_bonf"],
            y_pos,
            marker="^",
            s=50,
            label="Bonferroni",
            zorder=3,
            color="#9E9E9E",
            alpha=0.7,
        )
        ax.scatter(
            self.table["p_bh"],
            y_pos,
            marker="D",
            s=50,
            label="BH (FDR)",
            zorder=3,
            color="#FF9800",
            alpha=0.7,
        )

        # Significance thresholds
        for thresh, ls in [(0.05, "--"), (0.10, ":")]:
            ax.axvline(thresh, color="grey", linestyle=ls, linewidth=0.8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(outcomes)
        ax.set_xlabel("p-value")
        ax.set_title(
            f"Multiple Hypothesis Testing Adjustments "
            f"({self.n_boot} bootstrap replications)"
        )
        ax.legend(loc="lower right", fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.invert_yaxis()
        fig.tight_layout()
        return fig, ax


# ──────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────


@records_call("romano_wolf")
@accepts_aliases(covariates="controls")
@accepts_vce(default=None)
def romano_wolf(
    data: pd.DataFrame,
    y: List[str],
    x: Union[str, List[str]],
    controls: Optional[List[str]] = None,
    cluster: Optional[str] = None,
    n_boot: int = 1_000,
    seed: Optional[int] = None,
    alpha: float = 0.05,
    plus_one: bool = False,
) -> RomanoWolfResult:
    """
    Romano-Wolf stepdown adjusted p-values for multiple outcomes.

    Runs *S* separate OLS regressions (one per outcome in ``y``) on the
    treatment variable(s) ``x``, with optional ``controls``.  Then
    applies the Romano-Wolf stepdown bootstrap to obtain FWER-adjusted
    p-values.  Also reports Bonferroni, Holm, and Benjamini-Hochberg
    corrections for comparison.

    Parameters
    ----------
    data : pd.DataFrame
        Analysis data. Rows missing ``x``, a control or the cluster are
        dropped; each outcome is then estimated on its own non-missing
        rows (Stata ``rwolf``), reported in ``table['n_obs']``.
    y : list of str
        Outcome variable names (one regression per outcome).
    x : str or list of str
        Treatment / regressor(s) of interest.  The adjusted p-value
        corresponds to the *first* element of ``x``.
    controls : list of str, optional
        Additional control variables included in every regression.
    cluster : str, optional
        Column name for cluster-robust standard errors and cluster
        bootstrap resampling.
    n_boot : int, default 1000
        Number of bootstrap replications.
    seed : int, optional
        Random seed for reproducibility (uses ``np.random.default_rng``).
    alpha : float, default 0.05
        Not used: the function returns adjusted p-values, to compare with any
        level.
    plus_one : bool, default False
        Count the observed statistic as one more draw: the adjusted p-value
        is ``(c + 1) / (B + 1)`` instead of the share ``c / B`` of the draws,
        as in Stata ``rwolf`` and R ``wildrwolf``.

    Returns
    -------
    RomanoWolfResult
        Result object with ``.summary()``, ``.plot()``, and
        ``._repr_html_()`` methods.

    Notes
    -----
    The implementation follows Clarke, Romano & Wolf (2020, *Stata
    Journal*) closely:

    1. Estimate all *S* regressions on the original sample.
    2. For each bootstrap draw *b*:
       a. Resample rows (or clusters) with replacement.
       b. Re-estimate all *S* regressions on the bootstrap sample.
       c. Studentise and recentre: ``t*_s = (b*_s - b_s) / se*_s``;
          draws in which a treatment coefficient is unidentified are
          discarded (aliased controls are omitted, as Stata ``regress``).
    3. Apply the stepdown algorithm on centred ``|t*|`` to compute
       adjusted p-values with enforced monotonicity.

    Standard errors are heteroskedasticity-robust (HC1), or cluster-robust
    with ``cluster``. Stata ``rwolf`` uses the classical ones unless it is
    given ``vce(robust)`` / ``vce(cluster ...)``; with that option its
    unadjusted p-values are the ones in ``table['p_value']``. The adjusted
    p-value here is the share ``c / B`` of bootstrap draws, in ``rwolf``
    ``(c + 1) / (B + 1)`` (``plus_one=True``).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> results = sp.romano_wolf(
    ...     data=df,
    ...     y=["log_wage", "tenure", "experience"],
    ...     x="union",
    ...     controls=["education"],
    ...     n_boot=200,
    ...     seed=42,
    ... )
    >>> type(results).__name__
    'RomanoWolfResult'
    >>> results.n_outcomes
    3
    >>> bool("p_rw" in results.table.columns)  # stepdown-adjusted p-values
    True
    """
    # ── Input normalisation ────────────────────────────────────────
    if not isinstance(plus_one, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"romano_wolf: plus_one must be True or False, got {plus_one!r}.",
            recovery_hint="True gives the (c + 1) / (B + 1) p-values of rwolf.",
        )
    if isinstance(x, str):
        x = [x]
    if controls is None:
        controls = []

    base_cols = list(x) + list(controls)
    if cluster is not None:
        base_cols.append(cluster)

    # Rows need the regressors (and cluster); each outcome then uses its own
    # non-missing rows, as Stata rwolf's per-outcome regressions do. Dropping
    # rows with *any* missing outcome silently shrank every regression to the
    # intersection (a 70-79 country sample to 15 in the Kinship replication).
    df = data[list(dict.fromkeys(list(y) + base_cols))]
    df = df.dropna(subset=base_cols).reset_index(drop=True)
    n = len(df)

    if n == 0:
        raise ValueError("No complete observations after dropping missing values.")

    S = len(y)  # number of hypotheses
    n_by_outcome = [int(df[o].notna().sum()) for o in y]
    if min(n_by_outcome) == 0:
        raise ValueError(
            "An outcome has no non-missing observations: "
            + ", ".join(o for o, k in zip(y, n_by_outcome) if k == 0)
        )

    cluster_ids: Optional[np.ndarray] = None
    if cluster is not None:
        cluster_ids = df[cluster].values

    rng = np.random.default_rng(seed)

    def _fit_outcome(
        frame: pd.DataFrame, outcome: str, ids: Optional[np.ndarray] = None
    ) -> Any:
        keep = frame[outcome].notna().to_numpy()
        sub = frame[keep]
        y_vec, X_mat = _build_design(sub, outcome, x, controls or None)
        if cluster is None:
            cl = None
        elif ids is not None:
            cl = ids[keep]  # a bootstrap draw: one id per drawn cluster
        else:
            cl = sub[cluster].values
        return _ols_fit(y_vec, X_mat, cl)

    # ── Step 1: original regressions ───────────────────────────────
    orig_coefs = np.empty(S)
    orig_se = np.empty(S)
    orig_t = np.empty(S)
    orig_p = np.empty(S)

    for s, outcome in enumerate(y):
        coef, se, t, p = _fit_outcome(df, outcome)
        orig_coefs[s] = coef
        orig_se[s] = se
        orig_t[s] = t
        orig_p[s] = p

    # ── Step 2: bootstrap ──────────────────────────────────────────
    # Null-imposed studentised statistics |b* - b| / se* (Romano & Wolf
    # 2005, Clarke, Romano & Wolf 2020). A draw in which a treatment
    # coefficient is not identified is discarded, not scored as t* = 0:
    # the latter counted every such draw as exceeding every observed t and
    # put a floor under the adjusted p-values (UCT replication with 119
    # village dummies: p_rw = 0.027 at |t| = 10).
    boot_t_abs = np.full((n_boot, S), np.nan)

    for b in range(n_boot):
        idx, drawn_ids = _resample_indices(n, cluster_ids, rng)
        df_boot = df.iloc[idx].reset_index(drop=True)
        for s, outcome in enumerate(y):
            try:
                c_b, se_b, _, _ = _fit_outcome(df_boot, outcome, drawn_ids)
            except np.linalg.LinAlgError:
                break
            if not (np.isfinite(se_b) and se_b > 0):
                break
            boot_t_abs[b, s] = abs(c_b - orig_coefs[s]) / se_b

    valid = np.isfinite(boot_t_abs).all(axis=1)
    n_failed = int((~valid).sum())
    if n_failed == n_boot:
        raise ValueError(
            "Every bootstrap draw left a treatment coefficient unidentified."
        )
    if n_failed:
        warnings.warn(
            f"romano_wolf: {n_failed} of {n_boot} bootstrap draws left a "
            "treatment coefficient unidentified and were discarded.",
            UserWarning,
            stacklevel=2,
        )
    boot_t_abs = boot_t_abs[valid]

    # ── Step 3: Romano-Wolf stepdown ───────────────────────────────
    abs_t = np.abs(orig_t)
    # Sort hypotheses by |t| descending
    step_order = np.argsort(-abs_t)
    rw_pvalues = np.empty(S)

    active = np.arange(S)  # indices into *original* hypothesis space
    prev_p = 0.0

    for step_idx, hyp in enumerate(step_order):
        if len(active) == 0:
            rw_pvalues[hyp] = prev_p
            continue

        # For each bootstrap rep, take the max centred |t*| over the
        # active (remaining) set of hypotheses
        boot_max = boot_t_abs[:, active].max(axis=1)
        count = int(np.sum(boot_max >= abs_t[hyp]))
        raw_p = (count + plus_one) / (len(boot_max) + plus_one)

        # Enforce monotonicity: adjusted p can only increase
        rw_pvalues[hyp] = max(prev_p, raw_p)
        prev_p = rw_pvalues[hyp]

        # Remove this hypothesis from the active set
        active = active[active != hyp]

    np.minimum(rw_pvalues, 1.0, out=rw_pvalues)

    # ── Step 4: classical adjustments for comparison ───────────────
    p_bonf = bonferroni(orig_p)
    p_holm = holm(orig_p)
    p_bh = benjamini_hochberg(orig_p)

    # ── Assemble result table ──────────────────────────────────────
    table = pd.DataFrame(
        {
            "outcome": list(y),
            "coef": orig_coefs,
            "se": orig_se,
            "t": orig_t,
            "p_value": orig_p,
            "p_rw": rw_pvalues,
            "p_bonf": p_bonf,
            "p_holm": p_holm,
            "p_bh": p_bh,
            "n_obs": n_by_outcome,
        }
    )

    return RomanoWolfResult(
        table=table,
        n_outcomes=S,
        n_boot=n_boot,
        n_obs=n,
    )


# ──────────────────────────────────────────────────────────────────────
# Convenience dispatcher
# ──────────────────────────────────────────────────────────────────────


def adjust_pvalues(
    pvalues: PValueInput,
    method: str = "holm",
) -> np.ndarray:
    """
    Adjust p-values for multiple comparisons.

    Parameters
    ----------
    pvalues : array-like
        Unadjusted p-values.
    method : str, default ``'holm'``
        Adjustment method.  One of:

        - ``'bonferroni'`` -- Bonferroni correction.
        - ``'sidak'`` -- ``1 - (1 - p)^S``, exact under independence.
        - ``'holm'`` -- Holm (1979) step-down. Valid under any dependence.
        - ``'hochberg'`` -- Hochberg (1988) step-up. More powerful than
          Holm; needs independent or positively dependent tests.
        - ``'hommel'`` -- Hommel (1988). More powerful than Hochberg, under
          the same condition.
        - ``'bh'`` or ``'fdr'`` -- Benjamini-Hochberg FDR.
        - ``'by'`` -- Benjamini-Yekutieli (2001) FDR under any dependence.
        - ``'bky'`` -- Benjamini-Krieger-Yekutieli (2006) sharpened
          two-stage q-values, as Anderson's Stata do-file computes them
          (a grid of step 0.001); see :func:`sharpened_qvalues`.

        Apart from ``'bky'``, these are the methods of R's ``p.adjust``
        (plus Sidak), and return the same numbers. A missing p-value
        stays missing and still counts towards the size of the family,
        which is where this differs from ``p.adjust``: R drops it from the
        count.

        For Romano-Wolf or Westfall-Young adjustments (which require
        the original data and bootstrap), use :func:`romano_wolf`
        directly.

    Returns
    -------
    np.ndarray
        Adjusted p-values.

    Examples
    --------
    >>> import statspai as sp
    >>> sp.adjust_pvalues([0.01, 0.04, 0.03, 0.20], method='holm')
    array([0.04, 0.09, 0.09, 0.2 ])
    >>> sp.adjust_pvalues([0.01, 0.04, 0.03, 0.20], method='hommel')
    array([0.04, 0.08, 0.06, 0.2 ])
    >>> sp.adjust_pvalues([0.01, 0.04, 0.03, 0.20], method='bky')
    array([0.042, 0.042, 0.042, 0.057])

    References
    ----------
    [@holm1979simple], [@hochberg1988sharper], [@hommel1988stagewise],
    [@wright1992adjusted], [@benjamini1995controlling],
    [@benjamini2001control], [@benjamini2006adaptive]
    """
    from .sharpened import sharpened_qvalues

    _dispatch = {
        "bonferroni": bonferroni,
        "bonf": bonferroni,
        "holm": holm,
        "bh": benjamini_hochberg,
        "fdr": benjamini_hochberg,
        "benjamini_hochberg": benjamini_hochberg,
        "benjamini-hochberg": benjamini_hochberg,
        "hochberg": _hochberg,
        "hommel": _hommel,
        "by": _benjamini_yekutieli,
        "benjamini_yekutieli": _benjamini_yekutieli,
        "benjamini-yekutieli": _benjamini_yekutieli,
        "sidak": _sidak,
        "bky": sharpened_qvalues,
    }
    method_lower = str(method).lower()
    if method_lower not in _dispatch:
        available = [
            "bonferroni",
            "sidak",
            "holm",
            "hochberg",
            "hommel",
            "bh",
            "by",
            "bky",
        ]
        raise ValueError(
            f"Unknown adjustment method '{method}'. "
            f"Available: {available}. "
            f"For Romano-Wolf, use romano_wolf() directly."
        )
    return np.asarray(_dispatch[method_lower](pvalues), dtype=float)
