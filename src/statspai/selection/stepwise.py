"""
Stepwise regression and LASSO-based variable selection.

Implements forward, backward, and bidirectional stepwise regression using
AIC, BIC, adjusted-R², or p-value criteria, plus LASSO variable selection
with coordinate descent (no sklearn dependency).

References
----------
- Hastie, Tibshirani & Friedman (2009). *Elements of Statistical Learning*.
- Tibshirani (1996). Regression shrinkage and selection via the lasso.
  *JRSS-B*, 58(1), 267-288. [@hastie2009elements]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceWarning, MethodIncompatibility

# ---------------------------------------------------------------------------
# Result class
# ---------------------------------------------------------------------------


@dataclass
class SelectionResult(ResultProtocolMixin):
    """Result container for variable selection procedures.

    Attributes
    ----------
    selected : list[str]
        Variable names retained in the final model.
    dropped : list[str]
        Variable names excluded from the final model.
    history : pd.DataFrame
        Step-by-step log of the selection procedure.
    final_model : dict
        Summary statistics for the final model (R², adj-R², AIC, BIC, n, k).
    method : str
        Selection method used (``"forward"``, ``"backward"``, ``"both"``,
        ``"lasso_cv"``, ``"lasso_bic"``, ``"lasso_aic"``).
    coefficients : dict | None
        Coefficient estimates from the final model (name -> value).
    lasso_path : dict | None
        For LASSO: ``{"lambdas": array, "coef_paths": dict}`` storing the
        regularisation path.
    path : pd.DataFrame | None
        For ``sp.stepwise(..., path=True)``: one row per model size along
        the greedy forward (or backward) sequence, with ``size``,
        ``variables``, ``rss``, ``r_squared``, ``adj_r_squared``, ``aic``,
        ``bic`` and ``cp``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> res = sp.stepwise(df, y="log_wage",
    ...                   x=["female", "education", "experience"],
    ...                   method="forward", criterion="aic", verbose=False)
    >>> isinstance(res, sp.SelectionResult)
    True
    >>> sorted(res.final_model.keys())
    ['adj_r_squared', 'aic', 'bic', 'k', 'n', 'r_squared']
    """

    _citation_keys = ("hastie2009elements",)
    selected: List[str]
    dropped: List[str]
    history: pd.DataFrame
    final_model: Dict[str, Any]
    method: str = ""
    coefficients: Optional[Dict[str, float]] = None
    lasso_path: Optional[Dict[str, Any]] = None
    path: Optional[pd.DataFrame] = None
    #: the fitted result of the final model (``family`` other than OLS)
    fit: Any = None

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary and print it."""
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append(f"Variable Selection: {self.method}")
        lines.append("=" * 60)

        fm = self.final_model
        lines.append(f"  Observations : {fm.get('n', '?')}")
        lines.append(f"  Variables    : {fm.get('k', '?')}")
        if "log_likelihood" in fm:
            lines.append(f"  Log lik.     : {fm['log_likelihood']:.4f}")
            lines.append(f"  Pseudo R²    : {fm['pseudo_r_squared']:.4f}")
        else:
            lines.append(f"  R²           : {fm.get('r_squared', 0):.4f}")
            lines.append(f"  Adj. R²      : {fm.get('adj_r_squared', 0):.4f}")
        lines.append(f"  AIC          : {fm.get('aic', 0):.2f}")
        lines.append(f"  BIC          : {fm.get('bic', 0):.2f}")
        lines.append("")
        if self.selected:
            lines.append(
                f"  Selected ({len(self.selected)}): " + ", ".join(self.selected)
            )
        else:
            lines.append("  Selected: (none)")
        if self.dropped:
            lines.append(
                f"  Dropped  ({len(self.dropped)}): " + ", ".join(self.dropped)
            )
        else:
            lines.append("  Dropped: (none)")

        if self.coefficients:
            lines.append("")
            lines.append("  Coefficients:")
            for name, val in self.coefficients.items():
                lines.append(f"    {name:20s} {val:12.6f}")

        lines.append("=" * 60)
        text = "\n".join(lines)
        print(text)
        return text

    def plot(
        self,
        figsize: Tuple[float, float] = (10, 6),
    ) -> Tuple[Any, Any]:
        """Plot selection diagnostics.

        For stepwise: criterion value at each step.
        For LASSO: coefficient path across lambda values.

        Returns
        -------
        (fig, ax) : matplotlib Figure and Axes
        """
        if self.lasso_path is not None:
            return self._plot_lasso_path(figsize)
        return self._plot_stepwise_history(figsize)

    def _plot_subset_sizes(
        self,
        figsize: Tuple[float, float],
    ) -> Tuple[Any, Any]:
        """Best-subset search: the criterion of the best model of each size."""
        import matplotlib.pyplot as plt

        hist = self.history
        crit = str(self.method).rsplit("_", 1)[-1]
        if crit not in hist.columns:
            crit = next(c for c in ("bic", "aic", "cp") if c in hist.columns)
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(hist["size"].values, hist[crit].values, marker="o", linewidth=2)
        chosen = hist["size"] == len(self.selected)
        ax.plot(
            hist.loc[chosen, "size"].values,
            hist.loc[chosen, crit].values,
            marker="o",
            markersize=12,
            fillstyle="none",
            linestyle="none",
            label="selected",
        )
        ax.set_xlabel("Number of regressors")
        ax.set_ylabel(crit.upper() if crit != "cp" else "Mallows Cp")
        ax.set_title("Best subset of each size")
        ax.legend()
        fig.tight_layout()
        return fig, ax

    def _plot_stepwise_history(
        self,
        figsize: Tuple[float, float],
    ) -> Tuple[Any, Any]:
        import matplotlib.pyplot as plt

        hist = self.history
        if hist.empty:
            warnings.warn("No history to plot.")
            return None, None

        if "step" not in hist.columns and "size" in hist.columns:
            return self._plot_subset_sizes(figsize)

        fig, ax = plt.subplots(figsize=figsize)
        steps = hist["step"].values
        criterion_col = [
            c
            for c in hist.columns
            if c.lower() in ("aic", "bic", "adjr2", "pvalue", "cp")
        ]
        if not criterion_col:
            criterion_col = [
                c
                for c in hist.columns
                if c
                not in ("step", "action", "variable", "r_squared", "rss", "variables")
            ]
        if not criterion_col:
            warnings.warn("Cannot determine criterion column from history.")
            return fig, ax

        col = criterion_col[0]
        ax.plot(steps, hist[col].values, marker="o", linewidth=2)
        for _, row in hist.iterrows():
            label = row.get("action", "") + " " + row.get("variable", "")
            ax.annotate(
                label.strip(),
                (row["step"], row[col]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
        ax.set_xlabel("Step")
        ax.set_ylabel(col.upper())
        ax.set_title(f"Stepwise Selection — {col.upper()} at Each Step")
        fig.tight_layout()
        return fig, ax

    def _plot_lasso_path(
        self,
        figsize: Tuple[float, float],
    ) -> Tuple[Any, Any]:
        import matplotlib.pyplot as plt

        path = self.lasso_path
        if path is None:
            raise MethodIncompatibility("LASSO path is not available.")
        lambdas = path["lambdas"]
        paths = path["coef_paths"]

        fig, ax = plt.subplots(figsize=figsize)
        for name, coefs in paths.items():
            ax.plot(np.log10(lambdas), coefs, label=name)
        ax.axvline(
            np.log10(path.get("lambda_best", lambdas[-1])),
            color="grey",
            linestyle="--",
            linewidth=1,
            label="selected λ",
        )
        ax.set_xlabel("log₁₀(λ)")
        ax.set_ylabel("Coefficient")
        ax.set_title("LASSO Coefficient Path")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        return fig, ax

    # Jupyter rich display
    def _repr_html_(self) -> str:
        fm = self.final_model

        def _fmt(value: Any) -> str:
            return f"{value:.4f}" if isinstance(value, float) else str(value)

        rows = "".join(
            f"<tr><td style='text-align:left;padding:2px 8px'>{k}</td>"
            f"<td style='text-align:right;padding:2px 8px'>"
            f"{_fmt(v)}</td></tr>"
            for k, v in fm.items()
        )
        sel = ", ".join(f"<code>{s}</code>" for s in self.selected) or "(none)"
        drp = ", ".join(f"<code>{s}</code>" for s in self.dropped) or "(none)"
        return (
            f"<div style='font-family:monospace'>"
            f"<h4>Variable Selection: {self.method}</h4>"
            f"<table>{rows}</table>"
            f"<p><b>Selected:</b> {sel}</p>"
            f"<p><b>Dropped:</b> {drp}</p>"
            f"</div>"
        )


# ---------------------------------------------------------------------------
# Internal OLS helpers (no sklearn)
# ---------------------------------------------------------------------------


def _ols_fit(
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """OLS via QR decomposition. Returns (beta, residuals, rank)."""
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    residuals = y - X @ beta
    return beta, residuals, _matrix_rank(R)


def _model_stats(X: np.ndarray, y: np.ndarray) -> Optional[Dict[str, Any]]:
    """Compute model statistics: RSS, R², adj-R², AIC, BIC, p-values."""
    n, k = X.shape
    if n <= k:
        return None  # degenerate
    beta, resid, rank = _ols_fit(X, y)
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k) if n > k else 0.0
    # Log-likelihood (normal errors)
    ll = -0.5 * n * (np.log(2 * np.pi * rss / n) + 1)
    aic = -2 * ll + 2 * k
    bic = -2 * ll + k * np.log(n)

    # p-values for each coefficient
    sigma2 = rss / (n - k) if n > k else np.inf
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        t_stats = beta / np.where(se > 0, se, np.inf)
        pvals = 2 * sp_stats.t.sf(np.abs(t_stats), df=n - k)
    except np.linalg.LinAlgError:
        pvals = np.ones(k)

    return {
        "beta": beta,
        "rss": rss,
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "aic": aic,
        "bic": bic,
        "pvalues": pvals,
        "n": n,
        "k": k,
    }


def _build_X(
    data: pd.DataFrame,
    cols: list[str],
    add_intercept: bool = True,
) -> np.ndarray:
    """Build design matrix from column names."""
    X = data[cols].values.astype(float)
    if add_intercept:
        X = np.column_stack([np.ones(len(X)), X])
    return np.asarray(X, dtype=float)


# ---------------------------------------------------------------------------
# Stepwise regression
# ---------------------------------------------------------------------------


def stepwise(
    data: pd.DataFrame,
    y: str,
    x: list[str],
    method: Literal["forward", "backward", "both"] = "both",
    criterion: Literal["aic", "bic", "adjr2", "pvalue", "cp"] = "bic",
    alpha_in: float = 0.05,
    alpha_out: float = 0.10,
    verbose: bool = True,
    start: Optional[Literal["empty", "full"]] = None,
    path: bool = False,
    family: Literal["ols", "logit", "probit", "cloglog", "poisson", "nbreg"] = "ols",
    test: Literal["wald", "lr"] = "wald",
    fit_options: Optional[Dict[str, Any]] = None,
) -> SelectionResult:
    """Stepwise variable selection for a linear, binary or count regression.

    Parameters
    ----------
    data : DataFrame
        Dataset containing all variables.
    y : str
        Name of the dependent variable column.
    x : list[str]
        Candidate independent variable column names. With another ``family``
        than ``"ols"`` an element may be a list of columns that enter and
        leave together (the dummies of a factor), tested jointly: Stata's
        ``(x1 x2)``.
    method : {"forward", "backward", "both"}
        Selection strategy. Default ``"both"`` (bidirectional).
    criterion : {"aic", "bic", "adjr2", "pvalue", "cp"}
        Optimisation criterion. Default ``"bic"``. ``"cp"`` is Mallows' Cp,
        ``RSS / sigma2 - n + 2k`` with ``k`` counting the intercept and
        ``sigma2 = RSS_full / (n - k_full)`` the error variance of the model
        on every candidate (the definition of ``sp.best_subset`` and of
        ``leaps``). ISLP's ``(RSS + 2 k sigma2) / n`` is the same number
        times ``sigma2 / n`` plus ``sigma2``, so it picks the same models.
    alpha_in : float
        p-value threshold for variable entry (when ``criterion="pvalue"``):
        the candidate with the smallest p-value enters while it is below
        ``alpha_in``, the rule of Stata ``stepwise, pe()``. No information
        criterion is consulted.
    alpha_out : float
        p-value threshold for variable removal (when ``criterion="pvalue"``):
        the included term with the largest p-value leaves while it is at
        least ``alpha_out`` (Stata ``pr()``). Removals are tried before
        entries at every step, which can order the steps differently from
        Stata's forward-stepwise mode; on the test design the selections
        agree in all four modes. With ``method="both"`` it must not be
        smaller than ``alpha_in``; ``"forward"`` uses ``alpha_in`` only and
        ``"backward"`` ``alpha_out`` only.
    verbose : bool
        Print step-by-step progress.
    start : {"empty", "full"}, optional
        The model the search starts from. By default ``"forward"`` and
        ``"both"`` start from the intercept-only model and ``"backward"``
        from the model with every candidate. ``method="both",
        start="full"`` is what R's ``step()`` does when handed the full
        model: it can add and drop at every step but begins by dropping.
        A greedy search stops at the first model no single move improves,
        so the two starting points can end in different places; when the
        candidates are few, ``sp.best_subset`` gives the exact answer.
    path : bool, default False
        Also return the whole greedy sequence of models in ``result.path``:
        for ``method="forward"`` from the empty model, adding at each step
        the candidate that lowers the residual sum of squares most, until
        every candidate is in; for ``method="backward"`` from the full
        model, dropping the term whose removal raises it least, down to
        the intercept. At a fixed model size every criterion here ranks
        models by their residual sum of squares, so the search above
        follows this sequence until it stops. ``selected`` is still the
        model where the criterion stops. Not available for
        ``method="both"``.
    family : {"ols", "logit", "probit", "cloglog", "poisson", "nbreg"}
        The regression the terms are selected for, default least squares.
        The others are fitted by ``sp.logit``, ``sp.probit`` ... and take
        ``criterion`` ``"pvalue"``, ``"aic"`` or ``"bic"``. With
        ``"pvalue"`` the search is that of Stata's ``stepwise, pr() pe():
        logit y ...``, step by step: ``method="backward"`` is ``pr()``,
        ``"forward"`` is ``pe()``, ``"both"`` with ``start="full"`` is
        ``pr() pe()`` and with ``start="empty"`` ``pr() pe() forward``.
    test : {"wald", "lr"}, default "wald"
        Test behind the p-values when ``family`` is not ``"ols"``: the Wald
        test of the term in the fitted model, or the likelihood-ratio test
        against the model without it (Stata's ``lr``).
    fit_options : dict, optional
        Arguments passed on to the estimator when ``family`` is not
        ``"ols"``: ``{"weights": "w"}``, ``{"vce": "robust"}``,
        ``{"cluster": "firm"}``, ``{"exposure": "pop"}``.

    Returns
    -------
    SelectionResult
        ``history`` has one row per move with the ``action``, the
        ``variable`` moved, the criterion, ``r_squared``, ``rss`` and the
        ``variables`` in the model after the move. With another ``family``
        than ``"ols"``: the ``p_value`` behind the move, ``log_likelihood``,
        ``aic``, ``bic`` and ``variables``; ``final_model`` then has the
        log-likelihood, McFadden's pseudo R-squared, ``aic``, ``bic``,
        ``n`` and ``k``, and the fitted result itself is in ``.fit``.

    Notes
    -----
    Standard errors and p-values of the selected model ignore the search
    and are too small; confirm a selected model on other data.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> res = sp.stepwise(
    ...     df, y="log_wage",
    ...     x=["female", "education", "experience", "tenure", "union"],
    ...     method="both", criterion="bic", verbose=False)
    >>> "education" in res.selected
    True
    >>> bool(set(res.selected).isdisjoint(res.dropped))
    True
    >>> logit = sp.stepwise(
    ...     df.assign(high=(df["log_wage"] > df["log_wage"].median()).astype(int)),
    ...     y="high", x=["female", "education", "experience"], family="logit",
    ...     method="backward", criterion="pvalue", alpha_out=0.2, verbose=False)
    >>> "education" in logit.selected
    True
    """
    if family != "ols":
        from ._stepwise_glm import stepwise_glm

        glm_result: SelectionResult = stepwise_glm(
            data,
            y,
            x,
            family=family,
            method=method,
            criterion=criterion,
            alpha_in=alpha_in,
            alpha_out=alpha_out,
            start=start,
            path=path,
            test=test,
            fit_options=fit_options,
            verbose=verbose,
        )
        return glm_result
    if test != "wald" or fit_options:
        raise MethodIncompatibility(
            "stepwise: test= and fit_options= are for family='logit', 'probit', "
            "'cloglog', 'poisson' or 'nbreg'.",
            recovery_hint="Drop them, or set family=.",
        )
    if any(not isinstance(v, str) for v in ([x] if isinstance(x, str) else x)):
        raise MethodIncompatibility(
            "stepwise: groups of columns are available with family='logit', "
            "'probit', 'cloglog', 'poisson' or 'nbreg' only.",
            recovery_hint="List the columns one by one.",
        )
    check_columns(
        data,
        {"y": y, "x": x if isinstance(x, str) else list(x)},
        function="stepwise",
    )
    df = data.dropna(subset=[y] + list(x)).reset_index(drop=True)
    y_vec = df[y].values.astype(float)
    candidates = list(x)

    # Validate
    if len(candidates) == 0:
        raise ValueError("x must contain at least one variable name.")
    if method not in ("forward", "backward", "both"):
        # an unknown method used to stop at the starting model silently
        raise MethodIncompatibility(
            f"stepwise: method must be 'forward', 'backward' or 'both', got "
            f"{method!r}.",
            recovery_hint="Pass one of the three methods (lower case).",
        )
    if criterion not in ("aic", "bic", "adjr2", "pvalue", "cp"):
        raise MethodIncompatibility(
            f"stepwise: criterion must be 'aic', 'bic', 'adjr2', 'pvalue' or "
            f"'cp', got {criterion!r}.",
            recovery_hint="Pass one of the five criteria (lower case).",
        )
    if path and method == "both":
        raise MethodIncompatibility(
            "stepwise: path=True follows one direction; method='both' can "
            "add and drop.",
            recovery_hint="Use method='forward' or 'backward' with path=True.",
        )

    def _eval_model(cols: List[str]) -> Optional[Dict[str, Any]]:
        if not cols:
            # intercept-only
            X = np.ones((len(y_vec), 1))
        else:
            X = _build_X(df, cols, add_intercept=True)
        return _model_stats(X, y_vec)

    # Mallows' Cp: the error variance of the model on every candidate
    sigma2_full = float("nan")
    full_stats = _eval_model(candidates) if criterion == "cp" or path else None
    if full_stats is not None:
        sigma2_full = full_stats["rss"] / (full_stats["n"] - full_stats["k"])
    if criterion == "cp" and not (np.isfinite(sigma2_full) and sigma2_full > 0):
        raise MethodIncompatibility(
            f"stepwise: criterion='cp' needs the model on all {len(candidates)} "
            f"candidates to leave residual degrees of freedom ({len(y_vec)} "
            "rows) and a positive residual variance.",
            recovery_hint="Use criterion='bic' or 'aic', or fewer candidates.",
        )

    def _cp(st: Dict[str, Any]) -> float:
        return float(st["rss"] / sigma2_full - st["n"] + 2 * st["k"])

    # Choose comparator
    if criterion in ("aic", "bic", "cp"):
        # lower is better
        def is_better(new: float, old: float) -> bool:
            return new < old

        worse_init = np.inf
    elif criterion == "adjr2":
        # higher is better
        def is_better(new: float, old: float) -> bool:
            return new > old

        worse_init = -np.inf
    else:  # pvalue: moves are chosen by _pvalue_move; BIC is only logged

        def is_better(new: float, old: float) -> bool:
            return new < old

        worse_init = np.inf

    def _criterion_value(st: Optional[Dict[str, Any]]) -> float:
        if st is None:
            return float(worse_init)
        if criterion == "adjr2":
            return float(st["adj_r_squared"])
        elif criterion == "pvalue":
            return float(st["bic"])  # logged in the history only
        elif criterion == "cp":
            return _cp(st)
        return float(st[criterion])

    # Initialise
    if start is None:
        start = "full" if method == "backward" else "empty"
    if start not in ("empty", "full"):
        raise MethodIncompatibility(
            f"stepwise: start={start!r} is not 'empty' or 'full'.",
            diagnostics={"start": start},
        )
    if (method, start) in (("forward", "full"), ("backward", "empty")):
        raise MethodIncompatibility(
            f"stepwise: method={method!r} cannot move from the {start} model.",
            recovery_hint="Use method='both' to start from either end.",
            diagnostics={"method": method, "start": start},
        )
    included = list(candidates) if start == "full" else []

    history_rows: List[Dict[str, Any]] = []
    step = 0

    def _log_step(
        step_num: int,
        action: str,
        var: str,
        st: Optional[Dict[str, Any]],
    ) -> None:
        crit_val = _criterion_value(st)
        r2 = st["r_squared"] if st else 0.0
        row = {
            "step": step_num,
            "action": action,
            "variable": var,
            criterion: crit_val,
            "r_squared": r2,
            "rss": st["rss"] if st else float("nan"),
            "variables": list(included),
        }
        history_rows.append(row)
        if verbose:
            sign = "+" if action == "add" else "-"
            print(
                f"Step {step_num}: {sign} {var:20s} "
                f"{criterion.upper()} = {crit_val:.1f}   "
                f"R² = {r2:.3f}"
            )

    current_stats = _eval_model(included)
    current_crit = _criterion_value(current_stats)

    def _pvalue_move() -> Tuple[Optional[str], Optional[str]]:
        """Drop the least significant term while its p-value is at least
        ``alpha_out``, otherwise add the most significant candidate while its
        p-value is below ``alpha_in`` (the rules of Stata ``stepwise, pr()
        pe()``; ``tests/test_selection_scan_oct2026.py`` checks one design
        against Stata 18 in all four modes).

        Until 2026-10-27 a move also had to lower the BIC, so at large n the
        entry threshold was far below ``alpha_in`` (about 0.006 at n = 2000).
        """
        if method in ("backward", "both") and included and current_stats:
            pv = current_stats["pvalues"][1 : 1 + len(included)]
            j = int(np.argmax(pv))
            if pv[j] >= alpha_out:
                return "remove", included[j]
        if method in ("forward", "both"):
            best, best_p = None, alpha_in
            for var in candidates:
                if var in included:
                    continue
                st = _eval_model(included + [var])
                if st is None:
                    continue
                p_new = float(st["pvalues"][len(included) + 1])
                if p_new < best_p:
                    best, best_p = var, p_new
            if best is not None:
                return "add", best
        return None, None

    # only a search that both adds and drops can cycle: forward selection
    # never consults alpha_out, backward elimination never alpha_in
    if criterion == "pvalue" and method == "both" and alpha_in > alpha_out:
        raise MethodIncompatibility(
            f"stepwise: alpha_in={alpha_in} exceeds alpha_out={alpha_out}; a "
            "term could enter and leave in turn forever.",
            recovery_hint="Use alpha_in <= alpha_out (Stata requires pe < pr), "
            "or method='forward' / 'backward', which use one threshold only.",
        )

    improved = True
    # Information criteria improve at every move, so they cannot cycle; the
    # p-value rules can (a term entering at p < alpha_in can push another
    # out), so they get a step budget.
    max_steps = 4 * len(candidates) + 10 if criterion == "pvalue" else np.inf
    while improved and step < max_steps:
        improved = False
        best_crit = current_crit
        best_action: Optional[str] = None
        best_var: Optional[str] = None

        if criterion == "pvalue":
            best_action, best_var = _pvalue_move()

        # --- Try adding ---
        if criterion != "pvalue" and method in ("forward", "both"):
            remaining = [v for v in candidates if v not in included]
            for var in remaining:
                trial = included + [var]
                st = _eval_model(trial)
                if st is None:
                    continue

                cval = _criterion_value(st)
                if is_better(cval, best_crit):
                    best_crit = cval
                    best_action = "add"
                    best_var = var

        # --- Try removing ---
        if criterion != "pvalue" and method in ("backward", "both") and included:
            for var in list(included):
                trial = [v for v in included if v != var]
                st = _eval_model(trial)
                if st is None:
                    continue

                cval = _criterion_value(st)
                if is_better(cval, best_crit):
                    best_crit = cval
                    best_action = "remove"
                    best_var = var

        if best_var is not None and best_action is not None:
            step += 1
            if best_action == "add":
                included.append(best_var)
            else:
                included.remove(best_var)
            current_stats = _eval_model(included)
            current_crit = _criterion_value(current_stats)
            _log_step(step, best_action, best_var, current_stats)
            improved = True

    if improved:
        warnings.warn(
            f"stepwise: stopped after {step} steps without settling; the "
            "search keeps adding and dropping the same terms.",
            RuntimeWarning,
            stacklevel=2,
        )
    if verbose:
        print(f"Step {step + 1}: No improvement possible. Stopping.\n")
        print(f"Selected: {', '.join(included) if included else '(none)'}")
        dropped = [v for v in candidates if v not in included]
        print(f"Dropped:  {', '.join(dropped) if dropped else '(none)'}")

    # Final stats
    final_stats = _eval_model(included)
    if final_stats is None:
        raise MethodIncompatibility("Final stepwise model is not estimable.")
    fm = {
        "n": final_stats["n"],
        "k": final_stats["k"],
        "r_squared": final_stats["r_squared"],
        "adj_r_squared": final_stats["adj_r_squared"],
        "aic": final_stats["aic"],
        "bic": final_stats["bic"],
    }
    if criterion == "cp":
        fm["cp"] = _cp(final_stats)

    path_table = None
    if path:
        from ._stepwise_path import greedy_path

        path_table = greedy_path(candidates, method, _eval_model, sigma2_full)

    # Coefficients
    names = ["_cons"] + included
    coefs = dict(zip(names, final_stats["beta"]))

    dropped = [v for v in candidates if v not in included]
    _result = SelectionResult(
        selected=included,
        dropped=dropped,
        history=pd.DataFrame(history_rows),
        final_model=fm,
        method=method,
        coefficients=coefs,
        path=path_table,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.selection.stepwise",
            params={
                "y": y,
                "x": list(x),
                "method": method,
                "criterion": criterion,
                "alpha_in": alpha_in,
                "alpha_out": alpha_out,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ---------------------------------------------------------------------------
# LASSO via coordinate descent
# ---------------------------------------------------------------------------


def _lambda_max(X: np.ndarray, y: np.ndarray) -> float:
    """Smallest lambda for which all coefficients are zero."""
    n = X.shape[0]
    return float(np.max(np.abs(X.T @ y)) / n)


def _lambda_grid(
    X: np.ndarray,
    y: np.ndarray,
    n_lambda: int = 100,
    eps: float = 1e-3,
) -> np.ndarray:
    """Log-spaced lambda grid from lambda_max to eps * lambda_max."""
    lam_max = _lambda_max(X, y)
    return np.logspace(np.log10(lam_max), np.log10(eps * lam_max), n_lambda)


def _lasso_path(
    X: np.ndarray,
    y: np.ndarray,
    lambdas: np.ndarray,
    max_iter: int = 100_000,
    tol: float = 1e-10,
) -> np.ndarray:
    """The LASSO regularisation path,
    ``min (1/2n)||y - X b||^2 + lam ||b||_1`` at every ``lam``.

    Coordinate descent warm started along the path finds the support and
    the coefficients on it are solved for exactly (``_lasso_cd``).

    Returns
    -------
    coef_matrix : (n_lambda, p) array
    """
    from ._lasso_cd import lasso_path

    path, short = lasso_path(
        np.ascontiguousarray(X, dtype=float),
        np.ascontiguousarray(y, dtype=float),
        np.ascontiguousarray(lambdas, dtype=float),
        int(max_iter),
        float(tol),
    )
    if short:
        warnings.warn(
            f"lasso_select: coordinate descent used all max_iter={max_iter} "
            f"sweeps at {short} of {len(lambdas)} penalties without reaching "
            f"tol={tol:g}. Raise max_iter or tol.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return np.asarray(path)


def _kfold_indices(
    n: int,
    k: int,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generate K-fold train/test index splits."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: n % k] += 1
    current = 0
    for fold_size in fold_sizes:
        test_idx = indices[current : current + fold_size]
        train_idx = np.setdiff1d(indices, test_idx)
        yield train_idx, test_idx
        current += fold_size


def lasso_select(
    data: pd.DataFrame,
    y: str,
    x: list[str],
    method: Literal["cv", "bic", "aic", "aicc"] = "cv",
    n_folds: int = 10,
    n_lambda: int = 100,
    eps: float = 1e-3,
    max_iter: int = 100_000,
    tol: float = 1e-10,
    verbose: bool = True,
    seed: int = 42,
) -> SelectionResult:
    """LASSO-based variable selection.

    Solves  min (1/2n)||y - Xβ||² + λ||β||₁  via coordinate descent.
    Selects λ by K-fold cross-validation, BIC, AIC, or the corrected AIC.

    With ``method="cv"`` every training fold is centred and scaled on its
    own rows and the error is pooled over observations. On the same folds
    and penalties this is the cross-validated error of ``sp.glmnet``
    (``lasso_path["cv_mse"]``). In a small sample that error curve can be
    nearly flat, and the selected λ then changes with the fold assignment;
    compare a few values of ``seed`` before reading much into the list of
    selected variables. ``sp.glmnet`` also reports ``lambda.1se``.

    Parameters
    ----------
    data : DataFrame
    y : str
        Dependent variable column.
    x : list[str]
        Candidate independent variables.
    method : {"cv", "bic", "aic", "aicc"}
        How to choose the regularisation parameter λ. ``"aicc"`` is the
        small-sample corrected AIC [@hurvich1989regression],
        ``n log(RSS / n) + 2 d n / (n - d - 1)`` with ``d`` the number of
        non-zero coefficients plus one for the intercept, as R ``gamlr``
        reports it. Prefer it to ``"aic"`` when the candidates are many
        relative to the rows: AIC then overfits.
    n_folds : int
        Number of cross-validation folds (only for ``method="cv"``).
    n_lambda : int
        Number of λ values in the grid.
    eps : float
        Ratio of lambda_min / lambda_max.
    max_iter : int
        Maximum coordinate descent iterations per λ.
    tol : float
        Coordinate descent finds which coefficients are non-zero and these
        are then solved for exactly. Where that is not possible (collinear
        candidates), the descent runs until no coefficient, per standard
        deviation of its regressor, moves by more than ``tol`` standard
        deviations of ``y`` in a sweep.
    verbose : bool
        Print progress.
    seed : int
        Random seed for CV fold assignment.

    Returns
    -------
    SelectionResult

    Notes
    -----
    .. versionchanged:: 1.61.0
        Coefficients are solved for on the selected support. Before, the
        descent stopped once no coefficient moved by ``1e-6`` in the units
        of ``y``, with more candidates than rows up to 3e-4 from the
        solution (R ``glmnet`` run to convergence). ``tol`` is now relative
        to the scale of ``y``, and a path that does not converge warns.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> res = sp.lasso_select(
    ...     df, y="log_wage",
    ...     x=["female", "education", "experience", "tenure", "union"],
    ...     method="bic", verbose=False)
    >>> res.method
    'lasso_bic'
    >>> bool(res.lasso_path["lambda_best"] > 0)
    True

    References
    ----------
    [@tibshirani1996regression], [@hurvich1989regression]
    """
    check_columns(
        data,
        {"y": y, "x": x if isinstance(x, str) else list(x)},
        function="lasso_select",
    )
    df = data.dropna(subset=[y] + list(x)).reset_index(drop=True)
    y_raw = df[y].values.astype(float)
    X_raw = df[x].values.astype(float)
    n, p = X_raw.shape
    var_names = list(x)

    if p == 0:
        raise ValueError("x must contain at least one variable name.")
    if method not in ("cv", "bic", "aic", "aicc"):
        # anything else used to fall through to the AIC branch
        raise MethodIncompatibility(
            "lasso_select: method must be 'cv', 'bic', 'aic' or 'aicc', got "
            f"{method!r}.",
            recovery_hint="Pass method='cv', 'bic', 'aic' or 'aicc' (lower case).",
        )

    # Standardise X and centre y
    X_mean = X_raw.mean(axis=0)
    X_std = X_raw.std(axis=0, ddof=0)
    X_std[X_std == 0] = 1.0  # avoid division by zero for constant columns
    X_sc = (X_raw - X_mean) / X_std
    y_mean = y_raw.mean()
    y_c = y_raw - y_mean

    lambdas = _lambda_grid(X_sc, y_c, n_lambda, eps)

    # Compute full path (needed for plot regardless of method)
    coef_matrix = _lasso_path(X_sc, y_c, lambdas, max_iter, tol)

    # Select best lambda
    if method == "cv":
        # K-fold CV. Each training fold is centred and scaled on its own
        # rows and predicts the held-out rows with its own intercept, so
        # nothing about the held-out fold enters its fit. The error is
        # pooled over observations (the fold-size-weighted mean of the
        # fold errors), as in cv.glmnet.
        sse_cv = np.zeros(n_lambda)
        for train_idx, test_idx in _kfold_indices(n, n_folds, seed):
            mu_tr = X_raw[train_idx].mean(axis=0)
            sd_tr = X_raw[train_idx].std(axis=0, ddof=0)
            sd_tr[sd_tr == 0] = 1.0
            ybar_tr = y_raw[train_idx].mean()
            fold_coefs = _lasso_path(
                (X_raw[train_idx] - mu_tr) / sd_tr,
                y_raw[train_idx] - ybar_tr,
                lambdas,
                max_iter,
                tol,
            )
            preds = ((X_raw[test_idx] - mu_tr) / sd_tr) @ fold_coefs.T + ybar_tr
            sse_cv += np.sum((preds - y_raw[test_idx][:, None]) ** 2, axis=0)
        mse_cv = sse_cv / n
        best_idx = int(np.argmin(mse_cv))
    else:
        # Information criterion
        scores = np.zeros(n_lambda)
        for i in range(n_lambda):
            resid = y_c - X_sc @ coef_matrix[i]
            rss = float(resid @ resid)
            k_nonzero = int(np.sum(np.abs(coef_matrix[i]) > 1e-10))
            if method == "bic":
                scores[i] = n * np.log(rss / n + 1e-300) + k_nonzero * np.log(n)
            elif method == "aicc":
                d = k_nonzero + 1.0
                room = n - d - 1.0  # no criterion without degrees of freedom
                scores[i] = (
                    n * np.log(rss / n + 1e-300) + 2.0 * d * n / room
                    if room > 0
                    else np.inf
                )
            else:  # aic
                scores[i] = n * np.log(rss / n + 1e-300) + 2 * k_nonzero
        best_idx = int(np.argmin(scores))

    best_lambda = float(lambdas[best_idx])
    best_beta_sc = coef_matrix[best_idx]

    # Un-standardise coefficients
    beta_orig = best_beta_sc / X_std
    intercept = y_mean - float(X_mean @ beta_orig)

    # Identify selected variables
    nonzero_mask = np.abs(best_beta_sc) > 1e-10
    selected = [var_names[j] for j in range(p) if nonzero_mask[j]]
    dropped = [var_names[j] for j in range(p) if not nonzero_mask[j]]

    # Final model stats (OLS on selected variables for clean stats)
    if selected:
        X_final = _build_X(df, selected, add_intercept=True)
        final_st = _model_stats(X_final, y_raw)
    else:
        # intercept-only
        X_final = np.ones((n, 1))
        final_st = _model_stats(X_final, y_raw)
    if final_st is None:
        raise MethodIncompatibility("Final LASSO-selected model is not estimable.")

    fm = {
        "n": final_st["n"],
        "k": final_st["k"],
        "r_squared": final_st["r_squared"],
        "adj_r_squared": final_st["adj_r_squared"],
        "aic": final_st["aic"],
        "bic": final_st["bic"],
        "lambda": best_lambda,
    }

    # Coefficients dict
    coefs = {"_cons": intercept}
    for j in range(p):
        if nonzero_mask[j]:
            coefs[var_names[j]] = float(beta_orig[j])

    # Build path dict for plotting (un-standardise)
    path_dict: Dict[str, List[float]] = {}
    for j in range(p):
        path_dict[var_names[j]] = (coef_matrix[:, j] / X_std[j]).tolist()

    # History: one row per lambda showing selected count & criterion
    history_rows: List[Dict[str, Any]] = []
    for i, lam in enumerate(lambdas):
        k_nonzero = int(np.sum(np.abs(coef_matrix[i]) > 1e-10))
        resid = y_c - X_sc @ coef_matrix[i]
        rss = float(resid @ resid)
        history_rows.append(
            {
                "step": i + 1,
                "lambda": lam,
                "n_selected": k_nonzero,
                "rss": rss,
            }
        )

    if verbose:
        print(f"LASSO ({method.upper()}): lambda = {best_lambda:.6f}")
        print(
            f"  Selected ({len(selected)}): "
            f"{', '.join(selected) if selected else '(none)'}"
        )
        print(
            f"  Dropped  ({len(dropped)}): "
            f"{', '.join(dropped) if dropped else '(none)'}"
        )

    _result = SelectionResult(
        selected=selected,
        dropped=dropped,
        history=pd.DataFrame(history_rows),
        final_model=fm,
        method=f"lasso_{method}",
        coefficients=coefs,
        lasso_path={
            "lambdas": lambdas,
            "coef_paths": path_dict,
            "lambda_best": best_lambda,
            "cv_mse": mse_cv if method == "cv" else None,
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.selection.lasso_select",
            params={
                "y": y,
                "x": list(x),
                "method": method,
                "n_folds": n_folds,
                "n_lambda": n_lambda,
                "eps": eps,
                "max_iter": max_iter,
                "tol": tol,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
