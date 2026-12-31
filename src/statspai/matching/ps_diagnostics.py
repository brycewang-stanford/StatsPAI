"""
Propensity score diagnostics for matching and IPW analyses.

Comprehensive toolkit for assessing overlap, balance, and propensity score
quality — the essential diagnostics that existing Python packages handle poorly.

Functions
---------
propensity_score : Estimate propensity scores via logit, probit, or GBM.
overlap_plot     : Mirrored density plot of PS distributions by treatment.
trimming         : Crump et al. (2009) optimal PS trimming.
love_plot        : Dot plot of standardized mean differences (before/after).
ps_balance       : Comprehensive balance table with SMD, KS, variance ratios.

Classes
-------
PSBalanceResult  : Container for balance diagnostics with summary/plot methods.
BalanceDiagnosticsResult : Unified raw/weighted balance diagnostics.

References
----------
Crump, R.K., Hotz, V.J., Imbens, G.W. and Mitnik, O.A. (2009).
    "Dealing with limited overlap in estimation of average treatment effects."
    Biometrika, 96(1), 187-199.
Rosenbaum, P.R. and Rubin, D.B. (1983). Biometrika, 70(1), 41-55.
Austin, P.C. (2011). Multivariate Behavioral Research, 46(3), 399-424. [@crump2009dealing]
"""

import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import MethodIncompatibility
from ._binary_fit import fit_binary_index

# ======================================================================
# Propensity score estimation
# ======================================================================


@accepts_aliases(treat="treatment")
@_expands_categorical("covariates")
def propensity_score(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    method: str = "logit",
    trimming: Optional[str] = None,
) -> pd.Series:
    """Estimate propensity scores P(D=1|X).

    Parameters
    ----------
    data : DataFrame
        Input data.
    treatment : str
        Name of binary treatment column (0/1).
    covariates : list of str
        Covariate column names.
    method : {'logit', 'probit', 'gbm'}
        Estimation method.  ``'logit'`` and ``'probit'`` are maximum
        likelihood fits by Newton's method, the fit the matching
        estimators use.  ``'gbm'`` tries sklearn
        GradientBoostingClassifier, falling back to logit with interactions.
    trimming : {None, 'crump'}
        If ``'crump'``, apply Crump et al. (2009) trimming after estimation.
        Trimmed observations receive ``NaN`` scores.

    Returns
    -------
    pd.Series
        Propensity scores indexed like *data*. A row with a missing
        treatment or covariate value is left out of the fit and has a
        ``NaN`` score (with a warning that says how many).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> ps = sp.propensity_score(df, treatment='union',
    ...                          covariates=['education', 'experience',
    ...                                      'tenure'])
    >>> round(float(ps.mean()), 3)  # matches the union share of 0.177
    0.177

    GBM scores with Crump trimming — poorly overlapping observations
    receive ``NaN``:

    >>> ps_trim = sp.propensity_score(df, treatment='union',
    ...                               covariates=['education', 'experience',
    ...                                           'tenure'],
    ...                               method='gbm', trimming='crump')

    Typical diagnostics flow afterwards: pass the scores (or derived IPW
    weights) to :func:`sp.overlap_plot`, :func:`sp.ps_balance`, or
    :func:`sp.balance_diagnostics`.
    """
    if trimming not in (None, "crump"):
        # Any other word used to return the untrimmed scores.
        raise MethodIncompatibility(
            f"propensity_score: trimming must be None or 'crump', got {trimming!r}.",
            recovery_hint="Use trimming='crump', or sp.trimming(method='sturmer') "
            "for the fixed [0.1, 0.9] interval.",
        )
    check_columns(
        data,
        {"treatment": treatment, "covariates": list(covariates)},
        function="sp.propensity_score",
    )
    D_all = data[treatment].values.astype(float)
    X_all = data[covariates].values.astype(float)
    # One missing value would enter the fit and turn every score into NaN;
    # the model is fitted on the complete rows and only the others are NaN.
    complete = np.isfinite(D_all) & np.all(np.isfinite(X_all), axis=1)
    if not complete.all():
        warnings.warn(
            f"propensity_score: {int((~complete).sum())} of {len(D_all)} rows "
            "have a missing treatment or covariate value; they are left out "
            "of the fit and their score is NaN.",
            UserWarning,
            stacklevel=2,
        )
        D, X = D_all[complete], X_all[complete]
    else:
        D, X = D_all, X_all

    if method == "logit":
        fitted = _logit_fit(X, D)
    elif method == "probit":
        fitted = _probit_mle(X, D)
    elif method == "gbm":
        fitted = _gbm_ps(X, D)
    else:
        raise ValueError(f"method must be 'logit', 'probit', or 'gbm', got '{method}'")

    # Clip to avoid exact 0/1
    ps = np.full(len(D_all), np.nan)
    ps[complete] = np.clip(fitted, 1e-8, 1 - 1e-8)
    ps_series = pd.Series(ps, index=data.index, name="propensity_score")

    if trimming == "crump":
        alpha = _crump_alpha(ps)
        mask = (ps < alpha) | (ps > 1 - alpha)
        ps_series[mask] = np.nan

    return ps_series


def _logit_fit(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Logit scores from the shared fit of :mod:`._binary_fit`.

    The Newton steps used to be solved here on the columns as given. With
    a repeated or otherwise redundant covariate that system is singular,
    ``numpy.linalg.solve`` answers anyway, and the scores were wrong by up
    to 0.8. The shared fit works on the standardised design and leaves a
    redundant covariate out (coefficient zero), so the scores are those of
    the model without it.
    """
    beta = fit_binary_index(X, D, "logit")["beta"]
    eta = np.column_stack([np.ones(len(D)), X]) @ beta
    return np.asarray(expit(eta), dtype=float)


def _probit_mle(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Probit scores from the shared fit of :mod:`._binary_fit`.

    Through 1.42.1 this ran BFGS on the likelihood with scipy's default
    gradient tolerance (1e-5), which stopped short of the maximum: on the
    parity fixture the scores were 6e-8 (relative) from R
    ``glm(family = binomial("probit"))``, and the Crump cutoff computed
    from them moved with them. The shared Newton fit is the one the logit
    branch and the matching estimators use, and it drops a redundant
    covariate instead of returning scores of an unidentified model.
    """
    beta = fit_binary_index(X, D, "probit")["beta"]
    eta = np.column_stack([np.ones(len(D)), X]) @ beta
    return np.asarray(stats.norm.cdf(eta), dtype=float)


def _gbm_ps(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """GBM propensity scores via sklearn, fallback to logit + interactions."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier

        from ..core._unit_learners import tree_units

        gbm = tree_units(
            GradientBoostingClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42,
            )
        )
        gbm.fit(X, D)
        return np.asarray(gbm.predict_proba(X)[:, 1], dtype=float)
    except ImportError:
        import warnings

        warnings.warn(
            "sklearn not available for GBM; falling back to logit with "
            "pairwise interactions.",
            stacklevel=3,
        )
        # Build interaction terms
        from itertools import combinations

        interactions = []
        for i, j in combinations(range(X.shape[1]), 2):
            interactions.append(X[:, i] * X[:, j])
        if interactions:
            X_aug = np.column_stack([X] + interactions)
        else:
            X_aug = X
        return _logit_fit(X_aug, D)


# ======================================================================
# Crump et al. (2009) trimming
# ======================================================================


def _crump_alpha(ps: np.ndarray) -> float:
    """Optimal trimming threshold of Crump, Hotz, Imbens and Mitnik (2009).

    With ``g = 1 / (e (1 - e))``, the rule keeps ``g <= gamma`` with
    ``gamma`` chosen to minimise the variance bound of the ATE on the kept
    subpopulation, which under homoskedasticity is proportional to

        V(gamma) = E[g 1{g <= gamma}] / P(g <= gamma)^2.

    The first-order condition is ``gamma = 2 E[g | g <= gamma]``, and the
    propensity score cutoff is ``alpha = 1/2 - sqrt(1/4 - 1/gamma)``, i.e.
    ``alpha (1 - alpha) = 1 / gamma``. No trimming (``alpha = 0``) when
    ``max g <= 2 E[g]`` [@crump2009dealing].

    The sample version of ``2 E[g | g <= gamma] - gamma`` is piecewise
    linear in ``gamma`` and jumps up at each observed ``g``. Between two
    consecutive order statistics the conditional mean is constant, so each
    root is found exactly: ``2 * mean(g[:k])`` is a root when it lies in
    ``[g[k-1], g[k])``. The equation can have several roots. Each root
    keeps the ``k`` smallest ``g`` and the sample objective there is
    ``sum(g[:k]) / k^2`` (times ``n``); the root with the smallest sample
    objective is returned, and the smallest such root on a tie.
    """
    ps_clean = ps[np.isfinite(ps)]
    ps_clean = ps_clean[(ps_clean > 0) & (ps_clean < 1)]
    if ps_clean.size < 2:
        return 0.0
    g = np.sort(1.0 / (ps_clean * (1.0 - ps_clean)))
    if g[-1] <= 2.0 * g.mean():
        return 0.0
    k_all = np.arange(1, g.size + 1)
    csum = np.cumsum(g)
    running = 2.0 * csum / k_all
    # Root in [g[k-1], g[k]) for k = 1..n-1 (1-based). The last segment
    # [g[n-1], inf) has none because 2 mean(g) < max g here. At least one
    # root exists: the function starts at g[0] > 0, ends below zero and
    # only jumps upwards, so it crosses zero inside some segment.
    idx = np.nonzero((g[:-1] <= running[:-1]) & (running[:-1] < g[1:]))[0]
    objective = csum[idx] / k_all[idx] ** 2
    # the smallest root whose objective is the minimum up to rounding
    pick = idx[np.nonzero(objective <= objective.min() * (1.0 + 1e-12))[0][0]]
    gamma = float(running[pick])
    gamma = max(gamma, 4.0)
    return float(0.5 - np.sqrt(0.25 - 1.0 / gamma))


@accepts_aliases(treat="treatment")
@_expands_categorical("covariates")
def trimming(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    method: str = "crump",
    ps: Optional[pd.Series] = None,
    ps_method: str = "logit",
) -> pd.DataFrame:
    """Trim sample to optimal overlap region.

    Parameters
    ----------
    data : DataFrame
        Input data.
    treatment : str
        Binary treatment column.
    covariates : list of str
        Covariates for PS estimation (if *ps* not supplied).
    method : {'crump', 'sturmer'}
        ``'crump'`` uses Crump et al. (2009) optimal rule.
        ``'sturmer'`` trims at the fixed [0.1, 0.9] interval.
    ps : Series, optional
        Pre-estimated propensity scores.  If None, estimated via *ps_method*.
    ps_method : str
        Method for PS estimation if *ps* is None.

    Returns
    -------
    DataFrame
        Trimmed data (rows with PS in the overlap region). Its ``attrs``
        record the rule: ``alpha`` (rows with ``alpha <= ps <= 1 - alpha``
        are kept; 0 when the Crump rule trims nothing), ``gamma`` (the
        cutoff on ``1 / (ps (1 - ps))``, equal to
        ``1 / (alpha (1 - alpha))`` and ``inf`` when ``alpha`` is 0),
        ``method``, ``n_kept`` and ``n_dropped`` (rows dropped, including
        rows without a finite score).

    Examples
    --------
    Strong selection on covariates creates limited overlap:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(2.0 * x1 - 2.0 * x2)))
    >>> d = rng.binomial(1, p)
    >>> df = pd.DataFrame({'d': d, 'x1': x1, 'x2': x2})

    Crump et al. (2009) optimal rule drops poor-overlap rows:

    >>> trimmed = sp.trimming(df, treatment='d',
    ...                       covariates=['x1', 'x2'])
    >>> (len(df), len(trimmed))
    (300, 192)
    >>> a = trimmed.attrs["alpha"]
    >>> bool(abs(trimmed.attrs["gamma"] * a * (1 - a) - 1) < 1e-12)
    True

    Fixed [0.1, 0.9] trimming keeps a narrower sample:

    >>> trimmed_s = sp.trimming(df, treatment='d',
    ...                         covariates=['x1', 'x2'],
    ...                         method='sturmer')
    >>> len(trimmed_s)
    180
    """
    if ps is None:
        ps = propensity_score(data, treatment, covariates, method=ps_method)

    ps_vals = ps.values

    if method == "crump":
        alpha = _crump_alpha(ps_vals[np.isfinite(ps_vals)])
    elif method == "sturmer":
        alpha = 0.1
    else:
        raise ValueError(f"method must be 'crump' or 'sturmer', got '{method}'")

    mask = (ps_vals >= alpha) & (ps_vals <= 1 - alpha) & np.isfinite(ps_vals)
    out = data.loc[mask].copy()
    out.attrs["alpha"] = float(alpha)
    out.attrs["gamma"] = float(1.0 / (alpha * (1.0 - alpha))) if alpha > 0 else np.inf
    out.attrs["method"] = method
    out.attrs["n_kept"] = int(mask.sum())
    out.attrs["n_dropped"] = int(len(mask) - mask.sum())
    return out


# ======================================================================
# Standardized mean difference & balance utilities
# ======================================================================


_DIVISORS = ("effective", "count", "total", "frequency")


def _check_divisor(variance_divisor: str, function: str) -> None:
    if variance_divisor not in _DIVISORS:
        raise MethodIncompatibility(
            f"{function}: variance_divisor must be one of {list(_DIVISORS)}; got "
            f"{variance_divisor!r}"
        )


def _group_variance(
    x: np.ndarray, w: Optional[np.ndarray], divisor: str = "effective"
) -> float:
    """Variance of ``x`` within one group, with or without weights.

    Unweighted it is the usual ``n - 1`` variance. Weighted it is

        sum(w (x - m_w)^2) / (sum(w) - sum(w^2) / sum(w)),

    the form Austin and Stuart (2015) give for weighted standardized
    differences [@austin2015moving]. It does not depend on the scale of the weights, equals
    the ``n - 1`` variance when all weights are equal, and equals the
    variance of the retained rows for 0/1 matching weights. ``cobalt`` and
    ``halfmoon`` use the same form for weighted variance ratios.

    ``divisor="count"`` is ``sum(w) (n - 1) / n`` (Stata ``aweight``) and
    ``"total"`` and ``"frequency"`` are ``sum(w) - 1`` for weights already on
    the scale wanted (the callers rescale them for ``"total"`` only).
    """
    if w is None:
        return float(np.var(x, ddof=1)) if len(x) > 1 else 0.0
    total = float(np.sum(w))
    if total <= 0:
        return float("nan")
    mean = float(np.sum(w * x) / total)
    ss = float(np.sum(w * (x - mean) ** 2))
    if divisor == "count":
        denom = total * (1.0 - 1.0 / len(x))
    elif divisor in ("total", "frequency"):
        denom = total - 1.0
    else:
        denom = total - float(np.sum(w**2)) / total
    if denom <= 0:
        return ss / total
    return ss / denom


def _check_sd_denom(sd_denom: str) -> None:
    if sd_denom not in ("weighted", "unweighted"):
        raise MethodIncompatibility(
            f"sd_denom must be 'weighted' or 'unweighted'; got {sd_denom!r}"
        )


def _smd(
    x_t: np.ndarray,
    x_c: np.ndarray,
    w_t: Optional[np.ndarray] = None,
    w_c: Optional[np.ndarray] = None,
    sd_denom: str = "weighted",
    divisor: str = "effective",
) -> float:
    """Standardized mean difference (Austin 2011; Austin and Stuart 2015).

    ``sd_denom='weighted'`` standardizes by the weighted group variances;
    ``'unweighted'`` keeps the unweighted ones under the weighted mean
    difference, as ``cobalt`` does, so a set of weights cannot improve the
    statistic by changing the spread.
    """
    mean_t = np.average(x_t, weights=w_t) if w_t is not None else np.mean(x_t)
    mean_c = np.average(x_c, weights=w_c) if w_c is not None else np.mean(x_c)
    if sd_denom == "unweighted":
        var_t, var_c = _group_variance(x_t, None), _group_variance(x_c, None)
    else:
        var_t = _group_variance(x_t, w_t, divisor)
        var_c = _group_variance(x_c, w_c, divisor)

    denom = np.sqrt((var_t + var_c) / 2.0)
    if not np.isfinite(denom) or not np.isfinite(mean_t - mean_c):
        # An undefined statistic is not a balanced one.
        return float("nan")
    # A covariate that is constant within both groups has a pooled standard
    # deviation of zero up to rounding (exactly 0, or 1e-16 of its size),
    # so "zero" is judged against the size of the means. Two equal
    # constants do not differ; two different ones separate the groups
    # completely, which is an infinite standardized difference, not 0.
    size = max(abs(float(mean_t)), abs(float(mean_c)))
    if denom <= 1e-12 * size:
        if abs(float(mean_t - mean_c)) <= 1e-12 * size:
            return 0.0
        return float(np.copysign(np.inf, mean_t - mean_c))
    return float((mean_t - mean_c) / denom)


def _balance_weights(w: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Validate balance weights; a missing weight means "not in the sample".

    Matched frames mark the rows that were not matched with a missing
    ``_weight`` (the ``psmatch2`` convention), so a missing weight is read
    as zero. Negative or infinite weights, and a treatment arm whose
    weights sum to zero, are errors: every weighted statistic would be
    undefined, and an undefined statistic must not be reported as balance.
    """
    w = np.asarray(w, dtype=float).copy()
    w[np.isnan(w)] = 0.0
    if np.isinf(w).any() or (w < 0).any():
        raise ValueError("Balance weights must be finite and non-negative.")
    for arm, label in ((1, "treated"), (0, "control")):
        if float(w[D == arm].sum()) <= 0:
            raise ValueError(
                f"The {label} group has no positive weight, so weighted "
                "balance is undefined."
            )
    return w


def _variance_ratio(
    x_t: np.ndarray,
    x_c: np.ndarray,
    w_t: Optional[np.ndarray] = None,
    w_c: Optional[np.ndarray] = None,
    divisor: str = "effective",
) -> float:
    """Variance ratio (treated / control)."""
    var_t = _group_variance(x_t, w_t, divisor)
    var_c = _group_variance(x_c, w_c, divisor)
    if var_c < 1e-12:
        return np.inf if var_t > 1e-12 else 1.0
    return float(var_t / var_c)


def _ks_stat(
    x_t: np.ndarray,
    x_c: np.ndarray,
    w_t: Optional[np.ndarray] = None,
    w_c: Optional[np.ndarray] = None,
) -> float:
    """Kolmogorov-Smirnov statistic (unweighted or weighted)."""
    if w_t is None and w_c is None:
        return float(stats.ks_2samp(x_t, x_c).statistic)

    # Weighted KS
    all_vals = np.sort(np.concatenate([x_t, x_c]))
    if w_t is None:
        w_t = np.ones(len(x_t))
    if w_c is None:
        w_c = np.ones(len(x_c))

    # Exact weighted ECDFs. An empirical CDF is a *step* function --
    # F(v) = sum(w_i * 1[x_i <= v]) / sum(w) -- so interpolating linearly
    # between the order statistics (as this did before v1.22) reports a
    # smaller maximum gap than actually exists. Measured on random samples
    # the interpolated statistic understated the true one by up to 0.066
    # absolute / 25.8% relative at n = 30, shrinking with n. It also made
    # the weighted branch less accurate than the unweighted one, which
    # delegates to the exact scipy.stats.ks_2samp.
    idx_t = np.argsort(x_t)
    idx_c = np.argsort(x_c)
    xs_t, ws_t = x_t[idx_t], w_t[idx_t]
    xs_c, ws_c = x_c[idx_c], w_c[idx_c]
    cum_t = np.concatenate([[0.0], np.cumsum(ws_t)])
    cum_c = np.concatenate([[0.0], np.cumsum(ws_c)])
    if cum_t[-1] <= 0 or cum_c[-1] <= 0:
        return float("nan")
    ecdf_t = cum_t[np.searchsorted(xs_t, all_vals, side="right")] / cum_t[-1]
    ecdf_c = cum_c[np.searchsorted(xs_c, all_vals, side="right")] / cum_c[-1]
    return float(np.max(np.abs(ecdf_t - ecdf_c)))


def _weighted_auc(
    s_t: np.ndarray,
    s_c: np.ndarray,
    w_t: np.ndarray,
    w_c: np.ndarray,
) -> float:
    """Weighted area under the ROC curve of the score ``s`` for treatment.

    The weighted Mann-Whitney statistic: over all (treated, control) pairs,
    the weight share ``w_i w_j`` of pairs in which the treated unit has the
    higher score, ties counting one half. This is the exact trapezoidal
    area under the weighted ROC curve; 0.5 means the weighted score
    distributions coincide. Sorting makes it ``O(n log n)``.
    """
    order = np.argsort(s_c, kind="mergesort")
    sc, wc = s_c[order], w_c[order]
    cum = np.concatenate([[0.0], np.cumsum(wc)])
    below = cum[np.searchsorted(sc, s_t, side="left")]
    upto = cum[np.searchsorted(sc, s_t, side="right")]
    tot_t, tot_c = float(w_t.sum()), float(cum[-1])
    if tot_t <= 0 or tot_c <= 0:
        raise MethodIncompatibility(
            "balance_diagnostics: the weights of one treatment group sum to "
            "zero, so the weighted AUC of the propensity score is undefined.",
            recovery_hint="Give every group some positive weight.",
        )
    return float(w_t @ (below + 0.5 * (upto - below)) / (tot_t * tot_c))


# ======================================================================
# PSBalanceResult
# ======================================================================


class PSBalanceResult(ResultProtocolMixin):
    """Container for propensity score balance diagnostics.

    Attributes
    ----------
    table : DataFrame
        Balance statistics per covariate: mean_treat, mean_control,
        smd_raw, smd_weighted, variance_ratio and ks_stat (both weighted),
        variance_ratio_raw (unweighted).
    ps : Series
        Estimated propensity scores.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.5 * x2 - 0.5)))
    >>> d = rng.binomial(1, p)
    >>> df = pd.DataFrame({'d': d, 'x1': x1, 'x2': x2})
    >>> bal = sp.ps_balance(df, treatment='d', covariates=['x1', 'x2'])
    >>> isinstance(bal, sp.PSBalanceResult)
    True
    >>> bal.table['smd_weighted'].round(2).tolist()
    [0.02, -0.06]
    """

    def __init__(self, table: pd.DataFrame, ps: pd.Series) -> None:
        self.table = table
        self.ps = ps

    def summary(self) -> str:
        """Formatted balance summary table."""
        lines = []
        lines.append("Propensity Score Balance Diagnostics")
        lines.append("=" * 70)
        lines.append("")

        fmt = table_to_string(self.table)
        lines.append(fmt)

        lines.append("")
        n_imbalanced_raw = (self.table["smd_raw"].abs() > 0.1).sum()
        n_imbalanced_wtd = (self.table["smd_weighted"].abs() > 0.1).sum()
        lines.append(
            f"Covariates with |SMD| > 0.1: {n_imbalanced_raw} (raw)"
            f" -> {n_imbalanced_wtd} (weighted)"
        )
        return "\n".join(lines)

    def love_plot(self, threshold: float = 0.1, **kwargs: Any) -> Tuple[Any, Any]:
        """Convenience method: calls ``love_plot()`` from balance data."""
        return _love_plot_from_table(self.table, threshold=threshold, **kwargs)

    def _repr_html_(self) -> str:
        """Rich HTML display for Jupyter notebooks."""
        html = "<h4>Propensity Score Balance Diagnostics</h4>"
        html += str(self.table.to_html(float_format="{:.4f}".format))
        n_raw = (self.table["smd_raw"].abs() > 0.1).sum()
        n_wtd = (self.table["smd_weighted"].abs() > 0.1).sum()
        html += (
            f"<p>Covariates with |SMD| &gt; 0.1: {n_raw} (raw) "
            f"&rarr; {n_wtd} (weighted)</p>"
        )
        return html

    def __repr__(self) -> str:
        return self.summary()


class BalanceDiagnosticsResult(ResultProtocolMixin):
    """Container for raw/weighted matching balance diagnostics.

    Returned by :func:`sp.balance_diagnostics`. Holds a per-covariate
    ``table`` (raw vs. weighted SMDs, variance ratios, KS stats) and a
    ``summary_stats`` dict (max/mean SMDs, imbalance counts, effective
    sample size, propensity overlap). Call ``.summary()`` for a report.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> bal = sp.balance_diagnostics(
    ...     df, treatment='union',
    ...     covariates=['education', 'experience', 'tenure'])
    >>> isinstance(bal, sp.BalanceDiagnosticsResult)
    True
    >>> bal.summary_stats['n_obs']
    3000
    """

    def __init__(
        self,
        table: pd.DataFrame,
        summary: Dict[str, Any],
        ps: Optional[pd.Series] = None,
        weights: Optional[pd.Series] = None,
    ) -> None:
        self.table = table
        self.summary_stats = summary
        self.ps = ps
        self.weights = weights

    def summary(self) -> str:
        lines = [
            "Balance Diagnostics",
            "=" * 70,
            self.table.to_string(float_format=lambda x: f"{x:.4f}"),
            "",
        ]
        s = self.summary_stats
        lines.append(
            "Max |SMD| raw -> weighted: "
            f"{s.get('max_abs_smd_raw', np.nan):.4f} -> "
            f"{s.get('max_abs_smd_weighted', np.nan):.4f}"
        )
        lines.append(
            "Covariates above threshold: "
            f"{s.get('n_imbalanced_raw', 0)} -> "
            f"{s.get('n_imbalanced_weighted', 0)}"
        )
        if "effective_sample_size" in s:
            lines.append(f"Effective sample size: {s['effective_sample_size']:.2f}")
        if "ps_auc_weighted" in s:
            lines.append(
                "Propensity-score AUC raw -> weighted: "
                f"{s['ps_auc_raw']:.4f} -> {s['ps_auc_weighted']:.4f}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table": self.table.to_dict(orient="index"),
            "summary": dict(self.summary_stats),
        }

    def __repr__(self) -> str:
        return self.summary()


def table_to_string(df: pd.DataFrame) -> str:
    """Format a DataFrame as an aligned text table."""
    return str(df.to_string(float_format=lambda x: f"{x:.4f}"))


# ======================================================================
# ps_balance — comprehensive balance table
# ======================================================================


@accepts_aliases(treat="treatment")
@_expands_categorical("covariates")
def ps_balance(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    weights: Optional[Union[np.ndarray, pd.Series]] = None,
    method: str = "logit",
    sd_denom: str = "weighted",
    variance_divisor: Literal["effective", "count", "total", "frequency"] = "effective",
) -> PSBalanceResult:
    """Compute comprehensive propensity score balance table.

    Parameters
    ----------
    data : DataFrame
        Input data.
    treatment : str
        Binary treatment column.
    covariates : list of str
        Covariate columns to assess balance for.
    weights : array-like, optional
        IPW or matching weights.  If None, inverse-PS weights are
        computed automatically from estimated propensity scores.
        A missing weight means the row is outside the weighted sample
        (unmatched rows of a matched frame) and counts as zero.
    method : str
        PS estimation method ('logit', 'probit', 'gbm').
    sd_denom : {'weighted', 'unweighted'}, default 'weighted'
        Standard deviation under the weighted mean difference.
        ``'weighted'`` uses the weighted variances of the two groups
        (Austin and Stuart 2015 [@austin2015moving]). ``'unweighted'``
        keeps the variances of the unweighted sample, the default of R
        ``cobalt``: the scale is then the same before and after weighting
        and weights cannot improve the statistic by inflating the spread.
    variance_divisor : {'effective', 'count', 'total', 'frequency'}
        What a weighted sum of squares is divided by. ``'effective'``:
        ``sum(w) - sum(w^2) / sum(w)``, as R ``cobalt``. ``'count'``:
        ``sum(w) (n_g - 1) / n_g`` with ``n_g`` the rows of the group, as
        Stata's ``[aweight]`` and ``covbal``. ``'total'``: ``sum(w) - 1`` after
        scaling the weights to add up to the sample size, as Stata's
        ``tebalance summarize`` after a weighting estimator (``teffects
        ipw``). ``'frequency'``: ``sum(w) - 1`` with the weights as they are,
        each the number of times a unit is used; Stata's ``tebalance
        summarize`` after a matching estimator (``teffects nnmatch`` or
        ``psmatch``). ``'effective'`` is the default. All agree for weights
        of one.

        .. versionadded:: 1.62.0

    Returns
    -------
    PSBalanceResult
        Object with ``.table``, ``.ps``, ``.summary()``, ``.love_plot()``.

    See Also
    --------
    tebalance : The weighted statistics in the convention of Stata
        ``tebalance summarize``, the overidentification test of balance, and
        treatments with more than two levels.
    matched_set_balance : Standardized differences averaged over matched sets.

    Examples
    --------
    Simulated data with confounded treatment assignment:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.5 * x2 - 0.5)))
    >>> d = rng.binomial(1, p)
    >>> df = pd.DataFrame({'d': d, 'x1': x1, 'x2': x2})

    Without ``weights``, ATE inverse-propensity weights are computed
    from the estimated propensity scores:

    >>> bal = sp.ps_balance(df, treatment='d', covariates=['x1', 'x2'])
    >>> bal.table['smd_raw'].round(2).tolist()
    [0.68, -0.45]
    >>> bal.table['smd_weighted'].round(2).tolist()
    [0.02, -0.06]
    >>> fig, ax = bal.love_plot()  # doctest: +SKIP
    """
    _check_sd_denom(sd_denom)
    _check_divisor(variance_divisor, "ps_balance")
    check_columns(
        data,
        {"treatment": treatment, "covariates": list(covariates)},
        function="sp.ps_balance",
    )
    # Rows with a missing treatment or covariate value are left out, as the
    # estimators leave them out: a matched frame carries the rows sp.match
    # dropped, and one NaN would make the covariate's statistics NaN.
    full_index = data.index
    complete = data[[treatment] + list(covariates)].notna().all(axis=1).to_numpy()
    if not complete.all():
        warnings.warn(
            f"ps_balance: {int((~complete).sum())} of {len(complete)} rows have "
            "a missing treatment or covariate value and are left out of the "
            "balance table.",
            UserWarning,
            stacklevel=2,
        )
        if weights is not None:
            weights = np.asarray(weights, dtype=float)[complete]
        data = data.loc[complete]
    D = data[treatment].values.astype(float)
    ps = propensity_score(data, treatment, covariates, method=method)
    ps_vals = ps.values

    # Compute IPW weights if not supplied
    if weights is not None:
        w = _balance_weights(np.asarray(weights, dtype=float), D)
    else:
        # ATE weights: 1/e for treated, 1/(1-e) for control
        w = np.where(D == 1, 1.0 / ps_vals, 1.0 / (1.0 - ps_vals))

    treat_mask = D == 1
    ctrl_mask = D == 0
    if variance_divisor == "total":
        w = w * len(w) / float(np.sum(w))

    rows = []
    for cov in covariates:
        x = data[cov].values.astype(float)
        x_t = x[treat_mask]
        x_c = x[ctrl_mask]
        w_t = w[treat_mask]
        w_c = w[ctrl_mask]

        mean_t = np.mean(x_t)
        mean_c = np.mean(x_c)
        smd_raw = _smd(x_t, x_c)
        smd_weighted = _smd(x_t, x_c, w_t, w_c, sd_denom, variance_divisor)
        vr_raw = _variance_ratio(x_t, x_c)
        vr = _variance_ratio(x_t, x_c, w_t, w_c, variance_divisor)
        ks = _ks_stat(x_t, x_c, w_t, w_c)

        rows.append(
            {
                "variable": cov,
                "mean_treat": mean_t,
                "mean_control": mean_c,
                "smd_raw": smd_raw,
                "smd_weighted": smd_weighted,
                "variance_ratio": vr,
                "ks_stat": ks,
                "variance_ratio_raw": vr_raw,
            }
        )

    table = pd.DataFrame(rows).set_index("variable")
    # Which standard deviation the two SMD columns divide by.
    table.attrs["smd_denominator"] = {
        "smd_raw": "pooled SD of the two arms, unweighted sample",
        "smd_weighted": (
            "pooled SD of the two arms, weighted sample"
            if sd_denom == "weighted"
            else "pooled SD of the two arms, unweighted sample"
        ),
    }
    if not complete.all():
        # by position: the labels may repeat
        scores = np.full(len(complete), np.nan)
        scores[complete] = ps_vals
        ps = pd.Series(scores, index=full_index, name=ps.name)
    return PSBalanceResult(table=table, ps=ps)


@accepts_aliases(treat="treatment")
def balance_diagnostics(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    weights: Optional[Union[np.ndarray, pd.Series, str]] = None,
    ps: Optional[Union[np.ndarray, pd.Series, str]] = None,
    method: str = "logit",
    threshold: float = 0.1,
    sd_denom: str = "weighted",
    variance_divisor: Literal["effective", "count", "total", "frequency"] = "effective",
) -> BalanceDiagnosticsResult:
    """Unified balance diagnostics for matching and weighting estimators.

    Parameters
    ----------
    data : DataFrame
        Analysis frame.
    treatment : str
        Binary treatment indicator.
    covariates : list of str
        Covariates to audit.
    weights : array-like or str, optional
        Observation weights after matching/weighting. If omitted, ATE
        inverse-propensity weights are computed from ``ps``.
    ps : array-like or str, optional
        Propensity scores. If omitted, estimated with ``method``.
    method : {'logit', 'probit', 'gbm'}, default 'logit'
        Propensity-score model when ``ps`` is not supplied.
    threshold : float, default 0.1
        Balance threshold for absolute standardized mean differences.
    sd_denom : {'weighted', 'unweighted'}, default 'weighted'
        Standard deviation under the weighted mean difference.
        ``'weighted'`` uses the weighted variances of the two groups
        (Austin and Stuart 2015 [@austin2015moving]). ``'unweighted'``
        keeps the variances of the unweighted sample, the default of R
        ``cobalt``: the scale is then the same before and after weighting
        and weights cannot improve the statistic by inflating the spread.
    variance_divisor : {'effective', 'count', 'total', 'frequency'}
        What a weighted sum of squares is divided by. ``'effective'``:
        ``sum(w) - sum(w^2) / sum(w)``, as R ``cobalt``. ``'count'``:
        ``sum(w) (n_g - 1) / n_g`` with ``n_g`` the rows of the group, as
        Stata's ``[aweight]`` and ``covbal``. ``'total'``: ``sum(w) - 1`` after
        scaling the weights to add up to the sample size, as Stata's
        ``tebalance summarize`` after a weighting estimator (``teffects
        ipw``). ``'frequency'``: ``sum(w) - 1`` with the weights as they are,
        each the number of times a unit is used; Stata's ``tebalance
        summarize`` after a matching estimator (``teffects nnmatch`` or
        ``psmatch``). ``'effective'`` is the default. All agree for weights
        of one.

        .. versionadded:: 1.62.0

    Returns
    -------
    BalanceDiagnosticsResult
        ``.table`` has one row per covariate; ``.summary_stats`` records
        max/mean SMDs, imbalance counts, the effective sample size
        (overall and in each group), the energy distance between the two
        groups before and after weighting (a joint measure that also
        reacts to interactions and higher moments; see
        :func:`sp.energy_distance`), propensity-score overlap, and the
        area under the ROC curve of the propensity score before and after
        weighting (``ps_auc_raw``, ``ps_auc_weighted``).

    Notes
    -----
    ``ps_auc_weighted`` is the weighted AUC of R ``halfmoon``'s
    ``check_model_auc(.weights=)``: the weight share of (treated, control)
    pairs in which the treated unit has the higher score, ties counting
    one half. After weighting that balances the score it is near 0.5; the
    raw AUC measures how well the score separates the groups. The weighted
    Kolmogorov-Smirnov distance of each covariate is the
    ``ks_stat_weighted`` column (``sp.bal_tab`` reports it as ``ks_adj``).

    Weighted variances use ``sum(w (x - m)^2) / (sum(w) - sum(w^2) /
    sum(w))``, which does not depend on the scale of the weights and
    reduces to the ``n - 1`` variance for equal weights, so
    ``weights=1`` reproduces the unweighted columns exactly.

    Examples
    --------
    With no ``weights``, ATE inverse-propensity weights are computed from
    the estimated propensity scores:

    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> bal = sp.balance_diagnostics(
    ...     df, treatment='union',
    ...     covariates=['education', 'experience', 'tenure'])
    >>> bal.summary_stats['n_obs']
    3000
    >>> bool(bal.summary_stats['n_imbalanced_weighted']
    ...      <= bal.summary_stats['n_imbalanced_raw'])
    True

    Typical post-estimation flow — audit your own weights and scores:

    >>> import numpy as np
    >>> ps = sp.propensity_score(
    ...     df, 'union', ['education', 'experience', 'tenure'])
    >>> w = np.where(df['union'] == 1, 1 / ps, 1 / (1 - ps))
    >>> bal = sp.balance_diagnostics(
    ...     df, treatment='union',
    ...     covariates=['education', 'experience', 'tenure'],
    ...     weights=w, ps=ps)
    >>> bool(bal.summary_stats['effective_sample_size'] > 0)
    True
    """
    _check_sd_denom(sd_denom)
    _check_divisor(variance_divisor, "balance_diagnostics")
    check_columns(
        data,
        {"treatment": treatment, "covariates": list(covariates)},
        function="sp.balance_diagnostics",
    )
    cols = [treatment] + list(covariates)
    complete = data[cols].notna().all(axis=1).to_numpy()
    df = data.loc[complete, cols].copy()
    if df.empty:
        raise ValueError("No complete observations for balance diagnostics.")

    D = df[treatment].to_numpy(dtype=float)
    if not set(np.unique(D)).issubset({0, 1}):
        raise ValueError(f"Treatment '{treatment}' must be binary.")

    ps_series = _coerce_vector(ps, data, complete, "propensity_score")
    if ps_series is None:
        ps_series = propensity_score(df, treatment, covariates, method=method)
    ps_vals = np.clip(ps_series.to_numpy(dtype=float), 1e-8, 1 - 1e-8)

    w_series = _coerce_vector(weights, data, complete, "weights")
    if w_series is None:
        w_vals = np.where(D == 1, 1.0 / ps_vals, 1.0 / (1.0 - ps_vals))
        w_series = pd.Series(w_vals, index=df.index, name="weights")
    else:
        w_vals = _balance_weights(w_series.to_numpy(dtype=float), D)
        w_series = pd.Series(w_vals, index=df.index, name="weights")

    treat_mask = D == 1
    ctrl_mask = D == 0
    if variance_divisor == "total":
        w_vals = w_vals * len(w_vals) / float(np.sum(w_vals))
    rows = []
    for cov in covariates:
        x = df[cov].to_numpy(dtype=float)
        x_t, x_c = x[treat_mask], x[ctrl_mask]
        w_t, w_c = w_vals[treat_mask], w_vals[ctrl_mask]
        smd_raw = _smd(x_t, x_c)
        smd_weighted = _smd(x_t, x_c, w_t, w_c, sd_denom, variance_divisor)
        rows.append(
            {
                "variable": cov,
                "mean_treat": float(np.mean(x_t)),
                "mean_control": float(np.mean(x_c)),
                "weighted_mean_treat": float(np.average(x_t, weights=w_t)),
                "weighted_mean_control": float(np.average(x_c, weights=w_c)),
                "smd_raw": float(smd_raw),
                "smd_weighted": float(smd_weighted),
                "variance_ratio_weighted": float(
                    _variance_ratio(x_t, x_c, w_t, w_c, variance_divisor)
                ),
                "ks_stat_weighted": float(_ks_stat(x_t, x_c, w_t, w_c)),
                "balanced": bool(abs(smd_weighted) <= threshold),
            }
        )

    table = pd.DataFrame(rows).set_index("variable")
    abs_raw = table["smd_raw"].abs()
    abs_wtd = table["smd_weighted"].abs()
    ess = _effective_sample_size(w_vals)
    energy_raw = energy_weighted = np.nan
    if (w_vals >= 0).all() and len(df) <= 5000:
        # pairwise distances: O(n^2) memory, so skipped on large samples
        from .ps_weights import energy_distance

        energy_raw = energy_distance(df, treatment, list(covariates))
        energy_weighted = energy_distance(
            df, treatment, list(covariates), weights=w_vals
        )
    ps_t, ps_c = ps_vals[treat_mask], ps_vals[ctrl_mask]
    common_low = float(max(ps_t.min(), ps_c.min()))
    common_high = float(min(ps_t.max(), ps_c.max()))
    summary = {
        "threshold": float(threshold),
        "n_obs": int(len(df)),
        "n_treated": int(treat_mask.sum()),
        "n_control": int(ctrl_mask.sum()),
        "max_abs_smd_raw": float(abs_raw.max()) if len(abs_raw) else np.nan,
        "max_abs_smd_weighted": float(abs_wtd.max()) if len(abs_wtd) else np.nan,
        "mean_abs_smd_raw": float(abs_raw.mean()) if len(abs_raw) else np.nan,
        "mean_abs_smd_weighted": float(abs_wtd.mean()) if len(abs_wtd) else np.nan,
        "n_imbalanced_raw": int((abs_raw > threshold).sum()),
        "n_imbalanced_weighted": int((abs_wtd > threshold).sum()),
        "effective_sample_size": float(ess),
        "effective_sample_size_treated": float(
            _effective_sample_size(w_vals[treat_mask])
        ),
        "effective_sample_size_control": float(
            _effective_sample_size(w_vals[ctrl_mask])
        ),
        "energy_distance_raw": float(energy_raw),
        "energy_distance_weighted": float(energy_weighted),
        "sd_denom": sd_denom,
        "pscore_min": float(ps_vals.min()),
        "pscore_max": float(ps_vals.max()),
        "common_support_low": common_low,
        "common_support_high": common_high,
        "common_support_width": max(0.0, common_high - common_low),
        "ps_auc_raw": _weighted_auc(ps_t, ps_c, np.ones(len(ps_t)), np.ones(len(ps_c))),
        "ps_auc_weighted": _weighted_auc(
            ps_t, ps_c, w_vals[treat_mask], w_vals[ctrl_mask]
        ),
    }
    return BalanceDiagnosticsResult(
        table=table,
        summary=summary,
        ps=pd.Series(ps_vals, index=df.index, name="propensity_score"),
        weights=w_series,
    )


def _coerce_vector(
    value: Optional[Union[np.ndarray, pd.Series, str]],
    data: pd.DataFrame,
    complete: np.ndarray,
    name: str,
) -> Optional[pd.Series]:
    """The values on the ``complete`` rows of ``data``.

    A Series is matched by its labels; one that carries the labels of
    ``data`` or of the complete rows is taken by position, so repeated
    labels do not multiply rows.
    """
    index = data.index[complete]
    if value is None:
        return None
    if isinstance(value, str):
        # the user typed ps= for the propensity_score vector
        label = "ps" if name == "propensity_score" else name
        check_columns(
            data,
            {label: value},
            message=f"Column {value!r} not found for {name}.",
        )
        return data.loc[complete, value].astype(float).rename(name)
    if isinstance(value, pd.Series):
        if value.index.equals(data.index):
            return value[complete].astype(float).rename(name)
        if value.index.equals(index):
            return value.astype(float).rename(name)
        return value.reindex(index).astype(float).rename(name)
    arr = np.asarray(value, dtype=float).ravel()
    if len(arr) == len(data):
        return pd.Series(arr[complete], index=index, name=name)
    if len(arr) == len(index):
        return pd.Series(arr, index=index, name=name)
    raise ValueError(
        f"{name} length must match data ({len(data)}) or complete-case "
        f"rows ({len(index)}); got {len(arr)}."
    )


def _effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    denom = float(np.sum(w**2))
    if denom <= 0:
        return np.nan
    return float((np.sum(w) ** 2) / denom)


# ======================================================================
# Plotting helpers
# ======================================================================


def _require_matplotlib() -> Any:
    """Import matplotlib or raise a helpful error."""
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install it with: pip install matplotlib"
        )


# ======================================================================
# overlap_plot
# ======================================================================


@accepts_aliases(treat="treatment")
@_expands_categorical("covariates")
def overlap_plot(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    ps: Optional[pd.Series] = None,
    method: str = "logit",
    ax: Any = None,
    figsize: Tuple[float, float] = (8, 4),
    title: str = "Propensity Score Overlap",
) -> Tuple[Any, Any]:
    """Mirrored density plot of propensity scores by treatment group.

    Parameters
    ----------
    data : DataFrame
        Input data.
    treatment : str
        Binary treatment column.
    covariates : list of str
        Covariates for PS estimation (ignored if *ps* supplied).
    ps : Series, optional
        Pre-estimated propensity scores.
    method : str
        PS estimation method if *ps* is None.
    ax : matplotlib Axes, optional
        Axes to plot on.  If None, a new figure is created.
    figsize : tuple
        Figure size (width, height).
    title : str
        Plot title.

    Returns
    -------
    (fig, ax) : tuple
        Matplotlib figure and axes.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.5 * x2 - 0.5)))
    >>> d = rng.binomial(1, p)
    >>> df = pd.DataFrame({'d': d, 'x1': x1, 'x2': x2})
    >>> fig, ax = sp.overlap_plot(df, treatment='d',
    ...                           covariates=['x1', 'x2'])
    >>> fig.savefig('overlap.png')  # doctest: +SKIP

    Reuse pre-estimated propensity scores and set a custom title:

    >>> ps = sp.propensity_score(df, treatment='d',
    ...                          covariates=['x1', 'x2'])
    >>> fig, ax = sp.overlap_plot(df, treatment='d',
    ...                           covariates=['x1', 'x2'], ps=ps,
    ...                           title='PS overlap')
    """
    plt = _require_matplotlib()

    if ps is None:
        ps = propensity_score(data, treatment, covariates, method=method)

    D = data[treatment].values.astype(float)
    ps_vals = np.asarray(ps, dtype=float)

    # trimmed rows (trimming='crump') and rows with a missing covariate
    # carry a NaN score and are not part of the plotted sample
    scored = np.isfinite(ps_vals)
    ps_treat = ps_vals[scored & (D == 1)]
    ps_ctrl = ps_vals[scored & (D == 0)]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Kernel density estimation
    grid = np.linspace(0, 1, 300)

    kde_t = stats.gaussian_kde(ps_treat, bw_method="scott")
    kde_c = stats.gaussian_kde(ps_ctrl, bw_method="scott")

    density_t = kde_t(grid)
    density_c = kde_c(grid)

    # Mirrored: treated above, control below
    ax.fill_between(
        grid,
        density_t,
        alpha=0.35,
        color="#2171b5",
        label=f"Treated (n={len(ps_treat)})",
    )
    ax.fill_between(
        grid,
        -density_c,
        alpha=0.35,
        color="#cb181d",
        label=f"Control (n={len(ps_ctrl)})",
    )
    ax.plot(grid, density_t, color="#2171b5", linewidth=1.2)
    ax.plot(grid, -density_c, color="#cb181d", linewidth=1.2)

    # Common support region
    cs_low = max(ps_treat.min(), ps_ctrl.min())
    cs_high = min(ps_treat.max(), ps_ctrl.max())
    ax.axvspan(
        cs_low,
        cs_high,
        alpha=0.08,
        color="green",
        label=f"Common support [{cs_low:.2f}, {cs_high:.2f}]",
    )

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Propensity Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(0, 1)

    fig.tight_layout()
    return fig, ax


# ======================================================================
# love_plot
# ======================================================================


@accepts_aliases(treat="treatment")
def love_plot(
    data: Any,
    treatment: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    weights: Optional[Union[np.ndarray, pd.Series]] = None,
    threshold: float = 0.1,
    ps_method: str = "logit",
    ax: Any = None,
    figsize: Tuple[float, Optional[float]] = (7, None),
    title: str = "Covariate Balance (Love Plot)",
) -> Tuple[Any, Any]:
    """Love plot: dot plot of standardized mean differences before/after.

    Parameters
    ----------
    data : DataFrame
        Input data.
    treatment : str
        Binary treatment column.
    covariates : list of str
        Covariate columns.
    weights : array-like, optional
        IPW or matching weights.  If None, inverse-PS weights are computed.
        A missing weight counts as zero (an unmatched row).
    threshold : float
        SMD threshold for the vertical dashed line (default 0.1).
    ps_method : str
        PS estimation method for balance computation.
    ax : matplotlib Axes, optional
    figsize : tuple
        (width, height).  Height defaults to 0.4 * n_covariates + 1.
    title : str
        Plot title.

    Returns
    -------
    (fig, ax) : tuple

    Notes
    -----
    Denominator of the plotted standardized mean differences. Both
    series divide the difference in means by a pooled standard deviation,
    ``sqrt((s_t^2 + s_c^2) / 2)``. The unadjusted series uses the
    unweighted group variances. The adjusted ("Weighted") series uses the
    *weighted* group variances, the convention of Austin and Stuart
    (2015), which is ``sp.ps_balance(sd_denom='weighted')``. The other
    balance tables of the package standardize differently, so the same
    weights give different numbers: ``sp.match`` (``detail`` and
    ``model_info['balance_after']``) divides by the pooled standard
    deviation of the raw sample before and after matching, and
    ``sp.bal_tab`` follows R ``cobalt`` (unweighted standard deviation;
    pooled for the ATE, the treated group's for the ATT). For a plot on
    the ``cobalt`` scale use ``sp.ps_balance(..., sd_denom='unweighted')``
    and its ``.love_plot()``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> fig, ax = sp.love_plot(df, treatment='union',
    ...                        covariates=['education', 'experience',
    ...                                    'tenure'])
    >>> fig.savefig('love_plot.png')  # doctest: +SKIP

    >>> # Tighter balance threshold and custom title
    >>> fig, ax = sp.love_plot(df, treatment='union',
    ...                        covariates=['education', 'experience',
    ...                                    'tenure'],
    ...                        threshold=0.05,
    ...                        title='Balance: union vs non-union')
    """
    data, treatment, covariates, weights = _unpack_matching_result(
        data, treatment, covariates, weights
    )
    result = ps_balance(data, treatment, covariates, weights=weights, method=ps_method)
    return _love_plot_from_table(
        result.table, threshold=threshold, ax=ax, figsize=figsize, title=title
    )


def _unpack_matching_result(
    data: Any,
    treatment: Optional[str],
    covariates: Optional[List[str]],
    weights: Optional[Union[np.ndarray, pd.Series]],
) -> Tuple[pd.DataFrame, str, List[str], Optional[Union[np.ndarray, pd.Series]]]:
    """Accept a fitted matching result in place of ``(data, treatment,
    covariates)``.

    ``sp.psmatch2`` / ``sp.match`` already know the treatment column,
    the covariate list, and the matched sample, so requiring the caller
    to repeat all three is pure friction — and repeating them by hand
    invites a mismatch between the plot and the estimate it documents.
    Raw-DataFrame calls are unchanged.
    """
    if isinstance(data, pd.DataFrame):
        if treatment is None or covariates is None:
            raise MethodIncompatibility(
                "love_plot(data=DataFrame) requires treatment= and " "covariates=.",
                recovery_hint=(
                    "Pass love_plot(df, treatment='d', covariates=[...]), "
                    "or hand it a fitted sp.psmatch2 / sp.match result "
                    "instead."
                ),
            )
        return data, treatment, covariates, weights

    info = getattr(data, "model_info", None) or {}
    res_treat = (
        getattr(data, "treat", None)
        or getattr(data, "treatment", None)
        or info.get("treat")
    )
    res_covs = getattr(data, "covariates", None) or info.get("covariates")
    frame = getattr(data, "matched_data", None)
    if frame is None:
        frame = getattr(data, "data", None)
    if frame is None or res_treat is None or res_covs is None:
        raise MethodIncompatibility(
            f"love_plot() cannot read a balance specification off a "
            f"{type(data).__name__}.",
            recovery_hint=(
                "Pass a result that carries a matched sample (sp.psmatch2, "
                "or sp.match with a nearest-neighbour, stratification or "
                "CEM method), or the explicit love_plot(df, treatment=..., "
                "covariates=[...], weights=...)."
            ),
        )
    # Matched samples carry a per-row weight from the matching step;
    # using it is what makes the "after" column reflect the estimator.
    if weights is None and "_weight" in getattr(frame, "columns", []):
        weights = frame["_weight"]
    # Explicit treatment=/covariates= still win when supplied alongside
    # a result object.
    return (
        frame,
        str(treatment if treatment is not None else res_treat),
        list(covariates if covariates is not None else res_covs),
        weights,
    )


def _love_plot_from_table(
    table: pd.DataFrame,
    threshold: float = 0.1,
    ax: Any = None,
    figsize: Tuple[float, Optional[float]] = (7, None),
    title: str = "Covariate Balance (Love Plot)",
) -> Tuple[Any, Any]:
    """Internal love plot renderer from a balance table."""
    plt = _require_matplotlib()

    n_vars = len(table)
    if figsize[1] is None:
        figsize = (figsize[0], max(3, 0.4 * n_vars + 1))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    variables = table.index.tolist()
    smd_raw = table["smd_raw"].abs().values
    smd_wtd = table["smd_weighted"].abs().values
    y_pos = np.arange(n_vars)

    # Horizontal connecting lines
    for i in range(n_vars):
        ax.plot(
            [smd_raw[i], smd_wtd[i]],
            [y_pos[i], y_pos[i]],
            color="gray",
            linewidth=0.8,
            zorder=1,
        )

    # Dots
    ax.scatter(
        smd_raw,
        y_pos,
        color="#cb181d",
        s=50,
        zorder=2,
        label="Raw",
        marker="o",
        edgecolors="white",
        linewidth=0.5,
    )
    ax.scatter(
        smd_wtd,
        y_pos,
        color="#2171b5",
        s=50,
        zorder=2,
        label="Weighted",
        marker="s",
        edgecolors="white",
        linewidth=0.5,
    )

    # Threshold line
    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=0.8,
        label=f"Threshold ({threshold})",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(variables)
    ax.set_xlabel("|Standardized Mean Difference|")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.invert_yaxis()
    ax.set_xlim(left=0)

    fig.tight_layout()
    return fig, ax
