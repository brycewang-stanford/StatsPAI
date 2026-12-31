"""
Structural break tests.

Provides Bai-Perron multiple structural break test, CUSUM test,
Chow test, and Andrews-Ploberger supremum test.

The sup-F statistic corresponds to Stata's ``estat sbsingle`` (supremum
Wald = k x sup-F) and ``strucchange::Fstats``; ``method='global'`` to
``strucchange::breakpoints()``; the CUSUM test to ``estat sbcusum`` and
``strucchange::efp(type = "Rec-CUSUM")``.

References
----------
Andrews, D.W.K. (1993).
"Tests for Parameter Instability and Structural Change with Unknown
Change Point." *Econometrica*, 61(4), 821 ff. doi:10.2307/2951764.
(Asymptotic null distribution of the sup-F / Quandt-Andrews statistic.)

Bai, J. & Perron, P. (1998).
"Estimating and Testing Linear Models with Multiple Structural Changes."
*Econometrica*, 66(1), 47-78. [@bai1998estimating]

Brown, R.L., Durbin, J. & Evans, J.M. (1975).
"Techniques for Testing the Constancy of Regression Relationships Over Time."
*JRSS-B*, 37(2), 149-192. [@brown1975techniques]
"""

from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core._joint_wald import wald_or_nan
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._supf_options import resolve_candidates, resolve_hac_lags, wald_covariance

_SUPF_SEED = 20240601

#: a residual root mean square below this share of that of the outcome is
#: rounding error: the regression fits exactly and there is nothing to test
_EXACT_FIT = 1e-10


def _break_design(data: pd.DataFrame, y: str, x: Optional[List[str]], who: str) -> Any:
    """Outcome, full-rank design with a constant, and its column names.

    Refuses missing values (the procedures index consecutive observations,
    so a row cannot be dropped) and omits redundant regressors with a note,
    so every statistic sees the same full-rank design: the recursive
    residual sums of squares start from an inverse of ``X'X`` and the F
    statistics divide by the number of coefficients.
    """
    y_data = data[y].to_numpy(dtype=float)
    n = len(y_data)
    names = ["const"] + [str(v) for v in (x or [])]
    if x is not None:
        X_full = np.column_stack([np.ones(n), data[x].to_numpy(dtype=float)])
    else:
        X_full = np.ones((n, 1))
    bad = ~(np.isfinite(y_data) & np.isfinite(X_full).all(axis=1))
    if bad.any():
        rows = np.flatnonzero(bad)
        raise MethodIncompatibility(
            f"{who}: {rows.size} row(s) have a missing or non-finite value "
            f"(first at position {int(rows[0])}). Break dates are positions "
            "in a series of consecutive observations, so a row cannot be "
            "dropped.",
            recovery_hint="Trim the sample to a stretch without missing "
            "values, or fill the gap before calling.",
            diagnostics={"n_missing_rows": int(rows.size), "rows": rows[:20].tolist()},
        )
    X_full, names, _, _ = drop_collinear(X_full, names, who, stacklevel=4)
    return y_data, X_full, names


def _refuse_exact_split(y: np.ndarray, rss: float, date: int, who: str) -> None:
    """Refuse a split whose regimes reproduce the outcome exactly."""
    if not rss > _EXACT_FIT**2 * float(y @ y):
        raise DataInsufficient(
            f"{who}: the regimes split at observation {date} fit the outcome "
            "exactly, so the residual sum of squares is rounding error and "
            "the statistic has a zero denominator.",
            recovery_hint="The series has no residual variation within "
            "regimes; a break test needs noise to compare against.",
        )


def _refuse_exact_fit(y: np.ndarray, rss: float, who: str) -> None:
    """Refuse an outcome the full-sample regression reproduces exactly."""
    if not rss > _EXACT_FIT**2 * float(y @ y):
        raise DataInsufficient(
            f"{who}: the outcome is reproduced exactly by the regression "
            "(a constant outcome, or one that is a linear function of the "
            "regressors), so the residuals are rounding error and no "
            "stability statistic can be formed from them.",
            recovery_hint="Check the outcome column; a test of parameter "
            "stability needs residual variation.",
        )


@lru_cache(maxsize=128)
def _supf_null_distribution(
    q: int,
    n_grid: int,
    trimming: float,
    n_reps: int = 5000,
    seed: int = _SUPF_SEED,
) -> np.ndarray:
    """Monte-Carlo sample of the Andrews (1993) sup-F limiting null law.

    Under H0 of no break, the Chow F-process satisfies
    ``q * F(lambda) -> ||BB_q(lambda)||**2 / (lambda * (1 - lambda))`` where
    ``BB_q`` is a q-vector of independent standard Brownian bridges
    (Andrews 1993, Econometrica 61(4)). The sup-F statistic therefore
    converges to the supremum of that functional over the trimmed interval
    ``[trimming, 1 - trimming]``. We draw from this limit law by simulating q
    Brownian bridges on a discrete grid whose resolution is tied to the
    break-point search (``n_grid``), which delivers correct *finite-sample*
    size -- a naive ``F(q, n-2k)`` reference over-rejects badly (it ignores
    the maximisation over candidate break points).

    Results are deterministic (fixed ``seed``) and cached per
    ``(q, n_grid, trimming)`` so a call simulates the null at most once.
    """
    rng = np.random.default_rng(seed)
    N = int(n_grid)
    lam = np.arange(1, N) / N  # interior fractions j/N; excludes lambda == 1
    mask = (lam >= trimming) & (lam <= 1.0 - trimming)
    midx = np.where(mask)[0]
    if midx.size == 0:  # degenerate trimming -> fall back to the mid-point
        midx = np.array([max(N // 2 - 1, 0)])
    denom = (lam * (1.0 - lam))[midx]
    lam_m = lam[midx]
    dt = 1.0 / N
    sups: List[np.ndarray] = []
    done = 0
    while done < n_reps:
        c = min(2500, n_reps - done)
        incr = rng.standard_normal((c, N, q)) * np.sqrt(dt)
        w = np.cumsum(incr, axis=1)  # Brownian motion, (c, N, q)
        w1 = w[:, -1, :][:, None, :]  # W(1)
        bb = w[:, midx, :] - lam_m[None, :, None] * w1  # Brownian bridge
        qproc = (bb**2).sum(axis=2) / denom[None, :]  # ||BB||^2 / (l(1-l))
        sups.append(qproc.max(axis=1) / q)  # F-scale supremum
        done += c
    return np.sort(np.concatenate(sups))


def _supf_pvalue(stat: float, q: int, n: int, trimming: float) -> float:
    """Asymptotic p-value for a sup-F (Quandt-Andrews) statistic.

    ``stat`` is the supremum over candidate break points of the Chow F
    statistic testing ``q`` restrictions. Returns ``P(sup-F >= stat)`` under
    the Andrews (1993) null. The reference-grid resolution is bucketed from
    the sample size so the test keeps correct size across n.
    """
    if not np.isfinite(stat) or stat <= 0:
        return 1.0
    n_grid = int(round(min(max(int(n), 120), 1500) / 50.0)) * 50
    null = _supf_null_distribution(int(q), n_grid, round(float(trimming), 3))
    return float((1 + np.count_nonzero(null >= stat)) / (null.size + 1))


def hansen_supf_pvalue(stat: float, k: int, lam: float) -> float:
    """Approximate asymptotic p-value of a sup-Wald statistic (Hansen 1997).

    ``stat`` is the Wald-scale statistic (``k`` x sup-F), ``k`` the number
    of coefficients tested for constancy (1..40), ``lam`` either Andrews'
    ``pi_0`` (``0 < pi_0 <= 0.5``) or his ``lambda`` (``>= 1``, then
    ``pi_0 = 1 / (1 + sqrt(lambda))``). Hansen's (1997) eq. (8) with
    ``v = 1``: ``p = 1 - chi2(theta_0 + theta_1 stat; eta)``, one row of
    ``(theta_0, theta_1, eta)`` per ``pi_0`` in .01, .03, ..., .49 from
    :mod:`._hansen_supf_table`, which StatsPAI recomputed by simulation
    from the paper's description (``scripts/generate_hansen_supf_table.py``)
    [@hansen1997approximate]. Between rows the p-value is interpolated
    linearly in ``pi_0``; between .49 and .5 it is interpolated towards
    the exact ``chi2(k)`` p-value at ``pi_0 = .5``; below .01 the .01 row is
    used. These interpolation rules are those of R ``strucchange`` and
    Stata ``estat sbsingle`` (black-box outputs), whose own coefficients
    are Hansen's and agree with these to Monte Carlo accuracy.
    """
    from .._deferred import stats
    from ._hansen_supf_table import HANSEN_SUP_BETA

    if int(k) != k or not 1 <= int(k) <= 40:
        raise MethodIncompatibility(
            "Hansen's (1997) table covers 1 <= k <= 40 tested coefficients; "
            f"got k={k}.",
            recovery_hint="Use pvalue_method='simulate' for more than 40 coefficients.",
        )
    k = int(k)
    stat = float(stat)
    if np.isnan(stat):
        return float("nan")
    lam = float(lam)
    if lam >= 1.0:
        pi0 = 1.0 / (1.0 + np.sqrt(lam))
    elif 0.0 < lam <= 0.5:
        pi0 = lam
    else:
        raise MethodIncompatibility(
            f"Trimming {lam} is neither a pi_0 in (0, 0.5] nor a lambda >= 1.",
            recovery_hint="Pass pi_0 = trimming fraction (e.g. 0.15) or "
            "lambda = ((1 - pi_0) / pi_0)^2.",
        )
    rows = np.asarray(HANSEN_SUP_BETA[k], dtype=float)  # pi_0 = .49, ..., .01
    nodes = np.round(np.arange(0.49, 0.0, -0.02), 2)

    def row_p(i: int) -> float:
        t0, t1, eta = rows[i]
        return float(stats.chi2.sf(t0 + t1 * stat, eta))

    if pi0 >= 0.49:
        w = (pi0 - 0.49) / 0.01
        return float((1.0 - w) * row_p(0) + w * float(stats.chi2.sf(stat, k)))
    if pi0 <= 0.01:
        return row_p(nodes.size - 1)
    hi = int(np.flatnonzero(nodes >= pi0 - 1e-12)[-1])  # node at or above pi0
    if abs(nodes[hi] - pi0) < 1e-12:
        return row_p(hi)
    lo = hi + 1  # the next node below pi0
    w = (pi0 - nodes[lo]) / (nodes[hi] - nodes[lo])
    return float((1.0 - w) * row_p(lo) + w * row_p(hi))


class StructuralBreakResult(ResultProtocolMixin):
    """Results from structural break tests.

    Returned by :func:`structural_break`. Holds the detected break
    point(s), the sup-F statistic(s) with their Andrews (1993)
    asymptotic p-value(s), and segment goodness-of-fit (RSS, BIC).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # mean shift halfway through the sample
    >>> y = np.concatenate([rng.normal(0.0, 1.0, 100),
    ...                     rng.normal(3.0, 1.0, 100)])
    >>> df = pd.DataFrame({"y": y})
    >>> res = sp.structural_break(df, y="y", method="sup-f")
    >>> isinstance(res, sp.StructuralBreakResult)
    True
    >>> res.test_type
    'Sup-F'
    >>> res.n_obs
    200
    >>> res.n_breaks >= 1
    True
    """

    # Attributes set by individual tests after construction (declared here
    # for the type checker only; they exist when the test sets them).
    sup_wald: float
    sup_break: Any
    f_path: np.ndarray
    candidate_breaks: np.ndarray
    critical_values: Optional[List[float]]
    sequential_tests: List[Dict[str, Any]]
    min_segment_size: int
    rss_by_breaks: np.ndarray
    bic_by_breaks: np.ndarray
    breaks_by_m: Any

    def __init__(
        self,
        test_type: str,
        break_dates: list[int],
        f_stats: Any,
        p_values: Any,
        n_breaks: int,
        rss_full: float,
        rss_segments: Optional[float],
        bic: Optional[float],
        n_obs: int,
    ) -> None:
        self.test_type = test_type
        self.break_dates = break_dates
        self.f_stats = f_stats
        self.p_values = p_values
        self.n_breaks = n_breaks
        self.rss_full = rss_full
        self.rss_segments = rss_segments
        self.bic = bic
        self.n_obs = n_obs

    def summary(self) -> str:
        lines = [
            f"Structural Break Test: {self.test_type}",
            "=" * 55,
            f"N obs: {self.n_obs}",
            f"Number of breaks detected: {self.n_breaks}",
        ]
        if self.break_dates:
            lines.append(f"Break date(s): {self.break_dates}")
        if self.f_stats is not None:
            if isinstance(self.f_stats, (list, np.ndarray)):
                if self.p_values is None:
                    cvs = getattr(self, "critical_values", None) or [np.nan] * len(
                        self.f_stats
                    )
                    for i, (f, c) in enumerate(zip(self.f_stats, cvs)):
                        lines.append(
                            f"  Break {i + 1}: sup F(l+1|l) = {f:.4f}, "
                            f"critical value = {c:.2f}"
                        )
                else:
                    for i, (f, p) in enumerate(zip(self.f_stats, self.p_values)):
                        lines.append(f"  Break {i + 1}: F = {f:.4f}, p = {p:.4f}")
            else:
                lines.append(f"F-statistic: {self.f_stats:.4f}")
                lines.append(f"P-value: {self.p_values:.4f}")
        lines.append(f"BIC: {self.bic:.4f}" if self.bic is not None else "")
        lines.append("=" * 55)
        return "\n".join(lines)

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Plot with break dates marked."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 5))
        for bd in self.break_dates:
            ax.axvline(
                bd,
                color="red",
                ls="--",
                lw=1.5,
                label=f"Break at {bd}",
            )
        ax.legend()
        return ax


@records_call("structural_break")
def structural_break(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    max_breaks: int = 5,
    min_segment: float = 0.15,
    method: str = "bai-perron",
    alpha: float = 0.05,
    pvalue_method: str = "hansen",
    break_vars: Optional[List[str]] = None,
    vce: str = "nonrobust",
    candidates: Optional[Any] = None,
    hac_lags: Optional[int] = None,
) -> StructuralBreakResult:
    """
    Structural break detection.

    Implements Bai-Perron (1998) sequential/global break detection.

    Parameters
    ----------
    data : pd.DataFrame
        Time series data (assumed ordered by time).
    y : str
        Dependent variable.
    x : list of str, optional
        Regressors. If None, uses constant only (mean shift).
    max_breaks : int, default 5
        Maximum number of breaks to test.
    min_segment : float, default 0.15
        Minimum segment length as fraction of sample; for 'sup-f' / 'chow'
        the trimming: candidate dates run from ``floor(min_segment * n)``
        to ``n - floor(min_segment * n)``.
    method : str, default 'bai-perron'
        Method: 'bai-perron', 'global', 'chow', 'sup-f'. ``'sup-f'`` and
        ``'chow'`` both compute the single-break Quandt-Andrews sup-F
        statistic (maximised over candidate break points, the
        ``strucchange::Fstats`` grid); ``'bai-perron'`` is the Bai-Perron
        sequential procedure of ``mbreaks::dosequa`` (homoskedastic errors,
        ``prewhit = 0, robust = 0, hetdat = 1, hetvar = 0``): the
        SSR-minimising single break is tested with sup F(1 | 0), then, while
        the test rejects, the SSR-minimising split of each current segment
        with regimes of at least ``h = floor(min_segment * n)`` observations
        is tested with sup F(l + 1 | l) against the Bai-Perron tabulated
        critical values (``min_segment`` in .05/.10/.15/.20/.25, ``alpha`` in
        .10/.05/.025/.01); ``'global'`` is the Bai-Perron global SSR minimisation by
        dynamic programming with the number of breaks chosen by BIC -- the
        estimator of ``strucchange::breakpoints(h = min_segment)``.
    alpha : float, default 0.05
        Significance level.
    pvalue_method : {'hansen', 'simulate'}, default 'hansen'
        p-value of the sup-F statistic ('sup-f' / 'chow'). ``'hansen'`` is
        Hansen's (1997) response-surface approximation of the Andrews (1993)
        limit law, the one ``strucchange::sctest(type = "supF")`` and Stata's
        ``estat sbsingle`` report, evaluated at ``lambda = ((n - from) to) /
        (from (n - to))`` of the candidate range (a single candidate date is
        an ordinary Chow F test, as in strucchange). ``'simulate'`` is the
        earlier Monte-Carlo draw from the same limit law (5,000 fixed-seed
        Brownian-bridge replications on a grid tied to ``n``).
    break_vars : list of str, optional
        For 'sup-f' / 'chow': the coefficients allowed to change at the
        break, as names from ``x`` plus ``"const"`` for the intercept. The
        others are held equal across the two regimes. Default: every
        coefficient changes. Naming a subset gives the Quandt likelihood
        ratio statistic as usually applied to a forecasting regression,
        where the lags of ``y`` stay fixed and the intercept and the
        predictor's coefficients are tested.
    vce : {'nonrobust', 'hc0', 'hc1', 'hac'}, default 'nonrobust'
        For 'sup-f' / 'chow': covariance estimator of the Wald statistic at
        each candidate date. ``'hc1'`` gives a heteroskedasticity-robust
        sup-F; ``'hac'`` a Newey-West one (Bartlett kernel, ``hac_lags``
        lags, no small-sample factor: R ``strucchange::Fstats(vcov. =
        function(x, ...) sandwich::NeweyWest(x, lag = L, prewhite = FALSE,
        adjust = FALSE))``), the quasi-likelihood-ratio statistic with
        Newey-West errors. The limit law, and so the p-value, is the same.
    candidates : sequence of int, optional
        For 'sup-f' / 'chow': the candidate break dates, as first-regime
        sizes (the break falls before that many observations; the scale
        of ``candidate_breaks`` and ``sup_break``), instead of the trimmed
        range. The p-value uses the range from the smallest to the largest
        candidate: exact for a contiguous range (``range(a, b + 1)`` is
        ``strucchange::Fstats(from = a, to = b)``), conservative for a
        sparser set, whose supremum can only be smaller.
    hac_lags : int, optional
        Newey-West lags for ``vce='hac'``. Default
        ``floor(4 (n/100)^(2/9))``, the rule of ``sp.regress(robust='hac')``.

    Returns
    -------
    StructuralBreakResult
        For 'sup-f' / 'chow', ``f_stats`` / ``p_values`` hold the sup-F
        statistic (F scale) and its asymptotic p-value; ``f_path`` the F
        statistic at every candidate date in ``candidate_breaks``,
        ``sup_wald`` the supremum Wald statistic and ``sup_break`` the date
        that attains it. For 'bai-perron',
        ``f_stats`` holds the sup F(l + 1 | l) statistics of the accepted
        steps on the ``mbreaks`` scale ``(T_j - 2q)(SSR_0 - SSR_1) / SSR_1``
        (q times the F-scale statistic), ``critical_values`` the Bai-Perron
        critical values they exceeded, both in the chronological order of the
        breaks, ``p_values`` is None (no p-value approximation exists for
        sup F(l + 1 | l)) and ``sequential_tests`` lists every step taken,
        including the final non-rejection.

    Notes
    -----
    The sup-F statistic is a supremum over candidate break points, so its
    null distribution is the Andrews (1993) sup-F law, **not** ``F(k, n-2k)``
    -- a naive F reference rejects on ~35% of white-noise series at the 5%
    level. A known-breakpoint Chow test (fixed date, ordinary F
    distribution) is a different procedure and is not what this function
    computes.

    References
    ----------
    Andrews (1993) for the sup-F null; Bai & Perron (1998) for the sequential
    multiple-break procedure. See module docstring for full citations.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> inflation = rng.normal(2, 1, size=n)
    >>> shift = np.where(np.arange(n) < 60, 0.0, 2.0)  # mean shift at t=60
    >>> gdp_growth = (
    ...     1.0 + 0.3 * inflation + shift + rng.normal(0, 0.5, size=n)
    ... )
    >>> df = pd.DataFrame({"gdp_growth": gdp_growth, "inflation": inflation})
    >>> result = sp.structural_break(df, y='gdp_growth', x=['inflation'])
    >>> type(result).__name__
    'StructuralBreakResult'
    """
    if data is None:
        raise ValueError("sp.structural_break: data is required")
    assert y is not None

    y_data, X_full, kept_names = _break_design(data, y, x, "structural_break")
    n = len(y_data)
    k = X_full.shape[1]
    if n <= k:
        raise DataInsufficient(
            f"structural_break: {n} observation(s) for {k} coefficient(s).",
            recovery_hint="Use a longer series or fewer regressors.",
        )

    # Full sample RSS
    beta_full = _lstsq(X_full, y_data, rcond=None)[0]
    rss_full = np.sum((y_data - X_full @ beta_full) ** 2)
    _refuse_exact_fit(y_data, float(rss_full), "structural_break")

    if method not in ("bai-perron", "chow", "sup-f", "global"):
        raise MethodIncompatibility(
            "method must be 'bai-perron', 'global', 'sup-f' or 'chow'"
        )
    if pvalue_method not in ("hansen", "simulate"):
        raise MethodIncompatibility("pvalue_method must be 'hansen' or 'simulate'")

    if vce not in ("nonrobust", "hc0", "hc1", "hac"):
        raise MethodIncompatibility("vce must be 'nonrobust', 'hc0', 'hc1' or 'hac'")
    partial = (
        break_vars is not None
        or vce != "nonrobust"
        or candidates is not None
        or hac_lags is not None
    )
    if partial and method not in ("chow", "sup-f"):
        raise MethodIncompatibility(
            "break_vars=, vce=, candidates= and hac_lags= apply to "
            "method='sup-f' / 'chow' only; the Bai-Perron procedures here "
            "assume every coefficient breaks and homoskedastic errors."
        )
    lags_hac = resolve_hac_lags(vce, hac_lags, n)
    if method == "global":
        if max_breaks is not None and int(max_breaks) < 1:
            raise MethodIncompatibility(
                f"structural_break: max_breaks must be at least 1, got "
                f"{max_breaks!r}.",
                recovery_hint="The fit without a break is always among the "
                "candidates BIC compares; pass max_breaks=1 or more.",
            )
        return _breakpoints_global(y_data, X_full, min_segment, max_breaks, rss_full)
    if partial:
        names = ["const"] + list(x or [])
        chosen = kept_names if break_vars is None else list(break_vars)
        unknown = [v for v in chosen if v not in names]
        if unknown or not chosen:
            raise MethodIncompatibility(
                f"break_vars {unknown or chosen} must be drawn from {names}"
            )
        omitted = [v for v in chosen if v not in kept_names]
        if omitted:
            raise MethodIncompatibility(
                f"break_vars {omitted} were omitted as collinear with the "
                "other regressors, so no break in their coefficients can be "
                "tested.",
                recovery_hint="Name the regressor that was kept instead.",
            )
        names = kept_names
        cols = [names.index(v) for v in dict.fromkeys(chosen)]
        return _sup_wald_break(
            y_data,
            X_full,
            cols,
            vce,
            min_segment,
            alpha,
            pvalue_method,
            rss_full,
            method,
            candidates=candidates,
            hac_lags=lags_hac,
        )

    if method == "chow" or method == "sup-f":
        # Sup-F test: find the single break maximizing F. Candidate break
        # points t (= size of the first regime) run from floor(min_segment*n)
        # to n - floor(min_segment*n) inclusive, clamped to [k+1, n-k-1] --
        # the strucchange::Fstats(from = min_segment) convention.
        best_f = -np.inf
        best_break = None
        f_stats = []
        t_from = max(int(np.floor(min_segment * n)), k + 1)
        t_to = min(n - int(np.floor(min_segment * n)), n - k - 1)
        if t_to < t_from:
            raise DataInsufficient(
                "structural_break: no admissible break date. The first "
                f"regime must hold between {t_from} and {t_to} of the {n} "
                f"observations (min_segment={min_segment}, {k} "
                "coefficient(s) per regime).",
                recovery_hint="Use a longer series, fewer regressors, or a "
                "min_segment below one half.",
            )

        for t in range(t_from, t_to + 1):
            # Segment 1
            X1, y1 = X_full[:t], y_data[:t]
            b1 = _lstsq(X1, y1, rcond=None)[0]
            rss1 = np.sum((y1 - X1 @ b1) ** 2)

            # Segment 2
            X2, y2 = X_full[t:], y_data[t:]
            b2 = _lstsq(X2, y2, rcond=None)[0]
            rss2 = np.sum((y2 - X2 @ b2) ** 2)

            rss_break = rss1 + rss2
            _refuse_exact_split(y_data, float(rss_break), t, "structural_break")
            denom = rss_break / max(n - 2 * k, 1)
            f_stat = ((rss_full - rss_break) / k) / max(denom, 1e-20)
            f_stats.append((t, f_stat))

            if f_stat > best_f:
                best_f = f_stat
                best_break = t

        # best_f is a supremum over candidate break points -> its null is the
        # Andrews (1993) sup-F law, NOT F(k, n-2k). Using the naive F CDF here
        # inflated the false-positive rate to ~35% on white noise.
        if pvalue_method == "hansen":
            # strucchange::Fstats / sctest: lambda from the integer range
            lam = ((n - t_from) * t_to) / (t_from * (n - t_to))
            if lam == 1:  # a single candidate date: an ordinary Chow test
                from .._deferred import stats as _st

                p_value = float(_st.f.sf(best_f, k, n - 2 * k))
            else:
                p_value = hansen_supf_pvalue(k * best_f, k, lam)
        else:
            p_value = _supf_pvalue(best_f, k, n, min_segment)
        selected_breaks = (
            [best_break] if p_value < alpha and best_break is not None else []
        )

        res = StructuralBreakResult(
            test_type="Sup-F" if method == "sup-f" else "Chow",
            break_dates=selected_breaks,
            f_stats=best_f,
            p_values=p_value,
            n_breaks=len(selected_breaks),
            rss_full=rss_full,
            rss_segments=None,
            bic=None,
            n_obs=n,
        )
        # Wald (chi2) scale: k * F -- strucchange::Fstats' statistic and
        # Stata ``estat sbsingle``'s supremum Wald; ``sup_break`` is the
        # maximising break point (size of the first regime) whether or not
        # it is significant.
        res.sup_wald = float(k * best_f)
        res.sup_break = best_break
        res.f_path = np.array([f for _, f in f_stats])
        res.candidate_breaks = np.array([t for t, _ in f_stats])
        return res

    # Bai-Perron sequential procedure (Bai 1997; Bai & Perron 1998, 2003)
    return _bai_perron_sequential(
        y_data, X_full, min_segment, max_breaks, alpha, rss_full
    )


def _sup_wald_break(
    y: np.ndarray,
    X: np.ndarray,
    cols: List[int],
    vce: str,
    min_segment: float,
    alpha: float,
    pvalue_method: str,
    rss_full: float,
    method: str,
    candidates: Optional[Any] = None,
    hac_lags: Optional[int] = None,
) -> "StructuralBreakResult":
    """Sup-F for a break in a subset of coefficients, optionally robust.

    At each candidate date ``t`` (size of the first regime) the model is
    augmented with ``D_t * X[:, cols]``, where ``D_t`` is one in the second
    regime, and the Wald statistic that those ``q`` coefficients are zero is
    computed with the requested covariance estimator. ``F = W / q``. With
    every coefficient breaking and ``vce='nonrobust'`` this is the Chow F of
    the split-sample formula.
    """
    n, k = X.shape
    q = len(cols)
    Z = X[:, cols]
    kk = k + q
    t_from = max(int(np.floor(min_segment * n)), kk + 1)
    t_to = min(n - int(np.floor(min_segment * n)), n - kk - 1)
    if t_to < t_from and candidates is None:
        raise MethodIncompatibility(
            "structural_break: too few observations for the trimming and the "
            "number of coefficients."
        )
    dates, t_from, t_to = resolve_candidates(candidates, n, kk, t_from, t_to)
    best_f, best_break = -np.inf, None
    f_stats = []
    for t in dates.tolist():
        d = (np.arange(n) >= t).astype(float)
        W = np.column_stack([X, Z * d[:, None]])
        WtW_inv = _pinv(W.T @ W)
        beta = WtW_inv @ (W.T @ y)
        e = y - W @ beta
        V = wald_covariance(W, e, WtW_inv, vce, hac_lags)
        b = beta[k:]
        wald = wald_or_nan(b, V[k:, k:])
        f_stat = wald / q
        f_stats.append((t, f_stat))
        if f_stat > best_f:
            best_f, best_break = f_stat, t

    if pvalue_method == "hansen":
        lam = ((n - t_from) * t_to) / (t_from * (n - t_to))
        if lam == 1:
            from .._deferred import stats as _st

            p_value = float(_st.f.sf(best_f, q, n - kk))
        else:
            p_value = hansen_supf_pvalue(q * best_f, q, lam)
    else:
        p_value = _supf_pvalue(best_f, q, n, min_segment)
    selected = [best_break] if p_value < alpha and best_break is not None else []
    res = StructuralBreakResult(
        test_type="Sup-F" if method == "sup-f" else "Chow",
        break_dates=selected,
        f_stats=best_f,
        p_values=p_value,
        n_breaks=len(selected),
        rss_full=rss_full,
        rss_segments=None,
        bic=None,
        n_obs=n,
    )
    for name, value in (
        ("sup_wald", float(q * best_f)),
        ("sup_break", best_break),
        ("f_path", np.array([f for _, f in f_stats])),
        ("candidate_breaks", np.array([t for t, _ in f_stats])),
        ("n_restrictions", q),
        ("vce", vce),
        ("hac_lags", hac_lags),
    ):
        setattr(res, name, value)
    return res


_BP_LEVELS = (0.10, 0.05, 0.025, 0.01)
_BP_EPS = (0.05, 0.10, 0.15, 0.20, 0.25)


def _bai_perron_sequential(
    y: np.ndarray,
    X: np.ndarray,
    min_segment: float,
    max_breaks: int,
    alpha: float,
    rss_full: float,
) -> "StructuralBreakResult":
    """Bai-Perron sequential procedure, as ``mbreaks::dosequa``.

    Pure structural change (every column of ``X`` breaks), homoskedastic
    errors without serial correlation and segment-specific regressor moments
    (``mbreaks`` ``robust = 0, prewhit = 0, hetdat = 1, hetvar = 0``).

    * ``h = floor(min_segment * n)``; ``min_segment`` must be one of the
      trimmings of the Bai-Perron tables (.05, .10, .15, .20, .25) and
      ``alpha`` one of their levels (.10, .05, .025, .01).
    * Step 0: the single break minimising the total SSR over dates
      ``h .. n - h`` (size of the first regime), tested by
      ``F = (T - 2q)(SSR_0 - SSR_1) / SSR_1`` against the sup F(1 | 0)
      critical value.
    * Step l (l breaks accepted): in every current segment of length
      ``T_j >= 2h`` the SSR-minimising split with regimes of at least ``h``
      observations (the same global ``h``) and its statistic on that segment;
      the largest is compared with the sup F(l + 1 | l) critical value
      and, if it exceeds it, its date is added. The procedure stops at the
      first non-rejection or at ``max_breaks`` breaks.
    """
    from ._break_tables import BP_SUPF_NEXT_CV

    n, q = X.shape
    eps = [e for e in _BP_EPS if abs(e - float(min_segment)) < 1e-12]
    if not eps:
        raise MethodIncompatibility(
            "method='bai-perron' uses the Bai-Perron critical-value tables, "
            "available for min_segment in (0.05, 0.10, 0.15, 0.20, 0.25); "
            f"got {min_segment}"
        )
    lev = [a for a in _BP_LEVELS if abs(a - float(alpha)) < 1e-12]
    if not lev:
        raise MethodIncompatibility(
            "method='bai-perron' uses the Bai-Perron critical-value tables, "
            "available for alpha in (0.10, 0.05, 0.025, 0.01); "
            f"got {alpha}"
        )
    if q > 10:
        raise MethodIncompatibility(
            "the Bai-Perron critical-value tables cover at most 10 breaking "
            f"regressors; got {q}",
            recovery_hint=(
                "Use method='global' or 'sup-f', or reduce the breaking regressors."
            ),
        )
    cv_row = BP_SUPF_NEXT_CV[eps[0]][lev[0]][q - 1]
    h = int(np.floor(eps[0] * n))
    if h <= q:
        raise DataInsufficient(
            "minimum segment size floor(min_segment * n) must exceed the "
            "number of regressors",
            recovery_hint="Use a larger min_segment or a longer series.",
        )
    m_max = min(int(max_breaks), n // h - 1, len(cv_row))
    if m_max < 1:
        raise DataInsufficient(
            "not enough observations for one break at this trimming",
            recovery_hint="Use a smaller min_segment or a longer series.",
        )
    rss = _segment_rss_table(y, X, h)

    def seg(a: int, b: int) -> float:  # SSR of observations a..b-1 (0-based)
        return float(rss[a, b - 1])

    def best_split(a: int, b: int) -> Any:
        """SSR-minimising split of observations a..b-1 and its statistic."""
        L = b - a
        best, date = np.inf, None
        for d in range(h, L - h + 1):  # first regime a..a+d-1
            v = seg(a, a + d) + seg(a + d, b)
            if v < best:
                best, date = v, d
        if date is None:
            raise DataInsufficient(
                f"structural_break: a segment of {L} observations has no "
                f"split leaving {h} on each side.",
                recovery_hint="Use a smaller min_segment or a longer series.",
            )
        ssr0 = seg(a, b)
        if not best > _EXACT_FIT**2 * float(y @ y):
            raise DataInsufficient(
                "structural_break: the two regimes split at observation "
                f"{a + date} fit the outcome exactly, so sup F has a "
                "zero denominator.",
                recovery_hint="The series has no residual variation within "
                "regimes; a break test needs noise to compare against.",
            )
        stat = (L - 2 * q) * (ssr0 - best) / best
        return a + date, float(stat)

    breaks: List[int] = []
    tests: List[Dict[str, Any]] = []
    for ell in range(0, m_max):
        edges = [0] + sorted(breaks) + [n]
        cands = []
        for j in range(len(edges) - 1):
            a, b = edges[j], edges[j + 1]
            if b - a >= 2 * h:
                d, st = best_split(a, b)
                cands.append((st, d, j))
        if not cands:
            break
        # first maximum, as which.max over segments in time order
        st, d, j = max(cands, key=lambda c: (c[0], -c[2]))
        cv = float(cv_row[ell])
        reject = bool(st >= cv)
        tests.append(
            {
                "ell": ell,
                "statistic": st,
                "critical_value": cv,
                "reject": reject,
                "segment": j,
                "date": d,
            }
        )
        if not reject:
            break
        breaks.append(d)

    break_dates = sorted(breaks)
    edges = [0] + break_dates + [n]
    rss_total = float(sum(seg(edges[i], edges[i + 1]) for i in range(len(edges) - 1)))
    # the Gaussian BIC of the partition, as method='global' and
    # strucchange::breakpoints report it: -2 logLik + df log n with
    # df = (q + 1)(m + 1), the coefficients and breaks plus the variance.
    # (Through 1.43.1 this was n log(RSS / n) + q (m + 1) log n, so the
    # same partition had two "BIC" values depending on the method.)
    bic_val = n * (np.log(rss_total) + 1.0 - np.log(n) + np.log(2.0 * np.pi)) + (
        q + 1
    ) * (len(break_dates) + 1) * np.log(n)
    # statistics / critical values of the accepted steps, in the
    # chronological order of the breaks they added
    accepted = sorted((t for t in tests if t["reject"]), key=lambda t: t["date"])
    res = StructuralBreakResult(
        test_type="Bai-Perron",
        break_dates=break_dates,
        f_stats=[t["statistic"] for t in accepted] or None,
        p_values=None,
        n_breaks=len(break_dates),
        rss_full=rss_full,
        rss_segments=rss_total,
        bic=bic_val,
        n_obs=n,
    )
    res.critical_values = [t["critical_value"] for t in accepted] or None
    res.sequential_tests = tests
    res.min_segment_size = h
    return res


def _segment_rss_table(y: np.ndarray, X: np.ndarray, h: int) -> np.ndarray:
    """RSS[i, j] of the OLS fit on observations i..j (0-based, inclusive).

    Computed for every start i by recursive least squares (the recursive
    residuals of the segment, as ``strucchange::breakpoints`` does), so the
    whole triangle costs O(n^2 k^2). Entries with fewer than k + 1
    observations are NaN; only segments of length >= h are ever used.
    """
    n, k = X.shape
    rss = np.full((n, n), np.nan)
    for i in range(0, n - h + 1):
        Xi, yi = X[i : i + k], y[i : i + k]
        try:
            P = np.linalg.inv(Xi.T @ Xi)
        except np.linalg.LinAlgError:
            P = None
        if P is None:
            # singular start (e.g. constant regressor over k points): fall
            # back to direct fits for this start
            for j in range(i + k, n):
                Xs, ys = X[i : j + 1], y[i : j + 1]
                b = _lstsq(Xs, ys, rcond=None)[0]
                rss[i, j] = float(np.sum((ys - Xs @ b) ** 2))
            continue
        b = P @ (Xi.T @ yi)
        acc = float(np.sum((yi - Xi @ b) ** 2))  # exactly 0 for k points
        rss[i, i + k - 1] = acc
        for j in range(i + k, n):
            x = X[j]
            f = 1.0 + x @ P @ x
            e = y[j] - x @ b
            acc += e * e / f
            rss[i, j] = acc
            Px = P @ x
            P = P - np.outer(Px, Px) / f
            b = b + Px * (e / f)
    return rss


def _breakpoints_global(
    y: np.ndarray,
    X: np.ndarray,
    min_segment: float,
    max_breaks: Optional[int],
    rss_full: float,
) -> "StructuralBreakResult":
    """Bai-Perron global minimisation, as ``strucchange::breakpoints``.

    Minimum segment size ``h = floor(min_segment * n)`` (or ``min_segment``
    itself when >= 1); for m = 1..M the optimal partition minimises the total
    RSS by dynamic programming; the number of breaks minimises
    ``BIC = -2 logL + (k + 1)(m + 1) log n`` with
    ``logL = -n/2 (log RSS + 1 - log n + log 2 pi)``.
    Break points are the index (1-based) of the last observation of each
    regime, i.e. the size of the preceding regimes.
    """
    n, k = X.shape
    h = int(np.floor(min_segment * n)) if min_segment < 1 else int(min_segment)
    if h <= k:
        raise DataInsufficient(
            "minimum segment size must be greater than the number of regressors"
        )
    if h > n // 2:
        raise DataInsufficient(
            "minimum segment size must be smaller than half the number of "
            "observations"
        )
    M = int(np.ceil(n / h)) - 2
    if max_breaks is not None:
        M = max(1, min(int(max_breaks), M))
    rss = _segment_rss_table(y, X, h)

    def seg(a: int, b: int) -> float:  # 1-based inclusive a..b
        return float(rss[a - 1, b - 1])

    # table[m][i]: optimal RSS of observations 1..i with m breaks, and the
    # position of the last of those breaks (1-based end of regime m).
    idx = np.arange(h, n - h + 1)
    table_rss = {1: {i: seg(1, i) for i in idx}}
    table_arg: dict = {1: {}}
    for m in range(2, M + 1):
        table_rss[m], table_arg[m] = {}, {}
        for i in range(m * h, n - h + 1):
            best, arg = np.inf, None
            for j in range((m - 1) * h, i - h + 1):
                prev = table_rss[m - 1].get(j, np.nan)
                v = prev + seg(j + 1, i)
                if np.isfinite(v) and v < best:
                    best, arg = v, j
            table_rss[m][i], table_arg[m][i] = best, arg

    def extract(m: int) -> list:
        best, opt = np.inf, None
        for i in idx:
            prev = table_rss[m].get(int(i), np.nan)
            v = prev + seg(int(i) + 1, n)
            if np.isfinite(v) and v < best:
                best, opt = v, int(i)
        bps = [opt]
        for mm in range(m, 1, -1):
            bps.insert(0, table_arg[mm][bps[0]])
        return bps

    rss_by_m = [float(seg(1, n))]
    bps_by_m: list = [[]]
    for m in range(1, M + 1):
        bps = extract(m)
        edges = [0] + bps + [n]
        rss_by_m.append(
            float(sum(seg(edges[q] + 1, edges[q + 1]) for q in range(len(edges) - 1)))
        )
        bps_by_m.append(bps)
        # log(RSS) below: an exact fit has no likelihood to compare
        _refuse_exact_split(y, rss_by_m[-1], bps[-1], "structural_break")
    bic = [
        n * (np.log(r) + 1 - np.log(n) + np.log(2 * np.pi))
        + (k + 1) * (m + 1) * np.log(n)
        for m, r in enumerate(rss_by_m)
    ]
    m_star = int(np.argmin(bic))
    res = StructuralBreakResult(
        test_type="Bai-Perron (global, BIC)",
        break_dates=list(bps_by_m[m_star]),
        f_stats=None,
        p_values=None,
        n_breaks=m_star,
        rss_full=rss_full,
        rss_segments=rss_by_m[m_star],
        bic=float(bic[m_star]),
        n_obs=n,
    )
    res.rss_by_breaks = np.array(rss_by_m)
    res.bic_by_breaks = np.array(bic)
    res.breaks_by_m = bps_by_m
    res.min_segment_size = h
    return res


def _bm_linear_crossing_pvalue(x: float) -> float:
    """P(sup_{0<t<=1} |W(t)| / (1 + 2t) > x) for standard Brownian motion W.

    Closed-form crossing probability of the linear boundaries
    ``+-x (1 + 2t)``, as evaluated by ``strucchange::pvalue.efp`` (Brownian
    motion, max functional; that function also switches to ``1 - 0.1465 x``
    below x = 0.3, reproduced here).
    """
    from .._deferred import norm

    if x < 0.3:
        return float(1.0 - 0.1465 * x)
    p = 2.0 * (
        norm.sf(3.0 * x)
        + np.exp(-4.0 * x * x) * (norm.cdf(x) + norm.cdf(5.0 * x) - 1.0)
        - np.exp(-16.0 * x * x) * norm.sf(x)
    )
    return float(min(max(p, 0.0), 1.0))


@lru_cache(maxsize=32)
def _bde_boundary(alpha: float) -> float:
    """Boundary coefficient a with crossing probability alpha (5%: 0.9479)."""
    from scipy.optimize import brentq

    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility("alpha must lie in (0, 1)")
    return float(
        brentq(lambda a: _bm_linear_crossing_pvalue(a) - alpha, 0.3, 20.0, xtol=1e-14)
    )


def cusum_test(
    data: pd.DataFrame,
    y: str,
    x: Optional[List[str]] = None,
    alpha: float = 0.05,
    method: str = "recursive",
    *,
    bandwidth: float = 0.15,
    rescale: bool = True,
    functional: str = "max",
) -> Dict[str, Any]:
    """
    CUSUM and other fluctuation tests for parameter stability.

    Tests H0: parameters are stable vs H1: parameter shift.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Dependent variable.
    x : list of str, optional
        Regressors.
    alpha : float, default 0.05
    method : str, default 'recursive'
        ``'recursive'`` and ``'ols'``: which residuals are cumulated.
        ``'recursive'`` is the test of Brown, Durbin and Evans on
        one-step-ahead prediction errors. ``'ols'`` is the test of Ploberger
        and Kramer on the residuals of the full-sample fit, ``cumsum(e) / (s
        sqrt(n))`` with ``s**2 = RSS / (n - k)``; its limit is a Brownian
        bridge, so the boundary is a constant (1.358 at 5%). This is
        ``strucchange::efp(type="OLS-CUSUM")`` and Stata's ``estat sbcusum,
        ols``. statsmodels' ``breaks_cusumolsresid`` divides the residual sum
        of squares by ``n`` unless ``ddof=k`` is passed.

        ``'recursive-estimates'``: the fluctuation test of Ploberger,
        Kraemer and Kontrus [@ploberger1989new] on the difference between
        the estimates of the first ``t`` observations and of all of them
        (``efp(type="RE")``). ``'moving-estimates'``: the same with a
        rolling window (``efp(type="ME")`` [@chu1995mosum]).
        ``'ols-mosum'``: sums of the full-sample residuals over a rolling
        window (``efp(type="OLS-MOSUM")``). The estimates tests also see
        changes in slopes that leave the mean of the residuals alone.
    bandwidth : float, default 0.15
        Window of ``'moving-estimates'`` and ``'ols-mosum'`` as a share of
        the sample (``h`` of ``efp``).
    rescale : bool, default True
        Standardise the estimates with the second moments of the rows they
        come from; ``False`` uses those of the whole sample (``rescale`` of
        ``efp``).
    functional : {'max', 'range'}, default 'max'
        ``'max'``: the largest absolute value over time and coefficients.
        ``'range'``: the largest range over time, for
        ``'recursive-estimates'`` only.

    Returns
    -------
    dict
        For ``method='ols'``: ``'cusum'`` (the scaled partial sums, one per
        observation), ``'statistic'`` and ``'max_cusum'`` (their largest
        absolute value), ``'p_value'`` (from the law of the supremum of a
        Brownian bridge), ``'critical_value'`` (a constant),
        ``'boundary_coef'`` (the same number), ``'reject'``, ``'n_obs'``
        and ``'method'``. For ``method='recursive'``:

        Keys: ``'cusum'`` (standardised CUSUM path of the recursive
        residuals, ``strucchange::efp(type = "Rec-CUSUM")$process`` without
        its leading 0), ``'max_cusum'`` (its supremum in absolute value),
        ``'statistic'`` (``max_s |cusum_s| / (1 + 2 s / m)``, the statistic
        of ``strucchange::sctest`` and Stata ``estat sbcusum``),
        ``'p_value'`` (Brownian-motion crossing probability of that
        statistic), ``'boundary_coef'`` (``a`` solving crossing probability
        = ``alpha``; 0.9479 at 5%),
        ``'critical_value'`` (the Brown-Durbin-Evans crossing **boundary**,
        an array ``a * [1 + 2 s / (n - k)]`` that widens from ``a`` to ``3a``
        across the sample -- *not* a constant), ``'reject'`` (True if the path
        crosses that boundary anywhere), and ``'n_obs'``.

        For the other methods ``'process'`` (a DataFrame, one column per
        coefficient, indexed by the last observation used), ``'statistic'``,
        ``'p_value'``, ``'critical_value'``, ``'reject'``, ``'window'``,
        ``'n_obs'`` and ``'method'``.

    Notes
    -----
    P-values of the estimates tests come from the limit, independent
    Brownian bridges (one per coefficient). For the windowed methods that
    limit has no closed form and is simulated (20,000 paths, fixed seed,
    error about 0.0015 at 0.05); ``strucchange`` interpolates a published
    table, whose p-values stop at 0.01 and are rough above 0.2.

    This is the recursive-residual CUSUM of Brown, Durbin & Evans (1975), as
    in R's ``strucchange::efp(type="Rec-CUSUM")``. Its boundary is linear in
    the recursion index with coefficient ``a`` (0.948 at the 5% level), not
    the constant sup\\|Brownian-bridge\\| value (1.358) that belongs to the
    OLS-CUSUM of Ploberger & Kramer (1992).

    References
    ----------
    brown1975techniques, ploberger1992cusum, ploberger1989new, chu1995mosum

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> x = rng.normal(size=n)
    >>> y = 1.0 + 0.5 * x + rng.normal(scale=0.5, size=n)  # stable relation
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.cusum_test(df, y="y", x=["x"])
    >>> sorted(res.keys())  # doctest: +NORMALIZE_WHITESPACE
    ['boundary_coef', 'critical_value', 'cusum', 'max_cusum', 'method',
     'n_obs', 'p_value', 'reject', 'statistic']
    >>> ols = sp.cusum_test(df, y="y", x=["x"], method="ols")
    >>> round(ols["critical_value"], 3)
    1.358
    >>> re = sp.cusum_test(df, y="y", x=["x"], method="recursive-estimates")
    >>> list(re["process"].columns), bool(re["reject"])
    (['Intercept', 'x'], False)
    >>> res["n_obs"]
    120
    >>> bool(res["reject"])
    False
    """
    y_data, X_data, _ = _break_design(data, y, x, "cusum_test")
    n = len(y_data)
    k = X_data.shape[1]

    estimates = ("recursive-estimates", "moving-estimates", "ols-mosum")
    if method not in ("recursive", "ols", *estimates):
        raise MethodIncompatibility(
            "cusum_test: method must be 'recursive', 'ols', "
            f"{', '.join(map(repr, estimates))}, got {method!r}.",
            recovery_hint="'ols' is the usual CUSUM test on residuals.",
        )
    if functional not in ("max", "range"):
        raise MethodIncompatibility(
            f"cusum_test: functional must be 'max' or 'range', got {functional!r}.",
            recovery_hint="'range' is for method='recursive-estimates'.",
        )
    if method in ("recursive", "ols") and functional != "max":
        raise MethodIncompatibility(
            f"cusum_test: functional={functional!r} is for "
            "method='recursive-estimates'.",
            recovery_hint="Drop functional=.",
        )
    if n <= k + 1:
        raise DataInsufficient(
            f"cusum_test: {n} observation(s) for {k} coefficient(s).",
            recovery_hint="Use a longer series or fewer regressors.",
        )
    beta = _lstsq(X_data, y_data, rcond=None)[0]
    e = y_data - X_data @ beta
    _refuse_exact_fit(y_data, float(e @ e), "cusum_test")
    if method in estimates:
        from ._fluctuation_process import fluctuation_process

        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"cusum_test: alpha must lie in (0, 1); got {alpha!r}.",
                recovery_hint="0.05 is usual.",
            )
        out = fluctuation_process(
            X_data, y_data, method, bandwidth, bool(rescale), functional, alpha
        )
        names = (
            ["residuals"] if method == "ols-mosum" else ["Intercept", *(list(x or []))]
        )
        path = pd.DataFrame(out["process"], index=out.pop("index"), columns=names)
        return {**out, "process": path, "n_obs": n, "method": method}
    if method == "ols":
        from scipy.stats import kstwobign

        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"sp.cusum_test: alpha must lie in (0, 1); got {alpha!r}."
            )
        s = np.sqrt(float(e @ e) / (n - k))
        path = np.cumsum(e) / (s * np.sqrt(n))
        ols_stat = float(np.max(np.abs(path)))
        crit = float(kstwobign.isf(alpha))
        return {
            "cusum": path,
            "max_cusum": ols_stat,
            "critical_value": crit,
            "boundary_coef": crit,
            "statistic": ols_stat,
            "p_value": float(kstwobign.sf(ols_stat)),
            "reject": bool(ols_stat > crit),
            "n_obs": n,
            "method": "ols",
        }

    # Recursive residuals
    rec_resid_values: list[float] = []
    for t in range(k, n):
        Xt = X_data[:t]
        yt = y_data[:t]
        bt = _lstsq(Xt, yt, rcond=None)[0]
        pred = X_data[t] @ bt
        resid = y_data[t] - pred
        ft = 1 + X_data[t] @ np.linalg.solve(Xt.T @ Xt, X_data[t])
        rec_resid_values.append(float(resid / np.sqrt(max(ft, 1e-10))))

    rec_resid = np.array(rec_resid_values)
    sigma = np.std(rec_resid, ddof=1)
    m = rec_resid.size  # number of recursive residuals = n - k

    # Standardised CUSUM path of the recursive residuals (Brown, Durbin &
    # Evans 1975). W_t = (1/s) * sum_{j<=t} w_j; dividing by sqrt(m) puts it
    # in the units of the BDE boundary computed just below.
    cusum = np.cumsum(rec_resid) / (sigma * np.sqrt(m))
    max_cusum = float(np.max(np.abs(cusum)))

    # The Brown-Durbin-Evans crossing boundary is LINEAR in the recursion
    # index, not a constant:
    #   |W_t| > a * [sqrt(m) + 2 (t - k) / sqrt(m)]
    #   <=>  |cusum_t| > a * [1 + 2 s / m],   s = 1, ..., m.
    # The previous code compared ``max|cusum|`` against a constant 1.358; that
    # value is the sup|Brownian-bridge| critical value for the OLS-CUSUM
    # (Ploberger & Kramer 1992), a *different* test. Applied to the
    # recursive-residual CUSUM it over-rejected late breaks (true boundary
    # widens to 3a at the sample end) and under-rejected early ones. The BDE
    # boundary coefficient ``a`` solves P(crossing) = alpha (1.1430, 0.9479,
    # 0.8499 at 1%, 5%, 10%; hard-coded values rounded to three decimals,
    # used for any alpha, were replaced by this root in 1.28.x).
    a = _bde_boundary(float(alpha))
    s = np.arange(1, m + 1)
    boundary = a * (1.0 + 2.0 * s / m)
    # Test statistic: sup_s |cusum_s| / (1 + 2 s / m) (strucchange ``sctest``
    # statistic S, Stata ``estat sbcusum`` statistic), and its p-value from
    # the boundary-crossing probability of standard Brownian motion.
    stat = float(np.max(np.abs(cusum) / (1.0 + 2.0 * s / m)))

    return {
        "cusum": cusum,
        "max_cusum": max_cusum,
        # Per-recursion BDE crossing boundary (array). Replaces the old scalar
        # 1.358, which was the wrong (Brownian-bridge) critical value.
        "critical_value": boundary,
        "boundary_coef": a,
        "statistic": stat,
        "p_value": _bm_linear_crossing_pvalue(stat),
        "reject": bool(np.any(np.abs(cusum) > boundary)),
        "n_obs": n,
        "method": "recursive",
    }
