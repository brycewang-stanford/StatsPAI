"""
Generalized estimating equations (Liang and Zeger 1986).

``sp.gee`` fits a marginal mean model ``g(E[y_it | x_it]) = x_it'b`` to
clustered or longitudinal data. The regression coefficients are consistent
whenever the mean model is right; the working correlation only buys
efficiency, and the sandwich covariance stays valid when it is wrong. It is
the population-averaged counterpart of the random-effects models in
``sp.multilevel``: Stata ``xtgee`` / ``xtreg, pa``, R ``gee::gee`` and
``geepack::geeglm``.

The moment estimators of the scale and of the working correlation follow
Liang and Zeger [@liang1986longitudinal]. The two reference implementations
differ in one divisor, exposed as ``dof_correction``: R ``gee`` divides by
``N - p`` (and by ``pairs - p``), Stata ``xtgee`` by ``N`` (and ``pairs``)
unless its ``nmp`` option is given.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._default_change import external_stacklevel as _stacklevel
from .._input_validation import missing_named_columns, offset_rule
from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core.results import EconometricResults
from ..core.utils import create_design_matrices
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ..exceptions import warn as _sp_warn
from ._glm_fit import _mu_in_support, irls
from .glm import (
    FAMILIES,
    IdentityLink,
    LogLink,
    NegativeBinomial,
    _get_link,
    require_outcome_in_support,
)

_CORSTR = {
    "independence": "independence",
    "independent": "independence",
    "ind": "independence",
    "exchangeable": "exchangeable",
    "exch": "exchangeable",
    "exc": "exchangeable",
    "ar1": "ar1",
    "ar": "ar1",
    "ar-m": "ar-m",
    "arm": "ar-m",
    "unstructured": "unstructured",
    "uns": "unstructured",
}


_AR_ORDER = re.compile(r"^ar[\s_(-]*(\d+)\)?$")


def _read_corstr(corstr: Any) -> Tuple[str, int]:
    """``(structure, order)``; ``'ar2'`` / ``'ar 2'`` is ``('ar', 2)``."""
    key = str(corstr).strip().lower()
    order = _AR_ORDER.match(key)
    if order is not None and int(order.group(1)) >= 2:
        return "ar", int(order.group(1))
    kind = _CORSTR.get("ar1" if order is not None and order.group(1) == "1" else key)
    if kind is None:
        raise MethodIncompatibility(
            f"gee: corstr={corstr!r} is not one of 'independence', "
            "'exchangeable', 'ar1', 'ar2' ('ar3', ...), 'ar-m', 'unstructured'.",
            recovery_hint="Stata corr(ar 2) is corstr='ar2'.",
            diagnostics={"corstr": corstr},
        )
    return kind, 1


def _ar_autocorrelations(first: np.ndarray, m: int) -> np.ndarray:
    """Autocorrelations at lags ``0 .. m-1`` of the AR(k) process whose
    first ``k`` ones are ``first`` (Yule-Walker, then the recursion)."""
    k = len(first)
    head = np.r_[1.0, first]
    lag = np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    try:
        phi = np.linalg.solve(head[lag], first)
    except np.linalg.LinAlgError:
        return np.full(m, np.nan)
    out = list(head)
    for _ in range(k + 1, m):
        out.append(float(np.dot(phi, out[-1 : -k - 1 : -1])))
    return np.asarray(out[:m], dtype=float)


def _working_correlation(kind: str, alpha: Any, pos: np.ndarray) -> np.ndarray:
    """Working correlation of a cluster observed at the positions ``pos``.

    The autoregressive structures depend on the distances between the
    positions only; the unstructured one takes their rows and columns out of
    the matrix ``alpha``.
    """
    m = len(pos)
    if kind == "independence" or m == 1:
        return np.eye(m)
    if kind == "exchangeable":
        R = np.full((m, m), float(alpha))
        np.fill_diagonal(R, 1.0)
        return R
    if kind == "unstructured":
        return np.asarray(np.asarray(alpha, dtype=float)[np.ix_(pos, pos)])
    lag = np.abs(np.subtract.outer(pos, pos))
    if kind in ("ar1", "ar-m"):
        return np.asarray(float(alpha) ** lag, dtype=float)
    span = int(lag.max()) + 1
    return np.asarray(_ar_autocorrelations(np.asarray(alpha), span)[lag])


def _lagged_products(r: np.ndarray, pos: np.ndarray, j: int) -> np.ndarray:
    """Products of the residuals of one cluster ``j`` positions apart."""
    if len(r) and pos[-1] - pos[0] == len(r) - 1:  # no gap
        return np.asarray(r[:-j] * r[j:])
    # positions are increasing: the partner of row i, if it was observed
    partner = np.searchsorted(pos, pos + j)
    inside = partner < len(pos)
    first = np.flatnonzero(inside)
    second = partner[inside]
    hit = pos[second] == pos[first] + j
    return np.asarray(r[first[hit]] * r[second[hit]])


def _estimate_alpha(
    kind: str,
    resid: List[np.ndarray],
    positions: List[np.ndarray],
    phi: float,
    p: int,
    correct: bool,
    order: int = 1,
) -> Any:
    """Moment estimator of the working-correlation parameters.

    ``resid`` holds the Pearson residuals cluster by cluster and
    ``positions`` the place of each on the time axis (integers, increasing
    within a cluster).
    """
    if kind == "independence":
        return 0.0
    if kind == "exchangeable":
        num = 0.0
        pairs = 0.0
        for r in resid:
            m = len(r)
            num += (r.sum() ** 2 - (r**2).sum()) / 2.0
            pairs += m * (m - 1) / 2.0
        denom = pairs - (p if correct else 0)
        if denom <= 0:
            raise DataInsufficient(
                "gee: no within-cluster pairs left to estimate the "
                "exchangeable correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(num / (denom * phi))
    if kind == "ar-m":
        # R gee's "AR-M" with M = 1: each cluster's mean lag-one product
        # over each cluster's mean square, summed across clusters. The
        # scale cancels and there is no degrees-of-freedom term. On a
        # balanced panel it is the pooled moment below without the
        # correction; with unequal cluster sizes short clusters count for
        # more here than there.
        top = 0.0
        bottom = 0.0
        n_pairs = 0
        for r, pos in zip(resid, positions):
            products = _lagged_products(r, pos, 1)
            if len(products):
                top += float(np.sum(products)) / len(products)
                n_pairs += len(products)
            bottom += float(np.sum(r**2)) / len(r)
        if n_pairs == 0:
            raise DataInsufficient(
                "gee: no adjacent within-cluster pairs to estimate the AR(1) "
                "correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(top / bottom)
    if kind == "ar1":
        num = 0.0
        pairs = 0.0
        for r, pos in zip(resid, positions):
            products = _lagged_products(r, pos, 1)
            num += float(np.sum(products))
            pairs += len(products)
        denom = pairs - (p if correct else 0)
        if denom <= 0:
            raise DataInsufficient(
                "gee: no adjacent within-cluster pairs to estimate the AR(1) "
                "correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(num / (denom * phi))
    if kind == "ar":
        # Stata xtgee, corr(ar k): the pooled moment at each of the first k
        # lags; the correlations further out follow from Yule-Walker
        out = np.empty(order)
        for j in range(1, order + 1):
            lagged = [_lagged_products(r, q, j) for r, q in zip(resid, positions)]
            num = sum(float(np.sum(v)) for v in lagged)
            denom = sum(len(v) for v in lagged) - (p if correct else 0)
            if denom <= 0:
                raise DataInsufficient(
                    f"gee: no within-cluster pairs {j} positions apart to "
                    f"estimate the AR({order}) correlation.",
                    recovery_hint="Use a lower order or corstr='independence'.",
                )
            out[j - 1] = num / (denom * phi)
        return out
    # unstructured: one correlation per pair of positions, from the clusters
    # observed at both
    m_max = 1 + max(int(pos[-1]) for pos in positions)
    num_m = np.zeros((m_max, m_max))
    cnt = np.zeros((m_max, m_max))
    for r, pos in zip(resid, positions):
        block = np.ix_(pos, pos)
        num_m[block] += np.outer(r, r)
        cnt[block] += 1.0
    denom_m = cnt - (p if correct else 0)
    short = np.triu((cnt > 0) & (denom_m <= 0), k=1)
    if np.any(short):
        i, j = (int(v[0]) for v in np.nonzero(short))
        raise DataInsufficient(
            f"gee: {int(short.sum())} pair(s) of positions are observed "
            f"together in no more than {p} cluster(s), the number of "
            f"coefficients (positions {i + 1} and {j + 1}: "
            f"{int(cnt[i, j])}), so their correlation cannot be estimated "
            "with the N - p divisor.",
            recovery_hint="Use dof_correction=False (Stata xtgee's divisor) or "
            "a structure with fewer parameters, such as "
            "corstr='exchangeable'.",
            diagnostics={"n_pairs": int(short.sum())},
        )
    # a pair of positions no cluster is observed at has no estimate. It is
    # NaN, not zero; no cluster's working correlation reads it.
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(cnt > 0, num_m / (denom_m * phi), np.nan)
    np.fill_diagonal(R, 1.0)
    return (R + R.T) / 2.0


def _time_axis(times: pd.Series) -> Tuple[np.ndarray, bool]:
    """``(values, numeric)``: the time column as sortable numbers.

    Dates, strings and categories are replaced by their rank among the
    distinct times of the sample (a category's declared order), so that
    calendar months, whose lengths differ, are equally spaced.
    """
    if isinstance(times.dtype, pd.CategoricalDtype):
        return np.unique(times.cat.codes, return_inverse=True)[1].astype(float), False
    if pd.api.types.is_numeric_dtype(times.dtype):
        return times.to_numpy(dtype=float), True
    return np.asarray(pd.factorize(times, sort=True)[0], dtype=float), False


_GAPS = ("drop", "lag", "position")


def _modal_spacing(steps: np.ndarray) -> float:
    """The most frequent spacing (the smallest of several equally frequent)."""
    grain = float(np.max(steps)) * 1e-9
    values, counts = np.unique(np.round(steps / grain), return_counts=True)
    return float(values[np.argmax(counts)] * grain)


@dataclass
class _Positions:
    """Where the rows sit on the time axis, and what had to be left out."""

    pos: np.ndarray  # integer position of each row that is kept
    keep: np.ndarray  # mask of the rows kept
    labels: Optional[List[Any]] = None  # times behind the unstructured matrix
    spacing: Optional[float] = None
    n_gap_groups: int = 0


def _positions(
    kind: str,
    codes: np.ndarray,
    times: Optional[pd.Series],
    gaps: str,
    time_name: Optional[str],
    label: str,
) -> _Positions:
    """Positions of the rows, which are sorted by cluster and time."""
    n = len(codes)
    everyone = np.ones(n, dtype=bool)
    new = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.flatnonzero(new)
    rank = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    if kind in ("independence", "exchangeable"):
        return _Positions(rank, everyone)
    if times is None:
        sizes = np.diff(np.r_[starts, n])
        if sizes.min() != sizes.max():
            _sp_warn(
                StatsPAIWarning,
                f"gee: corstr={label!r} without time=, and the clusters have "
                f"between {sizes.min()} and {sizes.max()} rows. The j-th row of "
                "every cluster is taken as period j and the rows as "
                "consecutive; if some clusters start late or skip a period "
                "the working correlation mixes different periods.",
                recovery_hint="Pass time= so that the rows are aligned by period.",
                diagnostics={
                    "cluster_size_min": int(sizes.min()),
                    "cluster_size_max": int(sizes.max()),
                },
                stacklevel=_stacklevel() + 1,
            )
        return _Positions(rank, everyone)

    value, _ = _time_axis(times)
    within = ~new[1:]
    steps = np.diff(value)[within]
    if np.any(steps <= 0):
        at = int(np.flatnonzero(within & (np.diff(value) <= 0))[0])
        raise MethodIncompatibility(
            f"gee: {int(np.sum(steps <= 0))} row(s) repeat a value of "
            f"{time_name!r} within a cluster (first: {times.iloc[at]!r}); "
            f"corstr={label!r} needs one row per cluster and period.",
            recovery_hint="Aggregate or drop the duplicates, or use "
            "corstr='exchangeable'.",
            diagnostics={"n_duplicates": int(np.sum(steps <= 0))},
        )
    if kind == "unstructured":
        # Stata xtgee, corr(unstructured): one row and column per distinct
        # time of the sample, however these are spaced
        first, pos = np.unique(value, return_index=True, return_inverse=True)[1:]
        return _Positions(
            np.asarray(pos, dtype=int),
            everyone,
            labels=[times.iloc[int(i)] for i in first],
        )
    if gaps == "position" or not len(steps):
        return _Positions(rank, everyone)

    unit = _modal_spacing(steps)
    ratio = steps / unit
    regular = np.abs(ratio - 1.0) <= 1e-6
    if np.all(regular):
        return _Positions(rank, everyone, spacing=unit)
    group = np.cumsum(new) - 1
    if gaps == "lag":
        whole = np.rint(ratio)
        if np.any(np.abs(ratio - whole) > 1e-6) or np.any(whole < 1):
            raise MethodIncompatibility(
                f"gee: gaps='lag' measures distances in units of the most "
                f"frequent spacing of {time_name!r} ({unit:g}), and some "
                "spacings are not whole multiples of it.",
                recovery_hint="Recode time= in whole periods, or use "
                "gaps='position' to treat the rows as consecutive.",
                diagnostics={"modal_spacing": unit},
            )
        jump = np.zeros(n, dtype=int)
        jump[1:][within] = whole.astype(int)
        total = np.cumsum(jump)
        return _Positions(total - total[starts][group], everyone, spacing=unit)
    # gaps == "drop": Stata xtgee leaves out the panels that have a gap
    bad = np.zeros(len(starts), dtype=bool)
    bad[group[1:][within][~regular]] = True
    keep = ~bad[group]
    n_bad = int(bad.sum())
    options = (
        "gaps='lag' keeps them, with correlations at the actual distance in "
        "time; gaps='position' treats their rows as consecutive (Stata's "
        "force option)."
    )
    if len(starts) - n_bad < 2:
        raise DataInsufficient(
            f"gee: {n_bad} of {len(starts)} clusters are not observed every "
            f"{unit:g} unit(s) of {time_name!r}, which leaves "
            f"{len(starts) - n_bad} to fit corstr={label!r} on.",
            recovery_hint=options,
            diagnostics={"n_groups_dropped": n_bad, "modal_spacing": unit},
        )
    _sp_warn(
        StatsPAIWarning,
        f"gee: observations not equally spaced: {n_bad} of {len(starts)} "
        f"clusters ({int(np.sum(~keep))} rows) have a gap in {time_name!r} "
        f"(modal spacing {unit:g}) and are left out of the corstr={label!r} "
        "fit, as in Stata xtgee.",
        recovery_hint=options,
        diagnostics={
            "n_groups_dropped": n_bad,
            "n_obs_dropped": int(np.sum(~keep)),
            "modal_spacing": unit,
        },
        stacklevel=_stacklevel() + 1,
    )
    return _Positions(rank[keep], keep, spacing=unit, n_gap_groups=n_bad)


@records_call("gee")
@offset_rule("gee", drop=False)
def gee(
    formula: str,
    data: pd.DataFrame,
    id: str,
    family: str = "gaussian",
    link: Optional[str] = None,
    corstr: str = "independence",
    time: Optional[str] = None,
    vce: str = "robust",
    dof_correction: bool = True,
    scale: Optional[float] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    ssc: str = "r",
    offset: Optional[str] = None,
    exposure: Optional[str] = None,
    nb_alpha: Optional[float] = None,
    gaps: Literal["drop", "lag", "position"] = "drop",
) -> EconometricResults:
    """
    Generalized estimating equations for clustered and longitudinal data.

    Fits the population-averaged model ``g(E[y | x]) = x'b`` with a working
    correlation inside each cluster and reports the cluster-robust sandwich
    covariance, which is valid whether or not the working correlation is
    right. Equivalent to R ``gee::gee(formula, id=, family=, corstr=)`` and
    Stata ``xtgee y x, family() link() corr()``.

    Parameters
    ----------
    formula : str
        Model formula, e.g. ``"y ~ treat + x"``. Factors (``C(g)``),
        interactions and transformations are allowed.
    data : pd.DataFrame
        One row per observation. Rows with a missing value in the formula,
        ``id`` or ``time`` are dropped.
    id : str
        Cluster identifier (subject, village, mouse). Observations of a
        cluster need not be contiguous.
    family : {"gaussian", "binomial", "poisson", "gamma", "inverse_gaussian", \
"negative_binomial"}, default "gaussian"
        Variance function of the marginal model. ``"negative_binomial"``
        is ``mu + nb_alpha mu^2`` with a known ``nb_alpha``. A binomial
        outcome must lie in [0, 1], a Poisson or negative binomial one must
        be non-negative.
    link : str, optional
        Link function; the family's canonical link when omitted.
    corstr : {"independence", "exchangeable", "ar1", "ar2", "ar-m", \
"unstructured"}
        Working correlation. ``"independence"`` gives the pooled GLM point
        estimates with a cluster-robust covariance. ``"ar1"`` and
        ``"ar-m"`` are the same AR(1) structure with Stata's and R
        ``gee``'s estimator of its parameter (see Notes). ``"ar2"``,
        ``"ar3"`` ... are Stata's ``corr(ar 2)``, ``corr(ar 3)``.
    time : str, optional
        Period of each observation. It places the rows on a common time
        axis, so that a cluster that enters late is compared with the others
        in the same periods: the ``"unstructured"`` correlation has one row
        and column per distinct time of the sample, and the autoregressive
        ones go by the distance in time (see ``gaps``). Dates, strings and
        categories count by their rank among the times of the sample.
        Without it the ``j``-th row of every cluster is period ``j``; a
        warning says so when the clusters differ in size. The
        ``"independence"`` and ``"exchangeable"`` fits do not depend on it.
    vce : {"robust", "model"}, default "robust"
        ``"robust"`` is the Liang-Zeger sandwich (R ``gee``'s "Robust
        S.E."; Stata ``xtgee, vce(robust)`` with ``ssc="stata"``);
        ``"model"`` the naive covariance
        that takes the working correlation at its word. Both are returned
        in ``model_info`` whichever is chosen.
    dof_correction : bool, default True
        Divisor of the scale and correlation moments. ``True`` uses
        ``N - p`` (R ``gee``; Stata ``xtgee, nmp``), ``False`` uses ``N``
        (Stata ``xtgee`` default). The coefficients of an exchangeable or
        AR(1) fit and every model-based standard error depend on it; with
        ``corstr="independence"`` only the model-based standard errors do.
    scale : float, optional
        Fix the scale of the model-based covariance at this value instead
        of estimating it. ``scale=1`` reproduces the model-based standard
        errors Stata ``xtgee`` prints for the binomial and Poisson
        families, where it holds the scale at one; R ``gee`` estimates it.
        The coefficients, the working correlation and the robust
        covariance do not depend on it.
    maxiter : int, default 100
        Maximum number of iterations.
    tol : float, default 1e-8
        Convergence tolerance on the largest relative coefficient change.
    alpha : float, default 0.05
        Significance level of the confidence intervals.
    ssc : {"r", "stata"}, default "r"
        Small-sample factor of the robust covariance. ``"r"`` applies
        none, as R ``gee::gee`` and ``geepack::geeglm``. ``"stata"``
        multiplies it by ``G / (G - 1)`` with ``G`` the number of
        clusters, as Stata ``xtgee, vce(robust)``. The coefficients, the
        model-based covariance and the QIC / CIC (geepack's, from the
        unscaled sandwich) do not depend on it.
    offset : str, optional
        Column added to the linear predictor with coefficient one, as
        Stata ``xtgee, offset()`` and R ``gee(offset=)``:
        ``g(E[y | x]) = x'b + offset``.
    exposure : str, optional
        Column of positive exposures; ``log(exposure)`` enters the linear
        predictor with coefficient one (Stata ``xtgee, exposure()``, e.g.
        a rate model with the Poisson family and log link). Given with
        ``offset=`` the two add up.
    nb_alpha : float, optional
        Overdispersion of ``family="negative_binomial"`` (Stata ``xtgee,
        family(nbinomial #)``), held fixed; 1 when omitted, as in Stata.
        An estimate to plug in: ``sp.nbreg(...)`` on the pooled data.
    gaps : {"drop", "lag", "position"}, default "drop"
        What an autoregressive ``corstr`` does with clusters whose rows are
        not one period apart, the period being the most frequent spacing of
        ``time``. ``"drop"`` leaves these clusters out with a warning, as
        Stata ``xtgee`` does. ``"lag"`` keeps them and uses the actual
        distances: rows three periods apart have the third
        autocorrelation, and only rows one period apart enter the estimate
        of the first. ``"position"`` takes consecutive rows as consecutive
        periods whatever their times, Stata's ``force`` option (the
        behaviour through 1.62.0). Not used without ``time=`` nor by the
        other structures.

        .. versionadded:: 1.63.0

    Returns
    -------
    EconometricResults
        Coefficients with normal-based inference. ``model_info`` carries
        ``scale``, ``working_correlation``, ``corr_alpha`` (the scalar
        parameter for exchangeable and AR(1), the first ``k``
        autocorrelations for AR(k)), ``se_model``, ``se_robust``,
        ``n_clusters`` and ``iterations``, and ``omitted``: the regressors
        left out because they are constant or an exact linear combination
        of earlier ones (one ``{"variable", "reason"}`` record each; a
        warning names them). ``time_positions`` lists the times behind the
        rows of an unstructured ``working_correlation``, in which a pair of
        times no cluster is observed at is NaN; ``n_groups_dropped`` and
        ``n_obs_dropped`` count what ``gaps="drop"`` left out.
        ``diagnostics`` carries ``"QIC"``, ``"QICu"``,
        ``"Quasi-likelihood"`` and ``"CIC"`` (see Notes).

    Notes
    -----
    Each iteration alternates a Fisher-scoring step on ``b`` given the
    working covariance ``V_i = phi A_i^{1/2} R(a) A_i^{1/2}`` with moment
    updates of ``phi`` (mean squared Pearson residual) and ``a`` (mean
    product of Pearson residuals over within-cluster pairs, all pairs for
    exchangeable and adjacent pairs for AR(1)).

    By default the sandwich has no small-sample factor, as in R ``gee``.
    Stata ``xtgee, vce(robust)`` multiplies the same matrix by
    ``G / (G - 1)``, so its robust standard errors are larger by
    ``sqrt(G / (G - 1))``; ``ssc="stata"`` applies that factor. To match
    ``xtgee`` in full also pass ``dof_correction=False`` (and ``scale=1``
    for the binomial and Poisson model-based standard errors).
    With few clusters (under roughly 40) either version is biased
    downward; treat the standard errors as a lower bound there.

    ``diagnostics["QIC"]`` is the quasi-likelihood under the independence
    model criterion for choosing a working correlation or a mean model
    (smaller is better): ``-2 Q + 2 CIC``, where ``Q`` is the
    quasi-likelihood of the fitted means at unit dispersion and ``CIC =
    trace(Omega_I V_R)`` is the trace of the robust covariance of this fit
    against the model-based information of the independence fit, with the
    scale of that fit estimated by the mean squared Pearson residual
    (divisor ``n``). ``"QICu"`` replaces the trace by the number of
    coefficients and is for comparing mean models only. These are the
    numbers R ``geepack::QIC`` prints as ``QIC``, ``QICu``, ``Quasi Lik``
    and ``CIC``. They are reported whatever ``vce`` is and are not defined
    for the negative binomial family.

    Two moment estimators of the AR(1) correlation are in use and both are
    offered. ``corstr="ar1"`` pools the products of adjacent Pearson
    residuals over all clusters, divided by the number of pairs (minus
    ``p`` under ``dof_correction``) and the scale: Stata ``xtgee, corr(ar
    1)``. ``corstr="ar-m"`` is R ``gee``'s ``"AR-M"`` with ``Mv = 1``: the
    sum over clusters of each cluster's mean adjacent product, over the
    sum of each cluster's mean square. The two agree on a balanced panel
    up to the degrees-of-freedom term and part ways when cluster sizes
    differ, where the second gives short clusters more weight. Both are
    consistent; the coefficients differ by a few percent of a standard
    error.

    For ``corstr="ar2"`` and higher orders the first ``k`` autocorrelations
    are pooled moments like the one of ``"ar1"`` and the rest follow from
    the Yule-Walker recursion, as in Stata ``xtgee, corr(ar k)`` and
    ``xtreg, pa corr(ar k)``. Stata leaves out the clusters with ``k`` rows
    or fewer; they are kept here, since the working correlation of their
    rows is defined. Drop them first to reproduce its numbers.

    With ``family="negative_binomial"`` and ``nb_alpha`` other than 1, Stata
    18's ``xtgee`` estimates the working correlation from residuals
    standardised with ``1 / nb_alpha`` in place of ``nb_alpha`` (its
    estimating equation for the coefficients uses ``nb_alpha``), so its
    coefficients differ slightly from these under any structure but
    independence. Python ``statsmodels`` agrees with this function.

    A cluster-level working correlation requires every cluster to be small
    enough to factor: memory grows with the square of the largest cluster.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(100), 5)
    >>> u = rng.normal(size=100)[g]
    >>> x = rng.normal(size=500)
    >>> df = pd.DataFrame({"g": g, "x": x,
    ...                    "y": 1 + 0.5 * x + u + rng.normal(size=500)})
    >>> res = sp.gee("y ~ x", df, id="g", corstr="exchangeable")
    >>> bool(abs(res.params["x"] - 0.5) < 0.15)
    True
    >>> bool(0.3 < res.model_info["corr_alpha"] < 0.7)
    True

    References
    ----------
    [@liang1986longitudinal]
    """
    kind, ar_order = _read_corstr(corstr)
    ssc_key = str(ssc).lower()
    if ssc_key not in ("r", "stata"):
        raise MethodIncompatibility(
            f"gee: ssc={ssc!r} is not 'r' or 'stata'.",
            recovery_hint=(
                "ssc='r' reproduces R gee / geepack (no factor); ssc='stata' "
                "reproduces xtgee, vce(robust) (G/(G-1))."
            ),
            diagnostics={"ssc": ssc},
        )
    if gaps not in _GAPS:
        raise MethodIncompatibility(
            f"gee: gaps={gaps!r} is not 'drop', 'lag' or 'position'.",
            recovery_hint="gaps='drop' is Stata xtgee's default and "
            "gaps='position' its force option.",
            diagnostics={"gaps": repr(gaps)},
        )
    vce_key = str(vce).lower()
    if vce_key in ("naive", "conventional", "nonrobust"):
        vce_key = "model"
    if vce_key not in ("robust", "model"):
        raise MethodIncompatibility(
            f"gee: vce={vce!r} is not 'robust' or 'model'.",
            diagnostics={"vce": vce},
        )
    fam_key = str(family).lower()
    if fam_key not in FAMILIES:
        raise MethodIncompatibility(
            f"gee: unknown family {family!r}. Choose from: "
            f"{', '.join(FAMILIES.keys())}.",
            diagnostics={"family": family},
        )
    named = missing_named_columns(
        {"id": id, "time": time, "offset": offset, "exposure": exposure},
        data.columns,
    )
    if named:
        raise ColumnNotFound.from_missing(
            named,
            list(data.columns),
            context="gee",
            extra_diagnostics={"column": next(iter(named.values()))},
        )
    fam = FAMILIES[fam_key]()
    if isinstance(fam, NegativeBinomial):
        fam.alpha = 1.0 if nb_alpha is None else _positive("nb_alpha", nb_alpha)
        fam.fixed = True  # known, so link='nbinomial' is available
    elif nb_alpha is not None:
        raise MethodIncompatibility(
            f"gee: nb_alpha= is the dispersion of family='negative_binomial'; "
            f"family={family!r} has none.",
            recovery_hint="Pass family='negative_binomial' or drop nb_alpha=.",
            diagnostics={"family": family, "nb_alpha": nb_alpha},
        )
    lnk = _get_link(link, fam)

    # rows are matched by position from here on: the labels of ``data``
    # need not be unique
    extra = [c for c in (time, offset, exposure) if c is not None]
    keep = data.dropna(subset=[id] + extra)
    keep = keep.reset_index(drop=True)
    y_df, X_df = create_design_matrices(formula, keep)
    rows = X_df.index
    off = _offset_column(keep.loc[rows], offset, exposure)
    names = [str(c) for c in X_df.columns]
    y = np.asarray(y_df, dtype=float).reshape(len(rows), -1)[:, -1]
    dep_name = str(y_df.columns[-1]) if hasattr(y_df, "columns") else "y"
    require_outcome_in_support(y, fam, "gee", dep_name)
    # a dependent column leaves X'WX singular: omit it and say so
    X, names, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        names,
        "gee",
        formula=formula,
        design_info=getattr(X_df, "design_info", None),
    )
    n, p = X.shape
    groups = keep.loc[rows, id]
    codes = pd.factorize(groups, sort=True)[0]
    times = None if time is None else keep.loc[rows, time]
    if times is not None:
        order = np.lexsort((_time_axis(times)[0], codes))
        times = times.iloc[order]
    else:
        order = np.argsort(codes, kind="stable")
    y, X, codes, off = y[order], X[order], codes[order], off[order]
    label = kind if kind != "ar" else f"ar{ar_order}"
    axis = _positions(kind, codes, times, gaps, time, label)
    n_gap_rows = int(np.sum(~axis.keep))
    if n_gap_rows:
        y, X, codes, off = (v[axis.keep] for v in (y, X, codes, off))
        n = len(y)
    bounds = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate([[0], bounds])
    stops = np.concatenate([bounds, [n]])
    G = len(starts)
    if G < 2:
        raise DataInsufficient(
            "gee: at least two clusters are needed.",
            diagnostics={"n_clusters": int(G)},
        )
    if n <= p:
        raise DataInsufficient(
            f"gee: {n} observations for {p} coefficients.",
        )

    where = [axis.pos[s:e] for s, e in zip(starts, stops)]
    patterns = [np.asarray(q) for q in {tuple(q.tolist()) for q in where}]

    # start from the pooled GLM fit (independence working correlation)
    mu = fam.initialize_mu(y)
    eta = lnk.link(mu)
    beta: np.ndarray = np.zeros(p)
    done = False

    def inside(b: np.ndarray) -> bool:
        e = X @ b + off
        return bool(lnk.valid_eta(e) and _mu_in_support(fam, lnk.inverse(e), lnk))

    for _ in range(200):
        gp = lnk.deriv(mu)
        w = 1.0 / (fam.variance(mu) * gp**2)
        z = eta + (y - mu) * gp
        XtW = X.T * w
        try:
            beta_new = np.linalg.solve(XtW @ X, XtW @ (z - off))
        except np.linalg.LinAlgError:
            break
        done = np.max(np.abs(beta_new - beta)) <= 1e-12 * max(
            1.0, float(np.max(np.abs(beta_new)))
        )
        beta = beta_new
        if not inside(beta):  # a step too long: sp.glm's loop shortens it
            done = False
            break
        eta = X @ beta + off
        mu = lnk.inverse(eta)
        if done:
            break
    # a separated binomial outcome has no finite coefficients; it is
    # announced below, and its iterations are left where they stopped
    if not done and not (fam_key == "binomial" and inside(beta)):
        pooled = irls(y, X, fam, lnk, np.ones(n), off, 500, 1e-12)
        if not pooled["converged"]:
            raise ConvergenceFailure(
                f"gee: the pooled {fam_key} fit with the {lnk.name} link, where "
                "the iterations start, has no maximum with every fitted mean "
                "inside the range of the family.",
                recovery_hint="Use a link that keeps the mean in range, "
                "link='log' for a positive outcome.",
                diagnostics={"family": fam_key, "link": lnk.name},
            )
        beta = np.asarray(pooled["params"], dtype=float)
    beta_glm = beta.copy()  # the independence fit, for the QIC penalty

    def moments(b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Any]:
        mu_b = lnk.inverse(X @ b + off)
        v = fam.variance(mu_b)
        pearson = (y - mu_b) / np.sqrt(v)
        phi_b = float(np.sum(pearson**2) / ((n - p) if dof_correction else n))
        a_b = _estimate_alpha(
            kind,
            [pearson[s:e] for s, e in zip(starts, stops)],
            where,
            phi_b,
            p,
            dof_correction,
            ar_order,
        )
        return mu_b, v, pearson, phi_b, a_b

    def pieces(
        b: np.ndarray, a_now: Any, with_meat: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``sum D'V^-1 D``, ``sum D'V^-1 (y - mu)`` and the sandwich meat,
        with the scale left out of ``V`` (it cancels in the update)."""
        mu_b = lnk.inverse(X @ b + off)
        sd = np.sqrt(fam.variance(mu_b))
        Dm = X / lnk.deriv(mu_b)[:, None]
        e = y - mu_b
        bread = np.zeros((p, p))
        score = np.zeros(p)
        meat = np.zeros((p, p))
        if kind == "independence":
            Dw = Dm / sd[:, None] ** 2
            bread = Dw.T @ Dm
            score = Dw.T @ e
            if with_meat:
                u = Dw * e[:, None]
                per = np.add.reduceat(u, starts, axis=0)
                meat = per.T @ per
            return bread, score, meat
        for s, t, pos in zip(starts, stops, where):
            m = t - s
            Di = Dm[s:t] / sd[s:t, None]
            ei = e[s:t] / sd[s:t]
            if kind == "exchangeable" and m > 1:
                # R^-1 = [I - a/(1 + (m-1)a) 11'] / (1 - a)
                a = float(a_now)
                c = a / (1.0 + (m - 1) * a)
                RiD = (Di - c * Di.sum(axis=0)) / (1.0 - a)
                Rie = (ei - c * ei.sum()) / (1.0 - a)
            else:
                Rm = _working_correlation(kind, a_now, pos)
                sol = np.linalg.solve(Rm, np.column_stack([Di, ei]))
                RiD, Rie = sol[:, :p], sol[:, p]
            bread += Di.T @ RiD
            ui = Di.T @ Rie
            score += ui
            if with_meat:
                meat += np.outer(ui, ui)
        return bread, score, meat

    converged = kind == "independence"
    iterations = 0
    _, _, _, phi, a_hat = moments(beta)
    if not converged:
        for iterations in range(1, maxiter + 1):
            _check_alpha(kind, a_hat, patterns)
            bread, score, _ = pieces(beta, a_hat, with_meat=False)
            step = np.linalg.solve(bread, score)
            for _ in range(30):  # keep every fitted mean in range
                if inside(beta + step):
                    break
                step = 0.5 * step
            else:
                raise ConvergenceFailure(
                    f"gee: every step takes a fitted mean out of the range of "
                    f"the {fam_key} family.",
                    recovery_hint="Use a link that keeps the mean in range, "
                    "link='log' for a positive outcome.",
                    diagnostics={"family": fam_key, "link": lnk.name},
                )
            beta = np.asarray(beta + step, dtype=float)
            _, _, _, phi, a_hat = moments(beta)
            if np.max(np.abs(step)) <= tol * max(1.0, float(np.max(np.abs(beta)))):
                converged = True
                break
    if not converged:
        raise ConvergenceFailure(
            f"gee: no convergence in {maxiter} iterations.",
            recovery_hint="Raise maxiter, or try corstr='independence'.",
            diagnostics={"iterations": iterations, "corstr": kind},
        )
    _check_alpha(kind, a_hat, patterns)

    bread, _, meat = pieces(beta, a_hat, with_meat=True)
    bread_inv = np.linalg.inv(bread)
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise MethodIncompatibility(
                f"gee: scale must be a positive number, got {scale!r}.",
            )
    cov_model = (phi if scale is None else float(scale)) * bread_inv
    cov_sandwich = bread_inv @ meat @ bread_inv
    cov_robust = cov_sandwich * (G / (G - 1.0) if ssc_key == "stata" else 1.0)
    cov = cov_robust if vce_key == "robust" else cov_model
    se = np.sqrt(np.diag(cov))

    separation: Optional[str] = None
    separated_terms: List[str] = []
    if fam_key == "binomial" and not isinstance(lnk, (IdentityLink, LogLink)):
        from ._separation import check_binary_separation

        separation, separated_terms = check_binary_separation(
            "gee", names, X, y, lnk.inverse(X @ beta + off)
        )

    sizes = stops - starts
    m_max = int(sizes.max())
    # the working correlation of a cluster observed at every position
    wc = _working_correlation(kind, a_hat, np.arange(1 + int(axis.pos.max())))
    if kind == "unstructured" and np.any(np.isnan(wc)):
        i, j = (int(v[0]) for v in np.nonzero(np.isnan(wc)))
        # without time= the positions are nested and every pair is observed
        first = [i, j] if axis.labels is None else [axis.labels[i], axis.labels[j]]
        _sp_warn(
            StatsPAIWarning,
            f"gee: {int(np.isnan(wc).sum()) // 2} pair(s) of times are never "
            f"observed in the same cluster (first: {first[0]} and {first[1]}), "
            "so their correlation has no estimate and is NaN in "
            "model_info['working_correlation']. The coefficients and standard "
            "errors do not use it.",
            recovery_hint="corstr='exchangeable' has one parameter for every pair.",
            stacklevel=_stacklevel() + 1,
        )
    params = pd.Series(beta, index=names)
    std_errors = pd.Series(se, index=names)
    mu_hat = lnk.inverse(X @ beta + off)

    if G < 40 and vce_key == "robust":
        warnings.warn(
            f"gee: the sandwich covariance rests on {G} clusters; with fewer "
            "than about 40 it understates the sampling variance.",
            UserWarning,
            stacklevel=2,
        )

    model_info: Dict[str, Any] = {
        "model_type": "GEE",
        "method": f"GEE ({fam_key}, {lnk.name} link, "
        f"{kind if kind != 'ar' else f'ar{ar_order}'})",
        "family": fam_key,
        "link": lnk.name,
        "corstr": kind if kind != "ar" else f"ar{ar_order}",
        "vce": vce_key,
        "robust": "cluster" if vce_key == "robust" else "nonrobust",
        "cluster": id,
        "scale": phi,
        "scale_fixed": None if scale is None else float(scale),
        "corr_alpha": (
            (a_hat if kind == "ar" else None)
            if isinstance(a_hat, np.ndarray)
            else float(a_hat)
        ),
        "nb_alpha": fam.alpha if isinstance(fam, NegativeBinomial) else None,
        "working_correlation": wc,
        "se_model": pd.Series(np.sqrt(np.diag(cov_model)), index=names),
        "se_robust": pd.Series(np.sqrt(np.diag(cov_robust)), index=names),
        "vcov_model": pd.DataFrame(cov_model, index=names, columns=names),
        "vcov_robust": pd.DataFrame(cov_robust, index=names, columns=names),
        "vcov": pd.DataFrame(cov, index=names, columns=names),
        "n_clusters": int(G),
        "iterations": int(iterations),
        # a fit that does not converge raises ConvergenceFailure
        "converged": True,
        "n_iter": int(iterations),
        "dof_correction": bool(dof_correction),
        "ssc": ssc_key,
        "formula": formula,
        "alpha": alpha,
        "omitted": omitted,
        "offset": offset,
        "exposure": exposure,
        "time": time,
        "gaps": gaps,
        "time_positions": axis.labels,
        "n_groups_dropped": axis.n_gap_groups,
        "n_obs_dropped": n_gap_rows,
        "separation": separation,
        "separated_terms": separated_terms,
    }
    data_info = {
        "nobs": int(n),
        "n_clusters": int(G),
        "dependent_var": dep_name,
        "df_resid": np.inf,
        "cluster_size_min": int(sizes.min()),
        "cluster_size_max": m_max,
        "fitted_values": mu_hat,
        "residuals": y - mu_hat,
    }
    diagnostics = {
        "Scale": phi,
        "Clusters": int(G),
        "Cluster size (min)": int(sizes.min()),
        "Cluster size (max)": m_max,
        "Iterations": int(iterations),
    }
    if kind == "ar":
        for j, value in enumerate(np.asarray(a_hat), start=1):
            diagnostics[f"Working correlation (lag {j})"] = float(value)
    elif model_info["corr_alpha"] is not None and kind != "independence":
        diagnostics["Working correlation"] = model_info["corr_alpha"]
    quasi = _quasi_likelihood(fam_key, y, mu_hat)
    if quasi is not None:
        # Pan's quasi-likelihood under the independence model criterion, in
        # geepack's form: the penalty is the trace of the robust covariance
        # against the model-based information of the independence fit.
        mu_glm = lnk.inverse(X @ beta_glm + off)
        v_glm = fam.variance(mu_glm)
        w_glm = 1.0 / (v_glm * lnk.deriv(mu_glm) ** 2)
        phi_glm = float(np.sum((y - mu_glm) ** 2 / v_glm) / n)
        omega = (X.T * w_glm) @ X / phi_glm
        cic = float(np.trace(omega @ cov_sandwich))
        diagnostics["QIC"] = -2.0 * quasi + 2.0 * cic
        diagnostics["QICu"] = -2.0 * quasi + 2.0 * p
        diagnostics["Quasi-likelihood"] = quasi
        diagnostics["CIC"] = cic
    return EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def _positive(name: str, value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    if not np.isfinite(v) or v <= 0:
        raise MethodIncompatibility(
            f"gee: {name} must be a positive number, got {value!r}.",
            recovery_hint="Use family='poisson' for a variance without alpha.",
            diagnostics={name: repr(value)},
        )
    return v


def _offset_column(
    rows: pd.DataFrame, offset: Optional[str], exposure: Optional[str]
) -> np.ndarray:
    """``offset + log(exposure)`` on the rows the fit uses (zeros if none)."""
    out = np.zeros(len(rows))
    if offset is not None:
        out = out + pd.to_numeric(rows[offset], errors="raise").to_numpy(float)
    if exposure is not None:
        e = pd.to_numeric(rows[exposure], errors="raise").to_numpy(float)
        if np.any(e <= 0):
            raise DataInsufficient(
                f"gee: exposure column {exposure!r} has "
                f"{int(np.sum(e <= 0))} value(s) <= 0; the exposure enters "
                "as its logarithm and must be positive.",
                recovery_hint=(
                    "Drop those rows, or pass log(exposure) as offset= if "
                    "the column is already on the log scale."
                ),
                diagnostics={"column": exposure, "n_nonpositive": int(np.sum(e <= 0))},
            )
        out = out + np.log(e)
    if not np.all(np.isfinite(out)):
        raise DataInsufficient(
            "gee: the offset is not finite on every row.",
            diagnostics={"offset": offset, "exposure": exposure},
        )
    return out


def _quasi_likelihood(family: str, y: np.ndarray, mu: np.ndarray) -> Optional[float]:
    """Quasi-likelihood of the mean model at unit dispersion, or ``None``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "gaussian":
            q = -0.5 * (y - mu) ** 2
        elif family == "binomial":
            q = y * np.log(mu / (1.0 - mu)) + np.log(1.0 - mu)
        elif family == "poisson":
            q = y * np.log(mu) - mu
        elif family == "gamma":
            q = -y / mu - np.log(mu)
        elif family == "inverse_gaussian":
            q = -y / (2.0 * mu**2) + 1.0 / mu
        else:
            return None
    total = float(np.sum(q))
    return total if np.isfinite(total) else None


def _check_alpha(kind: str, a_hat: Any, patterns: List[np.ndarray]) -> None:
    """Refuse a working correlation that is not positive definite.

    ``patterns`` holds the distinct sets of positions at which clusters are
    observed: these are the matrices that get inverted.
    """
    m_max = max(len(q) for q in patterns)
    if kind == "exchangeable":
        lo = -1.0 / max(m_max - 1, 1)
        ok = lo < float(a_hat) < 1.0
    elif kind in ("ar1", "ar-m"):
        ok = abs(float(a_hat)) < 1.0
    elif kind in ("ar", "unstructured"):
        ok = True
        for q in patterns:
            R = _working_correlation(kind, a_hat, q)
            if not np.all(np.isfinite(R)) or np.linalg.eigvalsh(R)[0] <= 1e-10:
                ok = False
                break
    else:
        return
    if not ok:
        raise MethodIncompatibility(
            f"gee: the estimated {kind} working correlation is not positive "
            "definite.",
            recovery_hint=(
                "Use corstr='independence' (still consistent, with the same "
                "robust covariance) or a simpler structure."
            ),
            diagnostics={"corstr": kind},
        )
