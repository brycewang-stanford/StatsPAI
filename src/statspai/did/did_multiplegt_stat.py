"""Average slopes with stayers: ``sp.did_multiplegt_stat`` (AS / WAS).

The estimators of Stata / R ``did_multiplegt_stat`` for a treatment that
can take many values and change in either direction, when some units keep
their treatment unchanged between two consecutive periods ("stayers").

For each pair of consecutive periods ``(t-1, t)`` a unit is a *switcher*
when ``D_t != D_{t-1}`` and a *stayer* otherwise. With ``exact_match=False``
the stayers' outcome change is modelled as a function of ``D_{t-1}`` and
reweighted (see ``_dcdh_stat_dr.py``). With ``exact_match``, switchers are
compared with stayers that had the same treatment at ``t-1``: the
counterfactual outcome change of a switcher is the mean outcome change of the
stayers in its cell ``D_{t-1}``. Then, with ``r = dY - m`` the switcher's
outcome change net of its cell's stayer mean,

* AS (average of slopes):            ``sum r / dD``  /  number of switchers;
* WAS (weighted average of slopes):  ``sum sgn(dD) r``  /  ``sum |dD|``.

Period estimates are pooled with weights proportional to the number of
switchers (AS) or to ``sum |dD|`` (WAS). Placebo ``l`` replaces the
outcome change by ``Y_{t-l} - Y_{t-l-1}`` for units whose treatment did not
change between those two periods.

Conventions read off Stata ``did_multiplegt_stat`` output (used as a
black box; the formulas below reproduce its point estimates, standard
errors, and switcher / stayer counts):

* periods are the ranks of the distinct time values, and a pair needs the
  unit observed in both periods (a placebo also needs ``t-l`` and
  ``t-l-1``);
* only cells ``(t, D_{t-1})`` that hold both switchers and stayers are
  kept; the switchers and stayers dropped otherwise are counted in
  ``model_info``;
* the standard error is analytic: per period, the variance of the
  influence function over the period's switchers and stayers divided by
  their number; for the pooled estimate, the influence function is summed
  by unit and its variance is taken over the units that enter some period.

Stata computes the cell means by a regression on one indicator per
treatment level; with ten or more distinct baseline levels in a period
that regression loses precision and Stata's period estimates drift from
the exact cell means (by about 1e-4 on the Gentzkow-Shapiro-Sinkinson
newspaper panel). StatsPAI uses the exact cell means.

Doubly robust version, also read off Stata output: the WAS agrees with
Stata (estimate and standard error). For the AS, Stata's number is the
paper's estimator multiplied by the period's share of switchers: the sum of
the switchers' net slopes is divided by the number of switchers *and*
stayers, where the ``exact_match`` version of the same command divides by
the number of switchers. A panel with one constant slope shows it (the WAS
returns the slope and the AS the slope times the share of switchers).
StatsPAI divides by the number of switchers in both versions, so the two
agree on the estimand; multiply a period's AS by ``n_switchers /
(n_switchers + n_stayers)`` to get Stata's number.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import require_columns
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._dcdh_stat_dr import doubly_robust_terms, parse_orders

__all__ = ["did_multiplegt_stat"]

_ESTIMATORS = ("as", "was")
_SWITCHERS = ("up", "down")


def _pair_frame(
    wide_d: pd.DataFrame, wide_y: pd.DataFrame, k: int, lag: int
) -> Optional[pd.DataFrame]:
    """Units observed at ranks ``k-1`` and ``k`` (and, for placebo ``lag``,
    at ``k-lag`` and ``k-lag-1`` with no treatment change between them)."""
    if k - lag - 1 < 0:
        return None
    d1, d0 = wide_d.iloc[:, k], wide_d.iloc[:, k - 1]
    ok = d1.notna() & d0.notna()
    if lag == 0:
        dy = wide_y.iloc[:, k] - wide_y.iloc[:, k - 1]
    else:
        da, db = wide_d.iloc[:, k - lag], wide_d.iloc[:, k - lag - 1]
        ok &= da.notna() & db.notna() & (da == db)
        dy = wide_y.iloc[:, k - lag] - wide_y.iloc[:, k - lag - 1]
    ok &= dy.notna()
    return pd.DataFrame(
        {
            "unit": wide_d.index[ok.to_numpy()],
            "base": d0[ok].to_numpy(),
            "dD": (d1 - d0)[ok].to_numpy(),
            "dY": dy[ok].to_numpy(),
        }
    )


def _period_pieces(
    frame: pd.DataFrame, switchers: Optional[str]
) -> Tuple[pd.DataFrame, int, int]:
    """Keep the cells with both switchers and stayers; return the frame and
    the numbers of switchers and stayers dropped (opposite-direction
    switchers excluded by ``switchers=`` are not counted as dropped)."""
    if switchers == "up":
        frame = frame[frame["dD"] >= 0]
    elif switchers == "down":
        frame = frame[frame["dD"] <= 0]
    sw = frame["dD"] != 0
    both = set(frame.loc[sw, "base"]) & set(frame.loc[~sw, "base"])
    keep = frame["base"].isin(both)
    dropped_sw = int((sw & ~keep).sum())
    dropped_st = int((~sw & ~keep).sum())
    return frame.loc[keep].reset_index(drop=True), dropped_sw, dropped_st


def _matched_terms(
    base: np.ndarray, dD: np.ndarray, dY: np.ndarray, which: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Unit contributions to the numerator and the denominator when the
    switchers are compared with the stayers of their own cell."""
    sw = dD != 0
    stay_mean = pd.Series(np.where(sw, np.nan, dY)).groupby(base).transform("mean")
    r = dY - stay_mean.to_numpy()
    safe = np.where(sw, dD, 1.0)
    if which == "as":
        c = np.where(sw, 1.0 / safe, 0.0)
        b = sw.astype(float)
    else:
        c = np.where(sw, np.sign(dD), 0.0)
        b = np.where(sw, np.abs(dD), 0.0)
    c_cell = pd.Series(c).groupby(base).transform("sum").to_numpy()
    n0_cell = pd.Series((~sw).astype(float)).groupby(base).transform("sum").to_numpy()
    phi: np.ndarray = np.where(sw, c * r, -(c_cell / n0_cell) * r)
    return phi, b


def _overlap_frame(
    frame: pd.DataFrame, switchers: Optional[str], extrapolate: bool
) -> Tuple[pd.DataFrame, int, int]:
    """Sample of the doubly robust version: every unit, or with
    ``extrapolate=False`` without the switchers whose previous treatment lies
    outside the range of the stayers'."""
    if switchers == "up":
        frame = frame[frame["dD"] >= 0]
    elif switchers == "down":
        frame = frame[frame["dD"] <= 0]
    sw = frame["dD"] != 0
    stay_base = frame.loc[~sw, "base"]
    if not len(stay_base) or not sw.any():
        return frame.iloc[:0], int(sw.sum()), int((~sw).sum())
    keep = pd.Series(True, index=frame.index)
    if not extrapolate:
        keep = ~sw | frame["base"].between(stay_base.min(), stay_base.max())
    return frame.loc[keep].reset_index(drop=True), int((~keep).sum()), 0


def _estimate(
    pieces: List[Tuple[Any, pd.DataFrame, np.ndarray]],
    which: str,
    orders: Optional[Tuple[int, int, int, int]] = None,
    se_scale: str = "panel",
    n_panel: int = 0,
    regression_adjustment: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Period and pooled AS / WAS estimates with analytic standard errors.

    ``orders`` selects the doubly robust version (``None``: exact matching).

    Each piece is ``(period, frame, population)`` with ``population`` the
    units of the period's population: all units, less the switchers in
    the excluded direction when ``switchers=`` restricts them.

    ``se_scale="sample"``: a population unit without a usable comparison in
    the period contributes zero to the period's numerator and denominator.
    The pooled variance sums the units' influences on the estimate itself,
    so it does not depend on units outside a period's population.
    """
    rows: List[Dict[str, Any]] = []
    theta, weight, ifs = [], [], []
    for period, p, population in pieces:
        n_units = len(population)
        sw = (p["dD"] != 0).to_numpy()
        n_sw, n_st = int(sw.sum()), int((~sw).sum())
        row: Dict[str, Any] = {
            "period": period,
            "n_switchers": n_sw,
            "n_stayers": n_st,
        }
        if n_sw == 0:
            row.update(estimate=np.nan, se=np.nan)
            rows.append(row)
            continue
        base = p["base"].to_numpy()
        dD = p["dD"].to_numpy(dtype=float)
        dY = p["dY"].to_numpy(dtype=float)
        if orders is None:
            phi, b = _matched_terms(base, dD, dY, which)
        else:
            phi, b, row["min_stayer_prob"] = doubly_robust_terms(
                base.astype(float), dD, dY, which, orders
            )
        B = float(b.sum())
        if regression_adjustment:
            # the point estimate from the stayers' regression alone; the
            # influence function keeps the reweighted stayers
            th = float(phi[sw].sum() / B)
        else:
            th = float(phi.sum() / B)
        net = (phi - th * b) / B
        psi = n_units * net
        se = np.nan
        if len(p) > 1 and se_scale == "panel":
            se = float(np.sqrt(np.var(psi, ddof=1) / len(p)))
        elif len(p) > 1:
            full = np.zeros(n_units)
            full[: len(net)] = net
            se = float(np.sqrt(np.var(full, ddof=1) * n_units))
        row.update(estimate=th, se=se)
        rows.append(row)
        theta.append(th)
        weight.append(B / n_units)
        ifs.append((p["unit"].to_numpy(), psi, net, b, population))
    if not theta:
        empty = {"period": np.nan, "estimate": np.nan, "se": np.nan}
        return rows, {**empty, "n_switchers": 0, "n_stayers": 0}
    TH, P = np.array(theta), np.array(weight)
    th_all = float((P * TH).sum() / P.sum())
    units, contrib = [], []
    for j, (u, psi, net, b, population) in enumerate(ifs):
        if se_scale == "panel":
            c = P[j] * psi + (TH[j] - th_all) * (b - P[j])
            units.append(u)
        else:
            rest = population[~np.isin(population, u)]
            zero = np.zeros(len(rest))
            share = np.concatenate([b, zero]) - P[j]
            c = P[j] * np.concatenate([net, zero])
            c = c + (TH[j] - th_all) * share / len(population)
            units.append(np.concatenate([u, rest]))
        contrib.append(c / P.sum())
    by_unit = pd.Series(np.concatenate(contrib)).groupby(np.concatenate(units)).sum()
    if se_scale != "panel" and len(by_unit) < n_panel:
        pad = pd.Series(np.zeros(n_panel - len(by_unit)))
        by_unit = pd.concat([by_unit, pad], ignore_index=True)
    n_present = len(by_unit)
    scale = 1.0 / n_present if se_scale == "panel" else float(n_present)
    se_all = (
        float(np.sqrt(np.var(by_unit.to_numpy(), ddof=1) * scale))
        if n_present > 1
        else np.nan
    )
    pooled = {
        "period": np.nan,
        "estimate": th_all,
        "se": se_all,
        "n_switchers": int(sum(r_["n_switchers"] for r_ in rows)),
        "n_stayers": int(sum(r_["n_stayers"] for r_ in rows)),
    }
    return rows, pooled


@accepts_aliases(group="id", treatment="treat")
def did_multiplegt_stat(
    data: pd.DataFrame,
    y: str,
    id: str,
    time: str,
    treat: str,
    *,
    estimator: Union[str, Sequence[str]] = ("as", "was"),
    placebo: int = 0,
    exact_match: bool = True,
    switchers: Optional[str] = None,
    alpha: float = 0.05,
    order: Union[int, Sequence[int]] = 1,
    extrapolate: bool = True,
    se_scale: Literal["panel", "sample"] = "panel",
    estimation_method: Literal["dr", "ra"] = "dr",
) -> CausalResult:
    """Average slopes of a non-binary treatment with stayers (AS / WAS).

    The estimators of Stata / R ``did_multiplegt_stat``
    [@dechaisemartin2022difference]: for every pair of consecutive periods,
    units whose treatment changes (switchers) are compared with units whose
    treatment does not change (stayers), and the outcome change net of the
    stayers' is divided by the treatment change. The comparison is made at
    equal previous treatment, either by matching exactly on it or with a
    doubly robust adjustment for a continuous treatment.

    Parameters
    ----------
    data : pd.DataFrame
        Panel, one row per unit and period.
    y : str
        Outcome.
    id : str
        Unit identifier (alias ``group``).
    time : str
        Period; only the order of its distinct values is used.
    treat : str
        Numeric treatment, binary, discrete or continuous (alias
        ``treatment``).
    estimator : str or sequence of str, default ('as', 'was')
        Any of ``'as'`` and ``'was'``.
        ``'as'``: average of the switchers' slopes ``dY / dD``;
        ``'was'``: weighted average of slopes, weights ``|dD|``. The
        headline estimate is the first one listed.
    placebo : int, default 0
        Number of placebo lags. Placebo ``l`` uses the outcome change
        between ``t-l-1`` and ``t-l`` for units with no treatment change
        between those periods.
    exact_match : bool, default True
        Match switchers with stayers of the same previous treatment.
        ``False`` is the doubly robust estimator, the default of Stata's
        command: the stayers' outcome change is regressed on a polynomial of
        the previous treatment and the remainder is reweighted by logits for
        staying, increasing and decreasing the treatment. Use it when the
        treatment is continuous.

        .. versionchanged:: 1.53.0
           ``exact_match=False`` is available.
    switchers : {'up', 'down'}, optional
        Keep only switchers whose treatment increases (``'up'``) or
        decreases (``'down'``).
    alpha : float, default 0.05
        Level of the normal confidence intervals.
    order : int or sequence of four int, default 1
        Polynomial orders in the previous treatment for
        ``exact_match=False``: one for all functions, or ``(outcome change
        of stayers, P(stay), P(increase), P(decrease))``, as Stata's
        ``order()``. The AS uses the first order also for the regression of
        ``1 / dD``.
    extrapolate : bool, default True
        With ``exact_match=False``, keep the switchers whose previous
        treatment lies outside the range of the stayers' previous
        treatments. ``False`` drops them (Stata's ``noextrapolation``).
    se_scale : {'panel', 'sample'}, default 'panel'
        Scale of the standard errors. ``'panel'`` is Stata's: the influence
        function is scaled by the number of units in the panel and divided
        by the square root of the number of units *used*. The two numbers
        differ when units of a period are not used (missing rows, cells
        without stayers, every placebo), and the standard error is then too
        large by the factor panel / used. ``'sample'`` gives every unit of
        the panel its influence on the estimate (zero in a period in which
        it is not used); its standard errors match the sampling variation
        and are those of the R package ``DIDmultiplegtSTAT``, except where
        that package mixes the two scales: its placebo standard errors with
        ``exact_match`` and its pooled ones with ``switchers`` or
        ``noextrapolation``, which are too small. Estimates are the same
        under both. (Stata's ``noextrapolation`` already uses the second
        scale by period, and so does ``extrapolate=False`` here.)

        .. versionadded:: 1.53.0
        .. versionchanged:: 1.62.0
           ``'sample'`` divides by the population of the period instead of
           the units used, and its pooled standard error counts the
           sampling variation of the share of units used.
    estimation_method : {'dr', 'ra'}, default 'dr'
        With ``exact_match=False``. ``'dr'``: the switchers' outcome change
        net of the stayers' regression, with the stayers' residuals
        reweighted by the logits. ``'ra'``: the regression adjustment
        alone, which is what the R package ``DIDmultiplegtSTAT`` always
        reports for the AS and reports for the WAS under
        ``estimation_method = "ra"``; the standard error still uses the
        doubly robust influence function, as there.

        .. versionadded:: 1.62.0

    Returns
    -------
    CausalResult
        Headline: the pooled estimate of the first estimator. ``detail``
        has one row per estimator, effect or placebo, and period (plus a
        pooled row with ``level == 'aggregate'``), with columns
        ``estimator``, ``placebo``, ``level``, ``period``, ``estimate``,
        ``se``, ``ci_lower``, ``ci_upper``, ``pvalue``, ``n_switchers``
        and ``n_stayers``.

    Raises
    ------
    MethodIncompatibility
        For an unknown ``estimator``, ``switchers`` or ``order``, a
        non-numeric treatment, or repeated unit-period rows.
    DataInsufficient
        When no period has switchers with matching stayers.
    IdentificationFailure
        When the previous treatment separates the switchers from the stayers
        of a period (doubly robust version).
    ConvergenceFailure
        When a logit of the doubly robust version does not converge.

    Notes
    -----
    Treatment levels are matched exactly, so a continuous treatment whose
    previous values are all distinct leaves no cell with both switchers
    and stayers; pass ``exact_match=False`` then. Switchers dropped for want of
    stayers at their previous level are counted in
    ``model_info['n_switchers_dropped']`` and trigger a warning. The pooled
    standard error treats units as independent across periods (the influence
    function is summed by unit).

    With ``exact_match=False`` the WAS and its standard error agree with
    Stata's. Stata's AS is this function's AS times the period's share of
    switchers, ``n_switchers / (n_switchers + n_stayers)``: its sum of slopes
    is divided by the number of switchers and stayers instead of the number
    of switchers, so with a constant slope ``b`` Stata's AS tends to
    ``b * P(switch)``. The function keeps the paper's estimator. The
    standard error treats the fitted nuisance functions as known, which is
    valid to first order when both sets of functions are well specified. A
    warning is issued when some fitted probability of staying is below 0.01.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for g in range(200):
    ...     d = int(rng.integers(0, 3))
    ...     for t in range(4):
    ...         if t and rng.uniform() < 0.3:
    ...             d = int(rng.integers(0, 3))
    ...         rows.append((g, t, d, 1.5 * d + t + rng.normal()))
    >>> df = pd.DataFrame(rows, columns=['g', 't', 'd', 'y'])
    >>> res = sp.did_multiplegt_stat(df, 'y', 'g', 't', 'd', placebo=1)
    >>> bool(abs(res.estimate - 1.5) < 0.3)
    True
    >>> sorted(res.detail['estimator'].unique())
    ['AS', 'WAS']

    A continuous treatment, with quadratic adjustment:

    >>> df['dose'] = df['d'] + df['g'] / 400
    >>> dr = sp.did_multiplegt_stat(
    ...     df, 'y', 'g', 't', 'dose', estimator='was', exact_match=False, order=2)
    >>> bool(abs(dr.estimate - 1.5) < 0.3)
    True
    """
    orders = None if exact_match else parse_orders(order)
    ests = [estimator] if isinstance(estimator, str) else list(estimator)
    ests = [str(e).lower() for e in ests]
    if (
        not ests
        or any(e not in _ESTIMATORS for e in ests)
        or len(set(ests)) < len(ests)
    ):
        raise MethodIncompatibility(
            "did_multiplegt_stat: estimator must be 'as', 'was' or both; "
            f"got {estimator!r}.",
            recovery_hint="Pass estimator='was' or estimator=('as', 'was').",
        )
    if switchers is not None and switchers not in _SWITCHERS:
        raise MethodIncompatibility(
            "did_multiplegt_stat: switchers must be None, 'up' or 'down'; "
            f"got {switchers!r}."
        )
    if (
        isinstance(placebo, bool)
        or not isinstance(placebo, (int, np.integer))
        or placebo < 0
    ):
        raise MethodIncompatibility(
            "did_multiplegt_stat: placebo must be a non-negative integer."
        )
    if se_scale not in ("panel", "sample"):
        raise MethodIncompatibility(
            "did_multiplegt_stat: se_scale must be 'panel' or 'sample'; "
            f"got {se_scale!r}."
        )
    if estimation_method not in ("dr", "ra"):
        raise MethodIncompatibility(
            "did_multiplegt_stat: estimation_method must be 'dr' or 'ra'; "
            f"got {estimation_method!r}."
        )
    if exact_match and estimation_method == "ra":
        raise MethodIncompatibility(
            "did_multiplegt_stat: estimation_method='ra' belongs to "
            "exact_match=False; with exact matching there is no regression.",
            recovery_hint="Pass exact_match=False, or drop estimation_method=.",
        )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            "did_multiplegt_stat: alpha must lie strictly between 0 and 1."
        )
    require_columns(data, [y, id, time, treat], function="did_multiplegt_stat")
    if not pd.api.types.is_numeric_dtype(data[treat]):
        raise MethodIncompatibility(
            f"did_multiplegt_stat: treatment column {treat!r} must be numeric.",
            recovery_hint="Recode the treatment as a number.",
        )
    df = data[[id, time, treat, y]].dropna(subset=[id, time])
    if df.duplicated(subset=[id, time]).any():
        raise MethodIncompatibility(
            "did_multiplegt_stat: the data hold more than one row for some "
            "unit and period.",
            recovery_hint="Aggregate to one row per unit and period first.",
        )
    n_units = int(df[id].nunique())
    periods = np.sort(df[time].unique())
    wide_d = df.pivot(index=id, columns=time, values=treat).reindex(columns=periods)
    wide_y = df.pivot(index=id, columns=time, values=y).reindex(columns=periods)
    z = float(stats.norm.ppf(1 - alpha / 2))

    # switchers in the excluded direction leave the period's population
    # (Stata's per-period number of units, which scales the variance and
    # the pooling weights)
    all_units = wide_d.index.to_numpy()
    population = [all_units] * len(periods)
    if switchers is not None:
        for k in range(1, len(periods)):
            step = wide_d.iloc[:, k] - wide_d.iloc[:, k - 1]
            # for "down" the units without a treatment change on record
            # leave it too (Stata counts a missing change as an increase)
            gone = (step < 0) if switchers == "up" else ~(step <= 0)
            population[k] = all_units[~gone.to_numpy()]

    records: List[Dict[str, Any]] = []
    dropped: Dict[str, Dict[str, int]] = {}
    p_stay: List[float] = []
    for lag in range(placebo + 1):
        pieces: List[Tuple[Any, pd.DataFrame, np.ndarray]] = []
        d_sw = d_st = 0
        for k in range(1, len(periods)):
            frame = _pair_frame(wide_d, wide_y, k, lag)
            if frame is None:
                continue
            if exact_match:
                p, a, b_ = _period_pieces(frame, switchers)
            else:
                p, a, b_ = _overlap_frame(frame, switchers, extrapolate)
            d_sw += a
            d_st += b_
            whole = extrapolate or exact_match
            pop = population[k] if whole else p["unit"].to_numpy()
            pieces.append((periods[k], p, pop))
        key = "effect" if lag == 0 else f"placebo_{lag}"
        dropped[key] = {"switchers": d_sw, "stayers": d_st}
        for which in ests:
            rows, pooled = _estimate(
                pieces,
                which,
                orders,
                se_scale,
                n_units,
                estimation_method == "ra",
            )
            p_stay += [r_["min_stayer_prob"] for r_ in rows if "min_stayer_prob" in r_]
            for level, rr in [("aggregate", pooled)] + [("period", r_) for r_ in rows]:
                est, se = rr["estimate"], rr["se"]
                ok = np.isfinite(se) and se > 0
                records.append(
                    {
                        "estimator": which.upper(),
                        "placebo": lag,
                        "level": level,
                        "period": rr["period"],
                        "estimate": est,
                        "se": se,
                        "ci_lower": est - z * se if ok else np.nan,
                        "ci_upper": est + z * se if ok else np.nan,
                        "pvalue": (
                            float(2 * stats.norm.sf(abs(est / se))) if ok else np.nan
                        ),
                        "n_switchers": rr["n_switchers"],
                        "n_stayers": rr["n_stayers"],
                    }
                )
    detail = pd.DataFrame(records)
    head = detail[
        (detail["estimator"] == ests[0].upper())
        & (detail["placebo"] == 0)
        & (detail["level"] == "aggregate")
    ].iloc[0]
    if not np.isfinite(head["estimate"]):
        raise DataInsufficient(
            "did_multiplegt_stat: no period has switchers with stayers at "
            "the same previous treatment.",
            recovery_hint="Check that the treatment takes repeated values and "
            "that some units keep it; for a continuous treatment pass "
            "exact_match=False.",
            diagnostics={"dropped": dropped},
        )
    if dropped["effect"]["switchers"] > 0:
        warnings.warn(
            f"did_multiplegt_stat: {dropped['effect']['switchers']} switchers "
            + (
                "have no stayer with the same previous treatment and are left out."
                if exact_match
                else "have a previous treatment outside the stayers' range (or no "
                "stayer in their period) and are left out."
            ),
            UserWarning,
            stacklevel=2,
        )
    if p_stay and min(p_stay) < 0.01:
        warnings.warn(
            "did_multiplegt_stat: the smallest fitted probability of staying is "
            f"{min(p_stay):.2g}; a few stayers carry very large weights.",
            AssumptionWarning,
            stacklevel=2,
        )
    n_used = int(head["n_switchers"] + head["n_stayers"])
    return CausalResult(
        method="did_multiplegt_stat",
        estimand=f"{ests[0].upper()} (average slope, switchers vs stayers)",
        estimate=float(head["estimate"]),
        se=float(head["se"]),
        pvalue=float(head["pvalue"]),
        ci=(float(head["ci_lower"]), float(head["ci_upper"])),
        alpha=float(alpha),
        n_obs=n_used,
        detail=detail,
        model_info={
            "estimator": [e.upper() for e in ests],
            "exact_match": bool(exact_match),
            "order": orders,
            "se_scale": se_scale,
            "estimation_method": None if exact_match else estimation_method,
            "extrapolate": None if exact_match else bool(extrapolate),
            "min_stayer_prob": min(p_stay) if p_stay else None,
            "switchers": switchers,
            "placebo": int(placebo),
            "n_units": n_units,
            "n_periods": int(len(periods)),
            "n_switchers_dropped": dropped["effect"]["switchers"],
            "n_stayers_dropped": dropped["effect"]["stayers"],
            "dropped_by_analysis": dropped,
        },
    )
