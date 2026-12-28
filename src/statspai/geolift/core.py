"""Geo-lift: synthetic-control measurement for geo experiments.

A geo experiment switches an intervention on in a set of treated markets
(geographies) and leaves the rest as controls. ``geolift`` aggregates the
treated markets into a single treated series and builds a synthetic
counterfactual from the untreated markets via :func:`statspai.synth.synth`, so
the estimate, inference, and the observed-vs-counterfactual plot all come from
the tested synthetic-control machinery. The result is the unified
:class:`~statspai.core.results.CausalResult`, so ``sp.counterfactual_plot`` and
``sp.effect_summary`` work out of the box.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["geolift"]

_TREATED_LABEL = "_treated_geos"
_TREATED_COLUMN = "_geolift_treated"
_DISTRIBUTIONAL = ("discos", "distributional")


@accepts_aliases(y="outcome")
def geolift(
    data: pd.DataFrame,
    outcome: str,
    geo: str,
    time: str,
    treated_geos: Any,
    treatment_time: Any,
    *,
    agg: str = "mean",
    method: str = "classic",
    alpha: float = 0.05,
    **synth_kwargs: Any,
) -> CausalResult:
    """Estimate geo-experiment lift via synthetic control.

    Parameters
    ----------
    data : pandas.DataFrame
        Long panel: one row per (geo, time).
    outcome : str
        Outcome / KPI column (e.g. sales, conversions).
    geo : str
        Geography (market) id column.
    time : str
        Time column.
    treated_geos : scalar or sequence
        The geography (or geographies) the intervention was switched on in.
    treatment_time : any
        First treated period (inclusive). Earlier periods train the synthetic
        control.
    agg : {'mean', 'sum'}, default 'mean'
        How to aggregate multiple treated geos into one treated series. Every
        column the call names (``covariates``, ``special_predictors``,
        ``outcomes``) is aggregated the same way. Each treated geo needs an
        outcome in every period, and those other columns in the same periods
        as the other treated geos; a gap is refused, because it would change
        what is averaged or lower the sum.
    method : str, default 'classic'
        Synthetic-control method passed to :func:`sp.synth` (e.g. ``'classic'``,
        ``'augmented'``, ``'sdid'``). ``'staggered'`` takes its treatment
        indicator from ``treated_geos`` and ``treatment_time``. The
        distributional synthetic control needs the individual outcomes in
        each market and period and is refused here; call :func:`sp.discos`
        on them.

        .. versionchanged:: 1.68
           The distributional method raises ``MethodIncompatibility``.
    alpha : float, default 0.05
        Significance level forwarded to :func:`sp.synth`.
    **synth_kwargs
        Extra keyword arguments forwarded to :func:`sp.synth` (e.g.
        ``covariates``, ``inference``).

    Returns
    -------
    CausalResult
        ``estimand='ATT'`` — the average post-period lift of the treated
        markets. ``model_info`` adds ``treated_geos``, ``agg``, and a
        ``relative_lift_pct`` (lift as a share of the synthetic counterfactual).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> trend = np.cumsum(rng.normal(0.5, 1, 30))
    >>> rows = [(f'dma{g}', w, 100 + g + (1 + 0.05 * g) * trend[w]
    ...          + 8 * (g in (3, 4) and w >= 20) + rng.normal(0, 0.3))
    ...         for g in range(12) for w in range(30)]
    >>> df = pd.DataFrame(rows, columns=['dma', 'week', 'sales'])
    >>> res = sp.geolift(
    ...     df, outcome='sales', geo='dma', time='week',
    ...     treated_geos=['dma3', 'dma4'], treatment_time=20,
    ... )
    >>> bool(abs(res.estimate - 8) < 1)
    True
    """
    if agg not in ("mean", "sum"):
        raise ValueError(f"agg must be 'mean' or 'sum'; got {agg!r}.")
    # The treated markets become one series, so there is one value per period
    # and sp.discos would fall back to comparing the quantiles of each market
    # over time. Those ignore the order of the periods: a donor that runs the
    # path backwards fits as well as one that runs along it.
    if isinstance(method, str) and method.strip().lower() in _DISTRIBUTIONAL:
        raise MethodIncompatibility(
            f"geolift(method={method!r}): the distributional synthetic control "
            "compares the distribution of individual outcomes within each market "
            "and period, and geolift() has one aggregated value for each.",
            recovery_hint="For the average lift use method='classic', 'augmented' "
            "or 'sdid'. For the effect on the distribution call sp.discos(...) on "
            "the individual rows (several per market and period), one treated "
            "market at a time.",
            diagnostics={"method": method},
            alternative_functions=["sp.discos", "sp.synth", "sp.sdid"],
        )
    check_columns(
        data, {"outcome": outcome, "geo": geo, "time": time}, function="sp.geolift"
    )

    if np.isscalar(treated_geos) or isinstance(treated_geos, str):
        treated_list: List[Any] = [treated_geos]
    else:
        treated_list = list(treated_geos)
    if not treated_list:
        raise ValueError("treated_geos must name at least one geography.")

    all_geos = set(pd.unique(data[geo]))
    missing = [g for g in treated_list if g not in all_geos]
    if missing:
        raise ValueError(f"treated_geos not found in data: {missing}.")
    control_geos = [g for g in all_geos if g not in set(treated_list)]
    if len(control_geos) < 2:
        raise ValueError(
            f"Need >= 2 control geographies; got {len(control_geos)}. "
            "Geo-lift builds the counterfactual from untreated markets."
        )
    if _TREATED_LABEL in all_geos:
        raise ValueError(
            f"data already contains a geo named {_TREATED_LABEL!r}; rename it."
        )

    # Several methods sort the unit ids, so a text label among numbers cannot
    # be used: numeric ids keep the id of the first treated market.
    text_ids = all(isinstance(g, str) for g in all_geos)
    label = _TREATED_LABEL if text_ids else treated_list[0]

    if synth_kwargs.get("treatment") is not None:
        raise MethodIncompatibility(
            "geolift() takes the treated markets and the start from "
            "treated_geos= and treatment_time=; treatment= is not used.",
            recovery_hint="Drop treatment=, or call sp.synth(..., "
            "method='staggered') for markets that start at different times.",
        )
    # Aggregate treated geos into one treated series.
    columns = [outcome, *_named_columns(data, synth_kwargs, {geo, time, outcome})]
    treated_rows = data[data[geo].isin(treated_list)]
    for column in columns:
        _require_complete_treated_geos(
            data, treated_rows, column, geo, time, anywhere=column == outcome
        )
    grouped = treated_rows.groupby(time)[columns]
    aggregated = grouped.sum(min_count=1) if agg == "sum" else grouped.mean()
    agg_series = aggregated.reset_index()
    agg_series[geo] = label

    control_rows = data[data[geo].isin(control_geos)][[geo, time, *columns]]
    panel = pd.concat(
        [control_rows, agg_series[[geo, time, *columns]]], ignore_index=True
    )
    if method == "staggered":
        started = (panel[geo] == label) & (panel[time] >= treatment_time)
        panel[_TREATED_COLUMN] = started.astype(int)
        synth_kwargs["treatment"] = _TREATED_COLUMN

    from ..synth import synth

    result = synth(
        panel,
        outcome=outcome,
        unit=geo,
        time=time,
        treated_unit=label,
        treatment_time=treatment_time,
        method=method,
        placebo=synth_kwargs.pop("placebo", False),
        alpha=alpha,
        **synth_kwargs,
    )

    # Re-frame as geo-lift and add a relative-lift summary.
    rel_pct = _relative_lift_pct(result)
    result.method = f"Geo-lift (synthetic control, method={method})"
    if isinstance(result.model_info, dict):
        result.model_info.update(
            {
                "design": "geo-lift",
                "treated_geos": treated_list,
                "n_treated_geos": len(treated_list),
                "n_control_geos": len(control_geos),
                "agg": agg,
                "relative_lift_pct": rel_pct,
            }
        )
    return result


def _named_columns(data: pd.DataFrame, options: Any, known: Any) -> List[str]:
    """Columns besides the outcome that the ``synth`` options refer to."""
    named: List[str] = []
    for key in ("covariates", "outcomes"):
        value = options.get(key)
        named += [value] if isinstance(value, str) else list(value or [])
    named += [spec[0] for spec in options.get("special_predictors") or []]
    extra = [c for c in dict.fromkeys(named) if c not in known]
    check_columns(data, {"covariates": extra}, function="sp.geolift")
    text = [c for c in extra if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        raise MethodIncompatibility(
            f"geolift() cannot average the text columns {text} over markets.",
            recovery_hint="Turn them into 0/1 columns first (pd.get_dummies).",
        )
    return extra


def _require_complete_treated_geos(
    data: pd.DataFrame,
    treated: pd.DataFrame,
    column: str,
    geo: str,
    time: str,
    *,
    anywhere: bool,
) -> None:
    """Refuse periods in which only some treated markets have ``column``.

    With ``anywhere`` (the outcome) periods in which none has it count too; a
    covariate may be recorded in some periods only.
    """
    seen = treated.dropna(subset=[column]).groupby(time)[geo].nunique()
    seen = seen.reindex(sorted(data[time].dropna().unique()), fill_value=0)
    short = seen < treated[geo].nunique()
    gaps = seen.index[short if anywhere else short & (seen > 0)].tolist()
    if gaps:
        there = set(treated.loc[treated[time] == gaps[0]].dropna(subset=[column])[geo])
        absent = [g for g in treated[geo].unique() if g not in there]
        raise DataInsufficient(
            f"Treated market(s) {absent[:5]!r} have no {column!r} at {gaps[0]!r} "
            f"({len(gaps)} such period(s) in all); the aggregate would not describe "
            "the same markets over time.",
            recovery_hint="Impute the gaps, or drop those markets or periods.",
            diagnostics={"periods": gaps[:20], "column": column},
        )


def _relative_lift_pct(result: CausalResult) -> Optional[float]:
    """Post-period lift as a percentage of the synthetic counterfactual."""
    try:
        from ..plots.counterfactual import counterfactual_data

        data = counterfactual_data(result)
        post = data[data["post"]] if "post" in data.columns else data
        cf_mean = float(post["counterfactual"].mean())
        eff_mean = float(post["point_effect"].mean())
        if not np.isfinite(cf_mean) or abs(cf_mean) < 1e-12:
            return None
        return 100.0 * eff_mean / cf_mean
    except (TypeError, KeyError, ValueError, ZeroDivisionError):
        # Secondary display metric only; the ATT estimate is unaffected.
        return None
