"""``estat`` after a staggered DiD fit: aggregations, pre-trend test, cells.

Stata's ``csdid`` and ``jwdid`` both report their aggregations through
``estat``. The two results aggregate differently, so the dispatch is on what
the result carries: ATT(g,t) cells with influence functions go to
:func:`statspai.aggte`, an extended-TWFE regression to
:func:`statspai.etwfe_emfx`.

``estat pretrend`` and ``estat attgt`` are ``csdid``'s and ``csdid2``'s own:
the joint test that the pre-treatment ATT(g, t) are zero, and the list of the
ATT(g, t). Evidence: ``tests/reference_parity/test_csdid_estat_Stata_parity.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "DID_AGGREGATIONS",
    "DID_CELL_TABLES",
    "estat_did_aggregate",
    "estat_did_cells",
]

#: ``estat`` subcommand -> ``sp.aggte(type=)``
DID_AGGREGATIONS = {
    "simple": "simple",
    "group": "group",
    "calendar": "calendar",
    "event": "dynamic",
}

#: ``estat`` subcommands that read the ATT(g,t) cells themselves
DID_CELL_TABLES = ("pretrend", "attgt")


def _window(window: Optional[Sequence[float]]) -> Optional[tuple]:
    if window is None:
        return None
    try:
        lo, hi = (float(v) for v in window)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            "estat: window= takes two event times, (first, last).",
            recovery_hint="For example window=(-4, 5).",
            diagnostics={"window": repr(window)},
        ) from exc
    return (min(lo, hi), max(lo, hi))


def _between(span: Optional[tuple]) -> str:
    return "" if span is None else f"from {span[0]:g} to {span[1]:g}"


def _warn_long2_window(kind: str, span: Optional[tuple], info: Dict[str, Any]) -> None:
    """Say where the window of ``csdid, long2`` ends up in our event times.

    ``csdid`` applies ``window()`` to pre-treatment cells before the one-period
    correction that its event labels carry, so Tm# and window() disagree.
    """
    if (
        span is None
        or span[0] >= 0
        or info.get("parity") != "stata"
        or info.get("base_period") != "universal"
    ):
        return
    warnings.warn(
        f"estat {kind}: window= counts event times as the output lists them. "
        "After `csdid, long2`, csdid counts the pre-treatment ones one period "
        "later than its own labels, so its window(a b) is window=(a - 1, b) "
        "here, or window=(a - 1, b - 1) when b is negative too.",
        UserWarning,
        stacklevel=4,
    )


def estat_did_aggregate(
    result: Any,
    kind: str,
    *,
    window: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
) -> Any:
    """Aggregate a staggered DiD result the way ``estat <kind>`` does.

    After :func:`statspai.callaway_santanna` the call is
    ``sp.aggte(result, type=...)`` with ``csdid``'s conventions: the cohort
    shares of ``estat group`` are held fixed (``share_variance=False``; not
    after ``parity='csdid2'``, whose command carries their estimation) and
    ``window=(a, b)`` keeps the event times ``a..b``. After
    :func:`statspai.jwdid` / :func:`statspai.etwfe` it is
    ``sp.etwfe_emfx(result, type=...)``, with the pre-treatment effects
    listed when the model estimated them (``never``).
    """
    info = getattr(result, "model_info", None) or {}
    span = _window(window)
    if span is not None and kind != "event":
        raise MethodIncompatibility(
            f"estat {kind}: window= selects event times and applies to "
            "estat event only.",
            recovery_hint="Drop window=, or ask for the 'event' aggregation.",
        )
    if "treatment_params" in info and "hettype" in info:
        from ..did import etwfe_emfx

        if span is not None:
            raise MethodIncompatibility(
                "estat event after jwdid: window= is not carried to " "sp.etwfe_emfx.",
                recovery_hint="Aggregate with sp.etwfe_emfx(result, "
                "type='event') and select the rows of .detail.",
            )
        return etwfe_emfx(
            result,
            type=kind,
            alpha=alpha,
            include_leads=kind == "event" and info.get("cgroup") == "never",
        )
    if "_unit_cohorts" in info and "cohort_sizes" in info:
        from ..did import aggte

        kwargs: dict = {"type": DID_AGGREGATIONS[kind], "alpha": alpha}
        if kind == "group" and info.get("parity") != "csdid2":
            kwargs["share_variance"] = False
        if span is not None:
            kwargs["min_e"], kwargs["max_e"] = span
            _warn_long2_window(kind, span, info)
        return aggte(result, **kwargs)
    raise MethodIncompatibility(
        f"estat {kind} aggregates a staggered difference-in-differences fit; "
        "this result is neither a Callaway-Sant'Anna nor an extended-TWFE "
        "one.",
        recovery_hint="Fit with sp.callaway_santanna(...) or sp.jwdid(...) "
        "first. Other event-study estimators report their aggregation in "
        "the result itself (.detail, model_info['event_study']).",
        diagnostics={"method": getattr(result, "method", None)},
    )


def estat_did_cells(
    result: Any,
    kind: str,
    *,
    window: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """``estat pretrend`` / ``estat attgt`` after :func:`callaway_santanna`.

    ``window=(a, b)`` keeps the cells whose event time lies in ``a..b``, in
    the numbering of ``estat event``.
    """
    info = getattr(result, "model_info", None) or {}
    detail = getattr(result, "detail", None)
    psi = getattr(result, "_influence_funcs", None)
    if (
        "_unit_cohorts" not in info
        or psi is None
        or not isinstance(detail, pd.DataFrame)
        or not {"group", "time", "relative_time"} <= set(detail.columns)
    ):
        raise MethodIncompatibility(
            f"estat {kind} reads the ATT(g, t) of a Callaway-Sant'Anna fit, "
            "which this result does not carry.",
            recovery_hint="Pass the result of sp.callaway_santanna(...) itself, "
            "not an aggregation of it. After sp.jwdid / sp.etwfe with "
            "cgroup='never', sp.etwfe_emfx(result, type='event', "
            "include_leads=True) lists the pre-treatment effects.",
            diagnostics={"method": getattr(result, "method", None)},
        )
    span = _window(window)
    event_time = detail["relative_time"].to_numpy(dtype=float)
    keep = np.ones(len(detail), dtype=bool)
    if span is not None:
        keep = (event_time >= span[0]) & (event_time <= span[1])
    if kind == "attgt":
        return _cell_table(detail[keep], event_time, span, alpha)

    keep &= event_time < 0
    if not keep.any():
        before = sorted({int(e) for e in event_time if e < 0})
        raise DataInsufficient(
            "estat pretrend: there is no pre-treatment ATT(g, t)"
            + ("." if span is None else f" with an event time {_between(span)}."),
            recovery_hint=(
                f"The pre-treatment event times of this fit are {before}."
                if before
                else "Every cohort needs a period before its base period."
            ),
            diagnostics={"window": span, "pre_event_times": before},
        )
    if "survey_design" in info:
        raise MethodIncompatibility(
            "estat pretrend: the result of a design= fit does not keep what "
            "the test over a chosen set of cells needs.",
            recovery_hint="Read model_info['pretrend_test'], the test over all "
            "pre-treatment cells with the design's variance.",
        )
    _warn_long2_window(kind, span, info)
    from ..did._cs_conventions import pretest_pvalue_method
    from ..did.callaway_santanna import _pretrend_test

    psi = np.asarray(psi, dtype=float)
    found: Dict[str, Any] = _pretrend_test(  # type: ignore[assignment]
        detail[keep].reset_index(drop=True),
        psi[:, keep],
        psi.shape[0],
        cluster_ids=info.get("_cluster_ids"),
        pvalue_method=pretest_pvalue_method(info.get("parity")),
    )
    df, cells = int(found["df"]), int(keep.sum())
    if df == 0:
        raise DataInsufficient(
            "estat pretrend: the pre-treatment ATT(g, t) have no sampling "
            "variance, so there is nothing to test.",
            diagnostics={"n_cells": cells},
        )
    if df < cells:
        warnings.warn(
            f"estat pretrend: only {df} of the {cells} pre-treatment "
            "ATT(g, t) vary independently, because there are few units. The "
            f"test has {df} degrees of freedom; csdid and csdid2 count "
            f"{cells} and drop some cells from the statistic, so their chi2 "
            "and p-value differ. Do not rely on either: test fewer cells with "
            "window=.",
            UserWarning,
            stacklevel=3,
        )
    pvalue = float(found["pvalue"])
    return {
        "test": "Pre-trend test",
        "H0": "every pre-treatment ATT(g, t)"
        + ("" if span is None else f" with an event time {_between(span)}")
        + " is zero",
        "statistic": float(found["statistic"]),
        "statistic_label": f"chi2({df})",
        "df": df,
        "pvalue": pvalue,
        "pvalue_method": found["pvalue_method"],
        "pvalue_chi2": found["pvalue_chi2"],
        "pvalue_f": found["pvalue_f"],
        "n_cells": cells,
        "window": span,
        "interpretation": (
            f"REJECT H0 at {100 * alpha:g}%: the cohorts and their controls "
            "already moved apart before treatment."
            if pvalue < alpha
            else f"Do not reject H0 at {100 * alpha:g}%. This is not evidence "
            "that trends are parallel; the test may have little power."
        ),
    }


def _cell_table(
    cells: pd.DataFrame,
    event_time: np.ndarray,
    span: Optional[tuple],
    alpha: float,
) -> Dict[str, Any]:
    """The ATT(g, t) with pointwise normal intervals."""
    if cells.empty:
        raise DataInsufficient(
            f"estat attgt: no ATT(g, t) has an event time {_between(span)}.",
            recovery_hint="The event times of this fit are "
            f"{sorted({int(e) for e in event_time})}.",
            diagnostics={"window": span},
        )
    table = cells[["group", "time", "relative_time", "att", "se"]].copy()
    att, se = (table[c].to_numpy(dtype=float) for c in ("att", "se"))
    usable = np.isfinite(se) & (se > 0)
    z = np.full(len(table), np.nan)
    z[usable] = att[usable] / se[usable]
    half = stats.norm.ppf(1 - alpha / 2) * np.where(usable, se, np.nan)
    table["z"] = z
    table["pvalue"] = 2 * stats.norm.sf(np.abs(z))
    table["ci_lower"], table["ci_upper"] = att - half, att + half
    return {"test": "ATT(g, t)", "table": table.reset_index(drop=True)}
