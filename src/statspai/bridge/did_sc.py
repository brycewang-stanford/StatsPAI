"""
Bridge: compare a 2x2 DiD with a synthetic control on one treated unit.

Motivated by Sun, Xie & Zhang (2025, arXiv 2503.11375), who show that
DiD and SC can be combined into a doubly robust estimator identified
under *either* parallel trends *or* the SC condition. This bridge is a
heuristic diagnostic in that spirit, **not** their estimator: it fits the
two paths separately (cell-mean 2x2 DiD and classic SCM, each with a
placebo SE over the control units), tests their agreement, and reports
an inverse-variance combination. That combination has no double
robustness guarantee -- if only one of the two identifying conditions
holds, the combined number inherits the other path's bias in proportion
to its precision weight. Read the agreement test, not the combination.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from .core import BridgeResult, _agreement_test, _dr_combine, _register

# Placebo units behind a standard error: fewer say nothing about spread.
_MIN_PLACEBOS = 3


@_register("did_sc")
def did_sc_bridge(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treated_unit: Any,
    treatment_time: int,
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> BridgeResult:
    """
    Compare DiD (path A: parallel trends) against Synthetic Control
    (path B: factor-model fit) on the same single-treated-unit panel.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel.
    y : str
        Outcome column.
    unit : str
        Unit identifier column.
    time : str
        Time period column (numeric).
    treated_unit : scalar or list of one
        Treated unit identifier.
    treatment_time : int
        First treatment period.
    covariates : list[str], optional
        Pre-treatment covariates for the synthetic control. The
        difference-in-differences path does not use them.
    alpha : float, default 0.05
        Level of the agreement test and of the intervals.

    Notes
    -----
    Both standard errors come from placebos, which is what one treated unit
    allows. For DiD every control unit in turn is compared with the other
    controls, and the standard deviation of those contrasts is the standard
    error. A bootstrap over units cannot see the noise of the treated unit:
    it either draws the same unit again or does not draw it at all.

    .. versionchanged:: 1.61.0
        A list of several treated units is refused. The synthetic control was
        fitted for the first unit of the list only, with the others among its
        donors, so the result depended on the order of the list.
    """
    # Normalise treated unit to a single id for this bridge.
    if isinstance(treated_unit, (list, tuple, set)):
        treated_units = list(treated_unit)
    else:
        treated_units = [treated_unit]
    if len(treated_units) != 1:
        raise MethodIncompatibility(
            f"bridge did_sc compares the paths for one treated unit; got "
            f"{len(treated_units)}.",
            recovery_hint=(
                "For several treated units sp.sdid runs both paths: pass the "
                "list as treated_unit with method='did' and with method='sc'. "
                "sp.gsynth takes a list too."
            ),
        )

    # ---------- Path A: classical 2×2 DID ---------- #
    df = data.copy()
    df["_post"] = (df[time] >= treatment_time).astype(int)
    df["_treat"] = df[unit].isin(treated_units).astype(int)

    # Mean outcomes in the four cells
    cell_means = df.groupby(["_treat", "_post"])[y].mean()
    try:
        m_t1_post = cell_means.loc[(1, 1)]
        m_t1_pre = cell_means.loc[(1, 0)]
        m_t0_post = cell_means.loc[(0, 1)]
        m_t0_pre = cell_means.loc[(0, 0)]
    except KeyError as e:  # pragma: no cover - validates user input
        raise ValueError(
            f"DiD path: missing cell {e!r}. Check that treated_unit "
            f"and treatment_time produce non-empty pre/post × treat/control "
            f"groups."
        )
    att_did = float((m_t1_post - m_t1_pre) - (m_t0_post - m_t0_pre))

    # SE for DiD: the same contrast for each control unit against the others.
    units = df[unit].unique()
    donor_units = [u for u in units if u not in treated_units]
    controls = df[df["_treat"] == 0]
    cells = controls.groupby([unit, "_post"])[y].agg(["sum", "count"]).unstack("_post")
    total = cells.sum()
    placebo_did = []
    for u in donor_units:
        row = cells.loc[u] if u in cells.index else None
        if row is None or not (row["count"] > 0).all():
            continue  # no rows before or after: there is no placebo contrast
        rest = total - row.fillna(0.0)
        if not (rest["count"] > 0).all():
            continue
        own, others = row["sum"] / row["count"], rest["sum"] / rest["count"]
        placebo_did.append(float((own[1] - own[0]) - (others[1] - others[0])))
    if len(placebo_did) < _MIN_PLACEBOS:
        raise DataInsufficient(
            f"bridge did_sc: {len(placebo_did)} control units have rows before "
            f"and after treatment_time; at least {_MIN_PLACEBOS} are needed for "
            "a standard error.",
            recovery_hint="Add control units. The estimate alone is sp.did.",
            diagnostics={"estimate_did": att_did},
        )
    se_did = float(np.std(placebo_did, ddof=1))

    # ---------- Path B: Synthetic Control ---------- #
    from ..synth.scm import SyntheticControl

    def _sc_gap(target: Any) -> float:
        """Mean post-treatment gap of ``target`` from its synthetic control."""
        fit = SyntheticControl(
            data=data,
            outcome=y,
            unit=unit,
            time=time,
            treated_unit=target,
            treatment_time=treatment_time,
            covariates=covariates,
        ).fit(placebo=False)
        gaps = fit.model_info.get("gap_table")
        if not isinstance(gaps, pd.DataFrame):
            raise RuntimeError("SyntheticControl result did not expose gap_table")
        return float(gaps.loc[gaps["time"] >= treatment_time, "gap"].mean())

    # A failure here propagates: without path B there is nothing to compare.
    sc_estimate = _sc_gap(treated_units[0])

    # Placebo SE: the same gap for (up to 20) control units
    placebo = []
    tried = donor_units[:20]
    for du in tried:
        try:
            placebo.append(_sc_gap(du))
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                f"did_sc_bridge placebo synthetic control for donor {du!r}",
                exc,
                "it is left out of the placebo standard error",
            )
    if len(placebo) < _MIN_PLACEBOS:
        raise DataInsufficient(
            f"bridge did_sc: {len(placebo)} of {len(tried)} placebo synthetic "
            f"controls could be fitted; at least {_MIN_PLACEBOS} are needed for a "
            "standard error.",
            recovery_hint="Add control units with complete pre-treatment outcomes.",
            diagnostics={"estimate_did": att_did, "estimate_sc": sc_estimate},
        )
    sc_se = float(np.std(placebo, ddof=1))
    sc_detail: Dict[str, Any] = {
        "n_placebo": len(placebo),
        "n_placebo_did": len(placebo_did),
        "n_controls": len(donor_units),
        "se_method": "placebo",
    }

    # ---------- Agreement test + DR combine ---------- #
    diff, diff_se, diff_p = _agreement_test(att_did, se_did, sc_estimate, sc_se)
    est_dr, se_dr = _dr_combine(att_did, se_did, sc_estimate, sc_se, diff_p, alpha)

    _result = BridgeResult(
        kind="did_sc",
        path_a_name="DiD (parallel trends)",
        path_b_name="Synthetic Control (factor model)",
        estimate_a=att_did,
        estimate_b=sc_estimate,
        se_a=se_did,
        se_b=sc_se,
        diff=diff,
        diff_se=diff_se,
        diff_p=diff_p,
        estimate_dr=est_dr,
        se_dr=se_dr,
        n_obs=len(df),
        detail=sc_detail,
        reference="Sun, Xie & Zhang (2025), arXiv 2503.11375",
        alpha=alpha,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bridge.did_sc_bridge",
            params={
                "y": y,
                "unit": unit,
                "time": time,
                "treatment_time": int(treatment_time),
                "covariates": list(covariates) if covariates else None,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
