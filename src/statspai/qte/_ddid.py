"""Distributional DiD of Callaway, Li and Oka (2018) for ``sp.qdid``.

``sp.qdid(method='ddid2')`` lives here. The QTT of the treated is
identified with two periods of panel data under distributional parallel
trends plus a copula restriction: the dependence between the untreated
change and the pre-period rank is the same for treated and control units.
The counterfactual sample is indexed over **control** units ``j``:

    cf_j = (Y_post,j - Y_pre,j) + Q10(F00(Y_pre,j))

with ``F00`` the right-continuous ECDF of the control pre-period outcomes
and ``Q10`` the type-1 quantile function of the treated pre-period
outcomes. The QTT is ``Q11(tau)`` minus the type-1 ``tau``-quantile of
``{cf_j}``.

Provenance: written from Callaway, Li and Oka (2018), the qte 2.1.0 help
pages of ``ddid`` / ``ddid_gt`` and the qte NEWS, then checked against
black-box output of qte 2.1.0 ``ddid`` and qte 1.3.1 ``ddid2``. qte is
GPL-3 and its source code was not read.

References
----------
callaway2018quantile
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._core import ecdf_at, quantile_type1


def ddid2_point(
    y10: np.ndarray,
    y11: np.ndarray,
    y00: np.ndarray,
    y01: np.ndarray,
    taus: np.ndarray,
    qtype: int,
) -> Tuple[np.ndarray, float]:
    """QTT curve and ATT of the distributional DiD.

    ``y00`` / ``y01`` are the control units' pre / post outcomes, aligned by
    unit. ``qtype=1`` is qte 2.1.0 ``ddid``; its ATT is the mean of the
    treated post-period outcomes minus the mean of the counterfactual
    sample. ``qtype=7`` is qte 1.3.1 ``ddid2``, which takes ``Q11`` as an R
    type-7 quantile (the rest stays type-1) and reports the mean DiD.
    """
    u = ecdf_at(y00, y00)
    cf = (y01 - y00) + quantile_type1(y10, u)
    if qtype == 7:
        q11 = np.quantile(y11, taus)
        ate = float(np.mean(y11) - np.mean(y10) - (np.mean(y01) - np.mean(y00)))
    else:
        q11 = quantile_type1(y11, taus)
        ate = float(np.mean(y11) - np.mean(cf))
    return np.asarray(q11 - quantile_type1(cf, taus)), ate


def ddid2_cells(
    data: pd.DataFrame, y: str, group: str, time: str, id: str
) -> Dict[str, Any]:
    """Validate a balanced two-period panel and split it by group.

    Returns the treated and control outcomes as ``(n, 2)`` arrays of
    ``(pre, post)`` rows, one row per unit, plus the row count used.
    """
    missing = [c for c in (y, group, time, id) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"sp.qdid(method='ddid2'): column(s) {missing} not in data.",
            recovery_hint="Pass existing column names to y=, group=, time= " "and id=.",
            diagnostics={"missing": missing},
        )
    df = data[[y, group, time, id]].dropna()
    n_dropped = len(data) - len(df)
    for col in (group, time):
        vals = set(pd.unique(df[col]))
        if not vals <= {0, 1}:
            raise MethodIncompatibility(
                f"sp.qdid(method='ddid2'): {col}= must be coded 0/1, got "
                f"values {sorted(map(str, vals))[:5]}.",
                recovery_hint="Recode the group to 0 = control / 1 = treated "
                "and the time to 0 = pre / 1 = post.",
                diagnostics={"column": col},
            )
    if df.duplicated([id, time]).any():
        n_dup = int(df.duplicated([id, time]).sum())
        raise MethodIncompatibility(
            f"sp.qdid(method='ddid2'): {n_dup} duplicated ({id}, {time}) "
            "rows. The estimator needs one row per unit and period.",
            recovery_hint=f"Drop or aggregate duplicate rows so that "
            f"({id}, {time}) is unique.",
            diagnostics={"n_duplicated": n_dup},
        )
    if (df.groupby(id)[group].nunique() > 1).any():
        raise MethodIncompatibility(
            f"sp.qdid(method='ddid2'): {group}= changes within a unit. It "
            "marks the treated group, so it must be constant over time.",
            recovery_hint=f"Code {group}=1 in both periods for units treated "
            "in the post period.",
            diagnostics={"group": group},
        )
    df = df.assign(**{time: df[time].astype(int), group: df[group].astype(int)})
    wide = df.pivot(index=id, columns=time, values=y).reindex(columns=[0, 1])
    n_bad = int(wide.isna().any(axis=1).sum())
    if n_bad:
        after_na = (
            f", after dropping {n_dropped} row(s) with missing values"
            if n_dropped
            else ""
        )
        raise DataInsufficient(
            "sp.qdid(method='ddid2') needs a balanced panel: every unit "
            f"observed in both periods ({n_bad} of {len(wide)} unit(s) are "
            f"not{after_na}).",
            recovery_hint="Keep the units observed in both periods, e.g. "
            f"data[data.groupby('{id}')['{time}'].transform('nunique') == 2].",
            diagnostics={"n_unbalanced_units": n_bad, "n_rows_dropped_na": n_dropped},
        )
    g = df.groupby(id)[group].first().reindex(wide.index).to_numpy()
    yy = wide.to_numpy(dtype=float)
    treated, control = yy[g == 1], yy[g == 0]
    for label, arr in (("treated", treated), ("control", control)):
        if len(arr) < 2:
            raise DataInsufficient(
                f"sp.qdid(method='ddid2'): {len(arr)} {label} unit(s); at "
                "least 2 are needed.",
                recovery_hint="Use a panel with at least two treated and two "
                "control units.",
                diagnostics={"n_" + label: len(arr)},
            )
    return {"treated": treated, "control": control, "n_obs": 2 * len(wide)}


def ddid2_fit(
    cells: Dict[str, Any],
    taus: np.ndarray,
    qtype: int,
    n_boot: int,
    alpha: float,
    seed: int,
) -> Dict[str, Any]:
    """Point estimates plus a unit bootstrap stratified by group."""
    tr, co = cells["treated"], cells["control"]
    qtt, ate = ddid2_point(tr[:, 0], tr[:, 1], co[:, 0], co[:, 1], taus, qtype)
    rng = np.random.RandomState(seed)
    boot = np.empty((n_boot, len(taus)))
    for b in range(n_boot):
        bt = tr[rng.choice(len(tr), len(tr), replace=True)]
        bc = co[rng.choice(len(co), len(co), replace=True)]
        boot[b] = ddid2_point(bt[:, 0], bt[:, 1], bc[:, 0], bc[:, 1], taus, qtype)[0]
    return {
        "effects": qtt,
        "ate": ate,
        "se": np.std(boot, axis=0, ddof=1),
        "ci_lower": np.percentile(boot, 100 * alpha / 2, axis=0),
        "ci_upper": np.percentile(boot, 100 * (1 - alpha / 2), axis=0),
        "n_treated": len(tr),
        "n_control": len(co),
    }
