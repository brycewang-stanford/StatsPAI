"""Chamberlain's projection of the unit effect.

Chamberlain [@chamberlain1982multivariate] replaces the unit effect of

    y_it = x_it'b + c_i + u_it

by its linear projection on the regressors of *every* period,
``c_i = a + x_i1'l_1 + ... + x_iT'l_T + v_i``. ``method='chamberlain'`` is
random-effects GLS of ``y_it`` on ``x_it`` and the time-invariant block
``x_i1 ... x_iT`` (Stata ``xtreg, re`` with these columns added). On a
balanced panel ``b`` is the within estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

PREFIX = "_lambda_"
_ALTERNATIVES = ["sp.panel(method='mundlak')", "sp.panel(method='fe')"]


def period_label(value: Any) -> str:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        stamp = pd.Timestamp(value)
        return str(stamp.date() if stamp == stamp.normalize() else stamp)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def lambda_name(var: str, period: Any) -> str:
    """Coefficient name of ``var`` observed in ``period``."""
    return f"{PREFIX}{var}_t{period_label(period)}"


@dataclass
class BalancedPanel:
    """Row positions of a balanced panel: ``rows[i, t]``."""

    rows: np.ndarray
    unit: np.ndarray
    periods: List[Any]

    @property
    def n_units(self) -> int:
        return int(self.rows.shape[0])

    @property
    def n_periods(self) -> int:
        return int(self.rows.shape[1])


def balanced_layout(df: pd.DataFrame, entity: str, time: str) -> BalancedPanel:
    """The unit x period layout of ``df``, which must be balanced.

    The regressors of a period in which a unit is not observed are unknown,
    so the projection is not defined for that unit. R ``plm::piest`` refuses
    unbalanced data for the same reason.
    """
    unit, units = pd.factorize(df[entity])
    period, periods = pd.factorize(df[time], sort=True)
    n, t = len(units), len(periods)
    counts = np.zeros((n, t), dtype=int)
    np.add.at(counts, (unit, period), 1)
    if (counts > 1).any():
        i, p = np.argwhere(counts > 1)[0]
        raise MethodIncompatibility(
            "sp.panel(method='chamberlain'): each unit can appear only once "
            f"in a period; {entity}={units[i]!r} has {counts[i, p]} rows in "
            f"{time}={periods[p]!r}.",
            recovery_hint="Aggregate or drop the repeated rows first.",
            diagnostics={"n_repeated_cells": int((counts > 1).sum())},
        )
    complete = int((counts == 1).all(axis=1).sum())
    if complete < n:
        raise MethodIncompatibility(
            "sp.panel(method='chamberlain') needs a balanced panel: the "
            "projection uses the regressors of every period, and "
            f"{n - complete} of {n} units miss at least one of the {t} "
            "periods (rows with missing values are not used).",
            recovery_hint="Pass balance=True to keep the "
            f"{complete} complete units, or use method='mundlak', whose "
            "slopes are the within estimates on an unbalanced panel too.",
            diagnostics={
                "n_units": n,
                "n_periods": t,
                "n_complete_units": complete,
            },
            alternative_functions=_ALTERNATIVES,
        )
    if t < 2:
        raise DataInsufficient(
            "sp.panel(method='chamberlain') needs at least two periods.",
            recovery_hint="A single cross-section is sp.regress.",
            diagnostics={"n_periods": t},
        )
    rows = np.empty((n, t), dtype=int)
    rows[unit, period] = np.arange(len(df))
    return BalancedPanel(rows, unit, list(periods))


def wide_columns(
    df: pd.DataFrame, indep_vars: List[str], layout: BalancedPanel
) -> Tuple[np.ndarray, List[str]]:
    """``x_i1 ... x_iT`` of every regressor (one row per unit) and names."""
    blocks, names = [], []
    for var in indep_vars:
        try:
            blocks.append(df[var].to_numpy(dtype=float)[layout.rows])
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"sp.panel(method='chamberlain'): regressor {var!r} is not " "numeric.",
                recovery_hint=f"Write C({var}) in the formula for a factor.",
                diagnostics={"regressor": var, "dtype": str(df[var].dtype)},
            ) from exc
        names += [lambda_name(var, p) for p in layout.periods]
    return np.hstack(blocks), names


def between_rank(columns: np.ndarray) -> int:
    """Rank of unit-level ``columns`` once a constant is removed."""
    from .xt_tools import _scaled_rank

    return int(_scaled_rank(columns - columns.mean(axis=0), columns))


def require_between_df(n_units: int, rank: int) -> None:
    """The between regression on the projection columns and a constant needs
    a residual degree of freedom."""
    if n_units <= rank + 1:
        raise DataInsufficient(
            f"sp.panel(method='chamberlain'): {n_units} units are too few for "
            "a projection on the regressors of every period.",
            recovery_hint="Use method='mundlak' (one column per regressor), "
            "fewer regressors or fewer periods.",
            diagnostics={"n_units": n_units, "projection_rank": rank},
            alternative_functions=_ALTERNATIVES,
        )


def projection_predict(result: Any, new: pd.DataFrame, what: str) -> np.ndarray:
    """``x'b`` on new data, with the projection columns built from the rows
    of each unit in the periods of the fit."""
    if what not in ("mean", "link"):
        raise MethodIncompatibility(
            f"predict(what={what!r}) on new data is not available after "
            "method='chamberlain'.",
            recovery_hint="Use what='mean', or sp.lincom for the standard "
            "error of a linear combination.",
            diagnostics={"what": what},
        )
    slopes = list(result._indep_vars)
    entity, time = result._entity, result._time
    missing = [c for c in (entity, time, *slopes) if c not in new.columns]
    if missing:
        raise MethodIncompatibility(
            f"Prediction data missing column(s): {missing}",
            recovery_hint="Pass the entity and time columns and every "
            "regressor. For a transformed term (np.log(x), C(g)) build the "
            "column first and refit on it.",
            diagnostics={"missing_columns": missing},
        )
    params = {str(k): float(v) for k, v in zip(result.params.index, result.params)}
    labels = np.array([period_label(p) for p in new[time]], dtype=object)
    if pd.DataFrame({"i": new[entity].to_numpy(), "t": labels}).duplicated().any():
        raise MethodIncompatibility(
            "predict(): a unit has more than one row in a period.",
            recovery_hint="Aggregate or drop the repeated rows first.",
        )
    out = np.full(len(new), params.get("Intercept", params.get("const", 0.0)))
    for var in slopes:
        x = new[var].to_numpy(dtype=float)
        out = out + params.get(var, 0.0) * x
        stem = f"{PREFIX}{var}_t"
        for name in [k for k in params if k.startswith(stem)]:
            at = labels == name[len(stem) :]
            source = pd.Series(x[at], index=pd.Index(new[entity].to_numpy()[at]))
            value = source.reindex(new[entity].to_numpy()).to_numpy()
            if np.isnan(value).any():
                n_units = int(new[entity][np.isnan(value)].nunique())
                raise MethodIncompatibility(
                    f"predict(): {n_units} unit(s) have no value of {var!r} in "
                    f"period {name[len(stem):]}, which the projection uses.",
                    recovery_hint="Pass every period of the fit for each unit.",
                    diagnostics={"regressor": var, "n_units": n_units},
                )
            out = out + params[name] * value
    return np.asarray(out, dtype=float)
