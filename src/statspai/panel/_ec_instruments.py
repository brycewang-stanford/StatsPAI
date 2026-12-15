"""Instrument sets of error-components IV estimators.

In ``u_it = mu_i + nu_it`` an exogenous variable supplies two instruments,
its within part ``QX`` and its panel means ``PX`` (Baltagi's EC2SLS), and
on a balanced panel also its value in every single period, ``X*``
(Amemiya-MaCurdy). A variable that is correlated with ``mu_i`` but not with
``nu_it`` supplies ``QX`` only, and on a balanced panel its deviations from
the panel mean in every single period, ``(QX)*`` (Breusch-Mizon-Schmidt).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["INSTRUMENT_METHODS", "between_set", "by_period", "split_exogeneity"]

INSTRUMENT_METHODS = ("bvk", "baltagi", "am", "bms")


def split_exogeneity(
    names: Sequence[str], within_only: Sequence[str], function: str
) -> Tuple[List[int], List[int]]:
    """Positions in ``names`` of the doubly and of the singly exogenous."""
    unknown = [v for v in within_only if v not in names]
    if unknown:
        raise MethodIncompatibility(
            f"{function}: within_instruments= marks instruments that are "
            f"already in the model; {unknown} are not among {list(names)}.",
            recovery_hint="Name the variable in x= or instruments= too, and "
            "list it in within_instruments= to use its within part only.",
        )
    single = [j for j, v in enumerate(names) if v in set(within_only)]
    return [j for j in range(len(names)) if j not in single], single


def by_period(
    values: np.ndarray, unit: np.ndarray, period: np.ndarray, n_units: int
) -> np.ndarray:
    """``X*``: one row per unit, one column per variable and period."""
    n_periods = int(period.max()) + 1
    k = values.shape[1]
    out = np.zeros((n_units, n_periods * k))
    for j in range(k):
        out[unit, period + j * n_periods] = values[:, j]
    return out


def between_set(
    X: np.ndarray,
    Xbar: np.ndarray,
    unit: np.ndarray,
    period: Optional[np.ndarray],
    double: Sequence[int],
    single: Sequence[int],
    method: str,
    function: str,
) -> np.ndarray:
    """Instruments that are constant within units, one row per unit.

    ``X`` holds the instruments in levels (``n x p``), ``Xbar`` their unit
    means (``N x p``). Without the constant.
    """
    parts = [Xbar[:, list(double)]]
    if method in ("am", "bms"):
        n_units = Xbar.shape[0]
        if period is None:
            raise MethodIncompatibility(
                f"{function}: inst_method={method!r} uses the value of the "
                "instruments in every period and needs time=.",
                recovery_hint="Pass time='<time column>'.",
            )
        n_periods = int(period.max()) + 1
        cells = np.unique(unit * n_periods + period)
        if len(cells) != len(unit) or len(unit) != n_units * n_periods:
            raise MethodIncompatibility(
                f"{function}: inst_method={method!r} is defined for a "
                "balanced panel: every unit needs its value in every period.",
                recovery_hint="Use inst_method='baltagi', or keep the units "
                "observed in all periods.",
            )
        parts.append(by_period(X[:, list(double)], unit, period, n_units))
        if method == "bms" and single:
            cols = list(single)
            dev = X[:, cols] - Xbar[unit][:, cols]
            parts.append(by_period(dev, unit, period, n_units))
    return np.column_stack(parts)
