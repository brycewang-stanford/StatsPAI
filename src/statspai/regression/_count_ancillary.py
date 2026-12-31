"""The ancillary-parameter table of ``sp.nbreg`` (Stata's ``/lnalpha`` rows).

Stata ``nbreg`` estimates ``ln(alpha)`` (``ln(delta)`` for NB1) as a free
parameter: ``e(b)`` holds ``/lnalpha`` and the table below the
coefficients prints it with its standard error and interval, followed by
``alpha = exp(lnalpha)``, whose standard error is the delta-method
``alpha * se(lnalpha)`` and whose interval is the exponentiated interval
of ``lnalpha`` (not ``alpha +- z se``).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .._deferred import stats


def ancillary_table(
    ln_value: float, se_ln: float, label: str, level_alpha: float
) -> pd.DataFrame:
    """``/ln<label>`` and ``<label>`` with SE and normal interval.

    Parameters
    ----------
    ln_value : float
        The estimate of ``ln(alpha)`` (or ``ln(delta)``).
    se_ln : float
        Its standard error; NaN when the dispersion sits at its boundary.
    label : str
        ``'alpha'`` (NB2) or ``'delta'`` (NB1).
    level_alpha : float
        Significance level of the interval (0.05 for 95%).

    Returns
    -------
    DataFrame
        Index ``['/ln<label>', '<label>']``; columns ``coef``, ``std_err``,
        ``ci_lower``, ``ci_upper``.
    """
    z = float(stats.norm.ppf(1.0 - level_alpha / 2.0))
    lo, hi = ln_value - z * se_ln, ln_value + z * se_ln
    value = float(np.exp(ln_value))
    return pd.DataFrame(
        {
            "coef": [ln_value, value],
            "std_err": [se_ln, value * se_ln],
            "ci_lower": [lo, float(np.exp(lo))],
            "ci_upper": [hi, float(np.exp(hi))],
        },
        index=[f"/ln{label}", label],
    )


def ancillary_diagnostics(table: pd.DataFrame, level_alpha: float) -> Dict[str, float]:
    """Rows for ``summary()``'s diagnostics block (NaN rows are not printed)."""
    ln_name, name = table.index
    pct = f"{100 * (1 - level_alpha):g}%"
    return {
        ln_name: float(table.loc[ln_name, "coef"]),
        f"{ln_name} SE": float(table.loc[ln_name, "std_err"]),
        f"{name} SE": float(table.loc[name, "std_err"]),
        f"{name} {pct} CI lower": float(table.loc[name, "ci_lower"]),
        f"{name} {pct} CI upper": float(table.loc[name, "ci_upper"]),
    }
