"""Pieces of ``sp.margins`` kept out of ``margins.py``: elasticities and
list-valued ``at=``.

* ``slope=`` -- Stata's ``margins, eyex() / eydx() / dyex()``: the unit
  derivative ``dy/dx`` rescaled per row by ``x / y``, ``1 / y`` or ``x``
  before averaging (``atmeans``: at the means), with the delta-method
  Jacobian of the rescaled quantity; for a factor variable ``eydx`` is the
  change in the log prediction, ``ln y(level) - ln y(base)``, as Stata.
* ``at={'age': [20, 30]}`` -- Stata's ``at(age=(20 30))``: one block of rows
  per point of the Cartesian product of the value lists.
"""

from __future__ import annotations

from itertools import product as itertools_product
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = [
    "SLOPES",
    "slope_column",
    "rescale_slope",
    "log_change",
    "at_grid",
    "stack_at",
]

#: Stata's option names; R marginaleffects' ``slope=`` uses the same words.
SLOPES = ("dydx", "eyex", "eydx", "dyex")
_COLUMN = {"dydx": "dy/dx", "eyex": "ey/ex", "eydx": "ey/dx", "dyex": "dy/ex"}


def slope_column(slope: str) -> str:
    """Name of the estimate column for ``slope`` (``'dy/dx'`` ...)."""
    return _COLUMN[slope]


def check_slope(slope: str, fn: str = "margins") -> None:
    if slope not in SLOPES:
        raise MethodIncompatibility(
            f"{fn}: slope must be one of {list(SLOPES)}, got {slope!r}.",
            recovery_hint="'dydx' (default), or the elasticities 'eyex', "
            "'eydx', 'dyex' (Stata margins, eyex() / eydx() / dyex()).",
        )


def rescale_slope(
    slope: str,
    s: np.ndarray,
    js: np.ndarray,
    mu: np.ndarray,
    jmu: np.ndarray,
    x: np.ndarray,
    variable: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unit elasticities and their Jacobian rows.

    ``s`` is ``dy/dx`` per row with Jacobian ``js`` (rows x k), ``mu`` the
    prediction with Jacobian ``jmu`` and ``x`` the variable's value.
    ``eyex = s x / mu``, ``eydx = s / mu``, ``dyex = s x``.
    """
    if slope == "dydx":
        return s, js
    if slope in ("eyex", "eydx") and np.any(mu == 0):
        raise MethodIncompatibility(
            f"margins(slope={slope!r}): the prediction is zero in some row, "
            f"so the elasticity of y with respect to {variable!r} is not "
            "defined there.",
            recovery_hint="Use slope='dydx' or 'dyex'.",
        )
    if slope == "eyex":
        e = s * x / mu
        return e, (js * (x / mu)[:, None]) - (e / mu)[:, None] * jmu
    if slope == "eydx":
        e = s / mu
        return e, js / mu[:, None] - (e / mu)[:, None] * jmu
    return s * x, js * x[:, None]  # dyex


def log_change(
    mu_l: np.ndarray,
    f_l: np.ndarray,
    mu_b: np.ndarray,
    f_b: np.ndarray,
    variable: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """``ln mu(level) - ln mu(base)`` per row and its derivative with
    respect to each row's index at the level and at the base.

    Stata's ``margins, eydx()`` for a factor variable: the discrete change
    of the log prediction, averaged over the rows (``atmeans``: at the
    means). Returns ``(rows, (d/d eta_l, d/d eta_b))``.
    """
    if np.any(mu_l <= 0) or np.any(mu_b <= 0):
        raise MethodIncompatibility(
            f"margins(slope='eydx'): the prediction is zero or negative in "
            f"some row at a level of {variable!r}, so the change in its log "
            "is not defined there.",
            recovery_hint="Use slope='dydx' for the discrete change.",
        )
    return np.log(mu_l) - np.log(mu_b), (f_l / mu_l, f_b / mu_b)


def at_grid(at: Optional[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The points of a list-valued ``at=``, or None when every value is a
    scalar (one point, the historical behaviour)."""
    if not at:
        return None
    listed = {
        k: (isinstance(v, (list, tuple, range, np.ndarray, pd.Series, pd.Index)))
        for k, v in at.items()
    }
    if not any(listed.values()):
        return None
    names = list(at)
    values = []
    for k in names:
        vals = list(np.asarray(at[k]).ravel().tolist()) if listed[k] else [at[k]]
        if not vals:
            raise MethodIncompatibility(
                f"margins: at={{{k!r}: []}} lists no value.",
                recovery_hint="Give at least one value per at() variable.",
            )
        values.append(vals)
    return [dict(zip(names, point)) for point in itertools_product(*values)]


def stack_at(
    one: Callable[[Dict[str, Any]], pd.DataFrame], grid: List[Dict[str, Any]]
) -> pd.DataFrame:
    """``one(point)`` for every point, stacked with the ``at`` values as
    leading columns (Stata's ``_at`` blocks); a column is named after its
    variable, or ``at_<name>`` when the name is taken by a result column."""
    blocks = []
    attrs: Dict[str, Any] = {}
    for point in grid:
        block = one(point)
        if not attrs:
            attrs = dict(block.attrs)
        block = block.copy()
        block.attrs = {}
        for pos, (name, value) in enumerate(point.items()):
            # a variable called like a result column (``z``, ``se``) gets
            # the column ``at_<name>``
            column = name if name not in block.columns else f"at_{name}"
            block.insert(pos, column, value)
        blocks.append(block)
    out = pd.concat(blocks, ignore_index=True)
    out.attrs.update(attrs)
    out.attrs["at"] = [dict(p) for p in grid]
    return out
