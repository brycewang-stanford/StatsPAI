"""Spatial correlogram: Moran's I (or a correlation) by neighbour order."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from ..weights.core import W
from .moran import _moran_moments

__all__ = ["spatial_correlogram"]


def spatial_correlogram(
    y: Any,
    w: W,
    order: int,
    method: str = "I",
    transform: str = "R",
    assumption: str = "randomisation",
) -> pd.DataFrame:
    """Spatial correlogram over neighbour orders (``spdep::sp.correlogram``).

    For each order ``k = 1..order`` the units ``k`` steps apart along the
    links of ``w`` (:meth:`W.lag_order`, ``spdep::nblag``) form binary
    weights, which are transformed by ``transform`` and used to compute
    Moran's I of ``y`` (``method="I"``) or the correlation between ``y``
    and its spatial lag (``method="corr"``).

    Parameters
    ----------
    y : array_like
        Variable, length ``n``, in the row order of ``w``.
    w : W
        First-order neighbours. Only the links are used, not their values.
    order : int
        Highest neighbour order, at least 1.
    method : {"I", "corr"}, default "I"
        ``"I"``: Moran's I with its analytic expectation, variance,
        standard deviate and two-sided normal p-value at each order (the
        table ``print.spcor`` shows). ``"corr"``: Pearson correlation of
        ``y`` with ``W_k y``.
    transform : {"R", "B", "V", "D"}, default "R"
        Transform of each order's binary weights (``W.transform``): ``"R"``
        row standardised (spdep ``style = "W"``, the default of
        ``sp.correlogram``), ``"B"`` binary, ``"V"`` variance stabilising
        (``"S"``), ``"D"`` globally standardised (``"U"``).
    assumption : {"randomisation", "normality"}, default "randomisation"
        Null for the variance of I (``randomisation=`` of
        ``sp.correlogram``); ignored for ``method="corr"``.

    Returns
    -------
    pd.DataFrame
        One row per order. ``lag`` and ``n`` (units with at least one
        neighbour at that order), then for ``"I"``: ``I``,
        ``expectation``, ``variance``, ``z`` and ``p_value``; for
        ``"corr"``: ``corr``.

    Raises
    ------
    ValueError
        If an option is not one of the listed values, ``y`` has the wrong
        length or no variance, or an order has fewer than 3 units with
        neighbours (``sp.correlogram`` refuses the same).

    Notes
    -----
    At higher orders some units have no neighbours. As
    ``spdep::moran.test`` (``zero.policy = TRUE``, ``adjust.n = TRUE``),
    the ``n`` in ``I = n / S0 * z'Wz / z'z`` and in the weight constants
    of the moments is then the number of units with neighbours, while the
    variable is centred, and its kurtosis taken, over all units.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 30] for i in range(30)}
    >>> y = np.sin(np.arange(30) / 3.0)
    >>> tab = sp.spatial_correlogram(y, sp.W(nb), order=3)
    >>> tab["lag"].tolist()
    [1, 2, 3]
    >>> bool(tab["I"].iloc[0] > tab["I"].iloc[2])
    True
    """
    if method not in ("I", "corr"):
        raise ValueError(f"method must be 'I' or 'corr', got {method!r}")
    if assumption not in ("randomisation", "normality"):
        raise ValueError(
            f"assumption must be 'randomisation' or 'normality', got {assumption!r}"
        )
    tr = str(transform).upper()
    if tr not in ("R", "B", "V", "D"):
        raise ValueError(f"transform must be 'R', 'B', 'V' or 'D', got {transform!r}")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(f"order must be an integer >= 1, got {order!r}")
    if order < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}")
    x = np.asarray(y, dtype=float).ravel()
    if x.size != w.n:
        raise ValueError(f"y has length {x.size}; w has {w.n} units.")
    if not np.all(np.isfinite(x)):
        raise ValueError("y has missing or infinite values.")
    z = x - x.mean()
    if float(z @ z) == 0:
        raise ValueError(
            "spatial_correlogram: y is constant, so Moran's I is undefined."
        )

    rows = []
    for k in range(1, int(order) + 1):
        wk = w.lag_order(k)
        n_k = w.n - len(wk.islands)
        if n_k < 3:
            raise ValueError(
                f"spatial_correlogram: only {n_k} unit(s) have neighbours at "
                f"order {k}; reduce order."
            )
        wk.transform = tr
        S = wk.sparse
        if method == "corr":
            lag = np.asarray(S @ x).ravel()
            rows.append({"lag": k, "n": n_k, "corr": float(np.corrcoef(x, lag)[0, 1])})
            continue
        I, EI, VI = _moran_moments(z, S, n_k, assumption)  # noqa: E741
        if not (np.isfinite(VI) and VI > 0):
            raise ValueError(
                f"spatial_correlogram: the variance of I at order {k} is not "
                f"positive ({VI!r}; {n_k} units with neighbours); reduce order."
            )
        zz = (I - EI) / np.sqrt(VI)
        rows.append(
            {
                "lag": k,
                "n": n_k,
                "I": I,
                "expectation": EI,
                "variance": VI,
                "z": zz,
                "p_value": float(2.0 * sp_stats.norm.sf(abs(zz))),
            }
        )
    return pd.DataFrame(rows)
