"""Hill estimator of the tail index."""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import Tail, check_alpha, tail_series


class HillResult(DictResult):
    """Result of :func:`hill`: ``table`` with one row per ``k`` and, for a
    single ``k``, the scalars ``xi``, ``se``, ``alpha``, ``threshold``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> x = np.random.RandomState(0).pareto(3.0, size=2000) + 1.0
    >>> res = sp.hill(x, k=200)
    >>> isinstance(res, sp.HillResult), bool(0.2 < res.xi < 0.5)
    (True, True)
    """

    _title = "Hill estimator of the tail index"


def hill(
    x: Any,
    k: Union[int, Sequence[int]],
    *,
    tail: Tail = "upper",
    convention: Literal["standard", "evir"] = "standard",
    p: Optional[float] = None,
) -> HillResult:
    """Hill estimator of the tail index of a heavy upper tail.

    Parameters
    ----------
    x : array-like
        The sample (losses for the upper tail).
    k : int or sequence of int
        Number of upper order statistics used. A sequence gives the
        table of a Hill plot.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` estimates the lower tail of ``x`` (the losses of a
        return series) from ``-x``.
    convention : {"standard", "evir"}, default "standard"
        With ``X(1) >= X(2) >= ...`` the order statistics,
        ``"standard"`` is ``xi = mean(log X(1..k)) - log X(k+1)`` (Hill
        1975, Tsay's ``Hill.R``); ``"evir"`` is ``mean(log X(1..k)) - log
        X(k)``, the estimate R's ``evir::hill`` plots at ``k``.
    p : float, optional
        Probability in (0, 1) of a high quantile to estimate as well:
        ``X(r) * (k / (n (1 - p)))**xi`` (Weissman's estimator), ``X(r)``
        the reference order statistic of the convention. On the scale of
        ``x`` (negated back when ``tail="lower"``).

    Returns
    -------
    HillResult
        ``table`` with ``k``, ``threshold`` (the reference order
        statistic), ``xi``, ``se`` (``xi / sqrt(k)``), ``alpha`` (``1 /
        xi``) and ``quantile`` when ``p`` is given.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.RandomState(0).pareto(3.0, size=2000) + 1.0
    >>> res = sp.hill(x, k=200)
    >>> bool(0.2 < res.xi < 0.5)
    True
    """
    data = tail_series(x, tail, "hill")
    if convention not in ("standard", "evir"):
        raise MethodIncompatibility(
            f"hill: convention={convention!r} must be 'standard' or 'evir'.",
            recovery_hint="'standard' uses X(k+1) as the reference, 'evir' X(k).",
        )
    scalar = np.ndim(k) == 0
    ks = np.atleast_1d(np.asarray(k))
    if ks.dtype.kind not in "iu" and not np.all(np.mod(ks, 1) == 0):
        raise MethodIncompatibility(
            "hill: k must be an integer number of order statistics.",
            recovery_hint="E.g. k=100, or k=range(15, 200) for a Hill plot.",
        )
    ks = ks.astype(int)
    n = data.size
    offset = 0 if convention == "standard" else 1
    lo = 1 if convention == "standard" else 2
    if np.any(ks < lo) or np.any(ks - offset >= n):
        raise DataInsufficient(
            f"hill: k must lie in [{lo}, {n - 1 + offset}] for n={n} "
            f"under convention={convention!r}.",
            recovery_hint="Choose fewer order statistics.",
            diagnostics={"n": int(n), "k": ks.tolist()},
        )
    order = np.sort(data)[::-1]
    if p is not None:
        check_alpha(p, "hill")
    rows = []
    for kk in ks:
        ref = float(order[kk - offset])
        if not ref > 0:
            raise DataInsufficient(
                f"hill: the reference order statistic for k={kk} is {ref:.6g}; "
                "the Hill estimator needs positive values.",
                recovery_hint="Use fewer order statistics (smaller k), or "
                "shift the series so that the tail is positive.",
            )
        xi = float(np.mean(np.log(order[:kk])) - np.log(ref))
        row = {
            "k": int(kk),
            "threshold": ref,
            "xi": xi,
            "se": xi / np.sqrt(kk),
            "alpha": 1.0 / xi if xi > 0 else np.inf,
        }
        if p is not None:
            qv = ref * (kk / (n * (1.0 - float(p)))) ** xi
            row["quantile"] = -qv if tail == "lower" else qv
        rows.append(row)
    table = pd.DataFrame(rows)
    out: dict = {"table": table, "n": int(n), "tail": tail, "convention": convention}
    if scalar:
        out.update({c: rows[0][c] for c in rows[0] if c != "k"})
        out["k"] = rows[0]["k"]
    return HillResult(**out)


__all__ = ["hill", "HillResult"]
