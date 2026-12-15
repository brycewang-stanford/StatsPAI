"""Randomised-W test of spatial dependence in panels (``splm::rwtest``)."""

from __future__ import annotations

import warnings
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd

from ..._dict_result import DictResult
from ...exceptions import DataInsufficient, MethodIncompatibility
from ...panel.cross_dep import (
    _pair_stats,
    _unit_residuals,
    _weights_matrix,
    _wide,
    panel_series,
)

__all__ = ["rwtest", "RWTestResult"]

_TESTS = ("rho", "cd", "sclm")
_ALTERNATIVES = ("two-sided", "greater", "symmetric")


class RWTestResult(DictResult):
    """Result of :func:`rwtest` (a ``dict`` with ``summary()``).

    Keys: ``test``, ``statistic``, ``p_value``, ``alternative``, ``order``,
    ``permute``, ``permutations``, ``n_units``, ``n_pairs`` (neighbouring
    pairs), ``mean_rho`` (over them), ``mean_rho_all`` (over all pairs) and
    ``reference`` (the randomised statistics).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(8), 10),
    ...                    "t": np.tile(np.arange(10), 8)})
    >>> df["e"] = np.random.default_rng(0).normal(size=80)
    >>> w = np.eye(8, k=1) + np.eye(8, k=-1)
    >>> isinstance(sp.rwtest(df, "e", id="id", time="t", w=w, seed=0),
    ...            sp.RWTestResult)
    True
    """

    _title = "Randomised-W test of spatial dependence"
    _citation_keys = ("millo2017simple",)


def _neighbours(w: Any, units: list, order: int) -> np.ndarray:
    """Symmetric boolean matrix of pairs at most ``order`` links apart."""
    if hasattr(w, "sparse") and not isinstance(w, pd.DataFrame):
        w = w.sparse.toarray()
    W = _weights_matrix(w, units, "sp.rwtest")
    A = np.asarray(W != 0)
    A = A | A.T
    np.fill_diagonal(A, False)
    reach = A.copy()
    for _ in range(order - 1):
        reach = reach | ((reach.astype(float) @ A.astype(float)) > 0)
    np.fill_diagonal(reach, False)
    return np.asarray(reach)


def rwtest(
    data: pd.DataFrame,
    variable: Optional[Union[str, pd.Series, np.ndarray]] = None,
    *,
    id: str,
    time: str,
    w: Any,
    formula: Optional[str] = None,
    test: Literal["rho", "cd", "sclm"] = "rho",
    order: int = 1,
    permutations: int = 999,
    alternative: Literal["two-sided", "greater", "symmetric"] = "two-sided",
    permute: Literal["links", "units"] = "links",
    seed: Optional[int] = None,
) -> RWTestResult:
    """Randomised-W test of spatial dependence in a panel.

    The local CD test (``sp.pcdtest(w=)``) reads any correlation between
    neighbours as spatial dependence, also when a common factor correlates
    all units, and it needs serially uncorrelated data. This test asks
    instead whether neighbours are more correlated than pairs drawn at random
    from the same panel. A factor common to all units or persistence over
    time affects the randomised pairs as well, so neither leads to a
    rejection by itself.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel; it may be unbalanced.
    variable : str, pd.Series or array, optional
        Series to test: a column, a Series indexed like ``data`` (the
        residuals of a panel model) or an array as long as ``data``. Give
        either ``variable`` or ``formula``.
    id : str
        Unit column.
    time : str
        Period column.
    w : array, DataFrame or sp.W
        Spatial weights. Only the zero pattern matters: ``i`` and ``j`` are
        neighbours if ``w_ij`` or ``w_ji`` is nonzero. An array is in the
        sorted order of the unit labels.
    formula : str, optional
        Test the residuals of one least-squares regression per unit.
    test : {"rho", "cd", "sclm"}, default "rho"
        Average correlation of neighbouring pairs, Pesaran's CD, or the
        scaled Lagrange multiplier statistic, which also sees correlations
        of opposite signs.
    order : int, default 1
        Pairs up to ``order`` links apart count as neighbours.
    permutations : int, default 999
        Number of random draws.
    alternative : {"two-sided", "greater", "symmetric"}, default "two-sided"
        ``"two-sided"``: twice the smaller tail. ``"greater"``: neighbours
        more correlated than other pairs (``"onesided"`` in R).
        ``"symmetric"``: the tail of the absolute statistic.
    permute : {"links", "units"}, default "links"
        What is drawn at random. ``"links"``: the same number of
        neighbouring pairs among all pairs, as ``splm::rwtest``.
        ``"units"``: the positions of the units in the fixed network. Two
        pairs that share a unit are not independent, which ``"links"``
        ignores; ``"units"`` respects it and is exact when the units are
        exchangeable under the null hypothesis.
    seed : int, optional
        Seed of the draws.

    Returns
    -------
    RWTestResult
        ``statistic``, ``p_value = (1 + count) / (1 + permutations)`` for
        each tail, ``n_pairs``, the average correlation of neighbours and of
        all pairs, and the randomised statistics in ``reference``.

    Examples
    --------
    Neighbours share a shock and all units share a factor:

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, t = 12, 30
    >>> w = np.eye(n, k=1) + np.eye(n, k=-1)
    >>> v = rng.normal(size=(n, t))
    >>> y = rng.normal(size=t) + v + 0.6 * (w @ v)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), t),
    ...                    "t": np.tile(np.arange(t), n), "y": y.ravel()})
    >>> out = sp.rwtest(df, "y", id="id", time="t", w=w, seed=1)
    >>> out["mean_rho"] > out["mean_rho_all"], out["p_value"] < 0.05
    (True, True)

    See Also
    --------
    pcdtest : the CD and Lagrange multiplier tests against no dependence.

    References
    ----------
    [@millo2017simple], [@pesaran2015testing].
    """
    fn = "sp.rwtest"
    if test not in _TESTS:
        raise MethodIncompatibility(
            f"{fn}: test must be one of {_TESTS}; got {test!r}.",
            recovery_hint="Use test='rho'.",
        )
    if alternative not in _ALTERNATIVES:
        raise MethodIncompatibility(
            f"{fn}: alternative must be one of {_ALTERNATIVES}; got {alternative!r}.",
            recovery_hint="R's 'twosided' is 'two-sided', 'onesided' is 'greater'.",
        )
    if permute not in ("links", "units"):
        raise MethodIncompatibility(
            f"{fn}: permute must be 'links' or 'units'; got {permute!r}.",
            recovery_hint="Use 'links' for the test of splm.",
        )
    if int(order) != order or order < 1 or int(permutations) < 1:
        raise MethodIncompatibility(
            f"{fn}: order and permutations must be positive integers.",
            recovery_hint="Use order=1 and permutations=999.",
        )
    if (variable is None) == (formula is None):
        raise MethodIncompatibility(
            f"{fn}: give exactly one of variable= and formula=.",
            recovery_hint="variable= tests a series, formula= the residuals of "
            "one regression per unit.",
        )
    if formula is not None:
        long = _unit_residuals(data, formula, id, time, fn)
    else:
        long = panel_series(data, variable, id, time, fn)
    wide = _wide(long)
    units = list(wide.columns)
    N = len(units)
    A = _neighbours(w, units, int(order))
    iu, ju = np.triu_indices(N, k=1)
    link = A[iu, ju]
    rho, tij = _pair_stats(
        wide.to_numpy(dtype=float), np.column_stack([iu, ju]).reshape(-1, 2)
    )
    ok = (tij >= 2) & np.isfinite(rho)
    if not ok.all():
        warnings.warn(
            f"{fn}: {int((~ok).sum())} unit pair(s) have fewer than two common "
            "periods or a constant series; they are left out.",
            UserWarning,
            stacklevel=2,
        )
    m = int((link & ok).sum())
    total = int(ok.sum())
    if m == 0 or m == total:
        raise DataInsufficient(
            f"{fn}: {m} of {total} pairs are neighbours, so there is nothing to "
            "compare.",
            recovery_hint="Check w, or lower order=.",
        )
    if test == "rho":
        term = rho
    elif test == "cd":
        term = np.sqrt(tij) * rho
    else:
        term = (tij * rho**2 - 1.0) / np.sqrt(2.0)
    term = np.where(ok, term, 0.0)

    def value(total_: np.ndarray, count: Union[np.ndarray, float]) -> np.ndarray:
        power = 1.0 if test == "rho" else 0.5
        return np.asarray(total_ / count**power)

    stat = float(value(term[link].sum(), np.float64(m)))
    rng = np.random.default_rng(seed)
    R = int(permutations)
    draws = np.empty(R)
    if permute == "links":
        pool = term[ok]
        for r in range(R):
            draws[r] = pool[rng.permutation(total)[:m]].sum()
        draws = value(draws, np.full(R, float(m)))
    else:
        full = np.zeros((N, N))
        full[iu, ju] = term
        full += full.T
        use = np.zeros((N, N))
        use[iu, ju] = ok
        use += use.T
        a, b = iu[link], ju[link]
        count = np.empty(R)
        for r in range(R):
            p = rng.permutation(N)
            draws[r] = full[p[a], p[b]].sum()
            count[r] = use[p[a], p[b]].sum()
        draws = value(draws, np.maximum(count, 1.0))
    eps = 1e-10 * max(1.0, abs(stat))
    upper = (1 + int(np.sum(draws >= stat - eps))) / (R + 1)
    lower = (1 + int(np.sum(draws <= stat + eps))) / (R + 1)
    if alternative == "greater":
        p_value = upper
    elif alternative == "two-sided":
        p_value = min(1.0, 2.0 * min(upper, lower))
    else:
        p_value = (1 + int(np.sum(np.abs(draws) >= abs(stat) - eps))) / (R + 1)
    return RWTestResult(
        test=test,
        statistic=stat,
        p_value=float(p_value),
        alternative=alternative,
        order=int(order),
        permute=permute,
        permutations=R,
        n_units=N,
        n_pairs=m,
        mean_rho=float(rho[link & ok].mean()),
        mean_rho_all=float(rho[ok].mean()),
        reference=draws,
    )
