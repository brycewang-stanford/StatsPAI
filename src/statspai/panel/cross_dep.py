"""Cross-sectional dependence in panels: ``sp.pcdtest`` and ``sp.cortab``.

Both read the correlation of every pair of units over the periods the two
have in common. ``pcdtest`` turns those correlations into Pesaran's CD
statistic, the Breusch-Pagan LM statistic and its scaled versions, or
their averages (R ``plm::pcdtest``); with a spatial weights matrix only
neighbouring pairs count (the local CD test). ``cortab`` averages them
within and between groups of units (R ``plm::cortab``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._hetero_core import independent_columns, panel_design, unit_ols

__all__ = ["pcdtest", "cortab", "PCDTestResult"]

_TESTS = ("cd", "lm", "sclm", "bcsclm", "rho", "absrho")


def panel_series(
    data: pd.DataFrame, variable: Any, id: str, time: str, function: str
) -> pd.DataFrame:
    """A long frame ``(unit, period, value)`` from a column name or an aligned series.

    ``variable`` is a column of ``data``, a Series indexed like (a subset of)
    ``data`` such as ``fit.model_info['resid']``, or an array as long as
    ``data``. Rows with a missing value are dropped.
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{function}: data must be a pandas DataFrame, got {type(data).__name__}."
        )
    check_columns(data, {"id": id, "time": time}, function=function)
    if isinstance(variable, str):
        check_columns(data, {"variable": variable}, function=function)
        values = pd.to_numeric(data[variable], errors="coerce")
    elif isinstance(variable, pd.Series):
        if not data.index.is_unique:
            raise MethodIncompatibility(
                f"{function}: a Series variable is aligned to data by index, "
                "and data's index has repeated labels.",
                recovery_hint="Pass an array in data's row order instead.",
            )
        if not variable.index.isin(data.index).all():
            raise MethodIncompatibility(
                f"{function}: the variable Series has index labels that are not "
                "rows of data; pass a Series indexed like data (for example "
                "fit.model_info['resid']).",
            )
        values = pd.to_numeric(variable, errors="coerce").reindex(data.index)
    else:
        arr = np.asarray(variable, dtype=float).ravel()
        if len(arr) != len(data):
            raise MethodIncompatibility(
                f"{function}: variable has {len(arr)} values but data has "
                f"{len(data)} rows.",
            )
        values = pd.Series(arr, index=data.index)
    out = pd.DataFrame(
        {"unit": data[id], "period": data[time], "value": values.astype(float)}
    )
    out = out.dropna()
    if out.duplicated(["unit", "period"]).any():
        raise MethodIncompatibility(
            f"{function}: ({id}, {time}) pairs repeat; a panel has one row per "
            "unit and period.",
        )
    return out


def _wide(long: pd.DataFrame) -> pd.DataFrame:
    """Periods by units, NaN where a unit has no row."""
    return long.pivot(index="period", columns="unit", values="value").sort_index(axis=0)


def _pair_stats(E: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation and common-period count of each pair ``(i, j)`` of columns."""
    rho = np.empty(len(pairs))
    tij = np.empty(len(pairs))
    obs = ~np.isnan(E)
    for p, (i, j) in enumerate(pairs):
        m = obs[:, i] & obs[:, j]
        a = E[m, i] - E[m, i].mean()
        b = E[m, j] - E[m, j].mean()
        denom = np.sqrt((a @ a) * (b @ b))
        rho[p] = (a @ b) / denom if denom > 0 else np.nan
        tij[p] = m.sum()
    return rho, tij


@dataclass
class PCDTestResult(ResultProtocolMixin):
    """Outcome of :func:`pcdtest`.

    Attributes
    ----------
    test : str
        ``"cd"``, ``"lm"``, ``"sclm"``, ``"bcsclm"``, ``"rho"`` or ``"absrho"``.
    statistic : float
        The statistic (for ``"rho"`` / ``"absrho"`` the average pairwise
        correlation / absolute correlation).
    pvalue : float or None
        Two-sided normal p-value for ``cd`` / ``sclm`` / ``bcsclm``, upper
        chi-squared tail for ``lm``; ``None`` for the descriptive
        ``rho`` / ``absrho``.
    df : int or None
        Degrees of freedom of ``lm`` (the number of pairs).
    n_units, n_pairs : int
        Units, and unit pairs that entered the statistic.
    mean_rho, mean_absrho : float
        Average correlation and absolute correlation over those pairs.
    local : bool
        Whether a spatial weights matrix restricted the pairs.
    source : str
        What was tested: ``"series"`` or ``"unit regressions"``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(10), 20),
    ...                    "t": np.tile(np.arange(20), 10)})
    >>> df["e"] = rng.normal(size=200)
    >>> res = sp.pcdtest(df, "e", id="id", time="t")
    >>> res.n_pairs
    45
    """

    test: str
    statistic: float
    pvalue: Optional[float]
    df: Optional[int]
    n_units: int
    n_pairs: int
    mean_rho: float
    mean_absrho: float
    local: bool
    source: str
    details: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        labels = {
            "cd": "Pesaran CD test",
            "lm": "Breusch-Pagan LM test",
            "sclm": "Scaled LM test",
            "bcsclm": "Bias-corrected scaled LM test",
            "rho": "Average correlation",
            "absrho": "Average absolute correlation",
        }
        head = ("Local " if self.local else "") + labels[self.test]
        lines = [
            head,
            "=" * len(head),
            "H0: no cross-sectional dependence",
            f"Data           : {self.source}",
            f"Units          : {self.n_units}",
            f"Pairs          : {self.n_pairs}",
            f"Statistic      : {self.statistic:.6f}",
        ]
        if self.df is not None:
            lines.append(f"df             : {self.df}")
        if self.pvalue is not None:
            lines.append(f"p-value        : {self.pvalue:.4g}")
        lines.append(f"Mean rho       : {self.mean_rho:.6f}")
        lines.append(f"Mean |rho|     : {self.mean_absrho:.6f}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _unit_residuals(
    data: pd.DataFrame, formula: str, id: str, time: str, function: str
) -> pd.DataFrame:
    """Residuals of one OLS per unit, as a long ``(unit, period, value)`` frame."""
    design = panel_design(formula, data, id, time, function)
    resid = np.empty(len(design.y))
    for g in design.groups:
        Xi = design.X[g]
        kk = independent_columns(Xi)
        if len(g) <= kk.sum():
            label = design.unit_labels[design.unit[g[0]]]
            raise DataInsufficient(
                f"{function}: unit {label!r} has {len(g)} period(s), not more than "
                f"the {int(kk.sum())} coefficients of its own regression.",
                recovery_hint="Drop the short unit or use fewer regressors.",
            )
        _, _, e, _ = unit_ols(design.y[g], Xi[:, kk])
        resid[g] = e
    return pd.DataFrame(
        {
            "unit": np.asarray(design.unit_labels, dtype=object)[design.unit],
            "period": np.asarray(design.period_labels, dtype=object)[design.period],
            "value": resid,
        }
    )


def _weights_matrix(w: Any, units: List[Any], function: str) -> np.ndarray:
    """``w`` as an N x N array in the order of the sorted unit labels."""
    if isinstance(w, pd.DataFrame):
        missing = [u for u in units if u not in w.index or u not in w.columns]
        if missing:
            raise MethodIncompatibility(
                f"{function}: the weights DataFrame lacks units {missing[:5]}; its "
                "index and columns must be the unit labels.",
            )
        sub: np.ndarray = w.loc[units, units].to_numpy(dtype=float)
        return sub
    W = np.asarray(w, dtype=float)
    if W.shape != (len(units), len(units)):
        raise MethodIncompatibility(
            f"{function}: w has shape {W.shape} but the panel has {len(units)} "
            "units; pass an N x N matrix in the sorted order of the unit labels, "
            "or a DataFrame indexed by them.",
        )
    return W


def pcdtest(
    data: pd.DataFrame,
    variable: Optional[Union[str, pd.Series, np.ndarray]] = None,
    *,
    id: str,
    time: str,
    formula: Optional[str] = None,
    test: Literal["cd", "lm", "sclm", "bcsclm", "rho", "absrho"] = "cd",
    w: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> PCDTestResult:
    """Tests of cross-sectional dependence in a panel.

    For every pair of units ``i < j`` the correlation ``rho_ij`` over the
    ``T_ij`` periods both units have. With ``P`` pairs:
    ``CD = sqrt(1 / P) sum sqrt(T_ij) rho_ij`` (Pesaran), ``LM = sum T_ij
    rho_ij^2`` (Breusch-Pagan, chi-squared with ``P`` df), ``scaled LM =
    sqrt(1 / (2 P)) sum (T_ij rho_ij^2 - 1)`` and the bias-corrected scaled
    LM, ``scaled LM - N / (2 (T - 1))`` (Baltagi, Feng and Kao).

    Parameters
    ----------
    data : pd.DataFrame
        Long panel.
    variable : str, pd.Series or array, optional
        The series to test: a column of ``data``, a Series indexed like
        ``data`` (e.g. the residuals ``fit.model_info['resid']`` of
        ``sp.xtmg`` / ``sp.xtrc``), or an array as long as ``data``. Give
        either ``variable`` or ``formula``.
    id, time : str
        Unit and period columns.
    formula : str, optional
        Test the residuals of one OLS regression per unit, as
        ``plm::pcdtest(formula, data)``.
    test : {"cd", "lm", "sclm", "bcsclm", "rho", "absrho"}, default "cd"
        The statistic. ``"rho"`` / ``"absrho"`` are the average correlation
        and absolute correlation, without a p-value. ``"bcsclm"`` is meant
        for residuals of a fixed-effects (within) regression; ``T`` is the
        number of distinct periods.
    w : array or DataFrame, optional
        Spatial weights matrix: only pairs with a nonzero ``w_ij`` or
        ``w_ji`` count (local CD test, ``plm::pcdtest(x, w = ...)``). An
        array is in the sorted order of the unit labels; a DataFrame is
        indexed by them.

    Returns
    -------
    PCDTestResult

    Notes
    -----
    On an unbalanced panel each pair uses the periods both units have,
    with the means taken over those periods (R ``cor(use =
    "pairwise.complete.obs")``, as plm). A pair needs two common periods;
    pairs with fewer are left out with a warning.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, t = 15, 25
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), t),
    ...                    "t": np.tile(np.arange(t), n)})
    >>> common = rng.normal(size=t)[df["t"]]
    >>> df["x"] = rng.normal(size=n * t)
    >>> df["y"] = df["x"] + common + rng.normal(size=n * t)
    >>> res = sp.pcdtest(df, id="id", time="t", formula="y ~ x")
    >>> bool(res.statistic > 10)
    True
    """
    fn = "sp.pcdtest"
    if test not in _TESTS:
        raise MethodIncompatibility(
            f"{fn}: test must be one of {_TESTS}, got {test!r}."
        )
    if (variable is None) == (formula is None):
        raise MethodIncompatibility(
            f"{fn}: give exactly one of variable= (a series to test) or formula= "
            "(residuals of one regression per unit)."
        )
    if formula is not None:
        long = _unit_residuals(data, formula, id, time, fn)
        source = "unit regressions"
    else:
        long = panel_series(data, variable, id, time, fn)
        source = "series"
    wide = _wide(long)
    units = list(wide.columns)
    N = len(units)
    if N < 2:
        raise DataInsufficient(f"{fn}: needs at least two units, got {N}.")
    E = wide.to_numpy(dtype=float)
    iu, ju = np.triu_indices(N, k=1)
    pairs = np.column_stack([iu, ju])
    local = w is not None
    if local:
        if test == "bcsclm":
            raise MethodIncompatibility(
                f"{fn}: the bias correction of test='bcsclm' is for all pairs; "
                "it is not defined with a weights matrix w."
            )
        W = _weights_matrix(w, units, fn)
        neighbours = (W[iu, ju] != 0) | (W[ju, iu] != 0)
        pairs = pairs[neighbours]
        if len(pairs) == 0:
            raise DataInsufficient(f"{fn}: w has no nonzero off-diagonal weight.")
    rho, tij = _pair_stats(E, pairs)
    bad = (tij < 2) | np.isnan(rho)
    if bad.any():
        warnings.warn(
            f"{fn}: {int(bad.sum())} unit pair(s) have fewer than two common "
            "periods or a constant series; they are left out.",
            UserWarning,
            stacklevel=2,
        )
        rho, tij = rho[~bad], tij[~bad]
    P = len(rho)
    if P == 0:
        raise DataInsufficient(f"{fn}: no unit pair has two common periods.")
    pvalue: Optional[float] = None
    df: Optional[int] = None
    if test == "cd":
        stat = float(np.sqrt(1.0 / P) * np.sum(np.sqrt(tij) * rho))
        pvalue = float(2 * stats.norm.sf(abs(stat)))
    elif test == "lm":
        stat = float(np.sum(tij * rho**2))
        df = P
        pvalue = float(stats.chi2.sf(stat, P))
    elif test in ("sclm", "bcsclm"):
        stat = float(np.sqrt(1.0 / (2.0 * P)) * np.sum(tij * rho**2 - 1.0))
        if test == "bcsclm":
            stat -= N / (2.0 * (E.shape[0] - 1.0))
        pvalue = float(2 * stats.norm.sf(abs(stat)))
    elif test == "rho":
        stat = float(rho.mean())
    else:
        stat = float(np.abs(rho).mean())
    return PCDTestResult(
        test=test,
        statistic=stat,
        pvalue=pvalue,
        df=df,
        n_units=N,
        n_pairs=P,
        mean_rho=float(rho.mean()),
        mean_absrho=float(np.abs(rho).mean()),
        local=local,
        source=source,
        details={"n_periods": int(E.shape[0]), "pairs_dropped": int(bad.sum())},
    )


def cortab(
    data: pd.DataFrame,
    variable: Union[str, pd.Series, np.ndarray],
    *,
    id: str,
    time: str,
    group: str,
) -> pd.DataFrame:
    """Average correlation of a panel series within and between groups of units.

    Entry ``(g, h)`` is the mean of the pairwise correlations ``rho_ij``
    (over the periods units ``i`` and ``j`` have in common) for ``i`` in
    group ``g`` and ``j`` in group ``h``; on the diagonal, over the
    distinct pairs inside the group. R ``plm::cortab``.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel.
    variable : str, pd.Series or array
        A column of ``data``, a Series indexed like ``data``, or an array
        as long as ``data``.
    id, time : str
        Unit and period columns.
    group : str
        Column assigning each unit to one group (e.g. a region). It must
        be constant within a unit.

    Returns
    -------
    pd.DataFrame
        Symmetric matrix indexed by the sorted group labels. A group with a
        single unit has a missing diagonal entry (it has no pair).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(6), 30),
    ...                    "t": np.tile(np.arange(30), 6)})
    >>> df["region"] = np.where(df["id"] < 3, "north", "south")
    >>> df["x"] = rng.normal(size=180)
    >>> tab = sp.cortab(df, "x", id="id", time="t", group="region")
    >>> tab.shape
    (2, 2)
    """
    fn = "sp.cortab"
    long = panel_series(data, variable, id, time, fn)
    check_columns(data, {"group": group}, function=fn)
    membership = data[[id, group]].dropna().drop_duplicates()
    if membership[id].duplicated().any():
        raise MethodIncompatibility(
            f"{fn}: the group column {group!r} changes within a unit; each unit "
            "must belong to one group."
        )
    wide = _wide(long)
    units = list(wide.columns)
    gmap = membership.set_index(id)[group]
    missing = [u for u in units if u not in gmap.index]
    if missing:
        raise MethodIncompatibility(
            f"{fn}: units {missing[:5]} have no value of {group!r}."
        )
    labels = gmap.reindex(units).to_numpy()
    groups = sorted(pd.unique(labels))
    E = wide.to_numpy(dtype=float)
    N = len(units)
    iu, ju = np.triu_indices(N, k=1)
    rho, tij = _pair_stats(E, np.column_stack([iu, ju]))
    if ((tij < 2) | np.isnan(rho)).any():
        raise DataInsufficient(
            f"{fn}: some unit pairs have fewer than two common periods or a "
            "constant series, so their correlation is undefined."
        )
    gi, gj = labels[iu], labels[ju]
    out = pd.DataFrame(np.nan, index=groups, columns=groups, dtype=float)
    for a, g in enumerate(groups):
        for h in groups[a:]:
            sel = ((gi == g) & (gj == h)) | ((gi == h) & (gj == g))
            if sel.any():
                out.loc[g, h] = out.loc[h, g] = float(rho[sel].mean())
    out.index.name = group
    out.columns.name = group
    return out
