"""Fractional polynomial regression (Stata ``fp <x>: regress ...``).

A fractional polynomial of degree ``m`` in ``x > 0`` is
``b_1 x^(p_1) + ... + b_m x^(p_m)`` with powers from the set
{-2, -1, -0.5, 0, 0.5, 1, 2, 3}, where ``x^0`` means ``ln x`` and a repeated
power ``p`` contributes ``x^p`` and then ``x^p ln x``. Every combination of
degree 1 ... ``dimension`` is fitted by least squares together with the
other covariates; the best of the highest degree (lowest deviance) is the
final model, and the table compares it with the model without ``x``, the
linear model and the best fit of each lower degree, as Stata's ``fp``
does: deviance ``-2 ll``, deviance difference ``D`` and the F test
``(exp(D / N) - 1) df_2 / df_1`` with ``df_1 = 2 (m - j)`` (``2m - 1`` for
the linear model) and ``df_2`` the residual degrees of freedom of the final
model less its ``m`` estimated powers.

``scale=True`` uses Stata's automatic scaling ``x* = (x + a) / b`` (``a``
shifts nonpositive values to the smallest gap above zero, ``b`` is the
power of ten of the range); ``center=True`` subtracts each term's value at
the mean of ``x*``.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._formula_missing import drop_undecided_rows
from ..core._linalg import lstsq as _lstsq
from ..core.utils import formula_eval_env, r_formula_idioms
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["fracpoly"]

_DEFAULT_POWERS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)


def _fp_terms(x: np.ndarray, powers: Sequence[float]) -> np.ndarray:
    """Columns of the FP with these (sorted) powers."""
    cols = []
    prev: Optional[float] = None
    last: Optional[np.ndarray] = None
    lnx = np.log(x)
    for p in powers:
        base = lnx if p == 0 else x**p
        if prev is not None and p == prev and last is not None:
            col = last * lnx
        else:
            col = base
        cols.append(col)
        prev, last = p, col
    return np.column_stack(cols)


def _rss(X: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    beta, _, rank, _ = _lstsq(X, y, rcond=None)
    e = y - X @ beta
    return float(e @ e), int(rank)


def _deviance(rss: float, n: int) -> float:
    return float(n * (np.log(2 * np.pi * rss / n) + 1.0))


def _scaling(x: np.ndarray) -> Tuple[float, float]:
    """Stata's automatic ``scale``: ``(a, b)``."""
    a = 0.0
    if x.min() <= 0:
        u = np.unique(x)
        a = float(np.min(np.diff(u)) - x.min()) if u.size > 1 else 1.0 - x.min()
    lrange = np.log10((x + a).max() - (x + a).min())
    b = float(10.0 ** (np.sign(lrange) * np.floor(abs(lrange))))
    return a, b


def fracpoly(
    formula: str,
    data: pd.DataFrame,
    variable: str,
    dimension: int = 2,
    powers: Optional[Sequence[float]] = None,
    scale: bool = False,
    center: bool = False,
) -> Any:
    """
    Fractional polynomial regression: search the powers of one covariate.

    Equivalent to Stata's ``fp <x>: regress y <x> z`` (``dimension(2)``,
    the default powers), with ``scale`` / ``center`` and ``powers()``.

    Parameters
    ----------
    formula : str
        The model without the fractional-polynomial variable, e.g.
        ``"y ~ z + C(g)"`` (``"y ~ 1"`` for none).
    data : pd.DataFrame
        Estimation data.
    variable : str
        The positive covariate whose powers are searched.
    dimension : int, default 2
        Highest degree ``m`` (Stata ``dimension()``).
    powers : sequence of float, optional
        Candidate powers; default ``(-2, -1, -0.5, 0, 0.5, 1, 2, 3)``
        (``0`` is the log).
    scale : bool, default False
        Stata's automatic scaling ``(x + a) / b`` (needed when ``x`` has
        nonpositive values).
    center : bool, default False
        Centre each term at the mean of the (scaled) variable.

    Returns
    -------
    EconometricResults
        The ``sp.regress`` fit of the final model, with the terms named
        ``<variable>_1``, ``<variable>_2``, ... ``model_info['fp']`` holds
        ``powers`` (the chosen powers), ``scale_a``, ``scale_b``,
        ``center_mean`` and ``comparison``: a DataFrame indexed
        ``omitted``, ``linear``, ``m = 1``, ... with columns ``df``,
        ``deviance``, ``resid_sd``, ``dev_diff``, ``F``, ``pvalue`` and
        ``powers`` (Stata ``e(fp_compare)``), and ``df2``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"age": rng.uniform(20, 70, 300)})
    >>> df["y"] = np.log(df["age"]) + rng.normal(scale=0.1, size=300)
    >>> fit = sp.fracpoly("y ~ 1", df, variable="age", dimension=1)
    >>> fit.model_info["fp"]["powers"]
    [0.0]
    """
    import patsy

    from .ols import regress

    if variable not in data.columns:
        raise ColumnNotFound.from_missing(
            {"variable": variable},
            list(data.columns),
            message=f"fracpoly: {variable!r} is not a column of data.",
        )
    if isinstance(dimension, bool) or dimension not in (1, 2, 3, 4):
        raise MethodIncompatibility(
            f"fracpoly: dimension must be 1 to 4; got {dimension!r}."
        )
    pw = tuple(sorted(float(p) for p in (powers or _DEFAULT_POWERS)))
    if len(set(pw)) != len(pw) or not pw:
        raise MethodIncompatibility("fracpoly: powers must be distinct numbers.")
    if "~" not in formula:
        raise MethodIncompatibility(f"fracpoly: {formula!r} is not 'y ~ terms'.")
    if not data.index.is_unique:  # rows are taken back from data by label
        data = data.reset_index(drop=True)
    formula = r_formula_idioms(formula)
    data = drop_undecided_rows(data, formula)
    try:
        y_df, X_df = patsy.dmatrices(
            formula,
            data.loc[data[variable].notna()],
            eval_env=formula_eval_env(),
            NA_action="drop",
            return_type="dataframe",
        )
    except patsy.PatsyError as exc:
        raise MethodIncompatibility(
            f"fracpoly: the formula {formula!r} cannot be built on data: {exc}"
        ) from exc
    idx = y_df.index
    y = y_df.iloc[:, 0].to_numpy(dtype=float)
    Z = X_df.to_numpy(dtype=float)
    x_raw = data.loc[idx, variable].to_numpy(dtype=float)
    a, b = (0.0, 1.0)
    if scale:
        a, b = _scaling(x_raw)
    x = (x_raw + a) / b
    if np.any(x <= 0):
        raise MethodIncompatibility(
            f"fracpoly: {variable!r} has nonpositive values; fractional "
            "polynomials need x > 0 (Stata: 'incorrectly scaled').",
            recovery_hint="Pass scale=True, or shift the variable.",
        )
    c_mean = None
    if center:
        c_mean = float(x[x >= 0].mean())
    n = y.size

    def design(p: Sequence[float]) -> np.ndarray:
        T = _fp_terms(x, p)
        if c_mean is not None:
            T = T - _fp_terms(np.array([c_mean]), p)
        return T

    best: Dict[int, Tuple[float, Tuple[float, ...], float, int]] = {}
    for m in range(1, dimension + 1):
        for combo in combinations_with_replacement(pw, m):
            rss, rank = _rss(np.column_stack([design(combo), Z]), y)
            dev = _deviance(rss, n)
            if m not in best or dev < best[m][0] - 1e-10:
                best[m] = (dev, combo, rss, rank)
    if n - best[dimension][3] - dimension <= 0:
        raise DataInsufficient("fracpoly: too few observations for the search.")
    rss0, r0 = _rss(Z, y) if Z.shape[1] else (float(y @ y), 0)
    rss_lin, r_lin = _rss(np.column_stack([design((1.0,)), Z]), y)
    final_dev, final_pw, _, final_rank = best[dimension]
    df2 = n - final_rank - dimension
    rows: List[Dict[str, Any]] = []
    entries: List[Tuple[str, float, int, Optional[Tuple[float, ...]], int]] = [
        ("omitted", rss0, r0, None, 2 * dimension)
    ]
    entries.append(("linear", rss_lin, r_lin, (1.0,), 2 * dimension - 1))
    for m in range(1, dimension + 1):
        entries.append(
            (f"m = {m}", best[m][2], best[m][3], best[m][1], 2 * (dimension - m))
        )
    for name, rss, rank, p, df1 in entries:
        dev = _deviance(rss, n)
        diff = dev - final_dev
        if df1 > 0:
            F = (np.exp(diff / n) - 1.0) * df2 / df1
            pval = float(stats.f.sf(F, df1, df2))
        else:
            F, pval = np.nan, np.nan
        rows.append(
            {
                "model": name,
                "df": df1,
                "deviance": dev,
                "resid_sd": float(np.sqrt(rss / (n - rank))),
                "dev_diff": diff,
                "F": F,
                "pvalue": pval,
                "powers": None if p is None else list(p),
            }
        )
    comparison = pd.DataFrame(rows).set_index("model")
    comparison.index.name = None

    names = [f"{variable}_{j + 1}" for j in range(dimension)]
    terms = design(final_pw)
    work = data.loc[idx].copy()
    clash = [c for c in names if c in data.columns]
    if clash:
        raise MethodIncompatibility(
            f"fracpoly: data already has columns {clash} (Stata: 'already " "exist').",
            recovery_hint="Rename them before the call.",
        )
    for j, nm in enumerate(names):
        work[nm] = terms[:, j]
    lhs, rhs = formula.split("~", 1)
    rhs = rhs.strip()
    fit = regress(f"{lhs.strip()} ~ {' + '.join(names)} + {rhs}", data=work)
    fit.model_info["fp"] = {
        "variable": variable,
        "powers": list(final_pw),
        "scale_a": a,
        "scale_b": b,
        "center_mean": c_mean if c_mean is not None else 0.0,
        "comparison": comparison,
        "df2": int(df2),
        "dimension": dimension,
    }
    return fit
