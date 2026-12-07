"""General FGLS with an unrestricted within-unit error covariance.

R ``plm::pggls``: the errors of a unit may be correlated across its periods
in any way (heteroskedastic over time, any serial correlation), with the
same ``T x T`` covariance ``Omega`` for every unit and no correlation
between units. A first-step OLS on the (pooled, within-transformed or
first-differenced) data gives residuals ``e_i``; ``Omega[s, t]`` is the
mean of ``e_is e_it`` over the units observed in both periods; the second
step is GLS, ``b = (sum X_i' Omega_i^- X_i)^-1 sum X_i' Omega_i^- y_i`` with
``Omega_i`` the rows and columns of the periods unit ``i`` is observed in,
and ``V(b) = (sum X_i' Omega_i^- X_i)^-1``. The within residuals of a unit
sum to zero, so their ``Omega`` is singular: its Moore-Penrose inverse is
used, which is what plm's numbers correspond to.

This is not Stata's ``xtgls`` (``sp.panel_fgls``), whose menu restricts the
within-panel correlation to AR(1) and lets the variance differ across
panels instead.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal

import numpy as np
import pandas as pd

from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._hetero_core import independent_columns, panel_design

__all__ = ["pggls"]

_MODELS = ("pooling", "within", "fd")


def _transform(
    y: np.ndarray,
    X: np.ndarray,
    names: List[str],
    unit: np.ndarray,
    period: np.ndarray,
    model: str,
) -> Dict[str, Any]:
    """The data the GLS step runs on, and each row's unit and period."""
    has_const = "Intercept" in names
    if model == "pooling":
        return {"y": y, "X": X, "names": names, "unit": unit, "period": period}
    slopes = [j for j, n in enumerate(names) if n != "Intercept"]
    Xs, s_names = X[:, slopes], [names[j] for j in slopes]
    if model == "within":
        frame = pd.DataFrame(np.column_stack([y, Xs]))
        dm = (frame - frame.groupby(unit).transform("mean")).to_numpy()
        return {
            "y": dm[:, 0],
            "X": dm[:, 1:],
            "names": s_names,
            "unit": unit,
            "period": period,
        }
    # fd: differences of adjacent rows of a unit (plm), labelled by the
    # later period; the intercept of the formula stays as the intercept of
    # the differenced equation
    same = np.r_[False, unit[1:] == unit[:-1]]
    keep = np.flatnonzero(same)
    dy = y[keep] - y[keep - 1]
    dX = Xs[keep] - Xs[keep - 1]
    if has_const:
        dX = np.column_stack([np.ones(len(keep)), dX])
        s_names = ["Intercept"] + s_names
    return {
        "y": dy,
        "X": dX,
        "names": s_names,
        "unit": unit[keep],
        "period": period[keep],
    }


def pggls(
    data: pd.DataFrame,
    formula: str,
    id: str,
    time: str,
    model: Literal["pooling", "within", "fd"] = "pooling",
    alpha: float = 0.05,
) -> EconometricResults:
    """General feasible GLS for panels, R ``plm::pggls``.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    formula : str
        ``"y ~ x1 + x2"`` (patsy).
    id, time : str
        Unit and period columns.
    model : {'pooling', 'within', 'fd'}, default 'pooling'
        The first step and the data of the GLS step: pooled OLS with the
        intercept (``'pooling'``), the within transformation (``'within'``,
        unit fixed effects), or first differences with an intercept
        (``'fd'``).
    alpha : float, default 0.05
        Level of the confidence intervals.

    Returns
    -------
    EconometricResults
        Coefficients with ``V(b) = (sum X_i' Omega_i^- X_i)^-1`` and t
        inference on ``n - k`` degrees of freedom (plm's ``df.residual``);
        ``model_info['sigma']`` is the estimated ``Omega`` (a DataFrame
        indexed by period).

    Raises
    ------
    MethodIncompatibility
        Unknown ``model``, or an unbalanced panel.
    DataInsufficient
        Fewer than two units, no residual degrees of freedom, or fewer
        units than periods (a singular ``Omega``).

    Notes
    -----
    ``Omega`` has ``T(T+1)/2`` free elements estimated from ``N`` units, so
    the estimator is meant for panels with many more units than periods;
    with ``N < T`` ``Omega`` is singular and the call is refused (plm
    returns numbers there that depend on how a singular matrix is
    inverted). The within
    ``Omega`` is singular by construction (each unit's residuals sum to
    zero) and the Moore-Penrose inverse is used. Unbalanced panels are
    refused: plm fills ``Omega`` for them by a rule that averaging over the
    units observed in both periods reproduces on some panels and not on
    others (R&D spillovers data, pooling model), so no number here could
    be vouched for. On balanced panels the coefficients and standard
    errors match plm 2.6.7 to about 1e-10
    (``tests/test_book_dec05r2_panel.py``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(30):
    ...     a, e = rng.normal(), 0.0
    ...     for t in range(5):
    ...         e = 0.5 * e + rng.normal()
    ...         x = rng.normal()
    ...         rows.append((i, t, 1 + 0.7 * x + a + e, x))
    >>> df = pd.DataFrame(rows, columns=["id", "t", "y", "x"])
    >>> fit = sp.pggls(df, "y ~ x", id="id", time="t", model="within")
    >>> round(float(fit.params["x"]), 3)
    0.707
    """
    if model not in _MODELS:
        raise MethodIncompatibility(
            f"sp.pggls: model={model!r} is not one of {list(_MODELS)}.",
            recovery_hint="Pass model='pooling', 'within' or 'fd'.",
            diagnostics={"model": model},
        )
    design = panel_design(formula, data, id, time, "sp.pggls")
    N, T = len(design.unit_labels), len(design.period_labels)
    if N < 2:
        raise DataInsufficient(
            "sp.pggls needs two or more units.",
            recovery_hint="Check the id column.",
            diagnostics={"n_units": N},
        )
    balanced = len(design.y) == N * T
    if not balanced:
        raise MethodIncompatibility(
            "sp.pggls needs a balanced panel: "
            f"{len(design.y)} rows for {N} units and {T} periods.",
            recovery_hint="Balance the panel (sp.balance_panel), or use "
            "sp.panel_fgls for Stata's xtgls structures.",
            diagnostics={"n": len(design.y), "N": N, "T": T},
        )
    td = _transform(design.y, design.X, design.names, design.unit, design.period, model)
    y, X, names = td["y"], td["X"], td["names"]
    keep = independent_columns(X)
    dropped = [n for n, k in zip(names, keep) if not k]
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    n, k = X.shape
    if n - k <= 0:
        raise DataInsufficient(
            f"sp.pggls(model={model!r}): {n} rows for {k} coefficients.",
            recovery_hint="Use more periods or units.",
            diagnostics={"n": n, "k": k},
        )
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b_ols
    unit, period = td["unit"], td["period"]
    periods = np.unique(period)
    pos = np.searchsorted(periods, period)
    m = len(periods)
    S = np.zeros((m, m))
    C = np.zeros((m, m))
    rows = [np.flatnonzero(unit == u) for u in np.unique(unit)]
    for r in rows:
        p = pos[r]
        S[np.ix_(p, p)] += np.outer(e[r], e[r])
        C[np.ix_(p, p)] += 1.0
    omega = S / np.maximum(C, 1.0)
    need = m - 1 if model == "within" else m
    if np.linalg.matrix_rank(omega) < need:
        raise DataInsufficient(
            f"sp.pggls(model={model!r}): the {m} x {m} error covariance "
            f"estimated from {N} units has rank below {need}, so the GLS "
            "weight is not identified (it needs more units than periods).",
            recovery_hint="Use sp.panel_fgls (xtgls structures) or "
            "sp.panel with cluster-robust SEs when units are few.",
            diagnostics={"n_units": N, "n_periods": m, "model": model},
        )
    A = np.zeros((k, k))
    c = np.zeros(k)
    for r in rows:
        p = pos[r]
        inv = np.linalg.pinv(omega[np.ix_(p, p)])
        A += X[r].T @ inv @ X[r]
        c += X[r].T @ inv @ y[r]
    cov = np.linalg.inv(A)
    beta = cov @ c
    resid = y - X @ beta
    labels = [design.period_labels[int(t)] for t in periods]
    result = EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(np.sqrt(np.clip(np.diag(cov), 0.0, None)), index=names),
        model_info={
            "alpha": alpha,
            "model_type": "Panel general FGLS (plm::pggls)",
            "model": model,
            "sigma": pd.DataFrame(omega, index=labels, columns=labels),
            "vcov": pd.DataFrame(cov, index=names, columns=names),
            "omitted": dropped,
            "balanced": balanced,
            "n_units": N,
        },
        data_info={
            "nobs": int(n),
            "dependent_var": design.yname,
            "df_resid": int(n - k),
            "df_model": len([x for x in names if x != "Intercept"]),
            "var_cov": cov,
            "fitted_values": X @ beta,
            "residuals": resid,
        },
        diagnostics={"n_units": N, "n_periods": m},
    )
    return result
