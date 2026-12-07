"""Stata's ``rreg``: iteratively reweighted robust regression.

The algorithm of Stata's ``[R] rreg`` (Li 1985), reproduced from its
documented steps and checked number by number against Stata 18:

1. OLS; observations with Cook's distance above 1 are dropped.
2. Huber iterations: weights ``min(1, 2 MAD / |e|)`` (``MAD`` the median
   absolute deviation of the residuals about their median, over the
   observations with positive weight; ``2 MAD`` is ``1.349`` sigma). New
   weights are computed from the current fit; when they differ from the
   current ones by less than ``tol`` the Huber stage ends without
   applying them.
3. Biweight iterations: weights ``(1 - (u / c)^2)^2`` for ``|u| < c``,
   else 0, with ``u = e / s``, ``s = MAD / 0.6745`` over all observations
   and ``c = biweight_c`` (4.685, Stata ``tune(7)``); applied and refitted
   until the largest change in weights is below ``tol``.

Standard errors follow the pseudovalue approach Stata cites (Street,
Carroll and Ruppert 1988): ``V = k^2 [sum psi^2 / (n - p)] s^2 /
mean(psi')^2 (X'X)^{-1}`` with ``k = 1 + (p / n) var(psi') / mean(psi')^2``,
evaluated at the final biweight fit.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .._aliases import accepts_formula_first
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

__all__ = ["rreg"]


def _mad(e: np.ndarray) -> float:
    return float(np.median(np.abs(e - np.median(e))))


@records_call("rreg")
@accepts_formula_first()
def rreg(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    tol: float = 0.01,
    maxiter: int = 1000,
    biweight_c: float = 4.685,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
) -> EconometricResults:
    """Robust regression by Huber then biweight reweighting (Stata ``rreg``).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    x : list of str
        Regressors (a constant is added).
    tol : float, default 0.01
        Convergence tolerance on the largest change in weights (Stata
        ``tolerance()``).
    maxiter : int, default 1000
        Maximum total iterations (Stata ``iterate()``).
    biweight_c : float, default 4.685
        Biweight tuning constant in units of ``s = MAD / 0.6745``; Stata's
        ``tune(7)`` (seven MADs) is 4.685 in these units.
    alpha : float, default 0.05
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``.

    Returns
    -------
    EconometricResults
        Coefficients with t inference on ``N - p`` degrees of freedom;
        ``data_info['weights']`` the final weights (Stata ``genwt()``,
        NaN for rows dropped by the Cook's distance screen);
        ``model_info['n_huber']`` / ``'n_biweight'`` the iterations.

    Notes
    -----
    Coefficients and weights equal Stata's ``rreg`` to rounding; the
    standard errors agree to about 5e-4 relative (Stata's exact
    pseudovalue scale is not documented).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=200)})
    >>> df["y"] = 1 + 2 * df["x"] + rng.normal(size=200)
    >>> df.loc[:4, "y"] += 30          # gross outliers
    >>> fit = sp.rreg("y ~ x", data=df)
    >>> abs(float(fit.params["x"]) - 2) < 0.3
    True
    """
    if data is None:
        raise MethodIncompatibility(
            "rreg: data= is required.", recovery_hint="Pass data=<DataFrame>."
        )
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                "rreg: pass formula= or y= / x=, not both.",
                recovery_hint="Drop y= and x= when using a formula.",
            )
        from ..core.utils import formula_to_columns

        data, y, x = formula_to_columns(formula, data)
    if y is None or x is None:
        raise MethodIncompatibility(
            "rreg: the outcome and the regressors are needed.",
            recovery_hint="Pass y= and x=, or formula='y ~ x1 + x2'.",
        )
    if not tol > 0:
        raise MethodIncompatibility(
            f"rreg: tol={tol!r} must be positive.", recovery_hint="Use tol=0.01."
        )
    x_names: List[str] = [x] if isinstance(x, str) else list(x)
    df = data.dropna(subset=[y] + x_names)
    n_all = len(df)
    Y = df[y].to_numpy(dtype=float)
    X = np.column_stack([df[x_names].to_numpy(dtype=float), np.ones(n_all)])
    p = X.shape[1]
    if n_all <= p:
        raise DataInsufficient(
            f"rreg: {n_all} observation(s) for {p} coefficients.",
            recovery_hint="Use more data or fewer regressors.",
        )
    if np.linalg.matrix_rank(X) < p:
        raise MethodIncompatibility(
            "rreg: the regressors are collinear (with each other or the constant).",
            recovery_hint="Drop the redundant regressor.",
        )

    # 1. Cook's distance screen
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ Y
    e = Y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    s2 = float(e @ e) / (n_all - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        cook = e**2 / (p * s2) * h / (1.0 - h) ** 2
    keep = ~(cook > 1.0)
    n_cook = int((~keep).sum())
    Xk, Yk = X[keep], Y[keep]
    n = len(Yk)
    if n <= p:
        raise DataInsufficient(
            "rreg: too few observations remain after the Cook's distance screen.",
            recovery_hint="Inspect the outliers.",
        )

    def wls(w: np.ndarray) -> np.ndarray:
        sw = np.sqrt(w)
        return np.asarray(np.linalg.lstsq(Xk * sw[:, None], Yk * sw, rcond=None)[0])

    w: np.ndarray = np.ones(n)
    b = wls(w)
    it = n_huber = n_bi = 0
    # 2. Huber
    while it < maxiter:
        e = Yk - Xk @ b
        mad = _mad(e[w > 0])
        if mad <= 0:
            raise MethodIncompatibility(
                "rreg: the median absolute deviation of the residuals is 0 "
                "(more than half of the observations fit exactly).",
                recovery_hint="Robust weights are not defined; check the data.",
            )
        with np.errstate(divide="ignore"):
            w_new = np.minimum(1.0, 2.0 * mad / np.abs(e))
        if np.max(np.abs(w_new - w)) < tol:
            break
        w = w_new
        b = wls(w)
        it += 1
        n_huber += 1
    # 3. biweight
    converged = False
    c = float(biweight_c)
    while it < maxiter:
        e = Yk - Xk @ b
        s = _mad(e) / 0.6745
        u = e / (c * s)
        w_new = np.where(np.abs(u) < 1.0, (1.0 - u**2) ** 2, 0.0)
        diff = float(np.max(np.abs(w_new - w)))
        w = w_new
        if not np.any(w > 0) or int(np.sum(w > 0)) <= p:
            raise MethodIncompatibility(
                "rreg: the biweight gives positive weight to too few observations.",
                recovery_hint="Increase biweight_c.",
            )
        b = wls(w)
        it += 1
        n_bi += 1
        if diff < tol:
            converged = True
            break
    if not converged:
        warnings.warn(
            f"rreg: did not converge in {maxiter} iterations; the estimates "
            "are from the last iteration.",
            ConvergenceWarning,
            stacklevel=2,
        )

    # pseudovalue covariance at the final fit
    e = Yk - Xk @ b
    s = _mad(e[w > 0]) / 0.6745
    u = e / s
    inside = np.abs(u) < c
    psi = np.where(inside, u * (1 - (u / c) ** 2) ** 2, 0.0)
    dpsi = np.where(inside, (1 - (u / c) ** 2) * (1 - 5 * (u / c) ** 2), 0.0)
    lam = float(dpsi.mean())
    k_fac = 1.0 + p / n * float(dpsi.var()) / lam**2
    sigma2 = k_fac**2 * float(np.sum(psi**2)) / (n - p) * s**2 / lam**2
    V = sigma2 * np.linalg.inv(Xk.T @ Xk)
    se = np.sqrt(np.diag(V))
    names = x_names + [INTERCEPT]
    weights_full = np.full(n_all, np.nan)
    weights_full[keep] = w
    df_resid = n - p
    slopes = slice(0, p - 1)
    F = (
        float(b[slopes] @ np.linalg.solve(V[slopes, slopes], b[slopes])) / (p - 1)
        if p > 1
        else float("nan")
    )
    info: Dict[str, Any] = {
        "model_type": "Robust regression (rreg)",
        "method": "Huber then biweight IRLS",
        "n_huber": n_huber,
        "n_biweight": n_bi,
        "converged": converged,
        "n_cook_dropped": n_cook,
        "biweight_c": c,
        "tol": tol,
        "F": F,
        "F_pvalue": float(stats.f.sf(F, p - 1, df_resid)) if p > 1 else float("nan"),
        "alpha": alpha,
    }
    return EconometricResults(
        params=pd.Series(b, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "n_obs": n,
            "nobs": n,
            "dep_var": y,
            "dependent_var": y,
            "df_resid": df_resid,
            "inference": "t",
            "var_cov": V,
            "var_names": names,
            "weights": pd.Series(weights_full, index=df.index, name="rreg_weight"),
        },
        diagnostics={"rmse": float(np.sqrt(sigma2))},
    )
