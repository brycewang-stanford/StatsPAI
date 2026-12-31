"""Tests and predictions after linear models: non-nested tests (Stata
``nnest``, R ``lmtest::jtest`` / ``coxtest``), the Breusch-Pagan LM test
for random effects (Stata ``xttest0``) and level predictions from a
log-outcome regression (Stata ``levpredict``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._formula_missing import drop_undecided_rows
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core.utils import formula_eval_env, r_formula_idioms
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["levpredict", "nnest", "xttest0"]


# ---------------------------------------------------------------------------
# nnest
# ---------------------------------------------------------------------------


def _formula_of(model: Any, which: str) -> str:
    if isinstance(model, str):
        return r_formula_idioms(model)
    mi = getattr(model, "model_info", None) or {}
    formula = mi.get("formula")
    mtype = str(mi.get("model_type", "")).lower()
    if not isinstance(formula, str) or mtype not in ("ols", ""):
        raise MethodIncompatibility(
            f"nnest: {which} must be a formula or an sp.regress result fitted "
            "with a formula.",
            recovery_hint="sp.nnest('y ~ x1 + x2', 'y ~ z1 + z2', data=df).",
        )
    return r_formula_idioms(formula)


def _ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    beta, _, rank, _ = _lstsq(X, y, rcond=None)
    return beta, y - X @ beta, int(rank)


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    e = _ols(X, y)[1]
    return float(e @ e)


def _j_test(X: np.ndarray, y: np.ndarray, fitted_other: np.ndarray) -> Dict[str, float]:
    """t test of the other model's fitted values added to ``X``."""
    Xa = np.column_stack([X, fitted_other])
    beta, e, rank = _ols(Xa, y)
    n = y.size
    df = n - rank
    s2 = float(e @ e) / df
    XtX_inv = _pinv(Xa.T @ Xa)
    se = float(np.sqrt(s2 * XtX_inv[-1, -1]))
    t = float(beta[-1] / se)
    return {
        "estimate": float(beta[-1]),
        "se": se,
        "statistic": t,
        "df": float(df),
        "pvalue": float(2 * stats.t.sf(abs(t), df)),
    }


def _cox_test(X: np.ndarray, Z: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Cox-Pesaran statistic of H0: model X against model Z."""
    n = y.size
    _, e1, _ = _ols(X, y)
    fit1 = y - e1
    s2_1 = float(e1 @ e1) / n
    s2_2 = _rss(Z, y) / n
    _, u, _ = _ols(Z, fit1)  # M_Z X b
    s2_21 = s2_1 + float(u @ u) / n
    c = 0.5 * n * np.log(s2_2 / s2_21)
    v = s2_1 * _rss(X, u) / s2_21**2
    se = float(np.sqrt(v))
    z = float(c / se)
    return {
        "estimate": float(c),
        "se": se,
        "statistic": z,
        "df": float("inf"),
        "pvalue": float(2 * stats.norm.sf(abs(z))),
    }


def nnest(
    model1: Union[str, Any],
    model2: Union[str, Any],
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Non-nested tests of two linear models of the same outcome.

    The Davidson-MacKinnon J test and the Cox-Pesaran test, each in both
    directions, as Stata's ``nnest`` (SSC) and R's ``lmtest::jtest`` /
    ``lmtest::coxtest``.

    Parameters
    ----------
    model1, model2 : str or result
        Formulas (``"y ~ x1 + x2"``) or ``sp.regress`` results fitted with
        a formula; both must have the same outcome.
    data : pd.DataFrame
        The data; both models are fitted on the rows complete for both.

    Returns
    -------
    pd.DataFrame
        Four rows: ``J: H0 M1 / H1 M2`` (the coefficient of M2's fitted
        values added to M1, R's ``M1 + fitted(M2)``), ``J: H0 M2 / H1 M1``,
        ``Cox: H0 M1 / H1 M2`` (R's ``fitted(M1) ~ M2``) and ``Cox: H0 M2 /
        H1 M1``; columns ``estimate``, ``se``, ``statistic`` (t for J, z for
        Cox), ``df`` (``inf`` for z), ``pvalue`` (two-sided) and
        ``distribution``. ``.attrs['n']`` is the number of rows used.

    Notes
    -----
    J test: M1 is rejected when the fitted values of M2 add explanatory
    power to M1 (t test, OLS standard errors). Cox-Pesaran: with
    ``s1``, ``s2`` the residual variances (divided by ``N``) of the two
    models and ``s21 = s1 + |M_Z X b|^2 / N``, the statistic is
    ``(N / 2) ln(s2 / s21)`` over its standard error
    ``sqrt(s1 |M_X M_Z X b|^2) / s21``; large negative values reject M1.
    Stata's ``nnest`` prints the one-sided ``1 - Phi(|z|)``, half of the
    p-value here.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(200, 2)), columns=["x", "z"])
    >>> df["y"] = 1 + df["x"] + rng.normal(size=200)
    >>> out = sp.nnest("y ~ x", "y ~ z", data=df)
    >>> out.index.tolist()[:2]
    ['J: H0 M1 / H1 M2', 'J: H0 M2 / H1 M1']
    """
    import patsy

    f1 = _formula_of(model1, "model1")
    f2 = _formula_of(model2, "model2")
    for f in (f1, f2):
        if "~" not in f or "|" in f:
            raise MethodIncompatibility(
                f"nnest: {f!r} is not a linear formula 'y ~ terms'.",
            )
    lhs1, lhs2 = f1.split("~")[0].strip(), f2.split("~")[0].strip()
    if lhs1 != lhs2:
        raise MethodIncompatibility(
            f"nnest: the models explain different outcomes ({lhs1!r}, {lhs2!r}).",
        )
    env = formula_eval_env()
    # the two samples are intersected by row, not by the caller's labels
    data = drop_undecided_rows(data, f1)
    data = drop_undecided_rows(data, f2).reset_index(drop=True)
    try:
        y1, X1 = patsy.dmatrices(f1, data, eval_env=env, return_type="dataframe")
        _, X2 = patsy.dmatrices(f2, data, eval_env=env, return_type="dataframe")
    except patsy.PatsyError as exc:
        raise MethodIncompatibility(
            f"nnest: the formulas cannot be built on data: {exc}"
        ) from exc
    common = y1.index.intersection(X2.index)
    if len(common) < max(X1.shape[1], X2.shape[1]) + 3:
        raise DataInsufficient("nnest: too few complete rows for both models.")
    y = y1.loc[common].iloc[:, 0].to_numpy(dtype=float)
    X = X1.loc[common].to_numpy(dtype=float)
    Z = X2.loc[common].to_numpy(dtype=float)
    fit_x = y - _ols(X, y)[1]
    fit_z = y - _ols(Z, y)[1]
    rows: List[Dict[str, Any]] = []
    for name, res, dist in (
        ("J: H0 M1 / H1 M2", _j_test(X, y, fit_z), "t"),
        ("J: H0 M2 / H1 M1", _j_test(Z, y, fit_x), "t"),
        ("Cox: H0 M1 / H1 M2", _cox_test(X, Z, y), "normal"),
        ("Cox: H0 M2 / H1 M1", _cox_test(Z, X, y), "normal"),
    ):
        rows.append({"test": name, **res, "distribution": dist})
    out = pd.DataFrame(rows).set_index("test")
    out.index.name = None
    out.attrs.update({"n": int(y.size), "model1": f1, "model2": f2})
    return out


# ---------------------------------------------------------------------------
# xttest0
# ---------------------------------------------------------------------------


def xttest0(result: Any) -> Dict[str, Any]:
    """
    Breusch-Pagan LM test for random effects (Stata ``xttest0``).

    Run after ``sp.panel(..., method='re')``. Tests ``Var(u_i) = 0`` with
    the Breusch-Pagan (1980) statistic in the Baltagi-Li form for
    unbalanced panels, computed from the pooled OLS residuals of the same
    model; the p-value is the chibar2(01) one Stata prints.

    Parameters
    ----------
    result : PanelResults
        A random-effects fit of ``sp.panel``.

    Returns
    -------
    dict
        ``chibar2`` (the LM statistic), ``pvalue`` (chibar2(01), Stata's
        ``r(p)``), ``pvalue_chi2`` (the two-sided chi2(1) p-value),
        ``df`` and, from the fit, ``sigma_u`` / ``sigma_e``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(30), 5),
    ...                    "t": np.tile(np.arange(5), 30)})
    >>> df["x"] = rng.normal(size=150)
    >>> df["y"] = df["x"] + np.repeat(rng.normal(size=30), 5) + rng.normal(size=150)
    >>> re = sp.panel(df, "y ~ x", entity="id", time="t", method="re")
    >>> sorted(sp.xttest0(re))[:3]
    ['chibar2', 'df', 'pvalue']
    """
    mi = getattr(result, "model_info", None) or {}
    test = getattr(result, "bp_lm_test", None)
    if test is None or not callable(test):
        raise MethodIncompatibility(
            "xttest0 needs a panel fit of sp.panel (method='re').",
            recovery_hint="sp.panel(df, 'y ~ x', entity=..., time=..., method='re').",
        )
    if str(mi.get("method", "")).lower() != "re":
        raise MethodIncompatibility(
            f"xttest0 runs after a random-effects fit (Stata: after "
            f"xtreg, re); this fit is method={mi.get('method')!r}.",
            recovery_hint="Refit with method='re'.",
        )
    raw = test()
    return {
        "chibar2": float(raw["statistic"]),
        "df": int(raw["df"]),
        "pvalue": float(raw["pvalue_one_sided"]),
        "pvalue_chi2": float(raw["pvalue"]),
        "sigma_u": mi.get("sigma_u"),
        "sigma_e": mi.get("sigma_e"),
        "test": "Breusch-Pagan LM, H0: Var(u) = 0",
    }


# ---------------------------------------------------------------------------
# levpredict
# ---------------------------------------------------------------------------


def levpredict(
    result: Any,
    method: str = "normal",
    newdata: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    Level predictions from a regression of a log outcome (Stata
    ``levpredict``, SSC).

    ``exp(xb)`` predicts the geometric, not the arithmetic, mean of ``y``
    when the model is for ``ln y``. The retransformation factor
    ``E[exp(u)]`` is ``exp(s^2 / 2)`` under normal errors (``s`` the root
    mean squared error, ``rss / (n - k)``), or Duan's (1983) smearing
    estimate ``mean(exp(e_i))`` of the residuals for any i.i.d. errors.

    Parameters
    ----------
    result : EconometricResults
        A linear regression (``sp.regress``) of the log of the outcome.
    method : {'normal', 'duan'}, default 'normal'
        The retransformation factor (Stata ``levpredict`` / ``levpredict,
        duan``).
    newdata : pd.DataFrame, optional
        Predict for these rows instead of the estimation sample.

    Returns
    -------
    pd.Series
        Level predictions ``exp(xb) * factor``. ``.attrs`` holds
        ``factor``, ``mean`` (of the predictions), ``mean_naive`` (of
        ``exp(xb)``) and ``bias`` (``mean_naive - mean``, what Stata's
        ``print`` option shows).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=200)})
    >>> df["ly"] = 1 + 0.5 * df["x"] + rng.normal(scale=0.5, size=200)
    >>> fit = sp.regress("ly ~ x", data=df)
    >>> p = sp.levpredict(fit, method="duan")
    >>> bool(p.attrs["factor"] > 1)
    True
    """
    if method not in ("normal", "duan"):
        raise MethodIncompatibility(
            f"levpredict: method must be 'normal' or 'duan', got {method!r}."
        )
    mi = getattr(result, "model_info", None) or {}
    di = getattr(result, "data_info", None) or {}
    if str(mi.get("model_type", "")).lower() not in ("ols", "wls"):
        raise MethodIncompatibility(
            "levpredict runs after a linear regression of a log outcome "
            f"(sp.regress); this fit is {mi.get('model_type')!r}.",
        )
    resid = di.get("residuals")
    fitted = di.get("fitted_values")
    if resid is None or fitted is None:
        raise MethodIncompatibility(
            "levpredict: the fit does not carry its fitted values and residuals.",
        )
    e = np.asarray(resid, dtype=float).reshape(-1)
    xb = np.asarray(fitted, dtype=float).reshape(-1)
    if method == "normal":
        df_resid = di.get("df_resid")
        if not df_resid:
            raise MethodIncompatibility(
                "levpredict: the fit has no residual degrees of freedom."
            )
        s2 = float(e @ e) / float(df_resid)
        factor = float(np.exp(0.5 * s2))
    else:
        factor = float(np.mean(np.exp(e)))
    if newdata is not None:
        pred = getattr(result, "predict", None)
        if pred is None:
            raise MethodIncompatibility(
                "levpredict(newdata=): this fit has no predict method."
            )
        xb_new = pred(newdata=newdata)
        index = getattr(xb_new, "index", newdata.index)
        xb = np.asarray(xb_new, dtype=float).reshape(-1)
    else:
        index = di.get("sample_index")
        if index is None or len(index) != xb.size:
            index = pd.RangeIndex(xb.size)
    naive = np.exp(xb)
    out = pd.Series(naive * factor, index=index, name="levpredict")
    out.attrs.update(
        {
            "factor": factor,
            "method": method,
            "mean": float(out.mean()),
            "mean_naive": float(naive.mean()),
            "bias": float(naive.mean() - out.mean()),
        }
    )
    return out
