"""Moulton's parametric correction of standard errors for grouped data."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility

_ICC = ("moulton", "anova")


def _cross(v: np.ndarray, codes: np.ndarray, n_groups: int) -> float:
    """Sum over groups of ``sum_{i != k} v_i v_k``."""
    sums = np.bincount(codes, weights=v, minlength=n_groups)
    return float(sums @ sums - v @ v)


def _icc_moulton(
    v: np.ndarray, codes: np.ndarray, sizes: np.ndarray, df: float
) -> float:
    """Moulton's intraclass correlation of a mean-zero variable.

    ``sum_g sum_{i != k} v_i v_k / (s^2 sum_g n_g (n_g - 1))`` with
    ``s^2 = v'v / df``, kept inside [0, 1].
    """
    pairs = float((sizes * (sizes - 1.0)).sum())
    s2 = float(v @ v) / df
    if not s2 > 0 or not pairs > 0:
        return 0.0
    return float(min(max(_cross(v, codes, len(sizes)) / (s2 * pairs), 0.0), 1.0))


def _icc_anova(v: np.ndarray, codes: np.ndarray, sizes: np.ndarray) -> float:
    """One-way ANOVA intraclass correlation (Stata ``loneway``), in [0, 1]."""
    n, g = len(v), len(sizes)
    sums = np.bincount(codes, weights=v, minlength=g)
    grand = v.mean()
    ss_b = float((sizes * (sums / sizes - grand) ** 2).sum())
    ss_w = float(((v - (sums / sizes)[codes]) ** 2).sum())
    ms_b = ss_b / (g - 1)
    ms_w = ss_w / (n - g) if n > g else 0.0
    n0 = (n - float((sizes**2).sum()) / n) / (g - 1)
    denom = ms_b + (n0 - 1.0) * ms_w
    if not denom > 0:
        return 0.0
    return float(min(max((ms_b - ms_w) / denom, 0.0), 1.0))


def _fitted_design(
    result: EconometricResults, data: pd.DataFrame, cluster: str
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """``(regressors, residuals, names, cluster key)`` on the fitted sample.

    For 2SLS the endogenous regressors are replaced by their first-stage
    fitted values, the variable whose group structure drives the precision
    of the second stage; the residuals are the structural ones.
    """
    di = getattr(result, "data_info", {}) or {}
    mi = getattr(result, "model_info", {}) or {}
    if mi.get("weights") is not None or mi.get("weighted"):
        raise MethodIncompatibility(
            "sp.moulton: the correction is defined for an unweighted fit.",
            recovery_hint=(
                "Refit without weights=, or use cluster-robust standard "
                "errors (cluster=), which allow weights."
            ),
        )
    iv = di.get("iv")
    if isinstance(iv, dict) and iv.get("X") is not None:
        if iv.get("weighted"):
            raise MethodIncompatibility(
                "sp.moulton: the correction is defined for an unweighted fit.",
                recovery_hint="Refit without weights=, or use cluster=.",
            )
        X = np.asarray(iv["X"], dtype=float)
        W = np.asarray(iv["W"], dtype=float)
        y = np.asarray(iv["y"], dtype=float).ravel()
        names = [str(v) for v in iv["var_names"]]
        resid = y - X @ np.asarray(result.params[names], dtype=float)
        regs = W @ np.linalg.lstsq(W, X, rcond=None)[0]
    elif di.get("X") is not None and di.get("var_names") is not None:
        regs = np.asarray(di["X"], dtype=float)
        names = [str(v) for v in di["var_names"]]
        resid = np.asarray(di["residuals"], dtype=float).ravel()
    else:
        raise MethodIncompatibility(
            "sp.moulton needs the design matrix of the fit, which this "
            f"result ({mi.get('model_type', type(result).__name__)}) does not carry.",
            recovery_hint="Pass a result of sp.regress or sp.iv (2SLS).",
        )
    if cluster not in data.columns:
        from ..exceptions import ColumnNotFound

        raise ColumnNotFound(
            f"sp.moulton: cluster='{cluster}' is not a column in the data.",
            recovery_hint="Pass the data the model was fitted on.",
        )
    key = data[cluster]
    kept = di.get("sample_index")
    if len(key) != regs.shape[0]:
        if kept is None or len(kept) != regs.shape[0]:
            raise DataInsufficient(
                "sp.moulton: the data has "
                f"{len(key)} rows and the fit used {regs.shape[0]}; the "
                "cluster key cannot be aligned with the fitted sample.",
                recovery_hint="Pass the data frame the model was fitted on.",
            )
        key = key.loc[kept]
    if key.isna().any():
        raise DataInsufficient(
            f"sp.moulton: cluster='{cluster}' has missing values on the "
            "fitted sample.",
            recovery_hint="Drop those rows before fitting.",
        )
    return regs, resid, names, np.asarray(key)


def moulton(
    result: EconometricResults,
    data: pd.DataFrame,
    cluster: str,
    icc: str = "moulton",
) -> EconometricResults:
    """Moulton-corrected standard errors for a regression on grouped data.

    Each conventional variance is multiplied by the Moulton factor

    ``1 + [V(n_g) / mean(n_g) + mean(n_g) - 1] * rho_e * rho_x``

    where ``n_g`` are the group sizes, ``rho_e`` is the intraclass
    correlation of the residuals and ``rho_x`` that of the regressor
    (after the other regressors are partialled out). ``rho_x = 1`` for the
    constant. It is the parametric alternative to ``cluster=``: it assumes
    an equicorrelated error within groups, and in exchange does not need
    many groups (Moulton 1986; Angrist and Pischke's *Mostly Harmless
    Econometrics*, section 8.2).

    Parameters
    ----------
    result : EconometricResults
        An unweighted ``sp.regress`` fit with its conventional (classical)
        standard errors, or an ``sp.iv`` 2SLS fit. For 2SLS, ``rho_x`` of an
        endogenous regressor is computed on its first-stage fitted values.
    data : pd.DataFrame
        The data the model was fitted on.
    cluster : str
        The grouping column.
    icc : {'moulton', 'anova'}, default 'moulton'
        The intraclass correlation. ``'moulton'`` is Moulton's
        ``sum_g sum_{i != k} v_i v_k / (s^2 sum_g n_g (n_g - 1))`` with
        ``s^2 = v'v / (N - K)``. ``'anova'`` is the one-way ANOVA estimator
        of Stata's ``loneway`` (``sp.loneway``). Both are kept in [0, 1].

    Returns
    -------
    EconometricResults
        The same coefficients with Moulton standard errors. The covariance
        matrix is the conventional one rescaled row and column by the square
        root of the factors. ``diagnostics['moulton']`` holds ``rho_e`` and,
        per coefficient, ``rho_x`` and ``factor``.

    Notes
    -----
    With one regressor the result is Pischke's ``moulton.ado``
    (``icc='moulton'`` is its ``moulton`` option, ``icc='anova'`` its
    default), reproduced to 1e-8 on the STAR data of MHE Table 8.2.1.
    With several regressors each is partialled out on the others first, as
    in the ``mmoulton`` program of the Angrist Data Archive, which however
    divides the regressor's variance by ``N - K - 1``: the two agree to
    about ``1 / (N - K)``.

    The factor multiplies the variance the fit reported, so the fit should
    carry classical standard errors. A fit with robust or clustered
    standard errors is refused.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(40), 20)
    >>> x = rng.normal(size=40)[g]                  # fixed within group
    >>> y = 0.5 * x + rng.normal(size=40)[g] + rng.normal(size=800)
    >>> df = pd.DataFrame({"y": y, "x": x, "g": g})
    >>> fit = sp.regress("y ~ x", data=df)
    >>> m = sp.moulton(fit, data=df, cluster="g")
    >>> bool(m.std_errors["x"] > 2 * fit.std_errors["x"])
    True

    References
    ----------
    moulton1986random
    """
    if icc not in _ICC:
        raise MethodIncompatibility(
            f"sp.moulton: icc={icc!r} is not one of {list(_ICC)}.",
            recovery_hint="Use icc='moulton' or icc='anova'.",
        )
    mi = dict(getattr(result, "model_info", {}) or {})
    robust = str(mi.get("robust", "nonrobust")).lower()
    if mi.get("cluster") is not None or robust not in ("nonrobust", "false", "none"):
        raise MethodIncompatibility(
            "sp.moulton multiplies the conventional variance by the Moulton "
            "factor; this fit carries "
            + ("clustered" if mi.get("cluster") is not None else f"'{robust}'")
            + " standard errors.",
            recovery_hint="Refit without robust= / cluster= and pass that result.",
        )
    regs, resid, names, key = _fitted_design(result, data, cluster)
    n, k = regs.shape
    codes, uniques = pd.factorize(key, sort=False)
    n_groups = len(uniques)
    if n_groups < 2:
        raise DataInsufficient(
            f"sp.moulton: cluster='{cluster}' has {n_groups} group; the "
            "intraclass correlation needs at least two.",
            recovery_hint="Use a grouping column with several groups.",
        )
    sizes = np.bincount(codes, minlength=n_groups).astype(float)
    mbar = float(sizes.mean())
    inflate = float(sizes.var(ddof=1)) / mbar + mbar - 1.0
    df = float(n - k)
    if icc == "moulton":
        rho_e = _icc_moulton(resid, codes, sizes, df)
    else:
        rho_e = _icc_anova(resid, codes, sizes)

    scale = np.sqrt(np.einsum("ij,ij->j", regs, regs))
    constant = [
        j for j in range(k) if np.ptp(regs[:, j]) <= 1e-12 * max(scale[j], 1e-300)
    ]
    rho_x: Dict[str, float] = {}
    factor: Dict[str, float] = {}
    for j, name in enumerate(names):
        if j in constant:
            rho = 1.0
        else:
            others = np.delete(regs, j, axis=1)
            r = regs[:, j]
            if others.shape[1]:
                r = r - others @ np.linalg.lstsq(others, r, rcond=None)[0]
            if icc == "moulton":
                rho = _icc_moulton(r, codes, sizes, df)
            else:
                rho = _icc_anova(r, codes, sizes)
        rho_x[name] = rho
        factor[name] = 1.0 + inflate * rho_e * rho

    params = result.params.copy()
    root = pd.Series(1.0, index=params.index)
    for name in names:
        if name in root.index:
            root[name] = np.sqrt(factor[name])
    std_errors = result.std_errors * root

    data_info = dict(result.data_info)
    vc = data_info.get("var_cov")
    vnames = data_info.get("var_names") or list(params.index)
    if vc is not None and np.shape(vc) == (len(vnames), len(vnames)):
        d = np.array([np.sqrt(factor.get(str(v), 1.0)) for v in vnames])
        data_info["var_cov"] = np.asarray(vc, dtype=float) * np.outer(d, d)
    mi["se_type"] = f"Moulton ({icc} ICC)"
    mi["robust"] = "moulton"
    mi["moulton_cluster"] = cluster
    diagnostics: Dict[str, Any] = dict(result.diagnostics)
    diagnostics["moulton"] = {
        "icc": icc,
        "rho_e": rho_e,
        "rho_x": rho_x,
        "factor": factor,
        "n_groups": int(n_groups),
        "mean_group_size": mbar,
        "var_group_size": float(sizes.var(ddof=1)),
    }
    out = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info=mi,
        data_info=data_info,
        diagnostics=diagnostics,
    )
    return out
