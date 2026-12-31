"""Specification tests after 2SLS from the ``ivreg2`` family.

Four tests that Stata users get from ``ivreg2`` and its companions, run on a
fitted ``sp.iv`` / ``sp.ivreg`` 2SLS result:

* :func:`c_statistic` -- difference-in-Sargan / difference-in-Hansen test of
  the orthogonality of a subset of instruments (``ivreg2, orthog()``).
* :func:`iv_redundancy` -- LM test that a subset of excluded instruments is
  redundant (``ivreg2, redundant()``).
* :func:`~statspai.iv.residual_tests.pagan_hall` and
  :func:`~statspai.iv.residual_tests.cumby_huizinga` -- residual tests
  (``ivhettest``, ``actest``) in :mod:`statspai.iv.residual_tests`, which
  shares the plumbing defined here.

All four read the design that ``sp.iv`` stores in ``data_info['iv']``; they
never refit the user's model through the formula parser, so the sample, the
column order and any omitted collinear instrument are exactly those of the
fit. None applies a finite-sample factor: like ``ivreg2`` they are
large-sample chi-squared statistics.

References
----------
Hansen, L.P. (1982). [@hansen1982large]

Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]

Kleibergen, F. and Paap, R. (2006). [@kleibergen2006generalized]

"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._default_change import external_stacklevel
from .._deferred import stats
from .._dict_result import DictResult
from ..core._call_record import records_call
from ..core._joint_wald import is_singular, wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility

__all__ = [
    "c_statistic",
    "iv_redundancy",
    "CStatisticResult",
    "IVRedundancyResult",
]


class CStatisticResult(DictResult):
    """Result of :func:`c_statistic` (a ``dict`` with the result protocol).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(500, 3))
    >>> u = rng.normal(size=500)
    >>> d = z @ np.array([1.0, 0.6, 0.4]) + 0.5 * u + rng.normal(size=500)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.c_statistic(fit, "z3")
    >>> isinstance(out, sp.CStatisticResult), out["df"]
    (True, 1)
    """

    _title = "C statistic (difference-in-Sargan / Hansen J) for instrument subset"
    _citation_keys = ("hansen1982large", "baum2003instrumental", "baum2007enhanced")


class IVRedundancyResult(DictResult):
    """Result of :func:`iv_redundancy` (a ``dict`` with the result protocol).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(500, 3))
    >>> u = rng.normal(size=500)
    >>> d = z @ np.array([1.0, 0.6, 0.4]) + 0.5 * u + rng.normal(size=500)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.iv_redundancy(fit, ["z2", "z3"])
    >>> isinstance(out, sp.IVRedundancyResult), out["df"]
    (True, 2)
    """

    _title = "IV redundancy test (LM) for a subset of excluded instruments"
    _citation_keys = (
        "breusch1999redundancy",
        "baum2007enhanced",
        "kleibergen2006generalized",
    )


# ----------------------------------------------------------------------
#  Shared plumbing
# ----------------------------------------------------------------------

_IID = {"iid", "nonrobust", "unadjusted", "ols", "homoskedastic"}
_ROBUST = {"robust", "hc0", "hc1", "hc2", "hc3", "heteroskedastic"}


def _design(result: Any, what: str, *, allow_absorb: bool) -> Dict[str, Any]:
    """The 2SLS design ``sp.iv`` stored, validated for ``what``.

    A two-step GMM fit (``data_info['iv_gmm']``) is accepted too: these
    statistics use the 2SLS residuals of the same design (``ivreg2``'s
    first-step moment covariance), so after efficient GMM they equal those
    of the 2SLS fit with the matching covariance. The HAC weight matrix
    has no HAC version of the statistics here and is refused.
    """
    di = getattr(result, "data_info", None) or {}
    iv = di.get("iv")
    mi = getattr(result, "model_info", None) or {}
    gmm = di.get("iv_gmm")
    if not isinstance(iv, dict) and isinstance(gmm, dict):
        if gmm.get("wmatrix") == "hac":
            raise MethodIncompatibility(
                f"{what} has no HAC version; this GMM fit uses the HAC "
                "weight matrix.",
                recovery_hint="Use a robust or cluster weight matrix.",
                diagnostics={"wmatrix": "hac"},
            )
        iv = gmm
    if not isinstance(iv, dict) or iv.get("W") is None:
        raise MethodIncompatibility(
            f"{what} needs a 2SLS fit from sp.iv / sp.ivreg; this result does "
            "not carry the IV design (data_info['iv']).",
            recovery_hint=(
                "Refit with sp.iv(formula, data, method='2sls', robust=..., "
                "cluster=...). After efficient GMM, ivreg2's C and redundancy "
                "statistics equal those of the robust 2SLS fit, because both "
                "use the 2SLS-residual moment covariance."
            ),
            diagnostics={"model_type": mi.get("model_type")},
            alternative_functions=["sp.iv", "sp.ivreg"],
        )
    if abs(float(iv.get("kappa", 1.0)) - 1.0) > 1e-12:
        raise MethodIncompatibility(
            f"{what} is defined here for 2SLS; this fit is a k-class "
            f"estimator with kappa = {float(iv['kappa']):.6g} (LIML / Fuller).",
            recovery_hint="Refit with method='2sls'.",
            diagnostics={"kappa": float(iv["kappa"])},
            alternative_functions=["sp.iv"],
        )
    if iv.get("weighted"):
        raise MethodIncompatibility(
            f"{what} is not implemented for weighted IV fits.",
            recovery_hint="Refit without weights=.",
        )
    absorbed = bool(mi.get("absorb")) or "fe_codes" in iv
    if absorbed and not allow_absorb:
        raise MethodIncompatibility(
            f"{what} is not defined here for fits with absorbed fixed "
            "effects: the stored design is the within-transformed one.",
            recovery_hint="Put the fixed effects in the formula as dummies "
            "(C(id)) if the test is needed.",
            diagnostics={"absorb": mi.get("absorb")},
        )
    names = iv.get("instrument_names")
    if names is None:
        raise MethodIncompatibility(
            f"{what} needs the excluded-instrument names, which this fit "
            "did not record.",
            recovery_hint="Refit with sp.iv / sp.ivreg from this StatsPAI " "version.",
        )
    X = np.asarray(iv["X"], dtype=float)
    W = np.asarray(iv["W"], dtype=float)
    n_exog = int(iv["n_exog"])
    return {
        "y": np.asarray(iv["y"], dtype=float),
        "X": X,
        "W": W,
        "n_exog": n_exog,
        "exog_names": list(iv["exog_names"]),
        "endog_names": list(iv["endog_names"]),
        "instrument_names": list(names),
        "absorbed": absorbed,
    }


def _tsls(y: np.ndarray, X: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, ...]:
    """2SLS coefficients, residuals and the projected regressors."""
    Q, _ = np.linalg.qr(W)
    X_hat = Q @ (Q.T @ X)
    beta = _lstsq(X_hat, y, rcond=None)[0]
    return beta, y - X @ beta, X_hat


def _sample_column(
    value: Any, data: Optional[pd.DataFrame], result: Any, n: int, label: str
) -> np.ndarray:
    """A length-``n`` vector aligned with the estimation sample."""
    if isinstance(value, str):
        if data is None:
            raise MethodIncompatibility(
                f"{label}={value!r} is a column name, so data= is needed.",
                recovery_hint=f"Pass data=<the DataFrame of the fit>, or "
                f"{label}= as an array aligned with the estimation sample.",
            )
        if value not in data.columns:
            raise MethodIncompatibility(
                f"{label} column {value!r} is not in data.",
                diagnostics={"columns": list(map(str, data.columns))[:20]},
            )
        rows = (getattr(result, "data_info", None) or {}).get("sample_index")
        if rows is None or len(rows) != n:
            raise MethodIncompatibility(
                "The fit did not record its estimation-sample rows, so a "
                f"column of data cannot be aligned with it ({label}).",
                recovery_hint=f"Pass {label}= as an array of length {n} in "
                "estimation-sample order.",
            )
        return np.asarray(data.loc[rows, value])
    arr = np.asarray(value)
    if arr.ndim != 1 or len(arr) != n:
        raise MethodIncompatibility(
            f"{label} must have one entry per estimation-sample row ({n}); "
            f"got shape {arr.shape}.",
            recovery_hint=f"Pass a column name with data=, or an array of "
            f"length {n}.",
        )
    return arr


def _resolve_vce(
    result: Any,
    vce: Optional[str],
    cluster: Any,
    data: Optional[pd.DataFrame],
    n: int,
    what: str,
) -> Tuple[str, Optional[np.ndarray]]:
    """``('iid' | 'robust' | 'cluster', cluster codes or None)``."""
    mi = getattr(result, "model_info", None) or {}
    fit_cluster = mi.get("cluster")
    if vce is None:
        if cluster is not None or fit_cluster:
            kind = "cluster"
        elif mi.get("gmm_wmatrix") in ("robust", "unadjusted"):
            # after GMM the moment covariance of the weight matrix
            kind = "robust" if mi["gmm_wmatrix"] == "robust" else "iid"
        elif str(mi.get("robust", "nonrobust")).lower() != "nonrobust":
            kind = "robust"
        else:
            kind = "iid"
    else:
        key = str(vce).lower()
        if key in _IID:
            kind = "iid"
        elif key in _ROBUST:
            kind = "robust"
        elif key == "cluster":
            kind = "cluster"
        else:
            raise MethodIncompatibility(
                f"{what}: vce={vce!r} is not one of 'iid', 'robust', 'cluster'.",
                recovery_hint="Pass vce='iid', 'robust' or 'cluster'.",
            )
    if kind != "cluster":
        if cluster is not None:
            raise MethodIncompatibility(
                f"{what}: cluster= was given with vce={kind!r}, which does not "
                "use it.",
                recovery_hint="Drop cluster=, or pass vce='cluster'.",
            )
        return kind, None
    source = cluster if cluster is not None else fit_cluster
    if source is None:
        raise MethodIncompatibility(
            f"{what}: vce='cluster' needs the cluster ids.",
            recovery_hint="Pass cluster=<column name> with data=, or an array "
            "aligned with the estimation sample.",
        )
    if isinstance(source, (list, tuple)):
        if len(source) != 1:
            raise MethodIncompatibility(
                f"{what}: only one-way clustering is implemented.",
                recovery_hint="Pass a single cluster variable.",
                diagnostics={"cluster": list(source)},
            )
        source = source[0]
    ids = _sample_column(source, data, result, n, "cluster")
    if pd.isna(pd.Series(ids)).any():
        raise DataInsufficient(
            f"{what}: the cluster ids contain missing values.",
            recovery_hint="Drop or recode the rows with a missing cluster id.",
        )
    codes = pd.factorize(pd.Series(ids), sort=False)[0]
    if codes.max() < 1:
        raise DataInsufficient(
            f"{what}: clustered statistics need at least two clusters.",
            recovery_hint="Use vce='robust'.",
        )
    return kind, codes


def _moment_cov(
    W: np.ndarray, u: np.ndarray, kind: str, codes: Optional[np.ndarray]
) -> np.ndarray:
    """Covariance of the moments ``W'u`` (sum scale, no small-sample factor)."""
    if kind == "iid":
        return np.asarray(float(u @ u / len(u)) * (W.T @ W))
    scores = W * u[:, None]
    if kind == "robust":
        return np.asarray(scores.T @ scores)
    assert codes is not None
    sums = np.zeros((int(codes.max()) + 1, W.shape[1]))
    np.add.at(sums, codes, scores)
    return sums.T @ sums


def _gmm_j(y: np.ndarray, X: np.ndarray, W: np.ndarray, S: np.ndarray) -> float:
    """Hansen's J at the efficient GMM estimate for moment covariance ``S``."""
    S_inv = _pinv(S)
    XW = X.T @ W
    beta = np.linalg.solve(XW @ S_inv @ XW.T, XW @ S_inv @ (W.T @ y))
    g = W.T @ (y - X @ beta)
    return float(g @ S_inv @ g)


def _as_name_list(value: Any, label: str) -> List[str]:
    names = [value] if isinstance(value, str) else list(value or [])
    if not names or not all(isinstance(v, str) for v in names):
        raise MethodIncompatibility(
            f"{label} must be a variable name or a non-empty list of names.",
            recovery_hint=f"For example {label}=['z3'].",
        )
    if len(set(names)) != len(names):
        raise MethodIncompatibility(
            f"{label} lists a variable twice: {names}.",
            recovery_hint="List each instrument once.",
        )
    return names


def _vce_label(kind: str) -> str:
    return {
        "iid": "i.i.d. (Sargan)",
        "robust": "heteroskedasticity-robust (Hansen J)",
        "cluster": "cluster-robust (Hansen J)",
    }[kind]


# ----------------------------------------------------------------------
#  C statistic (difference-in-Sargan / difference-in-Hansen)
# ----------------------------------------------------------------------


@records_call("c_statistic")
def c_statistic(
    result: Any,
    orthog: Union[str, Sequence[str]],
    *,
    vce: Optional[str] = None,
    cluster: Any = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> CStatisticResult:
    """C statistic for the orthogonality of a subset of instruments.

    The difference between the over-identification statistic of the fitted
    2SLS model and that of the same model with the suspect instruments
    removed (excluded instruments) or treated as endogenous (included
    exogenous regressors). Following Hayashi's construction, both J
    statistics use the moment covariance ``S`` of the full model -- the
    reduced model uses the submatrix of ``S`` -- so ``C >= 0``. Under i.i.d.
    errors ``S = sigma^2 W'W`` with ``sigma^2`` from the full 2SLS residuals
    and C is a difference of Sargan statistics; under ``vce='robust'`` /
    ``'cluster'`` it is a difference of Hansen J statistics evaluated at the
    efficient two-step GMM estimates. This is ``ivreg2 ..., orthog()``.

    Parameters
    ----------
    result : EconometricResults
        A 2SLS fit from ``sp.iv`` / ``sp.ivreg`` (``method='2sls'``).
    orthog : str or list of str
        Instruments whose orthogonality is tested: excluded instruments
        and / or included exogenous regressors (not the constant).
    vce : {'iid', 'robust', 'cluster'}, optional
        Moment covariance. Default: the fit's own (``cluster`` if the fit
        was clustered, ``robust`` if it used a robust covariance, else
        ``iid``).
    cluster : str or array-like, optional
        Cluster ids: a column of ``data`` or an array aligned with the
        estimation sample. Defaults to the fit's cluster variable read
        from ``data``.
    data : DataFrame, optional
        The data of the fit, needed only to read ``cluster`` by name.
    alpha : float, default 0.05
        Level used for the ``reject`` flag.

    Returns
    -------
    CStatisticResult
        ``statistic`` (C), ``df`` (number of instruments tested),
        ``pvalue``, ``reject``, ``j_full`` / ``j_full_df`` /
        ``j_full_pvalue`` (the fitted model's Sargan or Hansen J),
        ``j_reduced`` / ``j_reduced_df`` / ``j_reduced_pvalue`` (the model
        without the suspect instruments), ``tested``, ``vce``.

    Raises
    ------
    MethodIncompatibility
        A name in ``orthog`` is not an instrument of the fit, or the fit
        is not 2SLS.
    IdentificationFailure
        Without the tested instruments the equation is not identified.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> z = rng.normal(size=(n, 3))
    >>> u = rng.normal(size=n)
    >>> d = z @ np.array([1.0, 0.6, 0.4]) + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.c_statistic(fit, "z3")
    >>> out["df"]
    1
    >>> bool(abs(out["statistic"]
    ...          - (out["j_full"] - out["j_reduced"])) < 1e-10)
    True

    References
    ----------
    Hansen, L.P. (1982). [@hansen1982large]

    Baum, C.F., Schaffer, M.E. and Stillman, S. (2003). [@baum2003instrumental]

    Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]
    """
    what = "sp.c_statistic"
    des = _design(result, what, allow_absorb=True)
    tested = _as_name_list(orthog, "orthog")
    w_names = des["exog_names"] + des["instrument_names"]
    W, X, y = des["W"], des["X"], des["y"]
    const = [j for j in range(des["n_exog"]) if np.ptp(W[:, j]) == 0.0]
    allowed = [nm for j, nm in enumerate(w_names) if j not in const]
    bad = [nm for nm in tested if nm not in allowed]
    if bad:
        raise MethodIncompatibility(
            f"{what}: {bad} are not instruments of this fit (excluded "
            "instruments or non-constant included exogenous regressors).",
            recovery_hint=f"Choose from {allowed}.",
            diagnostics={"not_instruments": bad, "instruments": allowed},
        )
    drop = [w_names.index(nm) for nm in tested]
    keep = [j for j in range(W.shape[1]) if j not in drop]
    if len(keep) < X.shape[1]:
        raise IdentificationFailure(
            f"{what}: without {tested} the equation has {len(keep)} "
            f"instruments for {X.shape[1]} regressors and is not identified.",
            recovery_hint="Test fewer instruments at a time.",
            diagnostics={"n_instruments_left": len(keep), "n_regressors": X.shape[1]},
        )
    _, u, _ = _tsls(y, X, W)
    kind, codes = _resolve_vce(result, vce, cluster, data, len(y), what)
    S = _moment_cov(W, u, kind, codes)
    size = np.sqrt(((W * u[:, None]) ** 2).sum(axis=0))
    if is_singular(S, size):
        # no efficient weight; ivreg2 leaves J and C missing as well
        warnings.warn(
            f"{what} is not reported: the covariance of the {S.shape[0]} moments "
            "is singular, typically because there are fewer clusters than "
            "instruments.",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
        j_full = j_red = float("nan")
    else:
        j_full = _gmm_j(y, X, W, S)
        j_red = _gmm_j(y, X, W[:, keep], S[np.ix_(keep, keep)])
    df_full = W.shape[1] - X.shape[1]
    df_red = len(keep) - X.shape[1]
    stat = j_full - j_red
    df = len(tested)
    pval = float(stats.chi2.sf(stat, df))
    return CStatisticResult(
        {
            "test": "C statistic (exogeneity/orthogonality of suspect instruments)",
            "H0": f"{tested} are valid (orthogonal) instruments",
            "statistic": float(stat),
            "df": int(df),
            "pvalue": pval,
            "reject": bool(pval < alpha),
            "j_full": float(j_full),
            "j_full_df": int(df_full),
            "j_full_pvalue": float(stats.chi2.sf(j_full, df_full)),
            "j_reduced": float(j_red),
            "j_reduced_df": int(df_red),
            "j_reduced_pvalue": (
                float(stats.chi2.sf(j_red, df_red)) if df_red > 0 else float("nan")
            ),
            "tested": tested,
            "vce": _vce_label(kind),
            "nobs": int(len(y)),
        }
    )


# ----------------------------------------------------------------------
#  Redundancy of excluded instruments
# ----------------------------------------------------------------------


def _residualize(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if B.shape[1] == 0:
        return A
    out: np.ndarray = A - B @ _lstsq(B, A, rcond=None)[0]
    return out


@records_call("iv_redundancy")
def iv_redundancy(
    result: Any,
    instruments: Union[str, Sequence[str]],
    *,
    vce: Optional[str] = None,
    cluster: Any = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> IVRedundancyResult:
    """LM test that a subset of excluded instruments is redundant.

    Instruments ``Z_B`` are redundant, given the other instruments, when
    their coefficients in the first-stage regressions of all endogenous
    regressors are zero. With the included exogenous regressors and the
    other excluded instruments partialled out of the endogenous regressors
    (``X``) and of ``Z_B``, the LM statistic tests ``rank(X'Z_B) = 0``: it
    is ``n`` times the sum of squared canonical correlations under i.i.d.
    errors (Anderson) and the rank-zero Kleibergen-Paap rk LM statistic
    under ``vce='robust'`` / ``'cluster'``, chi-squared with
    ``n_endog * n_tested`` degrees of freedom. This is
    ``ivreg2 ..., redundant()``.

    Parameters
    ----------
    result : EconometricResults
        A 2SLS fit from ``sp.iv`` / ``sp.ivreg`` (``method='2sls'``).
    instruments : str or list of str
        Excluded instruments tested for redundancy.
    vce : {'iid', 'robust', 'cluster'}, optional
        Default: the fit's own covariance type.
    cluster : str or array-like, optional
        Cluster ids (column of ``data`` or array aligned with the sample).
    data : DataFrame, optional
        The data of the fit, needed only to read ``cluster`` by name.
    alpha : float, default 0.05
        Level used for the ``reject`` flag.

    Returns
    -------
    IVRedundancyResult
        ``statistic`` (LM), ``df``, ``pvalue``, ``reject`` (rejecting
        means the instruments are *not* redundant), ``tested``, ``vce``.

    Raises
    ------
    MethodIncompatibility
        A name is not an excluded instrument of the fit.
    IdentificationFailure
        The tested instruments are collinear given the other instruments.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 500
    >>> z = rng.normal(size=(n, 3))
    >>> u = rng.normal(size=n)
    >>> d = z[:, 0] + 0.5 * u + rng.normal(size=n)  # z2, z3 irrelevant
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.iv_redundancy(fit, ["z2", "z3"])
    >>> out["df"]
    2

    References
    ----------
    Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]

    Kleibergen, F. and Paap, R. (2006). [@kleibergen2006generalized]

    Breusch, T., Qian, H., Schmidt, P. and Wyhowski, D. (1999).
    [@breusch1999redundancy]
    """
    from .weak_identification import _reduced_form_cov

    what = "sp.iv_redundancy"
    des = _design(result, what, allow_absorb=True)
    tested = _as_name_list(instruments, "instruments")
    excl = des["instrument_names"]
    bad = [nm for nm in tested if nm not in excl]
    if bad:
        raise MethodIncompatibility(
            f"{what}: {bad} are not excluded instruments of this fit "
            "(ivreg2's redundant() takes excluded instruments only).",
            recovery_hint=f"Choose from {excl}.",
            diagnostics={"not_excluded_instruments": bad, "excluded": excl},
        )
    W, X = des["W"], des["X"]
    n_exog = des["n_exog"]
    cols = [n_exog + excl.index(nm) for nm in tested]
    other = W[:, [j for j in range(W.shape[1]) if j not in cols]]
    n = W.shape[0]
    D = _residualize(X[:, n_exog:], other)
    Zb = _residualize(W[:, cols], other)
    sing = np.linalg.svd(Zb, compute_uv=False)
    scale = max(float(np.linalg.svd(W[:, cols], compute_uv=False).max()), 1.0)
    if sing.min() <= 1e-10 * scale:
        raise IdentificationFailure(
            f"{what}: {tested} are collinear given the other instruments.",
            recovery_hint="Drop the collinear instruments from the list.",
            diagnostics={"singular_values": sing.tolist()},
        )
    kind, codes = _resolve_vce(result, vce, cluster, data, n, what)
    k, p = Zb.shape[1], D.shape[1]
    ZZ_inv = np.linalg.inv(Zb.T @ Zb)
    Pi = ZZ_inv @ (Zb.T @ D)
    cov = _reduced_form_cov(
        Zb,
        D,
        ZZ_inv,
        {"iid": "nonrobust", "robust": "robust", "cluster": "cluster"}[kind],
        codes,
        n=n,
        k=k,
        p=p,
        denom=n,
        ssc=1.0,
        cluster_ssc=False,
    )
    vec = Pi.flatten(order="F")
    # vec lies in the range of cov: a singular one (fewer clusters than p k)
    # gives the same value on any maximal set, and ivreg2 keeps df = p k.
    stat = wald_or_drop(vec, cov, "", warn=False).statistic
    df = p * k
    pval = float(stats.chi2.sf(stat, df))
    return IVRedundancyResult(
        {
            "test": "IV redundancy test (LM test of redundancy of specified "
            "instruments)",
            "H0": f"{tested} are redundant given the other instruments",
            "statistic": stat,
            "df": int(df),
            "pvalue": pval,
            "reject": bool(pval < alpha),
            "tested": tested,
            "vce": {
                "iid": "i.i.d. (Anderson canonical-correlation LM)",
                "robust": "heteroskedasticity-robust (Kleibergen-Paap rk LM)",
                "cluster": "cluster-robust (Kleibergen-Paap rk LM)",
            }[kind],
            "nobs": int(n),
        }
    )
