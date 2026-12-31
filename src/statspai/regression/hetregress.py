"""Heteroskedastic linear and probit regression.

``sp.hetregress`` is Stata's ``hetregress``: the linear model
``y = x'b + e`` with ``Var(e | z) = exp(z'g)`` (the ``lnsigma2`` equation,
with a constant), fitted by maximum likelihood or by Harvey's two-step
GLS. ``sp.hetprobit`` is Stata's ``hetprobit``: ``Pr(y = 1) =
Phi(x'b / exp(z'g))`` with no constant in the ``lnsigma`` equation.

Both report the test of homoskedasticity Stata prints under the table
(likelihood ratio after ML, Wald after the two-step or a robust fit) in
``model_info['het_test']``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_formula_first
from .._deferred import stats
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop, wald_or_nan
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["hetregress", "hetprobit"]

# -E[ln chi2(1)] = -(digamma(1/2) + ln 2) = 1.27036...: the bias of ln(e^2)
# as an estimate of ln sigma^2 under normality, which Harvey's two-step adds
# back, and Var[ln chi2(1)] = trigamma(1/2) = pi^2/2 = 4.93480... Stata's
# hetregress, twostep uses the four-decimal values; so do we, which keeps
# the constant of the variance equation equal to Stata's (the exact value
# moves it by 4e-5).
_LN_CHI2_BIAS = 1.2704
_LN_CHI2_VAR = 4.9348


def _as_list(v: Union[str, Sequence[str], None], what: str, fn: str) -> List[str]:
    if v is None:
        raise MethodIncompatibility(
            f"{fn}: {what}= is required.",
            recovery_hint=f"Pass {what}=['z1', 'z2'] (Stata's het(varlist)).",
        )
    out = [v] if isinstance(v, str) else [str(c) for c in v]
    if not out:
        raise MethodIncompatibility(
            f"{fn}: {what}= names no variable.",
            recovery_hint=f"Pass at least one variable in {what}=.",
        )
    return out


def _prepare(
    fn: str,
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[Sequence[str]],
    het: Union[str, Sequence[str], None],
    formula: Optional[str],
    cluster: Optional[str],
    noconstant: bool = False,
) -> Tuple[pd.DataFrame, str, List[str], List[str], bool]:
    """``(frame, y, x names, het names, constant)``: ``constant`` is False
    with ``noconstant=True`` or a formula that removes the intercept
    (``y ~ 0 + x`` / ``y ~ x - 1``)."""
    constant = not bool(noconstant)
    if data is None:
        raise MethodIncompatibility(
            f"{fn}: data= is required.", recovery_hint="Pass data=<DataFrame>."
        )
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                f"{fn}: pass formula= or y= / x=, not both.",
                recovery_hint="Drop y= and x= when using a formula.",
            )
        from ..core.utils import create_design_matrices

        # formula_to_columns, keeping whether the formula has an intercept
        y_df, X_df = create_design_matrices(formula, data)
        data = data.loc[X_df.index].copy()
        y = str(y_df.columns[0])
        data[y] = np.asarray(y_df.iloc[:, 0], dtype=float)
        x = [str(c) for c in X_df.columns if c != "Intercept"]
        for col in x:
            data[col] = np.asarray(X_df[col], dtype=float)
        constant = constant and "Intercept" in X_df.columns
    if y is None or x is None:
        raise MethodIncompatibility(
            f"{fn}: the outcome and the regressors are needed.",
            recovery_hint="Pass y= and x=, or formula='y ~ x1 + x2'.",
        )
    x_names = [x] if isinstance(x, str) else list(x)
    z_names = _as_list(het, "het", fn)
    needed = [y] + x_names + z_names + ([cluster] if cluster else [])
    missing = [c for c in dict.fromkeys(needed) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{fn}: column(s) {missing} are not in data.",
            recovery_hint="Check the variable names.",
        )
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, x_names + z_names, function=fn)
    df = data.dropna(subset=list(dict.fromkeys(needed)))
    if len(df) <= len(x_names) + len(z_names) + 2:
        raise DataInsufficient(
            f"{fn}: {len(df)} complete observation(s) cannot identify "
            f"{len(x_names) + len(z_names) + 2} parameters.",
            recovery_hint="Use more data or fewer regressors.",
        )
    if not constant and not x_names:
        raise MethodIncompatibility(
            f"{fn}: without a constant the model needs at least one regressor.",
            recovery_hint="Add a regressor, or keep the constant.",
        )
    return df, str(y), x_names, z_names, constant


def _se_kind(fn: str, vce: Any, cluster: Any) -> Tuple[str, Optional[str]]:
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function=fn, supported=("nonrobust", "robust", "cluster")
    )
    return req.kind, req.cluster


def _vcov(
    H: np.ndarray, scores: np.ndarray, kind: str, clusters: Optional[np.ndarray]
) -> np.ndarray:
    from ..core._vcov import ml_vcov
    from ._optim_helpers import inverse_information

    return np.asarray(
        ml_vcov(inverse_information(H), scores, kind=kind, clusters=clusters)
    )


def _wald(
    theta: np.ndarray, V: np.ndarray, idx: Sequence[int], what: Optional[str] = None
) -> Tuple[float, int]:
    """Wald test of ``theta[idx] = 0`` when the covariance may be singular.

    Stata leaves the model test of the header blank and tests the variance
    equation (``what``) with ``test``, which drops restrictions.
    """
    idx = list(idx)
    if not idx:
        return float("nan"), 0
    block = V[np.ix_(idx, idx)]
    if what is None:
        return wald_or_nan(theta[idx], block), len(idx)
    stat, df, _ = wald_or_drop(theta[idx], block, what)
    return stat, df


def _result(
    names: List[str],
    theta: np.ndarray,
    V: np.ndarray,
    model_info: Dict[str, Any],
    n: int,
    y: str,
    ll: Optional[float],
    alpha: float,
) -> EconometricResults:
    from ._optim_helpers import se_from_vcov

    k = len(theta)
    diagnostics: Dict[str, Any] = {}
    if ll is not None:
        diagnostics = {
            "log_likelihood": float(ll),
            "aic": -2.0 * ll + 2.0 * k,
            "bic": -2.0 * ll + np.log(n) * k,
        }
    model_info["alpha"] = alpha
    return EconometricResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se_from_vcov(V), index=names),
        model_info=model_info,
        data_info={
            "n_obs": n,
            "nobs": n,
            "dep_var": y,
            "dependent_var": y,
            "df_resid": n - k,
            "inference": "z",
            "var_cov": V,
            "var_names": list(names),
        },
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# hetregress
# ---------------------------------------------------------------------------


@records_call("hetregress")
@accepts_formula_first()
def hetregress(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    het: Union[str, Sequence[str], None] = None,
    method: str = "ml",
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
    noconstant: bool = False,
) -> EconometricResults:
    """Heteroskedastic linear regression (Stata ``hetregress``).

    ``y = x'b + e`` with ``e ~ N(0, sigma_i^2)`` and
    ``ln sigma_i^2 = z_i'g`` (``z`` includes a constant), estimated by
    maximum likelihood or by Harvey's two-step GLS.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    x : list of str
        Regressors of the mean (a constant is added).
    het : str or list of str
        Variables of the variance function (Stata ``het(varlist)``; a
        constant is added).
    method : {'ml', 'twostep'}, default 'ml'
        ``'ml'`` maximum likelihood (Stata's default); ``'twostep'``
        Harvey's two-step GLS (Stata ``twostep``): OLS residuals,
        ``ln e^2`` regressed on ``z`` with the constant raised by
        1.2704, then weighted least squares.
    vce : {None, 'oim', 'robust', 'cluster'}, optional
        Observed information (default), sandwich, or cluster sandwich;
        ML only.
    cluster : str, optional
        Cluster variable (implies ``vce='cluster'``).
    alpha : float, default 0.05
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``. A formula that
        removes the intercept (``"y ~ 0 + x1 + x2"`` or ``"y ~ x1 - 1"``)
        fits the mean without a constant, as ``noconstant=True``.
    noconstant : bool, default False
        Leave the constant out of the mean equation (Stata's
        ``noconstant``). The variance equation keeps its constant. The
        Wald test in ``model_info['wald']`` then covers every mean
        coefficient.

    Returns
    -------
    EconometricResults
        Mean coefficients (``x1``, ..., ``Intercept``) followed by the
        variance equation (``lnsigma2:z1``, ..., ``lnsigma2:Intercept``).
        ``model_info['het_test']`` is the test of ``g = 0`` (slopes of
        the variance equation) Stata prints: LR after ML with the
        default covariance, Wald otherwise; after ML
        ``model_info['het_test_wald']`` is the Wald form with any
        covariance (Stata's ``waldhet``). ``model_info['wald']`` is
        the Wald test of the mean slopes. ``predict(data, what=)``:
        ``'xb'`` (default) or ``'sigma'`` (Stata's ``predict, sigma``).

    Notes
    -----
    The two-step covariance follows Stata: ``s^2 (X'WX)^{-1}`` for the
    mean, with ``W = diag(exp(-z'g))`` and ``s^2`` the weighted residual
    variance ``sum w r^2 / (N - k)``, and ``4.9348 (Z'Z)^{-1}``
    (``trigamma(1/2) = pi^2/2``) for the variance equation, the two blocks
    uncorrelated. The constant correction is Stata's ``1.2704``
    (``-E[ln chi2(1)] = 1.270363``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(size=n)})
    >>> sd = np.exp(0.5 * (0.2 + 1.5 * df["z"]))
    >>> df["y"] = 1 + 0.5 * df["x"] + sd * rng.normal(size=n)
    >>> fit = sp.hetregress("y ~ x", data=df, het=["z"])
    >>> list(fit.params.index)
    ['x', 'Intercept', 'lnsigma2:z', 'lnsigma2:Intercept']
    """
    fn = "hetregress"
    if method not in ("ml", "twostep"):
        raise MethodIncompatibility(
            f"hetregress: method={method!r} is not 'ml' or 'twostep'.",
            recovery_hint="Use method='ml' (default) or method='twostep'.",
        )
    kind, cluster = _se_kind(fn, vce, cluster)
    if method == "twostep" and kind != "nonrobust":
        raise MethodIncompatibility(
            "hetregress: method='twostep' has the conventional covariance "
            "only (as Stata's twostep).",
            recovery_hint="Use method='ml' for robust or cluster standard errors.",
        )
    df, yname, x_names, z_names, constant = _prepare(
        fn, data, y, x, het, formula, cluster, noconstant
    )
    n = len(df)
    Y = df[yname].to_numpy(dtype=float)
    X = df[x_names].to_numpy(dtype=float)
    if constant:
        X = np.column_stack([X, np.ones(n)])
    Z = np.column_stack([df[z_names].to_numpy(dtype=float), np.ones(n)])
    kx, kz = X.shape[1], Z.shape[1]
    # the mean slopes the Wald test covers: all of them without a constant
    n_slopes = kx - 1 if constant else kx
    names = (
        x_names
        + ([INTERCEPT] if constant else [])
        + [f"lnsigma2:{c}" for c in z_names]
        + [f"lnsigma2:{INTERCEPT}"]
    )
    for M, what in ((X, "x"), (Z, "het")):
        if _matrix_rank(M) < M.shape[1]:
            raise MethodIncompatibility(
                f"hetregress: the {what}= variables are collinear (with "
                "each other or the constant).",
                recovery_hint="Drop the redundant variable.",
            )

    b_ols = _lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b_ols
    if np.any(e == 0):
        raise MethodIncompatibility(
            "hetregress: an OLS residual is exactly zero, so ln(e^2) is not "
            "defined for the variance equation.",
            recovery_hint="Use method='ml'.",
        )
    g2 = _lstsq(Z, np.log(e * e), rcond=None)[0]
    g2[-1] += _LN_CHI2_BIAS

    if method == "twostep":
        w = np.exp(-(Z @ g2))
        XtWX = X.T @ (X * w[:, None])
        b2 = np.linalg.solve(XtWX, X.T @ (w * Y))
        r2 = Y - X @ b2
        s2 = float(np.sum(w * r2 * r2)) / (n - kx)
        V = np.zeros((kx + kz, kx + kz))
        V[:kx, :kx] = s2 * np.linalg.inv(XtWX)
        V[kx:, kx:] = _LN_CHI2_VAR * np.linalg.inv(Z.T @ Z)
        theta = np.r_[b2, g2]
        het_stat, het_df = _wald(theta, V, range(kx, kx + kz - 1))
        wald, wald_df = _wald(theta, V, range(n_slopes))
        info: Dict[str, Any] = {
            "model_type": "Heteroskedastic linear regression",
            "method": "twostep",
            "het_test": {
                "type": "Wald",
                "chi2": het_stat,
                "df": het_df,
                "p_value": float(stats.chi2.sf(het_stat, het_df)),
            },
            "wald": {
                "chi2": wald,
                "df": wald_df,
                "p_value": float(stats.chi2.sf(wald, wald_df)),
            },
            "vce": "conventional",
            "noconstant": not constant,
        }
        res = _result(names, theta, V, info, n, yname, None, alpha)
        _bind_hetregress(res, x_names, z_names, constant)
        return res

    from ._optim_helpers import ml_fit, warn_not_converged

    s = float(np.std(Y)) or 1.0
    Ys = Y / s

    def obs_loglik(t: np.ndarray) -> np.ndarray:
        lns2 = Z @ t[kx:]
        r = Ys - X @ t[:kx]
        return np.asarray(-0.5 * (np.log(2.0 * np.pi) + lns2 + r * r * np.exp(-lns2)))

    start = np.r_[b_ols / s, g2 - np.r_[np.zeros(kz - 1), 2.0 * np.log(s)]]
    t_std, scores, H, converged, gnorm, n_iter = ml_fit(obs_loglik, start)
    if not converged:
        warn_not_converged(fn, gnorm)
    # back to the units of y: b = s b*, g_cons = g*_cons + 2 ln s
    T = np.ones(kx + kz)
    T[:kx] = s
    theta = t_std * T
    theta[-1] += 2.0 * np.log(s)
    ll = float(np.sum(obs_loglik(t_std))) - n * np.log(s)
    cl = df[cluster].to_numpy() if cluster else None
    V = _vcov(H, scores, kind, cl) * np.outer(T, T)

    # homoskedastic ML (OLS with sigma^2 = RSS / n) for the LR test
    rss = float(e @ e)
    ll0 = -0.5 * n * (np.log(2.0 * np.pi) + np.log(rss / n) + 1.0)
    wald, wald_df = _wald(theta, V, range(n_slopes))
    hw, hdf = _wald(
        theta,
        V,
        range(kx, kx + kz - 1),
        "sp.hetregress: the test of the variance equation",
    )
    het_wald = {
        "type": "Wald",
        "chi2": hw,
        "df": hdf,
        "p_value": float(stats.chi2.sf(hw, hdf)),
    }
    het_test: Dict[str, Any] = het_wald
    if kind == "nonrobust":
        lr = 2.0 * (ll - ll0)
        het_test = {
            "type": "LR",
            "chi2": lr,
            "df": kz - 1,
            "p_value": float(stats.chi2.sf(lr, kz - 1)),
        }
    info = {
        "model_type": "Heteroskedastic linear regression",
        "method": "ml",
        "converged": converged,
        "gradient_norm": gnorm,
        "n_iter": n_iter,
        "het_test": het_test,
        "het_test_wald": het_wald,
        "ll_homoskedastic": ll0,
        "wald": {
            "chi2": wald,
            "df": wald_df,
            "p_value": float(stats.chi2.sf(wald, wald_df)),
        },
        "vce": kind if cluster is None else f"cluster({cluster})",
        "noconstant": not constant,
    }
    res = _result(names, theta, V, info, n, yname, ll, alpha)
    _bind_hetregress(res, x_names, z_names, constant)
    return res


def _bind_hetregress(
    res: EconometricResults,
    x_names: List[str],
    z_names: List[str],
    constant: bool = True,
) -> None:
    from ._ldv_predict import bind_predict

    bind_predict(
        res,
        {
            "xb": x_names + ([INTERCEPT] if constant else []),
            "lnsigma2": [f"lnsigma2:{c}={c}" for c in z_names]
            + [f"lnsigma2:{INTERCEPT}={INTERCEPT}"],
        },
        {
            "xb": lambda idx: idx["xb"],
            "sigma": lambda idx: np.exp(0.5 * idx["lnsigma2"]),
        },
        "xb",
        "hetregress",
    )


# ---------------------------------------------------------------------------
# hetprobit
# ---------------------------------------------------------------------------


@records_call("hetprobit")
@accepts_formula_first()
def hetprobit(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    het: Union[str, Sequence[str], None] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
    noconstant: bool = False,
) -> EconometricResults:
    """Heteroskedastic probit (Stata ``hetprobit``).

    ``Pr(y = 1 | x, z) = Phi(x'b / exp(z'g))``; the variance equation has
    no constant (it is not identified separately from the scale of
    ``b``).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Binary outcome (nonzero counts as 1, as in Stata).
    x : list of str
        Regressors of the index (a constant is added).
    het : str or list of str
        Variables of ``ln sigma`` (Stata ``het(varlist)``; no constant).
    vce : {None, 'oim', 'robust', 'cluster'}, optional
    cluster : str, optional
    alpha : float, default 0.05
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``. A formula that
        removes the intercept (``"y ~ 0 + x"`` / ``"y ~ x - 1"``) fits the
        index without a constant, as ``noconstant=True``.
    noconstant : bool, default False
        Leave the constant out of the index (Stata's ``noconstant``).

    Returns
    -------
    EconometricResults
        Index coefficients then ``lnsigma:z1``, ...;
        ``model_info['het_test']`` is the LR test of ``g = 0`` against the
        probit (Wald with a robust or cluster covariance), as Stata prints
        under the table; ``model_info['het_test_wald']`` its Wald form
        (Stata's ``waldhet``); ``model_info['ll_probit']`` the probit
        log-likelihood. ``predict(data, what=)``: ``'pr'`` (default),
        ``'xb'`` or ``'sigma'``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 1500
    >>> df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(size=n)})
    >>> e = np.exp(0.8 * df["z"]) * rng.normal(size=n)
    >>> df["y"] = (0.3 + df["x"] + e > 0).astype(int)
    >>> fit = sp.hetprobit("y ~ x", data=df, het="z")
    >>> list(fit.params.index)
    ['x', 'Intercept', 'lnsigma:z']
    """
    fn = "hetprobit"
    kind, cluster = _se_kind(fn, vce, cluster)
    df, yname, x_names, z_names, constant = _prepare(
        fn, data, y, x, het, formula, cluster, noconstant
    )
    n = len(df)
    Y = (df[yname].to_numpy(dtype=float) != 0).astype(float)
    if Y.min() == Y.max():
        raise DataInsufficient(
            "hetprobit: the outcome does not vary.",
            recovery_hint="The outcome needs both zeros and ones.",
        )
    # a dependent column left the search at arbitrary values
    from ..core._collinear import drop_collinear, drop_collinear_names

    if constant:
        x_names, omitted = drop_collinear_names(df, x_names, "hetprobit", stacklevel=5)
    else:
        _, x_names, omitted, _ = drop_collinear(
            df[x_names].to_numpy(dtype=float), x_names, "hetprobit", stacklevel=5
        )
    z_names, z_omitted = drop_collinear_names(
        df, z_names, "hetprobit (het equation)", stacklevel=5
    )
    omitted = omitted + [
        {**o, "variable": f"lnsigma:{o['variable']}"} for o in z_omitted
    ]
    if not z_names:
        raise MethodIncompatibility(
            "hetprobit: every het= variable is constant or collinear.",
            recovery_hint="Name a variable that varies, or fit sp.probit.",
        )
    X = df[x_names].to_numpy(dtype=float)
    if constant:
        X = np.column_stack([X, np.ones(n)])
    Z = df[z_names].to_numpy(dtype=float)
    kx, kz = X.shape[1], Z.shape[1]
    n_slopes = kx - 1 if constant else kx
    names = (
        x_names + ([INTERCEPT] if constant else []) + [f"lnsigma:{c}" for c in z_names]
    )
    q = 2.0 * Y - 1.0

    def probit_ll(b: np.ndarray) -> np.ndarray:
        return np.asarray(special.log_ndtr(q * (X @ b)))

    def obs_loglik(t: np.ndarray) -> np.ndarray:
        return np.asarray(special.log_ndtr(q * (X @ t[:kx]) * np.exp(-(Z @ t[kx:]))))

    from ._optim_helpers import ml_fit, warn_not_converged

    b0, _, _, ok0, _, _ = ml_fit(probit_ll, np.zeros(kx))
    ll0 = float(np.sum(probit_ll(b0)))
    t_hat, scores, H, converged, gnorm, n_iter = ml_fit(
        obs_loglik, np.r_[b0, np.zeros(kz)]
    )
    if not converged:
        warn_not_converged(fn, gnorm)
    ll = float(np.sum(obs_loglik(t_hat)))
    cl = df[cluster].to_numpy() if cluster else None
    V = _vcov(H, scores, kind, cl)
    wald, wald_df = _wald(t_hat, V, range(n_slopes))
    hw, hdf = _wald(
        t_hat, V, range(kx, kx + kz), "sp.hetprobit: the test of the variance equation"
    )
    het_wald = {
        "type": "Wald",
        "chi2": hw,
        "df": hdf,
        "p_value": float(stats.chi2.sf(hw, hdf)),
    }
    het_test: Dict[str, Any] = het_wald
    if kind == "nonrobust":
        lr = 2.0 * (ll - ll0)
        het_test = {
            "type": "LR",
            "chi2": lr,
            "df": kz,
            "p_value": float(stats.chi2.sf(lr, kz)),
        }
    if not ok0:
        warnings.warn(
            "hetprobit: the homoskedastic probit used for the LR test did "
            "not converge; model_info['het_test'] is unreliable.",
            stacklevel=2,
        )
    info = {
        "model_type": "Heteroskedastic probit",
        "method": "ml",
        "converged": converged,
        "gradient_norm": gnorm,
        "n_iter": n_iter,
        "het_test": het_test,
        "het_test_wald": het_wald,
        "ll_probit": ll0,
        "wald": {
            "chi2": wald,
            "df": wald_df,
            "p_value": float(stats.chi2.sf(wald, wald_df)),
        },
        "vce": kind if cluster is None else f"cluster({cluster})",
        "noconstant": not constant,
    }
    if omitted:
        info["omitted"] = omitted
    res = _result(names, t_hat, V, info, n, yname, ll, alpha)
    from ._ldv_predict import bind_predict

    bind_predict(
        res,
        {
            "xb": x_names + ([INTERCEPT] if constant else []),
            "lnsigma": [f"lnsigma:{c}={c}" for c in z_names],
        },
        {
            "pr": lambda idx: special.ndtr(idx["xb"] * np.exp(-idx["lnsigma"])),
            "xb": lambda idx: idx["xb"],
            "sigma": lambda idx: np.exp(idx["lnsigma"]),
        },
        "pr",
        "hetprobit",
    )
    return res
