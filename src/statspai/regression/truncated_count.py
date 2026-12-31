"""Truncated Poisson and negative binomial regression.

``sp.tpoisson`` and ``sp.tnbreg`` are Stata's ``tpoisson`` / ``tnbreg``: a
count observed only when it lies above ``ll`` (and, optionally, below
``ul``), most often the zero-truncated case ``ll = 0`` (the number of
visits among visitors). Observation ``i`` contributes
``ln f(y_i) - ln Pr(ll < Y <= ul - 1)``, with ``f`` the Poisson, NB2 or NB1
probability function and mean ``mu_i = exp(x_i'b)``. NB1 (variance
``mu (1 + delta)``, Stata's ``dispersion(constant)``) is NB2 with an
``alpha_i = delta / mu_i`` of its own in every row, which is how the code
below writes it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_formula_first
from .._deferred import stats
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["tpoisson", "tnbreg"]


def _log_pmf(j: Any, xb: np.ndarray, lnalpha: Optional[Any]) -> np.ndarray:
    """``ln Pr(Y = j)`` for Poisson (``lnalpha`` None) or NB2 (``lnalpha`` a
    scalar, or one value per row for NB1); complex-safe."""
    j = np.asarray(j, dtype=float)
    mu = np.exp(xb)
    if lnalpha is None:
        return np.asarray(-mu + j * xb - special.gammaln(j + 1.0))
    a = np.exp(lnalpha)
    m = 1.0 / a
    return np.asarray(
        special.loggamma(j + m)
        - special.loggamma(m)
        - special.gammaln(j + 1.0)
        - m * np.log1p(a * mu)
        + j * (lnalpha + xb - np.log1p(a * mu))
    )


def _log_inside(
    xb: np.ndarray, lnalpha: Optional[Any], ll: Optional[int], ul: Optional[int]
) -> np.ndarray:
    """``ln Pr(ll < Y < ul)`` (``ll`` / ``ul`` None: unbounded)."""
    if ul is None:
        # 1 - Pr(Y <= ll)
        if ll is None:
            return np.zeros_like(xb)
        if ll == 0 and lnalpha is None:
            # ln(1 - exp(-mu)) accurately for small mu
            return np.asarray(np.log(-np.expm1(-np.exp(xb))))
        if ll == 0 and lnalpha is not None:
            a = np.exp(lnalpha)
            return np.asarray(np.log(-np.expm1(-np.log1p(a * np.exp(xb)) / a)))
        cdf = sum(np.exp(_log_pmf(j, xb, lnalpha)) for j in range(ll + 1))
        return np.asarray(np.log(1.0 - cdf))
    lo = 0 if ll is None else ll + 1
    inside = sum(np.exp(_log_pmf(j, xb, lnalpha)) for j in range(lo, ul))
    return np.asarray(np.log(inside))


def _prepare(
    fn: str,
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[Sequence[str]],
    formula: Optional[str],
    cluster: Optional[str],
    ll: Optional[float],
    ul: Optional[float],
) -> Tuple[pd.DataFrame, str, List[str], Optional[int], Optional[int]]:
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
        from ..core.utils import formula_to_columns, refuse_no_intercept

        refuse_no_intercept(formula, fn)
        data, y, x = formula_to_columns(formula, data)
    if y is None or x is None:
        raise MethodIncompatibility(
            f"{fn}: the outcome and the regressors are needed.",
            recovery_hint="Pass y= and x=, or formula='y ~ x1 + x2'.",
        )

    def _int_limit(v: Optional[float], what: str) -> Optional[int]:
        if v is None:
            return None
        if float(v) != int(v) or int(v) < 0:
            raise MethodIncompatibility(
                f"{fn}: {what}={v!r} must be a non-negative integer.",
                recovery_hint=f"Pass {what}=0 for zero truncation.",
            )
        return int(v)

    lo, hi = _int_limit(ll, "ll"), _int_limit(ul, "ul")
    if lo is None and hi is None:
        raise MethodIncompatibility(
            f"{fn}: ll=None and ul=None is no truncation at all.",
            recovery_hint="Use sp.poisson / sp.nbreg for an untruncated count.",
        )
    if lo is not None and hi is not None and hi - lo < 2:
        raise MethodIncompatibility(
            f"{fn}: ll={lo} and ul={hi} leave no possible count.",
            recovery_hint="ul must exceed ll by at least 2.",
        )
    x_names = [x] if isinstance(x, str) else list(x)
    needed = [y] + x_names + ([cluster] if cluster else [])
    missing = [c for c in dict.fromkeys(needed) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{fn}: column(s) {missing} are not in data.",
            recovery_hint="Check the variable names.",
        )
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, x_names, function=fn)
    df = data.dropna(subset=list(dict.fromkeys(needed)))
    yv = df[y].to_numpy(dtype=float)
    if np.any(yv < 0) or np.any(yv != np.round(yv)):
        raise MethodIncompatibility(
            f"{fn}: the outcome {y!r} must be a non-negative integer count.",
            recovery_hint="Check the outcome variable.",
        )
    outside = np.zeros(len(df), dtype=bool)
    if lo is not None:
        outside |= yv <= lo
    if hi is not None:
        outside |= yv >= hi
    if outside.any():
        # Stata stops with "observations with y <= ll not allowed"
        raise MethodIncompatibility(
            f"{fn}: {int(outside.sum())} observation(s) of {y!r} lie outside "
            f"the truncation limits (ll={lo}, ul={hi}); a truncated sample "
            "cannot contain them.",
            recovery_hint="Drop those rows or change ll= / ul=.",
        )
    if len(df) <= len(x_names) + 2:
        raise DataInsufficient(
            f"{fn}: {len(df)} observation(s) are too few for "
            f"{len(x_names) + 1} coefficients.",
            recovery_hint="Use more data or fewer regressors.",
        )
    return df, str(y), x_names, lo, hi


def _fit(
    fn: str,
    negbin: bool,
    data: Optional[pd.DataFrame],
    y: Optional[str],
    x: Optional[Sequence[str]],
    ll: Optional[float],
    ul: Optional[float],
    vce: Any,
    cluster: Any,
    alpha: float,
    formula: Optional[str],
    constant: bool = False,
) -> EconometricResults:
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ._optim_helpers import (
        inverse_information,
        ml_fit,
        se_from_vcov,
        warn_not_converged,
    )

    req = parse_se_request(
        vce, cluster, function=fn, supported=("nonrobust", "robust", "cluster")
    )
    kind, cluster = req.kind, req.cluster
    df, yname, x_names, lo, hi = _prepare(fn, data, y, x, formula, cluster, ll, ul)
    n = len(df)
    Y = df[yname].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), df[x_names].to_numpy(dtype=float)])
    if _matrix_rank(X) < X.shape[1]:
        raise MethodIncompatibility(
            f"{fn}: the regressors are collinear (with each other or the " "constant).",
            recovery_hint="Drop the redundant regressor.",
        )
    k = X.shape[1]

    def log_alpha(last: Any, xb: np.ndarray) -> Any:
        return last - xb if constant else last

    def obs_loglik(t: np.ndarray) -> np.ndarray:
        xb = X @ t[:k]
        lna = log_alpha(t[k], xb) if negbin else None
        return np.asarray(_log_pmf(Y, xb, lna) - _log_inside(xb, lna, lo, hi))

    # start: Poisson on log(y) via least squares, then the truncated Poisson
    b0 = _lstsq(X, np.log(Y + 0.5), rcond=None)[0]

    def pois_ll(t: np.ndarray) -> np.ndarray:
        xb = X @ t
        return np.asarray(_log_pmf(Y, xb, None) - _log_inside(xb, None, lo, hi))

    tp, *_ = ml_fit(pois_ll, b0)
    ll_pois = float(np.sum(pois_ll(tp)))
    start = np.r_[tp, 0.0] if negbin else tp
    theta, scores, H, converged, gnorm, n_iter = ml_fit(obs_loglik, start)
    if not converged:
        warn_not_converged(fn, gnorm)
    loglik = float(np.sum(obs_loglik(theta)))
    cl = df[cluster].to_numpy() if cluster else None
    V = np.asarray(
        ml_vcov(
            inverse_information(H),
            scores if kind != "nonrobust" else None,
            kind=kind,
            clusters=cl,
        )
    )
    last_name = "lndelta" if constant else "lnalpha"
    names = [INTERCEPT] + x_names + ([last_name] if negbin else [])
    se = se_from_vcov(V)
    p = len(theta)

    # constant-only model for Stata's LR chi2 of the slopes
    X0 = X[:, :1]

    def null_ll(t: np.ndarray) -> np.ndarray:
        xb = X0 @ t[:1]
        lna = log_alpha(t[1], xb) if negbin else None
        return np.asarray(_log_pmf(Y, xb, lna) - _log_inside(xb, lna, lo, hi))

    t0, *_ = ml_fit(
        null_ll, np.r_[np.log(Y.mean()), 0.0] if negbin else np.r_[np.log(Y.mean())]
    )
    ll0 = float(np.sum(null_ll(t0)))
    lr = 2.0 * (loglik - ll0)
    info: Dict[str, Any] = {
        "model_type": "Truncated negative binomial" if negbin else "Truncated Poisson",
        "method": "ML",
        "ll": lo,
        "ul": hi,
        "converged": converged,
        "gradient_norm": gnorm,
        "n_iter": n_iter,
        "vce": kind if cluster is None else f"cluster({cluster})",
        "robust": kind,
        "cluster": cluster,
        "ll_null": ll0,
        "lr_chi2": lr,
        "lr_df": k - 1,
        "lr_pvalue": float(stats.chi2.sf(lr, k - 1)) if k > 1 else float("nan"),
        "pseudo_r2": 1.0 - loglik / ll0,
        "alpha": alpha,
    }
    if negbin:
        info["dispersion"] = float(np.exp(theta[k]))
        info["dispersion_type"] = "NB1" if constant else "NB2"
        info["dispersion_label"] = "delta" if constant else "alpha"
        # LR test of alpha = 0 against the truncated Poisson (boundary:
        # chibar2(01), half the chi2(1) tail, as Stata prints)
        lr_a = max(2.0 * (loglik - ll_pois), 0.0)
        info["lr_alpha"] = {
            "chibar2": lr_a,
            "p_value": 0.5 * float(stats.chi2.sf(lr_a, 1)),
        }
    res = EconometricResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "n_obs": n,
            "nobs": n,
            "dep_var": yname,
            "dependent_var": yname,
            "df_resid": n - p,
            "inference": "z",
            "var_cov": V,
            "var_names": list(names),
        },
        diagnostics={
            "log_likelihood": loglik,
            "aic": -2.0 * loglik + 2.0 * p,
            "bic": -2.0 * loglik + np.log(n) * p,
        },
    )
    _bind_count_predict(res, x_names, negbin, lo, hi, constant)
    if constant:
        _bind_margins(res, names[:k], V, lo, formula)
        return res
    res._count_state = {  # type: ignore[attr-defined]
        "model": "tnbreg" if negbin else "tpoisson",
        "terms": list(names[:k]),
        "theta": np.asarray(theta, dtype=float),
        "vcov": V,
        "negbin": negbin,
        "ll": lo,
        "ul": hi,
        "formula": formula,
        "nobs": n,
    }
    return res


def _bind_margins(
    res: EconometricResults,
    terms: List[str],
    V: np.ndarray,
    ll: Optional[int],
    formula: Optional[str],
) -> None:
    """``sp.margins`` after the truncated NB1, read through the adapter of
    ``sp.count_reg`` (the same likelihood)."""
    from ._count_observe import Observation
    from ._count_pmf import DISTS

    k = len(terms)
    res.data_info["var_cov"] = V
    if formula is not None:
        res.model_info["formula"] = formula
    res._count = Observation(  # type: ignore[attr-defined]
        DISTS["nb1"], truncate=(ll, None)
    )
    res._count_terms = {  # type: ignore[attr-defined]
        "eqs": {"mean": list(terms)},
        "written": {"mean": list(terms)},
        "positions": [np.arange(k), np.array([k])],
        "index_names": ["mean", "lndelta"],
    }

    def adapter(predict: Optional[str] = None) -> Any:
        from ..postestimation._ldv_count_reg import CountRegModel

        return CountRegModel(res)

    res._margins_adapter = adapter  # type: ignore[attr-defined]


def _bind_count_predict(
    res: EconometricResults,
    x_names: List[str],
    negbin: bool,
    lo: Optional[int],
    hi: Optional[int],
    constant: bool,
) -> None:
    from ._ldv_predict import bind_predict

    last = float(res.params.iloc[-1]) if negbin else None

    def cond_mean(idx: Dict[str, np.ndarray]) -> np.ndarray:
        xb = idx["xb"]
        lna = last - xb if constant and last is not None else last
        start = 0 if lo is None else lo + 1
        inside = np.exp(_log_inside(xb, lna, lo, hi))
        if hi is not None:
            num = sum(j * np.exp(_log_pmf(j, xb, lna)) for j in range(start, hi))
        else:
            num = np.exp(xb) - sum(
                j * np.exp(_log_pmf(j, xb, lna)) for j in range(start)
            )
        return np.asarray(num / inside)

    bind_predict(
        res,
        {"xb": [INTERCEPT] + list(x_names)},
        {
            "n": lambda idx: np.exp(idx["xb"]),
            "xb": lambda idx: idx["xb"],
            "cm": cond_mean,
        },
        "n",
        "tnbreg" if negbin else "tpoisson",
    )


@records_call("tpoisson")
@accepts_formula_first()
def tpoisson(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    ll: Optional[int] = 0,
    ul: Optional[int] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
) -> EconometricResults:
    """Truncated Poisson regression (Stata ``tpoisson``).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Count outcome; every value must lie inside the truncation limits.
    x : list of str
        Regressors (a constant is added).
    ll : int or None, default 0
        Truncation from below: only counts ``y > ll`` are observed
        (``ll=0`` is zero truncation). ``None``: no lower truncation.
    ul : int, optional
        Truncation from above: only counts ``y < ul`` are observed.
    vce : {None, 'oim', 'robust', 'cluster'}, optional
    cluster : str, optional
    alpha : float, default 0.05
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``.

    Returns
    -------
    EconometricResults
        Coefficients of ``ln mu``; ``model_info`` holds the LR test of the
        slopes against the constant-only truncated model.
        ``predict(data, what=)``: ``'n'`` (default, ``exp(x'b)``), ``'cm'``
        (mean within the truncation limits) or ``'xb'``; ``sp.margins``
        with ``predict='pr(k)'`` / ``'cpr(k)'`` / ``'cm'`` once wired
        (see ``postestimation/_ldv_count.py``).

    Notes
    -----
    ``model_info['lr_chi2']`` compares with the *maximised* constant-only
    truncated model. Stata's ``tpoisson`` header instead evaluates the
    constant-only likelihood at ``ln(mean(y))`` (its ``e(ll_0)``), so its
    ``LR chi2`` is larger; the coefficients, standard errors and
    log-likelihood agree.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=3000)})
    >>> df["y"] = rng.poisson(np.exp(0.5 + 0.4 * df["x"]))
    >>> fit = sp.tpoisson("y ~ x", data=df[df["y"] > 0])
    >>> abs(float(fit.params["x"]) - 0.4) < 0.1
    True
    """
    return _fit("tpoisson", False, data, y, x, ll, ul, vce, cluster, alpha, formula)


@records_call("tnbreg")
@accepts_formula_first()
def tnbreg(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    ll: Optional[int] = 0,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
    dispersion: str = "mean",
) -> EconometricResults:
    """Truncated negative binomial regression (Stata ``tnbreg``).

    NB2 by default: ``Var(Y) = mu (1 + alpha mu)`` before truncation
    (Stata's ``dispersion(mean)``), ``alpha`` estimated as ``lnalpha``.
    ``dispersion="constant"`` is NB1, ``Var(Y) = mu (1 + delta)``, with
    ``lndelta``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Count outcome; every value must lie inside the truncation limits.
    x : list of str
        Regressors (a constant is added).
    ll : int, default 0
        Truncation from below (``y > ll`` observed). Upper truncation is
        not offered, as in Stata's ``tnbreg``.
    vce : {None, 'oim', 'robust', 'cluster'}, optional
    cluster : str, optional
    alpha : float, default 0.05
        Significance level (the dispersion is
        ``model_info['dispersion']``).
    formula : str, optional
        ``"y ~ x1 + x2"`` in place of ``y=`` / ``x=``.
    dispersion : {'mean', 'constant'}, default 'mean'
        ``'mean'`` is NB2, ``'constant'`` NB1 (Stata ``tnbreg,
        dispersion(constant)``, the zero-truncated NB1 for ``ll=0``).

    Returns
    -------
    EconometricResults
        Coefficients then ``lnalpha`` (``lndelta`` for NB1);
        ``model_info['dispersion']`` is ``alpha`` (``delta``) and
        ``model_info['lr_alpha']`` the boundary LR test that it is zero
        (``chibar2(01)``) against ``sp.tpoisson``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=3000)})
    >>> mu = np.exp(0.5 + 0.4 * df["x"]) * rng.gamma(2.0, 0.5, 3000)
    >>> df["y"] = rng.poisson(mu)
    >>> fit = sp.tnbreg("y ~ x", data=df[df["y"] > 0])
    >>> list(fit.params.index)
    ['Intercept', 'x', 'lnalpha']
    """
    kinds = {"mean": False, "nb2": False, "constant": True, "nb1": True}
    constant = kinds.get(str(dispersion).strip().lower())
    if constant is None:
        raise MethodIncompatibility(
            f"tnbreg: dispersion={dispersion!r} is not 'mean' or 'constant'.",
            recovery_hint="dispersion='mean' is NB2, dispersion='constant' is NB1.",
            diagnostics={"dispersion": repr(dispersion)},
        )
    return _fit(
        "tnbreg",
        True,
        data,
        y,
        x,
        ll,
        None,
        vce,
        cluster,
        alpha,
        formula,
        constant=constant,
    )
