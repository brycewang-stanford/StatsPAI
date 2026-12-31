"""
Panel binary-choice models: logit and probit for panel data.

Estimators
----------
- ``panel_logit``  method='fe'  — Conditional FE logit (Chamberlain 1980)
- ``panel_logit``  method='re'  — Random Effects logit (adaptive Gauss-Hermite)
- ``panel_logit``  method='cre' — Correlated Random Effects (Mundlak) logit
- ``panel_probit`` method='re'  — Random Effects probit
- ``panel_probit`` method='cre' — Correlated Random Effects probit

References
----------
Chamberlain, G. (1980). "Analysis of Covariance with Qualitative Data."
Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data."
Wooldridge, J.M. (2010). Econometric Analysis of Cross Section and Panel Data.
[@chamberlain1980analysis]
"""

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_aliases
from .._deferred import optimize, stats
from ..core._call_record import records_call
from ..core._linalg import pinv as _pinv
from ..core._vcov_spec import markout_clusters
from ..core.results import EconometricResults
from ._re_quadrature import (
    _INTMETHODS,
    _QUADCHK_WARN,
    _maximise_re,
    _quadrature_check,
    _REData,
    _robust_pieces,
)

# --------------- helpers ---------------

_logit_cdf = special.expit
_probit_cdf = stats.norm.cdf


def _group_panel(
    df: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    drop_no_variation: bool = False,
) -> Tuple[List[Any], Dict[Any, np.ndarray], Dict[Any, np.ndarray], int]:
    """Group panel data by unit.  Returns groups, x_groups, y_groups, n_dropped."""
    groups, x_groups, y_groups, n_dropped = [], {}, {}, 0
    for gid, gdf in df.groupby(id_col):
        yi = gdf[y].values.astype(float)
        if drop_no_variation and (yi.sum() == 0 or yi.sum() == len(yi)):
            n_dropped += 1
            continue
        groups.append(gid)
        x_groups[gid] = gdf[x].values.astype(float)
        y_groups[gid] = yi
    return groups, x_groups, y_groups, n_dropped


def _add_mundlak_means(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    cluster: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Add within-unit means as additional regressors (Mundlak device).

    The means are those of the rows the likelihood uses: a row that a missing
    outcome or regressor removes does not enter them.

    Returns the data, the means that enter the model and the means left out.
    The mean of a regressor that is constant within units is the regressor
    itself, and the mean of a period dummy is a constant in a balanced panel.
    Such a mean adds a column but no rank. The device needs only the others,
    and with both columns in the design the coefficients are not identified.
    """
    from .panel_reg import _independent_columns

    needed = [id_col, y, *x]
    if isinstance(cluster, str) and cluster in data:
        needed.append(cluster)
    df = data.dropna(subset=list(dict.fromkeys(needed))).copy()
    mean_names = [f"{v}_mean" for v in x]
    means = df.groupby(id_col)[x].transform("mean")
    if isinstance(means, pd.Series):
        df[mean_names[0]] = means
    else:
        for orig, mn in zip(x, mean_names):
            df[mn] = means[orig]
    used = df[[y] + x + mean_names].dropna()
    design = np.column_stack(
        [np.ones(len(used)), used[x + mean_names].to_numpy(dtype=float)]
    )
    norms = np.linalg.norm(design, axis=0)
    design = design / np.where(norms > 0, norms, 1.0)
    independent = set(_independent_columns(design, ["_cons"] + x + mean_names))
    kept = [m for m in mean_names if m in independent]
    return df, kept, [m for m in mean_names if m not in independent]


def _omit_dependent(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    cluster: Optional[str],
    func: str,
) -> List[str]:
    """``x`` without the columns that are collinear in the estimation sample.

    The information matrix was inverted with them: slopes were one of many
    solutions and their standard errors 1e5 or missing.
    """
    from ..core._collinear import drop_collinear_names

    needed = [id_col, y, *x]
    if isinstance(cluster, str) and cluster in data:
        needed.append(cluster)
    used = data[list(dict.fromkeys(needed))].dropna()
    if len(used) == 0:
        return list(x)
    return drop_collinear_names(used, x, func, stacklevel=4)[0]


# --------------- Conditional FE logit (Chamberlain 1980) ---------------


def _logaddexp_c(a: Any, b: Any) -> Any:
    """``log(exp(a) + exp(b))``: stable, and complex-step safe."""
    m = np.maximum(np.real(a), np.real(b))
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def _log_sum_combinations(scores: np.ndarray, T: int, d: int) -> Any:
    """Log-sum-exp over all d-combinations of scores via DP (complex-step safe)."""
    NEG_INF = -1e30
    dp = np.full((T + 1, d + 1), NEG_INF, dtype=np.result_type(scores, float))
    dp[0, 0] = 0.0
    for j in range(1, T + 1):
        sj = scores[j - 1]
        for k in range(min(j, d) + 1):
            val = dp[j - 1, k]
            if k > 0:
                val = _logaddexp_c(val, dp[j - 1, k - 1] + sj)
            dp[j, k] = val
    return dp[T, d]


def _conditional_logit_group_ll(
    beta: np.ndarray,
    groups: List[Any],
    xg: Dict[Any, np.ndarray],
    yg: Dict[Any, np.ndarray],
) -> np.ndarray:
    """Per-panel conditional log-likelihood for FE logit (complex-step safe)."""
    out = []
    for g in groups:
        xi, yi = xg[g], yg[g]
        di, Ti = int(yi.sum()), len(yi)
        if di == 0 or di == Ti:
            out.append(0.0)  # pragma: no cover - dropped upstream
            continue
        scores = xi @ beta
        out.append(scores[yi == 1].sum() - _log_sum_combinations(scores, Ti, di))
    return np.array(out)


def _conditional_logit_nll(
    beta: np.ndarray,
    groups: List[Any],
    xg: Dict[Any, np.ndarray],
    yg: Dict[Any, np.ndarray],
) -> float:
    """Negative conditional log-likelihood for FE logit."""
    return float(-np.sum(np.real(_conditional_logit_group_ll(beta, groups, xg, yg))))


def _conditional_logit_grad(
    beta: np.ndarray,
    groups: List[Any],
    xg: Dict[Any, np.ndarray],
    yg: Dict[Any, np.ndarray],
) -> np.ndarray:
    """Gradient of conditional negative log-likelihood (forward-backward DP)."""
    NEG_INF = -1e30
    k = len(beta)
    grad = np.zeros(k)
    for g in groups:
        xi, yi = xg[g], yg[g]
        di, Ti = int(yi.sum()), len(yi)
        if di == 0 or di == Ti:
            continue  # pragma: no cover
        scores = xi @ beta
        grad -= xi[yi == 1].sum(axis=0)
        # forward DP
        dp_f = np.full((Ti + 1, di + 1), NEG_INF)
        dp_f[0, 0] = 0.0
        for j in range(1, Ti + 1):
            sj = scores[j - 1]
            for m in range(min(j, di) + 1):
                v = dp_f[j - 1, m]
                if m > 0:
                    v = np.logaddexp(v, dp_f[j - 1, m - 1] + sj)
                dp_f[j, m] = v
        log_denom = dp_f[Ti, di]
        # backward DP
        dp_b = np.full((Ti + 2, di + 1), NEG_INF)
        dp_b[Ti + 1, 0] = 0.0
        for j in range(Ti, 0, -1):
            sj = scores[j - 1]
            for m in range(min(Ti - j + 1, di) + 1):
                v = dp_b[j + 1, m]
                if m > 0:
                    v = np.logaddexp(v, dp_b[j + 1, m - 1] + sj)
                dp_b[j, m] = v
        # marginal inclusion probabilities
        for j in range(Ti):
            for m in range(min(j, di - 1) + 1):
                rem = di - m - 1
                if rem < 0 or rem > Ti - j - 1:
                    continue
                lp = dp_f[j, m] + scores[j] + dp_b[j + 2, rem] - log_denom
                if lp > NEG_INF + 100:
                    grad += np.exp(lp) * xi[j]
    return grad


def _fit_fe_logit(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    maxiter: int,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, float, int, int, int, np.ndarray, bool]:
    """Fit conditional FE logit: BFGS, then exact Newton steps.

    The observed information comes from complex-step derivatives of the
    per-panel conditional log-likelihood; the second-difference Hessian used
    before carried ~2e-6 relative error against Stata's ``xtlogit, fe``.
    """
    from ..regression._optim_helpers import (
        inverse_information,
        ml_newton_polish,
        se_from_vcov,
    )

    df = data[[id_col, y] + x].dropna()
    groups, xg, yg, n_dropped = _group_panel(df, y, x, id_col, drop_no_variation=True)
    n_units = len(groups)
    n_obs = sum(len(yg[g]) for g in groups)
    res = optimize.minimize(
        _conditional_logit_nll,
        np.zeros(len(x)),
        args=(groups, xg, yg),
        jac=_conditional_logit_grad,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": tol},
    )
    beta, scores, H, _ = ml_newton_polish(
        lambda b: _conditional_logit_group_ll(b, groups, xg, yg),
        np.asarray(res.x, dtype=float),
    )
    vcov = inverse_information(H)
    se = se_from_vcov(vcov)
    ll = float(np.sum(np.real(_conditional_logit_group_ll(beta, groups, xg, yg))))
    converged = bool(res.success or np.linalg.norm(scores.sum(axis=0)) < 1e-6)
    return beta, se, ll, n_obs, n_units, n_dropped, vcov, converged


# --------------- RE logit / probit via Gauss-Hermite quadrature ---------------
# The likelihood, its derivatives and the maximiser are in ``_re_quadrature``.


def _link_name(link_cdf: Callable[[Any], Any]) -> str:
    return "logit" if link_cdf is _logit_cdf else "probit"


def _fit_re_binary(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    n_quad: int,
    link_cdf: Callable[[Any], Any],
    maxiter: int,
    tol: float,
    se_kind: str = "nonrobust",
    cluster: Optional[str] = None,
    intmethod: str = "mvaghermite",
) -> Tuple[
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    int,
    int,
    np.ndarray,
    bool,
    Dict[str, Any],
]:
    """Fit RE binary panel model via MLE with Gauss-Hermite quadrature.

    ``se_kind`` follows Stata's ``xtlogit`` / ``xtprobit, re``:
    ``'nonrobust'`` is the observed information; ``'robust'`` is
    cluster-robust at the panel level with G/(G-1); ``'cluster'`` clusters
    on the ``cluster`` column, within which panels must nest.
    """
    from ..core._vcov import ml_vcov
    from ..exceptions import MethodIncompatibility
    from ..regression._optim_helpers import inverse_information, se_from_vcov

    extra = (
        [cluster]
        if cluster is not None and cluster not in [id_col, y] + list(x)
        else []
    )
    df = data[[id_col, y] + x + extra].dropna()
    # The random-effects likelihood needs an intercept. Conditional FE logit
    # does not -- the constant is differenced out -- and this fitter reused
    # the same grouping helper, which builds the design from `x` alone. So
    # the RE logit and RE probit were fitted with NO constant term, which
    # biases every slope in a nonlinear model. Measured against Stata's
    # `xtprobit, re` on a balanced N=60, T=12 panel: 0.39%, and stubbornly
    # 0.39% at any number of quadrature points, which is what identified it
    # as a design-matrix problem rather than an integration one. On a design
    # whose regressors are not centred the error is unbounded.
    df = df.copy()
    const_name = "_cons"
    while const_name in df.columns:  # pragma: no cover - name collision
        const_name += "_"
    df[const_name] = 1.0
    x_design = [const_name] + list(x)
    codes, groups = pd.factorize(df[id_col], sort=True)
    d = _REData(df[x_design].to_numpy(dtype=float), df[y].to_numpy(dtype=float), codes)
    n_units, n_obs = d.n_units, d.n_obs
    link = _link_name(link_cdf)
    # Newton-Raphson with analytic per-panel scores and Hessian.
    theta, ll, scores, H, converged, rule = _maximise_re(
        d, n_quad, link, intmethod, maxiter, tol
    )
    beta, sigma_u = theta[:-1], np.exp(theta[-1])

    kind = se_kind
    clusters: Optional[np.ndarray] = None
    if se_kind == "robust":
        # Stata xtlogit/xtprobit, re vce(robust): clusters are the panels.
        kind, clusters = "cluster", np.arange(n_units)
    elif se_kind == "cluster":
        per_panel = df.groupby(id_col)[cluster]
        if (per_panel.nunique() > 1).any():
            raise MethodIncompatibility(
                f"panel {id_col!r} spans more than one {cluster!r} cluster; "
                "panels must be nested within clusters.",
                recovery_hint="Cluster on a variable that is constant within panel.",
            )
        first = per_panel.first()
        clusters = np.asarray([first[g] for g in groups])
    H_vcov = H
    if clusters is not None:
        scores, H_vcov = _robust_pieces(theta, d, rule, link)
    vcov_full = ml_vcov(
        inverse_information(H_vcov), scores, kind=kind, clusters=clusters
    )
    se_full = se_from_vcov(vcov_full)
    se_beta = se_full[:-1]
    se_sigma_u = sigma_u * se_full[-1]  # delta method
    check = _quadrature_check(
        theta, se_from_vcov(inverse_information(H)), float(ll), d, n_quad, link
    )
    return (
        beta,
        se_beta,
        float(sigma_u),
        float(se_sigma_u),
        float(ll),
        n_obs,
        n_units,
        vcov_full[:-1, :-1],
        converged,
        check,
    )


# --------------- Result wrappers ---------------


def _check_quadrature(intmethod: str, n_quad: int, function: str) -> str:
    """Validate ``intmethod=`` / ``n_quadrature=``; returns the method name."""
    name = str(intmethod).lower()
    if name not in _INTMETHODS:
        raise ValueError(
            f"{function}: intmethod must be one of {_INTMETHODS}; got {intmethod!r}."
        )
    if int(n_quad) != n_quad or int(n_quad) < 2:
        raise ValueError(
            f"{function}: n_quadrature must be an integer >= 2; got {n_quad!r}."
        )
    return name


def _wrap_re_result(
    data: pd.DataFrame,
    y: str,
    x_vars: List[str],
    id_col: str,
    n_quad: int,
    link_cdf: Callable[[Any], Any],
    maxiter: int,
    tol: float,
    alpha: float,
    model_name: str,
    method_tag: str,
    link: str = "logit",
    original_x: Optional[List[str]] = None,
    mean_names: Optional[List[str]] = None,
    means_omitted: Optional[List[str]] = None,
    se_kind: str = "nonrobust",
    cluster: Optional[str] = None,
    intmethod: str = "mvaghermite",
) -> EconometricResults:
    """Fit RE/CRE binary model and wrap into EconometricResults."""
    intmethod = _check_quadrature(intmethod, n_quad, f"panel_{link}")
    beta, se, sigma_u, se_sigma_u, ll, n_obs, n_units, vcov, ok, check = _fit_re_binary(
        data,
        y,
        x_vars,
        id_col,
        n_quad,
        link_cdf,
        maxiter,
        tol,
        se_kind=se_kind,
        cluster=cluster,
        intmethod=intmethod,
    )
    if not ok:
        warnings.warn(
            f"{model_name}: the Newton-Raphson iteration did not converge "
            f"within maxiter={maxiter}; estimates are not at the maximum. With "
            f"n_quadrature={n_quad} the approximate likelihood may not be "
            "concave; try a larger n_quadrature.",
            UserWarning,
            stacklevel=3,
        )
    moved = check.get("max_rel_change")
    if moved is None or moved > _QUADCHK_WARN:
        how_far = "could not be checked" if moved is None else f"move by {moved:.2g}"
        warnings.warn(
            f"{model_name}: the estimates are sensitive to the quadrature rule. "
            f"Under {check['n_quadrature']} adaptive nodes they {how_far} "
            "(relative to max(|estimate|, standard error)); the fit used "
            f"intmethod={intmethod!r} with n_quadrature={n_quad}. Raise "
            "n_quadrature"
            + (" or use intmethod='mvaghermite'" if intmethod == "ghermite" else "")
            + " and compare (model_info['quadrature_check']).",
            UserWarning,
            stacklevel=3,
        )
    from ..regression._separation import check_binary_separation

    used = data[[id_col, y] + x_vars].dropna()
    design = np.column_stack([np.ones(len(used)), used[x_vars].to_numpy(dtype=float)])
    separation, separated_terms = check_binary_separation(
        f"panel_{link}",
        ["_cons"] + list(x_vars),
        design,
        used[y].to_numpy(dtype=float),
        np.real(link_cdf(design @ np.asarray(beta, dtype=float))),
    )
    # _fit_re_binary prepends the constant to the design, so the first
    # coefficient is `_cons`. It is reported last, matching Stata's layout
    # and the rest of this package.
    coef_names = list(x_vars) + ["_cons"]
    order = list(range(1, len(beta))) + [0]
    beta = np.asarray(beta, dtype=float)[order]
    se = np.asarray(se, dtype=float)[order]
    vcov = np.asarray(vcov, dtype=float)[np.ix_(order, order)]
    scale = np.pi**2 / 3 if link == "logit" else 1.0
    rho = sigma_u**2 / (sigma_u**2 + scale)
    n_params = len(coef_names) + 1
    model_info = {
        "model": model_name,
        "method": method_tag,
        "link": link,
        "dep_var": y,
        "converged": ok,
        "log_likelihood": ll,
        "sigma_u": sigma_u,
        "se_sigma_u": se_sigma_u,
        # Stata's ancillary parameter /lnsig2u = log(sigma_u^2).
        "lnsig2u": 2.0 * float(np.log(sigma_u)),
        "se_lnsig2u": 2.0 * se_sigma_u / sigma_u,
        "rho": rho,
        "n_quadrature": n_quad,
        "intmethod": intmethod,
        "quadrature_check": check,
        "alpha": alpha,
        "separation": separation,
        "separated_terms": separated_terms,
    }
    if original_x is not None:
        model_info["original_x"] = original_x
        model_info["mundlak_means"] = mean_names
        # the regressors whose mean was left out, as sp.panel(method='cre')
        model_info["cre_means_omitted"] = [
            m[: -len("_mean")] for m in means_omitted or []
        ]
    data_info = {
        "n_obs": n_obs,
        "n_units": n_units,
        "n_vars": len(x_vars),
        "df_resid": n_obs - n_params,
        "alpha": alpha,
        # z / chi2 inference, as Stata's xtlogit / xtprobit, re.
        "inference": "z",
        "var_cov": vcov,
    }
    diagnostics = {
        "aic": -2 * ll + 2 * n_params,
        "bic": -2 * ll + np.log(n_obs) * n_params,
    }
    return EconometricResults(
        pd.Series(beta, index=coef_names),
        pd.Series(se, index=coef_names),
        model_info,
        data_info,
        diagnostics,
    )


# ====================== Public API ======================


@records_call("panel_logit")
@accepts_aliases(vce="robust")
@markout_clusters
def panel_logit(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id: str = "id",
    time: str = "time",
    method: str = "fe",
    n_quadrature: int = 12,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
    intmethod: str = "mvaghermite",
) -> EconometricResults:
    """Panel logit model.

    Parameters
    ----------
    data : DataFrame
        Panel data in long format.
    y : str
        Binary dependent variable (0/1).
    x : list of str
        Regressors.
    id, time : str
        Unit and time identifier columns.
    method : str
        'fe' (conditional FE logit), 're' (random effects), 'cre' (Mundlak).
    n_quadrature : int
        Gauss-Hermite quadrature points (RE/CRE only). Stata's
        ``intpoints()``; 12 is its default too.
    intmethod : {'mvaghermite', 'ghermite'}, default 'mvaghermite'
        Quadrature rule for the random effect (RE/CRE only), named as in
        Stata. ``'mvaghermite'`` is mean-variance adaptive Gauss-Hermite:
        the nodes of each panel are centred and scaled by the posterior mean
        and standard deviation of its random effect, as ``xtlogit, re`` does
        by default. ``'ghermite'`` keeps the same nodes for every panel; it
        loses accuracy when ``sigma_u`` is large or panels are long, so
        raise ``n_quadrature`` with it and compare. Either way the fit is
        checked against twice the nodes (one Newton step, recorded in
        ``model_info['quadrature_check']``) and a warning is issued when
        an estimate would move by more than 1% of
        ``max(|estimate|, standard error)``.
    robust : str
        'nonrobust' or 'robust'. With ``method='re'`` / ``'cre'``,
        ``'robust'`` is the panel-clustered sandwich (``G / (G - 1)``), the
        one Stata's ``xtlogit, re vce(robust)`` reports: it re-evaluates the
        model at the estimates with ``melogit`` (``_xt_robust.ado``), whose
        quadrature nodes are frozen in units of the standardised random
        effect. With few nodes its scores and Hessian are not quite those
        behind the model-based SEs; the two agree as ``n_quadrature`` grows.
    cluster : str or None
        Column for cluster-robust SEs.
    maxiter : int
        Maximum optimizer iterations.
    tol : float
        Gradient tolerance.
    alpha : float
        Significance level for confidence intervals.

    Returns
    -------
    EconometricResults

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(60):
    ...     a = rng.normal()  # unit effect
    ...     for t in range(5):
    ...         xit = rng.normal()
    ...         p = 1.0 / (1.0 + np.exp(-(0.8 * xit + a)))
    ...         rows.append({"id": i, "time": t,
    ...                      "y": int(rng.uniform() < p), "x": xit})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.panel_logit(df, y="y", x=["x"], id="id", time="time", method="fe")
    >>> bool("x" in res.params.index)
    True
    """
    from ..core._vcov_spec import parse_se_request
    from ..exceptions import MethodIncompatibility

    method = method.lower()
    if method not in ("fe", "re", "cre"):
        raise ValueError("method must be 'fe', 're', or 'cre'")
    id_col, x_vars = id, list(x)

    # Stata grammar. robust= and cluster= used to be accepted and ignored.
    # xtlogit, re takes vce(robust) (clusters are the panels) and
    # vce(cluster c); xtlogit, fe takes neither (Stata rc 198).
    se_req = parse_se_request(
        robust,
        cluster,
        function="panel_logit",
        supported=("nonrobust", "robust", "cluster"),
    )
    if method == "fe" and se_req.kind != "nonrobust":
        raise MethodIncompatibility(
            "panel_logit(method='fe') reports observed-information standard "
            f"errors only (as Stata's xtlogit, fe); vce={robust!r} / "
            f"cluster={cluster!r} is not available.",
            recovery_hint=(
                f"Use sp.clogit(formula, data, group={id_col!r}, "
                f"vce='cluster {id_col}') for cluster-robust FE logit SEs."
            ),
        )

    if method != "fe":
        x_vars = _omit_dependent(data, y, x_vars, id_col, se_req.cluster, "panel_logit")
    if method == "cre":
        data, mn, mn_out = _add_mundlak_means(data, y, x_vars, id_col, se_req.cluster)
        return _wrap_re_result(
            data,
            y,
            x_vars + mn,
            id_col,
            n_quadrature,
            _logit_cdf,
            maxiter,
            tol,
            alpha,
            "Panel Logit (CRE/Mundlak)",
            "cre",
            original_x=x_vars,
            mean_names=mn,
            means_omitted=mn_out,
            se_kind=se_req.kind,
            cluster=se_req.cluster,
            intmethod=intmethod,
        )
    if method == "re":
        return _wrap_re_result(
            data,
            y,
            x_vars,
            id_col,
            n_quadrature,
            _logit_cdf,
            maxiter,
            tol,
            alpha,
            "Panel Logit (RE)",
            "re",
            se_kind=se_req.kind,
            cluster=se_req.cluster,
            intmethod=intmethod,
        )

    # --- FE ---
    # The conditional likelihood is defined for a 0/1 outcome: a 1/2 coding
    # made every unit look like it had no variation to condition on (the
    # function answered with coefficients 0 and standard errors 0) and a
    # continuous outcome failed inside the combinatorial sum.
    used = data[[id_col, y] + x_vars].dropna()
    levels = pd.unique(used[y])
    if not set(np.asarray(levels, dtype=float).tolist()) <= {0.0, 1.0}:
        raise MethodIncompatibility(
            f"panel_logit(method='fe'): the outcome {y!r} must be coded 0/1; "
            f"found {len(levels)} distinct value(s) such as "
            f"{sorted(levels.tolist())[:4]}.",
            recovery_hint=f"Recode it, e.g. data.assign({y}=(data[{y!r}] == "
            "<the 'success' value>).astype(int)).",
        )
    # A regressor that is constant within every unit the likelihood uses
    # (units whose outcome varies) cancels out of it: omitted, as Stata's
    # xtlogit, fe does, instead of reported with a coefficient the data do
    # not determine.
    varies = used.groupby(id_col)[y].transform("nunique") > 1
    spread = used.loc[varies].groupby(id_col)[x_vars].agg(np.ptp)
    flat = [v for v in x_vars if len(spread) and float(spread[v].max()) == 0.0]
    omitted_info = []
    if flat:
        if len(flat) == len(x_vars):
            raise MethodIncompatibility(
                "panel_logit(method='fe'): no regressor varies within unit; "
                "the conditional likelihood does not involve any of them.",
                recovery_hint="Use method='re' or 'cre' for time-invariant "
                "regressors.",
            )
        warnings.warn(
            f"panel_logit(method='fe'): {flat} omitted because of no "
            "within-unit variation.",
            UserWarning,
            stacklevel=2,
        )
        omitted_info = [
            {"variable": v, "reason": "no within-unit variation"} for v in flat
        ]
        x_vars = [v for v in x_vars if v not in flat]
    if len(x_vars) > 1 and varies.any():
        # collinear within units: the conditional likelihood sees no more of a
        # regressor than its deviations from the unit mean
        from ..core._collinear import drop_collinear

        inside = used.loc[varies]
        within = inside[x_vars] - inside.groupby(id_col)[x_vars].transform("mean")
        _, x_vars, dependent, _ = drop_collinear(
            within.to_numpy(dtype=float),
            x_vars,
            "panel_logit(method='fe')",
            stacklevel=3,
        )
        omitted_info += dependent
    beta, se, ll, n_obs, n_units, n_dropped, vcov, ok = _fit_fe_logit(
        data, y, x_vars, id_col, maxiter, tol
    )
    k = len(x_vars)
    from ..regression._separation import check_separation, conditional_rows

    informative = used.loc[varies]
    Xw = informative[x_vars].to_numpy(dtype=float)
    top = np.max(np.abs(Xw), axis=0, initial=0.0)
    separation, separated_terms = check_separation(
        "panel_logit",
        x_vars,
        _pinv(vcov) if np.all(np.isfinite(vcov)) else np.zeros((k, k)),
        np.where(top > 0, top, 1.0),
        lambda: conditional_rows(
            Xw,
            informative[y].to_numpy(dtype=float) == 1,
            pd.factorize(informative[id_col])[0],
        ),
    )
    return EconometricResults(
        pd.Series(beta, index=x_vars),
        pd.Series(se, index=x_vars),
        model_info={
            "alpha": alpha,
            "model": "Panel Logit (Conditional FE)",
            "method": "fe",
            "link": "logit",
            "dep_var": y,
            "converged": ok,
            "log_likelihood": ll,
            "n_dropped_units": n_dropped,
            "separation": separation,
            "separated_terms": separated_terms,
            **({"omitted": omitted_info} if omitted_info else {}),
        },
        data_info={
            "n_obs": n_obs,
            "n_units": n_units,
            "n_vars": k,
            "df_resid": n_obs - k,
            "alpha": alpha,
            # z / chi2 inference, as Stata's xtlogit, fe.
            "inference": "z",
            "var_cov": vcov,
        },
        diagnostics={
            "aic": -2 * ll + 2 * k,
            "bic": -2 * ll + np.log(n_obs) * k,
        },
    )


@records_call("panel_probit")
@accepts_aliases(vce="robust")
@markout_clusters
def panel_probit(
    data: pd.DataFrame,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    id: str = "id",
    time: str = "time",
    method: str = "re",
    n_quadrature: int = 12,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
    intmethod: str = "mvaghermite",
    formula: Optional[str] = None,
) -> EconometricResults:
    """Panel probit model.

    Parameters
    ----------
    data : DataFrame
        Panel data in long format.
    y : str
        Binary dependent variable (0/1). Leave out when ``formula=`` is given.
    x : list of str
        Regressors. Leave out when ``formula=`` is given.
    id, time : str
        Unit and time identifier columns.
    method : str
        're' (random effects) or 'cre' (Mundlak).
        FE probit not supported (incidental parameters problem).
    n_quadrature : int
        Gauss-Hermite quadrature points.
    intmethod : {'mvaghermite', 'ghermite'}, default 'mvaghermite'
        Quadrature rule for the random effect, named as in
        Stata. ``'mvaghermite'`` is mean-variance adaptive Gauss-Hermite:
        the nodes of each panel are centred and scaled by the posterior mean
        and standard deviation of its random effect, as ``xtprobit, re`` does
        by default. ``'ghermite'`` keeps the same nodes for every panel; it
        loses accuracy when ``sigma_u`` is large or panels are long, so
        raise ``n_quadrature`` with it and compare. Either way the fit is
        checked against twice the nodes (one Newton step, recorded in
        ``model_info['quadrature_check']``) and a warning is issued when
        an estimate would move by more than 1% of
        ``max(|estimate|, standard error)``.
    robust : str
        'nonrobust' or 'robust'. With ``method='re'`` / ``'cre'``,
        ``'robust'`` is the panel-clustered sandwich (``G / (G - 1)``), the
        one Stata's ``xtprobit, re vce(robust)`` reports: it re-evaluates the
        model at the estimates with ``meprobit`` (``_xt_robust.ado``), whose
        quadrature nodes are frozen in units of the standardised random
        effect. With few nodes its scores and Hessian are not quite those
        behind the model-based SEs; the two agree as ``n_quadrature`` grows.
    cluster : str or None
        Column for cluster-robust SEs.
    maxiter : int
        Maximum optimizer iterations.
    tol : float
        Gradient tolerance.
    alpha : float
        Significance level for confidence intervals.
    formula : str, optional
        The model as ``'y ~ x1 + C(g) + x1:x2'`` instead of ``y=`` / ``x=``:
        factor terms (``C(g)``, Stata ``i.g``), interactions and formula
        transforms, built by the shared formula engine. The model must keep
        its intercept, and a ``|`` block is refused (the random effect is
        ``id=``). Collinear columns are omitted with a note. The formula and
        the factor levels are recorded, so ``sp.margins`` treats ``C(g)``
        as a factor (discrete changes) and differentiates through
        interactions.

    Returns
    -------
    EconometricResults

    Notes
    -----
    ``sp.margins`` (and ``margins_at``) after ``panel_probit`` work on the
    scale ``Pr(y=1 | u_i = 0) = Phi(x'b)``, Stata's ``predict(pu0)``: the
    reference for ``margins, dydx(*) predict(pu0)`` after ``xtprobit, re``.
    Stata's population-averaged ``predict(pr)``, ``Phi(x'b / sqrt(1 +
    sigma_u^2))``, is a different scale and is not what ``sp.margins``
    reports. ``method='cre'`` with ``formula=`` adds the panel means of the
    design columns (named ``<column>_mean``); ``sp.margins`` cannot rebuild
    that design.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import norm
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(50):
    ...     a = rng.normal()  # unit effect
    ...     for t in range(4):
    ...         xit = rng.normal()
    ...         p = norm.cdf(0.7 * xit + 0.3 * (i % 3) + a)
    ...         rows.append({"id": i, "time": t, "g": i % 3,
    ...                      "y": int(rng.uniform() < p), "x": xit})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.panel_probit(df, y="y", x=["x"], id="id", time="time",
    ...                       method="re", n_quadrature=8)
    >>> bool("x" in res.params.index)
    True
    >>> fit = sp.panel_probit(df, formula="y ~ x + C(g)", id="id",
    ...                       time="time", n_quadrature=8)
    >>> list(fit.params.index)
    ['C(g)[T.1]', 'C(g)[T.2]', 'x', '_cons']
    >>> list(sp.margins(fit, data=df)["variable"])
    ['1.g', '2.g', 'x']
    """
    from ..core._vcov_spec import parse_se_request
    from ..exceptions import MethodIncompatibility

    method = method.lower()
    if method not in ("re", "cre"):
        raise ValueError(  # pragma: no cover
            "method must be 're' or 'cre'. FE probit is not supported "
            "due to the incidental parameters problem."
        )
    id_col = id
    extra: Optional[Dict[str, Any]] = None
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                "panel_probit: pass either formula= or y= / x=, not both.",
                recovery_hint="Drop y= / x= when formula= is given.",
            )
        from ._binary_formula import binary_formula_design

        clu = cluster if isinstance(cluster, str) else None
        data, y, x_vars, extra = binary_formula_design(
            formula, data, id_col, clu, "panel_probit"
        )
    elif y is None or x is None:
        raise MethodIncompatibility(
            "panel_probit: give y= and x=, or formula=.",
            recovery_hint="e.g. sp.panel_probit(df, formula='y ~ x1 + C(g)', "
            "id='id').",
        )
    else:
        x_vars = list(x)

    # Stata grammar (xtprobit, re: vce(robust) clusters on the panels).
    # robust= and cluster= used to be accepted and ignored.
    se_req = parse_se_request(
        robust,
        cluster,
        function="panel_probit",
        supported=("nonrobust", "robust", "cluster"),
    )

    if extra is None:  # a formula has omitted them already
        x_vars = _omit_dependent(
            data, y, x_vars, id_col, se_req.cluster, "panel_probit"
        )
    if method == "cre":
        data, mn, mn_out = _add_mundlak_means(data, y, x_vars, id_col, se_req.cluster)
        res = _wrap_re_result(
            data,
            y,
            x_vars + mn,
            id_col,
            n_quadrature,
            _probit_cdf,
            maxiter,
            tol,
            alpha,
            "Panel Probit (CRE/Mundlak)",
            "cre",
            link="probit",
            original_x=x_vars,
            mean_names=mn,
            means_omitted=mn_out,
            se_kind=se_req.kind,
            cluster=se_req.cluster,
            intmethod=intmethod,
        )
        if extra is not None:
            # the Mundlak means are not formula terms: keep the formula for
            # reference only, so sp.margins does not rebuild a design
            # without them
            res.model_info["formula_cre"] = extra["model_info"]["formula"]
            res.model_info["omitted"] = extra["model_info"]["omitted"]
        return res
    res = _wrap_re_result(
        data,
        y,
        x_vars,
        id_col,
        n_quadrature,
        _probit_cdf,
        maxiter,
        tol,
        alpha,
        "Panel Probit (RE)",
        "re",
        link="probit",
        se_kind=se_req.kind,
        cluster=se_req.cluster,
        intmethod=intmethod,
    )
    if extra is not None:
        res.model_info.update(extra["model_info"])
        res.data_info.update(extra["data_info"])
    return res
