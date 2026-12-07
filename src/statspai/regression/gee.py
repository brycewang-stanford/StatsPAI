"""
Generalized estimating equations (Liang and Zeger 1986).

``sp.gee`` fits a marginal mean model ``g(E[y_it | x_it]) = x_it'b`` to
clustered or longitudinal data. The regression coefficients are consistent
whenever the mean model is right; the working correlation only buys
efficiency, and the sandwich covariance stays valid when it is wrong. It is
the population-averaged counterpart of the random-effects models in
``sp.multilevel``: Stata ``xtgee`` / ``xtreg, pa``, R ``gee::gee`` and
``geepack::geeglm``.

The moment estimators of the scale and of the working correlation follow
Liang and Zeger [@liang1986longitudinal]. The two reference implementations
differ in one divisor, exposed as ``dof_correction``: R ``gee`` divides by
``N - p`` (and by ``pairs - p``), Stata ``xtgee`` by ``N`` (and ``pairs``)
unless its ``nmp`` option is given.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import missing_named_columns
from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core.results import EconometricResults
from ..core.utils import create_design_matrices
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)
from .glm import FAMILIES, _get_link, require_outcome_in_support

_CORSTR = {
    "independence": "independence",
    "independent": "independence",
    "ind": "independence",
    "exchangeable": "exchangeable",
    "exch": "exchangeable",
    "exc": "exchangeable",
    "ar1": "ar1",
    "ar": "ar1",
    "ar-m": "ar-m",
    "arm": "ar-m",
    "unstructured": "unstructured",
    "uns": "unstructured",
}


def _working_correlation(kind: str, alpha: Any, m: int) -> np.ndarray:
    """The ``m x m`` working correlation matrix of one cluster."""
    if kind == "independence" or m == 1:
        return np.eye(m)
    if kind == "exchangeable":
        R = np.full((m, m), float(alpha))
        np.fill_diagonal(R, 1.0)
        return R
    if kind in ("ar1", "ar-m"):
        lag = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
        return np.asarray(float(alpha) ** lag, dtype=float)
    return np.asarray(alpha, dtype=float)[:m, :m]


def _estimate_alpha(
    kind: str,
    resid: List[np.ndarray],
    phi: float,
    p: int,
    correct: bool,
) -> Any:
    """Moment estimator of the working-correlation parameters.

    ``resid`` holds the Pearson residuals cluster by cluster.
    """
    if kind == "independence":
        return 0.0
    if kind == "exchangeable":
        num = 0.0
        pairs = 0.0
        for r in resid:
            m = len(r)
            num += (r.sum() ** 2 - (r**2).sum()) / 2.0
            pairs += m * (m - 1) / 2.0
        denom = pairs - (p if correct else 0)
        if denom <= 0:
            raise DataInsufficient(
                "gee: no within-cluster pairs left to estimate the "
                "exchangeable correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(num / (denom * phi))
    if kind == "ar-m":
        # R gee's "AR-M" with M = 1: each cluster's mean lag-one product
        # over each cluster's mean square, summed across clusters. The
        # scale cancels and there is no degrees-of-freedom term. On a
        # balanced panel it is the pooled moment below without the
        # correction; with unequal cluster sizes short clusters count for
        # more here than there.
        top = 0.0
        bottom = 0.0
        for r in resid:
            if len(r) > 1:
                top += float(np.sum(r[:-1] * r[1:])) / (len(r) - 1)
            bottom += float(np.sum(r**2)) / len(r)
        if top == 0.0 and all(len(r) < 2 for r in resid):
            raise DataInsufficient(
                "gee: no adjacent within-cluster pairs to estimate the AR(1) "
                "correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(top / bottom)
    if kind == "ar1":
        num = 0.0
        pairs = 0.0
        for r in resid:
            if len(r) > 1:
                num += float(np.sum(r[:-1] * r[1:]))
                pairs += len(r) - 1
        denom = pairs - (p if correct else 0)
        if denom <= 0:
            raise DataInsufficient(
                "gee: no adjacent within-cluster pairs to estimate the AR(1) "
                "correlation.",
                recovery_hint="Use corstr='independence'.",
            )
        return float(num / (denom * phi))
    # unstructured: one correlation per pair of positions; clusters shorter
    # than the longest contribute to the positions they have
    m_max = max(len(r) for r in resid)
    num_m = np.zeros((m_max, m_max))
    cnt = np.zeros((m_max, m_max))
    for r in resid:
        m = len(r)
        num_m[:m, :m] += np.outer(r, r)
        cnt[:m, :m] += 1.0
    denom_m = cnt - (p if correct else 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(denom_m > 0, num_m / (denom_m * phi), 0.0)
    np.fill_diagonal(R, 1.0)
    return (R + R.T) / 2.0


@records_call("gee")
def gee(
    formula: str,
    data: pd.DataFrame,
    id: str,
    family: str = "gaussian",
    link: Optional[str] = None,
    corstr: str = "independence",
    time: Optional[str] = None,
    vce: str = "robust",
    dof_correction: bool = True,
    scale: Optional[float] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    ssc: str = "r",
    offset: Optional[str] = None,
    exposure: Optional[str] = None,
) -> EconometricResults:
    """
    Generalized estimating equations for clustered and longitudinal data.

    Fits the population-averaged model ``g(E[y | x]) = x'b`` with a working
    correlation inside each cluster and reports the cluster-robust sandwich
    covariance, which is valid whether or not the working correlation is
    right. Equivalent to R ``gee::gee(formula, id=, family=, corstr=)`` and
    Stata ``xtgee y x, family() link() corr()``.

    Parameters
    ----------
    formula : str
        Model formula, e.g. ``"y ~ treat + x"``. Factors (``C(g)``),
        interactions and transformations are allowed.
    data : pd.DataFrame
        One row per observation. Rows with a missing value in the formula,
        ``id`` or ``time`` are dropped.
    id : str
        Cluster identifier (subject, village, mouse). Observations of a
        cluster need not be contiguous.
    family : {"gaussian", "binomial", "poisson", "gamma", "inverse_gaussian", \
"negative_binomial"}, default "gaussian"
        Variance function of the marginal model. ``"negative_binomial"``
        is ``mu + mu^2``: the overdispersion parameter is held at one,
        not estimated. A binomial outcome must lie in [0, 1], a Poisson
        or negative binomial one must be non-negative.
    link : str, optional
        Link function; the family's canonical link when omitted.
    corstr : {"independence", "exchangeable", "ar1", "ar-m", "unstructured"}
        Working correlation. ``"independence"`` gives the pooled GLM point
        estimates with a cluster-robust covariance. ``"ar1"`` and
        ``"ar-m"`` are the same AR(1) structure with Stata's and R
        ``gee``'s estimator of its parameter (see Notes).
    time : str, optional
        Column that orders observations within a cluster. Needed for
        ``"ar1"`` and ``"unstructured"`` unless the rows are already in
        time order; it is used to sort, so unequally spaced times are
        treated as consecutive positions.
    vce : {"robust", "model"}, default "robust"
        ``"robust"`` is the Liang-Zeger sandwich (R ``gee``'s "Robust
        S.E."; Stata ``xtgee, vce(robust)`` with ``ssc="stata"``);
        ``"model"`` the naive covariance
        that takes the working correlation at its word. Both are returned
        in ``model_info`` whichever is chosen.
    dof_correction : bool, default True
        Divisor of the scale and correlation moments. ``True`` uses
        ``N - p`` (R ``gee``; Stata ``xtgee, nmp``), ``False`` uses ``N``
        (Stata ``xtgee`` default). The coefficients of an exchangeable or
        AR(1) fit and every model-based standard error depend on it; with
        ``corstr="independence"`` only the model-based standard errors do.
    scale : float, optional
        Fix the scale of the model-based covariance at this value instead
        of estimating it. ``scale=1`` reproduces the model-based standard
        errors Stata ``xtgee`` prints for the binomial and Poisson
        families, where it holds the scale at one; R ``gee`` estimates it.
        The coefficients, the working correlation and the robust
        covariance do not depend on it.
    maxiter : int, default 100
        Maximum number of iterations.
    tol : float, default 1e-8
        Convergence tolerance on the largest relative coefficient change.
    alpha : float, default 0.05
        Significance level of the confidence intervals.
    ssc : {"r", "stata"}, default "r"
        Small-sample factor of the robust covariance. ``"r"`` applies
        none, as R ``gee::gee`` and ``geepack::geeglm``. ``"stata"``
        multiplies it by ``G / (G - 1)`` with ``G`` the number of
        clusters, as Stata ``xtgee, vce(robust)``. The coefficients, the
        model-based covariance and the QIC / CIC (geepack's, from the
        unscaled sandwich) do not depend on it.
    offset : str, optional
        Column added to the linear predictor with coefficient one, as
        Stata ``xtgee, offset()`` and R ``gee(offset=)``:
        ``g(E[y | x]) = x'b + offset``.
    exposure : str, optional
        Column of positive exposures; ``log(exposure)`` enters the linear
        predictor with coefficient one (Stata ``xtgee, exposure()``, e.g.
        a rate model with the Poisson family and log link). Given with
        ``offset=`` the two add up.

    Returns
    -------
    EconometricResults
        Coefficients with normal-based inference. ``model_info`` carries
        ``scale``, ``working_correlation``, ``corr_alpha`` (the scalar
        parameter for exchangeable and AR(1)), ``se_model``, ``se_robust``,
        ``n_clusters`` and ``iterations``, and ``omitted``: the regressors
        left out because they are constant or an exact linear combination
        of earlier ones (one ``{"variable", "reason"}`` record each; a
        warning names them). ``diagnostics`` carries ``"QIC"``, ``"QICu"``,
        ``"Quasi-likelihood"`` and ``"CIC"`` (see Notes).

    Notes
    -----
    Each iteration alternates a Fisher-scoring step on ``b`` given the
    working covariance ``V_i = phi A_i^{1/2} R(a) A_i^{1/2}`` with moment
    updates of ``phi`` (mean squared Pearson residual) and ``a`` (mean
    product of Pearson residuals over within-cluster pairs, all pairs for
    exchangeable and adjacent pairs for AR(1)).

    By default the sandwich has no small-sample factor, as in R ``gee``.
    Stata ``xtgee, vce(robust)`` multiplies the same matrix by
    ``G / (G - 1)``, so its robust standard errors are larger by
    ``sqrt(G / (G - 1))``; ``ssc="stata"`` applies that factor. To match
    ``xtgee`` in full also pass ``dof_correction=False`` (and ``scale=1``
    for the binomial and Poisson model-based standard errors).
    With few clusters (under roughly 40) either version is biased
    downward; treat the standard errors as a lower bound there.

    ``diagnostics["QIC"]`` is the quasi-likelihood under the independence
    model criterion for choosing a working correlation or a mean model
    (smaller is better): ``-2 Q + 2 CIC``, where ``Q`` is the
    quasi-likelihood of the fitted means at unit dispersion and ``CIC =
    trace(Omega_I V_R)`` is the trace of the robust covariance of this fit
    against the model-based information of the independence fit, with the
    scale of that fit estimated by the mean squared Pearson residual
    (divisor ``n``). ``"QICu"`` replaces the trace by the number of
    coefficients and is for comparing mean models only. These are the
    numbers R ``geepack::QIC`` prints as ``QIC``, ``QICu``, ``Quasi Lik``
    and ``CIC``. They are reported whatever ``vce`` is and are not defined
    for the negative binomial family.

    Two moment estimators of the AR(1) correlation are in use and both are
    offered. ``corstr="ar1"`` pools the products of adjacent Pearson
    residuals over all clusters, divided by the number of pairs (minus
    ``p`` under ``dof_correction``) and the scale: Stata ``xtgee, corr(ar
    1)``. ``corstr="ar-m"`` is R ``gee``'s ``"AR-M"`` with ``Mv = 1``: the
    sum over clusters of each cluster's mean adjacent product, over the
    sum of each cluster's mean square. The two agree on a balanced panel
    up to the degrees-of-freedom term and part ways when cluster sizes
    differ, where the second gives short clusters more weight. Both are
    consistent; the coefficients differ by a few percent of a standard
    error.

    A cluster-level working correlation requires every cluster to be small
    enough to factor: memory grows with the square of the largest cluster.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(100), 5)
    >>> u = rng.normal(size=100)[g]
    >>> x = rng.normal(size=500)
    >>> df = pd.DataFrame({"g": g, "x": x,
    ...                    "y": 1 + 0.5 * x + u + rng.normal(size=500)})
    >>> res = sp.gee("y ~ x", df, id="g", corstr="exchangeable")
    >>> bool(abs(res.params["x"] - 0.5) < 0.15)
    True
    >>> bool(0.3 < res.model_info["corr_alpha"] < 0.7)
    True

    References
    ----------
    [@liang1986longitudinal]
    """
    kind = _CORSTR.get(str(corstr).lower())
    if kind is None:
        raise MethodIncompatibility(
            f"gee: corstr={corstr!r} is not one of 'independence', "
            "'exchangeable', 'ar1', 'ar-m', 'unstructured'.",
            diagnostics={"corstr": corstr},
        )
    ssc_key = str(ssc).lower()
    if ssc_key not in ("r", "stata"):
        raise MethodIncompatibility(
            f"gee: ssc={ssc!r} is not 'r' or 'stata'.",
            recovery_hint=(
                "ssc='r' reproduces R gee / geepack (no factor); ssc='stata' "
                "reproduces xtgee, vce(robust) (G/(G-1))."
            ),
            diagnostics={"ssc": ssc},
        )
    vce_key = str(vce).lower()
    if vce_key in ("naive", "conventional", "nonrobust"):
        vce_key = "model"
    if vce_key not in ("robust", "model"):
        raise MethodIncompatibility(
            f"gee: vce={vce!r} is not 'robust' or 'model'.",
            diagnostics={"vce": vce},
        )
    fam_key = str(family).lower()
    if fam_key not in FAMILIES:
        raise MethodIncompatibility(
            f"gee: unknown family {family!r}. Choose from: "
            f"{', '.join(FAMILIES.keys())}.",
            diagnostics={"family": family},
        )
    named = missing_named_columns(
        {"id": id, "time": time, "offset": offset, "exposure": exposure},
        data.columns,
    )
    if named:
        raise ColumnNotFound.from_missing(
            named,
            list(data.columns),
            context="gee",
            extra_diagnostics={"column": next(iter(named.values()))},
        )
    fam = FAMILIES[fam_key]()
    lnk = _get_link(link, fam)

    # rows are matched by position from here on: the labels of ``data``
    # need not be unique
    extra = [c for c in (time, offset, exposure) if c is not None]
    keep = data.dropna(subset=[id] + extra)
    keep = keep.reset_index(drop=True)
    y_df, X_df = create_design_matrices(formula, keep)
    rows = X_df.index
    off = _offset_column(keep.loc[rows], offset, exposure)
    names = [str(c) for c in X_df.columns]
    y = np.asarray(y_df, dtype=float).reshape(len(rows), -1)[:, -1]
    dep_name = str(y_df.columns[-1]) if hasattr(y_df, "columns") else "y"
    require_outcome_in_support(y, fam, "gee", dep_name)
    # a dependent column leaves X'WX singular: omit it and say so
    X, names, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        names,
        "gee",
        formula=formula,
        design_info=getattr(X_df, "design_info", None),
    )
    n, p = X.shape
    groups = keep.loc[rows, id]
    codes = pd.factorize(groups, sort=True)[0]
    if time is not None:
        order = np.lexsort((keep.loc[rows, time].to_numpy(), codes))
    else:
        order = np.argsort(codes, kind="stable")
    y, X, codes, off = y[order], X[order], codes[order], off[order]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate([[0], bounds])
    stops = np.concatenate([bounds, [n]])
    G = len(starts)
    if G < 2:
        raise DataInsufficient(
            "gee: at least two clusters are needed.",
            diagnostics={"n_clusters": int(G)},
        )
    if n <= p:
        raise DataInsufficient(
            f"gee: {n} observations for {p} coefficients.",
        )

    # start from the pooled GLM fit (independence working correlation)
    mu = fam.initialize_mu(y)
    eta = lnk.link(mu)
    beta: np.ndarray = np.zeros(p)
    for _ in range(200):
        gp = lnk.deriv(mu)
        w = 1.0 / (fam.variance(mu) * gp**2)
        z = eta + (y - mu) * gp
        XtW = X.T * w
        beta_new = np.linalg.solve(XtW @ X, XtW @ (z - off))
        done = np.max(np.abs(beta_new - beta)) <= 1e-12 * max(
            1.0, float(np.max(np.abs(beta_new)))
        )
        beta = beta_new
        eta = X @ beta + off
        mu = lnk.inverse(eta)
        if done:
            break
    beta_glm = beta.copy()  # the independence fit, for the QIC penalty

    def moments(b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Any]:
        mu_b = lnk.inverse(X @ b + off)
        v = fam.variance(mu_b)
        pearson = (y - mu_b) / np.sqrt(v)
        phi_b = float(np.sum(pearson**2) / ((n - p) if dof_correction else n))
        a_b = _estimate_alpha(
            kind,
            [pearson[s:e] for s, e in zip(starts, stops)],
            phi_b,
            p,
            dof_correction,
        )
        return mu_b, v, pearson, phi_b, a_b

    def pieces(
        b: np.ndarray, a_now: Any, with_meat: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``sum D'V^-1 D``, ``sum D'V^-1 (y - mu)`` and the sandwich meat,
        with the scale left out of ``V`` (it cancels in the update)."""
        mu_b = lnk.inverse(X @ b + off)
        sd = np.sqrt(fam.variance(mu_b))
        Dm = X / lnk.deriv(mu_b)[:, None]
        e = y - mu_b
        bread = np.zeros((p, p))
        score = np.zeros(p)
        meat = np.zeros((p, p))
        if kind == "independence":
            Dw = Dm / sd[:, None] ** 2
            bread = Dw.T @ Dm
            score = Dw.T @ e
            if with_meat:
                u = Dw * e[:, None]
                per = np.add.reduceat(u, starts, axis=0)
                meat = per.T @ per
            return bread, score, meat
        for s, t in zip(starts, stops):
            m = t - s
            Di = Dm[s:t] / sd[s:t, None]
            ei = e[s:t] / sd[s:t]
            if kind == "exchangeable" and m > 1:
                # R^-1 = [I - a/(1 + (m-1)a) 11'] / (1 - a)
                a = float(a_now)
                c = a / (1.0 + (m - 1) * a)
                RiD = (Di - c * Di.sum(axis=0)) / (1.0 - a)
                Rie = (ei - c * ei.sum()) / (1.0 - a)
            else:
                Rm = _working_correlation(kind, a_now, m)
                sol = np.linalg.solve(Rm, np.column_stack([Di, ei]))
                RiD, Rie = sol[:, :p], sol[:, p]
            bread += Di.T @ RiD
            ui = Di.T @ Rie
            score += ui
            if with_meat:
                meat += np.outer(ui, ui)
        return bread, score, meat

    converged = kind == "independence"
    iterations = 0
    _, _, _, phi, a_hat = moments(beta)
    if not converged:
        for iterations in range(1, maxiter + 1):
            _check_alpha(kind, a_hat, int(max(stops - starts)))
            bread, score, _ = pieces(beta, a_hat, with_meat=False)
            step = np.linalg.solve(bread, score)
            beta = np.asarray(beta + step, dtype=float)
            _, _, _, phi, a_hat = moments(beta)
            if np.max(np.abs(step)) <= tol * max(1.0, float(np.max(np.abs(beta)))):
                converged = True
                break
    if not converged:
        raise ConvergenceFailure(
            f"gee: no convergence in {maxiter} iterations.",
            recovery_hint="Raise maxiter, or try corstr='independence'.",
            diagnostics={"iterations": iterations, "corstr": kind},
        )
    _check_alpha(kind, a_hat, int(max(stops - starts)))

    bread, _, meat = pieces(beta, a_hat, with_meat=True)
    bread_inv = np.linalg.inv(bread)
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise MethodIncompatibility(
                f"gee: scale must be a positive number, got {scale!r}.",
            )
    cov_model = (phi if scale is None else float(scale)) * bread_inv
    cov_sandwich = bread_inv @ meat @ bread_inv
    cov_robust = cov_sandwich * (G / (G - 1.0) if ssc_key == "stata" else 1.0)
    cov = cov_robust if vce_key == "robust" else cov_model
    se = np.sqrt(np.diag(cov))

    sizes = stops - starts
    m_max = int(sizes.max())
    wc = _working_correlation(kind, a_hat, m_max)
    params = pd.Series(beta, index=names)
    std_errors = pd.Series(se, index=names)
    mu_hat = lnk.inverse(X @ beta + off)

    if G < 40 and vce_key == "robust":
        warnings.warn(
            f"gee: the sandwich covariance rests on {G} clusters; with fewer "
            "than about 40 it understates the sampling variance.",
            UserWarning,
            stacklevel=2,
        )

    model_info: Dict[str, Any] = {
        "model_type": "GEE",
        "method": f"GEE ({fam_key}, {lnk.name} link, {kind})",
        "family": fam_key,
        "link": lnk.name,
        "corstr": kind,
        "vce": vce_key,
        "robust": "cluster" if vce_key == "robust" else "nonrobust",
        "cluster": id,
        "scale": phi,
        "scale_fixed": None if scale is None else float(scale),
        "corr_alpha": None if isinstance(a_hat, np.ndarray) else float(a_hat),
        "working_correlation": wc,
        "se_model": pd.Series(np.sqrt(np.diag(cov_model)), index=names),
        "se_robust": pd.Series(np.sqrt(np.diag(cov_robust)), index=names),
        "vcov_model": pd.DataFrame(cov_model, index=names, columns=names),
        "vcov_robust": pd.DataFrame(cov_robust, index=names, columns=names),
        "vcov": pd.DataFrame(cov, index=names, columns=names),
        "n_clusters": int(G),
        "iterations": int(iterations),
        # a fit that does not converge raises ConvergenceFailure
        "converged": True,
        "n_iter": int(iterations),
        "dof_correction": bool(dof_correction),
        "ssc": ssc_key,
        "formula": formula,
        "alpha": alpha,
        "omitted": omitted,
        "offset": offset,
        "exposure": exposure,
    }
    data_info = {
        "nobs": int(n),
        "n_clusters": int(G),
        "dependent_var": dep_name,
        "df_resid": np.inf,
        "cluster_size_min": int(sizes.min()),
        "cluster_size_max": m_max,
        "fitted_values": mu_hat,
        "residuals": y - mu_hat,
    }
    diagnostics = {
        "Scale": phi,
        "Clusters": int(G),
        "Cluster size (min)": int(sizes.min()),
        "Cluster size (max)": m_max,
        "Iterations": int(iterations),
    }
    if model_info["corr_alpha"] is not None and kind != "independence":
        diagnostics["Working correlation"] = model_info["corr_alpha"]
    quasi = _quasi_likelihood(fam_key, y, mu_hat)
    if quasi is not None:
        # Pan's quasi-likelihood under the independence model criterion, in
        # geepack's form: the penalty is the trace of the robust covariance
        # against the model-based information of the independence fit.
        mu_glm = lnk.inverse(X @ beta_glm + off)
        v_glm = fam.variance(mu_glm)
        w_glm = 1.0 / (v_glm * lnk.deriv(mu_glm) ** 2)
        phi_glm = float(np.sum((y - mu_glm) ** 2 / v_glm) / n)
        omega = (X.T * w_glm) @ X / phi_glm
        cic = float(np.trace(omega @ cov_sandwich))
        diagnostics["QIC"] = -2.0 * quasi + 2.0 * cic
        diagnostics["QICu"] = -2.0 * quasi + 2.0 * p
        diagnostics["Quasi-likelihood"] = quasi
        diagnostics["CIC"] = cic
    return EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def _offset_column(
    rows: pd.DataFrame, offset: Optional[str], exposure: Optional[str]
) -> np.ndarray:
    """``offset + log(exposure)`` on the rows the fit uses (zeros if none)."""
    out = np.zeros(len(rows))
    if offset is not None:
        out = out + pd.to_numeric(rows[offset], errors="raise").to_numpy(float)
    if exposure is not None:
        e = pd.to_numeric(rows[exposure], errors="raise").to_numpy(float)
        if np.any(e <= 0):
            raise DataInsufficient(
                f"gee: exposure column {exposure!r} has "
                f"{int(np.sum(e <= 0))} value(s) <= 0; the exposure enters "
                "as its logarithm and must be positive.",
                recovery_hint=(
                    "Drop those rows, or pass log(exposure) as offset= if "
                    "the column is already on the log scale."
                ),
                diagnostics={"column": exposure, "n_nonpositive": int(np.sum(e <= 0))},
            )
        out = out + np.log(e)
    if not np.all(np.isfinite(out)):
        raise DataInsufficient(
            "gee: the offset is not finite on every row.",
            diagnostics={"offset": offset, "exposure": exposure},
        )
    return out


def _quasi_likelihood(family: str, y: np.ndarray, mu: np.ndarray) -> Optional[float]:
    """Quasi-likelihood of the mean model at unit dispersion, or ``None``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "gaussian":
            q = -0.5 * (y - mu) ** 2
        elif family == "binomial":
            q = y * np.log(mu / (1.0 - mu)) + np.log(1.0 - mu)
        elif family == "poisson":
            q = y * np.log(mu) - mu
        elif family == "gamma":
            q = -y / mu - np.log(mu)
        elif family == "inverse_gaussian":
            q = -y / (2.0 * mu**2) + 1.0 / mu
        else:
            return None
    total = float(np.sum(q))
    return total if np.isfinite(total) else None


def _check_alpha(kind: str, a_hat: Any, m_max: int) -> None:
    """Refuse a working correlation that is not positive definite."""
    if kind == "exchangeable":
        lo = -1.0 / max(m_max - 1, 1)
        ok = lo < float(a_hat) < 1.0
    elif kind in ("ar1", "ar-m"):
        ok = abs(float(a_hat)) < 1.0
    elif kind == "unstructured":
        ok = bool(np.min(np.linalg.eigvalsh(np.asarray(a_hat))) > 1e-10)
    else:
        return
    if not ok:
        raise MethodIncompatibility(
            f"gee: the estimated {kind} working correlation is not positive "
            "definite.",
            recovery_hint=(
                "Use corstr='independence' (still consistent, with the same "
                "robust covariance) or a simpler structure."
            ),
            diagnostics={"corstr": kind},
        )
