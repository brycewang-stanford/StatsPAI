"""
Panel stochastic frontier estimation — :func:`xtfrontier`.

Implements five panel SFA designs:

* ``model='ti'``  — Pitt-Lee (1981) time-invariant: ``u_it = u_i``.
* ``model='tvd'`` — Battese-Coelli (1992) time-varying decay.
* ``model='bc95'`` — Battese-Coelli (1995) inefficiency effects.
* ``model='tfe'`` — Greene (2005) **True Fixed Effects**:
  ``y_it = alpha_i + x_it' beta + v_it + s * u_it``, with ``alpha_i`` as
  firm fixed effects (estimated via dummies) separately from inefficiency
  ``u_it ~ N^+(0, sigma_u^2)``.  Resolves the Pitt-Lee confound where
  unobserved firm heterogeneity was absorbed into ``u_i``.
* ``model='tre'`` — Greene (2005) **True Random Effects**:
  ``alpha_i ~ N(0, sigma_alpha^2)`` integrated out by Gauss-Hermite
  quadrature; ``u_it`` independent inefficiency.  Same identification
  as TFE but efficient when the RE assumption is reasonable.

Equivalent to Stata's::

    xtfrontier y x, ti
    xtfrontier y x, ti dist(tnormal)
    xtfrontier y x, tvd
    frontier y x, dist(tnormal) emean(z)      (BC95)

and R's ``frontier::sfa`` / ``sfaR::sfacross``.  TFE/TRE mirror Greene
(2005) "Reconsidering heterogeneity in panel data estimators of the
stochastic frontier model", *J. Econometrics* 126, 269-303.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .._deferred import minimize
from ..core._call_record import records_call
from ..core._collinear import drop_collinear_names
from ..core._label_guard import refuses_label_columns
from ..core._linalg import lstsq as _lstsq
from ..core._reframe import centred, joint_map
from . import _core as _fc
from .sfa import FrontierResult
from .sfa import frontier as _cs_frontier

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@records_call("xtfrontier")
@refuses_label_columns("x")
def xtfrontier(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id: str,
    time: Optional[str] = None,
    *,
    model: str = "ti",
    dist: str = "half-normal",
    cost: bool = False,
    emean: Optional[List[str]] = None,
    vce: str = "oim",
    cluster: Optional[str] = None,
    bias_correct: bool = False,
    n_quad: int = 24,
    maxiter: int = 500,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> FrontierResult:
    """Panel stochastic frontier estimator.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
    x : list of str
    id : str
        Panel unit identifier.
    time : str, optional
        Time variable (required for ``model='tvd'`` and recommended for
        all panel models; falls back to observation order otherwise).
    model : {'ti', 'tvd', 'bc95', 'tfe', 'tre'}
        ``'ti'``   Pitt-Lee (1981) time-invariant inefficiency.
        ``'tvd'``  Battese-Coelli (1992) time-varying decay.
        ``'bc95'`` Battese-Coelli (1995) inefficiency effects model
        (requires ``emean``).
        ``'tfe'``  Greene (2005) True Fixed Effects: unit dummies +
        cross-sectional composed error.  Recommended for T >= ~10.
        ``'tre'``  Greene (2005) True Random Effects:
        ``alpha_i ~ N(0, sigma_alpha^2)`` integrated out by
        Gauss-Hermite quadrature.
    dist : {'half-normal', 'truncated-normal'}
        For ``ti``, ``tvd``, ``tfe``, ``tre``.  BC95 always uses TN.
    cost : bool, default False
    emean : list of str, optional
        Required for ``model='bc95'``; inefficiency determinants ``z_it``.
    vce : {'oim', 'opg', 'robust', 'cluster'}, default 'oim'
        Variance-covariance estimator.  ``'oim'`` uses the inverse
        observed information.  ``'opg'`` is the outer product of
        gradients (BHHH).  ``'robust'`` is the sandwich
        ``H^-1 (S'S) H^-1`` over the ``G`` clusters times ``G / (G - 1)``.
        Passing ``cluster=`` implies cluster-robust SEs (Liang-Zeger 1986).
        Note: ``vce='bootstrap'`` is only available on the cross-sectional
        :func:`frontier`; for panel models use ``'robust'`` with
        ``cluster=id`` instead.
    cluster : str, optional
        Column name for cluster-robust SEs.  Defaults to ``id`` whenever
        ``vce != 'oim'`` (the natural grouping for panels).
    bias_correct : bool, default False
        TFE-only.  If True, applies Dhaene-Jochmans (2015) split-panel
        jackknife to reduce the O(1/T) incidental-parameters bias on
        ``beta`` and ``sigma_u``.
    n_quad : int, default 24
        TRE-only.  Number of Gauss-Hermite nodes used to integrate out
        ``alpha_i``.  Increase to 48 or 64 when ``sigma_alpha`` is large
        relative to ``sigma_v`` (large between-firm heterogeneity) so
        that the quadrature tails are not truncated.  A warning is
        emitted when the fitted ``sigma_alpha`` suggests insufficient
        tail coverage at the chosen ``n_quad``.
    maxiter, tol, alpha : see :func:`frontier`.

    Returns
    -------
    :class:`~statspai.frontier.FrontierResult`

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> rows = []
    >>> for fid in range(30):
    ...     u_i = rng.exponential(0.3)  # time-invariant inefficiency
    ...     for t in range(6):
    ...         log_k = rng.normal(0, 1)
    ...         log_l = rng.normal(0, 1)
    ...         v = rng.normal(0, 0.2)
    ...         log_y = 1.0 + 0.4 * log_k + 0.5 * log_l + v - u_i
    ...         rows.append(dict(firm=fid, year=t, log_y=log_y,
    ...                          log_k=log_k, log_l=log_l))
    >>> df = pd.DataFrame(rows)
    >>> res = sp.xtfrontier(
    ...     df, y="log_y", x=["log_k", "log_l"],
    ...     id="firm", time="year", model="ti")
    >>> type(res).__name__
    'FrontierResult'
    >>> eff = res.efficiency()
    >>> bool((eff > 0).all() and (eff <= 1.0 + 1e-8).all())
    True

    Notes
    -----
    **σ_u and σ_v conventions, and Stata scale diagnostics.**

    ``sigma_u`` and ``sigma_v`` in ``model_info`` are the underlying
    normal standard deviations of the half-normal inefficiency and the
    symmetric noise term, respectively. This matches R's
    ``frontier::sfa(... , truncNorm=FALSE, timeEffect=FALSE)`` to
    rel < 1e-4 on the production-frontier DGP in
    ``tests/r_parity/29_panel_sfa``.

    Stata's ``xtfrontier ..., ti`` reports ``e(sigma_u)`` and the
    intercept on its xtfrontier scale, while ``e(sigma_v)`` and the
    slope coefficients align closely on the parity DGP. For
    cross-language checks, compare the frontier slopes and treat the
    intercept / variance-component rows as backend-scale diagnostics.

    .. versionchanged:: 1.64.0
        Robust and clustered standard errors carry ``G / (G - 1)``.

    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        outcome or the covariates. ``model='tre'`` also takes Newton steps to
        the maximum: parameters move by up to about 1e-4 and standard errors by
        up to about 1e-3 relative.
        The bounds on ``eta`` follow the span of ``time``; they used to be
        (-2, 2) in any unit of time.
        A standard deviation estimated at zero now has a NaN standard error, a
        ``ConvergenceWarning`` and an entry in
        ``result.diagnostics["on_boundary"]``; the other standard errors hold
        it fixed.
    """
    model = model.lower()
    dist = dist.lower().replace("_", "-")

    if model not in {"ti", "tvd", "bc95", "tfe", "tre"}:
        raise ValueError(f"Unknown panel model: {model!r}.")
    if model == "tvd" and time is None:
        raise ValueError("model='tvd' requires a time variable.")

    if vce.lower() == "cluster":  # the sandwich with cluster= (default: id)
        vce = "robust"

    if model == "tfe":
        return _fit_tfe(
            data,
            y,
            x,
            id_col=id,
            time_col=time,
            dist=dist,
            cost=cost,
            vce=vce,
            cluster=cluster,
            bias_correct=bias_correct,
            maxiter=maxiter,
            tol=tol,
            alpha=alpha,
        )
    if model == "tre":
        return _fit_tre(
            data,
            y,
            x,
            id_col=id,
            time_col=time,
            dist=dist,
            cost=cost,
            vce=vce,
            cluster=cluster,
            n_quad=n_quad,
            maxiter=maxiter,
            tol=tol,
            alpha=alpha,
        )
    if model == "bc95":
        if emean is None:
            raise ValueError("model='bc95' requires emean=[...].")
        # Default BC95 cluster is the panel id (standard for applied papers).
        cl = cluster if cluster is not None else (id if vce != "oim" else None)
        return _fit_bc95(
            data,
            y,
            x,
            id_col=id,
            time_col=time,
            emean=emean,
            cost=cost,
            maxiter=maxiter,
            tol=tol,
            alpha=alpha,
            vce=vce,
            cluster=cl,
        )
    if dist not in {"half-normal", "truncated-normal"}:
        raise ValueError(f"dist={dist!r} not supported for panel model.")

    return _fit_ti_tvd(
        data,
        y,
        x,
        id_col=id,
        time_col=time,
        model=model,
        dist=dist,
        cost=cost,
        vce=vce,
        cluster=cluster,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# BC95 via cross-sectional TN + emean (u_it independent across t)
# ---------------------------------------------------------------------------


def _fit_bc95(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: Optional[str],
    emean: List[str],
    cost: bool,
    maxiter: int,
    tol: float,
    alpha: float,
    vce: str = "oim",
    cluster: Optional[str] = None,
) -> FrontierResult:
    """BC95: u_it ~ N^+(z_it' delta, sigma_u^2) independently.

    Estimated identically to cross-sectional truncated-normal with
    ``emean=z``; we then aggregate efficiency scores per panel unit.
    """
    res = _cs_frontier(
        data=data,
        y=y,
        x=x,
        dist="truncated-normal",
        cost=cost,
        emean=emean,
        vce=vce,
        cluster=cluster,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )
    res.model_info["model_type"] = (
        f"Panel Stochastic Frontier (BC95, {'Cost' if cost else 'Production'})"
    )
    res.model_info["panel_model"] = "bc95"
    # Aggregate unit-level mean efficiency as a convenience.
    idx = res.diagnostics.get("efficiency_index")
    if idx is not None:
        unit_ids = data.loc[idx, id_col].to_numpy()
        te = res.diagnostics["efficiency_bc"]
        unit_te = pd.Series(te, index=unit_ids).groupby(level=0).mean()
        res.diagnostics["efficiency_bc_unit_mean"] = unit_te
    return res


# ---------------------------------------------------------------------------
# Pitt-Lee TI and Battese-Coelli TVD
# ---------------------------------------------------------------------------


def _fit_ti_tvd(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: Optional[str],
    model: str,
    dist: str,
    cost: bool,
    maxiter: int,
    tol: float,
    alpha: float,
    vce: str = "oim",
    cluster: Optional[str] = None,
) -> FrontierResult:
    vce = vce.lower()
    if vce == "bootstrap":
        raise NotImplementedError(
            "vce='bootstrap' is not supported for panel models "
            "('ti'/'tvd'); the group log-likelihood structure makes "
            "row-level bootstrap invalid. Use vce='robust' (or "
            "vce='cluster' with cluster=id) for panel-robust SEs, or "
            "switch to the cross-sectional frontier() if a bootstrap "
            "is essential."
        )
    if vce not in {"oim", "opg", "robust"}:
        raise ValueError(f"Unknown vce={vce!r}.")
    if cluster is not None and vce == "oim":
        vce = "robust"
    # Default cluster for panel: the panel unit id (groups are units).
    cluster_effective = (
        cluster if cluster is not None else (id_col if vce != "oim" else None)
    )
    sign = 1 if cost else -1
    has_mu = dist == "truncated-normal"
    has_eta = model == "tvd"

    # ---- Data prep ----
    required = [y] + list(x) + [id_col]
    if time_col is not None:
        required.append(time_col)
    df = data[list(dict.fromkeys(required))].dropna().copy()
    df = df.sort_values(
        [id_col] + ([time_col] if time_col is not None else [])
    ).reset_index(drop=True)

    # As in sp.frontier: a dependent regressor leaves the likelihood flat, and
    # its standard errors were missing or rounding noise.
    x, _ = drop_collinear_names(df, x, "sp.xtfrontier", stacklevel=4)
    y_vec, X_mat, beta_names = _fc.build_design(df, y, x, add_constant=True)
    group_idx, time_vec, counts, unique_ids = _fc.group_panel(
        df, id_col=id_col, time_col=time_col
    )
    N = len(unique_ids)
    n = len(df)
    k_beta = X_mat.shape[1]

    # Precompute within-group last period T_i for TVD (relative time = t - T_i).
    # If time is unavailable, treat observations as sequence 1..T_i.
    if time_col is None:
        # Assign within-group rank (0, 1, ..., T_i-1); T_i = counts[i]-1 for last.
        rel_time = np.empty(n, dtype=float)
        for i in range(N):
            mask = group_idx == i
            Ti = int(mask.sum())
            rel_time[mask] = np.arange(Ti) - (Ti - 1)  # ranges (-(T_i-1), 0)
    else:
        # Use actual time minus last observed time per group.
        rel_time = np.empty(n, dtype=float)
        for i in range(N):
            mask = group_idx == i
            t_i = time_vec[mask]
            rel_time[mask] = t_i - t_i.max()

    # ---- Parameter layout: [beta, ln_sigma_v, ln_sigma_u, (mu), (eta)] ----
    k_total = k_beta + 2 + (1 if has_mu else 0) + (1 if has_eta else 0)
    idx_ln_sv = k_beta
    idx_ln_su = k_beta + 1
    idx_mu = k_beta + 2 if has_mu else None
    idx_eta = k_total - 1 if has_eta else None

    # Units near 1 for the optimiser: theta = D * theta_scaled + shift (see
    # frontier/sfa.py; D = 1 and shift = 0 for ordinary log data).
    raw_data = (y_vec, X_mat)
    f_x = centred(X_mat)
    T = joint_map(k_total, [(0, f_x)])
    X_mat = f_x.Z
    s_x = _fc.column_scales(X_mat)
    X_mat = X_mat / s_x
    c_y = _fc.outcome_scale(y_vec, X_mat)
    y_vec = y_vec / c_y
    D = np.ones(k_total)
    shift = np.zeros(k_total)
    D[:k_beta] = c_y / s_x
    shift[[idx_ln_sv, idx_ln_su]] = np.log(c_y)
    if idx_mu is not None:
        D[idx_mu] = c_y
    c_t = 1.0
    if idx_eta is not None:
        c_t = _fc.unit_scale(float(np.max(np.abs(rel_time))), 1.0, 2.0**5)
        rel_time = rel_time / c_t
        D[idx_eta] = 1.0 / c_t

    param_names = list(beta_names) + ["ln_sigma_v", "ln_sigma_u"]
    if has_mu:
        param_names.append("mu")
    if has_eta:
        param_names.append("eta")

    # ---- LL ----

    def compute_a(eta: float) -> np.ndarray:
        """a_it = exp(-eta * (t - T_i))."""
        if not has_eta:
            return np.ones(n)
        return np.exp(-eta * rel_time)

    def per_group_loglik(theta: np.ndarray) -> np.ndarray:
        """Return the length-N vector of group log-likelihoods."""
        beta = theta[:k_beta]
        sigma_v = float(np.exp(theta[idx_ln_sv]))
        sigma_u = float(np.exp(theta[idx_ln_su]))
        mu_scalar = float(theta[idx_mu]) if has_mu else 0.0
        eta = float(theta[idx_eta]) if has_eta else 0.0
        a_vec = compute_a(eta)
        eps = y_vec - X_mat @ beta
        # Aggregates per group (using bincount for speed).
        # C_i = sum a_it^2 ; A_i = sum a_it * eps_it ; ||e_i||^2 = sum eps_it^2
        w_sq = a_vec**2
        C_i = np.bincount(group_idx, weights=w_sq, minlength=N)
        A_i = np.bincount(group_idx, weights=a_vec * eps, minlength=N)
        norm_eps = np.bincount(group_idx, weights=eps**2, minlength=N)
        # SSW_i^{(a)} = ||e_i||^2 - C_i * (A_i/C_i)^2 = ||e_i||^2 - A_i^2/C_i.
        C_safe = np.where(C_i > 0, C_i, np.nan)
        eps_tilde = A_i / C_safe
        ssw_a = norm_eps - A_i**2 / C_safe
        T_i = counts
        # sigma_star^2 = sigma_v^2 sigma_u^2 / (C_i sigma_u^2 + sigma_v^2)
        denom = C_i * sigma_u**2 + sigma_v**2
        sigma_star2 = sigma_v**2 * sigma_u**2 / denom
        sigma_star = np.sqrt(sigma_star2)
        mu_star = (sign * sigma_u**2 * A_i + sigma_v**2 * mu_scalar) / denom
        a = mu_star / sigma_star
        if has_mu:
            # truncated-normal prior on u_i
            # -log Phi(mu/sigma_u): normalization of truncation
            # Contribution of eps-tilde quadratic: -C_i (eps~ - sign mu)^2 / (2 denom)
            b = mu_scalar / sigma_u
            term_eps = -C_i * (eps_tilde - sign * mu_scalar) ** 2 / (2.0 * denom)
            log_trunc = float(_fc._log_phi_cdf(np.array([b], dtype=float))[0])
        else:
            # Half-normal prior (mu=0): -log Phi(0) = log 2 -> + log 2 in LL.
            b = 0.0
            term_eps = -C_i * eps_tilde**2 / (2.0 * denom)
            log_trunc = -np.log(2.0)  # so -log_trunc below adds +log 2
        common = (
            -T_i / 2.0 * np.log(2.0 * np.pi)
            - T_i * np.log(sigma_v)
            + np.log(sigma_star)
            - np.log(sigma_u)
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            plain = (
                common
                - ssw_a / (2.0 * sigma_v**2)
                - log_trunc
                + term_eps
                + _fc._log_phi_cdf(a)
            )
            if not (has_mu and b < 0.0):
                return np.asarray(plain, dtype=float)
            # mu < 0 with a < 0: the squares inside log Phi(a) and
            # log Phi(b) cancel term_eps exactly (term_eps - (a^2 - b^2)/2
            # = -C_i eps~^2 / (2 sigma_v^2)), so they are left out instead
            # of subtracted; the plain sum kept a few digits as sigma_u -> 0.
            tail = a < 0.0
            stable = (
                common
                - norm_eps / (2.0 * sigma_v**2)
                + _fc._log_phi_cdf_scaled(np.where(tail, a, 0.0))
                - float(_fc._log_phi_cdf_scaled(np.array([b], dtype=float))[0])
            )
        return np.asarray(np.where(tail, stable, plain), dtype=float)

    def neg_loglik(theta: np.ndarray) -> float:
        if not np.all(np.isfinite(theta)):
            return 1e20
        sigma_v = float(np.exp(theta[idx_ln_sv]))
        sigma_u = float(np.exp(theta[idx_ln_su]))
        if sigma_v <= 1e-8 or sigma_u <= 1e-8 or sigma_v > 1e6 or sigma_u > 1e6:
            return 1e20
        ll_group = per_group_loglik(theta)
        if not np.isfinite(ll_group).all():
            return 1e20
        return -float(ll_group.sum())

    # ---- Starting values ----

    beta0, _, _, _ = _lstsq(X_mat, y_vec, rcond=None)
    resid0 = y_vec - X_mat @ beta0
    sigma0 = float(max(np.std(resid0), 1e-3))
    ln_sv0 = np.log(sigma0 * 0.5)
    ln_su0 = np.log(sigma0 * 0.5)
    theta0 = np.concatenate([beta0, [ln_sv0, ln_su0]])
    if has_mu:
        theta0 = np.concatenate([theta0, [0.0]])
    if has_eta:
        theta0 = np.concatenate([theta0, [0.0]])

    # Bounds
    bounds = []
    for _ in range(k_beta):
        bounds.append((-1e6, 1e6))
    bounds.append((-12.0, 5.0))  # ln_sigma_v
    bounds.append((-12.0, 5.0))  # ln_sigma_u
    if has_mu:
        bounds.append((-50.0, 50.0))
    if has_eta:
        # exp(-eta * t) may change by e^50 over the span of time, whatever the
        # unit of time.
        eta_max = 50.0 / max(float(np.max(np.abs(rel_time))), 1e-300)
        bounds.append((-eta_max, eta_max))

    result = minimize(
        neg_loglik,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    theta_hat = result.x
    ll_val = -neg_loglik(theta_hat)

    # Multi-start: the Pitt-Lee likelihood for short-T panels can be
    # mildly multimodal in (ln_sigma_v, ln_sigma_u). The default start
    # at ln_sigma_v = ln_sigma_u = ln(sigma0 * 0.5) is biased towards
    # the lower-sigma_u mode. Sweep a small set of alternative starts
    # along the ln_sigma_u axis and keep whichever optimum has the
    # highest log-likelihood. This closes the gap to Stata's
    # xtfrontier ti on the parity DGP (tests/r_parity/29_panel_sfa).
    if model == "ti" and not (has_mu or has_eta):
        for alt_ln_su in (
            np.log(sigma0 * 0.25),
            np.log(sigma0 * 1.0),
            np.log(sigma0 * 2.0),
            np.log(max(sigma0, 0.5) * 2.5),
        ):
            alt_theta0 = theta0.copy()
            alt_theta0[idx_ln_su] = float(alt_ln_su)
            try:
                alt_res = minimize(
                    neg_loglik,
                    alt_theta0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
                )
                alt_ll = -neg_loglik(alt_res.x)
                if np.isfinite(alt_ll) and alt_ll > ll_val:
                    theta_hat = alt_res.x
                    ll_val = alt_ll
                    result = alt_res
            except (
                FloatingPointError,
                OverflowError,
                ValueError,
                np.linalg.LinAlgError,
            ):
                continue

    # Finish the quasi-Newton search with Newton steps (see frontier/sfa.py).
    theta_s, at_optimum = _fc.finish_mle(
        neg_loglik, theta0, theta_hat, bounds, maxiter, tol, "sp.xtfrontier"
    )
    on_boundary = _fc.sigmas_on_boundary(
        neg_loglik,
        theta_s,
        {"ln_sigma_v": idx_ln_sv, "ln_sigma_u": idx_ln_su},
        bounds,
        "sp.xtfrontier",
    )
    ll_val = -neg_loglik(theta_s) - n * np.log(c_y)
    theta_hat = D * theta_s + shift
    if T is not None:
        theta_hat = T @ theta_hat

    beta_hat = theta_hat[:k_beta]
    sigma_v = float(np.exp(theta_hat[idx_ln_sv]))
    sigma_u = float(np.exp(theta_hat[idx_ln_su]))
    mu_hat = float(theta_hat[idx_mu]) if has_mu else 0.0
    eta_hat = float(theta_hat[idx_eta]) if has_eta else 0.0
    a_vec = compute_a(eta_hat * c_t)

    # SE (Richardson-extrapolated Hessian; see frontier/sfa.py)
    H_s = _fc.richardson_hessian(neg_loglik, theta_s)
    H = _fc.unscale_matrix(H_s, 1.0 / D)
    if vce == "oim":
        vcov_s = _fc.safe_invert_hessian(H_s, on_boundary.values())
    else:
        group_scores = _fc.per_obs_scores(per_group_loglik, theta_s)
        # per_group_loglik returns shape (N,) so group_scores is (N, k).
        if vce == "opg":
            OPG = group_scores.T @ group_scores
            vcov_s = _fc.safe_invert_hessian(OPG, on_boundary.values())
        else:  # robust or cluster
            if cluster_effective is None or cluster_effective == id_col:
                # Groups already = panel units; score summation is identity.
                vcov_s = _fc.robust_vcov(
                    H_s, group_scores, cluster_idx=None, fixed=on_boundary.values()
                )
            else:
                # Re-cluster groups into meta-clusters.
                meta = df.groupby(id_col)[cluster_effective].first()
                meta_idx = pd.Categorical(meta.values).codes.astype(int)
                vcov_s = _fc.robust_vcov(
                    H_s, group_scores, cluster_idx=meta_idx, fixed=on_boundary.values()
                )
    vcov = _fc.unscale_matrix(vcov_s, D)
    if T is not None:
        back = np.linalg.inv(T)
        H, vcov = back.T @ H @ back, T @ vcov @ T.T
    se = _fc.std_errors(vcov)

    # Posterior E[u_i | e_i] using derived formulas, in the units of the data
    y_vec, X_mat = raw_data
    eps_hat = y_vec - X_mat @ beta_hat
    w_sq = a_vec**2
    C_i = np.bincount(group_idx, weights=w_sq, minlength=N)
    A_i = np.bincount(group_idx, weights=a_vec * eps_hat, minlength=N)
    denom = C_i * sigma_u**2 + sigma_v**2
    sigma_star = np.sqrt(sigma_v**2 * sigma_u**2 / denom)
    mu_star = (sign * sigma_u**2 * A_i + sigma_v**2 * mu_hat) / denom

    E_u_i = _fc._posterior_truncnormal_mean(mu_star, sigma_star)
    TE_bc_i = _fc._battese_coelli_te(mu_star, sigma_star)

    # Unit-level and observation-level efficiencies
    # Obs-level: u_it = a_it * u_i, so
    # TE_it = exp(-a_it * u_i) ~= exp(-a_it * E[u_i|e_i]).
    # Using JLMS: TE_jlms_obs = exp(-a_it * E_u_i[group_idx])
    E_u_obs = a_vec * E_u_i[group_idx]
    TE_jlms_obs = np.clip(np.exp(-E_u_obs), 0.0, 1.0)
    # For BC: compute E[exp(-a_it u_i)|e_i] where u_i ~ N+(mu*, sigma*^2).
    # MGF-type formula: E[exp(-c*X)] with X ~ N+(mu, sigma^2) =
    #   exp(-c*mu + 0.5 c^2 sigma^2) * Phi(mu/sigma - c*sigma) / Phi(mu/sigma).
    # Vectorized via group_idx expansion (avoids O(n) Python loop).
    mu_star_obs = mu_star[group_idx]
    sigma_star_obs = sigma_star[group_idx]
    c = a_vec
    TE_bc_obs = np.exp(_fc._log_truncnormal_exp_moment(mu_star_obs, sigma_star_obs, c))
    TE_bc_obs = np.clip(TE_bc_obs, 0.0, 1.0)
    # Conditional mode M[u_i|e_i] = max(0, mu*_i), scaled by a_it as Stata
    # ``predict, m`` does; and Stata's ``predict, te`` = E[exp(-s a_it u_i)],
    # which for a cost frontier is E[exp(a_it u_i)|e_i] >= 1.
    U_mode_obs = a_vec * np.maximum(mu_star, 0.0)[group_idx]
    if sign == -1:
        TE_bc_stata_obs = TE_bc_obs
    else:
        TE_bc_stata_obs = _fc.truncnormal_exp_moment(
            mu_star_obs, sigma_star_obs, -a_vec
        )

    params = pd.Series(theta_hat, index=param_names)
    std_errors = pd.Series(se, index=param_names)
    std_errors[list(on_boundary)] = np.nan

    sigma2_total = sigma_v**2 + sigma_u**2
    return FrontierResult(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": (
                f"Panel Stochastic Frontier ({model.upper()}, "
                f"{'Cost' if cost else 'Production'})"
            ),
            "method": f"Panel ML ({model}, {dist})",
            "panel_model": model,
            "inefficiency_dist": dist,
            "vce": (
                vce if cluster_effective is None else f"cluster({cluster_effective})"
            ),
            "cost": cost,
            "sign": sign,
            "te_method": "bc",
            "sigma_v": sigma_v,
            "sigma_u": sigma_u,
            "lambda": sigma_u / sigma_v if sigma_v > 0 else np.nan,
            "gamma": sigma_u**2 / sigma2_total,
            "mu": mu_hat if has_mu else None,
            "eta": eta_hat if has_eta else None,
            "mean_efficiency_bc": float(np.mean(TE_bc_obs)),
            "mean_efficiency_jlms": float(np.mean(TE_jlms_obs)),
            "mean_unit_efficiency_bc": float(np.mean(TE_bc_i)),
            "converged": bool(result.success) and at_optimum,
        },
        data_info={
            "n_obs": n,
            "n_units": N,
            "dep_var": y,
            "regressors": list(x),
            "id_col": id_col,
            "time_col": time_col,
            "df_resid": max(n - k_total, 1),
        },
        diagnostics={
            "log_likelihood": float(ll_val),
            "on_boundary": list(on_boundary),
            "aic": float(-2.0 * ll_val + 2.0 * k_total),
            "bic": float(-2.0 * ll_val + np.log(n) * k_total),
            "sigma_u": sigma_u,
            "sigma_v": sigma_v,
            "efficiency_bc": TE_bc_obs,  # per observation
            "efficiency_jlms": TE_jlms_obs,
            "inefficiency_jlms": E_u_obs,
            "efficiency_mode": np.exp(-U_mode_obs),
            "inefficiency_mode": U_mode_obs,
            "efficiency_bc_stata": TE_bc_stata_obs,
            "efficiency_bc_unit": pd.Series(TE_bc_i, index=unique_ids, name="te_bc"),
            "efficiency_jlms_unit": pd.Series(
                np.clip(np.exp(-E_u_i), 0.0, 1.0),
                index=unique_ids,
                name="te_jlms",
            ),
            "unit_ids": np.asarray(unique_ids),
            "group_idx": group_idx,
            "eps": eps_hat,
            "a_it": a_vec,
            "sigma_u_i": np.full(n, sigma_u),
            "sigma_v_i": np.full(n, sigma_v),
            "mu_i": np.full(n, mu_hat),
            "efficiency_index": df.index.to_numpy(),
            "hessian": H,
            "vcov": vcov,
        },
    )


# ---------------------------------------------------------------------------
# Greene (2005) True Fixed Effects (TFE)
# ---------------------------------------------------------------------------


def _fit_tfe(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: Optional[str],
    dist: str,
    cost: bool,
    vce: str,
    cluster: Optional[str],
    maxiter: int,
    tol: float,
    alpha: float,
    bias_correct: bool = False,
) -> FrontierResult:
    """True Fixed Effects SFA (Greene 2005): firm dummies + composed error.

    y_it = alpha_i + x_it' beta + v_it + sign * u_it,
    with u_it ~ N^+(0, sigma_u^2) independent, v_it ~ N(0, sigma_v^2).
    Firm effects estimated as N-1 dummies (reference firm absorbed in
    constant).  Incidental-parameters concern mild for moderate T.
    """
    required = [y] + list(x) + [id_col]
    if time_col is not None:
        required.append(time_col)
    if cluster is not None and cluster not in required:
        required.append(cluster)
    df = data[list(dict.fromkeys(required))].dropna().copy()
    df = df.sort_values(
        [id_col] + ([time_col] if time_col is not None else [])
    ).reset_index(drop=True)

    # Build firm-dummy columns (drop first for identification, keep cons).
    dummies = pd.get_dummies(
        df[id_col], prefix=f"_{id_col}", drop_first=True, dtype=float
    )
    extended_x = list(x) + list(dummies.columns)
    df_ext = pd.concat(
        [df.drop(columns=dummies.columns, errors="ignore"), dummies], axis=1
    )

    # Delegate to cross-sectional frontier() — it returns a FrontierResult.
    res = _cs_frontier(
        data=df_ext,
        y=y,
        x=extended_x,
        dist=dist,
        cost=cost,
        vce=vce,
        cluster=id_col if cluster is None and vce.lower() != "oim" else cluster,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )
    res.model_info["model_type"] = (
        f"Panel Stochastic Frontier (TFE, {'Cost' if cost else 'Production'})"
    )
    res.model_info["method"] = (
        f"Greene 2005 TFE ({dist}, N={df[id_col].nunique()} dummies)"
    )
    res.model_info["panel_model"] = "tfe"
    res.data_info["id_col"] = id_col
    res.data_info["time_col"] = time_col
    res.data_info["n_units"] = df[id_col].nunique()
    # Strip the N-1 firm-dummy param names from the public-facing regressors.
    res.data_info["regressors"] = list(x)

    if not bias_correct:
        return res

    # ------------------------------------------------------------------
    # Dhaene-Jochmans (2015) split-panel jackknife bias correction:
    #   theta_BC = 2 * theta_full - (theta_first_half + theta_second_half) / 2
    # Cuts O(1/T) incidental-parameter bias.  Requires time_col to split.
    # ------------------------------------------------------------------
    if time_col is None:
        raise ValueError("bias_correct=True requires a time variable for split.")
    times = np.sort(df[time_col].unique())
    half = len(times) // 2
    if half < 2:
        raise ValueError(
            "Need at least 4 time periods per unit for split-panel jackknife."
        )
    times_first = set(times[:half])
    times_second = set(times[half:])
    mask1 = df[time_col].isin(times_first)
    mask2 = df[time_col].isin(times_second)

    # Unit-level guard: for unbalanced / short panels, a unit may land in
    # one half with only 1 observation, which makes the firm-dummy TFE
    # likelihood degenerate (the dummy absorbs the single residual
    # perfectly, sigma collapses). Refuse to bias-correct in that case
    # rather than silently emit nonsense.
    t_per_unit_1 = df.loc[mask1.values].groupby(id_col).size()
    t_per_unit_2 = df.loc[mask2.values].groupby(id_col).size()
    min_t1 = int(t_per_unit_1.min()) if len(t_per_unit_1) else 0
    min_t2 = int(t_per_unit_2.min()) if len(t_per_unit_2) else 0
    if min_t1 < 2 or min_t2 < 2:
        import warnings as _warnings

        _warnings.warn(
            f"bias_correct=True: at least one unit has T_i<2 in a "
            f"half-panel (min_T first={min_t1}, second={min_t2}); "
            "skipping Dhaene-Jochmans jackknife to avoid degenerate fit. "
            "Use a longer/more balanced panel for unbiased correction.",
            RuntimeWarning,
            stacklevel=2,
        )
        res.model_info["bias_correct"] = "skipped (degenerate half-panel, min_T<2)"
        return res

    df1 = df_ext[mask1.values].reset_index(drop=True)
    df2 = df_ext[mask2.values].reset_index(drop=True)
    # Refit on each half.
    res1 = _cs_frontier(
        df1,
        y=y,
        x=extended_x,
        dist=dist,
        cost=cost,
        vce="oim",
        cluster=None,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )
    res2 = _cs_frontier(
        df2,
        y=y,
        x=extended_x,
        dist=dist,
        cost=cost,
        vce="oim",
        cluster=None,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
    )
    # Guard against degenerate splits: if either half's ln_sigma parameter
    # sits on *either* optimizer bound, BC on that parameter is untrustworthy
    # (documented DJ caveat for very short T). Upper bound catches the
    # sigma-explode case where a unit dummy absorbs all signal.
    corrected = {}
    for name in list(x):
        if name in res1.params.index and name in res2.params.index:
            full = res.params[name]
            avg = 0.5 * (res1.params[name] + res2.params[name])
            corrected[name] = 2.0 * full - avg

    sigma_bound_low = -11.5
    sigma_bound_high = 4.5  # optimizer caps ln_sigma at 5.0
    sigmas_ok = True
    for name in ("ln_sigma_v", "ln_sigma_u"):
        for r in (res1, res2):
            # the bounds hold in the units the optimiser worked in
            p = r.params[name] - np.log(r.diagnostics["outcome_scale"])
            if p < sigma_bound_low or p > sigma_bound_high:
                sigmas_ok = False
    if sigmas_ok:
        for name in ("ln_sigma_v", "ln_sigma_u"):
            full = res.params[name]
            avg = 0.5 * (res1.params[name] + res2.params[name])
            corrected[name] = 2.0 * full - avg
    # Overwrite in-place (keep SE from full-panel numerical Hessian).
    for k, v in corrected.items():
        res.params[k] = v
    res.model_info["bias_correct"] = "Dhaene-Jochmans 2015 split-panel jackknife" + (
        "" if sigmas_ok else " (sigmas skipped: split on bound)"
    )
    return res


# ---------------------------------------------------------------------------
# Greene (2005) True Random Effects (TRE) with Gauss-Hermite quadrature
# ---------------------------------------------------------------------------


def _fit_tre(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: Optional[str],
    dist: str,
    cost: bool,
    vce: str,
    cluster: Optional[str],
    maxiter: int,
    tol: float,
    alpha: float,
    n_quad: int = 24,
) -> FrontierResult:
    """True Random Effects SFA (Greene 2005) via Gauss-Hermite quadrature.

    y_it = alpha_i + x_it' beta + v_it + sign * u_it,
    alpha_i ~ N(0, sigma_alpha^2), v_it ~ N(0, sigma_v^2),
    u_it ~ N^+(0, sigma_u^2)  (half-normal; support for truncated-normal
    omitted here — BC95 is the recommended route when inefficiency has
    covariate-varying mean).

    Integrates alpha_i out of the group likelihood via n_quad-node
    Gauss-Hermite quadrature.
    """
    if dist not in {"half-normal", "exponential"}:
        raise ValueError(
            "TRE currently supports dist in {'half-normal', 'exponential'}. "
            "For inefficiency determinants use model='bc95'."
        )
    sign = 1 if cost else -1

    required = [y] + list(x) + [id_col]
    if time_col is not None:
        required.append(time_col)
    if cluster is not None and cluster not in required:
        required.append(cluster)
    df = data[list(dict.fromkeys(required))].dropna().copy()
    df = df.sort_values(
        [id_col] + ([time_col] if time_col is not None else [])
    ).reset_index(drop=True)

    # As in sp.frontier: a dependent regressor leaves the likelihood flat, and
    # its standard errors were missing or rounding noise.
    x, _ = drop_collinear_names(df, x, "sp.xtfrontier", stacklevel=4)
    y_vec, X_mat, beta_names = _fc.build_design(df, y, x, add_constant=True)
    group_idx, _, counts, unique_ids = _fc.group_panel(df, id_col, time_col)
    N = len(unique_ids)
    n = len(df)
    k_beta = X_mat.shape[1]

    # Gauss-Hermite quadrature nodes/weights (weight exp(-x^2), Sum w = sqrt(pi)).
    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)

    # Parameter layout: [beta, ln_sigma_v, ln_sigma_u, ln_sigma_alpha]
    k_total = k_beta + 3
    param_names = list(beta_names) + ["ln_sigma_v", "ln_sigma_u", "ln_sigma_alpha"]

    # Units near 1 for the optimiser (see frontier/sfa.py).
    raw_data = (y_vec, X_mat)
    f_x = centred(X_mat)
    T = joint_map(k_total, [(0, f_x)])
    X_mat = f_x.Z
    s_x = _fc.column_scales(X_mat)
    X_mat = X_mat / s_x
    c_y = _fc.outcome_scale(y_vec, X_mat)
    y_vec = y_vec / c_y
    D = np.concatenate([c_y / s_x, np.ones(3)])
    shift = np.concatenate([np.zeros(k_beta), np.full(3, np.log(c_y))])

    def per_group_loglik(theta: np.ndarray) -> np.ndarray:
        beta = theta[:k_beta]
        sigma_v = float(np.exp(theta[k_beta]))
        sigma_u = float(np.exp(theta[k_beta + 1]))
        sigma_alpha = float(np.exp(theta[k_beta + 2]))
        eps = y_vec - X_mat @ beta  # (n,)

        alpha_shifts = sigma_alpha * np.sqrt(2.0) * nodes  # (n_quad,)
        # Shift eps by each alpha_k: shape (n_quad, n)
        eps_shifted = eps[None, :] - alpha_shifts[:, None]
        sigma_v_grid = np.full(eps_shifted.shape, sigma_v, dtype=float)
        sigma_u_grid = np.full(eps_shifted.shape, sigma_u, dtype=float)

        if dist == "half-normal":
            log_f = _fc.loglik_halfnormal(eps_shifted, sigma_v_grid, sigma_u_grid, sign)
        else:
            log_f = _fc.loglik_exponential(
                eps_shifted, sigma_v_grid, sigma_u_grid, sign
            )
        # Sum log-f within each group, per quadrature node → (n_quad, N).
        log_f_group = np.zeros((n_quad, N))
        for k in range(n_quad):
            log_f_group[k] = np.bincount(group_idx, weights=log_f[k], minlength=N)
        log_contrib = np.log(weights)[:, None] + log_f_group  # (n_quad, N)
        # scipy logsumexp handles the all-(-inf) corner (returns -inf rather
        # than NaN from exp(-inf - (-inf)) = exp(nan) in a hand-rolled form).
        ll_group = logsumexp(log_contrib, axis=0) - 0.5 * np.log(np.pi)
        return np.asarray(ll_group, dtype=float)

    def neg_loglik(theta: np.ndarray) -> float:
        if not np.all(np.isfinite(theta)):
            return 1e20
        sigma_v = float(np.exp(theta[k_beta]))
        sigma_u = float(np.exp(theta[k_beta + 1]))
        sigma_alpha = float(np.exp(theta[k_beta + 2]))
        if any(s <= 1e-8 or s > 1e6 for s in (sigma_v, sigma_u, sigma_alpha)):
            return 1e20
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll_group = per_group_loglik(theta)
        if not np.isfinite(ll_group).all():
            return 1e20
        return -float(ll_group.sum())

    # Starting values: OLS for beta, half residual std for sigma_v and sigma_u,
    # between-unit variance for sigma_alpha.
    beta0, _, _, _ = _lstsq(X_mat, y_vec, rcond=None)
    resid0 = y_vec - X_mat @ beta0
    sigma0 = max(float(np.std(resid0)), 1e-3)
    # Split residual variance between alpha, v, u (rough heuristic).
    ln_sv0 = np.log(sigma0 * 0.4)
    ln_su0 = np.log(sigma0 * 0.4)
    # Between-unit variance estimate.
    group_means = np.bincount(group_idx, weights=resid0, minlength=N) / counts
    between_sd = max(float(np.std(group_means)), 1e-3)
    ln_sa0 = np.log(between_sd)
    theta0 = np.concatenate([beta0, [ln_sv0, ln_su0, ln_sa0]])

    bounds = [(-1e6, 1e6)] * k_beta + [(-12.0, 5.0)] * 3

    result = minimize(
        neg_loglik,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
    )
    theta_s, at_optimum = _fc.finish_mle(
        neg_loglik, theta0, result.x, bounds, maxiter, tol, "sp.xtfrontier"
    )
    on_boundary = _fc.sigmas_on_boundary(
        neg_loglik,
        theta_s,
        {
            "ln_sigma_v": k_beta,
            "ln_sigma_u": k_beta + 1,
            "ln_sigma_alpha": k_beta + 2,
        },
        bounds,
        "sp.xtfrontier",
    )
    ll_val = -neg_loglik(theta_s) - n * np.log(c_y)
    theta_hat = D * theta_s + shift
    if T is not None:
        theta_hat = T @ theta_hat

    sigma_v = float(np.exp(theta_hat[k_beta]))
    sigma_u = float(np.exp(theta_hat[k_beta + 1]))
    sigma_alpha = float(np.exp(theta_hat[k_beta + 2]))

    # Tail-coverage warning: Gauss-Hermite quadrature covers
    # |alpha| < sqrt(2)*node_max * sigma_alpha in absolute units.
    # For n_quad=24 the coverage is ~7.6 * sigma_alpha — enough for
    # typical applications. It becomes marginal when:
    #   (a) n_quad is small (<16), geometry alone is too tight; OR
    #   (b) heterogeneity ratio sigma_alpha / sigma_v is large (>5),
    #       meaning between-firm variance dominates noise and the
    #       posterior over alpha|e_i is broad — needing more tail mass.
    # Either condition gets a warning so users can bump n_quad.
    node_max = float(nodes.max())
    tail_span_sigma_alpha = np.sqrt(2.0) * node_max  # in sigma_alpha units
    het_ratio = sigma_alpha / max(sigma_v, 1e-12)
    geometry_tight = n_quad < 16
    heterogeneity_large = het_ratio > 5.0 and n_quad < 48
    if geometry_tight or heterogeneity_large:
        import warnings as _warnings

        _warnings.warn(
            f"TRE Gauss-Hermite quadrature may be under-resolved: "
            f"n_quad={n_quad}, coverage={tail_span_sigma_alpha:.1f} "
            f"sigma_alpha, sigma_alpha/sigma_v={het_ratio:.2f} "
            f"(fitted sigma_alpha={sigma_alpha:.3g}, sigma_v={sigma_v:.3g}). "
            f"{'Large heterogeneity ratio' if heterogeneity_large else 'Small n_quad'} "
            "suggests bumping n_quad to 48 or 64 and re-fitting.",
            UserWarning,
            stacklevel=3,
        )

    # SE via numerical Hessian, with optional vce='opg'/'robust'
    H_s = _fc.richardson_hessian(neg_loglik, theta_s)
    H = _fc.unscale_matrix(H_s, 1.0 / D)
    vce_l = vce.lower()
    if vce_l == "oim":
        vcov_s = _fc.safe_invert_hessian(H_s, on_boundary.values())
    else:
        group_scores = _fc.per_obs_scores(per_group_loglik, theta_s)
        if vce_l == "opg":
            vcov_s = _fc.safe_invert_hessian(
                group_scores.T @ group_scores, on_boundary.values()
            )
        else:
            cluster_effective = cluster if cluster is not None else id_col
            if cluster_effective == id_col:
                vcov_s = _fc.robust_vcov(
                    H_s, group_scores, cluster_idx=None, fixed=on_boundary.values()
                )
            else:
                meta = df.groupby(id_col)[cluster_effective].first()
                meta_idx = pd.Categorical(meta.values).codes.astype(int)
                vcov_s = _fc.robust_vcov(
                    H_s, group_scores, cluster_idx=meta_idx, fixed=on_boundary.values()
                )
    vcov = _fc.unscale_matrix(vcov_s, D)
    if T is not None:
        back = np.linalg.inv(T)
        H, vcov = back.T @ H @ back, T @ vcov @ T.T
    se = _fc.std_errors(vcov)

    # TRE efficiency: for simplicity the marginal E[exp(-u_it)] is reported
    # as a single scalar broadcast to all observations. The proper
    # posterior-conditional score E[exp(-u_it) | e_i] (integrating alpha
    # out) is not implemented here — doing so would require a second
    # Gauss-Hermite pass per observation. Users calling
    # ``res.efficiency()`` on a TRE result therefore see *constant*
    # scores; we surface a warning from summary()/efficiency() via the
    # ``panel_model='tre'`` flag in model_info.
    beta_hat = theta_hat[:k_beta]
    y_vec, X_mat = raw_data
    eps_hat = y_vec - X_mat @ beta_hat
    E_u_marg = sigma_u * np.sqrt(2.0 / np.pi) if dist == "half-normal" else sigma_u
    TE_jlms_obs = np.full(n, np.exp(-E_u_marg))
    if dist == "half-normal":
        from .._deferred import stats as _st

        TE_bc_obs = 2.0 * np.exp(sigma_u**2 / 2.0) * _st.norm.cdf(-sigma_u)
    else:
        TE_bc_obs = 1.0 / (1.0 + sigma_u)
    TE_bc_obs = np.full(n, np.clip(TE_bc_obs, 0.0, 1.0))

    params = pd.Series(theta_hat, index=param_names)
    std_errors = pd.Series(se, index=param_names)
    std_errors[list(on_boundary)] = np.nan

    sigma2_v_u = sigma_v**2 + sigma_u**2
    return FrontierResult(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": (
                f"Panel Stochastic Frontier (TRE, "
                f"{'Cost' if cost else 'Production'})"
            ),
            "method": f"Greene 2005 TRE ({dist}, n_quad={n_quad})",
            "panel_model": "tre",
            "inefficiency_dist": dist,
            "cost": cost,
            "sign": sign,
            "te_method": "bc",
            "sigma_v": sigma_v,
            "sigma_u": sigma_u,
            "sigma_alpha": sigma_alpha,
            "lambda": sigma_u / sigma_v if sigma_v > 0 else np.nan,
            "gamma": sigma_u**2 / sigma2_v_u,
            "mean_efficiency_bc": float(np.mean(TE_bc_obs)),
            "mean_efficiency_jlms": float(np.mean(TE_jlms_obs)),
            "converged": bool(result.success) and at_optimum,
            "vce": (
                vce_l
                if (cluster is None or cluster == id_col)
                else f"cluster({cluster})"
            ),
            # Tell FrontierResult.efficiency() / summary() that per-obs
            # efficiency is a broadcast marginal, not a posterior score,
            # so callers can be warned rather than silently read a
            # constant vector.
            "efficiency_kind": "tre_marginal",
            "efficiency_note": (
                "TRE reports marginal E[exp(-u)] broadcast to all obs; "
                "posterior E[exp(-u)|e_i] integration not implemented."
            ),
        },
        data_info={
            "n_obs": n,
            "n_units": N,
            "dep_var": y,
            "regressors": list(x),
            "id_col": id_col,
            "time_col": time_col,
            "df_resid": max(n - k_total, 1),
        },
        diagnostics={
            "log_likelihood": float(ll_val),
            "on_boundary": list(on_boundary),
            "aic": float(-2.0 * ll_val + 2.0 * k_total),
            "bic": float(-2.0 * ll_val + np.log(n) * k_total),
            "sigma_u": sigma_u,
            "sigma_v": sigma_v,
            "sigma_alpha": sigma_alpha,
            "efficiency_bc": TE_bc_obs,
            "efficiency_jlms": TE_jlms_obs,
            "efficiency_index": df.index.to_numpy(),
            "sigma_u_i": np.full(n, sigma_u),
            "sigma_v_i": np.full(n, sigma_v),
            "mu_i": np.zeros(n),
            "eps": eps_hat,
            "hessian": H,
            "vcov": vcov,
        },
    )


__all__ = ["xtfrontier"]
