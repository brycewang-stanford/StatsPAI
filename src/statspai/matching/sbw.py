"""
Stable Balancing Weights (Zubizarreta 2015, JASA).

Finds weights that minimise dispersion (e.g. variance, or KL divergence
from the uniform distribution) while imposing user-specified covariate
balance tolerances. Unlike entropy balancing, SBW allows *approximate*
balance via per-covariate tolerance ``δ_j``, which is essential when
exact balance is infeasible or would blow up variance.

Formulation
-----------
For ATT estimation with treated group :math:`\\mathcal{T}` and control
group :math:`\\mathcal{C}`, solve

.. math::

    \\min_{w} \\; \\frac{1}{|\\mathcal{C}|}\\sum_{i \\in \\mathcal{C}} w_i^2

    \\text{s.t.} \\quad
    \\left| \\frac{1}{|\\mathcal{T}|}\\sum_{i \\in \\mathcal{T}} X_{ij}
          - \\sum_{i \\in \\mathcal{C}} w_i X_{ij} \\right|
          \\;\\le\\; \\delta_j \\sigma_j  \\; \\forall j,

    \\sum_{i \\in \\mathcal{C}} w_i = 1, \\; w_i \\ge 0.

The variance-minimising objective is equivalent to maximising effective
sample size :math:`\\mathrm{ESS}(w) = (\\sum w_i)^2 / \\sum w_i^2`.

This complements :func:`ebalance` (exact balance, KL objective) and
:func:`cbps` (covariate-balancing propensity score) — together forming
the 2026 triumvirate of modern weighting estimators.

References
----------
Zubizarreta, J.R. (2015).
"Stable Weights that Balance Covariates for Estimation with Incomplete
Outcome Data." *Journal of the American Statistical Association*,
110(511), 910-922. [@zubizarreta2015stable]

Wang, Y. and Zubizarreta, J.R. (2020). "Minimal dispersion approximately
balancing weights: asymptotic properties and practical considerations."
*Biometrika*, 107(1), 93-105. [@wang2020minimal]
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import optimize
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._linalg import lstsq as _lstsq
from ..core.results import CausalResult


class SBWResult(CausalResult):
    """Stable balancing weights with a diagnostic panel.

    Thin subclass of :class:`CausalResult` that attaches the weight
    vector, effective sample size, and covariate balance table. Returned
    by :func:`sbw`.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage().iloc[:400].copy()
    >>> res = sp.sbw(df, treat="union",
    ...              covariates=["education", "experience", "tenure"],
    ...              y="log_wage", delta=0.05)
    >>> isinstance(res, sp.SBWResult)
    True
    >>> res.estimand
    'ATT'
    >>> list(res.balance.columns)
    ['mean_treated', 'mean_control', 'SMD_before', 'SMD_after']
    """

    def __init__(
        self,
        *,
        method: str,
        estimand: str,
        estimate: float,
        se: float,
        pvalue: float,
        ci: tuple,
        alpha: float,
        n_obs: int,
        weights: np.ndarray,
        effective_sample_size: float,
        balance: pd.DataFrame,
        solver_status: str,
    ):
        super().__init__(
            method=method,
            estimand=estimand,
            estimate=estimate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=n_obs,
            detail=balance,
            model_info={
                "weights": np.asarray(weights, dtype=float),
                "balance": balance,
                "effective_sample_size": float(effective_sample_size),
                "solver_status": str(solver_status),
            },
            _citation_key="zubizarreta_2015_sbw",
        )
        self.weights = np.asarray(weights, dtype=float)
        self.effective_sample_size = float(effective_sample_size)
        self.balance = balance
        #: ``'optimal'`` when SLSQP converged, otherwise a message naming
        #: why it did not.  The returned weights are feasible either way --
        #: ``_solve_sbw`` raises if the balance constraints are violated --
        #: but a run that only converged after the loosened-ftol retry is
        #: worth knowing about.  Before v1.22 this field held the *estimand*
        #: string, which made it useless for its stated purpose.
        self.solver_status = str(solver_status)


@records_call("sbw")
@_expands_categorical("covariates")
def sbw(
    data: pd.DataFrame,
    treat: str,
    covariates: List[str],
    y: Optional[str] = None,
    *,
    estimand: str = "att",
    delta: Union[float, Sequence[float]] = 0.02,
    objective: str = "variance",
    tolerance_scale: str = "sd",
    include_squares: bool = False,
    alpha: float = 0.05,
    solver_options: Optional[dict] = None,
    vce: str = "linearized",
) -> SBWResult:
    """
    Stable Balancing Weights (Zubizarreta 2015) with optional ATT/ATE
    treatment-effect estimation.

    Parameters
    ----------
    data : DataFrame
    treat : str
        Binary 0/1 treatment indicator column.
    covariates : list of str
        Columns whose means must be balanced.
    y : str, optional
        Outcome column. If provided, a weighted ATT/ATE estimate with
        HC-robust SE is attached to the returned :class:`SBWResult`.
    estimand : {'att', 'ate', 'atc'}, default 'att'
        ``'att'`` reweights controls to match treated means (standard);
        ``'atc'`` reweights treated to match control means;
        ``'ate'`` reweights each group to match the pooled means.
    delta : float or sequence, default 0.02
        Balance tolerance. With ``tolerance_scale='sd'`` the constraint
        is ``|mean_T(X_j) - weighted mean_C(X_j)| ≤ δ_j · sd(X_j)``.
        The minimum-dispersion weights stop on that boundary, so an
        imbalance of ``δ_j`` standard deviations remains in each covariate
        that was imbalanced, and the estimate keeps it times the outcome's
        slope on that covariate. The standard error does not include this
        bias. In a simulation with 1,000 observations the default left a
        bias of 0.15 (ATT) to 0.40 (ATE) standard errors and 95% intervals
        covered about 94%; with ``delta=0.001`` the bias was gone
        (``tests/reliability/se_screen/causal/weighting.py``). For a fixed
        ``delta`` the bias does not shrink as the sample grows, so tighten
        it with ``n``.
    objective : {'variance', 'entropy'}, default 'variance'
        Dispersion objective. ``'variance'`` minimises Σ w_i²;
        ``'entropy'`` minimises Σ w_i log(n · w_i) (KL from uniform).
    tolerance_scale : {'sd', 'raw', 'target', 'group'}, default 'sd'
        Standard deviation ``delta`` is quoted in. ``'sd'`` is the
        full-sample sd; ``'target'`` the sd of the group being matched to
        and ``'group'`` the sd of the group being reweighted, matching
        ``sbw::sbw``'s ``bal_std="target"`` / ``"group"``; ``'raw'`` is
        unstandardised.
    include_squares : bool, default False
        Also balance second-moments (w_j² columns).
    alpha : float, default 0.05
        Significance level for inference on the outcome.
    solver_options : dict, optional
        Passed to ``scipy.optimize.minimize``.
    vce : {'linearized', 'naive'}, default 'linearized'
        Standard error of the effect.

        - ``'linearized'``: the variance of a calibration estimator.
          Weights that balance the covariates make the weighted mean
          insensitive to the part of the outcome that is linear in them,
          so the sampling error comes from the residuals of a weighted
          regression of the outcome on the balanced covariates in the
          reweighted arm, plus the spread of the target group's own
          contributions: for the ATT,
          ``var_T(Y - X'b_0) / n_T + sum_C w_i^2 e_i^2``.
        - ``'naive'``: the weights are taken as fixed and each arm's
          spread is measured around its weighted mean,
          ``var_T(Y) / n_T + sum_C w_i^2 (Y_i - mu_C)^2``. This counts
          outcome variation the balancing has removed and is too large
          whenever the covariates predict the outcome. It was the only
          standard error through 1.43.1.

        In a simulation with 1,000 observations and two covariates that
        explain about half of the outcome variance, ``'naive'`` averaged
        1.5 times the sampling standard deviation of the ATT (95%
        intervals covered more than 99%); ``'linearized'`` was within 5%
        (``tests/reliability/se_screen/causal/weighting.py``). The point
        estimate does not depend on ``vce``.

    Returns
    -------
    SBWResult

    Notes
    -----
    .. versionchanged:: 1.62.0
        The balance constraints are passed to the solver in standard deviations
        of each covariate. Its tolerance is absolute, so a covariate in dollars
        could be reported as infeasible, and the entropy weights moved with the
        units.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage().iloc[:400].copy()
    >>> res = sp.sbw(df, treat="union",
    ...              covariates=["education", "experience", "tenure"],
    ...              y="log_wage", delta=0.05)
    >>> res.estimand
    'ATT'
    >>> summary_text = res.summary()
    >>> res.balance.shape[0]               # one row per covariate
    3
    """
    if estimand not in ("att", "ate", "atc"):
        raise ValueError("estimand must be one of 'att', 'atc', 'ate'")
    if objective not in ("variance", "entropy"):
        raise ValueError("objective must be one of 'variance', 'entropy'")
    if vce not in ("linearized", "naive"):
        raise ValueError(f"vce must be 'linearized' or 'naive', got {vce!r}")

    req_cols = [treat] + list(covariates) + ([y] if y else [])
    df = data[req_cols].dropna().copy()
    T = df[treat].values.astype(int)
    if not set(np.unique(T)).issubset({0, 1}):
        from statspai.exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"`{treat}` must be 0/1 binary.",
            recovery_hint=(
                "SBW (stable balancing weights) targets ATT/ATE on a "
                "binary treatment. For multi-valued treatments use "
                "sp.multi_treatment; for continuous use sp.dose_response."
            ),
            diagnostics={"treat_values": sorted(map(float, np.unique(T)))[:10]},
            alternative_functions=["sp.multi_treatment", "sp.dose_response"],
        )
    X = df[covariates].values.astype(float)
    n = X.shape[0]
    n_t = int(T.sum())
    n_c = int(n - n_t)
    if n_t == 0 or n_c == 0:
        raise ValueError("Both treatment groups must be non-empty.")

    if include_squares:
        X = np.column_stack([X, X**2])
        cov_names = list(covariates) + [f"{c}^2" for c in covariates]
    else:
        cov_names = list(covariates)

    # Which standard deviation `delta` is measured in. Not cosmetic: on
    # MatchIt::lalonde the ATT moves by ~1% between conventions at the same
    # nominal tolerance, so a tolerance quoted without its scale is not
    # reproducible.
    #
    #   'sd'     full-sample sd, population denominator (StatsPAI legacy)
    #   'target' sd of the group being *matched to* (treated under ATT)
    #            -- sbw::sbw's bal_std="target"
    #   'group'  sd of the group being *reweighted* (controls under ATT)
    #            -- sbw::sbw's bal_std="group"
    #   'raw'    unstandardised -- sbw::sbw's bal_std="manual"
    if tolerance_scale not in ("sd", "raw", "target", "group"):
        raise ValueError(
            "tolerance_scale must be 'sd', 'raw', 'target' or 'group', "
            f"got {tolerance_scale!r}"
        )
    if tolerance_scale == "raw":
        sd = np.ones(X.shape[1], dtype=float)
    elif tolerance_scale == "sd":
        sd = X.std(axis=0, ddof=0)
    else:
        if estimand == "ate":
            raise ValueError(
                "tolerance_scale='target'/'group' is defined relative to a "
                "treated-vs-control contrast and is ambiguous for "
                "estimand='ate'; use 'sd' or 'raw'."
            )
        att_like = estimand == "att"
        if tolerance_scale == "target":
            ref = X[T == 1] if att_like else X[T == 0]
        else:
            ref = X[T == 0] if att_like else X[T == 1]
        sd = ref.std(axis=0, ddof=1)
    size = np.abs(X).max(axis=0)
    sd = np.where(sd > 1e-12 * size, sd, 1.0)

    # ── Broadcast delta ───────────────────────────────────────────────
    delta_vec: np.ndarray
    if isinstance(delta, (int, float, np.floating)):
        delta_vec = np.full(X.shape[1], float(delta), dtype=float)
    else:
        delta_vec = np.asarray(delta, dtype=float).reshape(-1)
        if delta_vec.size != X.shape[1]:
            raise ValueError(f"delta must be scalar or length {X.shape[1]}")
    tol_vec = delta_vec * sd

    # ── Solve weights per estimand ────────────────────────────────────
    if estimand == "att":
        target = X[T == 1].mean(axis=0)
        w, solver_status = _solve_sbw(
            X[T == 0], target, tol_vec, objective, solver_options
        )
        weights_full = np.zeros(n)
        weights_full[T == 0] = w
        weights_full[T == 1] = 1.0 / n_t
    elif estimand == "atc":
        target = X[T == 0].mean(axis=0)
        w, solver_status = _solve_sbw(
            X[T == 1], target, tol_vec, objective, solver_options
        )
        weights_full = np.zeros(n)
        weights_full[T == 1] = w
        weights_full[T == 0] = 1.0 / n_c
    else:  # ate
        target = X.mean(axis=0)
        w_t, st_t = _solve_sbw(X[T == 1], target, tol_vec, objective, solver_options)
        w_c, st_c = _solve_sbw(X[T == 0], target, tol_vec, objective, solver_options)
        weights_full = np.zeros(n)
        weights_full[T == 1] = w_t
        weights_full[T == 0] = w_c
        # Two solves; report the worse of the two.
        solver_status = st_t if st_t != "optimal" else st_c

    # ── Balance diagnostics ───────────────────────────────────────────
    bal = _balance_table(X, T, weights_full, cov_names, estimand)

    # ESS only meaningful for the reweighted arm(s)
    if estimand == "att":
        w_arm = weights_full[T == 0]
    elif estimand == "atc":
        w_arm = weights_full[T == 1]
    else:
        w_arm = np.concatenate([weights_full[T == 1], weights_full[T == 0]])
    ess = float((w_arm.sum() ** 2) / np.sum(w_arm**2))

    # ── Optional outcome inference ────────────────────────────────────
    if y is not None:
        Y = df[y].values.astype(float)
        estimate, se, low, high, pval = _weighted_treatment_effect(
            Y,
            T,
            weights_full,
            estimand,
            alpha,
            X=X if vce == "linearized" else None,
        )
    else:
        estimate = se = pval = low = high = np.nan

    _result = SBWResult(
        method=f"SBW-{estimand.upper()} ({objective})",
        estimand=estimand.upper(),
        estimate=float(estimate),
        se=float(se),
        pvalue=float(pval),
        ci=(float(low), float(high)),
        alpha=float(alpha),
        n_obs=int(n),
        weights=weights_full,
        effective_sample_size=ess,
        balance=bal,
        solver_status=solver_status,
    )
    _result.model_info["vce"] = vce
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        if isinstance(delta, (int, float, np.floating)):
            lineage_delta: Union[float, List[float]] = float(delta)
        else:
            lineage_delta = [float(v) for v in delta]
        _attach_prov(
            _result,
            function="sp.matching.sbw",
            params={
                "treat": treat,
                "covariates": list(covariates),
                "y": y,
                "estimand": estimand,
                "delta": lineage_delta,
                "objective": objective,
                "tolerance_scale": tolerance_scale,
                "include_squares": include_squares,
                "alpha": alpha,
                "vce": vce,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ═══════════════════════════════════════════════════════════════════════
#  Solver
# ═══════════════════════════════════════════════════════════════════════


def _entropy_dual(
    X_arm: np.ndarray, target: np.ndarray, tol: np.ndarray
) -> Optional[np.ndarray]:
    """Entropy weights from the dual, or ``None`` when it does not solve.

    The weights are ``w_i`` proportional to ``exp(-(x_i - target)' b)`` with
    ``b`` the minimiser of ``log mean_i exp(-(x_i - target)' b) + tol' |b|``:
    one parameter per covariate instead of one per unit. The primal solver,
    stopped at its usual tolerance, was about 1e-6 (relative) away in an
    estimate, and took minutes with a thousand units.
    """
    Z = X_arm - target
    k = Z.shape[1]

    def weights(b: np.ndarray) -> Tuple[np.ndarray, float]:
        e = -(Z @ b)
        top = float(e.max())
        w = np.exp(e - top)
        total = float(w.sum())
        return w / total, top + float(np.log(total))

    def split(u: np.ndarray) -> Tuple[float, np.ndarray]:
        w, value = weights(u[:k] - u[k:])
        slope = -(Z.T @ w)
        return (
            value + float(np.r_[tol, tol] @ u),
            np.r_[tol + slope, tol - slope],
        )

    start = optimize.minimize(
        split,
        np.zeros(2 * k),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 50.0)] * (2 * k),
        options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10},
    )
    b = np.asarray(start.x[:k] - start.x[k:], dtype=float)
    b[np.abs(b) < 1e-7] = 0.0
    scale = 1.0 + np.abs(tol)
    # Newton on the binding constraints, adding or dropping one at a time.
    for _ in range(100):
        w, _value = weights(b)
        gap = Z.T @ w
        on = b != 0
        over = np.where(on, 0.0, np.abs(gap) - tol)
        miss = gap[on] - tol[on] * np.sign(b[on])
        if np.all(np.abs(miss) <= 1e-13 * scale[on]):
            if np.all(over <= 1e-12 * scale):
                return w
            j = int(np.argmax(over))
            b[j] = 1e-9 * np.sign(gap[j])
            continue
        A = Z[:, on]
        centred = A - gap[on]
        hess = centred.T @ (w[:, None] * centred)
        try:
            step = np.linalg.solve(hess, miss)
        except np.linalg.LinAlgError:
            return None
        new = b.copy()
        new[on] += step
        # a multiplier that would change sign leaves the binding set
        crossed = on & (new * b < 0) & (np.abs(b) > 1e-8)
        new[crossed] = 0.0
        if not np.isfinite(new).all() or np.abs(new).max() > 1e3:
            return None
        b = new
    return None


def _solve_sbw(
    X_arm: np.ndarray,
    target: np.ndarray,
    tol: np.ndarray,
    objective: str,
    solver_options: Optional[dict],
) -> Tuple[np.ndarray, str]:
    """
    Minimise dispersion s.t. |X_arm' w - target| ≤ tol, 1'w = 1, w ≥ 0.
    """
    m = X_arm.shape[0]
    # SLSQP adds up the violations of the constraints and stops at an absolute
    # tolerance: give every covariate a spread of about one (a power of two
    # keeps the arithmetic exact). The weights do not depend on it.
    spread = X_arm.std(axis=0)
    varies = spread > 1e-12 * np.abs(X_arm).max(axis=0)
    unit = np.where(varies, 2.0 ** np.rint(np.log2(np.where(varies, spread, 1.0))), 1.0)
    X_arm, target, tol = X_arm / unit, target / unit, tol / unit

    if objective == "entropy" and not solver_options:
        exact = _entropy_dual(X_arm, target, tol)
        if exact is not None:
            return exact, "optimal"

    if objective == "variance":
        # Quadratic objective with linear constraints → SLSQP is fine.
        def fn(w: np.ndarray) -> float:
            return float(np.sum(w * w))

        def grad(w: np.ndarray) -> np.ndarray:
            return np.asarray(2.0 * w, dtype=float)

    else:  # entropy (KL from uniform 1/m)
        eps_log = 1e-12

        def fn(w: np.ndarray) -> float:
            w_safe = np.maximum(w, eps_log)
            return float(np.sum(w_safe * np.log(m * w_safe)))

        def grad(w: np.ndarray) -> np.ndarray:
            w_safe = np.maximum(w, eps_log)
            return np.asarray(np.log(m * w_safe) + 1.0, dtype=float)

    # Constraints as a single vector function (SLSQP handles vector inequalities)
    def ineq_pos(w: np.ndarray) -> np.ndarray:
        # tol_j + (X_arm' w)_j - target_j ≥ 0
        return np.asarray(tol + (X_arm.T @ w) - target, dtype=float)

    def ineq_neg(w: np.ndarray) -> np.ndarray:
        # tol_j - (X_arm' w)_j + target_j ≥ 0
        return np.asarray(tol - (X_arm.T @ w) + target, dtype=float)

    def eq_sum(w: np.ndarray) -> float:
        return float(np.sum(w)) - 1.0

    w0 = np.full(m, 1.0 / m)
    bounds = [(0.0, None)] * m
    constraints = [
        {"type": "eq", "fun": eq_sum},
        {"type": "ineq", "fun": ineq_pos},
        {"type": "ineq", "fun": ineq_neg},
    ]
    opts = {"maxiter": 500, "ftol": 1e-10}
    if solver_options:
        opts.update(solver_options)

    res = optimize.minimize(
        fn,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options=opts,
    )
    if not res.success:
        # Retry with loosened ftol (SLSQP sometimes reports failure when
        # the KKT conditions are effectively satisfied numerically)
        retry_opts = dict(opts)
        retry_opts.update({"ftol": 1e-6, "maxiter": 1000})
        res = optimize.minimize(
            fn,
            res.x if res.x is not None else w0,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options=retry_opts,
        )
    w = np.asarray(res.x, dtype=float)
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s > 0:
        w = w / s
    # Verify feasibility; if delta too tight, raise with a helpful message.
    viol = np.max(np.abs(X_arm.T @ w - target) - tol)
    if viol > 1e-5:
        raise ValueError(
            f"SBW infeasible at delta; max constraint violation = {viol:.4g}. "
            "Loosen `delta` or check for perfect separation in covariates."
        )
    # The weights are feasible either way -- the check above guarantees it --
    # but whether SLSQP itself converged is worth reporting rather than
    # discarding: a solution that only became feasible after the loosened-ftol
    # retry is a weaker one than a clean first-pass solve.
    status = "optimal" if res.success else f"feasible-not-converged: {res.message}"
    return w, status


# ═══════════════════════════════════════════════════════════════════════
#  Diagnostics
# ═══════════════════════════════════════════════════════════════════════


def _balance_table(
    X: np.ndarray,
    T: np.ndarray,
    w: np.ndarray,
    cov_names: List[str],
    estimand: str,
) -> pd.DataFrame:
    """Per-covariate standardised mean differences before / after."""
    X_t, X_c = X[T == 1], X[T == 0]
    w_t, w_c = w[T == 1], w[T == 0]
    sd_pooled = np.sqrt(0.5 * (X_t.var(axis=0, ddof=0) + X_c.var(axis=0, ddof=0)))
    size = np.abs(X).max(axis=0)
    sd_pooled = np.where(sd_pooled > 1e-12 * size, sd_pooled, 1.0)

    def _mean(x: np.ndarray, ww: np.ndarray) -> np.ndarray:
        s = ww.sum()
        if s > 0:
            return np.asarray((x * ww[:, None]).sum(axis=0) / s, dtype=float)
        return np.asarray(x.mean(axis=0), dtype=float)

    m_t_raw = X_t.mean(axis=0)
    m_c_raw = X_c.mean(axis=0)
    m_t_w = _mean(X_t, w_t)
    m_c_w = _mean(X_c, w_c)

    smd_before = (m_t_raw - m_c_raw) / sd_pooled
    smd_after = (m_t_w - m_c_w) / sd_pooled

    return pd.DataFrame(
        {
            "mean_treated": m_t_w,
            "mean_control": m_c_w,
            "SMD_before": smd_before,
            "SMD_after": smd_after,
        },
        index=cov_names,
    )


def _wls_residuals(
    Y: np.ndarray, X: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted least squares of ``Y`` on ``[1, X]``; coefficients, residuals.

    Uses ``lstsq`` on the weighted design, so a redundant balanced column
    (a covariate and its square on a binary variable) is harmless.
    """
    D = np.column_stack([np.ones(len(Y)), X])
    sw = np.sqrt(np.clip(w, 0.0, None))
    beta = _lstsq(D * sw[:, None], Y * sw, rcond=None)[0]
    return beta, Y - D @ beta


def _weighted_treatment_effect(
    Y: np.ndarray,
    T: np.ndarray,
    w: np.ndarray,
    estimand: str,
    alpha: float,
    X: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float, float]:
    """Point estimate and standard error for the target estimand.

    With ``X`` (the balanced columns) the variance is the linearized one
    of a calibration estimator: residuals of a weighted regression of the
    outcome on ``X`` in each reweighted arm, and the spread of the target
    group's contributions. Without ``X`` it is the older fixed-weights
    variance around each arm's weighted mean, which also counts the
    outcome variation that balancing removed. See ``vce`` in :func:`sbw`.
    """
    from .._deferred import stats as _stats

    w = np.asarray(w, dtype=float)
    t = T == 1
    c = ~t
    w_t = w[t] / w[t].sum()
    w_c = w[c] / w[c].sum()
    mu_t = float(np.sum(w_t * Y[t]))
    mu_c = float(np.sum(w_c * Y[c]))
    ate = mu_t - mu_c
    n_t, n_c, n = int(t.sum()), int(c.sum()), len(Y)

    if X is None:
        if estimand == "att":
            var_t = float(np.var(Y[t], ddof=1) / n_t)
            var_c = float(np.sum((w_c**2) * ((Y[c] - mu_c) ** 2)))
        elif estimand == "atc":
            var_t = float(np.sum((w_t**2) * ((Y[t] - mu_t) ** 2)))
            var_c = float(np.var(Y[c], ddof=1) / n_c)
        else:  # ate
            var_t = float(np.sum((w_t**2) * ((Y[t] - mu_t) ** 2)))
            var_c = float(np.sum((w_c**2) * ((Y[c] - mu_c) ** 2)))
        variance = var_t + var_c
    else:
        D = np.column_stack([np.ones(n), X])
        if estimand == "att":
            # controls are reweighted to the treated: residuals of the
            # control fit, and the treated outcomes net of that fit
            beta0, e0 = _wls_residuals(Y[c], X[c], w_c)
            variance = float(np.var(Y[t] - D[t] @ beta0, ddof=1) / n_t) + float(
                np.sum(w_c**2 * e0**2)
            )
        elif estimand == "atc":
            beta1, e1 = _wls_residuals(Y[t], X[t], w_t)
            variance = float(np.var(Y[c] - D[c] @ beta1, ddof=1) / n_c) + float(
                np.sum(w_t**2 * e1**2)
            )
        else:  # ate: both arms are reweighted to the whole sample
            beta1, e1 = _wls_residuals(Y[t], X[t], w_t)
            beta0, e0 = _wls_residuals(Y[c], X[c], w_c)
            variance = (
                float(np.sum(w_t**2 * e1**2))
                + float(np.sum(w_c**2 * e0**2))
                + float(np.var(D @ (beta1 - beta0), ddof=1) / n)
            )

    se = float(np.sqrt(variance))
    z = float(_stats.norm.ppf(1 - alpha / 2))
    low, high = ate - z * se, ate + z * se
    t_stat = ate / se if se > 0 else np.nan
    pval = float(2 * _stats.norm.sf(abs(t_stat))) if se > 0 else np.nan
    return ate, se, low, high, pval


__all__ = ["sbw", "SBWResult"]
