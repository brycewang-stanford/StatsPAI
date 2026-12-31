"""
Machine Learning + Regression Discontinuity estimation.

Combines modern ML methods (random forests, gradient boosting, LASSO) with
RD designs for flexible CATE estimation, heterogeneity detection, and
precision improvement through automated covariate selection.

Functions
---------
rd_forest   : Causal Forest for RD (adapted Athey-Wager)
rd_boost    : Gradient Boosting for RD
rd_lasso    : LASSO-assisted RD (post-double-selection)
rd_cate_summary : Unified multi-method CATE comparison

References
----------
Athey, S., Tibshirani, J. and Wager, S. (2019).
"Generalized Random Forests." *Annals of Statistics*, 47(2), 1148-1178. [@athey2019generalized]

Belloni, A., Chernozhukov, V. and Hansen, C. (2014).
"Inference on Treatment Effects after Selection among High-Dimensional
Controls." *Review of Economic Studies*, 81(2), 608-650. [@belloni2014inference]

Chernozhukov, V., Hansen, C. and Spindler, M. (2016). "hdm:
High-Dimensional Metrics." *The R Journal*, 8(2), 185-199.
[@chernozhukov2016hdm] — reference R implementation of the
post-double-selection / rigorous-lasso machinery used here.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..core._units import binary_scale
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._core import _complete_cases, _kernel_fn

#: What ``estimate`` / ``se`` / ``ci`` report in ``rd_forest`` and ``rd_boost``.
_HEADLINE_NOTE = (
    "Local-linear RD (rdrobust, robust bias-corrected) on the outcome "
    "residualised on the covariates with this learner, 5-fold cross-fitted. "
    "`detail` holds the fitted CATE by covariate profile; its mean is "
    "`mean_cate`."
)

# ======================================================================
# Citations
# ======================================================================

CausalResult._CITATIONS["rd_forest"] = (
    "@article{athey2019generalized,\n"
    "  title={Generalized random forests},\n"
    "  author={Athey, Susan and Tibshirani, Julie and Wager, Stefan},\n"
    "  journal={Annals of Statistics},\n"
    "  volume={47},\n"
    "  number={2},\n"
    "  pages={1148--1178},\n"
    "  year={2019}\n"
    "}"
)

CausalResult._CITATIONS["rd_boost"] = (
    "@article{athey2019generalized,\n"
    "  title={Generalized random forests},\n"
    "  author={Athey, Susan and Tibshirani, Julie and Wager, Stefan},\n"
    "  journal={Annals of Statistics},\n"
    "  volume={47},\n"
    "  number={2},\n"
    "  pages={1148--1178},\n"
    "  year={2019}\n"
    "}"
)

CausalResult._CITATIONS["rd_lasso"] = (
    "@article{belloni2014inference,\n"
    "  title={Inference on treatment effects after selection among "
    "high-dimensional controls},\n"
    "  author={Belloni, Alexandre and Chernozhukov, Victor "
    "and Hansen, Christian},\n"
    "  journal={Review of Economic Studies},\n"
    "  volume={81},\n"
    "  number={2},\n"
    "  pages={608--650},\n"
    "  year={2014},\n"
    "  publisher={Oxford University Press}\n"
    "}"
)


# ======================================================================
# Internal helpers
# ======================================================================


def _ik_bandwidth_simple(y: np.ndarray, x: np.ndarray, c: float) -> float:
    """
    Simple IK-style bandwidth: Silverman pilot scaled by curvature.

    Used as a default when the user does not supply *h*.
    """
    x_c = x - c
    n = len(x_c)
    unit = float(binary_scale(np.std(x_c)))
    x_c, y = x_c / unit, y / float(binary_scale(np.std(y)))
    sd = np.std(x_c)
    if sd <= 1e-12 * float(np.max(np.abs(x_c), initial=0.0)) or n < 10:
        return float(np.ptp(x_c) * 0.5) * unit

    h_pilot = 1.06 * sd * n ** (-1 / 5)

    # Estimate curvature difference via local quadratic on each side
    left = x_c < 0
    right = x_c >= 0

    def _quad_curv(yy: np.ndarray, xx: np.ndarray, hp: float) -> float:
        mask = np.abs(xx) <= hp
        if mask.sum() < 5:
            mask = np.ones(len(xx), dtype=bool)
        try:
            coeffs = np.polyfit(xx[mask], yy[mask], 2)
            return float(2 * coeffs[0])
        except (np.linalg.LinAlgError, ValueError):  # pragma: no cover
            return 0.0

    h_curv = max(np.median(np.abs(x_c)), h_pilot) * 1.5
    m2_l = _quad_curv(y[left], x_c[left], h_curv)
    m2_r = _quad_curv(y[right], x_c[right], h_curv)

    bias_sq = ((m2_r - m2_l) / 2) ** 2
    if bias_sq * sd**4 <= 1e-12 * float(np.var(y)):  # no curvature to speak of
        h_opt = h_pilot
    else:
        sigma2 = np.var(y)
        C_K = 3.4375  # triangular kernel constant
        f_c = np.sum(np.abs(x_c) <= h_pilot) / (2 * h_pilot * n)
        f_c = max(f_c, 1e-10 / sd)
        h_opt = (C_K * 2 * sigma2 / (f_c * bias_sq * n)) ** (1 / 5)

    x_range = np.ptp(x_c)
    h_opt = float(np.clip(h_opt, 0.02 * x_range, 0.98 * x_range))
    return h_opt * unit


def _restrict_to_bandwidth(
    data: pd.DataFrame,
    x: str,
    c: float,
    h: Optional[float],
    y: str,
    covs: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, float]:
    """
    Restrict *data* to observations within bandwidth *h* of cutoff *c*.

    Returns the filtered DataFrame and the bandwidth used. Rows of the
    window with a missing outcome or covariate are dropped with a warning
    that counts them; the automatic bandwidth uses the rows with an outcome
    and a score.
    """
    seen: Any
    sub: Any
    if h is None:
        seen, _ = _complete_cases(data, [y, x])
        h = _ik_bandwidth_simple(
            seen[y].values,
            seen[x].values,
            c,
        )
    mask = (data[x] >= c - h) & (data[x] <= c + h)
    sub, n_dropped = _complete_cases(data.loc[mask], [y, covs])
    if n_dropped:
        warnings.warn(
            f"{n_dropped} observation(s) inside the bandwidth with a missing "
            f"or non-finite outcome or covariate dropped; {len(sub)} remain.",
            UserWarning,
            stacklevel=3,
        )
    sub = sub.copy()
    if len(sub) < 10:
        raise DataInsufficient(  # pragma: no cover
            f"Only {len(sub)} observations within bandwidth h={h:.4f}. "
            "Increase h or check data.",
            recovery_hint=(
                "Increase `h`, use a denser window near the cutoff, or check the "
                "running variable."
            ),
            diagnostics={
                "n_bandwidth": int(len(sub)),
                "h": float(h),
                "cutoff": float(c),
            },
        )
    return sub, h


def _column_units(X: np.ndarray) -> np.ndarray:
    """A power of two near the root mean square of each column."""
    return binary_scale(np.sqrt(np.mean(X * X, axis=0)))


def _tree_units(Z: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Units in which the trees are grown, powers of two near the standard
    deviations. scikit-learn's trees stop splitting a node whose variance is
    below 2e-16 and do not separate feature values closer than 1e-7, both in
    the units they are given."""
    return binary_scale(np.std(Z, axis=0)), float(binary_scale(np.std(Y)))


def _detrend_running_variable(
    Y: np.ndarray,
    x_c: np.ndarray,
    treated: np.ndarray,
    Z: np.ndarray,
    h: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Remove the side-specific linear trend in the running variable.

    The learners below see covariates only. Fed the raw outcome, they
    estimate ``E[Y | Z, c <= X <= c + h] - E[Y | Z, c - h <= X < c]``, which
    differs from the effect at the cutoff by the slope of the regression
    function times the distance from it. This fits, on each side, a
    triangular-kernel weighted regression of ``Y`` on ``X - c`` and the
    covariates, and subtracts ``slope * (X - c)``, so what the learners
    model is the outcome carried to the cutoff.
    """
    out = Y.astype(float).copy()
    slopes: Dict[str, float] = {}
    w = np.clip(1.0 - np.abs(x_c) / h, 0.0, None)
    for label, mask in (("right", treated), ("left", ~treated)):
        if mask.sum() < Z.shape[1] + 3:
            slopes[label] = 0.0
            continue
        design = np.column_stack([np.ones(mask.sum()), x_c[mask], Z[mask]])
        # columns of order one: lstsq drops small singular values
        unit = _column_units(design)
        sw = np.sqrt(w[mask])
        coef = _lstsq((design / unit) * sw[:, None], Y[mask] * sw, rcond=None)[0] / unit
        slopes[label] = float(coef[1])
        out[mask] = Y[mask] - coef[1] * x_c[mask]
    return out, slopes


def _rdml_headline(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float,
    covs: List[str],
    estimator: Any,
    h: Optional[float],
    alpha: float,
    seed: int,
) -> CausalResult:
    """Average effect at the cutoff with valid inference.

    Local-linear RD (``rdrobust``, bias-corrected robust interval) on the
    outcome residualised on the covariates with ``estimator``, 5-fold
    cross-fitted: the covariate-adjusted RD estimator of ``sp.rd_flex``
    with this function's learner. Averaging fitted CATEs has no valid
    standard error of its own, and a forest's or a boosted model's fitted
    means carry regularisation bias that the cross-fitted residual does
    not pass on to the RD contrast.
    """
    from .rd_flex import _crossfit_residualise
    from .rdrobust import rdrobust

    df = data.dropna(subset=[y, x] + list(covs)).copy()
    Z, Y = df[covs].to_numpy(dtype=float), df[y].to_numpy(dtype=float)
    z_unit, y_unit = _tree_units(Z, Y)
    resid, _ = _crossfit_residualise(
        Z / z_unit,
        Y / y_unit,
        "ridge",
        estimator,
        5,
        seed,
    )
    df = df.assign(_y_rdml_=resid * y_unit)
    kwargs: Dict[str, Any] = {} if h is None else {"h": float(h)}
    return rdrobust(data=df, y="_y_rdml_", x=x, c=c, alpha=alpha, **kwargs)


def _triangular_weights(x_vals: np.ndarray, c: float, h: float) -> np.ndarray:
    """Triangular kernel weights for observations within bandwidth."""
    return _kernel_fn((x_vals - c) / h, "triangular")


def _validate_covariates(
    data: pd.DataFrame,
    covs: Optional[Sequence[str] | str],
    y: Optional[str] = None,
    x: Optional[str] = None,
    function: Optional[str] = None,
) -> List[str]:
    """Return validated covariate list; raise on missing columns.

    ``y`` / ``x`` (when given) are checked together with the covariates so
    a misspelled outcome or running variable raises ``ColumnNotFound``.
    """
    if covs is None:
        return []  # pragma: no cover
    if isinstance(covs, str):
        cov_list = [covs]
    else:
        try:
            cov_list = list(covs)
        except TypeError as exc:
            raise MethodIncompatibility(
                "`covs` must be a covariate name or a sequence of covariate names.",
                recovery_hint="Pass covs='z1' or covs=['z1', 'z2'].",
                diagnostics={"argument": "covs", "type": type(covs).__name__},
            ) from exc
    bad = [c for c in cov_list if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            "`covs` must contain non-empty column-name strings.",
            recovery_hint="Pass covariate names that exist in `data`.",
            diagnostics={"argument": "covs", "bad_values": [repr(c) for c in bad]},
        )
    missing = [c for c in cov_list if c not in data.columns]
    check_columns(
        data,
        {"y": y, "x": x, "covs": covs if isinstance(covs, str) else cov_list},
        function=function,
        extra_diagnostics={"missing_covariates": missing},
    )
    return cov_list


# ======================================================================
# 1. rd_forest  — Causal Forest for RD
# ======================================================================


@accepts_aliases(covariates="covs")
def rd_forest(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    h: Optional[float] = None,
    n_trees: int = 500,
    min_leaf: int = 20,
    honesty: bool = True,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """
    Causal Forest for RD — heterogeneous treatment effect estimation.

    Adapts the Athey-Wager (2019) generalized random forests framework to
    an RD context. Within bandwidth *h*, treatment is D = 1(X >= c).
    The outcome is first carried to the cutoff by removing a side-specific
    linear trend in the running variable; two random forests then estimate
    E[Y|Z, D=0] and E[Y|Z, D=1] at the cutoff, and the CATE is their
    difference.

    The headline ``estimate`` / ``se`` / ``ci`` are the average effect at
    the cutoff from a local-linear RD (``sp.rdrobust``, robust
    bias-corrected) on the outcome residualised on the covariates with the
    same forest, 5-fold cross-fitted, as in ``sp.rd_flex``. The mean of the
    fitted CATEs is reported separately as ``model_info['mean_cate']``.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable.
    x : str
        Running variable.
    c : float, default 0
        RD cutoff.
    covs : list of str, optional
        Covariate names used as features for heterogeneity detection.
        Must not include the running variable *x*.
    h : float, optional
        Bandwidth (uses IK-style automatic selection if None).
    n_trees : int, default 500
        Number of trees in each forest.
    min_leaf : int, default 20
        Minimum leaf size (larger → more regularisation).
    honesty : bool, default True
        Split-sample (honest) estimation: half the data for tree
        construction, the other half for leaf predictions.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    seed : int, default 42
        Random seed.

    Returns
    -------
    CausalResult
        estimate = average effect at the cutoff (see above); detail =
        DataFrame with per-obs CATE and its across-tree SE; model_info
        includes ``mean_cate``, ``running_slopes`` and variable importance.

    Notes
    -----
    Until the 2026-10 fix the forests were fitted to the raw outcome. They see
    covariates only, so the result was the difference of within-bandwidth
    means, off by the slope in the running variable times the distance from
    the cutoff, with a standard error that ignored it.

    .. versionchanged:: 1.62.0
        The trees are grown on rescaled data. Their stopping rules are
        absolute, so the estimates used to change with the units of the
        data.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 800
    >>> x = rng.uniform(-1, 1, n)
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> treat = (x >= 0).astype(float)
    >>> y = (1.0 + 0.8 * z1) * treat + 0.5 * x + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})
    >>> res = sp.rd_forest(
    ...     df, y="y", x="x", c=0, covs=["z1", "z2"],
    ...     n_trees=50, seed=42,
    ... )
    >>> bool(res.ci[0] < 1.0 < res.ci[1])  # the average effect is 1.0
    True
    >>> res.estimand
    'ATE at cutoff'
    >>> list(res.model_info["variable_importance"].keys())[0]
    'z1'
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "rd_forest requires scikit-learn. Install: pip install scikit-learn"
        )

    # --- Validate inputs ---
    covs = _validate_covariates(data, covs, y=y, x=x, function="sp.rd_forest")
    if not covs:
        raise MethodIncompatibility(  # pragma: no cover
            "rd_forest requires at least one covariate in `covs` for "
            "heterogeneity estimation.",
            recovery_hint=(
                "Pass at least one covariate for ML heterogeneity estimation."
            ),
            diagnostics={"function": "rd_forest"},
        )
    if x in covs:
        raise MethodIncompatibility(  # pragma: no cover
            f"Running variable '{x}' must not be in covs; the forest "
            "estimates heterogeneity over covariates, not the running "
            "variable itself.",
            recovery_hint="Remove the running variable from `covs`.",
            diagnostics={"function": "rd_forest", "running_variable": x},
        )

    rng = np.random.RandomState(seed)

    # --- Restrict to bandwidth ---
    sub, h_used = _restrict_to_bandwidth(data, x, c, h, y, covs)
    treated = (sub[x] >= c).values
    control = ~treated
    Z = sub[covs].values.astype(float)
    Y, running_slopes = _detrend_running_variable(
        sub[y].values.astype(float),
        sub[x].values.astype(float) - c,
        treated,
        Z,
        h_used,
    )
    n = len(sub)

    n_treated = treated.sum()
    n_control = control.sum()
    if n_treated < min_leaf or n_control < min_leaf:
        raise DataInsufficient(  # pragma: no cover
            f"Too few observations on one side of cutoff (treated={n_treated}, "
            f"control={n_control}). Increase bandwidth or reduce min_leaf.",
            recovery_hint=(
                "Increase bandwidth, reduce min_leaf, or collect more near-cutoff data."
            ),
            diagnostics={
                "function": "rd_forest",
                "n_treated": int(n_treated),
                "n_control": int(n_control),
                "min_leaf": int(min_leaf),
            },
        )

    # --- Honest split ---
    if honesty:
        idx_all = np.arange(n)
        rng.shuffle(idx_all)
        half = n // 2
        idx_build = idx_all[:half]
        idx_est = idx_all[half:]
    else:
        idx_build = np.arange(n)
        idx_est = np.arange(n)

    # --- Build forests on the construction sample ---
    z_unit, y_unit = _tree_units(Z, Y)
    Z, Y = Z / z_unit, Y / y_unit
    Z_build, Y_build, T_build = Z[idx_build], Y[idx_build], treated[idx_build]

    rf_params = dict(
        n_estimators=n_trees,
        min_samples_leaf=min_leaf,
        random_state=rng.randint(0, 2**31),
        n_jobs=-1,
    )

    mask_t_build = T_build
    mask_c_build = ~T_build

    if mask_t_build.sum() < min_leaf or mask_c_build.sum() < min_leaf:
        raise DataInsufficient(  # pragma: no cover
            "Too few treated or control observations in the build sample "
            "after honest split. Increase bandwidth or set honesty=False.",
            recovery_hint="Increase bandwidth, reduce min_leaf, or set honesty=False.",
            diagnostics={
                "function": "rd_forest",
                "n_build_treated": int(mask_t_build.sum()),
                "n_build_control": int(mask_c_build.sum()),
                "min_leaf": int(min_leaf),
            },
        )

    rf1 = RandomForestRegressor(**rf_params)
    rf1.fit(Z_build[mask_t_build], Y_build[mask_t_build])

    rf0 = RandomForestRegressor(**rf_params)
    rf0.fit(Z_build[mask_c_build], Y_build[mask_c_build])

    # --- Predict CATEs on estimation sample ---
    Z_est = Z[idx_est]
    mu1_hat = rf1.predict(Z_est)
    mu0_hat = rf0.predict(Z_est)
    cate = (mu1_hat - mu0_hat) * y_unit

    # --- Variance via infinitesimal jackknife (tree-level predictions) ---
    # Collect per-tree predictions and compute variance across trees
    preds_1 = np.column_stack(
        [tree.predict(Z_est) for tree in rf1.estimators_]
    )  # (n_est, n_trees)
    preds_0 = np.column_stack([tree.predict(Z_est) for tree in rf0.estimators_])
    tau_trees = preds_1 - preds_0  # (n_est, n_trees)

    # Infinitesimal jackknife SE per observation
    # V_IJ = (n_trees / (n_trees-1)) * Var_across_trees
    # This is a conservative but consistent variance estimator
    n_t = n_trees
    cate_var = np.var(tau_trees, axis=1, ddof=1) * (n_t / (n_t - 1))
    cate_se = np.sqrt(cate_var) * y_unit

    # --- Headline: average effect at the cutoff, with valid inference ---
    n_est = len(cate)
    headline = _rdml_headline(
        data,
        y,
        x,
        c,
        covs,
        RandomForestRegressor(
            n_estimators=n_trees,
            min_samples_leaf=min_leaf,
            random_state=seed,
            n_jobs=-1,
        ),
        h,
        alpha,
        seed,
    )
    ate, se_ate = float(headline.estimate), float(headline.se)
    ci = tuple(float(v) for v in headline.ci)
    pvalue = float(headline.pvalue)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    # --- Variable importance (mean decrease in impurity, averaged) ---
    imp1 = rf1.feature_importances_
    imp0 = rf0.feature_importances_
    avg_importance = (imp1 + imp0) / 2
    var_importance = dict(zip(covs, avg_importance.tolist()))
    var_importance = dict(sorted(var_importance.items(), key=lambda kv: -kv[1]))

    # --- OOB score (only meaningful when honesty=False) ---
    oob1 = getattr(rf1, "oob_score_", None)
    oob0 = getattr(rf0, "oob_score_", None)

    # --- Detail DataFrame ---
    est_indices = sub.index[idx_est].tolist()
    detail = pd.DataFrame(
        {
            "obs_index": est_indices,
            "cate": cate,
            "se": cate_se,
            "ci_lower": cate - z_crit * cate_se,
            "ci_upper": cate + z_crit * cate_se,
        }
    )

    model_info = {
        "method": "rd_forest",
        "bandwidth": h_used,
        "cutoff": c,
        "n_trees": n_trees,
        "min_leaf": min_leaf,
        "honesty": honesty,
        "n_treated": int(n_treated),
        "n_control": int(n_control),
        "n_estimation": n_est,
        "mean_cate": float(np.mean(cate)),
        "running_slopes": running_slopes,
        "headline": _HEADLINE_NOTE,
        "headline_bandwidth": headline.model_info.get("bandwidth_h"),
        "variable_importance": var_importance,
        "feature_names": covs,
        "oob_score_treated": oob1,
        "oob_score_control": oob0,
    }

    return CausalResult(
        method="RD Causal Forest (Athey-Wager)",
        estimand="ATE at cutoff",
        estimate=ate,
        se=se_ate,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="rd_forest",
    )


# ======================================================================
# 2. rd_boost  — Gradient Boosting for RD
# ======================================================================


@accepts_aliases(covariates="covs")
def rd_boost(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    h: Optional[float] = None,
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """
    Gradient Boosting for RD — flexible CATE estimation.

    Removes a side-specific linear trend in the running variable, so the
    outcome is carried to the cutoff, then fits separate GBM models on each
    side and estimates individual-level CATEs as mu_1(z) - mu_0(z). The
    headline ``estimate`` / ``se`` / ``ci`` are the average effect at the
    cutoff from a local-linear RD (``sp.rdrobust``, robust bias-corrected)
    on the outcome residualised on the covariates with the same GBM, 5-fold
    cross-fitted, as in ``sp.rd_flex``. CATE standard errors are
    obtained via bootstrap.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable.
    x : str
        Running variable.
    c : float, default 0
        RD cutoff.
    covs : list of str, optional
        Covariate names for heterogeneity.
    h : float, optional
        Bandwidth (auto-selected if None).
    n_estimators : int, default 200
        Number of boosting rounds.
    max_depth : int, default 3
        Maximum tree depth per round.
    learning_rate : float, default 0.1
        Shrinkage factor.
    alpha : float, default 0.05
        Significance level.
    seed : int, default 42
        Random seed.

    Returns
    -------
    CausalResult
        estimate = average effect at the cutoff (see above); detail =
        per-obs CATE and bootstrap SE; ``model_info['mean_cate']`` is the
        mean of the fitted CATEs.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The trees are grown on rescaled data. Their stopping rules are
        absolute, so the estimates used to change with the units of the
        data. Splits that tie may be broken the other way, which moves the
        CATE of single units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 600
    >>> x = rng.uniform(-1, 1, n)
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> treat = (x >= 0).astype(float)
    >>> y = (1.0 + 0.8 * z1) * treat + 0.5 * x + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})
    >>> res = sp.rd_boost(
    ...     df, y="y", x="x", c=0, covs=["z1", "z2"],
    ...     n_estimators=50, seed=42,
    ... )
    >>> bool(res.ci[0] < 1.0 < res.ci[1])  # the average effect is 1.0
    True
    """
    try:
        from sklearn.ensemble import GradientBoostingRegressor
    except ImportError:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "rd_boost requires scikit-learn. Install: pip install scikit-learn"
        )

    covs = _validate_covariates(data, covs, y=y, x=x, function="sp.rd_boost")
    if not covs:
        raise MethodIncompatibility(  # pragma: no cover
            "rd_boost requires at least one covariate in `covs`.",
            recovery_hint=(
                "Pass at least one covariate for ML heterogeneity estimation."
            ),
            diagnostics={"function": "rd_boost"},
        )
    if x in covs:
        raise MethodIncompatibility(  # pragma: no cover
            f"Running variable '{x}' must not be in covs.",
            recovery_hint="Remove the running variable from `covs`.",
            diagnostics={"function": "rd_boost", "running_variable": x},
        )

    rng = np.random.RandomState(seed)
    n_boot = 200

    # --- Restrict to bandwidth ---
    sub, h_used = _restrict_to_bandwidth(data, x, c, h, y, covs)
    treated = (sub[x] >= c).values
    control = ~treated
    Z = sub[covs].values.astype(float)
    Y, running_slopes = _detrend_running_variable(
        sub[y].values.astype(float),
        sub[x].values.astype(float) - c,
        treated,
        Z,
        h_used,
    )
    n = len(sub)

    n_treated = int(treated.sum())
    n_control = int(control.sum())
    if n_treated < 5 or n_control < 5:
        raise DataInsufficient(  # pragma: no cover
            f"Too few observations (treated={n_treated}, "
            f"control={n_control}). Increase bandwidth.",
            recovery_hint="Increase bandwidth or collect more near-cutoff data.",
            diagnostics={
                "function": "rd_boost",
                "n_treated": n_treated,
                "n_control": n_control,
            },
        )

    # --- Fit full-sample GBMs ---
    gbm_params = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=rng.randint(0, 2**31),
    )

    z_unit, y_unit = _tree_units(Z, Y)
    Z, Y = Z / z_unit, Y / y_unit
    gbm1 = GradientBoostingRegressor(**gbm_params)
    gbm1.fit(Z[treated], Y[treated])

    gbm0 = GradientBoostingRegressor(**gbm_params)
    gbm0.fit(Z[control], Y[control])

    mu1_hat = gbm1.predict(Z)
    mu0_hat = gbm0.predict(Z)
    cate = (mu1_hat - mu0_hat) * y_unit

    # --- Bootstrap SE of each fitted CATE ---
    boot_ates = np.empty(n_boot)
    boot_cates = np.empty((n_boot, n))

    idx_t = np.where(treated)[0]
    idx_c = np.where(control)[0]

    for b in range(n_boot):
        # Resample within each group
        boot_t = rng.choice(idx_t, size=len(idx_t), replace=True)
        boot_c = rng.choice(idx_c, size=len(idx_c), replace=True)

        gbm1_b = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=rng.randint(0, 2**31),
        )
        gbm1_b.fit(Z[boot_t], Y[boot_t])

        gbm0_b = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=rng.randint(0, 2**31),
        )
        gbm0_b.fit(Z[boot_c], Y[boot_c])

        cate_b = (gbm1_b.predict(Z) - gbm0_b.predict(Z)) * y_unit
        boot_cates[b] = cate_b
        boot_ates[b] = np.mean(cate_b)

    cate_se = np.std(boot_cates, axis=0, ddof=1)

    # --- Headline: average effect at the cutoff, with valid inference ---
    headline = _rdml_headline(
        data,
        y,
        x,
        c,
        covs,
        GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed,
        ),
        h,
        alpha,
        seed,
    )
    ate, se_ate = float(headline.estimate), float(headline.se)
    ci = tuple(float(v) for v in headline.ci)
    pvalue = float(headline.pvalue)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    # --- Variable importance (from full-sample GBMs) ---
    imp1 = gbm1.feature_importances_
    imp0 = gbm0.feature_importances_
    avg_importance = (imp1 + imp0) / 2
    var_importance = dict(zip(covs, avg_importance.tolist()))
    var_importance = dict(sorted(var_importance.items(), key=lambda kv: -kv[1]))

    detail = pd.DataFrame(
        {
            "obs_index": sub.index.tolist(),
            "cate": cate,
            "se": cate_se,
            "ci_lower": cate - z_crit * cate_se,
            "ci_upper": cate + z_crit * cate_se,
        }
    )

    model_info = {
        "method": "rd_boost",
        "bandwidth": h_used,
        "cutoff": c,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "n_boot": n_boot,
        "n_treated": n_treated,
        "n_control": n_control,
        "mean_cate": float(np.mean(cate)),
        "mean_cate_boot_se": float(np.std(boot_ates, ddof=1)),
        "running_slopes": running_slopes,
        "headline": _HEADLINE_NOTE,
        "headline_bandwidth": headline.model_info.get("bandwidth_h"),
        "variable_importance": var_importance,
        "feature_names": covs,
    }

    return CausalResult(
        method="RD Gradient Boosting",
        estimand="ATE at cutoff",
        estimate=ate,
        se=se_ate,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="rd_boost",
    )


# ======================================================================
# 3. rd_lasso  — LASSO-assisted RD (post-double-selection)
# ======================================================================


@accepts_aliases(covariates="covs")
def rd_lasso(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    h: Optional[float] = None,
    kernel: str = "triangular",
    cv_folds: int = 5,
    alpha: float = 0.05,
) -> CausalResult:
    """
    LASSO-assisted RD via post-double-selection.

    Uses LASSO to select relevant covariates from a potentially large
    set, then runs a local linear RD with the selected covariates.
    Follows Belloni, Chernozhukov, and Hansen (2014).

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable.
    x : str
        Running variable.
    c : float, default 0
        RD cutoff.
    covs : list of str, optional
        Candidate covariates (can be large set).
    h : float, optional
        Bandwidth (auto-selected if None).
    kernel : str, default 'triangular'
        Kernel for local linear regression ('triangular', 'uniform',
        'epanechnikov', or 'gaussian', cut off at ``h`` like the others).
    cv_folds : int, default 5
        Cross-validation folds for LASSO penalty selection: consecutive
        blocks of the rows, as scikit-learn's ``KFold``.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    CausalResult
        estimate = RD treatment effect with LASSO-selected covariates;
        model_info includes selected_covariates and LASSO paths.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The HC1 standard errors no longer add a constant to the
        cross-product matrix, which distorted them for covariates in very
        large or very small units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 800
    >>> x = rng.uniform(-1, 1, n)
    >>> treat = (x >= 0).astype(float)
    >>> Z = rng.normal(size=(n, 8))
    >>> y = (1.0 * treat + 0.5 * x + 0.7 * Z[:, 0]
    ...      + rng.normal(0, 0.5, n))
    >>> covs = [f"z{i}" for i in range(8)]
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> for i, name in enumerate(covs):
    ...     df[name] = Z[:, i]
    >>> res = sp.rd_lasso(df, y="y", x="x", c=0, covs=covs)
    >>> round(float(res.estimate), 2)
    1.16
    >>> res.model_info["n_selected"]
    1
    """
    try:
        from sklearn.linear_model import LassoCV
        from sklearn.preprocessing import StandardScaler
    except ImportError:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "rd_lasso requires scikit-learn. Install: pip install scikit-learn"
        )

    covs = _validate_covariates(data, covs, y=y, x=x, function="sp.rd_lasso")
    if not covs:
        raise MethodIncompatibility(  # pragma: no cover
            "rd_lasso requires candidate covariates in `covs`.",
            recovery_hint="Pass at least one candidate covariate in `covs`.",
            diagnostics={"function": "rd_lasso"},
        )

    # --- Restrict to bandwidth ---
    sub, h_used = _restrict_to_bandwidth(data, x, c, h, y, covs)
    n = len(sub)

    # Treatment indicator
    D = (sub[x].values >= c).astype(float)
    Y = sub[y].values.astype(float)
    Z = sub[covs].values.astype(float)
    X_run = sub[x].values - c  # centred running variable

    # Kernel weights (canonical definition in ._core; data was already
    # restricted to |u| <= 1 by _restrict_to_bandwidth above)
    w = _kernel_fn((sub[x].values - c) / h_used, kernel)
    sqrt_w = np.sqrt(w)

    # Standardise covariates (weighted)
    scaler = StandardScaler()
    Z_scaled = scaler.fit_transform(Z * sqrt_w[:, None])

    # ------------------------------------------------------------------
    # Step 1: LASSO Y ~ Z  (select covariates predicting outcome)
    # ------------------------------------------------------------------
    Y_w = Y * sqrt_w
    lasso_y = LassoCV(cv=cv_folds, random_state=42, max_iter=10000)
    lasso_y.fit(Z_scaled, Y_w)
    selected_y = set(np.where(np.abs(lasso_y.coef_) > 1e-10 * np.std(Y_w))[0])

    # ------------------------------------------------------------------
    # Step 2: LASSO D ~ Z  (select covariates predicting treatment)
    # ------------------------------------------------------------------
    D_w = D * sqrt_w
    lasso_d = LassoCV(cv=cv_folds, random_state=42, max_iter=10000)
    lasso_d.fit(Z_scaled, D_w)
    selected_d = set(np.where(np.abs(lasso_d.coef_) > 1e-10)[0])

    # ------------------------------------------------------------------
    # Step 3: Union of selected covariates
    # ------------------------------------------------------------------
    selected_idx = sorted(selected_y | selected_d)
    selected_names = [covs[i] for i in selected_idx]

    # ------------------------------------------------------------------
    # Step 4: Local linear RD with selected covariates (WLS)
    # ------------------------------------------------------------------
    # Design matrix:  [1, D, X_run, D*X_run, Z_selected]
    # The coefficient on D is the RD treatment effect at the cutoff.
    n_sel = len(selected_idx)
    Z_sel = Z[:, selected_idx] if selected_idx else np.empty((n, 0))

    # Build design: intercept, D, X_run, D*X_run, selected Z
    ones = np.ones(n)
    X_design = np.column_stack(
        [
            ones,
            D,
            X_run,
            D * X_run,
        ]
    )
    if n_sel > 0:
        X_design = np.column_stack([X_design, Z_sel])

    col_names = ["intercept", "D", "X_run", "D_X_run"] + selected_names

    # WLS: multiply by sqrt(w)
    Xw = X_design * sqrt_w[:, None]
    Yw = Y * sqrt_w

    # Least squares on columns of order one; with collinear covariates this is
    # the minimum-norm solution, and the effect is the same for all solutions.
    col_unit = _column_units(Xw)
    Xs = Xw / col_unit
    Xs_pinv = np.linalg.pinv(Xs, rcond=max(Xs.shape) * np.finfo(float).eps)
    beta = (Xs_pinv @ Yw) / col_unit

    tau_hat = float(beta[1])  # coefficient on D

    # ------------------------------------------------------------------
    # Step 5: HC1 robust standard errors
    # ------------------------------------------------------------------
    resid = Yw - Xw @ beta
    k = Xw.shape[1]
    hc1_scale = n / (n - k)

    # (X'X)^-1 [sum_i e_i^2 x_i x_i'] (X'X)^-1 = X^+ diag(e^2) X^+'; the column
    # of the treatment indicator has its own unit
    influence = Xs_pinv[1] * resid / col_unit[1]
    se_tau = float(np.sqrt(hc1_scale * np.sum(influence**2)))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci = (tau_hat - z_crit * se_tau, tau_hat + z_crit * se_tau)
    pvalue = float(
        2 * stats.norm.sf(abs(tau_hat) / max(se_tau, 1e-15 * float(np.max(np.abs(Y)))))
    )

    # --- All coefficients ---
    coef_table = pd.DataFrame(
        {
            "variable": col_names,
            "coefficient": beta,
        }
    )

    model_info = {
        "method": "rd_lasso",
        "bandwidth": h_used,
        "cutoff": c,
        "kernel": kernel,
        "cv_folds": cv_folds,
        "n_candidate_covariates": len(covs),
        "selected_covariates": selected_names,
        "n_selected": n_sel,
        "selected_from_outcome": [covs[i] for i in sorted(selected_y)],
        "selected_from_treatment": [covs[i] for i in sorted(selected_d)],
        "lasso_alpha_y": float(lasso_y.alpha_),
        "lasso_alpha_d": float(lasso_d.alpha_),
        "coefficients": coef_table,
    }

    return CausalResult(
        method="LASSO-assisted RD (Post-Double-Selection)",
        estimand="LATE",
        estimate=tau_hat,
        se=se_tau,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=coef_table,
        model_info=model_info,
        _citation_key="rd_lasso",
    )


# ======================================================================
# 4. rd_cate_summary  — Unified multi-method CATE comparison
# ======================================================================


@accepts_aliases(covariates="covs")
def rd_cate_summary(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    covs: Optional[List[str]] = None,
    h: Optional[float] = None,
    methods: Optional[List[str]] = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Run multiple ML-RD methods and compare CATE estimates.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable.
    x : str
        Running variable.
    c : float, default 0
        RD cutoff.
    covs : list of str, optional
        Covariates for heterogeneity / selection.
    h : float, optional
        Bandwidth (shared across methods).
    methods : list of str, optional
        Subset of ``['forest', 'boost', 'lasso']``. Default: all three.
    alpha : float, default 0.05
        Significance level.
    seed : int, default 42
        Random seed.

    Returns
    -------
    dict
        Keys = method names, values = CausalResult.
        Additional key ``'comparison'`` = pd.DataFrame summarising ATEs.
        Additional key ``'heterogeneity_drivers'`` = top variable
        importances from the forest (if run).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 600
    >>> x = rng.uniform(-1, 1, n)
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> treat = (x >= 0).astype(float)
    >>> y = (1.0 + 0.8 * z1) * treat + 0.5 * x + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})
    >>> out = sp.rd_cate_summary(
    ...     df, y="y", x="x", c=0, covs=["z1", "z2"],
    ...     methods=["forest", "lasso"], seed=42,
    ... )
    >>> sorted(k for k in out if k in ("forest", "lasso"))
    ['forest', 'lasso']
    >>> bool(out["forest"].ci[0] < 1.0 < out["forest"].ci[1])
    True
    """
    valid_methods = {"forest", "boost", "lasso"}
    if methods is None:
        methods = ["forest", "boost", "lasso"]
    else:
        methods = [methods] if isinstance(methods, str) else list(methods)
        unknown = set(methods) - valid_methods
        if unknown:
            raise MethodIncompatibility(  # pragma: no cover
                f"Unknown methods: {unknown}. Choose from {valid_methods}.",
                recovery_hint="Use methods drawn from {'forest', 'boost', 'lasso'}.",
                diagnostics={
                    "unknown_methods": sorted(unknown),
                    "valid_methods": sorted(valid_methods),
                },
            )

    results: Dict[str, Any] = {}
    rows = []

    # Determine bandwidth once for consistency
    if h is None:
        _, h = _restrict_to_bandwidth(data, x, c, None, y, covs)

    if "forest" in methods:
        try:
            res = rd_forest(
                data,
                y,
                x,
                c=c,
                covs=covs,
                h=h,
                alpha=alpha,
                seed=seed,
            )
            results["forest"] = res
            rows.append(
                {
                    "method": "Causal Forest",
                    "estimate": res.estimate,
                    "se": res.se,
                    "ci_lower": res.ci[0],
                    "ci_upper": res.ci[1],
                    "pvalue": res.pvalue,
                    "n_obs": res.n_obs,
                }
            )
        except Exception as e:  # pragma: no cover
            results["forest_error"] = str(e)

    if "boost" in methods:
        try:
            res = rd_boost(
                data,
                y,
                x,
                c=c,
                covs=covs,
                h=h,
                alpha=alpha,
                seed=seed,
            )
            results["boost"] = res
            rows.append(
                {
                    "method": "Gradient Boosting",
                    "estimate": res.estimate,
                    "se": res.se,
                    "ci_lower": res.ci[0],
                    "ci_upper": res.ci[1],
                    "pvalue": res.pvalue,
                    "n_obs": res.n_obs,
                }
            )
        except Exception as e:  # pragma: no cover
            results["boost_error"] = str(e)

    if "lasso" in methods:
        try:
            res = rd_lasso(
                data,
                y,
                x,
                c=c,
                covs=covs,
                h=h,
                alpha=alpha,
            )
            results["lasso"] = res
            rows.append(
                {
                    "method": "LASSO RD",
                    "estimate": res.estimate,
                    "se": res.se,
                    "ci_lower": res.ci[0],
                    "ci_upper": res.ci[1],
                    "pvalue": res.pvalue,
                    "n_obs": res.n_obs,
                }
            )
        except Exception as e:  # pragma: no cover
            results["lasso_error"] = str(e)

    # --- Comparison table ---
    if rows:
        results["comparison"] = pd.DataFrame(rows)
    else:
        results["comparison"] = pd.DataFrame()

    # --- Top heterogeneity drivers from forest ---
    if "forest" in results and hasattr(results["forest"], "model_info"):
        vi = results["forest"].model_info.get("variable_importance", {})
        results["heterogeneity_drivers"] = vi
    else:
        results["heterogeneity_drivers"] = {}

    return results


# ======================================================================
# 5. Variable importance plot
# ======================================================================


def _importance_plot(
    result: CausalResult,
    top_k: int = 10,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Any:
    """
    Horizontal bar chart of variable importance for heterogeneity.

    Parameters
    ----------
    result : CausalResult
        Output from ``rd_forest`` or ``rd_boost``.
    top_k : int, default 10
        Number of top variables to display.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on (created if None).
    figsize : tuple, default (8, 5)
        Figure size if creating new axes.

    Returns
    -------
    matplotlib.axes.Axes
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "_importance_plot requires matplotlib. " "Install: pip install matplotlib"
        )

    vi = result.model_info.get("variable_importance", {})
    if not vi:
        raise MethodIncompatibility(  # pragma: no cover
            "No variable_importance found in result.model_info. "
            "Pass a CausalResult from rd_forest or rd_boost.",
            recovery_hint=(
                "Call _importance_plot with a result from rd_forest or rd_boost."
            ),
            diagnostics={"result_method": getattr(result, "method", None)},
        )

    # Sort and truncate
    sorted_items = sorted(vi.items(), key=lambda kv: kv[1], reverse=True)
    sorted_items = sorted_items[:top_k]
    names = [item[0] for item in reversed(sorted_items)]
    values = [item[1] for item in reversed(sorted_items)]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    ax.barh(names, values, color="#3182bd", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Variable Importance")
    ax.set_title("Heterogeneity Drivers (Variable Importance)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax
