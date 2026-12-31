"""``sp.fast.inference`` — cluster-robust SEs and wild cluster bootstrap.

Phase 4 deliverables. Implements:

* :func:`crve`     — closed-form cluster-robust variance for OLS / WLS,
                     with CR1 (Liang-Zeger + small-sample), CR2
                     (Bell-McCaffrey), and analytic CR3 flavours.
* :func:`boottest` — wild cluster bootstrap for a single-coefficient
                     null hypothesis ``β_idx = β_0``. Supports
                     Rademacher and Webb-6 weight distributions.

Both functions accept a generic OLS/WLS-like dictionary (``X``, ``y``,
``residuals``, ``beta``, ``cluster``) so they slot in cleanly above any
estimator that exposes those fields — including ``sp.fast.fepois`` (via
its working response + score path; not wired in this phase).

References
----------
Liang, K.-Y., Zeger, S. L. (1986). Longitudinal data analysis using
generalised linear models. Biometrika 73, 13–22.

Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based
improvements for inference with clustered errors. Review of Economics
and Statistics 90(3), 414–427.

MacKinnon, J. G., Webb, M. D. (2018). The wild bootstrap for few
(treated) clusters. Econometrics Journal 21(2), 114–135.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._joint_wald import is_singular, wald_or_drop
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ._result_protocol import distribution_summary as _distribution_summary
from ._result_protocol import jsonable as _jsonable


def _factorize_cluster_labels(
    cluster: np.ndarray,
    n: int,
    *,
    context: str,
) -> tuple[np.ndarray, int]:
    """Factorize cluster labels after rejecting missing/misaligned labels."""
    cluster_arr = np.asarray(cluster)
    cluster_len = cluster_arr.shape[0] if cluster_arr.ndim >= 1 else 0
    if cluster_arr.ndim != 1 or cluster_len != n:
        raise MethodIncompatibility(
            f"{context}: cluster length {cluster_len} does not match n={n}"
        )
    cluster_codes, _ = pd.factorize(
        cluster_arr,
        sort=False,
        use_na_sentinel=True,
    )
    if (cluster_codes < 0).any():
        raise DataInsufficient(
            f"{context}: cluster identifiers contain missing values; "
            "drop or impute upstream"
        )
    G = int(cluster_codes.max()) + 1 if cluster_codes.size else 0
    if G < 2:
        raise DataInsufficient(f"{context}: need at least 2 clusters, got {G}")
    return cluster_codes, G


def _prepare_weights(
    weights: Optional[np.ndarray],
    n: int,
    *,
    context: str,
    strictly_positive: bool = False,
) -> np.ndarray:
    """Return validated observation weights for fast inference helpers."""
    if weights is None:
        return np.ones(n, dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64).ravel()
    if arr.shape[0] != n:
        raise MethodIncompatibility(
            f"{context}: weights length {arr.shape[0]} does not match n={n}"
        )
    if not np.isfinite(arr).all():
        raise DataInsufficient(
            f"{context}: weights contain non-finite values; " "drop or impute upstream"
        )
    if strictly_positive:
        if (arr <= 0).any():
            raise MethodIncompatibility(f"{context}: weights must be strictly positive")
    elif (arr < 0).any():
        raise MethodIncompatibility(f"{context}: weights must be non-negative")
    return arr


# ---------------------------------------------------------------------------
# Cluster-robust variance
# ---------------------------------------------------------------------------


def crve(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
    type: str = "cr1",
    extra_df: int = 0,
) -> np.ndarray:
    """Cluster-robust variance-covariance matrix for OLS / WLS.

    Computes the sandwich

        V = (X'WX)^{-1} M (X'WX)^{-1}

    where the meat ``M`` depends on the requested type:

    - ``"cr1"`` (Liang-Zeger): ``M = Σ_g (X_g' u_g)(X_g' u_g)'``,
      then scaled by the small-sample factor
      ``c = (G/(G-1)) * (n-1)/(n - k - extra_df)``.
    - ``"cr2"`` (Bell-McCaffrey): replaces the cluster scores with
      ``X_g' (I_{n_g} - H_gg)^{-1/2} u_g``, where the cluster-leverage
      matrix ``H_gg = X_g (X' W X)^{-1} X_g' diag(w_g)`` adjusts each
      cluster for the rest of the sample. Recommended for designs with
      few clusters (G < 50). No additional small-sample multiplier.
    - ``"cr3"`` (analytic CR3): replaces the cluster scores with
      ``X_g' (I_{n_g} - H_gg)^{-1} u_g``. This matches
      ``clubSandwich::vcovCR(type="CR3")`` and approximates the exact
      delete-one-cluster jackknife. ``extra_df`` is ignored for CR3.

    HDFE callers must pass ``extra_df``
    -----------------------------------
    When ``X`` has been FE-residualised (``sp.fast.event_study``,
    DML / Lasso pipelines built on ``sp.fast.within``), the small-sample
    factor's denominator must subtract the absorbed FE rank in addition
    to ``k = X.shape[1]``. Otherwise CR1 SEs are systematically too small
    (matches the ``reghdfe`` / ``fixest`` convention). Pass
    ``extra_df = sum(G_k - 1)`` over the K FE dimensions to recover the
    correct factor. ``extra_df`` is only consumed by CR1.

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Regressors (already FE-residualised if applicable).
    residuals : ndarray, shape (n,)
        Model residuals.
    cluster : ndarray, shape (n,)
        Cluster identifiers (any dtype factorisable by pd.factorize).
    weights : ndarray, shape (n,), optional
        Observation weights. Default: 1.
    bread : ndarray, shape (k, k), optional
        Pre-computed inverse Hessian / (X'WX)^{-1}. Saves one solve.
    type : {"cr1", "cr2", "cr3"}
    extra_df : int, default 0
        Additional residual-DOF charge for CR1's small-sample factor.
        Ignored for CR2 / CR3.

    References
    ----------
    Bell, R. M., McCaffrey, D. F. (2002). Bias reduction in standard errors
    for linear regression with multi-stage samples. Survey Methodology
    28(2), 169–179.
    """
    if type not in ("cr1", "cr2", "cr3"):
        raise MethodIncompatibility(f"type={type!r}; expected 'cr1', 'cr2', or 'cr3'")
    if extra_df < 0:
        raise MethodIncompatibility(f"extra_df={extra_df}; must be >= 0")

    n, k = X.shape
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.shape[0] != n:
        raise MethodIncompatibility(
            f"crve: residuals length {residuals.shape[0]} does not match n={n}"
        )
    if not np.isfinite(residuals).all():
        raise DataInsufficient(
            "crve: residuals contain non-finite values; refit or clean upstream"
        )
    weights = _prepare_weights(weights, n, context="crve")

    cluster_codes, G = _factorize_cluster_labels(cluster, n, context="crve")

    if bread is None:
        XtWX = X.T @ (X * weights[:, None])
        bread = np.linalg.inv(XtWX)

    if type == "cr2":
        # Bell-McCaffrey CR2:
        #   For each cluster g, build A_g = (I_{n_g} - H_gg)^{-1/2}
        #   where H_gg = X_g (X'WX)^{-1} X_g'^T · diag(w_g).
        #   Adjusted score per row: replace u_g by A_g u_g (then form
        #   X_g'^T (W u_adj)_g and sum across g as in the standard
        #   sandwich). No extra scalar multiplier.
        #
        # For numerical robustness we compute (I - H)^{-1/2} via an
        # eigendecomposition of (I - H) and clamp eigenvalues away from 0.
        meat = np.zeros((k, k))
        for g in range(G):
            mask = cluster_codes == g
            X_g = X[mask]
            w_g = weights[mask]
            u_g = residuals[mask]
            # H_gg = X_g · bread · X_g'^T diag(w_g)   (shape n_g × n_g)
            # = (X_g · bread) · (X_g · diag(w_g))^T  for symmetry below.
            Xb = X_g @ bread
            H_gg = Xb @ (X_g * w_g[:, None]).T
            n_g = X_g.shape[0]
            # Symmetrise to kill round-off asymmetry before eig.
            M = np.eye(n_g) - 0.5 * (H_gg + H_gg.T)
            evals, evecs = np.linalg.eigh(M)
            # Avoid blowing up on (near-)zero eigenvalues — pin a floor.
            evals = np.maximum(evals, 1e-12)
            inv_sqrt = (evecs * (evals**-0.5)) @ evecs.T  # (n_g, n_g)
            u_adj = inv_sqrt @ u_g  # adjusted residuals
            score_g = (X_g * w_g[:, None]).T @ u_adj  # (k,)
            meat += np.outer(score_g, score_g)
        return np.asarray(bread @ meat @ bread)

    if type == "cr3":
        # Analytic CR3 (clubSandwich type="CR3"):
        #   A_g = (I - H_gg)^-1
        #   score_g = X_g' W_g A_g u_g
        # This is distinct from the exact delete-one-cluster jackknife
        # exposed as sp.cr3_jackknife_vcov.
        meat = np.zeros((k, k))
        for g in range(G):
            mask = cluster_codes == g
            X_g = X[mask]
            w_g = weights[mask]
            u_g = residuals[mask]
            Xb = X_g @ bread
            H_gg = Xb @ (X_g * w_g[:, None]).T
            n_g = X_g.shape[0]
            M = np.eye(n_g) - 0.5 * (H_gg + H_gg.T)
            evals, evecs = np.linalg.eigh(M)
            evals = np.maximum(evals, 1e-12)
            inv = (evecs * (evals**-1.0)) @ evecs.T
            u_adj = inv @ u_g
            score_g = (X_g * w_g[:, None]).T @ u_adj
            meat += np.outer(score_g, score_g)
        return np.asarray(bread @ meat @ bread)

    return _cr1_from_codes(
        X, residuals, cluster_codes, G, weights=weights, bread=bread, extra_df=extra_df
    )


def _cr1_meat(
    X: np.ndarray, uw: np.ndarray, cluster_codes: np.ndarray, G: int
) -> np.ndarray:
    """``sum_g s_g s_g'`` for cluster scores ``s_g = sum_{i in g} uw_i x_i``."""
    k = X.shape[1]
    cluster_score = np.empty((G, k))
    for j in range(k):
        cluster_score[:, j] = np.bincount(
            cluster_codes, weights=uw * X[:, j], minlength=G
        )
    return np.asarray(cluster_score.T @ cluster_score)


def _cr1_from_codes(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_codes: np.ndarray,
    G: int,
    *,
    weights: np.ndarray,
    bread: np.ndarray,
    extra_df: int,
) -> np.ndarray:
    """CR1 sandwich from dense cluster codes in ``[0, G)``.

    The cluster scores are summed with one ``bincount`` per column, which
    adds the rows of each cluster in row order as ``np.add.at`` did, at a
    fraction of its cost (17 ms -> 2 ms on a million rows, two columns).
    """
    n, k = X.shape
    meat = _cr1_meat(X, residuals * weights, cluster_codes, G)
    V = bread @ meat @ bread

    c = (G / (G - 1.0)) * ((n - 1.0) / max(n - k - extra_df, 1))
    return np.asarray(V * c)


# ---------------------------------------------------------------------------
# Wild cluster bootstrap
# ---------------------------------------------------------------------------


@dataclass
class BootTestResult(ResultProtocolMixin):
    """Outcome of :func:`boottest`."""

    null_coef: int
    null_value: float
    t_obs: float
    pvalue: float
    n_boots: int
    weights: str
    boot_t_dist: np.ndarray
    method: str
    p_val_type: str = "symmetric"

    def summary(self) -> str:
        return (
            f"sp.fast.boottest  |  H0: β[{self.null_coef}]={self.null_value}  "
            f"|  weights={self.weights}  B={self.n_boots}\n"
            f"  t_obs = {self.t_obs:.4f}    p = {self.pvalue:.4f}  "
            f"({self.p_val_type}; method: {self.method})"
        )

    def to_dict(self) -> dict:
        """Return a JSON-safe payload, including the full bootstrap draws."""
        return {
            "kind": "fast_boottest_result",
            "null_coef": _jsonable(self.null_coef),
            "null_value": _jsonable(self.null_value),
            "t_obs": _jsonable(self.t_obs),
            "pvalue": _jsonable(self.pvalue),
            "n_boots": _jsonable(self.n_boots),
            "weights": self.weights,
            "method": self.method,
            "p_val_type": self.p_val_type,
            "boot_t_dist": _jsonable(self.boot_t_dist),
        }

    def to_agent_summary(self) -> dict:
        """Return a compact bootstrap-test summary for agent workflows."""
        return {
            "kind": "fast_boottest_agent_summary",
            "null": {
                "coef_index": _jsonable(self.null_coef),
                "value": _jsonable(self.null_value),
            },
            "test_statistic": {"t_obs": _jsonable(self.t_obs)},
            "pvalue": _jsonable(self.pvalue),
            "p_val_type": self.p_val_type,
            "n_boots": _jsonable(self.n_boots),
            "weights": self.weights,
            "method": self.method,
            "bootstrap_distribution": _distribution_summary(self.boot_t_dist),
        }


_RADEMACHER = np.array([-1.0, 1.0])


def _rademacher_weights(rng: np.random.Generator, n_clusters: int) -> np.ndarray:
    """Draw a Rademacher (±1) wild weight per cluster."""
    return rng.choice(_RADEMACHER, size=n_clusters)


# Webb 6-point distribution (MacKinnon-Webb 2018):
# Values: ±sqrt(1.5), ±1, ±sqrt(0.5) (each with prob 1/6).
_WEBB6 = np.array(
    [
        -np.sqrt(1.5),
        -1.0,
        -np.sqrt(0.5),
        np.sqrt(0.5),
        1.0,
        np.sqrt(1.5),
    ]
)


def _webb6_weights(rng: np.random.Generator, n_clusters: int) -> np.ndarray:
    """Draw a Webb-6-point wild weight per cluster."""
    return rng.choice(_WEBB6, size=n_clusters)


def boottest(
    X: np.ndarray,
    y: np.ndarray,
    cluster: np.ndarray,
    *,
    null_coef: int = 0,
    null_value: float = 0.0,
    weights: str = "rademacher",
    B: int = 9999,
    seed: Optional[int] = None,
    obs_weights: Optional[np.ndarray] = None,
    extra_df: int = 0,
    p_val_type: str = "symmetric",
) -> BootTestResult:
    """Wild cluster bootstrap of H0: β[null_coef] = null_value (Davidson-Flachaire / MacKinnon 2019).

    Algorithm
    ---------
    1. Fit the unrestricted model β_full = (X'WX)^{-1} X'Wy.
    2. Compute the t-statistic of β[null_coef] using CR1 cluster SE.
    3. Fit the restricted model β_R that imposes β[null_coef] = null_value
       (closed-form via partialling out the constrained column).
    4. For b = 1..B:
       a. Draw cluster-level weights v_g ~ {Rademacher | Webb6}.
       b. Form y_b = X β_R + v_{g(i)} u_R,i  where u_R = y - X β_R.
       c. Refit OLS on y_b → β_b; compute t_b under the same CR1 formula.
    5. p-value from the B draws ``t_b`` as set by ``p_val_type`` (the
       default is the symmetric ``#{|t_b| > |t_obs|} / B``).

    Parameters
    ----------
    X : ndarray, shape (n, k)
    y : ndarray, shape (n,)
    cluster : ndarray, shape (n,)
        Cluster ids.
    null_coef : int
        Zero-based index of the coefficient under H0.
    null_value : float
        Hypothesised value (default 0).
    weights : {"rademacher", "webb"}
        Wild-weight distribution.
    B : int
        Number of bootstrap replications.
    seed : int, optional
        RNG seed for reproducibility.
    obs_weights : ndarray, shape (n,), optional
        Observation weights for WLS. Default uniform.
    extra_df : int, default 0
        Additional residual-DOF charge in the CR1 small-sample factor,
        ``Σ(G_k - 1)`` when ``X`` is FE-residualised (the convention of
        :func:`crve`). It rescales the observed t-statistic and every
        bootstrap t by the same constant, so it changes ``t_obs`` but
        cancels from the p-value: the bootstrap p-value does not depend on
        it.
    p_val_type : {'symmetric', 'equal-tailed', 'lower', 'upper'}, default 'symmetric'
        The p-value, as Stata ``boottest, ptype()`` (Roodman et al.)
        defines it. ``'symmetric'``: ``#{|t_b| > |t_obs|} / B`` (two-sided
        on the absolute value, boottest's default). ``'equal-tailed'``:
        ``2 min(#{t_b < t_obs}, #{t_b > t_obs}) / B``, two-sided on the
        signed statistic (better for asymmetric bootstrap distributions).
        ``'lower'``: ``#{t_b < t_obs} / B``, the one-sided test against
        ``β < null_value``. ``'upper'``: ``#{t_b > t_obs} / B``, against
        ``β > null_value``. Each equals boottest's ``r(p)`` computed on the
        same bootstrap distribution (Stata 18, ``svmat(t)``). The
        inequalities are strict: a draw with constant weights reproduces
        ``±t_obs`` and is a tie, never counted as more extreme (before
        1.42 the symmetric p-value counted the identity draw, which with
        few clusters added ``1/B`` whenever it was drawn).

    Returns
    -------
    BootTestResult
    """
    if weights not in ("rademacher", "webb"):
        raise MethodIncompatibility(
            f"weights={weights!r}; expected 'rademacher' or 'webb'"
        )
    if extra_df < 0:
        raise MethodIncompatibility(f"extra_df={extra_df}; must be >= 0")
    p_val_type = _boottest_p_val_type(p_val_type)

    n, k = X.shape
    if y.shape[0] != n:
        raise MethodIncompatibility(f"y has {y.shape[0]} rows but X has {n}")
    if not (0 <= null_coef < k):
        raise IndexError(f"null_coef={null_coef} out of range [0, {k})")

    rng = np.random.default_rng(seed)
    cluster_codes, G = _factorize_cluster_labels(
        cluster,
        n,
        context="boottest",
    )

    w = _prepare_weights(obs_weights, n, context="boottest")

    # --- Unrestricted fit ---
    XtWX = X.T @ (X * w[:, None])
    XtWy = X.T @ (w * y)
    beta_full = np.linalg.solve(XtWX, XtWy)
    bread = np.linalg.inv(XtWX)

    # Observed t-statistic
    resid_full = y - X @ beta_full
    V_full = crve(
        X,
        resid_full,
        cluster,
        weights=w,
        bread=bread,
        type="cr1",
        extra_df=extra_df,
    )
    se_obs = float(np.sqrt(V_full[null_coef, null_coef]))
    t_obs = float((beta_full[null_coef] - null_value) / se_obs)

    # --- Restricted fit: enforce β[null_coef] = null_value ---
    # Closed form: shift y by (null_value - β_full[idx]) * X[:, idx], then re-fit
    # without the constrained column.
    # Equivalently: y_R = y - null_value * X[:, idx], and run OLS on X_other.
    keep_cols = np.ones(k, dtype=bool)
    keep_cols[null_coef] = False
    X_R = X[:, keep_cols]
    y_R = y - null_value * X[:, null_coef]
    XR_tWXR = X_R.T @ (X_R * w[:, None])
    XR_tWyR = X_R.T @ (w * y_R)
    beta_R_other = np.linalg.solve(XR_tWXR, XR_tWyR)
    fitted_R = X_R @ beta_R_other + null_value * X[:, null_coef]
    resid_R = y - fitted_R  # restricted residuals

    # --- Bootstrap loop ---
    # Hot-path optimisations (Round 3 audit):
    # - Reuse the precomputed ``bread`` instead of solving the linear
    #   system B times (the original code's main bottleneck).
    # - Cache per-cluster index lists once; the bootstrap meat is
    #   computed without going through ``crve`` to skip its overhead.
    # - The CR1 small-sample factor is constant across bootstraps (n,
    #   k, G all fixed), so multiply it in once at the end.
    boot_t = np.empty(B)
    weight_fn = _rademacher_weights if weights == "rademacher" else _webb6_weights

    cr1_factor = (G / (G - 1.0)) * ((n - 1.0) / max(n - k - extra_df, 1))
    bread_row = bread[null_coef]  # (k,) row of bread for this null

    # Pre-bake the score basis ``X * w``: doesn't change across B, and
    # multiplying once outside the loop saves O(B·n·k) work. We keep
    # both ``Xw`` and its transpose handy because beta update uses Xw.T
    # and the score formula uses Xw directly.
    Xw = X * w[:, None]  # (n, k)
    XwT = Xw.T  # (k, n)

    # A draw whose weights are one constant c reproduces the sample up to
    # scale: t_b = sign(c) * t_obs exactly (in exact arithmetic). Such
    # draws are told apart by their weights, not by comparing t_b to
    # t_obs, which round-off would decide (see _boot_t_pvalue).
    constant_sign = np.zeros(B, dtype=np.int8)
    for b in range(B):
        v_g = weight_fn(rng, G)
        if v_g.min() == v_g.max():
            constant_sign[b] = 1 if v_g[0] > 0 else -1
        v_i = v_g[cluster_codes]
        y_b = fitted_R + v_i * resid_R  # (n,)
        beta_b = bread @ (XwT @ y_b)  # (k,)
        resid_b = y_b - X @ beta_b  # (n,)
        # Per-row score s_i = w_i * u_i * X_i (uses Xw to avoid re-mul).
        score_b = resid_b[:, None] * Xw  # (n, k)
        # Cluster-summed scores via scatter-add. ``np.add.at`` is the
        # fastest path here for G in the typical 10–1000 range; an
        # explicit per-cluster Python loop wins only at very large G.
        cs = np.zeros((G, k))
        np.add.at(cs, cluster_codes, score_b)
        meat = cs.T @ cs  # (k, k)
        var_null = float(bread_row @ meat @ bread_row) * cr1_factor
        if var_null > 0.0:
            boot_t[b] = (beta_b[null_coef] - null_value) / np.sqrt(var_null)
        else:
            boot_t[b] = 0.0

    pvalue = _boot_t_pvalue(boot_t, t_obs, p_val_type, constant_sign)

    return BootTestResult(
        null_coef=null_coef,
        null_value=null_value,
        t_obs=t_obs,
        pvalue=pvalue,
        n_boots=B,
        weights=weights,
        boot_t_dist=boot_t,
        method="wild_cluster_restricted",
        p_val_type=p_val_type,
    )


_P_VAL_TYPES = {
    "symmetric": "symmetric",
    "equal-tailed": "equal-tailed",
    "equaltail": "equal-tailed",
    "equal_tailed": "equal-tailed",
    "lower": "lower",
    "upper": "upper",
}


def _boottest_p_val_type(value: Any) -> str:
    """Canonical ``p_val_type`` (boottest's ``equaltail`` is accepted)."""
    key = str(value).strip().lower() if isinstance(value, str) else None
    if key not in _P_VAL_TYPES:
        raise MethodIncompatibility(
            f"boottest: p_val_type={value!r}; expected 'symmetric', "
            "'equal-tailed', 'lower' or 'upper'.",
            recovery_hint="Use p_val_type='symmetric' for the two-sided "
            "test on |t| (Stata boottest's default).",
            diagnostics={"p_val_type": repr(value)},
        )
    return _P_VAL_TYPES[key]


def _boot_t_pvalue(
    boot_t: np.ndarray,
    t_obs: float,
    p_val_type: str,
    constant_sign: Optional[np.ndarray] = None,
) -> float:
    """Bootstrap p-value of ``t_obs`` against the draws ``boot_t``.

    Strict inequalities, as Stata ``boottest`` and R ``fwildclusterboot``:
    a draw equal to the observed statistic is not more extreme. A draw
    with constant weights (``constant_sign`` +1 / -1) reproduces
    ``+t_obs`` / ``-t_obs`` exactly in exact arithmetic, so it is a tie
    with ``|t_obs|`` (and the +1 draw with ``t_obs``) and is never counted,
    whatever the last bit of its computed ``t_b`` happens to be (the rule
    of :func:`statspai.inference.wild_bootstrap._symmetric_boot_pvalue`).
    """
    t = float(t_obs)
    draws = np.asarray(boot_t, dtype=float)
    sign = (
        np.zeros(len(draws), dtype=np.int8)
        if constant_sign is None
        else np.asarray(constant_sign)
    )
    if p_val_type == "symmetric":
        return float(np.mean((np.abs(draws) > abs(t)) & (sign == 0)))
    # the -1 draw is exactly -t_obs: compare that value, not its round-off
    signed = np.where(sign == -1, -t, draws)
    live = sign != 1
    lower = float(np.mean((signed < t) & live))
    upper = float(np.mean((signed > t) & live))
    if p_val_type == "lower":
        return lower
    if p_val_type == "upper":
        return upper
    return float(min(1.0, 2.0 * min(lower, upper)))


# ---------------------------------------------------------------------------
# Multi-coefficient joint Wald wild cluster bootstrap
# ---------------------------------------------------------------------------


@dataclass
class BootWaldResult(ResultProtocolMixin):
    """Outcome of :func:`boottest_wald` (joint hypothesis bootstrap)."""

    R: np.ndarray
    r: np.ndarray
    wald_obs: float
    pvalue: float
    n_boots: int
    weights: str
    boot_wald_dist: np.ndarray
    df: int  # rank(R) — number of restrictions

    def summary(self) -> str:
        return (
            f"sp.fast.boottest_wald  |  H0: Rβ = r  |  q={self.df}  "
            f"weights={self.weights}  B={self.n_boots}\n"
            f"  Wald = {self.wald_obs:.4f}    p = {self.pvalue:.4f}"
        )

    def to_dict(self) -> dict:
        """Return a JSON-safe payload, including the full bootstrap draws."""
        return {
            "kind": "fast_boottest_wald_result",
            "R": _jsonable(self.R),
            "r": _jsonable(self.r),
            "wald_obs": _jsonable(self.wald_obs),
            "pvalue": _jsonable(self.pvalue),
            "n_boots": _jsonable(self.n_boots),
            "weights": self.weights,
            "boot_wald_dist": _jsonable(self.boot_wald_dist),
            "df": _jsonable(self.df),
        }

    def to_agent_summary(self) -> dict:
        """Return a compact joint-bootstrap summary for agent workflows."""
        return {
            "kind": "fast_boottest_wald_agent_summary",
            "restriction_df": _jsonable(self.df),
            "test_statistic": {"wald_obs": _jsonable(self.wald_obs)},
            "pvalue": _jsonable(self.pvalue),
            "n_boots": _jsonable(self.n_boots),
            "weights": self.weights,
            "bootstrap_distribution": _distribution_summary(self.boot_wald_dist),
        }


def boottest_wald(
    X: np.ndarray,
    y: np.ndarray,
    cluster: np.ndarray,
    R: np.ndarray,
    r: Optional[np.ndarray] = None,
    *,
    weights: str = "rademacher",
    B: int = 9999,
    seed: Optional[int] = None,
    obs_weights: Optional[np.ndarray] = None,
    extra_df: int = 0,
) -> BootWaldResult:
    """Wild cluster bootstrap of the joint linear hypothesis ``R β = r``.

    Computes the Wald statistic ``W = (R β - r)' (R V R')^{-1} (R β - r)``
    using the CR1 cluster-robust variance, then bootstraps under the null
    by imposing the constraint ``R β_R = r`` on the restricted fit and
    drawing wild cluster weights as in :func:`boottest`. The p-value is
    one-sided on the upper tail of the Wald distribution.

    Parameters
    ----------
    X : ndarray, shape (n, k)
    y : ndarray, shape (n,)
    cluster : ndarray, shape (n,)
        Cluster ids.
    R : ndarray, shape (q, k)
        Restriction matrix; full row rank required (q ≤ k).
    r : ndarray, shape (q,), optional
        Right-hand side. Default zero vector.
    weights : {"rademacher", "webb"}
    B : int
    seed : int, optional
    obs_weights : ndarray, optional
    extra_df : int, default 0
        Additional residual-DOF charge in the CR1 small-sample factor
        (used both for the observed Wald and uniformly across bootstrap
        replicas). Pass ``Σ(G_k - 1)`` for FE-residualised ``X`` — same
        convention as :func:`crve` and :func:`boottest`.

    Returns
    -------
    BootWaldResult
    """
    if weights not in ("rademacher", "webb"):
        raise MethodIncompatibility(
            f"weights={weights!r}; expected 'rademacher' or 'webb'"
        )
    if extra_df < 0:
        raise MethodIncompatibility(f"extra_df={extra_df}; must be >= 0")

    n, k = X.shape
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    if R.shape[1] != k:
        raise MethodIncompatibility(f"R has {R.shape[1]} cols but X has {k}")
    q = R.shape[0]
    if q < 1:
        raise MethodIncompatibility("R must have at least one row")
    if q > k:
        raise MethodIncompatibility(f"R has {q} rows > k={k}; over-determined")
    # Rank check: full row rank
    if _matrix_rank(R) < q:
        raise MethodIncompatibility("R must have full row rank")
    if r is None:
        r = np.zeros(q, dtype=np.float64)
    else:
        r = np.asarray(r, dtype=np.float64).reshape(-1)
        if r.shape[0] != q:
            raise MethodIncompatibility(f"r has length {r.shape[0]} but R has {q} rows")

    rng = np.random.default_rng(seed)
    cluster_codes, G = _factorize_cluster_labels(
        cluster,
        n,
        context="boottest_wald",
    )

    w = _prepare_weights(obs_weights, n, context="boottest_wald")

    # --- Unrestricted fit + observed Wald ---
    XtWX = X.T @ (X * w[:, None])
    bread = np.linalg.inv(XtWX)
    beta_full = bread @ (X.T @ (w * y))
    resid_full = y - X @ beta_full
    V_full = crve(
        X,
        resid_full,
        cluster,
        weights=w,
        bread=bread,
        type="cr1",
        extra_df=extra_df,
    )
    diff = R @ beta_full - r
    RVRT = R @ V_full @ R.T
    # Fewer clusters than restrictions: the observed statistic and every
    # draw keep the restrictions Stata's `test` keeps, as boottest does.
    wald_obs, tested, _ = wald_or_drop(diff, RVRT, "boottest_wald")
    if not tested:
        raise NumericalInstability(
            "R V R' has no variance; the restriction matrix may be redundant "
            "given the data."
        )

    # --- Restricted fit: β_R = β_full - V R' (R V R')^{-1} (R β_full - r) ---
    # NB: V here is the *unweighted* (X'WX)^{-1}; this gives the constrained
    # WLS solution that exactly satisfies R β_R = r (Greene 2003 §6.4).
    bread_RT = bread @ R.T  # (k, q)
    RbreadRT = R @ bread_RT  # (q, q)
    beta_R = beta_full - bread_RT @ np.linalg.solve(RbreadRT, diff)
    fitted_R = X @ beta_R
    resid_R = y - fitted_R

    weight_fn = _rademacher_weights if weights == "rademacher" else _webb6_weights
    cr1_factor = (G / (G - 1.0)) * ((n - 1.0) / max(n - k - extra_df, 1))
    Xw = X * w[:, None]
    XwT = Xw.T

    boot_wald = np.empty(B)
    for b in range(B):
        v_g = weight_fn(rng, G)
        v_i = v_g[cluster_codes]
        y_b = fitted_R + v_i * resid_R
        beta_b = bread @ (XwT @ y_b)
        resid_b = y_b - X @ beta_b
        score_b = resid_b[:, None] * Xw  # (n, k)
        cs = np.zeros((G, k))
        np.add.at(cs, cluster_codes, score_b)
        meat = cs.T @ cs
        V_b = (bread @ meat @ bread) * cr1_factor
        diff_b = R @ beta_b - r
        RVR_b = R @ V_b @ R.T
        boot_wald[b] = wald_or_drop(diff_b, RVR_b, "", warn=False).statistic

    finite_mask = np.isfinite(boot_wald)
    if not finite_mask.any():
        raise NumericalInstability("All bootstrap Wald stats were singular; aborting")
    pvalue = float(np.mean(boot_wald[finite_mask] >= wald_obs))

    return BootWaldResult(
        R=R,
        r=r,
        wald_obs=wald_obs,
        pvalue=pvalue,
        n_boots=int(finite_mask.sum()),
        weights=weights,
        boot_wald_dist=boot_wald[finite_mask],
        df=q,
    )


# ---------------------------------------------------------------------------
# Bell-McCaffrey / Imbens-Kolesar Satterthwaite DOF for CR2 t-tests
# ---------------------------------------------------------------------------


def cluster_dof_bm(
    X: np.ndarray,
    cluster: np.ndarray,
    *,
    contrast: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
) -> float:
    """Bell-McCaffrey / Imbens-Kolesar Satterthwaite DOF for a single
    linear contrast under CR2 cluster-robust inference.

    For testing ``H0: c'β = c0`` with the CR2 sandwich variance, the
    cluster-robust t-statistic is approximated by ``t_{ν_BM}`` where

        ν_BM = (Σ_g λ_g)² / Σ_g λ_g²

    and ``λ_g = c' V_g c`` is the cluster-g contribution to the CR2
    sandwich under IID null errors:

        V_g = bread X_g'^T W_g (I - H_gg)^{-1} W_g X_g bread,
        H_gg = X_g · bread · X_g'^T · diag(w_g).

    Equivalently, with ``A_g = (I - H_gg)^{-1/2}`` and ``v = X_g · bread · c``,
    ``λ_g = ||A_g · W_g · v||²`` — the form used by this implementation
    for numerical stability (eigendecomposition of the symmetrised
    ``I - 0.5(H + H')`` with eigenvalue floor 1e-12, matching :func:`crve`'s
    CR2 path).

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Regressors (already FE-residualised if applicable).
    cluster : ndarray, shape (n,)
        Cluster identifiers.
    contrast : ndarray, shape (k,)
        Linear restriction ``c`` being tested.
    weights : ndarray, shape (n,), optional
        Observation weights. Default 1.
    bread : ndarray, shape (k, k), optional
        Pre-computed inverse Hessian / ``(X'WX)^{-1}``.

    Returns
    -------
    float
        ``ν_BM``, bounded between 1 and ``G - 1`` for well-conditioned
        problems. Use this in place of the naive ``G - 1`` cluster DOF
        when calling ``scipy.stats.t`` for finite-sample inference.

    Notes
    -----
    Only ships the **single-contrast** Satterthwaite DOF. Multi-contrast
    (Wald / matrix Satterthwaite) DOF is the natural follow-up and lives
    next to :func:`boottest_wald` in scope.

    Convention vs ``clubSandwich``
    ------------------------------
    Both this implementation and R's ``clubSandwich::coef_test(...,
    test="Satterthwaite")`` are "Bell-McCaffrey-style" Satterthwaite
    approximations. The CR2 *variance* matches clubSandwich to the
    visible precision (verified separately). The DOF formula has
    documented implementation variants:

    - StatsPAI / BM 2002 simplified: ``ν = (Σ λ_g)² / Σ λ_g²`` —
      exactly what falls out of ``2 [E(V̂)]² / Var(V̂)`` under a Gaussian
      IID null on residuals.
    - clubSandwich (Pustejovsky-Tipton 2018): adds cross-cluster
      adjustment terms involving the working covariance ``Φ`` over the
      full residual vector.

    On a typical panel the two agree within ~5–10%. clubSandwich is
    slightly more conservative (smaller ν); StatsPAI's value is between
    that and the naive ``G - 1``. Use ``boottest`` for tight
    finite-sample inference if the difference matters.

    References
    ----------
    Bell, R. M., McCaffrey, D. F. (2002). Bias reduction in standard
    errors for linear regression with multi-stage samples. Survey
    Methodology 28(2), 169–179.

    Imbens, G. W., Kolesár, M. (2016). Robust standard errors in small
    samples: some practical advice. Review of Economics and Statistics
    98(4), 701–712.

    Pustejovsky, J. E., Tipton, E. (2018). Small-sample methods for
    cluster-robust variance estimation and hypothesis testing in fixed
    effects models. Journal of Business & Economic Statistics 36(4),
    672–683.
    """
    contrast = np.asarray(contrast, dtype=np.float64).ravel()
    n, k = X.shape
    if contrast.shape[0] != k:
        raise MethodIncompatibility(
            f"contrast has {contrast.shape[0]} entries but X has k={k} cols"
        )
    weights = _prepare_weights(weights, n, context="cluster_dof_bm")

    cluster_codes, G = _factorize_cluster_labels(
        cluster,
        n,
        context="cluster_dof_bm",
    )

    if bread is None:
        XtWX = X.T @ (X * weights[:, None])
        bread = np.linalg.inv(XtWX)

    # Pre-compute ``X · bread · contrast`` once; per-cluster only needs
    # the subset rows.
    bread_c = bread @ contrast  # (k,)
    Xbc = X @ bread_c  # (n,)

    lambdas = np.zeros(G)
    for g in range(G):
        mask = cluster_codes == g
        X_g = X[mask]
        w_g = weights[mask]
        n_g = X_g.shape[0]

        # H_gg = X_g · bread · X_g'^T diag(w_g) — same formula as :func:`crve`.
        Xb = X_g @ bread
        H_gg = Xb @ (X_g * w_g[:, None]).T
        M = np.eye(n_g) - 0.5 * (H_gg + H_gg.T)
        evals, evecs = np.linalg.eigh(M)
        evals = np.maximum(evals, 1e-12)
        inv_sqrt = (evecs * (evals**-0.5)) @ evecs.T

        # λ_g = ||A_g · W_g · v||² with v = X_g · bread · c
        v = Xbc[mask]  # (n_g,)
        Wv = w_g * v  # (n_g,)
        AWv = inv_sqrt @ Wv  # (n_g,)
        lambdas[g] = float(AWv @ AWv)

    sum_lam = float(lambdas.sum())
    sum_lam2 = float((lambdas * lambdas).sum())
    if sum_lam2 <= 0:
        # Degenerate (all λ_g = 0): contrast lies in the null space of
        # the cluster-score basis. Return G - 1 as a conservative fallback.
        return float(G - 1)
    return float(sum_lam**2 / sum_lam2)


def cluster_dof_wald_bm(
    X: np.ndarray,
    cluster: np.ndarray,
    *,
    R: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
) -> float:
    """Bell-McCaffrey / Pustejovsky-Tipton matrix Satterthwaite DOF for
    a multi-restriction Wald test under CR2 cluster-robust inference.

    Generalises :func:`cluster_dof_bm` from a 1-D contrast to a
    ``q``-row restriction matrix ``R``. For testing
    ``H0: R β = r`` with the CR2 sandwich variance, the cluster-robust
    Wald statistic ``W = (Rβ̂ - r)' (R V_CR2 R')^{-1} (Rβ̂ - r)`` is
    approximated by a (scaled) ``F_{q, ν_W}`` distribution where

        ν_W = [tr(M)]² / tr(M²)

    and ``M = Σ_g E_g E_g'`` with cluster contributions

        E_g = R · bread · X_g'^T · A_g · sqrt(W_g)    (q × n_g)
        A_g = (I_{n_g} - H_gg)^{-1/2}
        H_gg = X_g · bread · X_g'^T · diag(w_g).

    For ``q = 1`` this collapses to ``ν = (Σ λ_g)² / Σ λ_g²`` —
    bit-identical to :func:`cluster_dof_bm`.

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Regressors (already FE-residualised if applicable).
    cluster : ndarray, shape (n,)
        Cluster identifiers.
    R : ndarray, shape (q, k)
        Restriction matrix; full row rank required (q ≤ k).
    weights : ndarray, shape (n,), optional
        Observation weights. Default 1.
    bread : ndarray, shape (k, k), optional
        Pre-computed inverse Hessian / ``(X'WX)^{-1}``.

    Returns
    -------
    float
        ``ν_W``. For q ≥ 1, bounded below by ``q`` and above by
        ``q · (G - q) / G`` × something — in practice well-behaved
        problems have ``ν_W`` in ``(q, G - q + 1)``.

    Notes
    -----
    **Not equivalent to** ``clubSandwich::Wald_test(..., test="HTZ")``.
    The HTZ test uses a Hotelling-T² approximation with the more
    elaborate Pustejovsky-Tipton 2018 §3.2 moment-matching DOF, which
    is typically much smaller (more conservative) than the BM 2002 §3
    simplified ``(Σ tr)² / Σ ||·||_F²`` formula implemented here. On
    moderate panels the two can differ by 50–100%.

    For the clubSandwich-equivalent HTZ DOF, see
    :func:`cluster_dof_wald_htz` (matches R
    ``clubSandwich::Wald_test(test="HTZ")`` to ``rtol < 1e-8``).
    For the strictest small-G inference prefer :func:`boottest_wald`,
    which avoids any asymptotic approximation.

    References
    ----------
    Bell, R. M., McCaffrey, D. F. (2002). Bias reduction in standard
    errors for linear regression with multi-stage samples. Survey
    Methodology 28(2), 169–179.

    Pustejovsky, J. E., Tipton, E. (2018). Small-sample methods for
    cluster-robust variance estimation and hypothesis testing in fixed
    effects models. Journal of Business & Economic Statistics 36(4),
    672–683.
    """
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    n, k = X.shape
    if R.shape[1] != k:
        raise MethodIncompatibility(f"R has {R.shape[1]} cols but X has k={k}")
    q = R.shape[0]
    if q < 1:
        raise MethodIncompatibility("R must have at least one row")
    if q > k:
        raise MethodIncompatibility(f"R has {q} rows > k={k}; over-determined")
    if _matrix_rank(R) < q:
        raise MethodIncompatibility("R must have full row rank")

    weights = _prepare_weights(weights, n, context="cluster_dof_wald_bm")

    cluster_codes, G = _factorize_cluster_labels(
        cluster,
        n,
        context="cluster_dof_wald_bm",
    )
    if G <= q:
        raise DataInsufficient(
            f"cluster_dof_wald_bm: need G > q for a meaningful Wald DOF "
            f"(got G={G}, q={q})"
        )

    if bread is None:
        XtWX = X.T @ (X * weights[:, None])
        bread = np.linalg.inv(XtWX)

    # R · bread is the per-restriction "lifted" contribution; precompute
    # once. Shape (q, k).
    R_bread = R @ bread

    # Matrix Satterthwaite (BM 2002 §3 / IK 2016 eq 14) for q-dim Wald:
    #   ν_W = (Σ_g tr(E_g E_g'))² / Σ_g ||E_g E_g'||_F²
    # where ||·||_F is the Frobenius norm. For q=1 this collapses to
    # (Σ λ_g)² / Σ λ_g² — i.e. exactly :func:`cluster_dof_bm`.
    sum_tr = 0.0  # Σ_g tr(E_g E_g')   = Σ_g ||E_g||_F²
    sum_frob2 = 0.0  # Σ_g ||E_g E_g'||_F²  = Σ_g tr((E_g E_g')²)

    for g in range(G):
        mask = cluster_codes == g
        X_g = X[mask]
        w_g = weights[mask]
        n_g = X_g.shape[0]

        # H_gg = X_g · bread · X_g'^T · diag(w_g) — same formula as :func:`crve`.
        Xb = X_g @ bread
        H_gg = Xb @ (X_g * w_g[:, None]).T
        Hsym = 0.5 * (H_gg + H_gg.T)
        Msym = np.eye(n_g) - Hsym
        evals, evecs = np.linalg.eigh(Msym)
        evals = np.maximum(evals, 1e-12)
        inv_sqrt = (evecs * (evals**-0.5)) @ evecs.T

        # E_g = R · bread · X_g'^T · A_g · sqrt(W_g)        (q, n_g)
        sqrt_w = np.sqrt(w_g)
        RB_Xt = R_bread @ X_g.T  # (q, n_g)
        RB_Xt_A = RB_Xt @ inv_sqrt  # (q, n_g)
        E_g = RB_Xt_A * sqrt_w  # (q, n_g)

        EEt = E_g @ E_g.T  # (q, q), symmetric PSD
        sum_tr += float(np.trace(EEt))
        # ||EEt||_F² = sum of squared entries (== tr(EEt²) for symmetric)
        sum_frob2 += float(np.sum(EEt * EEt))

    if sum_frob2 <= 0:
        # Degenerate: the contrasts lie outside the cluster-score image.
        # Conservative fallback: ``q · (G - q)`` (a typical IK upper bound).
        return float(q * (G - q))
    return float(sum_tr**2 / sum_frob2)


# ---------------------------------------------------------------------------
# CR2 Wald test with the approximate Hotelling's T-squared reference
# distribution (HTZ; Pustejovsky and Tipton 2018, Section 3.2). Clean-room
# implementation; R clubSandwich was used only as a black box.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WaldTestResult(ResultProtocolMixin):
    """Outcome of a cluster-robust Wald test under CR2 sandwich.

    Mirrors the contents of R ``clubSandwich::Wald_test(...)`` so that
    cross-language replication can compare any field directly.

    Attributes
    ----------
    test : str
        Test variant. ``"HTZ"`` only in v1; future variants
        (``"HTA"``, ``"KZ"``, ``"Naive"``, ``"EDF"``) may be added.
    q : int
        Number of restrictions (rank of ``R``).
    eta : float
        Pustejovsky-Tipton 2018 §3.2 moment-matching DOF (``η``).
    F_stat : float
        Hotelling-T²-scaled F statistic ``(η - q + 1) / (η · q) · Q``.
    p_value : float
        Right-tail probability ``1 - F_{q, η-q+1}.cdf(F_stat)``.
    Q : float
        Raw cluster-robust Wald statistic ``(Rβ̂ - r)' V_R^{-1} (Rβ̂ - r)``.
    R : ndarray, shape (q, k)
        Restriction matrix.
    r : ndarray, shape (q,)
        Null value.
    V_R : ndarray, shape (q, q)
        ``R · V^CR2 · R^T``.
    """

    test: str
    q: int
    eta: float
    F_stat: float
    p_value: float
    Q: float
    R: np.ndarray
    r: np.ndarray
    V_R: np.ndarray

    def summary(self) -> str:
        return (
            f"Wald test (test={self.test!r}, q={self.q}):\n"
            f"  η = {self.eta:.4f},  F = {self.F_stat:.4f},  "
            f"p = {self.p_value:.4f}  (raw Q = {self.Q:.4f})"
        )

    def to_dict(self) -> dict:
        return {
            "test": self.test,
            "q": self.q,
            "eta": self.eta,
            "F_stat": self.F_stat,
            "p_value": self.p_value,
            "Q": self.Q,
            "R": self.R.tolist(),
            "r": self.r.tolist(),
            "V_R": self.V_R.tolist(),
        }

    def to_agent_summary(self) -> dict:
        """Return a compact CR2 Wald-test summary for agent workflows."""
        return {
            "kind": "fast_wald_test_agent_summary",
            "test": self.test,
            "q": _jsonable(self.q),
            "eta": _jsonable(self.eta),
            "F_stat": _jsonable(self.F_stat),
            "p_value": _jsonable(self.p_value),
            "Q": _jsonable(self.Q),
        }


def _symmetric_pinv_sqrt(B: np.ndarray) -> np.ndarray:
    """Symmetric square root of the Moore-Penrose inverse of a PSD matrix.

    Eigenvalues at or below ``n * eps * max(1, largest eigenvalue)`` count
    as zero (the ``B_i^{+1/2}`` of Pustejovsky and Tipton 2018, eq. 7).
    """
    B = 0.5 * (B + B.T)
    vals, vecs = np.linalg.eigh(B)
    cutoff = B.shape[0] * np.finfo(float).eps * max(1.0, float(vals.max(initial=0.0)))
    inv_sqrt = np.zeros_like(vals)
    keep = vals > cutoff
    inv_sqrt[keep] = 1.0 / np.sqrt(vals[keep])
    return (vecs * inv_sqrt) @ vecs.T


def _htz_validate(
    X: np.ndarray,
    cluster: np.ndarray,
    R: np.ndarray,
    weights: Optional[np.ndarray],
    bread: Optional[np.ndarray],
) -> tuple:
    """Shared input checks of the HTZ helpers; returns ``(X, R, codes, G, M)``."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, k = X.shape
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    if R.shape[0] == 0:
        raise ValueError("R must have at least one row (one restriction).")
    if R.shape[1] != k:
        raise ValueError(
            f"R has {R.shape[1]} cols but X has {k} columns; R must be (q, k)."
        )
    q = R.shape[0]
    if _matrix_rank(R) < q:
        raise ValueError(f"R must have full row rank (rank {_matrix_rank(R)} < q={q}).")
    if weights is not None:
        w = _prepare_weights(weights, n, context="HTZ", strictly_positive=True)
        if np.ptp(w) > 1e-12 * float(np.max(np.abs(w))):
            raise NotImplementedError(
                "HTZ with non-uniform weights is not implemented: the working "
                "model here is Phi = I with unweighted (or equally weighted) "
                "least squares."
            )
    codes, n_clusters = _factorize_cluster_labels(cluster, n, context="HTZ")
    if n_clusters <= q:
        raise ValueError(
            f"HTZ needs more clusters than restrictions (G > q); got G={n_clusters}, "
            f"q={q}."
        )
    if bread is None:
        # columns to unit length first: the pseudo-inverse drops directions
        # below 1e-15 of the largest, which the unit of a regressor decides
        size = np.linalg.norm(X, axis=0)
        size[size == 0] = 1.0
        Xs = X / size
        M = _pinv(Xs.T @ Xs) / np.outer(size, size)
    else:
        M = np.asarray(bread, dtype=np.float64)
        if M.shape != (k, k):
            raise ValueError(f"bread must be ({k}, {k}), got {M.shape}.")
    return X, R, codes, n_clusters, M


def _htz_per_cluster_quantities(
    X: np.ndarray,
    cluster: np.ndarray,
    *,
    R: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
) -> dict:
    """Per-cluster pieces of the CR2 Wald test (Pustejovsky and Tipton 2018).

    With ``M = (X'X)^{-1}``, ``H = X M X'`` and working model ``Phi = I``:

    * ``A_g_sqrtW[g]`` -- the CR2 adjustment ``A_g = (I - H_gg)^{+1/2}``
      (eq. 7-8; with unweighted least squares ``W = I``);
    * ``G_g[g]`` -- the ``(q, n_g)`` map ``R M X_g'``, so that the CR2
      estimate of ``Var(R beta)`` is ``sum_g G_g A_g e_g e_g' A_g G_g'``;
    * ``U_g[g]`` -- ``A_g X_g M R'`` (``n_g x q``), the cluster blocks of the
      vectors ``p_si`` of eq. (13) before the ``(I - H)`` projection;
    * ``Omega`` -- the expectation of that CR2 estimate under the working
      model (equal to ``R M R'`` when the CR2 estimator is exactly unbiased,
      Theorem 1);
    * ``cluster_codes``, ``G`` (number of clusters), ``M``.
    """
    X, R, codes, n_clusters, M = _htz_validate(X, cluster, R, weights, bread)
    q = R.shape[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_clusters + 1))
    MR = M @ R.T  # (k, q)
    A_list, G_list, U_list, XU_list = [], [], [], []
    n_singleton = 0
    for g in range(n_clusters):
        idx = order[bounds[g] : bounds[g + 1]]
        X_g = X[idx]
        if idx.size == 1:
            n_singleton += 1
        H_gg = X_g @ M @ X_g.T
        A_g = _symmetric_pinv_sqrt(np.eye(idx.size) - H_gg)
        U_g = A_g @ (X_g @ MR)  # (n_g, q)
        A_list.append(A_g)
        G_list.append((X_g @ MR).T)  # (q, n_g)
        U_list.append(U_g)
        XU_list.append(X_g.T @ U_g)  # (k, q)
    if n_singleton:
        warnings.warn(
            f"HTZ: {n_singleton} singleton cluster(s); their CR2 adjustment "
            "rests on a single leverage value.",
            RuntimeWarning,
            stacklevel=3,
        )
    # Expectation under Phi = I of sum_g G_g A_g e_g e_g' A_g G_g':
    # E[e e'] = (I - H), so the (g, g) block is I - H_gg.
    Omega = np.zeros((q, q))
    for g in range(n_clusters):
        idx = order[bounds[g] : bounds[g + 1]]
        X_g = X[idx]
        block = np.eye(idx.size) - X_g @ M @ X_g.T
        GA = G_list[g] @ A_list[g]
        Omega += GA @ block @ GA.T
    Omega = 0.5 * (Omega + Omega.T)
    return {
        "cluster_codes": codes,
        "G": n_clusters,
        "q": q,
        "M": M,
        "A_g_sqrtW": A_list,
        "G_g": G_list,
        "U_g": U_list,
        "XtU_g": XU_list,
        "Omega": Omega,
    }


def _htz_eta_from_quantities(qty: dict) -> float:
    """Degrees of freedom ``eta`` of the AHT test, eq. (13).

    ``eta = q (q + 1) / sum_{s,t} sum_{i,j} (p_si'p_tj p_ti'p_sj +
    p_si'p_sj p_ti'p_tj)`` with ``p_si = (I - H)_i' A_i X_i M R' g_s`` and
    ``g_s`` the columns of ``Omega^{-1/2}``. With ``u_si`` the cluster block
    ``A_i X_i M R' g_s``, ``p_si'p_tj = 1{i = j} u_si'u_tj - (X_i'u_si)' M
    (X_j'u_tj)`` because ``(I - H)`` is symmetric and idempotent, so no
    ``n``-vector is ever formed.
    """
    q = qty["q"]
    M = qty["M"]
    # Restrictions to unit variance: eta does not depend on their scale, but
    # the eigenvectors lose the small ones when the units differ.
    size = np.sqrt(np.clip(np.diag(qty["Omega"]), 0.0, None))
    size[size == 0] = 1.0
    vals, vecs = np.linalg.eigh(qty["Omega"] / np.outer(size, size))
    if vals.min() <= 0:
        raise NumericalInstability(
            "HTZ: the working-model variance of R beta is singular; the "
            "restrictions are not identified by the clustered design.",
            recovery_hint="Drop restrictions on coefficients that the "
            "clusters cannot separate.",
        )
    Om_isqrt = (vecs / np.sqrt(vals)) @ vecs.T / size[:, None]  # columns g_s
    n_clusters = qty["G"]
    # Within-cluster Gram blocks E_i[s, t] = u_si'u_ti and stacked X_i'u_si.
    E = np.empty((n_clusters, q, q))
    W = np.empty((M.shape[0], n_clusters * q))
    for i in range(n_clusters):
        Ui = qty["U_g"][i] @ Om_isqrt
        E[i] = Ui.T @ Ui
        W[:, i * q : (i + 1) * q] = qty["XtU_g"][i] @ Om_isqrt
    # K[(i, s), (j, t)] = p_si'p_tj
    K = -(W.T @ M @ W)
    for i in range(n_clusters):
        K[i * q : (i + 1) * q, i * q : (i + 1) * q] += E[i]
    K4 = K.reshape(n_clusters, q, n_clusters, q)  # [i, s, j, t]
    # sum_{s,t,i,j} K[i,s,j,t] K[i,t,j,s]
    term_cross = float(np.einsum("isjt,itjs->", K4, K4))
    # sum_{i,j} (sum_s K[i,s,j,s])^2
    trace_ij = np.einsum("isjs->ij", K4)
    term_diag = float(np.sum(trace_ij * trace_ij))
    total = term_cross + term_diag
    if not total > 0:
        raise NumericalInstability(
            "HTZ: zero total variance of the normalised CR2 estimate.",
            recovery_hint="Check the design: the restrictions may not vary "
            "within or across clusters.",
        )
    eta = float(q * (q + 1) / total)
    if eta <= q - 1:
        raise NumericalInstability(
            f"HTZ degrees of freedom eta={eta:.4g} <= q - 1 (q={q}): the "
            "F(q, eta - q + 1) reference distribution does not exist for this "
            "design.",
            recovery_hint="Test fewer restrictions at once, or use "
            "sp.fast.boottest_wald for a bootstrap Wald test.",
            diagnostics={"eta": eta, "q": q},
        )
    return eta


def cluster_dof_wald_htz(
    X: np.ndarray,
    cluster: np.ndarray,
    *,
    R: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
) -> float:
    """Degrees of freedom of the approximate Hotelling's T-squared (HTZ) test.

    The ``eta`` of Pustejovsky and Tipton (2018, Section 3.2, eq. 13) for
    ``H0: R beta = r`` under the CR2 sandwich with working model
    ``Phi = I``: the Wishart degrees of freedom that match the mean and the
    total variance of the normalised CR2 estimate of ``Var(R beta)``. For
    ``q = 1`` it is the Bell-McCaffrey Satterthwaite DOF with cross-cluster
    terms. Matches R ``clubSandwich``'s ``Wald_test(test = "HTZ")``
    (``df_denom + q - 1``), run as a black box.

    Parameters
    ----------
    X : (n, k) design matrix of the fitted OLS model.
    cluster : (n,) cluster labels.
    R : (q, k) restriction matrix of full row rank.
    weights : optional (n,) weights; only equal weights are supported.
    bread : optional (k, k) ``(X'X)^{-1}``.

    Returns
    -------
    float
        ``eta``; the test's denominator DOF is ``eta - q + 1``.

    References
    ----------
    pustejovsky2018small; bell2002bias.
    """
    qty = _htz_per_cluster_quantities(X, cluster, R=R, weights=weights, bread=bread)
    return _htz_eta_from_quantities(qty)


def cluster_wald_htz(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster: np.ndarray,
    *,
    R: np.ndarray,
    beta: np.ndarray,
    r: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
) -> WaldTestResult:
    """Cluster-robust Wald test with the CR2 sandwich and the HTZ F reference.

    ``Q = (R beta - r)' V_R^{-1} (R beta - r)`` with ``V_R = R V^{CR2} R'``;
    under the approximate Hotelling's T-squared distribution of Pustejovsky
    and Tipton (2018, eq. 12), ``F = (eta - q + 1) / (eta q) * Q`` is
    referred to ``F(q, eta - q + 1)``, with ``eta`` from
    :func:`cluster_dof_wald_htz`. Agrees with R ``clubSandwich``'s
    ``Wald_test(..., test = "HTZ")`` (black-box fixtures in
    ``tests/fixtures/htz_clubsandwich.json`` and
    ``tests/reference_parity/_fixtures/htz_blackbox_R.json``).

    Parameters
    ----------
    X : (n, k) design matrix.
    residuals : (n,) OLS residuals ``y - X beta``.
    cluster : (n,) cluster labels.
    R : (q, k) restriction matrix of full row rank.
    beta : (k,) coefficient estimates.
    r : (q,) null values, default zeros.
    weights : optional (n,) weights; only equal weights are supported.
    bread : optional (k, k) ``(X'X)^{-1}``.

    Returns
    -------
    WaldTestResult

    References
    ----------
    pustejovsky2018small; bell2002bias.
    """
    qty = _htz_per_cluster_quantities(X, cluster, R=R, weights=weights, bread=bread)
    q = qty["q"]
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    beta = np.asarray(beta, dtype=np.float64).ravel()
    e = np.asarray(residuals, dtype=np.float64).ravel()
    if beta.shape[0] != R.shape[1]:
        raise ValueError(
            f"beta has {beta.shape[0]} entries but R has {R.shape[1]} cols."
        )
    if e.shape[0] != qty["cluster_codes"].shape[0]:
        raise ValueError("residuals and cluster must have the same length.")
    r_vec = np.zeros(q) if r is None else np.asarray(r, dtype=np.float64).ravel()
    if r_vec.shape[0] != q:
        raise ValueError(f"r has {r_vec.shape[0]} entries but R has {q} rows.")

    codes = qty["cluster_codes"]
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(qty["G"] + 1))
    V_R = np.zeros((q, q))
    for g in range(qty["G"]):
        idx = order[bounds[g] : bounds[g + 1]]
        v = qty["G_g"][g] @ (qty["A_g_sqrtW"][g] @ e[idx])
        V_R += np.outer(v, v)
    V_R = 0.5 * (V_R + V_R.T)

    diff = R @ beta - r_vec
    if not np.any(diff):
        Q = 0.0
    else:
        if is_singular(V_R, np.abs(R) @ np.abs(beta) + np.abs(r_vec)):
            # e.g. a restriction on a coefficient that is constant within
            # clusters (a cluster fixed effect): CR2 cannot estimate its
            # variance. clubSandwich stops here too.
            raise NumericalInstability(
                "HTZ: the CR2 estimate of Var(R beta) is singular, so the "
                "restrictions cannot be tested jointly.",
                recovery_hint="Drop restrictions on coefficients that do not "
                "vary within clusters (cluster fixed effects), or test fewer.",
                diagnostics={"n_restrictions": int(q)},
            )
        Q = float(diff @ np.linalg.solve(V_R, diff))

    eta = _htz_eta_from_quantities(qty)
    df2 = eta - q + 1
    F_stat = (eta - q + 1) / (eta * q) * Q
    if Q == 0.0:
        p_value = 1.0
    else:
        from .._deferred import stats as _stats

        p_value = float(_stats.f.sf(F_stat, q, df2))
    return WaldTestResult(
        test="HTZ",
        q=int(q),
        eta=float(eta),
        F_stat=float(F_stat),
        p_value=p_value,
        Q=float(Q),
        R=R.copy(),
        r=r_vec.copy(),
        V_R=V_R,
    )


__all__ = [
    "crve",
    "boottest",
    "BootTestResult",
    "boottest_wald",
    "BootWaldResult",
    "cluster_dof_bm",
    "cluster_dof_wald_bm",
    "cluster_dof_wald_htz",
    "cluster_wald_htz",
    "WaldTestResult",
]
