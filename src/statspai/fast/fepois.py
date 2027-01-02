"""Native StatsPAI Poisson HDFE estimator.

Implements the PPML-HDFE algorithm (Correia, Guimarães, Zylkin 2020,
"Fast Poisson estimation with high-dimensional fixed effects", Stata
Journal 20(1)).

With the optional Rust kernels (``statspai_hdfe``, kernel API 2) the
whole IRLS loop runs natively in one call (``fepois_irls``): the FE
structure is built once, each iteration re-weights it and restarts every
column from its previous FE coefficients. Without them a Python IRLS loop
runs, warm-started the same way, with the weighted NumPy / Numba
residualisation.

Goals
-----
1. Numerically match ``fixest::fepois`` and Stata's ``ppmlhdfe`` on the
   coefficient vector to ~1e-6 across our medium synthetic panel.
2. Be **independent of pyfixest** — this is the path that lets us keep
   shipping ``sp.fepois`` even if pyfixest goes away or its API drifts.
3. Hand back a result object with the same surface (``coef()``,
   ``se()``, ``tidy()``, ``summary()``) so downstream code that expects
   the old shape keeps working.

What it does NOT (yet) do
-------------------------
- Anderson(m) acceleration on the IRLS outer loop (step-halving only).
- Negative-Binomial / Logit / Gaussian families. Poisson only here;
  ``feglm`` is a follow-up that swaps the family object.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin

# Optional Rust kernels (weighted demean, separation pre-pass, native
# IRLS); ``statspai._rust_backend`` decides whether they are usable.
from .._rust_backend import HAS_RUST as _HAS_RUST_HDFE
from .._rust_backend import rust as _rust_hdfe
from ..core._projection import origin_shift as _origin_shift
from ..core._projection import recentre as _recentre
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ..inference._psd import se_or_nan, warn_multiway
from ._result_protocol import jsonable as _jsonable
from ._result_protocol import tidy_records as _tidy_records
from ._validation import COLLINEAR_EIG as _COLLINEAR_EIG
from ._validation import nonempty_sample as _nonempty_sample
from ._validation import nonnegative_finite_float as _nonnegative_finite_float
from ._validation import positive_int as _positive_int
from ._validation import positive_weight_mass as _positive_weight_mass
from ._validation import require_identified_regressors as _require_identified_regressors

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class FePoisResult(ResultProtocolMixin):
    """Outcome of :func:`fepois`.

    Attributes mirror pyfixest / fixest naming so that downstream code
    that reaches for ``.coef()`` / ``.se()`` / ``.tidy()`` keeps working.
    """

    formula: str
    coef_names: List[str]
    coef_vec: np.ndarray
    vcov_matrix: np.ndarray
    n_obs: int
    n_kept: int
    n_dropped_singletons: int
    n_dropped_separation: int
    deviance: float
    log_likelihood: float
    iterations: int
    converged: bool
    fe_names: List[str]
    fe_cardinality: List[int]
    vcov_type: str
    df_residual: int = 0
    backend: str = "statspai-native"
    #: Kish effective sizes of a weighted fit (``None`` without weights)
    weight_info: Optional[Dict[str, Any]] = None
    #: Kernel that ran the IRLS fixed-effect residualisation: ``"rust"``,
    #: ``"numpy"`` or ``"none"`` (no fixed effects)
    fe_kernel: str = "numpy"

    # ------------------------------------------------------------------
    # pyfixest-compatible accessors
    # ------------------------------------------------------------------

    def coef(self) -> pd.Series:
        return pd.Series(self.coef_vec, index=self.coef_names, name="Estimate")

    def se(self) -> pd.Series:
        return pd.Series(
            se_or_nan(self.vcov_matrix), index=self.coef_names, name="Std. Error"
        )

    def vcov(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.vcov_matrix, index=self.coef_names, columns=self.coef_names
        )

    def tidy(self) -> pd.DataFrame:
        b = self.coef_vec
        s = se_or_nan(self.vcov_matrix)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(s > 0, b / s, np.nan)
        # Two-sided z-test; large-sample for fepois.
        from .._deferred import norm

        p = 2.0 * norm.sf(np.abs(t))
        return pd.DataFrame(
            {
                "Estimate": b,
                "Std. Error": s,
                "z value": t,
                "Pr(>|z|)": p,
            },
            index=self.coef_names,
        )

    def summary(self) -> str:
        lines: List[str] = []
        lines.append(
            f"sp.fast.fepois  |  {self.formula}  |  "
            f"Poisson, log link, vcov={self.vcov_type}"
        )
        lines.append(
            f"N={self.n_obs:,}  kept={self.n_kept:,}  "
            f"singletons={self.n_dropped_singletons}  "
            f"separation={self.n_dropped_separation}  "
            f"iters={self.iterations}  converged={self.converged}"
        )
        if self.fe_names:
            fe_desc = ", ".join(
                f"{n}({c:,})" for n, c in zip(self.fe_names, self.fe_cardinality)
            )
            lines.append(f"Fixed effects: {fe_desc}")
        lines.append("")
        lines.append(str(self.tidy().to_string(float_format=lambda x: f"{x:.6f}")))
        lines.append("")
        lines.append(
            f"Deviance: {self.deviance:.4f}    "
            f"Log-likelihood: {self.log_likelihood:.4f}"
        )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Lossless JSON-safe payload for Poisson HDFE results."""
        payload = {
            "kind": "fast_fepois_result",
            "model": "poisson_hdfe",
            "formula": self.formula,
            "n_obs": self.n_obs,
            "n_kept": self.n_kept,
            "n_dropped_singletons": self.n_dropped_singletons,
            "n_dropped_separation": self.n_dropped_separation,
            "deviance": self.deviance,
            "log_likelihood": self.log_likelihood,
            "iterations": self.iterations,
            "converged": self.converged,
            "vcov_type": self.vcov_type,
            "df_residual": self.df_residual,
            "backend": self.backend,
            "fe_kernel": self.fe_kernel,
            "fixed_effects": [
                {"name": name, "cardinality": cardinality}
                for name, cardinality in zip(
                    self.fe_names,
                    self.fe_cardinality,
                )
            ],
            "coefficients": _tidy_records(self.tidy()),
            "vcov": {
                "terms": list(self.coef_names),
                "matrix": self.vcov_matrix,
            },
        }
        return cast(Dict[str, Any], _jsonable(payload))

    def to_agent_summary(self, *, max_terms: int = 10) -> Dict[str, Any]:
        """Bounded agent-facing summary for fast Poisson HDFE results."""
        n_terms = len(self.coef_names)
        limit = max(int(max_terms), 0)
        rows = _tidy_records(self.tidy().head(limit))
        payload = {
            "kind": "fast_fepois_agent_summary",
            "model": "poisson_hdfe",
            "formula": self.formula,
            "n_obs": self.n_obs,
            "n_kept": self.n_kept,
            "n_dropped_singletons": self.n_dropped_singletons,
            "n_dropped_separation": self.n_dropped_separation,
            "iterations": self.iterations,
            "converged": self.converged,
            "deviance": self.deviance,
            "log_likelihood": self.log_likelihood,
            "vcov_type": self.vcov_type,
            "df_residual": self.df_residual,
            "fixed_effects": [
                {"name": name, "cardinality": cardinality}
                for name, cardinality in zip(
                    self.fe_names,
                    self.fe_cardinality,
                )
            ],
            "coefficients": rows,
            "n_terms": n_terms,
            "truncated_terms": max(n_terms - limit, 0),
            "backend": self.backend,
            "fe_kernel": self.fe_kernel,
        }
        return cast(Dict[str, Any], _jsonable(payload))

    def __repr__(self) -> str:  # pragma: no cover  - cosmetic
        return self.summary()


# ---------------------------------------------------------------------------
# Formula parsing  ("y ~ x1 + x2 | fe1 + fe2")
# ---------------------------------------------------------------------------


def _parse_fepois_formula(formula: str) -> Tuple[str, List[str], List[str]]:
    """Split ``y ~ x | fe`` into (lhs, rhs_terms, fe_terms).

    Intentionally minimal — no ``i()``, no ``^``, no IV — those land in
    Phase 3's full DSL. Here we only need the three-part split so we can
    extract the columns and run the IRLS.
    """
    if "~" not in formula:
        raise ValueError(f"formula {formula!r} missing '~'")
    lhs_str, rest = formula.split("~", 1)
    lhs = lhs_str.strip()
    if not lhs:
        raise ValueError("LHS of formula is empty")

    fe_terms: List[str] = []
    if "|" in rest:
        rhs_str, fe_str = rest.split("|", 1)
        fe_terms = [t.strip() for t in fe_str.split("+") if t.strip()]
    else:
        rhs_str = rest

    rhs_terms = [t.strip() for t in rhs_str.split("+") if t.strip()]
    if not rhs_terms:
        raise ValueError("formula must have at least one regressor on the RHS")
    return lhs, rhs_terms, fe_terms


# ---------------------------------------------------------------------------
# Weighted demean (one full sweep over K FEs, in place on a column)
# ---------------------------------------------------------------------------


def _weighted_sweep(
    col: np.ndarray,
    codes: np.ndarray,
    wsum: np.ndarray,
    weights: np.ndarray,
) -> None:
    """In-place: subtract weighted group means.

    ``mean_g(col) = sum_{i in g} w_i * col_i / sum_{i in g} w_i``. Delegates
    to the shared fused numba kernel of the HDFE absorber (one pass per
    step instead of bincount + gather temporaries), with its NumPy fallback
    when numba is unavailable.
    """
    from ..panel._hdfe_kernels import sweep_weighted

    sweep_weighted(col, weights, codes, wsum)


def _aitken_extrapolate(x0: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vector Irons-Tuck extrapolation; returns x2 if denominator degenerate.

    Identical formula to the Rust ``demean::aitken_step``. Pure NumPy because
    we run inside the (already-Python) IRLS outer loop.
    """
    d1 = x1 - x0
    d2 = x2 - 2.0 * x1 + x0
    den = float(d2 @ d2)
    if den < 1e-30:
        return x2
    alpha = float(d1 @ d2) / den
    return cast(np.ndarray, x0 - alpha * d1)


def _weighted_ap_demean_numpy(
    arr: np.ndarray,
    fe_codes_list: List[np.ndarray],
    counts_list: List[np.ndarray],
    weights: np.ndarray,
    *,
    max_iter: int = 1000,
    tol: float = 1e-10,
    accelerate: bool = True,
    accel_period: int = 5,
) -> Tuple[np.ndarray, int, bool]:
    """Pure-NumPy weighted alternating-projection demean.

    Returns the residualised array (copy), iter count, and convergence
    flag. Used inside the IRLS loop where the weight vector ``w = mu``
    changes each iteration.

    Mirrors the Rust ``demean_column_inplace`` algorithm: AP sweep +
    Irons-Tuck extrapolation every ``accel_period`` sweeps, with the
    "max|x_acc| < 10*base_scale" safeguard against blow-up.
    """
    if arr.ndim == 1:
        squeeze = True
        arr = arr.reshape(-1, 1)
    else:
        squeeze = False
    arr = arr.astype(np.float64, copy=True)
    n, p = arr.shape

    K = len(fe_codes_list)
    if K == 0:
        if squeeze:
            return arr.ravel(), 0, True
        return arr, 0, True

    # Pre-compute weighted group sums per FE
    wsum_list: List[np.ndarray] = []
    for k in range(K):
        wsum_list.append(
            np.bincount(
                fe_codes_list[k], weights=weights, minlength=counts_list[k].size
            )
        )

    # K=1 closed form
    if K == 1:
        for j in range(p):
            _weighted_sweep(arr[:, j], fe_codes_list[0], wsum_list[0], weights)
        if squeeze:
            return arr.ravel(), 1, True
        return arr, 1, True

    iters = 0
    converged_all = True
    for j in range(p):
        col = arr[:, j]
        base_scale = float(np.max(np.abs(col))) + 1e-30
        stop_threshold = tol * base_scale
        hist: List[np.ndarray] = []
        col_iters = 0
        col_conv = False
        for it in range(max_iter):
            before = col.copy()
            for k in range(K):
                _weighted_sweep(col, fe_codes_list[k], wsum_list[k], weights)
            mdx = float(np.max(np.abs(col - before)))
            col_iters = it + 1
            if mdx <= stop_threshold:
                col_conv = True
                break
            if accelerate:
                hist.append(col.copy())
                if len(hist) >= 3 and (it + 1) % accel_period == 0:
                    acc = _aitken_extrapolate(hist[-3], hist[-2], hist[-1])
                    # Safeguard: only accept the jump if it doesn't blow up.
                    if float(np.max(np.abs(acc))) < 10.0 * base_scale:
                        col[:] = acc
                    hist.clear()
        arr[:, j] = col
        iters = max(iters, col_iters)
        if not col_conv:
            converged_all = False

    if squeeze:
        return arr.ravel(), iters, converged_all
    return arr, iters, converged_all


def _weighted_ap_demean(
    arr: np.ndarray,
    fe_codes_list: List[np.ndarray],
    counts_list: List[np.ndarray],
    weights: np.ndarray,
    *,
    max_iter: int = 1000,
    tol: float = 1e-10,
    accelerate: bool = True,
    accel_period: int = 5,
    state: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, int, bool]:
    """Dispatcher: Rust weighted kernel when available, NumPy otherwise.

    - K=0 (no-op) and K=1 (closed form) stay on the NumPy path because
      FFI overhead would dominate.
    - K>=2 with the Rust kernels: ``statspai_hdfe.demean_2d_weighted``
      (kernel API 2), which iterates on the FE coefficients over a sparse
      cross-tabulation of the two largest FEs, in parallel over columns.
    - Rust unavailable: ``_weighted_ap_demean_numpy`` (the NumPy
      reference).
    - Worker-firm shaped data, on which projections crawl: conjugate
      gradients on the normal equations (``_fe_cg``), with or without Rust.
      ``state`` is a dict an IRLS loop passes to every call so that work
      carries over between iterations.

    The two paths solve the same weighted projection with different
    iterations, so they agree to within the stopping tolerance, not bit
    for bit (``test_rust_weighted_demean_matches_numpy_kernel``).
    """
    K = len(fe_codes_list)
    if K >= 2 and accelerate:
        from ._fe_cg import residualise_cg

        block = np.array(
            arr.reshape(-1, 1) if arr.ndim == 1 else arr, dtype=np.float64, order="F"
        )
        cg = residualise_cg(block, fe_codes_list, weights, state=state)
        if cg is not None:
            return (block.ravel() if arr.ndim == 1 else block), max(cg.iters), True
    if not _HAS_RUST_HDFE or K < 2:
        return _weighted_ap_demean_numpy(
            arr,
            fe_codes_list,
            counts_list,
            weights,
            max_iter=max_iter,
            tol=tol,
            accelerate=accelerate,
            accel_period=accel_period,
        )

    squeeze = arr.ndim == 1
    src = arr.reshape(-1, 1) if squeeze else arr
    arr_F = np.array(src, dtype=np.float64, order="F", copy=True)
    infos = _rust_hdfe.demean_2d_weighted(
        arr_F,
        [np.ascontiguousarray(c, dtype=np.int64) for c in fe_codes_list],
        [np.ascontiguousarray(c, dtype=np.float64) for c in counts_list],
        np.ascontiguousarray(weights, dtype=np.float64),
        int(max_iter),
        0.0,
        float(tol),
        bool(accelerate),
        int(accel_period),
    )

    iters = max(int(d["iters"]) for d in infos) if infos else 0
    converged_all = all(bool(d["converged"]) for d in infos) if infos else True

    if squeeze:
        return arr_F.ravel(), iters, converged_all
    return arr_F, iters, converged_all


# ---------------------------------------------------------------------------
# Separation detection (Correia 2020 §3.4 informal heuristic)
# ---------------------------------------------------------------------------


def _drop_separation_dispatcher(
    y: np.ndarray,
    fe_codes: List[np.ndarray],
) -> np.ndarray:
    """Dispatcher: Rust ``statspai_hdfe.separation_mask`` when available;
    falls back to the pure-NumPy ``_drop_separation`` reference otherwise.

    Returns a length-n boolean keep-mask (True = keep, False = drop).
    Output is bit-for-bit identical between paths within the iterative
    fixed-point semantics (the order of inter-FE iterations may differ
    by one pass when the cascade structure is degenerate, but the final
    fixed-point set is identical — verified in
    ``test_separation_rust_matches_python``).
    """
    if _HAS_RUST_HDFE and hasattr(_rust_hdfe, "separation_mask"):
        # Rust path: pre-compute g_per_fe (cardinality per FE) the same
        # way the NumPy reference does (max code + 1, since codes are
        # dense in [0, G_k) by construction).
        g_per_fe = np.array(
            [int(c.max()) + 1 if c.size else 0 for c in fe_codes],
            dtype=np.int64,
        )
        mask_u8 = _rust_hdfe.separation_mask(
            np.ascontiguousarray(y, dtype=np.float64),
            list(fe_codes),
            g_per_fe,
        )
        return cast(np.ndarray, mask_u8.astype(bool, copy=False))
    return _drop_separation(y, fe_codes)


def _drop_separation(y: np.ndarray, fe_codes_list: List[np.ndarray]) -> np.ndarray:
    """Identify rows in zero-only FE clusters (Poisson separation).

    Returns a keep-mask. Iterative: if dropping rows in one FE creates
    a new zero-only cluster in another, repeat. Mirrors what
    ``pyfixest`` and ``ppmlhdfe`` do as their first pre-pass.
    """
    n = y.size
    keep = np.ones(n, dtype=bool)
    while True:
        dropped = False
        for codes in fe_codes_list:
            ck = codes[keep]
            yk = y[keep]
            G = int(ck.max()) + 1 if ck.size else 0
            if G == 0:
                continue
            sums = np.bincount(ck, weights=yk, minlength=G)
            zero_groups = np.where(sums == 0)[0]
            if zero_groups.size == 0:
                continue
            mask_local = np.isin(ck, zero_groups)
            if mask_local.any():
                gidx = np.where(keep)[0]
                keep[gidx[mask_local]] = False
                dropped = True
        if not dropped:
            break
    return keep


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@weight_rule("sp.fast.fepois")
def fepois(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str = "iid",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    maxiter: int = 50,
    tol: float = 1e-10,
    fe_tol: float = 1e-10,
    fe_maxiter: int = 1000,
    drop_singletons: bool = True,
    drop_separation: bool = True,
    ssc: str = "fixest",
    weights_as: Optional[str] = None,
) -> FePoisResult:
    """Poisson regression with high-dimensional fixed effects.

    Native StatsPAI implementation of the PPML-HDFE algorithm
    (Correia-Guimarães-Zylkin 2020). The public interface mirrors
    pyfixest's ``fepois`` so existing user code keeps running.

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2 | fe1 + fe2"``. The DSL here is intentionally
        minimal — see ``sp.fepois`` (the pyfixest-backed entry point) if
        you need ``i()``, ``^``, IV, etc.
    data : pd.DataFrame
        Must contain all columns referenced in ``formula``.
    vcov : {"iid", "hc1", "cr1"}
        Variance-covariance estimator. ``"cr1"`` is one-way cluster-
        robust (Liang-Zeger); its small-sample factor follows ``ssc``.
        CR2/CR3 are not yet
        wired in for fepois — the WLS leverage adjustment requires
        weighting the H_gg matrix by ``μ`` (the IRLS working weight),
        which the generic :func:`crve` doesn't separate from the score
        weights. See :func:`crve` for OLS / linear cluster sandwich.
    cluster : str, optional
        Column name of cluster identifiers. Required when
        ``vcov="cr1"``; rejected otherwise. NaN cluster values raise.
    weights : str, optional
        Column name of observation weights (e.g. survey / frequency
        weights). Each obs's contribution to the log-likelihood is
        scaled by ``w_i``; the IRLS working weight becomes ``w_i * mu_i``.
        ``None`` (default) is the unweighted MLE. With ``vcov='iid'`` they
        are frequency weights: the model-based variance scales with them.
    weights_as : {'frequency', 'sampling'}, optional
        What the weights are. ``'frequency'`` is what ``weights=`` alone
        already means. ``'sampling'`` (Stata ``[pw=]``) gives the same
        coefficients with ``vcov='hc1'``, unless ``vcov=`` or
        ``cluster=`` asks for another. Saying which also silences the
        warning about dispersed weights under the model-based variance.
        ``'analytic'`` is refused.
    maxiter : int
        Outer IRLS iteration cap.
    tol : float
        Relative deviance change for IRLS convergence.
    fe_tol, fe_maxiter : float, int
        Inner alternating-projection demean controls.
    drop_singletons : bool
    drop_separation : bool
        Drop rows whose FE level has all-zero outcomes (Poisson cannot
        identify them anyway).
    ssc : {"fixest", "statspai"}, default "fixest"
        Small-sample convention for the covariance. Coefficients do not
        depend on it.

        - ``"fixest"`` reproduces R ``fixest::fepois`` defaults. With
          ``K = p + ΣG_k - (dims - 1)`` (the absorbed effects span the
          intercept): ``iid`` scales the inverse information by
          ``(n - 1)/(n - K)``, ``hc1`` scales the sandwich by
          ``n/(n - K)``, and ``cr1`` uses ``G/(G - 1) * (n - 1)/(n - K_c)``
          where ``K_c`` leaves out absorbed dimensions nested in the
          clusters (keeping the intercept when all of them are).
        - ``"statspai"`` is the convention through 1.36.0, kept to reproduce
          old numbers: ``n/(n - p - Σ(G_k - 1))`` for ``iid`` and ``hc1``,
          and every absorbed level charged in ``cr1``, which inflates
          clustered standard errors when the effects are nested in the
          clusters (8% on the reference panel).

    Returns
    -------
    FePoisResult
    """
    from ..fixest._basis import without_near_dependence

    def _fit(text: str, frame: pd.DataFrame, near_eig: float) -> Any:
        return _fepois_fit(
            text,
            frame,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            maxiter=maxiter,
            tol=tol,
            fe_tol=fe_tol,
            fe_maxiter=fe_maxiter,
            drop_singletons=drop_singletons,
            drop_separation=drop_separation,
            ssc=ssc,
            weights_as=weights_as,
            near_eig=near_eig,
        )[0]

    fit: FePoisResult = without_near_dependence(_fit, formula, data, "sp.fast.fepois")
    if cluster is not None and not isinstance(cluster, str):
        lost = int((np.diag(fit.vcov_matrix) < 0).sum())
        warn_multiway("sp.fast.fepois", lost, np.diag(fit.se()), fit.coef_names)
    return fit


def _fepois_fit(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str = "iid",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    maxiter: int = 50,
    tol: float = 1e-10,
    fe_tol: float = 1e-10,
    fe_maxiter: int = 1000,
    drop_singletons: bool = True,
    drop_separation: bool = True,
    ssc: str = "fixest",
    weights_as: Optional[str] = None,
    note_weights: bool = True,
    near_eig: float = _COLLINEAR_EIG,
) -> Tuple[FePoisResult, Dict[str, Any]]:
    """Body of :func:`fepois`.

    Also returns the arrays ``sp.fepois`` reports on its native path: the
    estimation-sample mask, the outcome, the fitted means and the
    parameter count behind each small-sample factor.
    """
    if ssc not in ("fixest", "statspai"):
        raise MethodIncompatibility(
            f"fepois: ssc={ssc!r}; supported: 'fixest' or 'statspai'",
            diagnostics={"ssc": ssc},
        )
    # weights_as=: what the weights are; sampling weights take hc1 unless
    # another variance was asked for.
    from ..core._agent_summary import resolve_weights_as

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry="sp.fast.fepois",
    )
    if weights_as == "sampling" and cluster is None and vcov == "iid":
        vcov = "hc1"
    if vcov not in ("iid", "hc1", "cr1"):
        raise MethodIncompatibility(
            f"fepois: vcov={vcov!r}; supported: 'iid', 'hc1', or 'cr1'"
        )
    if vcov == "cr1" and cluster is None:
        raise MethodIncompatibility("fepois: vcov='cr1' requires cluster=<column name>")
    if cluster is not None and vcov in ("iid", "hc1"):
        raise MethodIncompatibility(
            f"fepois: cluster={cluster!r} provided but vcov={vcov!r}; "
            "set vcov='cr1' to compute cluster-robust SE"
        )
    maxiter = _positive_int(maxiter, name="maxiter", context="fepois")
    fe_maxiter = _positive_int(fe_maxiter, name="fe_maxiter", context="fepois")
    tol = _nonnegative_finite_float(tol, name="tol", context="fepois")
    fe_tol = _nonnegative_finite_float(fe_tol, name="fe_tol", context="fepois")

    lhs, rhs_terms, fe_terms = _parse_fepois_formula(formula)

    # Pull the literal "1" out of RHS as an intercept request. ``fixest``
    # auto-adds an intercept when there is no FE block; we match that.
    user_intercept = "1" in rhs_terms
    rhs_terms = [t for t in rhs_terms if t != "1"]
    add_intercept = user_intercept or not fe_terms

    needed_cols = [lhs] + rhs_terms + fe_terms
    if weights is not None:
        needed_cols = needed_cols + [weights]
    # ``cluster`` may name two columns (two-way clustering, internal).
    cl_cols: List[str] = (
        []
        if cluster is None
        else [cluster] if isinstance(cluster, str) else list(cluster)
    )
    if cluster is not None:
        needed_cols = needed_cols + cl_cols
    missing = [c for c in needed_cols if c not in data.columns]
    if missing:
        raise MethodIncompatibility(f"fepois: columns missing from data: {missing}")

    n_obs = len(data)
    _nonempty_sample(n_obs, context="fepois")
    y = data[lhs].to_numpy(dtype=np.float64).copy()
    if not np.isfinite(y).all():
        raise MethodIncompatibility(
            f"fepois: outcome column {lhs!r} has non-finite values"
        )
    if (y < 0).any():
        raise MethodIncompatibility("fepois: Poisson y must be non-negative")
    if weights is not None:
        obs_weights = data[weights].to_numpy(dtype=np.float64).copy()
        if (obs_weights < 0).any():
            raise MethodIncompatibility(
                f"fepois: weights column {weights!r} contains negative values"
            )
        if not np.isfinite(obs_weights).all():
            raise MethodIncompatibility(
                f"fepois: weights column {weights!r} contains " "non-finite values"
            )
        _positive_weight_mass(
            obs_weights,
            context=f"fepois weights column {weights!r}",
        )
    else:
        obs_weights = None

    cl_codes_full: List[np.ndarray] = []
    for col in cl_cols:
        # Reject NaN: ambiguous treatment, force the user to handle upstream.
        codes_c, _ = pd.factorize(
            data[col].to_numpy(),
            sort=False,
            use_na_sentinel=True,
        )
        if (codes_c < 0).any():
            raise MethodIncompatibility(
                f"fepois: cluster column {col!r} contains NaN; "
                "drop or impute upstream"
            )
        cl_codes_full.append(codes_c)
    cluster_arr_full = data[cl_cols[0]].to_numpy() if len(cl_cols) == 1 else None
    X_user = (
        data[rhs_terms].to_numpy(dtype=np.float64).copy()
        if rhs_terms
        else np.empty((n_obs, 0), dtype=np.float64)
    )
    if X_user.ndim == 1:
        X_user = X_user.reshape(-1, 1)
    if not np.isfinite(X_user).all():
        raise MethodIncompatibility(
            "fepois: regressor columns contain non-finite values"
        )
    if add_intercept:
        X = np.column_stack([np.ones(n_obs, dtype=np.float64), X_user])
        coef_names_full = ["(Intercept)"] + list(rhs_terms)
    else:
        X = X_user
        coef_names_full = list(rhs_terms)

    # Factorise FEs
    fe_codes_raw: List[np.ndarray] = []
    fe_card_raw: List[int] = []
    for fe_name in fe_terms:
        codes, uniq = pd.factorize(
            data[fe_name],
            sort=False,
            use_na_sentinel=True,
        )
        if (codes < 0).any():
            raise MethodIncompatibility(
                f"fepois: NaN in fixed effect column {fe_name!r}"
            )
        fe_codes_raw.append(codes.astype(np.int64))
        fe_card_raw.append(len(uniq))

    # Iterative pre-passes:
    # 1. Singleton drop  → reduces residual DOF correctly
    # 2. Separation drop → removes Poisson-unidentified rows (zero-only FE
    #    clusters can't be fit by exp(eta) > 0).
    # We track each pass's contribution separately so users can see
    # which kind of row got removed (was a debt left over from the
    # original Phase 2 ship).
    keep = np.ones(n_obs, dtype=bool)
    n_dropped_singletons = 0
    n_dropped_separation = 0

    if drop_singletons and fe_terms:
        from .demean import _detect_singletons as _ds

        keep_s = _ds(fe_codes_raw, n_obs)
        n_dropped_singletons = int((~keep_s).sum())
        keep &= keep_s

    if drop_separation and fe_terms:
        # Always run on the *current* keep subset — singletons may have
        # already pruned rows, so we must respect that mask. One unified
        # path handles both "no singletons dropped" and "some dropped"
        # cleanly.
        sub_idx = np.where(keep)[0]
        sub_codes = [c[keep] for c in fe_codes_raw]
        sub_keep = _drop_separation_dispatcher(y[keep], sub_codes)
        n_dropped_separation = int((~sub_keep).sum())
        keep[sub_idx[~sub_keep]] = False

    n_kept = int(keep.sum())
    if n_kept == 0:
        raise ValueError(
            "All rows dropped by singleton + separation pre-passes. Common "
            "causes: too-fine FE structure relative to N, or all-zero "
            "outcomes in every FE cluster. Disable the drops with "
            "drop_singletons=False "
            "/ drop_separation=False to inspect what happens."
        )
    n, p = X[keep].shape if n_kept < n_obs else X.shape
    if p == 0:
        raise ValueError(
            "No regressors after parsing — formula must include at least one "
            "RHS term (or '1' for an intercept)."
        )

    if n_kept < n_obs:
        # Re-densify FE codes on the kept subset
        fe_codes: List[np.ndarray] = []
        counts_list: List[np.ndarray] = []
        for codes_k in fe_codes_raw:
            ck = codes_k[keep]
            dense, uniq = pd.factorize(ck, sort=False)
            dense = dense.astype(np.int64)
            G = len(uniq)
            fe_codes.append(dense)
            counts_list.append(np.bincount(dense, minlength=G).astype(np.float64))
        y = y[keep]
        X = X[keep]
        if obs_weights is not None:
            obs_weights = obs_weights[keep]
        if cluster_arr_full is not None:
            cluster_arr_full = cluster_arr_full[keep]
        cl_codes_full = [c[keep] for c in cl_codes_full]
    else:
        fe_codes = []
        counts_list = []
        for codes_k, G in zip(fe_codes_raw, fe_card_raw):
            fe_codes.append(codes_k.copy())
            counts_list.append(np.bincount(codes_k, minlength=G).astype(np.float64))

    basis: Optional[np.ndarray] = None
    if not fe_codes:
        X, basis = _recentre(X)
    elif (shift := _origin_shift(X)) is not None:
        X = X - shift  # the fixed effects absorb it

    # ----- IRLS / PPML-HDFE main loop -----
    # n, p already computed and guarded above; reassign in case X was masked
    n, p = X.shape
    # Effective per-obs weight in IRLS is ``mu * obs_weights``.
    # Default to 1 so the unweighted MLE path is unchanged.
    if obs_weights is None:
        obs_weights = np.ones(n, dtype=np.float64)
    else:
        _positive_weight_mass(
            obs_weights,
            context=f"fepois kept sample weights column {weights!r}",
        )
    # Initialisation: add a small jitter so log(y) is defined for y=0.
    mu = np.maximum(y, 1.0) + 0.1
    eta = np.log(mu)
    deviance = float("inf")
    converged = False
    iters_used = 0

    # Worker-firm shaped data: the compiled loop residualises by projections,
    # which crawl there, so the loop below runs with ``_fe_cg`` instead.
    from ._fe_cg import suits

    slow_graph = suits(fe_codes)
    use_native_rust_irls = (
        _HAS_RUST_HDFE
        and hasattr(_rust_hdfe, "fepois_irls")
        and len(fe_codes) >= 1
        and not slow_graph
    )

    if use_native_rust_irls:
        # Native Rust IRLS path — single PyO3 call drives the entire
        # state machine. Eliminates 12 FFI round-trips and per-iter
        # Python overhead (z/w computation, dispatcher setup, asfortranarray,
        # dict packing/unpacking).
        x_F = np.asfortranarray(X)
        g_per_fe_arr = np.array([c.size for c in counts_list], dtype=np.int64)
        config_dict = {
            "maxiter": int(maxiter),
            "tol": float(tol),
            "fe_tol": float(fe_tol),
            "fe_maxiter": int(fe_maxiter),
            "eta_clip": 30.0,
            "accel_period": 5,
            "max_halvings": 10,
        }
        result = _rust_hdfe.fepois_irls(
            np.ascontiguousarray(y, dtype=np.float64),
            x_F,
            list(fe_codes),
            g_per_fe_arr,
            np.ascontiguousarray(obs_weights, dtype=np.float64),
            config_dict,
        )
        beta = np.asarray(result["beta"], dtype=np.float64)
        # x_tilde returned as flat F-order data; reshape to (n, p).
        x_tilde_flat = np.asarray(result["x_tilde_flat"], dtype=np.float64)
        x_tilde_n = int(result["x_tilde_n"])
        x_tilde_p = int(result["x_tilde_p"])
        X_tilde = x_tilde_flat.reshape(x_tilde_p, x_tilde_n).T
        w = np.asarray(result["w"], dtype=np.float64)
        eta = np.asarray(result["eta"], dtype=np.float64)
        mu = np.asarray(result["mu"], dtype=np.float64)
        deviance = float(result["deviance"])
        iters_used = int(result["iters"])
        converged = bool(result["converged"])
        fe_kernel = "rust"
        if bool(result.get("singular", False)):
            # name the redundant columns when the residualised design shows them
            if np.isfinite(X_tilde).all() and np.isfinite(w).all():
                _require_identified_regressors(
                    X,
                    X_tilde,
                    coef_names_full,
                    context="fepois",
                    weights=w,
                    tol_rel=fe_tol,
                    near_eig=near_eig,
                )
            raise NumericalInstability(
                "fepois: the weighted normal equations are singular: a "
                "regressor is perfectly collinear with the fixed effects or "
                "with the other regressors.",
                recovery_hint=(
                    "Drop regressors the fixed effects absorb (unit- or "
                    "time-level variables) and duplicated regressors."
                ),
            )
        if not bool(result.get("fe_converged", True)):
            warnings.warn(
                "fepois: the fixed-effect residualisation did not converge "
                f"within fe_maxiter={fe_maxiter} sweeps in the last IRLS "
                "iteration; the estimates may be inaccurate.",
                ConvergenceWarning,
                stacklevel=2,
            )
    else:
        if not fe_codes:
            fe_kernel = "none"
        elif slow_graph:
            fe_kernel = "cg"
        else:
            fe_kernel = "rust" if (_HAS_RUST_HDFE and len(fe_codes) >= 2) else "numpy"
        # Python IRLS fallback (Phase A / B0 dispatcher path).
        # Warm start (as fixest / ppmlhdfe): the weighted residual-maker M_w
        # annihilates anything in the FE span, so M_w(z - f) = M_w z for the
        # previous iteration's FE component f. Starting the alternating
        # projections from z - f instead of z leaves the fixed point
        # unchanged and cuts the sweeps as IRLS converges.
        fe_prev: Optional[np.ndarray] = None
        fe_ok = True
        fe_state: Dict[str, Any] = {"suits": slow_graph}
        for it in range(maxiter):
            z = eta + (y - mu) / mu
            w = mu * obs_weights

            # Weighted within-transform of z and X by FE
            zX = np.column_stack([z, X])
            zX_tilde, _, fe_ok = _weighted_ap_demean(
                zX if fe_prev is None else zX - fe_prev,
                fe_codes,
                counts_list,
                w,
                max_iter=fe_maxiter,
                tol=fe_tol,
                state=fe_state,
            )
            fe_prev = zX - zX_tilde
            z_tilde, X_tilde = zX_tilde[:, 0], zX_tilde[:, 1:]

            # WLS on demeaned:
            # (X_tilde' W X_tilde) beta = X_tilde' W z_tilde.
            Xw = X_tilde * w[:, None]
            XtWX = X_tilde.T @ Xw
            XtWz = X_tilde.T @ (w * z_tilde)
            try:
                beta = np.linalg.solve(XtWX, XtWz)
            except np.linalg.LinAlgError as exc:
                # name the redundant columns when the residualised design
                # shows them, as the compiled path does
                if np.isfinite(X_tilde).all() and np.isfinite(w).all():
                    _require_identified_regressors(
                        X,
                        X_tilde,
                        coef_names_full,
                        context="fepois",
                        weights=w,
                        tol_rel=fe_tol,
                        near_eig=near_eig,
                    )
                raise NumericalInstability(
                    f"WLS step failed at iter {it}: {exc}. Check for "
                    "perfect collinearity or all-zero weights."
                ) from exc

            # eta_new = X*beta + alpha (FE) (Correia 2020, sec. 3.1).
            # P_FE^w(z - X*beta) =
            #   (z - X*beta) - (z_tilde - X_tilde*beta)
            # so eta_new = z - (z_tilde - X_tilde @ beta).
            eta_new = z - (z_tilde - X_tilde @ beta)
            # Numerical guard on eta to keep mu in float64 range.
            np.clip(eta_new, -30.0, 30.0, out=eta_new)
            mu_new = np.exp(eta_new)

            # Step-halving if deviance non-decreases.
            # Use the weighted deviance when ``weights=`` was supplied so the
            # scalar tracks the actual log-likelihood we're optimising.
            new_dev = _poisson_deviance(y, mu_new, obs_weights)
            halvings = 0
            while new_dev > deviance and halvings < 10 and np.isfinite(deviance):
                eta_new = 0.5 * (eta_new + eta)
                np.clip(eta_new, -30.0, 30.0, out=eta_new)
                mu_new = np.exp(eta_new)
                new_dev = _poisson_deviance(y, mu_new, obs_weights)
                halvings += 1

            rel = abs(new_dev - deviance) / max(1.0, abs(new_dev))
            eta = eta_new
            mu = mu_new
            deviance = new_dev
            iters_used = it + 1
            if rel < tol:
                converged = True
                break
        if not fe_ok:
            warnings.warn(
                "fepois: the fixed-effect residualisation did not converge "
                f"within fe_maxiter={fe_maxiter} sweeps in the last IRLS "
                "iteration; the estimates may be inaccurate.",
                ConvergenceWarning,
                stacklevel=2,
            )

    # An absorbed regressor comes back from the residualisation as rounding
    # noise, which the linear solve does not catch; check explicitly.
    _require_identified_regressors(
        X,
        X_tilde,
        coef_names_full,
        context="fepois",
        weights=w,
        tol_rel=fe_tol,
        near_eig=near_eig,
    )

    # ----- Variance-covariance -----
    # IID:  Var(beta) = sigma^2 * (X_tilde' W X_tilde)^-1 with sigma^2 = 1
    # for canonical Poisson. We use the more conservative HC1 by default.
    # X_tilde and w from the loop belong to the iterate before the last step.
    # At the default tolerance that is 1e-5 off in a robust standard error,
    # so both are taken at the estimate itself. X_tilde differs from X by the
    # absorbed effects only, and is the better start for the residualisation.
    w = mu * obs_weights
    if fe_codes:
        X_tilde, _, vcov_ok = _weighted_ap_demean(
            X_tilde,
            fe_codes,
            counts_list,
            w,
            max_iter=fe_maxiter,
            tol=fe_tol,
            state={"suits": slow_graph},
        )
        if converged and not vcov_ok:
            warnings.warn(
                "fepois: the fixed-effect residualisation at the estimate did "
                f"not converge within fe_maxiter={fe_maxiter} sweeps; the "
                "standard errors may be inaccurate.",
                ConvergenceWarning,
                stacklevel=2,
            )
    XtWX = X_tilde.T @ (X_tilde * w[:, None])
    try:
        XtWX_inv = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(f"vcov inversion failed: {exc}") from exc

    # Small-sample convention (see ``ssc`` in the docstring). The fixest
    # factors were identified against fixest 0.14 to eight digits on one-
    # and two-dimension models; tests/reference_parity/
    # test_fast_fepois_fixest_parity.py pins them.
    fe_card = [int(c.size) for c in counts_list]
    if ssc == "fixest":
        from .feols import _fixest_fe_dof, _is_nested_in_cluster

        fe_dof = _fixest_fe_dof(fe_card)
        df_resid = n - p - fe_dof
        iid_factor = (n - 1) / df_resid if df_resid > 0 else 1.0
        if vcov == "cr1" and len(cl_cols) == 1:
            free = [
                card
                for codes_k, card in zip(fe_codes, fe_card)
                if not _is_nested_in_cluster(codes_k, cluster_arr_full)
            ]
            if not fe_card:
                cr1_extra_df = 0
            elif not free:
                cr1_extra_df = 1  # the intercept the nested effects span
            else:
                cr1_extra_df = int(sum(free) - (len(free) - 1))
        else:
            cr1_extra_df = fe_dof
    else:
        fe_dof = sum(card - 1 for card in fe_card)
        df_resid = n - p - fe_dof
        iid_factor = n / df_resid if df_resid > 0 else 1.0
        cr1_extra_df = fe_dof

    # Two-way clustering: both dimensions and their intersection, with an
    # absorbed effect nested in any of them left out of K (fixest).
    n_clusters = 0
    cl_dims: List[Tuple[np.ndarray, int]] = []
    if len(cl_cols) > 2:
        raise MethodIncompatibility(
            "fepois: clustering on more than two dimensions is not supported natively"
        )
    if len(cl_cols) == 2:
        from .feols import _fixest_cluster_fe_dof_codes

        for codes_c in cl_codes_full:
            dense_c, levels_c = pd.factorize(codes_c, sort=False)
            cl_dims.append((dense_c, len(levels_c)))
        (ca, ga), (cb, gb) = cl_dims
        inter, levels_ab = pd.factorize(ca.astype(np.int64) * gb + cb, sort=False)
        cl_dims.append((inter, len(levels_ab)))
        n_clusters = min(ga, gb)
        if n_clusters < 2:
            raise DataInsufficient(
                f"fepois: need at least 2 clusters, got {n_clusters}"
            )
        if ssc == "fixest":
            cr1_extra_df = _fixest_cluster_fe_dof_codes(
                fe_codes, fe_card, [c for c, _ in cl_dims]
            )

    if vcov == "iid":
        # Poisson canonical: dispersion = 1; the inverse information is
        # scaled by the small-sample factor only.
        vcov_mat = XtWX_inv * iid_factor
    elif vcov == "hc1":
        # HC1 sandwich: meat = Σ_i s_i s_i' where s_i is the score row,
        # w_i * (y_i - mu_i) * x̃_i. The observation weight belongs in the
        # score: without it a weighted fit paired a weighted bread with an
        # unweighted meat (standard errors 43% to 46% off fixest's on the
        # reference panel).
        score_w = obs_weights if obs_weights is not None else 1.0
        u = (score_w * (y - mu))[:, None] * X_tilde
        meat = u.T @ u
        vcov_mat = XtWX_inv @ meat @ XtWX_inv
        if df_resid > 0:
            vcov_mat = vcov_mat * (n / df_resid)
    elif cl_dims:  # cr1, two-way: M_a + M_b - M_ab, smallest G
        from .inference import _cr1_meat

        uw = (obs_weights if obs_weights is not None else 1.0) * (y - mu)
        meat = np.zeros((p, p))
        for (codes_c, g_c), sign in zip(cl_dims, (1.0, 1.0, -1.0)):
            meat += sign * _cr1_meat(X_tilde, uw, codes_c, g_c)
        vcov_mat = (XtWX_inv @ meat @ XtWX_inv) * (
            (n_clusters / (n_clusters - 1.0))
            * ((n - 1.0) / max(n - p - cr1_extra_df, 1))
        )
    else:  # cr1 cluster-robust
        # Poisson cluster meat: M = Σ_g (Σ_i w_i x̃_i (y_i - μ_i))²
        # where w_i are the **observation** weights (frequency / survey),
        # not the IRLS working weights μ. For unweighted MLE w_i ≡ 1.
        # bread = (X̃' diag(μ * w) X̃)^{-1} (already in XtWX_inv).
        # crve's score formula is `(u * weights)[:,None] * X` so passing
        # weights=obs_weights produces obs_weights * (y - μ) * X̃ —
        # exactly the weighted Poisson score row.
        from .inference import crve as _crve

        score_weights = (
            obs_weights if obs_weights is not None else np.ones(n, dtype=np.float64)
        )
        vcov_mat = _crve(
            X_tilde,
            y - mu,
            cluster_arr_full,
            weights=score_weights,
            bread=XtWX_inv,
            type="cr1",
            extra_df=cr1_extra_df,
        )

    if basis is not None:
        beta, vcov_mat = basis @ beta, basis @ vcov_mat @ basis.T

    # The Poisson log-likelihood, constant included: sum w (y log mu - mu
    # - log y!), as fixest's logLik and Stata ppmlhdfe's e(ll) report it
    # (log y! through the gamma function, so a non-integer outcome has
    # one too). Through 1.43.1 the constant was left out.
    from scipy.special import gammaln

    log_lik = float(
        np.sum(
            obs_weights * (y * np.log(np.maximum(mu, 1e-30)) - mu - gammaln(y + 1.0))
        )
    )

    weight_info: Optional[Dict[str, Any]] = None
    if weights is not None and note_weights:
        from ..core._agent_summary import note_weight_diagnostics

        weight_info = {}
        note_weight_diagnostics(
            weight_info,
            obs_weights,
            {"iid": "classical", "hc1": "hc1", "cr1": "cluster"}[vcov],
            entry="sp.fast.fepois",
            robust_option="vcov='hc1' or vcov='cr1' with cluster=",
            classical_reading="frequency weights (Stata [fw=])",
            classical_assumption=(
                "frequencies (each row standing for w identical observations)"
            ),
            cluster_keys=cluster_arr_full if vcov == "cr1" else None,
            cluster=cluster,
            weights_as=weights_as,
        )

    result = FePoisResult(
        formula=formula,
        coef_names=coef_names_full,
        coef_vec=beta,
        vcov_matrix=vcov_mat,
        n_obs=n_obs,
        n_kept=n_kept,
        n_dropped_singletons=n_dropped_singletons,
        n_dropped_separation=n_dropped_separation,
        deviance=deviance,
        log_likelihood=log_lik,
        iterations=iters_used,
        converged=converged,
        fe_names=list(fe_terms),
        fe_cardinality=fe_card,
        vcov_type=vcov,
        df_residual=int(max(df_resid, 0)),
        weight_info=weight_info,
        fe_kernel=fe_kernel,
    )
    arrays = {
        "keep_mask": keep,
        "y": y,
        "mu": mu,
        "eta": eta,
        "w": obs_weights,
        "cluster": cluster_arr_full,
        "n_clusters": (
            n_clusters
            if cl_dims
            else (
                int(pd.unique(cluster_arr_full).size)
                if cluster_arr_full is not None
                else 0
            )
        ),
        "df_k": int(p + fe_dof),
        "df_k_cluster": int(p + cr1_extra_df),
        "fe_codes": fe_codes,
        "fe_card": fe_card,
    }
    return result, arrays


def _poisson_deviance(
    y: np.ndarray,
    mu: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Poisson deviance.

    ``weights`` defaults to 1; passing a per-obs weight vector returns the
    weighted deviance so step-halving tracks the weighted log-likelihood
    we're actually optimising under ``weights=``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(y > 0, y * np.log(y / np.maximum(mu, 1e-30)), 0.0)
    contributions = ratio - (y - mu)
    if weights is None:
        return float(2.0 * np.sum(contributions))
    return float(2.0 * np.sum(weights * contributions))


__all__ = ["fepois", "FePoisResult"]
