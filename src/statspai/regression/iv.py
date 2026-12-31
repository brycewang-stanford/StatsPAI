"""
Instrumental Variables estimation: unified multi-method module.

Methods
-------
- **2SLS** (Two-Stage Least Squares) — the default workhorse.
- **LIML** (Limited Information Maximum Likelihood) — better under weak
  instruments; approximately median-unbiased for over-identified models.
- **Fuller** — finite-sample corrected LIML (Fuller 1977).
- **GMM** — Efficient two-step GMM with optimal weighting matrix;
  efficient under heteroskedasticity when over-identified.
- **JIVE** — Jackknife IV estimator; reduces many-instrument bias
  (Angrist, Imbens & Krueger 1999).

All methods share the same formula interface and produce the same
``EconometricResults`` object with integrated diagnostics (first-stage F,
Sargan/Hansen J, Durbin-Wu-Hausman, Anderson-Rubin).

References
----------
- Wooldridge (2010). *Econometric Analysis of Cross Section and Panel Data*.
- Stock & Yogo (2005). Testing for Weak Instruments.
- Fuller, W. A. (1977). Some Properties of a Modification of the
  Limited Information Estimator. *Econometrica*, 45(4), 939-953.
- Hansen, L. P. (1982). Large Sample Properties of GMM Estimators.
  *Econometrica*, 50(4), 1029-1054.
- Angrist, Imbens & Krueger (1999). Jackknife Instrumental Variables
  Estimation. *Journal of Applied Econometrics*, 14(1), 57-67.
"""

import re
import warnings
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import MissingPolicy, checks_input
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._projection import _LARGE, TallGram
from ..core._projection import gram_inverse as _gram_inverse
from ..core._projection import gram_residualize as _gram_residualize
from ..core._projection import group_sums as _group_sums
from ..core._projection import residualize as _residualize
from ..core._projection import unit_lstsq as _unit_lstsq
from ..core._projection import whitener as _whitener
from ..core._vcov_spec import markout_clusters
from ..core.base import BaseEstimator, BaseModel
from ..core.results import EconometricResults
from ..core.utils import parse_formula, refuse_bar_block
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ._iv_absorbed import NO_BLOCK, AbsorbedBlock, absorbed_leverage
from ._iv_hac import hac_meat, resolve_hac_options


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"`{name}` must be a string.",
            diagnostics={name: repr(value)},
        )
    return value


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"`{name}` must be a pandas DataFrame.",
            diagnostics={name: type(value).__name__},
        )
    return value


def _not_fitted_error(accessor: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        "Model must be fitted first.",
        recovery_hint="Call fit() before accessing fitted IV diagnostics.",
        diagnostics={"accessor": accessor, "is_fitted": False},
    )


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


# ====================================================================== #
#  K-class estimator (unifies 2SLS, LIML, Fuller, and user-specified k)
# ====================================================================== #


def _k_class_fit(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    kappa: float,
    robust: str = "nonrobust",
    cluster: Optional[pd.Series] = None,
    hac: Optional[Tuple[str, int]] = None,
    tall: Optional[TallGram] = None,
    psd_correct: bool = True,
    absorbed: AbsorbedBlock = NO_BLOCK,
) -> Dict[str, Any]:
    """
    K-class IV estimator.

    When kappa = 1 this is 2SLS; when kappa equals the LIML eigenvalue
    this is LIML; when kappa = k_liml - a/(n-K) this is Fuller(a).
    ``hac = (kernel, lags)`` with ``robust='hac'`` gives the HAC variance
    (see :func:`_hac_cov`). ``tall`` is the factor of ``[X_exog, Z]`` when
    the caller has it; on a large design it carries every projection below.
    ``absorbed`` describes a fixed-effect block already swept out of the
    arrays: the diagnostics count it, the variance is rescaled by the caller
    (:func:`_scale_vcov_for_fe_dof`).
    """
    n = len(y)
    k2 = X_endog.shape[1]
    m = Z.shape[1]

    if m < k2:
        raise MethodIncompatibility(
            f"Under-identified: {m} instruments for {k2} endogenous "
            f"variables. Need at least {k2} instruments.",
            recovery_hint=(
                "Add more instruments (order condition: m ≥ k2), or drop "
                "one endogenous variable. For partial identification use "
                "sp.iv_bounds (Nevo-Rosen bounds from the instruments you "
                "have) or sp.manski_bounds (assumption-free worst case)."
            ),
            diagnostics={"n_instruments": m, "n_endogenous": k2},
            alternative_functions=["sp.iv_bounds", "sp.manski_bounds"],
        )

    # Full instrument matrix: [X_exog, Z]
    if tall is None:
        W = np.column_stack([X_exog, Z])
        tall = TallGram.of(W)
    else:
        W = tall.W

    first_stage_results = _first_stage_diagnostics(
        X_exog,
        X_endog,
        W,
        n,
        m,
        robust=robust,
        cluster=cluster,
        hac=hac,
        tall=tall,
        absorbed=absorbed,
    )

    # --- K-class second stage ---
    # beta_k = (X'(I - kappa*M_W)X)^{-1} X'(I - kappa*M_W)y
    # where M_W = I - P_W
    X_actual = np.column_stack([X_exog, X_endog])
    k = X_actual.shape[1]

    # A = I - kappa * M_W = (1 - kappa) I + kappa P_W, applied, not formed.
    if tall is not None:
        # the exogenous columns are in the column space of W
        PX = np.column_stack([X_exog, tall.project(X_endog)])
    else:
        PX = _projector(W, _gram_inverse(W))(X_actual)

    # The cross-products are formed in an orthonormal basis X T of the
    # regressors and mapped back: in the units of the data, a control whose
    # mean is large beside its spread (a Unix timestamp, a year and its
    # square) costs the inverse most of its digits.
    try:
        T = _whitener(X_actual)
        Q = X_actual @ T
        AQ = (1.0 - kappa) * Q + kappa * (PX @ T)
        QAQ = Q.T @ AQ
        QAQ_inv = np.linalg.inv(QAQ)
    except np.linalg.LinAlgError as exc:
        from statspai.exceptions import NumericalInstability

        raise NumericalInstability(
            "Singular matrix in k-class estimation. Check for collinearity.",
            recovery_hint=(
                "Run sp.vif() to locate collinear regressors; drop redundant "
                "ones. For weak-IV-robust inference without full rank in the "
                "second stage, use sp.anderson_rubin_ci."
            ),
            diagnostics={"stage": "k_class_second_stage"},
            alternative_functions=["sp.vif", "sp.anderson_rubin_ci"],
        ) from exc

    if kappa == 1.0:
        # 2SLS is least squares on the projected regressors; solving it by
        # an orthogonal factorisation keeps the digits the inverse loses
        # (on a large design, by refined normal equations that do the same)
        second = TallGram.of(PX) if tall is not None else None
        if second is not None:
            params = second.fit(y)[0]
        else:
            # unit-length columns: LAPACK's cut-off for small singular
            # values otherwise drops the constant next to a timestamp
            params = _unit_lstsq(PX, y)
    else:
        coef = np.linalg.solve(QAQ, AQ.T @ y)
        # One step of refinement: with weak instruments this matrix is
        # ill conditioned and the solve alone is good to nine digits.
        coef = coef + np.linalg.solve(QAQ, AQ.T @ (y - Q @ coef))
        params = T @ coef

    # Residuals always use actual endogenous regressors
    fitted_values = X_actual @ params
    residuals = y - fitted_values

    # --- Standard errors ---
    # The sandwich meat uses the instrument-projected regressors
    # X̂ = P_W X, not the raw X (the classic mistake that inflates 2SLS
    # cluster/robust SEs by a factor depending on first-stage fit). For
    # LIML / Fuller this is also what Stata's ``ivregress`` and
    # ``linearmodels`` compute (bit-for-bit against Stata 18 in
    # tests/reference_parity/test_vce_grammar_stata_parity.py). The
    # k-class first-order-condition form (I - κ M_W) X, used here before,
    # differs from X̂ by (κ - 1) M_W X: asymptotically negligible and zero
    # at κ = 1 (2SLS), but a ~0.05% finite-sample gap to both references.
    AX = PX @ T
    if cluster is not None:
        var_cov = _cluster_cov(AX, None, residuals, QAQ_inv, cluster, False)
    elif robust == "hac":
        var_cov = _hac_cov(AX, residuals, QAQ_inv, hac, n, k)
    elif robust != "nonrobust":
        var_cov = _robust_cov(
            AX, None, residuals, QAQ_inv, robust, n, k, absorbed.leverage
        )
    else:
        sigma2 = np.sum(residuals**2) / (n - k)
        var_cov = sigma2 * QAQ_inv
    var_cov = T @ var_cov @ T.T

    var_cov, n_negative = _finish_multiway_cov(var_cov, cluster, psd_correct)
    std_errors = _se_from_cov(var_cov, psd_correct)

    # --- Model diagnostics ---
    y_bar = np.mean(y)
    tss = np.sum((y - y_bar) ** 2)
    rss = np.sum(residuals**2)
    r_squared = 1 - rss / tss

    # Over-identification test. Sargan under i.i.d. errors; Hansen's J
    # (the ivreg2 convention) once the vcov is robust or clustered, where
    # Sargan is no longer valid.
    sargan = _sargan_test(residuals, W, m, k2, tall) if m > k2 else None
    hansen = _hansen_j(
        y, X_actual, W, residuals, robust, cluster, hac=hac, k_exog=X_exog.shape[1]
    )
    # Durbin-Wu-Hausman endogeneity test
    hausman = _hausman_test(y, X_exog, X_endog, W, tall, absorbed.rank)

    return {
        "params": params,
        "std_errors": std_errors,
        "var_cov": var_cov,
        "n_negative_eigenvalues": n_negative,
        "fitted_values": fitted_values,
        "residuals": residuals,
        "r_squared": r_squared,
        "nobs": n,
        "df_model": k - 1,
        "df_resid": n - k,
        "rss": rss,
        "tss": tss,
        "first_stage": first_stage_results,
        "sargan": sargan,
        "hansen": hansen,
        "hausman": hausman,
        "n_instruments": m,
        "n_endogenous": k2,
        "kappa": float(kappa),
        # the structural and the instrument design, for data_info["iv"]
        "X": X_actual,
        "W": W,
    }


# ====================================================================== #
#  LIML eigenvalue computation
# ====================================================================== #


def _projector(
    W: np.ndarray, WtW_inv: np.ndarray
) -> "Callable[[np.ndarray], np.ndarray]":
    """``M -> P_W M`` without forming the ``n x n`` projection matrix.

    ``P_W = W (W'W)^{-1} W'`` was built explicitly throughout this module,
    which made every IV fit O(n^2) in memory (2.9 GB at n = 8,000; out of
    memory near n = 15,000). Applying it as ``W ((W'W)^{-1} (W' M))`` is
    the same linear map at O(n k) cost.
    """

    # An orthonormal basis of the column space, not (W'W)^{-1}: the
    # normal-equations form squares the condition number of W, which costs
    # seven digits of the coefficients when the instruments are powers of
    # one variable (a cubic in class size). ``WtW_inv`` is still what the
    # callers use for leverages and what fails first on a singular W.
    Q = np.linalg.qr(W)[0]

    def apply(M: np.ndarray) -> np.ndarray:
        out: np.ndarray = Q @ (Q.T @ M)
        return out

    return apply


def _independent_instruments(
    X_exog: np.ndarray, Z: np.ndarray, tall: Optional[TallGram] = None
) -> List[int]:
    """Columns of ``Z`` that are not linear combinations of ``X_exog`` and
    the columns of ``Z`` before them.

    Each instrument is measured after the exogenous regressors and the
    instruments already kept have been projected out; one whose remaining
    sum of squares is below ``1e-11`` of its own is redundant (exact
    dependence among dummies leaves about ``1e-16``). The elimination runs
    on the cross-product of the residualised instruments, so its cost does
    not grow with the number of rows beyond forming that matrix. When
    ``X_exog`` is itself rank deficient every column is kept and the fit
    reports that.
    """
    m = Z.shape[1]
    if m == 0 or X_exog.shape[0] <= X_exog.shape[1] + m:
        return list(range(m))
    if tall is not None:
        # every pivot of [X_exog, Z] is certified a million times above the
        # threshold used here
        return list(range(m))
    if X_exog.shape[1]:
        # certified normal equations first (full rank is part of the
        # certificate); an orthogonal factorisation when they do not apply
        fast = _gram_residualize(Z, X_exog)
        if fast is not None:
            rest = fast
        else:
            Qx, Rx = np.linalg.qr(X_exog)
            diag = np.abs(np.diag(Rx))
            if diag.min() <= 1e-9 * max(diag.max(), 1e-300):
                return list(range(m))
            rest = Z - Qx @ (Qx.T @ Z)
    else:
        rest = Z
    gram = rest.T @ rest
    size = np.maximum((Z**2).sum(axis=0), 1e-300)
    keep: List[int] = []
    chol = np.zeros((m, m))  # rows: the Cholesky factor of gram[keep, keep]
    for j in range(m):
        r = len(keep)
        y = np.linalg.solve(chol[:r, :r], gram[keep, j]) if r else np.zeros(0)
        left = gram[j, j] - float(y @ y)
        if left > 1e-11 * size[j]:
            chol[r, :r] = y
            chol[r, r] = np.sqrt(left)
            keep.append(j)
    return keep


def _instrument_factor(X_exog: np.ndarray, Z: np.ndarray) -> Optional[TallGram]:
    """The :class:`TallGram` of ``[X_exog, Z]``, or ``None``."""
    k = X_exog.shape[1] + Z.shape[1]
    if X_exog.shape[0] * k * k < _LARGE:
        return None  # before the columns are copied into one array
    return TallGram.of(np.column_stack([X_exog, Z]))


def _row_leverage(W: np.ndarray, WtW_inv: np.ndarray) -> np.ndarray:
    """``diag(W (W'W)^{-1} W')`` row by row, without the ``n x n`` matrix."""
    lev: np.ndarray = np.einsum("ij,jk,ik->i", W, WtW_inv, W)
    return lev


def _validate_iv_alpha(alpha: Any) -> float:
    """Return ``alpha`` as a float in (0, 1), failing loudly otherwise."""
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"alpha must be a number in (0, 1); got {alpha!r}."
        ) from exc
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise MethodIncompatibility(f"alpha must be a number in (0, 1); got {alpha!r}.")
    return value


def _liml_kappa(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    tall: Optional[TallGram] = None,
) -> float:
    """
    Compute the LIML kappa — the smallest eigenvalue of (W0'M_exog W0)^{-1}(W0'M_Z W0),
    where W0 = [y, X_endog] and the projections are off exogenous variables.

    This is the Anderson (1951) / Anderson-Rubin LIML formulation. ``tall``
    is the factor of ``[X_exog, Z]`` on a large design.
    """
    # W0 = [y, X_endog], and the excluded instruments, both with the
    # exogenous regressors partialled out.
    if tall is None:
        tall = _instrument_factor(X_exog, Z)
    W0 = np.column_stack([y, X_endog])
    k1 = X_exog.shape[1] if X_exog.size else 0
    if k1:
        exog = None if tall is None else tall.leading(k1)
        W0 = exog.residualize(W0) if exog is not None else _residualize(W0, X_exog)

    # B = W0' M_exog W0 and A = W0' M_full W0 = B - D, where
    # D = W0' P_Zt W0 is the part of W0 the excluded instruments explain.
    # kappa solves B v = kappa A v, i.e. D v = (kappa - 1) A v.
    #
    # D is formed directly. Forming A and B each as "cross product minus
    # projection" and taking their generalized eigenvalue loses as many
    # digits as kappa is close to 1: with weak instruments kappa - 1 is
    # 1e-5 or less, and the result was good to 1e-9 only (kappa
    # 1.00000662005 where ivregress and ivreg2 both give 1.00000661921 on
    # the Angrist-Krueger sample, moving the coefficient by 1e-6).
    B = W0.T @ W0
    if tall is not None:
        # With W = [X_exog, Z] = Q L' and W0 orthogonal to X_exog, the last
        # rows of L^{-1} W'W0 are Q_2'W0, Q_2 an orthonormal basis of the
        # residualised instruments: nothing is differenced here either.
        from scipy.linalg import solve_triangular

        QW = solve_triangular(
            tall.chol,
            (tall.W.T @ W0) / tall.length[:, None],
            lower=True,
            check_finite=False,
        )[k1:]
    else:
        Zt = _residualize(Z, X_exog) if k1 else Z
        # An orthonormal basis of the instruments' column space; singular
        # directions (collinear instruments) are left out rather than given
        # an arbitrary direction.
        Q, sv, _ = np.linalg.svd(Zt, full_matrices=False)
        if sv.size:
            Q = Q[:, sv > sv.max() * max(Zt.shape) * np.finfo(float).eps]
        QW = Q.T @ W0
    D = QW.T @ QW
    A = B - D

    try:
        from scipy.linalg import eigh as _sp_eigh

        eigvals = _sp_eigh(D, A, eigvals_only=True)
        kappa = 1.0 + float(np.min(eigvals))
        if not np.isfinite(kappa) or kappa < 1 - 1e-8:
            # Numerical pathology — fall back to 2SLS rather than produce a
            # demonstrably wrong kappa.
            warnings.warn(
                f"LIML kappa computation returned {kappa}; falling back to 2SLS.",
                RuntimeWarning,
                stacklevel=2,
            )
            kappa = 1.0
    except Exception:
        warnings.warn(
            "LIML generalized eigenvalue solve failed; falling back to 2SLS.",
            RuntimeWarning,
            stacklevel=2,
        )
        kappa = 1.0

    return kappa


# ====================================================================== #
#  GMM estimator
# ====================================================================== #


#: Stata ``ivregress gmm``'s weight matrices (``hac`` with ``hac_lags=``).
_GMM_WMATRIX = ("robust", "unadjusted", "cluster", "hac")

#: display names of the ``sp.lrvar`` kernel keys, as Stata prints them
_HAC_KERNEL_LABELS = {
    "bartlett": "Bartlett",
    "parzen": "Parzen",
    "qs": "quadratic spectral",
}


def _resolve_gmm_wmatrix(
    wmatrix: Optional[str], robust: str, cluster: Any, overidentified: bool = False
) -> str:
    """The GMM weight matrix: ``wmatrix=`` if given, else the default rule.

    Without ``wmatrix=`` the weight matrix follows the variance options:
    clustered with ``cluster=``, heteroskedasticity-robust otherwise (Stata
    ``ivregress gmm``'s default, and linearmodels IVGMM's). Until 1.42 an
    over-identified call with neither a robust ``robust=`` nor ``cluster=``
    used the homoskedastic weight matrix, i.e. the 2SLS estimate; pass
    ``wmatrix='unadjusted'`` for that estimator.
    """
    if wmatrix is not None:
        if wmatrix == "cluster" and cluster is None:
            raise MethodIncompatibility(
                "wmatrix='cluster' needs cluster= (the clustering variable "
                "of the weight matrix).",
                recovery_hint="Pass cluster='<column>' with wmatrix='cluster'.",
            )
        return wmatrix
    if cluster is not None:
        return "cluster"
    if robust != "nonrobust":
        return "robust"
    if not overidentified:
        # just-identified: every weight matrix gives the IV estimate and the
        # same sandwich; keep the homoskedastic one so these fits are the
        # same numbers as before 1.42
        return "unadjusted"
    return "robust"


def _gmm_fit(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    robust: str = "nonrobust",
    cluster: Optional[pd.Series] = None,
    gmm_vcov: str = "sandwich",
    wmatrix: Optional[str] = None,
    hac_kernel: Optional[str] = None,
    hac_lags: Optional[int] = None,
    iterate: bool = False,
    tol: float = 1e-10,
    max_iter: int = 300,
    psd_correct: bool = True,
    absorbed: AbsorbedBlock = NO_BLOCK,
) -> Dict[str, Any]:
    """
    Efficient two-step GMM estimator for IV.

    ``wmatrix`` is the weight matrix (``'unadjusted'``, ``'robust'``,
    ``'cluster'`` or ``'hac'``); ``None`` derives it from ``cluster`` /
    ``robust`` as :func:`_resolve_gmm_wmatrix` does. The variance is
    clustered whenever ``cluster`` is given, whatever the weight matrix
    (Stata ``wmatrix(robust) vce(cluster c)``); several cluster variables
    give the inclusion-exclusion matrix in both places, as ``ivreg2, gmm2s
    cluster(a b)``. With ``wmatrix='hac'``
    (``hac_kernel`` / ``hac_lags`` as resolved by
    ``_iv_hac.resolve_hac_options``) the sandwich variance uses the same
    HAC estimator at the final residuals, as Stata's default
    ``vce()`` after ``wmatrix(hac kernel #)``.

    Step 1: 2SLS to get initial residuals.
    Step 2: Re-estimate with optimal weighting matrix S^{-1}.

    With ``iterate=True`` step 2 is repeated, each weight matrix built from
    the residuals of the step before, until the coefficients stop moving
    (``ivregress gmm, igmm``). The change is measured in standard errors of
    the estimates, so the rule does not depend on units.

    Under homoskedasticity this equals 2SLS. Under heteroskedasticity
    and over-identification, this is more efficient.
    """
    n = len(y)
    k2 = X_endog.shape[1]
    m = Z.shape[1]

    if m < k2:
        raise MethodIncompatibility(
            f"Under-identified: {m} instruments for {k2} endogenous "
            f"variables. Need at least {k2} instruments.",
            recovery_hint=(
                "Add more instruments (order condition: m ≥ k2), or drop "
                "one endogenous variable. For partial identification use "
                "sp.iv_bounds (Nevo-Rosen bounds from the instruments you "
                "have) or sp.manski_bounds (assumption-free worst case)."
            ),
            diagnostics={"n_instruments": m, "n_endogenous": k2},
            alternative_functions=["sp.iv_bounds", "sp.manski_bounds"],
        )

    W_data = np.column_stack([X_exog, Z])
    X_data = np.column_stack([X_exog, X_endog])
    k = X_data.shape[1]

    # The estimator does not depend on the basis of the moments or of the
    # regressors, so everything below runs in orthonormal ones and the
    # coefficients and their variance are mapped back with T at the end
    # (see _whitener: a timestamp among the controls costs no digits).
    tall = TallGram.of(W_data)
    T_w = _whitener(W_data)
    W = W_data @ T_w
    T = _whitener(X_data)
    X_actual = X_data @ T
    WtW_inv = np.eye(W.shape[1])

    # Step 1: 2SLS for initial residuals
    X_hat = W @ (W.T @ X_actual)
    resid_init = y - X_actual @ _unit_lstsq(X_hat, y)

    multiway = cluster is not None and _as_cluster_frame(cluster).shape[1] > 1

    # Step 2: Optimal weighting matrix
    # S = (1/n) sum_i (Z_i * e_i)(Z_i * e_i)' for heteroskedastic case
    if wmatrix is None:
        wmatrix = _resolve_gmm_wmatrix(None, robust, cluster)
    w_codes = None
    if wmatrix == "cluster":
        # Cluster-robust weighting matrix. Under multiway clustering it is
        # the inclusion-exclusion matrix, as in ``ivreg2, gmm2s cluster(a
        # b)``; ``_step`` refuses one that is not positive definite, as
        # ivreg2 does. (Through 1.63 the first dimension alone set both the
        # weights and the variance.)
        w_codes = _cluster_codes(_as_cluster_frame(cluster), (0,))
        n_g = int(w_codes.max()) + 1
        if multiway:
            if m == k2 and not _full_rank_moments(
                _multiway_moments(W, resid_init, cluster)
            ):
                # exactly identified: any weight gives the IV estimate
                wmatrix = "unadjusted"
                gmm_vcov = "sandwich"
        elif n_g <= W.shape[1]:
            # rank(S) <= G: there is no optimal weight matrix, and inverting
            # S anyway returned an arbitrary estimate.
            if m > k2:
                raise DataInsufficient(
                    f"method='gmm': {n_g} clusters cannot weight {W.shape[1]} "
                    "moments (exogenous regressors plus instruments); the "
                    "clustered weight matrix is singular.",
                    recovery_hint=(
                        "Use method='2sls' with cluster=, pass "
                        "wmatrix='robust', or move dummies to absorb=, which "
                        "takes them out of the moments."
                    ),
                    diagnostics={"n_clusters": n_g, "n_moments": int(W.shape[1])},
                )
            # exactly identified: any weight gives the IV estimate
            wmatrix = "unadjusted"
            gmm_vcov = "sandwich"
    elif wmatrix == "hac" and (hac_kernel is None or hac_lags is None):
        raise MethodIncompatibility(
            "wmatrix='hac' needs hac_lags= (and optionally hac_kernel=).",
            recovery_hint="Pass hac_lags=<int>.",
        )

    def _moments(resid: np.ndarray) -> np.ndarray:
        if wmatrix == "cluster" and multiway:
            S = _multiway_moments(W, resid, cluster) / n
            if not _full_rank_moments(S):
                raise DataInsufficient(
                    "method='gmm': the multiway cluster covariance of the "
                    f"{W.shape[1]} moments is not positive definite, so it "
                    "cannot weight them (Stata's ivreg2 stops here too).",
                    recovery_hint=(
                        "Use method='2sls' with the same cluster=, or pass "
                        "wmatrix='robust', which keeps the multiway variance."
                    ),
                    diagnostics={"n_moments": int(W.shape[1])},
                )
        elif wmatrix == "cluster":
            S, _ = _cluster_meat(W, resid, cast(np.ndarray, w_codes))
            S /= n
        elif wmatrix == "hac":
            S = hac_meat(W, resid, str(hac_kernel), int(hac_lags or 0))
        elif wmatrix == "robust":
            # Heteroskedasticity-robust weighting matrix
            S = (W * resid[:, np.newaxis]).T @ (W * resid[:, np.newaxis]) / n
        else:
            # Homoskedastic weighting matrix
            sigma2 = np.sum(resid**2) / n
            S = sigma2 * (W.T @ W) / n
        return np.asarray(S)

    XW = X_actual.T @ W
    Wy = W.T @ y

    def _step(resid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            S_inv = np.linalg.inv(_moments(resid))
        except np.linalg.LinAlgError:
            warnings.warn("Optimal weighting matrix singular, using 2SLS weighting")
            S_inv = WtW_inv * n
        # GMM estimator: beta = (X'W S^{-1} W'X)^{-1} X'W S^{-1} W'y
        bread = np.linalg.inv(XW @ S_inv @ XW.T)
        return S_inv, bread, bread @ XW @ S_inv @ Wy

    S_inv, bread, params = _step(resid_init)
    n_steps, converged = 1, True
    if iterate:
        converged = False
        for n_steps in range(2, max_iter + 1):
            S_inv, bread, new = _step(y - X_actual @ params)
            move = new - params
            params = new
            # squared change in units of the (efficient) standard errors
            change = float(move @ np.linalg.solve(bread, move)) / n
            if change <= tol**2:
                converged = True
                break
        if not converged:
            from ..exceptions import ConvergenceWarning

            warnings.warn(
                f"iv: iterated GMM did not settle in {max_iter} steps (last "
                f"change {max(change, 0.0) ** 0.5:.2e} standard errors). The "
                "weight matrix may have more than one fixed point; compare "
                "with method='gmm' (two-step) or raise gmm_max_iter=.",
                ConvergenceWarning,
                stacklevel=4,
            )

    fitted_values = X_actual @ params
    residuals = y - fitted_values
    params = T @ params

    # --- GMM variance -------------------------------------------------
    # ``gmm_vcov="efficient"`` reports the textbook efficient-GMM variance
    #     V = q * (X'W S^{-1} W'X)^{-1},
    # which is what ``ivreg2``/``ivreghdfe`` print. ``"sandwich"`` (the
    # StatsPAI default) keeps the full sandwich with Omega re-estimated at
    # the final residuals, which stays valid if the weight matrix is not
    # the efficient one. Both carry the finite-sample factor q of
    # ``ivregress gmm ..., small``: G/(G-1) * (n-1)/(n-k) when clustered and
    # n/(n-k) otherwise, under the unadjusted weight matrix as well (Stata 18;
    # until 1.40.1 that branch carried no factor, so small=True left the
    # large-sample variance in place). ``small=False`` divides q back out.
    if cluster is not None:
        _frame = _as_cluster_frame(cluster)
        _codes = _cluster_codes(_frame, (0,))
        # the smallest dimension under multiway clustering, as ivreg2
        _g = min(
            int(_cluster_codes(_frame, (c,)).max()) + 1 for c in range(_frame.shape[1])
        )
        ssc = (_g / (_g - 1)) * ((n - 1) / max(n - k, 1))
    else:
        ssc = n / max(n - k, 1)

    if gmm_vcov == "efficient":
        # bread == (1/n) (X'W Sigma^{-1} W'X)^{-1} because S == Sigma / n.
        var_cov = ssc * n * bread
    else:
        # Omega must match the clustering structure of the weight matrix;
        # using the heteroskedasticity form under cluster= understates the
        # variance whenever moments are correlated within cluster.
        if multiway:
            Omega = _multiway_moments(W, residuals, cluster) / n
        elif cluster is not None:
            Omega, _ = _cluster_meat(W, residuals, _codes)
            Omega = Omega / n
        elif wmatrix == "hac":
            Omega = hac_meat(W, residuals, str(hac_kernel), int(hac_lags or 0))
        else:
            We = W * residuals[:, np.newaxis]
            Omega = We.T @ We / n

        Q_xw = XW / n
        Q_xw_Sinv = Q_xw @ S_inv
        bread_n = np.linalg.inv(Q_xw_Sinv @ Q_xw.T)
        meat_n = Q_xw_Sinv @ Omega @ S_inv @ Q_xw.T
        var_cov = ssc * (bread_n @ meat_n @ bread_n) / n
    var_cov = T @ var_cov @ T.T

    var_cov, n_negative = _finish_multiway_cov(var_cov, cluster, psd_correct)
    std_errors = _se_from_cov(var_cov, psd_correct)

    # Diagnostics
    y_bar = np.mean(y)
    tss = np.sum((y - y_bar) ** 2)
    rss = np.sum(residuals**2)
    r_squared = 1 - rss / tss

    first_stage_results = _first_stage_diagnostics(
        X_exog,
        X_endog,
        W_data,
        n,
        m,
        robust=robust,
        cluster=cluster,
        hac=(
            (str(hac_kernel), int(hac_lags))
            if robust == "hac" and hac_lags is not None
            else None
        ),
        tall=tall,
        absorbed=absorbed,
    )

    # Hansen J test (GMM overidentification)
    if m > k2:
        g_bar = W.T @ residuals / n
        j_stat = float(n * g_bar @ S_inv @ g_bar)
        j_df = m - k2
        j_pvalue = float(stats.chi2.sf(j_stat, j_df))
        hansen_j = {"statistic": j_stat, "pvalue": j_pvalue, "df": j_df}
    else:
        hansen_j = None

    hausman = _hausman_test(y, X_exog, X_endog, W_data, tall, absorbed.rank)

    return {
        "params": params,
        "std_errors": std_errors,
        "var_cov": var_cov,
        "n_negative_eigenvalues": n_negative,
        "fitted_values": fitted_values,
        "residuals": residuals,
        "r_squared": r_squared,
        "nobs": n,
        "df_model": k - 1,
        "df_resid": n - k,
        "rss": rss,
        "tss": tss,
        "first_stage": first_stage_results,
        "sargan": hansen_j,  # Hansen J generalises Sargan
        "hausman": hausman,
        "n_instruments": m,
        "n_endogenous": k2,
        "kappa": None,
        # the weight matrix of the second step (residual tests read it)
        "weight_matrix": T_w @ S_inv @ T_w.T,
        "gmm_steps": n_steps,
        "gmm_converged": converged,
    }


# ====================================================================== #
#  JIVE estimator
# ====================================================================== #


def _jive_fit(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    robust: str = "nonrobust",
    cluster: Optional[pd.Series] = None,
    psd_correct: bool = True,
    absorbed: AbsorbedBlock = NO_BLOCK,
) -> Dict[str, Any]:
    """
    Jackknife IV Estimator (JIVE1).

    For each observation i, the first-stage fitted value uses
    leave-one-out: X_hat_i = P_{W,-i} X_i, and the fitted values serve as
    instruments: beta = (X_hat'X)^-1 X_hat'y. This removes the
    own-observation bias that plagues 2SLS with many instruments.

    Reference: Angrist, Imbens & Krueger (1999).
    """
    n = len(y)
    k2 = X_endog.shape[1]
    m = Z.shape[1]

    if m < k2:
        raise MethodIncompatibility(
            f"Under-identified: {m} instruments for {k2} endogenous "
            f"variables. Need at least {k2} instruments.",
            recovery_hint=(
                "Add more instruments (order condition: m ≥ k2), or drop "
                "one endogenous variable. For partial identification use "
                "sp.iv_bounds (Nevo-Rosen bounds from the instruments you "
                "have) or sp.manski_bounds (assumption-free worst case)."
            ),
            diagnostics={"n_instruments": m, "n_endogenous": k2},
            alternative_functions=["sp.iv_bounds", "sp.manski_bounds"],
        )

    W = np.column_stack([X_exog, Z])
    X_actual = np.column_stack([X_exog, X_endog])
    k = X_actual.shape[1]

    # Full projection matrix
    WtW_inv = _gram_inverse(W)
    h = _row_leverage(W, WtW_inv)  # leverage values

    # JIVE1: X_hat_i = (P_W X_endog)_i / (1 - h_ii) - h_ii/(1-h_ii) * X_endog_i
    # Equivalently: X_hat_jive_i = (P_W X_endog_i - h_ii X_endog_i) / (1 - h_ii)
    X_endog_hat_full = _projector(W, WtW_inv)(X_endog)
    # Float buffer regardless of the input dtype: an integer-typed
    # endogenous regressor (0/1 treatment, counts) would otherwise
    # truncate the leave-one-out fitted values on assignment. Same
    # failure mode fixed in _hausman_test.
    X_endog_jive = np.empty_like(X_endog, dtype=np.float64)
    for j in range(k2):
        X_endog_jive[:, j] = (X_endog_hat_full[:, j] - h * X_endog[:, j]) / (1 - h)

    # JIVE1 (Angrist, Imbens & Krueger 1999, eq. for "JIVE1"; Stata
    # ``jive, ujive1``): the leave-one-out fitted values are the
    # *instruments* of a just-identified IV step,
    #     beta = (Xh'X)^-1 Xh'y,   Xh = [X_exog, X_endog_loo].
    # Through 1.39.1 this was (Xh'Xh)^-1 Xh'y, OLS of y on the leave-one-out
    # fitted values, which is attenuated like OLS on a noisy regressor.
    X_hat_jive = np.column_stack([X_exog, X_endog_jive])
    # solved in orthonormal bases of both sides and mapped back
    T_x, T_h = _whitener(X_actual), _whitener(X_hat_jive)
    left = X_hat_jive @ T_h
    core = np.linalg.inv(left.T @ (X_actual @ T_x))
    A_inv = T_x @ core @ T_h.T
    params = T_x @ (core @ (left.T @ y))

    fitted_values = X_actual @ params
    residuals = y - fitted_values

    # Variance: the IV sandwich with Xh as the instrument,
    #     V = (Xh'X)^-1 M (X'Xh)^-1,
    # M = s^2 Xh'Xh with s^2 = e'e / (n - k) (classical; Stata ``jive``),
    # M = sum_i e_i^2 xh_i xh_i' (hc0; times n / (n - k) for hc1), or the
    # cluster / multiway sum of within-cluster score outer products with the
    # same finite-sample factor as the k-class path. ``_robust_cov`` and
    # ``_cluster_cov`` return ``bread @ meat @ bread``; called with an
    # identity bread they return the (scaled) meat M.
    # The meat is taken in the orthonormal basis too (see _is_psd for the
    # exception).
    eye_k = np.eye(k)
    n_negative = 0
    outer = T_x @ core
    if cluster is not None and _as_cluster_frame(cluster).shape[1] > 1:
        if not _is_psd(_cluster_cov(left, None, residuals, eye_k, cluster, False)):
            left, outer = X_hat_jive, A_inv
    if cluster is not None:
        meat = _cluster_cov(left, None, residuals, eye_k, cluster, False)
        meat, n_negative = _finish_multiway_cov(meat, cluster, psd_correct)
    elif robust in ("hc2", "hc3"):
        raise MethodIncompatibility(
            f"robust={robust!r} is not available with method='jive': the "
            "leverage corrections are defined for a symmetric projection, "
            "and the jackknife IV step is not one.",
            recovery_hint="Use robust='hc0' or 'hc1' (or cluster=) with JIVE.",
            diagnostics={"robust": robust, "method": "jive"},
        )
    elif robust != "nonrobust":
        meat = _robust_cov(left, None, residuals, eye_k, robust, n, k)
    else:
        sigma2 = np.sum(residuals**2) / (n - k)
        meat = sigma2 * (left.T @ left)
    var_cov = _as_float_array(outer @ meat @ outer.T)

    std_errors = _se_from_cov(var_cov, psd_correct)

    # Diagnostics
    y_bar = np.mean(y)
    tss = np.sum((y - y_bar) ** 2)
    rss = np.sum(residuals**2)

    first_stage_results = _first_stage_diagnostics(
        X_exog, X_endog, W, n, m, robust=robust, cluster=cluster, absorbed=absorbed
    )
    sargan = _sargan_test(residuals, W, m, k2) if m > k2 else None
    hausman = _hausman_test(y, X_exog, X_endog, W, absorbed_rank=absorbed.rank)

    return {
        "params": params,
        "std_errors": std_errors,
        "var_cov": var_cov,
        "n_negative_eigenvalues": n_negative,
        "fitted_values": fitted_values,
        "residuals": residuals,
        "r_squared": 1 - rss / tss,
        "nobs": n,
        "df_model": k - 1,
        "df_resid": n - k,
        "rss": rss,
        "tss": tss,
        "first_stage": first_stage_results,
        "sargan": sargan,
        "hausman": hausman,
        "n_instruments": m,
        "n_endogenous": k2,
        "kappa": None,
    }


# ====================================================================== #
#  Shared diagnostic helpers
# ====================================================================== #


#: ``rss_full <= rtol * rss_restricted`` marks an exact first stage.
_EXACT_FIRST_STAGE_RTOL = 1e-20


def _first_stage_diagnostics(
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    W: np.ndarray,
    n: int,
    m: int,
    robust: str = "nonrobust",
    cluster: Any = None,
    hac: Optional[Tuple[str, int]] = None,
    tall: Optional[TallGram] = None,
    absorbed: AbsorbedBlock = NO_BLOCK,
) -> List[Dict[str, Any]]:
    """First-stage F-statistic and partial R² for each endogenous variable.

    ``f_statistic`` tests the excluded instruments with the same variance
    estimator as the structural equation, which is what Stata's
    ``estat firststage`` reports after ``ivregress ..., vce(robust)`` /
    ``vce(cluster)``: the Wald statistic divided by ``m``, referred to
    ``F(m, n - k_W)`` (robust) or ``F(m, G - 1)`` (clustered, smallest
    dimension). Under ``robust="nonrobust"`` that Wald form is exactly the
    classical nested-RSS F. The classical statistic is always kept as
    ``f_statistic_nonrobust``: Stock-Yogo critical values are tabulated for
    it, not for the robust version.

    ``absorbed`` is the fixed-effect block swept out of the arrays; its
    dummies are first-stage regressors too and are counted as such.
    """
    k2 = X_endog.shape[1]
    kW = W.shape[1]
    if tall is not None:
        # on a large design one factor of W serves both regressions
        X_endog = np.asarray(X_endog, dtype=float)
        gamma, resid_w = tall.fit(X_endog)
        exog = tall.leading(X_exog.shape[1])
        resid_x = X_endog if exog is None else exog.residualize(X_endog)
    else:
        X_endog = np.asarray(X_endog, dtype=float)
        gamma = _unit_lstsq(W, X_endog)
        resid_w = X_endog - W @ gamma
        resid_x = _residualize(X_endog, X_exog)
    vce = "cluster" if cluster is not None else robust
    if vce != "nonrobust":
        T_w = _whitener(W)
        basis, bread = W @ T_w, np.eye(kW)

    results = []
    for j in range(k2):
        gamma_j, resid_full = gamma[:, j], resid_w[:, j]
        resid_restricted = resid_x[:, j]

        rss_full = resid_full @ resid_full
        rss_restricted = resid_restricted @ resid_restricted
        df_num = m
        df_denom = n - kW - absorbed.rank

        # An exact first stage leaves only rounding in rss_full, and the
        # ratio then prints as F = 1e33. Compare with the restricted RSS
        # (relative threshold, not == 0, so the cut does not depend on BLAS
        # rounding): such a regressor is a linear combination of the
        # instruments and exogenous regressors, F is infinite and 2SLS is
        # OLS. Stata's ivregress refuses the model; we warn.
        exact_fit = (
            rss_restricted > 0
            and df_denom > 0
            and rss_full <= _EXACT_FIRST_STAGE_RTOL * rss_restricted
        )
        if exact_fit:
            warnings.warn(
                f"First stage of endogenous regressor #{j + 1} fits exactly "
                f"(residual sum of squares {rss_full:.3g} against "
                f"{rss_restricted:.3g} without the excluded instruments): the "
                "regressor is a linear combination of the instruments and "
                "exogenous regressors, so it is not endogenous, the IV "
                "estimate equals OLS and the first-stage F is reported as "
                "inf. Stata's ivregress refuses this model.",
                AssumptionWarning,
                stacklevel=4,
            )
            f_classic, p_classic = np.inf, 0.0
        elif rss_full > 0 and df_denom > 0:
            f_classic = ((rss_restricted - rss_full) / df_num) / (rss_full / df_denom)
            p_classic = stats.f.sf(f_classic, df_num, df_denom)
        else:
            f_classic = p_classic = np.nan

        f_stat, f_pvalue, f_df_denom = f_classic, p_classic, df_denom
        if vce != "nonrobust" and np.isfinite(f_classic):
            # Excluded instruments are the last ``m`` columns of W.
            to_data = T_w
            if cluster is not None:
                V = _cluster_cov(basis, basis, resid_full, bread, cluster, False)
                if not _is_psd(V):  # multiway only
                    V = _cluster_cov(W, W, resid_full, T_w @ T_w.T, cluster)
                    to_data = np.eye(kW)
                V = V * ((n - kW) / max(n - kW - absorbed.charged, 1))
                frame = _as_cluster_frame(cluster)
                f_df_denom = (
                    min(int(frame.iloc[:, c].nunique()) for c in range(frame.shape[1]))
                    - 1
                )
            elif robust == "hac":
                V = _hac_cov(basis, resid_full, bread, hac, n, kW)
            else:
                V = _robust_cov(
                    basis,
                    basis,
                    resid_full,
                    bread,
                    robust,
                    n,
                    kW + absorbed.charged,
                    absorbed.leverage,
                )
            g_z = gamma_j[-m:]
            V_zz = to_data[-m:] @ V @ to_data[-m:].T
            # `estat firststage` tests as many instruments as the clusters
            # allow, like Stata's `test`.
            wald, df_num, _ = wald_or_drop(
                g_z,
                V_zz,
                "sp.iv: the first-stage F of the excluded instruments"
                + (f" (endogenous regressor #{j + 1})" if k2 > 1 else ""),
            )
            if not np.isfinite(wald):
                f_stat = f_pvalue = np.nan
            else:
                f_stat = wald / df_num
                f_pvalue = (
                    stats.f.sf(f_stat, df_num, f_df_denom) if f_df_denom > 0 else np.nan
                )

        results.append(
            {
                "f_statistic": f_stat,
                "f_pvalue": f_pvalue,
                "f_df": (int(df_num), int(f_df_denom)),
                "f_vce": vce,
                "f_statistic_nonrobust": f_classic,
                "partial_r_squared": (
                    1 - rss_full / rss_restricted if rss_restricted > 0 else np.nan
                ),
            }
        )

    return results


def _normalize_robust(robust: Any) -> str:
    """Canonicalise the SE-type vocabulary for the IV estimators.

    Accepts (case-insensitively) ``'nonrobust'`` / ``'hc0'`` / ``'hc1'`` /
    ``'hc2'`` / ``'hc3'`` plus the ergonomic aliases ``True`` / ``'robust'`` /
    ``'white'`` so callers can mirror Stata (``robust`` ≡ HC1) and the
    ``sp.regress`` spelling (uppercase HCk). Raises a structured taxonomy
    error for anything else instead of failing deep inside the sandwich kernel.
    """
    if robust is None or robust is False:
        return "nonrobust"
    if robust is True:
        return "hc1"  # Stata `robust` ≡ HC1
    if isinstance(robust, str):
        key = robust.strip().lower()
        aliases = {"robust": "hc1", "white": "hc0"}
        key = aliases.get(key, key)
        if key in ("nonrobust", "hc0", "hc1", "hc2", "hc3", "hac"):
            return key
    raise MethodIncompatibility(
        f"Unknown robust option: {robust!r}. Use one of 'nonrobust', "
        f"'hc0', 'hc1', 'hc2', 'hc3', 'hac' (case-insensitive), True, or "
        "'robust'.",
        recovery_hint=(
            "Use robust='nonrobust', 'hc0', 'hc1', 'hc2', 'hc3', "
            "True, 'robust', or 'white'."
        ),
        diagnostics={"robust": repr(robust)},
    )


def _robust_cov(
    X_hat: np.ndarray,
    A: Optional[np.ndarray],
    residuals: np.ndarray,
    bread: np.ndarray,
    robust_type: str,
    n: int,
    k: int,
    fe_leverage: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Heteroskedasticity-robust covariance (sandwich).

    ``fe_leverage`` is the leverage of the absorbed dummies, which adds to
    that of the residualised regressors under HC2 / HC3.
    """
    if robust_type == "hc0":
        weights = residuals**2
    elif robust_type == "hc1":
        weights = (n / (n - k)) * residuals**2
    elif robust_type in ("hc2", "hc3"):
        h = np.einsum("ij,jk,ik->i", X_hat, bread, X_hat)
        if fe_leverage is not None:
            h = h + fe_leverage
        h = np.clip(h, 0, 1 - 1e-8)
        if robust_type == "hc2":
            weights = residuals**2 / (1 - h)
        else:
            weights = residuals**2 / (1 - h) ** 2
    else:
        raise ValueError(f"Unknown robust type: {robust_type}")

    meat = (X_hat * weights[:, None]).T @ X_hat
    return _as_float_array(bread @ meat @ bread)


def _hac_cov(
    X_hat: np.ndarray,
    residuals: np.ndarray,
    bread: np.ndarray,
    hac: Optional[Tuple[str, int]],
    n: int,
    k: int,
) -> np.ndarray:
    """HAC sandwich ``n/(n-k) * bread (n S) bread`` of the scores ``X_hat u``.

    ``S = hac_meat(X_hat, u, kernel, lags)`` is the kernel-weighted
    long-run covariance over the rows in their order (Stata ``ivregress
    ..., vce(hac kernel lags) small``; ``small=False`` removes the
    ``n/(n-k)`` factor, giving ``ivreg2 ..., robust bw(lags + 1)``).
    """
    if hac is None:
        raise MethodIncompatibility(
            "robust='hac' needs hac_lags= (and optionally hac_kernel=).",
            recovery_hint="Pass hac_lags=<int>.",
        )
    meat = n * hac_meat(X_hat, residuals, hac[0], int(hac[1]))
    return _as_float_array((n / max(n - k, 1)) * (bread @ meat @ bread))


def _normalise_cluster(cluster: Any) -> Optional[Tuple[str, ...]]:
    """Return cluster column names when ``cluster`` names columns.

    Accepts ``"county"``, ``"county + ym"`` (Stata/fixest spelling) and
    ``["county", "ym"]``. Returns ``None`` for array-likes, which are
    handled as data rather than as column references.
    """
    if cluster is None:
        return None
    if isinstance(cluster, str):
        return tuple(t.strip() for t in cluster.split("+") if t.strip())
    if isinstance(cluster, (list, tuple)) and all(isinstance(c, str) for c in cluster):
        return tuple(cluster)
    return None


def _as_cluster_frame(cluster: Any) -> pd.DataFrame:
    """Normalise any cluster specification to a ``(n, d)`` DataFrame.

    Accepts a Series, a DataFrame (one column per clustering dimension),
    a 1-D array, or a 2-D array. Multiway clustering is signalled by
    ``d > 1``.
    """
    if isinstance(cluster, pd.DataFrame):
        return cluster.reset_index(drop=True)
    if isinstance(cluster, pd.Series):
        return cluster.to_frame().reset_index(drop=True)
    arr = np.asarray(cluster)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"cluster{i}" for i in range(arr.shape[1])])


def _cluster_codes(frame: pd.DataFrame, cols: Tuple[int, ...]) -> np.ndarray:
    """Integer group codes for the intersection of ``cols`` in ``frame``."""
    sub = frame.iloc[:, list(cols)]
    if bool(sub.isna().any().any()):
        # factorize codes a missing label -1, and index -1 is the last
        # cluster: the row's score would be added to an unrelated cluster.
        # Named cluster columns have such rows dropped before the fit; an
        # array of labels cannot be realigned here, so it is refused.
        raise DataInsufficient(
            "Clustered IV inference needs a cluster label for every "
            "observation in the estimation sample; "
            f"{int(sub.isna().any(axis=1).sum())} are missing.",
            recovery_hint=(
                "Drop those rows before fitting, or pass the cluster "
                "variable by column name so they are excluded for you."
            ),
            diagnostics={"n_missing": int(sub.isna().any(axis=1).sum())},
        )
    if len(cols) == 1:
        return pd.factorize(sub.iloc[:, 0], sort=False)[0]
    keys = pd.MultiIndex.from_frame(sub.astype(object))
    return pd.factorize(keys, sort=False)[0]


def _cluster_meat(
    X_hat: np.ndarray,
    residuals: np.ndarray,
    codes: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Sum of outer products of within-cluster score sums.

    Vectorised: scores are summed per cluster in one sparse product rather
    than looping over cluster ids, which matters for county-month panels
    with thousands of clusters.
    """
    scores = X_hat * residuals[:, np.newaxis]
    n_clusters = int(codes.max()) + 1 if codes.size else 0
    sums = _group_sums(scores, codes, n_clusters)
    return sums.T @ sums, n_clusters


def _multiway_moments(W: np.ndarray, resid: np.ndarray, cluster: Any) -> np.ndarray:
    """Raw inclusion-exclusion sum of ``W'ee'W`` over the cluster dimensions."""
    from itertools import combinations

    frame = _as_cluster_frame(cluster)
    d = frame.shape[1]
    S = np.zeros((W.shape[1], W.shape[1]))
    for size in range(1, d + 1):
        sign = 1.0 if size % 2 == 1 else -1.0
        for cols in combinations(range(d), size):
            meat, _ = _cluster_meat(W, resid, _cluster_codes(frame, cols))
            S += sign * meat
    return S


def _psd_project(V: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone (Cameron-Gelbach-Miller).

    The multiway inclusion-exclusion variance is not guaranteed PSD in
    finite samples; ``fixest`` zeroes the negative eigenvalues, as here.
    ``ivreg2`` 4.1.12 reports the raw matrix instead (pinned in
    ``tests/reference_parity/test_vce_menu_parity.py``), which is what
    ``psd_correct=False`` returns.
    """
    from ..inference.jackknife import psd_adjust

    fixed, _ = psd_adjust(0.5 * (V + V.T))
    return np.asarray(fixed)


def _finish_multiway_cov(
    V: np.ndarray, cluster: Any, psd_correct: bool
) -> Tuple[np.ndarray, int]:
    """The reported covariance under ``psd_correct``, with a warning.

    Returns the matrix and the number of eigenvalues that were negative and
    set to zero: 0 for one-way clustering, for a positive semi-definite
    matrix and under ``psd_correct=False``. A model with one coefficient and
    a negative variance has nothing left after that: its variance is NaN.
    """
    if not psd_correct or cluster is None or _as_cluster_frame(cluster).shape[1] < 2:
        return V, 0
    from ..inference._psd import warn_multiway
    from ..inference.jackknife import psd_adjust

    fixed, n_negative = psd_adjust(0.5 * (V + V.T))
    warn_multiway(
        "iv",
        n_negative,
        fixed,
        also="psd_correct=False reports the raw matrix, as Stata's ivreg2.",
    )
    return np.asarray(fixed), n_negative


def _is_psd(S: np.ndarray) -> bool:
    """No negative eigenvalue beyond rounding, which no change of basis alters.

    A multiway cluster covariance that passes is used as it is; only one that
    fails has its negative eigenvalues set to zero, and that step depends on
    the basis, so it is taken in the units of the data.
    """
    ev = np.linalg.eigvalsh((S + S.T) / 2)
    return bool(ev[0] >= -1e-12 * max(ev[-1], 0.0))


def _full_rank_moments(S: np.ndarray) -> bool:
    """Whether a moment covariance can be inverted, whatever its units."""
    d = np.sqrt(np.maximum(np.diag(S), 0.0))
    if not np.isfinite(S).all() or not (d > 0).all():
        return False
    ev = np.linalg.eigvalsh(S / np.outer(d, d))
    return bool(ev[0] > 1e-12 * ev[-1])


def _hansen_j(
    y: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    resid: np.ndarray,
    robust: str,
    cluster: Any,
    hac: Optional[Tuple[str, int]] = None,
    k_exog: int = 0,
) -> Optional[Dict[str, float]]:
    """Hansen's J for a k-class fit under heteroskedasticity/clustering.

    Under ``robust='hac'`` the moment covariance is the HAC one (``ivreg2
    ..., robust bw()``'s J).

    The Sargan statistic assumes i.i.d. errors and is not valid once the
    vcov is robust or clustered; ``ivreg2`` therefore switches its
    over-identification test to Hansen's J, evaluated at the efficient
    two-step GMM estimate whose weight matrix is built from the k-class
    residuals. This reproduces that number.

    Returns ``None`` when the model is exactly identified.
    """
    n, k = X.shape
    m = W.shape[1]
    df = m - k
    if df <= 0:
        return None

    def _moment_cov(M: np.ndarray) -> Optional[np.ndarray]:
        if cluster is not None:
            S = _multiway_moments(M, resid, cluster)
            return _psd_project(S) if _as_cluster_frame(cluster).shape[1] > 1 else S
        if robust == "hac" and hac is not None:
            return np.asarray(n * hac_meat(M, resid, hac[0], int(hac[1])))
        if robust != "nonrobust":
            Mu = M * resid[:, np.newaxis]
            return np.asarray(Mu.T @ Mu)
        return None

    multiway = cluster is not None and _as_cluster_frame(cluster).shape[1] > 1
    # The statistic does not depend on the basis of the moments or of the
    # regressors. The maps are triangular, so the first k_exog columns still
    # span the exogenous regressors.
    basis = W @ _whitener(W)
    if not multiway or _is_psd(_multiway_moments(basis, resid, cluster)):
        W, X = basis, X @ _whitener(X)
    S = _moment_cov(W)
    if S is None:
        return None  # caller keeps the Sargan statistic

    if not _full_rank_moments(S):
        # Fewer clusters than moments (or a dummy with a single one): the
        # covariance of all the moments has no inverse, and ivreg2 prints
        # no J. Concentrating the coefficients of the exogenous regressors
        # out of the GMM criterion leaves the excluded instruments net of
        # them, and the same J from their covariance alone (what ivreg2
        # reports with partial()).
        W = _residualize(W[:, k_exog:], W[:, :k_exog])
        # same settings as the call above, which returned a matrix
        S = cast(np.ndarray, _moment_cov(W))
        if not _full_rank_moments(S):
            return {"statistic": np.nan, "pvalue": np.nan, "df": int(df)}
        exog = X[:, :k_exog]
        X = _residualize(X[:, k_exog:], exog)
        y = _residualize(y, exog)

    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return None

    # Efficient two-step GMM estimate under this S, then J at that point.
    XW = X.T @ W
    try:
        beta_gmm = np.linalg.solve(XW @ S_inv @ XW.T, XW @ S_inv @ (W.T @ y))
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return None
    g = W.T @ (y - X @ beta_gmm)
    stat = float(g @ S_inv @ g)
    return {
        "statistic": stat,
        "pvalue": float(stats.chi2.sf(stat, df)),
        "df": int(df),
    }


def _cluster_cov(
    X_hat: np.ndarray,
    A: Optional[np.ndarray],
    residuals: np.ndarray,
    bread: np.ndarray,
    cluster: Any,
    psd_correct: bool = True,
) -> np.ndarray:
    r"""Cluster-robust (one-way or multiway) IV variance.

    One-way reproduces Stata ``ivregress 2sls, cluster()``. With ``d > 1``
    clustering dimensions this is the Cameron, Gelbach & Miller (2011)
    inclusion-exclusion estimator

    .. math:: V = \sum_{\emptyset \ne S \subseteq \{1..d\}}
              (-1)^{|S|+1} V_S,

    with a single ``ivreg2``-style finite-sample factor
    ``G_min/(G_min-1) * (n-1)/(n-k)`` and a PSD projection at the end.

    Absorbed-FE degrees of freedom are *not* handled here: the absorb
    path rescales the whole variance once via ``_scale_vcov_for_fe_dof``.
    """
    from itertools import combinations

    n, k = X_hat.shape
    frame = _as_cluster_frame(cluster)
    d = frame.shape[1]

    V = np.zeros((k, k))
    g_min: Optional[int] = None
    for size in range(1, d + 1):
        sign = 1.0 if size % 2 == 1 else -1.0
        for cols in combinations(range(d), size):
            codes = _cluster_codes(frame, cols)
            meat, n_clusters = _cluster_meat(X_hat, residuals, codes)
            if n_clusters <= 1:
                raise DataInsufficient(
                    "Clustered IV inference needs at least two clusters in "
                    f"every dimension; dimension {cols} has {n_clusters}.",
                    recovery_hint=(
                        "Drop the degenerate clustering dimension, or use "
                        "sp.wild_cluster_boot / sp.cr2_se for few-cluster "
                        "inference."
                    ),
                    diagnostics={"dimension": cols, "n_clusters": n_clusters},
                )
            if size == 1:
                g_min = n_clusters if g_min is None else min(g_min, n_clusters)
            V += sign * (bread @ meat @ bread)

    # ivreg2 convention: ONE finite-sample factor, built from the smallest
    # cluster count, applied to the assembled matrix. (fixest instead
    # corrects each inclusion-exclusion component separately; the two agree
    # to about three digits.)
    assert g_min is not None  # d >= 1 always makes a one-way pass
    V = (g_min / (g_min - 1)) * ((n - 1) / max(n - k, 1)) * V
    if d > 1 and psd_correct:
        V = _psd_project(V)
    return _as_float_array(V)


def _se_from_cov(V: np.ndarray, psd_correct: bool = True) -> np.ndarray:
    """Standard errors of a covariance matrix.

    Under ``psd_correct=False`` a multiway matrix can have a negative
    variance; it is missing (as in ``ivreg2``), not zero.
    """
    d = np.diag(V)
    if psd_correct:
        return np.asarray(np.sqrt(np.maximum(d, 0)))
    if (d < 0).any():
        warnings.warn(
            "iv: the multiway cluster covariance has negative variances "
            f"({int((d < 0).sum())} of {len(d)}); their standard errors are "
            "missing. psd_correct=True (the default) projects the matrix.",
            RuntimeWarning,
            stacklevel=2,
        )
    return np.asarray(np.sqrt(np.where(d < 0, np.nan, d)))


def _sargan_test(
    residuals: np.ndarray,
    W: np.ndarray,
    n_excluded: int,
    n_endog: int,
    tall: Optional[TallGram] = None,
) -> Dict[str, float]:
    """Sargan test for overidentifying restrictions."""
    n = len(residuals)
    explained = residuals - (
        _residualize(residuals, W) if tall is None else tall.residualize(residuals)
    )
    stat = (explained @ explained) / (residuals @ residuals / n)
    df = n_excluded - n_endog
    pvalue = stats.chi2.sf(stat, df) if df > 0 else np.nan

    return {"statistic": stat, "pvalue": pvalue, "df": df}


def _hausman_test(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    W: np.ndarray,
    tall: Optional[TallGram] = None,
    absorbed_rank: int = 0,
) -> Dict[str, float]:
    """Durbin-Wu-Hausman endogeneity test (regression-based)."""
    n = len(y)
    k2 = X_endog.shape[1]

    # ``np.empty_like(X_endog)`` inherits the *input* dtype. With an
    # integer-typed endogenous regressor — a 0/1 treatment or a count,
    # i.e. the common case — the first-stage residuals below were
    # truncated toward zero on assignment: identically 0 for a binary
    # treatment (singular augmented design -> NaN statistic) and
    # silently biased for integer counts. Always accumulate in float.
    X_endog = np.asarray(X_endog, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    X_exog = np.asarray(X_exog, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    if tall is not None:
        v_hat = tall.residualize(X_endog)
    else:
        v_hat = _residualize(X_endog, W)

    X_aug = np.column_stack([X_exog, X_endog, v_hat])
    augmented = TallGram.of(X_aug) if tall is not None else None
    if augmented is not None:
        resid_aug = augmented.residualize(y)
        original = augmented.leading(X_aug.shape[1] - k2)
        assert original is not None  # X_endog has a column
        resid_orig = original.residualize(y)
        rss_aug = resid_aug @ resid_aug
        df_denom = n - X_aug.shape[1] - absorbed_rank
        if rss_aug > 0 and df_denom > 0:
            f_stat = ((resid_orig @ resid_orig - rss_aug) / k2) / (rss_aug / df_denom)
            f_pvalue = stats.f.sf(f_stat, k2, df_denom)
        else:
            f_stat = f_pvalue = np.nan
        return {"statistic": f_stat, "pvalue": f_pvalue, "df": k2}
    X_orig = np.column_stack([X_exog, X_endog])

    try:
        # raises on a singular design, as the inverse did
        Q_aug = X_aug @ _whitener(X_aug)
        resid_aug = y - Q_aug @ _unit_lstsq(Q_aug, y)
        rss_aug = resid_aug @ resid_aug
        resid_orig = _residualize(y, X_orig)
        rss_orig = resid_orig @ resid_orig

        df_num = k2
        df_denom = n - X_aug.shape[1] - absorbed_rank

        if rss_aug > 0 and df_denom > 0:
            f_stat = ((rss_orig - rss_aug) / df_num) / (rss_aug / df_denom)
            f_pvalue = stats.f.sf(f_stat, df_num, df_denom)
        else:
            f_stat = f_pvalue = np.nan
    except np.linalg.LinAlgError:
        f_stat = f_pvalue = np.nan

    return {"statistic": f_stat, "pvalue": f_pvalue, "df": k2}


def _robust_endogeneity_tests(
    y: np.ndarray,
    X_exog: np.ndarray,
    X_endog: np.ndarray,
    Z: np.ndarray,
    cluster: Optional[np.ndarray] = None,
    tall: Optional[TallGram] = None,
    absorbed_dof: int = 0,
) -> Dict[str, float]:
    """Endogeneity tests that stay valid under heteroskedasticity or
    clustering: what Stata ``estat endogenous`` reports after
    ``ivregress ..., vce(robust)`` / ``vce(cluster)``.

    The Durbin and Wu-Hausman statistics assume homoskedastic errors. Two
    replacements, both built on the first-stage residuals ``v``:

    * the *regression-based* test: the Wald F for ``v`` in the regression of
      ``y`` on the regressors and ``v``, with the HC1 (or cluster-robust)
      covariance; ``F(k, N - K)`` or ``F(k, G - 1)``;
    * the *robust score* test of Wooldridge (1995), which needs only the
      restricted fit: regress 1 on ``u * r`` with ``u`` the OLS residual
      and ``r`` the part of ``v`` orthogonal to the regressors; the
      statistic is ``N`` minus the residual sum of squares, ``chi2(k)``.
      It is reported for the heteroskedastic case only, as in Stata.

    Checked against Stata 18 on ``sp.datasets.card_1995()``: 1e-10.
    """
    y = np.asarray(y, dtype=np.float64)
    X_exog = np.asarray(X_exog, dtype=np.float64)
    X_endog = np.asarray(X_endog, dtype=np.float64)
    n, k2 = len(y), X_endog.shape[1]
    out: Dict[str, float] = {}
    try:
        if tall is not None:
            v_hat = tall.residualize(X_endog)
        else:
            W = np.column_stack([X_exog, np.asarray(Z, dtype=np.float64)])
            v_hat = _residualize(X_endog, W)
        X_orig = np.column_stack([X_exog, X_endog])
        X_aug = np.column_stack([X_orig, v_hat])
        ka = X_aug.shape[1]
        augmented = TallGram.of(X_aug) if tall is not None else None
        if augmented is not None:
            beta, resid = augmented.fit(y)
        else:
            beta = _unit_lstsq(X_aug, y)
            resid = y - X_aug @ beta
        T_aug = _whitener(X_aug)
        scores = (X_aug @ T_aug) * resid[:, None]
        if cluster is None:
            df_denom = n - ka - absorbed_dof
            meat = scores.T @ scores * (n / df_denom)
        else:
            codes, uniques = pd.factorize(np.asarray(cluster), sort=False)
            n_g = len(uniques)
            sums = _group_sums(scores, codes, n_g)
            df_denom = n_g - 1
            meat = sums.T @ sums * (n_g / (n_g - 1) * (n - 1) / (n - ka - absorbed_dof))
        if df_denom <= 0:
            return out
        V = T_aug @ meat @ T_aug.T
        idx = np.arange(ka - k2, ka)
        wald, tested, _ = wald_or_drop(
            beta[idx],
            V[np.ix_(idx, idx)],
            "sp.iv: the regression-based endogeneity test",
        )
        if not tested:
            return out
        f_stat = wald / tested
        out.update(
            regression_F=f_stat,
            regression_F_pvalue=float(stats.f.sf(f_stat, tested, df_denom)),
            df_num=float(tested),
            df_denom=float(df_denom),
        )
        if cluster is None:
            u0 = _residualize(y, X_orig)
            r = _residualize(v_hat, X_orig)
            g = r * u0[:, None]
            ones = np.ones(n)
            coef = _lstsq(g, ones, rcond=None)[0]
            score = float(n - np.sum((ones - g @ coef) ** 2))
            out.update(score_chi2=score, score_pvalue=float(stats.chi2.sf(score, k2)))
    except np.linalg.LinAlgError:
        return {}
    return out


# ====================================================================== #
#  Legacy IVEstimator (kept for backward compat)
# ====================================================================== #


class IVEstimator(BaseEstimator):
    """
    Two-Stage Least Squares (2SLS) estimator.

    Legacy class. Prefer using the ``iv()`` function directly.
    """

    def estimate(
        self,
        y: np.ndarray,
        X: np.ndarray,
        X_endog: Optional[np.ndarray] = None,
        Z: Optional[np.ndarray] = None,
        robust: Any = "nonrobust",
        cluster: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if X_endog is None:
            X_endog = kwargs.get("X_endog")
        if Z is None:
            Z = kwargs.get("Z")
        if X_endog is None or Z is None:
            raise MethodIncompatibility(
                "IVEstimator.estimate requires X_endog and Z.",
                diagnostics={
                    "has_X_endog": X_endog is not None,
                    "has_Z": Z is not None,
                },
            )
        return _k_class_fit(
            y,
            X,
            X_endog,
            Z,
            kappa=1.0,
            robust=_normalize_robust(robust),
            cluster=cluster,
        )


# ====================================================================== #
#  Method name → label mapping
# ====================================================================== #

_METHOD_LABELS = {
    "2sls": "IV-2SLS",
    "liml": "IV-LIML",
    "fuller": "IV-Fuller",
    "gmm": "IV-GMM (2-step)",
    "igmm": "IV-GMM (iterated)",
    "jive": "IV-JIVE",
}

_METHOD_DESCRIPTIONS = {
    "2sls": "Two-Stage Least Squares",
    "liml": "Limited Information Maximum Likelihood",
    "fuller": "Fuller Modified LIML",
    "gmm": "Efficient Two-Step GMM",
    "igmm": "Iterated Efficient GMM",
    "jive": "Jackknife Instrumental Variables",
}


# ====================================================================== #
#  IVRegression model class
# ====================================================================== #


class IVRegression(BaseModel):
    """
    Instrumental Variables regression model.

    Supports multiple estimation methods via ``method`` parameter:
    '2sls', 'liml', 'fuller', 'gmm', 'igmm', 'jive'.

    Parameters
    ----------
    formula : str, optional
        Formula with IV syntax: ``"y ~ (endog ~ z1 + z2) + exog1 + exog2"``
    data : pd.DataFrame, optional
    method : str, default '2sls'
        Estimation method.
    fuller_alpha : float, default 1.0
        Fuller constant (only used when method='fuller'). ``alpha=1``
        gives the bias-corrected Fuller estimator; ``alpha=4`` minimises
        MSE under normal errors.
    y, X_exog, X_endog, Z, var_names : array-like, optional
        Alternative to formula interface.

    References
    ----------
    Angrist, J. D., Imbens, G. W. and Rubin, D. B. (1996). Identification
    of Causal Effects Using Instrumental Variables. *Journal of the
    American Statistical Association*. doi:10.1080/01621459.1996.10476902
    [@angrist1996identification]

    Angrist, J. D. and Pischke, J.-S. (2009). *Mostly Harmless
    Econometrics: An Empiricist's Companion*. Princeton University Press.
    [@angrist2009mostly]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(2)
    >>> z = rng.normal(size=300)
    >>> u = rng.normal(size=300)
    >>> x = 0.8 * z + u + rng.normal(size=300)
    >>> y = 1.0 + 2.0 * x + u + rng.normal(size=300)
    >>> df = pd.DataFrame({"y": y, "x": x, "z": z})
    >>> model = sp.IVRegression("y ~ (x ~ z)", data=df, method="2sls")
    >>> res = model.fit()
    >>> bool(1.5 < float(res.params["x"]) < 2.5)
    True
    """

    def __init__(
        self,
        formula: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        method: str = "2sls",
        fuller_alpha: float = 1.0,
        y: Optional[np.ndarray] = None,
        X_exog: Optional[np.ndarray] = None,
        X_endog: Optional[np.ndarray] = None,
        Z: Optional[np.ndarray] = None,
        var_names: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self._results: Optional[EconometricResults] = None
        self._exog_names: List[str] = []
        self._endog_names: List[str] = []
        self._instrument_names: List[str] = []
        self._first_stage: List[Dict[str, float]] = []
        self._sargan: Optional[Dict[str, float]] = None
        self._hausman: Dict[str, float] = {}
        # set by _iv_absorb_run when fixed effects were swept out beforehand
        self._absorbed: AbsorbedBlock = NO_BLOCK
        self._instruments: List[str] = []
        self._raw_results: Dict[str, Any] = {}
        if formula is not None:
            formula = _require_string(formula, "formula")
        if data is not None:
            data = _require_dataframe(data, "data")
        method = _require_string(method, "method")
        self.formula = _two_part_to_block_formula(formula)
        self.data = data
        self.method = method.lower()
        # 'igmm' is the GMM path with its last step iterated to a fixed point
        self._iterate_gmm = self.method == "igmm"
        if self._iterate_gmm:
            self.method = "gmm"
        self.fuller_alpha = fuller_alpha
        self.y = y
        self.X_exog = X_exog
        self.X_endog = X_endog
        self.Z = Z
        self.var_names = var_names

        if self.method not in ("2sls", "liml", "fuller", "gmm", "jive"):
            raise MethodIncompatibility(
                f"Unknown IV method '{method}'. "
                f"Choose from: 2sls, liml, fuller, gmm, igmm, jive",
                recovery_hint=(
                    "Use method='2sls', 'liml', 'fuller', 'gmm', 'igmm' "
                    "(iterated GMM), or 'jive'."
                ),
                diagnostics={
                    "method": method,
                    "valid": ["2sls", "liml", "fuller", "gmm", "igmm", "jive"],
                },
            )

    def _prepare_from_formula(self) -> None:
        """Parse formula and build matrices from data."""
        if self.formula is None or self.data is None:
            raise MethodIncompatibility(
                "Formula preparation requires both formula and data.",
                diagnostics={
                    "has_formula": self.formula is not None,
                    "has_data": self.data is not None,
                },
            )
        formula, data = _materialise_formula_terms(self.formula, self.data)
        self._term_names_shown = dict(data.attrs.get(_TERM_NAMES_ATTR, {}))
        refuse_bar_block(formula, "sp.iv / sp.ivreg", IV_BAR_HINT)
        parsed = parse_formula(formula)

        if not parsed["endogenous"] or not parsed["instruments"]:
            raise MethodIncompatibility(
                "IV formula must specify endogenous variables and instruments. "
                'Use syntax: "y ~ (endog ~ z1 + z2) + exog"',
                recovery_hint=("Write the endogenous block as (endog ~ instrument)."),
                diagnostics={"formula": self.formula},
            )

        self.dependent_var = parsed["dependent"]
        exog_names = parsed["exogenous"]
        endog_names = parsed["endogenous"]
        instrument_names = parsed["instruments"]

        all_vars = [self.dependent_var] + exog_names + endog_names + instrument_names
        missing = [v for v in all_vars if v not in data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing,
                list(data.columns),
                message=f"Variables not found in data: {missing}",
                extra_diagnostics={"formula": self.formula},
            )

        extra_cols = [c for c in data.columns if c not in all_vars]
        clean = data[all_vars + extra_cols].dropna(subset=all_vars)
        if len(clean) == 0:
            raise DataInsufficient(
                "No rows remain after dropping NaNs.",
                recovery_hint=(
                    "Provide at least one complete row for the IV formula " "variables."
                ),
                diagnostics={"required_columns": all_vars},
            )

        self.y = clean[self.dependent_var].values

        if parsed["has_constant"]:
            const = np.ones((len(clean), 1))
            if exog_names:
                self.X_exog = np.column_stack([const, clean[exog_names].values])
            else:
                self.X_exog = const
            self._exog_names = ["Intercept"] + exog_names
        else:
            self.X_exog = clean[exog_names].values
            self._exog_names = exog_names

        self.X_endog = clean[endog_names].values
        self.Z = clean[instrument_names].values

        self._endog_names = endog_names
        self._instrument_names = instrument_names
        self._clean_data = clean

    def _omit_collinear_regressors(
        self, X_exog: Any, X_endog: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Omit dependent exogenous regressors; refuse a dependent endogenous one.

        A constant regressor next to the intercept, or one that is a linear
        combination of the others, made the cross-product singular and the
        fit stop in numpy's ``LinAlgError``. The later member of each
        dependent exogenous set is now omitted with a note, as Stata's
        ``ivregress`` does; an endogenous regressor the exogenous ones
        reproduce has no identified coefficient and is refused.
        """
        from ..core._collinear import independent_columns

        X_exog = np.asarray(X_exog, dtype=float)
        X_endog = np.asarray(X_endog, dtype=float)
        names = list(self._exog_names) or [f"exog{i}" for i in range(X_exog.shape[1])]
        if X_exog.ndim == 2 and X_exog.shape[1] > 1 and len(names) == X_exog.shape[1]:
            keep, omitted = independent_columns(X_exog, names)
            if omitted:
                warnings.warn(
                    "iv: "
                    + "; ".join(
                        f"note: {o['variable']} omitted because of collinearity "
                        f"({o['reason']})"
                        for o in omitted
                    )
                    + ". The remaining coefficients are identified; the "
                    "omitted one is not.",
                    UserWarning,
                    stacklevel=4,
                )
                X_exog = X_exog[:, keep]
                self.X_exog = X_exog
                self._exog_names = [names[j] for j in keep]
                self._omitted_regressors = [dict(o) for o in omitted]
        endog_names = list(self._endog_names) or [
            f"endog{i}" for i in range(X_endog.shape[1])
        ]
        if (
            X_endog.ndim == 2
            and X_endog.shape[1]
            and len(endog_names) == X_endog.shape[1]
        ):
            full = np.column_stack([X_exog, X_endog])
            labels = list(self._exog_names) + endog_names
            k_exog = X_exog.shape[1]
            _, omitted = independent_columns(full, labels)
            dependent = [o for o in omitted if o["variable"] in endog_names]
            if dependent:
                from ..exceptions import IdentificationFailure

                raise IdentificationFailure(
                    "iv: the endogenous regressor(s) "
                    f"{[o['variable'] for o in dependent]} are "
                    "perfectly collinear with the other regressors "
                    f"({dependent[0]['reason']}), so their coefficients are "
                    "not identified.",
                    recovery_hint="Drop the exogenous regressor that "
                    "reproduces the endogenous one, or check how the "
                    "endogenous variable was built.",
                    diagnostics={"collinear": dependent, "n_exog": int(k_exog)},
                )
        return X_exog, X_endog

    def fit(
        self,
        robust: Any = "nonrobust",
        cluster: Optional[str] = None,
        **kwargs: Any,
    ) -> EconometricResults:
        """
        Fit the IV model.

        Parameters
        ----------
        robust : str or bool, default 'nonrobust'
            Standard-error type. Accepts 'nonrobust' and 'hc0'–'hc3'
            (case-insensitive), plus the aliases ``True`` / ``'robust'``
            (≡ HC1, matching Stata) and ``'white'`` (≡ HC0). Classical and
            robust SEs match ``ivregress 2sls, small`` / ``..., robust small``
            (the finite-sample t convention).
        cluster : str, list of str, Series or DataFrame, optional
            Clustering dimension(s). More than one selects multiway
            (Cameron-Gelbach-Miller) clustering.
        **kwargs
            Three further options:

            - ``weights_as`` ({'analytic', 'frequency', 'sampling'},
              optional): what the weights are. ``'analytic'`` (Stata ``[aw=]``) is what
              ``weights=`` alone already means. ``'sampling'`` (Stata
              ``[pw=]``) gives the same coefficients with the HC1
              variance, unless ``robust=`` or ``cluster=`` asks for
              another. Saying which also silences the warning about
              dispersed weights under the classical variance.
              ``'frequency'`` (Stata ``[fw=]``, whole-number weights)
              fits the data with each row repeated ``w`` times (formula
              mode only).
            - ``weights`` (str or array-like, optional): analytic regression
              weights (Stata ``[aw=]``), a column name or one strictly
              positive value per estimation-sample row. Every estimator runs
              on the ``sqrt(w)``-scaled design, so point estimates,
              classical / robust / cluster SEs and the first stage are the
              weighted ones ``ivregress ... [aw=w]`` reports.
            - ``alpha`` (float, default 0.05): significance level of the
              reported confidence intervals.
            - ``gmm_vcov`` (str, default 'sandwich'): ``method='gmm'`` only.
            - ``psd_correct`` (bool, default True): project a multiway
              cluster covariance on the positive semi-definite cone; see
              :func:`statspai.iv`.
            - ``wmatrix`` ({'robust', 'unadjusted', 'cluster', 'hac'}),
              ``hac_lags`` (int >= 1) and ``hac_kernel`` ({'bartlett',
              'parzen', 'quadraticspectral'}): ``method='gmm'`` only; the
              GMM weight matrix, as documented in :func:`statspai.iv`.

        Returns
        -------
        EconometricResults
        """
        if _wants_frequency(kwargs.get("weights"), kwargs.get("weights_as")):
            return self._fit_frequency(robust, cluster, kwargs)
        # ``weights`` and ``alpha`` used to vanish here: the old signature
        # took **kwargs and read only ``gmm_vcov``, so sp.iv(..., weights=w)
        # returned the unweighted estimate and alpha= left the 95% CI as is.
        from ..core._vcov_spec import reject_unknown_kwargs

        weights = kwargs.pop("weights", None)
        # weights_as=: what the weights are. 'sampling' takes the robust
        # variance unless another was asked for.
        from ..core._agent_summary import resolve_weights_as

        weights_as = resolve_weights_as(
            kwargs.pop("weights_as", None),
            has_weights=weights is not None,
            native="analytic",
            entry="sp.iv",
        )
        if (
            weights_as == "sampling"
            and cluster is None
            and isinstance(robust, str)
            and robust.lower() == "nonrobust"
        ):
            robust = "hc1"
        alpha = _validate_iv_alpha(kwargs.pop("alpha", 0.05))
        gmm_vcov = str(kwargs.pop("gmm_vcov", "sandwich")).lower()
        if gmm_vcov not in ("sandwich", "efficient"):
            raise MethodIncompatibility(
                f"Unknown gmm_vcov={gmm_vcov!r}. Choose 'sandwich' or " "'efficient'.",
                recovery_hint="Use gmm_vcov='sandwich' (default) or 'efficient'.",
                diagnostics={
                    "gmm_vcov": gmm_vcov,
                    "valid": ["sandwich", "efficient"],
                },
            )
        psd_correct = kwargs.pop("psd_correct", True)
        if not isinstance(psd_correct, (bool, np.bool_)):
            raise MethodIncompatibility(
                f"iv: psd_correct must be True or False, got {psd_correct!r}.",
                recovery_hint="True (default) projects a multiway cluster "
                "covariance; False reports the raw matrix, as ivreg2.",
            )
        psd_correct = bool(psd_correct)
        gmm_tol = kwargs.pop("gmm_tol", None)
        gmm_max_iter = kwargs.pop("gmm_max_iter", None)
        if (gmm_tol, gmm_max_iter) != (None, None) and not self._iterate_gmm:
            raise MethodIncompatibility(
                "gmm_tol= and gmm_max_iter= control iterated GMM; "
                f"method={self.method!r} does not iterate.",
                recovery_hint="Pass method='igmm', or drop them.",
                diagnostics={"method": self.method},
            )
        gmm_tol = 1e-10 if gmm_tol is None else float(gmm_tol)
        gmm_max_iter = 300 if gmm_max_iter is None else int(gmm_max_iter)
        if not gmm_tol > 0 or gmm_max_iter < 2:
            raise MethodIncompatibility(
                "iv: gmm_tol must be positive and gmm_max_iter at least 2.",
                recovery_hint="Leave them out for 1e-10 and 300.",
                diagnostics={"gmm_tol": gmm_tol, "gmm_max_iter": gmm_max_iter},
            )
        wmatrix = kwargs.pop("wmatrix", None)
        hac_lags = kwargs.pop("hac_lags", None)
        hac_kernel = kwargs.pop("hac_kernel", None)
        if wmatrix is not None:
            wmatrix = str(wmatrix).strip().lower()
            if wmatrix not in _GMM_WMATRIX:
                raise MethodIncompatibility(
                    f"Unknown wmatrix={wmatrix!r}.",
                    recovery_hint="Use wmatrix='robust', 'unadjusted', "
                    "'cluster' or 'hac' (Stata ivregress gmm's weight "
                    "matrices).",
                    diagnostics={"wmatrix": wmatrix, "valid": list(_GMM_WMATRIX)},
                )
            if self.method != "gmm":
                raise MethodIncompatibility(
                    f"wmatrix= is the GMM weight matrix; method={self.method!r} "
                    "has none.",
                    recovery_hint="Pass method='gmm', or drop wmatrix=.",
                    diagnostics={"wmatrix": wmatrix, "method": self.method},
                )
        reject_unknown_kwargs(kwargs, function="iv")

        # Normalise the SE-type vocabulary through the shared Stata grammar
        # (``core._vcov_spec``): case-insensitive HC0–HC3, ``True`` /
        # ``'robust'`` (≡ HC1), ``'vce(robust)'``, and ``'cluster firm'``.
        # ``vce='cluster'`` used to raise even when ``cluster=`` was supplied.
        if isinstance(robust, str) or robust is None or isinstance(robust, bool):
            from ..core._vcov_spec import parse_se_request

            _se = parse_se_request(
                robust,
                cluster,
                function="iv",
                supported=(
                    "nonrobust",
                    "robust",
                    "hc0",
                    "hc1",
                    "hc2",
                    "hc3",
                    "hac",
                    "cluster",
                ),
                multiway=True,
            )
            cluster = _se.cluster
            robust = "nonrobust" if _se.kind == "cluster" else _se.kind
        robust = _normalize_robust(robust)
        if robust == "hac":
            # robust='hac' (Stata vce(hac kernel #), ivreg2 robust bw(# + 1)):
            # the HAC variance of the fit. Under GMM the weight matrix is
            # the HAC one as well, as ivreg2 gmm2s robust bw() does.
            if self.method == "jive":
                raise MethodIncompatibility(
                    "robust='hac' is implemented for 2SLS, LIML, Fuller and "
                    "GMM, not JIVE.",
                    recovery_hint="Use method='2sls' / 'liml' / 'gmm'.",
                    diagnostics={"method": self.method},
                )
            if weights is not None:
                raise MethodIncompatibility(
                    "robust='hac' is not implemented with weights=.",
                    recovery_hint="Drop weights=, or use robust='hc1'.",
                )
            if self.method == "gmm":
                if wmatrix is None:
                    wmatrix = "hac"
                elif wmatrix != "hac":
                    raise MethodIncompatibility(
                        f"robust='hac' with wmatrix={wmatrix!r} is not "
                        "implemented; under GMM robust='hac' selects the HAC "
                        "weight matrix and variance.",
                        recovery_hint="Drop wmatrix= (or pass wmatrix='hac').",
                        diagnostics={"wmatrix": wmatrix},
                    )
        hac_kernel, hac_lags = resolve_hac_options(
            wmatrix, hac_kernel, hac_lags, cluster, vce_hac=robust == "hac"
        )

        n_missing_cluster = 0
        if self.formula is not None and self.data is not None:
            # Rows whose cluster label is missing leave the estimation
            # sample, as Stata's vce(cluster) does and as sp.ivreg /
            # sp.regress do through ``markout_clusters``. They used to stay
            # in the fit with factorize code -1, which added their scores
            # to the last cluster's sum.
            _full_data = self.data
            _cl_names = [
                c
                for c in (_normalise_cluster(cluster) or ())
                if c in getattr(_full_data, "columns", ())
            ]
            if _cl_names:
                _miss = _full_data[_cl_names].isna().any(axis=1)
                n_missing_cluster = int(_miss.sum())
                if n_missing_cluster == len(_full_data):
                    n_missing_cluster = 0
            if n_missing_cluster:
                warnings.warn(
                    f"iv: {n_missing_cluster} observation(s) with a missing "
                    f"cluster variable ({', '.join(_cl_names)}) excluded from "
                    "the estimation sample, as Stata's vce(cluster) does.",
                    StatsPAIWarning,
                    stacklevel=3,
                )
                self.data = _full_data.loc[~_miss]
            try:
                self._prepare_from_formula()
            finally:
                self.data = _full_data
        elif not (
            self.y is not None
            and self.X_exog is not None
            and self.X_endog is not None
            and self.Z is not None
        ):
            raise MethodIncompatibility(
                "Provide either (formula, data) or (y, X_exog, X_endog, Z).",
                recovery_hint=(
                    "Pass a formula with a DataFrame, or pass all four raw " "arrays."
                ),
                diagnostics={
                    "has_formula": self.formula is not None,
                    "has_data": self.data is not None,
                    "has_y": self.y is not None,
                    "has_X_exog": self.X_exog is not None,
                    "has_X_endog": self.X_endog is not None,
                    "has_Z": self.Z is not None,
                },
            )
        else:
            y_arr = self.y
            X_exog_arr = self.X_exog
            X_endog_arr = self.X_endog
            Z_arr = self.Z
            if (
                y_arr is None
                or X_exog_arr is None
                or X_endog_arr is None
                or Z_arr is None
            ):
                raise MethodIncompatibility(
                    "Raw IV design arrays are incomplete.",
                    diagnostics={
                        "has_y": y_arr is not None,
                        "has_X_exog": X_exog_arr is not None,
                        "has_X_endog": X_endog_arr is not None,
                        "has_Z": Z_arr is not None,
                    },
                )
            self._exog_names = (
                self.var_names.get(
                    "exog",
                    [f"exog{i}" for i in range(X_exog_arr.shape[1])],
                )
                if self.var_names
                else [f"exog{i}" for i in range(X_exog_arr.shape[1])]
            )
            self._endog_names = (
                self.var_names.get(
                    "endog",
                    [f"endog{i}" for i in range(X_endog_arr.shape[1])],
                )
                if self.var_names
                else [f"endog{i}" for i in range(X_endog_arr.shape[1])]
            )
            self._instrument_names = (
                self.var_names.get(
                    "instruments",
                    [f"z{i}" for i in range(Z_arr.shape[1])],
                )
                if self.var_names
                else [f"z{i}" for i in range(Z_arr.shape[1])]
            )
            self.dependent_var = (
                self.var_names.get("dependent", "y") if self.var_names else "y"
            )

        y_fit = self.y
        X_exog_fit = self.X_exog
        X_endog_fit = self.X_endog
        Z_fit = self.Z
        if y_fit is None or X_exog_fit is None or X_endog_fit is None or Z_fit is None:
            raise MethodIncompatibility(
                "IV design arrays are unavailable after preparation.",
                diagnostics={
                    "has_y": y_fit is not None,
                    "has_X_exog": X_exog_fit is not None,
                    "has_X_endog": X_endog_fit is not None,
                    "has_Z": Z_fit is not None,
                },
            )

        X_exog_fit, X_endog_fit = self._omit_collinear_regressors(
            X_exog_fit, X_endog_fit
        )

        # Excluded instruments that add nothing to the ones before them
        # (a full set of quarter-by-year cells next to the year dummies):
        # drop them and say so, as Stata does, instead of failing on a
        # singular cross-product.
        omitted_instruments: List[str] = []
        X_exog_fit = np.asarray(X_exog_fit, dtype=float)
        Z_fit = np.asarray(Z_fit, dtype=float)
        # On a large design the factor of [X_exog, Z] answers this question
        # and then serves every projection of the fit.
        tall = _instrument_factor(X_exog_fit, Z_fit)
        keep_z = _independent_instruments(X_exog_fit, Z_fit, tall)
        if len(keep_z) < np.shape(Z_fit)[1]:
            kept = set(keep_z)
            omitted_instruments = [
                str(name)
                for j, name in enumerate(self._instrument_names)
                if j not in kept
            ]
            Z_fit = np.asarray(Z_fit)[:, keep_z]
            self.Z = Z_fit
            self._instrument_names = [self._instrument_names[j] for j in keep_z]
            warnings.warn(
                f"{len(omitted_instruments)} instrument(s) omitted because of "
                "collinearity with the exogenous regressors and the other "
                f"instruments: {omitted_instruments[:8]}"
                + (" ..." if len(omitted_instruments) > 8 else "")
                + ". The estimates are unaffected; the count of instruments "
                "and the degrees of freedom of the overidentification test "
                "use the ones kept.",
                StatsPAIWarning,
                stacklevel=3,
            )

        # Cluster variable. Accept either a column-name string (looked up in
        # the model data) or an array-like / pandas Series aligned with the
        # estimation sample. The ``cluster is not None`` guard replaces a bare
        # ``if cluster`` truth test that raised "truth value of a Series is
        # ambiguous" when a Series was passed -- even though the public ``iv``
        # signature documents ``cluster`` as a ``pd.Series``.
        cluster_var = None
        if cluster is not None:
            cluster_spec = _normalise_cluster(cluster)
            if cluster_spec is not None and all(
                isinstance(c, str) for c in cluster_spec
            ):
                src = getattr(self, "_clean_data", None)
                if src is None:
                    src = self.data
                cols = list(getattr(src, "columns", []))
                missing = [c for c in cluster_spec if c not in cols]
                if src is not None and missing:
                    raise ColumnNotFound.from_missing(
                        (
                            {"cluster": cluster_spec[0]}
                            if len(cluster_spec) == 1
                            else {
                                f"cluster[{i}]": c
                                for i, c in enumerate(cluster_spec)
                                if c in missing
                            }
                        ),
                        cols,
                        message=f"Cluster variable not found in data: {missing}",
                        extra_hint=("Or pass an array/Series aligned with the sample."),
                        extra_diagnostics={"cluster": cluster, "missing": missing},
                    )
                if src is None:
                    raise MethodIncompatibility(
                        f"Cluster variable not found in data: {missing or cluster!r}",
                        recovery_hint=(
                            "Pass cluster column(s) present in the model data, "
                            "or an array/Series aligned with the sample."
                        ),
                        diagnostics={"cluster": cluster, "missing": missing},
                    )
                cluster_var = src.loc[:, list(cluster_spec)]
            else:
                # Array-like / Series / DataFrame passed directly.
                cluster_var = _as_cluster_frame(cluster)
                if len(cluster_var) != len(y_fit):
                    raise MethodIncompatibility(
                        "Cluster vector length does not match the estimation "
                        "sample.",
                        recovery_hint=(
                            "Pass a cluster column name, or an array/Series "
                            "with exactly one entry per observation."
                        ),
                        diagnostics={
                            "n_cluster": int(len(cluster_var)),
                            "n_obs": int(len(y_fit)),
                        },
                    )

        # --- Analytic weights: fit on the sqrt(w)-scaled design ---
        # Same device as OLS (regression/ols.py): with every array scaled by
        # sqrt(w) the unweighted kernels return weighted k-class / GMM / JIVE
        # estimates, and the scaled residuals feed each VCE branch unchanged.
        # Normalising to sum(w) = n is Stata's aweight convention; it moves
        # only the classical sigma^2, which is then Stata's.
        sw = None
        y_orig = np.asarray(y_fit, dtype=float)
        if weights is not None:
            sw = np.sqrt(self._resolve_iv_weights(weights, len(y_fit)))
        # read by the rank tests attached afterwards (iv/__init__.py)
        self._sqrt_weights = sw
        if sw is not None:
            y_fit = y_orig * sw
            X_exog_fit = X_exog_fit * sw[:, None]
            X_endog_fit = X_endog_fit * sw[:, None]
            Z_fit = Z_fit * sw[:, None]
            tall = None
        if tall is None:  # weighted, or an instrument left out above
            tall = _instrument_factor(X_exog_fit, Z_fit)

        # --- Dispatch to estimation method ---
        method = self.method

        if method in ("2sls", "liml", "fuller"):
            if method == "2sls":
                kappa = 1.0
            elif method == "liml":
                kappa = _liml_kappa(y_fit, X_exog_fit, X_endog_fit, Z_fit, tall)
            else:  # fuller
                kappa_liml = _liml_kappa(
                    y_fit,
                    X_exog_fit,
                    X_endog_fit,
                    Z_fit,
                    tall,
                )
                n = len(y_fit)
                K = X_exog_fit.shape[1] + Z_fit.shape[1]
                kappa = kappa_liml - self.fuller_alpha / (n - K)

            results = _k_class_fit(
                y_fit,
                X_exog_fit,
                X_endog_fit,
                Z_fit,
                kappa=kappa,
                robust=robust,
                cluster=cluster_var,
                hac=(
                    (str(hac_kernel), int(hac_lags))
                    if robust == "hac" and hac_lags is not None
                    else None
                ),
                tall=tall,
                psd_correct=psd_correct,
                absorbed=self._absorbed,
            )

        elif method == "gmm":
            gmm_weight = _resolve_gmm_wmatrix(
                wmatrix,
                robust,
                cluster_var,
                overidentified=Z_fit.shape[1] > X_endog_fit.shape[1],
            )
            results = _gmm_fit(
                y_fit,
                X_exog_fit,
                X_endog_fit,
                Z_fit,
                robust=robust,
                cluster=cluster_var,
                gmm_vcov=gmm_vcov,
                wmatrix=gmm_weight,
                hac_kernel=hac_kernel,
                hac_lags=hac_lags,
                iterate=self._iterate_gmm,
                tol=gmm_tol,
                max_iter=gmm_max_iter,
                psd_correct=psd_correct,
                absorbed=self._absorbed,
            )

        elif method == "jive":
            results = _jive_fit(
                y_fit,
                X_exog_fit,
                X_endog_fit,
                Z_fit,
                robust=robust,
                cluster=cluster_var,
                psd_correct=psd_correct,
                absorbed=self._absorbed,
            )

        if sw is not None:
            # Report residuals / fitted values on the data scale and the
            # weighted R^2 (Stata aweight): the kernels saw sqrt(w)-scaled
            # arrays, so their residuals are sqrt(w) * e and their R^2
            # centres on the unweighted mean of sqrt(w) * y.
            w = sw**2
            resid = np.asarray(results["residuals"], dtype=float) / sw
            y_wbar = np.sum(w * y_orig) / np.sum(w)
            results["residuals"] = resid
            results["fitted_values"] = y_orig - resid
            results["rss"] = float(np.sum(w * resid**2))
            results["tss"] = float(np.sum(w * (y_orig - y_wbar) ** 2))
            results["r_squared"] = 1.0 - results["rss"] / results["tss"]

        # Build results object. Estimated on [exog | endog]; reported as the
        # intercept, the endogenous regressors, then the exogenous ones (R
        # fixest's order; Stata's ivregress also lists the endogenous first).
        # ``data_info['iv']`` keeps the estimation layout and its own names.
        all_names = self._exog_names + self._endog_names
        order = _iv_report_order(self._exog_names, self._endog_names)
        params = pd.Series(results["params"], index=all_names).iloc[order]
        std_errors = pd.Series(results["std_errors"], index=all_names).iloc[order]
        _V = results.get("var_cov")
        if _V is not None and np.ndim(_V) == 2 and np.shape(_V)[0] == len(order):
            results["var_cov"] = np.asarray(_V)[np.ix_(order, order)]

        _shown = "igmm" if self._iterate_gmm else method
        method_label = _METHOD_LABELS.get(_shown, method.upper())
        method_desc = _METHOD_DESCRIPTIONS.get(_shown, method)

        model_info = {
            "model_type": method_label,
            "method": method_desc,
            "robust": robust,
            "cluster": cluster,
            "alpha": alpha,
        }
        if isinstance(cluster, (list, tuple)) and len(cluster) > 1:
            model_info["psd_correct"] = psd_correct
            model_info["n_negative_eigenvalues"] = results["n_negative_eigenvalues"]
        if method == "gmm":
            # robust= / cluster= choose the weight matrix, gmm_vcov the
            # variance: the default 'nonrobust' still reports a sandwich
            model_info["gmm_vcov"] = gmm_vcov
            model_info["gmm_wmatrix"] = gmm_weight
            if self._iterate_gmm:
                model_info["gmm_steps"] = int(results["gmm_steps"])
                model_info["gmm_converged"] = bool(results["gmm_converged"])
            if gmm_weight == "hac":
                model_info["gmm_hac_kernel"] = hac_kernel
                model_info["gmm_hac_lags"] = hac_lags
        if robust == "hac":
            model_info["hac_kernel"] = hac_kernel
            model_info["hac_lags"] = hac_lags
            model_info["vcov_type"] = (
                f"HAC ({_HAC_KERNEL_LABELS.get(str(hac_kernel), hac_kernel)} "
                f"kernel, {hac_lags} lags; rows taken in time order)"
            )
        if sw is not None:
            model_info["weights"] = weights if isinstance(weights, str) else "array"
            model_info["weight_type"] = "aweight"
            from ..core._agent_summary import note_weight_diagnostics

            _keys = None
            if cluster_var is not None:
                _frame = _as_cluster_frame(cluster_var)
                if _frame.shape[1] == 1 and len(_frame) == len(sw):
                    _keys = _frame.iloc[:, 0].to_numpy()
            note_weight_diagnostics(
                model_info,
                sw**2,
                (
                    "cluster"
                    if cluster_var is not None
                    else ("classical" if robust == "nonrobust" else "robust")
                ),
                entry="sp.iv",
                robust_option="robust='hc1' (Stata [pw=])",
                classical_reading="analytic weights (Stata [aw=])",
                cluster_keys=_keys,
                cluster=cluster if isinstance(cluster, str) else None,
                weights_as=weights_as,
            )
        if cluster_var is not None:
            try:
                _cf = _as_cluster_frame(cluster_var)
                _counts = [int(_cf.iloc[:, j].nunique()) for j in range(_cf.shape[1])]
                model_info["n_clusters"] = _counts[0] if len(_counts) == 1 else _counts
                if _cf.shape[1] > 1:
                    model_info["cluster_dims"] = list(_cf.columns)
            except (TypeError, ValueError):  # pragma: no cover - defensive
                pass
        if results.get("kappa") is not None:
            model_info["kappa"] = results["kappa"]
        if n_missing_cluster:
            model_info["n_missing_cluster_dropped"] = n_missing_cluster
            model_info["n_input_rows"] = int(len(self.data))
        if omitted_instruments:
            model_info["omitted_instruments"] = omitted_instruments

        # Surface the first-stage strength so it is machine-readable downstream
        # (``result.violations()`` / ``sp.audit_result``), not just printed in
        # the human ``diagnostics`` table. ``first_stage_f`` is the binding
        # (weakest) instrument across endogenous regressors — the quantity the
        # Stock-Yogo weak-IV threshold applies to.
        _fs = results.get("first_stage") or []
        _fs_fvals = [
            fs["f_statistic"]
            for fs in _fs
            if fs.get("f_statistic") is not None and np.isfinite(fs["f_statistic"])
        ]
        if _fs_fvals:
            model_info["first_stage_f"] = float(min(_fs_fvals))
        model_info["first_stage"] = [dict(fs) for fs in _fs]

        data_info = {
            "nobs": results["nobs"],
            "df_model": results["df_model"],
            "df_resid": results["df_resid"],
            "dependent_var": self.dependent_var,
            "fitted_values": results["fitted_values"],
            "residuals": results["residuals"],
            # Full coefficient covariance: sp.test / sp.lincom need it for any
            # restriction involving more than one coefficient.
            "var_cov": results.get("var_cov"),
        }
        if isinstance(self.formula, str):
            model_info["formula"] = self.formula
        _rows = getattr(self, "_clean_data", None)
        if (
            self.formula is not None
            and _rows is not None
            and len(_rows) == len(np.asarray(results["residuals"]).ravel())
        ):
            # labels of the rows the fit used (e(sample)), in fit order
            data_info["sample_index"] = _rows.index
        _n_cl = model_info.get("n_clusters")
        if _n_cl is not None:
            # ``ivregress ..., small vce(cluster)``: t / F with G - 1 degrees of
            # freedom (the smallest dimension under multiway clustering).
            _g = min(_n_cl) if isinstance(_n_cl, list) else int(_n_cl)
            data_info["df_inference"] = int(_g) - 1

        # Store the 2SLS structure under a dedicated ``iv`` namespace so the
        # IV-aware wild bootstrap (WRE) can refit the two-stage model without
        # re-parsing the formula. Deliberately NOT under the OLS keys
        # ("X"/"y"/"var_names"): those would make the plain-OLS standalone SE
        # helpers (cr2_se / wild_cluster_boot) operate on the structural design
        # as if it were OLS, which is wrong for IV. The IV path must use the WRE
        # bootstrap, which reads this namespace instead.
        if method in ("2sls", "liml", "fuller"):
            data_info["iv"] = {
                "y": np.asarray(y_fit, dtype=float),
                "X": results.pop("X"),  # structural design [exog | endog]
                "W": results.pop("W"),  # full instruments [exog | excluded]
                "exog_names": list(self._exog_names),
                "endog_names": list(self._endog_names),
                # excluded instruments, in the column order of W[:, n_exog:]
                # (sp.c_statistic / sp.iv_redundancy select subsets by name)
                "instrument_names": list(self._instrument_names),
                "var_names": list(self._exog_names) + list(self._endog_names),
                "n_exog": X_exog_fit.shape[1],
                "n_endog": X_endog_fit.shape[1],
                "kappa": float(results.get("kappa", 1.0)),
                # The arrays above are sqrt(w)-scaled when weighted; the
                # refit-based SE helpers (CR2/CR3, two-way, Conley, WRE)
                # have no weighted reference check yet and refuse them.
                "weighted": sw is not None,
            }
        elif method == "gmm":
            # The two-step GMM design, kept apart from ``data_info['iv']``:
            # the helpers that read that key (WRE, CR2/CR3, Conley, Moulton,
            # c_statistic ...) are derived for k-class fits. The residual
            # tests sp.pagan_hall / sp.cumby_huizinga read this one and use
            # the GMM residuals, as ivhettest / actest after ivreg2 gmm2s.
            data_info["iv_gmm"] = {
                "y": np.asarray(y_fit, dtype=float),
                "X": np.column_stack([X_exog_fit, X_endog_fit]),
                "W": np.column_stack([X_exog_fit, Z_fit]),
                "params": np.asarray(results["params"], dtype=float),
                "weight_matrix": np.asarray(results["weight_matrix"], dtype=float),
                "exog_names": list(self._exog_names),
                "endog_names": list(self._endog_names),
                "instrument_names": list(self._instrument_names),
                "var_names": list(self._exog_names) + list(self._endog_names),
                "n_exog": X_exog_fit.shape[1],
                "n_endog": X_endog_fit.shape[1],
                "wmatrix": gmm_weight,
                "weighted": sw is not None,
            }

        # Build diagnostics dict
        diagnostics = {
            "R-squared": results["r_squared"],
            "N instruments": results["n_instruments"],
            "N endogenous": results["n_endogenous"],
        }

        for j, fs in enumerate(results["first_stage"]):
            endog_name = self._endog_names[j]
            diagnostics[f"First-stage F ({endog_name})"] = fs["f_statistic"]
            diagnostics[f"First-stage F p-value ({endog_name})"] = fs["f_pvalue"]
            if fs.get("f_vce", "nonrobust") != "nonrobust":
                # The headline F uses the requested vce (Stata estat
                # firststage); keep the classical F that Stock-Yogo tabulates.
                diagnostics[f"First-stage F, non-robust ({endog_name})"] = fs[
                    "f_statistic_nonrobust"
                ]
            diagnostics[f"Partial R² ({endog_name})"] = fs["partial_r_squared"]

        # Weak instrument warning — a typed AssumptionWarning so the fit-time
        # signal carries the same machine-readable recovery payload an agent
        # gets from ``result.violations()`` (recovery_hint / alternatives /
        # diagnostics), instead of a bare string UserWarning. The "Weak
        # instrument" prefix is preserved for callers that grep the message.
        for j, fs in enumerate(results["first_stage"]):
            f_stat = fs["f_statistic"]
            if f_stat is not None and np.isfinite(f_stat) and f_stat < 10:
                endog_name = self._endog_names[j]
                f_vce = fs.get("f_vce", "nonrobust")
                f_kind = (
                    "Stock-Yogo 5% bias"
                    if f_vce == "nonrobust"
                    else f"{f_vce} F; Stock-Yogo values assume the non-robust F"
                )
                warnings.warn(
                    AssumptionWarning(
                        f"Weak instrument warning: First-stage F-statistic for "
                        f"'{endog_name}' is {f_stat:.2f} (< 10, {f_kind}). "
                        f"2SLS is biased toward OLS and its t-test "
                        f"over-rejects.",
                        recovery_hint=(
                            "Report sp.anderson_rubin_ci (weak-IV-robust, "
                            "correct coverage at any F) or refit with "
                            "method='liml'/'fuller' (smaller weak-IV bias); "
                            "check sp.effective_f_test for the Olea-Pflueger F."
                        ),
                        diagnostics={
                            "endogenous": endog_name,
                            "first_stage_f": float(f_stat),
                            "first_stage_f_vce": f_vce,
                            "threshold": 10.0,
                        },
                        alternative_functions=[
                            "sp.anderson_rubin_ci",
                            "sp.effective_f_test",
                            "sp.iv",
                        ],
                    ),
                    stacklevel=2,
                )

        # ivreg2 convention: report Sargan under i.i.d. errors and Hansen's
        # J once the vcov is robust or clustered (where Sargan is invalid).
        overid = results.get("hansen") or results["sargan"]
        if overid is not None:
            test_name = (
                "Hansen J"
                if (method == "gmm" or results.get("hansen") is not None)
                else "Sargan"
            )
            diagnostics[f"{test_name} statistic"] = overid["statistic"]
            diagnostics[f"{test_name} p-value"] = overid["pvalue"]
            diagnostics[f"{test_name} df"] = overid["df"]

        # The i.i.d.-error statistics next to the headline one, as Stata's
        # `estat overid, forcenonrobust` prints them: Sargan and Basmann
        # after 2SLS, Anderson-Rubin and Basmann's F after LIML.
        sargan = results.get("sargan")
        n_obs = len(y_fit)
        # an absorbed block is among the exogenous regressors
        n_all = X_exog_fit.shape[1] + results["n_instruments"] + self._absorbed.rank
        if method in ("2sls", "liml") and sargan is not None and sargan["df"] > 0:
            q = int(sargan["df"])
            if method == "2sls":
                s_stat = float(sargan["statistic"])
                basmann = s_stat * (n_obs - n_all) / (n_obs - s_stat)
                diagnostics["Sargan chi2 (i.i.d.)"] = s_stat
                diagnostics["Sargan chi2 (i.i.d.) p-value"] = float(sargan["pvalue"])
                diagnostics["Basmann chi2"] = basmann
                diagnostics["Basmann chi2 p-value"] = float(stats.chi2.sf(basmann, q))
            else:
                kappa_liml = float(results.get("kappa", 1.0))
                # Stata's form, n (kappa - 1); n log(kappa) is the same
                # to first order
                ar = n_obs * (kappa_liml - 1.0)
                basmann_f = (kappa_liml - 1.0) * (n_obs - n_all) / q
                diagnostics["Anderson-Rubin chi2"] = ar
                diagnostics["Anderson-Rubin chi2 p-value"] = float(stats.chi2.sf(ar, q))
                diagnostics["Basmann F"] = basmann_f
                diagnostics["Basmann F p-value"] = float(
                    stats.f.sf(basmann_f, q, n_obs - n_all)
                )

        if results["hausman"] is not None:
            diagnostics["Hausman F-stat"] = results["hausman"]["statistic"]
            diagnostics["Hausman p-value"] = results["hausman"]["pvalue"]
            # The Wu-Hausman F assumes homoskedastic errors. Under a robust
            # or clustered covariance report the tests that do not.
            _cl_vec = None
            # the robust regression / score tests are heteroskedasticity-
            # robust only; under HAC they would be mislabelled
            _robust_endog_ok = str(robust).lower() not in ("nonrobust", "hac")
            if cluster_var is not None:
                try:
                    _cl_frame = _as_cluster_frame(cluster_var)
                    if _cl_frame.shape[1] == 1:
                        _cl_vec = _cl_frame.iloc[:, 0].to_numpy()
                        _robust_endog_ok = True
                    else:
                        _robust_endog_ok = False
                except (TypeError, ValueError):  # pragma: no cover - defensive
                    _robust_endog_ok = False
            if _robust_endog_ok:
                _re = _robust_endogeneity_tests(
                    y_fit,
                    X_exog_fit,
                    X_endog_fit,
                    Z_fit,
                    cluster=_cl_vec,
                    tall=tall,
                    absorbed_dof=self._absorbed.charged,
                )
                if "regression_F" in _re:
                    diagnostics["Robust regression F (endogeneity)"] = _re[
                        "regression_F"
                    ]
                    diagnostics["Robust regression F p-value"] = _re[
                        "regression_F_pvalue"
                    ]
                    diagnostics["Robust regression F df (num)"] = int(_re["df_num"])
                    diagnostics["Robust regression F df (denom)"] = int(_re["df_denom"])
                if "score_chi2" in _re:
                    diagnostics["Robust score chi2 (endogeneity)"] = _re["score_chi2"]
                    diagnostics["Robust score chi2 p-value"] = _re["score_pvalue"]

        # Store for programmatic access
        self._first_stage = [dict(fs) for fs in results["first_stage"]]
        self._sargan = dict(overid) if overid is not None else None
        self._hausman = dict(results["hausman"])
        self._instruments = self._instrument_names
        self._raw_results = results

        results_obj = EconometricResults(
            params=params,
            std_errors=std_errors,
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )

        _restore_term_names(results_obj, getattr(self, "_term_names_shown", None))
        self._results = results_obj
        self.is_fitted = True
        return results_obj

    def _fit_frequency(
        self, robust: Any, cluster: Any, kwargs: Dict[str, Any]
    ) -> EconometricResults:
        """Stata ``[fw=]``: the fit of the data with each row repeated."""
        options = dict(kwargs)
        weights = options.pop("weights")
        options.pop("weights_as")
        if str(options.get("wmatrix", "")).strip().lower() == "hac" or (
            isinstance(robust, str) and robust.strip().lower() == "hac"
        ):
            raise MethodIncompatibility(
                "iv: frequency weights cannot be combined with wmatrix='hac' "
                "or robust='hac'; repeated copies of a row have no time order.",
                recovery_hint="Use the robust or cluster options.",
                diagnostics={"weights_as": "frequency", "wmatrix": "hac"},
            )
        if self.formula is None:
            raise MethodIncompatibility(
                "iv: weights_as='frequency' needs (formula, data); it repeats "
                "the rows of data.",
                recovery_hint="Pass formula= and data=, or expand the arrays "
                "yourself.",
            )
        data = self.data
        expanded, source, cl = _expand_frequency_rows(
            data, weights, cluster, entry="iv"
        )
        sub = IVRegression(
            formula=self.formula,
            data=expanded,
            method="igmm" if self._iterate_gmm else self.method,
            fuller_alpha=self.fuller_alpha,
        )
        result = sub.fit(robust=robust, cluster=cl, **options)
        # this model now describes the expanded fit (the diagnostics read
        # its arrays, which must match nobs)
        self.__dict__.update(sub.__dict__)
        return _tag_frequency_result(  # type: ignore[no-any-return]
            result,
            data,  # type: ignore[arg-type]
            weights,
            source,
            function="sp.iv",
            params={
                "formula": self.formula,
                "method": self.method,
                "robust": robust,
                "cluster": cluster if isinstance(cluster, str) else None,
            },
        )

    def _resolve_iv_weights(self, weights: Any, n: int) -> np.ndarray:
        """Align analytic weights with the estimation sample, normalised to n.

        A column name is looked up on the NaN-dropped sample the formula
        path kept (``_clean_data``), so weights stay row-aligned with ``y``;
        an array must already have one entry per estimation-sample row.
        """
        from .ols import _validate_analytic_weights

        if isinstance(weights, str):
            src = getattr(self, "_clean_data", None)
            if src is not None and weights not in getattr(src, "columns", ()):
                raise ColumnNotFound.from_missing(
                    {"weights": weights},
                    list(src.columns),
                    message=f"weights='{weights}' is not a column in the data.",
                    extra_diagnostics={"weights": weights},
                )
            if src is None:
                raise MethodIncompatibility(
                    f"weights='{weights}' is not a column in the data.",
                    recovery_hint="Pass the name of a weight column in `data`.",
                    diagnostics={"weights": weights},
                )
            wv = np.asarray(src[weights], dtype=float)
        else:
            wv = np.asarray(weights, dtype=float).ravel()
        w = _validate_analytic_weights(wv, n, context="IV analytic weights")
        normalised: np.ndarray = w * (n / w.sum())
        return normalised

    @accepts_frames
    def predict(self, data: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Generate predictions from the fitted IV model.

        For a structural-form estimator, the natural forecast of ``y`` given
        new data is ``X_exog β_exog + X_endog β_endog`` — i.e. we plug
        observed values of the endogenous variables through the structural
        equation. Instruments are not used at prediction time.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data at which to predict. Must contain all exogenous and
            endogenous variables referenced by the model's formula. If
            ``None``, returns in-sample fitted values.
        """
        if not self.is_fitted:
            raise MethodIncompatibility(
                "Model must be fitted before prediction.",
                recovery_hint="Call fit() before predict().",
                diagnostics={"is_fitted": False},
            )
        if self._results is None:
            raise MethodIncompatibility(
                "Model results are unavailable.",
                recovery_hint="Refit the IV model before prediction.",
                diagnostics={"missing_state": "results"},
            )
        if data is None:
            return _as_float_array(self._results.fitted_values())
        if self.formula is None:
            raise MethodIncompatibility(
                "Out-of-sample prediction requires the model to have been fit "
                "with a formula (not raw y, X arrays).",
                recovery_hint=(
                    "Fit IVRegression with formula=... and data=..., or call "
                    "predict() without new data for in-sample fitted values."
                ),
                diagnostics={"formula": None},
            )
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                "Out-of-sample IV prediction requires a pandas DataFrame.",
                recovery_hint=(
                    "Pass a DataFrame containing the fitted formula's "
                    "exogenous and endogenous variables."
                ),
                diagnostics={"data_type": type(data).__name__},
            )

        parsed = parse_formula(self.formula)
        exog = parsed["exogenous"]
        endog = parsed["endogenous"]
        needed = exog + endog
        missing = [v for v in needed if v not in data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing,
                list(data.columns),
                message=(
                    f"New data is missing columns referenced by the model: {missing}"
                ),
                extra_hint="Add them to the prediction data.",
            )

        params = _as_float_array(self._results.params)
        names = (
            list(self._results.params.index)
            if hasattr(self._results.params, "index")
            else list(self._exog_names) + list(self._endog_names)
        )

        n_new = len(data)
        X_new_cols = []
        for nm in names:
            if nm in {"Intercept", "const"}:
                X_new_cols.append(np.ones(n_new))
            elif nm in data.columns:
                try:
                    X_new_cols.append(data[nm].to_numpy(dtype=float))
                except (TypeError, ValueError) as exc:
                    raise MethodIncompatibility(
                        f"Prediction column '{nm}' must be numeric.",
                        recovery_hint=(
                            "Coerce prediction data columns to numeric values "
                            "before calling predict()."
                        ),
                        diagnostics={"column": nm, "error": str(exc)},
                    ) from exc
            else:
                raise MethodIncompatibility(
                    f"Cannot map parameter '{nm}' to a column in the new data.",
                    recovery_hint=(
                        "Use prediction data compatible with the fitted IV "
                        "formula or refit the model."
                    ),
                    diagnostics={"parameter": nm},
                )
        X_new = np.column_stack(X_new_cols)
        return _as_float_array(X_new @ params)

    @property
    def first_stage(self) -> List[Dict[str, float]]:
        """First-stage diagnostics for each endogenous variable."""
        if not self.is_fitted:
            raise _not_fitted_error("first_stage")
        return self._first_stage

    @property
    def sargan_test(self) -> Optional[Dict[str, float]]:
        """Sargan/Hansen J overidentification test results."""
        if not self.is_fitted:
            raise _not_fitted_error("sargan_test")
        return self._sargan

    @property
    def hausman_test(self) -> Dict[str, float]:
        """Durbin-Wu-Hausman endogeneity test results."""
        if not self.is_fitted:
            raise _not_fitted_error("hausman_test")
        return self._hausman


# ====================================================================== #
#  Unified public API: iv()
# ====================================================================== #

# ====================================================================== #
#  Absorb (HDFE) preprocessing for sp.iv(..., absorb=...)
# ====================================================================== #


def _normalise_absorb(absorb: Optional[Union[str, List[str]]]) -> List[str]:
    """Normalise an ``absorb=`` argument to a list of column names.

    Accepts ``None``, ``"firm"``, ``"firm + year"``, or ``["firm", "year"]``.
    """
    if absorb is None:
        return []
    if isinstance(absorb, str):
        return [t.strip() for t in absorb.split("+") if t.strip()]
    return [str(t) for t in absorb]


def _materialise_interacted_fe(
    data: pd.DataFrame, absorb_terms: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    """Expand ``a^b`` absorb terms into a real interacted-factor column.

    ``fixest`` writes an interacted fixed effect as ``prov^year``; the HDFE
    kernel wants one categorical column per dimension, so the interaction
    is built here rather than left for the caller to precompute. Returns a
    (possibly copied) frame plus the rewritten term list; frames without
    any ``^`` term are passed through untouched.
    """
    if not any("^" in t for t in absorb_terms):
        return data, absorb_terms

    out = data.copy()
    rewritten: List[str] = []
    for term in absorb_terms:
        if "^" not in term:
            rewritten.append(term)
            continue
        parts = [p.strip() for p in term.split("^") if p.strip()]
        missing = [p for p in parts if p not in out.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing,
                list(out.columns),
                message=(
                    f"absorb term {term!r} references missing column(s): {missing}"
                ),
                extra_hint=(
                    "Interacted fixed effects use the fixest spelling "
                    '"a^b"; every component must be a column in `data`.'
                ),
                extra_diagnostics={"term": term},
            )
        name = "__fe_" + "_x_".join(parts)
        codes = out[parts[0]].astype(str)
        for extra in parts[1:]:
            codes = codes + "\x1f" + out[extra].astype(str)
        # A missing component leaves the combination missing (the row is
        # dropped, as reghdfe drops it); astype(str) would make it "nan".
        out[name] = codes.where(out[parts].notna().all(axis=1))
        rewritten.append(name)
    return out, rewritten


def _iv_absorb_preprocess(
    formula: str,
    data: pd.DataFrame,
    absorb_terms: List[str],
    cluster_names: Optional[List[str]] = None,
    fe_tol: float = 1e-10,
    fe_maxiter: int = 1_000,
    weights: Any = None,
) -> Dict[str, Any]:
    """Demean IV inputs by ``absorb_terms`` via the HDFE Phase 1 kernel.

    With ``weights`` the group means are the weighted ones, so that scaling
    the demeaned columns by ``sqrt(w)`` afterwards gives the weighted
    regression on the fixed-effect dummies; ``"weights"`` in the returned
    dict holds the weights of the rows kept.

    Returns a dict with the residualised matrices, var-name dictionary,
    cluster series (post-singleton-mask), and FE diagnostics. The
    intercept is dropped because the absorbed FEs span the constant.

    Same convention as ``sp.fast.feols``: ``fe_dof = sum(G_k - 1)``.
    """
    # Lazy import — keeps regression/iv.py free of fast/* dependencies
    # at module import time.
    from ..fast.demean import demean as _demean

    cluster_names = list(cluster_names or [])

    formula, data = _materialise_formula_terms(formula, data)
    term_names_shown = dict(data.attrs.get(_TERM_NAMES_ATTR, {}))
    refuse_bar_block(
        formula,
        "sp.iv with absorb=",
        "List every absorbed column in absorb= and leave the bar out.",
    )
    parsed = parse_formula(formula)
    if not parsed["endogenous"] or not parsed["instruments"]:
        raise MethodIncompatibility(
            "IV formula must specify endogenous variables and instruments. "
            'Use syntax: "y ~ (endog ~ z1 + z2) + exog"',
            recovery_hint="Write the endogenous block as (endog ~ instrument).",
            diagnostics={"formula": formula},
        )

    dependent = parsed["dependent"]
    exog_names = parsed["exogenous"]
    endog_names = parsed["endogenous"]
    instrument_names = parsed["instruments"]

    # ``prov^year`` (the fixest spelling) means the interacted fixed effect.
    # Materialise it as a column so the HDFE kernel sees a single factor.
    data, absorb_terms = _materialise_interacted_fe(data, absorb_terms)

    needed = [dependent] + exog_names + endog_names + instrument_names
    needed += list(absorb_terms)
    needed += list(cluster_names)
    # De-duplicate while preserving order. A column can legitimately appear
    # twice — clustering on an absorbed FE dimension (``absorb="county"`` with
    # ``cluster="county"``) is the single most common panel spec — and
    # ``data[needed]`` would otherwise return duplicated columns, so that
    # ``clean[cluster_name]`` yields a DataFrame instead of a Series.
    w_col: Optional[str] = None
    if weights is not None:
        if isinstance(weights, str):
            if weights not in data.columns:
                raise ColumnNotFound.from_missing(
                    {"weights": weights},
                    list(data.columns),
                    message=f"weights='{weights}' is not a column in the data.",
                )
            w_col = weights
        else:
            w_arr = np.asarray(weights).ravel()
            if len(w_arr) != len(data):
                raise MethodIncompatibility(
                    f"iv: weights has {len(w_arr)} entries and data "
                    f"{len(data)} rows.",
                    recovery_hint="With absorb=, pass one weight per row of "
                    "data, or the name of a weight column.",
                    diagnostics={"n_weights": len(w_arr), "n_rows": len(data)},
                )
            w_col = "__iv_weight__"
            data = data.assign(**{w_col: w_arr})
        needed.append(w_col)
    seen: set = set()
    needed = [c for c in needed if not (c in seen or seen.add(c))]
    missing = [v for v in needed if v not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            message=f"Variables not found in data: {missing}",
        )
    missing_absorb = [c for c in absorb_terms if c not in data.columns]
    if missing_absorb:
        raise MethodIncompatibility(
            f"absorb columns not found in data: {missing_absorb}",
            recovery_hint="Pass absorb columns present in the DataFrame.",
            diagnostics={"missing_absorb_columns": missing_absorb},
        )

    clean = data[needed].dropna(subset=needed)
    n_obs = len(clean)
    if n_obs == 0:
        raise DataInsufficient(
            "No rows remain after dropping NaNs.",
            recovery_hint=(
                "Provide complete rows for formula, absorb, and cluster " "columns."
            ),
            diagnostics={"required_columns": needed},
        )

    y = clean[dependent].to_numpy(dtype=np.float64)
    X_exog = (
        clean[exog_names].to_numpy(dtype=np.float64)
        if exog_names
        else np.empty((n_obs, 0), dtype=np.float64)
    )
    if X_exog.ndim == 1:
        X_exog = X_exog.reshape(-1, 1)
    X_endog = clean[endog_names].to_numpy(dtype=np.float64)
    if X_endog.ndim == 1:
        X_endog = X_endog.reshape(-1, 1)
    Z = clean[instrument_names].to_numpy(dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)

    n_exog = X_exog.shape[1]
    n_endog = X_endog.shape[1]
    n_z = Z.shape[1]

    # Stack everything that needs to be residualised into one matrix so
    # the AP loop runs once.
    stacked = np.column_stack([y, X_exog, X_endog, Z])
    fe_df = clean[absorb_terms]
    w_kept = None
    if w_col is None:
        stacked_dem, info = _demean(
            stacked,
            fe_df,
            drop_singletons=True,
            tol=1e-12,
            max_iter=fe_maxiter,
            tol_abs=fe_tol,
        )
        converged = all(info.converged)
        gap = f" (max |dx| = {max(info.max_dx):.2e})"
        keep_mask = info.keep_mask
        n_kept = int(info.n_kept)
        n_dropped = int(info.n_dropped)
        fe_card = list(info.n_fe)
    else:
        from ..panel.hdfe import Absorber
        from .ols import _validate_analytic_weights

        w_all = _validate_analytic_weights(
            np.asarray(clean[w_col], dtype=float), n_obs, context="IV analytic weights"
        )
        absorber = Absorber(fe_df, weights=w_all, tol=1e-12, maxiter=fe_maxiter)
        stacked_dem = absorber.demean(stacked)
        converged, gap = bool(absorber._converged), ""
        keep_mask = absorber.keep_mask
        n_kept = int(absorber.n_kept)
        n_dropped = int(absorber.n_dropped)
        fe_card = list(absorber.n_fe)
        w_kept = w_all[keep_mask]

    if not converged:
        from ..exceptions import ConvergenceWarning

        warnings.warn(
            "sp.iv(absorb=...): the fixed-effect sweep did not converge in "
            f"{fe_maxiter} iterations{gap}; the "
            "estimates are not those of the absorbed model. Raise fe_maxiter, "
            "or use sp.hdfe_ols('y ~ exog | fe | endog ~ z').",
            ConvergenceWarning,
            stacklevel=3,
        )

    fe_dof = sum(int(g) - 1 for g in fe_card)

    # Slice out columns from the stacked residualised matrix.
    y_dem = stacked_dem[:, 0]
    col = 1
    X_exog_dem = stacked_dem[:, col : col + n_exog]
    col += n_exog
    X_endog_dem = stacked_dem[:, col : col + n_endog]
    col += n_endog
    Z_dem = stacked_dem[:, col : col + n_z]

    # Subset cluster columns to kept rows so downstream ``_cluster_cov``
    # sees aligned data.
    if cluster_names:
        cluster_kept = (
            clean.loc[:, cluster_names].iloc[keep_mask].reset_index(drop=True)
        )
    else:
        cluster_kept = None

    # Do not include an intercept — the absorbed FE block already spans
    # the constant. ``var_names`` mirrors the keys IVRegression uses
    # when invoked via the matrix interface.
    var_names = {
        "dependent": dependent,
        "exog": list(exog_names),
        "endog": list(endog_names),
        "instruments": list(instrument_names),
    }

    return {
        "y": y_dem,
        "X_exog": X_exog_dem,
        "X_endog": X_endog_dem,
        "Z": Z_dem,
        "fe_frame": fe_df.iloc[keep_mask].reset_index(drop=True),
        "cluster_frame": cluster_kept,
        "cluster_names": list(cluster_names),
        "var_names": var_names,
        "term_names_shown": term_names_shown,
        "n_obs": int(n_obs),
        "n_kept": n_kept,
        "n_dropped": n_dropped,
        "fe_dof": int(fe_dof),
        "fe_cardinality": fe_card,
        "absorb_terms": list(absorb_terms),
        "weights": w_kept,
    }


def _iv_absorb_run(
    formula: str,
    data: pd.DataFrame,
    absorb_terms: List[str],
    method: str,
    robust: str,
    cluster: Optional[Union[str, List[str]]],
    fuller_alpha: float = 1.0,
    **kwargs: Any,
) -> Tuple[EconometricResults, IVRegression, Dict[str, Any]]:
    """Internal helper: run 2SLS with HDFE absorption.

    Returns ``(result, model, pre)`` where ``pre`` is the dict from
    :func:`_iv_absorb_preprocess`. The dispatcher uses ``model`` to
    attach Kleibergen-Paap / Sanderson-Windmeijer / effective-F
    diagnostics in residualised space.

    All estimators run in residualised space, matching ``ivreghdfe``: the
    FE block is partialled out of ``y``, the controls, the endogenous
    regressors and the instruments first, and the k-class kappa / GMM
    weighting matrix is computed on the residualised data.
    """

    if isinstance(robust, str) and robust.strip().lower() == "hac":
        raise MethodIncompatibility(
            "robust='hac' is not implemented with absorb=: the HAC variance "
            "needs the rows in time order, and the absorbed fit drops "
            "singletons.",
            recovery_hint="Put the fixed effects in the formula as dummies, "
            "or use cluster= on the time variable.",
            diagnostics={"absorb": list(absorb_terms)},
        )
    weights = kwargs.pop("weights", None)
    weights_name = weights if isinstance(weights, str) else "array"
    n_rows = len(data)
    frequency = _wants_frequency(weights, kwargs.get("weights_as"))
    if frequency:
        # [fw=] is the fit of the replicated rows, singletons included: a
        # row that stands for two observations is not a singleton.
        data, _, _ = _expand_frequency_rows(data, weights, None, entry="iv")
        weights, kwargs = None, {**kwargs, "weights_as": None}
    cluster_names = _normalise_cluster(cluster)
    if cluster is not None and cluster_names is None:
        raise MethodIncompatibility(
            "absorb= requires cluster to name column(s) in `data`; an "
            "array-like cluster vector cannot be aligned after singleton "
            "dropping.",
            recovery_hint=(
                "Add the cluster variable as a column and pass its name, "
                'e.g. cluster="county" or cluster=["county", "ym"].'
            ),
            diagnostics={"cluster": type(cluster).__name__},
        )
    pre = _iv_absorb_preprocess(
        formula=formula,
        data=data,
        absorb_terms=absorb_terms,
        cluster_names=list(cluster_names or []),
        weights=weights,
    )
    cluster_df = pre["cluster_frame"]
    if pre["weights"] is not None:
        kwargs["weights"] = pre["weights"]

    model = IVRegression(
        method=method,
        fuller_alpha=fuller_alpha,
        y=pre["y"],
        X_exog=pre["X_exog"],
        X_endog=pre["X_endog"],
        Z=pre["Z"],
        var_names=pre["var_names"],
    )
    # Inject cluster_df so fit()'s ``cluster_var = self.data[cluster]``
    # branch finds the kept-rows cluster series.
    model.data = cluster_df

    # Fixed effects nested within a clustering dimension are redundant for
    # cluster-robust inference and must not be charged against the residual
    # DOF (reghdfe ``dofadjustments(clusters)``, fixest ``fixef.K="nested"``).
    # The tests that assume i.i.d. errors count the whole block.
    from ..inference._dof import absorbed_dof_charge

    fe_args = (pre["fe_frame"], pre["absorb_terms"], pre["fe_cardinality"])
    fe_dof_charged, nested_fe = absorbed_dof_charge(*fe_args, cluster_df)
    hc = "nonrobust" if cluster_names else _normalize_robust(robust)
    model._absorbed = AbsorbedBlock(
        rank=absorbed_dof_charge(*fe_args, None)[0],
        charged=fe_dof_charged,
        leverage=(
            absorbed_leverage(pre["fe_frame"], pre["weights"])
            if hc in ("hc2", "hc3")
            else None
        ),
    )
    result = model.fit(
        robust=robust,
        cluster=list(cluster_names) if cluster_names else None,
        **kwargs,
    )

    k_total = pre["X_exog"].shape[1] + pre["X_endog"].shape[1]
    _scale_vcov_for_fe_dof(
        result,
        fe_dof=fe_dof_charged,
        n_kept=pre["n_kept"],
        k=k_total,
        # HC0, HC2 and HC3 have no n / (n - k) factor to correct; the GMM
        # variance has one whatever the residual weights
        in_variance=hc in ("nonrobust", "hc1") or method == "gmm",
    )

    # Context the diagnostics layer needs to re-run column-name-based
    # helpers (Olea-Pflueger effective F) on the same specification: the
    # fitted model only carries residualised matrices plus the cluster
    # frame, so the original data and the variable roles must travel too.
    model._absorb_context = {
        "data": data,
        "absorb": list(absorb_terms),
        "cluster": list(cluster_names or []),
        "endog": list(pre["var_names"]["endog"]),
        "instruments": list(pre["var_names"]["instruments"]),
        "exog": list(pre["var_names"]["exog"]),
    }

    if hasattr(result, "model_info") and isinstance(result.model_info, dict):
        result.model_info["absorb"] = list(absorb_terms)
        result.model_info["fe_cardinality"] = list(pre["fe_cardinality"])
        result.model_info["fe_dof"] = int(pre["fe_dof"])
        result.model_info["fe_dof_charged"] = int(fe_dof_charged)
        result.model_info["fe_nested_in_cluster"] = list(nested_fe)
        result.model_info["n_dropped_singletons"] = int(pre["n_dropped"])
        if weights is not None or frequency:
            result.model_info["weights"] = weights_name
        if frequency:
            result.model_info.update(
                weights_as="frequency",
                weight_type="fweight",
                weighted=True,
                n_rows=int(n_rows),
            )

    _restore_term_names(result, pre.get("term_names_shown"))
    return result, model, pre


def _scale_vcov_for_fe_dof(
    result: EconometricResults,
    fe_dof: int,
    n_kept: int,
    k: int,
    in_variance: bool = True,
) -> None:
    """Charge ``fe_dof`` against the residual DOF on a fitted IV result.

    Multiplies the variance matrix by ``(n - k) / (n - k - fe_dof)`` —
    correct for nonrobust, HC1, and CR1 because all three small-sample
    factors contain ``1 / (n - k)`` in exactly that position. With
    ``in_variance=False`` (HC0, HC2, HC3) the variance stays and only the
    degrees of freedom of the t tests change. Updates std_errors, t-stats,
    p-values, and ``df_resid`` to match.
    """
    df_resid_old = max(n_kept - k, 1)
    df_resid_new = max(n_kept - k - fe_dof, 1)
    if fe_dof <= 0 or df_resid_new == df_resid_old:
        return
    factor = df_resid_old / df_resid_new if in_variance else 1.0
    sqrt_factor = float(np.sqrt(factor))
    # ``EconometricResults`` stores SE as a Series and exposes the raw
    # var_cov via ``_var_cov`` (private). We touch both so any consumer
    # downstream sees a consistent view.
    if hasattr(result, "_var_cov") and result._var_cov is not None:
        result._var_cov = result._var_cov * factor
    if hasattr(result, "std_errors") and result.std_errors is not None:
        result.std_errors = result.std_errors * sqrt_factor
    if hasattr(result, "data_info") and isinstance(result.data_info, dict):
        result.data_info["df_resid"] = int(df_resid_new)
        V = result.data_info.get("var_cov")
        if V is not None:
            result.data_info["var_cov"] = np.asarray(V) * factor
    # t statistics, p-values and intervals from the rescaled SEs. Until
    # 2026-10 they kept the unscaled values (t 0.861 for a reported
    # coef / SE of 0.734, p 0.393 against 0.467 in fixest).
    if hasattr(result, "_compute_statistics"):
        result._compute_statistics()


_PLAIN_NAME = re.compile(r"[^\W\d]\w*$")


def _top_level_terms(text: str) -> List[str]:
    """Split on ``+`` outside parentheses and brackets."""
    terms: List[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "+" and depth == 0:
            terms.append(text[start:i].strip())
            start = i + 1
    terms.append(text[start:].strip())
    return [t for t in terms if t]


def _safe_term_name(name: str) -> str:
    """A design-matrix column name that the formula parser can read back:
    ``C(g)[T.2]`` -> ``g[2]``, ``C(g)[T.2]:x`` -> ``g[2]:x``,
    ``I(x ** 2)`` -> ``I[x ** 2]``."""
    # A quoted column name can hold any character, an operator included; it
    # is replaced whole by a word the parser reads as one name.
    name = re.sub(
        r"""Q\(\s*(["'])(.*?)\1\s*\)""",
        lambda m: "Q_"
        + re.sub(r"\W", "_", m.group(2))
        + f"_{zlib.crc32(m.group(2).encode('utf-8')) % 10**6}",
        name,
    )
    name = re.sub(r"C\(([^(),]+)(?:,[^\[\]]*)?\)\[T\.([^\]]+)\]", r"\1[\2]", name)
    name = re.sub(r"C\(([^(),]+)(?:,[^\[\]]*)?\)\[([^\]]+)\]", r"\1[\2]", name)
    return (
        name.replace("(", "[").replace(")", "]").replace("+", " plus ").replace("~", "")
    )


_IV_BRACKET_BLOCK = re.compile(r"\[([^\[\]]*~[^\[\]]*)\]")


def _minus_one_as_term(text: str) -> str:
    """Read ``- 1`` / ``- 0`` as terms of their own, outside quoted names.

    Applied to the whole string, the rewrite also hit a hyphen inside a
    quoted column name: ``Q("x-1")`` became ``Q("x+ -1")``.
    """
    pieces = re.split(r"(\"[^\"]*\"|'[^']*')", text)
    out = []
    offset = 0
    for k, piece in enumerate(pieces):
        if k % 2:
            out.append(piece)
        else:
            pattern = (
                r"\s*-\s*(?=[01](?:\b|$))"
                if offset
                else r"(?<!^)\s*-\s*(?=[01](?:\b|$))"
            )
            out.append(re.sub(pattern, "+ -", piece))
        offset += len(piece)
    return "".join(out)


#: Where the columns after a bar belong in an IV model.
IV_BAR_HINT = (
    "Pass the columns to sp.iv(formula_without_the_bar, data=df, "
    "absorb=[...]), or fit sp.feols('y ~ exog | fe | endog ~ z', data=df)."
)


def _two_part_to_block_formula(formula: Any) -> Any:
    """Rewrite R's two-part IV formula as the block form.

    ``y ~ x1 + d | x1 + z`` is how ``AER::ivreg`` and ``ivreg::ivreg`` write
    an IV model: regressors before the bar, the full instrument list after
    it. A regressor missing from the instrument list is endogenous; an
    instrument missing from the regressors is excluded; what appears on
    both sides is exogenous. That reading is unambiguous, so the formula is
    rewritten as ``y ~ x1 + (d ~ z)``. Any other use of ``|`` is left for
    the parser to judge.
    """
    if not isinstance(formula, str) or formula.count("|") != 1:
        return formula
    if "~" not in formula or re.search(r"[(\[][^()\[\]]*~", formula):
        return formula
    left, right = formula.split("|")
    dep, rhs = left.split("~", 1)
    if "~" in right:
        return formula

    def _terms(text: str) -> List[str]:
        text = _minus_one_as_term(text.strip())
        return [re.sub(r"\s+", " ", t) for t in _top_level_terms(text)]

    regs, insts = _terms(rhs), _terms(right)
    if "." in regs or "." in insts or any(t.startswith(". ") for t in insts):
        raise MethodIncompatibility(
            "The '.' shorthand of a two-part IV formula is not supported.",
            recovery_hint=(
                "List the instruments in full after the bar, or write the "
                'model as "y ~ exog + (endog ~ instruments)".'
            ),
            diagnostics={"formula": formula},
        )
    constants = {"1", "0", "-1", "-0"}
    inst_set = set(insts)
    endog = [t for t in regs if t not in inst_set and t not in constants]
    excluded = [t for t in insts if t not in set(regs) and t not in constants]
    exog = [t for t in regs if t in inst_set or t in constants]
    if not endog or not excluded:
        raise MethodIncompatibility(
            "The two-part IV formula has "
            + (
                "no endogenous regressor: every regressor is also in the "
                "instrument list."
                if not endog
                else "no excluded instrument: every instrument is also a " "regressor."
            ),
            recovery_hint=(
                'In "y ~ regressors | instruments" the endogenous variables '
                "are the regressors left out of the instrument list, and the "
                "instruments that are not regressors identify them."
            ),
            diagnostics={"formula": formula, "regressors": regs, "instruments": insts},
        )
    block = f"({' + '.join(endog)} ~ {' + '.join(excluded)})"
    parts = [t for t in exog if not t.startswith("-")] + [block]
    out = f"{dep.strip()} ~ {' + '.join(parts)}"
    for t in exog:
        if t.startswith("-"):
            out += f" - {t[1:]}"
    return out


def _materialise_formula_terms(
    formula: str, data: pd.DataFrame
) -> Tuple[str, pd.DataFrame]:
    """Turn categorical, transformed and interaction terms of an IV formula
    into columns.

    The IV formula parser reads column names only. A term such as
    ``C(region)``, ``C(g, Treatment(2))``, ``x:z`` or ``I(x**2)`` -- among
    the exogenous regressors or the instruments -- is expanded here with
    the same rules ``sp.regress`` uses (treatment coding, the lowest level
    omitted), the columns are added to a copy of the data, and the formula
    is rewritten in terms of them. A formula of plain names is returned
    untouched, with the data it came with. The linearmodels block
    ``[endog ~ instruments]`` is accepted as ``(endog ~ instruments)``.
    """
    # ``y ~ 1 + [endog ~ z] + exog`` is the linearmodels spelling of the
    # same model; read the bracketed block as the parenthesised one.
    if "`" in formula:
        from ..core.utils import backticks_to_q

        formula = backticks_to_q(formula)
    formula = _IV_BRACKET_BLOCK.sub(r"(\1)", formula)
    formula = _two_part_to_block_formula(formula)
    if "|" in formula or "~" not in formula:
        return formula, data
    dep, rhs = formula.split("~", 1)
    # "- 1" / "- 0" drop the intercept; read them as terms of their own
    rhs = _minus_one_as_term(rhs)
    # the parenthesised (endog ~ instruments) block
    depth, lo, hi = 0, -1, -1
    for i, ch in enumerate(rhs):
        if ch == "(":
            if depth == 0:
                lo = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and "~" in rhs[lo:i]:
                hi = i
                break
    if lo < 0 or hi < 0:
        return formula, data
    endog_part, inst_part = rhs[lo + 1 : hi].split("~", 1)
    exog_terms = _top_level_terms(rhs[:lo] + " + " + rhs[hi + 1 :])
    inst_terms = _top_level_terms(inst_part)
    endog_terms = _top_level_terms(endog_part)
    controls = {"1", "0", "-1", "+1", "-0"}
    from ..core.utils import label_columns

    # a text / category exogenous regressor or instrument is a factor:
    # expanded into indicators like C(name) (it used to be cast to float
    # and fitted as one number)
    labels = set(
        label_columns(
            data,
            [t.strip() for t in exog_terms + inst_terms + endog_terms + [dep]],
        )
    )
    bad = [t.strip() for t in endog_terms + [dep] if t.strip() in labels]
    if bad:
        raise MethodIncompatibility(
            f"IV formula: {bad} hold category labels (text or category "
            "dtype); an outcome or endogenous regressor must be numeric.",
            recovery_hint="Convert the column to numbers, or build the "
            "indicator you mean as a numeric column.",
            diagnostics={"label_columns": bad},
        )

    def plain(term: str) -> bool:
        compact = term.replace(" ", "")
        if compact in labels:
            return False
        return compact in controls or bool(_PLAIN_NAME.match(compact))

    dep_term = dep.strip()
    if all(plain(t) for t in exog_terms + inst_terms + endog_terms + [dep_term]):
        return formula, data

    from patsy import NAAction, dmatrix

    from ..core._factor_levels import fast_factor_levels
    from ..core._formula_order import formula_ordered
    from ..core.utils import (
        _coerce_string_extension_dtypes,
        evaluate_formula_expression,
        formula_eval_env,
        r_formula_idioms,
        raise_if_formula_names_missing,
    )

    generated = [
        t
        for t in exog_terms + inst_terms + endog_terms
        if t.replace(" ", "") not in controls
    ]
    frame = _coerce_string_extension_dtypes(
        data, r_formula_idioms(dep_term + " ~ " + (" + ".join(generated) or "1"))
    ).copy()
    # safe column name -> the name the formula engine gives the term, which
    # is the name the result reports (see ``_restore_term_names``)
    shown: Dict[str, str] = {}

    def single(term: str) -> str:
        """A transformed outcome or endogenous regressor, as one column."""
        if plain(term) or term in frame.columns:
            return term
        safe = _safe_term_name(term)
        frame[safe] = evaluate_formula_expression(term, frame)
        shown[safe] = _formula_term_name(term)
        return safe

    # ``np.log(wage) ~ ...`` and ``(np.log(wage) ~ z)``: one variable each.
    # A term that expands to several columns (an interaction, a factor)
    # would need instruments of its own for every column, and is refused.
    dep = single(dep_term)
    endog_terms = [single(t) for t in endog_terms]

    def expand(terms: List[str], regressors: bool = False) -> List[str]:
        keep = [t for t in terms if t.replace(" ", "") in controls]
        build = [t for t in terms if t.replace(" ", "") not in controls]
        if all(plain(t) for t in build):
            return keep + build
        # Without an intercept among the regressors (``- 1`` / ``0``) the
        # first factor keeps every level, as in sp.regress and Stata's
        # ``ibn.`` / R's ``factor(t) - 1``. The design used to be built
        # with an intercept that was then discarded, which dropped a level
        # as well: one regressor too few, a different fit.
        no_const = regressors and any(
            t.replace(" ", "") in ("-1", "0", "-0") for t in keep
        )
        rhs = ("0 + " if no_const else "1 + ") + r_formula_idioms(" + ".join(build))
        try:
            with fast_factor_levels():
                design = dmatrix(
                    rhs,
                    frame,
                    eval_env=formula_eval_env(),
                    return_type="dataframe",
                    NA_action=NAAction(on_NA="drop"),
                )
        except Exception as exc:
            raise_if_formula_names_missing(" + ".join(build), frame, exc)
            raise MethodIncompatibility(
                f"IV formula: could not build the term(s) {build!r}: {exc}",
                recovery_hint="Check the column names inside C(...) / I(...).",
                diagnostics={"formula": formula},
            ) from exc
        # written order, as sp.regress and Stata (patsy puts factors first)
        design = formula_ordered(design, rhs)
        names: List[str] = []
        for col in design.columns:
            if col == "Intercept":
                continue
            safe = _safe_term_name(str(col))
            # rows patsy dropped for a missing value stay missing here, and
            # are dropped with the rest of the estimation sample downstream
            frame[safe] = design[col].reindex(frame.index)
            if safe != str(col):
                shown[safe] = str(col)
            names.append(safe)
        return keep + names

    exog_names = expand(exog_terms, regressors=True)
    # An interaction among the instruments brings the main-effect dummies
    # with it; where those are exogenous regressors already they are the
    # same columns, not further instruments.
    inst_names = [n for n in expand(inst_terms) if n not in exog_names]
    new_rhs = " + ".join(
        exog_names + [f"({' + '.join(endog_terms)} ~ {' + '.join(inst_names)})"]
    )
    frame.attrs[_TERM_NAMES_ATTR] = shown
    return f"{dep.strip()} ~ {new_rhs}", frame


#: ``DataFrame.attrs`` key under which ``_materialise_formula_terms`` leaves
#: the map from its column names to the names the formula engine uses.
_TERM_NAMES_ATTR = "_statspai_formula_term_names"


def _formula_term_name(term: str) -> str:
    """``I(x**2)`` as the formula engine spells it, ``I(x ** 2)``."""
    from patsy import ModelDesc, PatsyError

    try:
        return str(ModelDesc.from_formula("~ 0 + " + term).rhs_termlist[0].name())
    except (PatsyError, SyntaxError, IndexError):
        # a term the formula engine cannot name keeps the text it was given
        return term.strip()


def _iv_report_order(
    exog_names: Sequence[str], endog_names: Sequence[str]
) -> List[int]:
    """Positions in ``[exog | endog]`` of Intercept, endogenous, exogenous."""
    n_ex = len(exog_names)
    const = [j for j, nm in enumerate(exog_names) if str(nm) in ("Intercept", "const")]
    rest = [j for j in range(n_ex) if j not in const]
    return const + list(range(n_ex, n_ex + len(endog_names))) + rest


def _restore_term_names(result: Any, shown: Optional[Dict[str, str]]) -> None:
    """Report formula terms under the names ``sp.regress`` gives them.

    The IV parser reads plain column names, so ``np.log(x)``, ``I(x**2)``
    and ``C(g)`` are estimated under the stand-in names ``np.log[x]``,
    ``I[x ** 2]`` and ``g[2]``. Those are an internal device: a table of an
    OLS and an IV fit of one model must put the same regressor on one row,
    and ``sp.test(result, "np.log(x) = 0")`` must find it. Every label the
    result carries is mapped back here; the arrays are untouched.
    """
    if not shown:
        return

    def name(value: Any) -> Any:
        return shown.get(value, value) if isinstance(value, str) else value

    def relabel(obj: Any) -> Any:
        if isinstance(obj, pd.Series):
            return obj.rename(index=name)
        if isinstance(obj, pd.DataFrame):
            return obj.rename(index=name, columns=name)
        if isinstance(obj, list):
            return [relabel(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(relabel(item) for item in obj)
        if isinstance(obj, dict):
            return {text(key): relabel(value) for key, value in obj.items()}
        return name(obj)

    def text(key: Any) -> Any:
        """A label that embeds a term name: ``First-stage F (np.log[x])``."""
        if not isinstance(key, str):
            return key
        if key in shown:
            return shown[key]
        for safe, real in shown.items():
            if f"({safe})" in key:
                key = key.replace(f"({safe})", f"({real})")
        return key

    for attr, value in list(vars(result).items()):
        if isinstance(value, (pd.Series, pd.DataFrame, list, tuple, dict)):
            try:
                setattr(result, attr, relabel(value))
            except AttributeError:  # a read-only view of another attribute
                continue


def _apply_crit_dist(
    result: EconometricResults, crit_dist: Optional[str], small: bool = True
) -> None:
    """Honour ``crit_dist=``: ``'t'`` or ``'normal'`` p-values and limits.

    ``'t'`` is what a ``small=True`` fit reports already (``t(G_min - 1)``
    when clustered, else ``t(N - K)``); ``'normal'`` keeps its standard
    errors and refers them to the normal distribution.
    """
    if crit_dist is None:
        return
    if crit_dist not in ("t", "normal"):
        raise MethodIncompatibility(
            f"iv: crit_dist must be 't' or 'normal', got {crit_dist!r}.",
            recovery_hint="'t' refers the statistics to t(G - 1) or t(N - K); "
            "'normal' to the normal distribution.",
        )
    if crit_dist == "t":
        if not small:
            raise MethodIncompatibility(
                "iv: small=False is normal inference; crit_dist='t' contradicts it.",
                recovery_hint="Drop small=False (ivreg2 ..., small), or crit_dist=.",
            )
        return
    result.data_info["inference"] = "z"
    result.data_info.pop("df_inference", None)
    result._compute_statistics()


def _apply_small(
    result: EconometricResults, small: bool, method: str, absorbed: bool
) -> None:
    """Honour ``small=``; ``True`` (the fitted convention) is a no-op."""
    if not isinstance(small, bool):
        raise MethodIncompatibility(f"small must be True or False, got {small!r}")
    if small:
        # recorded so that summary() can say which convention t / F follow
        if isinstance(getattr(result, "model_info", None), dict):
            result.model_info.setdefault("small", True)
        return
    if absorbed:
        raise MethodIncompatibility(
            "small=False is not defined with absorb= (ivreghdfe follows "
            "ivreg2's conventions).",
            recovery_hint="Drop small=False, or partial the effects out as dummies.",
        )
    _ivregress_large_sample(result, method)


def _ivregress_large_sample(result: EconometricResults, method: str) -> None:
    """Rescale a fitted IV result to ``ivregress`` without ``small``.

    Stata's ``ivregress`` reports large-sample statistics by default: the
    classical variance divides the residual sum of squares by ``N``,
    ``vce(robust)`` is HC0, ``vce(cluster)`` carries no finite-sample factor
    at all, and inference is z / chi2 (read off Stata 18: the clustered SE
    is the ``small`` one times ``sqrt((G-1)/G * (N-K)/(N-1))``). The
    ``small`` option restores the ``N - K`` divisor, the
    ``G/(G-1) * (N-1)/(N-K)`` cluster factor and t / F -- the convention
    ``sp.iv`` has always reported.
    """
    if method == "igmm":
        method = "gmm"
    if method not in ("2sls", "tsls", "iv", "liml", "fuller", "gmm"):
        raise MethodIncompatibility(
            "small=False reproduces ivregress / ivreg2 for 2SLS, LIML, Fuller and GMM; "
            f"got method={method!r}.",
            recovery_hint="Use small=True (the default) for other estimators.",
        )
    di, mi = result.data_info, result.model_info
    n = int(di["nobs"])
    df_resid = int(di["df_resid"])
    robust = str(mi.get("robust", "nonrobust")).lower()
    n_cl = mi.get("n_clusters")
    if isinstance(n_cl, list):
        # ivreg2 ..., cluster(a b) without small: no factor on the matrix;
        # with small it is the one of the smallest dimension
        n_cl = min(n_cl)
    if n_cl is not None:
        g = int(n_cl)
        factor = (df_resid / (n - 1)) * ((g - 1) / g)
    elif robust in ("nonrobust", "hc1", "hac") or method == "gmm":
        # ``_gmm_fit`` carries n / (n - k) under every unclustered weight
        # matrix, so ``ivregress gmm`` without ``small`` removes it; so does
        # the HAC variance (``ivregress ..., vce(hac ...)`` without small,
        # ``ivreg2 ..., robust bw()``).
        factor = df_resid / n
    elif robust == "hc0":
        factor = 1.0
    else:
        raise MethodIncompatibility(
            f"small=False matches ivregress, which has no {robust.upper()} "
            "variance; use robust='robust' (HC0 without small) or small=True.",
        )
    V = di.get("var_cov")
    if V is not None:
        di["var_cov"] = np.asarray(V) * factor
    result.std_errors = result.std_errors * float(np.sqrt(factor))
    di["inference"] = "z"
    di.pop("df_inference", None)
    mi["small"] = False
    if n_cl is None and (
        robust == "hc1" or (method == "gmm" and robust not in ("nonrobust", "hac"))
    ):
        mi["robust"] = "hc0"
    result._compute_statistics()


def _wants_frequency(weights: Any, weights_as: Any) -> bool:
    """True for ``weights=`` read as Stata ``[fw=]``."""
    return (
        weights is not None
        and weights_as is not None
        and str(weights_as).strip().lower() == "frequency"
    )


def _expand_frequency_rows(
    data: Any, weights: Any, cluster: Any, *, entry: str
) -> Tuple[pd.DataFrame, np.ndarray, Any]:
    """Repeat every row of ``data`` as often as its frequency weight says.

    Stata defines ``[fw=]`` as replication: every number ``ivregress ...
    [fw=w]`` reports (coefficients, ``N``, the degrees of freedom, the
    classical, robust and cluster variances, the first stage) is the one of
    the data with each row repeated ``w`` times. Returns the expanded
    frame, the source row (position in ``data``) of each expanded row and
    the cluster argument aligned with the expanded rows.
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{entry}: weights_as='frequency' needs (formula, data) with a "
            "DataFrame; it repeats the rows of data.",
            recovery_hint="Pass formula= and data=, or expand the arrays yourself.",
            diagnostics={"data_type": type(data).__name__},
        )
    if isinstance(weights, str):
        if weights not in data.columns:
            raise ColumnNotFound.from_missing(
                {"weights": weights},
                list(data.columns),
                message=f"weights='{weights}' is not a column in the data.",
            )
        raw = data[weights].to_numpy()
    else:
        raw = np.asarray(weights).ravel()
    try:
        w = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{entry}: frequency weights must be numeric.",
            recovery_hint="Pass a column of non-negative whole numbers.",
        ) from exc
    if w.shape[0] != len(data):
        raise MethodIncompatibility(
            f"{entry}: frequency weights have {w.shape[0]} entries and data has "
            f"{len(data)} rows.",
            recovery_hint="Pass one weight per row of data, or a column name.",
            diagnostics={"n_weights": int(w.shape[0]), "n_rows": int(len(data))},
        )
    if not np.isfinite(w).all():
        raise DataInsufficient(
            f"{entry}: frequency weights contain NaN or infinite values.",
            recovery_hint="Drop or impute the rows with a missing weight.",
            diagnostics={"n_bad": int((~np.isfinite(w)).sum())},
        )
    bad = (w < 0) | (w != np.round(w))
    if bad.any():
        raise MethodIncompatibility(
            f"{entry}: frequency weights (weights_as='frequency', Stata [fw=]) "
            "must be non-negative whole numbers, the number of identical "
            f"observations a row stands for; {int(bad.sum())} value(s) are "
            "negative or fractional.",
            recovery_hint="Use weights_as='analytic' for precision weights or "
            "weights_as='sampling' for sampling weights.",
            diagnostics={"n_bad": int(bad.sum())},
        )
    if not (w > 0).any():
        raise DataInsufficient(
            f"{entry}: every frequency weight is zero, so the sample is empty.",
            recovery_hint="Pass a weight column with positive counts.",
        )
    counts = w.astype(np.int64)
    n_obs = int(counts.sum())
    if n_obs * max(data.shape[1], 1) > 200_000_000:
        raise MethodIncompatibility(
            f"{entry}: the frequency weights sum to {n_obs:,} observations; "
            f"with {data.shape[1]} columns the expanded data is too large to "
            "hold in memory.",
            recovery_hint="Pass only the columns the model uses (data[[...]]).",
            diagnostics={"n_obs": n_obs, "n_columns": int(data.shape[1])},
        )
    source = np.repeat(np.arange(len(data)), counts)
    expanded = data.iloc[source].reset_index(drop=True)
    if cluster is not None and not isinstance(cluster, str):
        if isinstance(cluster, (list, tuple)) and all(
            isinstance(c, str) for c in cluster
        ):
            pass
        else:
            frame = _as_cluster_frame(cluster)
            if len(frame) != len(data):
                raise MethodIncompatibility(
                    f"{entry}: with frequency weights an array cluster= needs "
                    "one entry per row of data.",
                    recovery_hint="Pass the cluster as a column name.",
                    diagnostics={
                        "n_cluster": int(len(frame)),
                        "n_rows": int(len(data)),
                    },
                )
            cluster = frame.iloc[source].reset_index(drop=True)
            if cluster.shape[1] == 1:
                cluster = cluster.iloc[:, 0]
    return expanded, source, cluster


def _tag_frequency_result(
    result: Any,
    data: pd.DataFrame,
    weights: Any,
    source: np.ndarray,
    *,
    function: str,
    params: Dict[str, Any],
) -> Any:
    """Record on a fit of the expanded rows that it is a ``[fw=]`` fit."""
    mi = dict(result.model_info)
    mi["weights_as"] = "frequency"
    mi["weight_type"] = "fweight"
    mi["weighted"] = True
    mi["weights"] = weights if isinstance(weights, str) else "array"
    used = result.data_info.get("sample_index")
    rows = source if used is None else source[np.asarray(used, dtype=np.int64)]
    # nobs is the sum of the frequencies (Stata e(N)); n_rows the rows of
    # ``data`` behind them
    mi["n_rows"] = int(np.unique(rows).size)
    result.model_info = mi
    result.data_info["frequency_source_index"] = data.index[rows]
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function=function,
        params={
            **params,
            "weights": weights if isinstance(weights, str) else "<array>",
            "weights_as": "frequency",
        },
        data=data,
        overwrite=True,
    )
    return result


def iv(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    method: str = "2sls",
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    fuller_alpha: float = 1.0,
    absorb: Optional[Union[str, List[str]]] = None,
    small: bool = True,
    _model_sink: Optional[List[Any]] = None,
    weights: Any = None,
    weights_as: Optional[str] = None,
    **kwargs: Any,
) -> EconometricResults:
    """
    Unified instrumental variables estimation.

    Supports multiple methods through the ``method`` parameter:

    - ``'2sls'`` — Two-Stage Least Squares (default).
    - ``'liml'`` — Limited Information Maximum Likelihood. Better finite-
      sample properties under weak instruments; approximately median-unbiased.
    - ``'fuller'`` — Fuller (1977) modified LIML with finite-sample bias
      correction. ``fuller_alpha=1`` removes first-order bias; ``fuller_alpha=4``
      minimises MSE under normality.
    - ``'gmm'``  — Efficient two-step GMM. More efficient than 2SLS under
      heteroskedasticity when over-identified.
    - ``'igmm'`` — Iterated GMM: the weight matrix is rebuilt from the
      residuals of the step before until the coefficients settle (Stata
      ``ivregress gmm ..., igmm``).
    - ``'jive'`` — Jackknife IV (Angrist, Imbens & Krueger 1999). Reduces
      many-instrument bias by using leave-one-out first-stage fitted
      values as the instruments (JIVE1, ``(Xh'X)^-1 Xh'y``).

    For DeepIV (neural network IV) use ``sp.deepiv()``.
    For Bartik shift-share IV use ``sp.bartik()``.

    Parameters
    ----------
    formula : str
        IV formula: ``"y ~ (endog ~ z1 + z2) + exog1 + exog2"``

        - Variables in parentheses before ``~``: endogenous regressors
        - Variables in parentheses after ``~``: excluded instruments
        - Variables outside parentheses: exogenous controls

        The two-part formula of R's ``AER::ivreg`` is read as well:
        ``"y ~ exog + endog | exog + z1 + z2"`` lists the regressors before
        the bar and every instrument after it, so a regressor missing from
        the second list is endogenous. Fixed effects go in ``absorb=``, not
        after a bar.
    data : pd.DataFrame
        Data containing all variables.
    method : str, default '2sls'
        Estimation method: '2sls', 'liml', 'fuller', 'gmm', 'igmm', 'jive'.
    robust : str, default 'nonrobust'
        Standard-error type ('nonrobust', 'hc0', 'hc1', 'hc2', 'hc3',
        'hac'). ``'hac'`` (also ``vce='hac'``) needs ``hac_lags=`` (int
        >= 1) and takes ``hac_kernel=`` ({'bartlett', 'parzen',
        'quadraticspectral'}, default 'bartlett'): the heteroskedasticity-
        and autocorrelation-consistent variance of Stata ``ivregress ...,
        vce(hac kernel #)`` with ``# = hac_lags`` (``small=False``; the
        default ``small=True`` adds ``ivregress``'s ``N / (N - K)``).
        ``small=False`` is also ``ivreg2 ..., robust bw(hac_lags + 1)``:
        the Bartlett weights are ``1 - j / (hac_lags + 1)``. The first-stage
        F and Hansen's J then use the same HAC estimator, as ``estat
        firststage`` and ``ivreg2`` do. 2SLS, LIML and Fuller (GMM: it
        selects ``wmatrix='hac'``, as ``ivreg2 gmm2s robust bw()``); not
        with ``cluster=``, ``absorb=`` or weights. The autocovariances run
        over the rows in their order in the estimation sample: sort the
        data by time and make sure no period is missing (Stata's ``tsset``
        is not consulted).
    cluster : str or list of str, optional
        Variable name(s) for clustered standard errors. Several names —
        ``["county", "ym"]`` or the fixest spelling ``"county + ym"`` —
        select multiway clustering (Cameron, Gelbach & Miller 2011), with
        ``ivreg2``'s single ``G_min`` finite-sample factor and a PSD
        projection (``psd_correct=False`` leaves the projection out, as
        ``ivreg2`` does).
    fuller_alpha : float, default 1.0
        Fuller modification constant (only used when ``method='fuller'``).
    absorb : str or list of str, optional
        Column name(s) of high-dimensional fixed effects to **partial out**
        before fitting (e.g. ``absorb="firm"`` or
        ``absorb=["firm", "year"]``). Routes ``y``, exogenous controls,
        endogenous regressors, and instruments through
        :func:`sp.fast.demean` (Rust HDFE backend) and drops singletons,
        then runs the requested estimator in residualised space. The
        intercept is dropped because the absorbed FEs span the constant.
        Works for every ``method`` (2SLS / LIML / Fuller / GMM / JIVE),
        matching ``ivreghdfe``. The residual DOF charge follows
        ``reghdfe``: ``sum(G_k - 1)`` over fixed effects *not* nested
        within a clustering dimension, plus one for the absorbed
        constant. With ``weights=`` the group means are the weighted ones,
        so 2SLS and LIML equal the weighted regression on the dummies
        (``ivreghdfe ... [aw=w]``). Fuller, GMM and JIVE use the number of
        moments or the leverage of the absorbed model, as ``ivreghdfe``
        does, and differ from a fit with the dummies spelled out.
    small : bool, default True
        Small-sample statistics, as Stata's ``ivregress ..., small``: the
        classical variance divides by ``N - K``, ``robust`` is HC1, a
        cluster variance carries ``G/(G-1) * (N-1)/(N-K)``, and inference
        is t / F. ``small=False`` gives ``ivregress``'s default
        large-sample statistics instead: ``N`` divisor, HC0, no cluster
        factor, and z / chi2 (2SLS, LIML and GMM, one-way clustering, no
        ``absorb``).

        For ``method='gmm'`` the options map onto ``ivregress gmm`` as
        follows, each checked on the Card data to 2e-10
        (``tests/reference_parity/test_iv_gmm_stata_parity.py``):
        ``robust='hc1', small=False`` is ``ivregress gmm`` at its default
        ``wmatrix(robust)``; ``robust='hc1'`` is the same with ``small``;
        ``cluster=`` with and without ``small=False`` is
        ``wmatrix(cluster ...)``; ``gmm_vcov='efficient'`` is
        ``wmatrix(unadjusted) small`` (``wmatrix(unadjusted)`` with
        ``small=False``); and the default (``robust='nonrobust'``) is
        ``wmatrix(unadjusted) vce(robust) small``, a sandwich around the
        homoskedastic weight matrix (``small=False`` drops the
        ``N / (N - K)``). Note that ``robust=`` picks the GMM *weight
        matrix*; the variance is ``gmm_vcov``, so the default reports a
        heteroskedasticity-robust sandwich, not the classical variance
        Stata prints for ``wmatrix(unadjusted)`` alone.

        ``small=True`` stays the default on purpose: R ``AER::ivreg``,
        ``fixest``, ``ivreg2, small`` and ``sp.ivreg`` report small-sample
        statistics too; only ``ivregress`` defaults to large-sample ones.
        ``result.inference_rule()`` and ``summary()`` state which applies.
    weights : str or array-like, optional
        Regression weights: a column name or one value per row (rows
        with a missing or zero weight are dropped with a warning). On their own they are analytic weights (Stata ``[aw=]``),
        as in ``sp.regress``.
    weights_as : {'analytic', 'frequency', 'sampling'}, optional
        What ``weights`` are. ``'sampling'`` (Stata ``[pw=]``) gives the
        same coefficients with the heteroskedasticity-robust variance
        unless ``cluster=`` or another variance is asked for.
        ``'frequency'`` (Stata ``[fw=]``) reads each weight as the number
        of identical observations the row stands for: the fit is the one
        of the data with every row repeated ``w`` times, so ``nobs`` is
        ``sum(w)`` and the classical, robust and cluster variances and the
        degrees of freedom are those of ``ivregress ... [fw=w]``. The
        weights must be non-negative whole numbers, given as a column name
        or one value per row of ``data``; ``model_info['n_rows']`` counts
        the rows of ``data`` behind the fit. Not combined with
        ``wmatrix='hac'``.
    **kwargs
        Estimator-specific options forwarded to the underlying fitter.
        The one most users reach for is ``gmm_vcov``
        ({'sandwich', 'efficient'}, default ``'sandwich'``) — the variance
        formula for ``method='gmm'``. ``'sandwich'`` re-estimates the moment
        variance at the final residuals and stays valid when the weight
        matrix is not the efficient one; ``'efficient'`` reports the
        textbook efficient-GMM variance ``q (X'W S^-1 W'X)^-1``, which is
        what ``ivreg2 gmm2s`` prints.

        ``wmatrix`` ({'robust', 'unadjusted', 'cluster'}) is the GMM weight
        matrix, as ``ivregress gmm``'s ``wmatrix()``; ``cluster=`` then sets
        the variance on its own (``wmatrix='robust', cluster='g'`` is
        ``wmatrix(robust) vce(cluster g)``). Left out, the weight matrix
        follows the variance options: clustered with ``cluster=``, robust
        otherwise. ``wmatrix='unadjusted'`` is the homoskedastic one, which
        makes the
        estimate 2SLS. Since 1.42 the default without a robust ``robust=``
        or ``cluster=`` is ``'robust'``, Stata's and linearmodels' (before,
        an over-identified call got ``'unadjusted'``, the 2SLS estimate).

        ``wmatrix='hac'`` with ``hac_lags`` (int >= 1) and ``hac_kernel``
        ({'bartlett', 'parzen', 'quadraticspectral'}, default
        ``'bartlett'``) is ``ivregress gmm ..., wmatrix(hac kernel #)``
        with ``# = hac_lags``: the kernel argument is
        ``j / (hac_lags + 1)``, so Bartlett is Newey-West with
        ``hac_lags`` lags (the ``hac_bandwidth = lags + 1`` of
        ``sp.gmm``). The default ``gmm_vcov='sandwich'`` then uses the
        same HAC estimator at the final residuals, which is Stata's
        default ``vce()`` after ``wmatrix(hac ...)``; with ``small=False``
        the numbers are Stata's, with the default ``small=True`` those of
        the same command with ``small``. The autocovariances run over the
        rows in their order in the estimation sample: sort the data by
        time and make sure no period is missing (Stata's ``tsset`` is not
        consulted). ``cluster=`` is refused with ``wmatrix='hac'``.

        ``psd_correct`` (bool, default True) applies to multiway
        clustering. The inclusion-exclusion matrix can have negative
        eigenvalues; ``True`` sets them to zero (Cameron, Gelbach and
        Miller 2011; fixest and reghdfe do the same), ``False`` reports the
        raw matrix, as ``ivreg2 ..., cluster(a b)``. A negative variance is
        then a missing standard error. The two are identical when the
        matrix is positive semi-definite.

        ``crit_dist`` ({'t', 'normal'}, optional) is the reference
        distribution of the p-values and limits. Default: Student t under
        ``small=True`` (``t(G - 1)`` when clustered, with the smallest
        ``G`` under multiway clustering), the normal under
        ``small=False``. ``'normal'`` keeps the small-sample standard
        errors and uses the normal.

        Two-way clustering, by program (``sp.iv`` / ``sp.ivreg`` give the
        same numbers under the same arguments):

        - ``ivreg2, cluster(a b) small`` and ``ivreghdfe, cluster(a b)``
          (with ``absorb=``): ``psd_correct=False, crit_dist='t'``;
        - ``ivreg2, cluster(a b)``: ``psd_correct=False, small=False``;
        - R ``fixest``, ``cluster = ~a + b``: ``psd_correct=True,
          crit_dist='t'``, the default of both functions (through 1.63
          ``sp.ivreg`` had ``psd_correct=False``).

        Under ``method='gmm'`` the inclusion-exclusion matrix of the
        moments is both the weight matrix and the middle of the variance,
        as in ``ivreg2, gmm2s cluster(a b)``. One that is not positive
        definite cannot weight the moments and is refused, as there;
        ``wmatrix='robust'`` keeps the multiway variance.

        ``gmm_tol`` (float, default 1e-10) and ``gmm_max_iter`` (int,
        default 300) are the stopping rule of ``method='igmm'``: the
        largest change of the coefficients between two steps, measured in
        standard errors. Stata stops earlier by default; ``ivregress gmm
        ..., igmm eps(1e-13) weps(1e-13)`` reaches the same fixed point.
        ``model_info['gmm_steps']`` counts the GMM steps taken.

    Returns
    -------
    EconometricResults
        Fitted model results with integrated IV diagnostics:

        - First-stage F-statistics and partial R²
        - Sargan/Hansen J overidentification test (when over-identified)
        - Durbin-Wu-Hausman endogeneity test
        - Weak instrument warnings

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> df = pd.DataFrame(rng.normal(size=(n, 5)),
    ...                   columns=["z1", "z2", "z3", "z4", "z5"])
    >>> df["parent_edu"] = rng.normal(12, 2, n)
    >>> df["distance"] = rng.exponential(10, n)
    >>> df["experience"] = rng.normal(10, 4, n)
    >>> u = rng.normal(size=n)                      # unobserved ability
    >>> df["education"] = (4 + 0.5 * df["parent_edu"] - 0.1 * df["distance"]
    ...                    + 0.3 * df[["z1", "z2", "z3", "z4", "z5"]].sum(axis=1)
    ...                    + 0.8 * u + rng.normal(size=n))
    >>> df["wage"] = 1 + 0.1 * df["education"] + 0.05 * df["experience"] + u

    >>> # Standard 2SLS
    >>> result = sp.iv("wage ~ (education ~ parent_edu + distance) + experience",
    ...               data=df)
    >>> list(result.params.index)
    ['Intercept', 'education', 'experience']
    >>> text = result.summary()

    >>> # LIML (better with weak instruments)
    >>> result = sp.iv("wage ~ (education ~ parent_edu + distance) + experience",
    ...               data=df, method='liml')

    >>> # Fuller with bias correction
    >>> result = sp.iv("wage ~ (education ~ parent_edu) + experience",
    ...               data=df, method='fuller', fuller_alpha=1)

    >>> # Efficient GMM with robust SEs
    >>> result = sp.iv("wage ~ (education ~ parent_edu + distance) + experience",
    ...               data=df, method='gmm', robust='hc1')

    >>> # Iterated GMM: the weight matrix is updated to a fixed point
    >>> result = sp.iv("wage ~ (education ~ parent_edu + distance) + experience",
    ...               data=df, method='igmm', robust='hc1')
    >>> result.model_info["gmm_converged"]
    True

    >>> # JIVE (many instruments)
    >>> result = sp.iv("wage ~ (education ~ z1 + z2 + z3 + z4 + z5) + experience",
    ...               data=df, method='jive')

    Notes
    -----
    **Which method to choose?**

    - Start with ``'2sls'``. If first-stage F < 10, switch to ``'liml'``
      or ``'fuller'``.
    - If you have many instruments (m >> k₂) and worry about bias, use
      ``'jive'`` or ``'liml'``.
    - If over-identified and you suspect heteroskedasticity, use ``'gmm'``
      for efficiency.
    - For nonparametric / ML-based IV, see ``sp.deepiv()``.

    **Diagnostics included automatically:**

    - First-stage F < 10 triggers a weak-instrument warning.
    - Sargan test (2SLS/LIML/Fuller/JIVE) or Hansen J (GMM) for
      overidentification.
    - Durbin-Wu-Hausman test for endogeneity.

    References
    ----------
    - Wooldridge (2010), Ch. 5-8.
    - Stock & Yogo (2005), for weak-instrument critical values.
    - Fuller (1977), for the finite-sample correction.
    - Hansen (1982), for GMM.
    - Angrist, Imbens & Krueger (1999), for JIVE.
    """
    if weights is not None:
        kwargs["weights"] = weights
    if weights_as is not None:
        kwargs["weights_as"] = weights_as
    crit_dist = kwargs.pop("crit_dist", None)
    absorb_terms = _normalise_absorb(absorb)
    if absorb_terms:
        if formula is None or data is None:
            raise MethodIncompatibility(
                "absorb= requires (formula, data) — matrix mode is not "
                "supported. Build the formula and pass the DataFrame.",
                recovery_hint=("Use formula/data mode when requesting absorbed IV."),
                diagnostics={
                    "has_formula": formula is not None,
                    "has_data": data is not None,
                },
            )
        _result, model, _pre = _iv_absorb_run(
            formula=formula,
            data=data,
            absorb_terms=absorb_terms,
            method=method,
            robust=robust,
            cluster=cluster,
            fuller_alpha=fuller_alpha,
            **kwargs,
        )
    else:
        model = IVRegression(
            formula=formula,
            data=data,
            method=method,
            fuller_alpha=fuller_alpha,
        )
        _result = model.fit(robust=robust, cluster=cluster, **kwargs)
    if _model_sink is not None:
        _model_sink.append(model)
    _apply_small(_result, small, str(method).lower(), bool(absorb_terms))
    _apply_crit_dist(_result, crit_dist, small)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.iv",
            params={
                "formula": formula,
                "method": method,
                "robust": robust,
                "cluster": cluster,
                "fuller_alpha": fuller_alpha,
                "absorb": list(absorb_terms) if absorb_terms else None,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in ("weights", "se_type", "vcov")
                },
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover — provenance must never break fit
        pass
    return _result


# ====================================================================== #
#  Legacy alias (backward compatibility)
# ====================================================================== #


def _replace_vcov(result: EconometricResults, out: Dict[str, Any]) -> pd.Series:
    """Put the covariance ``out`` of a refit helper in ``result``.

    Joint tests and ``lincom`` read ``data_info['var_cov']``. Through 1.61
    only the standard errors were replaced, so after CR2 / CR3 and Conley
    they used the covariance of the first fit. Returns the standard errors
    in the order of ``result.params``.
    """
    names = list(result.params.index)
    at = [list(out["var_names"]).index(name) for name in names]
    vcov = np.asarray(out["vcov"], dtype=float)[np.ix_(at, at)]
    se = out["std_errors"].reindex(names)
    result.std_errors = se
    result.data_info = dict(result.data_info, var_cov=vcov)
    return cast(pd.Series, se)


#: vce sentinels (case-insensitive) selecting the IV wild cluster bootstrap.
_IV_WILD_VCOV = frozenset({"wild", "wildbootstrap", "wild_cluster", "wre", "boottest"})

#: Standard-error kinds sp.ivreg accepts (listed when a spelling is unknown).
_IVREG_SE_KINDS = (
    "nonrobust",
    "robust",
    "hac",
    "hc0",
    "hc1",
    "hc2",
    "hc3",
    "cluster",
    "cr2",
    "cr3",
    "jackknife",
    "wild",
    "conley",
)


def _attach_weak_id(models: List[Any], result: Any, enabled: bool) -> None:
    """Attach the weak-identification statistics ``sp.iv`` reports.

    Kleibergen-Paap rk LM and Wald F, the Sanderson-Windmeijer F with
    several endogenous regressors, and the Montiel Olea-Pflueger effective
    F with one. They follow the variance of the fit and are read from the
    model that produced ``result``; nothing in the fit changes.
    """
    if not enabled or not models:
        return
    from ..iv import _attach_augmented_diagnostics

    _attach_augmented_diagnostics(models[0], result)


@records_call("ivreg")
@checks_input("ivreg", outcome=("formula",))
@markout_clusters
def ivreg(
    formula: str,
    data: pd.DataFrame,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    *,
    vce: Optional[str] = None,
    vcov: Optional[Any] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    missing: MissingPolicy = "drop",
    augmented_diagnostics: bool = True,
    small: bool = True,
    **kwargs: Any,
) -> EconometricResults:
    """
    Instrumental variables regression (2SLS).

    ``sp.ivreg`` is the Stata-style name for 2SLS and is fully supported.
    It returns the same fit as ``sp.iv(formula, data, method='2sls')``;
    use ``sp.iv`` when you want to switch to LIML, GMM or another
    estimator through ``method=``.

    Parameters
    ----------
    formula : str
        IV formula: ``"y ~ (endog ~ z1 + z2) + exog1 + exog2"``, or the
        two-part form of R's ``AER::ivreg``,
        ``"y ~ exog1 + endog | exog1 + z1 + z2"``.
    data : pd.DataFrame
    robust : str, default 'nonrobust'
        Standard-error type; ``vce=`` is the canonical spelling of the same
        option. ``'nonrobust'``, ``'robust'`` (HC1), ``'hc0'`` -
        ``'hc3'``, ``'hac'`` (with ``hac_lags=`` and optionally
        ``hac_kernel=``) and ``'cluster'`` (with ``cluster=``) as in
        :func:`statspai.iv`; and, for 2SLS only:

        - ``'cr2'`` / ``'cr3'`` (``'jackknife'`` is ``'cr3'``), with
          ``cluster=``: the bias-reduced cluster variances of R
          ``clubSandwich`` (Bell-McCaffrey CR2, jackknife CR3), with
          t(G - 1) inference;
        - ``'wild'`` (also ``'wre'`` / ``'boottest'``), with ``cluster=``:
          the WRE wild cluster bootstrap described under ``vce``;
        - ``'conley'``, with ``conley_lat=`` / ``conley_lon=`` /
          ``conley_cutoff=``: Conley spatial HAC.
    cluster : str, optional
    vce : str, optional
        Set ``vce="wild"`` (with ``cluster=``) to run the WRE wild cluster
        bootstrap (Davidson-MacKinnon 2010) on the endogenous coefficient —
        pinned to Stata ``boottest`` after ``ivreg2``. Otherwise ``vce`` is the
        canonical alias for ``robust`` and takes the values listed there.
    wild_reps, wild_weight_type, seed
        Controls for the ``vce="wild"`` path.
    conley_lat, conley_lon : str, optional
        With ``vce="conley"`` (2SLS only): the latitude and longitude
        columns, in degrees. Required for that ``vce``.
    conley_cutoff : float, optional
        With ``vce="conley"``: the distance cutoff in km for the Conley
        spatial HAC standard errors (uniform kernel, Stata ``acreg``
        compatible). Required for that ``vce``.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    augmented_diagnostics : bool, default True
        Attach the weak-identification statistics that ``sp.iv`` reports
        to ``result.diagnostics``. These are the Kleibergen-Paap rk LM
        and Wald F (``ivreg2``'s ``idstat`` and ``widstat`` / ``rkf``),
        the Sanderson-Windmeijer F with several endogenous regressors,
        and the Montiel Olea-Pflueger effective F with one
        (``weakivtest``). They follow the variance of the fit.
        Coefficients and standard errors are the same either way.
    small : bool, default True
        Small-sample statistics, as Stata's ``ivregress ..., small``: the
        classical variance divides by ``N - K``, ``robust`` is HC1, a
        cluster variance carries ``G/(G-1) * (N-1)/(N-K)``, and inference
        is t / F. Stata's ``ivregress 2sls`` default has no ``small``; to
        match it pass ``small=False`` (``N`` divisor, HC0, no cluster
        factor, z / chi2).
    **kwargs
        Passed to :func:`statspai.iv` (``weights=``, ``absorb=``,
        ``method=`` ...). With two cluster variables the defaults are those
        of ``sp.iv`` and R ``fixest``: negative eigenvalues of the
        inclusion-exclusion matrix are set to zero, and p-values and limits
        use ``t(G_min - 1)``. ``psd_correct=False`` reports the raw matrix,
        as Stata ``ivreg2, cluster(a b) small`` does and as this function
        did through 1.63; with ``small=False`` it is ``ivreg2`` without
        ``small``.

    Returns
    -------
    EconometricResults

    References
    ----------
    Angrist, J. D., Imbens, G. W. and Rubin, D. B. (1996). Identification
    of Causal Effects Using Instrumental Variables. *Journal of the
    American Statistical Association*. doi:10.1080/01621459.1996.10476902
    [@angrist1996identification]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 500
    >>> z = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> x = 0.8 * z + u + rng.normal(size=n)        # endogenous regressor
    >>> y = 1.5 * x + 2.0 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'x': x, 'z': z})
    >>> result = sp.ivreg("y ~ (x ~ z)", data=df)
    >>> bool(abs(result.params['x'] - 1.5) < 0.2)  # 2SLS recovers the true effect
    True

    >>> # The same fit through the IV dispatcher:
    >>> result = sp.iv("y ~ (x ~ z)", data=df, method='2sls')
    """
    # --- vcov= (pyfixest spelling) -> native robust=/cluster=/vce= ---
    # Accepted as a canonical cross-estimator alias; previously it fell
    # through **kwargs and was dropped, silently returning default SEs.
    if vcov is not None:
        from ..core._vcov_spec import normalize_vcov

        _robust, _cluster, _vce = normalize_vcov(
            vcov=vcov,
            robust=robust,
            cluster=cluster,
            vce=vce,
            function="ivreg",
        )
        cluster = _cluster
        if _vce is not None:
            vce = _vce
        else:
            robust = _robust if _robust is not None else "nonrobust"

    if _wants_frequency(kwargs.get("weights"), kwargs.get("weights_as")):
        # Stata [fw=]: every variance below (wild, CR2 / CR3, Conley,
        # two-way) is the one of the expanded rows, so expand and refit.
        fw = kwargs.pop("weights")
        kwargs.pop("weights_as")
        expanded, source, cl = _expand_frequency_rows(data, fw, cluster, entry="ivreg")
        res = ivreg(
            formula,
            expanded,
            robust,
            cl,
            vce=vce,
            wild_reps=wild_reps,
            wild_weight_type=wild_weight_type,
            seed=seed,
            conley_lat=conley_lat,
            conley_lon=conley_lon,
            conley_cutoff=conley_cutoff,
            missing=missing,
            augmented_diagnostics=augmented_diagnostics,
            small=small,
            **kwargs,
        )
        tagged: EconometricResults = _tag_frequency_result(
            res,
            data,
            fw,
            source,
            function="sp.ivreg",
            params={
                "formula": formula,
                "robust": robust,
                "vce": vce,
                "cluster": cluster if isinstance(cluster, (str, list)) else None,
            },
        )
        return tagged

    # Resolve the canonical `vce` alias; intercept the wild sentinel.
    se_kw = vce if vce is not None else robust
    # The fitted model, kept for the weak-identification statistics.
    _models: List[Any] = []
    _special_se = isinstance(se_kw, str) and se_kw.strip().lower() in (
        "wild",
        "cr2",
        "cr3",
        "conley",
        "jackknife",
    )
    if _special_se and "crit_dist" in kwargs:
        raise MethodIncompatibility(
            f"ivreg: crit_dist= is not available with vce={se_kw!r}, which "
            "brings its own reference distribution.",
            recovery_hint="Drop crit_dist=, or use robust= / cluster=.",
        )
    if small is not True and _special_se:
        raise MethodIncompatibility(
            "ivreg: small=False is defined for the conventional, robust and "
            "clustered variances (ivregress, ivreg2).",
            recovery_hint="Drop small=False for this standard-error choice.",
        )

    def _two_sls_only(what: str) -> None:
        # The wild / CR2 / CR3 / Conley / two-way variances below are
        # derived for 2SLS; ``method=`` used to be forwarded next to the
        # hard-coded method="2sls" and died with a duplicate-keyword
        # TypeError.
        chosen = str(kwargs.pop("method", "2sls")).lower()
        if chosen != "2sls":
            raise MethodIncompatibility(
                f"ivreg: {what} is implemented for 2SLS only; got "
                f"method={chosen!r}.",
                recovery_hint=(
                    "Drop method= (2SLS), or use sp.iv(method=..., "
                    "cluster=...) for the CR1 cluster variance of "
                    "LIML / Fuller / GMM / JIVE."
                ),
                diagnostics={"method": chosen},
            )

    if isinstance(se_kw, str) and se_kw.lower() in _IV_WILD_VCOV:
        if cluster is None:
            raise MethodIncompatibility(
                "ivreg(vce='wild') requires cluster=... — the wild *cluster* "
                "bootstrap resamples residuals within clusters."
            )
        _two_sls_only("vce='wild'")
        base = iv(
            _model_sink=_models,
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=cluster,
            method="2sls",
            **kwargs,
        )
        from statspai.inference.iv_wild import iv_wild_bootstrap

        endog_name = base.data_info["iv"]["endog_names"][0]
        out = iv_wild_bootstrap(
            base,
            data,
            cluster=cluster,
            variable=endog_name,
            n_boot=wild_reps,
            weight_type=wild_weight_type,
            seed=seed,
        )
        # Attach the WRE inference to the endogenous coefficient; exogenous
        # coefficients retain their 2SLS cluster-robust inference.
        base.std_errors[endog_name] = out["se_cluster"]
        # ``pvalues`` may be a plain ndarray on the IV result — rebuild as a
        # name-indexed Series so the endogenous entry can be overridden while
        # the exogenous 2SLS p-values are preserved.
        old_p = np.asarray(
            getattr(base, "pvalues", np.full(len(base.params), np.nan)), dtype=float
        ).ravel()
        if old_p.shape[0] == len(base.params):
            pvals = pd.Series(old_p, index=base.params.index)
        else:
            pvals = pd.Series(np.nan, index=base.params.index, dtype=float)
        pvals[endog_name] = out["p_boot"]
        base.pvalues = pvals
        base.conf_int_lower = pd.Series(np.nan, index=base.params.index, dtype=float)
        base.conf_int_upper = pd.Series(np.nan, index=base.params.index, dtype=float)
        base.conf_int_lower[endog_name], base.conf_int_upper[endog_name] = out[
            "ci_boot"
        ]
        base.model_info = dict(base.model_info)
        # The other coefficients keep the t(G - 1) p-values of the clustered
        # fit, so conf_int() / tidy() keep its critical values as well
        # (through 1.61 their limits were normal next to t p-values).
        base.data_info = dict(
            base.data_info,
            stored_ci={
                "alpha": 0.05,
                "method": "WRE wild cluster bootstrap confidence set",
                "coefficients": [str(endog_name)],
            },
        )
        base.model_info["vcov_type"] = (
            "WRE wild cluster bootstrap (Davidson-MacKinnon 2010, "
            f"{wild_reps} reps, {wild_weight_type}; endogenous coefficient)"
        )
        base.model_info["wild_endogenous"] = endog_name
        base.model_info["wild_ci_set"] = out["ci_set"]
        if out["ci_disjoint"]:
            warnings.warn(
                f"ivreg(vce='wild'): the WRE confidence set for {endog_name} "
                f"is a union of {len(out['ci_set'])} disjoint intervals "
                f"{out['ci_set']}; conf_int() reports the one that contains "
                "the estimate. Weak instruments make the set disjoint.",
                UserWarning,
                stacklevel=2,
            )
        base.model_info["n_boot"] = wild_reps
        base.model_info["cluster"] = cluster
        _attach_weak_id(_models, base, augmented_diagnostics)
        return base

    # Bias-reduced cluster SEs: ``vce="CR2"`` (Bell-McCaffrey) / ``vce="CR3"``
    # (jackknife-type), matching R clubSandwich for 2SLS.
    if isinstance(se_kw, str) and se_kw.lower() in ("cr2", "cr3", "jackknife"):
        if cluster is None:
            raise MethodIncompatibility(
                f"ivreg(vce={se_kw!r}) requires cluster=... (a cluster-robust "
                "small-sample correction)."
            )
        _two_sls_only(f"vce={se_kw!r}")
        kind = "CR3" if se_kw.lower() in ("cr3", "jackknife") else "CR2"
        base = iv(
            _model_sink=_models,
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=cluster,
            method="2sls",
            **kwargs,
        )
        from statspai.inference.iv_wild import iv_cr_vcov

        cr = iv_cr_vcov(base, data, cluster, kind=kind)
        se = _replace_vcov(base, cr)
        # t(G - 1), the reference the one-way cluster variance of this
        # function already uses (ivregress, small); normal through 1.36.0.
        from statspai.inference.jackknife import set_cluster_t_inference

        _n_cl = base.model_info.get("n_clusters") or data[cluster].nunique()
        set_cluster_t_inference(base, se, int(_n_cl))
        base.model_info = dict(base.model_info)
        base.model_info["vcov_type"] = (
            f"{kind} cluster-robust (clubSandwich, Pustejovsky-Tipton 2018)"
        )
        base.model_info["cluster"] = cluster
        _attach_weak_id(_models, base, augmented_diagnostics)
        return base

    # Conley spatial HAC: ``vce="conley"`` with coordinates + a distance cutoff.
    if isinstance(se_kw, str) and se_kw.lower() == "conley":
        if conley_lat is None or conley_lon is None or conley_cutoff is None:
            raise MethodIncompatibility(
                "ivreg(vce='conley') requires conley_lat=, conley_lon=, and "
                "conley_cutoff= (planar distance cutoff in km)."
            )
        _two_sls_only("vce='conley'")
        base = iv(
            _model_sink=_models,
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=None,
            method="2sls",
            **kwargs,
        )
        from statspai.inference.iv_wild import iv_conley_vcov

        from .._deferred import stats as _stats

        cv = iv_conley_vcov(base, data, conley_lat, conley_lon, conley_cutoff)
        se = _replace_vcov(base, cv)
        z = base.params / se
        base.tvalues = z
        base.pvalues = pd.Series(2 * _stats.norm.sf(np.abs(z)), index=base.params.index)
        crit = _stats.norm.ppf(1 - base.alpha / 2)
        base.conf_int_lower = base.params - crit * se
        base.conf_int_upper = base.params + crit * se
        base.model_info = dict(base.model_info)
        # These SEs replace the fitted ones and their p-values are normal;
        # mark the fit so conf_int() / tidy() / sp.test use z as well.
        base.data_info = dict(base.data_info, inference="z")
        base.model_info["vcov_type"] = (
            f"Conley spatial HAC (uniform, {conley_cutoff} km; acreg-compatible)"
        )
        _attach_weak_id(_models, base, augmented_diagnostics)
        return base

    # Two-way clustering: the defaults are those of sp.iv, i.e. fixest's. The
    # raw matrix (ivreg2's) was the default through 1.63; psd_correct=False
    # gives it.
    _two_way = isinstance(cluster, (list, tuple)) and len(cluster) == 2

    if isinstance(se_kw, str):
        # Name the variances this function adds (CR2 / CR3 / wild / Conley,
        # intercepted above) in the error for an unknown spelling; the
        # parser inside sp.iv knows only its own.
        from ..core._vcov_spec import parse_se_request

        parse_se_request(
            se_kw,
            cluster,
            function="ivreg",
            supported=_IVREG_SE_KINDS,
            multiway=True,
        )
    kwargs.setdefault("method", "2sls")
    # Reject leftovers rather than forwarding them into iv(**kwargs),
    # where an unrecognised option would vanish and silently return
    # default standard errors.
    from ..core._vcov_spec import reject_unknown_kwargs

    reject_unknown_kwargs(
        kwargs,
        function="ivreg",
        # ``iv_diag`` used to be listed here and then dropped downstream
        # without effect; it is rejected until implemented.
        known=(
            "method",
            "alpha",
            "weights",
            "weights_as",
            "hac_lags",
            "hac_kernel",
            "psd_correct",
            "crit_dist",
            "fuller_alpha",
            "absorb",
        ),
    )
    result = iv(
        formula=formula,
        data=data,
        robust=se_kw,
        cluster=cluster,
        _model_sink=_models,
        small=small,
        **kwargs,
    )
    if _two_way:
        n1, n2 = result.model_info["n_clusters"]
        result.model_info["vcov_type"] = "two-way cluster (CGM 2011)"
        result.model_info["n_clusters1"] = n1
        result.model_info["n_clusters2"] = n2
    _attach_weak_id(_models, result, augmented_diagnostics)
    return result
