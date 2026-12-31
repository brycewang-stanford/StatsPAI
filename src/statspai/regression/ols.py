"""
OLS regression implementation with comprehensive features
"""

import warnings
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from .._aliases import accepts_aliases
from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import ZERO_DF_COEF_ONLY_HINT, MissingPolicy, checks_input
from ..core._call_record import records_call
from ..core._collinear import stata_omissions
from ..core._joint_wald import is_singular, wald_or_nan
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._projection import TallGram, recentre
from ..core._vcov_spec import markout_clusters
from ..core.base import BaseEstimator, BaseModel
from ..core.results import EconometricResults
from ..core.utils import _coerce_string_extension_dtypes, create_design_matrices
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)

_NORMAL_EQUATION_COND_MAX = 1e8
_LOW_ORDER_DEP_MAX_WORK = 50_000

_OlsKernel = Callable[
    [np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]
_SandwichKernel = Callable[[np.ndarray, np.ndarray, np.ndarray, str], np.ndarray]
_ClusterMeatKernel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
_HacMeatKernel = Callable[[np.ndarray, np.ndarray, Optional[int]], np.ndarray]


def _validate_analytic_weights(
    weights: Any,
    n: int,
    *,
    context: str,
) -> np.ndarray:
    """Validate Stata-style analytic weights for OLS/WLS paths."""
    try:
        w = np.asarray(weights, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(f"{context}: weights must be numeric") from exc
    if w.shape[0] != n:
        raise MethodIncompatibility(
            f"{context}: weights length ({w.shape[0]}) does not match "
            f"the number of observations ({n})."
        )
    if not np.isfinite(w).all():
        raise DataInsufficient(f"{context}: weights contain NaN or infinite values.")
    if (w <= 0).any():
        raise MethodIncompatibility(
            f"{context}: weights must be strictly positive "
            "(analytic/`aweight` semantics)."
        )
    return w


def _validate_ols_arrays(
    y: Any,
    X: Any,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated float64 OLS arrays with aligned rows."""
    try:
        y_arr = np.asarray(y, dtype=float).ravel()
        X_arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: y and X must be numeric arrays"
        ) from exc
    if X_arr.ndim != 2:
        raise MethodIncompatibility(f"{context}: X must be 2-D, got ndim={X_arr.ndim}")
    if y_arr.shape[0] != X_arr.shape[0]:
        raise MethodIncompatibility(
            f"{context}: y has {y_arr.shape[0]} rows but X has "
            f"{X_arr.shape[0]} rows"
        )
    if y_arr.shape[0] < 1:
        raise DataInsufficient(f"{context}: data must contain at least one row")
    if not np.isfinite(y_arr).all():
        raise DataInsufficient(f"{context}: y contains non-finite values")
    if not np.isfinite(X_arr).all():
        raise DataInsufficient(f"{context}: X contains non-finite values")
    return y_arr, X_arr


def _crossprod_fit_if_well_conditioned(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OLS via cross-products for well-conditioned designs.

    QR remains the fallback for ill-conditioned certification cases. The
    cross-product path is only used when the small k x k system is comfortably
    conditioned, so the expected normal-equation precision loss stays far below
    the estimator tolerances while avoiding QR's fixed cost on common designs.

    The condition number is that of the columns as they are measured, so a
    regressor in large units (a birth year next to state dummies) fails the
    test without any column being close to the others. A large design that
    fails it gets a second look through :class:`TallGram`, which scales the
    columns, certifies the pivots and refines the solution; only a design
    that is ill conditioned in that sense pays for the QR.
    """
    XtX = X.T @ X
    cond = np.linalg.cond(XtX)
    if not np.isfinite(cond) or cond > _NORMAL_EQUATION_COND_MAX:
        tall = TallGram.of(X, XtX)
        if tall is not None:
            params, residuals = tall.fit(y)
            return params, y - residuals, residuals, tall.inverse()
        raise np.linalg.LinAlgError("ill-conditioned cross-product system")
    XtX_inv = np.linalg.solve(XtX, np.eye(XtX.shape[0]))
    params = XtX_inv @ (X.T @ y)
    fitted = X @ params
    residuals = y - fitted
    return params, fitted, residuals, XtX_inv


def _qr_fit_with_bread(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OLS via QR: coefficients, ``(X'X)^-1`` from the same R, then Q and R^-1.

    The last two let the sandwich estimators work in the orthonormal basis Q
    (see :func:`_orthonormal_basis`).
    """
    Q, R = np.linalg.qr(X)
    params = np.linalg.solve(R, Q.T @ y)
    fitted = X @ params
    residuals = y - fitted
    R_inv = np.linalg.solve(R, np.eye(R.shape[0]))
    XtX_inv = R_inv @ R_inv.T
    return params, fitted, residuals, XtX_inv, Q, R_inv


def _orthonormal_basis(
    Q: np.ndarray,
    R_inv: np.ndarray,
    *,
    const_col: Optional[int] = None,
    other: Optional[List[int]] = None,
    const_value: float = 1.0,
    x_mean: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(T, M_inv)`` with ``T'T = I`` and ``X = T M``, for the sandwich.

    ``(X'X)^-1 (X' Omega X) (X'X)^-1 = M^-1 (T' Omega T) M^-T``. The left side
    multiplies two matrices whose entries grow with the square of the
    condition number and relies on their cancelling; on a near-collinear
    design (condition number 1e7 and up) that leaves a few per cent of error,
    or a negative variance. The right side has no such cancellation.

    With an intercept, ``Q`` and ``R_inv`` come from the centred slopes and
    ``T`` gains the normalised constant as its first column.
    """
    if const_col is None or other is None or x_mean is None:
        return Q, R_inv
    n, k = Q.shape[0], Q.shape[1] + 1
    root_n = np.sqrt(n)
    T = np.column_stack([np.full(n, 1.0 / root_n), Q])
    M_inv = np.zeros((k, k), dtype=float)
    M_inv[const_col, 0] = 1.0 / (const_value * root_n)
    M_inv[const_col, 1:] = -(x_mean @ R_inv) / const_value
    M_inv[np.asarray(other, dtype=np.intp), 1:] = R_inv
    return T, M_inv


def _centered_intercept_bread(
    *,
    n: int,
    k: int,
    const_col: int,
    other: List[int],
    const_value: float,
    x_mean: np.ndarray,
    slope_xtx_inv: np.ndarray,
) -> np.ndarray:
    """Assemble ``(X'X)^-1`` for ``X=[c, Z]`` from centered slope bread."""
    XtX_inv = np.empty((k, k), dtype=float)
    mean_bread = x_mean @ slope_xtx_inv
    XtX_inv[const_col, const_col] = 1.0 / (n * const_value * const_value) + float(
        mean_bread @ x_mean
    ) / (const_value * const_value)
    cross = -mean_bread / const_value
    idx = np.asarray(other, dtype=np.intp)
    XtX_inv[const_col, idx] = cross
    XtX_inv[idx, const_col] = cross
    XtX_inv[np.ix_(idx, idx)] = slope_xtx_inv
    return XtX_inv


def _detect_constant_column(X: np.ndarray) -> Optional[int]:
    """Index of the intercept column (exactly constant and non-zero), or None.

    Used to enable the mean-centered (Frisch-Waugh-Lovell) fit. Detection is
    by exact equality (``ptp == 0``): a patsy / design-matrix intercept is
    exactly ``1.0`` in every row, so this never misfires on a merely
    near-constant real regressor.
    """
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.ptp(col) == 0 and col[0] != 0:
            return j
    return None


#: A column duplicates another when, after projecting on it (and on the
#: constant), less than this share of its length is left: R's ``lm`` rule
#: (``tol = 1e-7``, relative to the column as written, mean included).
#: Rounding leaves about 1e-16 and single-precision storage about 1e-8. A larger
#: share is near collinearity, which least squares can fit.
_PAIR_TOL = 1e-7


def _proportional(
    u: np.ndarray, v: np.ndarray, nu: float, nv: float, length: float
) -> bool:
    """Whether ``v`` duplicates ``u``.

    ``u`` and ``v`` are in deviations from their means (raw without a
    constant), ``nu`` and ``nv`` their lengths, ``length`` that of ``v`` as
    written. ``1 - |corr|`` is only known to about 1e-15, so the pair is judged
    by the length of the difference of the unit vectors instead.
    """
    a, b = u / nu, v / nv
    d = a - b if float(a @ b) >= 0 else a + b
    return nv * float(np.sqrt(d @ d)) <= _PAIR_TOL * length


def _detect_perfect_collinearity(X: np.ndarray, var_names: List[str]) -> None:
    """Raise :class:`NumericalInstability` on an exactly rank-deficient design.

    Perfect collinearity leaves coefficients unidentified; without a guard the
    least-squares solve returns enormous garbage (e.g. ``1e14``) with no signal
    — a silent-failure violation of the "fail loudly" rule.

    Detection is deliberately **structural** (duplicate / proportional columns
    and zero-variance regressors) rather than conditioning-based. A singular-
    value / rank tolerance loose enough to catch real collinearity also flags
    legitimately ill-conditioned *full-rank* designs: the NIST StRD Filippelli
    benchmark has ``s_min/s_max ~ 6e-16`` — numerically *more* singular than an
    exactly duplicated column — yet it is full rank and must fit. Structural
    detection separates the two cleanly: the worst off-diagonal |correlation|
    across every NIST ill-conditioned design is ~0.999, far from a duplicate
    (:func:`_proportional`). The trade-off is that a general
    exact dependence among 3+ columns (not reducible to a pairwise duplicate or
    a constant column) is intentionally *not* auto-detected, because a detector
    that caught it could not also pass Filippelli.
    """
    n, k = X.shape
    names = list(var_names) if var_names is not None else [f"x{i}" for i in range(k)]

    # 1) Zero-variance non-intercept regressor: no identifying variation, and
    #    collinear with the intercept when one is present. Without an
    #    intercept (``y ~ 0 + ...``) one constant column is the intercept in
    #    all but name and is identified; a second one, or a column of zeros,
    #    is not.
    has_intercept = "Intercept" in names
    stand_in: Optional[int] = None
    for j in range(k):
        if names[j] == "Intercept":
            continue
        col = X[:, j]
        if np.ptp(col) <= 1e-12 * max(1.0, float(np.max(np.abs(col)))):
            if not has_intercept and stand_in is None and float(col[0]) != 0.0:
                stand_in = j
                continue
            other = (
                "the intercept"
                if has_intercept
                else (
                    f"'{names[stand_in]}'" if stand_in is not None else "a zero column"
                )
            )
            raise NumericalInstability(
                f"Regressor '{names[j]}' is constant (no variation); its "
                f"coefficient is not identified — perfectly collinear with "
                f"{other}.",
                recovery_hint=(
                    f"Drop '{names[j]}', or remove the intercept if it is the "
                    f"only regressor."
                ),
                diagnostics={"zero_variance_regressor": names[j]},
            )

    # 2) Duplicate / proportional columns (|corr| == 1), including
    #    complementary 0/1 dummies (the dummy-variable trap). Needs >=3 rows for
    #    a meaningful correlation; smaller-n degeneracy is caught elsewhere.
    #    Keep this path lean: ``np.corrcoef`` is convenient but expensive on
    #    the hot ``sp.regress`` path, so compute only the small k x k Gram
    #    matrix needed for this structural check.
    #    A correlation of one means ``x_j = a + b x_i``, which is a linear
    #    dependence only when the constant is in the model. Through the
    #    origin (``t ~ 0 + x + I(1 - x)``, Goodman's ecological regression)
    #    the two columns span a plane, so the test there is proportionality:
    #    the uncentred cosine.
    through_origin = not has_intercept and stand_in is None
    if k >= 2 and n >= 3:
        centered = np.asfortranarray(X if through_origin else X - X.mean(axis=0))
        norms = np.sqrt(np.sum(centered * centered, axis=0))
        # The first collinear pair in (i, j) order, found from the Gram
        # matrix one block of columns at a time: with thousands of dummy
        # columns a dot product per pair takes minutes.
        first: Optional[Tuple[int, int, float]] = None
        block = 256
        for lo in range(1, k, block):
            hi = min(k, lo + block)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = (centered[:, :hi].T @ centered[:, lo:hi]) / (
                    norms[:hi, None] * norms[None, lo:hi]
                )
            hit = np.isfinite(corr) & (np.abs(corr) >= 1.0 - 1e-8)
            hit &= np.arange(hi)[:, None] < np.arange(lo, hi)[None, :]
            if hit.any():
                rows, cols = np.nonzero(hit)
                for pick in np.lexsort((cols, rows)):
                    a, b = int(rows[pick]), int(cols[pick]) + lo
                    if first is not None and (a, b) >= first[:2]:
                        break
                    if _proportional(
                        centered[:, a],
                        centered[:, b],
                        norms[a],
                        norms[b],
                        float(np.linalg.norm(X[:, b])),
                    ):
                        first = (a, b, float(corr[rows[pick], cols[pick]]))
                        break
        if first is not None:
            i, j, c = first
            raise NumericalInstability(
                f"Regressors '{names[i]}' and '{names[j]}' are "
                f"perfectly collinear (|{'cosine' if through_origin else 'correlation'}"
                f"| = {abs(c):.10f}); "
                f"the design matrix is rank-deficient and their "
                f"coefficients are not separately identified.",
                recovery_hint=(f"Drop one of '{names[i]}' or '{names[j]}'."),
                diagnostics={
                    "collinear_pair": [names[i], names[j]],
                    "abs_correlation": float(abs(c)),
                },
            )


def _written_column_order(
    formula: Optional[str], design_info: Any, k: int
) -> List[int]:
    """Design columns in the order the formula writes its terms.

    patsy moves categorical terms ahead of numeric ones, so ``d1 + C(g)``
    arrives as ``C(g), d1``. Stata scans ``d1 i.g`` as written; the
    collinearity scan follows the written order so the same member is
    omitted. Falls back to the design order when the terms cannot be
    matched.
    """
    identity = list(range(k))
    if not formula or design_info is None:
        return identity
    try:
        import patsy

        from ..core._formula_depth import shallow_formula

        desc = patsy.ModelDesc.from_formula(shallow_formula(formula))
        written = list(desc.rhs_termlist)
        slices = design_info.term_slices
        keyed = []
        for pos, (term, sl) in enumerate(slices.items()):
            rank = written.index(term) if term in written else len(written) + pos
            keyed.extend((rank, j) for j in range(sl.start, sl.stop))
    except Exception:  # patsy absent or an unparsable formula: design order
        return identity
    order = [j for _, j in sorted(keyed, key=lambda t: t[0])]
    return order if sorted(order) == identity else identity


def _collinear_omissions(X: np.ndarray, var_names: List[str]) -> List[Tuple[int, str]]:
    """Columns to omit from a collinear design, scanned left to right.

    Returns ``(column index, reason)`` pairs. A column is omitted when it adds
    nothing to the columns kept before it, so the *later* member of a
    collinear set goes. (Stata's ``regress`` and ``_rmcoll`` choose by the
    size of the columns instead: ``core._collinear.stata_omissions``.) Three
    structural cases are covered:

    * a zero column, or a constant column after the intercept;
    * a column proportional to a kept one (:func:`_proportional`; through the
      origin when the design has no constant);
    * an exact dependence among discrete columns -- intercept and integer-
      valued regressors such as dummies (the dummy-variable trap,
      ``C(g)`` plus a hand-made level dummy). Integer data carry exact
      dependencies, so a pivot-free Cholesky sweep of their cross-product in
      column order separates them from full-rank columns by many orders of
      magnitude.

    Continuous columns are not swept against each other: a relative
    tolerance that caught a three-way continuous dependence would also drop a
    column of NIST's full-rank Filippelli design (``s_min / s_max ~ 6e-16``).
    Those dependencies are caught after the cross-product fit fails (see
    :func:`_detect_low_order_linear_dependence`).
    """
    n, k = X.shape
    names = list(var_names)
    omitted: List[Tuple[int, str]] = []
    if k == 0 or n == 0:
        return omitted

    has_const = False
    for j in range(k):
        col = X[:, j]
        if np.ptp(col) == 0 and col[0] != 0:
            has_const = True
            break

    kept: List[int] = []
    const_kept: Optional[int] = None
    # Discrete sweep state: kept discrete columns and the Cholesky factor of
    # their cross-product (grown one column at a time inside ``L``).
    disc_kept = np.zeros(k, dtype=np.intp)
    n_disc = 0
    L = np.zeros((0, 0))
    centered = np.asfortranarray(X - X.mean(axis=0)) if has_const else None
    raw = np.asfortranarray(X)
    if centered is None:
        centered = raw
    norms = np.sqrt(np.sum(centered * centered, axis=0))
    # Columns a later one is compared with for proportionality.
    pair_kept = np.zeros(k, dtype=np.intp)
    n_pair = 0
    # Cross-products with the columns to the left, one block of columns at a
    # time: a dummy-variable design with thousands of columns (``C(firm)``)
    # is scanned with a few matrix products instead of millions of dot
    # products.
    block = 256
    lo = hi = 0
    cross_c = cross_x = np.zeros((0, 0))
    # Left-looking Cholesky by blocks: ``V`` is the part of the block's
    # columns explained by the discrete columns kept before the block,
    # ``S`` what is left of the block's own cross-product, swept as columns
    # are accepted; ``swept`` holds (row of L, sweep vector) of this block.
    m0 = 0
    V = S = np.zeros((0, 0))
    swept: List[Tuple[int, np.ndarray]] = []

    for j in range(k):
        if j >= hi:
            lo, hi = j, min(k, j + block)
            cross_c = centered[:, :hi].T @ centered[:, lo:hi]
            cross_x = cross_c if centered is raw else raw[:, :hi].T @ raw[:, lo:hi]
            m0, swept = n_disc, []
            S = np.array(cross_x[lo:hi, :])
            if m0:
                V = solve_triangular(
                    np.ascontiguousarray(L[:m0, :m0]),
                    cross_x[disc_kept[:m0], :],
                    lower=True,
                    check_finite=False,
                )
                S -= V.T @ V
            else:
                V = np.zeros((0, hi - lo))
        col = X[:, j]
        scale = max(1.0, float(np.max(np.abs(col))))
        if not np.any(col):
            omitted.append((j, "zero column"))
            continue
        is_const = np.ptp(col) <= 1e-12 * scale
        if is_const:
            if const_kept is not None:
                omitted.append((j, f"constant, collinear with '{names[const_kept]}'"))
                continue
            const_kept = j
        elif n_pair and norms[j] != 0:
            idx = pair_kept[:n_pair]
            with np.errstate(invalid="ignore", divide="ignore"):
                c = cross_c[idx, j - lo] / (norms[idx] * norms[j])
            hit = np.flatnonzero(np.isfinite(c) & (np.abs(c) >= 1.0 - 1e-8))
            twin = next(
                (
                    int(idx[h])
                    for h in hit
                    if _proportional(
                        centered[:, idx[h]],
                        centered[:, j],
                        norms[idx[h]],
                        norms[j],
                        float(np.linalg.norm(col)),
                    )
                ),
                None,
            )
            if twin is not None:
                omitted.append((j, f"collinear with '{names[twin]}'"))
                continue

        is_discrete = bool(
            np.all(np.isfinite(col))
            and np.all(col == np.round(col))
            and float(np.max(np.abs(col))) <= 1e6
        )
        if is_discrete:
            m, t = n_disc, j - lo
            gjj = float(cross_x[j, t])
            d = float(S[t, t])
            if d <= 1e-9 * gjj:
                omitted.append((j, "collinear with earlier discrete regressors"))
                continue
            if m >= L.shape[0]:
                grown = np.zeros((max(8, 2 * m), max(8, 2 * m)))
                grown[:m, :m] = L[:m, :m]
                L = grown
            root = np.sqrt(d)
            sweep = S[t, :] / root
            L[m, :m0] = V[:, t]
            for row, earlier in swept:
                L[m, row] = earlier[t]
            L[m, m] = root
            S[t + 1 :, t + 1 :] -= np.outer(sweep[t + 1 :], sweep[t + 1 :])
            swept.append((m, sweep))
            disc_kept[m] = j
            n_disc += 1
        kept.append(j)
        if not is_const and norms[j] != 0:
            pair_kept[n_pair] = j
            n_pair += 1
    return omitted


def _detect_low_order_linear_dependence(
    X: np.ndarray,
    var_names: Optional[List[str]],
) -> None:
    """Raise when a column is exactly spanned by two other columns.

    This guard is intentionally run only after a design has already failed the
    well-conditioned cross-product path. It catches structural mistakes such as
    ``x_sum = x1 + x2`` without adding work to ordinary regressions or using
    a rank tolerance that would reject NIST's ill-conditioned full-rank cases.
    """
    n, k = X.shape
    if k < 3:
        return
    # Keep the QR fallback cheap for wide designs. Pairwise duplicate and
    # constant-column failures are already caught by the hot-path structural
    # check above; this targeted search handles the common low-order mistakes.
    if n * k * (k - 1) * (k - 2) // 2 > _LOW_ORDER_DEP_MAX_WORK:
        return

    names = list(var_names) if var_names is not None else [f"x{i}" for i in range(k)]
    eps = np.finfo(float).eps
    # Scan from the last column: the later member of a dependent set is the
    # one reported (and omitted by ``collinear='omit'``), as in Stata.
    for target in reversed(range(k)):
        y_col = X[:, target]
        y_norm = float(np.linalg.norm(y_col))
        others = [idx for idx in range(k) if idx != target]
        for first_pos, first in enumerate(others[:-1]):
            for second in others[first_pos + 1 :]:
                basis = X[:, [first, second]]
                coeffs, *_ = _lstsq(basis, y_col, rcond=None)
                fitted = basis @ coeffs
                residual_norm = float(np.linalg.norm(y_col - fitted))
                scale = y_norm + float(np.linalg.norm(fitted)) + 1.0
                if residual_norm <= 256 * eps * scale:
                    raise NumericalInstability(
                        f"Regressor '{names[target]}' is an exact linear "
                        f"combination of '{names[first]}' and "
                        f"'{names[second]}'; the design matrix is "
                        f"rank-deficient and coefficients are not separately "
                        f"identified.",
                        recovery_hint=(
                            f"Drop '{names[target]}' or one of "
                            f"'{names[first]}'/'{names[second]}'."
                        ),
                        diagnostics={
                            "linear_dependence": {
                                "target": names[target],
                                "basis": [names[first], names[second]],
                                "coefficients": [
                                    float(coeffs[0]),
                                    float(coeffs[1]),
                                ],
                            }
                        },
                    )


def _detect_multiway_dependence(
    X: np.ndarray,
    var_names: Optional[List[str]],
    order: Optional[Sequence[int]] = None,
) -> None:
    """Raise when a column depends on several earlier ones.

    Run, like :func:`_detect_low_order_linear_dependence`, only after the
    cross-product fit has failed its condition check, so ordinary designs
    pay nothing. The scan is :func:`statspai.core._collinear.independent_columns`
    (unit-length columns in ``order``, a column goes when less than 1e-9 of
    its length is left after projecting on the columns kept before it), the
    rule every likelihood estimator uses. It catches what the structural
    sweep in :func:`_collinear_omissions` leaves alone: a B-spline basis that
    sums to the intercept, products of polynomial terms with dummies. NIST's
    full-rank Filippelli design keeps a residual share above 1e-8 in every
    column and passes. The diagnostics carry every dependent column, so the
    caller omits them in one step.
    """
    from ..core._collinear import independent_columns

    k = X.shape[1]
    if k < 2:
        return
    names = list(var_names) if var_names is not None else [f"x{i}" for i in range(k)]
    _, dropped = independent_columns(X, names, order)
    if not dropped:
        return
    raise NumericalInstability(
        "The design matrix is rank-deficient: "
        + "; ".join(f"'{o['variable']}' ({o['reason']})" for o in dropped)
        + ". Their coefficients are not identified.",
        recovery_hint="Drop the listed regressors, or pass collinear='omit'.",
        diagnostics={"collinear_columns": dropped},
    )


def _numba_kernels() -> tuple[
    _OlsKernel,
    _SandwichKernel,
    _ClusterMeatKernel,
    _HacMeatKernel,
]:
    """Load accelerated kernels only when OLS is actually estimated."""
    from ..core._numba_kernels import cluster_meat, hac_meat, ols_fit, sandwich_hc

    return (
        cast(_OlsKernel, ols_fit),
        cast(_SandwichKernel, sandwich_hc),
        cast(_ClusterMeatKernel, cluster_meat),
        cast(_HacMeatKernel, hac_meat),
    )


def _panel_hac_meat(
    X: np.ndarray,
    residuals: np.ndarray,
    ids: np.ndarray,
    periods: np.ndarray,
    lags: int,
) -> np.ndarray:
    """Newey-West meat for a panel: autocovariances within units only.

    The lag-``j`` term pairs each row with the row of the same unit ``j``
    periods earlier; a pair with a gap in between is skipped. This is what
    Stata's ``newey ..., lag(#) force`` computes on ``xtset`` data and, on
    a panel without gaps, ``plm::vcovNW``.
    """
    order = np.lexsort((periods, ids))
    moments = (X * residuals[:, None])[order]
    ids_s, per_s = ids[order], periods[order]
    total = moments.T @ moments
    for j in range(1, int(lags) + 1):
        # rows are sorted by period within unit, so the row j periods back,
        # when it exists, is at most j positions back
        gamma = np.zeros_like(total)
        for back in range(1, j + 1):
            same = (ids_s[back:] == ids_s[:-back]) & (per_s[back:] - per_s[:-back] == j)
            if same.any():
                gamma += moments[back:][same].T @ moments[:-back][same]
        total += (1 - j / (lags + 1)) * (gamma + gamma.T)
    return cast(np.ndarray, total)


class OLSEstimator(BaseEstimator):
    """
    Ordinary Least Squares estimator with robust standard errors
    """

    def estimate(
        self,
        y: np.ndarray,
        X: np.ndarray,
        robust: str = "nonrobust",
        cluster: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Estimate OLS parameters

        Parameters
        ----------
        y : np.ndarray
            Dependent variable
        X : np.ndarray
            Independent variables (including constant if desired)
        robust : str, default 'nonrobust'
            Type of standard errors ('nonrobust', 'hc0', 'hc1', 'hc2', 'hc3', 'hac')
        cluster : pd.Series, optional
            Cluster variable for clustered standard errors
        **kwargs
            Additional options

        Returns
        -------
        Dict[str, Any]
            Estimation results
        """
        y, X = _validate_ols_arrays(y, X, context="OLSEstimator")
        # A column far from zero (a timestamp) next to an intercept: only the
        # intercept depends on the origin, and the sandwich of the written
        # columns would cancel sixteen digits.
        near, T = recentre(X)
        if T is None:
            return self._estimate(y, X, robust, cluster, **kwargs)
        out = self._estimate(y, near, robust, cluster, written=X, **kwargs)
        out["params"] = T @ out["params"]
        out["var_cov"] = T @ out["var_cov"] @ T.T
        out["std_errors"] = np.sqrt(np.diag(out["var_cov"]))
        return out

    def _estimate(
        self,
        y: np.ndarray,
        X: np.ndarray,
        robust: str = "nonrobust",
        cluster: Optional[pd.Series] = None,
        written: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """:meth:`estimate` on a design that is ready for least squares.

        ``written`` is the design before :func:`recentre`, when that moved a
        column: the automatic HAC bandwidth weighs the scores as written.
        """
        n, k = X.shape
        # A constant outcome has no variation to explain: R-squared is
        # undefined and the fit is degenerate. Warn explicitly rather than
        # relying on a NumPy divide-by-zero RuntimeWarning, which newer NumPy
        # (>= 2.x) no longer reliably emits.
        # Without a constant column the regression is not explaining
        # variation around a mean: regressing 1 on u1, u2 is the standard
        # robust LM statistic (Wooldridge example 8.3), whose R-squared is
        # the uncentred one, so a constant y is the design, not a problem.
        _Xf = np.asarray(X, dtype=float)
        _has_const = bool(
            k
            and np.any(
                (np.ptp(_Xf, axis=0) == 0.0) & (np.abs(_Xf[0]) > 0.0) if n else False
            )
        )
        if n > 1 and _has_const and float(np.ptp(np.asarray(y, dtype=float))) == 0.0:
            warnings.warn(
                "OLS outcome has zero variance (constant y): the model cannot "
                "explain any variation and R-squared is undefined.",
                stacklevel=2,
            )
        # coef_only=True: the point estimates of a full-rank design need only
        # n >= k; the residual variance (and every inferential quantity built
        # on it) needs n > k. statsmodels / R ``lm`` return the coefficients
        # at zero residual df with undefined inference; here that is opt-in.
        coef_only = bool(kwargs.pop("coef_only", False))
        if n < k or (n == k and not coef_only):
            raise DataInsufficient(
                "OLS requires more observations than parameters to estimate "
                "residual variance and standard errors: "
                f"nobs={n}, parameters={k}, residual df={n - k}.",
                recovery_hint=(
                    ZERO_DF_COEF_ONLY_HINT
                    if n == k
                    else "Provide more complete observations or drop regressors."
                ),
                diagnostics={"nobs": n, "n_params": k, "df_resid": n - k},
            )
        # Stata ``regress, vce(robust)`` is HC1; ``True`` means the same.
        robust_key = "hc1" if robust is True else str(robust).lower()
        ewc_df: Optional[int] = None
        hac_bw: Optional[float] = None
        if robust_key == "robust":
            robust_key = "hc1"
        elif robust_key in ("false", "none", "ols", "oim", "iid", "classical"):
            robust_key = "nonrobust"
        var_names = kwargs.pop("var_names", None)
        if var_names is not None:
            var_names = list(var_names)
            if len(var_names) != k:
                var_names = None
        # columns in the order the formula writes them, for the scan that
        # names a dependent column (the later member of the set goes)
        scan_order = kwargs.pop("scan_order", None)
        if scan_order is not None and sorted(scan_order) != list(range(k)):
            scan_order = None

        # ---- Analytic weights (Stata ``aweight``) ---------------------------
        # When weights are supplied we fit WLS by running the unweighted kernel
        # on the sqrt(w)-transformed design: with X̃ = √w ⊙ X and ỹ = √w ⊙ y the
        # kernel returns β̂ = (X'WX)⁻¹X'Wy and residuals r̃ = √w(y − Xβ̂), so
        # (X̃'X̃)⁻¹ is the correct WLS "bread" and Σr̃² = Σ w r² feeds every VCE
        # branch unchanged (classical, HCk, cluster). Point estimates and all
        # standard errors are invariant to weight scaling, so normalising to
        # Σw = n only pins the reported σ̂/RMSE and R² to Stata's aweight
        # convention. The unweighted path is byte-identical (sw stays None).
        weights = kwargs.get("weights", None)
        X_orig, y_orig, sw = X, y, None
        if weights is not None:
            w = _validate_analytic_weights(
                weights,
                n,
                context="OLS analytic weights",
            )
            w = w * (n / w.sum())  # Stata aweight normalisation: Σw = n
            sw = np.sqrt(w)
            X = X * sw[:, None]
            y = y * sw

        # Fast OLS via Numba-accelerated kernel (graceful fallback)
        (
            _fast_ols,
            _fast_sandwich_hc,
            _fast_cluster_meat,
            _fast_hac_meat,
        ) = _numba_kernels()

        # Mean-centered (Frisch-Waugh-Lovell) fit when an intercept is present.
        # Fitting the raw design when y (or a regressor) carries a large
        # constant offset destroys the slope coefficients through catastrophic
        # cancellation: the kernel projects y ~ 1e12 onto contrast directions
        # and only ~3 significant digits of the O(1) signal survive (NIST StRD
        # SmLs07-09). Centering first makes the slope regression operate on
        # O(1) deviations; FWL guarantees identical coefficients to the raw fit
        # in exact arithmetic, so well-conditioned designs are unchanged to
        # machine precision while offset designs recover to the float64 floor.
        # ``basis`` is set on the QR path only: the robust covariances of an
        # ill-conditioned design are formed on an orthonormal basis.
        basis: Optional[tuple[np.ndarray, np.ndarray]] = None
        const_col = _detect_constant_column(X)
        if const_col is not None and k > 1:
            other = [j for j in range(k) if j != const_col]
            X_other = X[:, other]
            x_mean = X_other.mean(axis=0)
            y_mean = y.mean()
            X_centered = X_other - x_mean
            y_centered = y - y_mean
            try:
                (
                    slopes,
                    _,
                    residuals,
                    slope_xtx_inv,
                ) = _crossprod_fit_if_well_conditioned(X_centered, y_centered)
            except np.linalg.LinAlgError:
                other_names = None
                if var_names is not None:
                    other_names = [var_names[j] for j in other]
                _detect_low_order_linear_dependence(X_centered, other_names)
                other_order = None
                if scan_order is not None:
                    pos_of = {j: p for p, j in enumerate(other)}
                    other_order = [pos_of[j] for j in scan_order if j in pos_of]
                _detect_multiway_dependence(X_centered, other_names, other_order)
                try:
                    (
                        slopes,
                        _,
                        residuals,
                        _,
                        Q_slopes,
                        R_inv,
                    ) = _qr_fit_with_bread(X_centered, y_centered)
                except np.linalg.LinAlgError:
                    params, fitted_values, residuals = _fast_ols(X, y)
                    XtX_inv = _pinv(X.T @ X)
                    warnings.warn("X'X matrix is singular, using pseudo-inverse")
                else:
                    params = np.empty(k, dtype=float)
                    for pos, j in enumerate(other):
                        params[j] = slopes[pos]
                    const_value = float(X[0, const_col])
                    params[const_col] = (y_mean - x_mean @ slopes) / const_value
                    fitted_values = y - residuals
                    basis = _orthonormal_basis(
                        Q_slopes,
                        R_inv,
                        const_col=const_col,
                        other=other,
                        const_value=const_value,
                        x_mean=x_mean,
                    )
                    # as a sum of squares: ``x_mean' (Z'Z)^-1 x_mean`` cancels
                    # and cost the intercept's variance up to six digits
                    XtX_inv = basis[1] @ basis[1].T
            else:
                params = np.empty(k, dtype=float)
                for pos, j in enumerate(other):
                    params[j] = slopes[pos]
                const_value = float(X[0, const_col])
                params[const_col] = (y_mean - x_mean @ slopes) / const_value
                fitted_values = y - residuals

                # Reuse the centered cross-product inverse for the OLS bread.
                # For X=[c, Z], with centered Zc and A=(Zc'Zc)^-1:
                # inv(X'X) = [[1/(n c^2)+mAm'/c^2, -mA/c], [-Am/c, A]].
                XtX_inv = _centered_intercept_bread(
                    n=n,
                    k=k,
                    const_col=const_col,
                    other=other,
                    const_value=const_value,
                    x_mean=x_mean,
                    slope_xtx_inv=slope_xtx_inv,
                )
        else:
            # Use cross-products only for comfortably conditioned designs; QR
            # remains the certified fallback for hard numerical cases.
            try:
                (
                    params,
                    fitted_values,
                    residuals,
                    XtX_inv,
                ) = _crossprod_fit_if_well_conditioned(X, y)
            except np.linalg.LinAlgError:
                _detect_low_order_linear_dependence(X, var_names)
                _detect_multiway_dependence(X, var_names, scan_order)
                try:
                    params, fitted_values, residuals, XtX_inv, Q, R_inv = (
                        _qr_fit_with_bread(X, y)
                    )
                    basis = _orthonormal_basis(Q, R_inv)
                except np.linalg.LinAlgError:
                    params, fitted_values, residuals = _fast_ols(X, y)
                    XtX_inv = _pinv(X.T @ X)
                    warnings.warn("X'X matrix is singular, using pseudo-inverse")

        # Variance-covariance via accelerated sandwich kernels
        # On the QR path the sandwich is computed for T (T'T = I) and mapped
        # back by M^-1; its bread is then the identity.
        robust_vce = not coef_only and (
            cluster is not None or robust_key != "nonrobust"
        )
        if robust_key == "hac" and kwargs.get("hac_kernel_opts", None) is not None:
            # the automatic bandwidth weighs the scores of the written columns,
            # so this one is not invariant to the basis
            basis = basis if cluster is not None else None
        X_s, bread = X, XtX_inv
        if robust_vce and basis is not None:
            X_s, bread = basis[0], np.eye(k)
        if coef_only:
            # no variance is estimated: every inferential field stays NaN
            var_cov = np.full((k, k), np.nan)
        elif cluster is not None:
            cluster_arr = np.asarray(cluster)
            if cluster_arr.shape[0] != n:
                raise MethodIncompatibility(
                    "cluster length does not match the estimation sample after "
                    f"missing-data filtering: got {cluster_arr.shape[0]}, "
                    f"expected {n}."
                )
            if pd.isna(cluster_arr).any():
                raise DataInsufficient(
                    "Cluster-robust OLS inference requires non-missing cluster "
                    "labels for every observation in the estimation sample."
                )
            n_clusters = len(pd.unique(cluster_arr))
            if n_clusters < 2:
                raise DataInsufficient(
                    "Cluster-robust OLS inference requires at least two clusters."
                )
            meat = _fast_cluster_meat(X_s, residuals, cluster_arr)
            correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))
            if kwargs.get("cluster_small") is False:
                # CR0: no small-sample factor (R vcovCL(type='HC0',
                # cadjust=FALSE), plm::vcovHC)
                correction = 1.0
            var_cov = correction * bread @ meat @ bread
        elif robust_key == "nonrobust":
            sigma2 = np.sum(residuals**2) / (n - k)
            var_cov = sigma2 * XtX_inv
        elif robust_key in ["hc0", "hc1", "hc2", "hc3"]:
            var_cov = _fast_sandwich_hc(X_s, residuals, bread, robust_key)
        elif robust_key == "hc4":
            var_cov = self._robust_cov_matrix(X_s, residuals, bread, "hc4")
        elif robust_key == "hac":
            lags = kwargs.get("lags", None)
            if lags is not None and lags >= n:
                raise DataInsufficient(
                    f"HAC: {lags} autocovariances need more than {n} " "observations.",
                    recovery_hint="Lower hac_lags.",
                )
            panel = kwargs.get("hac_panel", None)
            kernel_opts = kwargs.get("hac_kernel_opts", None)
            if kernel_opts is not None:
                # kernel / bandwidth / prewhitening choices: the long-run
                # variance of the scores from sp.lrvar (R sandwich kernHAC)
                from ._hac import kernel_hac_meat

                hac = partial(
                    kernel_hac_meat,
                    kernel=kernel_opts["kernel"],
                    prewhite=kernel_opts["prewhite"],
                    const_col=_detect_constant_column(X),
                )
                bw, whole = kernel_opts["bandwidth"], kernel_opts["integer_lag"]
                if written is not None:
                    scores = written if sw is None else written * sw[:, None]
                    _, bw = hac(scores, residuals, bandwidth=bw, integer_lag=whole)
                    whole = False
                meat, hac_bw = hac(X, residuals, bandwidth=bw, integer_lag=whole)
            elif panel is not None:
                if lags is None:
                    n_t = len(np.unique(panel[1]))
                    lags = int(np.floor(4 * (n_t / 100) ** (2 / 9)))
                meat = _panel_hac_meat(X_s, residuals, panel[0], panel[1], lags)
            else:
                meat = _fast_hac_meat(X_s, residuals, lags)
            var_cov = bread @ meat @ bread
            if kwargs.get("hac_small"):
                # Stata `newey` / sandwich::NeweyWest(adjust = TRUE)
                var_cov = var_cov * (n / (n - k))
        elif robust_key == "ewc":
            # Equal-weighted cosine estimator of the long-run variance
            # (Lazarus, Lewis, Stock and Watson 2018, eq. 10): the average of
            # the outer products of the first nu Type II cosine transforms
            # of z_t = x_t * u_t.
            nu = kwargs.get("ewc_df", None)
            if nu is None:
                nu = int(np.floor(0.4 * n ** (2.0 / 3.0)))  # their eq. (4)
            if not 1 <= nu < n:
                raise DataInsufficient(
                    f"EWC: {nu} cosine terms with {n} observations.",
                    recovery_hint="ewc_df must be between 1 and N - 1.",
                )
            ewc_df = int(nu)
            moments = X_s * residuals[:, None]
            t_mid = np.arange(1, n + 1) - 0.5
            cosines = np.cos(np.pi * np.outer(t_mid, np.arange(1, ewc_df + 1)) / n)
            lam = np.sqrt(2.0 / n) * (cosines.T @ moments)  # (nu, k)
            omega = lam.T @ lam / ewc_df
            var_cov = bread @ (n * omega) @ bread
        else:
            raise MethodIncompatibility(f"Unknown robust option: {robust}")
        cov_root: Optional[np.ndarray] = None
        if robust_vce and basis is not None:
            # none when singular, e.g. fewer clusters than columns
            if not is_singular(var_cov):
                try:
                    cov_root = basis[1] @ np.linalg.cholesky(var_cov)
                except np.linalg.LinAlgError:
                    cov_root = None
            var_cov = basis[1] @ var_cov @ basis[1].T

        std_errors = np.sqrt(np.diag(var_cov))

        # Model diagnostics. For WLS, report fitted/residuals on the ORIGINAL
        # scale and use weighted TSS/RSS so R²/RMSE match Stata's aweight output.
        # Without a constant the total sum of squares is taken about zero:
        # R-squared, its adjustment and the F statistic are the uncentred
        # ones (Stata `regress, noconstant`, R `lm(y ~ x - 1)`). Measured
        # about the mean, a line through the origin can have a negative
        # R-squared.
        has_const = _detect_constant_column(X_orig) is not None
        if sw is not None:
            fitted_values = X_orig @ params
            residuals = y_orig - fitted_values
            wn = sw**2
            ybar_w = np.sum(wn * y_orig) / np.sum(wn) if has_const else 0.0
            tss = np.sum(wn * (y_orig - ybar_w) ** 2)
            rss = np.sum(wn * residuals**2)
        else:
            tss = np.sum((y - np.mean(y)) ** 2) if has_const else np.sum(y**2)
            rss = np.sum(residuals**2)
        df_model = k - 1 if has_const else k
        if tss <= 0:
            r_squared = np.nan
            adj_r_squared = np.nan
        else:
            r_squared = 1 - rss / tss
            adj_r_squared = (
                1 - (rss / (n - k)) / (tss / (n - 1 if has_const else n))
                if n > k
                else np.nan
            )

        # F statistic: every slope is zero (with a constant), every
        # coefficient is zero (without one).
        if df_model > 0 and n > k and np.isfinite(r_squared):
            denom = (1 - r_squared) / (n - k)
            if denom <= 0:
                # Exact fit (R² == 1): F diverges. NIST StRD certifies this as
                # "Infinity" (e.g. Wampler1/2); report it without tripping a
                # divide-by-zero warning.
                f_stat = np.inf
                f_pvalue = 0.0
            else:
                f_stat = (r_squared / df_model) / denom
                f_pvalue = stats.f.sf(f_stat, df_model, n - k)
        else:
            f_stat = f_pvalue = np.nan

        # With a robust, clustered or HAC covariance the classical F (a ratio
        # of sums of squares) is not a test of anything: the model F is the
        # Wald statistic b'V^{-1}b / q on that covariance, as Stata and
        # R's lmtest::waldtest(vcov=) report it. Its denominator degrees of
        # freedom are N - K, or G - 1 with G clusters.
        if coef_only:
            f_stat = f_pvalue = np.nan
        elif (
            (robust_key != "nonrobust" or cluster is not None)
            and df_model > 0
            and n > k
        ):
            const_col = _detect_constant_column(X_orig)
            tested = [j for j in range(k) if j != const_col]
            df2 = n - k
            if cluster is not None:
                df2 = int(len(pd.unique(np.asarray(cluster).ravel()))) - 1
            f_stat = f_pvalue = np.nan
            if df2 >= len(tested):
                b_t = params[tested]
                v_t = var_cov[np.ix_(tested, tested)]
                try:
                    if cov_root is not None:
                        # V = L L': solve with the triangular factor of L_t',
                        # whose condition number is the root of that of V
                        r_t = np.linalg.qr(cov_root[tested].T, mode="r")
                        z_t = np.linalg.solve(r_t.T, b_t)
                        wald = float(z_t @ z_t)
                    else:
                        # regress leaves the header F blank when the slopes
                        # have a singular covariance; sp.test drops instead
                        wald = wald_or_nan(b_t, v_t)
                except np.linalg.LinAlgError:
                    wald = np.nan
                q = len(tested)
                if np.isfinite(wald) and wald >= 0 and robust_key == "ewc":
                    # B cosine terms: the Wald statistic is Hotelling's
                    # T^2(q, B), and (B - q + 1) / (B q) W is F(q, B - q + 1)
                    df_ewc = ewc_df - q + 1
                    if df_ewc >= 1:
                        f_stat = wald * df_ewc / (ewc_df * q)
                        f_pvalue = float(stats.f.sf(f_stat, q, df_ewc))
                elif np.isfinite(wald) and wald >= 0:
                    f_stat = wald / q
                    f_pvalue = float(stats.f.sf(f_stat, q, df2))

        return {
            "params": params,
            "std_errors": std_errors,
            "var_cov": var_cov,
            "fitted_values": fitted_values,
            "residuals": residuals,
            "r_squared": r_squared,
            "adj_r_squared": adj_r_squared,
            "f_statistic": f_stat,
            "f_pvalue": f_pvalue,
            "nobs": n,
            "df_model": df_model,
            "df_resid": n - k,
            "rss": rss,
            "tss": tss,
            "ewc_df": ewc_df,
            "hac_bandwidth": hac_bw,
        }

    def _robust_cov_matrix(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        XtX_inv: np.ndarray,
        robust_type: str,
    ) -> np.ndarray:
        """Calculate heteroskedasticity-robust covariance matrix"""
        n, k = X.shape

        if robust_type == "hc0":
            # White (1980)
            weights = residuals**2
        elif robust_type == "hc1":
            # Degree of freedom correction
            weights = (n / (n - k)) * residuals**2
        elif robust_type == "hc2":
            # MacKinnon and White (1985)
            h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
            weights = residuals**2 / (1 - h)
        elif robust_type == "hc3":
            # Davidson and MacKinnon (1993)
            h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
            weights = residuals**2 / (1 - h) ** 2
        elif robust_type == "hc4":
            # Cribari-Neto (2004) [@cribari2004asymptotic]: the exponent grows with the leverage of
            # the observation relative to the average leverage k / n, capped
            # at 4, so high-leverage points are discounted harder than HC3.
            h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
            delta = np.minimum(4.0, n * h / k)
            weights = residuals**2 / (1 - h) ** delta
        else:
            raise ValueError(f"Unknown robust type: {robust_type}")

        # Sandwich estimator
        meat = (X * (weights)[:, None]).T @ X
        return np.asarray(XtX_inv @ meat @ XtX_inv, dtype=float)

    def _hac_cov_matrix(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        XtX_inv: np.ndarray,
        lags: Optional[int] = None,
    ) -> np.ndarray:
        """Calculate HAC (Newey-West) covariance matrix"""
        n, k = X.shape

        if lags is None:
            # Automatic lag selection (Newey-West rule)
            lags = int(np.floor(4 * (n / 100) ** (2 / 9)))

        # Calculate centered moments.  The HAC meat is intentionally
        # unnormalised so ``XtX_inv @ meat @ XtX_inv`` has the same scale as
        # HC and clustered covariance estimators.
        moments = X * residuals[:, np.newaxis]

        # Gamma_0 (contemporaneous covariance)
        gamma_0 = moments.T @ moments

        # Gamma_j for j = 1, ..., lags
        gamma_sum = gamma_0.copy()
        for j in range(1, lags + 1):
            gamma_j = moments[j:].T @ moments[:-j]
            weight = 1 - j / (lags + 1)  # Bartlett kernel
            gamma_sum += weight * (gamma_j + gamma_j.T)

        return np.asarray(XtX_inv @ gamma_sum @ XtX_inv, dtype=float)

    def _cluster_cov_matrix(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        XtX_inv: np.ndarray,
        cluster: pd.Series,
    ) -> np.ndarray:
        """Calculate clustered standard errors"""
        n, k = X.shape

        # Get unique clusters
        clusters = cluster.unique()
        n_clusters = len(clusters)

        # Calculate cluster sum of moments
        meat = np.zeros((k, k))
        for cluster_id in clusters:
            cluster_idx = cluster == cluster_id
            X_c = X[cluster_idx]
            resid_c = residuals[cluster_idx]
            moments_c = (X_c * resid_c[:, np.newaxis]).sum(axis=0)
            meat += np.outer(moments_c, moments_c)

        # Finite sample correction
        correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))

        return np.asarray(correction * XtX_inv @ meat @ XtX_inv, dtype=float)


class OLSRegression(BaseModel):
    """
    OLS regression model with comprehensive functionality
    """

    def __init__(
        self,
        formula: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        y: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        var_names: Optional[List[str]] = None,
        collinear: str = "omit",
    ) -> None:
        """
        Initialize OLS regression

        Parameters
        ----------
        formula : str, optional
            Regression formula (e.g., "y ~ x1 + x2")
        data : pd.DataFrame, optional
            Data containing variables
        y : np.ndarray, optional
            Dependent variable (alternative to formula)
        X : np.ndarray, optional
            Independent variables (alternative to formula)
        var_names : List[str], optional
            Variable names when using y, X directly
        collinear : {'omit', 'stata', 'raise', 'pinv'}, default 'omit'
            Rank-deficient design: omit the later member of each collinear
            set with a warning, omit by the rule of Stata's ``regress``
            (``'stata'``), raise :class:`NumericalInstability`, or keep
            every column and return the minimum-norm least-squares
            coefficients without inference
            (``'pinv'``, see :func:`regress`).
        """
        super().__init__()
        if collinear not in ("omit", "stata", "raise", "pinv"):
            raise MethodIncompatibility(
                "collinear must be 'omit', 'raise' or 'pinv', or 'stata'; got "
                f"{collinear!r}"
            )
        self.collinear = collinear

        self.formula = formula
        self.data = data
        self.y = y
        self.X = X
        self.var_names = var_names
        self._design_info = None
        self.estimator = OLSEstimator()

    def _resolve_weights(
        self,
        weights: Any,
        design_index: Optional[pd.Index],
    ) -> np.ndarray:
        """Resolve and validate analytic regression weights (Stata ``aweight``).

        Accepts a column name (resolved against ``self.data`` and aligned to the
        design's row index, so rows dropped for missing data stay aligned) or an
        array-like of length ``nobs``. Fails loudly on length mismatch, NaN/inf,
        or non-positive weights rather than silently producing wrong estimates.
        """
        if isinstance(weights, str):
            if self.data is None:
                raise ValueError(f"weights='{weights}' is not a column in the data.")
            if weights not in self.data.columns:
                raise ColumnNotFound.from_missing(
                    {"weights": weights},
                    list(self.data.columns),
                    message=f"weights='{weights}' is not a column in the data.",
                )
            col = self.data[weights]
            if design_index is not None:
                col = col.reindex(design_index)
            wv = np.asarray(col, dtype=float).ravel()
        else:
            wv = np.asarray(weights, dtype=float).ravel()
        if self.y is None:
            raise MethodIncompatibility(
                "OLS analytic weights cannot be resolved before y is prepared."
            )
        return _validate_analytic_weights(
            wv,
            self.y.shape[0],
            context="OLS analytic weights",
        )

    def _resolve_hac_panel(
        self, panel: Any, design_index: Optional[pd.Index]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Panel codes and integer periods of the rows that are estimated."""
        names = [panel] if isinstance(panel, str) else list(panel)
        if len(names) != 2 or not all(isinstance(c, str) for c in names):
            raise MethodIncompatibility(
                "regress: hac_panel takes the panel and the time column, "
                f"got {panel!r}.",
                recovery_hint="hac_panel=('firm', 'year').",
            )
        columns = list(cast(pd.DataFrame, self.data).columns)
        missing = [c for c in names if c not in columns]
        if missing:
            raise ColumnNotFound.from_missing(
                {f"hac_panel[{names.index(c)}]": c for c in missing},
                columns,
                message=f"regress: hac_panel column(s) {missing} are not in the data.",
            )
        if names[0] == names[1]:
            # Selecting the same column twice gives a frame with a repeated
            # label, and what pandas then does with it depends on its version.
            raise MethodIncompatibility(
                f"regress: {names[0]!r} is given as both the panel and the "
                "time column, so they do not identify the rows; a panel "
                "Newey-West estimator needs one row per unit and period.",
                recovery_hint="hac_panel=('firm', 'year').",
            )
        frame = self.data[names]
        if design_index is not None:
            frame = frame.reindex(design_index)
        if frame.isna().any().any():
            raise MethodIncompatibility(
                "regress: the hac_panel columns have missing values on rows "
                "that enter the regression.",
                recovery_hint="Drop those rows or fill the identifiers.",
            )
        ids = pd.factorize(frame[names[0]])[0]
        time = frame[names[1]]
        if pd.api.types.is_numeric_dtype(time) and np.all(
            np.asarray(time, dtype=float) == np.round(np.asarray(time, dtype=float))
        ):
            periods = np.asarray(time, dtype=np.int64)
        else:
            # dates and labels: consecutive distinct values are one period apart
            periods = pd.factorize(time, sort=True)[0].astype(np.int64)
        if pd.DataFrame({"i": ids, "t": periods}).duplicated().any():
            raise MethodIncompatibility(
                f"regress: {names[0]!r} and {names[1]!r} do not identify the "
                "rows; a panel Newey-West estimator needs one row per unit "
                "and period.",
                recovery_hint="Cluster on the unit instead, or aggregate.",
            )
        self._hac_n_periods = int(len(np.unique(periods)))
        return ids, periods

    def fit(
        self,
        robust: str = "nonrobust",
        cluster: Optional[str] = None,
        **kwargs: Any,
    ) -> EconometricResults:
        """
        Fit the OLS model

        Parameters
        ----------
        robust : str, default 'nonrobust'
            Type of standard errors
        cluster : str, optional
            Variable name for clustering
        **kwargs
            Additional options

        Returns
        -------
        EconometricResults
            Fitted model results
        """
        _weights_as = kwargs.pop("weights_as", None)
        # Prepare data
        design_index: Optional[pd.Index] = None
        if self.formula is not None and self.data is not None:
            y_df, X_df = create_design_matrices(self.formula, self.data)
            self._design_info = getattr(X_df, "design_info", None)
            design_index = y_df.index
            self.y = y_df.values.ravel()
            self.X = X_df.values
            self.var_names = list(X_df.columns)
            self.dependent_var = y_df.columns[0]
        elif self.y is not None and self.X is not None:
            self.dependent_var = "y"
        else:
            raise ValueError("Must provide either (formula, data) or (y, X)")

        self.y, self.X = _validate_ols_arrays(
            self.y, self.X, context="OLSRegression.fit"
        )
        if self.var_names is None:
            self.var_names = [f"x{i}" for i in range(self.X.shape[1])]
        elif len(self.var_names) != self.X.shape[1]:
            raise MethodIncompatibility(
                f"OLSRegression.fit: var_names has {len(self.var_names)} "
                f"entries but X has {self.X.shape[1]} columns"
            )

        # A rank-deficient design: omit the later member of each collinear set
        # (``collinear='omit'``, the default), choose as Stata's ``regress``
        # does (``'stata'``), or fail loudly (``collinear='raise'``). Never
        # return unidentified coefficients.
        collinear = getattr(self, "collinear", "omit")
        # 'pinv' finds the deficiency exactly as 'omit' does (so the two
        # agree on which designs are rank-deficient), fits the identified
        # reduced design, then puts every column back with the minimum-norm
        # coefficients. A full-rank design is fitted as usual.
        pinv_mode = collinear == "pinv"
        X_written, names_written = self.X, list(self.var_names)
        if pinv_mode:
            collinear = "omit"
        omitted: List[Dict[str, str]] = []
        order = _written_column_order(self.formula, self._design_info, self.X.shape[1])
        # written position of each column, kept in step with the omissions
        written_rank = {
            name: pos for pos, name in enumerate(names_written[i] for i in order)
        }
        if collinear in ("omit", "stata"):
            if collinear == "stata":
                scan_w = kwargs.get("weights", None)
                if scan_w is not None:
                    scan_w = self._resolve_weights(scan_w, design_index)
                drops = stata_omissions(self.X, self.var_names, scan_w)
                collinear = "omit"
            else:
                drops = [
                    (order[j], r)
                    for j, r in _collinear_omissions(
                        self.X[:, order], [self.var_names[i] for i in order]
                    )
                ]
            if drops:
                omitted = [
                    {"variable": self.var_names[j], "reason": r} for j, r in drops
                ]
                keep = [
                    j for j in range(self.X.shape[1]) if j not in {d[0] for d in drops}
                ]
                self.X = self.X[:, keep]
                self.var_names = [self.var_names[j] for j in keep]
        _detect_perfect_collinearity(self.X, self.var_names)

        # Resolve analytic regression weights (Stata ``aweight`` semantics).
        # These were previously accepted via **kwargs and *silently ignored*,
        # returning unweighted OLS — a fail-silently correctness bug. Now they
        # are resolved, validated, and threaded into the WLS kernel.
        if kwargs.get("weights", None) is not None:
            kwargs["weights"] = self._resolve_weights(kwargs["weights"], design_index)

        # Handle clustering
        cluster_var: Optional[pd.Series] = None
        if isinstance(cluster, (list, tuple)):
            # sp.regress handles cluster=[a, b] (two-way) before it gets
            # here; anything longer used to end in "unhashable type: 'list'".
            if len(cluster) == 1:
                cluster = cluster[0]
            else:
                raise MethodIncompatibility(
                    f"regress: cluster= takes one column, or two through "
                    f"sp.regress(cluster=[a, b]) for two-way clustering; got "
                    f"{len(cluster)} ({list(cluster)!r}).",
                    recovery_hint=(
                        "Cluster on one or two dimensions, or on their "
                        "interaction built as a single column."
                    ),
                    diagnostics={"cluster": list(cluster)},
                )
        if self.data is None and (
            cluster is not None or kwargs.get("hac_panel", None) is not None
        ):
            # The array interface has no frame to look a column name up in:
            # cluster= was dropped (classical standard errors came back) and
            # hac_panel= died on ``None.columns``.
            raise MethodIncompatibility(
                "OLSRegression(y=, X=).fit: cluster= and hac_panel= name "
                "columns of a DataFrame, and this model was built from arrays.",
                recovery_hint=(
                    "Build the model from a formula and data "
                    "(sp.regress('y ~ x', data, cluster='g'))."
                ),
                diagnostics={
                    "cluster": repr(cluster),
                    "hac_panel": repr(kwargs.get("hac_panel", None)),
                },
            )
        if cluster and self.data is not None:
            if cluster not in self.data.columns:
                raise ColumnNotFound.from_missing(
                    {"cluster": cluster},
                    list(self.data.columns),
                    message=f"cluster='{cluster}' is not a column in the data.",
                )
            cluster_var = self.data[cluster]
            if design_index is not None:
                if not cluster_var.index.is_unique and len(design_index) != len(
                    cluster_var
                ):
                    raise MethodIncompatibility(
                        "The data's row labels repeat and some rows are "
                        "incomplete, so the cluster ids cannot be matched to "
                        "the rows the fit kept.",
                        recovery_hint="Pass data.reset_index(drop=True).",
                    )
                if cluster_var.index.is_unique:
                    cluster_var = cluster_var.reindex(design_index)

        if kwargs.get("hac_panel", None) is not None:
            kwargs["hac_panel"] = self._resolve_hac_panel(
                kwargs["hac_panel"], design_index
            )

        # Estimate model
        while True:
            scan_order = sorted(
                range(len(self.var_names)),
                key=lambda j: written_rank.get(cast(List[str], self.var_names)[j], j),
            )
            try:
                results = self.estimator.estimate(
                    self.y,
                    self.X,
                    robust=robust,
                    cluster=cluster_var,
                    var_names=self.var_names,
                    scan_order=scan_order,
                    **kwargs,
                )
                break
            except NumericalInstability as exc:
                # A continuous exact dependence (``x3 = x1 + x2``) only shows
                # once the cross-product fit fails; omit its later member.
                diag = getattr(exc, "diagnostics", None) or {}
                multi = diag.get("collinear_columns")
                if (
                    collinear == "omit"
                    and multi
                    and all(o["variable"] in self.var_names for o in multi)
                ):
                    gone = {o["variable"] for o in multi}
                    omitted.extend(multi)
                    keep = [j for j, v in enumerate(self.var_names) if v not in gone]
                    self.X = self.X[:, keep]
                    self.var_names = [self.var_names[j] for j in keep]
                    continue
                dep = diag.get("linear_dependence")
                if (
                    collinear != "omit"
                    or not dep
                    or dep["target"] not in self.var_names
                ):
                    raise
                j = self.var_names.index(dep["target"])
                omitted.append(
                    {
                        "variable": dep["target"],
                        "reason": "linear combination of '"
                        + "', '".join(dep["basis"])
                        + "'",
                    }
                )
                self.X = np.delete(self.X, j, axis=1)
                self.var_names = [v for i, v in enumerate(self.var_names) if i != j]

        aliased: List[Dict[str, str]] = []
        if pinv_mode and omitted:
            aliased, omitted = omitted, []
            results = _minimum_norm_results(
                results,
                self.y,
                X_written,
                kwargs.get("weights", None),
                rank=self.X.shape[1],
            )
            self.X, self.var_names = X_written, names_written

        if omitted:
            warnings.warn(
                "regress: "
                + "; ".join(
                    f"note: {o['variable']} omitted because of collinearity "
                    f"({o['reason']})"
                    for o in omitted
                )
                + ". Pass collinear='raise' to fail instead.",
                UserWarning,
                stacklevel=3,
            )

        # Create results object
        params = pd.Series(results["params"], index=self.var_names)
        std_errors = pd.Series(results["std_errors"], index=self.var_names)

        # Surface the number of clusters so few-cluster inference risk is
        # machine-readable (result.violations()) and warned loudly at fit time,
        # mirroring sp.panel — cluster-robust SEs are unreliable with few
        # clusters (Cameron-Gelbach-Miller 2008).
        if cluster_var is not None:
            from ..core._agent_summary import (
                _FEW_CLUSTERS_MIN,
                FEW_CLUSTERS_HINT,
                few_treated_cluster_columns,
                warn_if_clusters_unequal,
            )

            n_clusters_obs = int(pd.Series(cluster_var).nunique())
            n_clusters_eff = warn_if_clusters_unequal(cluster_var, cluster)
            few_treated = few_treated_cluster_columns(
                self.X, self.var_names, cluster_var
            )
            # More than a few such columns is a hand-made set of cluster
            # dummies, not a treatment: record them, do not warn.
            for rec in few_treated if len(few_treated) <= 3 else ():
                side = min(rec["clusters_at_one"], rec["clusters_at_zero"])
                warnings.warn(
                    AssumptionWarning(
                        f"'{rec['variable']}' is a cluster-level 0/1 regressor "
                        f"with {rec['clusters_at_one']} cluster(s) at 1 and "
                        f"{rec['clusters_at_zero']} at 0. With {side} on one "
                        "side its cluster-robust standard error is too small "
                        "whatever the total number of clusters, and the wild "
                        "cluster bootstrap can stop rejecting altogether.",
                        recovery_hint=(
                            "For a difference-in-differences design use "
                            "sp.did_few_treated, which inverts a placebo "
                            "distribution built from the control clusters; "
                            "otherwise report the result as fragile. See "
                            "tests/reliability/few_clusters_results.json."
                        ),
                        diagnostics=dict(rec, n_clusters=n_clusters_obs),
                        alternative_functions=["sp.did_few_treated"],
                    ),
                    stacklevel=2,
                )
            # The same question for a 0/1 regressor that varies within its
            # treated clusters (a difference-in-differences dummy with the
            # unit and period effects written out as regressors).
            from ..core._agent_summary import warn_if_few_ever_treated

            few_treated = few_treated + warn_if_few_ever_treated(
                self.X,
                self.var_names,
                cluster_var,
                cluster,
                stacklevel=2,
                skip=[rec["variable"] for rec in few_treated],
            )
            if n_clusters_obs < _FEW_CLUSTERS_MIN:
                warnings.warn(
                    AssumptionWarning(
                        f"Only {n_clusters_obs} clusters (< {_FEW_CLUSTERS_MIN}) "
                        f"for cluster='{cluster}' — cluster-robust SEs are "
                        "downward-biased and t-tests over-reject with few "
                        "clusters.",
                        recovery_hint=FEW_CLUSTERS_HINT,
                        diagnostics={
                            "n_clusters": n_clusters_obs,
                            "threshold": _FEW_CLUSTERS_MIN,
                        },
                        alternative_functions=[
                            "sp.wild_cluster_bootstrap",
                            "sp.wild_cluster_ci_inv",
                        ],
                    ),
                    stacklevel=2,
                )

        model_info: Dict[str, Any] = {
            "model_type": "OLS",
            "method": "Least Squares",
            "robust": robust,
            "cluster": cluster,
        }
        if isinstance(self.formula, str):
            # the specification as written (RE4.4); predict / margins read it
            model_info["formula"] = self.formula
        if kwargs.get("weights", None) is not None:
            model_info["weighted"] = True
            from ..core._agent_summary import warn_if_weights_extreme

            _kind = str(robust).lower() if isinstance(robust, str) else "other"
            if cluster_var is not None:
                _kind = "cluster"
            elif _kind == "nonrobust":
                _kind = "classical"
            elif _kind == "robust":
                _kind = "hc1"
            model_info["n_effective_weights"] = warn_if_weights_extreme(
                kwargs["weights"], _kind, declared=_weights_as is not None
            )
            if _weights_as is not None:
                model_info["weights_as"] = _weights_as
        if omitted:
            model_info["omitted"] = omitted
        if aliased:
            # every column kept: the fit, not the individual coefficients,
            # is identified
            model_info["collinear"] = "pinv"
            model_info["rank"] = int(results["rank"])
            model_info["rank_deficient"] = True
            model_info["aliased"] = aliased
            model_info["inference"] = "unavailable"
            model_info["inference_reason"] = (
                "collinear='pinv': the design has rank "
                f"{results['rank']} with {len(names_written)} columns, so the "
                "minimum-norm coefficients are a convention, not identified "
                "estimates (aliased: " + ", ".join(a["variable"] for a in aliased) + ")"
            )
        coef_only = bool(kwargs.get("coef_only", False))
        if coef_only:
            model_info["coef_only"] = True
            model_info["inference"] = "unavailable"
            model_info["inference_reason"] = (
                "zero residual degrees of freedom: no residual variance exists"
                if results["df_resid"] == 0
                else "coef_only=True: no variance was estimated"
            )
        if cluster_var is not None:
            model_info["n_clusters"] = n_clusters_obs
            model_info["n_clusters_effective"] = n_clusters_eff
            if few_treated:
                model_info["few_treated_clusters"] = few_treated

        data_info = {
            "nobs": results["nobs"],
            "df_model": results["df_model"],
            "df_resid": results["df_resid"],
            "dependent_var": self.dependent_var,
            "fitted_values": results["fitted_values"],
            "residuals": results["residuals"],
            "X": self.X,
            "y": self.y,
            "var_cov": results.get("var_cov"),
            "var_names": self.var_names,
            # sums of squares on the scale the R-squared uses (weighted, with
            # analytic weights normalised to sum to N)
            "rss": float(results["rss"]),
            "tss": float(results["tss"]),
        }
        # The rows of ``data`` the fit used, and the analytic weights on
        # them: a variance computed afterwards on the stored design has to
        # align its cluster keys to these rows and weight the same way.
        if design_index is not None:
            data_info["sample_index"] = design_index
        if self._design_info is not None and self.data is not None:
            from ..postestimation._design import fitted_factor_levels

            # for predict(): which values of each factor the fit saw
            seen = fitted_factor_levels(self._design_info, self.data.columns)
            if seen:
                data_info["factor_levels"] = seen
        if kwargs.get("weights", None) is not None:
            data_info["analytic_weights"] = np.asarray(kwargs["weights"], dtype=float)
        if cluster_var is not None:
            # Stata ``regress, vce(cluster)``: t / F with G - 1 degrees of
            # freedom. p-values and intervals used t(N - K), which on 40
            # clusters and 1,200 observations understated a p-value by 17
            # orders of magnitude.
            data_info["df_inference"] = int(n_clusters_obs) - 1
        if results.get("hac_bandwidth") is not None:
            model_info["hac_bandwidth"] = float(results["hac_bandwidth"])
        if results.get("ewc_df"):
            # the EWC t ratio is t(nu) and the rescaled Wald is F(m, nu-m+1)
            data_info["df_inference"] = int(results["ewc_df"])
            data_info["hotelling_df"] = int(results["ewc_df"])

        rss_per_obs = results["rss"] / results["nobs"]
        if results["df_resid"] == 0:
            # an exact fit: the "residuals" are rounding error, and the
            # Gaussian likelihood on them is meaningless
            log_likelihood = aic = bic = np.nan
        elif rss_per_obs <= 0:
            log_likelihood = np.inf
            aic = -np.inf
            bic = -np.inf
        else:
            log_likelihood = (
                -0.5 * results["nobs"] * (np.log(2 * np.pi * rss_per_obs) + 1)
            )
            # -2 log L + 2k and -2 log L + k log N with k the number of
            # coefficients: Stata's `estat ic`. (R's AIC() counts the error
            # variance as one more parameter.)
            n_coef = int(results["rank"]) if aliased else len(params)
            aic = -2.0 * log_likelihood + 2 * n_coef
            bic = -2.0 * log_likelihood + np.log(results["nobs"]) * n_coef

        diagnostics = {
            "R-squared": results["r_squared"],
            "Adj. R-squared": results["adj_r_squared"],
            "F-statistic": results["f_statistic"],
            "Prob (F-statistic)": results["f_pvalue"],
            "Log-Likelihood": log_likelihood,
            "AIC": aic,
            "BIC": bic,
        }
        # Stata's e(rmse): sqrt(RSS / residual df). With weights the RSS is
        # the weighted one, weights normalised to sum to N, which is what
        # Stata reports for [aw=] and [pw=].
        _df_r = data_info.get("df_resid")
        if _df_r and np.isfinite(_df_r) and _df_r > 0:
            diagnostics["Root MSE"] = float(np.sqrt(results["rss"] / _df_r))

        fitted_result = EconometricResults(
            params=params,
            std_errors=std_errors,
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )

        self._results = fitted_result
        self.is_fitted = True
        return fitted_result

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        alpha: float = 0.05,
        return_df: bool = False,
    ) -> "np.ndarray | pd.DataFrame":
        """Generate predictions from the fitted OLS model.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data at which to predict. If ``None``, returns the
            in-sample fitted values.
        what : {"mean", "confidence", "prediction"}, default "mean"
            - ``"mean"`` — point predictions only (default).
            - ``"confidence"`` — point + ``(1-alpha)`` confidence interval
              for the conditional mean ``E[y | x]``.
            - ``"prediction"`` — point + ``(1-alpha)`` prediction interval
              for a new observation (wider than the CI by ``sqrt(sigma^2)``).
        alpha : float, default 0.05
            Significance level for the interval.
        return_df : bool, default False
            Return a DataFrame with columns ``["yhat", "lower", "upper"]``.
            Ignored (forces True) when ``what != "mean"``.

        Returns
        -------
        np.ndarray or pd.DataFrame
            Point predictions, optionally with interval columns.
        """
        if not self.is_fitted:
            raise MethodIncompatibility(
                "Model must be fitted before prediction.",
                recovery_hint="Call fit() before predict().",
                diagnostics={"is_fitted": False},
            )
        assert self._results is not None  # guaranteed by is_fitted
        valid_what = {"mean", "confidence", "prediction"}
        if not isinstance(what, str) or what not in valid_what:
            raise MethodIncompatibility(
                "`what` must be 'mean', 'confidence', or 'prediction'; "
                f"got {what!r}.",
                recovery_hint="Choose one of: mean, confidence, prediction.",
                diagnostics={"what": repr(what), "valid": sorted(valid_what)},
            )
        if what != "mean":
            try:
                alpha = float(alpha)
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    "`alpha` must be a finite number in the open interval (0, 1).",
                    recovery_hint=(
                        "Use alpha=0.05 for 95% intervals, or another value "
                        "strictly between 0 and 1."
                    ),
                    diagnostics={"alpha": repr(alpha)},
                ) from exc
            if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
                raise MethodIncompatibility(
                    "`alpha` must be a finite number in the open interval (0, 1).",
                    recovery_hint=(
                        "Use alpha=0.05 for 95% intervals, or another value "
                        "strictly between 0 and 1."
                    ),
                    diagnostics={"alpha": repr(alpha)},
                )

        # In-sample path
        if data is None:
            yhat = np.asarray(self._results.fitted_values()).ravel()
            if what == "mean" and not return_df:
                return yhat
            # Fall through to interval machinery using the training design X.
            if self.X is None:
                raise MethodIncompatibility(
                    "Model design matrix is unavailable for prediction.",
                    recovery_hint="Refit the model before calling predict().",
                    diagnostics={"missing_state": "X"},
                )
            X_new = np.asarray(self.X, dtype=float)
        else:
            if self.formula is None:
                raise MethodIncompatibility(
                    "Out-of-sample prediction requires the model to have been fit "
                    "with a formula (not raw y, X arrays).",
                    recovery_hint=(
                        "Fit OLSRegression with formula=... and data=..., or "
                        "call predict() without new data for in-sample fitted values."
                    ),
                    diagnostics={"formula": None},
                )
            # Build X from the RHS of the formula. patsy's dmatrices() wants
            # the LHS variable present in `data`; at prediction time we only
            # have the regressors, so use dmatrix on the RHS only.
            from patsy import PatsyError, build_design_matrices, dmatrix

            if self.var_names is None:
                raise MethodIncompatibility(
                    "Model variable names are unavailable; refit the model "
                    "before out-of-sample prediction.",
                    recovery_hint=(
                        "Refit OLSRegression with a formula-backed design before "
                        "calling predict(data=...)."
                    ),
                    diagnostics={"missing_state": "var_names"},
                )
            var_names = list(self.var_names)
            # pandas >= 3.0 string columns are StringDtype, which patsy cannot
            # sniff; coerce to object so prediction rebuilds the same design.
            data = _coerce_string_extension_dtypes(
                data,
                (
                    self._design_info
                    if self._design_info is not None
                    else self.formula.split("~", 1)[1]
                ),
            )
            try:
                if self._design_info is not None:
                    X_df = build_design_matrices(
                        [self._design_info],
                        data,
                        return_type="dataframe",
                    )[0]
                else:
                    from ..core.utils import formula_eval_env, r_formula_idioms

                    rhs = r_formula_idioms(self.formula.split("~", 1)[1].strip())

                    X_df = dmatrix(
                        rhs,
                        data,
                        eval_env=formula_eval_env(),
                        return_type="dataframe",
                    )
            except (PatsyError, KeyError, ValueError) as exc:
                if isinstance(exc, PatsyError):
                    from ..core.utils import raise_if_formula_names_missing

                    raise_if_formula_names_missing(
                        self.formula.split("~", 1)[1],
                        data,
                        exc,
                        context="predict: the prediction design matrix",
                    )
                raise MethodIncompatibility(
                    "Could not build prediction design matrix from new data.",
                    recovery_hint=(
                        "Check that new data contains the formula regressors "
                        "and only categorical levels seen during model fitting."
                    ),
                    diagnostics={"formula": self.formula, "error": str(exc)},
                ) from exc
            missing = [nm for nm in var_names if nm not in X_df.columns]
            if missing:
                raise MethodIncompatibility(
                    f"New data is missing columns produced by the formula: {missing}",
                    recovery_hint=(
                        "Use data compatible with the fitted formula design, "
                        "or refit the model with the desired design."
                    ),
                    diagnostics={"missing_columns": missing},
                )
            X_new = np.asarray(X_df[var_names].values, dtype=float)
            params = np.asarray(self._results.params)
            yhat = X_new @ params

        if what == "mean" and not return_df:
            return yhat
        if what == "mean":
            return pd.DataFrame({"yhat": yhat})

        params = np.asarray(self._results.params)
        # Covariance of the estimated coefficients
        cov_source = (
            self._results.data_info.get("cov_params", None)
            if hasattr(self._results, "data_info")
            else None
        )
        if cov_source is None and hasattr(self._results, "data_info"):
            cov_source = self._results.data_info.get("var_cov", None)
        if cov_source is not None:
            cov = np.asarray(cov_source, dtype=float)
        else:
            # Reconstruct from std_errors (diagonal approximation if full cov missing)
            se = np.asarray(self._results.std_errors)
            cov = np.diag(se**2)
        if cov.shape != (params.shape[0], params.shape[0]):
            raise MethodIncompatibility(
                "Coefficient covariance matrix shape does not match model "
                "parameters.",
                recovery_hint=(
                    "Refit the model or provide a result object with a square "
                    "covariance matrix aligned to params."
                ),
                diagnostics={
                    "covariance_shape": list(cov.shape),
                    "n_parameters": int(params.shape[0]),
                },
            )

        # var(x' beta) = x' Σ x
        var_mean = np.einsum("ij,jk,ik->i", X_new, cov, X_new)
        var_mean = np.maximum(var_mean, 0.0)
        se_mean = np.sqrt(var_mean)

        df_resid = self._results.data_info.get("df_resid", np.inf)
        t_crit = stats.t.ppf(1 - alpha / 2, df_resid)

        if what == "confidence":
            lower = yhat - t_crit * se_mean
            upper = yhat + t_crit * se_mean
        elif what == "prediction":
            sigma2 = self._results.diagnostics.get("sigma2", None)
            if sigma2 is None:
                # fall back to residual variance
                e = np.asarray(self._results.data_info.get("residuals", []))
                sigma2 = float(e @ e) / df_resid if len(e) else 0.0
            se_pred = np.sqrt(var_mean + float(sigma2))
            lower = yhat - t_crit * se_pred
            upper = yhat + t_crit * se_pred
        else:
            raise MethodIncompatibility(
                "`what` must be 'mean', 'confidence', or 'prediction'; "
                f"got {what!r}.",
                recovery_hint="Choose one of: mean, confidence, prediction.",
                diagnostics={"what": repr(what)},
            )

        out = pd.DataFrame({"yhat": yhat, "lower": lower, "upper": upper})
        return out


def _sample_codes(base: Any, data: pd.DataFrame, column: str) -> np.ndarray:
    """Integer codes of ``data[column]`` on the rows ``base`` was fitted on.

    The fit drops rows with a missing value in the formula; a cluster key
    taken from ``data`` positionally would then belong to other rows.
    """
    if column not in data.columns:
        raise ColumnNotFound.from_missing(
            {"cluster": column},
            list(data.columns),
            message=f"cluster='{column}' is not a column in the data.",
        )
    keys = data[column]
    idx = (getattr(base, "data_info", None) or {}).get("sample_index")
    if idx is not None and len(idx) != len(data):
        keys = keys.loc[idx]
    if keys.isna().any():
        raise MethodIncompatibility(
            f"cluster='{column}' has missing values on the estimation sample.",
            recovery_hint=f"Drop the rows where {column!r} is missing first.",
        )
    codes = np.asarray(pd.Categorical(keys).codes)
    if len(codes) != len(base.data_info["y"]):
        raise MethodIncompatibility(
            f"cluster='{column}' cannot be aligned to the estimation sample "
            f"({len(codes)} keys for {len(base.data_info['y'])} fitted rows).",
            recovery_hint="Give the data a unique index, or drop missing rows "
            "before calling sp.regress.",
        )
    return codes


def _weighted_hc2_dfadjust(
    formula: str, data: pd.DataFrame, weights: Any, weights_as: Any, collinear: str
) -> EconometricResults:
    """``regress [aw=w], vce(hc2, dfadjust)``, and ``[pw=w]``."""
    from ._hc2_dof import weighted_hc2_dof

    rows = data.reset_index(drop=True)
    base = regress(
        formula=formula, data=rows, robust="hc2", collinear=collinear, weights=weights
    )
    di = dict(base.data_info)
    position = np.asarray(di["sample_index"])
    raw = np.asarray(di["analytic_weights"], dtype=float)
    scale = float(raw.mean())
    counts = w = raw / scale  # [aw=]: sums to N
    if weights_as == "sampling":
        counts = raw
        if abs(scale - 1.0) > 0.01:
            warnings.warn(
                "regress: Stata's degrees of freedom for [pw=w], vce(hc2, "
                "dfadjust) grow with the unit of the weights, which average "
                f"{scale:.4g} here. Divide the weights by their mean, "
                "or pass weights_as='analytic', for degrees of freedom that "
                "do not depend on it.",
                StatsPAIWarning,
                stacklevel=3,
            )
    V, dof = weighted_hc2_dof(
        np.asarray(di["X"], dtype=float),
        np.asarray(di["y"], dtype=float).ravel(),
        w,
        counts,
    )
    names = list(base.params.index)
    se = np.sqrt(np.diag(V))
    di["sample_index"] = data.index[position]
    di["var_cov"] = V
    di["df_resid"] = float(len(w) - len(names))
    di.pop("df_inference", None)
    di["df_by_coefficient"] = {n: float(v) for n, v in zip(names, dof)}
    info = dict(base.model_info)
    info.update(
        se_type="HC2",
        vcov_type="HC2, Bell-McCaffrey degrees of freedom",
        cluster=None,
        dfadjust=True,
        weights=weights if isinstance(weights, str) else "array",
    )
    if weights_as is not None:
        info["weights_as"] = weights_as
    diagnostics = dict(base.diagnostics)
    diagnostics["satterthwaite_dof"] = dict(di["df_by_coefficient"])
    from ..output._lineage import attach_provenance

    return attach_provenance(  # type: ignore[no-any-return]
        EconometricResults(
            params=base.params.copy(),
            std_errors=pd.Series(se, index=names),
            model_info=info,
            data_info=di,
            diagnostics=diagnostics,
        ),
        function="sp.regress",
        params={
            "formula": formula,
            "robust": "hc2",
            "dfadjust": True,
            "weights": weights if isinstance(weights, str) else "<array>",
            "weights_as": weights_as,
        },
        data=data,
    )


def _record_kernel_hac(result: EconometricResults, opts: Dict[str, Any]) -> None:
    """Write the kernel, bandwidth and prewhitening of a kernel-HAC fit."""
    mi = result.model_info
    bw = mi.get("hac_bandwidth")
    mi["hac_kernel"] = opts["kernel"]
    mi["hac_bandwidth_rule"] = opts["rule"]
    mi["hac_prewhite"] = int(opts["prewhite"])
    # Bartlett and Parzen weights vanish from lag S on; QS never does; the
    # truncated kernel keeps lags up to S itself
    mi["hac_lags"] = (
        int(np.ceil(bw) - 1)
        if bw is not None and opts["kernel"] in ("bartlett", "parzen")
        else (
            int(np.floor(bw))
            if bw is not None and opts["kernel"] == "truncated"
            else None
        )
    )
    name = {
        "bartlett": "Bartlett",
        "parzen": "Parzen",
        "qs": "quadratic spectral",
        "truncated": "truncated",
    }
    label = f"HAC ({name[opts['kernel']]} kernel, bandwidth {bw:.4g}"
    if opts["rule"] != "fixed":
        label += f" by {opts['rule']}"
    if opts["prewhite"]:
        label += f", VAR({int(opts['prewhite'])}) prewhitening"
    mi["vcov_type"] = label + ")"


def _refuse_weights(weights: Any, what: str) -> None:
    """``weights=`` with a variance that would ignore them is an error."""
    if weights is not None:
        raise MethodIncompatibility(
            f"regress: weights= is not implemented with {what}.",
            recovery_hint="Use vce='hc1', cluster=, vce='cr2' or two-way "
            "clustering with weights, or drop weights=.",
            diagnostics={"vce": what},
        )


def _minimum_norm_results(
    results: Dict[str, Any],
    y: np.ndarray,
    X: np.ndarray,
    weights: Optional[np.ndarray],
    rank: int,
) -> Dict[str, Any]:
    """Put every column of a rank-deficient design back into a fit.

    ``results`` is the fit of the identified reduced design, whose fitted
    values, sums of squares, R-squared and degrees of freedom (``n - rank``)
    belong to the column space and are kept. The coefficients become the
    minimum-norm least-squares solution on all of ``X`` (``pinv(X) @ y``, on
    the ``sqrt(w)``-scaled design under analytic weights, the statsmodels
    ``OLS.fit(method='pinv')`` convention), from the singular value
    decomposition truncated at ``rank``. No variance is reported: the
    individual coefficients are not identified.
    """
    Xw = np.asarray(X, dtype=float)
    yw = np.asarray(y, dtype=float)
    if weights is not None:
        sw = np.sqrt(np.asarray(weights, dtype=float))
        Xw = Xw * sw[:, None]
        yw = yw * sw
    U, s, Vt = np.linalg.svd(Xw, full_matrices=False)
    params = Vt[:rank].T @ ((U[:, :rank].T @ yw) / s[:rank])
    k = X.shape[1]
    out = dict(results)
    fitted = np.asarray(X, dtype=float) @ params
    out.update(
        params=params,
        std_errors=np.full(k, np.nan),
        var_cov=np.full((k, k), np.nan),
        fitted_values=fitted,
        residuals=np.asarray(y, dtype=float) - fitted,
        rank=int(rank),
    )
    return out


_NONROBUST_SPELLINGS = ("nonrobust", "false", "none", "ols", "oim", "iid", "classical")


def _refuse_coef_only_variance_options(**opts: Any) -> None:
    """``coef_only=True`` estimates no variance: refuse every option that
    only chooses one, rather than accept it and return NaN for it."""
    robust = opts.pop("robust")
    pinv = bool(opts.pop("pinv", False))
    asked = []
    if robust is not False and str(robust).lower() not in _NONROBUST_SPELLINGS:
        asked.append(f"robust={robust!r}")
    defaults = {"hac_small": False, "dfadjust": False}
    for name, value in opts.items():
        if value is not None and value is not defaults.get(name, None):
            asked.append(f"{name}={value!r}")
    if asked and pinv:
        raise MethodIncompatibility(
            "regress(collinear='pinv') reports no variance when the design is "
            "rank-deficient and the classical one otherwise, so it cannot be "
            "combined with " + ", ".join(asked) + ".",
            recovery_hint=(
                "Drop the variance options, or use collinear='omit' (the "
                "default), which keeps an identified set of columns and "
                "supports every variance estimator."
            ),
            diagnostics={"conflicting_options": asked},
        )
    if asked:
        raise MethodIncompatibility(
            "regress(coef_only=True) returns coefficients without a variance, "
            "so it cannot be combined with " + ", ".join(asked) + ".",
            recovery_hint=(
                "Drop the variance options, or drop coef_only=True when the "
                "design leaves residual degrees of freedom."
            ),
            diagnostics={"conflicting_options": asked},
        )


#: Rows the expanded design of a frequency-weighted fit may hold
#: (``sum(w)`` times the number of columns of ``data``).
_FREQUENCY_EXPANSION_MAX_CELLS = 200_000_000


def _frequency_weight_counts(weights: Any, data: pd.DataFrame) -> np.ndarray:
    """The integer count of every row of ``data`` under ``[fw=]`` weights."""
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
            "regress: frequency weights must be numeric.",
            recovery_hint="Pass a column of non-negative whole numbers.",
        ) from exc
    if w.shape[0] != len(data):
        raise MethodIncompatibility(
            f"regress: weights length ({w.shape[0]}) does not match the "
            f"number of rows of data ({len(data)}).",
            recovery_hint="Pass one weight per row of data, or a column name.",
        )
    if not np.isfinite(w).all():
        raise DataInsufficient(
            "regress: frequency weights contain NaN or infinite values.",
            recovery_hint="Drop or impute the rows with a missing weight.",
            diagnostics={"n_bad": int((~np.isfinite(w)).sum())},
        )
    if (w < 0).any() or not np.array_equal(w, np.round(w)):
        bad = (w < 0) | (w != np.round(w))
        raise MethodIncompatibility(
            "regress: frequency weights (weights_as='frequency', Stata "
            "[fw=]) must be non-negative whole numbers, the number of "
            f"identical observations a row stands for; {int(bad.sum())} "
            "value(s) are negative or fractional.",
            recovery_hint=(
                "Use weights_as='analytic' for precision weights or "
                "weights_as='sampling' for sampling / inverse-probability "
                "weights."
            ),
            diagnostics={
                "n_negative": int((w < 0).sum()),
                "n_fractional": int((w != np.round(w)).sum()),
            },
        )
    if not (w > 0).any():
        raise DataInsufficient(
            "regress: every frequency weight is zero, so the sample is empty.",
            recovery_hint="Pass a weight column with positive counts.",
        )
    return w.astype(np.int64)


def _regress_frequency(
    formula: str,
    data: pd.DataFrame,
    weights: Any,
    *,
    robust: Any,
    hac_panel: Optional[Sequence[str]],
    options: Dict[str, Any],
) -> EconometricResults:
    """``regress y x [fw=w]``: the regression on the expanded rows.

    A frequency weight says a row stands for ``w`` identical observations,
    so every number Stata reports under ``[fw=]`` (coefficients, ``N``,
    residual degrees of freedom, the classical, HC and cluster-robust
    variances, R-squared, F, the information criteria) is the one the data
    with each row repeated ``w`` times gives. The fit is made on exactly
    that design, which keeps every variance option and everything computed
    afterwards from the stored design consistent with ``nobs``.
    """
    counts = _frequency_weight_counts(weights, data)
    kind = str(robust).strip().lower()
    serial = [name for name in ("hac", "newey", "ewc") if kind.startswith(name)]
    if serial or hac_panel is not None or options.get("hac_lags") is not None:
        raise MethodIncompatibility(
            "regress: frequency weights cannot be combined with a HAC or EWC "
            "variance. Those read the rows as one series in time order, and "
            "repeated copies of a row have no order (Stata's newey refuses "
            "[fw=] too).",
            recovery_hint=(
                "Use robust='hc1' or cluster=, or expand the data yourself "
                "in the time order you mean."
            ),
            diagnostics={"robust": repr(robust), "weights_as": "frequency"},
        )
    n_obs = int(counts.sum())
    if n_obs * max(data.shape[1], 1) > _FREQUENCY_EXPANSION_MAX_CELLS:
        raise MethodIncompatibility(
            f"regress: the frequency weights sum to {n_obs:,} observations; "
            f"with {data.shape[1]} columns the expanded design is too large "
            "to hold in memory.",
            recovery_hint=(
                "Pass only the columns the regression uses (data[[...]]), or "
                "aggregate further and use sp.feols on the cell means."
            ),
            diagnostics={"n_obs": n_obs, "n_columns": int(data.shape[1])},
        )
    source = np.repeat(np.arange(len(data)), counts)
    expanded = data.iloc[source].reset_index(drop=True)
    result = regress(formula, expanded, robust=robust, hac_panel=None, **options)
    used = np.asarray(result.data_info.get("sample_index", expanded.index))
    rows = source[used]
    result.model_info["weights_as"] = "frequency"
    result.model_info["weighted"] = True
    if isinstance(weights, str):
        result.model_info["weights"] = weights
    # nobs is the sum of the frequencies (Stata e(N)); n_rows the rows of
    # ``data`` behind them
    result.model_info["n_rows"] = int(np.unique(rows).size)
    # the row of ``data`` (its label) each observation of the design copies
    result.data_info["frequency_source_index"] = data.index[rows]
    # the record of the inner fit describes the expanded frame; replace it
    # with the call that was made (attach_provenance does not raise)
    from ..output._lineage import attach_provenance

    previous = getattr(getattr(result, "_provenance", None), "params", None) or {}
    attach_provenance(
        result,
        function="sp.regress",
        params={
            **dict(previous),
            "weights": weights if isinstance(weights, str) else "<array>",
            "weights_as": "frequency",
        },
        data=data,
        overwrite=True,
    )
    return result  # type: ignore[no-any-return]


@records_call("regress")
@accepts_aliases(vce="robust")
@checks_input("regress", outcome=("formula",))
@markout_clusters
def regress(
    formula: str,
    data: pd.DataFrame,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    weights: Optional[Any] = None,
    *,
    vce: Optional[str] = None,
    vcov: Optional[Any] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    collinear: str = "omit",
    hac_lags: Optional[Union[int, str]] = None,
    hac_small: bool = False,
    hac_panel: Optional[Sequence[str]] = None,
    ewc_df: Optional[int] = None,
    dfadjust: bool = False,
    weights_as: Optional[str] = None,
    design: Optional[Any] = None,
    missing: MissingPolicy = "drop",
    coef_only: bool = False,
    hac_kernel: str = "bartlett",
    hac_bandwidth: Optional[Union[float, str]] = None,
    hac_prewhite: int = 0,
    cluster_df: str = "min",
    convention: Optional[Literal["stata", "clubsandwich"]] = None,
    **kwargs: Any,
) -> EconometricResults:
    """
    Convenient function for OLS regression

    Parameters
    ----------
    formula : str
        Regression formula
    data : pd.DataFrame
        Data containing variables
    robust : str, default 'nonrobust'
        Type of standard errors ('nonrobust', 'hc0'–'hc4', 'hac', 'ewc';
        case-insensitive). ``'hac'`` is Newey-West; its p-values and
        confidence intervals use t critical values with ``N - K`` degrees
        of freedom, as Stata ``newey`` reports (not the normal
        distribution). ``'ewc'`` is the equal-weighted cosine estimator of
        Lazarus, Lewis, Stock and Watson (2018), with t and F critical
        values whose degrees of freedom are the number of cosine terms: in
        time-series regressions it rejects a true null much less often than
        Newey-West with a short lag length. ``'newey'`` is Stata's
        ``newey``: ``'hac'`` with ``hac_small=True`` (the ``N / (N - K)``
        factor), so ``robust='newey', hac_lags=2`` reproduces
        ``newey y x, lag(2)``.
    cluster : str or list of two str, optional
        Variable name for clustering (CR1: the ``G/(G - 1) * (N - 1)/(N - K)``
        factor of Stata ``vce(cluster)``). ``vce='cr0'`` (or
        ``vcov={'CR0': 'g'}``) drops that factor: R
        ``sandwich::vcovCL(type='HC0', cadjust=FALSE)`` and
        ``plm::vcovHC``; ``sp.feols(..., vcov={'CRV1': 'g'},
        ssc={'k_adj': False, 'G_adj': False})`` is the same estimator in
        the fixest vocabulary. A list of two names gives two-way
        clustering by inclusion-exclusion, with the whole meat scaled by
        ``G_min/(G_min - 1) * (N - 1)/(N - K)`` (``vcemway, vmcfactor(minimum)``,
        reghdfe). ``cluster_df='per_term'`` gives Stata 18's
        ``regress, vce(cluster a b)`` (and ``vcemway``'s default) instead.
    cluster_df : {'min', 'per_term'}, default 'min'
        Small-sample factor of two-way clustering. ``'min'`` scales all three
        inclusion-exclusion terms by ``G_min/(G_min - 1)``; ``'per_term'``
        scales each by its own ``G/(G - 1)`` (the intersection's ``G`` is
        its number of non-empty cells), as Stata 18 ``regress, vce(cluster
        a b)``, ``vcemway`` and R ``sandwich::vcovCL(multi0=FALSE)`` do.
        Both use ``(N - 1)/(N - K)`` and t inference on ``G_min - 1``
        degrees of freedom. One-way clustering is the same either way.
    convention : {'stata', 'clubsandwich'}, optional
        Which form of a bias-reduced cluster variance to report, where
        Stata and R ``clubSandwich`` define it differently.
        ``vce='cr3'`` (alias ``'jackknife'``): the default is
        ``sum_g (b_(g) - b)(b_(g) - b)'``, clubSandwich's CR3;
        ``'stata'`` multiplies it by ``(G - 1)/G``, as ``regress,
        vce(jackknife, cluster(g) mse)`` does. ``vce='cr2'`` with
        ``weights=``: the default applies the adjustment to the
        ``sqrt(w)``-scaled design, as Stata's ``vce(hc2 g)`` with ``[aw=]``;
        ``'clubsandwich'`` is the symmetric Pustejovsky-Tipton form,
        ``vcovCR(type = "CR2", inverse_var = TRUE)``. Both are unbiased
        under the working model. In the other cells the two programs agree
        and the argument changes nothing. Only with ``vce='cr2'`` /
        ``'cr3'`` and without ``dfadjust=True``.
    weights : str or array-like, optional
        Analytic regression weights (Stata ``aweight`` semantics). Pass a
        column name or an array of length ``nobs``. Fits WLS — point
        estimates, classical / HC1-HC3 / clustered / CR2 SEs and R² match
        ``regress y x [aw=w]``. Also honoured by ``vce='cr3'`` and two-way
        clustering; refused with ``vce='wild'`` and ``vce='conley'``, which
        do not implement them. A row with a missing or
        zero weight leaves the sample with a warning, as in Stata; negative
        and infinite weights are refused.
    weights_as : {'analytic', 'frequency', 'sampling'}, optional
        What the weights are. ``'analytic'`` (Stata ``[aw=]``) is what
        ``weights=`` alone already means: precisions, with the classical
        weighted variance. ``'sampling'`` (Stata ``[pw=]``) is for sampling
        and inverse-probability weights: the same coefficients with the
        HC1 variance, unless ``robust=`` / ``vce=`` / ``cluster=`` asks for
        another. Saying which also silences the warning about dispersed
        weights under the classical variance. ``'frequency'`` (Stata
        ``[fw=]``) is for counts: a row stands for ``w`` identical
        observations, and the result is the regression on the data with
        every row repeated ``w`` times, whatever variance is asked for.
        ``nobs`` is the sum of the weights, the residual degrees of freedom
        are ``sum(w) - k``, and the stored design, residuals and fitted
        values have one row per observation
        (``data_info['frequency_source_index']`` gives the row of ``data``
        each one copies, ``model_info['n_rows']`` the number of rows
        used). The weights must be non-negative whole numbers; rows of
        weight zero leave the sample. Not available with ``robust='hac'``
        or ``'ewc'``.
    vcov : str or dict, optional
        pyfixest/``fixest``-style variance specification, accepted as a
        canonical alias so the same spelling works across ``sp.regress``
        and ``sp.feols``: ``"iid"`` / ``"hetero"`` / ``"HC0"``–``"HC3"``,
        or a cluster dict such as ``{"CRV1": "firm"}`` (``CRV2`` /
        ``CRV3`` select the matching small-sample correction). Mutually
        exclusive with ``robust`` / ``cluster`` / ``vce``.
    hac_lags : int or 'nw1994', optional
        With ``robust='hac'``: the number of autocovariances in the
        Newey-West (Bartlett kernel) estimator, Stata's ``newey, lag(#)``
        and R's ``sandwich::NeweyWest(lag = #)``. Default: the fixed rule
        ``floor(4 * (T / 100) ** (2 / 9))``. ``'nw1994'`` chooses the lag
        from the data, ``floor`` of the Newey and West (1994) plug-in
        bandwidth (intercept score left out), which is R
        ``NeweyWest(lag = NULL)``; R's ``NeweyWest`` prewhitens by
        default, so add ``hac_prewhite=1`` to reproduce its default call.
        The rows must be in time order. Stock and Watson's truncation
        parameter ``m = 0.75 * T ** (1 / 3)`` corresponds to
        ``hac_lags = m - 1``.
    hac_small : bool, default False
        With ``robust='hac'``: multiply the covariance by ``N / (N - K)``,
        as Stata's ``newey`` and ``sandwich::NeweyWest(adjust = TRUE)`` do.
        The default (no factor) is ``NeweyWest(adjust = FALSE)`` and
        statsmodels' ``cov_type='HAC'``.
    hac_panel : (str, str), optional
        With ``robust='hac'`` on panel data: the unit and the time column.
        Autocovariances are then taken within units only, at exact time
        lags (a gap in a unit's series breaks the pairing), and the rows
        need not be sorted. This is Stata's ``newey y x, lag(#) force``
        after ``xtset`` and, without ``hac_small``, ``plm::vcovNW`` on a
        panel without gaps. The default lag rule uses the number of
        periods for ``T``. Without ``hac_panel`` the rows are read as one
        time series, which on stacked panel data pairs the last period of
        one unit with the first of the next.
    dfadjust : bool, default False
        With ``robust='hc2'``, or ``vce='cr2'`` and ``cluster=``: refer each
        coefficient to a t distribution with its own Bell and McCaffrey
        (2002) degrees of freedom, as Stata 18 ``regress, vce(hc2,
        dfadjust)`` and ``vce(hc2 clustvar, dfadjust)`` do. The standard
        errors are unchanged; p-values and intervals widen when few
        observations (or clusters) carry the regressor's variation, which
        is when the usual ``n - k`` or ``G - 1`` is too optimistic. The
        degrees of freedom are in ``diagnostics['satterthwaite_dof']``.
        With ``weights=`` and ``cluster=`` both are computed on the
        weighted design, as Stata's ``regress [aw=w], vce(hc2 clustvar,
        dfadjust)``. Without clusters the weighted numbers are those of
        ``regress [aw=w], vce(hc2, dfadjust)``, and of ``[pw=w]`` with
        ``weights_as='sampling'``. Stata's degrees of freedom under
        ``[pw=]`` grow with the unit the weights are in (ten times the
        weights, about ten times the degrees of freedom); a warning says so
        when the weights do not average one.
    ewc_df : int, optional
        With ``robust='ewc'``: the number of cosine terms ``nu``, which is
        also the degrees of freedom of the t distribution used for p-values
        and intervals. Default ``floor(0.4 * T ** (2 / 3))``. The rows must
        be in time order. Joint tests through :func:`statspai.test` use the
        rescaled statistic ``(nu - m + 1) / (nu * m) * W``, which is
        ``F(m, nu - m + 1)``.
    conley_lat, conley_lon : str, optional
        With ``vce='conley'``: the latitude and longitude columns, in
        degrees. Required for that ``vce`` and ignored otherwise.
    conley_cutoff : float, optional
        With ``vce='conley'``: the distance cutoff in km for the Conley
        spatial HAC standard errors (uniform kernel, Stata ``acreg``'s
        planar 111 km-per-degree distance). Required for that ``vce``.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows). The coefficients are weighted least squares
        with the design weights and the covariance is the survey
        linearisation sandwich over strata, PSUs and the finite population
        correction -- R ``svyglm`` and Stata ``svy: regress``. t statistics,
        p-values and intervals use the design degrees of freedom
        (#PSU - #strata, Stata's convention; R ``summary.svyglm`` uses
        that minus #coefficients plus one). Cannot be combined with
        ``weights=``, ``cluster=`` or another variance option.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).
    **kwargs
        Additional options. Unrecognised keywords raise ``TypeError``
        rather than being ignored — a misspelled option must not
        silently fall back to default standard errors.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    collinear : {'omit', 'stata', 'raise', 'pinv'}, default 'omit'
        What to do with a rank-deficient design. ``'omit'`` drops the later
        member of each collinear set with a warning and lists it in
        ``model_info['omitted']``. ``'stata'`` omits the columns Stata's
        ``regress`` omits: it sweeps out the column with the largest sum of
        squares left, again and again, and omits a column once less than
        1e-9 of its own sum of squares is left. So of a full set of dummies
        Stata omits a rare one rather than the last one, and it also omits
        columns that are only nearly collinear, which ``'omit'`` keeps: of
        two continuous columns it omits the later one only when less than
        1e-7 of its length is left given the other, as R's ``lm`` does
        (through 1.63.0, already when their correlation passed 1 - 1e-8).
        With exact dependence the fitted values and the coefficients outside
        the collinear set are the same under both rules; with near
        dependence every coefficient can differ. Two columns with exactly
        the same amount left (the last two of a full set of dummies) are
        separated in Stata by rounding; here the earlier one is omitted, so
        the omitted member of such a pair can still differ. ``'raise'``
        raises ``NumericalInstability``. ``'pinv'`` keeps every column and returns
        the minimum-norm least-squares coefficients, ``pinv(X) @ y`` (the
        statsmodels ``OLS.fit(method='pinv')`` convention; under weights,
        on the ``sqrt(w)``-scaled design). The fitted values, R-squared,
        residual degrees of freedom (``n - rank``) and the F statistic
        belong to the column space and are reported as for ``'omit'``; the
        individual coefficients are a convention, not identified estimates,
        so standard errors, t statistics, p-values and intervals are NaN and
        ``model_info`` carries ``inference='unavailable'``,
        ``rank_deficient=True``, ``rank`` and ``aliased`` (the columns
        ``'omit'`` would have dropped). ``predict(newdata)`` then uses all
        columns, so a forecast differs from the ``'omit'`` one wherever the
        collinearity does not hold in ``newdata``. A full-rank design is
        fitted as usual, with classical inference. Cannot be combined with
        a variance option (the list under ``coef_only``).
    coef_only : bool, default False
        Return the least-squares coefficients without estimating a
        variance. Needed when a full-rank design has exactly as many
        complete observations as parameters (zero residual degrees of
        freedom), which otherwise raises ``DataInsufficient``: the
        coefficients are identified, but no residual variance exists.
        Standard errors, t statistics, p-values, confidence intervals,
        the F statistic, adjusted R-squared and (at zero residual df) the
        log likelihood, AIC and BIC are NaN, and
        ``model_info['inference']`` is ``'unavailable'`` with the reason
        in ``model_info['inference_reason']``. Cannot be combined with a
        variance option (``robust=`` other than ``'nonrobust'``,
        ``cluster=``, ``vce=``, ``vcov=``, Conley / HAC / EWC options,
        ``dfadjust=``, ``design=``). A rank-deficient design still has
        its collinear columns omitted or refused per ``collinear=``.
    hac_kernel : {'bartlett', 'parzen', 'qs', 'truncated'}, default 'bartlett'
        With ``robust='hac'``: the kernel that weights the autocovariances
        of the scores ``x_t u_t``. ``'bartlett'`` is Newey-West, ``'qs'``
        the quadratic spectral kernel (R ``sandwich::vcovHAC`` /
        ``kernHAC`` default). ``'truncated'`` (alias ``'hansen-hodrick'``)
        gives weight 1 to lags ``1 .. hac_lags`` and 0 beyond,
        ``S = G_0 + sum_{j<=L} (G_j + G_j')`` (R ``kernHAC(kernel =
        "Truncated", bw = L)``); it is not guaranteed positive
        semi-definite and warns when it is not. With ``'parzen'``,
        ``'qs'`` or ``'truncated'`` and neither ``hac_lags=`` (truncated
        only) nor ``hac_bandwidth=`` the bandwidth is ``'andrews'``.
    hac_bandwidth : float or {'andrews', 'nw1994'}, optional
        With ``robust='hac'``: the scale ``S`` of the kernel (lag ``j`` gets
        weight ``k(j / S)``; Bartlett with ``hac_lags=L`` is ``S = L + 1``),
        or a rule that chooses it from the data: ``'andrews'`` is the
        Andrews (1991) AR(1) plug-in (R ``bwAndrews``), ``'nw1994'`` the
        Newey and West (1994) plug-in (R ``bwNeweyWest``); both leave the
        intercept's score out, as R ``sandwich`` does. The long-run
        variance is :func:`statspai.lrvar` on the scores. With
        ``hac_small=True`` (``N / (N - K)``), ``hac_kernel='qs',
        hac_bandwidth='andrews'`` is R ``vcovHAC(m)`` and
        ``kernHAC(m, prewhite=FALSE)``. Cannot be combined with
        ``hac_lags=`` or ``hac_panel=``.
    hac_prewhite : int, default 0
        With ``robust='hac'``: the order of a VAR (no intercept) fitted to
        the scores before the kernel is applied, the estimate being
        recoloured afterwards (Andrews and Monahan 1992). ``1`` is R
        ``sandwich``'s ``prewhite=TRUE``, the default of ``kernHAC`` and
        ``NeweyWest``; the automatic bandwidths are then computed on the
        prewhitened scores.

    Returns
    -------
    EconometricResults
        Fitted model results. With ``robust='hac'``,
        ``model_info['hac_lags']`` is the lag length used (``None`` for a
        kernel that is not truncated, such as ``'qs'``), and with a
        kernel, bandwidth or prewhitening choice ``model_info`` also
        holds ``hac_kernel``, ``hac_bandwidth`` (the scale ``S`` used),
        ``hac_bandwidth_rule`` and ``hac_prewhite``; with
        ``robust='ewc'``, ``model_info['ewc_df']`` the number of cosines.

    References
    ----------
    [@newey1987simple],
    [@lazarus2018har]

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> results = sp.regress("log_wage ~ education + experience", data=df)
    >>> bool(results.params["education"] > 0)
    True

    >>> results = sp.regress("log_wage ~ education + experience", data=df,
    ...                      robust='hc1', cluster='union')
    >>> "education" in results.params.index
    True
    """
    # the kernel-HAC options, only when they ask for something
    _hac_extra = {
        k: v
        for k, v in {
            "hac_kernel": hac_kernel,
            "hac_bandwidth": hac_bandwidth,
            "hac_prewhite": hac_prewhite,
        }.items()
        if not (
            v is None
            or (k == "hac_kernel" and str(v).strip().lower() == "bartlett")
            or (k == "hac_prewhite" and not isinstance(v, bool) and v == 0)
        )
    }
    if coef_only:
        _refuse_coef_only_variance_options(
            robust=robust,
            cluster=cluster,
            vce=vce,
            vcov=vcov,
            conley_lat=conley_lat,
            conley_lon=conley_lon,
            conley_cutoff=conley_cutoff,
            hac_lags=hac_lags,
            hac_small=hac_small,
            hac_panel=hac_panel,
            ewc_df=ewc_df,
            dfadjust=dfadjust,
            design=design,
            weights_as=weights_as,
            **_hac_extra,
        )
    elif collinear == "pinv":
        _refuse_coef_only_variance_options(
            pinv=True,
            robust=robust,
            cluster=cluster,
            vce=vce,
            vcov=vcov,
            conley_lat=conley_lat,
            conley_lon=conley_lon,
            conley_cutoff=conley_cutoff,
            hac_lags=hac_lags,
            hac_small=hac_small,
            hac_panel=hac_panel,
            ewc_df=ewc_df,
            dfadjust=dfadjust,
            design=design,
            weights_as=weights_as,
            **_hac_extra,
        )
    if design is not None:
        _args = dict(locals())
        # a helper local, not an argument: the replicate refits replay _args
        _args.pop("_hac_extra", None)
        from ..survey._regression_design import (
            refuse_design_options,
            regress_with_design,
        )

        refuse_design_options(
            "regress",
            robust=robust,
            cluster=cluster,
            weights=weights,
            vce=vce,
            vcov=vcov,
            weights_as=weights_as,
            hac_lags=hac_lags,
            hac_small=hac_small,
            hac_panel=hac_panel,
            ewc_df=ewc_df,
            dfadjust=dfadjust,
            conley_cutoff=conley_cutoff,
            **_hac_extra,
            **{k: v for k, v in kwargs.items()},
        )
        if getattr(design, "is_replicate_design", False):
            from ..survey._replicate_refit import replicate_refit

            return replicate_refit(regress, _args, design, function="sp.regress")
        return regress_with_design(formula, data, design, collinear)

    if (
        weights is not None
        and weights_as is not None
        and str(weights_as).lower() == "frequency"
    ):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"'data' must be a pandas DataFrame, got {type(data).__name__}. "
                f"Example: sp.regress('y ~ x', data=df)"
            )
        return _regress_frequency(
            formula,
            data,
            weights,
            # @accepts_aliases folds vce= into robust= before this body runs
            robust=robust if vce is None else vce,
            hac_panel=hac_panel,
            options=dict(
                cluster=cluster,
                vcov=vcov,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                collinear=collinear,
                hac_lags=hac_lags,
                hac_small=hac_small,
                ewc_df=ewc_df,
                dfadjust=dfadjust,
                missing=missing,
                coef_only=coef_only,
                cluster_df=cluster_df,
                convention=convention,
                **_hac_extra,
                **kwargs,
            ),
        )

    # --- vcov= (pyfixest spelling) -> native robust=/cluster=/vce= ---
    # Accepted as a canonical cross-estimator alias; previously it fell
    # through **kwargs and was dropped, silently returning default SEs.
    from ..core._vcov_spec import normalize_vcov

    if vcov is not None:
        _robust, _cluster, _vce = normalize_vcov(
            vcov=vcov,
            robust=robust,
            cluster=cluster,
            vce=vce,
            function="regress",
        )
        # The @accepts_aliases(vce="robust") decorator folds vce= into
        # robust=, and the CR2/CR3 dispatch below reads `robust`; write
        # the small-sample kind there rather than into the dead `vce`.
        cluster = _cluster
        if _vce is not None:
            robust = _vce
        else:
            robust = _robust if _robust is not None else "nonrobust"

    # --- Stata grammar: vce='robust' / True / 'cluster firm' / 'vce(hc3)' ---
    # ``vce='robust'`` (Stata's most common spelling) used to raise, and
    # ``vce='cluster'`` worked only by accident when cluster= was also set.
    if isinstance(robust, str) and robust.strip().lower() == "newey":
        # Stata's ``newey``: Newey-West with the N / (N - K) factor. The
        # bare 'hac' is sandwich::NeweyWest(adjust = FALSE) / statsmodels,
        # which is 7% smaller on Wooldridge example 12.7 (0.0426 vs 0.0457).
        robust = "hac"
        hac_small = True
    if not isinstance(robust, dict):
        from ..core._vcov_spec import parse_se_request

        _se = parse_se_request(
            robust,
            cluster,
            function="regress",
            supported=(
                "nonrobust",
                "robust",
                "hc0",
                "hc1",
                "hc2",
                "hc3",
                "hc4",
                "hac",
                "ewc",
                "cluster",
                "cr0",
                "cr2",
                "cr3",
                "jackknife",
                "wild",
                "conley",
            ),
            multiway=True,
        )
        cluster = _se.cluster
        # regress, vce(robust) is HC1; a cluster request is carried by cluster=.
        robust = {"robust": "hc1", "cluster": "nonrobust"}.get(_se.kind, _se.kind)
        if _se.kind == "cr0" and isinstance(cluster, (list, tuple)):
            raise MethodIncompatibility(
                "regress: vce='cr0' is one-way; two-way clustering scales "
                "the meat by G_min/(G_min - 1) * (N - 1)/(N - K).",
                recovery_hint="Cluster on one column with vce='cr0', or use "
                "sp.twoway_cluster for the per-component factors.",
                diagnostics={"cluster": list(cluster)},
            )

    # --- Input validation (Stata-quality error messages) ---
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"'data' must be a pandas DataFrame, got {type(data).__name__}. "
            f"Example: sp.regress('y ~ x', data=df)"
        )
    if data.empty:
        raise ValueError("DataFrame is empty — no observations to regress.")
    # Check formula variables exist in data
    if "~" in formula:
        import re

        from ..core.utils import backticks_to_q

        # `a b` is Q("a b"); the names inside are checked on their own, so
        # that a missing one is reported whole and not as one of its words.
        checked = backticks_to_q(formula) if "`" in formula else formula
        quoted_names = [
            m.group(2) for m in re.finditer(r"""Q\(\s*(["'])(.*?)\1\s*\)""", checked)
        ]
        missing_quoted = [v for v in quoted_names if v not in data.columns]
        lhs, rhs = checked.split("~", 1)
        lhs = re.sub(r"""Q\(\s*(["'])(.*?)\1\s*\)""", "", lhs)
        # Strip function calls: C(...), I(...), np.log(...), bs(...), etc.
        rhs_stripped = re.sub(r"[^\W\d][\w.]*\s*\([^)]*\)", "", rhs)
        # Split on operators
        rhs_stripped = re.sub(r"[+*:\-]", " ", rhs_stripped)
        tokens = rhs_stripped.split()
        # Keep only bare column identifiers (no digits, no '1'/'0')
        bare_vars = [
            v for v in tokens if re.match(r"^[^\W\d]\w*$", v) and v not in ("1", "0")
        ]
        # Include LHS dep var
        dep_check = lhs.strip()
        all_vars = (
            [dep_check] if re.match(r"^[^\W\d]\w*$", dep_check) else []
        ) + bare_vars
        missing = missing_quoted + [v for v in all_vars if v not in data.columns]
        if missing:
            available = ", ".join(sorted(map(str, data.columns))[:10])
            raise ColumnNotFound.from_missing(
                missing,
                list(data.columns),
                message=(
                    f"Variable(s) not found in data: {missing}. "
                    f"Available columns: {available}"
                    + (" ..." if len(data.columns) > 10 else "")
                ),
                extra_diagnostics={"formula": formula},
            )
    # Check for all-NaN outcome
    dep_var = formula.split("~")[0].strip()
    if dep_var in data.columns and data[dep_var].isna().all():
        raise ValueError(
            f"Outcome variable '{dep_var}' is entirely NaN — "
            f"cannot estimate regression."
        )

    # ``weights`` is an explicit parameter (Stata ``aweight`` semantics) but
    # the downstream ``OLSRegression.fit`` consumes it via ``**kwargs``; only
    # re-inject when provided so the no-weights path stays byte-identical.
    if weights is not None:
        kwargs["weights"] = weights

    # --- weights_as=: sampling weights take the robust variance ---
    from ..core._agent_summary import resolve_weights_as

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="analytic",
        entry="sp.regress",
    )
    if (
        weights_as == "sampling"
        and cluster is None
        and str(kwargs.get("vce") or robust).lower() == "nonrobust"
    ):
        robust = "hc1"

    # --- vce= dispatch (canonical alias of robust=; vce='CR2'/'CR3'/'conley'
    # take the native efficient path on the stored design; vce=cluster=[a,b]
    # runs CGM-2011 two-way; vce='jackknife' is an alias of CR3).
    vce_kw = kwargs.pop("vce", None) or robust
    # The branches below (dfadjust, CR2/CR3, Conley, jackknife, wild, two-way
    # cluster) return before the final check, so an unknown keyword --
    # ``cluster=[a, b], ssc=...`` -- used to vanish without a word. Refuse it
    # here; the wild bootstrap's own options are known only on that path.
    _is_wild = isinstance(vce_kw, str) and vce_kw.lower() in (
        "wild",
        "wildbootstrap",
        "wild_cluster",
        "wcr",
        "boottest",
    )
    from ..core._vcov_spec import reject_unknown_kwargs

    reject_unknown_kwargs(
        kwargs,
        function="regress",
        known=("weights",)
        + (("wild_reps", "wild_weight_type", "seed") if _is_wild else ()),
    )
    if convention is not None:
        _kind = vce_kw.lower() if isinstance(vce_kw, str) else ""
        if convention not in ("stata", "clubsandwich"):
            raise MethodIncompatibility(
                "regress: convention must be 'stata' or 'clubsandwich'; got "
                f"{convention!r}.",
                recovery_hint="Leave it out for the default forms.",
            )
        if _kind not in ("cr2", "cr3", "jackknife") or dfadjust:
            raise MethodIncompatibility(
                "regress: convention= chooses between two forms of the CR2 / "
                "CR3 cluster variance; this call asks for "
                f"{vce_kw!r}{' with dfadjust=True' if dfadjust else ''}.",
                recovery_hint="Use it with vce='cr2' or vce='cr3' (alias "
                "'jackknife') and cluster=, or drop it. Two-way clustering "
                "has cluster_df=.",
            )
    if dfadjust:
        kind_adj = vce_kw.lower() if isinstance(vce_kw, str) else ""
        if kind_adj not in ("hc2", "cr2") or (kind_adj == "cr2" and cluster is None):
            raise MethodIncompatibility(
                "regress(dfadjust=True) is the Bell-McCaffrey degrees of "
                "freedom of the HC2 / CR2 variance: use it with robust='hc2', "
                "or with vce='cr2' and cluster=.",
                diagnostics={"vce": vce_kw, "cluster": cluster},
            )
        if cluster is None and weights is not None:
            return _weighted_hc2_dfadjust(formula, data, weights, weights_as, collinear)
        from ..inference.jackknife import cr2_se

        # With weights the fit is least squares on rows scaled by sqrt(w):
        # the CR2 adjustment and the Bell-McCaffrey degrees of freedom are
        # those of that design (Stata ``regress [aw=w], vce(hc2 g,
        # dfadjust)``); cr2_se reads the weights stored on the fit.

        work, cl_name = data, cluster
        if cluster is None:
            # HC2 is CR2 with every observation its own cluster.
            work = data.copy()
            cl_name = "_statspai_obs"
            work[cl_name] = np.arange(len(work))
        base = regress(
            formula=formula,
            data=work,
            robust="nonrobust",
            cluster=cl_name,
            collinear=collinear,
            weights=weights,
        )
        out = cr2_se(base, data=work, cluster=cl_name)
        # Joint tests need the full matrix, and use the fit's ordinary
        # denominator degrees of freedom (n - k, or G - 1 when clustered),
        # as Stata's ``test`` does after ``vce(hc2, dfadjust)``; only the
        # single-coefficient t statistics get the Bell-McCaffrey df.
        _di = base.data_info
        if {"X", "y"} <= set(_di):
            from ..inference.jackknife import _weighted_design, cr_vcov_matrix

            _codes = _sample_codes(base, work, cl_name)
            _X, _yw = _weighted_design(
                np.asarray(_di["X"], dtype=float),
                np.asarray(_di["y"], dtype=float).ravel(),
                _di.get("analytic_weights"),
            )
            _V = cr_vcov_matrix(
                _X,
                _yw,
                _codes,
                power=0.5,
                small_sample=False,
            )
            out.data_info = dict(out.data_info)
            out.data_info["var_cov"] = _V
            _g = len(np.unique(_codes))
            if cluster is None or _g == _X.shape[0]:
                out.data_info["df_resid"] = float(_X.shape[0] - _X.shape[1])
            else:
                out.data_info["df_resid"] = float(_g - 1)
        out.model_info = dict(out.model_info)
        out.model_info["vcov_type"] = (
            "HC2" if cluster is None else "CR2 cluster-robust"
        ) + ", Bell-McCaffrey degrees of freedom"
        out.model_info["cluster"] = cluster
        out.model_info["dfadjust"] = True
        return out
    if isinstance(vce_kw, str) and vce_kw.lower() in ("cr2", "cr3", "jackknife"):
        if cluster is None:
            raise MethodIncompatibility(
                f"regress(vce={vce_kw!r}) requires cluster=... (a cluster-robust "
                "small-sample adjustment)."
            )
        kind = "CR3" if vce_kw.lower() in ("cr3", "jackknife") else "CR2"
        base = regress(
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=cluster,
            collinear=collinear,
            weights=weights,
        )
        from ..inference.jackknife import cr_vcov_ols

        cl_codes = _sample_codes(base, data, cluster)
        symmetric = kind == "CR2" and convention == "clubsandwich"
        n_g = len(np.unique(cl_codes))
        # Stata's vce(jackknife, cluster()) is (G - 1)/G of the CR3 matrix.
        scale = (n_g - 1) / n_g if kind == "CR3" and convention == "stata" else 1.0
        se = cr_vcov_ols(
            base,
            cl_codes,
            power=0.5 if kind == "CR2" else 1.0,
            small_sample=False,
            symmetric=symmetric,
        ) * np.sqrt(scale)
        base.std_errors = se
        # Reference distribution: t(G - 1), as Stata's vce(hc2 clustvar)
        # and vce(jackknife, cluster()) use. Through 1.36.0 this was the
        # normal, which at 6 clusters rejected a true null 12% (CR2) and
        # 7% (CR3) of the time (tests/reliability/few_clusters.py).
        from ..inference.jackknife import set_cluster_t_inference

        set_cluster_t_inference(base, se, len(np.unique(cl_codes)))
        # The full matrix, so that joint tests (sp.test) see the same
        # variance as the standard errors.
        if {"X", "y"} <= set(base.data_info):
            from ..inference.jackknife import _weighted_design, cr_vcov_matrix

            _Xw, _yw = _weighted_design(
                np.asarray(base.data_info["X"], dtype=float),
                np.asarray(base.data_info["y"], dtype=float).ravel(),
                base.data_info.get("analytic_weights"),
            )
            base.data_info = dict(base.data_info)
            base.data_info["var_cov"] = scale * cr_vcov_matrix(
                _Xw,
                _yw,
                cl_codes,
                power=0.5 if kind == "CR2" else 1.0,
                small_sample=False,
                symmetric_weights=(
                    base.data_info.get("analytic_weights") if symmetric else None
                ),
            )
        base.model_info = dict(base.model_info)
        base.model_info["vcov_type"] = (
            f"{kind} cluster-robust (Pustejovsky-Tipton 2018; matches R "
            "sandwich::vcovCL)"
        )
        base.model_info["cluster"] = cluster
        if convention is not None:
            base.model_info["convention"] = convention
        return base

    if isinstance(vce_kw, str) and vce_kw.lower() == "conley":
        if conley_lat is None or conley_lon is None or conley_cutoff is None:
            raise MethodIncompatibility(
                "regress(vce='conley') requires conley_lat=, conley_lon=, and "
                "conley_cutoff= (planar distance cutoff in km; matches Stata acreg)."
            )
        _refuse_weights(weights, "vce='conley'")
        base = regress(
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=None,
            collinear=collinear,
        )
        from .._deferred import stats as _stats
        from ..inference.conley import ols_conley_vcov

        se = ols_conley_vcov(base, data, conley_lat, conley_lon, conley_cutoff)
        base.std_errors = se
        z = base.params / se
        base.tvalues = z
        base.pvalues = pd.Series(2 * _stats.norm.sf(np.abs(z)), index=base.params.index)
        crit = _stats.norm.ppf(0.975)
        base.conf_int_lower = base.params - crit * se
        base.conf_int_upper = base.params + crit * se
        base.model_info = dict(base.model_info)
        # These SEs replace the fitted ones and their p-values are normal;
        # mark the fit so conf_int() / tidy() / sp.test use z as well.
        base.data_info = dict(base.data_info, inference="z")
        base.model_info["vcov_type"] = (
            f"Conley spatial HAC (acreg planar, {conley_cutoff} km; uniform)"
        )
        return base

    if isinstance(vce_kw, str) and vce_kw.lower() == "jackknife":
        # leave-one-cluster-out 2SLS-style jackknife. Re-uses the same path as
        # the dedicated ``sp.jackknife_se`` standalone.
        if cluster is None:
            raise MethodIncompatibility(
                "regress(vce='jackknife') requires cluster=... ."
            )
        base = regress(
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=cluster,
            collinear=collinear,
        )
        from ..inference.jackknife import jackknife_se

        jk = jackknife_se(base, data, cluster=cluster)
        return jk

    if isinstance(vce_kw, str) and vce_kw.lower() in (
        "wild",
        "wildbootstrap",
        "wild_cluster",
        "wcr",
        "boottest",
    ):
        if cluster is None:
            raise MethodIncompatibility(
                "regress(vce='wild') requires cluster=... (the wild cluster "
                "bootstrap resamples residuals within clusters)."
            )
        from ..inference.jackknife import wild_cluster_boot as _wcb

        _refuse_weights(weights, "vce='wild'")
        base = regress(
            formula=formula,
            data=data,
            robust={"CRV1": cluster},
            cluster=cluster,
            collinear=collinear,
        )
        # The bootstrap reuses the stored design, which it can only align to
        # the rows that were fitted.
        _idx = base.data_info.get("sample_index")
        if _idx is not None and len(_idx) != len(data):
            data = data.loc[_idx]
        wild_reps = kwargs.pop("wild_reps", 999)
        wild_weight_type = kwargs.pop("wild_weight_type", "rademacher")
        seed = kwargs.pop("seed", None)
        se = pd.Series(np.nan, index=base.params.index, dtype=float)
        pvals = pd.Series(np.nan, index=base.params.index, dtype=float)
        ci_lo = pd.Series(np.nan, index=base.params.index, dtype=float)
        ci_hi = pd.Series(np.nan, index=base.params.index, dtype=float)
        for var in base.params.index:
            out = _wcb(
                base,
                data,
                cluster=cluster,
                variable=str(var),
                n_boot=wild_reps,
                weight_type=wild_weight_type,
                seed=seed,
                alpha=base.alpha,
                confidence_set=True,
            )
            se[var] = out["se_cluster"]
            pvals[var] = out["p_boot"]
            # The set of null values the bootstrap test does not reject
            # (what Stata boottest prints): the interval that agrees with
            # the p-value beside it.
            ci_lo[var], ci_hi[var] = out["ci_inverted"]
        base.std_errors = se
        base.pvalues = pvals
        base.conf_int_lower = ci_lo
        base.conf_int_upper = ci_hi
        base.model_info = dict(base.model_info)
        # These SEs replace the fitted ones and their p-values are normal;
        # mark the fit so conf_int() / tidy() / sp.test use z as well.
        base.data_info = dict(
            base.data_info,
            inference="z",
            stored_ci={
                "alpha": float(base.alpha),
                "method": (
                    "wild cluster bootstrap confidence sets (null values "
                    "the test does not reject, as Stata boottest)"
                ),
            },
        )
        base.model_info["vcov_type"] = (
            f"WCR wild cluster bootstrap (Cameron-Gelbach-Miller 2008, "
            f"{wild_reps} reps, {wild_weight_type})"
        )
        base.model_info["cluster"] = cluster
        base.model_info["n_boot"] = wild_reps
        return base

    # Two-way: vce=cluster=[a,b] (list) takes the CGM-2011 inclusion-exclusion
    # sandwich on the projected-score meat.
    if cluster_df not in ("min", "per_term"):
        raise MethodIncompatibility(
            f"regress: cluster_df must be 'min' or 'per_term'; got {cluster_df!r}.",
            recovery_hint="cluster_df='min' (vcemway vmcfactor(minimum), "
            "reghdfe) or 'per_term' (Stata 18 regress, vce(cluster a b)).",
        )
    if isinstance(cluster, (list, tuple)) and len(cluster) == 2:
        c1, c2 = cluster
        base = regress(
            formula=formula,
            data=data,
            robust="nonrobust",
            cluster=c1,
            collinear=collinear,
            weights=weights,
        )
        from ..inference.jackknife import two_way_vcov_ols

        c1_codes = _sample_codes(base, data, c1)
        c2_codes = _sample_codes(base, data, c2)
        c12_codes = pd.factorize(
            pd.Series(list(zip(c1_codes.tolist(), c2_codes.tolist())))
        )[0]
        two_way_vcov, _names, n_negative = two_way_vcov_ols(
            base, c1_codes, c2_codes, c12_codes, cluster_df=cluster_df
        )
        se = pd.Series(np.sqrt(np.maximum(np.diag(two_way_vcov), 0.0)), index=_names)
        base.std_errors = se
        # the matrix behind the standard errors, so vcov() / sp.test /
        # sp.lincom see the two-way covariance and not the one-way fit's
        base.data_info = dict(base.data_info, var_cov=two_way_vcov)
        if n_negative:
            base.diagnostics = dict(base.diagnostics or {})
            base.diagnostics["Two-way VCOV negative eigenvalues"] = n_negative
        # t(G_min - 1), the degrees of freedom Stata 18's
        # regress, vce(cluster a b) and fixest report; the normal was
        # used through 1.36.0.
        from ..inference.jackknife import replaced_overall_f, set_cluster_t_inference

        n_min = min(len(np.unique(c1_codes)), len(np.unique(c2_codes)))
        set_cluster_t_inference(base, se, n_min)
        base.diagnostics = replaced_overall_f(
            base.diagnostics, base.params, two_way_vcov, base.data_info["X"], n_min
        )
        base.model_info = dict(base.model_info)
        base.model_info["vcov_type"] = "two-way cluster (CGM 2011)"
        base.model_info["cluster"] = list(cluster)
        base.model_info["cluster_df"] = cluster_df
        return base

    # Anything still in kwargs is unrecognised: reject rather than let it
    # fall through to fit(**kwargs) and vanish (a misspelled option must
    # not silently return default standard errors).
    from ..core._vcov_spec import reject_unknown_kwargs

    reject_unknown_kwargs(kwargs, function="regress", known=("weights",))
    if weights_as is not None:
        kwargs["weights_as"] = weights_as

    model = OLSRegression(formula=formula, data=data, collinear=collinear)
    robust_kw = vce_kw if vce_kw is not None else robust
    is_hac = str(robust_kw).lower() == "hac" and cluster is None
    if (
        hac_lags is not None or hac_small or hac_panel is not None or _hac_extra
    ) and not is_hac:
        raise MethodIncompatibility(
            "regress: hac_lags=, hac_small=, hac_panel=, hac_kernel=, "
            "hac_bandwidth= and hac_prewhite= only apply to robust='hac'; "
            f"this call asks for {robust_kw!r}"
            + (f" clustered on {cluster!r}." if cluster is not None else "."),
            recovery_hint="Add robust='hac', or drop these options.",
        )
    hac_opts = None
    if is_hac:
        from ._hac import resolve_hac_options

        hac_opts = resolve_hac_options(
            hac_kernel=hac_kernel,
            hac_bandwidth=hac_bandwidth,
            hac_prewhite=hac_prewhite,
            hac_lags=hac_lags,
        )
        if hac_opts is not None and hac_panel is not None:
            raise MethodIncompatibility(
                "regress: hac_panel= takes the Newey-West (Bartlett) kernel "
                "with an integer number of lags; hac_kernel=, "
                "hac_bandwidth=, hac_prewhite= and hac_lags='nw1994' read "
                "the rows as one time series.",
                recovery_hint="Drop hac_panel=, or the kernel options.",
            )
        if hac_opts is not None:
            kwargs["hac_kernel_opts"] = hac_opts
    if isinstance(robust_kw, str) and robust_kw.strip().lower() == "cr0":
        # CR0: the one-way cluster sandwich without a small-sample factor
        robust_kw = "nonrobust"
        kwargs["cluster_small"] = False
    # hac_lags='nw1994' was checked above: the lag comes from the data
    if hac_lags is not None and not isinstance(hac_lags, str):
        if isinstance(hac_lags, bool) or int(hac_lags) != hac_lags or hac_lags < 0:
            raise MethodIncompatibility(
                f"regress: hac_lags must be a non-negative integer, got "
                f"{hac_lags!r}.",
                recovery_hint="hac_lags=0 is the heteroskedasticity-robust "
                "HC0 estimator.",
            )
        kwargs["lags"] = int(hac_lags)
    if hac_small:
        kwargs["hac_small"] = True
    if hac_panel is not None:
        kwargs["hac_panel"] = hac_panel
    is_ewc = str(robust_kw).lower() == "ewc"
    if is_ewc and cluster is not None:
        raise MethodIncompatibility(
            "regress: robust='ewc' is a time-series covariance estimator and "
            "cannot be combined with cluster=.",
            recovery_hint="Drop cluster= for a single time series, or use "
            "cluster-robust standard errors for a panel.",
        )
    if ewc_df is not None:
        if not is_ewc:
            raise MethodIncompatibility(
                f"regress: ewc_df= only applies to robust='ewc'; this call "
                f"asks for {robust_kw!r}.",
                recovery_hint="Add robust='ewc', or drop ewc_df.",
            )
        if isinstance(ewc_df, bool) or int(ewc_df) != ewc_df or ewc_df < 1:
            raise MethodIncompatibility(
                f"regress: ewc_df must be a positive integer, got {ewc_df!r}.",
                recovery_hint="The default is floor(0.4 * T ** (2 / 3)).",
            )
        kwargs["ewc_df"] = int(ewc_df)
    if coef_only:
        kwargs["coef_only"] = True
    _result = model.fit(robust=robust_kw, cluster=cluster, **kwargs)
    if kwargs.get("cluster_small") is False:
        _result.model_info["vcov_type"] = (
            f"CR0 cluster-robust, no small-sample factor, cluster ({cluster}), "
            f"G={_result.model_info.get('n_clusters')}"
        )
        _result.model_info["cluster_small_sample"] = False
    if is_ewc:
        _result.model_info["ewc_df"] = int(_result.data_info["df_inference"])
    if is_hac:
        n_used = int(_result.data_info["nobs"])
        if hac_panel is not None:
            names = [hac_panel] if isinstance(hac_panel, str) else list(hac_panel)
            n_used = int(model._hac_n_periods)
            _result.model_info["hac_panel"] = names
        if hac_opts is None:
            _result.model_info["hac_lags"] = (
                int(hac_lags)
                if hac_lags is not None
                else int(np.floor(4 * (n_used / 100) ** (2 / 9)))
            )
        else:
            _record_kernel_hac(_result, hac_opts)
        _result.model_info["hac_small"] = bool(hac_small)
    from ..core._design_guardrails import check_design

    check_design(
        _result,
        data,
        formula=formula,
        entry="sp.regress",
        cluster=cluster,
        vcov="hac" if is_hac else ("ewc" if is_ewc else robust_kw),
        weights=weights,
        count_specification=not coef_only
        and _result.model_info.get("inference") != "unavailable",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.regress",
            # Every option that changes the numbers. ``weights`` is a named
            # parameter, so the old ``kwargs`` filter never saw it and a
            # weighted fit was recorded as unweighted.
            params={
                "formula": formula,
                "robust": robust,
                "cluster": cluster,
                **{
                    k: v
                    for k, v in {
                        "weights": weights,
                        "weights_as": weights_as,
                        "hac_lags": hac_lags,
                        "hac_small": hac_small or None,
                        "hac_panel": hac_panel,
                        **_hac_extra,
                        "ewc_df": ewc_df,
                        "dfadjust": dfadjust or None,
                        "conley_lat": conley_lat,
                        "conley_lon": conley_lon,
                        "conley_cutoff": conley_cutoff,
                        "collinear": collinear if collinear != "omit" else None,
                    }.items()
                    if v is not None
                },
                **{k: v for k, v in kwargs.items() if k in ("vcov", "se_type")},
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover — provenance must never break fit
        pass
    return _result
