"""Rigorous (data-driven) Lasso — a faithful port of R ``hdm::rlasso``.

This module is a *line-for-line* re-implementation of the ``rlasso``
estimator from the **hdm** package (Chernozhukov, Hansen & Spindler,
2016, *The R Journal*), itself the reference implementation of the
rigorous Lasso of Belloni, Chernozhukov & Hansen (2014) and the optimal
instrument selection of Belloni, Chen, Chernozhukov & Hansen (2012).

The defining features versus a vanilla ``sklearn`` Lasso are:

1. **Data-driven penalty level** ``λ₀ = 2·c·√n·Φ⁻¹(1 − γ/(2p))`` with
   ``c = 1.1`` and ``γ = 0.1/log(n)`` — an *a-priori*, theory-justified
   choice that needs no cross-validation and delivers near-oracle rates.
2. **Per-coefficient penalty loadings** ``Ψⱼ`` that absorb
   heteroskedasticity (BCH 2012, Algorithm 1), refined by iteration on
   the regression residuals.
3. **Post-Lasso**: re-estimate by OLS on the selected support to remove
   shrinkage bias.

Numerical contract
------------------
Every internal step mirrors ``hdm`` exactly so that ``rlasso`` returns
the **same** selected support, coefficients, penalty level, loadings and
residuals as ``hdm::rlasso`` (verified to ~1e-6 in
``tests/reference_parity/test_rlasso_parity.py``).  In particular:

- the design is **centered but not standardized** inside the Lasso (the
  loadings carry the scale);
- the coordinate-descent solver is hdm's ``LassoShooting.fit`` minimizing
  ``‖y − Xβ‖² + Σⱼ λⱼ|βⱼ|`` (note: *no* ``1/n`` and *no* ``1/2``);
- the loadings are seeded from the residuals of an OLS on the
  ``min(5, p)`` covariates most correlated with the response
  (``init_values``).

References
----------
Belloni, A., Chen, D., Chernozhukov, V. and Hansen, C. (2012). "Sparse
    Models and Methods for Optimal Instruments With an Application to
    Eminent Domain." *Econometrica*, 80(6), 2369-2429.
    [@belloni2012sparse]

Belloni, A., Chernozhukov, V. and Hansen, C. (2014). "Inference on
    Treatment Effects After Selection Among High-Dimensional Controls."
    *Review of Economic Studies*, 81(2), 608-650.
    [@belloni2014inference]

Chernozhukov, V., Hansen, C. and Spindler, M. (2016). "hdm:
    High-Dimensional Metrics." *The R Journal*, 8(2), 185-199.
    [@chernozhukov2016hdm]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._method_access import CallableArray
from ..exceptions import DataInsufficient, MethodIncompatibility

# ═══════════════════════════════════════════════════════════════════════
#  Penalty / control defaults (mirror hdm::rlasso.default)
# ═══════════════════════════════════════════════════════════════════════


_PENALTY_KEYS = (
    "homoscedastic",
    "X.dependent.lambda",
    "lambda.start",
    "c",
    "gamma",
    "numSim",
)
_CONTROL_KEYS = ("numIter", "tol", "threshold", "tolzero", "lassopsi", "iteration")


def _known_keys(user: Any, known: Tuple[str, ...], argument: str) -> Dict[str, Any]:
    """``user`` as a dict; a key that nothing reads is refused, not dropped."""
    user = dict(user) if user else {}
    unknown = [k for k in user if k not in known]
    if unknown:
        raise MethodIncompatibility(
            f"{argument} has no entry {', '.join(map(repr, unknown))}.",
            recovery_hint=f"Use {', '.join(map(repr, known))}.",
        )
    return user


def _default_penalty(
    n: int,
    post: bool,
    user: Optional[Dict[str, Any]],
    n_clusters: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve the ``penalty`` list exactly as ``hdm::rlasso.default`` does.

    hdm default is
    ``list(homoscedastic=FALSE, X.dependent.lambda=FALSE,
           lambda.start=NULL, c=1.1, gamma=0.1/log(n))``.
    When ``post`` is ``FALSE`` and the user did not set ``c`` (or passed
    the bare default), hdm switches to ``c = 0.5``.
    """
    user = _known_keys(user, _PENALTY_KEYS, "penalty")
    pen: Dict[str, Any] = {
        "homoscedastic": user.get("homoscedastic", False),
        "X.dependent.lambda": user.get("X.dependent.lambda", False),
        "lambda.start": user.get("lambda.start", None),
        "c": user.get("c", 1.1),
        # Cluster-Lasso: the effective sample size for the moderate-deviation
        # bound is the number of clusters (Belloni et al. 2016; lassopack).
        "gamma": user.get(
            "gamma", 0.1 / np.log(n if n_clusters is None else n_clusters)
        ),
    }
    if "numSim" in user:
        pen["numSim"] = user["numSim"]
    # hdm: post == FALSE & !exists("c", penalty)  ->  c = 0.5
    if not post and "c" not in user:
        pen["c"] = 0.5
    return pen


def _cluster_codes(cluster: Any, n: int) -> Tuple[np.ndarray, int]:
    """Integer codes ``0..G-1`` for a cluster identifier of length ``n``."""
    arr = np.asarray(cluster)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise MethodIncompatibility(
            f"cluster must be one-dimensional with one entry per row ({n}); "
            f"got shape {arr.shape}."
        )
    if arr.dtype.kind in "fc" and np.isnan(arr.astype(float)).any():
        raise DataInsufficient("cluster contains missing values.")
    _, codes = np.unique(arr, return_inverse=True)
    n_clusters = int(codes.max()) + 1 if n else 0
    if n_clusters < 2:
        raise DataInsufficient("cluster must identify at least two clusters.")
    return codes.astype(np.intp), n_clusters


def _score_norm(
    X: np.ndarray, e: np.ndarray, codes: Optional[np.ndarray]
) -> np.ndarray:
    """``sqrt(sum_i (x_ij e_i)^2)``, or its cluster analogue.

    With ``codes`` the scores are summed within cluster before squaring:
    ``sqrt(sum_g (sum_{i in g} x_ij e_i)^2)``, the cluster-Lasso loading of
    Belloni, Chernozhukov, Hansen and Kozbur (2016), which keeps the
    within-cluster cross products that the heteroskedastic loading drops.
    """
    if codes is None:
        out: np.ndarray = np.sqrt((e**2) @ (X**2))
        return out
    n_clusters = int(codes.max()) + 1
    sums = np.zeros((n_clusters, X.shape[1]))
    np.add.at(sums, codes, X * e[:, None])
    out = np.sqrt((sums**2).sum(axis=0))
    return out


def _require_finite(X: np.ndarray, y: np.ndarray, function: str) -> None:
    """Refuse missing or infinite values.

    A NaN in one column made every penalty loading NaN, the coordinate
    descent then set every coefficient to zero, and the fit reported
    "nothing selected" (so ``rlasso_effect`` silently dropped all controls).
    """
    if y.shape[0] != X.shape[0]:
        raise MethodIncompatibility(
            f"{function}: X has {X.shape[0]} rows but y has {y.shape[0]}."
        )
    bad_y = int((~np.isfinite(y)).sum())
    bad_x = int((~np.isfinite(X)).any(axis=1).sum())
    if bad_y or bad_x:
        raise DataInsufficient(
            f"{function}: {bad_y} missing/infinite value(s) in y and {bad_x} "
            "row(s) with a missing/infinite value in X.",
            recovery_hint="Drop or impute the incomplete rows first.",
            diagnostics={"rows_bad_y": bad_y, "rows_bad_X": bad_x},
        )


_ITERATIONS = ("hdm", "lassopack")


def _default_control(
    user: Optional[Dict[str, Any]], iteration: str = "hdm"
) -> Dict[str, Any]:
    """Resolve ``control``; the defaults depend on the iteration scheme.

    ``"hdm"``: up to 15 Lasso fits, stop when the residual SD (``ddof=1``)
    moves by less than ``1e-5``. ``"lassopack"``: Stata rlasso's
    ``maxpsiiter(2)``, ``tolpsi(1e-4)`` and ``tolzero(1e-4)``, so at most
    two Lasso fits, and standardised Lasso coefficients below ``1e-4`` are
    set to zero. ``tolzero`` is ``None`` (no such rounding) under ``"hdm"``.
    """
    user = _known_keys(user, _CONTROL_KEYS, "control")
    iteration = user.get("iteration", iteration)
    if iteration not in _ITERATIONS:
        raise MethodIncompatibility(
            f"control['iteration'] must be one of {_ITERATIONS}, got {iteration!r}.",
            recovery_hint="Use 'hdm' (R hdm) or 'lassopack' (Stata rlasso).",
        )
    lp = iteration == "lassopack"
    lassopsi = user.get("lassopsi", None)
    if lassopsi is not None:
        if not isinstance(lassopsi, (bool, np.bool_)):
            raise MethodIncompatibility(
                "control['lassopsi'] must be True, False or None, "
                f"got {lassopsi!r}.",
                recovery_hint="Use control={'iteration': 'lassopack', "
                "'lassopsi': False}.",
            )
        if not lp:
            raise MethodIncompatibility(
                "control['lassopsi'] belongs to the lassopack iteration.",
                recovery_hint="Add 'iteration': 'lassopack' to control, "
                "or drop lassopsi.",
            )
    return {
        "iteration": iteration,
        "numIter": user.get("numIter", 2 if lp else 15),
        "tol": user.get("tol", 1e-4 if lp else 1e-5),
        "threshold": user.get("threshold", None),
        "tolzero": _check_tolzero(user.get("tolzero", 1e-4 if lp else None)),
        "lassopsi": lassopsi,
    }


def _check_tolzero(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise MethodIncompatibility(
            f"control['tolzero'] must be a non-negative number or None, "
            f"got {value!r}.",
            recovery_hint="Use e.g. control={'tolzero': 1e-4} (Stata's default).",
        )
    tz = float(value)
    if not np.isfinite(tz) or tz < 0:
        raise MethodIncompatibility(
            f"control['tolzero'] must be a non-negative number, got {value!r}.",
            recovery_hint="Use e.g. control={'tolzero': 1e-4} (Stata's default).",
        )
    return tz


def _apply_tolzero(
    coef: np.ndarray, Xc: np.ndarray, yc: np.ndarray, tolzero: Optional[float]
) -> np.ndarray:
    """Zero Lasso coefficients whose standardised size is below ``tolzero``.

    The size is ``|b_j| * s_j / s_y`` with ``s`` the root mean square of the
    columns the Lasso sees (the standard deviations once centred). This is
    the scale on which lassopack's ``tolzero()`` acts: on the CausalML
    wage data (fold 1, ``rlasso y f*, robust``) the dummy ``f4`` has a first
    Lasso coefficient of 1.824e-4 and ``s_x / s_y = 0.2517``; Stata keeps it
    at ``tolzero(4.58e-5)`` and drops it at ``tolzero(4.6e-5)``, i.e. at
    ``1.824e-4 * 0.2517 = 4.59e-5``. The raw (1.8e-4) and ``b * s_x``
    (2.6e-5) scales are both ruled out by that bracket.
    """
    if not tolzero:
        return coef
    sy = float(np.sqrt(np.mean(yc**2)))
    if sy == 0:
        return coef
    size = np.abs(coef) * np.sqrt(np.mean(Xc**2, axis=0)) / sy
    out = coef.copy()
    out[size < tolzero] = 0.0
    return out


# ═══════════════════════════════════════════════════════════════════════
#  init_values  (hdm::init_values)
# ═══════════════════════════════════════════════════════════════════════


def _init_values(
    X: np.ndarray, y: np.ndarray, number: int = 5, intercept: bool = True
) -> Dict[str, np.ndarray]:
    """OLS on the ``number`` covariates most correlated with ``y``.

    Faithful to ``hdm::init_values``: returns the residuals (used to seed
    the penalty loadings) and a length-``p`` coefficient vector (used as
    the warm start for the coordinate-descent solver).
    """
    n, kx = X.shape
    yc = y - y.mean()
    Xc = X - X.mean(axis=0)
    denom_y = float(np.sqrt(yc @ yc))
    col = np.sqrt((Xc**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs((yc @ Xc) / (denom_y * col))
    # R: order(corr, decreasing = TRUE) — NA sorted last, ties stable.
    key = np.where(np.isnan(corr), -np.inf, corr)
    order = np.argsort(-key, kind="stable")
    index = order[: min(number, kx)]

    coefficients = np.zeros(kx)
    Xsub = X[:, index]
    if intercept:
        A = np.column_stack([np.ones(n), Xsub])
    else:
        A = Xsub
    sol, *_ = _lstsq(A, y, rcond=None)
    slopes = sol[1:] if intercept else sol
    coefficients[index] = slopes
    coefficients[np.isnan(coefficients)] = 0.0
    residuals = y - A @ sol
    return {"residuals": residuals, "coefficients": coefficients, "index": index}


# ═══════════════════════════════════════════════════════════════════════
#  LassoShooting.fit  (hdm coordinate descent)
# ═══════════════════════════════════════════════════════════════════════


#: Size of a coefficient below which hdm's absolute tolerances are tightened.
_SMALL_COEF = 0.01


def _coef_units(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``rms(x_j) / rms(y)``: turns coefficients into unit-free numbers."""
    size_y = float(np.sqrt(np.mean(np.asarray(y, dtype=float) ** 2)))
    size_x = np.sqrt(np.mean(np.asarray(X, dtype=float) ** 2, axis=0))
    if size_y == 0.0:
        return np.ones_like(size_x)
    return np.asarray(size_x / size_y)


def _rmse_tolerance(tol: float, y: np.ndarray) -> float:
    """``tol`` on a change of the residual spread, for an outcome near zero."""
    size_y = float(np.sqrt(np.mean(np.asarray(y, dtype=float) ** 2)))
    return tol * min(1.0, size_y / _SMALL_COEF) if size_y > 0 else tol


def _lasso_shooting(
    X: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    XX: np.ndarray,
    Xy: np.ndarray,
    beta_start: Optional[np.ndarray] = None,
    max_iter: int = 1000,
    opt_tol: float = 1e-5,
    zero_threshold: float = 1e-6,
    scale: Any = 1.0,
) -> np.ndarray:
    """Coordinate-descent solver, mirroring ``hdm::LassoShooting.fit``.

    Minimizes ``‖y − Xβ‖² + Σⱼ λⱼ|βⱼ|`` (per-coordinate penalty ``λⱼ``).
    Stops when a sweep moves the coefficients, times ``scale``, by less than
    ``opt_tol`` in total.

    hdm applies ``opt_tol`` and ``zero_threshold`` to the raw coefficients, so
    an outcome in billions or a covariate in single dollars has all of its
    coefficients set to zero. Both are kept as hdm has them while
    ``sd(y) / sd(x_j)``, the size of a coefficient, is above 0.01, and shrink
    with it below that.
    """
    p = X.shape[1]
    tighten = np.maximum(1.0, _SMALL_COEF * _coef_units(X, y))
    beta: np.ndarray
    if beta_start is None:
        beta = _init_values(X, y, intercept=False)["coefficients"].astype(float).copy()
    else:
        beta = beta_start.astype(float).copy()
    XX2 = 2.0 * XX
    Xy2 = 2.0 * np.asarray(Xy, dtype=float).ravel()
    lam = np.asarray(lam, dtype=float).ravel()

    m = 1
    while m < max_iter:
        beta_old: np.ndarray = beta.copy()
        for j in range(p):
            S0 = float(XX2[j, :] @ beta - XX2[j, j] * beta[j] - Xy2[j])
            if np.isnan(S0):
                beta[j] = 0.0
                continue
            if S0 > lam[j]:
                beta[j] = (lam[j] - S0) / XX2[j, j]
            elif S0 < -lam[j]:
                beta[j] = (-lam[j] - S0) / XX2[j, j]
            else:
                beta[j] = 0.0
        if (np.abs(beta - beta_old) * scale * tighten).sum() < opt_tol:
            break
        m += 1

    beta[np.abs(beta) * tighten < zero_threshold] = 0.0
    return beta


# ═══════════════════════════════════════════════════════════════════════
#  lambdaCalculation  (hdm::lambdaCalculation)
# ═══════════════════════════════════════════════════════════════════════


def _lambda_calculation(
    penalty: Dict[str, Any],
    y: np.ndarray,
    X: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    codes: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Data-driven penalty level and loadings (``hdm::lambdaCalculation``).

    Implements all four (homoscedastic × X.dependent) branches plus the
    ``"none"`` (user ``lambda.start``) branch.  The two X-dependent
    branches use Monte-Carlo simulation; they match hdm *in distribution*
    only (R's Mersenne-Twister stream is not reproduced).
    """
    n, p = X.shape
    homo = penalty.get("homoscedastic", False)
    xdep = penalty.get("X.dependent.lambda", False)
    c = penalty.get("c", 1.1)
    gamma = penalty.get("gamma", 0.1)
    y = np.asarray(y, dtype=float).ravel()

    if homo is True and xdep is False:
        lambda0 = 2.0 * c * np.sqrt(n) * stats.norm.ppf(1.0 - gamma / (2.0 * p))
        Ups0 = float(np.sqrt(np.var(y, ddof=1)))
        lam = np.full(p, lambda0 * Ups0)
    elif homo is True and xdep is True:
        num_sim = penalty.get("numSim", 5000)
        if rng is None:
            rng = np.random.default_rng()
        psi = (X**2).mean(axis=0)
        tX = X / np.sqrt(psi)
        sim = np.empty(num_sim)
        for ell in range(num_sim):
            g = rng.standard_normal(n)
            sim[ell] = n * np.max(2.0 * np.abs((tX * g[:, None]).mean(axis=0)))
        lambda0 = c * np.quantile(sim, 1.0 - gamma)
        Ups0 = float(np.sqrt(np.var(y, ddof=1)))
        lam = np.full(p, lambda0 * Ups0)
    elif homo is False and xdep is False:
        lambda0 = 2.0 * c * np.sqrt(n) * stats.norm.ppf(1.0 - gamma / (2.0 * p))
        Ups0 = (1.0 / np.sqrt(n)) * _score_norm(X, y, codes)
        lam = lambda0 * Ups0
    elif homo is False and xdep is True:
        num_sim = penalty.get("numSim", 5000)
        if rng is None:
            rng = np.random.default_rng()
        xehat = X * y[:, None]
        psi = (xehat**2).mean(axis=0)
        tXe = xehat / np.sqrt(psi)
        sim = np.empty(num_sim)
        for ell in range(num_sim):
            g = rng.standard_normal(n)
            sim[ell] = n * np.max(2.0 * np.abs((tXe * g[:, None]).mean(axis=0)))
        lambda0 = c * np.quantile(sim, 1.0 - gamma)
        Ups0 = (1.0 / np.sqrt(n)) * np.sqrt((y**2) @ (X**2))
        lam = lambda0 * Ups0
    elif homo == "none":
        lstart = penalty.get("lambda.start", None)
        if lstart is None:
            raise ValueError('For method "none" lambda.start must be provided')
        lambda0 = float(lstart)
        Ups0 = (1.0 / np.sqrt(n)) * _score_norm(X, y, codes)
        lam = lambda0 * Ups0
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported penalty combination: {penalty!r}")

    lstart = penalty.get("lambda.start", None)
    if lstart is not None and homo != "none":
        lam = (
            np.full(p, float(lstart))
            if np.ndim(lstart) == 0
            else np.asarray(lstart, float)
        )

    return {"lambda0": lambda0, "lambda": np.asarray(lam, float), "Ups0": Ups0}


def _update_loadings(
    penalty: Dict[str, Any],
    e1: np.ndarray,
    X: np.ndarray,
    Psi: np.ndarray,
    lambda0: float,
    n: int,
    rng: Optional[np.random.Generator] = None,
    codes: Optional[np.ndarray] = None,
) -> tuple:
    """In-loop loading/penalty refresh (the per-branch updates in rlasso)."""
    homo = penalty.get("homoscedastic", False)
    xdep = penalty.get("X.dependent.lambda", False)
    e1 = np.asarray(e1, dtype=float).ravel()
    s1 = float(np.sqrt(np.var(e1, ddof=1)))

    if homo is True:
        Ups1 = s1 * Psi
        lam = lambda0 * Ups1
    elif homo is False and xdep is False:
        Ups1 = (1.0 / np.sqrt(n)) * _score_norm(X, e1, codes)
        lam = lambda0 * Ups1
    elif homo is False and xdep is True:
        lc = _lambda_calculation(penalty, y=e1, X=X, rng=rng)
        Ups1 = lc["Ups0"]
        lam = lc["lambda"]
    elif homo == "none":
        Ups1 = (1.0 / np.sqrt(n)) * _score_norm(X, e1, codes)
        lam = lambda0 * Ups1
    else:  # pragma: no cover
        Ups1 = (1.0 / np.sqrt(n)) * np.sqrt((e1**2) @ (X**2))
        lam = lambda0 * Ups1
    return np.asarray(Ups1, float), np.asarray(lam, float), s1


# ═══════════════════════════════════════════════════════════════════════
#  Fit object
# ═══════════════════════════════════════════════════════════════════════


@dataclass
class RLassoFit(ResultProtocolMixin):
    """Result of :func:`rlasso` — mirrors the fields of an ``hdm`` ``rlasso``.

    ``residuals`` is an array and may also be called as on a regression
    result: ``fit.residuals()`` returns the same numbers,
    ``fit.residuals(as_series=True)`` a ``pd.Series`` with the row labels of
    the ``y`` (or ``X``) passed to :func:`rlasso`.
    """

    #: Verified paper.bib keys (CLAUDE.md §10).
    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "belloni2014inference",
        "chernozhukov2016hdm",
    )

    beta: np.ndarray  # slope coefficients on the (centered) columns, length p
    intercept: float
    index: np.ndarray  # bool, length p — selected support
    coefficients: np.ndarray  # [intercept, beta] if intercept else beta
    residuals: np.ndarray
    sigma: float
    loadings: np.ndarray
    lambda0: float
    lambda_: np.ndarray
    iter: int
    n: int
    p: int
    post: bool
    intercept_flag: bool
    meanx: np.ndarray
    mu: float
    colnames: List[str] = field(default_factory=list)
    #: Levels of each factor removed by ``absorb=`` (empty without it).
    absorb_levels: Tuple[int, ...] = ()
    #: Penalty-loading iteration used: ``"hdm"`` or ``"lassopack"``.
    iteration: str = "hdm"

    def __post_init__(self) -> None:
        self.residuals = CallableArray.wrap(self.residuals)

    def _with_labels(self, labels: Any) -> "RLassoFit":
        rows = pd.RangeIndex(self.n) if labels is None else labels
        self.residuals = CallableArray.wrap(self.residuals, rows)
        return self

    @property
    def n_selected(self) -> int:
        return int(self.index.sum())

    @property
    def selected(self) -> List[str]:
        return [self.colnames[j] for j in np.where(self.index)[0]]

    @accepts_frames
    def predict(self, newX: np.ndarray) -> np.ndarray:
        """Predict on the original (uncentered) scale — ``hdm::predict.rlasso``."""
        Xn = np.asarray(newX, dtype=float)
        if Xn.ndim == 1:
            Xn = Xn.reshape(-1, 1)
        if self.intercept_flag:
            out: np.ndarray = Xn @ self.beta + self.intercept
        else:
            out = Xn @ self.beta
        return out

    def summary(self) -> str:
        head = [
            "Rigorous Lasso (hdm::rlasso port)",
            "-" * 56,
            f"  n = {self.n}   p = {self.p}   post = {self.post}",
            f"  selected: {self.n_selected}   "
            f"λ₀ = {self.lambda0:.4f}   σ̂ = {self.sigma:.4f}   "
            f"iter = {self.iter}",
        ]
        if self.n_selected:
            sel = np.where(self.index)[0]
            head.append("  support:")
            for j in sel[:20]:
                head.append(f"    {self.colnames[j]:<16}{self.beta[j]:>12.5f}")
            if self.n_selected > 20:
                head.append(f"    ... (+{self.n_selected - 20} more)")
        else:
            head.append("  (no covariates selected)")
        return "\n".join(head)


# ═══════════════════════════════════════════════════════════════════════
#  rlasso  (hdm::rlasso.default)
# ═══════════════════════════════════════════════════════════════════════


def rlasso(
    X: np.ndarray,
    y: np.ndarray,
    post: bool = True,
    intercept: bool = True,
    penalty: Optional[Dict[str, Any]] = None,
    control: Optional[Dict[str, Any]] = None,
    colnames: Optional[List[str]] = None,
    rng: Optional[np.random.Generator] = None,
    cluster: Optional[Any] = None,
    absorb: Optional[Any] = None,
) -> RLassoFit:
    """Rigorous Lasso / post-Lasso — a faithful port of ``hdm::rlasso``.

    Parameters
    ----------
    X : (n, p) array
        Design matrix of candidate covariates (``p`` may exceed ``n``).
    y : (n,) array
        Response.
    post : bool, default True
        If ``True``, re-estimate the selected support by OLS (post-Lasso).
    intercept : bool, default True
        Center ``X`` and ``y`` and report an intercept on the original
        scale.
    penalty : dict, optional
        Overrides for ``homoscedastic`` (``True`` / ``False`` / ``"none"``),
        ``X.dependent.lambda`` (bool), ``c`` (slack, default 1.1),
        ``gamma`` (default ``0.1/log(n)``), ``lambda.start`` and
        ``numSim``.  Defaults reproduce hdm exactly. ``"none"`` is hdm's
        meaning, not "no loadings": the penalty *level* is fixed at
        ``lambda.start`` (required) instead of the plug-in value, while
        the per-coefficient loadings stay data-driven
        (``sqrt(mean(x_j^2 e^2))``, refreshed from the residuals as in the
        heteroskedastic case). It is therefore not a fixed-penalty Lasso
        with unit loadings (Stata ``lasso2 ..., lambda() unitloadings``);
        for that use ``sp.shrinkage(data, y, x, method='lasso',
        penalty=..., standardize=False)``, whose objective is
        ``SSR + penalty * sum(|b_j|)``.
    control : dict, optional
        Overrides for ``numIter`` (default 15), ``tol`` (default 1e-5),
        ``threshold`` (default ``None``), ``tolzero``, ``lassopsi`` and
        ``iteration``. ``iteration`` is ``"hdm"`` (the default without
        ``absorb``) or ``"lassopack"`` (the default with it).
        ``"lassopack"`` follows Stata's ``rlasso`` (lassopack): the first
        Lasso uses the full penalty (hdm halves it when ``post=True``), at
        most ``numIter = 2`` Lasso fits are run (``maxpsiiter``), the
        iteration stops early when the residual RMSE moves by less than
        ``tol = 1e-4`` (``tolpsi``), and Lasso coefficients whose
        standardised size ``|b_j| sd(x_j) / sd(y)`` is below
        ``tolzero = 1e-4`` are set to zero before the support is taken
        (``tolzero()``; pass ``None`` to keep every non-zero coefficient,
        as before 1.48). ``tolzero`` defaults to ``None`` under ``"hdm"``.
        The two schemes can stop at different supports because the
        loading iteration may have more than one fixed point.
        ``"lassopack"`` needs the default heteroskedastic or cluster
        loadings.

        Which residuals refresh the loadings under ``"lassopack"`` is
        ``lassopsi``. ``None`` (default) takes the post-Lasso residuals
        when ``post=True`` (Stata's ``rlasso``) and the Lasso residuals
        when ``post=False``, which is Stata's ``rlasso, lassopsi``, not its
        default. To get the Lasso coefficients Stata's plain ``rlasso``
        reports in ``e(beta)`` pass ``post=False,
        control={'iteration': 'lassopack', 'lassopsi': False}``: the
        loadings then come from the post-Lasso residuals while the Lasso
        coefficients are reported. ``lassopsi=True`` with ``post=True`` is
        ``rlasso, lassopsi``'s ``e(betaOLS)``.
    colnames : list of str, optional
        Names for the columns of ``X`` (default ``V1..Vp``).
    rng : numpy Generator, optional
        Only used when ``X.dependent.lambda`` simulation is requested.
    cluster : (n,) array-like, optional
        Cluster identifier. Switches to the cluster-Lasso of Belloni,
        Chernozhukov, Hansen and Kozbur (2016) [@belloni2016inference]:
        the loading of column ``j`` becomes
        ``sqrt(sum_g (sum_{i in g} x_ij e_i)^2 / n)``, which keeps the
        within-cluster dependence of the scores, and ``gamma`` defaults
        to ``0.1 / log(G)`` with ``G`` the number of clusters (the
        ``rlasso, cluster()`` rule of Stata's lassopack). Under positive
        within-cluster correlation the loadings are larger than the
        heteroskedastic ones, so fewer variables are selected; ignoring
        the clustering over-selects. In a fixed-effects panel pass the
        within-transformed ``X`` and ``y`` with ``intercept=False``.
        Requires the default heteroskedastic loadings
        (``homoscedastic=False``, no ``X.dependent.lambda``).
    absorb : array-like, optional
        Fixed effects to absorb: one identifier per row, a 2-D array with
        one column per factor, or a list of such arrays. ``X`` and ``y``
        are within-transformed (projected off the dummies of every factor)
        and the Lasso is run without an intercept, as Stata's ``rlasso,
        fe`` does [@belloni2016inference]; the penalty level still uses
        all ``n`` rows. ``intercept`` is ignored, and ``control`` defaults
        to ``iteration="lassopack"``. With one factor this reproduces
        ``rlasso ..., fe``; with two, ``rlasso ..., fe partial(i.<f2>)``.
        Coefficients, residuals and ``predict`` are on the within scale.

    Returns
    -------
    RLassoFit

    Notes
    -----
    This is the rigorous (plug-in) Lasso of R ``hdm::rlasso`` and of the
    community package lassopack (Stata ``rlasso``). Stata's official
    ``lasso linear ..., selection(plugin)`` is a different implementation
    of the plug-in idea, with its own penalty level, loadings and
    iteration: use :func:`statspai.lasso_linear`, which reproduces it. On a
    120-row test design (``tests/test_book_dec05_systems.py``) the penalised
    coefficient on ``x1`` is 0.3441 there, against 0.3482 from lassopack
    ``rlasso, robust`` (``post=False``, ``lassopsi=False`` here) and 0.2502
    from ``rlasso, robust lassopsi``.

    Under ``iteration="lassopack"`` coordinate descent starts from the ridge
    solution, as lassopack's does. With linearly dependent columns (a
    variable and ten times the variable, say) the lasso has many solutions
    with the same fit; the start decides which one is reported, and with it
    Stata's split between such columns is reproduced.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((100, 20))
    >>> beta = np.zeros(20); beta[:3] = [1.0, -1.0, 0.5]
    >>> y = X @ beta + 0.5 * rng.standard_normal(100)
    >>> fit = sp.rlasso(X, y, post=True)  # rigorous post-Lasso
    >>> int(fit.index.sum()) >= 1  # at least one control kept
    True
    >>> fit.beta.shape
    (20,)
    """
    labels = next(
        (v.index for v in (y, X) if isinstance(v, (pd.Series, pd.DataFrame))), None
    )
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y, dtype=float).ravel()
    n, p = X.shape
    _require_finite(X, y, "rlasso")
    if colnames is None:
        colnames = [f"V{j + 1}" for j in range(p)]

    absorb_levels: Tuple[int, ...] = ()
    default_iteration = "hdm"
    if absorb is not None:
        from ._absorb import absorb_codes, absorbed_levels, within

        fe_codes = absorb_codes(absorb, n)
        absorb_levels = absorbed_levels(fe_codes)
        X = within(X, fe_codes)
        y = within(y, fe_codes)
        intercept = False
        default_iteration = "lassopack"

    codes: Optional[np.ndarray] = None
    n_clusters: Optional[int] = None
    if cluster is not None:
        codes, n_clusters = _cluster_codes(cluster, n)
    ctrl = _default_control(control, default_iteration)
    lassopack = ctrl["iteration"] == "lassopack"
    # hdm switches c to 0.5 without post-Lasso; lassopack keeps c = 1.1.
    pen = _default_penalty(n, post or lassopack, penalty, n_clusters=n_clusters)
    if lassopack and (
        pen["homoscedastic"] is not False or pen["X.dependent.lambda"] is True
    ):
        raise MethodIncompatibility(
            "control iteration='lassopack' supports the heteroskedastic and "
            "cluster loadings only.",
            recovery_hint="Drop the homoscedastic / X.dependent.lambda penalty, "
            "or use control={'iteration': 'hdm'}.",
        )
    if codes is not None and (
        pen["homoscedastic"] is True or pen["X.dependent.lambda"] is True
    ):
        raise MethodIncompatibility(
            "cluster= needs the heteroskedastic loadings: it cannot be "
            "combined with penalty={'homoscedastic': True} or "
            "{'X.dependent.lambda': True}."
        )

    if intercept:
        meanx = X.mean(axis=0)
        Xc = X - meanx
        mu = float(y.mean())
        yc = y - mu
    else:
        meanx = np.zeros(p)
        Xc = X
        mu = 0.0
        yc = y

    Psi = (Xc**2).mean(axis=0)
    XX = Xc.T @ Xc
    Xy = Xc.T @ yc

    if lassopack:
        lp = _lassopack_iterate(Xc, yc, pen, ctrl, post, XX, Xy, codes)
        coefTemp, ind1, e1, Ups1, lam, lambda0, mm = lp
    else:
        coefTemp, ind1, e1, Ups1, lam, lambda0, mm, early = _hdm_iterate(
            Xc, yc, pen, ctrl, post, XX, Xy, Psi, rng, codes, n, p
        )
        if early:
            intercept_value = float((yc + mu).mean()) if intercept else float(yc.mean())
            beta_full = np.zeros(p)
            resid = yc - yc.mean()
            coefs = (
                np.concatenate([[intercept_value], beta_full])
                if intercept
                else beta_full
            )
            return RLassoFit(
                beta=beta_full,
                intercept=intercept_value if intercept else float("nan"),
                index=np.zeros(p, dtype=bool),
                coefficients=coefs,
                residuals=resid,
                sigma=float(np.var(yc, ddof=1)),
                loadings=Ups1,
                lambda0=lambda0,
                lambda_=lam,
                iter=mm,
                n=n,
                p=p,
                post=post,
                intercept_flag=intercept,
                meanx=meanx,
                mu=mu,
                colnames=list(colnames),
                absorb_levels=absorb_levels,
                iteration=ctrl["iteration"],
            )._with_labels(labels)
    return _package(
        coefTemp,
        ind1,
        e1,
        Ups1,
        lam,
        lambda0,
        mm,
        ctrl,
        intercept,
        meanx,
        mu,
        n,
        p,
        post,
        colnames,
        absorb_levels,
    )._with_labels(labels)


def _hdm_iterate(
    Xc: np.ndarray,
    yc: np.ndarray,
    pen: Dict[str, Any],
    ctrl: Dict[str, Any],
    post: bool,
    XX: np.ndarray,
    Xy: np.ndarray,
    Psi: np.ndarray,
    rng: Optional[np.random.Generator],
    codes: Optional[np.ndarray],
    n: int,
    p: int,
) -> tuple:
    """hdm's penalty-loading loop (``rlasso.default``), unchanged."""
    startingval = _init_values(Xc, yc)["residuals"]
    pencalc = _lambda_calculation(pen, y=startingval, X=Xc, rng=rng, codes=codes)
    lam = pencalc["lambda"].copy()
    lambda0 = pencalc["lambda0"]
    Ups1 = np.atleast_1d(pencalc["Ups0"]).astype(float)

    s0 = float(np.sqrt(np.var(yc, ddof=1)))
    tol = _rmse_tolerance(ctrl["tol"], yc)
    mm = 1
    coefTemp = np.zeros(p)
    ind1 = np.zeros(p, dtype=bool)
    e1 = yc - yc.mean()

    while mm <= ctrl["numIter"]:
        lam_used = lam / 2.0 if (mm == 1 and post) else lam
        coefTemp = _lasso_shooting(Xc, yc, lam_used, XX, Xy)
        coefTemp = np.nan_to_num(coefTemp, nan=0.0)
        coefTemp = _apply_tolzero(coefTemp, Xc, yc, ctrl.get("tolzero"))
        ind1 = np.abs(coefTemp) > 0
        x1 = Xc[:, ind1]

        if x1.shape[1] == 0:
            # hdm early-return: nothing selected.
            return coefTemp, ind1, e1, Ups1, lam, lambda0, mm, True

        if post:
            coefT, *_ = _lstsq(x1, yc, rcond=None)
            coefT = np.nan_to_num(coefT, nan=0.0)
            e1 = yc - x1 @ coefT
            coefTemp[ind1] = coefT
        else:
            e1 = yc - x1 @ coefTemp[ind1]

        Ups1, lam, s1 = _update_loadings(
            pen, e1, Xc, Psi, lambda0, n, rng=rng, codes=codes
        )

        mm += 1
        if abs(s0 - s1) < tol:
            break
        s0 = s1

    return coefTemp, ind1, e1, Ups1, lam, lambda0, mm, False


def _lassopack_init_residuals(
    X: np.ndarray, y: np.ndarray, number: int = 5
) -> np.ndarray:
    """Residuals of an OLS of ``y`` on its ``number`` most correlated columns.

    lassopack's ``InitialResiduals`` for a model without a constant (or with
    data that were demeaned or within-transformed): the correlations are
    uncentred and the OLS has no intercept.
    """
    kx = X.shape[1]
    num = float(np.sqrt(y @ y))
    den = np.sqrt((X**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs((y @ X) / (num * den))
    key = np.where(np.isnan(corr), -np.inf, corr)
    index = np.argsort(-key, kind="stable")[: min(number, kx)]
    b, *_ = _lstsq(X[:, index], y, rcond=None)
    out: np.ndarray = y - X[:, index] @ b
    return out


def _lassopack_fit(
    Xc: np.ndarray,
    yc: np.ndarray,
    lam: np.ndarray,
    XX: np.ndarray,
    Xy: np.ndarray,
    post: bool,
    tolzero: Optional[float] = None,
    lassopsi: bool = False,
    lambda0: float = 0.0,
) -> tuple:
    """One Lasso fit: ``(coef, support, residuals, loading residuals)``.

    ``coef`` and ``residuals`` are the post-Lasso ones with ``post`` and the
    Lasso ones without. The loading residuals are the Lasso residuals with
    ``lassopsi`` (Stata ``rlasso, lassopsi``) and the post-Lasso residuals
    otherwise (Stata's default, whatever coefficients are reported).
    """
    # lassopack iterates to 1e-10 (``tolopt``) on standardised coefficients;
    # hdm's 1e-5 on the raw ones left correlated columns 7e-4 short.
    # The ridge start picks the minimiser lassopack reports when columns are
    # linearly dependent and the solution is not unique (``_shooting``).
    from ._shooting import lasso_from_ridge

    sy = float(np.sqrt(np.mean(yc**2))) or 1.0
    coef = lasso_from_ridge(
        XX, Xy, lam, lambda0, scale=np.sqrt(np.mean(Xc**2, axis=0)) / sy
    )
    coef = _apply_tolzero(coef, Xc, yc, tolzero)
    ind = np.abs(coef) > 0
    if not ind.any():
        return coef, ind, yc.copy(), yc.copy()
    x1 = Xc[:, ind]
    e_lasso = yc - x1 @ coef[ind]
    if post or not lassopsi:
        coefT, *_ = _lstsq(x1, yc, rcond=None)
        coefT = np.nan_to_num(coefT, nan=0.0)
        e_post = yc - x1 @ coefT
        if post:
            coef[ind] = coefT
    e_report = e_post if post else e_lasso
    e_psi = e_lasso if lassopsi else e_post
    return coef, ind, e_report, e_psi


def _lassopack_iterate(
    Xc: np.ndarray,
    yc: np.ndarray,
    pen: Dict[str, Any],
    ctrl: Dict[str, Any],
    post: bool,
    XX: np.ndarray,
    Xy: np.ndarray,
    codes: Optional[np.ndarray],
) -> tuple:
    """Stata lassopack's loading loop (``RLasso`` in ``lassoutils``).

    Re-implemented from the documented behaviour (help file and verbose
    output of ``rlasso``), not from its source. Initial loadings from the
    residuals of the five most correlated columns; first Lasso with the full
    penalty; then, while fewer than ``numIter`` fits have been run and the
    RMSE of the residuals moved by more than ``tol``, refresh the loadings
    from the latest (post-)Lasso residuals and refit. The reported loadings
    are the ones the final fit used.
    """
    n = Xc.shape[0]
    # On centred data (intercept, or within-transformed) this is the centred
    # correlation and OLS; without an intercept lassopack uses neither.
    v = _lassopack_init_residuals(Xc, yc)
    s1 = float(np.sqrt(np.mean(v**2)))
    pencalc = _lambda_calculation(pen, y=v, X=Xc, codes=codes)
    lambda0 = pencalc["lambda0"]
    Ups = np.atleast_1d(pencalc["Ups0"]).astype(float)
    lam = pencalc["lambda"].copy()
    # lassopsi: loadings from the Lasso residuals. ``None`` keeps the rule
    # this scheme always had: Lasso residuals without post, post-Lasso
    # residuals with it.
    lassopsi = ctrl.get("lassopsi")
    lassopsi = (not post) if lassopsi is None else bool(lassopsi)
    tolzero = ctrl.get("tolzero")
    coef, ind, e, e_psi = _lassopack_fit(
        Xc, yc, lam, XX, Xy, post, tolzero, lassopsi, lambda0
    )
    it = 1
    delta = np.inf
    tol = _rmse_tolerance(ctrl["tol"], yc)
    while it < ctrl["numIter"] and delta > tol:
        s0 = s1
        s1 = float(np.sqrt(np.mean(e_psi**2)))
        delta = abs(s1 - s0)
        Ups = _score_norm(Xc, e_psi, codes) / np.sqrt(n)
        lam = lambda0 * Ups
        coef, ind, e, e_psi = _lassopack_fit(
            Xc, yc, lam, XX, Xy, post, tolzero, lassopsi, lambda0
        )
        it += 1
    return coef, ind, e, Ups, lam, lambda0, it


def _package(
    coefTemp: np.ndarray,
    ind1: np.ndarray,
    e1: np.ndarray,
    Ups1: np.ndarray,
    lam: np.ndarray,
    lambda0: float,
    mm: int,
    ctrl: Dict[str, Any],
    intercept: bool,
    meanx: np.ndarray,
    mu: float,
    n: int,
    p: int,
    post: bool,
    colnames: List[str],
    absorb_levels: Tuple[int, ...],
) -> RLassoFit:
    threshold = ctrl["threshold"]
    if threshold is not None:
        coefTemp[np.abs(coefTemp) < threshold] = 0.0

    if intercept:
        intercept_value = float(mu - np.sum(meanx * coefTemp))
        coefs = np.concatenate([[intercept_value], coefTemp])
    else:
        intercept_value = float("nan")
        coefs = coefTemp.copy()

    s1 = float(np.sqrt(np.var(e1, ddof=1)))
    return RLassoFit(
        beta=coefTemp,
        intercept=intercept_value,
        index=ind1,
        coefficients=coefs,
        residuals=e1,
        sigma=s1,
        loadings=np.asarray(Ups1, float),
        lambda0=lambda0,
        lambda_=lam,
        iter=mm,
        n=n,
        p=p,
        post=post,
        intercept_flag=intercept,
        meanx=meanx,
        mu=mu,
        colnames=list(colnames),
        absorb_levels=absorb_levels,
        iteration=ctrl["iteration"],
    )
