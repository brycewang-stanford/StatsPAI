"""Elastic net with the conventions of R ``glmnet``.

Lasso, ridge and everything between them for a Gaussian or a binomial
outcome, on a path of penalties, with K-fold cross-validation that reports
``lambda.min`` and ``lambda.1se``. The objective, the standardisation, the
penalty path and the cross-validation summaries are those of ``glmnet`` /
``cv.glmnet`` (Friedman, Hastie and Tibshirani 2010), so a penalty chosen
in one program means the same thing in the other, and with the same fold
assignment the two select the same penalty.

Written from the paper and the package documentation; ``glmnet`` is GPL and
its source was not read. The conventions that the documentation leaves
open (how the Gaussian outcome is scaled, where the path stops) were
recovered by comparing outputs and are recorded where they are used.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit

from .._deferred import sparse
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._label_guard import refuses_label_columns
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from ._glmnet_cv import (
    IC_RULES,
    SparsePath,
    cv_summary,
    effective_df,
    fold_labels,
    information_criteria,
    penalty_factors,
    user_lambdas,
)
from ._sparse_glm import Design, is_matrix, matrix_names, read_matrix

__all__ = ["glmnet", "GlmnetResult"]

_PMIN = 1e-5  # glmnet's guard on fitted probabilities
_BIG = 9.9e35  # stands in for an infinite penalty
_INNER_TOL_FLOOR = 1e-30  # below this a sweep is at rounding level
_CYCLE_STEP = 1e-3  # a guard cycle is small; a diverging fit is not one


def _soft(z: float, t: float) -> float:
    if z > t:
        return z - t
    if z < -t:
        return z + t
    return 0.0


def _cd_gaussian(
    gram: np.ndarray,
    xty: np.ndarray,
    b: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, bool]:
    """Coordinate descent on ``b'Gb/2 - b'c + sum(l1 |b|) + sum(l2 b^2)/2``.

    ``gram = X'WX / n`` and ``xty = X'Wy / n``. Cycles over all coordinates
    until the largest squared change, scaled by the curvature, is below
    ``tol``.
    """
    p = len(b)
    grad = xty - gram @ b  # c - G b
    diag = np.diag(gram).copy()
    for _ in range(max_iter):
        dmax = 0.0
        for j in range(p):
            if diag[j] <= 0.0:
                continue
            old = b[j]
            z = grad[j] + diag[j] * old
            new = _soft(z, l1[j]) / (diag[j] + l2[j])
            if new != old:
                delta = new - old
                b[j] = new
                grad -= gram[:, j] * delta
                dmax = max(dmax, diag[j] * delta * delta)
        if dmax < tol:
            return b, True
    return b, False


def _solve_ridge(
    gram: np.ndarray, xty: np.ndarray, b: np.ndarray, l2: np.ndarray
) -> Optional[np.ndarray]:
    """Minimiser of ``b'Gb/2 - b'c + sum(l2 b^2)/2``, by a direct solve.

    The problem :func:`_cd_gaussian` solves when no coordinate carries a
    lasso term. Coordinates with no variation keep their value, as they do
    there. Returns ``None`` when the system is singular or the solution is
    not finite (no penalty on collinear columns), and the caller falls back
    to coordinate descent.
    """
    act = np.diag(gram) > 0.0
    out = b.copy()
    if not act.any():
        return out
    A = gram[np.ix_(act, act)] + np.diag(l2[act])
    rhs = xty[act] - gram[np.ix_(act, ~act)] @ b[~act]
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(sol)):
        return None
    out[act] = sol
    return out


def _standardise(
    X: np.ndarray, standardize: bool, intercept: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0) if intercept else np.zeros(X.shape[1])
    if standardize:
        sd = np.sqrt(np.mean((X - X.mean(axis=0)) ** 2, axis=0))
    else:
        sd = np.ones(X.shape[1])
    return mean, sd, (X - mean) / np.where(sd > 0, sd, 1.0)


class _Path:
    """One penalty path on one sample."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        family: str,
        alpha: float,
        vp: np.ndarray,
        standardize: bool,
        intercept: bool,
        tol: float,
        max_iter: int,
        standardize_response: bool = True,
    ) -> None:
        self.n, self.p = X.shape
        self.family, self.alpha, self.vp = family, alpha, vp
        self.intercept, self.tol, self.max_iter = intercept, tol, max_iter
        self.mean, self.sd, self.Z = _standardise(X, standardize, intercept)
        self.const = self.sd <= 0
        self.y = y
        self.converged = True
        # penalties at which the fit still failed after the warm-started
        # retry (named in the ConvergenceWarning)
        self.failed: List[float] = []
        if family == "gaussian":
            # glmnet scales a Gaussian outcome to unit variance (divisor n)
            # and states lambda on the original scale. The lasso term is
            # equivariant to that, the ridge term is not: in original units
            # the ridge part of the penalty is lambda / sd(y). Without an
            # intercept the outcome is not centred, and the scale is its
            # root mean square.
            self.ym = float(y.mean()) if intercept else 0.0
            self.ys = float(np.sqrt(np.mean((y - self.ym) ** 2)))
            if float(np.sqrt(np.mean((y - y.mean()) ** 2))) <= 0:
                raise DataInsufficient(
                    "glmnet: the outcome is constant.",
                    recovery_hint="There is nothing to fit.",
                )
            if not standardize_response:
                # tol is stated for an outcome of unit variance
                self.tol, self.ys = tol * self.ys**2, 1.0
            yc = (y - self.ym) / self.ys
            self.gram = self.Z.T @ self.Z / self.n
            self.xty = self.Z.T @ yc / self.n
            self.null_dev = float(np.mean(yc**2))
            self.a0_null = 0.0
        else:
            self.ys = 1.0
            if intercept:
                pbar = float(np.clip(y.mean(), _PMIN, 1 - _PMIN))
                self.a0_null = float(np.log(pbar / (1 - pbar)))
            else:
                self.a0_null = 0.0
            self.null_dev = float(self._deviance(np.full(self.n, self.a0_null)))
        # The path starts at the fit with an infinite penalty: penalised
        # coefficients at zero, unpenalised ones (penalty factor 0) free.
        # The largest finite penalty that still gives that fit is read off
        # its gradient.
        big = np.where(vp > 0, _BIG, 0.0)
        self.b_inf, self.a0_inf, _ = self._solve(
            np.zeros(self.p), self.a0_null, alpha * big, (1.0 - alpha) * big
        )
        if family == "gaussian":
            g0 = np.abs(self.xty - self.gram @ self.b_inf)
        else:
            prob = expit(self.a0_inf + self.Z @ self.b_inf)
            g0 = np.abs(self.Z.T @ (y - prob)) / self.n
        pen = vp > 0
        ratio = np.where(pen & ~self.const, g0 / np.where(pen, vp, 1.0), 0.0)
        self.lambda_max = float(ratio.max() / max(alpha, 1e-3)) * self.ys

    def _solve(
        self, b: np.ndarray, a0: float, l1: np.ndarray, l2: np.ndarray
    ) -> Tuple[np.ndarray, float, bool]:
        if self.family == "gaussian":
            b, ok = _cd_gaussian(
                self.gram, self.xty, b, l1, l2, self.tol, self.max_iter
            )
            return b, 0.0, ok
        return self._irls(b, a0, l1, l2)

    def _dev_ratio(self, b: np.ndarray, a0: float) -> float:
        if self.family == "gaussian":
            rss = self.null_dev - 2 * b @ self.xty + b @ self.gram @ b
            return 1.0 - float(rss / self.null_dev)
        return 1.0 - self._deviance(a0 + self.Z @ b) / self.null_dev

    def _deviance(self, eta: np.ndarray) -> float:
        prob = np.clip(expit(eta), 1e-15, 1 - 1e-15)
        y = self.y
        return float(-2.0 * np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob)))

    def fit(self, lambdas: np.ndarray, auto: bool) -> Dict[str, np.ndarray]:
        """Coefficients on the original scale for a decreasing ``lambdas``.

        ``auto`` marks a path built here rather than supplied. As in
        ``glmnet``, its first point is the fit with an infinite penalty
        (for the ridge that is not the fit at the penalty it is labelled
        with), and it stops once the fit has stopped improving: after at
        least five penalties, when the deviance explained exceeds 0.999 or
        its increase falls below 1e-5, relative to its level for a
        Gaussian outcome and in absolute terms for a binomial one.
        """
        b = self.b_inf.copy()
        a0 = self.a0_inf
        betas: List[np.ndarray] = []
        a0s: List[float] = []
        devs: List[float] = []
        lam_from = self.lambda_max
        for k, lam in enumerate(lambdas):
            if auto and k == 0:
                ok = True
            else:
                start_b, start_a0 = b, a0
                b, a0, ok = self._solve_at(lam, b, a0)
                if not ok and self.family == "binomial":
                    b, a0, ok = self._warm_retry(lam, start_b, start_a0, lam_from)
                if not ok:
                    self.failed.append(float(lam))
            if ok:
                lam_from = float(lam)
            dev = self._dev_ratio(b, a0)
            self.converged = self.converged and ok
            betas.append(b.copy())
            a0s.append(a0)
            devs.append(dev)
            if auto and k >= 4:
                gain = dev - devs[-2]
                floor = 1e-5 * dev if self.family == "gaussian" else 1e-5
                if dev > 0.999 or gain < floor:
                    break
        B = np.array(betas)
        scale = np.where(self.sd > 0, self.sd, 1.0)
        coef = B * self.ys / scale
        coef[:, self.const] = 0.0
        if self.family == "gaussian":
            inter = self.ym - coef @ self.mean if self.intercept else np.zeros(len(B))
        else:
            inter = np.array(a0s) - coef @ self.mean
        return {
            "beta": coef,
            "a0": np.asarray(inter, dtype=float),
            "dev": np.array(devs),
        }

    def _solve_at(
        self, lam: float, b: np.ndarray, a0: float
    ) -> Tuple[np.ndarray, float, bool]:
        ls = lam / self.ys
        b, a0, ok = self._solve(
            b, a0, ls * self.alpha * self.vp, ls * (1.0 - self.alpha) * self.vp
        )
        ok = ok and bool(np.all(np.isfinite(b))) and bool(np.isfinite(a0))
        return b, a0, ok

    def _warm_retry(
        self, lam: float, b: np.ndarray, a0: float, lam_from: float
    ) -> Tuple[np.ndarray, float, bool]:
        """Refit at ``lam`` along a decreasing path of warm starts.

        The undamped Newton steps of :meth:`_irls` can overshoot from a
        start far from the solution: a single small penalty fitted from the
        null fit overflowed and returned probabilities of 0 (GitHub issue
        #54), while a decreasing sequence ending at the same penalty
        converged. The retry walks from the last penalty that converged
        (``lam_from``, the infinite-penalty fit for the first one) down to
        ``lam`` by factors of 0.8, each fit starting from the previous one.
        It runs only after a failure, so a fit that converged directly is
        never changed.
        """
        if not (np.all(np.isfinite(b)) and np.isfinite(a0)) or lam_from <= lam:
            b, a0, lam_from = self.b_inf.copy(), self.a0_inf, self.lambda_max
        if lam_from <= lam:
            return self._solve_at(lam, self.b_inf.copy(), self.a0_inf)
        end = lam if lam > 0 else lam_from * 1e-4
        steps = int(np.clip(np.ceil(np.log(lam_from / end) / np.log(1.25)), 1, 400))
        grid = list(np.geomspace(lam_from, end, steps + 1)[1:])
        if lam <= 0:
            grid.append(0.0)
        grid[-1] = lam
        ok = False
        for step_lam in grid:
            b, a0, ok = self._solve_at(float(step_lam), b, a0)
            if not (np.all(np.isfinite(b)) and np.isfinite(a0)):
                return b, a0, False
        return b, a0, ok

    def _irls(
        self, b: np.ndarray, a0: float, l1: np.ndarray, l2: np.ndarray
    ) -> Tuple[np.ndarray, float, bool]:
        """Penalised logistic regression by proximal Newton steps.

        Each step minimises the penalised quadratic approximation at the
        current fit. Without a lasso term that is a linear system and is
        solved directly; with one it is solved by coordinate descent.

        Newton steps shrink quadratically near the solution. Two things
        stopped them from shrinking, and the fit then ran to the iteration
        cap and was reported as not converged while sitting next to the
        solution (iangow/era_statpai#20). Three steps in a row that do not
        halve are taken as a stall and handled by its cause:

        - The set of observations under the probability guard changed
          during the stall. An observation whose fitted probability sits
          at ``_PMIN`` enters and leaves the guard on alternate steps, and
          the iteration cycles between two fits about 1e-4 apart in the
          linear index. The guard set is then held at its current
          membership, which makes the problem smooth. Only for steps
          below ``_CYCLE_STEP``: a fit that is diverging (GitHub issue
          #54) also moves the guard and is left to the warm-started retry.
        - Otherwise coordinate descent is stopping short: its rule looks
          at the change in one sweep, and on correlated predictors a sweep
          can move the coefficients by less than the threshold while the
          outer step is still above its own. The inner threshold is
          tightened so that each step is a Newton step again.
        """
        Z, y, n = self.Z, self.y, self.n
        ok = False
        smooth = not np.any(l1 > 0.0)
        inner_tol = self.tol * 1e-2
        prev_step, stalled, guard_moved = np.inf, 0, False
        guard: Optional[Tuple[np.ndarray, np.ndarray]] = None
        held = False
        for _ in range(100):
            eta = a0 + Z @ b
            prob = expit(eta)
            w = prob * (1 - prob)
            if held and guard is not None:
                lo, hi = guard
            else:
                lo, hi = prob < _PMIN, prob > 1 - _PMIN
                if guard is not None and not (
                    np.array_equal(lo, guard[0]) and np.array_equal(hi, guard[1])
                ):
                    guard_moved = True
                guard = (lo, hi)
            prob = np.where(lo, 0.0, np.where(hi, 1.0, prob))
            w = np.where(lo | hi, _PMIN, w)
            if held:
                # an observation outside the held set may now be past it
                w = np.maximum(w, _PMIN * (1 - _PMIN))
            z = eta + (y - prob) / w
            sw = w.sum()
            if self.intercept:
                zbar = float(w @ z / sw)
                xbar = (Z * w[:, None]).sum(axis=0) / sw
            else:
                zbar, xbar = 0.0, np.zeros(self.p)
            Zc = Z - xbar
            gram = (Zc * w[:, None]).T @ Zc / n
            xty = (Zc * w[:, None]).T @ (z - zbar) / n
            direct = _solve_ridge(gram, xty, b, l2) if smooth else None
            if direct is not None:
                new, inner = direct, True
            else:
                new, inner = _cd_gaussian(
                    gram, xty, b.copy(), l1, l2, inner_tol, self.max_iter
                )
            new_a0 = zbar - float(xbar @ new) if self.intercept else 0.0
            step = float(np.max(np.abs(Z @ (new - b) + (new_a0 - a0))))
            b, a0 = new, new_a0
            if step < 1e-10 and inner:
                ok = True
                break
            if inner and step > 0.5 * prev_step:
                stalled += 1
            else:
                stalled, guard_moved = 0, False
            if stalled >= 3:
                if guard_moved and not held and step < _CYCLE_STEP:
                    held = True
                elif direct is None and inner_tol > _INNER_TOL_FLOOR:
                    inner_tol = max(inner_tol * 1e-4, _INNER_TOL_FLOOR)
                stalled, guard_moved = 0, False
            prev_step = step
        return b, a0, ok


@dataclass
class GlmnetResult(ResultProtocolMixin):
    """Result of :func:`glmnet`.

    Attributes
    ----------
    params : pandas.Series
        Coefficients at the selected penalty, on the scale of the data.
    intercept : float
    penalty : float
        The selected ``lambda``.
    lambda_min, lambda_1se : float
        The penalty with the smallest cross-validated error, and the
        largest one within a standard error of it (``nan`` without
        cross-validation).
    path : pandas.DataFrame
        One row per penalty: ``lambda``, ``df`` (non-zero coefficients),
        ``dev_ratio`` (share of deviance explained).
    coefficients : pandas.DataFrame
        Coefficients along the path, one row per penalty, ``intercept``
        first.
    cv : pandas.DataFrame or None
        ``lambda``, ``cvm`` (mean cross-validated error), ``cvsd`` (its
        standard error), ``cvup``, ``cvlo``, ``nzero``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 8))
    >>> df = pd.DataFrame(X, columns=[f"x{j}" for j in range(8)])
    >>> df["y"] = 2 * X[:, 0] - X[:, 1] + rng.normal(size=200)
    >>> fit = sp.glmnet(df, "y", [f"x{j}" for j in range(8)], seed=0)
    >>> isinstance(fit, sp.GlmnetResult)
    True
    >>> bool(fit.lambda_1se >= fit.lambda_min)
    True
    >>> fit.predict(df.head(3)).shape
    (3,)
    """

    _citation_keys = ("friedman2010regularization", "zou2005regularization")

    params: pd.Series
    intercept: float
    penalty: float
    lambda_min: float
    lambda_1se: float
    path: pd.DataFrame
    coefficients: pd.DataFrame
    cv: Optional[pd.DataFrame]
    family: str
    alpha: float
    x: List[str]
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    def _at(self, s: Union[None, str, float]) -> Tuple[float, np.ndarray]:
        if s is None:
            lam = self.penalty
        elif isinstance(s, str):
            key = s.replace(".", "_").lower()
            if key not in ("lambda_min", "lambda_1se"):
                raise MethodIncompatibility(
                    f"glmnet: s must be 'lambda.min', 'lambda.1se' or a "
                    f"penalty on the path, got {s!r}.",
                    recovery_hint="Use s='lambda.min'.",
                )
            lam = getattr(self, key)
            if not np.isfinite(lam):
                raise MethodIncompatibility(
                    f"glmnet: {s} needs cross-validation.",
                    recovery_hint="Fit with cv=True.",
                )
        else:
            lam = float(s)
        lams = self.path["lambda"].to_numpy()
        i = int(np.argmin(np.abs(np.log(lams) - np.log(lam))))
        if abs(lams[i] / lam - 1) > 1e-8:
            raise MethodIncompatibility(
                f"glmnet: {lam!r} is not a penalty on the fitted path.",
                recovery_hint="Refit with lambda_=[...] holding the penalty "
                "you want; coefficients are not interpolated.",
            )
        row = self.coefficients.iloc[i].to_numpy()
        return float(row[0]), row[1:]

    def coef(self, s: Union[None, str, float] = None) -> pd.Series:
        """Coefficients (intercept first) at ``s``: ``'lambda.min'``,
        ``'lambda.1se'``, a penalty on the path, or the selected one."""
        a0, b = self._at(s)
        return pd.Series(np.r_[a0, b], index=["intercept", *self.x])

    @accepts_frames
    def predict(
        self,
        data: Any,
        s: Union[None, str, float] = None,
        type: str = "response",
    ) -> np.ndarray:
        """Predictions at ``s`` for a DataFrame, or for a matrix holding the
        predictors in the order of the fit. ``type='link'`` is the linear
        predictor; ``'response'`` is the mean (a probability for a binomial
        fit)."""
        a0, b = self._at(s)
        if is_matrix(data):
            from .gamma_lasso import predictor_matrix

            eta = a0 + np.asarray(predictor_matrix(data, self.x, "glmnet") @ b)
        else:
            absent = [c for c in self.x if c not in data.columns]
            if absent:
                raise ColumnNotFound.from_missing(
                    absent,
                    list(data.columns),
                    message=f"glmnet: the prediction data lack column(s) {absent}.",
                    extra_hint="Pass every predictor of the fit, including "
                    "those whose coefficient is zero.",
                )
            eta = a0 + data[self.x].to_numpy(dtype=float) @ b
        if type == "link" or self.family == "gaussian":
            return np.asarray(eta, dtype=float)
        if type != "response":
            raise MethodIncompatibility(
                "glmnet: type must be 'response' or 'link'.",
                recovery_hint="Use type='response'.",
            )
        return np.asarray(expit(eta), dtype=float)

    @property
    def n_nonzero(self) -> int:
        return int(np.sum(self.params.to_numpy() != 0))

    def summary(self) -> str:
        kind = {1.0: "lasso", 0.0: "ridge"}.get(self.alpha, "elastic net")
        lines = [
            f"glmnet: {kind} (alpha = {self.alpha:g}), {self.family}",
            "-" * 52,
            f"Observations      : {self.n_obs}",
            f"Predictors        : {len(self.x)}",
            f"Penalties on path : {len(self.path)}",
        ]
        if self.cv is not None:
            lines += [
                f"lambda.min        : {self.lambda_min:.6g}",
                f"lambda.1se        : {self.lambda_1se:.6g}",
                f"CV error at min   : {float(self.cv['cvm'].min()):.6g}",
            ]
        lines += [
            f"Selected lambda   : {self.penalty:.6g}"
            f"  ({self.model_info.get('rule', '')})",
            f"Non-zero          : {self.n_nonzero}",
            "",
            self.params[self.params != 0].round(6).to_string(),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


@refuses_label_columns("x")
def glmnet(
    data: Any,
    y: Any,
    x: Optional[Sequence[str]] = None,
    *,
    alpha: float = 1.0,
    lambda_: Union[None, float, Sequence[float]] = None,
    family: str = "gaussian",
    penalty_factor: Optional[Sequence[float]] = None,
    cv: bool = True,
    n_folds: int = 10,
    foldid: Union[None, str, Sequence[int]] = None,
    rule: str = "min",
    n_lambda: int = 100,
    lambda_min_ratio: Optional[float] = None,
    standardize: bool = True,
    intercept: bool = True,
    seed: Optional[int] = None,
    tol: float = 1e-18,
    max_iter: int = 100_000,
    type_multinomial: str = "ungrouped",
    standardize_response: bool = True,
) -> Any:
    """Lasso, ridge and elastic net with the conventions of R ``glmnet``.

    Minimises, over the intercept and the coefficients,

    ``-loglik / n + lambda * sum_j v_j (alpha |b_j| + (1 - alpha) b_j^2 / 2)``

    (for a Gaussian outcome ``-loglik / n`` is ``RSS / (2 n)``) along a
    decreasing path of ``lambda``, and chooses ``lambda`` by K-fold
    cross-validation.

    Parameters
    ----------
    data : pandas.DataFrame, scipy sparse matrix or 2-D array
        Rows with a missing outcome or predictor are dropped. A scipy sparse
        matrix (one column per predictor) is fitted without being made
        dense, except with ``family='multinomial'``.
    y : str or array
        Outcome: a column of the DataFrame, or with a matrix the vector of
        outcomes. For ``family='binomial'`` it must be coded 0/1; for
        ``'multinomial'`` any labels.
    x : sequence of str
        Predictors, in their original units. Required with a DataFrame; with
        a matrix the names of its columns (default ``x0, x1, ...``).
    alpha : float, default 1.0
        Mixing weight: 1 is the lasso, 0 the ridge.
    lambda_ : float or sequence of float, optional
        Penalties to fit. ``None`` builds ``glmnet``'s path: ``n_lambda``
        values, log-spaced from the smallest penalty that sets every
        penalised coefficient to zero down to ``lambda_min_ratio`` of it,
        stopped early once the deviance explained no longer improves.
    family : {'gaussian', 'binomial', 'multinomial'}
        ``'multinomial'`` is the symmetric multinomial logit: coefficients
        for every class, no reference class, and a
        :class:`GlmnetMultinomialResult` in return.
    penalty_factor : sequence of float, optional
        Multiplier ``v_j`` of the penalty of each predictor. 0 leaves a
        predictor unpenalised; weights ``1 / |b_j|`` from a first-stage fit
        give the adaptive lasso. Rescaled to sum to the number of
        predictors, as in ``glmnet``.
    cv : bool, default True
        Cross-validate. With ``False`` the last penalty of the path is
        selected and ``lambda_min`` / ``lambda_1se`` are ``nan``.
    n_folds : int, default 10
    foldid : sequence of int or str, optional
        Fold label of each row (or a column holding it). Without it rows
        are assigned at random with ``seed``.
    rule : {'min', '1se', 'aic', 'aicc', 'bic'}, default 'min'
        Which penalty ``params``, ``coef()`` and ``predict()`` use by
        default: the one with the smallest cross-validated error, the
        largest within a standard error of it, or the one that minimises an
        information criterion on the full-sample path (no cross-validation
        is run then, and ``path`` gains the three criteria and their degrees
        of freedom ``df_ic``).
    n_lambda : int, default 100
    lambda_min_ratio : float, optional
        Default ``1e-4`` with more rows than predictors, else ``0.01``.
    standardize : bool, default True
        Scale predictors to unit standard deviation (divisor ``n``) before
        penalising. Coefficients are always returned in original units.
    intercept : bool, default True
    seed : int, optional
    tol : float, default 1e-18
        Convergence threshold of coordinate descent, on the largest
        squared coefficient change (standardised units). Much tighter than
        ``glmnet``'s default ``thresh = 1e-7``, so that the fit is the
        minimiser to about nine digits. ``glmnet`` at its default is up
        to 6e-4 from that in the coefficients of the test designs; at
        ``thresh = 1e-14`` it agrees to 1e-6.
    max_iter : int, default 100000
    type_multinomial : {'ungrouped', 'grouped'}, default 'ungrouped'
        Multinomial penalty: on every coefficient separately, or on the
        Euclidean norm of each predictor's coefficients across classes, so
        that a predictor enters or leaves all classes together.
    standardize_response : bool, default True
        Gaussian outcome only. ``False`` states the ridge part of the
        penalty in the units of the outcome as well, the scaling of
        scikit-learn (see Notes). The lasso is the same either way.

    Returns
    -------
    GlmnetResult or GlmnetMultinomialResult

    Notes
    -----
    Conventions shared with ``glmnet``:

    * Predictors are scaled by the standard deviation with divisor ``n``.
    * A Gaussian outcome is scaled to unit variance before the penalty is
      applied and ``lambda`` is reported on the original scale. The lasso
      part does not notice; the ridge part does, so in original units the
      ridge term is ``lambda / sd(y) * (1 - alpha) / 2 * b^2`` (with
      ``intercept=False`` the outcome is not centred and ``sd(y)`` is its
      root mean square). This is why
      ``glmnet(alpha = 0)`` is not the textbook ridge at the same
      ``lambda``.
    * scikit-learn's ``ElasticNet(alpha=a, l1_ratio=r)`` minimises
      ``RSS / (2 n) + a r |b|_1 + a (1 - r) / 2 |b|^2`` with ``y`` as
      given, so ``glmnet(alpha, lambda_, standardize=False)`` is
      ``ElasticNet(alpha=lambda_ * c, l1_ratio=alpha / c)`` with
      ``c = alpha + (1 - alpha) / sd(y)`` (divisor ``n``). For the lasso
      (``alpha = 1``) that is ``Lasso(alpha=lambda_)``; for the ridge,
      ``Ridge(alpha=n * lambda_ / sd(y))``. With ``standardize=True``,
      fit scikit-learn on the predictors divided by their standard
      deviation (divisor ``n``) and divide its coefficients by it.
      ``standardize_response=False`` removes the factor ``sd(y)``: then
      ``c = 1``, and ``glmnet(alpha, lambda_, standardize=False,
      standardize_response=False)`` is ``ElasticNet(alpha=lambda_,
      l1_ratio=alpha)``.
    * The first point of a path built here is the fit with an infinite
      penalty, and the path stops early once the deviance explained no
      longer improves. For the ridge, where no finite penalty sets the
      coefficients to zero, the first point is therefore the null model
      (coefficients of order 1e-36, all counted in ``df``) although it
      carries a finite label.
    * Cross-validation refits the whole path, standardisation included,
      on each training set. With a path built here every training set
      builds its own and is read at the full-sample penalties by linear
      interpolation in ``lambda``; with ``lambda_`` supplied every
      training set is fitted at exactly those penalties. The
      error is the mean squared error (Gaussian) or the binomial deviance
      with probabilities held in ``[1e-5, 1 - 1e-5]``, averaged within
      fold; ``cvsd`` is the standard error of the fold means, weighted by
      fold size.

    * The information criteria are ``-2 log L + c d`` with ``c = 2`` (AIC),
      ``log n`` (BIC) and ``2 n / (n - d - 1)`` (AICc, Hurvich and Tsai
      1989, the default of R ``gamlr``). ``-2 log L`` is ``n log(RSS / n)``
      for a Gaussian outcome and the deviance otherwise. ``d`` counts the
      non-zero coefficients and the intercept; with a ridge part
      (``alpha < 1``) the non-zero ones count by the trace of their smoother
      matrix. For the multinomial lasso ``d`` is the number of non-zero
      coefficients plus ``K - 1`` intercepts.
    * The multinomial penalties are ``sum_jk |b_jk|`` and ``sum_j ||b_j||``.
      The intercepts are reported centred. With an even number of classes
      the pure lasso can have several solutions that differ by a constant
      across the classes of a predictor; the fitted probabilities are the
      same.

    :func:`statspai.shrinkage` is the other penalised regression in the
    package: ridge, lasso and principal components with the penalty stated
    on the residual sum of squares, for comparing predictors by
    cross-validated error. Use this function when the penalty has to mean
    what it means in ``glmnet``, or for the elastic net, a binomial
    outcome, penalty factors, or ``lambda.1se``.

    Inference after selection is a different problem: see
    :func:`statspai.rlasso_effect` and :func:`statspai.dml`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 8))
    >>> cols = [f"x{j}" for j in range(8)]
    >>> df = pd.DataFrame(X, columns=cols)
    >>> df["y"] = 2 * X[:, 0] - X[:, 1] + rng.normal(size=200)
    >>> fit = sp.glmnet(df, "y", cols, alpha=0.5, seed=0)
    >>> bool(fit.params["x0"] > 1.5)
    True
    >>> sparse = fit.coef("lambda.1se")
    >>> bool((sparse != 0).sum() <= (fit.coef("lambda.min") != 0).sum())
    True

    References
    ----------
    [@friedman2010regularization],
    [@zou2005regularization],
    [@zou2006adaptive],
    [@hurvich1989regression]
    """
    if family not in ("gaussian", "binomial", "multinomial"):
        raise MethodIncompatibility(
            "glmnet: family must be 'gaussian', 'binomial' or 'multinomial', "
            f"got {family!r}.",
            recovery_hint="For counts use sp.gamma_lasso(family='poisson').",
        )
    if type_multinomial not in ("ungrouped", "grouped"):
        raise MethodIncompatibility(
            "glmnet: type_multinomial must be 'ungrouped' or 'grouped', got "
            f"{type_multinomial!r}."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise MethodIncompatibility("glmnet: alpha must lie in [0, 1].")
    if rule not in ("min", "1se", *IC_RULES):
        raise MethodIncompatibility(
            "glmnet: rule must be 'min', '1se', 'aic', 'aicc' or 'bic', got "
            f"{rule!r}.",
            recovery_hint="Use rule='min'.",
        )
    design: Optional[Design] = None
    if is_matrix(data):
        names = matrix_names(data.shape[1], x, "glmnet")
        if len(set(names)) != len(names):
            raise MethodIncompatibility("glmnet: the names in x must be unique.")
        if sparse.issparse(data) and family != "multinomial":
            design, yv, keep = read_matrix(data, y, names, "glmnet")
            if isinstance(foldid, str):
                raise MethodIncompatibility(
                    "glmnet: with a matrix, foldid must be a vector.",
                    recovery_hint="Pass one fold label per row.",
                )
            x = names
        else:
            dense = data.toarray() if sparse.issparse(data) else data
            outcome = np.asarray(y).ravel() if not isinstance(y, str) else None
            if outcome is None or len(outcome) != len(dense):
                raise MethodIncompatibility(
                    "glmnet: with a matrix of predictors, y must be the vector "
                    "of outcomes, one per row.",
                    recovery_hint="Pass y=outcome_array.",
                )
            data = pd.DataFrame(dense, columns=names)
            y = "y"
            while y in names:
                y = "_" + y
            data[y] = outcome
            x = names
    elif x is None:
        raise MethodIncompatibility(
            "glmnet: x (the predictor names) is required with a DataFrame.",
            recovery_hint="Pass x=[...].",
        )
    if family == "multinomial":
        from ._glmnet_multinomial import fit_multinomial

        return fit_multinomial(
            data,
            y,
            [x] if isinstance(x, str) else list(x),
            alpha=float(alpha),
            lambda_=lambda_,
            penalty_factor=penalty_factor,
            cv=cv and rule not in IC_RULES,
            n_folds=n_folds,
            foldid=foldid,
            rule=rule,
            n_lambda=n_lambda,
            lambda_min_ratio=lambda_min_ratio,
            standardize=standardize,
            intercept=intercept,
            seed=seed,
            max_iter=max_iter,
            grouped=type_multinomial == "grouped",
        )
    x_arg = x
    x = [x] if isinstance(x, str) else list(x)
    if not x:
        raise MethodIncompatibility("glmnet: at least one predictor is required.")
    if design is None:
        check_columns(
            data,
            {
                "y": y,
                "x": x_arg if isinstance(x_arg, str) else x,
                "foldid": foldid if isinstance(foldid, str) else None,
            },
            function="glmnet",
        )
        keep = data[[y, *x]].notna().all(axis=1).to_numpy()
        df = data.loc[keep]
        try:
            X = df[x].to_numpy(dtype=float)
            yv = df[y].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "glmnet: the outcome and predictors must be numeric.",
                recovery_hint="Encode categorical predictors as indicators.",
            ) from exc
        n, p = X.shape
    else:
        n, p = design.n, design.p
    if n < 3:
        raise DataInsufficient("glmnet: fewer than three complete rows.")
    if family == "binomial" and not np.isin(np.unique(yv), (0.0, 1.0)).all():
        raise MethodIncompatibility(
            "glmnet: a binomial outcome must be coded 0/1.",
            recovery_hint="Recode the outcome.",
        )
    if family == "binomial" and len(np.unique(yv)) < 2:
        raise DataInsufficient("glmnet: the binomial outcome has one class.")
    if penalty_factor is None:
        vp = np.ones(p)
    else:
        vp = penalty_factors(penalty_factor, p)

    def path_of(rows: Optional[np.ndarray] = None) -> Any:
        """The path object on all rows, or on the rows of a mask."""
        ym = yv if rows is None else yv[rows]
        if design is not None:
            return SparsePath(
                design if rows is None else design.rows(rows),
                ym,
                family,
                float(alpha),
                vp,
                standardize,
                intercept,
                max_iter,
                standardize_response,
            )
        return _Path(
            X if rows is None else X[rows],
            ym,
            family,
            float(alpha),
            vp,
            standardize,
            intercept,
            tol,
            max_iter,
            standardize_response,
        )

    full = path_of()
    user_path = lambda_ is not None
    if user_path:
        lambdas = user_lambdas(lambda_)
    else:
        ratio = (
            float(lambda_min_ratio)
            if lambda_min_ratio is not None
            else (1e-4 if n > p else 1e-2)
        )
        lambdas = full.lambda_max * np.exp(
            np.linspace(0.0, np.log(ratio), int(n_lambda))
        )
    fit = full.fit(lambdas, auto=not user_path)
    k = len(fit["dev"])
    lambdas = lambdas[:k]
    converged = full.converged

    cv_table: Optional[pd.DataFrame] = None
    lam_min = lam_1se = float("nan")
    if cv and k > 1 and rule not in IC_RULES:
        folds = fold_labels(foldid, data, keep, n, n_folds, seed)
        K = int(folds.max()) + 1
        fold_err = np.full((K, k), np.nan)
        sizes = np.bincount(folds, minlength=K).astype(float)
        for f in range(K):
            test = folds == f
            if family == "binomial" and len(np.unique(yv[~test])) < 2:
                raise DataInsufficient(
                    "glmnet: a training fold holds one class only.",
                    recovery_hint="Use fewer folds or stratified fold labels.",
                )
            sub = path_of(~test)
            if user_path:
                out = sub.fit(lambdas, auto=False)
                a0_f, beta_f = out["a0"], out["beta"]
            else:
                # cv.glmnet lets each training set build its own path and
                # reads it at the full-sample penalties: linear
                # interpolation in lambda between the two neighbouring
                # points of the fold's path, held flat beyond its ends.
                own = sub.lambda_max * np.exp(
                    np.linspace(0.0, np.log(ratio), int(n_lambda))
                )
                out = sub.fit(own, auto=True)
                grid = own[: len(out["dev"])][::-1]  # increasing
                a0_f = np.interp(lambdas, grid, out["a0"][::-1])
                beta_f = np.column_stack(
                    [np.interp(lambdas, grid, out["beta"][::-1, j]) for j in range(p)]
                )
            converged = converged and sub.converged
            if design is None:
                eta = a0_f[:, None] + beta_f @ X[test].T  # k x n_test
            else:
                held = design.csc[np.flatnonzero(test)]
                eta = a0_f[:, None] + np.asarray(held @ beta_f.T).T
            if family == "gaussian":
                fold_err[f] = np.mean((yv[test][None, :] - eta) ** 2, axis=1)
            else:
                prob = np.clip(expit(eta), _PMIN, 1 - _PMIN)
                yt = yv[test][None, :]
                fold_err[f] = -2.0 * np.mean(
                    yt * np.log(prob) + (1 - yt) * np.log(1 - prob), axis=1
                )
        cv_table, lam_min, lam_1se = cv_summary(
            lambdas, fold_err, sizes, (fit["beta"] != 0).sum(axis=1)
        )
    if not converged:
        bad = sorted(set(full.failed), reverse=True)
        where = (
            "at lambda = "
            + ", ".join(f"{v:.6g}" for v in bad[:5])
            + (" ..." if len(bad) > 5 else "")
            if bad
            else "at some penalty of a cross-validation fold"
        )
        retried = (
            " (also after a warm-started retry along a decreasing path)"
            if family == "binomial"
            else ""
        )
        warnings.warn(
            f"glmnet: the fit did not converge {where}{retried}; pass a "
            "decreasing lambda_ sequence ending at that penalty, raise "
            "max_iter, or drop the smallest penalties.",
            ConvergenceWarning,
            stacklevel=2,
        )
    ic: Optional[pd.DataFrame] = None
    if rule in IC_RULES:
        # the path on the scale the penalty applies to
        if design is None:
            M, unit, ys = full.Z, np.where(full.sd > 0, full.sd, 1.0), full.ys
        else:
            dense = sparse.issparse(design.csc) and float(alpha) < 1.0
            M = design.csc.toarray() if dense else np.zeros((n, p))
            unit, ys = np.where(full.unit > 0, full.unit, 1.0), full.ys
            M = M / unit if dense else M
        dfs = np.empty(k)
        for i in range(k):
            b_i = fit["beta"][i] * unit
            w = np.ones(n)
            if family == "binomial" and float(alpha) < 1.0:
                shift = fit["a0"][i]
                if design is None:
                    shift = shift + fit["beta"][i] @ full.mean
                pr = expit(shift + M @ b_i)
                w = pr * (1.0 - pr)
            l2 = lambdas[i] / ys * (1.0 - float(alpha)) * vp
            dfs[i] = effective_df(M, b_i, l2, w)
        if family == "gaussian":
            scale2 = float(full.null_dev * full.ys**2)
            with np.errstate(divide="ignore"):
                m2ll = n * np.log(scale2 * (1.0 - fit["dev"]))
        else:
            m2ll = n * float(full.null_dev) * (1.0 - fit["dev"])
        ic = information_criteria(m2ll, dfs, n)
        ic.insert(0, "df_ic", dfs)
        chosen, how = float(lambdas[int(np.argmin(ic[rule]))]), rule
    elif cv_table is None:
        chosen, how = float(lambdas[-1]), "last penalty of the path"
    elif rule == "min":
        chosen, how = lam_min, "lambda.min"
    else:
        chosen, how = lam_1se, "lambda.1se"
    i = int(np.argmin(np.abs(lambdas - chosen)))
    coefs = pd.DataFrame(
        np.column_stack([fit["a0"], fit["beta"]]), columns=["intercept", *x]
    )
    path = pd.DataFrame(
        {
            "lambda": lambdas,
            "df": (fit["beta"] != 0).sum(axis=1),
            "dev_ratio": fit["dev"],
        }
    )
    if ic is not None:
        path = pd.concat([path, ic], axis=1)
    return GlmnetResult(
        params=pd.Series(fit["beta"][i], index=x),
        intercept=float(fit["a0"][i]),
        penalty=chosen,
        lambda_min=lam_min,
        lambda_1se=lam_1se,
        path=path,
        coefficients=coefs,
        cv=cv_table,
        family=family,
        alpha=float(alpha),
        x=list(x),
        n_obs=int(n),
        model_info={
            "rule": how,
            "n_folds": None if cv_table is None else int(folds.max()) + 1,
            "penalty_factor": vp,
            "standardize": bool(standardize),
            "intercept": bool(intercept),
            "standardize_response": bool(standardize_response),
            "sparse": design is not None,
            "lambda_max": float(full.lambda_max),
            "converged": bool(converged),
            "null_deviance": float(full.null_dev),
        },
    )
