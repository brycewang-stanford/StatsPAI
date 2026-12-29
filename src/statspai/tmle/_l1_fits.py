"""Converged L1 fits for the Highly Adaptive Lasso.

On a step-function basis with hundreds of correlated columns, first-order
solvers stop well short of the optimum at their default tolerances, and
running them to convergence takes far longer than the rest of the estimator.
Both fits below find the support and solve the first-order conditions on it,
which are smooth there. The result is accepted only if it keeps the signs and
satisfies the optimality conditions of the columns left out, so it is the
solution and not an approximation to it.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np
from scipy.special import expit

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning

_PATH_POINTS = 30
_TOL = 1e-10
_MAX_SWEEPS = 200_000
_MAX_ROUNDS = 5_000


def lasso_fit(B: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    """``min (1/2n)||y - b0 - B b||^2 + alpha ||b||_1``: ``(b, b0)``."""
    from ..selection._lasso_cd import lasso_path

    mu, ybar = B.mean(axis=0), float(np.mean(y))
    X, z = np.ascontiguousarray(B - mu), y - ybar
    top = float(np.max(np.abs(X.T @ z))) / len(z)
    if top <= alpha:
        return np.zeros(B.shape[1]), ybar
    if alpha <= 0:
        # no penalty: least squares, of minimum norm when not unique
        beta = _lstsq(X, z, rcond=None)[0]
        return beta, ybar - float(mu @ beta)
    # warm start from the empty model down to the penalty asked for
    grid = np.geomspace(top, alpha, _PATH_POINTS)
    path, _ = lasso_path(X, z, grid[:-1], _MAX_SWEEPS, 1e-5)
    last, short = lasso_path(X, z, grid[-1:], _MAX_SWEEPS, _TOL, start=path[-1:])
    if short:
        warnings.warn(
            "HALRegressor: the lasso did not converge.",
            ConvergenceWarning,
            stacklevel=3,
        )
    beta = last[-1]
    return beta, ybar - float(mu @ beta)


def _logit_on_support(
    Z: np.ndarray,
    t: np.ndarray,
    C: Any,
    theta: np.ndarray,
    free_last: bool = False,
) -> Optional[np.ndarray]:
    """Newton's method on the support of ``theta``; ``None`` unless the
    result solves ``min ||theta||_1 + C sum log(1 + exp(-y z'theta))``.
    ``C`` may differ by row; ``free_last`` takes the last coefficient out of
    the penalty."""
    in_model = theta != 0
    if free_last:  # also when the start has it at zero: it is not selected
        in_model[-1] = True
    active = np.flatnonzero(in_model)
    s, Za = np.sign(theta[active]), Z[:, active]
    penalised = np.ones(len(active), dtype=bool)
    if free_last:
        penalised = active != len(theta) - 1
        s = np.where(penalised, s, 0.0)
    b = theta[active].copy()
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(Za @ b)))
        grad = Za.T @ (C * (p - t)) + s
        hess = (Za * (C * p * (1.0 - p))[:, None]).T @ Za
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        b = b - step
        if not np.all((np.sign(b) == s)[penalised]):
            return None
        # an empty support (a balanced outcome under a strong penalty) is solved
        size = np.max(np.abs(b), initial=1.0)
        if np.max(np.abs(step), initial=0.0) <= 1e-12 * size:
            break
    else:
        return None
    out = np.zeros_like(theta)
    out[active] = b
    score = Z.T @ (C * (1.0 / (1.0 + np.exp(-(Za @ b))) - t))
    score[active] = 0.0
    return out if np.max(np.abs(score), initial=0.0) <= 1.0 + 1e-9 else None


class L1LogitPath:
    """``min (1/n) sum log(1 + exp(-+ z'theta)) + lam sum |theta_j|``, exactly.

    The problem of ``glmnet(family = "binomial", standardize = FALSE)``: the
    last coefficient is the constant and carries no penalty. An active-set
    Newton method: solve on the columns in the model with their signs held,
    drop a column whose coefficient reaches zero, add columns that violate
    the optimality conditions, stop when none does. Every accepted step lowers
    the objective, so no support comes back and the search ends. Successive
    calls to :meth:`solve` start from the last solution.

    ``B`` holds zeros and ones. Of columns that are equal (or opposite) on
    these rows only the first enters, as in a cyclic search. On other rows
    they differ: a step at a held-out value repeats the step next to it.
    """

    def __init__(self, B: np.ndarray, t: np.ndarray):
        self.width = B.shape[1]
        self.kept = _distinct(B)
        self.Z = np.column_stack([B[:, self.kept], np.ones(len(t))])
        self.t = np.asarray(t, dtype=float)
        share = float(self.t.mean())
        self.theta = np.zeros(self.Z.shape[1])
        self.theta[-1] = np.log(share / (1.0 - share))
        self.sign = np.zeros(len(self.theta))
        self.active = np.zeros(len(self.theta), dtype=bool)
        self.active[-1] = True

    def strongest(self) -> float:
        """The smallest penalty that keeps every column out."""
        score = self.Z[:, :-1].T @ (self.t - self.t.mean())
        return float(np.max(np.abs(score), initial=0.0)) / len(self.t)

    def loss(self) -> float:
        """Twice the negative log likelihood per row."""
        eta = self.Z @ self.theta
        return 2.0 * float(np.mean(np.logaddexp(0.0, eta) - self.t * eta))

    def solve(self, lam: float) -> np.ndarray:
        """Coefficients at the penalty ``lam``."""
        pen, batch = lam * len(self.t), 8
        # ten times the precision to which _descent solves flat directions; the
        # score is a sum of rounded terms and says nothing finer about a penalty
        # that is close to zero
        least = max(1e-8 * pen, 1e-14 * len(self.t))
        self._pen = pen
        best, idle = np.inf, 0
        for _ in range(_MAX_ROUNDS):
            before = self.theta.copy()
            self._on_support()
            score = self.Z.T @ (expit(self.Z @ self.theta) - self.t)
            excess = np.where(self.active, 0.0, np.abs(score) - pen)
            worst = np.argsort(-excess, kind="stable")[:batch]
            worst = worst[excess[worst] > least]
            value = self._objective(self.Z, self.theta)
            idle = 0 if value < best - 1e-14 * abs(value) else idle + 1
            best = min(best, value)
            # Dependent columns can take turns over a violation that is only
            # rounding: nothing is gained, and this is the solution.
            left = excess[worst].max(initial=0.0)
            settled = idle > 3 and left <= max(1e-6 * pen, 1e-12 * len(self.t))
            if settled or not worst.size:
                return self.coefficients()
            if np.array_equal(before, self.theta):
                batch = 1  # a single column always moves the way it should
                worst = worst[:1]
            self.active[worst] = True
            self.sign[worst] = -np.sign(score[worst])
        warnings.warn(
            "HALClassifier: the L1 logit did not converge.",
            ConvergenceWarning,
            stacklevel=4,
        )
        return self.coefficients()

    def coefficients(self) -> np.ndarray:
        """One coefficient for every column of ``B``, the constant last."""
        out = np.zeros(self.width + 1)
        out[self.kept], out[-1] = self.theta[:-1], self.theta[-1]
        return out

    def _objective(self, Za: np.ndarray, b: np.ndarray) -> float:
        eta = Za @ b
        fit = float(np.sum(np.logaddexp(0.0, eta) - self.t * eta))
        return fit + self._pen * float(np.sum(np.abs(b[:-1])))

    def _on_support(self) -> None:
        """Solve for the columns in the model; drop those that reach zero."""
        near, tol = 0, 1e-9 * self._pen
        for _ in range(_MAX_ROUNDS):
            idx = np.flatnonzero(self.active)
            Za, b, s = self.Z[:, idx], self.theta[idx], self.sign[idx]
            p = expit(Za @ b)
            grad = Za.T @ (p - self.t) + self._pen * s
            hess = (Za * np.maximum(p * (1.0 - p), 1e-15)[:, None]).T @ Za
            step, bounded = _descent(hess, grad, tol)
            stuck = (b == 0) & (s != 0) & (step * s <= 0)
            if stuck.any():
                self.active[idx[stuck]] = False
                self.sign[idx[stuck]] = 0.0
                continue
            shrinks = step * s < 0
            room = np.full(len(b), np.inf)
            room[shrinks] = -b[shrinks] / step[shrinks]
            j = int(np.argmin(room))
            size = min(1.0, room[j]) if bounded else float(room[j])
            if not np.isfinite(size):
                return
            hit = size == room[j]
            value = self._objective(Za, b)
            slack = 1e-13 * abs(value)
            while not self._objective(Za, b + size * step) <= value + slack:
                size, hit = size / 2, False
                if size < 1e-12:
                    return
            b = b + size * step
            if hit:
                b[j] = 0.0
                self.active[idx[j]] = False
                self.sign[idx[j]] = 0.0
            self.theta[idx] = b
            if not bounded and not hit:
                tol = np.inf  # no real descent there: leave flat directions alone
            if hit or not bounded:
                continue
            # Rounding is about 1e-15 a row in the gradient, more along nearly
            # dependent columns. Once a step no longer lowers the objective a
            # few more are the last ones: Newton converges quadratically.
            slope = float(np.max(np.abs(grad)))
            length = float(np.max(np.abs(step)))
            near += value - self._objective(Za, b) <= 1e-14 * abs(value)
            exact = slope <= max(1e-11 * self._pen, 1e-15 * len(self.t))
            if exact or length <= 1e-12 * max(1.0, np.max(np.abs(b))) or near > 4:
                return


def _distinct(B: np.ndarray) -> np.ndarray:
    """The first of every group of equal or opposite 0/1 columns, constants
    left out."""
    on = np.asarray(B) > 0.5
    bits = np.packbits(on ^ on[0], axis=0).T
    _, first = np.unique(bits, axis=0, return_index=True)
    first = np.sort(first)
    return np.asarray(first[bits[first].any(axis=1)])


def _descent(hess: np.ndarray, grad: np.ndarray, tol: float) -> Tuple[np.ndarray, bool]:
    """Newton step, and whether its length means anything.

    Columns that are linearly dependent leave directions along which the
    likelihood is flat. If the penalty falls along one, that is the step and
    it runs until a coefficient reaches zero.
    """
    d = np.sqrt(np.diag(hess))
    scaled = hess / np.outer(d, d)
    try:
        root = np.linalg.cholesky(scaled)
        if np.min(np.diag(root)) > 1e-5:
            half = np.linalg.solve(root, grad / d)
            return -np.linalg.solve(root.T, half) / d, True
    except np.linalg.LinAlgError:
        pass
    values, vectors = np.linalg.eigh(scaled)
    along = vectors.T @ (grad / d)
    flat = values < 1e-10
    # what the other directions leave in the flat ones by rounding does not count
    if np.max(np.abs(along[flat]), initial=0.0) > max(tol, 1e-6 * np.abs(along).max()):
        return -(vectors[:, flat] @ along[flat]) / d, False
    keep = ~flat
    return -(vectors[:, keep] @ (along[keep] / values[keep])) / d, True


def l1_logit(B: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    """Coefficients of the L1 logit at one penalty, the constant last."""
    path = L1LogitPath(B, t)
    top = path.strongest()
    if lam < top:
        for step in np.geomspace(top, lam, _PATH_POINTS)[1:-1]:
            path.solve(float(step))
    return path.solve(lam)


def l1_logit_cv(
    B: np.ndarray, t: np.ndarray, fold: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L1 logit at the penalty with the smallest held-out deviance.

    The rule of R's ``cv.glmnet(family = "binomial", type.measure =
    "deviance", lambda = path)`` at ``lambda.min``, with the
    ``lambda.min.ratio = 1e-4`` of ``hal9001``: 100 penalties from the smallest
    that keeps every column out down to 1e-4 of it, equally spaced in logs; the
    path ends early once the model explains 99.9% of the deviance or a step
    adds less than 1e-5 of it; the same penalty per row in every fold, solved
    there and not interpolated (``cv.glmnet`` interpolates when ``lambda`` is
    not given); held-out probabilities kept within 1e-5 of 0 and 1; of equal
    penalties the strongest.

    Returns the coefficients (the constant last), the penalties and the mean
    held-out deviance at each.
    """
    path = L1LogitPath(B, t)
    top = path.strongest()
    if not top > 0:  # nothing to select from
        return path.coefficients(), np.array([1.0]), np.array([path.loss()])
    null = path.loss()
    lams, thetas, explained = np.geomspace(top, 1e-4 * top, 100), [], [0.0]
    for k, lam in enumerate(lams):
        thetas.append(path.solve(float(lam)))
        explained.append(1.0 - path.loss() / null)
        gain = explained[-1] - explained[-2]
        if explained[-1] > 0.999 or (k >= 4 and gain < 1e-5):
            break
    lams = lams[: len(thetas)]
    loss = np.zeros(len(lams))
    for f in np.unique(fold):
        out = fold == f
        part = L1LogitPath(B[~out], t[~out])
        Z = np.column_stack([B[out], np.ones(int(out.sum()))])
        for k, lam in enumerate(lams):
            p = np.clip(expit(Z @ part.solve(float(lam))), 1e-5, 1.0 - 1e-5)
            loss[k] -= 2.0 * float(np.sum(np.log(np.where(t[out] == 1, p, 1.0 - p))))
    return thetas[int(np.argmin(loss))], lams, loss / len(t)
