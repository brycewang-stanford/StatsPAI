"""Maximum likelihood with a user-written log-likelihood.

``sp.mle`` is the counterpart of Stata ``mlexp`` / ``ml model lf`` and R
``maxLik`` / ``optim(..., hessian = TRUE)``: the user writes the
log-likelihood of one observation as a function of the parameter vector,
and gets the maximum, its covariance (observed information, outer product
of gradients, robust or cluster sandwich) and a regular coefficient table.

Derivatives are taken by the complex-step method when the log-likelihood
is written with complex-safe numpy / scipy primitives (``np.exp``,
``np.log``, ``scipy.special.ndtr`` / ``log_ndtr`` / ``gammaln`` ...),
which gives scores exact to rounding; otherwise by central differences, as
Stata's ``mlexp`` does. The complex-step scores are checked against a
finite difference at the start, so a function that silently drops the
imaginary part (``np.abs``, ``np.maximum``, ``astype(float)``) falls back
to finite differences instead of returning wrong derivatives.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core.results import EconometricResults
from ..exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from ._mle_bounds import BoundSpec, maximise_in_box, read_bounds, restrict

__all__ = ["mle"]

_VCE = {
    "oim": "oim",
    "nonrobust": "oim",
    "opg": "opg",
    "robust": "robust",
    "r": "robust",
    "cluster": "cluster",
}

_DERIVATIVES = ("auto", "complex", "numeric")

# numpy >= 1.25 moved the warning to np.exceptions
_ComplexWarning = getattr(getattr(np, "exceptions", np), "ComplexWarning")


def _as_start(
    start: Union[Sequence[float], np.ndarray, Mapping[str, float]],
    param_names: Optional[Sequence[str]],
) -> Tuple[np.ndarray, List[str]]:
    if isinstance(start, Mapping):
        if param_names is not None:
            raise MethodIncompatibility(
                "mle: start= is a dict, which already names the parameters; "
                "drop param_names=.",
                recovery_hint="Pass start={'b0': 0.0, ...} or start=[...] "
                "with param_names=[...], not both.",
            )
        names = [str(k) for k in start.keys()]
        theta = np.asarray([float(v) for v in start.values()], dtype=float)
    else:
        theta = np.atleast_1d(np.asarray(start, dtype=float)).ravel()
        if param_names is None:
            names = [f"theta{j + 1}" for j in range(theta.size)]
        else:
            names = [str(n) for n in param_names]
            if len(names) != theta.size:
                raise MethodIncompatibility(
                    f"mle: param_names has {len(names)} name(s) but start= has "
                    f"{theta.size} value(s).",
                    recovery_hint="Give one name per starting value.",
                )
    if theta.size == 0:
        raise MethodIncompatibility(
            "mle: start= is empty; there is no parameter to estimate.",
            recovery_hint="Pass one starting value per parameter.",
        )
    if not np.all(np.isfinite(theta)):
        raise MethodIncompatibility(
            "mle: start= contains a non-finite value.",
            recovery_hint="Start every parameter at a finite value.",
        )
    if len(set(names)) != len(names):
        raise MethodIncompatibility(
            "mle: parameter names must be unique.",
            recovery_hint="Rename the duplicated parameters.",
        )
    return theta, names


# Finite-difference steps, in units of a parameter's natural length (see
# ``_Likelihood.scales``): eps**(1/3) for first and eps**(1/4) for second
# differences, the steps that balance truncation against rounding error;
# eps**(1/6) for second differences with Richardson's extrapolation.
_EPS = float(np.finfo(float).eps)
_STEP_GRAD = _EPS ** (1.0 / 3.0)
_STEP_HESS = _EPS ** (1.0 / 4.0)
_STEP_RICH = _EPS ** (1.0 / 6.0)


class _Likelihood:
    """The user's log-likelihood with its derivatives."""

    def __init__(
        self,
        loglik: Callable[..., Any],
        data: Optional[pd.DataFrame],
        gradient: Optional[Callable[..., Any]],
    ) -> None:
        self._f = loglik
        self._data = data
        self._gradient = gradient
        self.per_obs = True
        self.mode = "numeric"
        self._h_cache: Optional[np.ndarray] = None
        # (theta, natural lengths, second differences) of the last search
        self._scale_at: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def raw(self, theta: np.ndarray) -> np.ndarray:
        out = self._f(theta) if self._data is None else self._f(theta, self._data)
        return np.asarray(out)

    def obs(self, theta: np.ndarray) -> np.ndarray:
        """Per-observation log-likelihood (a length-1 array for a total)."""
        out = self.raw(theta)
        if out.ndim == 0:
            out = out.reshape(1)
        return out.ravel()

    def total(self, theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(np.sum(np.real(self.obs(theta))))
        return value if np.isfinite(value) else -np.inf

    def magnitude(self, theta: np.ndarray) -> float:
        """``1 + sum |l_i|``: the size of the rounding error of ``total``."""
        with np.errstate(all="ignore"):
            value = float(np.sum(np.abs(np.real(self.obs(theta)))))
        return 1.0 + value if np.isfinite(value) else 1.0

    # -- step sizes ------------------------------------------------------
    def scales(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Natural length of every parameter and the second differences.

        The natural length ``s_j`` is the move of parameter ``j`` that
        changes the log-likelihood by its own size through the curvature,
        ``|d2 l / d theta_j^2| s_j^2 = 1 + sum |l_i|``. It is found by
        searching for the step ``h = eps**(1/4) s_j`` whose second
        difference ``|l(theta + h) - 2 l(theta) + l(theta - h)|`` is
        ``sqrt(eps)`` times that size. A step tied to
        ``max(1, |theta_j|)`` does not follow the units of the data: the
        coefficient of ``price`` (in dollars) in a log-scale equation is
        ~1e-5, a step of 6e-6 moved the index by 0.1, and ``sp.mle``
        stopped short of the maximum with scores 7% off.

        Returns ``(s, d2)`` with ``d2[j]`` the second difference of the
        total at the step ``eps**(1/4) s_j`` (signed), reused for the
        diagonal of the Hessian.
        """
        theta = np.asarray(theta, dtype=float)
        cached = self._scale_at
        if cached is not None and np.array_equal(cached[0], theta):
            return cached[1], cached[2]
        k = theta.size
        f0 = self.total(theta)
        target = _STEP_HESS**2 * self.magnitude(theta)
        mag = np.maximum(1.0, np.abs(theta))
        if self._h_cache is not None and self._h_cache.size == k:
            guess = self._h_cache.copy()
        else:
            guess = _STEP_HESS * mag
        h_out = _STEP_HESS * mag
        d2 = np.full(k, np.nan)
        for j in range(k):
            h = float(guess[j])
            for _ in range(60):
                tp, tm = theta.copy(), theta.copy()
                tp[j] += h
                tm[j] -= h
                fp, fm = self.total(tp), self.total(tm)
                if not (np.isfinite(fp) and np.isfinite(fm) and np.isfinite(f0)):
                    h /= 10.0
                else:
                    diff = fp + fm - 2.0 * f0
                    D = abs(diff)
                    if D > 0 and 0.25 * target <= D <= 4.0 * target:
                        h_out[j] = tp[j] - theta[j]
                        d2[j] = diff
                        break
                    factor = 100.0 if D <= 0 else float(np.sqrt(target / D))
                    h *= min(max(factor, 0.01), 100.0)
                if not (1e-14 * mag[j] < h < 1e8 * mag[j]):
                    break
        self._h_cache = h_out.copy()
        s = h_out / _STEP_HESS
        self._scale_at = (theta.copy(), s, d2)
        return s, d2

    # -- scores ----------------------------------------------------------
    def _numeric_scores(self, theta: np.ndarray, widen: float = 1.0) -> np.ndarray:
        """Central-difference scores at steps ``eps**(1/3)`` natural lengths."""
        s, _ = self.scales(theta)
        h = widen * _STEP_GRAD * s
        cols = []
        for j in range(theta.size):
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h[j]
            tm[j] -= h[j]
            with np.errstate(all="ignore"):
                cols.append(
                    (np.real(self.obs(tp)) - np.real(self.obs(tm))) / (tp[j] - tm[j])
                )
        return np.column_stack(cols)

    def scores(self, theta: np.ndarray, widen: float = 1.0) -> np.ndarray:
        if self._gradient is not None:
            g = (
                self._gradient(theta)
                if self._data is None
                else self._gradient(theta, self._data)
            )
            g = np.asarray(g, dtype=float)
            if g.ndim == 1:
                g = g.reshape(1, -1)
            return np.asarray(g)
        if self.mode == "complex":
            from ._optim_helpers import complex_step_scores

            return complex_step_scores(self.obs, theta)
        return self._numeric_scores(theta, widen)

    def hessian(self, theta: np.ndarray, final: bool = True) -> np.ndarray:
        """Hessian of the total log-likelihood.

        ``final=False`` (the Newton iterations) skips the Richardson
        extrapolation of the complex-step and finite-difference Hessians,
        which only the standard errors need.
        """
        theta = np.asarray(theta, dtype=float)
        k = theta.size
        if self._gradient is None and self.mode == "complex":
            from ._optim_helpers import ml_scores_hessian

            return ml_scores_hessian(self.obs, theta, extrapolate=final)[1]
        s, d2 = self.scales(theta)
        if self._gradient is not None:
            # central difference of the analytic total score
            h = _STEP_GRAD * s
            H = np.empty((k, k))
            for j in range(k):
                tp, tm = theta.copy(), theta.copy()
                tp[j] += h[j]
                tm[j] -= h[j]
                H[:, j] = (
                    self.scores(tp).sum(axis=0) - self.scores(tm).sum(axis=0)
                ) / (tp[j] - tm[j])
            return 0.5 * (H + H.T)
        # second differences of the total at steps eps**(1/4) natural
        # lengths (error ~sqrt(eps) of each entry). The standard errors get
        # Richardson's extrapolation from steps eps**(1/6) and twice that
        # (error ~eps**(2/3)): an ill-conditioned information matrix (a
        # constant beside regressors in the thousands) magnified 3e-8 in the
        # entries into 2e-6 in the standard errors.
        H = self._second_differences(theta, _STEP_HESS * s, d2)
        if final:
            h = _STEP_RICH * s
            H1 = self._second_differences(theta, h, None)
            H2 = self._second_differences(theta, 2.0 * h, None)
            HR = (4.0 * H1 - H2) / 3.0
            if np.all(np.isfinite(HR)):
                H = HR
        return H

    def _second_differences(
        self, theta: np.ndarray, h: np.ndarray, d2: Optional[np.ndarray]
    ) -> np.ndarray:
        """Central second differences of the total at steps ``h``."""
        k = theta.size
        f0 = self.total(theta)
        H = np.empty((k, k))
        for i in range(k):
            if d2 is not None and np.isfinite(d2[i]):
                H[i, i] = d2[i] / h[i] ** 2
            else:
                tp, tm = theta.copy(), theta.copy()
                tp[i] += h[i]
                tm[i] -= h[i]
                H[i, i] = (self.total(tp) + self.total(tm) - 2.0 * f0) / h[i] ** 2
            for j in range(i + 1, k):
                f = []
                for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    t = theta.copy()
                    t[i] += a * h[i]
                    t[j] += b * h[j]
                    f.append(self.total(t))
                H[i, j] = H[j, i] = (f[0] - f[1] - f[2] + f[3]) / (4.0 * h[i] * h[j])
        return H

    # -- set-up ----------------------------------------------------------
    def choose_mode(self, theta: np.ndarray, derivatives: str) -> None:
        """Complex step when the function supports it, else differences."""
        first = self.obs(theta)
        if first.size == 1:
            self.per_obs = False
        if not np.all(np.isfinite(np.real(first))):
            raise MethodIncompatibility(
                "mle: the log-likelihood is not finite at start=.",
                recovery_hint="Choose starting values where every "
                "observation's log-likelihood is finite (e.g. a positive "
                "scale, probabilities inside (0, 1)).",
            )
        if self._gradient is not None or derivatives == "numeric":
            self.mode = "numeric"
            return
        ok = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", _ComplexWarning)
                from ._optim_helpers import complex_step_scores

                cs = complex_step_scores(self.obs, theta).sum(axis=0)
            if np.all(np.isfinite(cs)):
                ok = self._complex_matches_differences(theta, cs)
        except (TypeError, ValueError, _ComplexWarning):
            ok = False
        if derivatives == "complex" and not ok:
            raise MethodIncompatibility(
                "mle: derivatives='complex' was requested but the "
                "log-likelihood is not complex-safe (its complex-step "
                "scores do not match finite differences at start=).",
                recovery_hint="Write it with np.exp / np.log / "
                "scipy.special functions and no np.abs / np.maximum / "
                "astype(float), or pass derivatives='numeric'.",
            )
        self.mode = "complex" if ok else "numeric"

    def _complex_matches_differences(self, theta: np.ndarray, cs: np.ndarray) -> bool:
        """Do the complex-step scores agree with central differences?

        The differences are taken at steps scaled to each parameter's
        natural length ``s_j`` and compared in the unit of the score,
        ``(1 + sum |l_i|) / s_j``: a central difference is accurate to
        about ``eps**(2/3)`` of that unit, so ``1e-6`` of it plus ``1e-4``
        relative separates rounding from a function that drops the
        imaginary part (whose complex-step score is 0 or of the wrong
        size). Steps of ``eps**(1/3) max(1, |theta_j|)`` made the
        difference itself 7% wrong for a coefficient of a regressor in
        the thousands and rejected a complex-safe likelihood.
        """
        s, _ = self.scales(theta)
        fd = self._numeric_scores(theta).sum(axis=0)
        if not np.all(np.isfinite(fd)):
            return False
        unit = self.magnitude(theta) / s
        tol = 1e-6 * unit + 1e-4 * np.maximum(np.abs(fd), np.abs(cs))
        return bool(np.all(np.abs(cs - fd) <= tol))


class _NewtonModel:
    """Quadratic model of the log-likelihood at one point, equilibrated.

    Coordinates are scaled by ``sqrt|diag(H)|`` so a unit move changes
    the log-likelihood by about one half along every parameter, whatever
    its units. Where ``-H`` is positive definite the full step is the
    Newton-Raphson step; elsewhere (Stata's "(not concave)") the
    eigenvalues of the scaled ``-H`` are replaced by their absolute
    values, floored at 1e-3 of the largest, so the step still climbs.
    """

    def __init__(self, g: np.ndarray, H: np.ndarray) -> None:
        A = -0.5 * (H + H.T)
        d = np.sqrt(np.abs(np.diag(A)))
        self.d = np.where(np.isfinite(d) & (d > 0), d, 1.0)
        self.As = A / np.outer(self.d, self.d)
        self.gs = g / self.d
        lam, V = np.linalg.eigh(self.As)
        self.concave = bool(np.all(lam > 0))
        if self.concave:
            self.full = np.linalg.solve(self.As, self.gs)
        else:
            top = float(np.max(np.abs(lam)))
            lam = np.maximum(np.abs(lam), 1e-3 * top)
            self.full = V @ ((V.T @ self.gs) / lam)
        # Newton decrement g'(-H)^{-1} g (with the modified Hessian)
        self.decrement = float(self.gs @ self.full)

    def step(self, radius: float) -> Tuple[np.ndarray, float, float]:
        """Step within ``radius`` (scaled norm), its length and predicted gain."""
        p = self.full
        length = float(np.linalg.norm(p))
        if length > radius:
            p = p * (radius / length)
            length = radius
        gain = float(self.gs @ p - 0.5 * p @ self.As @ p)
        return p / self.d, length, gain


def _maximise(
    lik: _Likelihood,
    theta0: np.ndarray,
    maxiter: int,
    tol: float,
    inside: Optional[Callable[[np.ndarray], bool]] = None,
) -> Tuple[np.ndarray, int]:
    """Newton-Raphson inside a trust region, with backing off.

    Every iteration takes the Newton step of :class:`_NewtonModel`,
    shortened to the trust radius (in the equilibrated scale, starting at
    1). A step is accepted only when the log-likelihood is finite and
    rises by at least 1e-4 of what the quadratic model predicts;
    otherwise the radius is cut to a quarter of the step and the step
    retried, so a point outside the parameter space (NaN or ``-inf``
    there) is backed off. The radius doubles after a step that hit it
    with a gain close to the prediction and shrinks after a poor one.
    Iteration stops after the step whose Newton decrement
    ``g'(-H)^{-1} g`` is below ``tol`` at a concave point, or when the
    radius collapses.

    A quasi-Newton search started from the identity took a first step
    the size of the raw gradient, and plain Newton steps from a
    non-concave start are as long as the inverse of a small curvature:
    both left the domain of a beta mixture (Blair, Coppock and
    Humphreys, declaration 19.2) whose density written with ``gammaln``
    stays finite there, so nothing called them back.

    ``inside`` marks the points a step may go to (the box of ``lower=`` /
    ``upper=``); a step that leaves it is treated as one that leaves the
    parameter space.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    ll = lik.total(theta)
    n_iter = 0
    radius = 1.0
    model: Optional[_NewtonModel] = None
    for _ in range(maxiter * 20):
        if n_iter >= maxiter:
            break
        if model is None:
            with np.errstate(all="ignore"):
                g = lik.scores(theta).sum(axis=0)
                H = lik.hessian(theta, final=False)
            if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
                break
            try:
                model = _NewtonModel(g, H)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(model.full)):
                break
        step, length, gain = model.step(radius)
        cand = theta + step
        ll_new = lik.total(cand) if inside is None or inside(cand) else -np.inf
        if model.concave and model.decrement < tol:
            # at the maximum: a last (full) step if it does not lose
            if length < float(np.linalg.norm(model.full)):
                radius = float(np.linalg.norm(model.full))
                continue
            if np.isfinite(ll_new) and ll_new >= ll:
                theta, ll = cand, ll_new
                n_iter += 1
            break
        rho = (ll_new - ll) / gain if (np.isfinite(ll_new) and gain > 0) else -1.0
        if not rho >= 1e-4:
            radius = 0.25 * length
            if radius < 1e-10:
                break
            continue
        theta, ll = cand, ll_new
        n_iter += 1
        model = None
        if rho > 0.75 and length >= 0.99 * radius:
            radius *= 2.0
        elif rho < 0.25:
            radius = 0.25 * length
    return theta, n_iter


@records_call("mle")
def mle(
    loglik: Callable[..., Any],
    start: Union[Sequence[float], np.ndarray, Mapping[str, float]],
    data: Optional[pd.DataFrame] = None,
    *,
    param_names: Optional[Sequence[str]] = None,
    vce: str = "oim",
    cluster: Optional[Union[str, Sequence[Any], np.ndarray]] = None,
    gradient: Optional[Callable[..., Any]] = None,
    derivatives: str = "auto",
    maxiter: int = 500,
    tol: float = 1e-8,
    alpha: float = 0.05,
    lower: BoundSpec = None,
    upper: BoundSpec = None,
) -> EconometricResults:
    """Maximum likelihood estimation of a user-written log-likelihood.

    The analogue of Stata ``mlexp`` / ``ml model lf`` and R ``maxLik`` or
    ``optim(..., hessian = TRUE)``: ``loglik`` returns the log-likelihood
    contribution of every observation, ``sp.mle`` maximises their sum and
    reports the estimates with standard errors from the observed
    information (Stata's default ``vce(oim)``), the outer product of
    gradients, or a robust / cluster sandwich.

    Parameters
    ----------
    loglik : callable
        ``loglik(theta, data)`` (or ``loglik(theta)`` when ``data`` is
        None) returning the ``(n,)`` per-observation log-likelihood. A
        scalar total is accepted for ``vce='oim'`` only, since the other
        covariances need per-observation scores.
    start : sequence of float or dict
        Starting values. A dict ``{"name": value}`` also names the
        parameters.
    data : pd.DataFrame, optional
        Passed to ``loglik`` (and ``gradient``) as the second argument.
    param_names : sequence of str, optional
        Parameter names when ``start`` is a sequence; default
        ``theta1, theta2, ...``.
    vce : {'oim', 'opg', 'robust', 'cluster'}, default 'oim'
        ``'oim'`` inverse observed information (negative Hessian);
        ``'opg'`` inverse outer product of the per-observation scores;
        ``'robust'`` the sandwich with Stata's ``N/(N-1)`` factor;
        ``'cluster'`` the cluster sandwich with ``G/(G-1)`` (needs
        ``cluster=``). ``'nonrobust'`` is a synonym of ``'oim'``.
    cluster : str or array-like, optional
        Cluster variable (a column of ``data`` or one label per
        observation). Implies ``vce='cluster'``.
    gradient : callable, optional
        ``gradient(theta, data)`` returning the ``(n, k)`` per-observation
        scores (Stata ``mlexp, derivative()``). The Hessian is then a
        central difference of the summed scores.
    derivatives : {'auto', 'complex', 'numeric'}, default 'auto'
        How derivatives are taken when ``gradient`` is not given:
        complex step (exact scores; needs a complex-safe ``loglik``) or
        central differences. ``'auto'`` uses the complex step when the
        function supports it. Difference steps follow each parameter's
        natural length (the move that changes the log-likelihood through
        its curvature), so a coefficient of a regressor in thousands gets
        a step a thousand times smaller than one of a regressor in units.
    maxiter : int, default 500
        Newton-Raphson iterations.
    tol : float, default 1e-8
        Newton-Raphson stops after the iteration whose Newton decrement
        ``g'(-H)^{-1} g`` (about twice the distance to the maximum in
        log-likelihood units) is below ``tol``, or when no step raises
        the log-likelihood.
    alpha : float, default 0.05
        Significance level of the confidence intervals.
    lower, upper : dict, sequence or float, optional
        Bounds of the parameters (R ``bbmle::mle2(method="L-BFGS-B",
        lower=, upper=)``): a dict ``{"name": value}`` for some of them, one
        value per parameter, or one number for all. ``start`` must lie
        inside. When no bound binds the result is that of the unbounded
        call. A parameter that ends on a bound is listed in
        ``model_info['at_bound']`` with a warning, see Notes.

    Returns
    -------
    EconometricResults
        ``params`` and ``std_errors`` named as the parameters; ``vcov()``
        the chosen covariance; ``diagnostics['log_likelihood']``,
        ``'aic'``, ``'bic'``; ``model_info['converged']`` (Stata's rule
        ``g'(-H)^{-1}g < 1e-5`` at a negative definite Hessian) and
        ``model_info['derivatives']`` (``'complex'``, ``'numeric'`` or
        ``'analytic'``). Inference is z-based, as Stata's ``mlexp``.

    Raises
    ------
    MethodIncompatibility
        Unknown ``vce`` / ``derivatives``, a non-finite log-likelihood at
        ``start``, or a scalar log-likelihood with a sandwich ``vce``.

    Notes
    -----
    The maximum is found by Newton-Raphson, as Stata's ``ml``: where the
    Hessian is not negative definite its eigenvalues are made positive,
    and every step is halved until the log-likelihood is finite and does
    not fall. A ``loglik`` that returns NaN or ``-inf`` outside the
    parameter space (``np.log`` of a negative number) is thus kept
    inside it. Parameters are otherwise unrestricted: write a positive
    scale as ``exp(ln_s)`` and a probability as ``expit(a)``, as with
    ``mlexp``. A ``loglik`` that returns finite numbers outside the
    space (``gammaln`` of a negative shape) gives the search no signal
    to back off. A singular Hessian at the maximum (a parameter not
    identified) gives NaN standard errors with a warning rather than
    numbers from a pseudo-inverse.

    A maximum on a bound is not a zero of the score, and the estimate of
    that parameter is not asymptotically normal. Its standard error is
    therefore NaN and the other parameters get the standard errors of the
    fit with it fixed at the bound (what a refit without it reports).
    ``bbmle`` inverts the Hessian of all parameters there instead, under a
    warning that the result may be unreliable. ``aic`` and ``bic`` count
    every parameter, as ``bbmle`` does.

    Examples
    --------
    A probit written as a likelihood:

    >>> import numpy as np, pandas as pd
    >>> from scipy import special
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=500)})
    >>> df["y"] = (0.5 + 1.0 * df["x"] + rng.normal(size=500) > 0).astype(float)
    >>> def ll(theta, d):
    ...     xb = theta[0] + theta[1] * d["x"].to_numpy()
    ...     y = d["y"].to_numpy()
    ...     return y * special.log_ndtr(xb) + (1 - y) * special.log_ndtr(-xb)
    >>> fit = sp.mle(ll, {"_cons": 0.0, "x": 0.0}, data=df)
    >>> ref = sp.probit("y ~ x", data=df).params.to_numpy()
    >>> bool(np.allclose(fit.params.to_numpy(), ref, atol=1e-6))
    True
    """
    if derivatives not in _DERIVATIVES:
        raise MethodIncompatibility(
            f"mle: derivatives={derivatives!r} is not one of {_DERIVATIVES}.",
            recovery_hint="Use 'auto', 'complex' or 'numeric'.",
        )
    if not callable(loglik):
        raise MethodIncompatibility(
            "mle: loglik must be a callable returning the per-observation "
            "log-likelihood.",
            recovery_hint="Pass loglik=lambda theta, data: ...",
        )
    vce_key = str(vce).strip().lower()
    if vce_key not in _VCE:
        raise MethodIncompatibility(
            f"mle: vce={vce!r} is not supported.",
            recovery_hint="Use 'oim', 'opg', 'robust' or 'cluster'.",
        )
    kind = _VCE[vce_key]
    if cluster is not None:
        kind = "cluster"
    if kind == "cluster" and cluster is None:
        raise MethodIncompatibility(
            "mle: vce='cluster' needs cluster=.",
            recovery_hint="Pass cluster=<column name or labels>.",
        )
    theta0, names = _as_start(start, param_names)
    box = read_bounds(lower, upper, names, theta0)
    lik = _Likelihood(loglik, data, gradient)
    lik.choose_mode(theta0, derivatives)
    if not lik.per_obs and (kind != "oim" or gradient is not None):
        raise MethodIncompatibility(
            f"mle: vce={vce!r} needs per-observation scores, but loglik "
            "returns a single total.",
            recovery_hint="Return the (n,) vector of observation "
            "log-likelihoods instead of their sum.",
        )

    free = np.ones(theta0.size, dtype=bool)
    optimal = True
    if box is None:
        theta, n_iter = _maximise(lik, theta0, maxiter, tol)
    else:
        theta, n_iter, free, optimal = maximise_in_box(
            lik, theta0, box[0], box[1], maxiter, tol, _maximise
        )
    ll = lik.total(theta)
    if not np.isfinite(ll):
        raise MethodIncompatibility(
            "mle: the log-likelihood is not finite at the end of the search.",
            recovery_hint="Reparameterise (exp() for scales) or change start=.",
        )
    # From here on ``theta`` and the derivatives are those of the free
    # parameters; a parameter on its bound is held there.
    theta_all = theta
    if free.any():
        lik = restrict(lik, theta_all, free)
        theta = theta_all[free]
        H = lik.hessian(theta)
        S = lik.scores(theta) if lik.per_obs else None
    else:  # every parameter on a bound
        H = np.zeros((0, 0))
        S = lik.scores(theta)[:, free] if lik.per_obs else None

    from ._optim_helpers import newton_converged, se_from_vcov

    n = int(S.shape[0]) if S is not None else (len(data) if data is not None else 0)
    k = int(free.sum())
    try:
        eig = np.linalg.eigvalsh(-0.5 * (H + H.T))
        concave = bool(np.all(eig > 0))
    except np.linalg.LinAlgError:
        concave = False
    # Judge convergence afresh at the final point (Stata's rule
    # g'(-H)^{-1} g < 1e-5 at a negative definite Hessian). With
    # finite-difference scores the rule must also hold at twice the step,
    # so a gradient that is zero only through truncation error does not
    # pass.
    if S is not None or k == 0:
        g_tot = np.zeros(0) if S is None else S.sum(axis=0)
    else:
        g_tot = lik.scores(theta).sum(axis=0)
    small = bool(np.all(np.isfinite(g_tot))) and bool(np.all(np.abs(g_tot) < 1e-6))
    converged = k == 0 or (concave and (newton_converged(g_tot, H) or small))
    if converged and k and lik.mode == "numeric" and gradient is None:
        g_wide = lik.scores(theta, widen=2.0).sum(axis=0)
        converged = newton_converged(g_wide, H) or (
            bool(np.all(np.isfinite(g_wide))) and float(np.max(np.abs(g_wide))) < 1e-6
        )
    converged = converged and optimal
    if not converged:
        warnings.warn(
            "mle: no maximum was reached (the Hessian is not negative "
            "definite or the gradient is not zero). The reported numbers "
            "are not maximum likelihood estimates; model_info['converged'] "
            "is False.",
            ConvergenceWarning,
            stacklevel=2,
        )

    if concave:
        bread = np.linalg.inv(-H)
    else:
        bread = np.full((k, k), np.nan)
    if kind == "oim":
        V = bread
    elif kind == "opg":
        assert S is not None
        try:
            V = np.linalg.inv(S.T @ S)
        except np.linalg.LinAlgError:
            V = np.full((k, k), np.nan)
    else:
        from ..core._vcov import ml_vcov

        assert S is not None
        cl = None
        if kind == "cluster":
            if isinstance(cluster, str):
                if data is None or cluster not in data.columns:
                    raise MethodIncompatibility(
                        f"mle: cluster={cluster!r} is not a column of data.",
                        recovery_hint="Pass a column of data or an array of labels.",
                    )
                cl = data[cluster].to_numpy()
            else:
                cl = np.asarray(cluster)
            if cl.shape[0] != n:
                raise MethodIncompatibility(
                    f"mle: cluster has {cl.shape[0]} labels for {n} observations.",
                    recovery_hint="Give one cluster label per observation.",
                )
            if pd.Series(cl).isna().any():
                raise MethodIncompatibility(
                    "mle: cluster labels contain missing values.",
                    recovery_hint="Drop or fill the rows with a missing cluster.",
                )
            if len(pd.unique(cl)) < 2:
                raise DataInsufficient(
                    "mle: the cluster sandwich needs at least two clusters.",
                    recovery_hint="Use vce='robust' or a coarser model.",
                )
        V = ml_vcov(bread, S, kind=kind, clusters=cl)
    se = se_from_vcov(V) if k else np.empty(0)
    at_bound = [name for name, inner in zip(names, free) if not inner]
    if at_bound:
        warnings.warn(
            AssumptionWarning(
                f"mle: {at_bound} ended on a bound. Their standard errors are "
                "not defined, and the others are those of the fit with these "
                "parameters fixed there.",
                diagnostics={"at_bound": at_bound},
            ),
            stacklevel=2,
        )
    if not np.all(np.isfinite(se)):
        warnings.warn(
            "mle: some standard errors are not defined (singular or "
            "indefinite information); the parameter may not be identified.",
            ConvergenceWarning,
            stacklevel=2,
        )

    if at_bound:
        keep = np.flatnonzero(free)
        V_all = np.full((free.size, free.size), np.nan)
        V_all[np.ix_(keep, keep)] = V
        se_all = np.full(free.size, np.nan)
        se_all[keep] = se
        V, se = V_all, se_all
    theta, k = theta_all, theta_all.size
    params = pd.Series(theta, index=names)
    std_errors = pd.Series(se, index=names)
    bic = -2.0 * ll + np.log(n) * k if n > 0 else float("nan")
    model_info = {
        "model_type": "Maximum likelihood (user-written)",
        "method": "ML",
        "vce": kind,
        "derivatives": "analytic" if gradient is not None else lik.mode,
        "converged": bool(converged),
        "gradient_norm": float(np.max(np.abs(g_tot))) if g_tot.size else 0.0,
        "n_iter": n_iter,
        "alpha": alpha,
    }
    if box is not None:
        model_info["at_bound"] = at_bound
        model_info["bounds"] = {
            name: (float(a), float(b)) for name, a, b in zip(names, *box)
        }
    if kind == "cluster":
        model_info["cluster"] = cluster if isinstance(cluster, str) else "array"
        model_info["n_clusters"] = int(len(pd.unique(np.asarray(cl))))
    with warnings.catch_warnings():
        if at_bound:  # already explained above
            warnings.filterwarnings("ignore", "Standard errors are not finite")
        result = EconometricResults(
            params=params,
            std_errors=std_errors,
            model_info=model_info,
            data_info={
                "n_obs": n,
                "nobs": n,
                "df_resid": max(n - k, 1) if n else 1,
                "inference": "z",
                "var_cov": V,
                "var_names": list(names),
            },
            diagnostics={
                "log_likelihood": float(ll),
                "aic": -2.0 * ll + 2.0 * k,
                "bic": float(bic),
            },
        )
    from ._ldv_predict import refuse_predict

    refuse_predict(
        result,
        "sp.mle",
        "the likelihood is user-written, so StatsPAI does not know what a "
        "prediction is.",
    )
    return result
