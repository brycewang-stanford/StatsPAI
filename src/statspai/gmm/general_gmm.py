"""
General GMM (Generalized Method of Moments) framework.

Estimates the parameter solving ``E[g(theta, data)] = 0`` for an arbitrary
user-supplied moment function, with one-step, two-step, iterated, and
continuously-updated weights.

Equivalent to Stata's ``gmm`` and R's ``gmm::gmm()``.

Design notes
------------
Three things in here are easy to get subtly wrong and are therefore
handled explicitly rather than left to a default:

**The moment covariance.** ``S`` can be estimated centred
(``E[(m - m̄)(m - m̄)']``, R's ``gmm`` default) or uncentred
(``E[m m']``, Stata's). At the optimum the two nearly coincide, but only
nearly, and the gap propagates into the weight, the standard errors, and
the J statistic. ``center`` exposes the choice; the default follows
Stata.

**The "unadjusted" variance.** ``(D'WD)^{-1}/n`` is the variance of the
GMM estimator *only when ``W`` is the efficient weight* ``S^{-1}``. With
any other weight the estimator's variance is the sandwich, and reporting
the efficient formula understates it. Asking for ``se='unadjusted'``
under an inefficient weight now warns instead of silently returning the
wrong number.

**Affine moment conditions.** When ``g`` is affine in ``theta`` — the
common case, covering every linear IV / 2SLS moment — the GMM problem has
a closed-form solution and running an optimiser on it only adds error.
The Jacobian is probed at two parameter values; if it does not move, the
closed form is used and ``diagnostics['n_iter']`` is 0.

References
----------
Hansen, L.P. (1982).
"Large Sample Properties of Generalized Method of Moments Estimators."
*Econometrica*, 50(4), 1029-1054. [@hansen1982large]

Hansen, L.P., Heaton, J. & Yaron, A. (1996).
"Finite-Sample Properties of Some Alternative GMM Estimators."
*Journal of Business & Economic Statistics*, 14(3), 262-280. [@hansen1996finite]

Newey, W.K. & West, K.D. (1987).
"A Simple, Positive Semi-Definite, Heteroskedasticity and
Autocorrelation Consistent Covariance Matrix."
*Econometrica*, 55(3), 703-708. [@newey1987simple]
"""

import warnings
from typing import Any, Callable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from .._aliases import accepts_aliases
from ..core._call_record import records_call
from ..core._joint_wald import efficient_weight, is_singular
from ..core._linalg import pinv as _pinv
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

_VALID_METHODS = ("onestep", "twostep", "iterative", "cue")
_VALID_SE = ("robust", "unadjusted")
_VALID_VCOV = ("mds", "iid", "hac", "cluster")


def _as_moments(moment_fn: Any, theta: Any, data: Any) -> np.ndarray:
    """Evaluate the moment function into a 2-D ``(n, q)`` array."""
    G = np.asarray(moment_fn(np.asarray(theta, dtype=float), data), dtype=float)
    if G.ndim == 1:
        G = G[:, None]
    return G


def _numeric_jacobian(
    g_bar: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, q: int
) -> np.ndarray:
    """Central-difference Jacobian ``D = d gbar / d theta'`` of shape (q, k)."""
    theta = np.asarray(theta, dtype=float)
    k = theta.size
    D = np.zeros((q, k))
    for j in range(k):
        step = 1e-6 * max(1.0, abs(float(theta[j])))
        ej = np.zeros(k)
        ej[j] = step
        D[:, j] = (g_bar(theta + ej) - g_bar(theta - ej)) / (2.0 * step)
    return D


def _omega(
    M: np.ndarray,
    *,
    vcov: str,
    center: bool,
    cluster: Optional[np.ndarray],
    hac_bandwidth: Optional[int],
) -> np.ndarray:
    """Moment covariance ``S``, by the requested convention.

    ``center`` subtracts the sample mean of the moments first: R's ``gmm``
    does this by default, Stata's does not. The choice changes ``S``, and
    through it the efficient weight, the standard errors and J.
    """
    n = M.shape[0]
    if center:
        M = M - M.mean(axis=0)

    if vcov == "cluster":
        codes = np.asarray(cluster)
        S = np.zeros((M.shape[1], M.shape[1]))
        for code in np.unique(codes):
            gc = M[codes == code].sum(axis=0)
            S += np.outer(gc, gc)
        S_mean: np.ndarray = S / n
        return S_mean

    if vcov == "hac":
        # resolved by gmm(): never None here
        bw = int(hac_bandwidth) if hac_bandwidth else 1
        S = M.T @ M / n
        # Bartlett weights evaluated at lag / bandwidth, so the weight
        # vanishes at lag == bandwidth. This is R ``sandwich``'s
        # convention; Newey-West state it as 1 - lag/(q+1) for truncation
        # lag q, which is the same thing with bandwidth = q + 1. Getting
        # this off by one moves HAC standard errors by percent-level
        # amounts.
        for lag in range(1, bw):
            w = 1.0 - lag / bw
            gamma = M[lag:].T @ M[:-lag] / n
            S += w * (gamma + gamma.T)
        S_hac: np.ndarray = S
        return S_hac

    # 'mds' and 'iid' both estimate S by the moment outer product. For
    # cross-sectional moments the two assumptions coincide; they part
    # company only through the serial-correlation term, which is what the
    # 'hac' branch adds.
    S_outer: np.ndarray = M.T @ M / n
    return S_outer


def _safe_inv(A: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:  # pragma: no cover - near-singular guard
        return _pinv(A)


def _weight_root(W: np.ndarray) -> Optional[np.ndarray]:
    """Upper-triangular ``R`` with ``R'R = W``, or ``None`` if ``W`` is not PD.

    Working with ``R D`` instead of ``D'WD`` keeps the condition number of
    the Jacobian rather than its square.
    """
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or not np.all(np.isfinite(W)):
        return None
    try:
        root: np.ndarray = np.linalg.cholesky((W + W.T) / 2.0).T
    except np.linalg.LinAlgError:
        return None
    return root


def _inverse_root(S: np.ndarray) -> Optional[np.ndarray]:
    """``R`` with ``R'R = S^{-1}`` from the Cholesky factor of ``S`` itself.

    ``S = L L'`` gives ``R = L^{-1}``; the inverse of ``S`` is never formed.
    """
    try:
        L = np.linalg.cholesky((S + S.T) / 2.0)
    except np.linalg.LinAlgError:
        return None
    root: np.ndarray = solve_triangular(L, np.eye(L.shape[0]), lower=True)
    return root


def _qr_full_rank(A: np.ndarray) -> Optional[tuple]:
    """Thin QR of ``A`` (q x k), or ``None`` when ``A`` is rank deficient."""
    if not np.all(np.isfinite(A)):
        return None
    Q, R = np.linalg.qr(A)
    d = np.abs(np.diag(R))
    if d.size == 0 or d.min() <= d.max() * max(A.shape) * np.finfo(float).eps:
        return None
    return Q, R


def _exact_solver(D: np.ndarray) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """``x -> D^{-1} x`` for a square, numerically nonsingular Jacobian.

    Returns ``None`` when ``D`` is not square or is singular to working
    precision, so the caller falls back to the weighted least-squares form.
    """
    if D.ndim != 2 or D.shape[0] != D.shape[1] or not np.all(np.isfinite(D)):
        return None
    qr = _qr_full_rank(D)
    if qr is None:
        return None
    Q, R = qr

    def solve_D(x: np.ndarray) -> np.ndarray:
        out: np.ndarray = solve_triangular(R, Q.T @ x)
        return out

    return solve_D


def _gn_step(D: np.ndarray, W_mat: np.ndarray, gb: np.ndarray) -> np.ndarray:
    """Gauss-Newton step ``-(D'WD)^{-1} D'W gbar`` without the cross-product.

    Exactly identified with a nonsingular Jacobian: ``-D^{-1} gbar``, which
    does not involve ``W``. Otherwise the least-squares solution of
    ``R D step = -R gbar`` (``R'R = W``) by QR. The explicit normal-equation
    form is kept only as the fallback for a weight that is not positive
    definite or a rank-deficient Jacobian.
    """
    solve_D = _exact_solver(D)
    if solve_D is not None:
        return -solve_D(gb)
    root = _weight_root(W_mat)
    if root is not None:
        qr = _qr_full_rank(root @ D)
        if qr is not None:
            Q, R = qr
            step: np.ndarray = -solve_triangular(R, Q.T @ (root @ gb))
            return step
    DtW = D.T @ W_mat
    legacy: np.ndarray = -_safe_inv(DtW @ D) @ (DtW @ gb)
    return legacy


@records_call("gmm")
@accepts_aliases(vce="vcov")
def gmm(
    moment_fn: Callable[[np.ndarray, Optional[pd.DataFrame]], Any],
    theta0: np.ndarray,
    data: Optional[pd.DataFrame] = None,
    W: Optional[np.ndarray] = None,
    method: str = "twostep",
    se: str = "robust",
    maxiter: int = 200,
    tol: float = 1e-8,
    param_names: Optional[List[str]] = None,
    alpha: float = 0.05,
    jacobian: Optional[Callable[[np.ndarray, Optional[pd.DataFrame]], Any]] = None,
    vcov: str = "mds",
    cluster: Optional[Any] = None,
    hac_bandwidth: Optional[int] = None,
    center: bool = False,
    sandwich_weight: str = "reestimated",
    small: bool = True,
    weight_is_efficient: bool = False,
) -> EconometricResults:
    """
    General GMM estimator for arbitrary moment conditions.

    Minimizes ``Q(theta) = gbar(theta)' W gbar(theta)`` where
    ``gbar(theta) = (1/n) sum_i g_i(theta)``.

    Parameters
    ----------
    moment_fn : callable
        ``g(theta, data) -> ndarray`` of shape ``(n, q)``: the moment
        contribution of each observation.
    theta0 : np.ndarray
        Starting values. Also the expansion point for the closed form when
        the moments are affine.
    data : pd.DataFrame, optional
        Passed through to ``moment_fn``.
    W : np.ndarray, optional
        Weighting matrix ``(q, q)`` for the first step. Defaults to the
        identity. Supplying one and asking for ``se='unadjusted'`` warns
        unless ``weight_is_efficient=True`` declares it efficient.
    method : {'onestep', 'twostep', 'iterative', 'cue'}, default 'twostep'
    se : {'robust', 'unadjusted'}, default 'robust'
        ``'robust'`` returns the sandwich, valid for any ``W``.
        ``'unadjusted'`` returns the efficient-GMM variance
        ``(D'WD)^{-1}/n``, which describes the estimator *only* at the
        efficient weight; otherwise it warns (see ``weight_is_efficient``).
    maxiter : int, default 200
    tol : float, default 1e-8
    param_names : list of str, optional
    alpha : float, default 0.05
    jacobian : callable, optional
        ``D(theta, data) -> ndarray`` of shape ``(q, k)``, the derivative
        of the *average* moment. Supplying it removes finite-difference
        error from the standard errors and from the affine test.
    vcov : {'mds', 'iid', 'hac', 'cluster'}, default 'mds'
        Estimator for the moment covariance ``S``.
    cluster : array-like, optional
        Group labels, one per moment row. Required when ``vcov='cluster'``.
    hac_bandwidth : int, optional
        Bartlett bandwidth for ``vcov='hac'``; the kernel vanishes at
        ``lag == hac_bandwidth``, so ``hac_bandwidth = L + 1`` weights
        ``L`` lags. Default (``None``): ``L = floor(4 (n/100)^(2/9))``, the lag
        rule the library's other HAC variances use
        (recorded in ``model_info['hac_lags']``). Until 1.40.2 the default
        was bandwidth 1, which weights no lag, so ``'hac'`` equalled
        ``'mds'``.
    center : bool, default False
        Centre the moments before forming ``S``. ``False`` matches Stata,
        ``True`` matches R's ``gmm``.
    sandwich_weight : {'reestimated', 'estimation'}, default 'reestimated'
        Weight inside the robust variance of the two-step / iterated
        estimators.  ``'reestimated'`` uses ``S⁻¹`` re-evaluated at the
        final estimate, so the sandwich collapses to ``(D'S⁻¹D)⁻¹/n`` (R
        ``gmm::gmm``).  ``'estimation'`` uses the weight the final round was
        *minimised* with -- computed from the penultimate estimate -- with
        ``S`` at the final estimate: ``(D'WD)⁻¹ D'WSWD (D'WD)⁻¹ / n``, as
        Stata's ``gmm`` documents in its Methods and formulas.  The two
        coincide for the iterated estimator at convergence and for the
        one-step estimator; for two-step they differ at order 1/n.
    small : bool, default True
        Reference distribution of the reported t statistics, p-values and
        intervals. ``True``: t with ``n - k`` degrees of freedom (as
        :func:`sp.iv` with ``small=True``). ``False``: the normal, as Stata
        ``gmm`` and R ``gmm::summary`` report. The variance is the same;
        ``result.inference_rule()`` states which applies.
    weight_is_efficient : bool, default False
        Declare that the ``W`` you pass is a consistent estimate of
        ``S^{-1}``, the inverse of the covariance of the moments. SUR and
        3SLS written as one-step GMM are the usual case: under conditional
        homoskedasticity the weight ``inv(Sigma kron Z'Z/n)`` is efficient
        although it is not the heteroskedasticity-robust ``S^{-1}``, and
        ``(D'WD)^{-1}/n`` is the textbook variance. With
        ``method='onestep', se='unadjusted'`` the warning is then dropped
        and Hansen's J is reported, at that weight. It is a statement about
        your weight that nothing checks; ``W`` must be given.

    Returns
    -------
    EconometricResults
        ``diagnostics`` carries ``J_stat`` / ``J_df`` / ``J_p``,
        ``converged``, and ``n_iter`` (0 when the closed form was used).
        ``J_stat`` / ``J_p`` are ``None`` after ``method='onestep'`` (with
        ``J_note``): J is chi2 only at the efficient weight, and Stata's
        ``estat overid`` is not available after one-step estimation;
        ``weight_is_efficient=True`` brings it back.
        ``J_stat`` uses the weight the final round was minimised with
        (Stata ``estat overid``); ``J_stat_reestimated`` / ``J_p_reestimated``
        re-evaluate ``S`` at the final estimate (the QuantEcon lectures'
        version; R ``gmm``'s ``specTest`` uses the estimation weight, like
        Stata). The two differ at order 1/n after ``'twostep'``.
        With fewer clusters than moments ``S`` is singular: ``'twostep'``
        then weights as many moments as its rank allows and counts
        ``J_df`` among those, as Stata's ``gmm`` does, with a warning
        (``J_stat_reestimated`` is NaN); ``'iterative'`` and ``'cue'``
        refuse.
        ``converged`` is False, with a ``ConvergenceWarning``, when the
        optimiser stopped before the objective stopped improving.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> z1, z2, u = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    >>> x1 = 0.7 * z1 + 0.5 * z2 + u + rng.normal(size=n)
    >>> y = 1.0 + 2.0 * x1 + u + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'x1': x1, 'z1': z1, 'z2': z2})
    >>>
    >>> def moment_fn(theta, data):
    ...     y, X, Z = data['y'].values, data[['x1']].values, data[['z1', 'z2']].values
    ...     X_full = np.column_stack([np.ones(len(y)), X])
    ...     resid = y - X_full @ theta
    ...     Z_full = np.column_stack([np.ones(len(y)), Z])
    ...     return resid[:, np.newaxis] * Z_full
    >>>
    >>> result = sp.gmm(moment_fn, theta0=np.zeros(2), data=df,
    ...                 param_names=['_cons', 'x1'])
    >>> bool(result is not None)
    True
    >>> result.diagnostics['n_iter']  # affine moments -> closed form
    0
    """
    if method not in _VALID_METHODS:
        raise ValueError(
            f"gmm: method must be one of {_VALID_METHODS}, got {method!r}."
        )
    if se not in _VALID_SE:
        raise ValueError(f"gmm: se must be one of {_VALID_SE}, got {se!r}.")
    if vcov not in _VALID_VCOV:
        raise ValueError(f"gmm: vcov must be one of {_VALID_VCOV}, got {vcov!r}.")
    if sandwich_weight not in ("reestimated", "estimation"):
        raise MethodIncompatibility(
            "gmm: sandwich_weight must be 'reestimated' or 'estimation', got "
            f"{sandwich_weight!r}."
        )
    if not isinstance(small, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"gmm: small must be True or False, got {small!r}.",
            recovery_hint="small=True: t(n - k); small=False: z (Stata gmm).",
        )

    if not isinstance(weight_is_efficient, (bool, np.bool_)):
        raise MethodIncompatibility(
            "gmm: weight_is_efficient must be True or False, got "
            f"{weight_is_efficient!r}.",
            recovery_hint="It declares that the W you pass estimates S^-1.",
        )
    if weight_is_efficient and (W is None or method != "onestep"):
        raise MethodIncompatibility(
            "gmm: weight_is_efficient=True describes a weight you pass for "
            "method='onestep'; "
            + (
                "W= was not given."
                if W is None
                else f"method={method!r} replaces W after the first step."
            ),
            recovery_hint="Pass W= with method='onestep', or drop "
            "weight_is_efficient (the updating methods weight by S^-1).",
        )

    theta0 = np.asarray(theta0, dtype=float).ravel()
    k = theta0.size
    G0 = _as_moments(moment_fn, theta0, data)
    n, q = int(G0.shape[0]), int(G0.shape[1])

    if q < k:
        raise ValueError(
            f"gmm: the model is under-identified — {q} moment condition(s) "
            f"for {k} parameter(s). Add moments or drop parameters; this is "
            "an identification failure, not a numerical one."
        )

    if vcov == "cluster":
        if cluster is None:
            raise ValueError("gmm: vcov='cluster' requires a `cluster` array.")
        cluster = np.asarray(cluster).ravel()
        if cluster.size != n:
            raise ValueError(
                f"gmm: `cluster` has {cluster.size} entries but the moment "
                f"function returned {n} rows."
            )
        if pd.isna(pd.Series(cluster)).any():
            # ``codes == nan`` never matches: those rows left S silently.
            raise MethodIncompatibility(
                "gmm: `cluster` has missing labels.",
                recovery_hint="Give every moment row a cluster label.",
                diagnostics={"n_missing": int(pd.isna(pd.Series(cluster)).sum())},
            )

    hac_lags: Optional[int] = None
    if vcov == "hac":
        if hac_bandwidth is None:
            hac_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
            hac_bandwidth = hac_lags + 1
        else:
            if int(hac_bandwidth) < 1:
                raise MethodIncompatibility(
                    f"gmm: hac_bandwidth must be >= 1, got {hac_bandwidth!r}.",
                    recovery_hint="hac_bandwidth = L + 1 weights L lags.",
                )
            hac_lags = int(hac_bandwidth) - 1

    def G_mat(theta: np.ndarray) -> np.ndarray:
        return _as_moments(moment_fn, theta, data)

    def g_bar(theta: np.ndarray) -> np.ndarray:
        gb: np.ndarray = G_mat(theta).mean(axis=0)
        return gb

    def S_at(theta: np.ndarray) -> np.ndarray:
        return _omega(
            G_mat(theta),
            vcov=vcov,
            center=center,
            cluster=cluster,
            hac_bandwidth=hac_bandwidth,
        )

    def moment_size(theta: np.ndarray) -> np.ndarray:
        """Root mean square of each moment, to tell rounding error in S."""
        return np.asarray(np.sqrt(np.mean(G_mat(theta) ** 2, axis=0)))

    def D_at(theta: np.ndarray) -> np.ndarray:
        if jacobian is not None:
            return np.asarray(jacobian(np.asarray(theta, float), data), dtype=float)
        return _numeric_jacobian(g_bar, theta, q)

    def objective(theta: np.ndarray, W_mat: np.ndarray) -> float:
        gb = g_bar(theta)
        return float(gb @ W_mat @ gb)

    # ---- Affine detection -------------------------------------------------
    # If dgbar/dtheta' does not depend on theta the problem is a linear
    # least-distance one with a closed-form solution; running BFGS on it
    # only introduces optimiser error.
    D0 = D_at(theta0)
    probe = theta0 + 0.5 * (np.abs(theta0) + 1.0)
    D1 = D_at(probe)
    scale = max(1.0, float(np.max(np.abs(D0))))
    is_affine = bool(np.allclose(D0, D1, rtol=1e-7, atol=1e-9 * scale))

    def solve(W_mat: np.ndarray, start: np.ndarray) -> tuple:
        """Return ``(theta_hat, n_iter, converged)`` for weight ``W_mat``."""
        if is_affine:
            g0 = g_bar(start)
            step = _gn_step(D0, W_mat, g0)
            return start + step, 0, True
        res = minimize(
            lambda t: objective(t, W_mat),
            start,
            method="BFGS",
            options={"maxiter": maxiter, "gtol": tol},
        )
        theta_gn, n_gn, gn_ok = _gauss_newton_polish(res.x, W_mat)
        # BFGS on a finite-difference gradient reports "precision loss"
        # long before the parameters stop moving at the 1e-8 level; the
        # Gauss-Newton finish (Stata gmm's own algorithm) is what certifies
        # convergence.
        return theta_gn, int(res.nit) + n_gn, gn_ok

    def _gauss_newton_polish(theta: np.ndarray, W_mat: np.ndarray) -> tuple:
        """Gauss-Newton steps ``θ ← θ − (D'WD)⁻¹ D'W ḡ`` with backtracking.

        Converges to the minimiser of ``ḡ'Wḡ`` to machine precision in a
        few steps from a BFGS start; returns ``(θ, steps, converged)``.
        """
        theta = np.asarray(theta, dtype=float).copy()
        f0 = objective(theta, W_mat)
        flat = False
        for it in range(1, 101):
            gb = g_bar(theta)
            D = D_at(theta)
            step = _gn_step(D, W_mat, gb)
            # The Gauss-Newton decrement gbar'WD (D'WD)^-1 D'W gbar: the
            # most a step can lower the objective. Once it is below the
            # objective's own rounding, no step can improve the fit, even
            # if the steps (linear convergence on a small-residual
            # problem) have not shrunk to 1e-14.
            dec = -float(step @ (D.T @ (W_mat @ gb)))
            flat = bool(np.isfinite(dec) and dec <= 1e-12 * max(f0, 1e-300))
            t = 1.0
            for _ in range(40):
                cand = theta + t * step
                f1 = objective(cand, W_mat)
                if np.isfinite(f1) and f1 <= f0 * (1.0 + 1e-12) + 1e-300:
                    break
                t *= 0.5
            else:
                return theta, it, bool(np.max(np.abs(step)) < 1e-8 or flat)
            theta, f0 = cand, f1
            if float(np.max(np.abs(t * step) / (1.0 + np.abs(theta)))) < 1e-14:
                return theta, it, True
        return theta, 100, flat

    q_used = q
    n_iter_total = 0
    converged = True
    declared_efficient = bool(weight_is_efficient)

    def refuse_a_moving_subset(theta: np.ndarray) -> None:
        if q > k and is_singular(S_at(theta), moment_size(theta)):
            raise DataInsufficient(
                f"gmm(method={method!r}): the covariance of the {q} moments is "
                "singular, typically because there are fewer clusters than "
                "moments. Which moments it can weight changes from step to "
                "step, so the iteration has no fixed point.",
                recovery_hint="Use method='onestep', fewer moments, or more "
                "clusters.",
                diagnostics={"n_moments": q},
            )

    if method == "cue":

        def cue_objective(theta: np.ndarray) -> float:
            gb = g_bar(theta)
            return float(gb @ _safe_inv(S_at(theta)) @ gb)

        res = minimize(
            cue_objective,
            theta0,
            method="BFGS",
            options={"maxiter": maxiter, "gtol": tol},
        )
        theta_hat = res.x
        refuse_a_moving_subset(theta_hat)
        n_iter_total, converged = int(res.nit), bool(res.success)
        W_opt = _safe_inv(S_at(theta_hat))
        weight_is_efficient = True
    else:
        W1 = np.eye(q) if W is None else np.asarray(W, dtype=float)
        theta_hat, it, ok = solve(W1, theta0)
        n_iter_total += it
        converged = converged and ok
        W_opt = W1
        # the identity is not efficient; a user weight is when declared so
        weight_is_efficient = declared_efficient

        if method in ("twostep", "iterative"):
            if method == "iterative":
                refuse_a_moving_subset(theta_hat)
            W_opt, q_used = efficient_weight(
                S_at(theta_hat), k, "gmm", size=moment_size(theta_hat)
            )
            theta_hat, it, ok = solve(W_opt, theta_hat)
            n_iter_total += it
            converged = converged and ok
            weight_is_efficient = True

            if method == "iterative":
                for _ in range(maxiter):
                    theta_old = theta_hat.copy()
                    W_opt = _safe_inv(S_at(theta_hat))
                    theta_hat, it, ok = solve(W_opt, theta_hat)
                    n_iter_total += it
                    converged = converged and ok
                    if np.max(np.abs(theta_hat - theta_old)) < tol:
                        break

    if not converged:
        warnings.warn(
            f"gmm(method={method!r}): the optimiser did not converge; the "
            "estimates may not minimise the GMM objective "
            "(diagnostics['converged'] is False).",
            ConvergenceWarning,
            stacklevel=2,
        )

    # ---- Variance ---------------------------------------------------------
    S_hat = S_at(theta_hat)
    D = D_at(theta_hat)

    # The weight used *in estimation* defines the objective, and therefore
    # Hansen's J. The variance is a different question: at the efficient
    # weight the sandwich and (D'S^-1 D)^-1 coincide only if both are
    # evaluated at the same S, so the variance re-anchors S at the final
    # estimate while J keeps the weight that was actually minimised.
    W_est = W_opt
    # A declared weight is the S^-1 of the user's assumptions: it is not
    # re-estimated.
    reanchored = (
        weight_is_efficient
        and not declared_efficient
        and sandwich_weight == "reestimated"
        # a weight over a subset of the moments: S at the estimate may pick
        # another subset, which is another estimator
        and q_used == q
    )

    # Three numerically distinct routes to the same variance, tried in
    # order of accuracy:
    #
    # 1. Exactly identified (square, nonsingular D). The estimator solves
    #    gbar(theta) = 0 whatever the weight, so its variance is
    #    D^{-1} S D^{-T} / n and W drops out. Computing it in the D'WD form
    #    squares the condition number of D: on the 15-moment control
    #    function GMM of Cameron & Trivedi's section 13.4 (cond(D) ~ 6e6)
    #    that lost 3 to 4 digits of the standard errors.
    # 2. Over-identified, W = R'R positive definite. With A = R D = Q T
    #    (thin QR), (D'WD)^{-1} D'W = T^{-1} Q' R, and no cross-product or
    #    explicit inverse is formed. At the efficient weight R comes from
    #    the Cholesky factor of S itself rather than from inv(S).
    # 3. Anything else (W not positive definite, rank-deficient D): the
    #    explicit normal-equation form, as before.
    bread: Optional[np.ndarray] = None  # (D'WD)^{-1} D'W, shape (k, q)
    dwd_inv: Optional[np.ndarray] = None  # (D'WD)^{-1}
    variance_route = "normal_equations"

    solve_D = _exact_solver(D) if q == k else None
    if solve_D is not None:
        bread = solve_D(np.eye(q))
        variance_route = "exactly_identified"
    root = _inverse_root(S_hat) if reanchored else _weight_root(W_opt)
    if root is not None:
        qr = _qr_full_rank(root @ D)
        if qr is not None:
            Qa, Ta = qr
            Ta_inv = solve_triangular(Ta, np.eye(k))
            dwd_inv = Ta_inv @ Ta_inv.T
            if bread is None:
                bread = Ta_inv @ (Qa.T @ root)
                variance_route = "qr"
    if bread is None or dwd_inv is None:
        W_var = _safe_inv(S_hat) if reanchored else W_opt
        DtW = D.T @ W_var
        legacy_inv = _safe_inv(DtW @ D)
        if dwd_inv is None:
            dwd_inv = legacy_inv
        if bread is None:
            bread = legacy_inv @ DtW

    if se == "robust":
        V = bread @ S_hat @ bread.T / n
    else:
        if not weight_is_efficient:
            warnings.warn(
                "gmm(se='unadjusted'): the weighting matrix is not efficient "
                "(W != S^-1), so (D'WD)^-1/n is not the variance of the "
                "estimator that was computed and understates it. Use "
                "se='robust' for the sandwich, or a weight-updating method "
                "('twostep', 'iterative', 'cue'). If your W is the efficient "
                "weight under assumptions you maintain (SUR / 3SLS under "
                "homoskedasticity), pass weight_is_efficient=True.",
                UserWarning,
                stacklevel=2,
            )
        V = dwd_inv / n
    V = (V + V.T) / 2.0

    se_hat = np.sqrt(np.abs(np.diag(V)))

    # ---- Over-identification test -----------------------------------------
    J_df = q_used - k
    J_stat: Optional[float]
    J_p: Optional[float]
    J_note: Optional[str] = None
    if method == "onestep" and not declared_efficient:
        # n gbar'W gbar is chi2(q - k) only at the efficient weight; Stata's
        # `estat overid` is "not available after one-step estimation".
        # Until 1.40.2 it was reported with a chi2 p-value at any weight.
        J_stat = J_p = None
        J_note = (
            "Hansen's J is not reported after one-step estimation: at a "
            "weight other than S^-1 it is not chi2(q - k) (Stata: not "
            "available after one-step). Use method='twostep' for the test."
        )
    else:
        J_stat = float(n * objective(theta_hat, W_est))
        J_p = float(stats.chi2.sf(J_stat, J_df)) if J_df > 0 else float("nan")
    # J with S re-evaluated at the final estimate, the variant the
    # QuantEcon lectures compute. Stata's estat overid and R gmm's
    # specTest both use the estimation weight (J_stat). The two differ at
    # order 1/n after the two-step estimator and coincide for CUE.
    J_stat_re: Optional[float] = None
    J_p_re: Optional[float] = None
    if method == "cue":
        J_stat_re, J_p_re = J_stat, J_p
    elif method in ("twostep", "iterative"):
        if q_used == q:
            J_stat_re = float(n * objective(theta_hat, _safe_inv(S_hat)))
        else:  # with G usable moments and G clusters this is G at any theta
            J_stat_re = float("nan")
        J_p_re = float(stats.chi2.sf(J_stat_re, J_df)) if J_df > 0 else float("nan")

    if param_names is None:
        param_names = [f"theta_{i}" for i in range(k)]

    vcov_text = {
        "mds": "heteroskedasticity-robust S",
        "iid": "outer-product S",
        "hac": f"HAC S (Bartlett, {hac_lags} lags)",
        "cluster": "cluster-robust S",
    }[vcov]
    se_label = (
        f"GMM {'sandwich' if se == 'robust' else 'efficient'} variance, " f"{vcov_text}"
    )
    # the covariance whose diagonal gives the standard errors, labelled:
    # vcov(), lincom, nlcom and test read it (Stata e(V) after gmm)
    data_info: dict = {
        "n_obs": n,
        "df_resid": n - k,
        "var_cov": V,
        "var_names": list(param_names),
    }
    if not small:
        # Stata gmm / R gmm::summary: z statistics and normal intervals
        data_info["inference"] = "z"

    return EconometricResults(
        params=pd.Series(theta_hat, index=param_names),
        std_errors=pd.Series(se_hat, index=param_names),
        model_info={
            "alpha": alpha,
            "model_type": f"GMM ({method})",
            "n_moments": q,
            "n_params": k,
            "overidentified": q > k,
            "vcov": vcov,
            "center": center,
            "sandwich_weight": sandwich_weight,
            "weight_declared_efficient": declared_efficient,
            "affine": is_affine,
            "analytic_jacobian": jacobian is not None,
            "se_type": se_label,
            "hac_lags": hac_lags,
            "hac_bandwidth": None if vcov != "hac" else int(hac_bandwidth or 1),
            "gmm_small": bool(small),
            "variance_route": variance_route,
        },
        data_info=data_info,
        diagnostics={
            "J_stat": J_stat,
            "J_df": J_df,
            "J_p": J_p,
            "J_note": J_note,
            "J_stat_reestimated": J_stat_re,
            "J_p_reestimated": J_p_re,
            "gmm_objective": float(objective(theta_hat, W_est)),
            "converged": bool(converged),
            "n_iter": int(n_iter_total),
        },
    )
