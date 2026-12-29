"""Shared pieces of the spatial GMM estimators.

* :func:`independent_columns` and :func:`spatial_instruments` build the
  instrument matrix ``[X, W X, ..., W^q X]`` with the constant lagged like
  any other column and collinear columns dropped (for a row-standardised
  ``W`` the lagged constant is the constant again and goes).
* :func:`gs2sls_fit` is the generalized spatial two-stage least squares
  estimator with an efficient GMM step for the spatial-error parameter,
  in the sequence Stata documents for ``spregress, gs2sls``.
* :func:`gm_error_param_se` is the asymptotic standard error of a
  spatial-error parameter estimated by unweighted generalized moments on
  least-squares residuals.

Notation follows the rest of ``statspai.spatial``: ``rho`` is the
coefficient of the spatial lag ``W y`` and ``lambda`` the spatial-error
parameter (Stata's manual swaps the two letters).

Every moment has the form ``E[e' A e] / n = 0`` for a matrix ``A`` with a
zero trace. The estimating function evaluated at residuals ``u`` is
``G [lambda, lambda^2]' - g``; its variance ``Psi`` is the variance of a
linear-quadratic form in the innovations, ``e' A e + a' e``, where the
linear part ``a`` carries the effect of having estimated the regression
coefficients.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from ...core._linalg import lstsq as _lstsq
from ...exceptions import NumericalInstability

#: A column is collinear with the ones kept before it when the norm of its
#: least-squares residual on them is below this fraction of its own norm.
_COLLINEAR_TOL = 1e-8


def independent_columns(
    H: np.ndarray, tol: float = _COLLINEAR_TOL
) -> Tuple[np.ndarray, List[int]]:
    """Linearly independent columns of ``H``, scanning left to right.

    Returns ``(H[:, keep], keep)``. Column ``j`` is kept when its residual
    on the columns already kept has norm above ``tol`` times its own norm
    (zero columns are dropped).
    """
    keep: List[int] = []
    basis: List[np.ndarray] = []  # orthonormal basis of the kept columns
    for j in range(H.shape[1]):
        col = np.asarray(H[:, j], dtype=float)
        norm = float(np.linalg.norm(col))
        if norm == 0.0:
            continue
        r = col / norm
        for _ in range(2):  # re-orthogonalise once for stability
            for q in basis:
                r = r - float(q @ r) * q
        rn = float(np.linalg.norm(r))
        if rn > tol:
            keep.append(j)
            basis.append(r / rn)
    return H[:, keep], keep


def spatial_instruments(
    X: np.ndarray, M: Any, order: int
) -> Tuple[np.ndarray, int, int]:
    """``[X, W X, ..., W^order X]`` with collinear columns dropped.

    ``X`` includes its constant column, which is lagged with the others:
    ``W 1`` is a valid instrument whenever the rows of ``W`` do not all sum
    to the same number. Returns ``(H, n_candidates, n_kept)``.
    """
    blocks = [X]
    cur = X
    for _ in range(int(order)):
        cur = np.asarray(M @ cur)
        blocks.append(cur)
    cand = np.column_stack(blocks)
    H, keep = independent_columns(cand)
    return H, cand.shape[1], len(keep)


def error_param_interval(M: Any) -> Tuple[float, float]:
    """``(1 / omega_min, 1 / omega_max)`` over the real eigenvalues of ``W``.

    The interval on which ``I - lambda W`` is nonsingular around zero. The
    extreme eigenvalues come from a dense decomposition for small ``n`` and
    from ARPACK (fixed start vector) above that; when neither is available
    the interval is ``(-1, 1)``.
    """
    n = M.shape[0]
    lo_e: Optional[float] = None
    hi_e: Optional[float] = None
    try:
        if n <= 1000:
            ev = np.linalg.eigvals(M.toarray() if sparse.issparse(M) else M).real
            lo_e, hi_e = float(ev.min()), float(ev.max())
        else:
            from scipy.sparse.linalg import eigs

            v0 = np.ones(n) / np.sqrt(n)
            hi_e = float(eigs(M, k=1, which="LR", v0=v0)[0].real[0])
            lo_e = float(eigs(M, k=1, which="SR", v0=v0)[0].real[0])
    except (np.linalg.LinAlgError, ArithmeticError, RuntimeError):
        # no eigenvalues (ARPACK did not converge): the conventional interval
        return -1.0, 1.0
    lo = 1.0 / lo_e if lo_e is not None and lo_e < 0 else -np.inf
    hi = 1.0 / hi_e if hi_e is not None and hi_e > 0 else np.inf
    return lo, hi


def _zero_diag_moment_matrices(M: Any) -> List[Any]:
    """``[W'W - diag(W'W), W]``: both have a zero diagonal, so
    ``E[e' A e] = 0`` under heteroskedastic innovations too."""
    Ms = sparse.csr_matrix(M)
    MtM = (Ms.T @ Ms).tocsr()
    A1 = MtM - sparse.diags(MtM.diagonal())
    return [sparse.csr_matrix(A1), Ms]


def _homoskedastic_moment_matrices(M: Any) -> List[Any]:
    """``[v (W'W - tr(W'W)/n I), W]`` with ``v = 1 / (1 + (tr(W'W)/n)^2)``.

    The two moments of Drukker, Egger and Prucha (2013) under i.i.d.
    innovations. ``v`` matters only for the unweighted step.
    """
    Ms = sparse.csr_matrix(M)
    n = Ms.shape[0]
    MtM = (Ms.T @ Ms).tocsr()
    mean_diag = float(MtM.diagonal().sum()) / n
    A1 = (MtM - mean_diag * sparse.identity(n)) / (1.0 + mean_diag**2)
    return [sparse.csr_matrix(A1), Ms]


def moment_system(u: np.ndarray, M: Any, A: List[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """``G`` and ``g`` with ``(1/n) e(lam)' A_r e(lam) = g_r - G_r [lam, lam^2]'``
    for ``e(lam) = u - lam W u`` (so the estimating function is
    ``G [lam, lam^2]' - g``)."""
    n = u.shape[0]
    us = np.asarray(M @ u)
    G = np.empty((len(A), 2))
    g = np.empty(len(A))
    for r, Ar in enumerate(A):
        Au = np.asarray(Ar @ u)
        Atu = np.asarray(Ar.T @ u)
        G[r, 0] = float(us @ (Au + Atu)) / n
        G[r, 1] = -float(us @ np.asarray(Ar @ us)) / n
        g[r] = float(u @ Au) / n
    return G, g


def argmin_moments(
    G: np.ndarray,
    g: np.ndarray,
    weight: np.ndarray,
    bounds: Tuple[float, float],
) -> Tuple[float, float]:
    """Minimise ``m(lam)' weight m(lam)`` with ``m = G [lam, lam^2]' - g``.

    The objective is a quartic in ``lam``, so its stationary points are the
    real roots of a cubic and no iteration is involved. The quartic can have
    a second minimum outside the parameter space; the minimiser is the
    lowest minimum strictly inside ``bounds``. Returns ``(lam, objective)``.
    """
    parts = [-g, G[:, 0], G[:, 1]]
    quart = np.zeros(5)
    for i in range(3):
        for j in range(3):
            quart[i + j] += float(parts[i] @ weight @ parts[j])
    deriv = np.array([k * quart[k] for k in range(1, 5)])
    roots = np.roots(deriv[::-1])
    real = roots[np.abs(roots.imag) <= 1e-9 * np.maximum(1.0, np.abs(roots))].real
    real = real[(real > bounds[0]) & (real < bounds[1])]
    if real.size:
        d2 = np.array(
            [
                sum(k * (k - 1) * quart[k] * r ** (k - 2) for k in range(2, 5))
                for r in real
            ]
        )
        real = real[d2 > 0]
    if real.size == 0:
        raise NumericalInstability(
            "spatial GMM: the moment objective for the spatial-error parameter "
            f"has no minimum inside ({bounds[0]:.4g}, {bounds[1]:.4g}), the "
            "interval on which I - lambda W is nonsingular; the parameter is "
            "not identified on these residuals",
            recovery_hint="Check the weights matrix and the model; a spatial "
            "lag or omitted spatially lagged covariates can absorb the error "
            "dependence.",
        )
    vals = np.array([np.polyval(quart[::-1], r) for r in real])
    best = int(np.argmin(vals))
    return float(real[best]), float(vals[best])


def moment_variance(
    A: List[Any], a: np.ndarray, eps: np.ndarray, het: bool
) -> np.ndarray:
    """Variance ``Psi`` of ``n^{-1/2} (e' A_r e + a_r' e)``, ``r = 1..S``.

    ``het=False`` (i.i.d. innovations)::

        Psi_rs = s^4 tr(B_r B_s) / (2n) + s^2 a_r'a_s / n
                 + (mu4 - 3 s^4) d_r'd_s / n + mu3 (a_r'd_s + a_s'd_r) / n

    with ``B = A + A'``, ``d = diag(A)`` and ``s^2, mu3, mu4`` the moments
    of the innovations. ``het=True`` (independent, variances ``s_i^2``
    estimated by ``eps_i^2``; needs ``diag(A) = 0``)::

        Psi_rs = sum_ij B_r[i,j] B_s[j,i] s_i^2 s_j^2 / (2n)
                 + sum_i a_ri a_si s_i^2 / n
    """
    n = eps.shape[0]
    S = len(A)
    B = [sparse.csr_matrix(Ar + Ar.T) for Ar in A]
    Psi = np.empty((S, S))
    e2 = eps**2
    if het:
        for r in range(S):
            for s in range(r, S):
                cross = B[r].multiply(B[s].T)
                quad = float(e2 @ np.asarray(cross @ e2))
                Psi[r, s] = Psi[s, r] = (
                    quad / (2.0 * n) + float((a[:, r] * a[:, s]) @ e2) / n
                )
        return Psi
    s2 = float(e2.mean())
    mu3 = float((eps**3).mean())
    mu4 = float((e2**2).mean())
    d = [np.asarray(Ar.diagonal()) for Ar in A]
    for r in range(S):
        for s in range(r, S):
            tr = float(B[r].multiply(B[s].T).sum())
            Psi[r, s] = Psi[s, r] = (
                s2**2 * tr / (2.0 * n)
                + s2 * float(a[:, r] @ a[:, s]) / n
                + (mu4 - 3.0 * s2**2) * float(d[r] @ d[s]) / n
                + mu3 * float(a[:, r] @ d[s] + a[:, s] @ d[r]) / n
            )
    return Psi


def gs2sls_fit(
    y: np.ndarray,
    X: np.ndarray,
    M: Any,
    *,
    lag: bool,
    het: bool,
    order: int = 2,
    rule: str = "stata",
) -> Dict[str, Any]:
    """GS2SLS for ``y = rho W y + X beta + u``, ``u = lambda W u + e``.

    The sequence documented for Stata ``spregress, gs2sls`` with one
    weights matrix (``lag=False`` drops ``W y``):

    1. 2SLS of ``y`` on ``Z = [X, W y]`` with instruments ``H1``, the
       independent columns of ``[X, W X, ..., W^order X]`` (``H1 = X``
       without a spatial lag, so the step is least squares).
    2. Initial ``lambda``: unweighted GMM on the 2SLS residuals with the
       moments ``E[e' W e] = 0`` and ``E[e' (W'W - diag(W'W)) e] = 0``.
    3. 2SLS of ``(I - lambda W) y`` on ``(I - lambda W) Z`` with
       instruments ``H2``, the independent columns of ``[H1, W H1]``.
    4. Final ``lambda``: GMM on the step-3 residuals ``y - Z delta``,
       weighted by the inverse of the variance of the moments evaluated at
       the initial ``lambda`` (i.i.d. or heteroskedastic form).

    The joint covariance of ``(delta, lambda)`` is the two-step GMM
    covariance, with the i.i.d. or heteroskedastic ``Psi``.

    ``rule="sphet"`` (``lag=False``, ``het=False``) is the variant of R
    ``sphet::spreg(model="error", het=FALSE)``. The first moment is that of
    Drukker, Egger and Prucha (2013), :func:`_homoskedastic_moment_matrices`;
    the instruments of step 3 are ``X`` alone, so with ``W X`` left out the
    step is not least squares; and the covariance is evaluated at the final
    ``lambda``, where ``rule="stata"`` uses the initial one.

    Returns a dict with ``delta`` (coefficients of ``Z``), ``lam``, ``V``
    (covariance of ``[delta, lam]``), ``resid`` (``(I - lam W)(y - Z
    delta)``) and the intermediate estimates.
    """
    n = y.shape[0]
    Ms = sparse.csr_matrix(M)
    if lag:
        Z = np.column_stack([X, np.asarray(Ms @ y)])
        H1, n_cand, n_kept = spatial_instruments(X, Ms, order)
    else:
        Z = X
        H1, n_cand, n_kept = X, X.shape[1], X.shape[1]
    if H1.shape[1] < Z.shape[1]:
        raise NumericalInstability(
            f"spatial GMM: {H1.shape[1]} independent instruments for "
            f"{Z.shape[1]} coefficients; the spatial lag is not identified",
            recovery_hint="The regressors and their spatial lags are "
            "collinear; drop a regressor or raise w_lags.",
        )

    # Step 1 -- 2SLS
    Zp = H1 @ _lstsq(H1, Z, rcond=None)[0]
    delta1 = np.linalg.solve(Zp.T @ Z, Zp.T @ y)
    u1 = y - Z @ delta1

    # Step 2 -- initial lambda, unweighted
    sphet = rule == "sphet"
    A = _homoskedastic_moment_matrices(Ms) if sphet else _zero_diag_moment_matrices(Ms)
    bounds = error_param_interval(Ms)
    G1, g1 = moment_system(u1, Ms, A)
    lam1, _ = argmin_moments(G1, g1, np.eye(len(A)), bounds)

    # Step 3 -- spatial Cochrane-Orcutt 2SLS
    H2 = H1
    if not sphet:
        H2, _ = independent_columns(np.column_stack([H1, np.asarray(Ms @ H1)]))
    QHH = H2.T @ H2 / n

    def filtered(lam: float) -> Tuple[np.ndarray, np.ndarray]:
        """``(I - lam W) Z`` and ``P`` with ``delta - delta0 = P' H2'e / n``."""
        Zs = Z - lam * np.asarray(Ms @ Z)
        QHZ = H2.T @ Zs / n
        QiQ = np.linalg.solve(QHH, QHZ)
        return Zs, QiQ @ np.linalg.inv(QHZ.T @ QiQ)

    Zs, P = filtered(lam1)
    delta = P.T @ (H2.T @ (y - lam1 * np.asarray(Ms @ y))) / n
    u = y - Z @ delta

    def variance(lam: float, Zs: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Innovations, linear parts ``a`` and ``Psi`` of the moments at ``lam``."""
        eps = u - lam * np.asarray(Ms @ u)
        alpha = np.column_stack(
            [-(Zs.T @ np.asarray((Ar + Ar.T) @ eps)) / n for Ar in A]
        )
        a = H2 @ (P @ alpha)
        return eps, a, moment_variance(A, a, eps, het)

    # Step 4 -- efficient GMM for lambda
    eps, a, Psi = variance(lam1, Zs, P)
    Psi_inv = np.linalg.inv(Psi)
    G, g = moment_system(u, Ms, A)
    lam, crit = argmin_moments(G, g, Psi_inv, bounds)

    # Joint covariance of (delta, lambda)
    if sphet:
        Zs, P = filtered(lam)
        eps, a, Psi = variance(lam, Zs, P)
        Psi_inv = np.linalg.inv(Psi)
    e2 = eps**2
    if het:
        Psi_dd = (H2 * e2[:, None]).T @ H2 / n
        Psi_dl = (H2 * e2[:, None]).T @ a / n
    else:
        s2 = float(e2.mean())
        Psi_dd = s2 * QHH
        # The third-moment term is zero where diag(A) = 0 (rule="stata").
        d = np.column_stack([np.asarray(Ar.diagonal()) for Ar in A])
        Psi_dl = H2.T @ (s2 * a + float((eps**3).mean()) * d) / n
    J = G @ np.array([1.0, 2.0 * lam])
    v_lam = 1.0 / float(J @ Psi_inv @ J)
    k = Z.shape[1]
    V = np.empty((k + 1, k + 1))
    V[:k, :k] = P.T @ Psi_dd @ P
    V[:k, k] = V[k, :k] = P.T @ Psi_dl @ Psi_inv @ J * v_lam
    V[k, k] = v_lam
    V /= n

    resid = u - lam * np.asarray(Ms @ u)
    return {
        "delta": delta,
        "lam": lam,
        "V": V,
        "resid": resid,
        "delta_2sls": delta1,
        "lam_2sls": lam1,
        "criterion": crit,
        "n_instruments": int(H2.shape[1]),
        "n_instruments_step1": int(n_kept),
        "n_instrument_candidates_step1": int(n_cand),
    }


def gm_error_param_se(u: np.ndarray, X: np.ndarray, M: Any, lam: float) -> float:
    """Standard error of ``lambda`` from unweighted generalized moments on
    least-squares residuals ``u = y - X b`` (i.i.d. innovations).

    The three-equation system in ``(lambda, lambda^2, sigma^2)`` minimised
    without weights is, once ``sigma^2`` is profiled out, unweighted GMM on
    the two moments ``A_1 = (W'W - t I) / sqrt(1 + t^2)``, ``t = tr(W'W)/n``,
    and ``A_2 = W``. Its variance is the sandwich
    ``(J'J)^{-1} J' Psi J (J'J)^{-1} / n`` with ``J = G [1, 2 lambda]'``.
    ``Psi`` includes the effect of estimating ``b``: the residuals are
    ``u - X (b - b0)`` and ``b - b0 = (X'X)^{-1} X' (I - lambda W)^{-1} e``.
    """
    n = u.shape[0]
    Ms = sparse.csr_matrix(M)
    MtM = (Ms.T @ Ms).tocsr()
    t = float(MtM.diagonal().sum()) / n
    A = [
        sparse.csr_matrix((MtM - t * sparse.eye(n)) / np.sqrt(1.0 + t * t)),
        Ms,
    ]
    G, _ = moment_system(u, Ms, A)
    eps = u - lam * np.asarray(Ms @ u)
    Xs = X - lam * np.asarray(Ms @ X)
    alpha = np.column_stack([-(Xs.T @ np.asarray((Ar + Ar.T) @ eps)) / n for Ar in A])
    from scipy.sparse.linalg import splu

    lu = splu(sparse.csc_matrix(sparse.eye(n) - lam * Ms.T))
    lin = X @ np.linalg.solve(X.T @ X / n, alpha)
    a = np.column_stack([lu.solve(lin[:, r]) for r in range(lin.shape[1])])
    Psi = moment_variance(A, a, eps, het=False)
    J = G @ np.array([1.0, 2.0 * lam])
    var = float(J @ Psi @ J) / float(J @ J) ** 2 / n
    return float(np.sqrt(var)) if var > 0 else float("nan")
