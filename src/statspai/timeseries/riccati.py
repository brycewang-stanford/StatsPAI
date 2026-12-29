"""Discrete-time algebraic Riccati equation and the Kalman steady state."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from .._dict_result import DictResult
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, MethodIncompatibility

__all__ = ["dare", "kalman_steady_state", "RiccatiResult", "KalmanSteadyState"]


class RiccatiResult(DictResult):
    """Result of :func:`sp.dare`: a ``dict`` with ``X``, ``gain``,
    ``closed_loop``, ``eigenvalues``, ``residual``.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.dare(A=1.0, B=1.0, Q=1.0, R=1.0)
    >>> round(float(res.X[0, 0]), 6)
    1.618034
    """

    _title = "Discrete algebraic Riccati equation"


class KalmanSteadyState(DictResult):
    """Result of :func:`sp.kalman_steady_state`: a ``dict`` with the limits
    of the Kalman filter's covariances and gain.

    Examples
    --------
    >>> import statspai as sp
    >>> ss = sp.kalman_steady_state(F=0.9, G=1.0, Q=0.5, R=1.0)
    >>> sorted(ss)[:3]
    ['closed_loop', 'eigenvalues', 'filtered_cov']
    """

    _title = "Steady state of the Kalman filter"


def _matrix(value: Any, name: str, fn: str) -> np.ndarray:
    a = np.array(value, dtype=float)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise MethodIncompatibility(
            f"{fn}: {name} must be a finite matrix.",
            recovery_hint="Pass a two-dimensional array; the steady state needs "
            "system matrices that do not change over time.",
        )
    return a


def _covariance(a: np.ndarray, k: int, name: str, fn: str) -> np.ndarray:
    if a.shape != (k, k) or not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise MethodIncompatibility(
            f"{fn}: {name} must be a symmetric {k} x {k} matrix.",
            recovery_hint="Check the order of the arguments.",
        )
    return np.asarray(0.5 * (a + a.T))


def _residual(
    X: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    S: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Right side of the equation less ``X``, and the gain."""
    H = B.T @ X @ A + S.T
    M = R + B.T @ X @ B
    K = _lstsq(M, H, rcond=None)[0]
    E = A.T @ X @ A - X - H.T @ K + Q
    return E, K


def _iterate(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    S: np.ndarray,
    fn: str,
    maxiter: int = 200_000,
) -> np.ndarray:
    """Value iteration from ``Q``, for a weight ``R`` that is singular."""
    X: np.ndarray = Q.copy()
    for _ in range(maxiter):
        E, _ = _residual(X, A, B, Q, R, S)
        X = X + 0.5 * (E + E.T)
        size = float(np.max(np.abs(X)))
        if not np.isfinite(size) or size > 1e100:
            break
        if np.max(np.abs(E)) <= 1e-14 * max(size, 1e-300):
            return X
    raise ConvergenceFailure(
        f"{fn}: the Riccati equation has no stabilising solution that could be "
        "found.",
        recovery_hint="Check that every unstable direction can be controlled "
        "(for a filter, observed through G) and that the matrices are in the "
        "right order.",
    )


def _solve(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    S: np.ndarray,
    fn: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    from scipy.linalg import LinAlgError, solve_discrete_are

    X: Optional[np.ndarray] = None
    try:
        cand = solve_discrete_are(A, B, Q, R, s=S)
        E, _ = _residual(cand, A, B, Q, R, S)
        if np.max(np.abs(E)) <= 1e-8 * max(float(np.max(np.abs(cand))), 1e-300):
            X = 0.5 * (cand + cand.T)
    except (LinAlgError, ValueError):
        X = None
    if X is None:
        X = _iterate(A, B, Q, R, S, fn)
    else:
        # one fixed-point step removes rounding in the Schur solution
        for _ in range(2):
            E, _ = _residual(X, A, B, Q, R, S)
            new = X + 0.5 * (E + E.T)
            E2, _ = _residual(new, A, B, Q, R, S)
            if np.max(np.abs(E2)) < np.max(np.abs(E)):
                X = new
    E, K = _residual(X, A, B, Q, R, S)
    eig = np.linalg.eigvals(A - B @ K)
    order = np.argsort(-np.abs(eig))
    return X, K, eig[order], float(np.max(np.abs(E)))


def dare(A: Any, B: Any, Q: Any, R: Any, S: Optional[Any] = None) -> RiccatiResult:
    """Stabilising solution of the discrete algebraic Riccati equation.

    Solves ::

        X = A'X A - (A'X B + S) (R + B'X B)^-1 (B'X A + S') + Q

    the value function of the linear-quadratic problem that minimises
    ``sum_t x_t'Q x_t + u_t'R u_t + 2 x_t'S u_t`` subject to
    ``x_{t+1} = A x_t + B u_t``. With ``A = F'`` and ``B = G'`` it is the
    steady-state covariance of the Kalman filter, for which
    :func:`sp.kalman_steady_state` is the direct call.

    Parameters
    ----------
    A : array-like, (n, n)
    B : array-like, (n, k)
    Q : array-like, (n, n)
        Symmetric state weight.
    R : array-like, (k, k)
        Symmetric control weight; may be singular when ``R + B'XB`` is not.
    S : array-like, (n, k), optional
        Cross weight. Default zero.

    Returns
    -------
    RiccatiResult
        ``X``; ``gain``, the ``K`` of the optimal rule ``u_t = -K x_t``;
        ``closed_loop``, ``A - B K``; its ``eigenvalues`` in decreasing
        modulus; ``stable``, whether all lie inside the unit circle;
        ``residual``, the largest absolute error of the equation.

    Raises
    ------
    ConvergenceFailure
        No stabilising solution: an unstable direction of ``A`` that ``B``
        does not reach.

    Notes
    -----
    The solution comes from the ordered generalised Schur decomposition of
    the extended symplectic pencil (``scipy.linalg.solve_discrete_are``)
    [@arnold1984generalized], is checked against the equation, and falls
    back on iterating it when ``R`` is singular.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.dare(A=[[1.0, 1.0], [0.0, 1.0]], B=[[0.0], [1.0]],
    ...               Q=np.eye(2), R=[[1.0]])
    >>> res.stable, res.residual < 1e-10
    (True, True)

    References
    ----------
    [@arnold1984generalized]
    """
    a = _matrix(A, "A", "dare")
    n = a.shape[0]
    b = np.array(B, dtype=float)
    if b.ndim == 1 and b.size == n:
        b = b[:, None]
    b = _matrix(b, "B", "dare")
    if a.shape != (n, n) or b.shape[0] != n:
        raise MethodIncompatibility(
            f"dare: A is {a.shape} and B is {b.shape}; A must be n x n and B n x k.",
            recovery_hint="Check the order of the arguments.",
        )
    k = b.shape[1]
    q = _covariance(_matrix(Q, "Q", "dare"), n, "Q", "dare")
    r = _covariance(_matrix(R, "R", "dare"), k, "R", "dare")
    s = np.zeros((n, k)) if S is None else np.array(S, dtype=float).reshape(n, k)
    X, K, eig, err = _solve(a, b, q, r, s, "dare")
    return RiccatiResult(
        X=X,
        gain=K,
        closed_loop=a - b @ K,
        eigenvalues=eig,
        stable=bool(np.abs(eig[0]) < 1.0),
        residual=err,
    )


def kalman_steady_state(F: Any, G: Any, Q: Any, R: Any) -> KalmanSteadyState:
    """Steady state of the Kalman filter with constant matrices.

    For ``X_t = F X_{t-1} + V_t``, ``Y_t = G X_t + W_t`` with ``Var(V) = Q``
    and ``Var(W) = R`` the covariances of the filter do not depend on the
    data and converge to the solution of a discrete Riccati equation,
    whatever the initial covariance.

    Parameters
    ----------
    F, G, Q, R : array-like
        System matrices as in :func:`sp.kalman_filter`, without a time
        axis.

    Returns
    -------
    KalmanSteadyState
        ``predicted_cov`` (limit of ``Var(X_t | Y_1..Y_{t-1})``),
        ``filtered_cov`` (given ``Y_t`` too), ``innovations_cov``, ``gain``
        (``K`` of ``X_{t|t} = X_{t|t-1} + K v_t``), ``prediction_gain``
        (``F K``, the gain of the one-step predictor), ``closed_loop``
        (``F - F K G``), its ``eigenvalues`` and ``half_life``, the number
        of periods in which the weight of old data falls by half.

    Raises
    ------
    ConvergenceFailure
        The covariance does not settle: an unstable state that the
        observations do not reveal.

    Notes
    -----
    ``kalman_filter(..., init="steady_state")`` starts the filter there, so
    that its gain is constant from the first date on.

    Examples
    --------
    The local level model, where the signal-to-noise ratio ``q = Q / R``
    gives the gain of exponential smoothing:

    >>> import numpy as np
    >>> import statspai as sp
    >>> ss = sp.kalman_steady_state(F=1.0, G=1.0, Q=0.25, R=1.0)
    >>> q = 0.25
    >>> bool(np.isclose(ss.gain[0, 0], (np.sqrt(q**2 + 4 * q) - q) / 2))
    True

    References
    ----------
    [@arnold1984generalized]
    """
    fn = "kalman_steady_state"
    f = _matrix(F, "F", fn)
    m = f.shape[0]
    if f.shape != (m, m):
        raise MethodIncompatibility(
            f"{fn}: F must be square, got {f.shape}.",
            recovery_hint="F is the state transition.",
        )
    g = np.array(G, dtype=float)
    if g.ndim == 1 and g.size == m:
        g = g[None, :]
    g = _matrix(g, "G", fn)
    if g.shape[1] != m:
        raise MethodIncompatibility(
            f"{fn}: G must have {m} columns, got {g.shape}.",
            recovery_hint="G loads the observables on the state.",
        )
    q = _covariance(_matrix(Q, "Q", fn), m, "Q", fn)
    r = _covariance(_matrix(R, "R", fn), g.shape[0], "R", fn)
    P, K2, eig, err = _solve(f.T, g.T, q, r, np.zeros((m, g.shape[0])), fn)
    if not np.abs(eig[0]) < 1.0:
        raise ConvergenceFailure(
            f"{fn}: the steady state is not stable (largest modulus of the "
            f"closed loop {abs(eig[0]):.6g}).",
            recovery_hint="A state with a unit root needs both noise in Q and an "
            "observation that loads on it.",
        )
    V = g @ P @ g.T + r
    gain = np.linalg.solve(V, g @ P).T
    L = np.eye(m) - gain @ g
    filtered = L @ P @ L.T + gain @ r @ gain.T
    top = float(np.abs(eig[0]))
    return KalmanSteadyState(
        predicted_cov=P,
        filtered_cov=0.5 * (filtered + filtered.T),
        innovations_cov=V,
        gain=gain,
        prediction_gain=K2.T,
        closed_loop=f - K2.T @ g,
        eigenvalues=eig,
        half_life=float(np.log(0.5) / np.log(top)) if top > 0 else 0.0,
        residual=err,
    )
