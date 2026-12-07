"""Linear restrictions on the adjustment (alpha) and cointegrating (beta)
coefficients of a VECM: ``sp.vec(..., alpha_constraints=,
beta_constraints=)``, Stata's ``vec ..., aconstraints() bconstraints()``.

The restricted maximum-likelihood estimate is found by the switching
algorithm on the concentrated model ``R0_t = alpha beta' R1_t + e_t``: with
``beta`` and ``Omega`` fixed, ``alpha`` is a (constrained) GLS regression;
with ``alpha`` and ``Omega`` fixed, so is ``vec(beta)``; ``Omega`` is then
the residual covariance. Each step raises the likelihood, so it converges
to a (local) maximum from the Johansen estimate it starts at.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import ConvergenceFailure, IdentificationFailure
from ._var_constrained import _reparametrise, parse_constraints

_Cns = Tuple[np.ndarray, np.ndarray]


def _gls_step(
    M: np.ndarray, g: np.ndarray, b0: np.ndarray, N: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    A = N.T @ M @ N
    gamma = np.linalg.solve(A, N.T @ (g - M @ b0))
    return b0 + N @ gamma, A


def alpha_param_names(names: Sequence[str], rank: int) -> List[str]:
    """``D_<v>:L1._ce<j>``, equation by equation (vec of ``alpha'``)."""
    return [f"D_{v}:L1._ce{j + 1}" for v in names for j in range(rank)]


def beta_param_names(rows: Sequence[str], rank: int) -> List[str]:
    """``_ce<j>:<row>``, relation by relation (vec of ``beta``)."""
    return [f"_ce{j + 1}:{row}" for j in range(rank) for row in rows]


def switching(
    S00: np.ndarray,
    S01: np.ndarray,
    S11: np.ndarray,
    T: int,
    rank: int,
    beta_start: np.ndarray,
    acns: Optional[Tuple[np.ndarray, np.ndarray]],
    bcns: Optional[Tuple[np.ndarray, np.ndarray]],
    tol: float = 1e-13,
    maxiter: int = 20000,
) -> Dict[str, Any]:
    """Restricted ML of ``alpha`` (K x r) and ``beta`` (k1 x r)."""
    K = S00.shape[0]
    k1 = S11.shape[0]
    S10 = S01.T
    a_par = _reparametrise(*acns, "sp.vec") if acns is not None else None
    b_par = _reparametrise(*bcns, "sp.vec") if bcns is not None else None

    def alpha_given(beta: np.ndarray, omega_inv: np.ndarray) -> np.ndarray:
        bsb = beta.T @ S11 @ beta
        if a_par is None:
            return np.asarray(S01 @ beta @ np.linalg.inv(bsb))
        b0, N, _ = a_par
        # Y = R0 (T x K), X = R1 beta (T x r), B = alpha' (r x K)
        M = np.kron(omega_inv, bsb)
        g = (beta.T @ S10 @ omega_inv).ravel(order="F")
        vec, _ = _gls_step(M, g, b0, N)
        return np.asarray(vec.reshape((rank, K), order="F").T)

    def beta_given(alpha: np.ndarray, omega_inv: np.ndarray) -> np.ndarray:
        aoa = alpha.T @ omega_inv @ alpha
        if b_par is None:
            return np.asarray(
                np.linalg.solve(S11, S10 @ omega_inv @ alpha) @ np.linalg.inv(aoa)
            )
        b0, N, _ = b_par
        M = np.kron(aoa, S11)
        g = (S10 @ omega_inv @ alpha).ravel(order="F")
        vec, _ = _gls_step(M, g, b0, N)
        return np.asarray(vec.reshape((k1, rank), order="F"))

    def omega_of(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        P = alpha @ beta.T
        return np.asarray(S00 - P @ S10 - S01 @ P.T + P @ S11 @ P.T)

    beta = np.asarray(beta_start, dtype=float)
    omega = S00 - S01 @ beta @ np.linalg.solve(beta.T @ S11 @ beta, beta.T @ S10)
    if b_par is not None:
        # move the start onto the restricted set first
        alpha = alpha_given(beta, np.linalg.inv(omega))
        beta = beta_given(alpha, np.linalg.inv(omega))
    ll_old = -np.inf
    converged = False
    for it in range(1, maxiter + 1):
        omega_inv = np.linalg.inv(omega)
        alpha = alpha_given(beta, omega_inv)
        beta = beta_given(alpha, omega_inv)
        omega = omega_of(alpha, beta)
        sign, logdet = np.linalg.slogdet(omega)
        if sign <= 0:
            raise IdentificationFailure(
                "sp.vec: the restricted residual covariance is singular.",
                recovery_hint="Check that the constraints leave a "
                "cointegrating relation that the data can estimate.",
            )
        ll = -0.5 * T * (K * (1.0 + np.log(2.0 * np.pi)) + logdet)
        if abs(ll - ll_old) < tol * (1.0 + abs(ll)):
            converged = True
            break
        ll_old = ll
    if not converged:
        raise ConvergenceFailure(
            f"sp.vec: the switching algorithm for alpha_constraints / "
            f"beta_constraints did not converge in {maxiter} iterations.",
            recovery_hint="The restrictions may leave beta unidentified; "
            "add normalising beta_constraints.",
        )
    return {
        "alpha": alpha,
        "beta": beta,
        "omega": omega,
        "loglik": float(ll),
        "iterations": it,
        "a_par": a_par,
        "b_par": b_par,
    }


def free_dimension(alpha: np.ndarray, beta: np.ndarray, a_par: Any, b_par: Any) -> int:
    """Number of free parameters of ``Pi = alpha beta'`` under the
    restrictions: the rank of the Jacobian of ``vec(Pi)`` with respect to
    the free coordinates of ``alpha`` and ``beta`` (rotations that the
    restrictions leave free do not count)."""
    K, r = alpha.shape
    k1 = beta.shape[0]
    Na = a_par[1] if a_par is not None else np.eye(K * r)
    Nb = b_par[1] if b_par is not None else np.eye(k1 * r)
    # d vec(Pi) (K x k1, column-major) / d vec(alpha') and d vec(beta)
    cols = []
    for i in range(Na.shape[1]):
        dA = Na[:, i].reshape((r, K), order="F").T
        cols.append((dA @ beta.T).ravel(order="F"))
    for i in range(Nb.shape[1]):
        dB = Nb[:, i].reshape((k1, r), order="F")
        cols.append((alpha @ dB.T).ravel(order="F"))
    J = np.column_stack(cols)
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > s[0] * 1e-9)) if s.size else 0


def beta_covariance(
    alpha: np.ndarray,
    beta: np.ndarray,
    omega: np.ndarray,
    S11: np.ndarray,
    T: int,
    b_par: Any,
) -> Optional[np.ndarray]:
    """Covariance of ``vec(beta)`` when ``beta_constraints`` identify it:
    ``N [N' ((alpha' Omega^{-1} alpha) (x) T S11) N]^{-1} N'``."""
    if b_par is None:
        return None
    N = b_par[1]
    M = np.kron(alpha.T @ np.linalg.solve(omega, alpha), T * S11)
    A = N.T @ M @ N
    if np.linalg.cond(A) > 1e12:
        return None
    return np.asarray(N @ np.linalg.solve(A, N.T))


def parse_vec_constraints(
    alpha_constraints: Any,
    beta_constraints: Any,
    names: List[str],
    beta_rows: List[str],
    rank: int,
) -> Tuple[Optional[_Cns], Optional[_Cns], List[str], List[str]]:
    """``C x = q`` for ``vec(alpha')`` and ``vec(beta)``."""
    acns = bcns = None
    a_text: List[str] = []
    b_text: List[str] = []
    if alpha_constraints is not None:
        C, q, a_text = _parse(
            alpha_constraints, alpha_param_names(names, rank), "alpha"
        )
        acns = (C, q)
    if beta_constraints is not None:
        C, q, b_text = _parse(
            beta_constraints, beta_param_names(beta_rows, rank), "beta"
        )
        bcns = (C, q)
    return acns, bcns, a_text, b_text


def _parse(
    spec: Any, param_names: List[str], which: str
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    return parse_constraints(spec, param_names, f"sp.vec {which}_constraints")


def finish_restricted(
    cns_fit: Dict[str, Any],
    beta_full: Any,
    beta_se: Any,
    S11: np.ndarray,
    T: int,
    loglik: float,
    n_unrestricted: int,
    n_params: int,
    V_sur: Optional[np.ndarray],
    scale: float,
) -> Dict[str, Any]:
    """Standard errors of ``beta``, the equation covariance and the LR test
    of a restricted :func:`statspai.vec` fit. Fills ``beta_se`` in place.

    ``scale = T / (T - d)`` turns the maximum-likelihood ``Omega`` into the
    small-sample one that Stata's ``vec`` uses for every standard error."""
    import warnings

    from scipy import stats

    from ..exceptions import AssumptionWarning

    sw = cns_fit["sw"]
    alpha, beta, omega = sw["alpha"], sw["beta"], sw["omega"]
    k1, r = beta.shape
    cov = beta_covariance(alpha, beta, omega * scale, S11, T, sw["b_par"])
    n_rows = beta_full.shape[0]
    full = np.full((r * n_rows, r * n_rows), np.nan)
    beta_se.iloc[:, :] = np.nan
    if cov is None:
        warnings.warn(
            "sp.vec: the restrictions do not identify beta (only alpha beta' "
            "is identified); the reported beta is one of many and has no "
            "standard errors.",
            AssumptionWarning,
            stacklevel=3,
        )
    else:
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None)).reshape((k1, r), order="F")
        se[se < 1e-12 * max(1.0, float(np.abs(beta).max()))] = np.nan
        beta_se.iloc[:k1, :] = se
        pos = [j * n_rows + i for j in range(r) for i in range(k1)]
        full[np.ix_(pos, pos)] = cov
    out: Dict[str, Any] = {
        "beta_vcov_full": full,
        "constraints": {"alpha": cns_fit["a_text"], "beta": cns_fit["b_text"]},
        "restriction_test": None,
    }
    if V_sur is not None:
        out["vcov_full"] = V_sur * scale
    df = n_unrestricted - n_params
    if df > 0:
        stat = max(2.0 * (cns_fit["ll_unrestricted"] - loglik), 0.0)
        out["restriction_test"] = {
            "statistic": float(stat),
            "df": float(df),
            "pvalue": float(stats.chi2.sf(stat, df)),
        }
    return out
