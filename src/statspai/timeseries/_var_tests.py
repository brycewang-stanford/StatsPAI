"""Further VAR / VECM diagnostics and the theoretical autocovariances of a
VAR.

* :func:`arch_lm` -- multivariate ARCH-LM test of the residuals (R
  ``vars::arch.test(multivariate.only = TRUE)``);
* :func:`instant_causality` -- Wald test of no instantaneous causality
  (``vars::causality(...)$Instant``);
* :func:`fluctuation` -- recursive-estimates fluctuation test, equation by
  equation (``vars::stability(type = "fluctuation")``, i.e.
  ``strucchange::efp(type = "RE")`` with ``sctest``);
* :func:`var_autocov` -- ``Gamma_l = E[z_t z_{t-l}']`` of a stationary VAR
  from its coefficients and innovation covariance (``MTS::VARMAcov``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import linalg

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["arch_lm", "instant_causality", "fluctuation", "var_autocov"]


def _int_arg(value: Any, name: str, who: str, low: int) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < low:
        raise MethodIncompatibility(
            f"{who}: {name} must be an integer of at least {low}, got {value!r}.",
            recovery_hint=f"Use {name}={max(low, 1)} or more.",
        )
    return int(value)


def _vech_rows(u: np.ndarray) -> np.ndarray:
    """``vech(u_t u_t')`` for every row, lower triangle by column (R's
    ``lower.tri`` order)."""
    k = u.shape[1]
    cols, rows = np.triu_indices(k)  # (col, row) with row >= col
    out: np.ndarray = u[:, rows] * u[:, cols]
    return out


def arch_lm(resid: np.ndarray, lags: int = 5, who: str = "arch_test") -> pd.DataFrame:
    """Multivariate ARCH-LM test (see :meth:`VARResult.arch_test`)."""
    h = _int_arg(lags, "lags", who, 1)
    u = np.asarray(resid, dtype=float)
    T, k = u.shape
    # vars standardises each residual series (mean 0, sd 1, divisor T - 1)
    z = (u - u.mean(axis=0)) / u.std(axis=0, ddof=1)
    v = _vech_rows(z)
    m = v.shape[1]
    n = T - h
    if n <= 1 + m * h:
        raise DataInsufficient(
            f"{who}: lags={h} leaves {n} observations for {1 + m * h} "
            f"regressors per equation of the auxiliary regression.",
            recovery_hint="Use fewer lags.",
        )
    dep = v[h:]
    X = np.column_stack([np.ones(n)] + [v[h - j : T - j] for j in range(1, h + 1)])
    e1 = dep - X @ _lstsq(X, dep, rcond=None)[0]
    e0 = dep - dep.mean(axis=0)
    omega0 = e0.T @ e0
    omega1 = e1.T @ e1
    r2 = 1.0 - (2.0 / (k * (k + 1))) * float(np.trace(omega1 @ np.linalg.inv(omega0)))
    chi2 = 0.5 * n * k * (k + 1) * r2
    df = h * k * k * (k + 1) ** 2 // 4
    return pd.DataFrame(
        [{"lags": h, "chi2": chi2, "df": int(df), "p": float(stats.chi2.sf(chi2, df))}]
    )


def instant_causality(result: Any, cause: Union[str, Sequence[str]]) -> Dict[str, Any]:
    """Wald test that the innovations of ``cause`` are uncorrelated with
    those of the other variables (see :meth:`VARResult.instant_causality`)."""
    names = list(result.var_names)
    causes = [cause] if isinstance(cause, str) else list(cause)
    unknown = [c for c in causes if c not in names]
    if unknown or not causes or len(set(causes)) == len(names):
        raise MethodIncompatibility(
            f"instant_causality: cause={causes!r} must name one or more, but "
            f"not all, of the variables {names}"
            + (f"; unknown: {unknown}" if unknown else "")
            + ".",
            recovery_hint=f"For example cause={names[0]!r}.",
        )
    u = np.asarray(result.residuals, dtype=float)
    T, k = u.shape
    # the statistic does not depend on the divisor of Sigma
    sigma = u.T @ u / T
    cols, rows = np.triu_indices(k)  # vech: lower triangle, column by column
    idx = [
        i
        for i, (r, c) in enumerate(zip(rows, cols))
        if (names[r] in causes) != (names[c] in causes)
    ]
    sig_vech = sigma[rows, cols]
    # Moore-Penrose inverse of the duplication matrix
    D = np.zeros((k * k, len(rows)))
    for j, (r, c) in enumerate(zip(rows, cols)):
        D[c * k + r, j] = 1.0
        D[r * k + c, j] = 1.0
    D_plus = _pinv(D)
    C = np.zeros((len(idx), len(rows)))
    C[np.arange(len(idx)), idx] = 1.0
    middle = 2.0 * C @ D_plus @ np.kron(sigma, sigma) @ D_plus.T @ C.T
    cs = C @ sig_vech
    chi2 = float(T * cs @ np.linalg.solve(middle, cs))
    df = len(idx)
    others = [v for v in names if v not in causes]
    return {
        "statistic": chi2,
        "df": int(df),
        "pvalue": float(stats.chi2.sf(chi2, df)),
        "cause": causes,
        "effect": others,
        "test": "instantaneous causality (Wald)",
    }


def _bridge_max_pvalue(x: float, k: int) -> float:
    """``P(sup |B| > x)`` for ``k`` independent Brownian bridges
    (``strucchange::pvalue.efp``, the series truncated at 100 terms)."""
    if x < 0.1:
        return 1.0
    a = np.arange(1, 101)
    s = float(np.sum(np.exp(-2.0 * a**2 * x**2) * (-1.0) ** a))
    return float(1.0 - (1.0 + 2.0 * s) ** k)


def _sym_sqrt(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((M + M.T) / 2.0)
    return np.asarray((V * np.sqrt(np.clip(w, 0.0, None))) @ V.T)


def fluctuation(result: Any) -> pd.DataFrame:
    """Recursive-estimates fluctuation test per equation (see
    :meth:`VARResult.fluctuation_test`)."""
    X = getattr(result, "_X", None)
    Y = getattr(result, "_Y", None)
    if X is None or Y is None:
        raise MethodIncompatibility(
            "fluctuation_test: this VARResult does not carry its data; "
            "re-fit with sp.var(...)."
        )
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n, k = X.shape
    if n <= k + 1:
        raise DataInsufficient(
            f"fluctuation_test: {n} observations for {k} regressors.",
            recovery_hint="Use fewer lags.",
        )
    rows = []
    processes: Dict[str, np.ndarray] = {}
    for eq, name in enumerate(result.var_names):
        y = Y[:, eq]
        b_hat = _lstsq(X, y, rcond=None)[0]
        resid = y - X @ b_hat
        sigma = float(np.sqrt(resid @ resid / (n - k)))
        proc = np.zeros((n - k + 2, k))
        for i in range(k, n):
            Xi = X[:i]
            bi = _lstsq(Xi, y[:i], rcond=None)[0]
            root = _sym_sqrt(Xi.T @ Xi) / (sigma * np.sqrt(i))
            proc[i - k + 1] = root @ (bi - b_hat) * i / np.sqrt(n)
        stat = float(np.max(np.abs(proc[1:])))
        processes[str(name)] = proc
        rows.append(
            {
                "equation": str(name),
                "statistic": stat,
                "pvalue": _bridge_max_pvalue(stat, k),
            }
        )
    table = pd.DataFrame(rows).set_index("equation")
    table.attrs["process"] = processes
    table.attrs["n_regressors"] = int(k)
    return table


def var_autocov(
    phi: Any, sigma: Any, lags: int = 12, names: Optional[Sequence[str]] = None
) -> Dict[int, pd.DataFrame]:
    """Theoretical autocovariances of a stationary VAR(p).

    ``Gamma_l = E[(z_t - mu)(z_{t-l} - mu)']`` for ``l = 0 .. lags`` of
    ``z_t = c + Phi_1 z_{t-1} + ... + Phi_p z_{t-p} + a_t`` with
    ``Var(a_t) = Sigma``, from the companion form: ``Gamma*_0`` solves the
    discrete Lyapunov equation ``Gamma*_0 = F Gamma*_0 F' + Q`` and
    ``Gamma*_l = F^l Gamma*_0``; ``Gamma_l`` is the top-left block. This is
    exact, where ``MTS::VARMAcov`` sums the moving-average weights up to a
    truncation lag (120 by default).

    Parameters
    ----------
    phi : array or sequence of arrays
        ``Phi_1, ..., Phi_p``, each ``K x K``: a list, a ``p x K x K``
        array, or one ``K x Kp`` array ``[Phi_1 ... Phi_p]`` (the layout of
        ``MTS``).
    sigma : array
        ``K x K`` innovation covariance.
    lags : int, default 12
        Highest lag returned.
    names : sequence of str, optional
        Variable names for the rows and columns.

    Returns
    -------
    dict of int to pandas.DataFrame
        ``{l: Gamma_l}``. ``Gamma_{-l} = Gamma_l'``. The cross-correlations
        are ``D^{-1/2} Gamma_l D^{-1/2}`` with ``D = diag(Gamma_0)``.

    Raises
    ------
    MethodIncompatibility
        Non-conformable matrices, or a VAR that is not stationary (a
        companion eigenvalue on or outside the unit circle), for which the
        autocovariances do not exist.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> g = sp.var_autocov([[[0.5]]], [[1.0]], lags=2)
    >>> round(float(g[0].iloc[0, 0]), 6)  # 1 / (1 - 0.25)
    1.333333
    >>> round(float(g[2].iloc[0, 0]), 6)  # 0.25 * Gamma_0
    0.333333
    """
    S = np.atleast_2d(np.asarray(sigma, dtype=float))
    k = S.shape[0]
    P = np.asarray(phi, dtype=float)
    if P.ndim == 2:
        if P.shape[0] != k or P.shape[1] % k:
            raise MethodIncompatibility(
                f"var_autocov: phi of shape {P.shape} is not K x Kp with K={k}.",
                recovery_hint="Pass [Phi_1, ..., Phi_p] or a K x Kp array.",
            )
        P = np.stack([P[:, j * k : (j + 1) * k] for j in range(P.shape[1] // k)])
    if P.ndim != 3 or P.shape[1:] != (k, k) or S.shape != (k, k):
        raise MethodIncompatibility(
            f"var_autocov: phi of shape {P.shape} and sigma of shape {S.shape} "
            "do not conform.",
            recovery_hint="Each Phi_i and Sigma must be K x K.",
        )
    h = _int_arg(lags, "lags", "var_autocov", 0)
    p = P.shape[0]
    F = np.zeros((k * p, k * p))
    F[:k, :] = np.hstack(list(P))
    if p > 1:
        F[k:, :-k] = np.eye(k * (p - 1))
    rho = float(np.max(np.abs(np.linalg.eigvals(F))))
    if rho >= 1.0 - 1e-10:
        raise MethodIncompatibility(
            f"var_autocov: the VAR is not stationary (largest companion "
            f"modulus {rho:.6g}); its autocovariances do not exist.",
            recovery_hint="Check the coefficients; a VAR in levels of I(1) "
            "series has no autocovariances.",
        )
    Q = np.zeros((k * p, k * p))
    Q[:k, :k] = S
    G = linalg.solve_discrete_lyapunov(F, Q)
    labels = [str(v) for v in names] if names is not None else list(range(k))
    out: Dict[int, pd.DataFrame] = {}
    current = G
    for lag in range(h + 1):
        out[lag] = pd.DataFrame(current[:k, :k].copy(), index=labels, columns=labels)
        current = F @ current
    return out
