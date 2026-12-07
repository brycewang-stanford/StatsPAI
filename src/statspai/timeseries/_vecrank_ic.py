"""Log likelihood and information criteria of the Johansen model at each
cointegrating rank (Stata's ``vecrank, ic`` table).

At rank ``r`` the maximised log likelihood is

    LL(r) = -T/2 [K (1 + ln 2 pi) + ln |S00| + sum_{i <= r} ln(1 - lambda_i)]

and the model has ``K^2 p`` short-run coefficients (``p`` lagged
differences), ``K`` per unrestricted deterministic term, ``r (2K - r)``
free coefficients of ``Pi = alpha beta'`` and ``r`` more per deterministic
term restricted to the cointegrating space. The criteria are Stata's:
``-2 LL / T + c(T) * params / T`` with ``c = 2``, ``2 ln ln T`` and
``ln T``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

_UNRESTRICTED = {"n": 0, "rc": 0, "c": 1, "rt": 1, "ct": 2}
_RESTRICTED = {"n": 0, "rc": 1, "c": 0, "rt": 1, "ct": 0}


def rank_ic_table(
    S00: np.ndarray,
    eigenvalues: np.ndarray,
    n_obs: int,
    lags: int,
    case: str,
) -> pd.DataFrame:
    """One row per rank ``0 .. K``: ``params``, ``ll``, ``eigenvalue``
    (the ``r``-th, NaN at rank 0), ``sbic``, ``hqic``, ``aic``.

    ``attrs['selected']`` maps each criterion to the rank that minimises it.
    """
    k = S00.shape[0]
    T = float(n_obs)
    lam = np.clip(np.asarray(eigenvalues, float)[:k], 0.0, 1.0 - 1e-15)
    base = k * (1.0 + np.log(2.0 * np.pi)) + np.linalg.slogdet(S00)[1]
    rows = []
    for r in range(k + 1):
        ll = -0.5 * T * (base + float(np.sum(np.log1p(-lam[:r]))))
        params = (
            k * k * lags
            + k * _UNRESTRICTED[case]
            + r * (2 * k - r)
            + r * _RESTRICTED[case]
        )
        rows.append(
            {
                "rank": r,
                "params": int(params),
                "ll": ll,
                "eigenvalue": float(lam[r - 1]) if r > 0 else np.nan,
                "sbic": (-2.0 * ll + np.log(T) * params) / T,
                "hqic": (-2.0 * ll + 2.0 * np.log(np.log(T)) * params) / T,
                "aic": (-2.0 * ll + 2.0 * params) / T,
            }
        )
    table = pd.DataFrame(rows)
    table.attrs["selected"] = {
        c: int(table.loc[table[c].idxmin(), "rank"]) for c in ("sbic", "hqic", "aic")
    }
    return table


def vecrank_ic(
    data: pd.DataFrame,
    variables: Optional[list] = None,
    lags: int = 1,
    trend: str = "c",
) -> pd.DataFrame:
    """:func:`rank_ic_table` from the data, with the sample, lags and trend
    conventions of :func:`statspai.johansen` (``lags`` lagged differences =
    Stata's ``vecrank, lags()`` minus one)."""
    from ..exceptions import MethodIncompatibility
    from .cointegration import _JOHANSEN_TREND_ALIASES, _johansen_residuals
    from .var import _consecutive_rows

    case = _JOHANSEN_TREND_ALIASES.get(str(trend).lower())
    if case is None:
        raise MethodIncompatibility(
            f"vecrank_ic: trend={trend!r} is not one of 'n', 'rc', 'c', 'rt', 'ct'.",
            recovery_hint="Stata's none / rconstant / constant / rtrend / "
            "trend are accepted too.",
        )
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    Y = _consecutive_rows(data[list(variables)], "vecrank_ic").to_numpy(dtype=float)
    R0, R1, T_eff = _johansen_residuals(Y, int(lags), case)
    S00 = R0.T @ R0 / T_eff
    S11 = R1.T @ R1 / T_eff
    S01 = R0.T @ R1 / T_eff
    C = np.linalg.cholesky(S11)
    Cinv = np.linalg.inv(C)
    M = Cinv @ S01.T @ np.linalg.solve(S00, S01) @ Cinv.T
    lam = np.sort(np.linalg.eigvalsh((M + M.T) / 2.0))[::-1]
    return rank_ic_table(S00, lam, T_eff, int(lags), case)
