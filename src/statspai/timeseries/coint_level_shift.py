"""Cointegration rank of a system with a level shift: trace test after the
deterministic terms are removed by generalised least squares (Luetkepohl,
Saikkonen and Trenkler 2004)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._lst_tables import PROBS, QUANTILES

__all__ = ["coint_level_shift", "LevelShiftCointegrationResult"]

_WHO = "sp.coint_level_shift"


def lst_pvalue(stat: float, dim: int, trend: str) -> float:
    """Upper tail of the limiting null distribution, interpolated between
    simulated quantiles on the normal scale."""
    q = np.log(np.maximum(QUANTILES[trend][dim], 1e-4))
    z = stats.norm.isf(PROBS)  # increasing with the quantile
    x = np.log(max(stat, 1e-12))
    if x >= q[-1]:
        i = len(q) - 2
    elif x <= q[0]:
        i = 0
    else:
        i = int(np.searchsorted(q, x)) - 1
    at = z[i] + (x - q[i]) * (z[i + 1] - z[i]) / (q[i + 1] - q[i])
    return float(stats.norm.sf(at))


@dataclass
class LevelShiftCointegrationResult(ResultProtocolMixin):
    """Result of :func:`statspai.coint_level_shift`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per null hypothesis ``rank <= r``: ``statistic``,
        ``pvalue`` and the critical values ``cv10``, ``cv5``, ``cv1``.
    rank : int
        First ``r`` that is not rejected at ``alpha``.
    break_date : label or None
        First period with the shift, a label of the index of the data.
    break_estimated : bool
    deterministic : dict
        ``{r: DataFrame}``: estimated constant, trend and shift of each
        series under each null.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=200))
    >>> y = np.column_stack([w + rng.normal(size=200), w]) * 1.0
    >>> y[120:, 0] += 5
    >>> out = sp.coint_level_shift(y)
    >>> out.rank, out.break_date
    (1, 120)
    """

    table: pd.DataFrame
    rank: int
    break_date: Any
    break_estimated: bool
    deterministic: Any = field(repr=False)
    trend: str
    lags: int
    n_obs: int
    alpha: float

    _citation_keys: ClassVar[Tuple[str, ...]] = ("lutkepohl2004testing",)

    def summary(self) -> str:
        how = "estimated" if self.break_estimated else "given"
        return "\n".join(
            [
                "Trace test for cointegration with a level shift",
                f"Shift from {self.break_date} ({how}).  Lagged differences: "
                f"{self.lags}.  N obs: {self.n_obs}",
                "Deterministic terms: constant, shift"
                + (", trend" if self.trend == "ct" else ""),
                self.table.to_string(float_format=lambda v: f"{v:.4f}"),
                f"Rank at level {self.alpha}: {self.rank}",
            ]
        )


def _terms(T: int, trend: str, tau: int) -> np.ndarray:
    t = np.arange(1.0, T + 1.0)
    cols = [np.ones(T)] + ([t] if trend == "ct" else [])
    return np.column_stack(cols + [(t > tau) * 1.0])


def _break_position(Y: np.ndarray, p: int, trend: str, trim: int) -> int:
    """Shift date that minimises the determinant of the residual covariance
    of a VAR in levels with the shift dummy."""
    T, k = Y.shape
    L = np.hstack([Y[p - j : T - j] for j in range(1, p + 1)])
    base = np.column_stack([L, _terms(T, trend, T)[p:, :-1]])
    Q = np.linalg.qr(base)[0]
    R = Y[p:] - Q @ (Q.T @ Y[p:])
    S = R.T @ R
    best = (np.inf, trim)
    for tau in range(trim, T - trim + 1):
        d = np.zeros(T)
        d[tau:] = 1.0
        d = d[p:] - Q @ (Q.T @ d[p:])
        dd = float(d @ d)
        if dd < 1e-10:
            continue
        # |S - R'd d'R / d'd| = |S| (1 - d'R S^{-1} R'd / d'd)
        c = R.T @ d
        value = -float(c @ np.linalg.solve(S, c)) / dd
        if value < best[0] - 1e-14:
            best = (value, tau)
    return best[1]


def _vecm_levels(
    Y: np.ndarray, m: int, r: int, trend: str, tau: int
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Level VAR matrices and innovation covariance of the VECM of rank
    ``r`` whose deterministic part is that of ``y = mu + shift + x``."""
    T, k = Y.shape
    dY = np.diff(Y, axis=0)
    y = dY[m:]
    n = len(y)
    G = _terms(T, trend, tau)
    inside = np.hstack([Y[m:-1], G[m:-1, 1:]])
    pulse = np.zeros((T, m + 1))
    for j in range(m + 1):
        if tau + j < T:
            pulse[tau + j, j] = 1.0
    blocks = [dY[m - j : len(dY) - j] for j in range(1, m + 1)]
    blocks.append(pulse[m + 1 :])
    if trend == "c":
        inside = np.column_stack([inside, np.ones(n)])
    else:
        blocks.append(np.ones((n, 1)))
    Z = np.hstack(blocks)
    Z = Z[:, np.abs(Z).max(axis=0) > 0]
    Q = np.linalg.qr(Z)[0]
    R0, R1 = y - Q @ (Q.T @ y), inside - Q @ (Q.T @ inside)
    q0 = np.linalg.qr(R0)[0]
    q1, t1 = np.linalg.qr(R1)
    u = np.linalg.svd(q1.T @ q0)[0]
    beta = np.linalg.solve(t1, u[:, :r])
    X = np.hstack([inside @ beta, Z])
    c = _lstsq(X, y, rcond=None)[0]
    e = y - X @ c
    A = [np.zeros((k, k)) for _ in range(m + 1)]
    A[0] = np.eye(k) + c[:r].T @ beta[:k].T
    for j in range(m):
        g = c[r + j * k : r + (j + 1) * k].T
        A[j] = A[j] + g
        A[j + 1] = A[j + 1] - g
    return A, e.T @ e / n


def _remove_terms(
    Y: np.ndarray, G: np.ndarray, A: List[np.ndarray], S: np.ndarray
) -> np.ndarray:
    """GLS coefficients of ``G`` (one row per term): the filter ``A(L)`` is
    applied with zero values before the sample, so the first observations
    carry the constant."""
    T, k = Y.shape
    m = G.shape[1]
    fy = Y.copy()
    FG = np.einsum("tm,ij->tmij", G, np.eye(k))
    for j, Aj in enumerate(A, start=1):
        fy[j:] -= Y[:-j] @ Aj.T
        FG[j:] -= np.einsum("tm,ij->tmij", G[:-j], Aj)
    W = np.linalg.inv(np.linalg.cholesky(S))
    lhs = np.einsum("ab,tmbj->tamj", W, FG).reshape(T * k, m * k)
    coef = _lstsq(lhs, (fy @ W.T).reshape(T * k), rcond=None)[0]
    return np.asarray(coef.reshape(m, k))


def coint_level_shift(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    trend: str = "c",
    break_date: Any = None,
    alpha: float = 0.05,
) -> LevelShiftCointegrationResult:
    """Cointegration rank test for series with a shift in their level at an
    unknown or known date (Luetkepohl, Saikkonen and Trenkler).

    The data are ``y_t = mu_0 + mu_1 t + delta 1(t >= tau) + x_t`` with
    ``x_t`` a cointegrated VAR. An ignored shift makes the Johansen test
    miss cointegration. Here the shift date is estimated, the deterministic
    terms are estimated by generalised least squares under each null rank and
    removed, and the trace test is applied to the rest.

    Parameters
    ----------
    data : DataFrame or array
    variables : sequence of str, optional
        Default: all numeric columns.
    lags : int, default 1
        Lagged differences in the VECM, as in :func:`statspai.johansen`
        (``K - 1`` in ``urca::cajolst``).
    trend : {'c', 'ct'}, default 'c'
        Constant, or constant and linear trend, besides the shift.
    break_date : index label, optional
        First period of the shift when it is known. By default it minimises
        the determinant of the residual covariance of a VAR in levels with
        the shift dummy.
    alpha : float, default 0.05

    Returns
    -------
    LevelShiftCointegrationResult

    Notes
    -----
    The limiting null distribution does not depend on the shift or on
    whether its date is estimated. The p-values come from 100,000 simulated
    draws per dimension.

    The test is somewhat large in short samples: with two independent
    random walks, one lag and a shift at 0.6 T it rejects rank 0 in 9 percent
    of samples of 100 and 8 percent of samples of 400 at the 5 percent level.

    ``urca::cajolst`` estimates the same date, but removes the same
    deterministic terms under every null, and they are close to those of
    least squares on the levels. With integrated series that is not the
    estimator the limiting distribution is derived for: in the design above
    with 100 observations it rejects in 77 percent of samples.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=200))
    >>> y = np.column_stack([w + rng.normal(size=200), w])
    >>> y[120:, 0] += 5
    >>> out = sp.coint_level_shift(y)
    >>> out.rank, out.break_date
    (1, 120)

    References
    ----------
    [@lutkepohl2004testing], [@trenkler2007determining]
    """
    from .ardl import _check_alpha
    from .cointegration import _johansen_residuals
    from .var import _consecutive_rows, _require_independent_series

    _check_alpha(alpha, _WHO)
    if not isinstance(data, pd.DataFrame):
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise MethodIncompatibility(
                f"{_WHO}: data must have one column per series.",
                recovery_hint="Pass a T x K array or a DataFrame.",
            )
        data = pd.DataFrame(arr, columns=[f"y{i + 1}" for i in range(arr.shape[1])])
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = list(variables)
    missing = [v for v in names if v not in data.columns]
    if missing or not 2 <= len(names) <= max(QUANTILES["c"]):
        raise MethodIncompatibility(
            f"{_WHO}: 2 to {max(QUANTILES['c'])} series are needed"
            + (f"; not in the data: {missing}." if missing else "."),
            recovery_hint="Name the columns in variables=.",
        )
    if trend not in ("c", "ct"):
        raise MethodIncompatibility(
            f"{_WHO}: trend must be 'c' or 'ct', got {trend!r}.",
            recovery_hint="Use 'ct' for series with drift.",
        )
    if isinstance(lags, bool) or int(lags) != lags or lags < 0:
        raise MethodIncompatibility(
            f"{_WHO}: lags must be a non-negative integer, got {lags!r}.",
            recovery_hint="lags=1.",
        )
    m = int(lags)
    frame = _consecutive_rows(data[names], _WHO)
    Y = frame.to_numpy(dtype=float)
    T, k = Y.shape
    if T - m - 1 <= k * (m + 1) + 2 * (m + 1) + k + 3 or T < 4 * (m + 2):
        raise DataInsufficient(
            f"{_WHO}: {T} observations are too few for {k} series with {m} "
            "lagged difference(s).",
            recovery_hint="Lower lags.",
        )
    _require_independent_series(Y, names, _WHO, constant=True)
    if break_date is None:
        tau = _break_position(Y, m + 1, trend, m + 2)
    else:
        where = np.flatnonzero(frame.index == break_date)
        if where.size != 1 or not m + 2 <= where[0] <= T - m - 2:
            raise MethodIncompatibility(
                f"{_WHO}: break_date={break_date!r} is not a period inside "
                "the sample.",
                recovery_hint="Give the index label of the first period after "
                "the shift, away from the ends.",
            )
        tau = int(where[0])
    G = _terms(T, trend, tau)
    labels = ["_cons"] + (["_trend"] if trend == "ct" else []) + ["_shift"]
    rows, terms = [], {}
    for r in range(k):
        coef = _remove_terms(Y, G, *_vecm_levels(Y, m, r, trend, tau))
        terms[r] = pd.DataFrame(coef, index=labels, columns=names)
        R0, R1, n = _johansen_residuals(Y - G @ coef, m, "n", None)
        q0, q1 = np.linalg.qr(R0)[0], np.linalg.qr(R1)[0]
        lam = np.clip(np.linalg.svd(q1.T @ q0, compute_uv=False) ** 2, 0, 1 - 1e-15)
        stat = -n * float(np.sum(np.log(1.0 - lam[r:])))
        crit = [
            float(np.asarray(QUANTILES[trend][k - r])[PROBS.index(a)])
            for a in (0.1, 0.05, 0.01)
        ]
        rows.append([stat, lst_pvalue(stat, k - r, trend)] + crit)
    table = pd.DataFrame(
        rows,
        index=pd.RangeIndex(k, name="rank"),
        columns=["statistic", "pvalue", "cv10", "cv5", "cv1"],
    )
    accepted = np.flatnonzero(table["pvalue"].to_numpy() >= alpha)
    return LevelShiftCointegrationResult(
        table=table,
        rank=int(accepted[0]) if accepted.size else k,
        break_date=frame.index[tau],
        break_estimated=break_date is None,
        deterministic=terms,
        trend=trend,
        lags=m,
        n_obs=T,
        alpha=float(alpha),
    )
