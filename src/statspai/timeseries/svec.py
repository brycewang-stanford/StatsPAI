"""Structural vector error-correction model: permanent and transitory shocks
identified by short-run and long-run restrictions."""

from __future__ import annotations

from typing import (
    Any,
    ClassVar,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import (
    ConvergenceFailure,
    IdentificationFailure,
    MethodIncompatibility,
)

__all__ = ["svec", "SVECResult"]

_WHO = "sp.svec"


class System(NamedTuple):
    """The estimated VECM: what the identification needs."""

    alpha: np.ndarray  # K x r
    beta: np.ndarray  # K x r, the rows of the series
    gamma: List[np.ndarray]  # K x K, lagged differences
    sigma: np.ndarray  # divisor T
    T: int


def null_space(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the orthogonal complement of the columns."""
    u, s, _ = np.linalg.svd(A, full_matrices=True)
    return np.asarray(u[:, int(np.sum(s > 1e-12 * max(s.max(), 1e-300))) :])


def long_run_matrix(m: System) -> np.ndarray:
    """``Xi = b_o (a_o' (I - sum Gamma) b_o)^{-1} a_o'``: the effect of the
    innovations on the common trends."""
    ao, bo = null_space(m.alpha), null_space(m.beta)
    inner = ao.T @ (np.eye(m.sigma.shape[0]) - sum(m.gamma, 0.0)) @ bo
    if np.linalg.cond(inner) > 1e12:
        raise IdentificationFailure(
            f"{_WHO}: the long-run matrix does not exist (the system is close "
            "to I(2) or to a higher rank).",
            recovery_hint="Reconsider the cointegration rank or the lag order.",
        )
    return np.asarray(bo @ np.linalg.solve(inner, ao.T))


def restrictions(
    SR: np.ndarray, LR: np.ndarray, Xi: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Basis ``N`` of the matrices ``B`` that satisfy the zeros, as columns
    ``vec(B)`` (stacked by column), and the independent restrictions."""
    k = Xi.shape[0]
    rows = []
    for j in range(k):
        for i in range(k):
            if not np.isnan(SR[i, j]):
                row = np.zeros(k * k)
                row[j * k + i] = 1.0
                rows.append(row)
            if not np.isnan(LR[i, j]):
                row = np.zeros(k * k)
                row[j * k : (j + 1) * k] = Xi[i] / np.linalg.norm(Xi[i])
                rows.append(row)
    if not rows:
        return np.eye(k * k), np.empty((0, k * k))
    R = np.array(rows)
    _, s, vt = np.linalg.svd(R)
    rank = int(np.sum(s > 1e-9 * s[0]))
    return vt[rank:].T, vt[:rank]


def _parts(B: np.ndarray, S: np.ndarray, T: int) -> Tuple[float, np.ndarray]:
    """Concentrated log likelihood (without its constant) and its gradient
    with respect to ``vec(B)``."""
    sign, logdet = np.linalg.slogdet(B)
    if sign == 0 or not np.isfinite(logdet):
        return -np.inf, np.zeros(B.size)
    Bi = np.linalg.inv(B)
    W = Bi @ S @ Bi.T
    value = -T * logdet - 0.5 * T * float(np.trace(W))
    grad = T * Bi.T @ (W - np.eye(B.shape[0]))
    return float(value), grad.T.ravel()


def information(B: np.ndarray, T: int) -> np.ndarray:
    """Expected information of ``vec(B)`` at ``Sigma = B B'``."""
    k = B.shape[0]
    Bi = np.linalg.inv(B)
    eye = np.eye(k)
    out = np.kron(eye, Bi.T @ Bi)  # column j of B enters row j of B^{-1} dB
    # the commutation part: d(B^{-1} dB)_{ij} d(B^{-1} dB)_{ji}
    for j in range(k):
        for m in range(k):
            out[j * k : (j + 1) * k, m * k : (m + 1) * k] += np.outer(Bi[m], Bi[j])
    return np.asarray(T * out)


def maximise(
    S: np.ndarray,
    T: int,
    N: np.ndarray,
    start: np.ndarray,
    maxiter: int,
) -> Tuple[np.ndarray, float, bool]:
    """Fisher scoring on ``vec(B) = N g``."""
    k = S.shape[0]
    g = start
    value, grad = _parts((N @ g).reshape(k, k).T, S, T)
    for _ in range(maxiter):
        B = (N @ g).reshape(k, k).T
        info = N.T @ information(B, T) @ N
        score = N.T @ grad
        try:
            move = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            return B, value, False
        if float(score @ move) < 1e-16 * T:
            return B, value, True
        size = 1.0
        while size > 1e-10:
            new_value, new_grad = _parts((N @ (g + size * move)).reshape(k, k).T, S, T)
            if new_value >= value - 1e-12 * abs(value):
                break
            size /= 2.0
        else:
            return B, value, float(score @ move) < 1e-8
        g = g + size * move
        value, grad = new_value, new_grad
    return (N @ g).reshape(k, k).T, value, False


def _order_signs(B: np.ndarray) -> np.ndarray:
    """Signs that make the diagonal of ``B`` positive, or the largest
    element of the column where the diagonal is restricted to zero."""
    sign = np.ones(B.shape[0])
    for j in range(B.shape[0]):
        pivot = B[j, j]
        if abs(pivot) < 1e-10 * np.abs(B[:, j]).max():
            pivot = B[np.abs(B[:, j]).argmax(), j]
        sign[j] = -1.0 if pivot < 0 else 1.0
    return sign


def identify(
    m: System,
    SR: np.ndarray,
    LR: np.ndarray,
    seed: int = 0,
    starts: int = 12,
    maxiter: int = 500,
    near: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Maximum likelihood ``B`` under the zeros; the best of several starts."""
    Xi = long_run_matrix(m)
    N, _ = restrictions(SR, LR, Xi)
    k = m.sigma.shape[0]
    chol = np.linalg.cholesky(m.sigma)
    rng = np.random.default_rng(seed)
    best: Optional[Tuple[np.ndarray, float]] = None
    trials = [chol] if near is None else [near, chol]
    while len(trials) < starts:
        Q = np.linalg.qr(rng.normal(size=(k, k)))[0]
        trials.append(chol @ Q)
    for trial in trials:
        g = N.T @ trial.T.ravel()
        B0 = (N @ g).reshape(k, k).T
        if abs(np.linalg.det(B0)) < 1e-8 * np.linalg.det(chol):
            continue
        B, value, ok = maximise(m.sigma, m.T, N, g, maxiter)
        if ok and (best is None or value > best[1] + 1e-9 * abs(best[1])):
            best = (B, value)
        if ok and near is not None:
            break
    if best is None:
        raise ConvergenceFailure(
            f"{_WHO}: scoring did not converge from any starting value.",
            recovery_hint="Raise maxiter, or check that the restrictions leave "
            "a nonsingular B.",
        )
    B = best[0] * _order_signs(best[0])
    return {"B": B, "Xi": Xi, "N": N, "value": best[1]}


class SVECResult(ResultProtocolMixin):
    """Structural VECM fitted by :func:`statspai.svec`.

    Attributes
    ----------
    short_run : pandas.DataFrame
        ``B``: impact of shock ``j`` (columns) on series ``i``.
    long_run : pandas.DataFrame
        ``Xi B``: permanent effect on the levels.
    short_run_se, long_run_se : pandas.DataFrame
        Standard errors: asymptotic, taking the VECM coefficients as known,
        or from the bootstrap when ``reps`` was given.
    overid : dict or None
        Likelihood-ratio test of the over-identifying restrictions.
    n_restrictions : int
        Independent restrictions imposed; ``K (K - 1) / 2`` just identify.
    vec : VECResult

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=300))
    >>> df = pd.DataFrame({"y": w + rng.normal(size=300), "x": w})
    >>> vecm = sp.vec(df, ["y", "x"], lags=1, rank=1)
    >>> nan = np.nan
    >>> fit = sp.svec(vecm, long_run=[[nan, 0], [nan, 0]])
    >>> fit.irf(5).shape
    (24, 4)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("lutkepohl2005new",)

    def __init__(self, **f: Any) -> None:
        self.vec = f["vec"]
        self._system: System = f["system"]
        self._B: np.ndarray = f["B"]
        self._Xi: np.ndarray = f["Xi"]
        self._draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = f[
            "draws"
        ]
        self.var_names: List[str] = f["names"]
        self.shocks: List[str] = f["shocks"]
        self.alpha: float = f["alpha"]
        self.n_restrictions: int = f["n_restrictions"]
        self.overid: Optional[Dict[str, float]] = f["overid"]
        self.reps: int = f["reps"]
        self.short_run = self._frame(self._B)
        self.long_run = self._frame(f["LR"])
        self.short_run_se = self._frame(f["SRse"])
        self.long_run_se = self._frame(f["LRse"])
        self.n_obs: int = self._system.T
        self.log_likelihood: float = f["loglik"]

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self.var_names, columns=self.shocks)

    @property
    def params(self) -> pd.Series:
        """``'B:<series>:<shock>'`` then ``'LR:<series>:<shock>'``."""
        return self._stack(self.short_run, self.long_run)

    @property
    def std_errors(self) -> pd.Series:
        return self._stack(self.short_run_se, self.long_run_se)

    def _stack(self, sr: pd.DataFrame, lr: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                f"{tag}:{v}:{s}": float(table.loc[v, s])
                for tag, table in (("B", sr), ("LR", lr))
                for s in self.shocks
                for v in self.var_names
            }
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per element; ``conf_level`` defaults to ``1 - alpha``."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        b, se = self.params, self.std_errors
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se > 0, b / se, np.nan)
        crit = stats.norm.ppf(0.5 + level / 2.0)
        return pd.DataFrame(
            {
                "term": b.index,
                "estimate": b.to_numpy(),
                "std_error": se.to_numpy(),
                "statistic": z,
                "p_value": 2.0 * stats.norm.sf(np.abs(z)),
                "conf_low": (b - crit * se).to_numpy(),
                "conf_high": (b + crit * se).to_numpy(),
            }
        )

    def _responses(
        self, phi: np.ndarray, B: np.ndarray, cumulative: bool
    ) -> np.ndarray:
        theta = phi @ B
        return np.cumsum(theta, axis=0) if cumulative else theta

    def irf(self, periods: int = 20, *, alpha: Optional[float] = None) -> pd.DataFrame:
        """Responses of the levels to the structural shocks (one standard
        deviation): ``shock``, ``response``, ``period``, ``irf`` and, after
        a fit with ``reps``, percentile bands ``lower`` and ``upper``. They
        converge to :attr:`long_run`."""
        theta = self._ma(self._system, periods) @ self._B
        extra: Dict[str, np.ndarray] = {}
        if self._draws is not None:
            level = self.alpha if alpha is None else float(alpha)
            stack = np.array(
                [ma[: periods + 1] @ B for ma, B, _ in self._ma_draws(periods)]
            )
            extra["lower"] = np.quantile(stack, level / 2.0, axis=0)
            extra["upper"] = np.quantile(stack, 1.0 - level / 2.0, axis=0)
        rows = []
        for j, shock in enumerate(self.shocks):
            for i, v in enumerate(self.var_names):
                for h in range(periods + 1):
                    row = {
                        "shock": shock,
                        "response": v,
                        "period": h,
                        "irf": float(theta[h, i, j]),
                    }
                    row.update({k: float(e[h, i, j]) for k, e in extra.items()})
                    rows.append(row)
        return pd.DataFrame(rows)

    def _ma_draws(self, periods: int) -> Iterator[Tuple[np.ndarray, np.ndarray, Any]]:
        assert self._draws is not None
        for system, B, Xi in self._draws:  # type: ignore[misc]
            yield self._ma(system, periods), B, Xi

    @staticmethod
    def _ma(m: Any, periods: int) -> np.ndarray:
        """``Phi_0 .. Phi_periods`` of the levels."""
        k = m.sigma.shape[0]
        p = len(m.gamma) + 1
        A = [np.zeros((k, k)) for _ in range(p)]
        A[0] = np.eye(k) + m.alpha @ m.beta.T
        for j, g in enumerate(m.gamma):
            A[j] = A[j] + g
            A[j + 1] = A[j + 1] - g
        phi = np.zeros((periods + 1, k, k))
        phi[0] = np.eye(k)
        for h in range(1, periods + 1):
            for j in range(1, min(h, p) + 1):
                phi[h] += phi[h - j] @ A[j - 1]
        return phi

    def fevd(self, periods: int = 20) -> pd.DataFrame:
        """Share of the ``period``-step forecast-error variance of each
        level due to each structural shock."""
        theta = self._ma(self._system, periods - 1) @ self._B
        num = np.cumsum(theta**2, axis=0)
        share = num / num.sum(axis=2, keepdims=True)
        rows = [
            (s, v, h + 1, float(share[h, i, j]))
            for j, s in enumerate(self.shocks)
            for i, v in enumerate(self.var_names)
            for h in range(periods)
        ]
        return pd.DataFrame(rows, columns=["shock", "response", "period", "fevd"])

    def summary(self) -> str:
        def show(t: pd.DataFrame) -> str:
            return cast(str, t.to_string(float_format=lambda v: f"{v:.4f}"))

        how = f"bootstrap, {self.reps} draws" if self.reps else "asymptotic"
        lines = [
            "Structural VECM",
            f"N obs: {self.n_obs}   Rank: {self.vec.rank}   Restrictions: "
            f"{self.n_restrictions}",
            "Impact matrix B",
            show(self.short_run),
            f"Standard errors ({how})",
            show(self.short_run_se),
            "Long-run matrix",
            show(self.long_run),
            "Standard errors",
            show(self.long_run_se),
        ]
        if self.overid is not None:
            o = self.overid
            lines.append(
                f"LR test of over-identification: chi2({o['df']:.0f}) = "
                f"{o['statistic']:.4f}, p = {o['pvalue']:.4f}"
            )
        return "\n".join(lines)


def _pattern(value: Any, k: int, name: str) -> np.ndarray:
    if value is None:
        return np.full((k, k), np.nan)
    arr = np.asarray(value, dtype=float)
    if arr.shape != (k, k):
        raise MethodIncompatibility(
            f"{_WHO}: {name} must be {k} x {k}, got shape {arr.shape}.",
            recovery_hint="np.nan marks a free element, 0 a restricted one.",
        )
    if np.any(arr[~np.isnan(arr)] != 0):
        raise MethodIncompatibility(
            f"{_WHO}: {name} may contain only 0 and nan.",
            recovery_hint="Zero restrictions identify the shocks; other values "
            "are not supported.",
        )
    return arr


def svec(
    vec_result: Any,
    *,
    short_run: Any = None,
    long_run: Any = None,
    shock_names: Optional[Sequence[str]] = None,
    reps: int = 0,
    seed: Optional[int] = None,
    alpha: float = 0.05,
    maxiter: int = 500,
) -> SVECResult:
    """Structural VECM: identify the shocks behind a fitted :func:`vec` by
    zeros in their impact and in their permanent effects (R ``vars::SVEC``).

    The reduced-form innovations are ``u_t = B e_t`` with ``e_t``
    uncorrelated of unit variance. The permanent effect of ``e_t`` on the
    levels is ``Xi B`` with ``Xi = b_o (a_o' (I - sum Gamma_j) b_o)^{-1}
    a_o'``, a matrix of rank ``K - r``: with ``r`` cointegrating relations at
    most ``r`` shocks are transitory. ``B`` maximises the Gaussian
    likelihood under the zeros.

    Parameters
    ----------
    vec_result : VECResult
        A fit of :func:`statspai.vec`.
    short_run, long_run : K x K array-like, optional
        ``0`` restricts an element of ``B`` or of ``Xi B``, ``np.nan`` leaves
        it free. Columns are shocks. A column of zeros in ``long_run`` makes
        a transitory shock and counts as ``K - r`` restrictions.
    shock_names : sequence of str, optional
        Default ``'shock1'``, ...
    reps : int, default 0
        Bootstrap replications for standard errors and for the bands of
        ``irf``. Residuals are resampled, the levels are simulated from the
        estimated VECM, and the VECM (the cointegrating relations included)
        and ``B`` are estimated again.
    seed : int, optional
    alpha : float, default 0.05
    maxiter : int, default 500
        Limit on the scoring iterations from each starting value.

    Returns
    -------
    SVECResult

    Raises
    ------
    IdentificationFailure
        When the restrictions do not identify ``B``.

    Notes
    -----
    ``K (K - 1) / 2`` independent restrictions just identify the shocks; more
    are tested by ``overid``, the likelihood ratio against ``Sigma``. The
    identification is also checked by the rank of the information matrix,
    because the count alone is not sufficient.

    The sign of a shock is not identified: the diagonal of ``B`` is made
    positive. The asymptotic standard errors take ``alpha``, ``beta`` and the
    short-run coefficients as known, so they understate the uncertainty; the
    bootstrap includes it. ``vars::SVEC`` gives bootstrap errors only.

    Examples
    --------
    Two series with one common trend: the second shock is transitory.

    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=400))
    >>> df = pd.DataFrame({"y": w + rng.normal(size=400), "x": w})
    >>> vecm = sp.vec(df, ["y", "x"], lags=1, rank=1)
    >>> nan = np.nan
    >>> fit = sp.svec(vecm, long_run=[[nan, 0], [nan, 0]])
    >>> fit.n_restrictions, fit.overid is None
    (1, True)
    >>> [round(float(v), 6) + 0.0 for v in fit.long_run["shock2"].abs()]
    [0.0, 0.0]

    References
    ----------
    [@lutkepohl2005new]
    """
    from ._vecm_result import VECResult
    from .ardl import _check_alpha

    _check_alpha(alpha, _WHO)
    if not isinstance(vec_result, VECResult):
        raise MethodIncompatibility(
            f"{_WHO}: a VECResult is needed, got {type(vec_result).__name__}.",
            recovery_hint="Fit the reduced form with sp.vec(data, lags=, rank=); "
            "for a stationary VAR use sp.svar.",
        )
    names = list(vec_result.var_names)
    k, r = len(names), int(vec_result.rank)
    m = System(
        vec_result.alpha.to_numpy(),
        vec_result.beta.loc[names].to_numpy(),
        [vec_result._B[r + j * k : r + (j + 1) * k].T for j in range(vec_result.lags)],
        vec_result.sigma_ml.to_numpy(),
        int(vec_result.n_obs),
    )
    SR, LR = _pattern(short_run, k, "short_run"), _pattern(long_run, k, "long_run")
    if shock_names is None:
        shocks = [f"shock{j + 1}" for j in range(k)]
    else:
        shocks = [str(v) for v in shock_names]
        if len(shocks) != k or len(set(shocks)) != k:
            raise MethodIncompatibility(
                f"{_WHO}: shock_names must be {k} different names.",
                recovery_hint="One name per column of B.",
            )
    Xi = long_run_matrix(m)
    N, independent = restrictions(SR, LR, Xi)
    n_res, needed = independent.shape[0], k * (k - 1) // 2
    if n_res < needed:
        raise IdentificationFailure(
            f"{_WHO}: {n_res} independent restrictions, {needed} are needed to "
            f"identify {k} shocks.",
            recovery_hint="A zero column of long_run counts as K - r = "
            f"{k - r} restrictions, however many zeros it has; add zeros to "
            "short_run or long_run.",
            diagnostics={"independent": n_res, "needed": needed},
        )
    transitory = int(np.sum((LR == 0).all(axis=0)))
    if transitory > r:
        raise MethodIncompatibility(
            f"{_WHO}: {transitory} transitory shocks (zero columns of long_run) "
            f"with cointegration rank {r}; at most {r} are possible.",
            recovery_hint="Free a column of long_run.",
        )
    out = identify(m, SR, LR, maxiter=maxiter)
    B = out["B"]
    info = N.T @ information(B, m.T) @ N
    size = np.sqrt(np.diag(info))
    if np.linalg.cond(info / np.outer(size, size)) > 1e12:
        raise IdentificationFailure(
            f"{_WHO}: the restrictions do not identify B (singular information) "
            "although there are enough of them.",
            recovery_hint="Two shocks are restricted in the same way; put the "
            "zeros in different positions.",
        )
    V = N @ np.linalg.inv(info) @ N.T
    if n_res > needed:
        stat = m.T * (
            2.0 * np.linalg.slogdet(B)[1]
            + float(np.trace(np.linalg.solve(B @ B.T, m.sigma)))
            - k
            - np.linalg.slogdet(m.sigma)[1]
        )
        df = n_res - needed
        overid: Optional[Dict[str, float]] = {
            "statistic": float(stat),
            "df": float(df),
            "pvalue": float(stats.chi2.sf(stat, df)),
        }
    else:
        overid = None
    link = np.kron(np.eye(k), Xi)
    SRse = np.sqrt(np.clip(np.diag(V), 0, None)).reshape(k, k).T
    LRse = np.sqrt(np.clip(np.diag(link @ V @ link.T), 0, None)).reshape(k, k).T
    draws: Optional[List[Any]] = None
    if reps:
        if isinstance(reps, bool) or int(reps) != reps or reps < 20:
            raise MethodIncompatibility(
                f"{_WHO}: reps must be an integer of at least 20, got {reps!r}.",
                recovery_hint="reps=500; 0 for asymptotic standard errors.",
            )
        draws = list(_bootstrap(vec_result, m, B, SR, LR, int(reps), seed, maxiter))
        SRse = np.std([b for _, b, _ in draws], axis=0, ddof=1)
        LRse = np.std([x @ b for _, b, x in draws], axis=0, ddof=1)
    fixed_sr, fixed_lr = SR == 0, LR == 0
    LRm = np.where(fixed_lr, 0.0, Xi @ B)
    ll = float(vec_result.log_likelihood)
    if overid is not None:
        ll -= overid["statistic"] / 2.0
    return SVECResult(
        vec=vec_result,
        system=m,
        B=np.where(fixed_sr, 0.0, B),
        Xi=Xi,
        LR=LRm,
        SRse=np.where(fixed_sr, 0.0, SRse),
        LRse=np.where(fixed_lr, 0.0, LRse),
        draws=draws,
        names=names,
        shocks=shocks,
        alpha=float(alpha),
        n_restrictions=n_res,
        overid=overid,
        reps=int(reps),
        loglik=ll,
    )


def _refit(levels: np.ndarray, D: np.ndarray, inside: np.ndarray, m: System) -> System:
    """Johansen estimate of the same VECM on other levels. ``D`` are the
    deterministic and exogenous columns of the equations, ``inside`` those
    of the relation."""
    k, r, p = m.sigma.shape[0], m.alpha.shape[1], len(m.gamma)
    dY = np.diff(levels, axis=0)
    Y, Z1 = dY[p:], np.hstack([levels[p:-1], inside])
    blocks = [dY[p - j : len(dY) - j] for j in range(1, p + 1)] + [D]
    Z = np.hstack(blocks)
    if Z.shape[1]:
        Q = np.linalg.qr(Z)[0]
        R0, R1 = Y - Q @ (Q.T @ Y), Z1 - Q @ (Q.T @ Z1)
    else:
        R0, R1 = Y, Z1
    q0, _ = np.linalg.qr(R0)
    q1, r1 = np.linalg.qr(R1)
    u, _, _ = np.linalg.svd(q1.T @ q0)
    beta = np.linalg.solve(r1, u[:, :r])
    X = np.hstack([Z1 @ beta, Z])
    coef = _lstsq(X, Y, rcond=None)[0]
    e = Y - X @ coef
    return System(
        coef[:r].T,
        beta[:k],
        [coef[r + j * k : r + (j + 1) * k].T for j in range(p)],
        e.T @ e / len(Y),
        len(Y),
    )


def _bootstrap(
    fit: Any,
    m: System,
    B: np.ndarray,
    SR: np.ndarray,
    LR: np.ndarray,
    reps: int,
    seed: Optional[int],
    maxiter: int,
) -> Iterator[Tuple[System, np.ndarray, np.ndarray]]:
    """Draws of ``(system, B, Xi)``."""
    if fit.constraints:
        raise MethodIncompatibility(
            f"{_WHO}: the bootstrap re-estimates the VECM without the "
            "constraints of this fit.",
            recovery_hint="Use reps=0, or fit sp.vec without constraints.",
        )
    k, r, p, T = m.sigma.shape[0], m.alpha.shape[1], len(m.gamma), m.T
    levels, X = fit._levels, fit._X
    D = X[:, r + k * p :]
    case = str(fit.trend)
    inside: np.ndarray = np.empty((T, 0))
    if case == "rc":
        inside = np.ones((T, 1))
    elif case == "rt":
        inside = np.arange(0.0, T)[:, None]
    # what the equations add to the stochastic part
    dY = np.diff(levels, axis=0)
    stochastic = levels[p:-1] @ m.beta @ m.alpha.T
    for j in range(1, p + 1):
        stochastic = stochastic + dY[p - j : len(dY) - j] @ m.gamma[j - 1].T
    drift = X @ fit._B - stochastic
    e = fit.residuals.to_numpy()
    e = e - e.mean(axis=0)
    rng = np.random.default_rng(seed)
    A1 = np.eye(k) + m.beta @ m.alpha.T  # transposed, row vectors
    G = [g.T for g in m.gamma]
    failed = 0
    for _ in range(reps):
        add = drift + e[rng.integers(0, T, T)]
        y = np.empty_like(levels)
        y[: p + 1] = levels[: p + 1]
        for t in range(T):
            now = p + 1 + t
            row = y[now - 1] @ A1 + add[t]
            for j in range(1, p + 1):
                row = row + (y[now - j] - y[now - j - 1]) @ G[j - 1]
            y[now] = row
        try:
            sys_b = _refit(y, D, inside, m)
            got = identify(sys_b, SR, LR, maxiter=maxiter, near=B)
        except (ConvergenceFailure, IdentificationFailure, np.linalg.LinAlgError):
            failed += 1
            continue
        Bb = got["B"]
        # a shock keeps the sign of the estimate it belongs to
        flip = np.where(np.sum(np.linalg.solve(m.sigma, Bb) * B, axis=0) < 0, -1.0, 1.0)
        yield sys_b, Bb * flip, got["Xi"]
    if failed > 0.1 * reps:
        raise ConvergenceFailure(
            f"{_WHO}: {failed} of {reps} bootstrap samples could not be " "estimated.",
            recovery_hint="The identification is weak; reconsider the "
            "restrictions or use reps=0.",
            diagnostics={"failed": failed},
        )
