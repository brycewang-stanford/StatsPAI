"""Autoregressive conditional multinomial model (Russell and Engle 2005).

A series of states ``1..K``. The log odds against a base state follow
``eta_t = c + G z_t + sum_i A_i (d_{t-i} - pi_{t-i}) + sum_j B_j
eta_{t-j}`` with ``d_t`` the state's indicators and ``pi_t`` their
probabilities. With two states this is the binomial GLARMA model with
identity residuals, which is how it was checked against R ``glarma``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _count_ts_core as core
from ._forecast_common import future_index, require_time_order
from ._nlts_common import CoefMixin, check_choice, check_int

__all__ = ["multinomial_acm", "MultinomialACMResult"]


def _loop(
    s: np.ndarray,
    drive: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    start: np.ndarray,
) -> np.ndarray:
    """``eta`` (n, m). ``s`` holds the state, ``m`` for the base. Before
    the sample ``eta = start`` and the errors are zero."""
    n, m = drive.shape
    eta = np.zeros((n, m))
    e = np.zeros((n, m))
    for t in range(n):
        top = 0.0
        for a in range(m):
            v = drive[t, a]
            for i in range(A.shape[0]):
                if t - 1 - i >= 0:
                    for b in range(m):
                        v += A[i, a, b] * e[t - 1 - i, b]
            for j in range(B.shape[0]):
                for b in range(m):
                    old = eta[t - 1 - j, b] if t - 1 - j >= 0 else start[b]
                    v += B[j, a, b] * old
            eta[t, a] = v
            if v > top:
                top = v
        if not top < 1e8:
            eta[t:] = np.nan
            return eta
        tot = np.exp(-top)
        for a in range(m):
            e[t, a] = np.exp(eta[t, a] - top)
            tot += e[t, a]
        for a in range(m):
            e[t, a] = (1.0 if s[t] == a else 0.0) - e[t, a] / tot
    return eta


_COMPILED: Dict[str, Callable[..., np.ndarray]] = {}


def _kernel() -> Callable[..., np.ndarray]:
    if "f" not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED["f"] = njit(cache=True)(_loop)
        except ImportError:  # pragma: no cover - numba is a dependency
            _COMPILED["f"] = _loop
    return _COMPILED["f"]


def _log_probabilities(eta: np.ndarray) -> np.ndarray:
    """Log probabilities (n, m + 1), the base state last."""
    full = np.column_stack([eta, np.zeros(eta.shape[0])])
    top = full.max(axis=1, keepdims=True)
    return np.asarray(
        full - top - np.log(np.exp(full - top).sum(axis=1, keepdims=True))
    )


@dataclass
class MultinomialACMResult(CoefMixin):
    """Fitted model returned by :func:`multinomial_acm`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``<state>:_cons``, ``<state>:<regressor>``,
        ``<state>:L<i>.e[<state>]`` (``A``) and
        ``<state>:L<j>.eta[<state>]`` (``B``).
    vcov : pandas.DataFrame
    states : list
        In sorted order, the base included.
    base
        The state the log odds refer to.
    A, B : list of pandas.DataFrame
        One matrix for each lag.
    root : float
        Largest modulus of the roots of the ``B`` recursion; below one for
        a stable model.
    log_likelihood, aic, bic : float
    probabilities : pandas.DataFrame
        Probability of every state given the past.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> s = np.random.default_rng(0).choice([-1, 0, 1], size=300)
    >>> fit = sp.multinomial_acm(s, order=(1, 0), base=0)
    >>> isinstance(fit, sp.MultinomialACMResult), fit.states
    (True, [-1, 0, 1])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    states: List[Any]
    base: Any
    order: Tuple[int, int]
    A: List[pd.DataFrame]
    B: List[pd.DataFrame]
    root: float
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int
    vce: str
    converged: bool
    probabilities: pd.DataFrame = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("russell2005discrete",)

    def forecast(
        self,
        horizon: int = 1,
        *,
        exog: Any = None,
        n_paths: int = 5000,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Probability of every state in the coming periods.

        Exact for the first period; later ones average over ``n_paths``
        simulated histories. ``exog`` holds the future regressors, one row
        per period.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        st = self._state
        k, m = len(st["names"]), len(self.states) - 1
        Z = np.ones((horizon, 1))
        if k:
            if isinstance(exog, pd.DataFrame) and set(st["names"]) <= set(exog.columns):
                exog = exog[st["names"]]
            X = (
                np.empty((0, k))
                if exog is None
                else np.asarray(exog, dtype=float).reshape(-1, k)
            )
            if X.shape[0] < horizon or not np.all(np.isfinite(X[:horizon])):
                raise MethodIncompatibility(
                    f"forecast: exog must give {horizon} finite row(s) of "
                    f"{st['names']}.",
                    recovery_hint="One row per period of the horizon.",
                )
            Z = np.column_stack([Z, X[:horizon]])
        drive = Z @ st["C"].T
        p, q = self.order
        L = max(p, q, 1)
        eta = np.empty((n_paths, L + horizon, m))
        e = np.zeros((n_paths, L + horizon, m))
        eta[:, :L], e[:, :L] = st["eta_tail"], st["e_tail"]
        rng = np.random.default_rng(seed)
        out = np.empty((horizon, m + 1))
        for h in range(horizon):
            t = L + h
            eta[:, t] = drive[h]
            for i in range(p):
                eta[:, t] += e[:, t - 1 - i] @ st["A"][i].T
            for j in range(q):
                eta[:, t] += eta[:, t - 1 - j] @ st["B"][j].T
            P = np.exp(_log_probabilities(eta[:, t]))
            out[h] = P.mean(axis=0)
            u = rng.random(n_paths)[:, None]
            s = np.minimum((np.cumsum(P, axis=1) < u).sum(axis=1), m)
            e[:, t] = np.eye(m + 1)[s][:, :m] - P[:, :m]
        others = [v for v in self.states if v != self.base] + [self.base]
        index = future_index(st["index"], st["n"], horizon)
        return pd.DataFrame(out, columns=others, index=index)[self.states]

    def summary(self) -> str:
        """Fit and the coefficients of every state against the base."""
        lines = [
            f"Autoregressive conditional multinomial model {self.order}, "
            f"{len(self.states)} states, base {self.base}",
            f"n = {self.n_obs}, log-likelihood {self.log_likelihood:.4f}, "
            f"AIC {self.aic:.4f}, BIC {self.bic:.4f}, root {self.root:.4f}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"MultinomialACMResult(order={self.order}, states={self.states}, "
            f"log_likelihood={self.log_likelihood:.6g}, n_obs={self.n_obs})"
        )


@records_call("multinomial_acm")
def multinomial_acm(
    y: Any,
    order: Tuple[int, int] = (1, 1),
    exog: Any = None,
    *,
    data: Optional[pd.DataFrame] = None,
    base: Any = None,
    memory: str = "full",
    vce: str = "oim",
) -> MultinomialACMResult:
    """Autoregressive conditional multinomial model for a series of states.

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The state in each period (numbers or labels) in time order, or a
        column name with ``data=``; for example the sign of a price
        change.
    order : tuple of int, default (1, 1)
        ``(p, q)``: lagged errors ``d - pi`` and lagged log odds. ``(0,
        0)`` is the multinomial logit.
    exog : array-like or list of str, optional
        Regressors without the constant.
    data : pandas.DataFrame, optional
    base : optional
        State the log odds refer to; default the most frequent one.
    memory : {'full', 'diagonal'}, default 'full'
        Whether ``B`` lets the log odds of one state depend on those of
        the others.
    vce : {'oim', 'opg', 'robust'}, default 'oim'

    Returns
    -------
    MultinomialACMResult

    Raises
    ------
    MethodIncompatibility
        Fewer than two states, missing values or unknown options.
    DataInsufficient
        Too few observations for the number of coefficients.

    Notes
    -----
    Before the sample the errors are zero and the log odds are at the
    level they settle to, ``(I - sum B)^-1 (c + G mean(z))``. The
    regressors enter the recursion, so with ``q > 0`` their effect dies
    out with ``B``. The number of coefficients grows with the square of
    the number of states.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> s, eta, e = np.zeros(1500), 0.0, 0.0
    >>> for t in range(1500):
    ...     eta = 0.1 + 0.8 * e + 0.7 * eta
    ...     p = 1 / (1 + np.exp(-eta))
    ...     s[t] = rng.random() < p
    ...     e = s[t] - p
    >>> fit = sp.multinomial_acm(s, base=0)
    >>> bool(abs(fit.B[0].iloc[0, 0] - 0.7) < 0.15)
    True

    References
    ----------
    [@russell2005discrete]
    """
    fn = "multinomial_acm"
    check_choice(memory, "memory", fn, ("full", "diagonal"))
    check_choice(vce, "vce", fn, ("oim", "opg", "robust"))
    try:
        p, q = order
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            f"multinomial_acm: order={order!r} must be a pair (p, q).",
            recovery_hint="order=(1, 1) is the usual choice.",
        ) from None
    p, q = check_int(p, "order", fn), check_int(q, "order", fn)
    if isinstance(y, str):
        if data is None or y not in data.columns:
            raise MethodIncompatibility(
                f"multinomial_acm: y={y!r} is not a column of data.",
                recovery_hint="Pass data= with that column.",
            )
        y = data[y]
    series = y if isinstance(y, pd.Series) else pd.Series(np.asarray(y).ravel())
    require_time_order(series.index, fn=fn)
    if series.isna().any():
        raise MethodIncompatibility(
            f"multinomial_acm: y has {int(series.isna().sum())} missing value(s).",
            recovery_hint="Use the longest complete stretch.",
        )
    counts = series.value_counts()
    states = sorted(counts.index.tolist())
    if len(states) < 2 or len(states) > 12:
        raise MethodIncompatibility(
            f"multinomial_acm: y has {len(states)} different states; between 2 "
            "and 12 are expected.",
            recovery_hint="Group the values into a few states first.",
        )
    if base is None:
        base = counts.index[0]
    if base not in states:
        raise MethodIncompatibility(
            f"multinomial_acm: base={base!r} is not one of the states {states}.",
            recovery_hint="Choose one of the observed states.",
        )
    others = [v for v in states if v != base]
    m, n = len(others), series.size
    code = series.map({**{v: i for i, v in enumerate(others)}, base: m})
    s = code.to_numpy(dtype=np.int64)
    X, names = core.read_exog(exog, data, series.index, n, fn)
    Z = np.column_stack([np.ones(n), X])
    core.check_rank(Z, ["_cons"] + names, fn)
    k = Z.shape[1]
    per_b = m * m if memory == "full" else m
    size = m * k + p * m * m + q * per_b
    if n <= size + max(p, q) + 2:
        raise DataInsufficient(
            f"multinomial_acm: {n} observations for {size} coefficients.",
            recovery_hint="Use fewer states or lags, or memory='diagonal'.",
        )
    loop = _kernel()
    zbar = Z.mean(axis=0)
    at_row = np.arange(n)

    def unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        C = theta[: m * k].reshape(m, k)
        A = theta[m * k : m * k + p * m * m].reshape(p, m, m)
        rest = theta[m * k + p * m * m :]
        if memory == "full":
            return C, A, rest.reshape(q, m, m)
        B = np.zeros((q, m, m))
        for j in range(q):
            np.fill_diagonal(B[j], rest[j * m : (j + 1) * m])
        return C, A, B

    def log_odds(theta: np.ndarray) -> np.ndarray:
        C, A, B = unpack(theta)
        M = np.eye(m) - B.sum(axis=0)
        try:
            start = np.linalg.solve(M, C @ zbar)
        except np.linalg.LinAlgError:
            return np.full((n, m), np.nan)
        return np.asarray(loop(s, Z @ C.T, A, B, start))

    def terms(theta: np.ndarray) -> np.ndarray:
        return np.asarray(_log_probabilities(log_odds(theta))[at_row, s])

    free = (-np.inf, np.inf)
    share = np.bincount(s, minlength=m + 1) / n
    C0 = np.zeros((m, k))
    C0[:, 0] = np.log(share[:m] / share[m])
    sz = np.concatenate([[1.0], 1.0 / X.std(axis=0) if k > 1 else []])
    scale = np.concatenate([np.tile(sz, m), np.ones(size - m * k)])
    starts = []
    for a, b in ((0.0, 0.0), (0.3, 0.7), (0.3, 0.3)) if p + q else ((0.0, 0.0),):
        B0 = np.eye(m) * b / max(q, 1)
        rest = np.tile(B0.ravel() if memory == "full" else np.diag(B0), q)
        starts.append(
            np.concatenate(
                [
                    (C0 * (1.0 - (b if q else 0.0))).ravel(),
                    np.tile((np.eye(m) * a / max(p, 1)).ravel(), p),
                    rest,
                ]
            )
        )
    theta, ll, at = core.maximise(terms, starts, scale, [free] * size)
    g = core._gn.numeric_scores(terms, theta, scale).sum(axis=0) * scale
    ok = bool(np.all(np.isfinite(g)) and np.abs(g).max() < 1e-3 * n)
    C, A, B = unpack(theta)
    comp = np.zeros((max(q, 1) * m,) * 2)
    for j in range(q):
        comp[:m, j * m : (j + 1) * m] = B[j]
    comp[m:, :-m] += np.eye(comp.shape[0] - m)
    root = float(np.abs(np.linalg.eigvals(comp)).max())
    if not ok or root >= 1.0:
        warnings.warn(
            "multinomial_acm: "
            + (
                f"the recursion of the log odds is not stable (root {root:.3f})."
                if ok
                else "the likelihood was not maximised to the tolerance."
            ),
            ConvergenceWarning,
            stacklevel=3,
        )
    V = core.covariance(terms, theta, at, scale, vce, fn)
    labels = [f"{v}:{x}" for v in others for x in ["_cons"] + names]
    labels += [f"{v}:L{i + 1}.e[{u}]" for i in range(p) for v in others for u in others]
    for j in range(q):
        labels += [
            f"{v}:L{j + 1}.eta[{u}]"
            for v in others
            for u in (others if memory == "full" else [v])
        ]
    eta = log_odds(theta)
    P = np.exp(_log_probabilities(eta))
    e = np.eye(m + 1)[s][:, :m] - P[:, :m]
    L = max(p, q, 1)
    return MultinomialACMResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        states=states,
        base=base,
        order=(p, q),
        A=[pd.DataFrame(v, index=others, columns=others) for v in A],
        B=[pd.DataFrame(v, index=others, columns=others) for v in B],
        root=root,
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * size),
        bic=float(-2.0 * ll + np.log(n) * size),
        n_obs=n,
        vce=vce,
        converged=ok,
        probabilities=pd.DataFrame(P, index=series.index, columns=others + [base])[
            states
        ],
        _state={
            "names": names,
            "C": C,
            "A": A,
            "B": B,
            "eta_tail": eta[-L:],
            "e_tail": e[-L:],
            "n": n,
            "index": (
                None if isinstance(series.index, pd.RangeIndex) else series.index
            ),
        },
    )
