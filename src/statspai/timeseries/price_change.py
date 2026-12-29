"""Decomposition model of price changes in ticks.

A change is ``A * D * S``: whether the price moves (``A``), in which
direction (``D``) and by how many ticks (``S``). Activity and direction
are logits, the size a geometric distribution with its own logit for
rises and falls, each with lagged variables (Rydberg and Shephard 2003;
the form in Tsay's textbook). The likelihood is the product of the four
parts, so each is maximised on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, log_expit

from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from ._forecast_common import future_index, read_series
from ._nlts_common import CoefMixin, check_choice, check_int

__all__ = ["price_change_model", "PriceChangeResult"]

_PARTS = ("activity", "direction", "size_up", "size_down")
_TOKEN = re.compile(r"^L(\d+)\.(A|D|S|change)$")


def _logit_fit(
    X: np.ndarray, hits: np.ndarray, trials: np.ndarray, what: str
) -> Dict[str, Any]:
    """Binomial logit of ``hits`` in ``trials`` by Newton steps. One hit in
    ``S`` trials is the geometric distribution of ``S``."""
    n, k = X.shape
    share = float(hits.sum() / trials.sum())
    if n <= k:
        raise DataInsufficient(
            f"price_change_model: {n} observations for the {k} coefficients of "
            f"the {what} part.",
            recovery_hint="Use fewer regressors in that part or more data.",
        )
    if _matrix_rank(X) < k:
        raise IdentificationFailure(
            f"price_change_model: the regressors of the {what} part are collinear.",
            recovery_hint="Drop one; L1.S is constant when only D differs, "
            "and L1.A repeats it when all sizes are one.",
        )
    scale = np.sqrt(np.mean(X * X, axis=0))
    Z = X / scale
    b = _lstsq(
        Z, np.full(n, np.log(share / (1 - share)) if 0 < share < 1 else 0.0), rcond=None
    )[0]

    def loglik(b: np.ndarray) -> float:
        eta = Z @ b
        return float(np.sum(hits * log_expit(eta) + (trials - hits) * log_expit(-eta)))

    val = loglik(b)
    for _ in range(100):
        p = expit(Z @ b)
        g = Z.T @ (hits - trials * p)
        H = (Z * (trials * p * (1 - p))[:, None]).T @ Z
        if not np.all(np.isfinite(H)) or np.linalg.cond(H) > 1e13:
            break
        step = np.linalg.solve(H, g)
        t = 1.0
        while loglik(b + t * step) < val and t > 1e-10:
            t /= 2.0
        b = b + t * step
        val = loglik(b)
        if float(g @ step) < 1e-18 * max(n, 1):
            p = expit(Z @ b)
            H = (Z * (trials * p * (1 - p))[:, None]).T @ Z
            V = np.linalg.inv(H)
            u = Z * (hits - trials * p)[:, None]
            s = 1.0 / scale
            return {
                "b": b * s,
                "oim": V * np.outer(s, s),
                "robust": (V @ (u.T @ u) @ V) * np.outer(s, s),
                "loglik": val,
                "n": n,
            }
        if np.abs(Z @ b).max() > 35:
            break
    raise IdentificationFailure(
        f"price_change_model: the {what} part has no finite maximum: its "
        "regressors predict the outcome perfectly for some observations.",
        recovery_hint="Drop the regressor that separates the outcome.",
    )


@dataclass
class PriceChangeResult(CoefMixin):
    """Fitted decomposition returned by :func:`price_change_model`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``<part>:<regressor>`` for the parts ``activity``, ``direction``,
        ``size_up`` and ``size_down``.
    vcov : pandas.DataFrame
        Block diagonal: the parts have separate likelihoods.
    log_likelihood, aic, bic : float
    parts : pandas.DataFrame
        Log-likelihood and observations of each part.
    probabilities : pandas.DataFrame
        For every period: ``move`` (probability of a change), ``up``
        (of a rise given a change), ``lambda_up`` and ``lambda_down`` (the
        geometric parameters) and ``mean`` (expected change in ticks).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> ticks = rng.choice([-2, -1, 0, 1, 2], size=500, p=[.05, .15, .6, .15, .05])
    >>> fit = sp.price_change_model(ticks)
    >>> isinstance(fit, sp.PriceChangeResult), fit.n_obs
    (True, 499)
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    log_likelihood: float
    aic: float
    bic: float
    parts: pd.DataFrame
    tick: float
    vce: str
    n_obs: int
    probabilities: pd.DataFrame = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("rydberg2003dynamics",)

    def distribution(self, at: int = -1, max_ticks: int = 10) -> pd.Series:
        """Probability of every change from ``-max_ticks`` to ``max_ticks``
        in one period of the sample (``at``, a position; the last by
        default). The tails beyond are left out."""
        max_ticks = check_int(max_ticks, "max_ticks", "distribution", 1)
        row = self.probabilities.iloc[at]
        k = np.arange(-max_ticks, max_ticks + 1)
        return pd.Series(_pmf(k, row.to_numpy(float)[:4]), index=k, name="probability")

    def forecast(
        self,
        horizon: int = 1,
        *,
        max_ticks: int = 10,
        n_paths: int = 10000,
        seed: Optional[int] = 0,
        x_future: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Probabilities of a fall, no change and a rise, the expected
        change and the distribution in ticks.

        Parameters
        ----------
        horizon : int, default 1
            The first step is exact; later ones average over ``n_paths``
            simulated histories.
        max_ticks : int, default 10
            Range of the columns ``P(k)``.
        n_paths : int, default 10000
        seed : int, optional
        x_future : pandas.DataFrame, optional
            Future values of the columns of ``data`` used as regressors.

        Returns
        -------
        pandas.DataFrame
            Columns ``down``, ``none``, ``up``, ``mean`` (in ticks) and
            ``P(-max_ticks)`` to ``P(max_ticks)``.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        max_ticks = check_int(max_ticks, "max_ticks", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        outside = self._state["outside"]
        if outside and (
            x_future is None
            or len(x_future) < horizon
            or any(c not in x_future.columns for c in outside)
        ):
            raise MethodIncompatibility(
                f"forecast: x_future must hold {horizon} row(s) of {outside}.",
                recovery_hint="Pass the future regressors as a DataFrame.",
            )
        k = np.arange(-max_ticks, max_ticks + 1)
        m = self._state["max_lag"]
        c = self._state["ticks"]
        hist = np.tile(c[c.size - m :], (n_paths, 1)) if m else np.empty((n_paths, 0))
        rng = np.random.default_rng(seed)
        rows = []
        for h in range(horizon):
            q = []
            for part in _PARTS:
                cols = [np.ones(n_paths)]
                for tok in self._state["tokens"][part]:
                    hit = _TOKEN.match(tok)
                    if hit:
                        cols.append(_transform(hist[:, -int(hit[1])], hit[2]))
                    else:
                        assert x_future is not None
                        cols.append(np.full(n_paths, float(x_future[tok].iloc[h])))
                X = np.column_stack(cols)
                q.append(expit(X @ self._state["coefs"][part]))
            prob = np.column_stack(q)
            if h == 0:
                prob = prob[:1]
            dist = np.mean([_pmf(k, p) for p in np.unique(prob, axis=0)], axis=0)
            if len(prob) > 1:
                u, count = np.unique(prob, axis=0, return_counts=True)
                dist = count @ np.array([_pmf(k, p) for p in u]) / len(prob)
            move, up, lu, ld = prob.T
            rows.append(
                np.concatenate(
                    [
                        [
                            np.mean(move * (1 - up)),
                            np.mean(1 - move),
                            np.mean(move * up),
                            np.mean(_mean(prob)),
                        ],
                        dist,
                    ]
                )
            )
            full = np.broadcast_to(prob, (n_paths, 4))
            a = rng.random(n_paths) < full[:, 0]
            d = np.where(rng.random(n_paths) < full[:, 1], 1.0, -1.0)
            s = rng.geometric(np.where(d > 0, full[:, 2], full[:, 3]))
            hist = np.column_stack([hist, a * d * s])
        index = future_index(self._state["index"], c.size, horizon)
        cols_out = ["down", "none", "up", "mean"] + [f"P({v})" for v in k]
        return pd.DataFrame(rows, columns=cols_out, index=index)

    def summary(self) -> str:
        """Fit of the four parts and the coefficients."""
        lines = [
            "Decomposition of price changes: activity, direction, size",
            f"n = {self.n_obs}, log-likelihood {self.log_likelihood:.4f}, "
            f"AIC {self.aic:.4f}, BIC {self.bic:.4f}",
            self.parts.to_string(float_format=lambda v: f"{v:.4f}"),
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"PriceChangeResult(n_obs={self.n_obs}, "
            f"log_likelihood={self.log_likelihood:.6g})"
        )


def _pmf(k: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Probabilities of the changes ``k`` from ``(move, up, l_up, l_down)``."""
    move, up, lu, ld = (float(v) for v in p)
    s = np.abs(k).astype(float)
    rise = move * up * lu * (1.0 - lu) ** np.maximum(s - 1.0, 0.0)
    fall = move * (1.0 - up) * ld * (1.0 - ld) ** np.maximum(s - 1.0, 0.0)
    return np.asarray(np.where(k == 0, 1.0 - move, np.where(k > 0, rise, fall)))


def _mean(p: np.ndarray) -> np.ndarray:
    return np.asarray(p[:, 0] * (p[:, 1] / p[:, 2] - (1.0 - p[:, 1]) / p[:, 3]))


def _transform(c: np.ndarray, kind: str) -> np.ndarray:
    if kind == "A":
        return np.asarray((c != 0).astype(float))
    if kind == "D":
        return np.asarray(np.sign(c))
    return np.asarray(np.abs(c) if kind == "S" else c.astype(float))


def _tokens(spec: Any, name: str, data: Optional[pd.DataFrame]) -> List[str]:
    items = [spec] if isinstance(spec, str) else list(spec)
    for tok in items:
        hit = _TOKEN.match(str(tok))
        known = data is not None and tok in data.columns
        if not known and (hit is None or int(hit[1]) < 1):
            raise MethodIncompatibility(
                f"price_change_model: {name} has {tok!r}, which is neither a "
                "lag such as 'L1.A' nor a column of data.",
                recovery_hint="Use L<j>.A (moved), L<j>.D (sign), L<j>.S "
                "(size) or L<j>.change, or a column name.",
            )
    if len(set(items)) != len(items):
        raise MethodIncompatibility(
            f"price_change_model: {name} repeats a regressor.",
            recovery_hint="List every regressor once.",
        )
    return [str(t) for t in items]


@records_call("price_change_model")
def price_change_model(
    y: Any,
    *,
    data: Optional[pd.DataFrame] = None,
    activity: Sequence[str] = ("L1.A",),
    direction: Sequence[str] = ("L1.D",),
    size: Sequence[str] = ("L1.S",),
    size_down: Optional[Sequence[str]] = None,
    tick: float = 1.0,
    vce: str = "oim",
) -> PriceChangeResult:
    """Activity-direction-size model of price changes in ticks.

    ``P(move) = logit(x'b)``, ``P(up | move) = logit(z'g)`` and the size of
    a rise (a fall) is geometric on 1, 2, ... with ``P(S = s) = l (1 -
    l)^(s-1)``, ``l = logit(w't)`` and its own coefficients for rises and
    falls.

    Parameters
    ----------
    y : array-like, pandas.Series or str
        Price changes in time order, or a column name with ``data=``.
        Changes, not prices.
    data : pandas.DataFrame, optional
    activity : sequence of str, default ('L1.A',)
        Regressors of the probability of a change besides the constant.
        ``'L<j>.A'`` whether the price moved ``j`` periods ago, ``'L<j>.D'``
        its sign (-1, 0, 1), ``'L<j>.S'`` its size, ``'L<j>.change'`` the
        signed change, or a column of ``data``. An empty list leaves the
        constant.
    direction : sequence of str, default ('L1.D',)
        Regressors of the probability of a rise given a change.
    size : sequence of str, default ('L1.S',)
        Regressors of the size.
    size_down : sequence of str, optional
        Regressors of the size of falls; default those of ``size``.
    tick : float, default 1.0
        Size of a tick in the units of ``y``. ``y / tick`` must be whole
        numbers.
    vce : {'oim', 'robust'}, default 'oim'

    Returns
    -------
    PriceChangeResult
        ``probabilities``, ``distribution()``, ``forecast()``.

    Raises
    ------
    MethodIncompatibility
        Changes that are not whole ticks, unknown regressors.
    IdentificationFailure
        Regressors that are collinear or separate the outcome.
    DataInsufficient
        Too few changes for one of the parts.

    Notes
    -----
    A larger ``l`` means smaller moves: the mean size is ``1 / l``, so a
    negative coefficient of ``L1.S`` says that large moves follow large
    moves. ``size`` needs at least some moves of more than one tick.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> c = np.zeros(3000)
    >>> for t in range(1, 3000):  # the direction tends to reverse
    ...     up = 1 / (1 + np.exp(1.5 * np.sign(c[t - 1])))
    ...     move = rng.random() < 0.4
    ...     c[t] = move * (1 if rng.random() < up else -1) * rng.geometric(0.7)
    >>> fit = sp.price_change_model(c)
    >>> bool(fit.params["direction:L1.D"] < -1.2)
    True
    >>> fit.forecast(1)[["down", "none", "up"]].sum(axis=1).round(6).tolist()
    [1.0]

    References
    ----------
    [@rydberg2003dynamics]
    """
    fn = "price_change_model"
    check_choice(vce, "vce", fn, ("oim", "robust"))
    values, index, name = read_series(y, data, fn=fn)
    if not (np.isscalar(tick) and np.isfinite(tick) and tick > 0):
        raise MethodIncompatibility(
            f"{fn}: tick={tick!r} must be a positive number.",
            recovery_hint="tick=0.01 for prices quoted in cents.",
        )
    ratio = values / float(tick)
    ticks = np.round(ratio)
    if np.abs(ratio - ticks).max() > 1e-6 * max(1.0, float(np.abs(ticks).max())):
        raise MethodIncompatibility(
            f"{fn}: the changes are not whole multiples of tick={tick:g}.",
            recovery_hint="Pass price changes (not prices) and the tick size.",
        )
    tokens = {
        "activity": _tokens(activity, "activity", data),
        "direction": _tokens(direction, "direction", data),
        "size_up": _tokens(size, "size", data),
    }
    tokens["size_down"] = (
        tokens["size_up"]
        if size_down is None
        else _tokens(size_down, "size_down", data)
    )
    used = {t for v in tokens.values() for t in v}
    outside = sorted(
        t for t in used if not (_TOKEN.match(t) and (data is None or t not in data))
    )
    lags = [int(h[1]) for h in (_TOKEN.match(t) for t in used - set(outside)) if h]
    m = max(lags + [0])
    n = ticks.size
    if n - m < 5:
        raise DataInsufficient(
            f"{fn}: {n} changes are too few.", recovery_hint="Use a longer sample."
        )
    ext: Dict[str, np.ndarray] = {}
    if outside:
        assert data is not None
        rows = data.loc[index] if index is not None else data
        if index is None and len(data) != n:  # ends of y were trimmed
            lead = int(np.flatnonzero(np.isfinite(data[name].to_numpy(float)))[0])
            rows = data.iloc[lead : lead + n]
        for t in outside:
            col = rows[t].to_numpy(dtype=float)
            if not np.all(np.isfinite(col[m:])):
                raise MethodIncompatibility(
                    f"{fn}: the regressor {t!r} has missing values.",
                    recovery_hint="Fill or drop them first.",
                )
            ext[t] = col

    def design(part: str) -> np.ndarray:
        cols: List[np.ndarray] = [np.ones(n - m)]
        for t in tokens[part]:
            if t in ext:
                cols.append(ext[t][m:])
                continue
            hit = _TOKEN.match(t)
            assert hit is not None
            j = int(hit[1])
            cols.append(_transform(ticks[m - j : n - j], hit[2]))
        return np.column_stack(cols)

    c = ticks[m:]
    ones = np.ones(c.size)
    masks = {
        "activity": np.ones(c.size, bool),
        "direction": c != 0,
        "size_up": c > 0,
        "size_down": c < 0,
    }
    outcome = {
        "activity": ((c != 0).astype(float), ones),
        "direction": ((c > 0).astype(float), ones),
        "size_up": (ones, np.abs(c)),
        "size_down": (ones, np.abs(c)),
    }
    fits, prob, labels = {}, [], []
    for part in _PARTS:
        X, keep = design(part), masks[part]
        hits, trials = outcome[part]
        fits[part] = _logit_fit(X[keep], hits[keep], trials[keep], part)
        prob.append(expit(X @ fits[part]["b"]))
        labels += [f"{part}:{t}" for t in ["_cons"] + tokens[part]]
    theta = np.concatenate([fits[p]["b"] for p in _PARTS])
    V = np.zeros((theta.size, theta.size))
    at = 0
    for part in _PARTS:
        k = fits[part]["b"].size
        V[at : at + k, at : at + k] = fits[part][vce]
        at += k
    ll = float(sum(fits[p]["loglik"] for p in _PARTS))
    P = np.column_stack(prob)
    frame = pd.DataFrame(P, columns=["move", "up", "lambda_up", "lambda_down"])
    frame["mean"] = _mean(P)
    frame.index = index[m:] if index is not None else pd.RangeIndex(m, n)
    return PriceChangeResult(
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        log_likelihood=ll,
        aic=-2.0 * ll + 2.0 * theta.size,
        bic=-2.0 * ll + float(np.log(c.size)) * theta.size,
        parts=pd.DataFrame(
            {
                "log_likelihood": [fits[p]["loglik"] for p in _PARTS],
                "n_obs": [fits[p]["n"] for p in _PARTS],
            },
            index=list(_PARTS),
        ),
        tick=float(tick),
        vce=vce,
        n_obs=int(c.size),
        probabilities=frame,
        _state={
            "ticks": ticks,
            "index": index,
            "tokens": tokens,
            "coefs": {p: fits[p]["b"] for p in _PARTS},
            "outside": outside,
            "max_lag": m,
        },
    )
