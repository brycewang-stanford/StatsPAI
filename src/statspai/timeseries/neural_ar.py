"""Neural-network autoregression: one hidden layer of logistic units.

``y_t = b0 + sum_j b_j L(a_j0 + a_j' x_t) (+ c' x_t) + e_t`` with ``x_t``
lags of ``y``, fitted by (penalised) least squares from several seeded
random starts. Checked against R ``nnet`` (and ``tsDyn::nnetTs``, which
calls it), run as a black box.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._forecast_common import (
    Levels,
    forecast_frame,
    future_index,
    normalise_levels,
    path_quantiles,
    read_series,
)
from ._nlts_common import check_choice, check_int

__all__ = ["nnar", "NNARResult"]


def _unpack(
    w: np.ndarray, p: int, size: int, skip: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(hidden (size, 1+p), output (1+size,), direct (p,))``."""
    h = size * (p + 1)
    direct = w[h + size + 1 :] if skip else np.zeros(p)
    return w[:h].reshape(size, p + 1), w[h : h + size + 1], direct


def _predict(w: np.ndarray, X: np.ndarray, size: int, skip: bool) -> np.ndarray:
    """Output for the rows of ``X`` (lags, without the constant)."""
    H, o, c = _unpack(w, X.shape[1], size, skip)
    act = expit(H[:, 0] + X @ H[:, 1:].T)
    return np.asarray(o[0] + act @ o[1:] + X @ c)


def _objective(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, size: int, skip: bool, decay: float
) -> Tuple[float, np.ndarray]:
    """Penalised sum of squares and its gradient."""
    H, o, c = _unpack(w, X.shape[1], size, skip)
    act = expit(H[:, 0] + X @ H[:, 1:].T)
    r = o[0] + act @ o[1:] + X @ c - y
    back = (r[:, None] * act * (1.0 - act)) * o[1:]
    X1 = np.column_stack([np.ones(y.size), X])
    parts = [(back.T @ X1).ravel(), [r.sum()], act.T @ r]
    if skip:
        parts.append(X.T @ r)
    grad = 2.0 * np.concatenate(parts) + 2.0 * decay * w
    return float(r @ r + decay * (w @ w)), grad


@dataclass
class NNARResult(ResultProtocolMixin):
    """Fitted neural-network autoregression returned by :func:`nnar`.

    Attributes
    ----------
    weights : pandas.DataFrame
        One column per network kept; rows ``b->h1``, ``L1->h1`` ...,
        ``b->o``, ``h1->o`` ... and, with a direct linear part,
        ``L1->o`` .... They refer to the scaled series when ``scale`` was
        set.
    lags : list of int
    size : int
    objective : float
        Penalised sum of squares of the best network, in the units of the
        fit (scaled or not).
    objectives : pandas.Series
        The same for every start, in increasing order.
    ssr, sigma2, r2 : float
        In the units of the series; ``sigma2 = ssr / n_obs``.
    n_weights, n_obs : int
        Weights of one network; periods used.
    fitted, residuals : pandas.Series

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-1.0, 0.3], 0.0, n=200, seed=0)
    >>> fit = sp.nnar(y, lags=1, size=2, repeats=3)
    >>> isinstance(fit, sp.NNARResult), fit.n_weights
    (True, 7)
    """

    weights: pd.DataFrame
    lags: List[int]
    size: int
    skip: bool
    decay: float
    scale: bool
    combine: str
    repeats: int
    seed: Optional[int]
    objective: float
    objectives: pd.Series
    ssr: float
    sigma2: float
    r2: float
    n_weights: int
    n_obs: int
    fitted: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def _step(self, X: np.ndarray) -> np.ndarray:
        m, s = self._state["center"], self._state["spread"]
        W = self.weights.to_numpy(float)
        Xs = (X - m) / s
        out = [_predict(W[:, j], Xs, self.size, self.skip) for j in range(W.shape[1])]
        return np.asarray(m + s * np.mean(out, axis=0))

    def skeleton(self, n: int = 100, start: Optional[Sequence[float]] = None) -> Any:
        """The model iterated without errors for ``n`` periods, from
        ``start`` (oldest first) or from the end of the sample."""
        n = check_int(n, "n", "skeleton", 1)
        m = max(self.lags)
        init = self._state["y"][-m:]
        if start is not None:
            init = np.asarray(start, dtype=float).ravel()
            if init.size != m or not np.all(np.isfinite(init)):
                raise MethodIncompatibility(
                    f"skeleton: start must hold {m} finite value(s).",
                    recovery_hint="One value per lag, oldest first.",
                )
        return self._iterate(init, np.zeros((1, n)))[0]

    def _iterate(self, init: np.ndarray, shocks: np.ndarray) -> np.ndarray:
        m = init.size
        paths, steps = shocks.shape
        y = np.empty((paths, m + steps))
        y[:, :m] = init
        for t in range(m, m + steps):
            X = np.column_stack([y[:, t - j] for j in self.lags])
            y[:, t] = self._step(X) + shocks[:, t - m]
        return y[:, m:]

    def forecast(
        self,
        horizon: int = 10,
        level: Levels = (80, 95),
        *,
        n_paths: int = 2000,
        seed: Optional[int] = 0,
        errors: str = "resample",
    ) -> pd.DataFrame:
        """Forecasts and prediction intervals by simulation.

        Parameters
        ----------
        horizon : int, default 10
        level : float or tuple, default (80, 95)
        n_paths : int, default 2000
        seed : int, optional
        errors : {'resample', 'normal'}, default 'resample'
            Draws from the centred residuals, or normal draws with their
            variance.

        Returns
        -------
        pandas.DataFrame
            ``forecast`` (mean of the simulated futures), ``skeleton``
            (the model iterated without errors, what R's ``predict``
            gives) and the bounds. The weights are taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        check_choice(errors, "errors", "forecast", ("resample", "normal"))
        levels = normalise_levels(level)
        rng = np.random.default_rng(seed)
        e = self.residuals.to_numpy(float)
        if errors == "normal":
            shocks = rng.normal(0.0, np.sqrt(self.sigma2), (n_paths, horizon))
        else:
            shocks = rng.choice(e - e.mean(), (n_paths, horizon))
        y = self._state["y"]
        paths = self._iterate(y[-max(self.lags) :], shocks)
        out = forecast_frame(
            paths.mean(axis=0),
            levels,
            bounds=path_quantiles(paths, levels),
            index=future_index(self._state["index"], y.size, horizon),
        )
        out.insert(1, "skeleton", self.skeleton(horizon))
        return out

    def summary(self) -> str:
        """Size of the network, fit and the spread over the starts."""
        obj = self.objectives
        near = int(np.sum(obj <= obj.iloc[0] * (1.0 + 1e-4)))
        kept = "best start" if self.combine == "best" else "mean of all starts"
        return "\n".join(
            [
                f"Neural-network autoregression, lags {self.lags}, "
                f"{self.size} hidden units{' and a linear part' if self.skip else ''}",
                f"{self.n_weights} weights, n = {self.n_obs}, decay {self.decay:g}, "
                f"{kept} ({self.repeats}, seed {self.seed})",
                f"residual variance {self.sigma2:.6g}, R2 {self.r2:.4f}",
                f"objective {self.objective:.6g}; reached by {near} of "
                f"{self.repeats} starts, worst {obj.iloc[-1]:.6g}",
            ]
        )

    def __repr__(self) -> str:
        return (
            f"NNARResult(lags={self.lags}, size={self.size}, "
            f"sigma2={self.sigma2:.6g}, n_obs={self.n_obs})"
        )


@records_call("nnar")
def nnar(
    y: Any,
    lags: Union[int, Sequence[int]] = 1,
    size: int = 2,
    *,
    data: Optional[pd.DataFrame] = None,
    decay: float = 0.0,
    skip: bool = False,
    scale: bool = True,
    combine: str = "best",
    repeats: int = 20,
    seed: Optional[int] = 0,
    start: Optional[Sequence[float]] = None,
    max_iter: int = 2000,
) -> NNARResult:
    """Autoregression with one hidden layer of logistic units.

    =================================================  ====================
    Call                                               R
    =================================================  ====================
    ``sp.nnar(y, 3, 2, scale=False, decay=0.01)``      ``nnet(x, y, size=2,
                                                       linout=TRUE,
                                                       decay=0.01)``
    ``sp.nnar(y, 3, 2, skip=True)``                    ``skip=TRUE``
    ``sp.nnar(y, 3, 2, combine="mean")``               averages the starts
                                                       (``forecast::nnetar``)
    =================================================  ====================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    lags : int or list of int, default 1
        An int ``p`` for lags 1 to ``p``, or the lags themselves
        (``[1, 2, 12]``).
    size : int, default 2
        Hidden units.
    data : pandas.DataFrame, optional
    decay : float, default 0.0
        Penalty on the sum of squared weights, constants included.
    skip : bool, default False
        Also connect the lags directly to the output: a linear
        autoregression plus the hidden units.
    scale : bool, default True
        Fit to ``(y - mean) / sd``. The random starts and ``decay`` are
        meant for a series of that size.
    combine : {'best', 'mean'}, default 'best'
        Keep the network with the smallest objective, or average the
        predictions of all of them.
    repeats : int, default 20
        Random starts. The objective has local minima, so one start is
        rarely enough.
    seed : int, optional
        Seed of the starts; the same seed gives the same networks.
    start : sequence of float, optional
        One vector of starting weights, in the order of ``weights``, in
        place of the random starts.
    max_iter : int, default 2000
        Iterations of the optimiser for one start.

    Returns
    -------
    NNARResult
        ``weights``, ``fitted``, ``forecast()``, ``skeleton()``.

    Raises
    ------
    MethodIncompatibility
        Options that cannot be used.
    DataInsufficient
        Fewer observations than weights, or a constant series.

    Notes
    -----
    No standard errors are given: the weights are not identified (hidden
    units can be reordered and their signs flipped). Judge the model by
    forecasts outside the sample (``sp.tscv``), not by the fit in the
    sample, which always improves with ``size``.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-1.0, 0.3], 0.0, n=300, seed=1)
    >>> fit = sp.nnar(y, lags=1, size=2, repeats=5)
    >>> bool(fit.sigma2 < sp.nnar(y, lags=1, size=1, repeats=5).sigma2)
    True
    >>> len(fit.forecast(4))
    4
    """
    fn = "nnar"
    values, index, name = read_series(y, data, fn=fn)
    size = check_int(size, "size", fn, 1)
    repeats = check_int(repeats, "repeats", fn, 1)
    max_iter = check_int(max_iter, "max_iter", fn, 1)
    check_choice(combine, "combine", fn, ("best", "mean"))
    if not (np.isscalar(decay) and np.isfinite(decay) and decay >= 0):
        raise MethodIncompatibility(
            f"nnar: decay={decay!r} must be a number of at least 0.",
            recovery_hint="Values between 0.0001 and 0.1 are common.",
        )
    if np.isscalar(lags):
        lag_list = list(range(1, check_int(lags, "lags", fn, 1) + 1))
    else:
        given = list(lags)  # type: ignore[arg-type]
        lag_list = sorted({check_int(v, "lags", fn, 1) for v in given})
    if not lag_list:
        raise MethodIncompatibility(
            "nnar: lags is empty.", recovery_hint="Use lags=1 or a list of lags."
        )
    if np.ptp(values) == 0:
        raise DataInsufficient(
            "nnar: the series is constant.", recovery_hint="Check the column."
        )
    p, m = len(lag_list), max(lag_list)
    n_w = size * (p + 1) + size + 1 + (p if skip else 0)
    T = values.size - m
    if T <= n_w:
        raise DataInsufficient(
            f"nnar: {max(T, 0)} observations for {n_w} weights.",
            recovery_hint="Use fewer hidden units or lags.",
        )
    center = float(values.mean()) if scale else 0.0
    spread = float(values.std(ddof=1)) if scale else 1.0
    z = (values - center) / spread
    X = np.column_stack([z[m - j : z.size - j] for j in lag_list])
    target = z[m:]
    if start is not None:
        w0 = np.asarray(start, dtype=float).ravel()
        if w0.size != n_w or not np.all(np.isfinite(w0)):
            raise MethodIncompatibility(
                f"nnar: start must hold {n_w} finite weights.",
                recovery_hint="Use the order of NNARResult.weights.",
            )
        starts: List[np.ndarray] = [w0]
        repeats = 1
    else:
        rng = np.random.default_rng(seed)
        starts = [rng.uniform(-0.7, 0.7, n_w) for _ in range(repeats)]
    unit = float(target @ target)
    fits = []
    n_stuck = 0
    for w0 in starts:
        res = optimize.minimize(
            lambda w: tuple(
                v / unit for v in _objective(w, X, target, size, skip, float(decay))
            ),
            w0,
            jac=True,
            method="BFGS",
            options={"maxiter": max_iter, "gtol": 1e-9},
        )
        n_stuck += int(np.abs(res.jac).max() > 1e-5)
        fits.append((float(res.fun) * unit, np.asarray(res.x)))
    if n_stuck == len(starts) or (combine == "mean" and n_stuck):
        warnings.warn(
            f"nnar: {n_stuck} of {len(starts)} starts did not reach a minimum "
            f"in {max_iter} iterations. Use a larger max_iter or a positive "
            "decay, which keeps the weights finite.",
            ConvergenceWarning,
            stacklevel=3,
        )
    fits.sort(key=lambda f: f[0])
    kept = fits if combine == "mean" else fits[:1]
    tags = [f"L{j}" for j in lag_list]
    rows = [f"{a}->h{h}" for h in range(1, size + 1) for a in ["b"] + tags]
    rows += ["b->o"] + [f"h{h}->o" for h in range(1, size + 1)]
    rows += [f"{a}->o" for a in tags] if skip else []
    fit_z = np.mean([_predict(w, X, size, skip) for _, w in kept], axis=0)
    idx = index[m:] if index is not None else pd.RangeIndex(m, values.size)
    fitted = center + spread * fit_z
    e = values[m:] - fitted
    ssr = float(e @ e)
    return NNARResult(
        weights=pd.DataFrame(
            np.column_stack([w for _, w in kept]),
            index=rows,
            columns=[f"net{i + 1}" for i in range(len(kept))],
        ),
        lags=lag_list,
        size=size,
        skip=bool(skip),
        decay=float(decay),
        scale=bool(scale),
        combine=combine,
        repeats=repeats,
        seed=seed if start is None else None,
        objective=fits[0][0],
        objectives=pd.Series([f[0] for f in fits], name="objective"),
        ssr=ssr,
        sigma2=ssr / T,
        r2=1.0 - ssr / float(np.sum((values[m:] - values[m:].mean()) ** 2)),
        n_weights=int(n_w),
        n_obs=int(T),
        fitted=pd.Series(fitted, index=idx, name=name),
        residuals=pd.Series(e, index=idx, name=name),
        _state={"y": values, "index": index, "center": center, "spread": spread},
    )
