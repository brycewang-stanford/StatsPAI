"""``sp.local_gp``: Gaussian process prediction from a small design chosen
around each prediction point."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ._frame import read_training
from ._model import PredictionModel, attach, common_fields

__all__ = ["local_gp", "LocalGPResult"]

_SHAPE = 1.5  # of the Gamma priors


@dataclass
class _Parameter:
    """Start, range and Gamma prior of a lengthscale or a nugget."""

    start: float
    low: float
    high: float
    rate: float
    estimate: bool


def _rate(high: float) -> float:
    from scipy.stats import gamma

    return float(gamma.ppf(0.95, _SHAPE) / high)


def _lengthscale_prior(X: np.ndarray, rng: np.random.Generator) -> _Parameter:
    from scipy.spatial.distance import pdist

    if len(X) > 1000:
        X = X[rng.choice(len(X), 1000, replace=False)]
    d2 = pdist(X, "sqeuclidean")
    d2 = d2[d2 > 0]
    if not len(d2):
        raise DataInsufficient("local_gp: all rows have the same predictors.")
    start, high = float(np.quantile(d2, 0.1)), float(d2.max())
    return _Parameter(start, float(d2.min()) / 2.0, high, _rate(high), True)


def _nugget_prior(z: np.ndarray) -> _Parameter:
    r2 = (z - z.mean()) ** 2
    low = float(np.sqrt(np.finfo(float).eps))
    high = max(float(r2.max()), 10 * low)
    start = min(max(float(np.quantile(r2, 0.025)), 1e-6), high)
    # laGP::garg puts 95 percent below the mean of r2, not below its maximum
    return _Parameter(start, low, high, _rate(max(float(r2.mean()), low)), True)


def _square_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return np.asarray(cdist(A, B, "sqeuclidean"))


def _greedy_design(
    X: np.ndarray, at: np.ndarray, start: int, end: int, d: float, g: float
) -> np.ndarray:
    """Positions in ``X`` (sorted by distance from ``at``) of the design that
    starts from the ``start`` nearest rows and adds, one at a time, the row
    that lowers the predictive variance at ``at`` the most."""
    n = len(X)
    k = np.exp(-_square_distance(X, at[None])[:, 0] / d)
    # With L L' = K of the design: row i of W is L^-1 K(design, every row),
    # u = L^-1 k(design, at). Adding a row appends one entry to each.
    W = np.zeros((end, n))
    left = np.full(n, 1.0 + g)  # predictive variance of each row
    gap = k.copy()  # covariance of each row with ``at``, given the design
    free = np.ones(n, dtype=bool)
    chosen = np.empty(end, dtype=int)
    for m in range(end):
        if m < start:
            c = m
        else:
            gain = np.where(free, gap**2 / np.maximum(left, 1e-300), -1.0)
            c = int(gain.argmax())
        root = np.sqrt(left[c])
        row = np.exp(-_square_distance(X, X[c][None])[:, 0] / d)
        row[c] += g
        row = (row - W[:m, c] @ W[:m]) / root
        W[m] = row
        gap = gap - row * (gap[c] / root)
        left = left - row**2
        free[c] = False
        chosen[m] = c
    return chosen


class _Local:
    """Posterior of the lengthscale and nugget of one design."""

    def __init__(self, X: np.ndarray, z: np.ndarray) -> None:
        self.D = _square_distance(X, X)
        self.z = z
        self.n = len(z)

    def solve(self, d: float, g: float) -> Tuple[Any, np.ndarray, float]:
        from scipy.linalg import cho_factor, cho_solve

        K = np.exp(-self.D / d)
        K[np.diag_indices(self.n)] += g
        factor = cho_factor(K, lower=True, check_finite=False)
        a = cho_solve(factor, self.z, check_finite=False)
        return factor, a, float(self.z @ a)

    def value(
        self, d: float, g: float, pd_: _Parameter, pg: _Parameter
    ) -> Tuple[float, np.ndarray]:
        """Log posterior and its derivatives in ``d`` and ``g``."""
        from scipy.linalg import cho_solve

        try:
            factor, a, phi = self.solve(d, g)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros(2)
        n = self.n
        out = -0.5 * n * np.log(0.5 * phi) - np.log(np.diag(factor[0])).sum()
        inverse = cho_solve(factor, np.eye(n), check_finite=False)
        slope = np.exp(-self.D / d) * self.D / d**2
        grad = np.array(
            [
                0.5 * n * (a @ slope @ a) / phi - 0.5 * (inverse * slope).sum(),
                0.5 * n * (a @ a) / phi - 0.5 * np.trace(inverse),
            ]
        )
        for i, (v, p) in enumerate(((d, pd_), (g, pg))):
            if p.estimate:
                out += (_SHAPE - 1) * np.log(v) - p.rate * v
                grad[i] += (_SHAPE - 1) / v - p.rate
        return float(out), grad

    def fit(self, pd_: _Parameter, pg: _Parameter) -> Tuple[float, float]:
        """Posterior mode over the parameters that are estimated."""
        from scipy.optimize import brentq, minimize

        if not pd_.estimate and not pg.estimate:
            return pd_.start, pg.start
        if pd_.estimate != pg.estimate:
            free = pd_ if pd_.estimate else pg
            i = 0 if pd_.estimate else 1

            def both(v: float) -> Tuple[float, float]:
                value, grad = (
                    self.value(v, pg.start, pd_, pg)
                    if i == 0
                    else self.value(pd_.start, v, pd_, pg)
                )
                return value, float(grad[i])

            grid = np.geomspace(free.low, free.high, 13)
            grid = np.unique(np.append(grid, free.start))
            values = np.array([both(v)[0] for v in grid])
            j = int(values.argmax())
            lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
            mid = float(grid[j])
            s = both(mid)[1]
            a, b = (mid, hi) if s > 0 else (lo, mid)
            sa, sb = both(a)[1], both(b)[1]
            if sa * sb < 0:
                mid = float(
                    brentq(lambda v: both(v)[1], a, b, xtol=1e-14 * b, rtol=1e-12)
                )
            elif j in (0, len(grid) - 1):
                mid = float(grid[j])
            return (mid, pg.start) if i == 0 else (pd_.start, mid)

        def loss(v: np.ndarray) -> Tuple[float, np.ndarray]:
            p = np.exp(v)
            value, grad = self.value(p[0], p[1], pd_, pg)
            if not np.isfinite(value):
                return 1e10, np.zeros(2)
            return -value, -grad * p

        box = [tuple(np.log([p.low, p.high])) for p in (pd_, pg)]
        best: Any = None
        for d0 in (pd_.start, np.sqrt(pd_.start * pd_.high)):
            for g0 in (pg.start, np.sqrt(pg.start * pg.high)):
                fit = minimize(
                    loss,
                    np.log([d0, g0]),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=box,
                    options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 500},
                )
                if best is None or fit.fun < best.fun:
                    best = fit
        return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


@dataclass(repr=False)
class LocalGPResult(PredictionModel):
    """Model returned by :func:`statspai.local_gp`.

    Attributes
    ----------
    start, end : int
        Rows the local design starts from, and its final size.
    design : str
        Rule that adds rows.
    lengthscale, nugget : dict
        Starting value, range, and rate of the Gamma prior of each.
    scale : pandas.DataFrame
        Shift and divisor of each predictor.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> d = pd.DataFrame({"a": np.linspace(0, 6, 200)})
    >>> d["y"] = np.sin(d.a)
    >>> fit = sp.local_gp(d, "y", ["a"], end=20)
    >>> bool(abs(fit.predict(pd.DataFrame({"a": [1.0]}))[0] - np.sin(1)) < 1e-2)
    True
    """

    _citation_keys = ("gramacy2015local",)
    _function = "local_gp"

    start: int = 6
    end: int = 50
    design: str = "alc"
    lengthscale: Dict[str, Any] = field(default_factory=dict)
    nugget: Dict[str, Any] = field(default_factory=dict)
    scale: pd.DataFrame = field(default_factory=pd.DataFrame)
    _X: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), repr=False)
    _z: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    _mean: float = 0.0
    _close: int = 0
    _priors: Any = None

    def _one(self, at: np.ndarray) -> Tuple[List[float], np.ndarray]:
        from scipy.linalg import cho_solve

        pd_, pg = self._priors
        d2 = _square_distance(self._X, at[None])[:, 0]
        near = np.argsort(d2, kind="stable")[: self._close]
        if self.design == "nn":
            rows = near[: self.end]
        else:
            pick = _greedy_design(
                self._X[near], at, self.start, self.end, pd_.start, pg.start
            )
            rows = near[pick]
        local = _Local(self._X[rows], self._z[rows])
        d, g = local.fit(pd_, pg)
        try:
            factor, a, phi = local.solve(d, g)
        except np.linalg.LinAlgError as exc:
            raise NumericalInstability(
                "local_gp: the covariance matrix of a local design is singular.",
                recovery_hint="Use a larger nugget, e.g. nugget=1e-4.",
            ) from exc
        k = np.exp(-d2[rows] / d)
        quad = float(k @ cho_solve(factor, k, check_finite=False))
        s2 = phi * max(1.0 + g - quad, 0.0) / local.n
        return [float(k @ a), s2, d, g], rows

    def _table(self, frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        assert self._predictors is not None
        M = self._predictors.dummies(frame)[0]
        Z = (M - self.scale["shift"].to_numpy()) / self.scale["divisor"].to_numpy()
        hits = [self._one(row) for row in Z]
        if not hits:
            return np.empty((0, 4)), np.empty((0, self.end), dtype=int)
        return np.array([h[0] for h in hits]), np.array([h[1] for h in hits])

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._mean + self._table(frame)[0][:, 0])

    @accepts_frames
    def predict_table(self, data: Any, level: float = 0.95) -> pd.DataFrame:
        """One row per row of ``data``: ``prediction``, the ``scale`` (squared)
        and ``df`` of its Student t distribution, the standard deviation
        ``sd``, the bounds ``lower`` and ``upper`` of the interval for a new
        outcome, and the local ``lengthscale`` and ``nugget``."""
        from scipy.stats import t as student

        if not 0 < level < 1:
            raise MethodIncompatibility("local_gp: level must lie between 0 and 1.")
        frame, missing = self._complete(data)
        out = self._table(frame)[0]
        full = np.full((len(data), 4), np.nan)
        full[~missing] = out
        mean, s2 = self._mean + full[:, 0], full[:, 1]
        half = student.ppf(0.5 + level / 2, self.end) * np.sqrt(s2)
        return pd.DataFrame(
            {
                "prediction": mean,
                "sd": np.sqrt(s2 * self.end / (self.end - 2)),
                "lower": mean - half,
                "upper": mean + half,
                "scale": s2,
                "df": self.end,
                "lengthscale": full[:, 2],
                "nugget": full[:, 3],
            },
            index=data.index,
        )

    @accepts_frames
    def local_design(self, data: Any) -> np.ndarray:
        """Positions, among the rows used in the fit, of the design of each
        row of ``data``, in the order in which they were added."""
        return self._table(self._complete(data)[0])[1]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Start, range and prior of the two parameters."""
        return pd.DataFrame(
            {"lengthscale": self.lengthscale, "nugget": self.nugget}
        ).T.rename_axis("parameter")

    def summary(self) -> str:
        lines = self._head("Local approximate Gaussian process")
        rule = "nearest rows" if self.design == "nn" else "variance reduction"
        lines.append(f"Local design      : {self.end} rows, {rule}")
        for name, p in (("Lengthscale", self.lengthscale), ("Nugget", self.nugget)):
            how = "estimated at each point" if p["estimated"] else "fixed"
            lines.append(f"{name:<18}: {p['start']:.4g} ({how})")
        return "\n".join(lines)


def _parameter(
    value: Any, prior: _Parameter, name: str, default_estimate: bool
) -> _Parameter:
    if value is None or (isinstance(value, str) and value == "estimate"):
        prior.estimate = default_estimate or value is not None
        return prior
    if isinstance(value, str) or not np.isfinite(value) or not value > 0:
        raise MethodIncompatibility(
            f"local_gp: {name} must be 'estimate' or a positive number, got {value!r}."
        )
    return _Parameter(float(value), prior.low, prior.high, prior.rate, False)


def local_gp(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    design: str = "alc",
    start: int = 6,
    end: int = 50,
    close: Optional[int] = None,
    lengthscale: Union[str, float] = "estimate",
    nugget: Union[str, float] = 1e-4,
    scale: bool = True,
    demean: bool = True,
    seed: Optional[int] = 0,
) -> LocalGPResult:
    """Local approximate Gaussian process regression for large samples.

    A Gaussian process on ``n`` rows takes ``n**3`` operations. Here each
    prediction uses its own design of ``end`` rows, chosen for what they say
    about that point, and its own lengthscale, so that the cost per
    prediction does not grow with ``n`` cubed and the surface may be smooth
    in one region and rough in another [@gramacy2015local]. R equivalents:
    ``laGP::laGP`` and ``laGP::aGP``. For a few hundred rows
    :func:`statspai.gp_regress` fits the full process.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Numeric outcome.
    x : sequence of str
        Predictors. A category enters as one indicator per level.
    formula : str, optional
        ``'y ~ a + b'`` in place of ``y`` and ``x``.
    design : {'alc', 'nn'}, default 'alc'
        ``'alc'`` (active learning Cohn) starts from the ``start`` nearest
        rows and then adds, one at a time, the row that lowers the
        predictive variance at the point the most. ``'nn'`` takes the
        nearest rows; faster, and usually less accurate at equal ``end``.
    start, end : int, default 6 and 50
        First and final size of the design.
    close : int, optional
        Nearest rows the search looks at; by default ``1000 + end``.
    lengthscale : 'estimate' or float, default 'estimate'
        ``d`` in the correlation ``exp(-distance**2 / d)``. Estimated at
        each point by its posterior mode under a Gamma prior; a number is
        used as it is.
    nugget : 'estimate' or float, default 1e-4
        Noise variance over the variance of the process. The default is
        meant for the output of a computer model, which has no noise. **For
        survey or experimental data pass** ``'estimate'``.
    scale : bool, default True
        Put every predictor on the unit interval first, and read the prior
        of an estimated nugget from the outcome in standard deviations.
        There is one lengthscale for all predictors, so their units matter,
        and the nugget is a ratio of variances, so the units of the outcome
        should not. The R functions do neither; ``False`` reproduces them.
    demean : bool, default True
        Subtract the mean of the outcome, since the process has mean zero.
        ``False`` reproduces the R functions.
    seed : int, optional
        Used only to draw the 1,000 rows that set the prior of the
        lengthscale in larger samples.

    Returns
    -------
    LocalGPResult
        ``predict(data)`` gives predictions and ``predict_table(data)``
        their uncertainty. The work is done there: the fit only prepares
        the data.

    Notes
    -----
    The prior of the variance is ``1 / variance``, so a prediction has a
    Student t distribution with ``end`` degrees of freedom. The prior of the
    lengthscale has shape 3/2 and puts 95 percent of its mass below the
    largest squared distance in the data; the search for the design uses the
    starting value, the tenth percentile of those distances. The prior of an
    estimated nugget has 95 percent of its mass below the variance of the
    outcome, which is 1 with ``scale=True``. These are the values that
    ``laGP::darg`` and ``garg`` return; the help page of ``garg`` names the
    largest squared deviation in place of the variance.

    The mode is the highest point on a grid over the whole range, refined
    until the derivative is zero, where ``laGP`` climbs from the starting
    value; the two differ only when the posterior has several modes.

    .. versionchanged:: 1.62.0
        With ``nugget='estimate'`` and ``scale=True`` the range, start and
        prior of the nugget no longer depend on the units of the outcome.
        Before, an outcome in the thousands was smoothed to its mean.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.uniform(size=(2000, 2)), columns=["a", "b"])
    >>> d["y"] = np.sin(6 * d.a) * np.cos(3 * d.b)
    >>> fit = sp.local_gp(d, "y", ["a", "b"], end=30)
    >>> new = pd.DataFrame({"a": [0.5], "b": [0.5]})
    >>> error = fit.predict(new)[0] - np.sin(3) * np.cos(1.5)
    >>> bool(abs(error) < 1e-3)
    True

    References
    ----------
    [@gramacy2015local]
    """
    if design not in ("alc", "nn"):
        raise MethodIncompatibility(
            f"local_gp: design must be 'alc' or 'nn', got {design!r}."
        )
    t = read_training(data, y, x, formula, "regression", None, "local_gp")
    start, end = int(start), int(end)
    if not 1 <= start < end:
        raise MethodIncompatibility("local_gp: start must be smaller than end.")
    if end < 4:
        raise MethodIncompatibility("local_gp: end must be at least 4.")
    if end > t.n:
        raise DataInsufficient(
            f"local_gp: a local design of {end} rows from {t.n} rows.",
            recovery_hint="Use a smaller end, or sp.gp_regress for a small sample.",
        )
    reach = min(1000 + end if close is None else int(close), t.n)
    if reach < end:
        raise MethodIncompatibility("local_gp: close must be at least end.")
    M, names, _ = t.predictors.dummies(t.frame)
    shift, divisor = np.zeros(M.shape[1]), np.ones(M.shape[1])
    if scale:
        shift, width = M.min(axis=0), np.ptp(M, axis=0)
        divisor = np.where(width > 0, width, 1.0)
    X = (M - shift) / divisor
    mean = float(t.y.mean()) if demean else 0.0
    z = t.y - mean
    if not np.ptp(z) > 1e-12 * max(float(np.abs(t.y).max()), 1e-300):
        raise DataInsufficient("local_gp: the outcome does not vary.")
    rng = np.random.default_rng(seed)
    pd_ = _parameter(lengthscale, _lengthscale_prior(X, rng), "lengthscale", True)
    # The nugget is a ratio of variances: its prior is read from the outcome
    # in standard deviations, so that the units of the outcome do not matter.
    unit = float(z.std()) if scale else 1.0
    pg = _parameter(nugget, _nugget_prior(z / unit), "nugget", True)

    def shown(p: _Parameter) -> Dict[str, Any]:
        return {
            "start": p.start,
            "min": p.low,
            "max": p.high,
            "prior_shape": _SHAPE if p.estimate else np.nan,
            "prior_rate": p.rate if p.estimate else np.nan,
            "estimated": p.estimate,
        }

    result = LocalGPResult(
        **common_fields(t),
        start=start,
        end=end,
        design=design,
        lengthscale=shown(pd_),
        nugget=shown(pg),
        scale=pd.DataFrame({"shift": shift, "divisor": divisor}, index=names),
        model_info={"close": reach, "rows_dropped": int(len(t.keep) - t.n)},
        _X=X,
        _z=z,
        _mean=mean,
        _close=reach,
        _priors=(pd_, pg),
    )
    return attach(result, t, data, "local_gp", end=end, design=design)
