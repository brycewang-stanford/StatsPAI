"""Intervals from bootstrap and simulation draws (``sp.inferences``).

The formulas are those of Davison and Hinkley (1997, ch. 5)
[@davison1997bootstrap], which R ``boot::boot.ci`` implements: the normal
interval corrected for bias, the basic and percentile intervals with
interpolation on the normal quantile scale (eq. 5.8), and the
bias-corrected and accelerated (BCa) interval. ``boot`` is a black-box
reference for them.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility

__all__ = [
    "INTERVALS",
    "acceleration_from_counts",
    "acceleration_from_jackknife",
    "cluster_members",
    "draw_rows",
    "interval",
    "order_interpolate",
    "replicate",
]

INTERVALS = ("perc", "norm", "basic", "bca")


def order_interpolate(sorted_draws: np.ndarray, level: float) -> float:
    """The ``level`` quantile of the draws, interpolated between order
    statistics on the normal scale; the extreme draw beyond them."""
    R = len(sorted_draws)
    rank = (R + 1) * level
    k = int(np.floor(rank + 1e-10))
    if k < 1:
        return float(sorted_draws[0])
    if k >= R:
        return float(sorted_draws[-1])
    if abs(rank - k) < 1e-10:
        return float(sorted_draws[k - 1])
    a, b = stats.norm.ppf([k / (R + 1), (k + 1) / (R + 1)])
    share = (stats.norm.ppf(level) - a) / (b - a)
    return float(sorted_draws[k - 1] + share * (sorted_draws[k] - sorted_draws[k - 1]))


def interval(
    estimate: float,
    draws: np.ndarray,
    conf_level: float,
    kind: str,
    acceleration: float = 0.0,
) -> Tuple[float, float]:
    """``(low, high)`` from the draws of one estimate (no NaN in them)."""
    tail = (1.0 - conf_level) / 2.0
    if kind == "norm":
        centre = 2.0 * estimate - float(np.mean(draws))
        half = float(stats.norm.ppf(1.0 - tail)) * float(np.std(draws, ddof=1))
        return centre - half, centre + half
    ordered = np.sort(draws)
    levels = [tail, 1.0 - tail]
    if kind == "bca":
        share = float(np.mean(draws < estimate))
        if not 0.0 < share < 1.0:
            return np.nan, np.nan
        z0 = float(stats.norm.ppf(share))
        z = z0 + stats.norm.ppf(levels)
        levels = list(stats.norm.cdf(z0 + z / (1.0 - acceleration * z)))
    low, high = (order_interpolate(ordered, p) for p in levels)
    if kind == "basic":
        return 2.0 * estimate - high, 2.0 * estimate - low
    return low, high


def _acceleration(influence: np.ndarray) -> np.ndarray:
    """``sum L^3 / (6 (sum L^2)^(3/2))`` per column; 0 where L is zero."""
    squares = np.sum(influence**2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.sum(influence**3, axis=0) / (6.0 * squares**1.5)
    return np.asarray(np.where(squares > 0, a, 0.0))


def acceleration_from_counts(draws: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Acceleration of each column of ``draws`` from the regression
    estimate of the influence values: the draws on the resampling
    proportions ``counts / n`` (``draws`` R x m, ``counts`` R x n, R > n).
    """
    n = counts.shape[1]
    share = counts[:, 1:] / n  # the proportions add to one: drop one
    X = np.column_stack([np.ones(len(share)), share])
    slope = _lstsq(X, draws, rcond=None)[0][1:]
    influence = np.vstack([np.zeros((1, draws.shape[1])), slope])
    return _acceleration(influence - influence.mean(axis=0))


def acceleration_from_jackknife(left_out: np.ndarray) -> np.ndarray:
    """Acceleration from the delete-one(-cluster) estimates (n x m)."""
    n = len(left_out)
    return _acceleration((n - 1) * (left_out.mean(axis=0) - left_out))


def draw_rows(
    n: int, members: Optional[List[np.ndarray]], rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One resample: the row positions, how often each unit was drawn, and
    the number of the draw each row came with (a cluster drawn twice is two
    clusters). ``members`` are the rows of each cluster."""
    if members is None:
        rows = rng.integers(0, n, n)
        return rows, np.bincount(rows, minlength=n), np.arange(n)
    G = len(members)
    drawn = rng.integers(0, G, G)
    rows = np.concatenate([members[g] for g in drawn])
    draw = np.repeat(np.arange(G), [len(members[g]) for g in drawn])
    return rows, np.bincount(drawn, minlength=G), draw


def cluster_members(groups: np.ndarray) -> List[np.ndarray]:
    """Row positions of each cluster, ``groups`` being codes ``0..G-1``."""
    order = np.argsort(groups, kind="stable")
    return np.split(order, np.cumsum(np.bincount(groups))[:-1])


class Replicates:
    """The estimates of ``R`` resamples and what went wrong in some."""

    def __init__(self, draws: np.ndarray, counts: np.ndarray) -> None:
        self.draws, self.counts = draws, counts
        self.errors: Dict[str, int] = {}
        self.warnings: Dict[str, int] = {}

    @property
    def failed(self) -> int:
        return int(sum(self.errors.values()))


def replicate(
    estimate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n: int,
    members: Optional[List[np.ndarray]],
    R: int,
    size: int,
    rng: np.random.Generator,
    keep_counts: bool,
) -> Replicates:
    """``estimate(rows, draw)`` on ``R`` resamples. A resample on which the fit
    fails is NaN and counted by the exception it raised."""
    import warnings

    units = n if members is None else len(members)
    draws = np.full((R, size), np.nan)
    counts = np.zeros((R, units if keep_counts else 0))
    out = Replicates(draws, counts)
    for r in range(R):
        rows, count, draw = draw_rows(n, members, rng)
        if keep_counts:
            counts[r] = count
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                draws[r] = estimate(rows, draw)
            except Exception as exc:  # noqa: BLE001 - counted and reported
                name = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
                out.errors[name] = out.errors.get(name, 0) + 1
        for category in {w.category.__name__ for w in caught}:
            out.warnings[category] = out.warnings.get(category, 0) + 1
    return out


def check_interval_kind(kind: Any, allowed: Tuple[str, ...], fn: str) -> str:
    """The canonical name of an interval type."""
    names = {
        "percentile": "perc",
        "perc": "perc",
        "wald": "norm",
        "normal": "norm",
        "norm": "norm",
        "basic": "basic",
        "bca": "bca",
    }
    key = names.get(str(kind).lower())
    if key is None or key not in allowed:
        raise MethodIncompatibility(
            f"{fn}: conf_type={kind!r} is not available here.",
            recovery_hint=f"Use one of {list(allowed)}.",
            diagnostics={"allowed": list(allowed)},
        )
    return key
