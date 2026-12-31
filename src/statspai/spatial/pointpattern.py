"""Point pattern analysis: centrography, quadrat counts, Ripley's functions.

Three entry points, for an unmarked planar point pattern given as an
``(n, 2)`` array of projected coordinates:

* :func:`centrography` -- mean centre, Manhattan and Euclidean medians,
  standard distance and the standard deviational ellipse;
* :func:`quadrat_test` -- chi-square test of complete spatial randomness
  (CSR) on counts in a rectangular grid;
* :func:`ripley` -- the G (nearest neighbour), F (empty space), K and L
  functions with a simulation envelope and pointwise pseudo p-values
  against CSR in the study window.

The conventions follow PySAL's ``pointpats`` (the package of Rey,
Arribas-Bel and Wolf's *Geographic Data Science with Python*, chapter 8):
the window is the bounding box of the points unless given, and no edge
correction is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .._deferred import stats
from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility

__all__ = [
    "centrography",
    "quadrat_test",
    "ripley",
    "CentrographyResult",
    "QuadratResult",
    "RipleyResult",
]

BBox = Tuple[float, float, float, float]


def _coords(coords: Any, caller: str, min_n: int = 2) -> np.ndarray:
    if isinstance(coords, pd.DataFrame):
        if coords.shape[1] != 2:
            raise MethodIncompatibility(
                f"{caller}: a DataFrame of coordinates needs exactly two "
                f"columns (x, y), got {coords.shape[1]}.",
                recovery_hint="Pass df[['x', 'y']].",
            )
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise MethodIncompatibility(
            f"{caller}: coordinates must be an (n, 2) array, got shape {xy.shape}.",
            recovery_hint="Stack the x and y columns: np.column_stack([x, y]).",
        )
    if not np.all(np.isfinite(xy)):
        raise MethodIncompatibility(
            f"{caller}: the coordinates contain a missing or infinite value.",
            recovery_hint="Drop the points without a location first.",
        )
    if xy.shape[0] < min_n:
        raise DataInsufficient(
            f"{caller}: needs at least {min_n} points, got {xy.shape[0]}.",
            recovery_hint="Use a larger point pattern.",
        )
    return xy


def _window(xy: np.ndarray, bbox: Optional[Sequence[float]], caller: str) -> BBox:
    if bbox is None:
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    else:
        vals = [float(v) for v in bbox]
        if len(vals) != 4:
            raise MethodIncompatibility(
                f"{caller}: bbox must be (xmin, ymin, xmax, ymax), got {bbox!r}.",
                recovery_hint="Pass four numbers.",
            )
        box = (vals[0], vals[1], vals[2], vals[3])
        outside = (
            (xy[:, 0] < box[0])
            | (xy[:, 0] > box[2])
            | (xy[:, 1] < box[1])
            | (xy[:, 1] > box[3])
        )
        if outside.any():
            raise MethodIncompatibility(
                f"{caller}: {int(outside.sum())} points lie outside bbox={box}.",
                recovery_hint="Enlarge the window or leave bbox=None.",
            )
    if not (box[2] > box[0] and box[3] > box[1]):
        raise DataInsufficient(
            f"{caller}: the study window {box} has zero area (all points on "
            "a line).",
            recovery_hint="Pass a bbox with positive width and height.",
        )
    return box


# ---------------------------------------------------------------------------
# Centrography
# ---------------------------------------------------------------------------


@dataclass
class CentrographyResult(ResultProtocolMixin):
    """Result of :func:`centrography`.

    Attributes
    ----------
    mean_center : numpy.ndarray
        ``(x, y)`` mean, weighted if weights were given.
    manhattan_median : numpy.ndarray
        Coordinate-wise median (minimises the sum of city-block distances).
    euclidean_median : numpy.ndarray
        The point minimising the sum of Euclidean distances (Weber point),
        weighted if weights were given.
    std_distance : float
        ``sqrt(mean(|p_i - mean_center|^2))`` (unweighted).
    ellipse_major, ellipse_minor : float
        Semi-axes of the standard deviational ellipse.
    ellipse_rotation : float
        Angle of the major axis in radians, as ``pointpats.ellipse``
        returns it.
    n : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> xy = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0], [4.0, 3.0]])
    >>> c = sp.centrography(xy)
    >>> isinstance(c, sp.CentrographyResult), c.mean_center.tolist()
    (True, [2.0, 1.5])
    """

    mean_center: np.ndarray
    manhattan_median: np.ndarray
    euclidean_median: np.ndarray
    std_distance: float
    ellipse_major: float
    ellipse_minor: float
    ellipse_rotation: float
    n: int

    def to_dict(self) -> Dict[str, Any]:
        """The results as a plain dict."""
        return {
            "mean_center": self.mean_center.tolist(),
            "manhattan_median": self.manhattan_median.tolist(),
            "euclidean_median": self.euclidean_median.tolist(),
            "std_distance": self.std_distance,
            "ellipse_major": self.ellipse_major,
            "ellipse_minor": self.ellipse_minor,
            "ellipse_rotation": self.ellipse_rotation,
            "n": self.n,
        }

    def summary(self) -> str:
        mc, em = self.mean_center, self.euclidean_median
        return "\n".join(
            [
                "Centrography",
                "-" * 40,
                f"Points            : {self.n}",
                f"Mean centre       : ({mc[0]:.6g}, {mc[1]:.6g})",
                f"Euclidean median  : ({em[0]:.6g}, {em[1]:.6g})",
                f"Standard distance : {self.std_distance:.6g}",
                f"Ellipse semi-axes : {self.ellipse_major:.6g}, "
                f"{self.ellipse_minor:.6g} (rotation {self.ellipse_rotation:.4f} rad)",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()


def _weber_point(
    xy: np.ndarray, w: np.ndarray, tol: float, max_iter: int
) -> np.ndarray:
    """Weiszfeld iteration with the Vardi-Zhang step at a data point."""
    z = np.average(xy, axis=0, weights=w)
    scale = float(np.ptp(xy, axis=0).max()) or 1.0
    for _ in range(max_iter):
        diff = xy - z
        dist = np.sqrt((diff * diff).sum(axis=1))
        at = dist <= 1e-14 * scale
        inv = np.where(at, 0.0, w / np.where(at, 1.0, dist))
        t = (inv[:, None] * xy).sum(axis=0) / inv.sum()
        eta = float(w[at].sum())
        if eta > 0:
            r = (inv[:, None] * (xy - z)).sum(axis=0)
            rn = float(np.hypot(r[0], r[1]))
            gamma = min(1.0, eta / rn) if rn > 0 else 1.0
            t = (1.0 - gamma) * t + gamma * z
        if float(np.hypot(*(t - z))) <= tol * scale:
            return np.asarray(t)
        z = t
    raise ConvergenceFailure(
        f"centrography: the Euclidean median did not converge in {max_iter} "
        "iterations.",
        recovery_hint="Check for extreme outlying points.",
    )


@weight_rule("centrography", rows=("coords",))
def centrography(
    coords: Any,
    weights: Optional[Sequence[float]] = None,
    ellipse_correction: str = "crimestat",
) -> CentrographyResult:
    """Centre and dispersion of a point pattern.

    Equivalent to ``pointpats.centrography``'s ``mean_center`` (or
    ``weighted_mean_center``), ``manhattan_median``, ``euclidean_median``,
    ``std_distance`` and ``ellipse``.

    Parameters
    ----------
    coords : array_like or DataFrame
        ``(n, 2)`` projected coordinates (metres, not degrees).
    weights : sequence of float, optional
        Non-negative point weights for the mean centre, the Euclidean
        median and the ellipse.
    ellipse_correction : {"crimestat", "none"}, default "crimestat"
        ``"crimestat"`` multiplies the ellipse's standard deviations by
        ``sqrt(2) sqrt(n / (n - 2))`` (CrimeStat, the ``pointpats``
        default); ``"none"`` leaves them as plain standard deviations
        along the axes.

    Returns
    -------
    CentrographyResult

    Raises
    ------
    MethodIncompatibility
        Bad coordinates, weights or option.
    DataInsufficient
        Fewer than three points.
    ConvergenceFailure
        The Euclidean median iteration did not converge.

    Notes
    -----
    The Euclidean median is found by Weiszfeld's iteration to a relative
    step of 1e-12; ``pointpats`` minimises the same objective with BFGS
    and its default tolerance, so the two agree to that tolerance, not to
    every digit.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> xy = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0], [4.0, 3.0], [2.0, 1.5]])
    >>> c = sp.centrography(xy)
    >>> c.mean_center.tolist()
    [2.0, 1.5]
    >>> round(c.std_distance, 6)
    2.236068
    """
    xy = _coords(coords, "centrography", min_n=3)
    n = xy.shape[0]
    if weights is None:
        w = np.ones(n)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != n or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise MethodIncompatibility(
                "centrography: weights must be n finite non-negative numbers "
                "with a positive sum.",
                recovery_hint="Pass one weight per point.",
            )
    corr = str(ellipse_correction).lower()
    if corr not in ("crimestat", "none"):
        raise MethodIncompatibility(
            f"centrography: unknown ellipse_correction {ellipse_correction!r}.",
            recovery_hint="Use 'crimestat' or 'none'.",
        )

    mean_center = np.average(xy, axis=0, weights=w)
    plain_mean = xy.mean(axis=0)
    std_distance = float(np.sqrt(((xy - plain_mean) ** 2).sum(axis=1).mean()))

    xm, ym = xy[:, 0] - mean_center[0], xy[:, 1] - mean_center[1]
    xyw, x2w, y2w = (
        float(np.sum(xm * ym * w)),
        float(np.sum(xm**2 * w)),
        float(np.sum(ym**2 * w)),
    )
    left = x2w - y2w
    right = float(np.sqrt(left**2 + 4.0 * xyw**2))
    if xyw == 0:
        theta1, theta2 = 0.0, np.pi / 2.0
    else:
        theta1 = float(np.arctan(-(left + right) / (2.0 * xyw)))
        theta2 = float(np.arctan(-(left - right) / (2.0 * xyw)))
    sumw = float(w.sum())
    s1 = float(
        np.sqrt(np.sum(w * (ym * np.cos(theta1) - xm * np.sin(theta1)) ** 2) / sumw)
    )
    s2 = float(
        np.sqrt(np.sum(w * (ym * np.cos(theta2) - xm * np.sin(theta2)) ** 2) / sumw)
    )
    if corr == "crimestat":
        factor = float(np.sqrt(2.0) * np.sqrt(n) / np.sqrt(n - 2))
        s1, s2 = s1 * factor, s2 * factor
    if s2 > s1:
        major, minor, angle = s2, s1, theta1
    else:
        major, minor, angle = s1, s2, theta2

    return CentrographyResult(
        mean_center=np.asarray(mean_center),
        manhattan_median=np.median(xy, axis=0),
        euclidean_median=_weber_point(xy, w, 1e-12, 100_000),
        std_distance=std_distance,
        ellipse_major=major,
        ellipse_minor=minor,
        ellipse_rotation=angle,
        n=n,
    )


# ---------------------------------------------------------------------------
# Quadrat test
# ---------------------------------------------------------------------------


@dataclass
class QuadratResult(ResultProtocolMixin):
    """Result of :func:`quadrat_test`.

    Attributes
    ----------
    counts : numpy.ndarray
        ``(ny, nx)`` point counts; row 0 is the bottom row of cells and
        column 0 the left column.
    chi2, df, pvalue : float, int, float
        Pearson chi-square against equal expected counts, its degrees of
        freedom ``nx * ny - 1`` and upper-tail p-value.
    expected : float
        Expected count per cell, ``n / (nx * ny)``.
    bbox : tuple
        The window ``(xmin, ymin, xmax, ymax)``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> g = (np.arange(6) + 0.5) / 6
    >>> xy = np.array([(a, b) for a in g for b in g])
    >>> q = sp.quadrat_test(xy, bbox=(0, 0, 1, 1))
    >>> isinstance(q, sp.QuadratResult), q.chi2
    (True, 0.0)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("ripley1977modelling",)

    counts: np.ndarray
    chi2: float
    df: int
    pvalue: float
    expected: float
    bbox: BBox

    def summary(self) -> str:
        return "\n".join(
            [
                "Quadrat test of complete spatial randomness",
                "-" * 44,
                f"Grid (ny x nx) : {self.counts.shape[0]} x {self.counts.shape[1]}",
                f"chi2({self.df})       : {self.chi2:.4f}",
                f"p-value        : {self.pvalue:.4g}",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()


def quadrat_test(
    coords: Any,
    nx: int = 3,
    ny: int = 3,
    bbox: Optional[Sequence[float]] = None,
) -> QuadratResult:
    """Quadrat-count chi-square test of complete spatial randomness.

    Splits the window into an ``nx`` by ``ny`` grid of equal rectangles,
    counts the points in each, and compares the counts with equal expected
    counts by Pearson's chi-square. Equivalent to
    ``pointpats.QStatistic(coords, nx=nx, ny=ny).chi2`` / ``.chi2_pvalue``.

    Parameters
    ----------
    coords : array_like or DataFrame
        ``(n, 2)`` coordinates.
    nx, ny : int, default 3
        Columns and rows of the grid.
    bbox : sequence of 4 floats, optional
        Window ``(xmin, ymin, xmax, ymax)``; default the points' bounding
        box. Points on the right or top edge fall in the last cell.

    Returns
    -------
    QuadratResult

    Raises
    ------
    MethodIncompatibility
        Bad coordinates, grid size, or points outside ``bbox``.
    DataInsufficient
        Fewer than two points or a window of zero area.

    Notes
    -----
    A small p-value means the counts are more uneven than CSR implies
    (clustering, or a window larger than the region the points can fall
    in); a large one can also come from a regular, dispersed pattern.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> g = (np.arange(6) + 0.5) / 6
    >>> xy = np.array([(a, b) for a in g for b in g])   # a regular lattice
    >>> q = sp.quadrat_test(xy, bbox=(0, 0, 1, 1))
    >>> q.counts.tolist()
    [[4, 4, 4], [4, 4, 4], [4, 4, 4]]
    >>> q.chi2
    0.0
    """
    xy = _coords(coords, "quadrat_test")
    if int(nx) != nx or int(ny) != ny or nx < 1 or ny < 1 or nx * ny < 2:
        raise MethodIncompatibility(
            f"quadrat_test: nx and ny must be positive integers with at least "
            f"two cells, got nx={nx!r}, ny={ny!r}.",
            recovery_hint="The book uses the default 3 x 3 grid.",
        )
    nx, ny = int(nx), int(ny)
    box = _window(xy, bbox, "quadrat_test")
    width = (box[2] - box[0]) / nx
    height = (box[3] - box[1]) / ny
    ix = np.minimum(np.floor((xy[:, 0] - box[0]) / width), nx - 1).astype(int)
    iy = np.minimum(np.floor((xy[:, 1] - box[1]) / height), ny - 1).astype(int)
    counts = np.zeros((ny, nx), dtype=int)
    np.add.at(counts, (iy, ix), 1)
    expected = xy.shape[0] / (nx * ny)
    chi2 = float(((counts - expected) ** 2).sum() / expected)
    df = nx * ny - 1
    return QuadratResult(
        counts=counts,
        chi2=chi2,
        df=df,
        pvalue=float(stats.chi2.sf(chi2, df)),
        expected=float(expected),
        bbox=box,
    )


# ---------------------------------------------------------------------------
# Ripley's functions
# ---------------------------------------------------------------------------

_RIPLEY = ("G", "F", "K", "L")


@dataclass
class RipleyResult(ResultProtocolMixin):
    """Result of :func:`ripley`.

    Attributes
    ----------
    function : str
        ``"G"``, ``"F"``, ``"K"`` or ``"L"``.
    support : numpy.ndarray
        Distances at which the function is evaluated.
    statistic : numpy.ndarray
        The function of the observed pattern.
    sim_median, envelope_low, envelope_high : numpy.ndarray
        Pointwise median and the 2.5% / 97.5% quantiles of the simulated
        CSR patterns (``nan`` with no simulations).
    p_upper, p_lower, pvalue : numpy.ndarray
        Pointwise pseudo p-values: ``(#{sim >= obs} + 1) / (N + 1)``,
        ``(#{sim <= obs} + 1) / (N + 1)`` and the folded
        ``(min(#{sim >= obs}, N - #{sim >= obs}) + 1) / (N + 1)``.
    n_simulations : int
    simulations : numpy.ndarray or None
        ``(N, len(support))`` simulated functions when
        ``keep_simulations=True``.
    bbox : tuple
        The study window.
    intensity : float
        Points per unit area of the window.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> xy = np.random.default_rng(0).uniform(0, 10, (60, 2))
    >>> res = sp.ripley(xy, "G", support=(0.0, 1.0, 5), n_simulations=19, seed=1)
    >>> isinstance(res, sp.RipleyResult), len(res.statistic)
    (True, 5)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("ripley1977modelling",)

    function: str
    support: np.ndarray
    statistic: np.ndarray
    sim_median: np.ndarray
    envelope_low: np.ndarray
    envelope_high: np.ndarray
    p_upper: np.ndarray
    p_lower: np.ndarray
    pvalue: np.ndarray
    n_simulations: int
    simulations: Optional[np.ndarray]
    bbox: BBox
    intensity: float
    info: Dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """One row per support distance."""
        return pd.DataFrame(
            {
                "distance": self.support,
                "statistic": self.statistic,
                "sim_median": self.sim_median,
                "envelope_low": self.envelope_low,
                "envelope_high": self.envelope_high,
                "p_upper": self.p_upper,
                "p_lower": self.p_lower,
                "pvalue": self.pvalue,
            }
        )

    def summary(self) -> str:
        frame = self.to_frame()
        head = (
            f"Ripley's {self.function} function vs CSR "
            f"({self.n_simulations} simulations, no edge correction)"
        )
        body = str(frame.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        return head + "\n" + body

    def __repr__(self) -> str:
        return self.summary()


def _support(
    spec: Union[None, int, Tuple[float, ...], Sequence[float], np.ndarray],
    max_nnd: float,
) -> np.ndarray:
    if spec is None:
        spec = 20
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        if spec < 2:
            raise MethodIncompatibility(
                f"ripley: an integer support is the number of distances, at "
                f"least 2; got {spec}.",
                recovery_hint="Pass support=20, or an array of distances.",
            )
        return np.linspace(0.0, max_nnd, int(spec))
    if isinstance(spec, tuple) and len(spec) in (1, 2, 3):
        if len(spec) == 1:
            return np.linspace(0.0, float(spec[0]), 20)
        if len(spec) == 2:
            return np.linspace(float(spec[0]), float(spec[1]), 20)
        return np.linspace(float(spec[0]), float(spec[1]), int(spec[2]))
    arr = np.asarray(spec, dtype=float).ravel()
    if arr.size < 1 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise MethodIncompatibility(
            "ripley: support must be finite non-negative distances.",
            recovery_hint="Pass e.g. np.linspace(0, 500, 26).",
        )
    if np.any(np.diff(arr) < 0):
        raise MethodIncompatibility(
            "ripley: support distances must be increasing.",
            recovery_hint="Sort the distances.",
        )
    return arr


def _ecdf(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    v = np.sort(values)
    return np.searchsorted(v, support, side="right") / v.size


def _nnd(xy: np.ndarray) -> np.ndarray:
    return np.asarray(cKDTree(xy).query(xy, k=2)[0][:, 1])


def _k_function(xy: np.ndarray, support: np.ndarray, area: float) -> np.ndarray:
    n = xy.shape[0]
    tree = cKDTree(xy)
    ordered = np.asarray(tree.count_neighbors(tree, support), dtype=float) - n
    return np.asarray(area * ordered / (n * n), dtype=float)


def _uniform(rng: np.random.Generator, n: int, box: BBox) -> np.ndarray:
    return np.column_stack(
        [rng.uniform(box[0], box[2], n), rng.uniform(box[1], box[3], n)]
    )


def ripley(
    coords: Any,
    function: str = "G",
    support: Union[None, int, Tuple[float, ...], Sequence[float], np.ndarray] = None,
    n_simulations: int = 999,
    seed: Optional[int] = None,
    bbox: Optional[Sequence[float]] = None,
    n_empty: int = 1000,
    linearized: bool = False,
    keep_simulations: bool = False,
) -> RipleyResult:
    """Ripley's G, F, K or L function with a CSR simulation envelope.

    Evaluates one distance function of the observed pattern and of
    ``n_simulations`` patterns of the same size drawn under complete
    spatial randomness (uniform in the window), and reports the pointwise
    envelope and pseudo p-values. Equivalent to ``pointpats``'
    ``g_test`` / ``f_test`` / ``k_test`` / ``l_test``.

    Parameters
    ----------
    coords : array_like or DataFrame
        ``(n, 2)`` projected coordinates.
    function : {"G", "F", "K", "L"}, default "G"
        ``"G"``: share of points whose nearest neighbour is within ``d``.
        ``"F"``: share of ``n_empty`` random locations in the window whose
        nearest point is within ``d`` (empty-space function). ``"K"``:
        ``area / n^2`` times the number of ordered pairs within ``d``
        (``pi d^2`` under CSR). ``"L"``: ``sqrt(K / pi)`` (``d`` under
        CSR), or ``L - d`` with ``linearized=True``.
    support : int, tuple or array, optional
        Distances. An integer ``m`` (default 20) means ``m`` equally spaced
        distances from 0 to the largest nearest-neighbour distance (the
        ``pointpats`` rule, for every function); ``(stop,)``,
        ``(start, stop)`` and ``(start, stop, m)`` are ``linspace``
        ranges (20 points unless ``m`` is given); an array is used as is.
    n_simulations : int, default 999
        CSR patterns for the envelope and p-values; 0 skips them.
    seed : int, optional
        Seed for ``numpy.random.default_rng`` (simulations and the F
        function's random locations).
    bbox : sequence of 4 floats, optional
        Study window ``(xmin, ymin, xmax, ymax)``; default the points'
        bounding box.
    n_empty : int, default 1000
        Random locations for the F function, drawn once and shared by the
        observed and simulated patterns.
    linearized : bool, default False
        L function only: report ``L(d) - d``.
    keep_simulations : bool, default False
        Keep the ``(n_simulations, len(support))`` simulated functions.

    Returns
    -------
    RipleyResult

    Raises
    ------
    MethodIncompatibility
        Unknown ``function``, bad support, coordinates or counts.
    DataInsufficient
        Fewer than two points or a window of zero area.

    Notes
    -----
    No edge correction is applied, as in ``pointpats``: near the window's
    border the observed and simulated functions are biased alike, so the
    envelope comparison remains valid while the levels are not the
    edge-corrected estimates of R's ``spatstat``. G and F are empirical
    distribution functions ``#{distance <= d} / count``; ``pointpats``
    divides by the number of distances inside the support instead, which
    is the same whenever the support reaches the largest distance (its
    default) and otherwise forces the last value to 1. K counts pairs
    with distance ``<= d`` (``pointpats``: ``< d``, which differs only at a
    support point equal to a pair distance, such as the largest
    nearest-neighbour distance that ends the default support). The
    simulated K and L use the study window's area; ``pointpats`` uses the
    bounding box of each simulated pattern, a little smaller, so its CSR
    envelope sits about ``2 / n`` lower in relative terms. Its p-value is
    ``min(p_upper, 1 - p_upper)``, at most ``1 / (N + 1)`` from
    ``pvalue`` here. Simulation draws differ from ``pointpats`` (another
    generator), so envelopes and p-values agree in distribution only.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> centres = rng.uniform(0, 100, (5, 2))
    >>> xy = np.vstack([c + rng.normal(0, 2, (40, 2)) for c in centres])
    >>> res = sp.ripley(xy, "G", support=(0.0, 3.0, 7), n_simulations=99, seed=1)
    >>> bool(res.statistic[3] > res.envelope_high[3])   # clustered
    True
    """
    fn = str(function).upper()
    if fn not in _RIPLEY:
        raise MethodIncompatibility(
            f"ripley: unknown function {function!r}.",
            recovery_hint="Use 'G', 'F', 'K' or 'L'.",
        )
    if linearized and fn != "L":
        raise MethodIncompatibility(
            "ripley: linearized=True applies to the L function only.",
            recovery_hint="Pass function='L'.",
        )
    if int(n_simulations) != n_simulations or n_simulations < 0:
        raise MethodIncompatibility(
            "ripley: n_simulations must be a non-negative integer, got "
            f"{n_simulations!r}.",
            recovery_hint="Pass n_simulations=999.",
        )
    if fn == "F" and (int(n_empty) != n_empty or n_empty < 1):
        raise MethodIncompatibility(
            f"ripley: n_empty must be a positive integer, got {n_empty!r}.",
            recovery_hint="Pass n_empty=1000.",
        )
    xy = _coords(coords, "ripley")
    n = xy.shape[0]
    box = _window(xy, bbox, "ripley")
    area = (box[2] - box[0]) * (box[3] - box[1])
    obs_nnd = _nnd(xy)
    grid = _support(support, float(obs_nnd.max()))
    rng = np.random.default_rng(seed)
    empty = _uniform(rng, int(n_empty), box) if fn == "F" else np.zeros((0, 2))

    def stat(points: np.ndarray, nnd: Optional[np.ndarray] = None) -> np.ndarray:
        if fn == "G":
            return _ecdf(_nnd(points) if nnd is None else nnd, grid)
        if fn == "F":
            return _ecdf(np.asarray(cKDTree(points).query(empty, k=1)[0]), grid)
        k = _k_function(points, grid, area)
        if fn == "K":
            return k
        lval = np.sqrt(k / np.pi)
        return lval - grid if linearized else lval

    observed = stat(xy, obs_nnd)
    n_sim = int(n_simulations)
    nan = np.full(grid.size, np.nan)
    if n_sim > 0:
        sims = np.empty((n_sim, grid.size))
        for s in range(n_sim):
            sims[s] = stat(_uniform(rng, n, box))
        upper = (sims >= observed).sum(axis=0)
        lower = (sims <= observed).sum(axis=0)
        p_upper = (upper + 1.0) / (n_sim + 1.0)
        p_lower = (lower + 1.0) / (n_sim + 1.0)
        pvalue = (np.minimum(upper, n_sim - upper) + 1.0) / (n_sim + 1.0)
        med = np.median(sims, axis=0)
        lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    else:
        sims = None
        p_upper = p_lower = pvalue = med = lo = hi = nan

    return RipleyResult(
        function=fn,
        support=grid,
        statistic=observed,
        sim_median=med,
        envelope_low=lo,
        envelope_high=hi,
        p_upper=p_upper,
        p_lower=p_lower,
        pvalue=pvalue,
        n_simulations=n_sim,
        simulations=sims if keep_simulations else None,
        bbox=box,
        intensity=n / area,
        info={"n": n, "area": area, "n_empty": int(n_empty) if fn == "F" else None},
    )
