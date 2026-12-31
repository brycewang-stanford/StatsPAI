"""Spatial decomposition of the Gini coefficient (Rey and Smith).

The plug-in Gini is the sum of absolute differences over all ordered pairs,
``G = sum_ij |x_i - x_j| / (2 n^2 mean(x))``. The spatial Gini splits that
sum into the pairs that are neighbours under a binary weights matrix and the
pairs that are not, and asks by random permutation whether the non-neighbour
part is larger than it would be if the values were scattered over the map.
The numbers match PySAL's ``inequality.gini.Gini_Spatial``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from .weights.core import W

__all__ = ["spatial_gini", "SpatialGiniResult"]


@dataclass
class SpatialGiniResult(ResultProtocolMixin):
    """Result of :func:`spatial_gini`.

    Attributes
    ----------
    gini : float
        Plug-in Gini coefficient, ``sum_ij |x_i - x_j| / (2 n^2 mean)``
        (PySAL ``g``; ``sp.inequality_index(x, "gini")`` is this times
        ``n / (n - 1)``).
    near_diffs, far_diffs : float
        The Gini's neighbour and non-neighbour parts; they add up to
        ``gini``. ``far_diffs`` is PySAL's ``wcg_share``.
    wg, wcg : float
        Sums of absolute differences over the ordered neighbour pairs and
        the ordered non-neighbour pairs (PySAL ``wg`` / ``wcg``).
    polarization : float
        ``(wcg / wg) * (neighbour pairs / non-neighbour pairs)``: the mean
        absolute difference among non-neighbours over that among
        neighbours, 1 under spatial randomness on average.
    expected_wcg : float
        Exact expectation of ``wcg`` under random permutation of the values.
    permutations : int
        Number of permutations (0: no inference).
    p_sim : float or None
        Folded pseudo p-value of ``wcg``: ``(min(#{wcg_p >= wcg},
        P - #{wcg_p >= wcg}) + 1) / (P + 1)`` (PySAL's ``p_sim``).
    e_wcg, s_wcg, z_wcg, p_z_sim : float or None
        Mean and standard deviation (divisor ``P``) of the permuted
        ``wcg``, the z value of the observed one, and its upper-tail normal
        p-value (PySAL's names).
    polarization_p_sim : float or None
        Upper-tail pseudo p-value of ``polarization``.
    simulations : numpy.ndarray or None
        The permuted ``wcg`` values.
    n, n_neighbor_pairs : int
        Observations and unordered neighbour pairs.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> w = sp.W({i: [j for j in (i - 1, i + 1) if 0 <= j < 20] for i in range(20)})
    >>> res = sp.spatial_gini(np.linspace(1.0, 2.0, 20), w, permutations=19, seed=0)
    >>> isinstance(res, sp.SpatialGiniResult)
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("rey2013spatial",)

    gini: float
    near_diffs: float
    far_diffs: float
    wg: float
    wcg: float
    polarization: float
    expected_wcg: float
    permutations: int
    p_sim: Optional[float]
    e_wcg: Optional[float]
    s_wcg: Optional[float]
    z_wcg: Optional[float]
    p_z_sim: Optional[float]
    polarization_p_sim: Optional[float]
    simulations: Optional[np.ndarray]
    n: int
    n_neighbor_pairs: float

    @property
    def wcg_share(self) -> float:
        """PySAL's name for ``far_diffs``."""
        return self.far_diffs

    def to_dict(self) -> Dict[str, Any]:
        """The scalar results as a plain dict."""
        keys = (
            "gini",
            "near_diffs",
            "far_diffs",
            "wg",
            "wcg",
            "polarization",
            "expected_wcg",
            "permutations",
            "p_sim",
            "e_wcg",
            "s_wcg",
            "z_wcg",
            "p_z_sim",
            "polarization_p_sim",
            "n",
            "n_neighbor_pairs",
        )
        return {k: getattr(self, k) for k in keys}

    def summary(self) -> str:
        lines = [
            "Spatial Gini (Rey-Smith decomposition)",
            "-" * 40,
            f"Gini                 : {self.gini: .6f}",
            f"  neighbour pairs    : {self.near_diffs: .6f}",
            f"  non-neighbour pairs: {self.far_diffs: .6f}",
            f"Polarization         : {self.polarization: .6f}",
            f"Observations         : {self.n}",
        ]
        if self.p_sim is not None:
            lines.append(
                f"p (permutation, wcg): {self.p_sim: .4f}  [{self.permutations}]"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def spatial_gini(
    y: Any,
    w: W,
    permutations: int = 99,
    seed: Optional[int] = None,
) -> SpatialGiniResult:
    """Spatial Gini coefficient: neighbour and non-neighbour inequality.

    Splits the plug-in Gini into the absolute differences between
    neighbouring units and those between all other pairs, and tests by
    random permutation whether the non-neighbour part (``wcg``) differs
    from what spatially random values would give. Equivalent to PySAL's
    ``inequality.gini.Gini_Spatial(y, w, permutations)``.

    Parameters
    ----------
    y : array_like
        One non-negative value per spatial unit (e.g. income per capita),
        with a positive mean.
    w : W
        Spatial weights. Only which pairs are neighbours is used (binary
        weights, as the method requires): a row-standardised ``w`` gives
        the same result as its binary version. An asymmetric ``w`` (k
        nearest neighbours) counts the ordered pairs it lists.
    permutations : int, default 99
        Random permutations of ``y`` over the units for the pseudo
        p-values; 0 skips inference.
    seed : int, optional
        Seed for ``numpy.random.default_rng``. PySAL draws from NumPy's
        legacy global generator, so its permutation p-values agree with
        these in distribution only; every deterministic number agrees
        exactly.

    Returns
    -------
    SpatialGiniResult

    Raises
    ------
    MethodIncompatibility
        ``y`` and ``w`` have different lengths, ``y`` has a negative,
        missing or infinite value, or ``permutations`` is negative.
    DataInsufficient
        Fewer than three units, a zero mean, no neighbour pairs, or every
        pair a neighbour pair.

    Notes
    -----
    With ``D = sum_ij |x_i - x_j|`` over all ordered pairs and ``wg`` the
    same sum over the ordered neighbour pairs, ``gini = D / (2 n^2 mean)``,
    ``near_diffs = wg / (2 n^2 mean)`` and ``far_diffs = (D - wg) / (2 n^2
    mean)``. Under random permutation each ordered pair of distinct units
    is equally likely to carry any ordered pair of values, so ``E[wg] = S *
    D / (n (n - 1))`` with ``S`` the number of ordered neighbour pairs;
    ``expected_wcg = D - E[wg]`` is that closed form, which the permutation
    mean ``e_wcg`` estimates.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 30] for i in range(30)}
    >>> w = sp.W(nb)
    >>> y = np.linspace(10.0, 40.0, 30)    # smooth along the chain
    >>> res = sp.spatial_gini(y, w, permutations=99, seed=0)
    >>> round(res.near_diffs + res.far_diffs - res.gini, 12)
    0.0
    >>> res.p_sim
    0.01
    """
    x = np.asarray(y, dtype=float).ravel()
    n = x.size
    if not isinstance(w, W):
        raise MethodIncompatibility(
            "spatial_gini: w must be a statspai W object, got " f"{type(w).__name__}.",
            recovery_hint="Build it with sp.queen_weights, sp.knn_weights or sp.W.",
        )
    if n != w.n:
        raise MethodIncompatibility(
            f"spatial_gini: y has {n} values but w has {w.n} units.",
            recovery_hint="Pass one value per unit, in the order of w.",
        )
    if not np.all(np.isfinite(x)):
        raise MethodIncompatibility(
            "spatial_gini: y has a missing or infinite value.",
            recovery_hint="Drop or impute the unit before building w.",
        )
    if np.any(x < 0):
        raise MethodIncompatibility(
            "spatial_gini: the Gini coefficient needs non-negative values; "
            "y has a negative one.",
            recovery_hint="Use a non-negative measure such as income levels.",
        )
    if int(permutations) < 0:
        raise MethodIncompatibility(
            f"spatial_gini: permutations must be >= 0, got {permutations!r}.",
            recovery_hint="Pass permutations=0 to skip inference.",
        )
    if n < 3:
        raise DataInsufficient(
            f"spatial_gini: needs at least 3 units, got {n}.",
            recovery_hint="Use more spatial units.",
        )
    mean = float(x.mean())
    if not mean > 0:
        raise DataInsufficient(
            "spatial_gini: y has a zero mean, so the Gini is undefined.",
            recovery_hint="Check that y is the intended variable.",
        )

    coo = w.sparse.tocoo()
    off = coo.row != coo.col
    rows = np.asarray(coo.row[off])
    cols = np.asarray(coo.col[off])
    s_pairs = int(rows.size)  # ordered neighbour pairs
    total_pairs = n * (n - 1)
    if s_pairs == 0:
        raise DataInsufficient(
            "spatial_gini: w has no neighbour pairs.",
            recovery_hint="Check the weights; every unit is an island.",
        )
    if s_pairs >= total_pairs:
        raise DataInsufficient(
            "spatial_gini: every pair of units is a neighbour pair, so there "
            "is no non-neighbour component.",
            recovery_hint="Use a sparser weights matrix.",
        )

    xs = np.sort(x)
    ranks = np.arange(1, n + 1, dtype=float)
    # sum over ordered pairs of |x_i - x_j| = 2 * sum_i (2i - n - 1) x_(i)
    d_total = float(2.0 * np.sum((2.0 * ranks - n - 1.0) * xs))
    den = 2.0 * n * n * mean

    def _wg(v: np.ndarray) -> float:
        return float(np.abs(v[rows] - v[cols]).sum())

    wg = _wg(x)
    wcg = d_total - wg
    n_n_pairs = s_pairs / 2.0
    n_d_pairs = total_pairs / 2.0 - n_n_pairs
    scale = n_n_pairs / n_d_pairs
    polarization = (wcg / wg) * scale if wg > 0 else float("inf")
    expected_wcg = d_total - s_pairs * d_total / total_pairs

    p_sim = e_wcg = s_wcg = z_wcg = p_z_sim = pol_p = None
    sims: Optional[np.ndarray] = None
    perms = int(permutations)
    if perms > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(perms)
        for k in range(perms):
            sims[k] = d_total - _wg(rng.permutation(x))
        larger = int(np.sum(sims >= wcg))
        larger = min(larger, perms - larger)
        p_sim = (larger + 1.0) / (perms + 1.0)
        e_wcg = float(sims.mean())
        s_wcg = float(sims.std())
        z_wcg = (wcg - e_wcg) / s_wcg if s_wcg > 0 else float("nan")
        p_z_sim = float(stats.norm.sf(z_wcg))
        with np.errstate(divide="ignore"):
            pol_sims = sims / (d_total - sims) * scale
        pol_p = (float(np.sum(pol_sims >= polarization)) + 1.0) / (perms + 1.0)

    return SpatialGiniResult(
        gini=d_total / den,
        near_diffs=wg / den,
        far_diffs=wcg / den,
        wg=wg,
        wcg=wcg,
        polarization=float(polarization),
        expected_wcg=float(expected_wcg),
        permutations=perms,
        p_sim=p_sim,
        e_wcg=e_wcg,
        s_wcg=s_wcg,
        z_wcg=z_wcg,
        p_z_sim=p_z_sim,
        polarization_p_sim=pol_p,
        simulations=sims,
        n=n,
        n_neighbor_pairs=n_n_pairs,
    )
