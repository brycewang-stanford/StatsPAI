"""Stata ``psmatch2 ..., trim(#)``: common support by the comparison density.

``psmatch2`` with ``trim(p)`` (``p < 100``) replaces the min/max rule of
``common`` by a density rule (``_Support_trim`` in ``psmatch2.ado``
4.0.12):

1. ``kdensity`` of the *control* scores, Stata's defaults (Epanechnikov
   kernel of unit variance, width ``0.9 min(sd, IQR / 1.349) n^(-1/5)``),
   evaluated at every score and stored as a ``float`` variable;
2. treated units where that density is zero go off support;
3. with ``p > 0``, treated units whose density is below the ``p``-th
   percentile (``_pctile``) of the density over all treated units go off
   support too.

With ``ate`` the same rule is applied to the controls against the density
of the treated scores. Pinned to Stata 18 (``tests/test_book_dec08_matching_a.py``).
"""

from __future__ import annotations

import numpy as np

from ..bounds.lee_manski import _stata_pctile
from ..nonparametric.kdensity import _kernel_fn, _stata_bw


def _density_at(points: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """Stata ``kdensity sample, at(points)`` with its default kernel and
    width, rounded to ``float`` as the generated variable is stored."""
    h = _stata_bw(sample)
    out = np.empty(points.size)
    for start in range(0, points.size, 512):
        block = points[start : start + 512]
        u = (block[:, None] - sample[None, :]) / h
        out[start : start + 512] = _kernel_fn(u, "epan").sum(axis=1) / (sample.size * h)
    return out.astype(np.float32).astype(np.float64)


def trim_support(
    pscore: np.ndarray,
    treated: np.ndarray,
    level: float,
    *,
    ate: bool = False,
) -> np.ndarray:
    """The ``_support`` flag of ``psmatch2 ..., trim(level) [ate]``.

    Parameters
    ----------
    pscore, treated : ndarray
        Score and 0/1 treatment over the estimation sample.
    level : float
        Percentage in ``[0, 100)``.
    ate : bool
        Also trim the controls against the density of the treated.
    """
    p = np.asarray(pscore, dtype=float)
    t = np.asarray(treated).astype(int)
    support = np.ones(p.size, dtype=bool)
    arms = (1, 0) if ate else (1,)
    for arm in arms:
        rows = np.flatnonzero(t == arm)
        other = p[t == 1 - arm]
        if rows.size == 0 or other.size < 2:
            continue
        dens = _density_at(p[rows], other)
        off = dens == 0
        if level > 0:
            cut = _stata_pctile(np.sort(dens), float(level))
            off |= dens < cut
        support[rows[off]] = False
    return support
