"""Stata ``psmatch2 ..., trim(#)``: common support by the control density.

``sp.psmatch2(trim=...)`` takes its support flags from here (see
``_psmatch2_options.trim_rule``).

The rule
--------
1. The density of the control scores is estimated as Stata's ``kdensity``
   does by default (Epanechnikov kernel with unit variance, default width),
   from every control in the matching sample, and evaluated at the score of
   each treated unit.
2. The cutoff is the ``level``-th percentile (Stata ``_pctile``) of these
   values over the treated units, the zeros included.
3. A treated unit is off support when its density is zero or strictly below
   the cutoff. A unit exactly at the cutoff stays, so with few or tied
   scores less than ``level`` percent is dropped, and with many zeros more.

Controls are always on support. ``trim(0)`` still drops the zeros, and
``trim(100)``, psmatch2's default, trims nothing at all. With ``ate`` the
same rule runs a second time with the arms exchanged, which trims the
controls by the density of the treated scores. Both passes use the full
arms. When one arm has no unit left, ``ate`` sets the other off support too.

Edge cases, as Stata has them. When all controls share one score the width
is zero, no density exists and every treated unit is off support. One
control is not enough for a density: psmatch2 stops with error 2001, and
:class:`~statspai.exceptions.DataInsufficient` is raised here. Units with a
missing score are outside the sample. They count neither in the density nor
in the percentile (psmatch2 leaves their ``_support`` missing, here it is
``False``).

Two deliberate differences
--------------------------
psmatch2 compares the densities in double precision with no tolerance. Two
different scores can have the same density in exact arithmetic (mirror
images in a symmetric set of controls, or by coincidence when all scores
are rounded to a coarse grid). The computed values can then differ in the
last bit, and psmatch2 keeps one unit and drops the other by rounding
error. Which one depends on the last bits of Stata's own width and sum.
Here densities within a relative ``1e-12`` of the cutoff count as equal to
it and stay, so the flags do not depend on rounding.

The variance Stata computes for a constant is not always exactly zero (three
controls at 0.1, for one). The width is then tiny rather than zero, and
psmatch2 keeps the treated units whose score equals the constant. Here a
constant arm never has a density.

Provenance
----------
Written clean-room on 2026-12-29. The sources were:

* the ``psmatch2`` help file: ``trim()`` drops "# percent of the treatment
  observations at which the pscore density of the control observations is
  the lowest"; what ``_support`` holds;
* Stata's help for ``kdensity`` and the StatsPAI helpers already matched to
  Stata's ``kdensity`` and ``_pctile``;
* ``psmatch2`` under Stata 18 MP run as a black box, reading only the
  return code, ``r()``, ``_support`` and ``_id``. The runs settled what
  the help leaves open:
  the zeros count in the percentile, the comparison is strict, densities
  are held in double precision, and how the edge cases above behave;
* the documentation of ``trim`` in ``sp.psmatch2``, which describes the
  previous module's rule in one sentence, and that module's signature and its
  output, called as a black box for comparison.

Neither ``psmatch2.ado`` nor the previous module's source was read.

The flags were compared with Stata's on 490 random datasets of 4 to 1000
units under 10 to 13 levels each, with and without ``ate`` (10,760 runs).
All but 4 runs agree on every unit. Those 4 come from two datasets of
rounded scores and are the density ties described above. In 60 datasets
built to be symmetric, where such ties are the rule, 114 of 480 runs
without ``ate`` differ for the same reason.
"""

from __future__ import annotations

import numpy as np

from ..bounds.lee_manski import _stata_pctile
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..nonparametric.kdensity import _kernel_fn, _stata_bw

# Densities this close (relative) to the cutoff are ties, not "below" it.
_TIE_RTOL = 1e-12


def _default_kdensity(sample: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Stata ``kdensity sample, at(at)`` with its default kernel and width.

    Parameters
    ----------
    sample : ndarray
        Finite scores the density is estimated from, at least two.
    at : ndarray
        Finite scores it is evaluated at.

    Returns
    -------
    ndarray
        The density at ``at``. Zero throughout when ``sample`` is constant,
        where the width is zero and Stata has no density.
    """
    xs = np.sort(sample)
    if xs[0] == xs[-1]:
        return np.zeros(at.size)
    width = _stata_bw(xs)
    # Equal scores share one evaluation, so their densities are identical.
    points, where = np.unique(at, return_inverse=True)
    # Controls further away than sqrt(5) widths have no weight. The margin
    # leaves the exact boundary to the kernel function.
    reach = np.sqrt(5.0) * width * (1.0 + 1e-9)
    first = np.searchsorted(xs, points - reach, side="left")
    last = np.searchsorted(xs, points + reach, side="right")
    total = np.array(
        [
            _kernel_fn((x - xs[i:j]) / width, "epan").sum()
            for x, i, j in zip(points, first, last)
        ],
        dtype=float,
    )
    return np.asarray(total[where] / (xs.size * width), dtype=float)


def _dense_enough(at: np.ndarray, sample: np.ndarray, level: float) -> np.ndarray:
    """Which scores ``at`` survive ``trim(level)`` against ``sample``."""
    if at.size == 0 or sample.size == 0:
        return np.zeros(at.size, dtype=bool)
    if sample.size == 1:
        raise DataInsufficient(
            "trim needs the density of the scores in the other arm, which "
            "has a single unit (Stata: insufficient observations, r(2001)).",
            recovery_hint="Drop trim=, or use common_support='minmax'.",
            diagnostics={"n_other_arm": 1},
            alternative_functions=["sp.psmatch2", "sp.match"],
        )
    density = _default_kdensity(sample, at)
    cutoff = _stata_pctile(np.sort(density), level)
    keep = (density > 0.0) & (density >= cutoff * (1.0 - _TIE_RTOL))
    return np.asarray(keep, dtype=bool)


def trim_support(
    pscore: np.ndarray, treated: np.ndarray, level: float, *, ate: bool = False
) -> np.ndarray:
    """Common-support flags of ``psmatch2 ..., trim(level)``.

    Parameters
    ----------
    pscore : ndarray
        Matching score of each unit (probability, log odds or index).
    treated : ndarray
        1 for treated units, 0 for controls.
    level : float
        Percentage of the treated to trim, in ``[0, 100]``. 100 is no
        trimming, as in Stata.
    ate : bool, default False
        Trim the controls as well, by the density of the treated scores
        (psmatch2's ``ate``).

    Returns
    -------
    ndarray of bool
        ``True`` for units on common support, in the order of ``pscore``.

    Raises
    ------
    DataInsufficient
        If the density would have to be estimated from a single score.
    MethodIncompatibility
        If ``level`` is negative or not a number.

    Examples
    --------
    >>> import numpy as np
    >>> from statspai.matching._psmatch2_trim import trim_support
    >>> p = np.array([0.2, 0.35, 0.4, 0.55, 0.7, 0.3, 0.7, 0.6, 0.8, 0.85])
    >>> d = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    >>> trim_support(p, d, 50.0)[5:].tolist()
    [True, True, True, False, False]
    """
    if not level >= 0.0:
        raise MethodIncompatibility(
            f"trim must lie in [0, 100], got {level!r}.",
            recovery_hint="Pass a percentage such as trim=5.",
            diagnostics={"trim": level},
            alternative_functions=["sp.psmatch2"],
        )
    score = np.asarray(pscore, dtype=float)
    arm = np.asarray(treated, dtype=float)
    seen = np.isfinite(score)
    is_treated = seen & (arm == 1.0)
    is_control = seen & (arm == 0.0)
    support: np.ndarray = np.asarray(is_treated | is_control, dtype=bool)
    if level >= 100.0:
        return support
    support[is_treated] = _dense_enough(score[is_treated], score[is_control], level)
    if ate:
        support[is_control] = _dense_enough(score[is_control], score[is_treated], level)
        # An arm with nobody left leaves the other arm nothing to match to.
        if not (support[is_treated].any() and support[is_control].any()):
            support[:] = False
    return support
