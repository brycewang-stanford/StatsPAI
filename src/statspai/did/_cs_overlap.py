"""Overlap of one ATT(g, t) cell: when no propensity score exists.

The ATT of a cell compares its cohort with comparison units reweighted to the
cohort's covariates. Suppose some direction ``b`` has ``x'b >= 0`` for every
treated unit, ``x'b <= 0`` for every comparison unit and ``x'b > 0`` for at
least one treated unit. The logit likelihood then rises for ever along ``b``,
the propensity score of that treated unit tends to one, and the cohort's mean
of ``x'b`` lies above that of every reweighted comparison group, so neither a
logit nor a tilting fit exists. The cell cannot be estimated by inverse
probability weighting or a doubly robust estimator; a number printed for it
depends on where the iteration stopped.

Comparison units that are separated from the cohort do no harm: their weight
tends to zero and the estimate has a limit. Nor does a fitted probability close
to one by itself (R ``did`` leaves out a cell as soon as one fitted value
reaches 0.999, Stata ``csdid`` estimates it).
"""

from __future__ import annotations

import numpy as np

#: A cell is tested when a treated unit's fitted probability reaches this. In a
#: separated cell some fitted probability tends to one, so the test cannot miss
#: a fit that was carried to convergence.
OVERLAP_SUSPECT = 0.999


class SeparatedCell(Exception):
    """The covariates separate treated from comparison units in a cell."""


def cohort_is_separated(d: np.ndarray, x: np.ndarray, w: np.ndarray) -> bool:
    """True when some treated unit's propensity score has no value below one.

    Parameters
    ----------
    d : ndarray
        Treatment indicator.
    x : ndarray
        Covariates, without or with a constant.
    w : ndarray
        Unit weights; units of weight zero do not count.

    Returns
    -------
    bool
        False also when the linear program could not decide.
    """
    from ..regression._separation import binary_rows, find_separation

    used = np.asarray(w, dtype=float) > 0
    treated = np.asarray(d, dtype=float)[used] == 1.0
    z = np.asarray(x, dtype=float)[used]
    # In units of each covariate's spread about its mean, so that a covariate
    # far from zero (a year, a population) is not a near-constant column.
    z = z - z.mean(axis=0)
    size = np.abs(z).max(axis=0)
    z = z[:, size > 0] / size[size > 0]
    design = np.column_stack([np.ones(len(z)), z])
    found = find_separation(binary_rows(design, treated.astype(float)), design.shape[1])
    if found is None or not found["separated"]:
        return False
    return bool(np.any(found["strict"][: int(treated.sum())]))
