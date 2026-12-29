"""Joint Wald tests whose covariance may be singular.

A cluster-robust covariance has at most as many independent directions as
there are clusters (one fewer when the scores add up to zero), so with fewer
clusters than restrictions ``R V R'`` has no inverse. ``np.linalg.solve``
seldom says so: it returns a statistic of 1e18 or a negative one. A
pseudo-inverse referred to the full degrees of freedom is no test either.

The reference programs do one of two things there, and a caller picks the one
its own reference does:

* Stata's ``test`` (also behind the header of ``ivregress``, ``xtivreg``,
  ``stcox``, ``ivprobit``) keeps as many restrictions as the rank allows and
  counts those: :func:`wald_or_drop`;
* a model test in the header of ``regress``, ``xtreg``, ``slogit``,
  ``mestreg`` ... is left blank: :func:`wald_or_nan`.

Efficient GMM weights by the inverse of such a matrix, and Stata's ``gmm``
then uses as many moments as the rank allows: :func:`efficient_weight`.

With a covariance of full rank both are ``diff' V^{-1} diff``, computed by one
``np.linalg.solve``.

A variance that is zero in exact arithmetic comes out as 1e-30, not as zero:
the dummies of the cluster variable have one, and the event time of a cohort
that is a single cluster. It has to be told from a small variance, and only a
quantity in the same unit can do that, the restriction's own size. See
``ROUNDING``.
"""

from __future__ import annotations

import warnings
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .._default_change import external_stacklevel
from ..exceptions import DataInsufficient

__all__ = [
    "ROUNDING",
    "JointWald",
    "efficient_weight",
    "is_singular",
    "testable_restrictions",
    "wald_or_drop",
    "wald_or_nan",
]


#: Share of its own variance below which a restriction counts as a
#: combination of the others.
_CUT = 5e-12

#: Variance, relative to the squared size of the restriction, at or below which
#: it is rounding error: a t ratio above 3e9. Stata's ``test`` drops a
#: restriction whose variance is below 1e-19 in the units of the data; this is
#: the same cut for an effect of size one, whatever the units.
ROUNDING = 1e-19


class JointWald(NamedTuple):
    """A Wald statistic, the number of restrictions in it, those left out."""

    statistic: float
    df: int
    dropped: List[int]  # positions, counted from 1


def testable_restrictions(
    meat: np.ndarray,
    size: Optional[np.ndarray] = None,
    same_unit: bool = False,
) -> List[int]:
    """Indices of the restrictions whose joint covariance has full rank.

    Restrictions enter by the largest variance left after those already in,
    which is the order in which Stata's ``test`` keeps them; of equal ones the
    first stays. The rest are exact combinations of these. The cut of 5e-12 of
    a restriction's own variance lies between rounding error in cluster
    variances (at most 1e-12) and the powers of a calendar year up to the cube
    (2e-11).

    ``size`` is the magnitude of the numbers each restriction is made of, in
    its own unit (``|b|``, or ``|R| |b| + |r|``). A variance that is rounding
    error next to it counts as zero. Without ``size`` only an exact zero does.

    ``same_unit`` says that all restrictions are in one unit, as the effects
    by event time are, so that the cut can be a share of the largest variance.
    Rounding error in a covariance goes with its largest entries, and an
    effect estimated from one cohort can have a variance a million times
    smaller. In simulated panels with 3 to 8 clusters the rounding error was
    below 1e-13 of the largest variance and the smallest real one above 1e-6.
    """
    left = np.array(meat, dtype=float)
    own = np.diag(left).copy()
    if size is not None:
        own[own <= ROUNDING * np.asarray(size, dtype=float).ravel() ** 2] = 0.0
    cut = _CUT * (np.full_like(own, own.max(initial=0.0)) if same_unit else own)
    if _clearly_full_rank(left, own, cut):
        return list(range(len(own)))
    at = np.flatnonzero(own > 0)
    kept: List[int] = []
    left = left[np.ix_(at, at)]
    while True:
        more = np.diag(left) > cut[at]
        at, left = at[more], left[np.ix_(more, more)]
        if not at.size:
            return sorted(kept)
        # equal variances (x1 + x2 = 1 makes them so) differ by rounding only:
        # the first one is kept on every platform
        rest_var = np.diag(left)
        j = int(np.flatnonzero(rest_var >= (1.0 - 1e-9) * rest_var.max())[0])
        kept.append(int(at[j]))
        left = left - np.outer(left[:, j], left[j]) / left[j, j]
        rest = np.arange(at.size) != j
        at, left = at[rest], left[np.ix_(rest, rest)]


def _clearly_full_rank(V: np.ndarray, own: np.ndarray, cut: np.ndarray) -> bool:
    """Whether every restriction keeps more variance than ``cut`` given all others.

    ``1 / (C^-1)_jj`` is the share of variance j keeps given all the others,
    the least it can keep at any step of the search above. This settles the
    usual case by one factorisation.
    """
    if not (own > 0).all():
        return False
    scale = np.sqrt(own)
    try:
        half = np.linalg.inv(np.linalg.cholesky(V / np.outer(scale, scale)))
    except np.linalg.LinAlgError:
        return False
    return bool((np.sum(half**2, axis=0) * cut < 0.1 * own).all())


def _statistic(diff: np.ndarray, V: np.ndarray, kept: Sequence[int]) -> float:
    if len(kept) < len(diff):
        diff, V = diff[list(kept)], V[np.ix_(kept, kept)]
    return float(diff @ np.linalg.solve(V, diff))


def wald_or_drop(
    diff: np.ndarray,
    V: np.ndarray,
    what: str,
    *,
    names: Optional[Sequence[object]] = None,
    warn: bool = True,
    size: Optional[np.ndarray] = None,
    same_unit: bool = False,
) -> JointWald:
    """Wald test of as many restrictions as the rank of ``V`` allows.

    ``what`` opens the warning, e.g. ``"sp.event_study: the pre-trend test"``.
    ``names`` labels the restrictions in it (their positions otherwise). The
    degrees of freedom are those of the restrictions kept. A covariance with
    missing or infinite entries, or one without any variance, gives NaN.
    ``size`` and ``same_unit`` are those of :func:`testable_restrictions`;
    ``size`` is ``|diff|`` by default, pass it when ``diff`` is a difference of
    larger numbers.
    """
    diff = np.asarray(diff, dtype=float).ravel()
    V = np.asarray(V, dtype=float).reshape(diff.size, diff.size)
    q = diff.size
    if q == 0 or not (np.isfinite(V).all() and np.isfinite(diff).all()):
        return JointWald(float("nan"), q, [])
    kept = testable_restrictions(V, np.abs(diff) if size is None else size, same_unit)
    dropped = [i + 1 for i in range(q) if i not in kept]
    if dropped and warn:
        labels = [str(names[i - 1]) for i in dropped] if names is not None else dropped
        tail = (
            f"{labels} are left out, as Stata's test does, and the result "
            f"tests the other {len(kept)}."
            if kept
            else "None can be tested."
        )
        warnings.warn(
            f"{what}: the covariance of the {q} restrictions is singular (it "
            f"supports {len(kept)} of them), so they cannot all be tested "
            f"jointly; typically there are fewer clusters than restrictions. "
            f"{tail}",
            RuntimeWarning,
            stacklevel=external_stacklevel(),
        )
    if not kept:
        return JointWald(float("nan"), 0, dropped)
    return JointWald(_statistic(diff, V, kept), len(kept), dropped)


def is_singular(
    V: np.ndarray, size: Optional[np.ndarray] = None, same_unit: bool = False
) -> bool:
    """Whether a finite covariance has a restriction without own variance.

    ``size`` and ``same_unit`` as in :func:`testable_restrictions`.
    """
    V = np.asarray(V, dtype=float)
    if not np.isfinite(V).all():
        return False
    return len(testable_restrictions(V, size, same_unit)) < len(V)


def wald_or_nan(diff: np.ndarray, V: np.ndarray, what: Optional[str] = None) -> float:
    """Wald statistic that all of ``diff`` is zero, NaN when ``V`` is singular.

    With ``what`` the missing statistic is explained by a warning.
    """
    diff = np.asarray(diff, dtype=float).ravel()
    V = np.asarray(V, dtype=float).reshape(diff.size, diff.size)
    if diff.size == 0 or not (np.isfinite(V).all() and np.isfinite(diff).all()):
        return float("nan")
    kept = testable_restrictions(V, np.abs(diff))
    if len(kept) < diff.size:
        if what is not None:
            warnings.warn(
                f"{what} is not reported: the covariance of its {diff.size} "
                f"coefficients is singular (it supports {len(kept)} of them); "
                "typically there are fewer clusters than coefficients.",
                RuntimeWarning,
                stacklevel=external_stacklevel(),
            )
        return float("nan")
    return _statistic(diff, V, kept)


def efficient_weight(
    S: np.ndarray, n_params: int, what: str, *, size: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, int]:
    """``S^{-1}`` over the moments a singular ``S`` can weight, and their number.

    ``S`` is the covariance of the moments. With fewer clusters than moments
    it has no inverse; Stata's ``gmm`` and ``ivpoisson gmm`` then weight a
    subset of the moments, chosen as :func:`testable_restrictions` does, and
    count the overidentifying restrictions among those. Fewer usable moments
    than parameters leave nothing to estimate from and are refused. ``size``
    is that of :func:`testable_restrictions`: a moment whose sum over every
    cluster is zero, such as the dummy of a cluster, has a variance of
    rounding error.
    """
    S = np.asarray(S, dtype=float)
    q = S.shape[0]
    kept = testable_restrictions(S, size) if np.isfinite(S).all() else list(range(q))
    if len(kept) == q:
        return np.asarray(np.linalg.inv(S)), q
    if q == n_params:  # exactly identified: the weight does not matter
        return np.eye(q), q
    if len(kept) < n_params:
        raise DataInsufficient(
            f"{what}: the covariance of the {q} moments has rank {len(kept)}, "
            f"too little to weight them for {n_params} parameters; typically "
            "there are fewer clusters than moments.",
            recovery_hint="Use one-step estimation (its weight does not need "
            "this covariance), fewer moments, or more clusters.",
            diagnostics={"n_moments": q, "rank": len(kept), "n_params": n_params},
        )
    out = [i + 1 for i in range(q) if i not in kept]
    warnings.warn(
        f"{what}: the covariance of the {q} moments is singular (rank "
        f"{len(kept)}); typically there are fewer clusters than moments. "
        f"The efficient weight uses {len(kept)} of them, as Stata's gmm "
        f"does, and leaves out {out}. The estimate depends on that choice; "
        "one-step estimation does not.",
        RuntimeWarning,
        stacklevel=external_stacklevel(),
    )
    W = np.zeros_like(S)
    W[np.ix_(kept, kept)] = np.linalg.inv(S[np.ix_(kept, kept)])
    return W, len(kept)
