"""Sampling weights in ``sp.match(method="nnmatch", weights=...)``.

The community-contributed Stata command ``nnmatch`` takes ``pweights``;
``teffects nnmatch`` does not. This module holds the two places
where the weights change the matching: the metric, and the number of matches.

The rules
---------
*Metric.* Covariates are centred at their weighted means. The
inverse-variance metric divides by the weighted variance. The Mahalanobis
metric inverts the cross-product of the centred covariates, in which every
unit counts once. See :func:`weighted_metric_transform`.

*Matched set.* ``m`` matches means matches that weigh ``m`` together. The
nearest units are taken one after the other until their weights add up to
the target or just exceed it. All units as close as the last one are used
too. When all available units weigh less than the target, all are used. See
:func:`weighted_neighbour_sets`.

Differences from Stata
----------------------
* *A sum equal to the target.* Stata holds each weight in single precision,
  so 0.7 + 0.2 + 0.1 falls short of 1 there and a further unit is matched.
  With ``dtol > 0`` such a sum has reached the target here. ``dtol=0`` adds
  the weights as Stata does: each single-precision weight, the running total
  after every step and the target are held in a local macro, that is, as
  decimal text of about 16 digits. Even a sum that is exact in binary can
  then fall short.
* *Ties.* Stata stores squared distances in single precision, and units whose
  stored values are equal are tied. That covers covariates on a grid, whose
  equal distances differ in the last bit of a double. With ``dtol > 0`` a tie
  is a difference of at most ``dtol`` between distances. ``dtol=0`` compares
  the stored values as Stata does.
* *Constant covariate.* Stata's default metric ignores it; here it is an
  error, as is any singular Mahalanobis metric (an error in Stata as well).

Provenance
----------
Written clean-room on 2026-12-29. The sources were:

* the ``nnmatch`` help file: the metrics, the treatment of ties, and the
  rule that with weights the closest units are chosen "such that their
  summed weights are equal to or just exceed" ``m``;
* ``nnmatch`` under Stata 18 MP run as a black box, reading only its
  displayed output, ``e()`` and the dataset saved by ``keep()``. The saved
  distances fix the two variance formulas. How the weights are added was
  inferred from 860 one-unit designs, most with weights that sum to ``m``;
  ``dtol=0`` gives Stata's number of matches in all of them. That the
  target of the variance step is rounded too was inferred from 600 random
  datasets with ``robust()``; estimate and standard error agree in all.
  That ties are judged on squared distances in single precision was inferred
  from the storage type of ``dist`` and from 60 random datasets, 20 of them
  on a grid, fitted with 24 option sets each. With ``dtol=0``, 1,420 of the
  1,440 runs agree to 1e-6. In 15 of the others an ``exact()`` cell is too
  light, where Stata goes outside the cell. The last 5 are one dataset with
  two squared distances a relative 1.3e-7 apart, and are not resolved;
* Stata's ``local`` run as a black box on 9,000 numbers between 1e-12 and
  1e15, which gave the digits a macro keeps. :func:`_as_macro` returns the
  same double for each of them;
* the previous StatsPAI module, called as a black box on 16,000 random
  inputs (233,000 matched sets). On the same transformed covariates the
  matched sets are identical for ``dtol > 0``; ``dtol=0`` now follows Stata
  more closely. The transform differs in two ways. Constant or collinear
  covariates are always refused, where the previous module could return
  rounding noise. And the Mahalanobis factor comes from a QR decomposition,
  which loses fewer digits when a covariate varies little around a large mean.

Neither ``nnmatch.ado`` nor the source of the previous module was read.

References
----------
[@abadie2006large]
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Context, Decimal
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

# Rows of the distance table held in memory at once.
_BLOCK = 256
# The matched set of a unit is searched among this many nearest units first.
_FIRST_LOOK = 32
# A total this close to the target (relative) has reached it.
_WEIGHT_TOL = 1e-9
# A centred column this small next to its own values is constant.
_CONSTANT_TOL = 1e-13
# A column with this little left after the others are partialled out is
# a linear combination of them.
_COLLINEAR_TOL = 1e-8
# Twice a bound on what one weight adds to the gap between Stata's running
# total and the exact one, relative to max(1, total). See ``_reach``.
_STEP_ERROR = 4e-15
_EXACT = Context(prec=60)


@lru_cache(maxsize=65536)
def _as_macro(value: float) -> float:
    """``value`` after ``local a = value`` in Stata.

    A macro is text. It holds 16 significant digits of a number of 1 or
    more, 16 decimals of one between 1e-4 and 1, and 12 significant digits
    below that, with halves rounded up.
    """
    if value == 0 or not np.isfinite(value):
        return value
    number = Decimal(value)
    size = abs(value)
    if 1e-4 <= size < 1:
        last = -16
    else:
        last = number.adjusted() - (15 if size >= 1 else 11)
    unit = Decimal(1).scaleb(last)
    return float(number.quantize(unit, rounding=ROUND_HALF_UP, context=_EXACT))


def _short(values: np.ndarray) -> bool:
    """Whether ``values`` and their sums stay exact when held in macros.

    Multiples of 1/1024 have at most ten decimals. With weights and target
    below 1e5 no total passes 2e5 before the target is reached, so sixteen
    digits hold all of it.
    """
    small = bool(np.all(np.abs(values) < 1e5))
    scaled = values * 1024.0
    return small and bool(np.all(scaled == np.round(scaled)))


def _macro_reach(dist: np.ndarray, weight: np.ndarray, target: float) -> float:
    """:func:`_reach` for one row, with every number held in a macro."""
    goal = _as_macro(target)
    total = 0.0
    for j in np.argsort(dist, kind="stable"):
        if dist[j] == np.inf:
            break
        total = _as_macro(total + _as_macro(float(weight[j])))
        if total >= goal:
            return float(dist[j])
    return float("inf")


def _centred(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``X`` minus its weighted column means; constant columns become zero."""
    dev: np.ndarray = X - (w @ X) / w.sum()
    size = np.max(np.abs(X), axis=0, initial=0.0)
    flat = np.max(np.abs(dev), axis=0, initial=0.0) <= _CONSTANT_TOL * size
    dev[:, flat] = 0.0
    return dev


def _inverse_factor(dev: np.ndarray) -> Optional[np.ndarray]:
    """Lower-triangular ``L`` with ``L L' = (dev'dev / (n - 1))^{-1}``.

    Works on the scaled columns of ``dev``, never on the cross-product, so
    the units of the covariates do not matter. ``None`` when a column is
    constant or a linear combination of the others.
    """
    n, k = dev.shape
    if n <= k:
        return None
    norm = np.sqrt(np.sum(dev**2, axis=0))
    if not np.all(np.isfinite(norm)) or np.any(norm <= 0):
        return None
    # QR of the columns in reverse order; reversing back turns the upper
    # triangle of the inverse into a lower one.
    r = np.linalg.qr((dev / norm)[:, ::-1], mode="r")
    pivot = np.diag(r)
    if np.any(np.abs(pivot) <= _COLLINEAR_TOL):
        return None
    low = np.linalg.inv(r)[::-1, ::-1] * np.sign(pivot[::-1])
    return np.asarray(low * np.sqrt(n - 1.0) / norm[:, None])


def weighted_metric_transform(X: np.ndarray, metric: str, w: np.ndarray) -> np.ndarray:
    """Transform covariates so Euclidean distance is the weighted metric.

    Parameters
    ----------
    X : ndarray of shape (n, k)
        Matching covariates of both arms.
    metric : {'mahalanobis', 'ivariance', 'euclidean'}
        ``'euclidean'`` leaves ``X`` as it is. ``'ivariance'`` divides each
        column by its weighted standard deviation. Any other value is read
        as ``'mahalanobis'``; the caller validates the name.
    w : ndarray of shape (n,)
        Sampling weights. Only their ratios matter.

    Returns
    -------
    ndarray of shape (n, k)
        ``X`` itself for ``'euclidean'``, otherwise a new array.

    Raises
    ------
    MethodIncompatibility
        If the metric is undefined: a constant covariate, or, for
        ``'mahalanobis'``, covariates that are collinear.

    Notes
    -----
    With ``m`` the weighted mean and ``p_i = w_i / sum(w)``:

    * ``'ivariance'`` uses ``n / (n - 1) * sum_i p_i (x_i - m)^2``;
    * ``'mahalanobis'`` uses the inverse of
      ``sum_i (x_i - m)(x_i - m)' / (n - 1)``. The weights enter through the
      mean only. Stata's matrix has this shape too; its divisor is ``n``,
      which rescales all distances alike and changes no matched set.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [2.0]])
    >>> Z = weighted_metric_transform(X, "ivariance", np.ones(2))
    >>> round(float(Z[1, 0] - Z[0, 0]), 6)
    1.414214
    """
    if metric == "euclidean":
        return X
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.shape[1] == 0:
        return np.array(X)
    dev = _centred(X, w)
    if metric == "ivariance":
        n = X.shape[0]
        var = (w @ dev**2) / w.sum() * (n / max(n - 1.0, 1.0))
        if not np.all(var > 0):
            raise MethodIncompatibility(
                "nnmatch(weights=): a matching covariate has zero weighted "
                "variance, so the inverse-variance metric is undefined.",
                recovery_hint="Drop the constant covariate.",
            )
        return np.asarray(X / np.sqrt(var))
    factor = _inverse_factor(dev)
    if factor is None:
        raise MethodIncompatibility(
            "nnmatch(weights=): the covariance matrix of the matching "
            "covariates (centred at their weighted means) is singular, so "
            "the Mahalanobis metric is undefined.",
            recovery_hint=(
                "Drop collinear covariates, or use metric='ivariance' / 'euclidean'."
            ),
        )
    return np.asarray(X @ factor)


def counted_weights(w: np.ndarray, dtol: float) -> np.ndarray:
    """Weights as they are added up towards the target.

    Parameters
    ----------
    w : ndarray
        Weights.
    dtol : float
        Tolerance of the matching. Above zero the weights are used as they
        are, and :func:`weighted_neighbour_sets` forgives the rounding of
        their sum. At zero each weight is rounded to single precision, the
        way the Stata command stores it; the matching then adds them the way
        that command does.

    Returns
    -------
    ndarray
        ``w`` itself, or its single-precision values stored as float64.

    Examples
    --------
    >>> import numpy as np
    >>> float(counted_weights(np.array([0.5, 0.7]), 0.0).sum()) < 1.2
    True
    """
    if dtol > 0:
        return w
    return np.asarray(w, dtype=np.float32).astype(np.float64)


def _reach(
    dist: np.ndarray, weight: np.ndarray, target: np.ndarray, look: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Distance at which each row's nearest units first weigh the target.

    ``dist`` is one block of the distance table, ``inf`` for units that may
    not be used. ``look`` is how many nearest units to try before sorting
    whole rows. Returns the distances, ``inf`` when all units together weigh
    less, and a flag for rows in which some partial sum is so close to the
    target that Stata's rounding could decide differently.

    The flag is safe. Rounding a number ``v`` to a macro moves it by at most
    5e-16 max(1, v), and the addition by less. Each unit rounds twice, so
    after ``j`` units the two totals differ by less than ``j`` times half of
    ``_STEP_ERROR``, and the target adds less than one more step.
    """
    m, n = dist.shape
    out = np.full(m, np.inf)
    close = np.zeros(m, dtype=bool)
    rows = np.arange(m)
    while rows.size:
        near = dist if rows.size == m else dist[rows]
        if look < n:
            idx = np.argpartition(near, look - 1, axis=1)[:, :look]
            near = np.take_along_axis(near, idx, axis=1)
            order = np.argsort(near, axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
        else:
            idx = order = np.argsort(near, axis=1, kind="stable")
        total = np.cumsum(weight[idx], axis=1)
        goal = target[rows, None]
        enough = total >= goal
        steps = np.arange(2, idx.shape[1] + 2)
        slack = _STEP_ERROR * steps * np.maximum(1.0, np.maximum(total, goal))
        close[rows] |= (np.abs(total - goal) <= slack).any(axis=1)
        hit = enough.any(axis=1)
        at = enough.argmax(axis=1)[hit]
        out[rows[hit]] = near[np.flatnonzero(hit), order[hit, at]]
        if look >= n:
            break
        rows = rows[~hit]
        look *= 8
    return out, close


def weighted_neighbour_sets(
    Xw_rows: np.ndarray,
    Xw_pool: np.ndarray,
    need: np.ndarray,
    w_pool: np.ndarray,
    dtol: float,
    *,
    exact_rows: Optional[np.ndarray] = None,
    exact_pool: Optional[np.ndarray] = None,
    caliper: Optional[float] = None,
) -> List[np.ndarray]:
    """Nearest pool units whose weights add up to a target, for each row.

    Parameters
    ----------
    Xw_rows, Xw_pool : ndarray of shape (m, k) and (n, k)
        Transformed covariates of the units to match and of the units they
        may be matched with (:func:`weighted_metric_transform`).
    need : ndarray of shape (m,)
        Target weight of each row.
    w_pool : ndarray of shape (n,)
        Weights of the pool units.
    dtol : float
        Pool units at most ``dtol`` farther away than the unit that reaches
        the target are tied with it. Zero selects the arithmetic of the
        Stata command, for the distances and for the weights (see the
        Notes).
    exact_rows, exact_pool : ndarray of shape (m,) and (n,), optional
        Cell codes. A row uses only pool units with its own code. Both are
        needed; one alone has no effect.
    caliper : float, optional
        Largest distance allowed (inclusive).

    Returns
    -------
    list of ndarray of int
        Per row, the matched pool positions in ascending order. Empty when
        no pool unit qualifies.

    Notes
    -----
    The pool units are taken from the nearest outwards until their weights
    add up to ``need`` or more. Every unit tied with the last one taken is
    used too. If all usable units together weigh less than ``need``, all of
    them are the matched set. Above ``dtol=0`` a sum within a relative 1e-9
    of the target has reached it, so 0.7 + 0.2 + 0.1 is 1. At ``dtol=0`` the
    single-precision weights, their running total and the target are rounded
    the way a Stata macro rounds them, and there is no tolerance. Units are
    then ranked, and tied, by squared distance in single precision. The
    caliper is compared in double precision for every ``dtol``.

    Examples
    --------
    >>> import numpy as np
    >>> pool = np.array([[1.0], [2.0], [3.0]])
    >>> sets = weighted_neighbour_sets(
    ...     np.zeros((1, 1)), pool, np.ones(1), np.array([0.5, 0.5, 1.0]), 1e-8
    ... )
    >>> sets[0].tolist()
    [0, 1]
    """
    m, n = Xw_rows.shape[0], Xw_pool.shape[0]
    if n == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(m)]
    weight = counted_weights(np.asarray(w_pool, dtype=float), dtol)
    target = np.asarray(need, dtype=float)
    if dtol > 0:
        target = target - _WEIGHT_TOL * np.abs(target)
    limit = np.inf if caliper is None else float(caliper)
    by_cell = exact_rows is not None and exact_pool is not None
    # Integers and the like lose no digit in a macro: the plain sum is exact.
    in_macros = dtol <= 0 and not (_short(weight) and _short(target))

    out: List[np.ndarray] = []
    for start in range(0, m, _BLOCK):
        block = slice(start, start + _BLOCK)
        gap = Xw_rows[block][:, None, :] - Xw_pool[None, :, :]
        square = np.einsum("ijk,ijk->ij", gap, gap)
        dist = np.sqrt(square)
        usable = dist <= limit  # False for a missing distance
        if dtol <= 0:
            # Stata ranks squared distances stored in single precision.
            dist = square.astype(np.float32).astype(np.float64)
        if by_cell:
            assert exact_rows is not None and exact_pool is not None
            usable &= exact_rows[block][:, None] == exact_pool[None, :]
        dist[~usable] = np.inf
        edge, close = _reach(dist, weight, target[block], _FIRST_LOOK)
        if in_macros:
            for i in np.flatnonzero(close):
                edge[i] = _macro_reach(dist[i], weight, float(target[start + i]))
        chosen = usable & (dist <= edge[:, None] + dtol)
        out.extend(np.flatnonzero(row) for row in chosen)
    return out
