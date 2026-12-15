"""Three-cell weighting and cluster-robust standard errors for ``sp.drdid``.

``est_method='ipw_cells'`` is inverse probability weighting on repeated
cross-sections with one propensity model per comparison cell. The
post-period treated rows are the target population. For each of the three
other treatment x period cells a logit of "target row" against "cell row"
is fit on the rows of those two cells, and the cell is averaged with the
odds ``p / (1 - p)``, normalised to sum to one. The effect on the treated
is the difference-in-differences of the target mean and the three weighted
means. ``est_method='ipw'`` instead uses one model of treatment status for
both periods, which needs the covariate distribution within a treatment
group to be the same in the two periods; the three-cell version does not.

Conventions of R ``causalweight::didweight`` (1.1.6), established by
running it on chosen inputs, not from its source:

- the propensity model is a logit (the help page says probit);
- a cell row is dropped when its score is above ``1 - trim``; target rows
  above that level are reported in ``ntrimmed`` but stay in the target
  mean. ``trim_level`` here is ``1 - trim``;
- its standard error is a bootstrap over rows, or over clusters. Here it
  is the influence function, summed within clusters when ``cluster=`` is
  given.

References
----------
[@abadie2005semiparametric]
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._dr_common import HajekMean, logit_fit, logit_influence, se_from_influence
from ._rcs import _cell, _prepare, _require_identified, _Sample

#: The comparison cells ``(d, post)`` and their sign in the estimate.
_CELLS: Tuple[Tuple[int, int, float], ...] = ((1, 0, -1.0), (0, 1, -1.0), (0, 0, 1.0))


class _CellsEstimate(NamedTuple):
    """ATT, standard error, influence function, and rows dropped per cell."""

    att: float
    se: float
    influence: np.ndarray
    trimmed: Dict[str, int]


def _weighted_cell(
    s: _Sample, dd: int, tt: int, trim_level: float
) -> Tuple[float, np.ndarray, int]:
    """Odds-weighted mean of one comparison cell, its influence, rows cut."""
    target, cell = _cell(s, 1, 1), _cell(s, dd, tt)
    use = target | cell
    w = np.where(use, s.w, 0.0)
    flag = target.astype(float)
    try:
        coef, p = logit_fit(flag, s.x, w)
        odds = np.exp(np.where(cell, s.x @ coef, 0.0))
        influence_coef = logit_influence(s.x, flag, w, p)
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "drdid: the propensity model of post-period treated rows against "
            f"the (d={dd}, post={tt}) cell is singular.",
            recovery_hint="Remove covariates that are collinear or that "
            "separate the two cells perfectly.",
            diagnostics={"cell": [dd, tt]},
        ) from exc
    keep = cell & (p <= trim_level)
    if not np.any(keep & (s.w > 0)):
        raise DataInsufficient(
            f"drdid: trim_level={trim_level} drops every row of the (d={dd}, "
            f"post={tt}) cell.",
            recovery_hint="Raise trim_level=, or use fewer covariates.",
            diagnostics={"cell": [dd, tt], "trim_level": trim_level},
        )
    a = np.where(keep, s.w * odds, 0.0)
    mean = HajekMean(a, s.y)
    grad = mean.grad_through_a(a[:, None] * s.x)
    influence = mean.influence + influence_coef @ grad
    return mean.theta, influence, int(np.sum(cell & ~keep))


def ipw_cells_rc(
    y: Any,
    post: Any,
    d: Any,
    covariates: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    trim_level: float = 0.995,
) -> _CellsEstimate:
    """Weight each comparison cell to the post-period treated rows.

    Parameters
    ----------
    y, post, d : array-like
        Outcome, 0/1 period and 0/1 group, one value per row.
    covariates : ndarray, optional
        Covariate matrix without an intercept.
    weights : ndarray, optional
        Observation weights, used in the logits and in every mean.
    trim_level : float, default 0.995
        Comparison rows with a score above this value are dropped.

    Returns
    -------
    _CellsEstimate
    """
    s = _prepare(y, post, d, covariates, weights)
    _require_identified(
        s, ((1, 1), (1, 0), (0, 1), (0, 0)), "the three propensity models"
    )
    target = HajekMean(np.where(_cell(s, 1, 1), s.w, 0.0), s.y)
    att, influence = target.theta, target.influence.copy()
    trimmed: Dict[str, int] = {}
    for dd, tt, sign in _CELLS:
        theta, inf, cut = _weighted_cell(s, dd, tt, trim_level)
        att += sign * theta
        influence += sign * inf
        trimmed[f"d={dd}, post={tt}"] = cut
    return _CellsEstimate(float(att), se_from_influence(influence), influence, trimmed)


def cluster_se(influence: np.ndarray, codes: np.ndarray) -> Tuple[float, int]:
    """``sqrt(sum_g (sum_{i in g} IF_i)^2) / n`` and the number of clusters.

    No small-sample factor, as Stata ``drdid, cluster()``.
    """
    sums = np.bincount(np.asarray(codes, dtype=int), weights=influence)
    return float(np.sqrt(np.sum(sums**2)) / influence.shape[0]), int(sums.shape[0])


def cluster_codes(values: Any, name: str) -> np.ndarray:
    """Integer cluster codes; refuse missing identifiers and one cluster."""
    codes, levels = pd.factorize(pd.Series(values), use_na_sentinel=True)
    if np.any(codes < 0):
        raise MethodIncompatibility(
            f"drdid: the cluster column {name!r} has "
            f"{int(np.sum(codes < 0))} missing value(s) in the estimation "
            "sample.",
            recovery_hint="Drop those rows or fill in the cluster identifier.",
            diagnostics={"cluster": name, "n_missing": int(np.sum(codes < 0))},
        )
    if len(levels) < 2:
        raise DataInsufficient(
            f"drdid: cluster={name!r} has a single cluster; a cluster-robust "
            "standard error needs at least two.",
            recovery_hint="Cluster on a variable with more levels.",
            diagnostics={"cluster": name, "n_clusters": int(len(levels))},
        )
    return np.asarray(codes, dtype=int)
