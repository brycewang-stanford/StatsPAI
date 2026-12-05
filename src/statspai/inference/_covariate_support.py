"""Model-free check of covariate overlap for the weighting estimators.

A fitted propensity score can hide a lack of overlap: a logit fitted to a
region where every unit is treated smooths over it, so the scores stay
inside (0, 1) and score-based diagnostics (extreme scores, effective sample
size) do not fire. This check looks at the covariates instead.

Each covariate is cut into quantile bins of the pooled sample (one bin per
value for a covariate with few distinct values). A target unit whose bin
holds no unit of the comparison arm has nothing to be compared with on
that covariate. The statistic is the share of target units in such bins:
treated units without controls for the ATT, controls without treated units
for the ATC, and the larger of the two for the ATE.

Bins hold at least ``MIN_PER_BIN`` units, so the check is coarse in small
samples, and it is univariate: a gap that only shows in a combination of
covariates is not detected. A share of zero does not prove overlap.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

#: Smallest number of pooled units per quantile bin. 50 kept the false-alarm
#: rate at zero on valid data with propensities up to about 0.9 (logit slope
#: 1 on a standard normal covariate, n from 100 to 2000, 50 seeds each).
MIN_PER_BIN = 50

#: At most this many bins per covariate.
MAX_BINS = 20

#: A share of target units at or above this level draws a warning.
WARN_SHARE = 0.05


def _bin_codes(x: np.ndarray) -> np.ndarray:
    n = len(x)
    k = int(min(MAX_BINS, max(2, n // MIN_PER_BIN)))
    values = np.unique(x)
    if len(values) <= k:
        return np.searchsorted(values, x)
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, k + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right")


def _share_unmatched(
    x: np.ndarray, codes: np.ndarray, target: np.ndarray
) -> Optional[Dict[str, float]]:
    if not target.any() or target.all():
        return None
    ref_counts = np.bincount(codes[~target], minlength=int(codes.max()) + 1)
    lonely = target & (ref_counts[codes] == 0)
    if not lonely.any():
        return {"share": 0.0}
    return {
        "share": float(lonely.sum() / target.sum()),
        "n_units": int(lonely.sum()),
        "value_min": float(x[lonely].min()),
        "value_max": float(x[lonely].max()),
    }


def covariate_support_gap(
    X: np.ndarray, names: Sequence[str], T: np.ndarray, estimand: str
) -> Optional[Dict[str, object]]:
    """Worst covariate by share of target units with no comparison unit.

    Parameters
    ----------
    X : ndarray, shape (n, p)
        Covariates.
    names : sequence of str
        Column names of ``X``.
    T : ndarray, shape (n,)
        Treatment indicator (0 / 1).
    estimand : str
        ``'ATT'``, ``'ATC'`` or ``'ATE'``; any other estimand returns None
        (the overlap estimands target the region of common support).

    Returns
    -------
    dict or None
        ``covariate``, ``share``, ``side`` (which arm lacks comparison
        units), ``n_units``, ``value_min`` / ``value_max`` of those units
        and ``n_bins``; None when no target unit lacks a comparison unit.
    """
    sides: List[str]
    if estimand == "ATT":
        sides = ["treated"]
    elif estimand == "ATC":
        sides = ["control"]
    elif estimand == "ATE":
        sides = ["treated", "control"]
    else:
        return None
    treated = np.asarray(T) == 1
    worst: Optional[Dict[str, object]] = None
    for j, name in enumerate(names):
        x = np.asarray(X[:, j], dtype=float)
        codes = _bin_codes(x)
        for side in sides:
            res = _share_unmatched(x, codes, treated if side == "treated" else ~treated)
            if res is None or res["share"] <= 0.0:
                continue
            if worst is None or res["share"] > worst["share"]:  # type: ignore[operator]
                worst = {
                    "covariate": str(name),
                    "side": side,
                    "n_bins": int(codes.max()) + 1,
                    **res,
                }
    return worst
