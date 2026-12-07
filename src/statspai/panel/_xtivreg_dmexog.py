"""Davidson-MacKinnon exogeneity test after ``sp.xtivreg(method='fe')``.

The test of the SSC command ``dmexogxt`` (Baum and Stillman): regress each
endogenous regressor on all the instruments by fixed effects (the within
transform), add the first-stage residuals to the fixed-effects regression
of ``y`` on the original regressors, and test that their coefficients are
jointly zero with the F statistic of that regression. Under the null the
fixed-effects OLS estimator (``xtreg, fe``) is consistent; a rejection says
the endogeneity matters and the IV estimator is needed.

The within-transformed arrays are the ones ``xtivreg`` already built
(``w - w_i. + w..``, constant column included), so the residual degrees
of freedom are those of ``xtreg, fe``: ``N - n - k`` with ``k`` the
slopes of the augmented regression.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats

__all__ = ["dm_exogeneity_fe"]


def _rss(y: np.ndarray, X: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    return float(e @ e)


def _rank(X: np.ndarray) -> int:
    scale = np.sqrt(np.sum(X * X, axis=0))
    cols = X[:, scale > 0] / scale[scale > 0]
    if cols.shape[1] == 0:
        return 0
    s = np.linalg.svd(cols, compute_uv=False)
    return int(np.sum(s > 1e-10 * s.max()))


def dm_exogeneity_fe(
    yw: np.ndarray,
    Zw: np.ndarray,
    Xw: np.ndarray,
    names: Sequence[str],
    endog: Sequence[str],
    n_obs: int,
    n_groups: int,
) -> Dict[str, Any]:
    """The ``dmexogxt`` F test from the within-transformed arrays.

    ``Zw`` holds the regressors (endogenous first, constant last) and
    ``Xw`` the instruments, both after the within transform; ``names``
    labels the columns of ``Zw``.
    """
    tested: List[str] = [v for v in endog if v in names]
    if not tested:
        return {
            "test": "Davidson-MacKinnon test of exogeneity (fixed effects)",
            "error": "no endogenous regressor is left in the model.",
        }
    first = np.column_stack(
        [
            Zw[:, list(names).index(v)]
            - Xw @ np.linalg.lstsq(Xw, Zw[:, list(names).index(v)], rcond=None)[0]
            for v in tested
        ]
    )
    augmented = np.column_stack([Zw, first])
    m = len(tested)
    # slopes of the augmented regression: its rank less the constant
    k_slopes = _rank(augmented) - 1
    df_den = int(n_obs - n_groups - k_slopes)
    rss_u = _rss(yw, augmented)
    rss_r = _rss(yw, Zw)
    stat = ((rss_r - rss_u) / m) / (rss_u / df_den)
    return {
        "test": "Davidson-MacKinnon test of exogeneity (fixed effects)",
        "H0": "OLS fixed effects (xtreg, fe) is consistent",
        "tested": tested,
        "statistic": float(stat),
        "df": (m, df_den),
        "pvalue": float(stats.f.sf(stat, m, df_den)),
    }
