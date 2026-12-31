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

Some of the endogenous regressors can be tested alone
(:func:`dm_exogeneity_subset`, ``dmexogxt varlist``): their first-stage
residuals are added to the *IV* fixed-effects regression, in which the
other endogenous regressors stay instrumented, and the Wald statistic of
the added terms is compared with a chi-squared. Davidson and MacKinnon
[@davidson1989testing].
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import numpy as np

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import MethodIncompatibility

__all__ = ["dm_exogeneity_fe", "dm_exogeneity_subset"]


def _rss(y: np.ndarray, X: np.ndarray) -> float:
    beta = _lstsq(X, y, rcond=None)[0]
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
            - Xw @ _lstsq(Xw, Zw[:, list(names).index(v)], rcond=None)[0]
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
        # triangular factor of [y, regressors, instruments]: every
        # regression among these columns is the same on it, so the subset
        # tests need nothing else from the sample
        "factor": np.linalg.qr(np.column_stack([yw, Zw, Xw]), mode="r"),
        "names": list(names),
        "df_within": int(n_obs - n_groups),
    }


def dm_exogeneity_subset(
    dm: Dict[str, Any], variables: Union[str, Sequence[str]]
) -> Dict[str, Any]:
    """Test of some endogenous regressors, the others instrumented.

    ``dm`` is the dictionary of :func:`dm_exogeneity_fe`. The statistic is
    chi-squared with one degree of freedom per tested variable; the full
    set gives the F test of :func:`dm_exogeneity_fe`, as ``dmexogxt`` does.
    """
    wanted = [variables] if isinstance(variables, str) else list(variables)
    wanted = list(dict.fromkeys(wanted))
    unknown = [v for v in wanted if v not in dm["tested"]]
    if unknown or not wanted:
        raise MethodIncompatibility(
            f"Davidson-MacKinnon test: {unknown or 'an empty list'} is not among "
            f"the endogenous regressors of the fit, {dm['tested']}.",
            recovery_hint="Name endogenous regressors of sp.xtivreg in variables=.",
        )
    if set(wanted) == set(dm["tested"]):
        return dm
    names, R = dm["names"], dm["factor"]
    y = R[:, 0]
    W = R[:, 1 : 1 + len(names)]
    X = R[:, 1 + len(names) :]
    tested = W[:, [names.index(v) for v in wanted]]
    first = tested - X @ _lstsq(X, tested, rcond=None)[0]
    augmented = np.column_stack([W, first])
    instruments = np.column_stack([X, first])
    fitted = instruments @ _lstsq(instruments, augmented, rcond=None)[0]
    b = _lstsq(fitted, y, rcond=None)[0]
    e = y - augmented @ b
    df = dm["df_within"] - (_rank(augmented) - 1)
    V = float(e @ e) / df * _pinv(fitted.T @ fitted)
    q = len(wanted)
    stat = float(b[-q:] @ np.linalg.solve(V[-q:, -q:], b[-q:]))
    return {
        "test": dm["test"],
        "H0": f"{', '.join(wanted)} can be treated as exogenous",
        "tested": wanted,
        "statistic": stat,
        "df": (q, None),
        "pvalue": float(stats.chi2.sf(stat, q)),
    }
