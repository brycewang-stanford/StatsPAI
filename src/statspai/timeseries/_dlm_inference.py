"""Standard errors of the ``sp.dlm`` variances and its ``tidy`` table.

Private to :mod:`statspai.timeseries.dlm`.

The maximum-likelihood variances are searched on the log scale. Their
standard errors are the observed information (OIM): the inverse of a
numerical Hessian of the negative log likelihood in the log variances,
mapped to the variances by the delta method (``se(v) = v * se(log v)``).
At an interior maximum this is the same as the Hessian in the variances
themselves, which is what Stata's ``ucm`` and ``sspace`` report. A variance
estimated at zero sits on the boundary: it has no standard error and the
others are computed holding it at zero.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from . import _smooth_derivs as _sd
from ._statespace_core import hessian_steps, num_hessian

__all__: List[str] = []


def polish_variances(
    nll: Callable[[np.ndarray], float], par: np.ndarray, zero_below: float
) -> np.ndarray:
    """Newton steps in the log variances that are not estimated at zero."""
    idx = np.flatnonzero(np.exp(par) >= zero_below)
    if idx.size == 0:
        return par

    def sub(v: np.ndarray) -> float:
        full = np.array(par, dtype=float)
        full[idx] = v
        return float(nll(full))

    out = np.array(par, dtype=float)
    out[idx] = _sd.polish(
        sub, sub, lambda v: np.array([-sub(v)]), par[idx], np.ones(idx.size)
    )
    return out


def variance_se(
    nll: Callable[[np.ndarray], float],
    par_hat: np.ndarray,
    values: np.ndarray,
    zero: np.ndarray,
) -> Tuple[np.ndarray, Optional[str]]:
    """OIM standard errors of ``values = exp(par_hat)``.

    ``zero`` marks the variances estimated at zero (left out, NaN). Returns
    the standard errors and a note when the Hessian is not usable.
    """
    se = np.full(values.size, np.nan)
    idx = np.flatnonzero(~zero)
    if idx.size == 0:
        return se, None

    def sub(v: np.ndarray) -> float:
        full = np.array(par_hat, dtype=float)
        full[idx] = v
        return float(nll(full))

    x0 = np.asarray(par_hat, dtype=float)[idx]
    smooth = _sd.smooth_information(sub, x0, np.ones(x0.size))
    if smooth is None:
        H = num_hessian(sub, x0, steps=hessian_steps(sub, x0))
    else:
        H = smooth
    H = 0.5 * (H + H.T)
    try:
        if not np.isfinite(H).all():
            raise np.linalg.LinAlgError("non-finite Hessian")
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return se, (
            "the Hessian of the log likelihood in the variances is not "
            "negative definite at the estimates; their standard errors are "
            "not available"
        )
    cov = np.linalg.inv(H)
    se[idx] = values[idx] * np.sqrt(np.diag(cov))
    return se, None


def wald_columns(
    estimate: np.ndarray, se: np.ndarray, level: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Wald interval of a variance, truncated at zero (as Stata prints it)."""
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    return np.maximum(estimate - z * se, 0.0), estimate + z * se


def tidy_variances(result: Any, conf_level: Optional[float]) -> pd.DataFrame:
    """Broom-style rows for the variances of a :class:`DLMResult`."""
    from ..exceptions import MethodIncompatibility

    if conf_level is not None and not 0.0 < float(conf_level) < 1.0:
        raise MethodIncompatibility(
            f"conf_level must be in (0, 1); got {conf_level!r}.",
            recovery_hint="Pass e.g. conf_level=0.95.",
        )
    table: pd.DataFrame = result.variances
    est = table["estimate"].to_numpy(dtype=float)
    level = result.level if conf_level is None else float(conf_level)
    if result.method == "gibbs":
        se = table["sd"].to_numpy(dtype=float)
        stat = np.full(est.size, np.nan)
        pval = np.full(est.size, np.nan)
        if conf_level is None or result.draws is None:
            lo = table["lower"].to_numpy(dtype=float)
            hi = table["upper"].to_numpy(dtype=float)
        else:
            q = (1.0 - level) / 2.0
            lo = result.draws.quantile(q).to_numpy(dtype=float)
            hi = result.draws.quantile(1.0 - q).to_numpy(dtype=float)
    else:
        se = table["se"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = est / se
        pval = stats.norm.sf(stat)
        lo, hi = wald_columns(est, se, level)
    return pd.DataFrame(
        {
            "term": [str(i) for i in table.index],
            "estimate": est,
            "std_error": se,
            "statistic": stat,
            "p_value": pval,
            "conf_low": lo,
            "conf_high": hi,
        }
    )
