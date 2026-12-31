"""Clark-West test of equal predictive accuracy for nested models.

When the larger model nests the smaller one, the Diebold-Mariano statistic
is not asymptotically normal under the null: the larger model estimates
parameters whose population value is zero, which adds noise to its
forecasts and biases the difference in mean squared errors against it.
Clark and West adjust the larger model's squared error for that noise,
``(f1 - f2)^2``, and test the mean of the adjusted differential.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from .dm_test import _errors

__all__ = ["clark_west"]


def clark_west(
    e1: Any,
    e2: Any,
    *,
    h: int = 1,
    hac_lags: Optional[int] = None,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Clark-West test that a nested (smaller) model forecasts as well as
    the larger model that nests it.

    Parameters
    ----------
    e1 : array-like or str
        Forecast errors (outcome minus forecast) of the **smaller**, nested
        model, e.g. the random walk or the model without the predictor.
    e2 : array-like or str
        Forecast errors of the **larger** model, over the same periods.
        Column names when ``data`` is given. Missing periods are dropped
        at the start or the end only, as in :func:`statspai.dm_test`.
    h : int, default 1
        Forecast horizon; sets the default ``hac_lags = h - 1``.
    hac_lags : int, optional
        Newey-West (Bartlett) lags of the long-run variance.
    data : pandas.DataFrame, optional
        Frame holding the columns named by ``e1`` and ``e2``.
    alpha : float, default 0.05
        Level used for ``reject``.

    Returns
    -------
    dict
        ``statistic``, ``pvalue`` (one-sided, standard normal: the
        alternative is that the larger model is more accurate),
        ``mean_adjusted`` (mean of the adjusted differential), ``mspe1``,
        ``mspe2``, ``adjustment`` (mean of ``(e1 - e2)^2``), ``se``,
        ``hac_lags``, ``n_obs``, ``reject`` and ``test``.

    Raises
    ------
    MethodIncompatibility
        Series of different lengths, a missing value inside the sample,
        a bad ``h`` / ``hac_lags`` / ``alpha``.
    DataInsufficient
        Fewer than ``hac_lags + 2`` complete periods.
    NumericalInstability
        The adjusted differential has no variance.

    Notes
    -----
    With ``f1 - f2 = e2 - e1`` the adjusted differential is
    ``a_t = e1_t^2 - (e2_t^2 - (e1_t - e2_t)^2)``. The statistic is the t
    ratio of its mean with a Newey-West standard error that has the
    ``n / (n - 1)`` factor of Stata's ``newey a, lag(L)`` (so with no
    lags it is the ordinary t statistic of regressing ``a`` on a
    constant). Clark and West recommend one-sided standard normal
    critical values (1.282 at 10%, 1.645 at 5%); the test is approximate
    for the rolling-window and recursive schemes they study.

    References
    ----------
    clark2007approximately

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=300)
    >>> y = 0.3 * x + rng.normal(size=300)
    >>> res = sp.clark_west(y - 0.0, y - 0.3 * x)
    >>> bool(res["reject"])
    True
    """
    if int(h) != h or int(h) < 1:
        raise MethodIncompatibility(
            f"clark_west: h must be a positive integer, got {h!r}.",
            recovery_hint="h is the forecast horizon of the errors.",
        )
    lags = int(h) - 1 if hac_lags is None else hac_lags
    if int(lags) != lags or int(lags) < 0:
        raise MethodIncompatibility(
            f"clark_west: hac_lags must be a non-negative integer, got {hac_lags!r}.",
            recovery_hint="Leave it out for h - 1.",
        )
    lags = int(lags)
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"clark_west: alpha must lie strictly between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05 is the usual level.",
        )
    a = _errors(e1, data, "e1")
    b = _errors(e2, data, "e2")
    if a.shape[0] != b.shape[0]:
        raise MethodIncompatibility(
            f"clark_west: e1 has {a.shape[0]} errors and e2 has {b.shape[0]}; "
            "the two forecasts must cover the same periods.",
            recovery_hint="Align the two error series on their dates first.",
        )
    if np.isinf(a).any() or np.isinf(b).any():
        raise MethodIncompatibility(
            "clark_west: the forecast errors contain infinite values.",
            recovery_hint="Check the forecasts that produced them.",
        )
    ok = np.isfinite(a) & np.isfinite(b)
    kept = np.flatnonzero(ok)
    if kept.size == 0:
        raise DataInsufficient(
            "clark_west: no period has both forecast errors.",
            recovery_hint="Check the two series for missing values.",
        )
    first, last = int(kept[0]), int(kept[-1])
    holes = int((~ok[first : last + 1]).sum())
    if holes:
        raise MethodIncompatibility(
            f"clark_west: {holes} period(s) inside the sample lack a forecast "
            "error; the autocovariances need consecutive periods.",
            recovery_hint="Use a stretch without gaps.",
        )
    a, b = a[first : last + 1], b[first : last + 1]
    n = int(a.shape[0])
    if n < lags + 2:
        raise DataInsufficient(
            f"clark_west: {n} forecast error(s) are too few for {lags} lags.",
            recovery_hint="More forecast origins are needed.",
        )
    adj = (a - b) ** 2
    f = a**2 - (b**2 - adj)
    fbar = float(f.mean())
    fc = f - fbar
    lrvar = float(fc @ fc) / n
    for j in range(1, lags + 1):
        lrvar += 2.0 * (1.0 - j / (lags + 1.0)) * float(fc[j:] @ fc[:-j]) / n
    scale = float(np.max(np.abs(f)))
    if not lrvar > 1e-20 * max(scale * scale, np.finfo(float).tiny):
        raise NumericalInstability(
            "clark_west: the adjusted loss differential has no variance "
            f"({lrvar:.3g}).",
            recovery_hint="Identical forecasts leave nothing to test.",
        )
    se = float(np.sqrt(lrvar * n / (n - 1.0) / n))
    stat = fbar / se
    p = float(stats.norm.sf(stat))
    return {
        "test": "Clark-West test (nested models)",
        "statistic": float(stat),
        "pvalue": p,
        "mean_adjusted": fbar,
        "mspe1": float(np.mean(a**2)),
        "mspe2": float(np.mean(b**2)),
        "adjustment": float(adj.mean()),
        "se": se,
        "hac_lags": lags,
        "n_obs": n,
        "reject": bool(p < alpha),
    }
