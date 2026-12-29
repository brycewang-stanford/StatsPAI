"""Elliott-Rothenberg-Stock point-optimal test ``P_T`` (``sp.unitroot(test=
'ers')``), as R's ``urca::ur.ers(type = "P-test")``.

    P_T = [S(a) - a S(1)] / omega^2,   a = 1 + c / T  (c = -7 or -13.5),

with ``S(a)`` the residual sum of squares of the quasi-differenced
regression of ``y`` on the deterministic terms (the GLS detrending step of
DF-GLS) and ``S(1)`` that of the differenced one (``sum dy^2``; with a
trend, of ``dy`` demeaned). ``omega^2 = s^2 / (1 - sum zeta_j)^2`` is the
autoregressive spectral density at frequency zero from the regression of
``dy_t`` on a constant, ``y_{t-1}`` and ``p`` lagged differences. The
null of a unit root is rejected for **small** values.

Also the ADF sequential-t lag rule (``sp.unitroot(test='adf',
lags='seqt')``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

if TYPE_CHECKING:  # pragma: no cover
    from .unit_root import UnitRootResult

#: Elliott, Rothenberg and Stock (1996), Table I, as printed by
#: ``urca::ur.ers(type = "P-test")``: rows T = 50, 100, 200, infinity
#: (urca uses them for T < 50, < 100, <= 200, > 200), columns 1/5/10 %.
_PT_CV = {
    "c": np.array(
        [[1.87, 2.97, 3.91], [1.95, 3.11, 4.17], [1.91, 3.17, 4.33], [1.99, 3.26, 4.48]]
    ),
    "ct": np.array(
        [[4.22, 5.72, 6.77], [4.26, 5.64, 6.79], [4.05, 5.66, 6.86], [3.96, 5.62, 6.89]]
    ),
}
_CBAR = {"c": -7.0, "ct": -13.5}


def _spectral_fit(y: np.ndarray, p: int) -> Dict[str, float]:
    """Regression of ``dy_t`` on a constant, ``y_{t-1}`` and ``p`` lagged
    differences (``t = p + 2 .. T``): ``s2``, ``sum_zeta`` and R's BIC /
    AIC of the fit."""
    dy = np.diff(y)
    n = dy.size - p
    cols = [np.ones(n), y[p:-1]] + [dy[p - j : dy.size - j] for j in range(1, p + 1)]
    X = np.column_stack(cols)
    target = dy[p:]
    coef, *_ = _lstsq(X, target, rcond=None)
    resid = target - X @ coef
    rss = float(resid @ resid)
    k = X.shape[1]
    loglik = -0.5 * n * (np.log(2.0 * np.pi) + np.log(rss / n) + 1.0)
    return {
        "s2": rss / (n - k),
        "sum_zeta": float(coef[2:].sum()),
        "bic": -2.0 * loglik + np.log(n) * (k + 1),
        "aic": -2.0 * loglik + 2.0 * (k + 1),
        "n": n,
    }


def ers_ptest(
    y: np.ndarray, trend: str, lags: Union[int, str], max_lags: Any
) -> Dict[str, Any]:
    """The ``P_T`` statistic, its lag order and critical values."""
    if trend not in ("c", "ct"):
        raise MethodIncompatibility(
            "unitroot: the ERS P-test removes a constant or a trend by GLS; "
            f"trend={trend!r} is not available.",
            recovery_hint="Use trend='c' or trend='ct'.",
        )
    T = y.size
    a = 1.0 + _CBAR[trend] / T
    z: np.ndarray = np.ones((T, 1))
    if trend == "ct":
        z = np.column_stack([np.ones(T), np.arange(1.0, T + 1.0)])
    yq = np.concatenate([y[:1], y[1:] - a * y[:-1]])
    zq = np.vstack([z[:1], z[1:] - a * z[:-1]])
    delta, *_ = _lstsq(zq, yq, rcond=None)
    res = yq - zq @ delta
    s_a = float(res @ res)
    null = np.concatenate([[0.0], np.diff(y)])
    if trend == "ct":
        null = null - null.mean()
    s_1 = float(null @ null)

    ic_table = None
    if isinstance(lags, str):
        rule = lags.lower()
        if rule not in ("aic", "bic"):
            raise MethodIncompatibility(
                f"unitroot: lags={lags!r} is not a rule of the ERS P-test.",
                recovery_hint="Pass an integer, 'bic' (urca's rule) or 'aic'.",
            )
        top = 4 if max_lags is None else int(max_lags)
        top = max(1, min(top, (T - 6) // 3))
        fits = {p: _spectral_fit(y, p) for p in range(1, top + 1)}
        ic_table = pd.DataFrame(
            {
                "aic": [f["aic"] for f in fits.values()],
                "bic": [f["bic"] for f in fits.values()],
                "n_obs": [f["n"] for f in fits.values()],
            },
            index=pd.Index(list(fits), name="lags"),
        )
        chosen = int(ic_table[rule].idxmin())
        selection = rule.upper()
    else:
        if isinstance(lags, (bool, np.bool_)) or int(lags) != lags or lags < 0:
            raise MethodIncompatibility(
                f"unitroot: lags must be a non-negative integer, got {lags!r}.",
                recovery_hint="Use lags=4.",
            )
        chosen, selection = int(lags), "fixed"
    if T - chosen - 1 <= chosen + 2:
        raise DataInsufficient(
            f"unitroot: {T} observations are too few for the ERS spectral "
            f"regression with {chosen} lagged differences.",
            recovery_hint="Use fewer lags or a longer series.",
        )
    fit = _spectral_fit(y, chosen)
    omega2 = fit["s2"] / (1.0 - fit["sum_zeta"]) ** 2
    stat = (s_a - a * s_1) / omega2
    row = 0 if T < 50 else 1 if T < 100 else 2 if T <= 200 else 3
    cv = _PT_CV[trend][row]
    return {
        "statistic": float(stat),
        "lags": chosen,
        "selection": selection,
        "critical_values": {
            "1%": float(cv[0]),
            "5%": float(cv[1]),
            "10%": float(cv[2]),
        },
        "ic_table": ic_table,
        "n_obs": int(fit["n"]),
        "omega2": float(omega2),
    }


def ers_result(
    series: np.ndarray,
    trend: str,
    lags: Union[int, str],
    max_lags: Optional[int],
    alpha: float,
    tabulated: bool,
    level: int,
) -> UnitRootResult:
    """The ERS point-optimal test as a :class:`UnitRootResult`."""
    from .unit_root import UnitRootResult

    if not tabulated:
        raise MethodIncompatibility(
            "unitroot: ERS P-test critical values are tabulated at the 1%, "
            f"5% and 10% levels only, not alpha={alpha!r}.",
            recovery_hint="Use alpha=0.01, 0.05 or 0.10.",
        )
    out = ers_ptest(series, trend, lags, max_lags)
    cvs = out["critical_values"]
    return UnitRootResult(
        test="ERS P", statistic=out["statistic"], pvalue=None,
        critical_values=cvs, reject=bool(out["statistic"] < cvs[f"{level}%"]),
        alpha=float(alpha), lags=out["lags"], lag_selection=out["selection"],
        n_obs=out["n_obs"], rho=float("nan"), se=float("nan"), trend=trend,
        ic_table=out["ic_table"],
    )  # fmt: skip


def sequential_t(
    series: np.ndarray, trend: str, max_lags: int
) -> Tuple[int, pd.DataFrame]:
    """General-to-specific lag choice (Hayashi section 9.4): the largest
    order ``p <= max_lags`` whose last lagged difference has ``|t| >=
    1.645`` in the ADF regression on the common sample of ``max_lags``."""
    from ._unit_root_extras import regression_table

    rows = []
    chosen = 0
    for p in range(max_lags, 0, -1):
        piece = series[max_lags - p :]
        table = regression_table(piece, p, trend, trend_origin=max_lags - p)
        last = "LD.y" if p == 1 else f"L{p}D.y"
        t_last = float(table.loc[last, "t"])
        rows.append({"lags": p, "last_lag_t": t_last, "n_obs": piece.size - p - 1})
        if chosen == 0 and abs(t_last) >= 1.645:
            chosen = p
    rows.append(
        {"lags": 0, "last_lag_t": float("nan"), "n_obs": series.size - max_lags - 1}
    )
    return chosen, pd.DataFrame(rows).set_index("lags").sort_index()
