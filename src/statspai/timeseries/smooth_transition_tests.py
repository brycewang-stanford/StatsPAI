"""Tests of linearity against smooth-transition (vector) autoregression.

The transition function is replaced by its Taylor expansion around
``gamma = 0``, so the alternative is the regression with the products of
the regressors and the powers of the transition variable added, and the
test is an ordinary test of zero restrictions (Luukkonen, Saikkonen and
Terasvirta; Terasvirta). Several equations are tested jointly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_int, lag_matrix
from .smooth_transition import external_series

__all__ = ["star_test", "STARTestResult"]


@dataclass
class STARTestResult(ResultProtocolMixin):
    """Outcome of :func:`star_test`.

    Attributes
    ----------
    statistic, pvalue : float
        F test of linearity at the chosen delay.
    df : tuple of float
    lm_statistic, lm_pvalue, lm_df
        The chi-squared form, ``n (k - trace(S0^-1 S1))``.
    delay : int
        The delay with the smallest p-value among those tried.
    suggested : str or None
        ``'lstar'`` or ``'estar'`` from the sequence of nested tests
        (``terms=3`` only).
    table : pandas.DataFrame
        One row per delay: ``F``, its degrees of freedom and ``pvalue``;
        ``H04``, ``H03``, ``H02`` the p-values of the sequence.
    order, terms, n_equations, n_obs : int

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.random.default_rng(0).standard_normal(300)
    >>> res = sp.star_test(y, order=2, delay=[1, 2])
    >>> isinstance(res, sp.STARTestResult), len(res.table)
    (True, 2)
    """

    statistic: float
    pvalue: float
    df: Tuple[float, float]
    lm_statistic: float
    lm_pvalue: float
    lm_df: int
    delay: int
    suggested: Optional[str]
    order: int
    terms: int
    n_equations: int
    n_obs: int
    table: pd.DataFrame = field(repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "terasvirta1994specification",
        "luukkonen1988testing",
    )

    def summary(self) -> str:
        """The table of delays and the suggested transition."""
        what = "autoregression" if self.n_equations == 1 else "vector autoregression"
        lines = [
            f"Linearity against a smooth-transition {what} (order "
            f"{self.order}, {self.terms}-term expansion, n = {self.n_obs})",
            self.table.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
            f"delay {self.delay}: F({self.df[0]:g}, {self.df[1]:g}) = "
            f"{self.statistic:.4f}, p = {self.pvalue:.4g}",
        ]
        if self.suggested is not None:
            lines.append(f"if linearity is rejected: {self.suggested.upper()}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _residuals(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, int]:
    """Residuals and the rank of ``X`` (columns scaled first)."""
    s = np.sqrt(np.sum(X * X, axis=0))
    s = np.where(s > 0, s, 1.0)
    u, d, _ = np.linalg.svd(X / s, full_matrices=False)
    keep = d > 1e-10 * d[0]
    q = u[:, keep]
    return Y - q @ (q.T @ Y), int(keep.sum())


def _compare(
    E0: np.ndarray, E1: np.ndarray, rank1: int, added: int
) -> Dict[str, float]:
    """Tests that ``added`` regressors have zero coefficients in all
    equations: the F test, Rao's F approximation of Wilks' lambda when
    there are several equations, and the LM form."""
    T, k = E0.shape
    S0, S1 = E0.T @ E0, E1.T @ E1
    lm = T * (k - float(np.trace(np.linalg.solve(S0, S1))))
    if k == 1:
        d1, d2 = float(added), float(T - rank1)
        f = float((S0[0, 0] - S1[0, 0]) / d1 / (S1[0, 0] / d2))
    else:
        lam = float(np.exp(np.linalg.slogdet(S1)[1] - np.linalg.slogdet(S0)[1]))
        q = float(added)
        den = k * k + q * q - 5.0
        s = float(np.sqrt((k * k * q * q - 4.0) / den)) if den > 0 else 1.0
        w = T - rank1 + q - 0.5 * (k + q + 1.0)
        d1 = k * q
        d2 = w * s - 0.5 * k * q + 1.0
        r = lam ** (1.0 / s)
        f = float((1.0 - r) / r * d2 / d1)
    return {
        "f": f,
        "df1": d1,
        "df2": d2,
        "p": float(stats.f.sf(f, d1, d2)),
        "lm": lm,
        "lm_df": float(added * k),
        "lm_p": float(stats.chi2.sf(lm, added * k)),
    }


def star_test(
    y: Any,
    order: int = 1,
    delay: Union[int, Sequence[int]] = 1,
    *,
    data: Optional[pd.DataFrame] = None,
    threshold_var: Any = None,
    terms: int = 3,
) -> STARTestResult:
    """Test linearity against a smooth-transition autoregression.

    Parameters
    ----------
    y : array-like, pandas.Series, str, DataFrame or list of str
        One series, or several (a DataFrame, or column names with
        ``data=``) for a joint test of all equations of a VAR.
    order : int, default 1
        Order ``p`` of the linear (vector) autoregression. Choose it so
        that its residuals are uncorrelated.
    delay : int or sequence of int, default 1
        Delay of the transition variable. With several, the one with the
        smallest p-value is chosen.
    data : pandas.DataFrame, optional
    threshold_var : array-like or str, optional
        Another series as the transition variable; for several series,
        the name of one of them (default the first).
    terms : {1, 2, 3}, default 3
        Powers of the transition variable in the expansion. Three powers
        also detect a shift in the constant alone.

    Returns
    -------
    STARTestResult

    Raises
    ------
    MethodIncompatibility
        Wrong options, or missing values inside the sample.
    DataInsufficient
        Too few observations for the auxiliary regression.

    Notes
    -----
    The auxiliary regression adds ``x z, x z^2, x z^3`` with ``x`` the
    lags, and the powers of ``z`` themselves when ``z`` is not one of the
    lags. The sequence of Terasvirta tests the cubic terms (``H04``), the
    quadratic ones without the cubic (``H03``) and the linear ones
    without both (``H02``); an ESTAR is suggested when ``H03`` has the
    smallest p-value, an LSTAR otherwise. The F form keeps its size
    better than the LM form. It assumes constant error variance.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     G = 1 / (1 + np.exp(-4 * y[t - 1]))
    ...     y[t] = 0.8 * y[t - 1] * (1 - G) - 0.6 * y[t - 1] * G + rng.normal()
    >>> res = sp.star_test(y, order=1)
    >>> bool(res.pvalue < 0.001)
    True

    References
    ----------
    [@terasvirta1994specification], [@luukkonen1988testing]
    """
    order = check_int(order, "order", "star_test", 1)
    if isinstance(terms, bool) or terms not in (1, 2, 3):
        raise MethodIncompatibility(
            f"star_test: terms must be 1, 2 or 3, got {terms!r}.",
            recovery_hint="terms=3 is the usual expansion.",
        )
    if isinstance(delay, (list, tuple, np.ndarray, range)):
        delays = [check_int(d, "delay", "star_test", 1) for d in delay]
    else:
        delays = [check_int(delay, "delay", "star_test", 1)]
    if not delays:
        raise MethodIncompatibility(
            "star_test: delay is empty.", recovery_hint="Give at least one delay."
        )
    levels, names = _levels(y, data)
    n, k = levels.shape
    inside: Optional[int] = 0
    z = levels[:, 0]
    if threshold_var is not None:
        if isinstance(threshold_var, str) and threshold_var in names:
            inside = names.index(threshold_var)
            z = levels[:, inside]
        else:
            z, _ = external_series(threshold_var, data, n, "star_test")
            inside = None
            if not np.all(np.isfinite(z)):
                raise MethodIncompatibility(
                    "star_test: threshold_var has missing or infinite values.",
                    recovery_hint="Use a stretch where every series is observed.",
                )
    start = max([order] + delays)
    Y = levels[start:]
    T = Y.shape[0]
    scale = levels.std(axis=0, ddof=1)
    if not np.all(scale > 0):
        raise DataInsufficient(
            "star_test: a series is constant.", recovery_hint="Check the columns."
        )
    blocks = [lag_matrix((levels / scale)[:, i], order, start) for i in range(k)]
    lags = np.hstack(blocks)
    ones = np.ones((T, 1))
    X0 = np.hstack([ones, lags])
    most = X0.shape[1] + terms * (lags.shape[1] + 1)
    if T <= most + 2:
        raise DataInsufficient(
            f"star_test: {T} observations are too few for an auxiliary "
            f"regression with {most} terms.",
            recovery_hint="Lower the order or terms, or use a longer series.",
            diagnostics={"n_used": int(T), "terms": int(most)},
        )
    E0, r0 = _residuals(X0, Y)
    rows: List[Dict[str, Any]] = []
    for d in delays:
        zt = z[start - d : n - d]
        zt = zt / float(np.std(zt, ddof=1))
        own = inside is not None and d <= order
        base = lags if own else X0
        fits = [(E0, r0)]
        X = X0
        for j in range(1, terms + 1):
            X = np.hstack([X, base * (zt**j)[:, None]])
            fits.append(_residuals(X, Y))
        full = _compare(E0, fits[-1][0], fits[-1][1], fits[-1][1] - r0)
        row: Dict[str, Any] = {
            "delay": d,
            "F": full["f"],
            "df1": full["df1"],
            "df2": full["df2"],
            "pvalue": full["p"],
            "LM": full["lm"],
            "LM_df": full["lm_df"],
            "LM_pvalue": full["lm_p"],
        }
        if terms == 3:
            for label, j in (("H04", 3), ("H03", 2), ("H02", 1)):
                row[label] = _compare(
                    fits[j - 1][0], fits[j][0], fits[j][1], fits[j][1] - fits[j - 1][1]
                )["p"]
        rows.append(row)
    table = pd.DataFrame(rows)
    best = min(rows, key=lambda r: (r["pvalue"], -r["F"]))
    suggested = None
    if terms == 3:
        suggested = "estar" if best["H03"] < min(best["H04"], best["H02"]) else "lstar"
    return STARTestResult(
        statistic=float(best["F"]),
        pvalue=float(best["pvalue"]),
        df=(float(best["df1"]), float(best["df2"])),
        lm_statistic=float(best["LM"]),
        lm_pvalue=float(best["LM_pvalue"]),
        lm_df=int(best["LM_df"]),
        delay=int(best["delay"]),
        suggested=suggested,
        order=order,
        terms=int(terms),
        n_equations=k,
        n_obs=T,
        table=table,
    )


def _levels(y: Any, data: Optional[pd.DataFrame]) -> Tuple[np.ndarray, List[str]]:
    """The series as columns, without gaps."""
    frame: Optional[pd.DataFrame] = None
    if isinstance(y, (list, tuple)) and y and all(isinstance(v, str) for v in y):
        missing = [v for v in y if data is None or v not in data.columns]
        if missing or data is None:
            raise MethodIncompatibility(
                f"star_test: column(s) {missing} are not in data.",
                recovery_hint="Pass data= with those columns.",
            )
        frame = data[list(y)]
    elif isinstance(y, pd.DataFrame) and y.shape[1] > 1:
        frame = y
    if frame is not None:
        from .var import _consecutive_rows

        if len(_consecutive_rows(frame, "star_test")) != len(frame):
            raise MethodIncompatibility(
                "star_test: the series do not cover the same periods.",
                recovery_hint="Drop the rows with missing values at either end.",
            )
        return frame.to_numpy(dtype=float), [str(c) for c in frame.columns]
    values, _, name = read_series(y, data, fn="star_test")
    return values[:, None], [name]
