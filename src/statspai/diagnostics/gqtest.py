"""Goldfeld-Quandt test for heteroskedasticity after a linear regression.

:func:`gqtest` follows R's ``lmtest::gqtest``: order the observations,
refit the model on the first and on the last segment, and compare the two
residual variances with an F test. ``sp.estat(result, "gqtest",
variables="x")`` runs it with the observations ordered by ``x``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Union

import numpy as np

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._estat_regression import _arrays, _decision, _fit, weights_of

__all__ = ["gqtest"]

_ALTERNATIVES = ("greater", "two-sided", "less")


def gqtest(
    result: Any,
    order_by: Union[None, str, np.ndarray] = None,
    point: float = 0.5,
    fraction: float = 0.0,
    alternative: str = "greater",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Goldfeld-Quandt test that the error variance is constant.

    The observations are sorted by ``order_by``, the regression is refitted
    on the first and on the last segment, and ``GQ = (RSS2 / df1) / (RSS1 /
    df2)`` is referred to F with ``df1 = n2 - k`` and ``df2 = n1 - k``
    degrees of freedom. Equivalent to R's ``lmtest::gqtest(model, point,
    fraction, alternative, order.by)``.

    Parameters
    ----------
    result : EconometricResults
        An unweighted linear fit from :func:`statspai.regress`.
    order_by : str or array-like, optional
        Sort key: a regressor of the model or an array with one value per
        observation of the estimation sample. ``None`` keeps the order of
        the data (meaningful for time series). Ties keep their order.
    point : float, default 0.5
        Where the sample is split: a share of ``n`` when at most 1, else
        the number of the last observation of the first segment.
    fraction : float, default 0.0
        Central observations left out: a share of ``n`` when below 1, else
        their number.
    alternative : {"greater", "two-sided", "less"}, default "greater"
        ``"greater"``: the variance rises from the first segment to the
        last (R's default); ``"two-sided"`` doubles the smaller tail.
    alpha : float, default 0.05
        Level of the decision text.

    Returns
    -------
    dict
        ``test``, ``statistic`` (GQ), ``df1``, ``df2``, ``pvalue``,
        ``alternative``, ``n1``, ``n2`` (segment sizes), ``statistic_label``
        and ``interpretation``.

    Raises
    ------
    MethodIncompatibility
        A non-linear or weighted fit, an unknown ``order_by`` or
        ``alternative``, or a break point that leaves a segment with no more
        observations than coefficients.

    References
    ----------
    goldfeld1965some

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(1, 10, 200)
    >>> df = pd.DataFrame({"x": x, "y": 1 + 2 * x + x * rng.normal(size=200)})
    >>> res = sp.regress("y ~ x", data=df)
    >>> out = sp.gqtest(res, order_by="x")
    >>> bool(out["pvalue"] < 0.01)
    True
    """
    alt = str(alternative).strip().lower().replace(".", "-").replace("_", "-")
    if alt not in _ALTERNATIVES:
        raise MethodIncompatibility(
            f"gqtest: alternative must be one of {_ALTERNATIVES}, got "
            f"{alternative!r}.",
            recovery_hint="'greater' tests a variance rising with order_by.",
        )
    X, y, _, names = _arrays(result)
    w, _ = weights_of(result)
    if w is not None:
        raise MethodIncompatibility(
            "gqtest: not available after a weighted fit.",
            recovery_hint="Refit without weights to run this test.",
        )
    n, k = X.shape
    if point > 1:
        omit = math.floor(fraction * n) if fraction < 1 else fraction
        point1 = int(point - math.ceil(omit / 2))
        point2 = int(point + math.ceil(omit / 2 + 0.01))
    else:
        share = fraction / n if fraction >= 1 else fraction
        point1 = math.floor((point - share / 2) * n)
        point2 = math.ceil((point + share / 2) * n + 0.01)
    if point2 > n - k + 1 or point1 < k:
        raise MethodIncompatibility(
            "gqtest: inadmissible break point, or too many central "
            "observations left out: each segment needs more observations "
            f"than the {k} coefficients.",
            recovery_hint="Use point= nearer 0.5 or a smaller fraction=.",
            diagnostics={"n": n, "k": k, "point1": point1, "point2": point2},
        )
    if order_by is not None:
        if isinstance(order_by, str):
            if order_by not in names:
                raise MethodIncompatibility(
                    f"gqtest: order_by={order_by!r} is not a regressor of the "
                    f"model ({names}).",
                    recovery_hint="Pass a regressor name or an array with one "
                    "value per observation of the estimation sample.",
                )
            z = X[:, names.index(order_by)]
        else:
            z = np.asarray(order_by, dtype=float).ravel()
            if z.shape[0] != n:
                raise MethodIncompatibility(
                    f"gqtest: order_by has {z.shape[0]} values; the "
                    f"estimation sample has {n}.",
                    recovery_hint="Align the array with the rows used by the fit.",
                )
        order = np.argsort(z, kind="stable")
        X, y = X[order], y[order]
    first = slice(0, point1)
    last = slice(point2 - 1, n)
    _, rss1 = _fit(X[first], y[first])
    _, rss2 = _fit(X[last], y[last])
    df1 = n - point2 + 1 - k
    df2 = point1 - k
    if not rss1 > 0:
        raise DataInsufficient(
            "gqtest: the first segment is fitted exactly (zero residual sum of "
            "squares), so the ratio is not defined.",
            recovery_hint="Check the model and the break point.",
        )
    gq = (rss2 / df1) / (rss1 / df2)
    upper = float(stats.f.sf(gq, df1, df2))
    lower = float(stats.f.cdf(gq, df1, df2))
    pvalue = {"greater": upper, "less": lower, "two-sided": 2 * min(lower, upper)}[alt]
    return {
        "test": "Goldfeld-Quandt test",
        "statistic": float(gq),
        "statistic_label": f"F({df1}, {df2})",
        "df1": int(df1),
        "df2": int(df2),
        "pvalue": float(pvalue),
        "alternative": alt,
        "n1": int(point1),
        "n2": int(n - point2 + 1),
        "interpretation": _decision(
            pvalue,
            alpha,
            "the error variance changes across the ordered segments",
            "no evidence the error variance changes",
        ),
    }


def _gq_from_estat(result: Any, variables: Any, alpha: float) -> Dict[str, Any]:
    """``sp.estat(result, 'gqtest', variables=...)``: order by ``variables``."""
    if variables is not None and not isinstance(variables, (str, np.ndarray)):
        seq = list(variables)
        if len(seq) != 1:
            raise MethodIncompatibility(
                "sp.estat gqtest: variables= names the one regressor to order "
                "the observations by.",
                recovery_hint="sp.estat(result, 'gqtest', variables='x'); "
                "sp.gqtest has point=, fraction= and alternative=.",
            )
        variables = seq[0]
    order_by: Optional[Union[str, np.ndarray]] = variables
    return gqtest(result, order_by=order_by, alpha=alpha)
