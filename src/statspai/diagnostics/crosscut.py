"""The cross-cut test of a dose-response relation and its sensitivity bound."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import require_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _sens_engine as _eng
from .rosenbaum_strata import SensitivityTestResult, _check_common

_WHO = "crosscut_test"


@dataclass(repr=False)
class CrosscutResult(SensitivityTestResult):
    """Result of :func:`crosscut_test`.

    Attributes
    ----------
    table : pandas.DataFrame
        The 2 x 2 table of the corner points, low and high dose by low and
        high response.
    cutpoints : dict
        ``dose_low``, ``dose_high``, ``response_low``, ``response_high``.

    The other attributes are those of :class:`SensitivityTestResult`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.arange(40.0)
    >>> res = sp.crosscut_test(x, x + np.tile([0, 12], 20))
    >>> res.table.to_numpy().tolist()
    [[7, 0], [0, 7]]
    """

    _citation_keys = ("rosenbaum2016crosscut",)

    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    cutpoints: Dict[str, float] = field(default_factory=dict)
    _points: Tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (np.empty(0), np.empty(0))
    )

    def __repr__(self) -> str:
        return super().__repr__().replace("SensitivityTestResult", "CrosscutResult", 1)

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """One row per ``Gamma``."""
        return self.detail.copy()

    def to_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Serialised result, without the points kept for :meth:`plot`."""
        out = super().to_dict(*args, **kwargs)
        out.pop("_points", None)
        return out

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Scatter of response against dose with the cross-cut.

        The points in the four corners, which the test uses, are dark and
        the others grey; lines mark the cutpoints.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4.5))
        x, y = self._points
        c = self.cutpoints
        low_x, high_x = x <= c["dose_low"], x >= c["dose_high"]
        low_y, high_y = y <= c["response_low"], y >= c["response_high"]
        used = (low_x | high_x) & (low_y | high_y)
        size = kwargs.pop("s", 18)
        ax.scatter(x[~used], y[~used], s=size, color="0.75", label="not used")
        ax.scatter(x[used], y[used], s=size, color="black", label="used", **kwargs)
        for v in (c["dose_low"], c["dose_high"]):
            ax.axvline(v, color="0.4", lw=0.8, ls="--")
        for v in (c["response_low"], c["response_high"]):
            ax.axhline(v, color="0.4", lw=0.8, ls="--")
        ax.set_xlabel("dose")
        ax.set_ylabel("response")
        return ax


def crosscut_test(
    x: Any,
    y: Any,
    data: Optional[pd.DataFrame] = None,
    *,
    cut: float = 0.25,
    gamma: Union[float, Sequence[float]] = 1.0,
    alternative: str = "greater",
    exact: bool = True,
    alpha: float = 0.05,
) -> CrosscutResult:
    """Cross-cut test of a dose-response relation, with its sensitivity bound.

    The test keeps the individuals whose dose and whose response both lie in
    the outer tails and counts how many of those with a low dose have a low
    response [@rosenbaum2016crosscut]. Discarding the middle makes it much
    less sensitive to unmeasured bias than a rank correlation when the dose
    does have an effect. With matched pairs, ``x`` is the treated dose and
    ``y`` the treated-minus-control difference of the pair.

    Parameters
    ----------
    x, y : array-like or str
        Doses and responses, or column names of ``data``.
    data : DataFrame, optional
        Data set that holds the columns.
    cut : float, default 0.25
        Tail share, below 0.5: the cutpoints are the ``cut`` and ``1 - cut``
        quantiles of each variable, and points on a cutpoint are used.
    gamma : float or sequence of float, default 1.0
        Sensitivity parameter(s), ``>= 1``: two individuals may differ by at
        most this factor in their odds of the higher dose because of an
        unobserved covariate.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        ``"greater"`` is a positive relation.
    exact : bool, default True
        Use Fisher's noncentral hypergeometric distribution; otherwise the
        normal approximation with its exact mean and variance, without
        continuity correction.
    alpha : float, default 0.05
        Level of ``gamma_critical``.

    Returns
    -------
    CrosscutResult
        ``.pvalue``, ``.gamma_critical``, ``.table``, ``.cutpoints``,
        ``.detail`` and ``.plot()``.

    Warns
    -----
    UserWarning
        Rows with a missing value were dropped.

    Notes
    -----
    The counts and bounds are those of R ``DOS2::crosscut`` (``ct`` is
    ``cut``; ``LS=TRUE`` is ``exact=False``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> dose = rng.exponential(10, size=150)
    >>> response = 0.08 * dose + rng.normal(size=150)
    >>> res = sp.crosscut_test(dose, response, gamma=[1, 3])
    >>> res.table.to_numpy().tolist()
    [[16, 1], [0, 24]]
    >>> bool(res.detail["pvalue"].iloc[0] < res.detail["pvalue"].iloc[1] < 0.05)
    True

    References
    ----------
    [@rosenbaum2016crosscut]
    """
    gammas = _check_common(alternative, alpha, gamma)
    if not 0 < cut < 0.5:
        raise MethodIncompatibility(
            f"{_WHO}: cut must lie between 0 and 0.5; got {cut}.",
            recovery_hint="Use 0.25, or 0.2 for a sharper contrast.",
        )
    xv, yv = _columns(x, y, data)
    lo_x, hi_x = np.quantile(xv, [cut, 1 - cut])
    lo_y, hi_y = np.quantile(yv, [cut, 1 - cut])
    if lo_x >= hi_x or lo_y >= hi_y:
        name = "dose" if lo_x >= hi_x else "response"
        raise DataInsufficient(
            f"{_WHO}: the {name} has the same {cut:g} and {1 - cut:g} quantile.",
            recovery_hint="Lower cut=, or drop the mass point.",
        )
    corners = [
        [int((a & b).sum()) for b in (yv <= lo_y, yv >= hi_y)]
        for a in (xv <= lo_x, xv >= hi_x)
    ]
    table = pd.DataFrame(corners, index=["low", "high"], columns=["low", "high"])
    table.index.name, table.columns.name = "dose", "response"
    cells = table.to_numpy()
    row, total = int(cells[0].sum()), int(cells.sum())
    if min(*cells.sum(axis=0), *cells.sum(axis=1)) == 0:
        raise DataInsufficient(
            f"{_WHO}: a margin of the corner table is empty.",
            recovery_hint="Raise cut= to use more of the sample.",
            diagnostics={"table": cells.tolist()},
        )
    # a negative relation is a positive one with low and high response swapped
    sides = {"greater": [0], "less": [1], "two-sided": [0, 1]}[alternative]

    def row_at(g: float) -> Dict[str, float]:
        best: Dict[str, float] = {}
        for j in sides:
            count, column = int(cells[0, j]), int(cells[:, j].sum())
            first, second = _eng.fnch_moments(np.array([column]), total, row, g)
            mean = float(first[0])
            var = max(float(second[0]) - mean**2, 0.0)
            dev = (count - mean) / np.sqrt(var) if var > 0 else 0.0
            if exact:
                law = stats.nchypergeom_fisher(total, column, row, g)
                p = float(min(1.0, law.sf(count - 1)))
            else:
                p = _eng.upper_pvalue(dev)
            p = min(1.0, len(sides) * p)
            if not best or p < best["pvalue"]:
                best = {
                    "Gamma": g,
                    "pvalue": p,
                    "deviate": dev,
                    "statistic": float(count),
                    "expectation": mean,
                    "variance": var,
                }
        return best

    detail = pd.DataFrame([row_at(float(g)) for g in gammas])
    critical = _eng.solve_gamma(lambda g: row_at(g)["pvalue"], alpha)
    return CrosscutResult(
        method="Cross-cut test of a dose-response relation",
        pvalue=float(detail["pvalue"].iloc[0]),
        gamma=float(gammas[0]),
        gamma_critical=float(critical),
        statistic=float(detail["statistic"].iloc[0]),
        alternative=alternative,
        alpha=alpha,
        detail=detail,
        diagnostics={"cut": cut, "exact": exact, "n_obs": len(xv), "n_used": total},
        table=table,
        cutpoints={
            "dose_low": float(lo_x),
            "dose_high": float(hi_x),
            "response_low": float(lo_y),
            "response_high": float(hi_y),
        },
        _points=(xv, yv),
    )


def _columns(
    x: Any, y: Any, data: Optional[pd.DataFrame]
) -> Tuple[np.ndarray, np.ndarray]:
    if data is not None:
        if not isinstance(x, str) or not isinstance(y, str):
            raise MethodIncompatibility(
                f"{_WHO}: with data=, x and y are column names.",
                recovery_hint="Pass names, or arrays without data=.",
            )
        require_columns(data, [x, y], function=_WHO)
        frame = pd.DataFrame({"x": data[x], "y": data[y]})
    else:
        a, b = np.ravel(np.asarray(x)), np.ravel(np.asarray(y))
        if a.dtype.kind not in "iufb" or b.dtype.kind not in "iufb":
            raise MethodIncompatibility(
                f"{_WHO}: x and y must be numeric arrays.",
                recovery_hint="Column names need data=.",
            )
        if a.shape != b.shape:
            raise MethodIncompatibility(
                f"{_WHO}: x has {a.size} values and y {b.size}.",
                recovery_hint="Pass one dose and one response per individual.",
            )
        frame = pd.DataFrame({"x": a, "y": b})
    kept = frame.astype(float).dropna()
    if len(kept) < len(frame):
        warnings.warn(
            f"{_WHO}: dropped {len(frame) - len(kept)} rows with missing values.",
            UserWarning,
            stacklevel=3,
        )
    if len(kept) < 4:
        raise DataInsufficient(
            f"{_WHO}: {len(kept)} complete observations.",
            recovery_hint="The four corners need at least four points.",
        )
    return kept["x"].to_numpy(), kept["y"].to_numpy()


__all__ = ["crosscut_test", "CrosscutResult"]
