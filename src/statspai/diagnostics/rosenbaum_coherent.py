"""Coherent signed-rank test for several outcomes, and its critical values."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import integrate, optimize

from .._deferred import stats
from .._input_validation import require_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _sens_engine as _eng
from .rosenbaum_strata import SensitivityTestResult, _check_common
from .weighted_rank import PhiSpec, _block_weights

_WHO = "coherent_signed_rank"


@dataclass(repr=False)
class CoherentTestResult(SensitivityTestResult):
    """Result of :func:`coherent_signed_rank`.

    Attributes
    ----------
    outcome_weights : dict
        Weight of every outcome.
    by_outcome : pandas.DataFrame
        The signed-rank statistic of each outcome alone, its deviate and its
        one-sided bound at the first ``gamma``.

    The other attributes are those of :class:`SensitivityTestResult`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"pair": np.repeat(np.arange(40), 2),
    ...                    "z": np.tile([1, 0], 40)})
    >>> df["a"] = 0.5 * df["z"] + rng.normal(size=80)
    >>> df["b"] = 0.5 * df["z"] + rng.normal(size=80)
    >>> res = sp.coherent_signed_rank(df, ["a", "b"], "z", "pair")
    >>> res.by_outcome.index.tolist()
    ['a', 'b']
    """

    _citation_keys = ("rosenbaum1997signed",)

    outcome_weights: Dict[str, float] = field(default_factory=dict)
    by_outcome: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __repr__(self) -> str:
        return (
            super().__repr__().replace("SensitivityTestResult", "CoherentTestResult", 1)
        )

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """One row per ``Gamma``."""
        return self.detail.copy()


def coherent_signed_rank(
    data: pd.DataFrame,
    y: Sequence[str],
    treat: str,
    strata: str,
    *,
    outcome_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    gamma: Union[float, Sequence[float]] = 1.0,
    phi: Optional[PhiSpec] = None,
    exact: bool = False,
    correction: str = "none",
    alpha: float = 0.05,
) -> CoherentTestResult:
    """Signed-rank test that several outcomes move as predicted, in pairs.

    The signed-rank statistics of the outcomes are added up with weights and
    the sum is compared with its largest null expectation when the treatment
    odds within a pair may differ by a factor of at most ``gamma``. When a
    treatment is predicted to change several outcomes at once, the combined
    test can be insensitive to larger biases than any single one
    [@rosenbaum1997signed].

    Parameters
    ----------
    data : DataFrame
        One row per individual.
    y : list of str
        Outcome columns. Code them, or sign ``outcome_weights``, so that the
        predicted effect is an increase.
    treat : str
        0/1 treatment column.
    strata : str
        Matched pair.
    outcome_weights : sequence or dict, optional
        Weight of each outcome; default 1 for all.
    gamma : float or sequence of float, default 1.0
        Sensitivity parameter(s), ``>= 1``.
    phi : str or (m, m1, m2), optional
        Replace the ranks of the absolute differences by the U-statistic
        scores of [@rosenbaum2011new], named as in :func:`weighted_rank`.
        ``None`` uses Wilcoxon's ranks.
    exact : bool, default False
        With ``phi``: exact scores instead of their large-sample form.
    correction : {"none", "scheffe"}, default "none"
        ``"none"`` is for weights fixed in advance. ``"scheffe"`` allows for
        weights chosen after looking at the data: the squared deviate is
        referred to a chi-squared distribution with as many degrees of
        freedom as outcomes [@rosenbaum2016scheffe]. For one planned and
        all other combinations, compare ``.detail["deviate"]`` with the
        critical values of :func:`planned_scheffe`.
    alpha : float, default 0.05
        Level of ``gamma_critical``.

    Returns
    -------
    CoherentTestResult
        ``.pvalue``, ``.gamma_critical``, ``.detail``, ``.by_outcome``.

    Warns
    -----
    UserWarning
        Pairs with a missing value were dropped.

    Notes
    -----
    This is R ``DOS2::cohere``; its ``exact`` defaults to the exact scores up
    to 50 individuals. Tied absolute differences share their average rank,
    and a zero difference keeps its rank but counts for neither side.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> df = pd.DataFrame({"pair": np.repeat(np.arange(n), 2),
    ...                    "z": np.tile([1, 0], n)})
    >>> df["math"] = 0.4 * df["z"] + rng.normal(size=2 * n)
    >>> df["verbal"] = 0.4 * df["z"] + rng.normal(size=2 * n)
    >>> res = sp.coherent_signed_rank(df, ["math", "verbal"], "z", "pair",
    ...                               gamma=1.5)
    >>> one = [sp.coherent_signed_rank(df, [v], "z", "pair").gamma_critical
    ...        for v in ("math", "verbal")]
    >>> bool(res.gamma_critical > max(one))
    True

    References
    ----------
    [@rosenbaum1997signed], [@rosenbaum2016scheffe], [@rosenbaum2011new]
    """
    gammas = _check_common("greater", alpha, gamma)
    if correction not in ("none", "scheffe"):
        raise MethodIncompatibility(
            f"{_WHO}: correction must be 'none' or 'scheffe'; got {correction!r}.",
            recovery_hint="Use 'scheffe' for weights chosen after looking.",
        )
    if isinstance(y, str):
        y = [y]
    outcomes = list(y)
    w = _weights(outcomes, outcome_weights)
    diffs, n_dropped = _pair_differences(data, outcomes, treat, strata)
    n_pairs = len(diffs)
    ranks = stats.rankdata(np.abs(diffs), axis=0)
    if phi is not None:
        # all outcomes at once, so that they share one scaling constant
        flat = ranks.ravel() / n_pairs
        scores = _block_weights(flat, phi, n_pairs if exact else None)
        ranks = scores.reshape(ranks.shape)
    elif exact:
        raise MethodIncompatibility(
            f"{_WHO}: exact=True refers to the scores of phi=.",
            recovery_hint="Pass phi=(m, m1, m2), or drop exact=True.",
        )
    up, down = ranks * (diffs > 0), ranks * (diffs < 0)

    def bound(a: np.ndarray, b: np.ndarray, g: float) -> Dict[str, float]:
        """``a`` and ``b``: a pair's contribution as observed and reversed."""
        p = g / (1.0 + g)
        mean = float(np.sum(p * np.maximum(a, b) + (1 - p) * np.minimum(a, b)))
        var = float(p * (1 - p) * np.sum((a - b) ** 2))
        statistic = float(a.sum())
        dev = (statistic - mean) / np.sqrt(var) if var > 0 else 0.0
        return {
            "Gamma": g,
            "pvalue": _eng.upper_pvalue(dev),
            "deviate": dev,
            "statistic": statistic,
            "expectation": mean,
            "variance": var,
        }

    def row_at(g: float) -> Dict[str, float]:
        row = bound(up @ w, down @ w, g)
        if correction == "scheffe":
            squared = max(0.0, row["deviate"]) ** 2
            row["pvalue"] = float(stats.chi2.sf(squared, len(w)))
        return row

    detail = pd.DataFrame([row_at(float(g)) for g in gammas])
    single = pd.DataFrame(
        [bound(up[:, j], down[:, j], float(gammas[0])) for j in range(len(w))],
        index=pd.Index(outcomes, name="outcome"),
    ).drop(columns="Gamma")
    critical = _eng.solve_gamma(lambda g: row_at(g)["pvalue"], alpha)
    return CoherentTestResult(
        method="Coherent signed-rank test of several outcomes",
        pvalue=float(detail["pvalue"].iloc[0]),
        gamma=float(gammas[0]),
        gamma_critical=float(critical),
        statistic=float(detail["statistic"].iloc[0]),
        alternative="greater",
        alpha=alpha,
        detail=detail,
        diagnostics={
            "n_pairs": n_pairs,
            "n_pairs_dropped": n_dropped,
            "phi": "wilcoxon ranks" if phi is None else str(phi),
            "correction": correction,
        },
        outcome_weights=dict(zip(outcomes, map(float, w))),
        by_outcome=single,
    )


def _weights(outcomes: List[str], given: Any) -> np.ndarray:
    if not outcomes or len(set(outcomes)) != len(outcomes):
        raise MethodIncompatibility(
            f"{_WHO}: y must be a list of different outcome columns.",
            recovery_hint="Pass y=['math', 'verbal'].",
        )
    if given is None:
        return np.ones(len(outcomes))
    if isinstance(given, dict):
        if set(given) != set(outcomes):
            raise MethodIncompatibility(
                f"{_WHO}: outcome_weights must name every outcome once.",
                recovery_hint=f"The outcomes are {outcomes}.",
            )
        given = [given[v] for v in outcomes]
    w = np.asarray(given, dtype=float)
    if w.shape != (len(outcomes),) or not np.all(np.isfinite(w)) or not np.any(w):
        raise MethodIncompatibility(
            f"{_WHO}: outcome_weights needs one finite weight per outcome, not all "
            "zero.",
            recovery_hint=f"There are {len(outcomes)} outcomes.",
        )
    return w


def _pair_differences(
    data: pd.DataFrame, outcomes: List[str], treat: str, strata: str
) -> "tuple[np.ndarray, int]":
    require_columns(data, [*outcomes, treat, strata], function=_WHO)
    d = data[[*outcomes, treat, strata]]
    d = d[d[strata].notna()]
    if not d[treat].dropna().isin([0, 1]).all():
        raise MethodIncompatibility(
            f"{_WHO}: the treat column must be coded 0/1.",
            recovery_hint=f"Recode {treat!r} to 1 for treated and 0 for control.",
        )
    n_pairs = d[strata].nunique()
    d = d[~d[strata].isin(d.loc[d.isna().any(axis=1), strata])]
    d = d.sort_values([strata, treat], kind="stable")
    by = d.groupby(strata, sort=True)[treat]
    shape = by.agg(["size", "sum"])
    if ((shape["size"] != 2) | (shape["sum"] != 1)).any():
        raise MethodIncompatibility(
            f"{_WHO}: every pair needs one treated individual and one control.",
            recovery_hint="Use sp.rosenbaum_mstat or sp.rosenbaum_stratified, one "
            "outcome at a time, for matched sets of another shape.",
        )
    n_dropped = int(n_pairs - len(shape))
    if n_dropped:
        warnings.warn(
            f"{_WHO}: dropped {n_dropped} pairs with missing values.",
            UserWarning,
            stacklevel=3,
        )
    if len(shape) < 2:
        raise DataInsufficient(
            f"{_WHO}: {len(shape)} complete pairs.",
            recovery_hint="Check the strata column and the missing values.",
        )
    v = d[outcomes].to_numpy(dtype=float)
    return v[1::2] - v[0::2], n_dropped


def planned_scheffe(n_outcomes: int, alpha: float = 0.05) -> Dict[str, float]:
    """Critical values for one planned and all other combinations of outcomes.

    Test the planned combination of ``n_outcomes`` normal statistics
    against ``critical_planned`` and the square of every other standardised
    combination against ``critical_any``. The two parts spend the same
    level, and together they reject a true null hypothesis with probability
    ``alpha`` [@rosenbaum2020combining]. Because the planned combination is
    one of all, the planned test loses little.

    Parameters
    ----------
    n_outcomes : int
        Number of outcomes, at least 2.
    alpha : float, default 0.05
        Joint level.

    Returns
    -------
    dict
        ``critical_planned`` (compare a one-sided deviate with it),
        ``critical_any`` (compare a squared deviate with it), ``level_each``
        (the level of either part alone) and ``alpha``.

    Notes
    -----
    R ``sensitivitymult::planScheffe``, which solves to about 1e-6.

    Examples
    --------
    >>> import statspai as sp
    >>> crit = sp.planned_scheffe(2)
    >>> round(crit["critical_planned"], 3), round(crit["critical_any"], 3)
    (1.895, 7.077)

    References
    ----------
    [@rosenbaum2020combining]
    """
    if isinstance(n_outcomes, bool) or int(n_outcomes) != n_outcomes or n_outcomes < 2:
        raise MethodIncompatibility(
            f"planned_scheffe: n_outcomes must be an integer of at least 2; got "
            f"{n_outcomes!r}.",
            recovery_hint="With one outcome there is only the planned test.",
        )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"planned_scheffe: alpha must be between 0 and 1; got {alpha}.",
            recovery_hint="Use alpha=0.05.",
        )
    k = int(n_outcomes)

    def joint(level: float) -> float:
        a, c = stats.norm.isf(level), stats.chi2.isf(level, k)
        # P(no rejection) = P(Z < a, Z^2 + R < c) with R chi-squared on k - 1
        root = float(np.sqrt(c))
        keep, _ = integrate.quad(
            lambda v: stats.norm.pdf(v) * stats.chi2.cdf(c - v * v, k - 1),
            -root,
            min(float(a), root),
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        return 1.0 - float(keep)

    level = float(
        optimize.brentq(lambda v: joint(v) - alpha, alpha / 2, alpha, xtol=1e-14)
    )
    return {
        "critical_planned": float(stats.norm.isf(level)),
        "critical_any": float(stats.chi2.isf(level, k)),
        "level_each": level,
        "alpha": float(alpha),
    }


__all__ = ["coherent_signed_rank", "CoherentTestResult", "planned_scheffe"]
