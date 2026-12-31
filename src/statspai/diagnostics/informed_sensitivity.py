"""Sensitivity analysis informed by a test for hidden bias."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize

from .._deferred import stats
from .._input_validation import require_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _informed_qp as _qp
from .rosenbaum_mstat import _check_options, _Sets
from .rosenbaum_strata import SensitivityTestResult, _check_common

_WHO = "informed_sensitivity"
_GAMMA_MAX = 1e3

Limits = List[Tuple[_qp.Statistic, float]]


@dataclass(repr=False)
class InformedSensitivityResult(SensitivityTestResult):
    """Result of :func:`informed_sensitivity`.

    Attributes
    ----------
    pvalue : float
        Largest two-sided p-value of the primary outcome over the biased
        assignment mechanisms that the tests for bias do not reject, at the
        first ``gamma``; ``nan`` when they reject every such mechanism.
    gamma_bias : float
        Smallest ``Gamma`` at which some biased assignment is compatible with
        the unaffected outcomes.
    gamma_critical : float
        Up to this ``Gamma``, no effect together with a bias of at most
        ``Gamma`` is rejected, by the primary test or by a test for bias.
    alpha_bias : dict
        Level of the test for bias of every unaffected outcome.

    The other attributes are those of :class:`SensitivityTestResult`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"pair": np.repeat(np.arange(60), 2),
    ...                    "z": np.tile([1, 0], 60)})
    >>> df["y"] = df["z"] + rng.normal(size=120)
    >>> df["y0"] = 0.4 * df["z"] + rng.normal(size=120)
    >>> res = sp.informed_sensitivity(df, "y", ["y0"], "z", "pair", gamma=2)
    >>> bool(res.gamma_bias < res.gamma_critical)
    True
    """

    _citation_keys = ("rosenbaum2023sensitivity",)

    gamma_bias: float = float("nan")
    alpha_bias: Dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"InformedSensitivityResult(gamma={self.gamma:g}, "
            f"pvalue={self.pvalue:.4g}, gamma_bias={self.gamma_bias:.3f}, "
            f"gamma_critical={self.gamma_critical:.3f})"
        )

    def summary(self) -> str:
        """Text summary."""
        total = self.alpha + sum(self.alpha_bias.values())
        head = (
            f"Bias test rejects all biases up to Gamma = {self.gamma_bias:.4f}\n"
            f"No effect is rejected up to Gamma       = {self.gamma_critical:.4f}\n"
            f"Joint level (Bonferroni)                = {total:.4g}\n"
        )
        return head + "\n" + super().summary()

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """One row per ``Gamma``."""
        return self.detail.copy()


def informed_sensitivity(
    data: pd.DataFrame,
    y: str,
    unaffected: Union[str, Sequence[str]],
    treat: str,
    strata: str,
    *,
    gamma: Union[float, Sequence[float]] = 1.0,
    alpha: float = 0.05,
    alpha_bias: Optional[Union[float, Sequence[float]]] = None,
    inner: float = 0.0,
    trim: float = 3.0,
    scale_quantile: float = 0.5,
) -> InformedSensitivityResult:
    r"""Sensitivity analysis limited to biases that pass a test for bias.

    An outcome known to be unaffected by the treatment tests for hidden bias.
    If treated and control individuals differ on it, small biases are ruled
    out; if they do not, biases that would have moved it are ruled out. The
    usual sensitivity analysis maximises the p-value of the primary outcome
    over all assignment mechanisms with a bias of at most ``gamma``. This one
    maximises over those that the test for bias does not reject, which can
    only lower the bound [@rosenbaum2023sensitivity].

    Parameters
    ----------
    data : DataFrame
        One row per individual.
    y : str
        Primary outcome column.
    unaffected : str or list of str
        Outcomes known to be unaffected by the treatment.
    treat : str
        0/1 treatment column.
    strata : str
        Matched set, with exactly one treated individual and any number of
        controls.
    gamma : float or sequence of float, default 1.0
        Sensitivity parameter(s), ``>= 1``.
    alpha : float, default 0.05
        Level of the two-sided test of no effect on ``y``.
    alpha_bias : float or sequence of float, optional
        Level of the two-sided test for bias of each unaffected outcome;
        default ``alpha``. The joint level is at most the sum of all levels:
        ``alpha=0.04, alpha_bias=0.01`` keeps it at 0.05.
    inner, trim, scale_quantile : float, default 0, 3 and 0.5
        M-scores of every outcome, as in :func:`rosenbaum_mstat`.
        ``trim=numpy.inf`` with ``inner=0`` uses the outcomes themselves.

    Returns
    -------
    InformedSensitivityResult
        ``.pvalue``, ``.gamma_bias``, ``.gamma_critical`` and ``.detail`` with
        one row per ``gamma``: ``feasible`` (does a bias of that size survive
        the tests for bias), ``pvalue``, ``pvalue_joint`` (``pvalue`` plus the
        levels of the tests for bias), ``pvalue_uninformed`` (the bound
        without the unaffected outcomes), ``deviate``, and the deviate of every
        unaffected outcome at the same assignment probabilities.

    Warns
    -----
    UserWarning
        Rows with a missing value were dropped, or sets lack one arm.

    Notes
    -----
    In matched set ``i`` let ``theta_ij`` be the chance that individual ``j``
    is the treated one, with ``theta_ij <= gamma * theta_ik``. The treated
    total of the scores ``q`` has expectation ``E(theta)`` and variance
    ``V(theta)``. With ``c`` the squared normal critical value, the statement
    "the two-sided test does not reject" is ``(T - E)^2 - c V <= 0``, a convex
    quadratic in ``theta``, so the constrained problem is a convex program. It
    is solved here by an interior-point method, to a duality gap of 1e-9 for
    statistics of unit variance. R ``informedSen`` poses the same program and
    needs the commercial solver Gurobi; it answers yes or no at the given
    levels, while ``pvalue`` here is the level at which the answer changes.

    The p-value is two-sided. If the direction of the effect was fixed in
    advance and ``deviate`` has that sign, half of it is the one-sided bound.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> n = 200
    >>> df = pd.DataFrame({"set": np.repeat(np.arange(n), 3),
    ...                    "z": np.tile([1, 0, 0], n)})
    >>> u = rng.normal(size=3 * n)
    >>> df["y"] = 0.8 * df["z"] + u + 0.5 * rng.normal(size=3 * n)
    >>> df["placebo"] = u + 0.3 * rng.normal(size=3 * n)
    >>> res = sp.informed_sensitivity(df, "y", "placebo", "z", "set",
    ...                               gamma=[2, 3], alpha=0.04,
    ...                               alpha_bias=0.01)
    >>> res.detail[["Gamma", "pvalue", "pvalue_uninformed"]].round(4)
       Gamma  pvalue  pvalue_uninformed
    0    2.0  0.0007             0.0011
    1    3.0  0.0607             0.2933

    References
    ----------
    [@rosenbaum2023sensitivity], [@rosenbaum2007sensitivity]
    """
    gammas = _check_common("two-sided", alpha, gamma)
    _check_options(inner, trim, scale_quantile, who=_WHO)
    names = [unaffected] if isinstance(unaffected, str) else list(unaffected)
    if not names or y in names or len(set(names)) < len(names):
        raise MethodIncompatibility(
            f"{_WHO}: unaffected= needs at least one column, without repeats "
            "and without the primary outcome.",
            recovery_hint="Without an unaffected outcome use "
            "sp.rosenbaum_mstat(..., alternative='two-sided').",
        )
    levels = np.atleast_1d(
        np.asarray(alpha if alpha_bias is None else alpha_bias, dtype=float)
    )
    if levels.size == 1:
        levels = np.repeat(levels, len(names))
    if levels.size != len(names) or not np.all((levels > 0) & (levels < 1)):
        raise MethodIncompatibility(
            f"{_WHO}: alpha_bias must be one level in (0, 1), or one for each "
            f"of the {len(names)} unaffected outcomes.",
            recovery_hint="Pass a single number such as alpha_bias=0.01.",
        )
    scores = dict(inner=inner, trim=trim, quantile=scale_quantile)
    built, counts = _statistics(data, [y] + names, treat, strata, scores)
    goal = built[y]
    limits = [
        (built[name], float(stats.norm.isf(a / 2) ** 2))
        for name, a in zip(names, levels)
    ]
    rows = [_row(goal, limits, names, float(g), levels.sum()) for g in gammas]
    gamma_bias = _bias_threshold(limits)
    critical = _critical(goal, stats.norm.isf(alpha / 2) ** 2, limits, gamma_bias)
    return InformedSensitivityResult(
        method="Sensitivity analysis informed by a test for hidden bias",
        pvalue=rows[0]["pvalue"],
        gamma=float(gammas[0]),
        gamma_critical=critical,
        statistic=counts.pop("statistic"),
        alternative="two-sided",
        alpha=alpha,
        detail=pd.DataFrame(rows),
        diagnostics={**counts, "inner": inner, "trim": trim},
        gamma_bias=gamma_bias,
        alpha_bias=dict(zip(names, levels.tolist())),
    )


def _statistics(
    data: pd.DataFrame,
    outcomes: List[str],
    treat: str,
    strata: str,
    options: Dict[str, float],
) -> Tuple[Dict[str, _qp.Statistic], Dict[str, Any]]:
    """Standardised M-statistics of all outcomes on the same matched sets."""
    require_columns(data, outcomes + [treat, strata], function=_WHO)
    d = data[outcomes + [treat, strata]].dropna()
    lost = len(data) - len(d)
    if lost:
        warnings.warn(
            f"{_WHO}: dropped {lost} rows with missing values.",
            UserWarning,
            stacklevel=3,
        )
    z = d[treat].to_numpy()
    if not pd.Series(z).isin([0, 1]).all():
        raise MethodIncompatibility(
            f"{_WHO}: the treat column must be coded 0/1.",
            recovery_hint=f"Recode {treat!r} to 1 for treated and 0 for control.",
        )
    codes = pd.factorize(d[strata], sort=True)[0]
    out: Dict[str, _qp.Statistic] = {}
    raw = np.nan
    for name in outcomes:
        sets = _Sets(
            d[name].to_numpy(dtype=float),
            z.astype(float),
            codes,
            average="sets",
            who=_WHO,
            **options,  # type: ignore[arg-type]
        )
        if sets.n_sets == 0:
            raise DataInsufficient(
                f"{_WHO}: no matched set holds a treated individual and a control.",
                recovery_hint="Check the treat and strata columns.",
                diagnostics={"n_rows": int(len(d))},
            )
        if any(k != 1 for _, k, ok in sets.blocks if ok):
            raise MethodIncompatibility(
                f"{_WHO}: every matched set needs exactly one treated individual.",
                recovery_hint="Split or drop sets with several treated "
                "individuals, or use sp.rosenbaum_mstat, which allows them.",
            )
        blocks = sets.scores(1.0, 0.0)
        value = float(sum((q * t).sum() for q, t in blocks))
        raw = value if name == outcomes[0] else raw
        if not any(np.ptp(q, axis=1).any() for q, _ in blocks):
            raise DataInsufficient(
                f"{_WHO}: {name!r} does not vary within the matched sets.",
                recovery_hint="Drop this outcome; it carries no information.",
            )
        out[name] = _qp.standardized([q for q, _ in blocks], value)
    if sets.n_dropped:
        warnings.warn(
            f"{_WHO}: {sets.n_dropped} matched sets lack a treated individual or a "
            "control; they enter the scale of the scores only.",
            UserWarning,
            stacklevel=3,
        )
    return out, {
        "statistic": raw,
        "n_sets": sets.n_sets,
        "n_sets_dropped": sets.n_dropped,
        "n_rows_dropped": lost,
    }


def _feasible(limits: Limits, gamma: float) -> bool:
    if gamma > 1:
        return _qp.feasible(limits, gamma)
    return all(st.excess(_qp.uniform(st.scores), c) < 0 for st, c in limits)


def _row(
    goal: _qp.Statistic,
    limits: Limits,
    names: List[str],
    gamma: float,
    spent: float,
) -> Dict[str, Any]:
    """The line of the results table for one ``gamma``."""
    out: Dict[str, Any] = {"Gamma": gamma, "feasible": _feasible(limits, gamma)}

    def worst(bounds: Limits) -> Tuple[List[np.ndarray], float]:
        if gamma > 1:
            return _qp.smallest_deviate(goal, bounds, gamma)
        theta = _qp.uniform(goal.scores)
        return theta, abs(goal.deviate(theta))

    free = float(2 * stats.norm.sf(worst([])[1]))
    keys = ["pvalue", "pvalue_joint", "pvalue_uninformed", "deviate"]
    out.update(dict.fromkeys(keys, np.nan), pvalue_uninformed=free)
    deviates = [np.nan] * len(names)
    if out["feasible"]:
        theta, size = worst(limits)
        out["pvalue"] = float(2 * stats.norm.sf(size))
        out["pvalue_joint"] = min(1.0, out["pvalue"] + float(spent))
        out["deviate"] = float(np.copysign(size, goal.deviate(theta)))
        deviates = [float(st.deviate(theta)) for st, _ in limits]
    out.update({f"deviate_{n}": v for n, v in zip(names, deviates)})
    return out


def _bias_threshold(limits: Limits) -> float:
    """Smallest ``Gamma`` at which the limits can be met together."""

    def alone(stat: _qp.Statistic, level: float) -> float:
        def least(g: float) -> float:
            return _qp.minimize_excess(stat, level, [], g)[1]

        if stat.excess(_qp.uniform(stat.scores), level) < 0:
            return 1.0
        high = 2.0
        while least(high) >= 0:
            high *= 2
            if high > _GAMMA_MAX:
                return float("inf")
        low = high / 2 if high > 2 else 1.0 + 1e-6
        if least(low) < 0:
            return 1.0
        return float(optimize.brentq(least, low, high, xtol=1e-9, rtol=1e-9))

    low = max(alone(stat, level) for stat, level in limits)
    if len(limits) == 1 or not np.isfinite(low):
        return low
    if _feasible(limits, low * (1 + 1e-6) if low > 1 else 1.0):
        return low
    high = 2 * low
    while not _feasible(limits, high):
        low, high = high, 2 * high
        if high > _GAMMA_MAX:
            return float("inf")
    while high - low > 1e-5 * low:
        mid = 0.5 * (low + high)
        low, high = (low, mid) if _feasible(limits, mid) else (mid, high)
    return high


def _critical(
    goal: _qp.Statistic, level: float, limits: Limits, gamma_bias: float
) -> float:
    """Largest ``Gamma`` at which one of the tests always rejects."""
    if not np.isfinite(gamma_bias):
        return float("inf")

    def least(g: float) -> float:
        return _qp.minimize_excess(goal, level, limits, g)[1]

    low = gamma_bias * (1 + 1e-3)  # the program needs an interior
    if gamma_bias == 1.0 and goal.excess(_qp.uniform(goal.scores), level) <= 0:
        return 1.0
    if least(low) <= 0:
        return gamma_bias
    high = 2 * low
    while least(high) > 0:
        low, high = high, 2 * high
        if high > _GAMMA_MAX:
            return float("inf")
    return float(optimize.brentq(least, low, high, xtol=1e-9, rtol=1e-9))


__all__ = ["informed_sensitivity", "InformedSensitivityResult"]
