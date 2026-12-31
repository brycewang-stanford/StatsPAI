"""Sensitivity analysis with Huber--Maritz M-statistics in matched sets.

:func:`rosenbaum_mstat` tests no effect (or an additive effect ``tau``) with
the sum of the treated individuals' M-scores, bounds the p-value under hidden
bias, and inverts the test for an interval of point estimates and a
confidence interval.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import require_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _sens_engine as _eng
from .rosenbaum_strata import SensitivityTestResult, _check_common
from .weighted_rank import PhiSpec, _block_weights, _last_true

_WHO = "rosenbaum_mstat"


@dataclass(repr=False)
class MStatSensitivityResult(SensitivityTestResult):
    """Result of :func:`rosenbaum_mstat`.

    Attributes
    ----------
    estimate : tuple of float or None
        Smallest and largest point estimate of the additive effect at the
        first ``gamma`` (equal at ``gamma = 1``); with ``ci=True``.
    conf_int : tuple of float or None
        Confidence interval at the first ``gamma``; with ``ci=True``.

    The other attributes are those of :class:`SensitivityTestResult`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"pair": np.repeat(np.arange(50), 2),
    ...                    "z": np.tile([1, 0], 50)})
    >>> df["y"] = df["z"] + rng.normal(size=100)
    >>> res = sp.rosenbaum_mstat(df, "y", "z", "pair", gamma=1.5, ci=True)
    >>> bool(res.conf_int[0] < res.estimate[0] < res.estimate[1])
    True
    """

    _citation_keys = ("rosenbaum2007sensitivity",)

    estimate: Optional[Tuple[float, float]] = None
    conf_int: Optional[Tuple[float, float]] = None

    def __repr__(self) -> str:
        return super().__repr__().replace("SensitivityTest", "MStatSensitivity", 1)

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """One row per ``Gamma``: bounds, and intervals when computed."""
        return self.detail.copy()


class _Sets:
    """Matched sets with the M-scores of their outcomes."""

    def __init__(
        self,
        y: np.ndarray,
        z: np.ndarray,
        codes: np.ndarray,
        *,
        inner: float,
        trim: float,
        quantile: float,
        average: str,
        phi: Optional[PhiSpec] = None,
        who: str = _WHO,
    ) -> None:
        self.who = who
        self.inner, self.trim, self.quantile = inner, trim, quantile
        self.average, self.phi = average, phi
        order = np.argsort(codes, kind="stable")
        self.y, self.z, codes = y[order], z[order], codes[order]
        sizes = np.bincount(codes)
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        counts = np.rint(np.bincount(codes, weights=self.z)).astype(int)
        informative = (counts > 0) & (counts < sizes)
        self.n_dropped = int((~informative).sum())
        self.n_sets = int(informative.sum())
        # sets of one size and one number of treated are handled together;
        # sets with one arm only still inform the scale
        self.blocks: List[Tuple[np.ndarray, int, bool]] = []
        for size in np.unique(sizes):
            for k in np.unique(counts[sizes == size]):
                own = np.flatnonzero((sizes == size) & (counts == k))
                rows = starts[own][:, None] + np.arange(size)
                self.blocks.append((rows, int(k), bool(0 < k < size)))

    def scores(self, sign: float, tau: float) -> List[Tuple[np.ndarray, np.ndarray]]:
        """M-scores and treatment of every informative block of sets."""
        v = sign * (self.y - tau * self.z)
        diffs = [
            v[rows][:, :, None] - v[rows][:, None, :] for rows, _, _ in self.blocks
        ]
        free = self.inner == 0 and np.isinf(self.trim)
        scale = 1.0
        if not free:
            gaps = []
            for d in diffs:
                i, j = np.triu_indices(d.shape[1], 1)
                gaps.append(np.abs(d[:, i, j]).ravel())
            scale = float(np.quantile(np.concatenate(gaps), self.quantile))
            if not scale > 0:
                raise MethodIncompatibility(
                    f"{self.who}: the {self.quantile:g} quantile of the absolute "
                    "within-set differences is zero, so the scores have no scale.",
                    recovery_hint="Raise scale_quantile= (say 0.9), or use "
                    "trim=numpy.inf with inner=0, which needs no scale.",
                )
        out = []
        for (rows, k, informative), d in zip(self.blocks, diffs):
            if not informative:
                continue
            size = rows.shape[1]
            total = (d if free else self._psi(d / scale)).sum(axis=2)
            if self.average == "treated":
                total = total / ((size - 1) * self.n_sets)
            else:
                total = total / size
            out.append((total, self.z[rows]))
        return out

    def _psi(self, x: np.ndarray) -> np.ndarray:
        size = np.abs(x)
        if np.isinf(self.trim):
            return np.asarray(np.sign(x) * np.maximum(size - self.inner, 0.0))
        if self.inner == self.trim:
            return np.asarray(np.sign(x) * (size >= self.trim))
        rise = (size - self.inner) / (self.trim - self.inner)
        return np.asarray(np.sign(x) * np.clip(rise, 0.0, 1.0))

    def problem(
        self, sign: float, tau: float
    ) -> Tuple[float, Callable[[float], List[_eng._Group]]]:
        """Statistic and, for any ``Gamma``, the moments of every set."""
        blocks = self.scores(sign, tau)
        weights = [np.ones(len(q)) for q, _ in blocks]
        if self.phi is not None:
            spread = np.concatenate([np.ptp(q, axis=1) for q, _ in blocks])
            ranks = stats.rankdata(spread) / len(spread)
            cuts = np.cumsum([len(q) for q, _ in blocks])[:-1]
            weights = np.split(_block_weights(ranks, self.phi), cuts)
        statistic = float(
            sum(np.sum(w * (q * z).sum(axis=1)) for w, (q, z) in zip(weights, blocks))
        )
        ordered = [np.sort(q, axis=1) for q, _ in blocks]
        n_treated = [int(round(float(z[0].sum()))) for _, z in blocks]

        def groups(gamma: float) -> List[_eng._Group]:
            return [
                _eng._Group(w, *_eng.moment_tables(q, k, gamma))
                for w, q, k in zip(weights, ordered, n_treated)
            ]

        return statistic, groups


def rosenbaum_mstat(
    data: pd.DataFrame,
    y: str,
    treat: str,
    strata: str,
    *,
    gamma: Union[float, Sequence[float]] = 1.0,
    inner: float = 0.0,
    trim: float = 3.0,
    scale_quantile: float = 0.5,
    tau: float = 0.0,
    average: str = "sets",
    phi: Optional[PhiSpec] = None,
    alternative: str = "greater",
    alpha: float = 0.05,
    ci: bool = False,
    bound: str = "separable",
) -> MStatSensitivityResult:
    r"""Sensitivity analysis with a Huber M-statistic in matched sets.

    Every individual gets the score ``sum_k psi((y_j - y_k) / s) / n_i``
    over the others in the matched set of size ``n_i``, with ``s`` the
    ``scale_quantile`` quantile of all absolute within-set differences. The
    test statistic is the sum of the treated individuals' scores. When two
    individuals in a set may differ in their odds of treatment by a factor
    of at most ``gamma`` because of an unobserved covariate, the function
    bounds the one-sided p-value [@rosenbaum2007sensitivity].

    Parameters
    ----------
    data : DataFrame
        One row per individual.
    y : str
        Outcome column.
    treat : str
        0/1 treatment column.
    strata : str
        Matched set. A set may hold one treated individual and any number of
        controls, or (full matching) several treated individuals.
    gamma : float or sequence of float, default 1.0
        Sensitivity parameter(s), ``>= 1``.
    inner, trim : float, default 0 and 3
        ``psi`` is odd; for ``w >= 0`` it is 0 up to ``inner``, rises linearly
        and stays at 1 from ``trim`` on. ``inner=0`` is Huber's function,
        ``inner=0.5`` often gives a higher design sensitivity
        [@rosenbaum2013impact], and ``trim=numpy.inf`` with ``inner=0`` uses
        the outcomes themselves (the permutational t-test).
    scale_quantile : float, default 0.5
        Quantile of the absolute within-set differences that scales them.
    tau : float, default 0
        The additive effect under the null hypothesis.
    average : {"sets", "treated"}, default "sets"
        ``"sets"`` divides a set's score by its size, which weights sets of
        unequal size efficiently in a randomised experiment. ``"treated"``
        divides by the number of controls and by the number of sets, so that
        with ``trim=numpy.inf`` the statistic is the average effect on the
        treated; it needs exactly one treated individual per set.
    phi : str, (m, m1, m2) or callable, optional
        Weights that grow with the spread of a set's scores
        [@rosenbaum2014weighted], named as in :func:`weighted_rank`;
        ``None`` weights all sets alike. ``(20, 14, 20)`` is the fixed choice
        of the article, ``(2, 2, 2)`` are Quade's ranks.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        Direction of the effect. Two-sided p-values double the smaller
        one-sided bound.
    alpha : float, default 0.05
        Level of ``gamma_critical`` and of the confidence interval.
    ci : bool, default False
        Invert the test for every ``gamma``: the interval of Hodges--Lehmann
        point estimates and the ``1 - alpha`` confidence interval, one-sided
        unless ``alternative="two-sided"``. Not with weights that fall as
        the spread grows, such as ``(20, 12, 19)``.
    bound : {"separable", "taylor"}, default "separable"
        How the worst case is found over sets; see
        :func:`rosenbaum_stratified`.

    Returns
    -------
    MStatSensitivityResult
        ``.pvalue``, ``.gamma_critical``, ``.estimate``, ``.conf_int``, and
        ``.detail`` with one row per ``gamma``.

    Warns
    -----
    UserWarning
        Rows with a missing value were dropped, or sets lack one arm. Such
        sets enter the scale only.

    Notes
    -----
    With the defaults this is R ``sensitivitymult::senm`` and ``senmCI``;
    ``trim=2.5`` is ``sensitivitymv::senmv``; ``phi=`` gives
    ``sensitivitymw::senmw`` (its methods "w", "f", "s", "l" and "q" are
    ``(20, 12, 20)``, ``(20, 14, 20)``, ``(20, 16, 20)``, ``(20, 12, 19)`` and
    ``(2, 2, 2)``, with another constant in the statistic; method "p" is
    ``inner=0.5, trim=2``); sets with several treated individuals follow
    ``sensitivityfull::senfm``. The interval reported by the R functions for
    one-sided alternatives is named after its finite end.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 80
    >>> df = pd.DataFrame({"set": np.repeat(np.arange(n), 3),
    ...                    "z": np.tile([1, 0, 0], n)})
    >>> df["y"] = 0.8 * df["z"] + rng.standard_t(4, size=3 * n)
    >>> res = sp.rosenbaum_mstat(df, "y", "z", "set", gamma=[1, 2], ci=True,
    ...                          alternative="two-sided")
    >>> res.detail[["Gamma", "estimate_low", "estimate_high"]].round(2)
       Gamma  estimate_low  estimate_high
    0    1.0          1.06           1.06
    1    2.0          0.62           1.50

    References
    ----------
    [@rosenbaum2007sensitivity], [@rosenbaum2013impact],
    [@rosenbaum2014weighted]
    """
    gammas = _check_common(alternative, alpha, gamma)
    _check_options(inner, trim, scale_quantile, average, bound)
    sets, n_rows_dropped = _read_sets(
        data, y, treat, strata, inner, trim, scale_quantile, average, phi
    )
    sides = {"greater": [1.0], "less": [-1.0], "two-sided": [1.0, -1.0]}[alternative]
    factor = float(len(sides))
    kappa = float(stats.norm.isf(alpha / factor))
    built = {s: sets.problem(s, tau) for s in sides}
    taylor = bound == "taylor"

    def row_at(g: float) -> Dict[str, Any]:
        rows = []
        for s, (statistic, groups) in built.items():
            piece = _eng.combine(groups(g), kappa)
            dev = piece.deviate(statistic, taylor)
            rows.append((_eng.upper_pvalue(dev), s, dev, statistic, piece))
        p, s, dev, statistic, piece = min(rows, key=lambda r: r[0])
        return {
            "Gamma": g,
            "pvalue": min(1.0, factor * p),
            "deviate": s * dev,
            "statistic": s * statistic,
            "expectation": s
            * (piece.expectation_taylor if taylor else piece.expectation),
            "variance": piece.variance_taylor if taylor else piece.variance,
        }

    rows = [row_at(float(g)) for g in gammas]
    if ci:
        _refuse_falling_weights(phi)
        for row in rows:
            row.update(_invert(sets, row["Gamma"], kappa, taylor, alternative))
    detail = pd.DataFrame(rows)
    critical = _eng.solve_gamma(lambda g: row_at(g)["pvalue"], alpha)
    first = detail.iloc[0]
    z = sets.z
    return MStatSensitivityResult(
        method="Sensitivity analysis with a Huber M-statistic",
        pvalue=float(first["pvalue"]),
        gamma=float(gammas[0]),
        gamma_critical=float(critical),
        statistic=float(first["statistic"]),
        alternative=alternative,
        alpha=alpha,
        detail=detail,
        diagnostics={
            "inner": inner,
            "trim": trim,
            "scale_quantile": scale_quantile,
            "average": average,
            "phi": "none" if phi is None else str(phi),
            "bound": bound,
            "tau": tau,
            "n_sets": sets.n_sets,
            "n_sets_dropped": sets.n_dropped,
            "n_rows_dropped": n_rows_dropped,
            "n_treated": int(z.sum()),
            "n_control": int(len(z) - z.sum()),
        },
        estimate=_pair(first, "estimate_low", "estimate_high") if ci else None,
        conf_int=_pair(first, "ci_lower", "ci_upper") if ci else None,
    )


def _pair(row: pd.Series, low: str, high: str) -> Tuple[float, float]:
    return float(row[low]), float(row[high])


def _check_options(
    inner: float,
    trim: float,
    quantile: float,
    average: str = "sets",
    bound: str = "separable",
    who: str = _WHO,
) -> None:
    if not 0 <= inner <= trim or trim == 0 or np.isinf(inner):
        raise MethodIncompatibility(
            f"{who}: need 0 <= inner <= trim and trim > 0; got inner={inner}, "
            f"trim={trim}.",
            recovery_hint="Huber's function is inner=0, trim=3.",
        )
    if not 0 < quantile < 1:
        raise MethodIncompatibility(
            f"{who}: scale_quantile must lie strictly between 0 and 1.",
            recovery_hint="Use 0.5, the median absolute difference.",
        )
    if average not in ("sets", "treated"):
        raise MethodIncompatibility(
            f"{who}: average must be 'sets' or 'treated'; got {average!r}.",
            recovery_hint="Use 'treated' for the average effect on the treated.",
        )
    if bound not in ("separable", "taylor"):
        raise MethodIncompatibility(
            f"{who}: bound must be 'separable' or 'taylor'; got {bound!r}.",
            recovery_hint="'separable' is what the R packages use.",
        )


def _read_sets(
    data: pd.DataFrame,
    y: str,
    treat: str,
    strata: str,
    inner: float,
    trim: float,
    quantile: float,
    average: str,
    phi: Optional[PhiSpec],
) -> Tuple[_Sets, int]:
    require_columns(data, [y, treat, strata], function=_WHO)
    d = data[[y, treat, strata]].dropna()
    n_lost = len(data) - len(d)
    if n_lost:
        warnings.warn(
            f"{_WHO}: dropped {n_lost} rows with missing values.",
            UserWarning,
            stacklevel=3,
        )
    z = d[treat].to_numpy()
    if not pd.Series(z).isin([0, 1]).all():
        raise MethodIncompatibility(
            f"{_WHO}: the treat column must be coded 0/1.",
            recovery_hint=f"Recode {treat!r} to 1 for treated and 0 for control.",
        )
    sets = _Sets(
        d[y].to_numpy(dtype=float),
        z.astype(float),
        pd.factorize(d[strata], sort=True)[0],
        inner=inner,
        trim=trim,
        quantile=quantile,
        average=average,
        phi=phi,
    )
    if sets.n_sets == 0:
        raise DataInsufficient(
            f"{_WHO}: no matched set holds both a treated individual and a control.",
            recovery_hint="Check the treat and strata columns.",
            diagnostics={"n_rows": int(len(d))},
        )
    if sets.n_dropped:
        warnings.warn(
            f"{_WHO}: {sets.n_dropped} matched sets lack a treated individual or a "
            "control; they enter the scale of the scores only.",
            UserWarning,
            stacklevel=3,
        )
    if average == "treated" and any(k != 1 for _, k, ok in sets.blocks if ok):
        raise MethodIncompatibility(
            f"{_WHO}: average='treated' needs exactly one treated individual in "
            "every set.",
            recovery_hint="Use average='sets' after full matching.",
        )
    return sets, n_lost


def _refuse_falling_weights(phi: Optional[PhiSpec]) -> None:
    if phi is None:
        return
    grid = _block_weights(np.linspace(0.005, 1.0, 200), phi)
    if np.any(np.diff(grid) < -1e-12 * max(1.0, float(grid.max()))):
        raise MethodIncompatibility(
            f"{_WHO}: ci=True needs block weights that do not fall as the spread "
            "of a set grows; with falling weights the test is not monotone in the "
            "effect.",
            recovery_hint="Use phi=(m, m1, m) such as (20, 14, 20), or ci=False.",
        )


def _invert(
    sets: _Sets, gamma: float, kappa: float, taylor: bool, alternative: str
) -> Dict[str, float]:
    """Point estimates and confidence limits from the tests of every shift."""
    span = float(np.ptp(sets.y)) * (1 + 1e-9) + 1e-9

    def excess(sign: float, shift: float, crit: float) -> float:
        # standardised statistic minus the critical value, at sign * shift
        statistic, groups = sets.problem(sign, sign * shift)
        piece = _eng.combine(groups(gamma), kappa)
        if crit == 0.0:
            return statistic - piece.expectation
        return piece.deviate(statistic, taylor) - crit

    def limit(sign: float, crit: float) -> float:
        return sign * _last_true(lambda t: excess(sign, t, crit) >= 0.0, -span, span)

    low, high = limit(1.0, 0.0), limit(-1.0, 0.0)
    return {
        "estimate_low": min(low, high),
        "estimate_high": max(low, high),
        "ci_lower": limit(1.0, kappa) if alternative != "less" else -np.inf,
        "ci_upper": limit(-1.0, kappa) if alternative != "greater" else np.inf,
    }


__all__ = ["rosenbaum_mstat", "MStatSensitivityResult"]
