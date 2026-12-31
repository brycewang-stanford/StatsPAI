"""Rates of small areas: probability maps, empirical Bayes smoothing and the
Moran test adjusted for the population at risk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

from ..._deferred import stats as sp_stats
from ..._result_serialize import ResultProtocolMixin
from ...exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from ._base import SpatialStatistic, finite_vector, permutation_pvalue
from .moran import _check_alternative, _moran_moments, _normal_p

__all__ = ["EBRatesResult", "eb_moran", "eb_rates"]


def counts_and_population(
    cases: Any, population: Any, fn: str, what: str = "population"
) -> Tuple[np.ndarray, np.ndarray]:
    """Validated counts (``>= 0``) and population at risk (``> 0``)."""
    n = finite_vector(cases, "cases", fn)
    x = finite_vector(population, what, fn, n=n.size)
    if np.any(n < 0):
        raise MethodIncompatibility(
            f"{fn}: cases has negative values.",
            recovery_hint="cases are counts of events per area.",
        )
    if np.any(x <= 0):
        raise MethodIncompatibility(
            f"{fn}: {what} must be positive in every area "
            f"({int(np.sum(x <= 0))} are not).",
            recovery_hint="Drop the empty areas from the data and from the weights.",
        )
    if not n.sum() > 0:
        raise DataInsufficient(
            f"{fn}: there are no cases at all.",
            recovery_hint="Rates cannot be compared when every count is zero.",
        )
    return n, x


def _adjacency(w: Any, n: int, fn: str) -> Any:
    """0/1 CSR matrix of the links of ``w`` (a ``W`` object or a matrix)."""
    from ..models.ml import _coerce_W

    M = _coerce_W(w, n_expected=None, row_normalize=False)
    if M.shape != (n, n):
        raise MethodIncompatibility(
            f"{fn}: w is {M.shape[0]} x {M.shape[1]}, there are {n} areas.",
            recovery_hint="Pass weights whose rows follow the order of the counts.",
        )
    A = M.copy()
    A.eliminate_zeros()
    A.data = np.ones_like(A.data)
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


def _marshall_global(n: np.ndarray, x: np.ndarray, family: str) -> Dict[str, Any]:
    p = n / x
    m = float(n.sum() / x.sum())
    s2 = float(np.sum(x * (p - m) ** 2) / x.sum())
    xbar = float(x.mean())
    if family == "poisson":
        a = max(s2 - m / xbar, 0.0)
        noise = m / x
    else:
        if np.any(n > x):
            raise MethodIncompatibility(
                "eb_rates: family='binomial' needs cases <= population.",
                recovery_hint="Use family='poisson' for rates that can exceed 1.",
            )
        a = max((xbar * s2 - m * (1.0 - m)) / (xbar - 1.0), 0.0)
        noise = (m * (1.0 - m) - a) / x
    shrink = a / (a + noise)
    return {
        "eb": m + shrink * (p - m),
        "shrinkage": shrink,
        "parameters": {"mean": m, "variance": float(a)},
    }


def _marshall_local(
    n: np.ndarray, x: np.ndarray, A: Any, convention: str
) -> Dict[str, Any]:
    p = n / x
    k = 1.0 + np.asarray(A.sum(axis=1)).ravel()
    num = n + A @ n
    den = x + A @ x
    m = num / den
    if convention == "geoda":
        # sum_j x_j (p_j - m_i)^2 over the neighbourhood of i, itself included
        sq = np.asarray(
            (x * p**2 + A @ (x * p**2)) - 2.0 * m * num + m**2 * den, dtype=float
        )
        sq = np.maximum(sq, 0.0)
    else:
        d = x * (p - m) ** 2  # each unit's deviation from its own local mean
        sq = d + A @ d
    a = np.maximum(sq / den - m * k / den, 0.0)
    total = a + m / x
    # no cases in the whole neighbourhood: mean and rate are both zero
    shrink = np.divide(a, total, out=np.zeros_like(a), where=total > 0)
    return {
        "eb": m + shrink * (p - m),
        "shrinkage": shrink,
        "parameters": {"mean": m, "variance": a},
    }


def _gamma_poisson(O: np.ndarray, E: np.ndarray) -> Dict[str, Any]:  # noqa: E741
    """Clayton-Kaldor moment equations for the gamma prior ``Ga(nu, alpha)``.

    ``nu / alpha = mean(theta)`` with ``theta = (O + nu) / (E + alpha)`` fixes
    the prior mean for a given ``alpha``; the second equation is then a root
    in ``alpha``.
    """
    n = O.size

    def prior_mean(alpha: float) -> float:
        shrink = alpha / (E + alpha)
        return float(np.sum(O / (E + alpha)) / np.sum(1.0 - shrink))

    def gap(log_alpha: float) -> float:
        alpha = float(np.exp(log_alpha))
        mu = prior_mean(alpha)
        th = (O + mu * alpha) / (E + alpha)
        rhs = float(np.sum((1.0 + alpha / E) * (th - mu) ** 2)) / (n - 1)
        return float(mu / alpha - rhs)

    grid = np.log(float(np.median(E))) + np.linspace(-18.0, 18.0, 145)
    vals = np.array([gap(g) for g in grid])
    # The gap also vanishes in the limit alpha -> inf (all risks equal); the
    # estimate is the sign change at a finite alpha. It is the fixed point
    # that iterating the two equations from the moments of O / E reaches.
    change = np.where((vals[:-1] > 0) & (vals[1:] <= 0))[0]
    change = change[np.exp(grid[change]) < 1e6 * float(np.max(E))]
    if change.size == 0:
        raise ConvergenceFailure(
            "eb_rates(method='gamma'): the moment equations have no solution "
            "with a finite gamma scale; the relative risks vary no more than "
            "Poisson counts with a common risk would.",
            recovery_hint="Use method='global', which then returns the overall "
            "rate, or report the overall rate.",
            diagnostics={"poisson_variance_ratio": _dispersion(O, E)},
        )
    j = int(change[0])
    root = optimize.brentq(gap, grid[j], grid[j + 1], xtol=1e-14, rtol=1e-14)
    alpha = float(np.exp(root))
    nu = prior_mean(alpha) * alpha
    return {
        "rr": (O + nu) / (E + alpha),
        "shrinkage": E / (E + alpha),
        "parameters": {"nu": float(nu), "alpha": alpha},
    }


def _dispersion(O: np.ndarray, E: np.ndarray) -> float:  # noqa: E741
    """Pearson chi-square over its degrees of freedom with a common risk."""
    mu = E * O.sum() / E.sum()
    return float(np.sum((O - mu) ** 2 / mu) / max(O.size - 1, 1))


def _lognormal(
    O: np.ndarray, E: np.ndarray, tol: float, maxiter: int  # noqa: E741
) -> Dict[str, Any]:
    """Clayton-Kaldor EM for log relative risks ``~ N(phi, sigma2)``."""
    c = O + 0.5
    beta = np.log(c / E)
    phi, s2 = float(beta.mean()), float(beta.var(ddof=1))
    b = beta
    for _ in range(maxiter):
        d = 1.0 + c * s2
        b = (phi + c * s2 * beta - 0.5 * s2) / d
        phi_new = float(b.mean())
        s2_new = float((s2 * np.sum(1.0 / d) + np.sum((b - phi_new) ** 2)) / O.size)
        done = abs(phi_new - phi) + abs(s2_new - s2) <= tol * (abs(s2) + abs(phi))
        phi, s2 = phi_new, s2_new
        if done:
            break
    else:
        raise ConvergenceFailure(
            f"eb_rates(method='lognormal'): EM did not converge in {maxiter} steps.",
            recovery_hint="Raise maxiter; a variance drifting to zero means the "
            "risks are homogeneous.",
            diagnostics={"phi": phi, "sigma2": s2},
        )
    d = 1.0 + c * s2
    b = (phi + c * s2 * beta - 0.5 * s2) / d
    return {
        "rr": np.exp(b),
        "shrinkage": c * s2 / d,
        "parameters": {"phi": phi, "sigma2": s2},
    }


@dataclass
class EBRatesResult(ResultProtocolMixin):
    """Rates and empirical Bayes estimates from :func:`eb_rates`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per area; see :func:`eb_rates`.
    method : str
        ``"global"``, ``"local"``, ``"gamma"`` or ``"lognormal"``.
    parameters : dict
        Estimated prior: ``mean`` and ``variance`` (Marshall; arrays for
        ``"local"``), ``nu`` and ``alpha`` (gamma) or ``phi`` and ``sigma2``
        (log-normal).
    overall_rate : float
        All cases over the whole population.
    n_areas : int

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.eb_rates([2, 9, 4, 30], [1000, 1500, 2500, 5000])
    >>> res.n_areas
    4
    >>> res.table["eb"].between(0.0016, 0.0060).all().item()
    True
    """

    table: pd.DataFrame
    method: str
    parameters: Dict[str, Any]
    overall_rate: float
    n_areas: int
    info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("marshall1991mapping",)

    @property
    def eb(self) -> pd.Series:
        """Empirical Bayes rates."""
        return self.table["eb"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The table, one row per area."""
        return self.table.copy()

    def summary(self) -> str:
        names = {
            "global": "global method of moments (Marshall)",
            "local": "local method of moments (Marshall)",
            "gamma": "Poisson-gamma (Clayton-Kaldor)",
            "lognormal": "log-normal (Clayton-Kaldor)",
        }
        head = "Empirical Bayes rates: " + names[self.method]
        lines = [head, "=" * len(head), f"Areas         : {self.n_areas}"]
        lines.append(f"Overall rate  : {self.overall_rate:.6g}")
        for key, val in self.parameters.items():
            if np.ndim(val) == 0:
                lines.append(f"{'Prior ' + key:<14s}: {float(val):.6g}")
        cols = ["raw", "relative_risk", "eb", "shrinkage"]
        lines += [
            "",
            self.table[cols].describe().loc[["min", "50%", "max"]].to_string(),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def eb_rates(
    cases: Any,
    population: Optional[Any] = None,
    *,
    expected: Optional[Any] = None,
    w: Optional[Any] = None,
    method: Literal["global", "local", "gamma", "lognormal"] = "global",
    family: Literal["poisson", "binomial"] = "poisson",
    convention: Literal["marshall", "geoda"] = "marshall",
    tol: float = 1e-12,
    maxiter: int = 10000,
) -> EBRatesResult:
    """Raw and empirical Bayes rates of small areas, with Poisson p-values.

    The raw rate of a small population is noisy. Empirical Bayes estimates
    pull each rate towards a mean, the more so the smaller the population.
    The table also holds the columns of a probability map: the expected
    count under a common rate, the relative risk and the two Poisson tails
    (R ``spdep::probmap``).

    Parameters
    ----------
    cases : array_like
        Count of cases in each area.
    population : array_like
        Population at risk. Rates are ``cases / population``.
    expected : array_like, optional
        Expected counts (e.g. age-standardised) instead of ``population``.
        ``raw`` and ``eb`` are then relative risks, and the Poisson tails use
        these expected counts as given.
    w : W, ndarray or scipy.sparse, optional
        Neighbours, for ``method="local"``; only the links are used.
    method : {"global", "local", "gamma", "lognormal"}, default "global"
        ``"global"``: Marshall (1991), moment estimates of the mean and the
        variance of the rates (``spdep::EBest``). ``"local"``: the same over
        each area and its neighbours (``spdep::EBlocal``). ``"gamma"``:
        Poisson counts with gamma distributed relative risks, Clayton and
        Kaldor (1987) (``DCluster::empbaysmooth``). ``"lognormal"``: normal
        log relative risks by EM, Clayton and Kaldor
        (``DCluster::lognormalEB``).
    family : {"poisson", "binomial"}, default "poisson"
        Sampling variance of ``method="global"``: ``"poisson"`` for rare
        events, ``"binomial"`` for proportions that are not small (Martuzzi
        and Elliott 1996).
    convention : {"marshall", "geoda"}, default "marshall"
        Variance of ``method="local"``: each neighbour's squared deviation
        is taken from its own local mean (``"marshall"``, the default of
        ``spdep::EBlocal``) or from the local mean of the area that is being
        smoothed (``"geoda"``, ``geoda = TRUE``).
    tol : float, default 1e-12
        Relative change at which the EM iterations of ``"lognormal"`` stop.
    maxiter : int, default 10000
        Most EM iterations of ``"lognormal"``.

    Returns
    -------
    EBRatesResult
        ``table`` with one row per area: ``cases``, ``population`` (or the
        expected counts), ``raw``, ``expected``, ``relative_risk`` (cases /
        expected), ``p_lower`` = ``P(X <= cases)`` and ``p_upper`` = ``P(X >=
        cases)`` for ``X ~ Poisson(expected)``, ``eb``,
        ``eb_relative_risk``, and ``shrinkage`` (the weight of the raw rate).

    Raises
    ------
    MethodIncompatibility
        Invalid option, negative counts, or a population that is not
        positive.
    ConvergenceFailure
        ``"gamma"`` when the counts are not overdispersed: the moment
        equations then have no finite solution.

    Notes
    -----
    Marshall's estimator with ``m = sum n / sum x`` and ``s2 = sum x_i (p_i -
    m)^2 / sum x_i`` is ``m + (p_i - m) a / (a + m / x_i)`` with ``a = s2 - m /
    mean(x)``, set to zero when negative (the estimates then all equal
    ``m``). An area without any case in its neighbourhood gets 0 from
    ``"local"``, where ``spdep::EBlocal`` returns ``NaN``.
    ``spdep::probmap`` reports the relative risk times 100.
    ``DCluster::empbaysmooth`` and ``lognormalEB`` stop after 20 iterations
    by default; the values here are the converged ones (``maxiter = 5000,
    tol = 1e-14`` there). ``lognormalEB`` returns log relative risks.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> cases = np.array([2, 9, 4, 30, 1, 12])
    >>> population = np.array([1000, 1500, 2500, 5000, 800, 3000])
    >>> res = sp.eb_rates(cases, population)
    >>> res.table[["raw", "eb"]].round(5).iloc[0].tolist()
    [0.002, 0.00355]
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 6] for i in range(6)}
    >>> sp.eb_rates(cases, population, w=sp.W(nb), method="local").n_areas
    6

    See Also
    --------
    eb_moran : Moran's I of rates with unequal populations.

    References
    ----------
    [@marshall1991mapping], [@clayton1987empirical],
    [@martuzzi1996empirical].
    """
    fn = "eb_rates"
    for name, val, allowed in (
        ("method", method, ("global", "local", "gamma", "lognormal")),
        ("family", family, ("poisson", "binomial")),
        ("convention", convention, ("marshall", "geoda")),
    ):
        if val not in allowed:
            raise MethodIncompatibility(
                f"{fn}: {name} must be one of {allowed}; got {val!r}.",
                recovery_hint=f"Pick one of the listed values of {name}.",
            )
    if (population is None) == (expected is None):
        raise MethodIncompatibility(
            f"{fn}: pass exactly one of population= and expected=.",
            recovery_hint="population= gives rates, expected= relative risks.",
        )
    if family == "binomial" and (method != "global" or expected is not None):
        raise MethodIncompatibility(
            f"{fn}: family='binomial' applies to method='global' with population=.",
            recovery_hint="Use method='global', or leave family='poisson'.",
        )
    if method == "local" and w is None:
        raise MethodIncompatibility(
            f"{fn}: method='local' needs the neighbours, w=.",
            recovery_hint="Pass a W object, e.g. from sp.queen_weights.",
        )
    if expected is None:
        O, x = counts_and_population(cases, population, fn)  # noqa: E741
    else:
        O, x = counts_and_population(cases, expected, fn, "expected")  # noqa: E741
    if O.size < 2:
        raise DataInsufficient(
            f"{fn}: at least two areas are needed, got {O.size}.",
            recovery_hint="Empirical Bayes estimates need several areas.",
        )
    overall = float(O.sum() / x.sum())
    exp_count = x * overall if expected is None else x
    unit = overall if expected is None else 1.0
    if method == "global":
        fit = _marshall_global(O, x, family)
    elif method == "local":
        fit = _marshall_local(O, x, _adjacency(w, O.size, fn), convention)
    else:
        if method == "gamma":
            fit = _gamma_poisson(O, exp_count)
        else:
            fit = _lognormal(O, exp_count, tol, int(maxiter))
        fit["eb"] = fit["rr"] * unit
    index = next(
        (v.index for v in (cases, population, expected) if isinstance(v, pd.Series)),
        None,
    )
    table = pd.DataFrame(
        {
            "cases": O,
            "population" if expected is None else "expected": x,
            "raw": O / x,
            "expected": exp_count,
            "relative_risk": O / exp_count,
            "p_lower": sp_stats.poisson.cdf(O, exp_count),
            "p_upper": sp_stats.poisson.sf(O - 1.0, exp_count),
            "eb": fit["eb"],
            "eb_relative_risk": fit["eb"] / unit,
            "shrinkage": fit["shrinkage"],
        },
        index=index,
    )
    return EBRatesResult(
        table=table,
        method=method,
        parameters=fit["parameters"],
        overall_rate=overall,
        n_areas=int(O.size),
        info={
            "family": family,
            "convention": convention,
            "scale": "rate" if expected is None else "relative risk",
        },
    )


def eb_moran(
    cases: Any,
    population: Any,
    w: Any,
    permutations: int = 999,
    alternative: Literal["greater", "less", "two-sided"] = "greater",
    seed: Optional[int] = None,
    center: bool = True,
) -> SpatialStatistic:
    """Moran's I of rates, adjusted for unequal populations at risk.

    Raw rates have different variances when populations differ, which breaks
    the exchangeability behind the usual permutation test. Assuncao and Reis
    (1999) standardise each rate by its empirical Bayes mean and variance,
    ``z_i = (p_i - b) / sqrt(a + b / x_i)``, and test Moran's I of ``z`` by
    permutation. R ``spdep::EBImoran.mc``.

    Parameters
    ----------
    cases : array_like
        Count of cases in each area.
    population : array_like
        Population at risk of each area.
    w : W, ndarray or scipy.sparse
        Spatial weights, used as given (set ``w.transform`` first).
    permutations : int, default 999
        Random permutations of ``z`` for ``p_sim``; 0 skips them.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        Alternative of both p-values. One-sided ``p_sim`` is ``(1 +
        #{I* >= I}) / (1 + permutations)``; the two-sided one counts the
        replicates at least as far from their mean as ``I``.
    seed : int, optional
        Seed of the permutations.
    center : bool, default True
        Subtract the mean of ``z`` in the numerator, as spdep does since
        2016. ``False`` is the formula printed in the paper; only ``value``
        and ``p_sim`` are then reported.

    Returns
    -------
    SpatialStatistic
        ``value``, its expectation, variance, ``z_score`` and ``p_norm``
        under the randomisation null, and ``p_sim`` / ``simulations``.
        ``extras`` holds ``z`` (the standardised rates) and the two
        parameters ``a`` and ``b``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 40] for i in range(40)}
    >>> population = rng.integers(500, 20000, size=40)
    >>> risk = 0.004 * np.exp(np.sin(np.arange(40) / 5.0))
    >>> cases = rng.poisson(risk * population)
    >>> res = sp.eb_moran(cases, population, sp.W(nb), permutations=199, seed=1)
    >>> bool(res.value > 0.3 and res.p_sim < 0.05)
    True

    See Also
    --------
    eb_rates : The empirical Bayes rates themselves.
    moran : ``population=`` gives the test against a constant risk.

    References
    ----------
    [@assuncao1999new].
    """
    fn = "eb_moran"
    alt = _check_alternative(alternative)
    n, x = counts_and_population(cases, population, fn)
    from ..models.ml import _coerce_W

    S = _coerce_W(w, n_expected=None, row_normalize=False)
    N = n.size
    if S.shape != (N, N):
        raise MethodIncompatibility(
            f"{fn}: w is {S.shape[0]} x {S.shape[1]}, there are {N} areas.",
            recovery_hint="Pass weights whose rows follow the order of the counts.",
        )
    S0 = float(S.sum())
    if not S0 > 0:
        raise MethodIncompatibility(
            f"{fn}: the weights sum to {S0}.",
            recovery_hint="Check that w links areas to each other.",
        )
    p = n / x
    b = float(n.sum() / x.sum())
    s2 = float(np.sum(x * (p - b) ** 2) / x.sum())
    a = max(s2 - b / float(x.mean()), 0.0)
    z = (p - b) / np.sqrt(a + b / x)
    zc = z - z.mean()
    ss = float(zc @ zc)
    if not ss > 1e-24 * max(float(z @ z), 1.0):
        raise DataInsufficient(
            f"{fn}: all rates are equal, so Moran's I is undefined.",
            recovery_hint="The test needs rates that vary over the areas.",
        )
    u = zc if center else z
    if center:
        value, EI, VI = _moran_moments(zc, S, N, "randomisation")
        zi = (value - EI) / np.sqrt(VI)
        pn = float(_normal_p(zi, alt))
    else:
        value = (N / S0) * float(u @ (S @ u)) / ss
        EI = VI = zi = pn = float("nan")
    sims = None
    p_sim = None
    if permutations and permutations > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(int(permutations))
        for k in range(int(permutations)):
            up = rng.permutation(u)
            sims[k] = (N / S0) * float(up @ (S @ up)) / ss
        p_sim = simulated_pvalue(value, sims, alt)
    return SpatialStatistic(
        name="Empirical Bayes Moran's I",
        value=float(value),
        expectation=float(EI),
        variance=float(VI),
        z_score=float(zi),
        p_norm=pn,
        p_sim=p_sim,
        simulations=sims,
        extras={"z": z, "a": a, "b": b, "alternative": alt, "center": bool(center)},
    )


def simulated_pvalue(observed: float, sims: np.ndarray, alternative: str) -> float:
    """``(1 + #extreme) / (1 + R)`` in the direction of ``alternative``."""
    if alternative == "two-sided":
        return permutation_pvalue(observed, sims)
    tol = 1e-12 * max(abs(observed), 1.0)  # ties up to rounding count as extreme
    if alternative == "greater":
        hits = np.sum(sims >= observed - tol)
    else:
        hits = np.sum(sims <= observed + tol)
    return float((hits + 1) / (len(sims) + 1))
