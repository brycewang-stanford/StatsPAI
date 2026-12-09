"""Extreme value theory: Hill estimator, GEV and GPD fits, extremal index.

The numbers follow R's evir (``hill``, ``gev``, ``rlevel.gev``, ``gpd``,
``riskmeasures``, ``exindex``) and evd (``exi``), compared as black
boxes; Tsay's ``Hill.R`` is the ``convention="standard"`` Hill estimator.
All functions model the upper tail of ``x`` (a loss series) unless
``tail="lower"`` is given, in which case they work on ``-x``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import as_returns, check_alpha
from ._evt_lik import (
    fit_gev_ml,
    fit_gpd_ml,
    gev_return_level,
    gev_return_level_profile_ci,
)

Tail = Literal["upper", "lower"]


def _tail_series(x: Any, tail: str, function: str) -> np.ndarray:
    if tail not in ("upper", "lower"):
        raise MethodIncompatibility(
            f"{function}: tail={tail!r} must be 'upper' or 'lower'.",
            recovery_hint="'upper' models large values (losses); 'lower' "
            "models small values (negative returns) through -x.",
        )
    data = as_returns(x, function)
    return -data if tail == "lower" else data


# ---------------------------------------------------------------------------
# Hill estimator
# ---------------------------------------------------------------------------


class HillResult(DictResult):
    """Result of :func:`hill`: ``table`` with one row per ``k`` and, for a
    single ``k``, the scalars ``xi``, ``se``, ``alpha``, ``threshold``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> x = np.random.RandomState(0).pareto(3.0, size=2000) + 1.0
    >>> res = sp.hill(x, k=200)
    >>> isinstance(res, sp.HillResult), bool(0.2 < res.xi < 0.5)
    (True, True)
    """

    _title = "Hill estimator of the tail index"


def hill(
    x: Any,
    k: Union[int, Sequence[int]],
    *,
    tail: Tail = "upper",
    convention: Literal["standard", "evir"] = "standard",
    p: Optional[float] = None,
) -> HillResult:
    """Hill estimator of the tail index of a heavy upper tail.

    Parameters
    ----------
    x : array-like
        The sample (losses for the upper tail).
    k : int or sequence of int
        Number of upper order statistics used. A sequence gives the
        table of a Hill plot.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` estimates the lower tail of ``x`` (the losses of a
        return series) from ``-x``.
    convention : {"standard", "evir"}, default "standard"
        With ``X(1) >= X(2) >= ...`` the order statistics,
        ``"standard"`` is ``xi = mean(log X(1..k)) - log X(k+1)`` (Hill
        1975, Tsay's ``Hill.R``); ``"evir"`` is ``mean(log X(1..k)) - log
        X(k)``, the estimate R's ``evir::hill`` plots at ``k``.
    p : float, optional
        Probability in (0, 1) of a high quantile to estimate as well:
        ``X(r) * (k / (n (1 - p)))**xi`` (Weissman's estimator), ``X(r)``
        the reference order statistic of the convention. On the scale of
        ``x`` (negated back when ``tail="lower"``).

    Returns
    -------
    HillResult
        ``table`` with ``k``, ``threshold`` (the reference order
        statistic), ``xi``, ``se`` (``xi / sqrt(k)``), ``alpha`` (``1 /
        xi``) and ``quantile`` when ``p`` is given.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.RandomState(0).pareto(3.0, size=2000) + 1.0
    >>> res = sp.hill(x, k=200)
    >>> bool(0.2 < res.xi < 0.5)
    True
    """
    data = _tail_series(x, tail, "hill")
    if convention not in ("standard", "evir"):
        raise MethodIncompatibility(
            f"hill: convention={convention!r} must be 'standard' or 'evir'.",
            recovery_hint="'standard' uses X(k+1) as the reference, 'evir' X(k).",
        )
    scalar = np.ndim(k) == 0
    ks = np.atleast_1d(np.asarray(k))
    if ks.dtype.kind not in "iu" and not np.all(np.mod(ks, 1) == 0):
        raise MethodIncompatibility(
            "hill: k must be an integer number of order statistics.",
            recovery_hint="E.g. k=100, or k=range(15, 200) for a Hill plot.",
        )
    ks = ks.astype(int)
    n = data.size
    offset = 0 if convention == "standard" else 1
    lo = 1 if convention == "standard" else 2
    if np.any(ks < lo) or np.any(ks - offset >= n):
        raise DataInsufficient(
            f"hill: k must lie in [{lo}, {n - 1 + offset}] for n={n} "
            f"under convention={convention!r}.",
            recovery_hint="Choose fewer order statistics.",
            diagnostics={"n": int(n), "k": ks.tolist()},
        )
    order = np.sort(data)[::-1]
    if p is not None:
        check_alpha(p, "hill")
    rows = []
    for kk in ks:
        ref = float(order[kk - offset])
        if not ref > 0:
            raise DataInsufficient(
                f"hill: the reference order statistic for k={kk} is {ref:.6g}; "
                "the Hill estimator needs positive values.",
                recovery_hint="Use fewer order statistics (smaller k), or "
                "shift the series so that the tail is positive.",
            )
        xi = float(np.mean(np.log(order[:kk])) - np.log(ref))
        row = {
            "k": int(kk),
            "threshold": ref,
            "xi": xi,
            "se": xi / np.sqrt(kk),
            "alpha": 1.0 / xi if xi > 0 else np.inf,
        }
        if p is not None:
            qv = ref * (kk / (n * (1.0 - float(p)))) ** xi
            row["quantile"] = -qv if tail == "lower" else qv
        rows.append(row)
    table = pd.DataFrame(rows)
    out: dict = {"table": table, "n": int(n), "tail": tail, "convention": convention}
    if scalar:
        out.update({c: rows[0][c] for c in rows[0] if c != "k"})
        out["k"] = rows[0]["k"]
    return HillResult(**out)


# ---------------------------------------------------------------------------
# Generalised Pareto distribution beyond a threshold
# ---------------------------------------------------------------------------


class GPDFitResult(DictResult):
    """Result of :func:`gpd_fit`: ``xi``, ``beta``, ``se``, ``vcov``,
    ``loglik``, ``threshold``, ``n``, ``n_exceed``; methods
    :meth:`value_at_risk`, :meth:`expected_shortfall`,
    :meth:`risk_measures` (evir ``riskmeasures``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(2).standard_t(4, size=2100)
    >>> fit = sp.gpd_fit(loss, threshold=0.015)
    >>> isinstance(fit, sp.GPDFitResult), bool(fit.n_exceed > 50)
    (True, True)
    """

    _title = "Generalised Pareto fit to the exceedances of a threshold"

    def _measures(self, p: float) -> Tuple[float, float]:
        xi, beta = float(self["xi"]), float(self["beta"])
        u = (
            -float(self["threshold"])
            if self["tail"] == "lower"
            else float(self["threshold"])
        )
        rate = self["n_exceed"] / self["n"]
        if not 1.0 - p < rate:
            raise MethodIncompatibility(
                f"GPDFitResult: p={p} is not beyond the threshold (the "
                f"exceedance rate is {rate:.4g}); the GPD tail does not "
                "cover this probability.",
                recovery_hint="Use p > 1 - n_exceed / n, or a lower threshold.",
            )
        t = (1.0 - p) / rate
        if abs(xi) < 1e-12:
            q = u - beta * np.log(t)
        else:
            q = u + beta / xi * (t ** (-xi) - 1.0)
        if not xi < 1.0:
            es = np.inf
        else:
            es = (q + beta - xi * u) / (1.0 - xi)
        return float(q), float(es)

    def _sign(self, v: float) -> float:
        return -v if self["tail"] == "lower" else v

    def value_at_risk(self, p: float = 0.99) -> float:
        """The ``p`` quantile of the loss beyond the threshold.

        Parameters
        ----------
        p : float, default 0.99
            Probability on the loss scale (``p > 1 - n_exceed / n``). With
            ``tail="lower"`` the result is returned on the scale of ``x``
            (the ``1 - p`` quantile of the returns).

        Returns
        -------
        float
        """
        p = check_alpha(p, "GPDFitResult.value_at_risk")
        return self._sign(self._measures(p)[0])

    def expected_shortfall(self, p: float = 0.99) -> float:
        """Mean beyond :meth:`value_at_risk` under the fitted tail.

        Parameters
        ----------
        p : float, default 0.99
            As in :meth:`value_at_risk`. Infinite when ``xi >= 1``.

        Returns
        -------
        float
        """
        p = check_alpha(p, "GPDFitResult.expected_shortfall")
        return self._sign(self._measures(p)[1])

    def risk_measures(
        self, p: Union[float, Sequence[float]] = (0.95, 0.99)
    ) -> pd.DataFrame:
        """Table of ``p``, ``quantile`` and ``sfall`` (evir ``riskmeasures``).

        Parameters
        ----------
        p : float or sequence of float, default (0.95, 0.99)
            Probabilities on the loss scale.

        Returns
        -------
        pandas.DataFrame
        """
        rows = [
            {
                "p": float(pp),
                "quantile": self.value_at_risk(pp),
                "sfall": self.expected_shortfall(pp),
            }
            for pp in np.atleast_1d(p)
        ]
        return pd.DataFrame(rows)


def gpd_fit(
    x: Any,
    threshold: Optional[float] = None,
    *,
    nextremes: Optional[int] = None,
    tail: Tail = "upper",
) -> GPDFitResult:
    """Fit a generalised Pareto distribution to the exceedances of a threshold.

    The peaks-over-threshold model: the excesses ``y = x - u`` of the
    observations above ``u`` have density ``(1 / beta) (1 + xi y /
    beta)**(-1 - 1/xi)``, fitted by maximum likelihood (R
    ``evir::gpd``).

    Parameters
    ----------
    x : array-like
        The full sample (losses for the upper tail).
    threshold : float, optional
        Threshold ``u`` on the scale of ``x``; observations strictly
        beyond it are the exceedances. Give this or ``nextremes``.
    nextremes : int, optional
        Number of exceedances instead: ``u`` is then the
        ``(nextremes + 1)``-th largest value, as in evir.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` fits the tail below ``threshold`` (returns), through
        ``-x``; quantiles and shortfalls are reported on the scale of
        ``x``.

    Returns
    -------
    GPDFitResult
        ``xi``, ``beta``, ``se`` and ``vcov`` (inverse observed
        information of ``(xi, beta)``), ``loglik``, ``threshold``, ``n``,
        ``n_exceed``, ``converged``; methods ``value_at_risk(p)``,
        ``expected_shortfall(p)`` and ``risk_measures(p)``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(2).standard_t(4, size=2000)
    >>> fit = sp.gpd_fit(loss, threshold=0.015)
    >>> fit.n_exceed > 50
    True
    >>> fit.expected_shortfall(0.99) > fit.value_at_risk(0.99)
    True
    """
    data = _tail_series(x, tail, "gpd_fit")
    n = data.size
    if (threshold is None) == (nextremes is None):
        raise MethodIncompatibility(
            "gpd_fit: give exactly one of threshold= and nextremes=.",
            recovery_hint="E.g. threshold=0.01, or nextremes=100.",
        )
    if nextremes is not None:
        ne = int(nextremes)
        if ne < 3 or ne >= n:
            raise DataInsufficient(
                f"gpd_fit: nextremes={nextremes} must lie in [3, {n - 1}].",
                recovery_hint="Choose a number of exceedances smaller than n.",
            )
        u = float(np.sort(data)[::-1][ne])
    else:
        u = float(threshold)  # type: ignore[arg-type]
        u = -u if tail == "lower" else u
    excess = data[data > u] - u
    if excess.size < 3:
        raise DataInsufficient(
            f"gpd_fit: only {excess.size} observation(s) lie beyond the "
            f"threshold; at least 3 are needed to fit two parameters.",
            recovery_hint="Lower the threshold.",
            diagnostics={"n_exceed": int(excess.size)},
        )
    theta, vcov, ll, converged = fit_gpd_ml(excess, "gpd_fit")
    names = ["xi", "beta"]
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return GPDFitResult(
        xi=float(theta[0]),
        beta=float(theta[1]),
        se=pd.Series(se, index=names, name="se"),
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        loglik=float(ll),
        threshold=-u if tail == "lower" else u,
        n=int(n),
        n_exceed=int(excess.size),
        tail=tail,
        converged=bool(converged),
    )


# ---------------------------------------------------------------------------
# Generalised extreme value distribution of block maxima
# ---------------------------------------------------------------------------


class GEVFitResult(DictResult):
    """Result of :func:`gev_fit`: ``xi``, ``sigma``, ``mu``, ``se``,
    ``vcov``, ``loglik``, ``n_blocks``, ``maxima``; methods
    :meth:`return_level` and :meth:`value_at_risk`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(2).standard_t(4, size=2100)
    >>> fit = sp.gev_fit(loss, block=21)
    >>> isinstance(fit, sp.GEVFitResult), fit.n_blocks
    (True, 100)
    """

    _title = "Generalised extreme value fit to block maxima"

    def _theta(self) -> np.ndarray:
        return np.array([self["xi"], self["sigma"], self["mu"]], dtype=float)

    def return_level(self, k_blocks: float, conf: float = 0.95) -> pd.Series:
        """Level exceeded once every ``k_blocks`` blocks on average.

        Parameters
        ----------
        k_blocks : float
            Return period in blocks (``> 1``).
        conf : float, default 0.95
            Level of the profile-likelihood interval (as R's
            ``rlevel.gev``).

        Returns
        -------
        pandas.Series
            ``lower``, ``level``, ``upper``.
        """
        if not float(k_blocks) > 1.0:
            raise MethodIncompatibility(
                f"GEVFitResult.return_level: k_blocks={k_blocks} must exceed 1.",
                recovery_hint="E.g. k_blocks=12 for once in 12 blocks.",
            )
        check_alpha(conf, "GEVFitResult.return_level")
        theta = self._theta()
        level = gev_return_level(theta, float(k_blocks))
        lo, hi = gev_return_level_profile_ci(
            np.asarray(self["maxima"], dtype=float),
            theta,
            float(self["loglik"]),
            float(k_blocks),
            float(conf),
        )
        return pd.Series({"lower": lo, "level": level, "upper": hi})

    def value_at_risk(
        self, p: float = 0.99, block_size: int = 21, theta: float = 1.0
    ) -> float:
        """Value at risk of a single period from the fitted block maxima.

        Parameters
        ----------
        p : float, default 0.99
            Probability on the loss scale: the chance that a single
            period's loss stays below the VaR, so ``0.99`` (not ``0.01``)
            for the 1% tail, as Tsay's ``evtVaR(prob = 0.99)``. The loss is
            the variable whose block maxima were fitted: ``x`` with
            ``tail="upper"``, ``-x`` (the negated returns) with
            ``tail="lower"``, so the VaR is returned on that loss scale
            (positive for a loss), not on the scale of ``x``. A ``p``
            below 0.5 is a quantile in the body of the loss distribution,
            almost never what is meant.
        block_size : int, default 21
            Number of periods in a block (21 trading days a month).
        theta : float, default 1.0
            Extremal index (:func:`extremal_index`); ``1`` for
            independent data.

        Returns
        -------
        float
            ``mu - sigma / xi * (1 - (-block_size * theta * log p)**(-xi))``
            (Tsay's ``evtVaR``; the Gumbel limit when ``xi = 0``).
        """
        p = check_alpha(p, "GEVFitResult.value_at_risk")
        if not 0.0 < float(theta) <= 1.0 or int(block_size) < 1:
            raise MethodIncompatibility(
                "GEVFitResult.value_at_risk: theta must lie in (0, 1] and "
                "block_size be a positive integer.",
                recovery_hint="theta is an extremal index; block_size the "
                "number of periods per block.",
            )
        xi, sigma, mu = (float(v) for v in self._theta())
        w = -int(block_size) * float(theta) * np.log(p)
        if abs(xi) < 1e-8:
            return float(mu - sigma * np.log(w))
        return float(mu - sigma / xi * (1.0 - w ** (-xi)))


def gev_fit(
    x: Any,
    block: Optional[int] = None,
    *,
    tail: Tail = "upper",
) -> GEVFitResult:
    """Fit a generalised extreme value distribution to block maxima.

    ``H(x) = exp(-(1 + xi (x - mu) / sigma)**(-1/xi))`` by maximum
    likelihood (R ``evir::gev``).

    Parameters
    ----------
    x : array-like
        The series. With ``block`` it is split into consecutive blocks of
        ``block`` observations (a shorter last block is kept, as in evir)
        and their maxima are fitted; without it ``x`` holds the maxima.
    block : int, optional
        Block length (e.g. 21 trading days).
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` fits the maxima of ``-x`` (the minima of returns).

    Returns
    -------
    GEVFitResult
        ``xi``, ``sigma``, ``mu``, ``se`` and ``vcov`` (inverse observed
        information), ``loglik``, ``n``, ``n_blocks``, ``maxima``,
        ``converged``; methods ``return_level(k_blocks)`` and
        ``value_at_risk(p, block_size, theta)``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(3).standard_t(4, size=2100)
    >>> fit = sp.gev_fit(loss, block=21)
    >>> fit.n_blocks
    100
    """
    data = _tail_series(x, tail, "gev_fit")
    if block is None:
        maxima = data
    else:
        b = int(block)
        if b < 1 or b != block:
            raise MethodIncompatibility(
                f"gev_fit: block={block!r} must be a positive integer.",
                recovery_hint="E.g. block=21 for monthly maxima of daily data.",
            )
        n_blocks = int(np.ceil(data.size / b))
        maxima = np.array([data[i * b : (i + 1) * b].max() for i in range(n_blocks)])
    if maxima.size < 5:
        raise DataInsufficient(
            f"gev_fit: {maxima.size} maxima cannot identify the three GEV parameters.",
            recovery_hint="Use shorter blocks or a longer series.",
            diagnostics={"n_blocks": int(maxima.size)},
        )
    theta, vcov, ll, converged = fit_gev_ml(maxima, "gev_fit")
    names = ["xi", "sigma", "mu"]
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return GEVFitResult(
        xi=float(theta[0]),
        sigma=float(theta[1]),
        mu=float(theta[2]),
        se=pd.Series(se, index=names, name="se"),
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        loglik=float(ll),
        n=int(data.size),
        n_blocks=int(maxima.size),
        maxima=maxima,
        tail=tail,
        converged=bool(converged),
    )


# ---------------------------------------------------------------------------
# Extremal index
# ---------------------------------------------------------------------------


class ExtremalIndexResult(DictResult):
    """Result of :func:`extremal_index`: ``theta`` and the counts behind it.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> x = np.random.RandomState(4).standard_normal(5000)
    >>> res = sp.extremal_index(x, threshold=2.0)
    >>> isinstance(res, sp.ExtremalIndexResult), bool(res.theta > 0.8)
    (True, True)
    """

    _title = "Extremal index"


def extremal_index(
    x: Any,
    threshold: float,
    method: Literal["intervals", "runs", "blocks"] = "intervals",
    *,
    block: Optional[int] = None,
    run_length: int = 1,
    tail: Tail = "upper",
) -> ExtremalIndexResult:
    """Extremal index of a series: the reciprocal mean cluster size of
    the exceedances of a high threshold.

    Parameters
    ----------
    x : array-like
        The series, in time order.
    threshold : float
        Threshold on the scale of ``x``; exceedances are observations
        strictly above it (strictly below with ``tail="lower"``).
    method : {"intervals", "runs", "blocks"}, default "intervals"
        ``"intervals"``: the intervals estimator of Ferro and Segers from
        the times between exceedances (R ``evd::exi(r = 0)``), capped at
        1. ``"runs"``: number of clusters over number of exceedances,
        clusters separated by at least ``run_length`` non-exceedances
        (``evd::exi(r = run_length)``). ``"blocks"``: ``log(1 - K / b) /
        (block * log(1 - N / n))`` with ``b`` blocks of length ``block``,
        ``K`` of them with an exceedance, and ``N`` exceedances (the
        estimate R's ``evir::exindex`` plots).
    block : int, optional
        Block length, required for ``method="blocks"``.
    run_length : int, default 1
        Run parameter of ``method="runs"``.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` uses the exceedances below ``threshold``.

    Returns
    -------
    ExtremalIndexResult
        ``theta``, ``method``, ``n``, ``n_exceed`` and, by method,
        ``n_clusters`` or ``n_blocks`` / ``n_blocks_exceed``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.RandomState(4).standard_normal(5000)
    >>> res = sp.extremal_index(x, threshold=2.0)
    >>> bool(res.theta > 0.8)
    True
    """
    data = _tail_series(x, tail, "extremal_index")
    u = -float(threshold) if tail == "lower" else float(threshold)
    n = data.size
    idx = np.flatnonzero(data > u)
    n_exc = int(idx.size)
    if method not in ("intervals", "runs", "blocks"):
        raise MethodIncompatibility(
            f"extremal_index: method={method!r} is not supported.",
            recovery_hint="Use 'intervals', 'runs' or 'blocks'.",
        )
    if n_exc < 2:
        raise DataInsufficient(
            f"extremal_index: {n_exc} exceedance(s) of the threshold; at least "
            "2 are needed.",
            recovery_hint="Lower the threshold.",
            diagnostics={"n_exceed": n_exc},
        )
    out: dict = {
        "method": method,
        "n": int(n),
        "n_exceed": n_exc,
        "threshold": threshold,
    }
    if method == "intervals":
        gaps = np.diff(idx).astype(float)
        if gaps.max() <= 2:
            theta = 2.0 * gaps.sum() ** 2 / ((n_exc - 1) * np.sum(gaps**2))
        else:
            theta = (
                2.0
                * np.sum(gaps - 1.0) ** 2
                / ((n_exc - 1) * np.sum((gaps - 1.0) * (gaps - 2.0)))
            )
        theta = min(1.0, float(theta))
    elif method == "runs":
        r = int(run_length)
        if r < 1 or r != run_length:
            raise MethodIncompatibility(
                f"extremal_index: run_length={run_length!r} must be a "
                "positive integer.",
                recovery_hint="run_length is the number of non-exceedances "
                "that end a cluster.",
            )
        n_clusters = 1 + int(np.sum(np.diff(idx) > r))
        theta = n_clusters / n_exc
        out["n_clusters"] = n_clusters
    else:
        if block is None or int(block) < 1 or int(block) != block:
            raise MethodIncompatibility(
                "extremal_index: method='blocks' needs block= (a positive integer).",
                recovery_hint="E.g. block=21 for months of trading days.",
            )
        b = int(block)
        n_blocks = int(np.ceil(n / b))
        k_hit = int(np.unique(idx // b).size)
        if k_hit >= n_blocks or n_exc >= n:
            raise DataInsufficient(
                "extremal_index: every block has an exceedance, so the blocks "
                "estimator is undefined.",
                recovery_hint="Raise the threshold or shorten the blocks.",
            )
        theta = float(np.log(1.0 - k_hit / n_blocks) / (b * np.log(1.0 - n_exc / n)))
        out["n_blocks"], out["n_blocks_exceed"] = n_blocks, k_hit
    out["theta"] = float(theta)
    return ExtremalIndexResult(**out)


__all__ = [
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
]
