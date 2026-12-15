"""Extreme value theory: Hill estimator, GEV and GPD fits, extremal index.

The numbers follow R's evir (``hill``, ``gev``, ``rlevel.gev``, ``gpd``,
``riskmeasures``, ``exindex``) and evd (``exi``), compared as black
boxes; Tsay's ``Hill.R`` is the ``convention="standard"`` Hill estimator.
All functions model the upper tail of ``x`` (a loss series) unless
``tail="lower"`` is given, in which case they work on ``-x``.
"""

from __future__ import annotations

import warnings
from operator import itemgetter
from typing import Any, Callable, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._common import Tail, check_alpha, tail_series
from ._evt_interval import Interval, box_cox, check_interval, interval_of
from ._evt_lik import (
    fit_gev_ml,
    fit_gpd_ml,
    fit_rlargest_ml,
    gev_return_level,
    gev_return_level_profile_ci,
    gpd_logpdf,
    rlargest_logpdf,
)
from ._evt_pwm import fit_gev_pwm, fit_gpd_pwm
from .clusters import DeclusterResult, ExtremalIndexResult, decluster, extremal_index
from .hill import HillResult, hill

FitMethod = Literal["ml", "pwm"]


def _check_method(method: Any, function: str) -> None:
    if method not in ("ml", "pwm"):
        raise MethodIncompatibility(
            f"{function}: method={method!r} must be 'ml' or 'pwm'.",
            recovery_hint="'ml' is maximum likelihood, 'pwm' probability-"
            "weighted moments (L-moments).",
        )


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

    def _upper_threshold(self) -> float:
        u = float(self["threshold"])
        return -u if self["tail"] == "lower" else u

    def _check_tail(self, p: float, extrapolate: bool) -> None:
        rate = self["n_exceed"] / self["n"]
        if 1.0 - p < rate:
            return
        if not extrapolate:
            raise MethodIncompatibility(
                f"GPDFitResult: p={p} is not beyond the threshold (the "
                f"exceedance rate is {rate:.4g}); the GPD tail does not "
                "cover this probability.",
                recovery_hint="Use p > 1 - n_exceed / n, a lower threshold, or "
                "extrapolate=True to continue the tail formula below the "
                "threshold.",
            )
        warnings.warn(
            f"GPDFitResult: p={p} is not beyond the threshold (exceedance rate "
            f"{rate:.4g}); the fitted tail is extrapolated below the threshold, "
            "where no observation was used in the fit.",
            AssumptionWarning,
            stacklevel=4,
        )

    def _target(self, p: float, measure: str) -> Callable[[Any], Any]:
        """Quantile or shortfall at ``p`` as a function of ``(xi, beta)``."""
        u = self._upper_threshold()
        logt = np.log((1.0 - p) * self["n"] / self["n_exceed"])

        def quantile(t: Any) -> Any:
            return u + t[1] * box_cox(-logt, t[0])

        def shortfall(t: Any) -> Any:
            return (quantile(t) + t[1] - t[0] * u) / (1.0 - t[0])

        return quantile if measure == "quantile" else shortfall

    def _measures(self, p: float, extrapolate: bool = False) -> Tuple[float, float]:
        xi, beta = float(self["xi"]), float(self["beta"])
        u = self._upper_threshold()
        rate = self["n_exceed"] / self["n"]
        self._check_tail(p, extrapolate)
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

    def _interval(
        self, target: Callable[[Any], Any], conf: float, interval: str, rate: Any = None
    ) -> Tuple[float, float]:
        """Interval on the loss scale; ``rate`` is the derivative of the
        target with respect to the exceedance rate, for Wald intervals."""
        theta = np.array([self["xi"], self["beta"]], dtype=float)
        u = self._upper_threshold()
        values = np.asarray(self["exceedances"], dtype=float)
        y = (-values if self["tail"] == "lower" else values) - u
        extra = 0.0
        if rate is not None:
            share = self["n_exceed"] / self["n"]
            extra = float(rate) ** 2 * share * (1.0 - share) / self["n"]
        return interval_of(
            lambda t: np.sum(gpd_logpdf(y, t[0], t[1])),
            target,
            theta,
            np.asarray(self["vcov"], dtype=float),
            conf,
            interval,
            self["method"],
            "GPDFitResult",
            extra,
        )

    def _sign(self, v: float) -> float:
        return -v if self["tail"] == "lower" else v

    def value_at_risk(self, p: float = 0.99, *, extrapolate: bool = False) -> float:
        """The ``p`` quantile of the loss beyond the threshold.

        Parameters
        ----------
        p : float, default 0.99
            Probability on the loss scale (``p > 1 - n_exceed / n``). With
            ``tail="lower"`` the result is returned on the scale of ``x``
            (the ``1 - p`` quantile of the returns).
        extrapolate : bool, default False
            Allow a ``p`` below ``1 - n_exceed / n`` by continuing the tail
            formula below the threshold, with a warning (what evir's
            ``riskmeasures`` does silently). The fit holds no information on
            that region.

        Returns
        -------
        float
        """
        p = check_alpha(p, "GPDFitResult.value_at_risk")
        return self._sign(self._measures(p, extrapolate)[0])

    def expected_shortfall(
        self, p: float = 0.99, *, extrapolate: bool = False
    ) -> float:
        """Mean beyond :meth:`value_at_risk` under the fitted tail.

        Parameters
        ----------
        p : float, default 0.99
            As in :meth:`value_at_risk`. Infinite when ``xi >= 1``.
        extrapolate : bool, default False
            As in :meth:`value_at_risk`.

        Returns
        -------
        float
        """
        p = check_alpha(p, "GPDFitResult.expected_shortfall")
        return self._sign(self._measures(p, extrapolate)[1])

    def risk_measures(
        self,
        p: Union[float, Sequence[float]] = (0.95, 0.99),
        *,
        conf: Optional[float] = None,
        interval: Interval = "profile",
        extrapolate: bool = False,
    ) -> pd.DataFrame:
        """Table of ``p``, ``quantile`` and ``sfall`` (evir ``riskmeasures``).

        Parameters
        ----------
        p : float or sequence of float, default (0.95, 0.99)
            Probabilities on the loss scale.
        conf : float, optional
            Adds ``quantile_lower`` ... ``sfall_upper``, confidence limits at
            this level.
        interval : {"profile", "wald"}, default "profile"
            ``"profile"``: the profile likelihood of the excesses with the
            exceedance rate at its estimate (evir ``gpd.q`` and
            ``gpd.sfall``). ``"wald"``: symmetric, from the standard errors
            of ``(xi, beta)`` (``gpd.q(ci.type="wald")``); the only choice
            after ``method="pwm"``.
        extrapolate : bool, default False
            As in :meth:`value_at_risk`.

        Returns
        -------
        pandas.DataFrame
        """
        fn = "GPDFitResult.risk_measures"
        rows = []
        for pp in np.atleast_1d(p):
            pp = check_alpha(pp, fn)
            q, es = self._measures(pp, extrapolate)
            row = {"p": pp, "quantile": self._sign(q), "sfall": self._sign(es)}
            if conf is not None:
                conf = check_alpha(conf, fn)
                for name in ("quantile", "sfall"):
                    if name == "sfall" and not self["xi"] < 1.0:
                        lo, hi = float("nan"), float("nan")
                    else:
                        target = self._target(pp, name)
                        lo, hi = self._interval(target, conf, interval)
                    ends = sorted((self._sign(lo), self._sign(hi)))
                    row[f"{name}_lower"], row[f"{name}_upper"] = ends
            rows.append(row)
        return pd.DataFrame(rows)

    def return_level(
        self, n_obs: float, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.Series:
        """Level exceeded on average once every ``n_obs`` observations.

        Parameters
        ----------
        n_obs : float
            Return period in observations, e.g. ``250 * 10`` for ten years of
            trading days. For declustered data this counts clusters, not
            single exceedances.
        conf : float, default 0.95
            Confidence level.
        interval : {"profile", "wald"}, default "profile"
            ``"profile"`` holds the exceedance rate at its estimate
            (``evd::fpot(mper=)``); ``"wald"`` is the delta method and
            includes the binomial variance of that rate (Coles 2001, p. 82).

        Returns
        -------
        pandas.Series
            ``lower``, ``level``, ``upper`` on the scale of ``x``.
        """
        fn = "GPDFitResult.return_level"
        conf = check_alpha(conf, fn)
        rate = self["n_exceed"] / self["n"]
        if not float(n_obs) * rate > 1.0:
            raise MethodIncompatibility(
                f"{fn}: the {n_obs}-observation level lies below the threshold, "
                f"which is exceeded every {1.0 / rate:.4g} observations.",
                recovery_hint="Ask for a longer return period.",
            )
        target = self._target(1.0 - 1.0 / float(n_obs), "quantile")
        theta = np.array([self["xi"], self["beta"]], dtype=float)
        level = float(np.real(target(theta)))
        slope = theta[1] * (float(n_obs) * rate) ** theta[0] / rate
        lo, hi = self._interval(target, conf, interval, slope)
        ends = sorted((self._sign(lo), self._sign(hi)))
        return pd.Series(
            {"lower": ends[0], "level": self._sign(level), "upper": ends[1]}
        )

    def confint(
        self, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.DataFrame:
        """Confidence intervals of ``xi`` and ``beta``.

        Parameters
        ----------
        conf : float, default 0.95
            Confidence level.
        interval : {"profile", "wald"}, default "profile"
            Likelihood-ratio or symmetric intervals.

        Returns
        -------
        pandas.DataFrame
            ``lower`` and ``upper`` by parameter.
        """
        conf = check_alpha(conf, "GPDFitResult.confint")
        rows = [self._interval(itemgetter(j), conf, interval) for j in (0, 1)]
        return pd.DataFrame(rows, index=["xi", "beta"], columns=["lower", "upper"])


def gpd_fit(
    x: Any,
    threshold: Optional[float] = None,
    *,
    nextremes: Optional[int] = None,
    tail: Tail = "upper",
    method: FitMethod = "ml",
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
    method : {"ml", "pwm"}, default "ml"
        ``"pwm"``: probability-weighted moments [@hosking1987parameter] (evir
        ``gpd(method="pwm")``), more accurate than maximum likelihood in small
        samples when ``0 <= xi < 0.4``; they need ``xi < 1``, and their
        standard errors ``xi < 0.5``.

    Returns
    -------
    GPDFitResult
        ``xi``, ``beta``, ``se`` and ``vcov`` (inverse observed
        information of ``(xi, beta)``), ``loglik``, ``threshold``, ``n``,
        ``n_exceed``, ``exceedances``, ``converged``; methods
        ``value_at_risk(p)``, ``expected_shortfall(p)``,
        ``risk_measures(p, conf=)``, ``return_level(n_obs)`` and
        ``confint()``.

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

    References
    ----------
    [@mcneil2000estimation], [@hosking1987parameter], [@coles2001introduction]
    """
    _check_method(method, "gpd_fit")
    data = tail_series(x, tail, "gpd_fit")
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
    if method == "pwm":
        theta, vcov = fit_gpd_pwm(excess, "gpd_fit")
        with np.errstate(all="ignore"):
            ll = float(np.sum(gpd_logpdf(excess, theta[0], theta[1])))
        converged = True
    else:
        theta, vcov, ll, converged = fit_gpd_ml(excess, "gpd_fit")
    names = ["xi", "beta"]
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    beyond = data[data > u]
    return GPDFitResult(
        xi=float(theta[0]),
        beta=float(theta[1]),
        se=pd.Series(se, index=names, name="se"),
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        loglik=float(ll),
        threshold=-u if tail == "lower" else u,
        n=int(n),
        n_exceed=int(excess.size),
        exceedances=-beyond if tail == "lower" else beyond,
        tail=tail,
        method=method,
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

    def _interval(
        self, target: Callable[[Any], Any], conf: float, interval: str
    ) -> Tuple[float, float]:
        top = np.asarray(self["largest"], dtype=float)
        return interval_of(
            lambda t: np.sum(rlargest_logpdf(top, t[0], t[1], t[2])),
            target,
            self._theta(),
            np.asarray(self["vcov"], dtype=float),
            conf,
            interval,
            self["method"],
            "GEVFitResult",
        )

    def confint(
        self, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.DataFrame:
        """Confidence intervals of ``xi``, ``sigma`` and ``mu``.

        Parameters
        ----------
        conf : float, default 0.95
            Confidence level.
        interval : {"profile", "wald"}, default "profile"
            Likelihood-ratio or symmetric intervals.

        Returns
        -------
        pandas.DataFrame
            ``lower`` and ``upper`` by parameter.
        """
        conf = check_alpha(conf, "GEVFitResult.confint")
        rows = [self._interval(itemgetter(j), conf, interval) for j in range(3)]
        return pd.DataFrame(
            rows, index=["xi", "sigma", "mu"], columns=["lower", "upper"]
        )

    def return_level(
        self, k_blocks: float, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.Series:
        """Level exceeded once every ``k_blocks`` blocks on average.

        Parameters
        ----------
        k_blocks : float
            Return period in blocks (``> 1``).
        conf : float, default 0.95
            Confidence level.
        interval : {"profile", "wald"}, default "profile"
            ``"profile"``: the profile likelihood (R's ``rlevel.gev``), using
            all ``r`` largest values when ``r > 1``. ``"wald"``: the delta
            method; the only choice after ``method="pwm"``.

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
        check_interval(interval, self["method"], "GEVFitResult.return_level")
        if interval == "wald" or self["r"] > 1:
            log_yp = np.log(-np.log(1.0 - 1.0 / float(k_blocks)))
            lo, hi = self._interval(
                lambda t: t[2] + t[1] * box_cox(-log_yp, t[0]), float(conf), interval
            )
            return pd.Series({"lower": lo, "level": level, "upper": hi})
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


def _block_table(x: Any, tail: str, r: int) -> Tuple[np.ndarray, int]:
    """The ``r`` largest values per row of a block-by-value table."""
    values = np.asarray(x, dtype=float)
    values = -values if tail == "lower" else values
    if np.isinf(values).any() or np.isnan(values).all(axis=1).any():
        raise DataInsufficient(
            "gev_fit: the table has infinite values or blocks without any value.",
            recovery_hint="Drop empty blocks; leave missing values as NaN.",
        )
    if r > values.shape[1]:
        raise MethodIncompatibility(
            f"gev_fit: r={r} but the table has {values.shape[1]} columns.",
            recovery_hint="Use at most one value per column.",
        )
    # descending, with the missing values last
    top = -np.sort(-values, axis=1)[:, :r]
    return top, int(np.isfinite(values).sum())


def gev_fit(
    x: Any,
    block: Optional[int] = None,
    *,
    tail: Tail = "upper",
    r: int = 1,
    method: FitMethod = "ml",
) -> GEVFitResult:
    """Fit a generalised extreme value distribution to block maxima.

    ``H(x) = exp(-(1 + xi (x - mu) / sigma)**(-1/xi))`` by maximum
    likelihood (R ``evir::gev``), or to the ``r`` largest values of each block
    (R ``ismev::rlarg.fit``).

    Parameters
    ----------
    x : array-like
        The series. With ``block`` it is split into consecutive blocks of
        ``block`` observations (a shorter last block is kept, as in evir)
        and their maxima are fitted; without it ``x`` holds the maxima, or is
        a table with one row per block whose columns hold the block's largest
        values (in any order; missing where fewer are known).
    block : int, optional
        Block length (e.g. 21 trading days).
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` fits the maxima of ``-x`` (the minima of returns).
    r : int, default 1
        Number of largest values used from each block. Their joint limit
        distribution has the same three parameters as that of the maximum, so
        a larger ``r`` gives smaller standard errors, at the risk of bias when
        ``r`` is too large for the block length.
    method : {"ml", "pwm"}, default "ml"
        ``"pwm"``: probability-weighted moments [@hosking1985estimation] (R
        ``lmom::pelgev``, ``fExtremes::gevFit(type="pwm")``), for ``r=1`` and
        ``xi < 1``. Their standard errors come from the influence functions of
        the sample moments and need ``xi < 0.5``.

    Returns
    -------
    GEVFitResult
        ``xi``, ``sigma``, ``mu``, ``se`` and ``vcov`` (inverse observed
        information), ``loglik``, ``n``, ``n_blocks``, ``maxima``, ``largest``
        (blocks by ``r``, on the scale of ``maxima``), ``converged``; methods
        ``return_level(k_blocks)``, ``confint()`` and ``value_at_risk(p,
        block_size, theta)``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(3).standard_t(4, size=2100)
    >>> fit = sp.gev_fit(loss, block=21)
    >>> fit.n_blocks
    100
    >>> both = sp.gev_fit(loss, block=21, r=3)
    >>> bool(both.se["mu"] < fit.se["mu"])
    True

    References
    ----------
    [@coles2001introduction], [@hosking1985estimation]
    """
    _check_method(method, "gev_fit")
    keep = int(r)
    if keep != r or keep < 1 or (keep > 1 and method == "pwm"):
        raise MethodIncompatibility(
            f"gev_fit: r={r!r} must be a positive integer, and 1 with " "method='pwm'.",
            recovery_hint="Use method='ml' for the r largest values per block.",
        )
    if block is None and np.ndim(x) == 2 and min(np.shape(x)) > 1:
        largest, n_obs = _block_table(x, tail, keep)
        maxima = largest[:, 0]
        data = np.empty(n_obs)
    elif block is None:
        data = maxima = tail_series(x, tail, "gev_fit")
        if keep > 1:
            raise MethodIncompatibility(
                f"gev_fit: r={keep} needs several values per block.",
                recovery_hint="Give block=, or a table with one row per block.",
            )
    else:
        data = tail_series(x, tail, "gev_fit")
        b = int(block)
        if b < 1 or b != block:
            raise MethodIncompatibility(
                f"gev_fit: block={block!r} must be a positive integer.",
                recovery_hint="E.g. block=21 for monthly maxima of daily data.",
            )
        n_blocks = int(np.ceil(data.size / b))
        maxima = np.array([data[i * b : (i + 1) * b].max() for i in range(n_blocks)])
        if keep > b:
            raise MethodIncompatibility(
                f"gev_fit: r={keep} exceeds the block length {b}.",
                recovery_hint="Use fewer values per block or longer blocks.",
            )
        if keep > 1:
            table = np.full((n_blocks, keep), np.nan)
            for i in range(n_blocks):
                top = np.sort(data[i * b : (i + 1) * b])[::-1][:keep]
                table[i, : top.size] = top
            largest = table
    if maxima.size < 5:
        raise DataInsufficient(
            f"gev_fit: {maxima.size} maxima cannot identify the three GEV parameters.",
            recovery_hint="Use shorter blocks or a longer series.",
            diagnostics={"n_blocks": int(maxima.size)},
        )
    if keep == 1:
        largest = maxima[:, None]
    if method == "pwm":
        theta, vcov = fit_gev_pwm(maxima, "gev_fit")
        with np.errstate(all="ignore"):
            ll = float(np.sum(rlargest_logpdf(largest, *theta)))
        converged = True
    elif keep > 1:
        theta, vcov, ll, converged = fit_rlargest_ml(largest, "gev_fit")
    else:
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
        largest=largest,
        r=keep,
        tail=tail,
        method=method,
        converged=bool(converged),
    )


__all__ = [
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "decluster",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
    "DeclusterResult",
]
