"""Point-process model of threshold exceedances."""

from __future__ import annotations

from operator import itemgetter
from typing import Any, Callable, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import Tail, check_alpha, tail_series
from ._evt_interval import Interval, box_cox, interval_of
from ._evt_lik import fit_gpd_ml, gev_return_level


class PointProcessResult(DictResult):
    """Result of :func:`pp_fit`: ``mu``, ``sigma``, ``xi`` (the GEV of the
    largest value of one period), ``se``, ``vcov``, ``loglik``, ``rate``;
    methods :meth:`return_level` and :meth:`confint`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(0).standard_exponential(3000)
    >>> isinstance(sp.pp_fit(x, 3.0, npy=300), sp.PointProcessResult)
    True
    """

    _title = "Point-process fit to the exceedances of a threshold"

    def _interval(
        self, target: Callable[[Any], Any], conf: float, interval: str
    ) -> Tuple[float, float]:
        sign = -1.0 if self["tail"] == "lower" else 1.0
        values = sign * np.asarray(self["exceedances"], dtype=float)
        loglik = _loglik(values, sign * self["threshold"], self["n"] / self["npy"])
        theta = np.array([self["xi"], self["sigma"], self["mu"]], dtype=float)
        return interval_of(
            lambda t: np.sum(loglik(t)),
            target,
            theta,
            np.asarray(self["vcov"], dtype=float)[::-1, ::-1],
            conf,
            interval,
            "ml",
            "PointProcessResult",
        )

    def return_level(
        self, periods: float, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.Series:
        """Level that the largest value of one period exceeds with
        probability ``1 / periods``.

        Parameters
        ----------
        periods : float
            Return period (``> 1``), in periods of ``npy`` observations.
        conf : float, default 0.95
            Confidence level.
        interval : {"profile", "wald"}, default "profile"
            Likelihood-ratio or delta-method interval. Both include the
            uncertainty of the exceedance rate.

        Returns
        -------
        pandas.Series
            ``lower``, ``level``, ``upper`` on the scale of ``x``.
        """
        fn = "PointProcessResult.return_level"
        if not float(periods) > 1.0:
            raise MethodIncompatibility(
                f"{fn}: periods={periods} must exceed 1.",
                recovery_hint="E.g. periods=100 for the 100-year level when a "
                "period is a year.",
            )
        conf = check_alpha(conf, fn)
        theta = np.array([self["xi"], self["sigma"], self["mu"]], dtype=float)
        level = gev_return_level(theta, float(periods))
        log_yp = np.log(-np.log1p(-1.0 / float(periods)))
        lo, hi = self._interval(
            lambda t: t[2] + t[1] * box_cox(-log_yp, t[0]), conf, interval
        )
        if self["tail"] == "lower":
            lo, level, hi = -hi, -level, -lo
        return pd.Series({"lower": lo, "level": level, "upper": hi})

    def confint(
        self, conf: float = 0.95, *, interval: Interval = "profile"
    ) -> pd.DataFrame:
        """Confidence intervals of ``mu``, ``sigma`` and ``xi``.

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
        conf = check_alpha(conf, "PointProcessResult.confint")
        rows = [self._interval(itemgetter(j), conf, interval) for j in (2, 1, 0)]
        return pd.DataFrame(
            rows, index=["mu", "sigma", "xi"], columns=["lower", "upper"]
        )


def _loglik(
    values: np.ndarray, u: float, periods: float
) -> Callable[[Any], np.ndarray]:
    """Log likelihood by exceedance; the Poisson mean is spread evenly."""

    def obs(t: Any) -> Any:
        xi, sigma, mu = t
        points = np.append(values, u)
        if abs(np.real(xi)) < 1e-10:
            logt = -(points - mu) / sigma
        else:
            arg = 1.0 + xi * (points - mu) / sigma
            ok = np.real(arg) > 0
            if not ok.all():
                return np.full(values.size, -np.inf)
            logt = -np.log(arg) / xi
        mean = periods * np.exp(logt[-1])
        return (1.0 + xi) * logt[:-1] - np.log(sigma) - mean / values.size

    return obs


def pp_fit(
    x: Any,
    threshold: float,
    npy: float = 365.0,
    *,
    tail: Tail = "upper",
) -> PointProcessResult:
    """Fit the Poisson-process model of threshold exceedances.

    The times and sizes of the observations above a high threshold ``u`` are
    modelled as one Poisson process whose mean number of points above ``z``
    in a period is ``(1 + xi (z - mu) / sigma)**(-1 / xi)``. ``mu``,
    ``sigma`` and ``xi`` are then the parameters of the GEV distribution of
    the largest value of a period and, unlike the scale of
    :func:`gpd_fit`, do not depend on the threshold.

    Parameters
    ----------
    x : array-like
        The full series, including the observations below the threshold.
    threshold : float
        Threshold on the scale of ``x``.
    npy : float, default 365
        Observations per period ("per year"), e.g. 250 for trading days.
    tail : {"upper", "lower"}, default "upper"
        ``"lower"`` models the values below ``threshold``, through ``-x``;
        ``mu`` is then on the scale of ``-x``.

    Returns
    -------
    PointProcessResult
        ``mu``, ``sigma``, ``xi``, ``se`` and ``vcov`` (inverse observed
        information), ``loglik``, ``rate`` (expected exceedances per period),
        ``n``, ``n_exceed``, ``exceedances``; methods ``return_level(periods)``
        and ``confint()``.

    Notes
    -----
    With a constant threshold and no covariates the model is a
    reparametrisation of the generalised Pareto model with a Poisson rate:
    ``xi`` is the same, ``beta = sigma + xi (u - mu)`` and the rate is
    ``n_exceed`` per ``n / npy`` periods. The fit uses this, so it has none of
    the starting-value problems of a search over ``(mu, sigma, xi)``. The
    estimates are those of R ``ismev::pp.fit`` and ``extRemes::fevd(type =
    "PP")`` without covariates. Exceedances that cluster should be passed
    through :func:`decluster` first.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(1).standard_exponential(36500)
    >>> fit = sp.pp_fit(x, threshold=4.0, npy=365)
    >>> bool(abs(fit.mu - np.log(365)) < 0.3), bool(abs(fit.xi) < 0.1)
    (True, True)

    References
    ----------
    [@smith1989extreme], [@coles2001introduction]
    """
    from ..regression._optim_helpers import inverse_information, ml_scores_hessian

    fn = "pp_fit"
    if not (np.isfinite(npy) and float(npy) > 0):
        raise MethodIncompatibility(
            f"{fn}: npy={npy!r} must be a positive number of observations.",
            recovery_hint="E.g. npy=365 for daily data and yearly periods.",
        )
    data = tail_series(x, tail, fn)
    u = -float(threshold) if tail == "lower" else float(threshold)
    values = data[data > u]
    if values.size < 3:
        raise DataInsufficient(
            f"{fn}: only {values.size} observation(s) lie beyond the threshold.",
            recovery_hint="Lower the threshold.",
            diagnostics={"n_exceed": int(values.size)},
        )
    periods = data.size / float(npy)
    (xi, beta), _, _, converged = fit_gpd_ml(values - u, fn)
    rate = values.size / periods
    # level at which a period has one exceedance on average
    mu = u + float(beta * box_cox(np.log(rate), xi))
    sigma = beta * rate**xi
    theta = np.array([xi, sigma, mu])
    obs = _loglik(values, u, periods)
    _, H = ml_scores_hessian(obs, theta)
    vcov = inverse_information(H)[::-1, ::-1]
    names = ["mu", "sigma", "xi"]
    return PointProcessResult(
        mu=mu,
        sigma=float(sigma),
        xi=float(xi),
        se=pd.Series(np.sqrt(np.maximum(np.diag(vcov), 0.0)), index=names, name="se"),
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        loglik=float(np.sum(np.real(obs(theta)))),
        rate=float(rate),
        threshold=float(threshold),
        npy=float(npy),
        n=int(data.size),
        n_exceed=int(values.size),
        exceedances=-values if tail == "lower" else values,
        tail=tail,
        converged=bool(converged),
    )


__all__ = ["pp_fit", "PointProcessResult"]
