"""Maximum-likelihood fit of a univariate distribution.

``sp.fit_distribution`` covers the fits of Ruppert & Matteson (SDAFE,
chapters 5, 6 and 19): MASS ``fitdistr(x, "t")`` and fGarch ``stdFit`` /
``sstdFit`` / ``gedFit`` / ``sgedFit``. The fitted object gives the
parametric value at risk and expected shortfall of the distribution. The
families of :mod:`._fit_families` (gamma, lognormal, Weibull, Pareto, beta,
counts ...) follow MASS ``fitdistr``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _dists, _ghyp, _gld
from ._common import as_returns, check_alpha
from ._fit_families import FAMILIES, fit_family, frozen, frozen_returns

DistName = Literal[
    "normal",
    "t",
    "std",
    "sstd",
    "ged",
    "sged",
    "gamma",
    "lognormal",
    "exponential",
    "weibull",
    "pareto",
    "beta",
    "chi2",
    "logistic",
    "cauchy",
    "poisson",
    "negative binomial",
    "geometric",
    "ghyp",
    "hyp",
    "nig",
    "vg",
    "gld",
    "gld_rs",
]
FitMethod = Literal["ml", "lmom"]

#: Laws with their own module: generalised hyperbolic and generalised lambda.
_LAWS: Dict[str, Any] = {
    **{name: _ghyp for name in _ghyp.PARAM_NAMES},
    **{name: _gld for name in _gld.PARAM_NAMES},
}
_DISTS = tuple(_dists.PARAM_NAMES)
_ALL_DISTS = (*_DISTS, *FAMILIES, *_LAWS)

# Starting values of the shape parameter tried for each family; the fit
# with the highest likelihood is kept.
_NU_STARTS: Dict[str, Tuple[float, ...]] = {
    "t": (3.0, 5.0, 10.0),
    "std": (3.0, 5.0, 10.0),
    "sstd": (3.0, 5.0, 10.0),
    "ged": (1.0, 1.5, 2.0),
    "sged": (1.0, 1.5, 2.0),
}


class DistributionFitResult(DictResult):
    """Result of :func:`fit_distribution`.

    A ``dict`` with keys ``dist``, ``params`` (``pd.Series``), ``se``,
    ``vcov``, ``coef`` (table), ``loglik``, ``aic``, ``bic``, ``n`` and
    ``converged``, plus the distribution methods :meth:`pdf`,
    :meth:`cdf`, :meth:`ppf`, :meth:`value_at_risk` and
    :meth:`expected_shortfall`. :attr:`distribution` is the fitted
    distribution as a frozen scipy object (moments, random draws,
    intervals) and :meth:`ks_test` the Kolmogorov-Smirnov test of the fit.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> loss = 0.01 * np.random.RandomState(2).standard_t(4, size=2100)
    >>> fit = sp.fit_distribution(loss, dist="t")
    >>> isinstance(fit, sp.DistributionFitResult), list(fit.params.index)
    (True, ['m', 's', 'df'])
    """

    _title = "Maximum-likelihood distribution fit"

    def _theta(self) -> np.ndarray:
        return np.asarray(self["params"], dtype=float)

    @property
    def distribution(self) -> Any:
        """The fitted distribution as a frozen ``scipy.stats`` object:
        ``mean()``, ``var()``, ``std()``, ``moment(k)``, ``stats("sk")``,
        ``median()``, ``interval(p)``, ``sf(x)``, ``rvs(n)`` and so on.
        The skewed return distributions have no scipy counterpart and
        raise."""
        if self["dist"] in FAMILIES:
            return frozen(self["dist"], self["params"])
        if self["dist"] in ("ghyp", "hyp", "nig"):
            from .._deferred import stats

            p = dict(self["params"])
            lam = _ghyp.fixed_order(self["dist"], p)
            return stats.genhyperbolic(
                lam,
                p["alpha"] * p["delta"],
                p["beta"] * p["delta"],
                loc=p["mu"],
                scale=p["delta"],
            )
        return frozen_returns(self["dist"], self["params"])

    def ks_test(
        self, x: Any, n_boot: int = 0, seed: Optional[int] = 0
    ) -> Dict[str, Any]:
        """Kolmogorov-Smirnov test of the fitted distribution.

        Parameters
        ----------
        x : array-like
            The sample. With the sample the parameters were fitted to, the
            tabulated p-value is too large, because the fit has already
            moved the distribution towards the data.
        n_boot : int, default 0
            Draw this many samples from the fitted distribution, refit and
            recompute the statistic on each: the parametric bootstrap
            p-value ``(1 + #{D* >= D}) / (n_boot + 1)`` allows for the
            estimated parameters. ``0`` gives only the p-value of a
            distribution fixed in advance.
        seed : int, optional
            Seed of the bootstrap.

        Returns
        -------
        dict
            ``statistic``, ``pvalue`` (fully specified null), and with
            ``n_boot > 0`` ``pvalue_bootstrap`` and ``n_boot``.
        """
        from .._deferred import stats

        if self["dist"] in ("poisson", "negative binomial", "geometric"):
            raise MethodIncompatibility(
                "DistributionFitResult.ks_test: the Kolmogorov-Smirnov test is "
                "for continuous distributions.",
                recovery_hint="Compare observed and fitted frequencies with a "
                "chi-squared test.",
            )
        data = as_returns(x, "ks_test")
        res = stats.kstest(data, self.cdf)
        out = {"statistic": float(res.statistic), "pvalue": float(res.pvalue)}
        if n_boot:
            rng = np.random.default_rng(seed)
            held = {k: float(self["params"][k]) for k in self.get("fixed", [])}
            exceed = 0
            for _ in range(int(n_boot)):
                draw = self.ppf(rng.uniform(size=data.size))
                refit = fit_distribution(draw, self["dist"], fixed=held or None)
                d = float(stats.kstest(draw, refit.cdf).statistic)
                exceed += d >= out["statistic"]
            out["pvalue_bootstrap"] = (1.0 + exceed) / (int(n_boot) + 1.0)
            out["n_boot"] = int(n_boot)
        return out

    def pdf(self, q: Any) -> np.ndarray:
        """Fitted density (probability, for counts) at ``q``."""
        if self["dist"] in FAMILIES:
            law = self.distribution
            dens = law.pmf if FAMILIES[self["dist"]].support == "count" else law.pdf
            return np.asarray(dens(np.asarray(q, dtype=float)))
        if self["dist"] in _LAWS:
            return np.asarray(_LAWS[self["dist"]].pdf(self["dist"], q, self._theta()))
        return _dists.pdf(self["dist"], q, self._theta())

    def cdf(self, q: Any) -> np.ndarray:
        """Fitted distribution function at ``q``."""
        if self["dist"] in FAMILIES:
            return np.asarray(self.distribution.cdf(np.asarray(q, dtype=float)))
        if self["dist"] in _LAWS:
            return np.asarray(_LAWS[self["dist"]].cdf(self["dist"], q, self._theta()))
        return _dists.cdf(self["dist"], q, self._theta())

    def ppf(self, p: Any) -> np.ndarray:
        """Fitted quantile function at probabilities ``p``."""
        if self["dist"] in FAMILIES:
            return np.asarray(self.distribution.ppf(np.asarray(p, dtype=float)))
        if self["dist"] in _LAWS:
            return np.asarray(_LAWS[self["dist"]].ppf(self["dist"], p, self._theta()))
        return _dists.ppf(self["dist"], p, self._theta())

    def rvs(self, size: int, seed: Optional[int] = None) -> np.ndarray:
        """Random draws from the fitted distribution.

        Parameters
        ----------
        size : int
            Number of draws.
        seed : int, optional
            Seed of the generator.

        Returns
        -------
        numpy.ndarray
        """
        rng = np.random.default_rng(seed)
        if _LAWS.get(self["dist"]) is _ghyp:
            return np.asarray(_ghyp.rvs(self["dist"], int(size), self._theta(), rng))
        return np.asarray(self.ppf(rng.uniform(size=int(size))), dtype=float)

    def shape_triangle(self) -> Dict[str, float]:
        """Position of a ``ghyp``, ``hyp`` or ``nig`` fit in the shape
        triangle.

        Returns
        -------
        dict
            ``xi = (1 + delta sqrt(alpha^2 - beta^2))^(-1/2)`` in (0, 1), the
            steepness (0 is the normal distribution), and ``chi = xi beta /
            alpha`` in ``(-xi, xi)``, the asymmetry. Both are free of location
            and scale.
        """
        if _LAWS.get(self["dist"]) is not _ghyp:
            raise MethodIncompatibility(
                "DistributionFitResult.shape_triangle: defined for the "
                f"generalised hyperbolic family, not for {self['dist']!r}.",
                recovery_hint="Fit dist='ghyp', 'hyp' or 'nig'.",
            )
        chi, xi = _ghyp.shape_triangle(self["dist"], self._theta())
        return {"chi": chi, "xi": xi}

    def lr_test(self, restricted: "DistributionFitResult") -> Dict[str, float]:
        """Likelihood-ratio test against a nested fit to the same sample.

        Parameters
        ----------
        restricted : DistributionFitResult
            A special case of this fit: the same ``dist`` with ``fixed=``
            parameters, or for ``"ghyp"`` a ``"hyp"`` (``lambda = 1``) or
            ``"nig"`` (``lambda = -1/2``) fit.

        Returns
        -------
        dict
            ``statistic``, ``df`` and ``pvalue`` (chi-squared). A variance
            gamma or normal fit lies on the boundary of the generalised
            hyperbolic family, where this approximation fails, and raises.
        """
        from .._deferred import chi2

        fn = "DistributionFitResult.lr_test"
        big, small = self["dist"], restricted["dist"]
        if not (big == small or (big == "ghyp" and small in ("hyp", "nig"))):
            raise MethodIncompatibility(
                f"{fn}: a {small!r} fit is not an interior special case of a "
                f"{big!r} fit.",
                recovery_hint="Compare the fits by AIC, e.g. with "
                "compare_distributions.",
            )
        held, held_small = set(self.get("fixed", [])), set(restricted.get("fixed", []))
        if not (self["n"] == restricted["n"] and held <= held_small):
            raise MethodIncompatibility(
                f"{fn}: the two fits are not nested fits to one sample.",
                recovery_hint="Fit both to the same data; the restricted one "
                "holds more parameters fixed.",
            )
        if "lmom" in (self.get("method"), restricted.get("method")):
            raise MethodIncompatibility(
                f"{fn}: needs two maximum-likelihood fits.",
                recovery_hint="Refit with method='ml'.",
            )
        count = [len(f["params"]) - len(f.get("fixed", [])) for f in (self, restricted)]
        df = count[0] - count[1]
        if df < 1:
            raise MethodIncompatibility(
                f"{fn}: the restricted fit has no fewer free parameters.",
                recovery_hint="Pass the smaller model as restricted.",
            )
        stat = 2.0 * (self["loglik"] - restricted["loglik"])
        stat = max(float(stat), 0.0)
        return {"statistic": stat, "df": int(df), "pvalue": float(chi2.sf(stat, df))}

    def value_at_risk(self, alpha: float = 0.05) -> float:
        """The ``alpha`` quantile of the fitted distribution.

        Parameters
        ----------
        alpha : float, default 0.05
            Probability in (0, 1). A small value is the lower tail of a
            return series; a large one (``0.99``) the upper tail of a loss
            series. The value is on the scale of the data: multiply by
            ``-position`` to state it as a loss on a long position.

        Returns
        -------
        float
        """
        check_alpha(alpha, "DistributionFitResult.value_at_risk")
        return float(self.ppf(alpha))

    def expected_shortfall(self, alpha: float = 0.05) -> float:
        """Mean of the fitted distribution beyond :meth:`value_at_risk`.

        Parameters
        ----------
        alpha : float, default 0.05
            As in :meth:`value_at_risk`; below 0.5 the lower-tail mean
            ``E[X | X <= VaR]``, above it the upper-tail mean.

        Returns
        -------
        float
        """
        check_alpha(alpha, "DistributionFitResult.expected_shortfall", tail=True)
        if self["dist"] in FAMILIES:
            law, at = self.distribution, float(self.ppf(alpha))
            if not np.isfinite(law.mean()):
                return float("nan") if alpha < 0.5 else float("inf")
            kw = {"ub": at} if alpha < 0.5 else {"lb": at}
            return float(law.expect(conditional=True, **kw))
        if self["dist"] in _LAWS:
            law = _LAWS[self["dist"]]
            return float(law.tail_mean(self["dist"], float(alpha), self._theta()))
        return _dists.tail_mean(self["dist"], alpha, self._theta())


# ---------------------------------------------------------------------------
# Transformations between the natural and the unconstrained parameters
# ---------------------------------------------------------------------------


def _to_natural(dist: str, u: Any) -> Any:
    """Unconstrained vector -> natural parameters (complex-safe)."""
    out = [u[0], np.exp(u[1])]
    if dist == "t":
        out.append(np.exp(u[2]))
    elif dist in ("std", "sstd"):
        out.append(2.0 + np.exp(u[2]))
    elif dist in ("ged", "sged"):
        out.append(np.exp(u[2]))
    if dist in ("sstd", "sged"):
        out.append(np.exp(u[3]))
    return out


def _to_unconstrained(dist: str, theta: np.ndarray) -> np.ndarray:
    u = [theta[0], np.log(theta[1])]
    if dist == "t" or dist in ("ged", "sged"):
        u.append(np.log(theta[2]))
    elif dist in ("std", "sstd"):
        u.append(np.log(theta[2] - 2.0))
    if dist in ("sstd", "sged"):
        u.append(np.log(theta[3]))
    return np.asarray(u, dtype=float)


def _obs_loglik(dist: str, y: np.ndarray) -> Callable[[Any], Any]:
    def f(u: Any) -> Any:
        return _dists.logpdf(dist, y, _to_natural(dist, u))

    return f


def fit_distribution(
    x: Any,
    dist: DistName = "t",
    fixed: Optional[Mapping[str, float]] = None,
    method: FitMethod = "ml",
) -> DistributionFitResult:
    """Fit a univariate distribution by maximum likelihood.

    Parameters
    ----------
    x : array-like
        The sample (for example daily returns). Missing values raise.
    dist : str, default "t"
        Return distributions:
        ``"normal"``: mean and standard deviation (closed form, the
        standard deviation with divisor ``n``). ``"t"``: location-scale
        Student t with parameters ``m``, ``s``, ``df`` (MASS
        ``fitdistr(x, "t")``). ``"std"``: Student t parameterised by its
        mean, standard deviation and ``nu`` (fGarch ``stdFit``).
        ``"sstd"``: skewed t with skewness ``xi`` (fGarch ``sstdFit``).
        ``"ged"`` / ``"sged"``: generalised error distribution and its
        skewed version (fGarch ``gedFit`` / ``sgedFit``).

        Others, in R's parametrisation (MASS ``fitdistr``): ``"gamma"``
        (``shape``, ``rate``), ``"lognormal"`` (``meanlog``, ``sdlog``),
        ``"exponential"`` (``rate``), ``"weibull"`` (``shape``, ``scale``),
        ``"pareto"`` (``scale``, ``shape``: ``P(X > x) =
        (scale / x)^shape``), ``"beta"`` (``shape1``, ``shape2``),
        ``"chi2"`` (``df``), ``"logistic"`` and ``"cauchy"``
        (``location``, ``scale``), ``"poisson"`` (``lambda``),
        ``"negative binomial"`` (``size``, ``mu``), ``"geometric"``
        (``prob``; counts failures).

        Semi-heavy tails: ``"ghyp"``, the generalised hyperbolic
        distribution (``mu``, ``delta``, ``alpha``, ``beta``, ``lambda``),
        with its special cases ``"hyp"`` (``lambda = 1``) and ``"nig"``
        (normal inverse Gaussian, ``lambda = -1/2``) and its limit ``"vg"``
        (variance gamma, ``delta = 0``, ``lambda > 1/2``), in the
        parametrisation of R ``GeneralizedHyperbolic``; ``"gld"`` and
        ``"gld_rs"``, the generalised lambda distribution in the FMKL and the
        Ramberg-Schmeiser parametrisation (``lambda1`` ... ``lambda4``; R
        ``gld``).
    fixed : dict, optional
        Parameters held at a value, for the second group: ``{"scale": 1}``
        with ``dist="pareto"`` is the Pareto law with a known minimum. For the
        hyperbolic family ``mu``, ``beta`` and ``lambda`` can be held:
        ``{"beta": 0}`` is the symmetric law.
    method : {"ml", "lmom"}, default "ml"
        ``"lmom"`` matches the first four L-moments, for ``"gld"`` and
        ``"gld_rs"`` (R ``GLDEX``, ``lmomco::pargld``).

    Returns
    -------
    DistributionFitResult
        ``params``, ``se`` (inverse observed information), ``vcov``,
        ``loglik``, ``aic`` (``-2 loglik + 2 k``), ``bic``, ``n``,
        ``converged``; methods ``pdf``, ``cdf``, ``ppf``,
        ``value_at_risk(alpha)``, ``expected_shortfall(alpha)``,
        ``ks_test(x)``, ``rvs(size)``, ``lr_test(restricted)`` and, for the
        hyperbolic family, ``shape_triangle()``; ``distribution`` is the
        frozen scipy distribution with moments and random draws.

    Notes
    -----
    The likelihood is maximised over unconstrained transforms (log scale,
    ``log(nu - 2)`` for the unit-variance t, log ``xi``) from several
    starting values of the shape, in standardised units, then polished by
    Newton steps on complex-step scores. The standard errors are from the
    observed information in the natural parameters at the maximum.
    Starting values and bounds do not enter the estimate, so the result is
    the maximum likelihood estimate wherever R's ``optim`` / ``nlminb``
    reach it too.

    The scale of a Pareto law is estimated by the sample minimum, whose
    sampling error is not normal, so its standard error is NaN and that
    of the shape takes the scale as known.

    The generalised hyperbolic likelihood is often flat, and its maximum may
    lie at a limiting law: the normal, a Student t or a variance gamma
    distribution. The fit then warns, names the limit and sets
    ``converged=False``. Several generalised lambda distributions can share
    one set of L-moments; ``method="lmom"`` returns the one closest to the
    sample in Kolmogorov-Smirnov distance. Where the fitted support does not
    contain every observation its ``loglik`` is ``-inf``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = 0.01 * np.random.RandomState(0).standard_t(4, size=400)
    >>> fit = sp.fit_distribution(x, dist="t")
    >>> list(fit.params.index)
    ['m', 's', 'df']
    >>> fit.value_at_risk(0.05) < 0 < fit.value_at_risk(0.95)
    True
    >>> w = np.random.default_rng(1).gamma(2.0, 3.0, size=500)
    >>> g = sp.fit_distribution(w, dist="gamma")
    >>> list(g.params.index), bool(abs(g.distribution.mean() - w.mean()) < 1e-6)
    (['shape', 'rate'], True)
    >>> nig = sp.fit_distribution(x, dist="nig")
    >>> symmetric = sp.fit_distribution(x, dist="nig", fixed={"beta": 0})
    >>> bool(0 <= nig.lr_test(symmetric)["pvalue"] <= 1)
    True

    References
    ----------
    [@barndorffnielsen1977exponentially], [@mcneil2015quantitative],
    [@freimer1988study], [@karian2000fitting]
    """
    if method not in ("ml", "lmom"):
        raise MethodIncompatibility(
            f"fit_distribution: method={method!r} must be 'ml' or 'lmom'.",
            recovery_hint="'lmom' is for dist='gld' and 'gld_rs'.",
        )
    if method == "lmom" and dist not in _gld.PARAM_NAMES:
        raise MethodIncompatibility(
            f"fit_distribution: method='lmom' is not available for dist={dist!r}.",
            recovery_hint="It applies to 'gld' and 'gld_rs'; use method='ml'.",
        )
    if isinstance(dist, str) and dist in FAMILIES:
        return fit_family(x, dist, fixed)  # type: ignore[no-any-return]
    if not isinstance(dist, str) or dist not in (*_DISTS, *_LAWS):
        raise MethodIncompatibility(
            f"fit_distribution: dist={dist!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(repr(d) for d in _ALL_DISTS) + ".",
            diagnostics={"dist": repr(dist)},
        )
    if fixed and dist not in _LAWS:
        raise MethodIncompatibility(
            f"fit_distribution: fixed= is not available for dist={dist!r}.",
            recovery_hint="It applies to "
            + ", ".join(map(repr, (*FAMILIES, *_ghyp.PARAM_NAMES)))
            + ".",
        )
    data = as_returns(x, "fit_distribution")
    law = _LAWS.get(dist)
    names = list((law or _dists).PARAM_NAMES[dist])
    held = sorted(fixed) if fixed else []
    n_params = len(names) - len(held)
    if data.size <= n_params + 1:
        raise DataInsufficient(
            f"fit_distribution: {data.size} observations cannot identify the "
            f"{n_params} parameters of dist={dist!r}.",
            recovery_hint="Provide a longer sample.",
            diagnostics={"n": int(data.size)},
        )
    centre = float(np.mean(data))
    scale = float(np.std(data))
    if not scale > 1e-12 * max(1.0, float(np.max(np.abs(data)))):
        raise DataInsufficient(
            "fit_distribution: the sample is constant, so no scale can be fitted.",
            recovery_hint="Check the input series.",
        )
    n = int(data.size)
    if law is not None:
        theta, vcov, converged, limit = law.estimate(
            dist, data, centre, scale, dict(fixed or {}), method
        )
        _warn_limit(dist, converged, limit)
    elif dist == "normal":
        theta = np.array([centre, scale])
        vcov = np.diag([scale**2 / n, scale**2 / (2.0 * n)])
        converged = True
    else:
        theta, vcov, converged = _fit_ml(dist, data, centre, scale)
    ll = float(np.sum(np.real((law or _dists).logpdf(dist, data, theta))))
    from ..regression._optim_helpers import se_from_vcov

    se = se_from_vcov(vcov)
    params = pd.Series(theta, index=names, name="estimate")
    ses = pd.Series(se, index=names, name="se")
    extra = {"fixed": held, "method": method} if law is not None else {}
    return DistributionFitResult(
        dist=dist,
        params=params,
        se=ses,
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        coef=pd.DataFrame({"param": names, "estimate": theta, "se": se}),
        loglik=ll,
        aic=-2.0 * ll + 2.0 * n_params,
        bic=-2.0 * ll + np.log(n) * n_params,
        n=n,
        converged=bool(converged),
        **extra,
    )


def _warn_limit(dist: str, converged: bool, limit: Optional[str]) -> None:
    import warnings

    if converged:
        return
    reason = (
        f"the likelihood increases towards {limit}"
        if limit
        else "the optimiser did not reach a maximum"
    )
    warnings.warn(
        f"fit_distribution: no interior maximum for dist={dist!r}: {reason}. The "
        "estimates describe the fitted law, but single parameters and their "
        "standard errors are not meaningful (converged=False).",
        ConvergenceWarning,
        stacklevel=3,
    )


def _fit_ml(
    dist: str, data: np.ndarray, centre: float, scale: float
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """ML in standardised units over several shape starts; natural vcov."""
    import warnings

    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
    )

    y = (data - centre) / scale
    f = _obs_loglik(dist, y)
    best: Any = None
    for nu0 in _NU_STARTS[dist]:
        start = [0.0, 1.0 if dist != "t" else 0.8, nu0]
        if dist in ("sstd", "sged"):
            start.append(1.0)
        u0 = _to_unconstrained(dist, np.asarray(start, dtype=float))
        with np.errstate(all="ignore"):
            u, _s, _h, conv, _g, _it = ml_fit(f, u0)
        ll = float(np.sum(np.real(f(u))))
        if np.isfinite(ll) and (best is None or ll > best[1]):
            best = (u, ll, conv)
    if best is None:
        raise MethodIncompatibility(
            f"fit_distribution: no starting value gave a finite likelihood "
            f"for dist={dist!r}.",
            recovery_hint="Check the data for extreme outliers.",
        )
    u, _ll, conv = best
    nat = np.real(np.asarray(_to_natural(dist, u), dtype=complex))
    theta = nat.copy()
    theta[0] = centre + scale * nat[0]
    theta[1] = scale * nat[1]

    def natural(t: Any) -> Any:
        return _dists.logpdf(dist, data, t)

    _scores, H = ml_scores_hessian(natural, theta)
    if dist in ("ged", "sged", "sstd"):
        H = _dists.kinked_hessian(dist, natural, data, theta, H)
    vcov = inverse_information(H)
    if not conv:
        warnings.warn(
            f"fit_distribution: the optimiser did not reach a maximum for "
            f"dist={dist!r}; the estimates and standard errors are not "
            "valid (converged=False).",
            ConvergenceWarning,
            stacklevel=3,
        )
    return theta, vcov, bool(conv)
