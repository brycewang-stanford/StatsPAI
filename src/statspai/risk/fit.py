"""Maximum-likelihood fit of a univariate return distribution.

``sp.fit_distribution`` covers the fits of Ruppert & Matteson (SDAFE,
chapters 5, 6 and 19): MASS ``fitdistr(x, "t")`` and fGarch ``stdFit`` /
``sstdFit`` / ``gedFit`` / ``sgedFit``. The fitted object gives the
parametric value at risk and expected shortfall of the distribution.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _dists
from ._common import as_returns, check_alpha

DistName = Literal["normal", "t", "std", "sstd", "ged", "sged"]
_DISTS = tuple(_dists.PARAM_NAMES)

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
    :meth:`expected_shortfall`.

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

    def pdf(self, q: Any) -> np.ndarray:
        """Fitted density at ``q``."""
        return _dists.pdf(self["dist"], q, self._theta())

    def cdf(self, q: Any) -> np.ndarray:
        """Fitted distribution function at ``q``."""
        return _dists.cdf(self["dist"], q, self._theta())

    def ppf(self, p: Any) -> np.ndarray:
        """Fitted quantile function at probabilities ``p``."""
        return _dists.ppf(self["dist"], p, self._theta())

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
) -> DistributionFitResult:
    """Fit a univariate distribution to returns by maximum likelihood.

    Parameters
    ----------
    x : array-like
        The sample (for example daily returns). Missing values raise.
    dist : {"normal", "t", "std", "sstd", "ged", "sged"}, default "t"
        ``"normal"``: mean and standard deviation (closed form, the
        standard deviation with divisor ``n``). ``"t"``: location-scale
        Student t with parameters ``m``, ``s``, ``df`` (MASS
        ``fitdistr(x, "t")``). ``"std"``: Student t parameterised by its
        mean, standard deviation and ``nu`` (fGarch ``stdFit``).
        ``"sstd"``: skewed t with skewness ``xi`` (fGarch ``sstdFit``).
        ``"ged"`` / ``"sged"``: generalised error distribution and its
        skewed version (fGarch ``gedFit`` / ``sgedFit``).

    Returns
    -------
    DistributionFitResult
        ``params``, ``se`` (inverse observed information), ``vcov``,
        ``loglik``, ``aic`` (``-2 loglik + 2 k``), ``bic``, ``n``,
        ``converged``; methods ``value_at_risk(alpha)`` and
        ``expected_shortfall(alpha)``.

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
    """
    if not isinstance(dist, str) or dist not in _DISTS:
        raise MethodIncompatibility(
            f"fit_distribution: dist={dist!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(repr(d) for d in _DISTS) + ".",
            diagnostics={"dist": repr(dist)},
        )
    data = as_returns(x, "fit_distribution")
    n_params = len(_dists.PARAM_NAMES[dist])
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
    names = list(_dists.PARAM_NAMES[dist])
    n = int(data.size)
    if dist == "normal":
        theta = np.array([centre, scale])
        vcov = np.diag([scale**2 / n, scale**2 / (2.0 * n)])
        converged = True
    else:
        theta, vcov, converged = _fit_ml(dist, data, centre, scale)
    ll = float(np.sum(np.real(_dists.logpdf(dist, data, theta))))
    from ..regression._optim_helpers import se_from_vcov

    se = se_from_vcov(vcov)
    params = pd.Series(theta, index=names, name="estimate")
    ses = pd.Series(se, index=names, name="se")
    return DistributionFitResult(
        dist=dist,
        params=params,
        se=ses,
        vcov=pd.DataFrame(vcov, index=names, columns=names),
        coef=pd.DataFrame({"param": names, "estimate": theta, "se": se}),
        loglik=ll,
        aic=-2.0 * ll + 2.0 * len(names),
        bic=-2.0 * ll + np.log(n) * len(names),
        n=n,
        converged=bool(converged),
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
