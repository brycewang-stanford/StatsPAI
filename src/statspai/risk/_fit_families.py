"""Families of ``sp.fit_distribution`` beyond the return distributions.

Positive, bounded, location-scale and count distributions in the
parametrisation of R (``MASS::fitdistr``), with a frozen scipy
distribution of the fit for densities, quantiles, moments and draws.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._common import as_returns

__all__ = ["FAMILIES", "fit_family", "frozen", "frozen_returns"]


def _lg(z: Any) -> Any:
    """Log gamma function, real or complex."""
    from scipy.special import gammaln, loggamma

    return loggamma(z) if np.iscomplexobj(z) else gammaln(z)


def _gamma(x: np.ndarray, t: Any) -> Any:
    return t[0] * np.log(t[1]) - _lg(t[0]) + (t[0] - 1.0) * np.log(x) - t[1] * x


def _lognormal(x: np.ndarray, t: Any) -> Any:
    z = (np.log(x) - t[0]) / t[1]
    return -np.log(x) - np.log(t[1]) - 0.5 * np.log(2.0 * np.pi) - 0.5 * z**2


def _exponential(x: np.ndarray, t: Any) -> Any:
    return np.log(t[0]) - t[0] * x


def _weibull(x: np.ndarray, t: Any) -> Any:
    lz = np.log(x) - np.log(t[1])
    return np.log(t[0]) - np.log(t[1]) + (t[0] - 1.0) * lz - np.exp(t[0] * lz)


def _beta(x: np.ndarray, t: Any) -> Any:
    const = _lg(t[0] + t[1]) - _lg(t[0]) - _lg(t[1])
    return const + (t[0] - 1.0) * np.log(x) + (t[1] - 1.0) * np.log1p(-x)


def _logistic(x: np.ndarray, t: Any) -> Any:
    z = (x - t[0]) / t[1]
    z = np.where(np.real(z) < 0, -z, z)  # symmetric; avoids overflow
    return -z - np.log(t[1]) - 2.0 * np.log(1.0 + np.exp(-z))


def _cauchy(x: np.ndarray, t: Any) -> Any:
    z = (x - t[0]) / t[1]
    return -np.log(np.pi) - np.log(t[1]) - np.log(1.0 + z**2)


def _chi2(x: np.ndarray, t: Any) -> Any:
    h = 0.5 * t[0]
    return -h * np.log(2.0) - _lg(h) + (h - 1.0) * np.log(x) - 0.5 * x


def _pareto(x: np.ndarray, t: Any) -> Any:
    return np.log(t[1]) + t[1] * np.log(t[0]) - (t[1] + 1.0) * np.log(x)


def _poisson(x: np.ndarray, t: Any) -> Any:
    return x * np.log(t[0]) - t[0] - _lg(x + 1.0)


def _negbin(x: np.ndarray, t: Any) -> Any:
    size, mu = t
    total = size + mu
    return (
        _lg(size + x)
        - _lg(size)
        - _lg(x + 1.0)
        + size * (np.log(size) - np.log(total))
        + x * (np.log(mu) - np.log(total))
    )


def _geometric(x: np.ndarray, t: Any) -> Any:
    return np.log(t[0]) + x * np.log(1.0 - t[0])


def _start_gamma(x: np.ndarray) -> List[float]:
    m, v = float(x.mean()), float(x.var())
    return [m * m / v, m / v]


def _start_weibull(x: np.ndarray) -> List[float]:
    lx = np.log(x)
    shape = 1.2 / max(float(lx.std()), 1e-8)
    return [shape, float(np.exp(lx.mean() + 0.572 / shape))]


def _start_beta(x: np.ndarray) -> List[float]:
    m, v = float(x.mean()), float(x.var())
    k = max(m * (1.0 - m) / v - 1.0, 0.1)
    return [m * k, (1.0 - m) * k]


def _start_location(x: np.ndarray) -> List[float]:
    q1, q2, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return [float(q2), max(float(q3 - q1) / 2.0, 1e-8 * float(np.ptp(x)))]


def _start_negbin(x: np.ndarray) -> List[float]:
    m, v = float(x.mean()), float(x.var())
    return [m * m / max(v - m, 1e-3 * m), m]


@dataclass(frozen=True)
class _Family:
    names: Tuple[str, ...]
    links: Tuple[str, ...]  # "log", "logit" or "id" of each parameter
    support: str  # "positive", "unit", "real" or "count"
    logpdf: Callable[[np.ndarray, Any], Any]
    start: Callable[[np.ndarray], List[float]]


FAMILIES: Dict[str, _Family] = {
    "gamma": _Family(
        ("shape", "rate"), ("log", "log"), "positive", _gamma, _start_gamma
    ),
    "lognormal": _Family(
        ("meanlog", "sdlog"),
        ("id", "log"),
        "positive",
        _lognormal,
        lambda x: [float(np.log(x).mean()), float(np.log(x).std())],
    ),
    "exponential": _Family(
        ("rate",),
        ("log",),
        "nonnegative",
        _exponential,
        lambda x: [1.0 / float(x.mean())],
    ),
    "weibull": _Family(
        ("shape", "scale"), ("log", "log"), "positive", _weibull, _start_weibull
    ),
    "pareto": _Family(
        ("scale", "shape"),
        ("log", "log"),
        "positive",
        _pareto,
        lambda x: [float(x.min()), 1.0],
    ),
    "beta": _Family(("shape1", "shape2"), ("log", "log"), "unit", _beta, _start_beta),
    "chi2": _Family(("df",), ("log",), "positive", _chi2, lambda x: [float(x.mean())]),
    "logistic": _Family(
        ("location", "scale"), ("id", "log"), "real", _logistic, _start_location
    ),
    "cauchy": _Family(
        ("location", "scale"), ("id", "log"), "real", _cauchy, _start_location
    ),
    "poisson": _Family(
        ("lambda",), ("log",), "count", _poisson, lambda x: [float(x.mean())]
    ),
    "negative binomial": _Family(
        ("size", "mu"), ("log", "log"), "count", _negbin, _start_negbin
    ),
    "geometric": _Family(
        ("prob",),
        ("logit",),
        "count",
        _geometric,
        lambda x: [1.0 / (1.0 + float(x.mean()))],
    ),
}


def frozen(dist: str, params: Mapping[str, float]) -> Any:
    """The scipy distribution with these parameters."""
    from .._deferred import stats

    p = {k: float(v) for k, v in params.items()}
    if dist == "gamma":
        return stats.gamma(p["shape"], scale=1.0 / p["rate"])
    if dist == "lognormal":
        return stats.lognorm(p["sdlog"], scale=float(np.exp(p["meanlog"])))
    if dist == "exponential":
        return stats.expon(scale=1.0 / p["rate"])
    if dist == "weibull":
        return stats.weibull_min(p["shape"], scale=p["scale"])
    if dist == "pareto":
        return stats.pareto(p["shape"], scale=p["scale"])
    if dist == "beta":
        return stats.beta(p["shape1"], p["shape2"])
    if dist == "chi2":
        return stats.chi2(p["df"])
    if dist == "logistic":
        return stats.logistic(p["location"], p["scale"])
    if dist == "cauchy":
        return stats.cauchy(p["location"], p["scale"])
    if dist == "poisson":
        return stats.poisson(p["lambda"])
    if dist == "negative binomial":
        return stats.nbinom(p["size"], p["size"] / (p["size"] + p["mu"]))
    return stats.geom(p["prob"], loc=-1)  # number of failures, as in R


def frozen_returns(dist: str, params: Mapping[str, float]) -> Any:
    """The scipy distribution of a ``normal`` / ``t`` / ``std`` / ``ged`` fit."""
    from .._deferred import stats

    v = [float(params[k]) for k in params.keys()]
    if dist == "normal":
        return stats.norm(v[0], v[1])
    if dist == "t":
        return stats.t(v[2], loc=v[0], scale=v[1])
    if dist == "std":
        return stats.t(v[2], loc=v[0], scale=v[1] * np.sqrt((v[2] - 2.0) / v[2]))
    if dist == "ged":
        from scipy.special import gammaln

        nu = v[2]
        lam = float(np.exp(0.5 * (gammaln(1.0 / nu) - gammaln(3.0 / nu))))
        return stats.gennorm(nu, loc=v[0], scale=v[1] * lam)
    raise MethodIncompatibility(
        f"fit_distribution: scipy has no counterpart of dist={dist!r}.",
        recovery_hint="Use the pdf(), cdf() and ppf() methods of the fit.",
    )


def _check_support(x: np.ndarray, dist: str, support: str) -> None:
    if support == "positive":
        bad, rule = x <= 0.0, "positive"
    elif support == "nonnegative":
        bad, rule = x < 0.0, "non-negative"
    elif support == "unit":
        bad, rule = (x <= 0.0) | (x >= 1.0), "strictly between 0 and 1"
    elif support == "count":
        bad, rule = (x < 0.0) | (x != np.floor(x)), "non-negative integers"
    else:
        return
    if bad.any():
        raise MethodIncompatibility(
            f"fit_distribution: dist={dist!r} needs values that are {rule}; "
            f"{int(bad.sum())} are not.",
            recovery_hint="Choose a family with the support of the data, or "
            "shift / rescale them.",
            diagnostics={"n_outside": int(bad.sum())},
        )


def _read_fixed(
    fixed: Optional[Mapping[str, float]], dist: str, family: _Family
) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for key, value in dict(fixed or {}).items():
        if key not in family.names:
            raise MethodIncompatibility(
                f"fit_distribution: fixed= names {key!r}; dist={dist!r} has "
                f"{list(family.names)}.",
                recovery_hint="Use the parameter names of the family.",
            )
        j = family.names.index(key)
        value = float(value)
        link = family.links[j]
        if not np.isfinite(value) or (link != "id" and value <= 0.0):
            raise MethodIncompatibility(
                f"fit_distribution: fixed {key}={value} is not admissible.",
                recovery_hint="Scales, shapes and rates are positive.",
            )
        if link == "logit" and value >= 1.0:
            raise MethodIncompatibility(
                f"fit_distribution: fixed {key}={value} must lie in (0, 1).",
                recovery_hint="It is a probability.",
            )
        out[j] = value
    if len(out) == len(family.names):
        raise MethodIncompatibility(
            "fit_distribution: every parameter is fixed, so nothing is left to "
            "estimate.",
            recovery_hint="Leave at least one parameter out of fixed=.",
        )
    return out


def _to_natural(u: Any, links: Tuple[str, ...]) -> List[Any]:
    out = []
    for v, link in zip(u, links):
        if link == "log":
            out.append(np.exp(v))
        elif link == "logit":
            out.append(1.0 / (1.0 + np.exp(-v)))
        else:
            out.append(v)
    return out


def _from_natural(theta: List[float], links: Tuple[str, ...]) -> np.ndarray:
    out = []
    for v, link in zip(theta, links):
        if link == "log":
            out.append(np.log(v))
        elif link == "logit":
            out.append(np.log(v) - np.log1p(-v))
        else:
            out.append(v)
    return np.asarray(out, dtype=float)


def _closed_form(dist: str, x: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Estimates and information-based covariance where both are explicit."""
    n = x.size
    if dist == "lognormal":
        lx = np.log(x)
        s = float(lx.std())
        return np.array([lx.mean(), s]), np.diag([s**2 / n, s**2 / (2.0 * n)])
    if dist == "exponential":
        rate = 1.0 / float(x.mean())
        return np.array([rate]), np.array([[rate**2 / n]])
    if dist == "poisson":
        m = float(x.mean())
        return np.array([m]), np.array([[m / n]])
    if dist == "geometric":
        p = 1.0 / (1.0 + float(x.mean()))
        return np.array([p]), np.array([[p**2 * (1.0 - p) / n]])
    return None


def _pareto_fit(
    x: np.ndarray, fixed: Dict[int, float]
) -> Tuple[np.ndarray, np.ndarray]:
    """The scale's MLE is the minimum, whose error is of order 1/n and not
    normal, so it has no standard error."""
    scale = fixed.get(0, float(x.min()))
    if scale > float(x.min()):
        raise MethodIncompatibility(
            f"fit_distribution: the Pareto scale {scale:g} is above the smallest "
            f"value {float(x.min()):g}.",
            recovery_hint="The scale is the lower end of the support.",
        )
    n = x.size
    shape = fixed.get(1, float("nan"))
    var = float("nan")
    if 1 not in fixed:
        total = float(np.sum(np.log(x / scale)))
        shape = n / total
        var = shape**2 / n
    V = np.full((2, 2), np.nan)
    V[1, 1] = var
    return np.array([scale, shape]), V


def fit_family(x: Any, dist: str, fixed: Optional[Mapping[str, float]]) -> Any:
    """Maximum likelihood for one of :data:`FAMILIES`."""
    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
        se_from_vcov,
    )
    from .fit import DistributionFitResult

    family = FAMILIES[dist]
    data = as_returns(x, "fit_distribution")
    _check_support(data, dist, family.support)
    held = _read_fixed(fixed, dist, family)
    k_all = len(family.names)
    free = [j for j in range(k_all) if j not in held]
    n = int(data.size)
    if n <= len(free) + 1:
        raise DataInsufficient(
            f"fit_distribution: {n} observations cannot identify the {len(free)} "
            f"parameter(s) of dist={dist!r}.",
            recovery_hint="Provide a longer sample.",
            diagnostics={"n": n},
        )
    one_parameter = dist in ("exponential", "chi2", "poisson", "geometric")
    if np.ptp(data) <= 1e-12 * float(np.max(np.abs(data))) and not one_parameter:
        raise DataInsufficient(
            f"fit_distribution(dist={dist!r}): the sample is constant, so no scale "
            "can be fitted.",
            recovery_hint="Check the input series.",
        )
    if family.support in ("count", "nonnegative") and not float(data.mean()) > 0.0:
        raise DataInsufficient(
            "fit_distribution: every value is zero.",
            recovery_hint="Check the input series.",
        )
    if dist == "negative binomial" and not held:
        if float(data.var()) <= float(data.mean()):
            raise DataInsufficient(
                "fit_distribution: the counts are not overdispersed (variance "
                f"{float(data.var()):.4g}, mean {float(data.mean()):.4g}), so the "
                "likelihood rises as size goes to infinity.",
                recovery_hint="Fit dist='poisson', the limit.",
            )

    converged = True
    explicit = None if held else _closed_form(dist, data)
    if dist == "pareto":
        theta, V = _pareto_fit(data, held)
    elif explicit is not None:
        theta, V = explicit
    else:
        # a location enters the search in units of the sample's scale
        shift, unit = _start_location(data) if family.support == "real" else (0.0, 1.0)
        z = (data - shift) / unit

        def complete(values: Any) -> List[Any]:
            full: List[Any] = [None] * k_all
            for j, v in held.items():
                full[j] = v
                if family.support == "real":
                    full[j] = (v - shift) / unit if j == 0 else v / unit
            for j, v in zip(free, values):
                full[j] = v
            return full

        links = tuple(family.links[j] for j in free)

        def obs(u: Any) -> Any:
            return family.logpdf(z, complete(_to_natural(u, links)))

        start = family.start(z)
        u0 = _from_natural([start[j] for j in free], links)
        with np.errstate(all="ignore"):
            u, _s, _h, converged, _g, _it = ml_fit(obs, u0)
        full = [float(np.real(v)) for v in complete(_to_natural(u, links))]
        if family.support == "real":
            full = [shift + unit * full[0], unit * full[1]]
        theta = np.asarray(full, dtype=float)
        for j, v in held.items():
            theta[j] = v

        def natural(t: Any) -> Any:
            at: List[Any] = list(theta)
            for j, v in zip(free, t):
                at[j] = v
            return family.logpdf(data, at)

        _scores, H = ml_scores_hessian(natural, theta[free])
        V = np.full((k_all, k_all), np.nan)
        V[np.ix_(free, free)] = inverse_information(H)
        if not converged:
            warnings.warn(
                ConvergenceWarning(
                    "fit_distribution: the optimiser did not reach a maximum for "
                    f"dist={dist!r}; the estimates and standard errors are not "
                    "valid (converged=False).",
                    recovery_hint="Check the data for extreme values or try "
                    "another family.",
                ),
                stacklevel=3,
            )
    names = list(family.names)
    se = np.full(k_all, np.nan)
    ok = [j for j in range(k_all) if np.isfinite(V[j, j])]
    if ok:
        se[ok] = se_from_vcov(V[np.ix_(ok, ok)])
    ll = float(np.sum(np.real(family.logpdf(data, list(theta)))))
    params = pd.Series(theta, index=names, name="estimate")
    ks: Dict[str, Any] = {}
    if family.support != "count":
        ordered = np.sort(data)
        F = frozen(dist, params).cdf(ordered)
        i = np.arange(1, n + 1)
        ks["ks_statistic"] = float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))
    return DistributionFitResult(
        dist=dist,
        params=params,
        se=pd.Series(se, index=names, name="se"),
        vcov=pd.DataFrame(V, index=names, columns=names),
        coef=pd.DataFrame({"param": names, "estimate": theta, "se": se}),
        loglik=ll,
        aic=-2.0 * ll + 2.0 * len(free),
        bic=-2.0 * ll + np.log(n) * len(free),
        n=n,
        converged=bool(converged),
        **ks,
        **({"fixed": [family.names[j] for j in held]} if held else {}),
    )
