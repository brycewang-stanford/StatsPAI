"""Log probability functions of the count distributions in ``sp.count_reg``.

Every function takes the count ``y``, the mean ``mu`` and the ancillary
parameters on the scale they are estimated on (``ln alpha`` rather than
``alpha``), broadcasts, and accepts complex input, so that the scores of any
model built from them come from complex-step differentiation.

All distributions are parameterised by their mean: ``E(Y) = mu = exp(x'b)``.

=============  ==========================  =====================================
``dist``       ancillary                   variance
=============  ==========================  =====================================
``poisson``    none                        ``mu``
``nb2``        ``lnalpha``                 ``mu (1 + alpha mu)``
``nb1``        ``lndelta``                 ``mu (1 + delta)``
``nbp``        ``P``, ``lntheta``          ``mu (1 + theta mu^(P - 1))``
``gpoisson``   ``atanhdelta``              ``mu / (1 - delta)^2``
``famoye``     ``lnphim1``, ``lntheta``    see :func:`famoye_log_pmf`
``waring``     ``lnrhom2``, ``lnk``        ``mu + mu (k + 1) / (rho - 2)
                                           + mu^2 (k + rho - 1) / (k (rho - 2))``
``pig``        ``lnalpha``                 ``mu (1 + alpha mu)``
=============  ==========================  =====================================

Sources of the formulas: Cameron and Trivedi (NB1, NB2, NB-P)
[@cameron2013regression]; Harris, Yang and Hardin for the generalized
Poisson [@harris2012modeling]; Hardin and Hilbe for NB-P
[@hardin2014regression]; Harris, Hilbe and Hardin for the Famoye and the
Waring distributions [@harris2014modeling]. The Poisson-inverse Gaussian
probabilities follow the second-order recursion that the distribution's
generating function implies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import special

from ._nb_loglik import nb_log_pmf

__all__ = ["CountDist", "DISTS", "resolve_dist"]


def _lg(z: Any) -> Any:
    """``log Gamma``, complex-safe."""
    z = np.asarray(z)
    return special.loggamma(z) if np.iscomplexobj(z) else special.gammaln(z)


def _lfact(y: Any) -> Any:
    return special.gammaln(np.real(y) + 1.0)


def poisson_log_pmf(y: Any, mu: Any, anc: Sequence[Any] = ()) -> Any:
    return np.asarray(y * np.log(mu) - mu - _lfact(y))


def nb2_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    return nb_log_pmf(y, mu, np.exp(-np.asarray(anc[0])))


def nb1_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    return nb_log_pmf(y, mu, mu * np.exp(-np.asarray(anc[0])))


def nbp_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    """``alpha_i = theta mu_i^(P - 2)``."""
    power, lntheta = anc
    return nb_log_pmf(y, mu, np.exp(-lntheta - (power - 2.0) * np.log(mu)))


def gpoisson_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    """Consul's generalized Poisson with ``t = mu (1 - delta)``:
    ``t (t + delta y)^(y-1) exp(-t - delta y) / y!``; zero where
    ``t + delta y <= 0`` (possible for ``delta < 0`` only)."""
    delta = np.tanh(np.asarray(anc[0]))
    t = mu * (1.0 - delta)
    rate = t + delta * y
    ok = np.real(rate) > 0
    with np.errstate(all="ignore"):
        out = np.log(t) + (y - 1.0) * np.log(np.where(ok, rate, 1.0)) - rate - _lfact(y)
    return np.where(ok, out, -np.inf)


def famoye_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    """Generalized negative binomial of Jain and Consul / Famoye.

    ``theta / (theta + phi y) C(theta + phi y, y) p^y (1 - p)^(theta - y +
    phi y)`` with ``phi >= 1`` and mean ``theta p / (1 - phi p)``, so
    ``p = mu / (theta + phi mu)``. ``phi = 1`` is NB2 with ``alpha = 1 /
    theta``. The variance is ``theta p (1 - p) / (1 - phi p)^3``.
    """
    phi = 1.0 + np.exp(np.asarray(anc[0]))
    theta = np.exp(np.asarray(anc[1]))
    total = theta + phi * mu
    m = theta + phi * y  # upper index of the binomial coefficient
    log_p = np.log(mu) - np.log(total)
    log_q = np.log(theta + (phi - 1.0) * mu) - np.log(total)
    return np.asarray(
        np.log(theta)
        - np.log(m)
        + _lg(m + 1.0)
        - _lfact(y)
        - _lg(m - y + 1.0)
        + y * log_p
        + (m - y) * log_q
    )


def waring_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    """Generalized Waring (beta negative binomial) with ``a = mu (rho - 1)
    / k``, ``rho = 2 + exp(lnrhom2)`` and ``k = exp(lnk)``."""
    rho = 2.0 + np.exp(np.asarray(anc[0]))
    k = np.exp(np.asarray(anc[1]))
    a = mu * (rho - 1.0) / k
    return np.asarray(
        _lg(a + rho)
        + _lg(k + rho)
        - _lg(rho)
        + _lg(a + y)
        - _lg(a)
        + _lg(k + y)
        - _lg(k)
        - _lg(a + k + rho + y)
        - _lfact(y)
    )


def pig_log_pmf(y: Any, mu: Any, anc: Sequence[Any]) -> Any:
    """Poisson mixed over an inverse Gaussian with mean 1, variance ``alpha``.

    With ``w = 1 + 2 alpha mu``: ``P(0) = exp((1 - sqrt(w)) / alpha)``,
    ``P(1) = mu w^(-1/2) P(0)`` and ``P(y) = (2 alpha mu / w) (1 - 3 / (2y))
    P(y - 1) + mu^2 / (w y (y - 1)) P(y - 2)``. The recursion runs on the
    ratios ``P(y) / P(y - 1)``, all of whose terms are positive.
    """
    alpha = np.exp(np.asarray(anc[0]))
    yv, muv, av = np.broadcast_arrays(np.asarray(y), np.asarray(mu), alpha)
    shape = yv.shape
    yv, muv, av = np.real(yv).ravel(), muv.ravel(), av.ravel()
    w = 1.0 + 2.0 * av * muv
    root = np.sqrt(w)
    # (1 - sqrt(w)) / alpha without cancellation for small alpha
    out = -2.0 * muv / (1.0 + root)
    out = out.astype(np.result_type(out.dtype, float))
    top = int(yv.max()) if yv.size else 0
    ratio = muv / root
    live = np.flatnonzero(yv >= 1)
    out[live] = out[live] + np.log(ratio[live])
    A, B = 2.0 * av * muv / w, muv**2 / w
    for j in range(2, top + 1):
        live = live[yv[live] >= j]
        ratio[live] = A[live] * (1.0 - 1.5 / j) + B[live] / (
            j * (j - 1.0) * ratio[live]
        )
        out[live] = out[live] + np.log(ratio[live])
    return out.reshape(shape)


@dataclass(frozen=True)
class CountDist:
    """One distribution: its probability function and ancillary parameters."""

    name: str
    label: str
    log_pmf: Callable[[Any, Any, Sequence[Any]], Any]
    #: names of the parameters as estimated
    anc: Tuple[str, ...]
    #: starting values tried for the ancillary parameters, given a moment
    #: estimate of the NB2 alpha
    starts: Callable[[float], List[List[float]]]
    #: natural-scale parameters: name -> (position, function, derivative)
    natural: Dict[str, Tuple[int, Callable[[Any], Any], Callable[[Any], Any]]]
    variance: Callable[[Any, Sequence[Any]], Any]
    #: position of the parameter that may carry regressors (lnalpha=), or -1
    varying: int = -1
    #: value of the ancillary parameters at which the model is Poisson
    nests_poisson: bool = False
    #: "half" (the Poisson value is on the boundary) or "full"
    lr_kind: str = "half"


def _var_famoye(mu: Any, anc: Sequence[Any]) -> Any:
    phi, theta = 1.0 + np.exp(anc[0]), np.exp(anc[1])
    p = mu / (theta + phi * mu)
    return theta * p * (1.0 - p) / (1.0 - phi * p) ** 3


def _var_waring(mu: Any, anc: Sequence[Any]) -> Any:
    rhom2, k = np.exp(anc[0]), np.exp(anc[1])
    return mu + mu * (k + 1.0) / rhom2 + mu**2 * (k + rhom2 + 1.0) / (k * rhom2)


def _exp(name: str, pos: int = 0) -> Dict[str, Any]:
    return {name: (pos, np.exp, np.exp)}


DISTS: Dict[str, CountDist] = {
    "poisson": CountDist(
        "poisson",
        "Poisson",
        poisson_log_pmf,
        (),
        lambda a: [[]],
        {},
        lambda mu, anc: mu,
    ),
    "nb2": CountDist(
        "nb2",
        "Negative binomial (NB2)",
        nb2_log_pmf,
        ("lnalpha",),
        lambda a: [[np.log(a)]],
        _exp("alpha"),
        lambda mu, anc: mu * (1.0 + np.exp(anc[0]) * mu),
        varying=0,
        nests_poisson=True,
    ),
    "nb1": CountDist(
        "nb1",
        "Negative binomial (NB1)",
        nb1_log_pmf,
        ("lndelta",),
        lambda a: [[np.log(a)], [np.log(a) + 1.0]],
        _exp("delta"),
        lambda mu, anc: mu * (1.0 + np.exp(anc[0])),
        varying=0,
        nests_poisson=True,
    ),
    "nbp": CountDist(
        "nbp",
        "Negative binomial-P",
        nbp_log_pmf,
        ("P", "lntheta"),
        lambda a: [[2.0, np.log(a)], [1.0, np.log(a)], [1.5, np.log(a)]],
        _exp("theta", 1),
        lambda mu, anc: mu * (1.0 + np.exp(anc[1]) * mu ** (anc[0] - 1.0)),
    ),
    "gpoisson": CountDist(
        "gpoisson",
        "Generalized Poisson",
        gpoisson_log_pmf,
        ("atanhdelta",),
        lambda a: [[0.0], [0.2], [0.5]],
        {"delta": (0, np.tanh, lambda v: 1.0 - np.tanh(v) ** 2)},
        lambda mu, anc: mu / (1.0 - np.tanh(anc[0])) ** 2,
        nests_poisson=True,
        lr_kind="full",
    ),
    "famoye": CountDist(
        "famoye",
        "Generalized negative binomial (Famoye)",
        famoye_log_pmf,
        ("lnphim1", "lntheta"),
        lambda a: [[-2.0, -np.log(a)], [-1.0, 0.5 - np.log(a)], [0.0, 1 - np.log(a)]],
        {
            "phi": (0, lambda v: 1.0 + np.exp(v), np.exp),
            "theta": (1, np.exp, np.exp),
        },
        _var_famoye,
    ),
    "waring": CountDist(
        "waring",
        "Generalized Waring",
        waring_log_pmf,
        ("lnrhom2", "lnk"),
        lambda a: [[1.0, 0.0], [1.0, 1.5], [2.5, -np.log(a)], [0.0, 1.0]],
        {
            "rho": (0, lambda v: 2.0 + np.exp(v), np.exp),
            "k": (1, np.exp, np.exp),
        },
        _var_waring,
    ),
    "pig": CountDist(
        "pig",
        "Poisson-inverse Gaussian",
        pig_log_pmf,
        ("lnalpha",),
        lambda a: [[np.log(a)]],
        _exp("alpha"),
        lambda mu, anc: mu * (1.0 + np.exp(anc[0]) * mu),
        varying=0,
        nests_poisson=True,
    ),
}

_SYNONYMS = {
    "nb": "nb2",
    "nbreg": "nb2",
    "negbin": "nb2",
    "negative_binomial": "nb2",
    "nbinomial": "nb2",
    "nb-1": "nb1",
    "nb-2": "nb2",
    "nb-p": "nbp",
    "nbregp": "nbp",
    "generalized_poisson": "gpoisson",
    "gp": "gpoisson",
    "nbf": "famoye",
    "nbregf": "famoye",
    "nbw": "waring",
    "nbregw": "waring",
    "pigreg": "pig",
}


def resolve_dist(dist: Any, function: str) -> CountDist:
    """The :class:`CountDist` for ``dist=`` (Stata command names accepted)."""
    from ..exceptions import MethodIncompatibility

    key = str(dist).strip().lower().replace(" ", "_")
    key = _SYNONYMS.get(key, key)
    if key not in DISTS:
        raise MethodIncompatibility(
            f"{function}: dist={dist!r} is not one of {list(DISTS)}.",
            recovery_hint="dist='nb2' is the usual negative binomial.",
            diagnostics={"dist": repr(dist), "valid": list(DISTS)},
        )
    return DISTS[key]
