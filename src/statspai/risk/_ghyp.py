"""Generalised hyperbolic family: density, estimation, tail integrals.

``X = mu + beta W + sqrt(W) Z`` with ``Z`` standard normal and ``W`` a
generalised inverse Gaussian variable gives the density

    c (delta^2 + (x - mu)^2)^((lambda - 1/2) / 2)
      K_(lambda - 1/2)(alpha sqrt(delta^2 + (x - mu)^2)) exp(beta (x - mu))

with ``delta > 0`` and ``alpha > |beta|``. ``lambda = 1`` is the hyperbolic,
``lambda = -1/2`` the normal inverse Gaussian and ``delta = 0`` the variance
gamma law. The derivative of the Bessel function in its order comes from the
integral representation, so that every parameter has an exact score.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility
from ._dists import kinked_hessian
from ._tabulated import TabulatedLaw

#: Parameters of each law, in the order of the vector.
PARAM_NAMES: Dict[str, Tuple[str, ...]] = {
    "ghyp": ("mu", "delta", "alpha", "beta", "lambda"),
    "hyp": ("mu", "delta", "alpha", "beta"),
    "nig": ("mu", "delta", "alpha", "beta"),
    "vg": ("mu", "alpha", "beta", "lambda"),
}
_LAMBDA = {"hyp": 1.0, "nig": -0.5}
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))
_GRID = np.linspace(0.0, 1.0, 100)


def _quadrature(nu: float, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``log K_nu(z) + z`` and its derivative in ``nu`` by the trapezoid rule
    for ``int_0^inf exp(-z cosh t) cosh(nu t) dt``, whose error falls faster
    than exponentially in the number of nodes."""
    order = abs(nu)
    top = np.full(z.shape, 1.0)
    for _ in range(8):  # where the integrand has dropped by exp(-45)
        room = 45.0 + order * top
        top = np.arccosh(1.0 + room / z)
    t = top[:, None] * _GRID
    up = order * t - 2.0 * z[:, None] * np.sinh(0.5 * t) ** 2
    peak = up.max(axis=1, keepdims=True)
    f = 0.5 * np.exp(up - peak)
    f[:, 0] *= 0.5
    mirror = np.exp(-2.0 * order * t)
    total = (f * (1.0 + mirror)).sum(axis=1)
    slope = (f * (1.0 - mirror) * t).sum(axis=1) / total
    level = np.log(total * top / (_GRID.size - 1)) + peak[:, 0]
    return level, slope if nu >= 0 else -slope


def _order_slope(nu: float, z: np.ndarray) -> np.ndarray:
    """``d log K_nu(z) / d nu``: smooth in ``log z``, so long vectors are
    interpolated from Chebyshev points."""
    lo, hi = np.log(z.min()), np.log(z.max())
    nodes = int(40 + 12 * (hi - lo))
    if z.size <= 2 * nodes:
        return _quadrature(nu, z)[1]
    cheb = np.polynomial.chebyshev
    values = _quadrature(
        nu, np.exp(0.5 * (hi + lo) + 0.5 * (hi - lo) * cheb.chebpts1(nodes))
    )[1]
    basis = cheb.chebvander(cheb.chebpts1(nodes), nodes - 1)
    coef = 2.0 / nodes * basis.T @ values
    coef[0] *= 0.5
    at = (2.0 * np.log(z) - hi - lo) / max(hi - lo, 1e-300)
    return np.asarray(cheb.chebval(at, coef))


class _Bessel:
    """Values and derivatives of ``log K`` at the last few arguments; the
    score evaluates the same ones once per parameter."""

    def __init__(self) -> None:
        self.seen: List[Tuple[float, np.ndarray, Dict[str, np.ndarray]]] = []

    def __call__(self, nu: float, z: np.ndarray, part: str) -> np.ndarray:
        for old_nu, old_z, values in self.seen:
            if old_nu == nu and np.array_equal(old_z, z):
                break
        else:
            values = {}
            self.seen = [(nu, z.copy(), values)] + self.seen[:3]
        if part not in values:
            values[part] = self._compute(nu, z, part, values)
        return values[part]

    @staticmethod
    def _compute(
        nu: float, z: np.ndarray, part: str, values: Dict[str, np.ndarray]
    ) -> np.ndarray:
        from scipy.special import kve

        if part == "order":
            return _order_slope(nu, z)
        with np.errstate(all="ignore"):
            k = kve(nu, z)
            ok = np.isfinite(k) & (k > 0)
            if part == "level":
                out: np.ndarray = np.log(np.where(ok, k, 1.0))
                if not ok.all():
                    out[~ok] = _quadrature(nu, z[~ok])[0]
                return out
            below, above = kve(nu - 1.0, z), kve(nu + 1.0, z)
            ratio = (below + above) / k
            bad = ~np.isfinite(ratio)
            if bad.any():  # K_nu(z) ~ z^-|nu| for small z
                ratio[bad] = 2.0 * abs(nu) / z[bad]
        return np.asarray(-0.5 * ratio)


_bessel = _Bessel()


def log_kv(nu: Any, z: Any) -> Any:
    """``log K_nu(z)`` for ``Re z > 0``. Imaginary parts of ``nu`` and ``z``
    are complex steps: they enter to first order."""
    z = np.atleast_1d(np.asarray(z))
    zr, order = np.real(z).astype(float), float(np.real(nu))
    out = _bessel(order, zr, "level") - zr
    step = 0.0
    if np.iscomplexobj(z) and np.any(np.imag(z) != 0):
        step = step + np.imag(z) * (_bessel(order, zr, "argument"))
    if np.iscomplexobj(nu) and np.imag(nu) != 0:
        step = step + np.imag(nu) * _bessel(order, zr, "order")
    return out + 1j * step if np.ndim(step) else out


def logpdf(dist: str, x: np.ndarray, theta: Any) -> Any:
    """Log density at ``theta`` in the order of :data:`PARAM_NAMES`."""
    from scipy.special import loggamma

    x = np.asarray(x, dtype=float)
    if dist == "vg":
        mu, alpha, beta, lam = theta
        kappa2 = alpha**2 - beta**2
        if not np.real(kappa2) > 0 or not np.real(lam) > 0:
            return np.full(x.shape, -np.inf)
        d = x - mu
        a = np.where(np.real(d) < 0, -d, d)
        nu = lam - 0.5
        small = np.real(a * alpha) < 1e-150
        safe = np.where(small, 1e-150 / np.real(alpha), a)
        shape = nu * np.log(safe) + log_kv(nu, alpha * safe)
        return (
            lam * np.log(kappa2)
            - _HALF_LOG_2PI
            - (lam - 1.0) * np.log(2.0)
            - loggamma(lam)
            - nu * np.log(alpha)
            + shape
            + beta * d
        )
    mu, delta, alpha, beta = theta[:4]
    lam = _LAMBDA[dist] if dist in _LAMBDA else theta[4]
    kappa2 = alpha**2 - beta**2
    if not np.real(kappa2) > 0 or not np.real(delta) > 0:
        return np.full(x.shape, -np.inf)
    kappa = np.sqrt(kappa2)
    d = x - mu
    s = np.sqrt(delta**2 + d**2)
    return (
        lam * np.log(kappa / delta)
        - _HALF_LOG_2PI
        - log_kv(lam, delta * kappa)[0]
        + (lam - 0.5) * np.log(s / alpha)
        + log_kv(lam - 0.5, alpha * s)
        + beta * d
    )


def fixed_order(dist: str, params: Mapping[str, float]) -> float:
    """``lambda`` of a fit, given or implied by the name of the law."""
    return float(_LAMBDA[dist] if dist in _LAMBDA else params["lambda"])


def _law(dist: str, theta: np.ndarray) -> TabulatedLaw:
    return _cached_law(dist, tuple(float(v) for v in theta))


@lru_cache(maxsize=32)
def _cached_law(dist: str, theta: Tuple[float, ...]) -> TabulatedLaw:
    mean, var = moments(dist, np.array(theta))[:2]
    centre = theta[0] if dist == "vg" else mean
    return TabulatedLaw(
        lambda v: np.exp(np.real(logpdf(dist, v.ravel(), theta))).reshape(v.shape),
        centre,
        float(np.sqrt(var)),
    )


def moments(dist: str, theta: np.ndarray) -> Tuple[float, float]:
    """Mean and variance."""
    if dist == "vg":
        mu, alpha, beta, lam = (float(v) for v in theta)
        k2 = alpha**2 - beta**2
        ew, vw = 2.0 * lam / k2, 4.0 * lam / k2**2
    else:
        mu, delta, alpha, beta = (float(v) for v in theta[:4])
        lam = _LAMBDA.get(dist, float(theta[-1]))
        kappa = np.sqrt(alpha**2 - beta**2)
        zeta = delta * kappa
        logk = [float(log_kv(lam + j, zeta)[0]) for j in range(3)]
        r1, r2 = np.exp(logk[1] - logk[0]), np.exp(logk[2] - logk[0])
        ew = delta / kappa * r1
        vw = (delta / kappa) ** 2 * (r2 - r1**2)
    return float(mu + beta * ew), float(ew + beta**2 * vw)


def cdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    return _law(dist, theta).cdf(q)


def ppf(dist: str, p: Any, theta: np.ndarray) -> np.ndarray:
    return _law(dist, theta).ppf(p)


def pdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    out = np.exp(np.real(logpdf(dist, q.reshape(-1), theta)))
    return np.asarray(np.asarray(out).reshape(q.shape))


def tail_mean(dist: str, alpha: float, theta: np.ndarray) -> float:
    law = _law(dist, theta)
    return law.partial_mean(float(law.ppf(alpha)), alpha > 0.5)


def shape_triangle(dist: str, theta: np.ndarray) -> Tuple[float, float]:
    """``(chi, xi)``: asymmetry and steepness, free of location and scale."""
    if dist == "vg":
        raise MethodIncompatibility(
            "shape_triangle: the variance gamma law has delta = 0 and lies on "
            "the top edge of the triangle (xi = 1) whatever its parameters.",
            recovery_hint="Fit dist='ghyp', 'hyp' or 'nig'.",
        )
    _, delta, alpha, beta = (float(v) for v in theta[:4])
    xi = (1.0 + delta * np.sqrt(alpha**2 - beta**2)) ** -0.5
    return float(xi * beta / alpha), float(xi)


def rvs(dist: str, size: int, theta: np.ndarray, rng: np.random.Generator) -> Any:
    """Draws by the normal mean-variance mixture."""
    if dist == "vg":
        mu, alpha, beta, lam = (float(v) for v in theta)
        w = rng.gamma(lam, 2.0 / (alpha**2 - beta**2), size)
    else:
        from scipy.stats import geninvgauss

        mu, delta, alpha, beta = (float(v) for v in theta[:4])
        lam = _LAMBDA.get(dist, float(theta[-1]))
        kappa = np.sqrt(alpha**2 - beta**2)
        w = geninvgauss.rvs(
            lam, delta * kappa, scale=delta / kappa, size=size, random_state=rng
        )
    return mu + beta * w + np.sqrt(w) * rng.standard_normal(size)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def _natural(dist: str, u: Any) -> List[Any]:
    """Unconstrained ``(mu, log zeta, beta, log delta[, lambda])`` (``vg``:
    ``(mu, log kappa, beta, log(lambda - 1/2))``) to natural parameters."""
    if dist == "vg":
        kappa = np.exp(u[1])
        return [u[0], np.sqrt(kappa**2 + u[2] ** 2), u[2], 0.5 + np.exp(u[3])]
    delta = np.exp(u[3])
    kappa = np.exp(u[1]) / delta
    out = [u[0], delta, np.sqrt(kappa**2 + u[2] ** 2), u[2]]
    if dist == "ghyp":
        out.append(u[4])
    return out


def _starts(dist: str, y: np.ndarray, held: Mapping[str, float]) -> List[List[float]]:
    """Unconstrained starts for standardised data."""
    skew = float(np.mean(y**3))
    kurt = max(float(np.mean(y**4)) - 3.0, 0.05)
    out = []
    if dist == "vg":
        for lam in {1.0, float(np.clip(3.0 / kurt, 0.8, 20.0))}:
            kappa = np.sqrt(2.0 * lam)
            beta = float(np.clip(skew * lam / 3.0, -0.5, 0.5)) * kappa
            out.append(
                [-beta * 2.0 * lam / kappa**2, np.log(kappa), beta, np.log(lam - 0.5)]
            )
        return out
    lams = [_LAMBDA[dist]] if dist in _LAMBDA else [-0.5, 1.0, -2.0, 2.0]
    if "lambda" in held:
        lams = [held["lambda"]]
    for lam in lams:
        for zeta in {float(np.clip(3.0 / kurt, 0.2, 30.0)), 1.0}:
            lk = [float(log_kv(lam + j, zeta)[0]) for j in range(2)]
            r1 = np.exp(lk[1] - lk[0])
            delta = np.sqrt(zeta / r1)  # unit variance when beta = 0
            beta = float(np.clip(skew / 3.0, -0.3, 0.3)) * zeta / delta
            row = [-beta, np.log(zeta), beta, np.log(delta)]
            out.append(row + [lam] if dist == "ghyp" else row)
    return out


def _pilot(
    y: np.ndarray, starts: List[List[float]], fixed: Mapping[int, float]
) -> List[float]:
    """The best start after a coarse search with ``lambda`` held; that needs
    no derivative in the order of the Bessel function."""
    from scipy.optimize import minimize

    free = [j for j in range(4) if j not in fixed]
    best: Any = (np.inf, starts[0])
    for start in starts:
        u = list(start)
        for j, v in fixed.items():
            u[j] = v

        def nll(v: np.ndarray, u: List[float] = u) -> Tuple[float, np.ndarray]:
            vec: List[Any] = list(u)
            for j, val in zip(free, v):
                vec[j] = val
            grad = np.empty(len(free))
            for i, j in enumerate(free):
                step = list(vec)
                step[j] = complex(vec[j], 1e-30)
                val = logpdf("ghyp", y, _natural("ghyp", step))
                grad[i] = -float(np.sum(np.imag(val))) / 1e-30
            value = -float(np.sum(np.real(logpdf("ghyp", y, _natural("ghyp", vec)))))
            if not np.isfinite(value) or not np.isfinite(grad).all():
                return 1e300, np.zeros(len(free))
            return value, grad

        with np.errstate(all="ignore"):
            res = minimize(
                nll,
                [u[j] for j in free],
                jac=True,
                method="BFGS",
                options={"gtol": 1e-2 * y.size**0.5, "maxiter": 60},
            )
        if res.fun < best[0]:
            for j, v in zip(free, res.x):
                u[j] = float(v)
            best = (float(res.fun), u)
    return list(best[1])


def estimate(
    dist: str,
    data: np.ndarray,
    centre: float,
    scale: float,
    held: Mapping[str, float],
    method: str = "ml",
) -> Tuple[np.ndarray, np.ndarray, bool, Optional[str]]:
    """ML in standardised units; ``held`` fixes ``mu``, ``beta`` or
    ``lambda`` (``lambda`` of ``ghyp`` and ``vg``)."""
    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
    )

    if method != "ml":
        raise MethodIncompatibility(
            f"fit_distribution: method={method!r} is not available for "
            f"dist={dist!r}.",
            recovery_hint="Use method='ml'; 'lmom' is for 'gld' and 'gld_rs'.",
        )
    names = PARAM_NAMES[dist]
    y = (data - centre) / scale
    slots = {"mu": 0, "beta": 2, "lambda": 3 if dist == "vg" else 4}
    fixed: Dict[int, float] = {}
    for key, value in held.items():
        if key not in slots or key not in names:
            allowed = [k for k in slots if k in names]
            raise MethodIncompatibility(
                f"fit_distribution: dist={dist!r} can hold {allowed} fixed, not "
                f"{key!r}.",
                recovery_hint="E.g. fixed={'beta': 0} for a symmetric law.",
            )
        value = float(value)
        if key == "mu":
            value = (value - centre) / scale
        elif key == "beta":
            value = value * scale
        elif dist == "vg":
            if not value > 0.5:
                raise MethodIncompatibility(
                    f"fit_distribution: dist='vg' needs lambda > 1/2, got {value}.",
                    recovery_hint="At lambda <= 1/2 the density is infinite at "
                    "mu and the likelihood has no maximum.",
                )
            value = np.log(value - 0.5)
        fixed[slots[key]] = value
    size = len(names)
    free = [j for j in range(size) if j not in fixed]

    def full(v: Any) -> Any:
        u: List[Any] = [None] * size
        for j, val in fixed.items():
            u[j] = val
        for j, val in zip(free, v):
            u[j] = val
        return u

    def obs(v: Any) -> Any:
        return logpdf(dist, y, _natural(dist, full(v)))

    best: Any = None
    starts = _starts(dist, y, held)
    if dist == "ghyp" and "lambda" not in held:
        starts = [_pilot(y, starts, fixed)]
    for u0 in starts:
        with np.errstate(all="ignore"):
            v, _s, _h, conv, _g, _it = ml_fit(obs, np.asarray(u0, float)[free])
            ll = float(np.sum(np.real(obs(v))))
        if np.isfinite(ll) and (
            best is None
            or ll > best[1] + 1e-9
            or (conv and not best[2])
            and ll > best[1] - 1e-6
        ):
            best = (v, ll, conv)
    if best is None:
        raise MethodIncompatibility(
            f"fit_distribution: no starting value gave a finite likelihood for "
            f"dist={dist!r}.",
            recovery_hint="Check the data for extreme outliers or ties.",
        )
    u = full(best[0])
    nat = [float(np.real(v)) for v in _natural(dist, u)]
    power = {"mu": 1.0, "delta": 1.0, "alpha": -1.0, "beta": -1.0, "lambda": 0.0}
    theta = np.array([v * scale ** power[k] for v, k in zip(nat, names)])
    theta[0] += centre
    keep = [j for j, k in enumerate(names) if k not in held]

    def natural(t: Any) -> Any:
        vec: List[Any] = [float(v) for v in theta]
        for j, val in zip(keep, t):
            vec[j] = val
        return logpdf(dist, data, vec)

    with np.errstate(all="ignore"):
        _scores, H = ml_scores_hessian(natural, theta[keep])
        if dist == "vg" and "mu" not in held:
            H = kinked_hessian(dist, natural, data, theta[keep], H)
    sub = inverse_information(H)
    vcov = np.zeros((size, size))
    vcov[np.ix_(keep, keep)] = sub
    note = _boundary(dist, nat)
    return theta, vcov, bool(best[2]) and note is None, note


def _boundary(dist: str, nat: List[float]) -> Optional[str]:
    """Which limiting law the likelihood is running towards, if any."""
    if dist == "vg":
        alpha, beta, lam = nat[1], nat[2], nat[3]
        if lam < 0.5 + 1e-4:
            return "lambda is at its lower limit 1/2, where the density has a pole"
        kappa = np.sqrt(alpha**2 - beta**2)
        return "the normal distribution" if kappa > 60.0 else None
    delta, alpha, beta = nat[1], nat[2], nat[3]
    kappa = np.sqrt(max(alpha**2 - beta**2, 0.0))
    lam = nat[4] if dist == "ghyp" else _LAMBDA[dist]
    if delta * kappa > 400.0 or abs(lam) > 100.0:
        return "the normal distribution"
    if delta * kappa < 1e-4:
        if lam < 0:
            return "a (skewed) Student t distribution (alpha = |beta|)"
        return "a variance gamma distribution (delta = 0)"
    return None
