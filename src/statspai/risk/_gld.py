"""Generalised lambda distribution, in two parametrisations.

Both are defined by their quantile function. ``"gld"`` (Freimer, Kollia,
Mudholkar and Lin, "FMKL")::

    Q(p) = l1 + ((p^l3 - 1) / l3 - ((1 - p)^l4 - 1) / l4) / l2,   l2 > 0

``"gld_rs"`` (Ramberg and Schmeiser)::

    Q(p) = l1 + (p^l3 - (1 - p)^l4) / l2

``l3`` governs the lower and ``l4`` the upper tail: negative values give a
Pareto tail with index ``-1 / l``, positive ones a finite end point.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from ..exceptions import IdentificationFailure, MethodIncompatibility

PARAM_NAMES = {
    "gld": ("lambda1", "lambda2", "lambda3", "lambda4"),
    "gld_rs": ("lambda1", "lambda2", "lambda3", "lambda4"),
}


def _power(logp: Any, a: Any) -> Any:
    """``(p^a - 1) / a`` from ``log p`` for an array (complex-safe)."""
    if np.abs(a) < 1e-9:
        return logp * (1.0 + 0.5 * a * logp)
    return np.expm1(a * logp) / a


def quantile(dist: str, logit: Any, theta: Any) -> Tuple[Any, Any, Any]:
    """``Q``, ``log dQ/dp`` and ``log p(1 - p)`` at ``p = 1 / (1 +
    exp(-logit))``."""
    l1, l2, l3, l4 = theta
    logp, logq = -np.log1p(np.exp(-logit)), -np.log1p(np.exp(logit))
    if dist == "gld":
        value = l1 + (_power(logp, l3) - _power(logq, l4)) / l2
        slope = (np.exp((l3 - 1.0) * logp) + np.exp((l4 - 1.0) * logq)) / l2
    else:
        value = l1 + (np.exp(l3 * logp) - np.exp(l4 * logq)) / l2
        slope = (l3 * np.exp((l3 - 1.0) * logp) + l4 * np.exp((l4 - 1.0) * logq)) / l2
    return value, np.log(slope), logp + logq


_LADDER = np.concatenate(
    [
        -np.geomspace(700.0, 20.0, 40)[:-1],
        np.linspace(-20.0, 20.0, 401),
        np.geomspace(20.0, 700.0, 40)[1:],
    ]
)


def solve_logit(dist: str, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The logit of ``F(x)``; infinite outside the support. Newton's method
    inside a bracket read off a table of the quantile function."""
    x = np.asarray(x, dtype=float)
    flat = x.reshape(-1)
    with np.errstate(all="ignore"):
        table = quantile(dist, _LADDER, theta)[0]
        k = np.clip(np.searchsorted(table, flat), 1, _LADDER.size - 1)
        lo, hi = _LADDER[k - 1], _LADDER[k]
        share = (flat - table[k - 1]) / (table[k] - table[k - 1])
        z = lo + np.clip(np.nan_to_num(share, nan=0.5), 0.0, 1.0) * (hi - lo)
        for _ in range(100):
            value, logslope, logpq = quantile(dist, z, theta)
            gap = value - flat
            high = gap > 0
            hi, lo = np.where(high, z, hi), np.where(high, lo, z)
            new = z - gap * np.exp(-logslope - logpq)
            bad = ~((new >= lo) & (new <= hi))
            new = np.where(bad, 0.5 * (lo + hi), new)
            done = np.abs(new - z) <= 1e-13 * np.maximum(np.abs(z), 1.0)
            z = new
            if done.all():
                break
    z = np.where(flat < table[0], -np.inf, z)
    return np.where(flat > table[-1], np.inf, z).reshape(x.shape)


class _LastSolution:
    """The score evaluates the same real parameters once per component."""

    def __init__(self) -> None:
        self.key: Any = None
        self.z: Any = None

    def __call__(self, dist: str, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        old = self.key
        if (
            old is None
            or old[0] != dist
            or not np.array_equal(old[2], theta)
            or not np.array_equal(old[1], x)
        ):
            self.z = solve_logit(dist, x, theta)
            self.key = (dist, np.array(x, copy=True), theta.copy())
        return np.asarray(self.z)


_last_solution = _LastSolution()


def logpdf(dist: str, x: np.ndarray, theta: Any) -> Any:
    """Log density; a complex step in ``theta`` passes through the implicit
    equation ``Q(p) = x`` by one Newton step."""
    real = np.real(np.asarray(theta, dtype=complex)).astype(float)
    z = _last_solution(dist, np.asarray(x, dtype=float), real)
    inside = np.isfinite(z)
    safe = np.where(inside, z, 0.0)
    vec = np.asarray(theta)
    with np.errstate(all="ignore"):
        if np.iscomplexobj(vec):
            value, logslope, logpq = quantile(dist, safe, vec)
            safe = safe - 1j * np.imag(value) * np.exp(
                -np.real(logslope) - np.real(logpq)
            )
        out = -quantile(dist, safe, vec)[1]
    return np.where(inside, out, -np.inf)


def pdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.asarray(np.exp(logpdf(dist, q, np.asarray(theta, dtype=float))))


def cdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    z = solve_logit(dist, np.asarray(q, dtype=float), np.asarray(theta, dtype=float))
    with np.errstate(over="ignore"):
        return np.asarray(1.0 / (1.0 + np.exp(-z)))


def ppf(dist: str, p: Any, theta: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    with np.errstate(all="ignore"):
        logit = np.log(p) - np.log1p(-p)
        # finite stand-ins for the end points of the support
        out = quantile(dist, np.clip(logit, -1e6, 1e6), theta)[0]
    if dist == "gld" or theta[2] < 0:
        out = np.where((p == 0) & (theta[2] <= 0), -np.inf, out)
        out = np.where((p == 1) & (theta[3] <= 0), np.inf, out)
    return np.asarray(np.where(np.isnan(p), np.nan, out))


def tail_mean(dist: str, alpha: float, theta: np.ndarray) -> float:
    """Mean beyond the ``alpha`` quantile, in closed form."""
    l1, l2, l3, l4 = (float(v) for v in theta)
    if alpha > 0.5:  # mirror image: -X has the two tails exchanged
        return -tail_mean(dist, 1.0 - alpha, np.array([-l1, l2, l4, l3]))
    a = alpha
    if l3 <= -1.0:
        return float("-inf")
    low = a**l3 / (l3 + 1.0)  # mean of p^l3 over (0, a)
    logq = float(np.log1p(-a))
    # mean of (1 - p)^l4 over (0, a)
    high = -np.expm1((l4 + 1.0) * logq) / ((l4 + 1.0) * a) if l4 != -1 else -logq / a
    if dist == "gld_rs":
        return float(l1 + (low - high) / l2)

    def centred(value: float, power: float, log_mean: float) -> float:
        return (value - 1.0) / power if abs(power) > 1e-7 else log_mean

    first = centred(low, l3, np.log(a) - 1.0)
    second = centred(high, l4, -((1.0 - a) * logq + a) / a)
    return float(l1 + (first - second) / l2)


def moments(dist: str, theta: np.ndarray) -> Tuple[float, float]:
    """Mean and variance (infinite or NaN where they do not exist)."""
    from scipy.special import beta as beta_fn

    l1, l2, l3, l4 = (float(v) for v in theta)
    if min(l3, l4) <= -1.0:
        return float("nan"), float("nan")
    l3 = l3 if abs(l3) > 1e-7 else 1e-7
    l4 = l4 if abs(l4) > 1e-7 else 1e-7
    c3, c4 = (1.0 / l3, 1.0 / l4) if dist == "gld" else (1.0, 1.0)
    shift = l1 - ((c3 - c4) / l2 if dist == "gld" else 0.0)
    m = c3 / (1.0 + l3) - c4 / (1.0 + l4)
    if min(l3, l4) <= -0.5:
        return float(shift + m / l2), float("inf")
    sq = (
        c3**2 / (1.0 + 2.0 * l3)
        + c4**2 / (1.0 + 2.0 * l4)
        - 2.0 * c3 * c4 * float(beta_fn(1.0 + l3, 1.0 + l4))
    )
    return float(shift + m / l2), float((sq - m**2) / l2**2)


# ---------------------------------------------------------------------------
# L-moments
# ---------------------------------------------------------------------------


def _power_lmoments(a: float) -> np.ndarray:
    """L-moments 1 to 4 of ``p^a`` for uniform ``p`` (``a > -1``)."""
    d1, d2, d3, d4 = a + 1.0, a + 2.0, a + 3.0, a + 4.0
    return np.array(
        [
            1.0 / d1,
            a / (d1 * d2),
            a * (a - 1.0) / (d1 * d2 * d3),
            a * (a - 1.0) * (a - 2.0) / (d1 * d2 * d3 * d4),
        ]
    )


_MIRROR = np.array([1.0, -1.0, 1.0, -1.0])


def _raw_lmoments(dist: str, l3: float, l4: float) -> np.ndarray:
    """L-moments with ``l1 = 0`` and ``l2 = 1``."""
    low, high = _power_lmoments(l3), _power_lmoments(l4) * _MIRROR
    if dist == "gld_rs":
        return np.asarray(low - high)
    out: np.ndarray = np.empty(4)
    for part, a, sign in ((low, l3, 1.0), (high, l4, -1.0)):
        b = a if abs(a) > 1e-9 else 1e-9
        val = (
            part / b
            if abs(a) > 1e-9
            else (_power_lmoments(b) * (1.0 if sign > 0 else _MIRROR) / b)
        )
        val = val.copy()
        # (p^a - 1) / a has first L-moment -1 / (1 + a)
        val[0] = -1.0 / (1.0 + a)
        out = out + sign * val if sign < 0 else sign * val
    return out


def lmoments_of(dist: str, theta: np.ndarray) -> np.ndarray:
    """``(l1, l2, t3, t4)`` of the distribution."""
    raw = _raw_lmoments(dist, float(theta[2]), float(theta[3])) / float(theta[1])
    return np.array([theta[0] + raw[0], raw[1], raw[2] / raw[1], raw[3] / raw[1]])


def _from_lmoments(
    dist: str, lam: np.ndarray, start: Tuple[float, float]
) -> Optional[np.ndarray]:
    from scipy.optimize import root

    def gap(v: np.ndarray) -> np.ndarray:
        if min(v) <= -0.999:
            return np.array([10.0, 10.0])
        raw = _raw_lmoments(dist, float(v[0]), float(v[1]))
        if raw[1] == 0:
            return np.array([10.0, 10.0])
        return np.array([raw[2] / raw[1] - lam[2], raw[3] / raw[1] - lam[3]])

    with np.errstate(all="ignore"):
        sol = root(gap, np.asarray(start, dtype=float), tol=1e-14)
    if not np.all(np.abs(gap(sol.x)) < 1e-10) or max(sol.x) > 60:
        return None
    raw = _raw_lmoments(dist, float(sol.x[0]), float(sol.x[1]))
    l2 = raw[1] / lam[1]
    theta = np.array([lam[0] - raw[0] / l2, l2, sol.x[0], sol.x[1]])
    if not valid(dist, theta):
        return None
    return theta


def valid(dist: str, theta: np.ndarray) -> bool:
    """Whether the quantile function increases on (0, 1)."""
    l2, l3, l4 = (float(v) for v in theta[1:])
    if dist == "gld":
        return l2 > 0
    z = np.linspace(-40.0, 40.0, 401)
    logp, logq = -np.log1p(np.exp(-z)), -np.log1p(np.exp(z))
    with np.errstate(all="ignore"):
        slope = (l3 * np.exp((l3 - 1) * logp) + l4 * np.exp((l4 - 1) * logq)) / l2
    return bool(np.all(slope > 0))


def fit_lmom(dist: str, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Match the first four sample L-moments. Several parameter values may
    share them; the one with the smallest Kolmogorov-Smirnov distance to the
    sample is returned."""
    from .lmoments import l_moments

    lam, infl = l_moments(data, 4)
    ratios = np.array([lam[0], lam[1], lam[2] / lam[1], lam[3] / lam[1]])
    grid = (-0.6, -0.2, -0.05, 0.1, 0.5, 1.5, 3.0, 6.0, 15.0)
    found: List[np.ndarray] = []
    for a in grid:
        for b in grid:
            theta = _from_lmoments(dist, ratios, (a, b))
            if theta is not None and not any(
                np.allclose(theta, old, rtol=1e-6, atol=1e-8) for old in found
            ):
                found.append(theta)
    if not found:
        raise IdentificationFailure(
            f"fit_distribution: no dist={dist!r} distribution has the sample's "
            f"L-moment ratios (t3={ratios[2]:.4g}, t4={ratios[3]:.4g}).",
            recovery_hint="Use method='ml', or the other parametrisation "
            "('gld' / 'gld_rs').",
            diagnostics={"t3": float(ratios[2]), "t4": float(ratios[3])},
        )
    x = np.sort(data)
    n = x.size

    def distance(theta: np.ndarray) -> float:
        f = cdf(dist, x, theta)
        steps = np.arange(n)
        return float(max(np.max(f - steps / n), np.max((steps + 1.0) / n - f)))

    theta = min(found, key=distance)
    return theta, _lmom_vcov(dist, theta, lam, infl)


def _lmom_vcov(
    dist: str, theta: np.ndarray, lam: np.ndarray, infl: np.ndarray
) -> np.ndarray:
    """Delta method from the influence values of the L-moments; they need a
    finite variance."""
    n = infl.shape[0]
    if min(theta[2], theta[3]) <= -0.5:
        return np.full((4, 4), np.nan)
    J = np.empty((4, 4))  # d (l1, l2, t3, t4) / d theta
    for j in range(4):
        h = 1e-6 * max(abs(theta[j]), 1e-2)
        e = np.zeros(4)
        e[j] = h
        J[:, j] = (lmoments_of(dist, theta + e) - lmoments_of(dist, theta - e)) / (
            2.0 * h
        )
    ratio = infl.copy()
    for j in (2, 3):
        ratio[:, j] = (infl[:, j] - infl[:, 1] * lam[j] / lam[1]) / lam[1]
    W = np.linalg.solve(J, ratio.T).T
    return np.asarray(W.T @ W / (n - 1) / n)


# ---------------------------------------------------------------------------
# Maximum likelihood
# ---------------------------------------------------------------------------


def fit_ml(
    dist: str, data: np.ndarray, centre: float, scale: float
) -> Tuple[np.ndarray, np.ndarray, bool, Optional[str]]:
    """Maximise the likelihood from several shapes, in standardised units."""
    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
    )

    y = (data - centre) / scale
    if dist == "gld":
        regions = [(1.0, [(-0.1, -0.1), (0.13, 0.13), (0.4, 0.05), (0.05, 0.4)])]
    else:  # the likelihood is maximised within each valid sign pattern
        regions = [
            (-1.0, [(-0.1, -0.1)]),
            (1.0, [(0.13, 0.13)]),
        ]
        try:  # the L-moment solution is close to the maximum
            near = fit_lmom(dist, y)[0]
            if near[2] * near[3] > 0:
                regions[int(near[2] > 0)][1].insert(0, (near[2], near[3]))
        except IdentificationFailure:
            pass
    best: Any = None
    for sign, shapes in regions:

        def natural_of(u: Any, sign: float = sign) -> List[Any]:
            if dist == "gld":
                return [u[0], np.exp(u[1]), u[2], u[3]]
            return [u[0]] + [sign * np.exp(v) for v in u[1:]]

        def obs(u: Any) -> Any:
            return logpdf(dist, y, np.asarray(natural_of(u)))

        for a, b in shapes:
            raw = _raw_lmoments(dist, a, b)
            l2 = raw[1] * np.sqrt(np.pi)  # L-scale of a standard normal
            l2 = abs(l2)
            loc = -raw[0] / (l2 if dist == "gld" else sign * l2)
            if dist == "gld":
                u0 = [loc, np.log(l2), a, b]
            else:
                u0 = [loc, np.log(l2), np.log(abs(a)), np.log(abs(b))]
            start = np.asarray(u0, dtype=float)
            start = _widen(obs, start)
            with np.errstate(all="ignore"):
                u, _s, _h, conv, _g, _it = ml_fit(obs, start, maxiter=80)
                ll = float(np.sum(np.real(obs(u))))
            if np.isfinite(ll) and (
                best is None
                or (conv and not best[2])
                or (conv == best[2] and ll > best[1])
            ):
                nat = np.array([float(np.real(v)) for v in natural_of(u)])
                best = (nat, ll, conv)
    if best is None:
        raise MethodIncompatibility(
            f"fit_distribution: no starting value gave a finite likelihood for "
            f"dist={dist!r}.",
            recovery_hint="Use method='lmom'.",
        )
    nat, _ll, conv = best
    theta = np.array([centre + scale * nat[0], nat[1] / scale, nat[2], nat[3]])

    def natural(t: Any) -> Any:
        return logpdf(dist, data, np.asarray(t))

    with np.errstate(all="ignore"):
        _scores, H = ml_scores_hessian(natural, theta)
    note = None
    if max(theta[2], theta[3]) >= 0.5:
        note = None if conv else "a density with a pole at an end of its support"
    return theta, inverse_information(H), bool(conv), note


def _widen(obs: Any, start: np.ndarray) -> np.ndarray:
    """Enlarge the scale until every observation is inside the support."""
    u = start.copy()
    for _ in range(60):
        with np.errstate(all="ignore"):
            if np.isfinite(np.sum(np.real(obs(u)))):
                return np.asarray(u)
        u[1] -= 0.1
    return np.asarray(u)


def estimate(
    dist: str,
    data: np.ndarray,
    centre: float,
    scale: float,
    held: Mapping[str, float],
    method: str,
) -> Tuple[np.ndarray, np.ndarray, bool, Optional[str]]:
    if held:
        raise MethodIncompatibility(
            f"fit_distribution: fixed= is not available for dist={dist!r}.",
            recovery_hint="Fit all four parameters.",
        )
    if method == "lmom":
        theta, vcov = fit_lmom(dist, data)
        return theta, vcov, True, None
    return fit_ml(dist, data, centre, scale)
