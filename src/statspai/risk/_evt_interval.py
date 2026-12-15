"""Likelihood and delta-method intervals for functions of EVT parameters."""

from __future__ import annotations

from typing import Any, Callable, Literal, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

Interval = Literal["profile", "wald"]


def box_cox(log_v: float, xi: Any) -> Any:
    """``(v**xi - 1) / xi`` from ``log v``, accurate and smooth at ``xi = 0``
    (complex-safe in ``xi``)."""
    if abs(xi) * max(abs(log_v), 1.0) < 1e-5:
        return log_v * (1.0 + 0.5 * xi * log_v * (1.0 + xi * log_v / 3.0))
    return np.expm1(xi * log_v) / xi


def check_interval(interval: Any, method: str, function: str) -> None:
    if interval not in ("profile", "wald"):
        raise MethodIncompatibility(
            f"{function}: interval={interval!r} must be 'profile' or 'wald'.",
            recovery_hint="'profile' inverts the likelihood-ratio test, 'wald' "
            "is symmetric.",
        )
    if interval == "profile" and method != "ml":
        raise MethodIncompatibility(
            f"{function}: method={method!r} maximises no likelihood, so it has "
            "no profile interval.",
            recovery_hint="Use interval='wald' or fit with method='ml'.",
        )


def interval_of(
    loglik: Callable[[Any], Any],
    target: Callable[[Any], Any],
    theta: np.ndarray,
    vcov: np.ndarray,
    conf: float,
    interval: str,
    method: str,
    function: str,
    extra: float = 0.0,
) -> Tuple[float, float]:
    """Profile or Wald interval of ``target`` at the fitted ``theta``."""
    check_interval(interval, method, function)
    if interval == "wald":
        return delta_interval(target, theta, vcov, conf, extra)[:2]
    return likelihood_interval(loglik, target, theta, conf)


def _derivatives(
    f: Callable[[Any], Any], t: np.ndarray, size: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Value, complex-step gradient and its central-difference Jacobian."""
    k = t.size

    def grad(v: np.ndarray) -> np.ndarray:
        out = np.empty(k)
        for j in range(k):
            z = v.astype(complex)
            z[j] += 1e-30j
            out[j] = float(np.imag(f(z))) / 1e-30
        return out

    H = np.empty((k, k))
    for j in range(k):
        h = 1e-5 * size[j]
        e = np.zeros(k)
        e[j] = h
        H[j] = (grad(t + e) - grad(t - e)) / (2.0 * h)
    return float(np.real(f(t))), grad(t), 0.5 * (H + H.T)


def likelihood_interval(
    loglik: Callable[[Any], Any],
    target: Callable[[Any], Any],
    theta: np.ndarray,
    conf: float,
) -> Tuple[float, float]:
    """Profile-likelihood interval of ``target(theta)``.

    Its ends are the extremes of the target over the region where the log
    likelihood is within ``chi2 / 2`` of its maximum, so each end solves
    ``grad target = m grad loglik`` with the log likelihood held at that
    level. The boundary is followed from the maximum outwards in small steps
    by Newton's method. An end that cannot be reached is infinite.
    """
    from scipy.stats import chi2

    theta = np.asarray(theta, dtype=float)
    size = np.maximum(np.abs(theta), 0.1 * np.abs(theta).max())
    top, _, H = _derivatives(loglik, theta, size)
    crit = 0.5 * float(chi2.ppf(conf, 1))
    _, g0, _ = _derivatives(target, theta, size)
    try:
        V = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        return -np.inf, np.inf
    se = float(np.sqrt(max(g0 @ V @ g0, 0.0)))
    if not se > 0:
        return float("nan"), float("nan")
    ends = []
    for side in (-1.0, 1.0):
        ends.append(_follow(loglik, target, theta, size, V, g0, se, top, crit, side))
    return ends[0], ends[1]


def _follow(
    loglik: Callable[[Any], Any],
    target: Callable[[Any], Any],
    theta: np.ndarray,
    size: np.ndarray,
    V: np.ndarray,
    g0: np.ndarray,
    se: float,
    top: float,
    crit: float,
    side: float,
) -> float:
    direction = side * V @ g0 / se  # to the point at distance one
    t = theta + direction * np.sqrt(2.0 * crit) * 0.1
    mult = -side * se / (np.sqrt(2.0 * crit) * 0.1)
    done, step = 0.1, 0.1
    share = done
    prev = (theta.copy(), 0.0)
    good = None
    while True:
        level = top - crit * share**2
        sol = _correct(loglik, target, t, mult, size, level)
        if sol is None:
            step *= 0.5
            if step < 1e-4:
                return float(side * np.inf)
            if good is None:
                share = done = step
                t = theta + direction * np.sqrt(2.0 * crit) * share
                mult = -side * se / (np.sqrt(2.0 * crit) * share)
                continue
            share = good[2] + step
        else:
            prev = (good[0], good[2]) if good is not None else (theta.copy(), 0.0)
            good = (sol[0], sol[1], share)
            if share >= 1.0:
                return float(np.real(target(sol[0])))
            step = min(step * 2.0, 0.34)
            share = min(1.0, share + step)
        # extrapolate along the path
        assert good is not None
        slope = (good[0] - prev[0]) / max(good[2] - prev[1], 1e-12)
        t = good[0] + slope * (share - good[2])
        if not np.isfinite(float(np.real(loglik(t)))):
            t = good[0]
        mult = good[1] * good[2] / share


def _correct(
    loglik: Callable[[Any], Any],
    target: Callable[[Any], Any],
    t: np.ndarray,
    mult: float,
    size: np.ndarray,
    level: float,
) -> Any:
    """Newton's method for the boundary point near ``t``; ``None`` if it
    fails."""
    k = t.size
    for _ in range(40):
        with np.errstate(all="ignore"):
            ll, gl, Hl = _derivatives(loglik, t, size)
            _, gt, Ht = _derivatives(target, t, size)
        if not (np.isfinite(ll) and np.isfinite(gl).all() and np.isfinite(Hl).all()):
            return None
        F = np.append((gt - mult * gl) * size, ll - level)
        J = np.zeros((k + 1, k + 1))
        J[:k, :k] = (Ht - mult * Hl) * size[:, None] * size[None, :]
        J[:k, k] = -gl * size
        J[k, :k] = gl * size
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return None
        move = delta[:k] * size
        a = min(1.0, 0.3 / max(float(np.abs(delta[:k]).max()), 1e-300))
        while a > 1e-6 and not np.isfinite(float(np.real(loglik(t + a * move)))):
            a *= 0.5
        t = t + a * move
        mult = mult + a * float(delta[k])
        if a == 1.0 and float(np.abs(delta[:k]).max()) < 1e-10:
            return t, mult
    return None


def delta_interval(
    target: Callable[[Any], Any],
    theta: np.ndarray,
    vcov: np.ndarray,
    conf: float,
    extra: float = 0.0,
) -> Tuple[float, float, float]:
    """Delta-method ``(lower, upper, se)``; ``extra`` is a variance added for
    quantities estimated apart from ``theta``."""
    from scipy.stats import norm

    theta = np.asarray(theta, dtype=float)
    size = np.maximum(np.abs(theta), 0.1 * np.abs(theta).max())
    value, g, _ = _derivatives(target, theta, size)
    se = float(np.sqrt(g @ np.asarray(vcov) @ g + extra))
    z = float(norm.ppf(0.5 + 0.5 * conf))
    return value - z * se, value + z * se, se
