"""Log densities and log survivor functions of the parametric survival
families, shared by :func:`sp.survreg` (generalized gamma),
:func:`sp.stintreg` and :func:`sp.mestreg`.

Every function takes the duration ``t``, a linear predictor ``eta`` and
the ancillary parameters on their unrestricted scale, and returns
``(log f(t), log S(t))``. All of them accept a parameter with an
infinitesimal imaginary part, so the complex-step scores of
``regression/_optim_helpers.py`` apply.

========== ====== =============================== ==================
family     metric ancillary                       linear predictor
========== ====== =============================== ==================
exponential aft   --                              ``E log T`` shift
weibull    aft    ``log(sigma)``                  ``log T`` location
lognormal  aft    ``log(sigma)``                  ``log T`` location
loglogistic aft   ``log(sigma)``                  ``log T`` location
ggamma     aft    ``log(sigma)``, ``kappa``       ``log T`` location
gamma      aft    ``log(s)``, shape ``1 / s^2``   ``log E(T)``
exponential ph    --                              ``log h(t)``
weibull    ph     ``ln_p``                        ``log`` hazard scale
gompertz   ph     ``gamma``                       ``log h(0)``
========== ====== =============================== ==================

The generalized gamma is in the parametrisation of Stata's
``streg, distribution(ggamma)`` (Prentice's): with ``w = (log t - eta) /
sigma``, ``a = kappa^-2`` and ``u = a exp(kappa w)``, ``S(t)`` is
``Q(a, u)`` for ``kappa > 0``, ``P(a, u)`` for ``kappa < 0`` and
``1 - Phi(w)`` at ``kappa = 0``. ``kappa = 1`` is the Weibull, ``kappa =
sigma`` the gamma and ``kappa = 0`` the lognormal model.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy import special

AFT_FAMILIES = (
    "exponential",
    "weibull",
    "lognormal",
    "loglogistic",
    "ggamma",
    "gamma",
)
PH_FAMILIES = ("exponential", "weibull", "gompertz")
_ALIASES = {
    "exp": "exponential",
    "lnormal": "lognormal",
    "lognorm": "lognormal",
    "log-normal": "lognormal",
    "llogistic": "loglogistic",
    "llogis": "loglogistic",
    "log-logistic": "loglogistic",
    "gengamma": "ggamma",
    "gen-gamma": "ggamma",
    "generalized_gamma": "ggamma",
    "generalized gamma": "ggamma",
}
_LOG_2PI = float(np.log(2.0 * np.pi))


def canonical_dist(dist: str) -> str:
    """Lower-case distribution name with the Stata / R spellings mapped."""
    key = str(dist).lower().strip()
    return _ALIASES.get(key, key)


def n_ancillary(family: str) -> int:
    """Number of ancillary parameters of the family."""
    return {"exponential": 0, "ggamma": 2}.get(family, 1)


def ancillary_names(family: str, metric: str) -> Tuple[str, ...]:
    """Labels of the ancillary parameters, as :func:`sp.survreg` uses them."""
    if family == "exponential":
        return ()
    if family == "gompertz":
        return ("gamma",)
    if family == "weibull" and metric == "ph":
        return ("ln_p",)
    if family == "ggamma":
        return ("log(sigma)", "kappa")
    if family == "gamma":
        return ("log(s)",)
    return ("log(sigma)",)


# ---------------------------------------------------------------------------
# Generalized gamma
# ---------------------------------------------------------------------------


def _phi2(u: np.ndarray) -> np.ndarray:
    """``(e^u - 1 - u) / u^2``, smooth at zero."""
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 0.05
    us = np.where(small, u, 0.0)
    series = 0.5 + us * (
        1 / 6
        + us * (1 / 24 + us * (1 / 120 + us * (1 / 720 + us * (1 / 5040 + us / 40320))))
    )
    ub = np.where(small, 1.0, u)
    with np.errstate(over="ignore"):
        # the order of the divisions keeps e^u / u^2 finite up to u = 709
        closed = np.expm1(ub) / ub / ub - 1.0 / ub
    return np.where(small, series, closed)


def _dphi2(u: np.ndarray) -> np.ndarray:
    """Derivative of :func:`_phi2`."""
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 0.2
    us = np.where(small, u, 0.0)
    # sum_k k u^(k-1) / (k + 2)!
    series = np.zeros_like(us)
    for k in range(9, 0, -1):
        series = series * us + k / special.factorial(k + 2)
    ub = np.where(small, 1.0, u)
    with np.errstate(over="ignore"):
        closed = np.exp(ub) / ub / ub * ((ub - 2.0) / ub) + (ub + 2.0) / ub / ub / ub
    return np.where(small, series, closed)


def _stirling_error(a: np.ndarray) -> np.ndarray:
    """``lnG(a) - [(a - 1/2) ln a - a + ln(2 pi) / 2]``."""
    a = np.asarray(a, dtype=float)
    big = a > 16.0
    ab = np.where(big, a, 16.0)
    r = 1.0 / (ab * ab)
    series = (1 / 12 - r * (1 / 360 - r * (1 / 1260 - r * (1 / 1680 - r / 1188)))) / ab
    direct = special.gammaln(a) - ((a - 0.5) * np.log(a) - a + 0.5 * _LOG_2PI)
    return np.where(big, series, direct)


def _dstirling_error(a: np.ndarray) -> np.ndarray:
    """Derivative of :func:`_stirling_error`: ``psi(a) - ln a + 1/(2a)``."""
    a = np.asarray(a, dtype=float)
    big = a > 16.0
    ab = np.where(big, a, 16.0)
    r = 1.0 / (ab * ab)
    series = -r * (
        1 / 12 - r * (1 / 120 - r * (1 / 252 - r * (1 / 240 - r * (1 / 132))))
    )
    direct = special.digamma(a) - np.log(a) + 0.5 / a
    return np.where(big, series, direct)


def _ggamma_logpdf(w: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Log density of ``w = (log T - eta) / sigma``."""
    with np.errstate(over="ignore"):
        out = -0.5 * _LOG_2PI - w * w * _phi2(kappa * w)
    nz = kappa != 0.0
    a = 1.0 / np.where(nz, kappa, 1.0) ** 2
    return np.asarray(out - np.where(nz, _stirling_error(a), 0.0))


def _ggamma_dlogpdf_dkappa(w: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    nz = np.abs(kappa) > 1e-4
    k = np.where(nz, kappa, 1.0)
    # 2 delta'(a) / kappa^3 -> -kappa / 6 + O(kappa^5)
    stir = np.where(nz, 2.0 * _dstirling_error(1.0 / k**2) / k**3, -kappa / 6.0)
    with np.errstate(over="ignore"):
        return np.asarray(-(w**3) * _dphi2(kappa * w) + stir)


def _log_of_pair(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``log p`` for ``p + q = 1``, from whichever of the two is small."""
    with np.errstate(divide="ignore"):
        return np.asarray(np.where(p > 0.5, np.log1p(-np.minimum(q, 0.5)), np.log(p)))


def _log_gammaincc(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``log Q(a, x)``, accurate where ``Q`` is near one and where it
    underflows."""
    out = _log_of_pair(special.gammaincc(a, x), special.gammainc(a, x))
    far = out < -600.0
    if np.any(far):
        af, xf = a[far], x[far]
        with np.errstate(over="ignore", invalid="ignore"):
            # continued fraction of Gamma(a, x), modified Lentz
            b = xf + 1.0 - af
            c = np.full_like(b, 1e300)
            d = 1.0 / b
            h = d.copy()
            for i in range(1, 400):
                an = -i * (i - af)
                b = b + 2.0
                d = 1.0 / (an * d + b)
                c = b + an / c
                delta = d * c
                h = h * delta
                if np.nanmax(np.abs(delta - 1.0)) < 1e-15:
                    break
            lead = af * np.log(xf) - xf - special.gammaln(af)
            out[far] = np.where(np.isfinite(xf), lead + np.log(h), -np.inf)
    return np.asarray(out)


def _log_gammainc(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``log P(a, x)``, accurate at both ends like :func:`_log_gammaincc`."""
    out = _log_of_pair(special.gammainc(a, x), special.gammaincc(a, x))
    far = out < -600.0
    if np.any(far):
        af, xf = a[far], np.maximum(x[far], 1e-320)
        series = np.ones_like(af)
        term = np.ones_like(af)
        for i in range(1, 2000):
            term = term * xf / (af + i)
            series = series + term
            if np.max(term / series) < 1e-17:
                break
        out[far] = af * np.log(xf) - xf - special.gammaln(af + 1.0) + np.log(series)
    return np.asarray(out)


# The uniform expansion (DLMF 8.12) of Q(a, x) for a = kappa^-2 >= 4e4:
# Q = erfc(eta sqrt(a/2)) / 2 + exp(-a eta^2 / 2) / sqrt(2 pi a) * sum C_k / a^k
_C0 = (-1 / 3, 1 / 12, -2 / 135, 1 / 864, 1 / 2835, -139 / 777600)
_C1 = (-1 / 540, -1 / 288, 1 / 378, -77 / 77760)


def _near_normal_logsf(w: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """``log S`` for ``|kappa| <= 5e-3`` (the uniform expansion, DLMF 8.12)."""
    s = np.where(kappa < 0, -1.0, 1.0)
    k = np.abs(kappa)
    v = s * w  # log scale of the gamma variate, in units of 1 / sqrt(a)
    root = v * np.sqrt(2.0 * _phi2(k * v))  # = eta sqrt(a)
    eta = k * root
    c0 = np.polynomial.polynomial.polyval(eta, _C0)
    c1 = np.polynomial.polynomial.polyval(eta, _C1)
    corr = k * (c0 + k * k * c1)
    # sign s: Q(a, .) for kappa > 0, P(a, .) = 1 - Q for kappa < 0
    log_main = special.log_ndtr(-s * root)
    log_phi = -0.5 * _LOG_2PI - 0.5 * root * root
    return np.asarray(log_main + np.log1p(s * corr * np.exp(log_phi - log_main)))


def _ggamma_logsf(w: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    out = np.empty(w.shape)
    near = np.abs(kappa) <= 5e-3
    if near.any():
        out[near] = _near_normal_logsf(w[near], kappa[near])
    pos = kappa > 5e-3
    with np.errstate(over="ignore"):
        if pos.any():
            a = kappa[pos] ** -2
            out[pos] = _log_gammaincc(a, a * np.exp(kappa[pos] * w[pos]))
        neg = kappa < -5e-3
        if neg.any():
            a = kappa[neg] ** -2
            out[neg] = _log_gammainc(a, a * np.exp(kappa[neg] * w[neg]))
    return out


_GL_X, _GL_W = np.polynomial.legendre.leggauss(40)
_PANELS = ((0.0, 2.0), (2.0, 10.0), (10.0, 42.0))
_TAIL_S = np.concatenate([a + 0.5 * (b - a) * (_GL_X + 1.0) for a, b in _PANELS])
_TAIL_W = np.concatenate([0.5 * (b - a) * _GL_W for a, b in _PANELS])
_CHUNK = 2000


def _ggamma_dlogsf_dkappa(
    w: np.ndarray, kappa: np.ndarray, log_f: np.ndarray, log_S: np.ndarray
) -> np.ndarray:
    """``d log S / d kappa`` from the tail integral of ``f d log f / d kappa``.

    The log density is concave in ``w``, so beyond ``w`` it falls at least
    as fast as ``exp(-h s)`` with ``h`` the hazard there; Gauss-Legendre
    panels in units of ``1 / h`` then integrate it to rounding. The tail
    that falls exponentially (the left one for ``kappa > 0``) is used unless
    the other holds less than 5 per cent of the mass.
    """
    log_F = np.log(-np.expm1(np.minimum(log_S, -1e-300)))
    cut = np.log(0.05)
    upper = np.where(kappa > 0, log_S < cut, log_F >= cut)
    log_tail = np.where(upper, log_S, log_F)
    rate = np.exp(np.clip(log_f - log_tail, -700, 700))
    side = np.where(upper, 1.0, -1.0)
    total = np.empty_like(w)
    for lo in range(0, w.size, _CHUNK):
        b = slice(lo, lo + _CHUNK)
        v = w[b] + np.outer(_TAIL_S, side[b] / rate[b])
        k_b = kappa[b]
        dens = np.exp(_ggamma_logpdf(v, k_b) - log_tail[b]) / rate[b]
        with np.errstate(invalid="ignore"):
            part = dens * _ggamma_dlogpdf_dkappa(v, k_b)
        total[b] = _TAIL_W @ np.where(dens > 0, part, 0.0)
    # total = d log(tail) / d kappa; S = 1 - F on the left
    odds = np.exp(np.where(upper, 0.0, log_F - log_S))
    return np.asarray(np.where(upper, total, -total * odds))


def ggamma_standard(w: Any, kappa: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``(log f, log S)`` of ``w = (log T - eta) / sigma``.

    ``w`` and ``kappa`` may carry an infinitesimal imaginary part; the
    incomplete gamma function has no complex implementation, so the
    derivative with respect to each argument is applied by the chain rule.
    """
    w_b, k_b = np.broadcast_arrays(np.asarray(w), np.asarray(kappa))
    wr = np.asarray(np.real(w_b), dtype=float).ravel()
    kr = np.asarray(np.real(k_b), dtype=float).ravel()
    log_f = _ggamma_logpdf(wr, kr)
    log_S = _ggamma_logsf(wr, kr)
    if not (np.iscomplexobj(w_b) or np.iscomplexobj(k_b)):
        return log_f.reshape(w_b.shape), log_S.reshape(w_b.shape)
    wi = np.imag(w_b).ravel()
    ki = np.imag(k_b).ravel()
    # d log f / d w = -(e^{kappa w} - 1) / kappa
    nz = np.abs(kr) > 1e-8
    with np.errstate(over="ignore"):
        dw = np.where(
            nz,
            -np.expm1(kr * wr) / np.where(nz, kr, 1.0),
            -wr * (1.0 + 0.5 * kr * wr),
        )
    f_im = dw * wi
    S_im = -np.exp(log_f - log_S) * wi
    if np.any(ki != 0):
        f_im = f_im + _ggamma_dlogpdf_dkappa(wr, kr) * ki
        S_im = S_im + _ggamma_dlogsf_dkappa(wr, kr, log_f, log_S) * ki
    return (
        (log_f + 1j * f_im).reshape(w_b.shape),
        (log_S + 1j * S_im).reshape(w_b.shape),
    )


# ---------------------------------------------------------------------------
# All families
# ---------------------------------------------------------------------------


def family_parts(
    family: str, metric: str, t: np.ndarray, eta: Any, anc: Tuple[Any, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """``(log f(t), log S(t))``; ``anc`` holds scalars or per-row arrays."""
    from .models import _aft_log_density_survivor

    log_t = np.log(t)
    if metric == "ph":
        if family == "gompertz":
            g = np.asarray(anc[0])
            gt = g * t
            small = np.abs(gt) < 1e-5
            safe = np.where(small, 1.0, g)
            grown = np.expm1(np.where(small, 0.0, gt)) / safe
            cum = np.where(small, t * (1.0 + gt / 2.0 + gt * gt / 6.0), grown)
            log_S = -np.exp(eta) * cum
            return np.asarray(eta + gt + log_S), np.asarray(log_S)
        ln_p = anc[0] if family == "weibull" else 0.0
        log_H = eta + np.exp(ln_p) * log_t
        log_S = -np.exp(log_H)
        return np.asarray(log_H + ln_p - log_t + log_S), np.asarray(log_S)
    ln_s = 0.0 if family == "exponential" else anc[0]
    w = (log_t - eta) / np.exp(ln_s)
    if family in ("ggamma", "gamma"):
        kappa = anc[1] if family == "ggamma" else np.exp(ln_s)
        log_f, log_S = ggamma_standard(w, kappa)
    else:
        base = "weibull" if family == "exponential" else family
        log_f, log_S = _aft_log_density_survivor(w, base)
    return np.asarray(log_f - ln_s - log_t), np.asarray(log_S)


def log_interval(log_S_lo: np.ndarray, log_S_hi: np.ndarray) -> np.ndarray:
    """``log{S(lo) - S(hi)}`` without cancellation; complex-step safe."""
    gap = log_S_hi - log_S_lo
    return np.asarray(log_S_lo + np.log(-np.expm1(gap)))


def ggamma_log_mean(sigma: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """``log E exp(sigma w)``: ``(sigma/kappa) log kappa^2 + lnG(a +
    sigma/kappa) - lnG(a)`` with ``a = kappa^-2``, written with the Stirling
    remainders so that it is smooth at ``kappa = 0`` (``sigma^2 / 2``).
    Infinite where ``1 + sigma kappa <= 0``."""
    t = sigma * kappa
    ok = t > -1.0
    u = np.where(ok, t, 0.0)
    small = np.abs(u) < 1e-3
    v = np.where(small, 1.0, u)
    # (log(1+u) - u)/u^2 + log(1+u)/u
    lead = np.where(
        small,
        0.5 - u * (1 / 6 - u * (1 / 12 - u * (1 / 20 - u / 30))),
        (np.log1p(v) - v) / v**2 + np.log1p(v) / v,
    )
    out = sigma**2 * lead - 0.5 * np.log1p(u)
    nz = np.abs(kappa) > 1e-8
    a = np.where(nz, kappa, 1.0) ** -2.0
    rest = _stirling_error(a * (1.0 + u)) - _stirling_error(a)
    return np.asarray(np.where(ok, out + np.where(nz, rest, 0.0), np.inf))


def ggamma_median_shift(kappa: np.ndarray) -> np.ndarray:
    """Median of the standardised log outcome."""
    small = np.abs(kappa) < 1e-3
    k = np.where(small, 1.0, kappa)
    a = k**-2.0
    return np.asarray(
        np.where(small, -kappa / 3.0, np.log(special.gammaincinv(a, 0.5) / a) / k)
    )


def distribution_summary(
    family: str, metric: str, eta: np.ndarray, anc: Tuple[Any, ...]
) -> Dict[str, np.ndarray]:
    """Median and mean duration at each linear predictor.

    The mean is ``nan`` where it does not exist (log-logistic with
    ``sigma >= 1``, generalized gamma with ``kappa < 0`` and ``sigma
    |kappa| >= 1``, Gompertz with a negative ``gamma``, whose survivor
    function does not reach zero).
    """
    eta = np.asarray(eta, dtype=float)
    if metric == "ph":
        if family == "gompertz":
            g = np.broadcast_to(np.asarray(anc[0], dtype=float), eta.shape)
            lam = np.exp(eta)
            with np.errstate(all="ignore"):
                arg = 1.0 + g * np.log(2.0) / lam
                med = np.where(np.abs(g) < 1e-12, np.log(2.0) / lam, np.log(arg) / g)
                med = np.where(arg > 0, med, np.inf)
                z = lam / g
                # e^z E1(z) / gamma
                mean = np.where(g > 0, special.exp1(z) * np.exp(z) / g, np.nan)
                mean = np.where(np.abs(g) < 1e-12, 1.0 / lam, mean)
            return {"median": np.asarray(med), "mean": np.asarray(mean)}
        p = np.exp(anc[0]) if family == "weibull" else 1.0
        return {
            "median": np.asarray((np.log(2.0) * np.exp(-eta)) ** (1.0 / p)),
            "mean": np.asarray(np.exp(-eta / p + special.gammaln(1.0 + 1.0 / p))),
        }
    s = np.ones(1) if family == "exponential" else np.exp(np.asarray(anc[0]))
    s = np.broadcast_to(s, eta.shape)
    if family in ("exponential", "weibull"):
        med = np.exp(eta + s * np.log(np.log(2.0)))
        mean = np.exp(eta + special.gammaln(1.0 + s))
    elif family == "lognormal":
        med, mean = np.exp(eta), np.exp(eta + 0.5 * s**2)
    elif family == "loglogistic":
        med = np.exp(eta)
        with np.errstate(all="ignore"):
            mean = np.where(s < 1, med * np.pi * s / np.sin(np.pi * s), np.nan)
    else:
        k = s if family == "gamma" else np.broadcast_to(np.asarray(anc[1]), eta.shape)
        k = np.asarray(k, dtype=float)
        with np.errstate(all="ignore"):
            med = np.exp(eta + s * ggamma_median_shift(k))
            mean = np.exp(eta + ggamma_log_mean(s, k))
        mean = np.where(1.0 + s * k > 0, mean, np.nan)
    return {"median": np.asarray(med), "mean": np.asarray(mean)}
