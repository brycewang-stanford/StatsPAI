"""The GARCH likelihoods of Stata ``arch`` and rugarch, written once more.

A third implementation for deciding which of two programs is at the maximum:
it shares no code with ``statspai.timeseries`` and accepts complex numbers, so
``_exact_derivs`` differentiates it to rounding. ``terms(p)`` takes a dict of
parameters under the names of ``sp.garch``.

The sign of a shock is the sign of its real part, or ``signs`` when given
(derivatives at a point next to the kink of ``|eps|``).
"""

from __future__ import annotations

import numba
import numpy as np
from scipy.special import loggamma

CODES = {"garch": 0, "gjr": 1, "egarch": 2, "power": 3, "ngarch": 4}


@numba.njit
def _recursion(
    w, rho, ma, premium, how, om, al, ga, be, d, code, m, r0, first, signs, c
):
    n = w.size
    s2, e, u = np.empty_like(w), np.empty_like(w), np.empty_like(w)
    for t in range(n):
        if t < r0:
            s2[t] = first
        else:
            v = om[t]
            for i in range(al.size):
                k = t - 1 - i
                if code == 2:
                    if k >= 0:
                        z = e[k] / np.sqrt(s2[k])
                        s = signs[k] if signs.size else np.sign(z.real)
                        v += al[i] * z + ga[i] * (s * z - np.sqrt(2 / np.pi))
                elif code == 3:
                    s = signs[k] if signs.size else np.sign(e[k].real)
                    size = s * e[k]
                    if c > 0:
                        size = np.sqrt(e[k] ** 2 + c**2 * s2[k])
                    v += al[i] * (size - ga[i] * e[k]) ** d
                elif code == 4:
                    v += al[i] * ((e[k] - ga[i] * np.sqrt(s2[k])) ** 2 + c**2 * s2[k])
                else:
                    v += al[i] * (e[k] ** 2 if k >= 0 else m)
                    if code == 1 and k >= 0:
                        s = signs[k] if signs.size else np.sign(e[k].real)
                        if s < 0:
                            v += ga[i] * e[k] ** 2
            for j in range(be.size):
                past = s2[t - 1 - j] if t - 1 - j >= 0 else m
                if code == 2:
                    past = np.log(past)
                elif code == 3:
                    past = past ** (d / 2)
                v += be[j] * past
            if code == 2:
                v = np.exp(v)
            elif code == 3:
                v = v ** (2 / d)
            s2[t] = v
        u[t] = w[t] - (premium * np.sqrt(s2[t]) if how else 0)
        e[t] = u[t]
        for k in range(rho.size):
            if t > k:
                e[t] -= rho[k] * u[t - 1 - k]
        for k in range(ma.size):
            if t > k:
                e[t] -= ma[k] * e[t - 1 - k]
    return s2, e


def _block(p, stem):
    keys = [k for k in p if k.startswith(stem + "[")]
    out = np.zeros(max((int(k[len(stem) + 1 : -1]) for k in keys), default=0), complex)
    for k in keys:
        out[int(k[len(stem) + 1 : -1]) - 1] = p[k]
    return out


def _log_density(z, p):
    if "nu" not in p:
        return -0.5 * (np.log(2 * np.pi) + z**2)
    nu = p["nu"]
    c = loggamma((nu + 1) / 2) - loggamma(nu / 2) - np.log(np.pi * (nu - 2)) / 2
    shift = 0.0
    if "skew" in p:  # Fernandez and Steel, standardised
        xi = p["skew"]
        m1 = 2 * np.sqrt(nu - 2) / (nu - 1)
        m1 = m1 * np.exp(loggamma((nu + 1) / 2) - loggamma(nu / 2)) / np.sqrt(np.pi)
        mean = m1 * (xi - 1 / xi)
        sd = np.sqrt((1 - m1**2) * (xi**2 + 1 / xi**2) + 2 * m1**2 - 1)
        z = sd * z + mean
        z = np.where(z.real >= 0, z / xi, z * xi)
        shift = np.log(sd) + np.log(2 / (xi + 1 / xi))
    return shift + c - (nu + 1) / 2 * np.log(1 + z**2 / (nu - 2))


def terms(
    p,
    y,
    X=None,
    het=None,
    model="garch",
    start="stata",
    signs=None,
    condition=0,
    smooth=0.0,
):
    """Log-likelihood terms. ``X`` / ``het``: name -> regressor of the mean /
    of the variance (additive). ``condition``: dates left out at the start.
    ``smooth``: replace ``|z|`` by ``sqrt(z**2 + smooth**2)`` in the news of the
    power and nonlinear models (rugarch's fGARCH family does, with 0.001)."""
    p = {k: complex(v) for k, v in p.items()}
    w = np.asarray(y, complex) - p.get("mu", 0)
    for name, x in (X or {}).items():
        w = w - p[name] * x
    rho, ma = _block(p, "ar"), _block(p, "ma")
    how = "archm" in p
    # the innovations before any premium give the start of the recursion
    no = np.zeros(0, complex)
    e0 = _recursion(
        w, rho, ma, 0j, False, np.ones(w.size, complex), no, no, no, 2 + 0j, 0, 1 + 0j,
        0, 1 + 0j, np.zeros(0), 0.0,
    )[1]  # fmt: skip
    d = p.get("delta", 1.0 if model == "tgarch" else 2.0) + 0j
    m = np.mean(e0**2)
    first = m
    if model in ("aparch", "tgarch"):
        first = np.mean((np.sign(e0.real) * e0) ** d) ** (2 / d)
    om = np.full(w.size, p["omega"])
    for name, x in (het or {}).items():
        om = om + p[name] * x
    al = _block(p, "theta" if model == "egarch" else "alpha")
    ga = _block(p, "theta" if model == "ngarch" else "gamma")
    be = _block(p, "beta")
    r0 = max(al.size, be.size) if start == "rugarch" else 0
    code = CODES["power" if model in ("aparch", "tgarch") else model]
    s2, e = _recursion(
        w, rho, ma, p.get("archm", 0j), how, om, al, ga, be, d, code, m, r0, first,
        np.zeros(0) if signs is None else np.asarray(signs, float),
        smooth,
    )  # fmt: skip
    out = _log_density(e / np.sqrt(s2), p) - np.log(s2) / 2
    return out[condition:]
