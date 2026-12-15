"""Compiled kernels of the Bayesian time-series samplers.

* ``logvol_blocks``: one draw of a log-variance path in random blocks. The
  observation density is the exact one, ``r_t ~ N(a e^{h_t}, e^{h_t})`` with
  ``a = 0`` for plain stochastic volatility, not a mixture approximation of
  the log chi-square.
* ``logvol_scale``: the level and the scale of that path given its
  standardised shape (the non-centred move of ancillarity-sufficiency
  interweaving).
* ``ms_filter`` / ``ms_backward``: Hamilton filter and backward draw of the
  states of a Markov chain.

The plain functions (suffix ``_py``) are the source; ``kernels()`` compiles
them on first use, so ``import statspai`` stays light.

How ``logvol_blocks`` works. Given a block's neighbours the log density of
the block is concave: a Gaussian Markov prior plus

    l(h) = -h/2 - (r^2 e^{-h} + a^2 e^h) / 2 + const.

Newton's method is started from a point that does not depend on the current
value of the block, so the Gaussian built at its end is an independence
proposal, and the Metropolis ratio needs only the remainder of the
second-order expansion of ``l``. The chain targets the exact posterior
whether or not Newton has converged.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

_K: Dict[str, Any] = {}


def _logvol_blocks_py(
    rng: Any,
    r2: np.ndarray,
    a2: float,
    h: np.ndarray,
    c: float,
    phi: float,
    sig2: float,
    m1: float,
    v1: float,
    size: int,
) -> float:
    """Update ``h`` in place; returns the share of accepted blocks.

    ``h_1 ~ N(m1, v1)``, ``h_t = c + phi h_{t-1} + N(0, sig2)``. Blocks have
    ``size`` dates, the first one a random number between 1 and ``size``.
    """
    T = r2.shape[0]
    diag = np.empty(T)
    lin = np.empty(T)
    for t in range(T):
        q = 1.0 / v1 if t == 0 else 1.0 / sig2
        b = m1 / v1 if t == 0 else c / sig2
        if t < T - 1:
            q += phi * phi / sig2
            b -= phi * c / sig2
        diag[t] = q
        lin[t] = b
    off = -phi / sig2
    d = np.empty(T)
    low = np.empty(T)
    mode = np.empty(T)
    cand = np.empty(T)
    work = np.empty(T)
    i = 0
    j = min(T, int(rng.integers(1, size + 1)))
    tried = 0
    kept = 0
    while i < T:
        n = j - i
        # linear term with the neighbours of the block
        for t in range(n):
            work[t] = lin[i + t]
        if i > 0:
            work[0] -= off * h[i - 1]
        if j < T:
            work[n - 1] -= off * h[j]
        # start: the prior mean of the block given its neighbours
        for t in range(n):
            d[t] = diag[i + t]
        for t in range(n):
            if t > 0:
                low[t] = off / d[t - 1]
                d[t] -= low[t] * off
            mode[t] = work[t] - (low[t] * mode[t - 1] if t > 0 else 0.0)
        mode[n - 1] /= d[n - 1]
        for t in range(n - 2, -1, -1):
            mode[t] = (mode[t] - off * mode[t + 1]) / d[t]
        for _ in range(100):
            # tridiagonal system (Q + D) m = b + g + D h at the current point
            for t in range(n):
                x = mode[t]
                up = 0.5 * r2[i + t] * np.exp(-x)
                dn = 0.5 * a2 * np.exp(x)
                curv = up + dn
                grad = -0.5 + up - dn
                d[t] = diag[i + t] + curv
                cand[t] = work[t] + grad + curv * x
                if t > 0:
                    low[t] = off / d[t - 1]
                    d[t] -= low[t] * off
                    cand[t] -= low[t] * cand[t - 1]
            cand[n - 1] /= d[n - 1]
            for t in range(n - 2, -1, -1):
                cand[t] = (cand[t] - off * cand[t + 1]) / d[t]
            step = 0.0
            for t in range(n):
                step = max(step, abs(cand[t] - mode[t]))
            if step < 1e-6:
                break
            fac = 1.0 if step <= 4.0 else 4.0 / step
            for t in range(n):
                mode[t] += fac * (cand[t] - mode[t])
        # cand is the mean of the proposal and (d, low) its precision, both
        # built at ``mode``
        work[n - 1] = cand[n - 1] + rng.standard_normal() / np.sqrt(d[n - 1])
        for t in range(n - 2, -1, -1):
            work[t] = (
                cand[t]
                - off / d[t] * (work[t + 1] - cand[t + 1])
                + rng.standard_normal() / np.sqrt(d[t])
            )
        ratio = 0.0
        for t in range(n):
            x = mode[t]
            up = 0.5 * r2[i + t] * np.exp(-x)
            dn = 0.5 * a2 * np.exp(x)
            for sign in (1.0, -1.0):
                val = work[t] if sign > 0 else h[i + t]
                z = val - x
                # exact minus second-order expansion
                ratio += sign * (
                    -up * (np.exp(-z) - 1.0 + z - 0.5 * z * z)
                    - dn * (np.exp(z) - 1.0 - z - 0.5 * z * z)
                )
        tried += 1
        if np.log(rng.random()) < ratio:
            kept += 1
            for t in range(n):
                h[i + t] = work[t]
        i = j
        j = min(T, j + size)
    return kept / tried


def _logvol_scale_py(
    rng: Any,
    r2: np.ndarray,
    a2: float,
    z: np.ndarray,
    m0: float,
    v0: float,
    vw: float,
    cur_m: float,
    cur_w: float,
    ig_a: float,
    ig_b: float,
    start: float,
) -> Tuple[float, float, int]:
    """Draw ``(m, w)`` in ``h_t = m + w z_t`` given ``z``.

    ``m ~ N(m0, v0)``. The prior of ``w`` is ``N(0, vw)`` when ``vw > 0``;
    otherwise ``w^2 ~ IG(ig_a, ig_b)`` with a random sign. ``start`` is a
    starting level that may depend on ``r2`` but not on ``(cur_m, cur_w)``.
    Returns the level, the scale (which may be negative) and 1 when the
    proposal was accepted.
    """
    T = r2.shape[0]
    pw = 1.0 / vw if vw > 0.0 else 0.0
    m, w = start, 0.0
    nm, nw = m, w
    p00 = p01 = p11 = det = 1.0
    for _ in range(200):
        p00, p01, p11 = 1.0 / v0, 0.0, pw + 1e-10
        b0, b1 = m0 / v0, 0.0
        for t in range(T):
            x = m + w * z[t]
            up = 0.5 * r2[t] * np.exp(-x)
            dn = 0.5 * a2 * np.exp(x)
            curv = up + dn
            e = -0.5 + up - dn + curv * x
            p00 += curv
            p01 += curv * z[t]
            p11 += curv * z[t] * z[t]
            b0 += e
            b1 += e * z[t]
        det = p00 * p11 - p01 * p01
        nm = (p11 * b0 - p01 * b1) / det
        nw = (p00 * b1 - p01 * b0) / det
        step = max(abs(nm - m), abs(nw - w))
        if step < 1e-8:
            break
        fac = 1.0 if step <= 2.0 else 2.0 / step
        m += fac * (nm - m)
        w += fac * (nw - w)
    l00 = np.sqrt(p00)
    l10 = p01 / l00
    l11 = np.sqrt(max(p11 - l10 * l10, 1e-300))
    e1 = rng.standard_normal() / l11
    e0 = (rng.standard_normal() - l10 * e1) / l00
    cm, cw = nm + e0, nw + e1
    ratio = 0.0
    for t in range(T):
        x = m + w * z[t]
        up = 0.5 * r2[t] * np.exp(-x)
        dn = 0.5 * a2 * np.exp(x)
        for sign in (1.0, -1.0):
            u = (cm + cw * z[t] if sign > 0 else cur_m + cur_w * z[t]) - x
            ratio += sign * (
                -up * (np.exp(-u) - 1.0 + u - 0.5 * u * u)
                - dn * (np.exp(u) - 1.0 - u - 0.5 * u * u)
            )
    # the 1e-10 ridge that keeps the proposal proper is not in the target
    ratio += 0.5e-10 * (cw * cw - cur_w * cur_w)
    if vw <= 0.0:
        ratio += -(2.0 * ig_a + 1.0) * (np.log(abs(cw)) - np.log(abs(cur_w)))
        ratio += -ig_b * (1.0 / (cw * cw) - 1.0 / (cur_w * cur_w))
    if np.log(rng.random()) < ratio:
        return cm, cw, 1
    return cur_m, cur_w, 0


def _ms_filter_py(
    logf: np.ndarray, P: np.ndarray, p1: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Filtered state probabilities and the log-likelihood.

    ``logf[t, j]`` is the log density of observation ``t`` in state ``j``,
    ``P`` the transition matrix (rows sum to one), ``p1`` the distribution
    of the first state.
    """
    T, M = logf.shape
    out = np.empty((T, M))
    pred = p1.copy()
    ll = 0.0
    for t in range(T):
        top = logf[t].max()
        tot = 0.0
        for j in range(M):
            out[t, j] = pred[j] * np.exp(logf[t, j] - top)
            tot += out[t, j]
        for j in range(M):
            out[t, j] /= tot
        ll += np.log(tot) + top
        for j in range(M):
            acc = 0.0
            for i in range(M):
                acc += out[t, i] * P[i, j]
            pred[j] = acc
    return out, ll


def _ms_backward_py(
    rng: Any, filt: np.ndarray, P: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """One path of the states given the data, drawn from the last date back."""
    T, M = filt.shape
    s = np.empty(T, dtype=np.int64)
    counts = np.zeros((M, M))
    w = np.empty(M)
    for t in range(T - 1, -1, -1):
        tot = 0.0
        for j in range(M):
            w[j] = filt[t, j] * (P[j, s[t + 1]] if t < T - 1 else 1.0)
            tot += w[j]
        u = rng.random() * tot
        acc = 0.0
        pick = M - 1
        for j in range(M):
            acc += w[j]
            if u < acc:
                pick = j
                break
        s[t] = pick
        if t < T - 1:
            counts[pick, s[t + 1]] += 1.0
    return s, counts


def kernels() -> Dict[str, Any]:
    """The compiled kernels, by name without the ``_py`` suffix."""
    if not _K:
        from numba import njit  # type: ignore[import-untyped]

        g = globals()
        for name in ("logvol_blocks", "logvol_scale", "ms_filter", "ms_backward"):
            _K[name] = njit(cache=True)(g[f"_{name}_py"])
    return _K


__all__ = ["kernels"]
