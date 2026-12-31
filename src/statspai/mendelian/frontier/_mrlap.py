"""The MRlap correction of Mounier & Kutalik (2023), as a private engine.

Mounier, N. & Kutalik, Z. (2023). "Bias correction for inverse variance
weighting Mendelian randomization." *Genetic Epidemiology* 47(4),
314-331. doi:10.1002/gepi.22522.  Equation numbers below are those of
its Supplementary Material (S33, S50-S62).

Reference implementation: the R package ``MRlap`` (GitHub n-mounier/MRlap,
GPL-2), run as a black box for the parity fixtures; its source was not
read.  Two of its fixed choices were identified from its output: the
number of genome-wide markers is 1,150,000 (``perSNP_heritability`` equals
``h2 / (1.15e6 * polygenicity)`` to the last bit), and the observed IVW
standard error is the fixed-effect one times ``max(1, residual SE)``
(checked on data with residual SE 0.76 and 2.8).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ..._deferred import stats

N_MARKERS_MRLAP = 1_150_000


def _abc(t: float, n_a: float, s2: Any) -> Tuple[Any, Any, Any]:
    """a, b, c of Eq. S50 (vectorised in ``s2``)."""
    q = 1.0 + n_a * s2
    a = stats.norm.cdf(-t / np.sqrt(q))
    b = 2.0 * t * np.exp(-(t**2) / (2.0 * q)) / (np.sqrt(2.0 * np.pi) * q**1.5)
    c = stats.norm.cdf(-t) + t * stats.norm.pdf(t)
    return a, b, c


def _d(pi_x: Any, s2: Any, t: float, n_a: float) -> Any:
    """d(n_A, T, pi_x, sigma_x^2) of Eq. S52."""
    a, b, c = _abc(t, n_a, s2)
    return (
        pi_x * (2.0 * (s2 + 1.0 / n_a) * a + b * (n_a * s2**2 + 2.0 * s2 + 1.0 / n_a))
        + (1.0 - pi_x) * (2.0 / n_a) * c
    )


def corrected_effect(
    alpha_ivw: Any, lam_prime: Any, pi_x: Any, s2: Any, t: float, n_a: float
) -> Any:
    """Eq. S53: the corrected causal effect."""
    a, b, c = _abc(t, n_a, s2)
    num = alpha_ivw * _d(pi_x, s2, t, n_a) - lam_prime * (
        pi_x * (2.0 * a + b * (1.0 + s2 * n_a)) + (1.0 - pi_x) * 2.0 * c
    )
    return num / (pi_x * s2 * (2.0 * a + b * (1.0 + n_a * s2)))


def solve_polygenicity(
    sum_bx2: Any, h2: Any, t: float, n_a: float, m: float
) -> np.ndarray:
    """Eq. S54: the polygenicity at which ``M d = sum of squared IV effects``.

    With ``sigma_x^2 = h2 / (M pi_x)`` the only unknown is ``pi_x``.
    ``g(pi) = M d(pi) - sum_bx2`` rises from ``pi = 1/M`` to a peak and
    then falls; the root is the first sign change from positive to
    negative on a log grid over ``[1/M, 1]``, refined by bisection on
    ``log pi`` until the bracket is one ulp wide.  Vectorised over
    ``sum_bx2`` and ``h2``; NaN where ``h2 <= 0`` or there is no root.
    """
    s = np.atleast_1d(np.asarray(sum_bx2, dtype=float))
    h = np.atleast_1d(np.asarray(h2, dtype=float))
    s, h = np.broadcast_arrays(s, h)
    out = np.full(s.shape, np.nan)
    ok = (h > 0) & (s > 0)
    if not ok.any():
        return out
    s_ok, h_ok = s[ok], h[ok]

    def g(logp: Any, hh: Any, ss: Any) -> Any:
        p = np.exp(logp)
        return m * _d(p, hh / (m * p), t, n_a) - ss

    grid = np.linspace(np.log(1.0 / m), 0.0, 400)
    vals = g(grid[None, :], h_ok[:, None], s_ok[:, None])
    cross = (vals[:, :-1] > 0) & (vals[:, 1:] <= 0)
    has = cross.any(axis=1)
    first = np.argmax(cross, axis=1)
    lo = grid[first]
    hi = grid[first + 1]
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        done = (mid <= lo) | (mid >= hi)
        if done.all():
            break
        pos = g(mid, h_ok, s_ok) > 0
        lo = np.where(pos & ~done, mid, lo)
        hi = np.where(~pos & ~done, mid, hi)
    root = np.exp(0.5 * (lo + hi))
    res = np.where(has, root, np.nan)
    out[ok] = res
    return out


def ivw_observed(bx: Any, by: Any, sy: Any) -> Tuple[float, float]:
    """MRlap's observed IVW: estimate and fixed-effect SE x max(1, residual SE)."""
    w = 1.0 / sy**2
    denom = float(np.sum(w * bx**2))
    b = float(np.sum(w * bx * by) / denom)
    se_fixed = float(np.sqrt(1.0 / denom))
    m = len(bx)
    sigma = (
        float(np.sqrt(np.sum(((by - b * bx) / sy) ** 2) / (m - 1))) if m > 1 else 1.0
    )
    return b, se_fixed * max(1.0, sigma)


def bootstrap(
    *,
    alpha_ivw: float,
    alpha_ivw_se: float,
    lam: float,
    lam_se: float,
    h2: float,
    h2_se: float,
    bx: np.ndarray,
    n_a: float,
    n_b: float,
    t: float,
    m: float,
    rng: np.random.Generator,
    n_sim: Optional[int],
    step: int = 1000,
    cv_max: float = 0.05,
    max_sim: int = 100_000,
) -> Tuple[float, float, int, int, bool]:
    """Parametric bootstrap of Supplementary Section C (Eqs. S55-S62).

    Draws the IVW estimate, the cross-trait intercept, the exposure
    heritability and the IV effects on the exposure (``N(bx, 1/n_A)``)
    and recomputes the architecture and Eq. S53 for each draw.  With
    ``n_sim=None`` the number of draws grows by ``step`` from ``step``
    until the coefficients of variation of the variance and of the
    covariance over ten random subsets are both at most 5% and the
    variance of the difference is positive (Eqs. S60-S62).  Draws whose
    heritability is not positive or whose architecture has no solution
    are dropped and counted.

    Returns ``(var_corrected, cov_ivw_corrected, n_kept, n_dropped,
    converged)``; ``converged`` is False when ``max_sim`` draws did not
    meet the stopping rule.
    """
    alphas: list = []
    corrected: list = []
    dropped = 0

    def draw(k: int) -> None:
        nonlocal dropped
        a_s = rng.normal(alpha_ivw, alpha_ivw_se, k)
        l_s = rng.normal(lam, lam_se, k)
        h_s = rng.normal(h2, h2_se, k)
        b_s = bx[None, :] + rng.normal(0.0, 1.0 / np.sqrt(n_a), (k, bx.size))
        pi_s = solve_polygenicity(np.sum(b_s**2, axis=1), h_s, t, n_a, m)
        keep = np.isfinite(pi_s)
        dropped += int(k - keep.sum())
        pi_k = pi_s[keep]
        alphas.extend(a_s[keep])
        corrected.extend(
            corrected_effect(
                a_s[keep],
                l_s[keep] / np.sqrt(n_a * n_b),
                pi_k,
                h_s[keep] / (m * pi_k),
                t,
                n_a,
            )
        )

    def summarise() -> Tuple[np.ndarray, np.ndarray, float, float]:
        if len(corrected) < 20:
            raise ValueError(
                f"only {len(corrected)} bootstrap draws have a solution for the "
                f"genetic architecture ({dropped} dropped)"
            )
        a = np.asarray(alphas)
        c = np.asarray(corrected)
        var_c = float(np.var(c, ddof=1))
        cov = float(np.cov(a, c, ddof=1)[0, 1])
        return a, c, var_c, cov

    if n_sim is not None:
        draw(int(n_sim))
        _, _, var_c, cov = summarise()
        return var_c, cov, len(corrected), dropped, True

    total = 0
    while True:
        draw(step)
        total += step
        a, c, var_c, cov = summarise()
        perm = rng.permutation(len(c))
        parts = np.array_split(perm, 10)
        v_sub = np.array([np.var(c[p], ddof=1) for p in parts])
        c_sub = np.array([np.cov(a[p], c[p], ddof=1)[0, 1] for p in parts])
        cv_var = np.std(v_sub, ddof=1) / np.mean(v_sub)
        cv_cov = np.std(c_sub, ddof=1) / np.mean(c_sub)
        denom = alpha_ivw_se**2 + var_c - 2.0 * cov
        ok = abs(cv_var) <= cv_max and abs(cv_cov) <= cv_max and denom > 0
        if ok or total >= max_sim:
            return var_c, cov, len(corrected), dropped, bool(ok)
