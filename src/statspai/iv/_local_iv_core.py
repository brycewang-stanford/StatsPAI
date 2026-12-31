"""Pieces of :func:`statspai.local_iv`: first stage, ``k(u)`` families, local
polynomials and the treatment-effect weights.

Roy model: ``Y_j = X b_j + U_j``, ``D = 1(P(Z) > U_D)`` with
``E(U_j | X, U_D) = E(U_j | U_D)``. Then ``E(Y | X, P = p) = X b0 + p X (b1 -
b0) + K(p)`` and its derivative in ``p`` is the marginal treatment effect
``MTE(x, u) = x (b1 - b0) + k(u)`` at ``u = p``, ``k = K'``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import IdentificationFailure

_EPS = 1e-12


@dataclass
class FirstStage:
    """Fitted propensity: ``p``, the density ``dp/dindex``, its derivative,
    and the influence function of the coefficients."""

    coef: np.ndarray
    p: np.ndarray
    f: np.ndarray
    df: np.ndarray
    influence: np.ndarray
    n_clipped: int = 0


def fit_propensity(d: np.ndarray, H: np.ndarray, link: str) -> FirstStage:
    """Probit, logit or linear probability model by Fisher scoring."""
    n = len(d)
    if link == "linear":
        coef = _lstsq(H, d, rcond=None)[0]
        raw = H @ coef
        p = np.clip(raw, 0.0, 1.0)
        inside = (raw > 0) & (raw < 1)
        score = H * (d - raw)[:, None]
        infl = np.linalg.solve(H.T @ H / n, score.T).T
        f = inside.astype(float)
        return FirstStage(coef, p, f, np.zeros(n), infl, int((~inside).sum()))
    coef = np.zeros(H.shape[1])
    converged = separated = False
    for _ in range(100):
        index = H @ coef
        p, f, _df = link_functions(index, link)
        separated = bool((np.abs(d - p) < 1e-8).all())
        if converged or separated:
            break
        q = np.clip(p * (1 - p), _EPS, None)
        score = H * ((d - p) * f / q)[:, None]
        info = (H * (f**2 / q)[:, None]).T @ H
        step = _lstsq(info, score.sum(axis=0), rcond=None)[0]
        coef = coef + step
        converged = bool(np.abs(H @ step).max() <= 1e-10 * (1 + np.abs(index).max()))
    if separated or not converged:
        raise IdentificationFailure(
            "local_iv: the first stage separates treated from untreated rows, or "
            "did not converge.",
            recovery_hint="Drop the covariates or instruments that predict the "
            "treatment perfectly.",
        )
    p, f, df = link_functions(H @ coef, link)
    q = np.clip(p * (1 - p), _EPS, None)
    score = H * ((d - p) * f / q)[:, None]
    info = (H * (f**2 / q)[:, None]).T @ H
    return FirstStage(coef, p, f, df, np.linalg.solve(info / n, score.T).T)


def link_functions(
    index: np.ndarray, link: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``p``, ``dp/dindex`` and ``d2p/dindex2``."""
    if link == "probit":
        f = stats.norm.pdf(index)
        return stats.norm.cdf(index), f, -index * f
    p = 1.0 / (1.0 + np.exp(-np.clip(index, -700, 700)))
    f = p * (1 - p)
    return p, f, f * (1 - 2 * p)


class KFamily:
    """``k(u)`` with mean zero over (0, 1), its integral ``K`` (zero at both
    ends) and its derivative: normal, or a polynomial in ``u``."""

    def __init__(self, method: str, degree: int) -> None:
        self.normal = method == "normal"
        self.size = 1 if self.normal else degree
        self.names = ["mills"] if self.normal else [f"u^{j + 1}" for j in range(degree)]

    def k(self, u: np.ndarray) -> np.ndarray:
        if self.normal:
            q = stats.norm.ppf(np.clip(u, _EPS, 1 - _EPS))
            return np.asarray(q)[:, None]
        return np.column_stack([u**j - 1.0 / (j + 1) for j in self._powers()])

    def K(self, p: np.ndarray) -> np.ndarray:
        if self.normal:
            q = stats.norm.ppf(np.clip(p, _EPS, 1 - _EPS))
            return np.asarray(-stats.norm.pdf(q))[:, None]
        return np.column_stack([(p ** (j + 1) - p) / (j + 1) for j in self._powers()])

    def dk(self, u: np.ndarray) -> np.ndarray:
        if self.normal:
            q = stats.norm.ppf(np.clip(u, _EPS, 1 - _EPS))
            return np.asarray(1.0 / stats.norm.pdf(q))[:, None]
        return np.column_stack([j * u ** (j - 1) for j in self._powers()])

    def _powers(self) -> range:
        return range(1, self.size + 1)


def _epanechnikov(z: np.ndarray) -> np.ndarray:
    # unit-variance scaling, the "epanechnikov" of Stata's lpoly
    return np.where(z * z < 5.0, 1.0 - z * z / 5.0, 0.0)


def _gaussian(z: np.ndarray) -> np.ndarray:
    return np.asarray(np.exp(-0.5 * z * z))


KERNELS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "epanechnikov": _epanechnikov,
    "gaussian": _gaussian,
}
# canonical constants of the rule of thumb as Stata's lpoly integrates them
_ROT = {"epanechnikov": 0.7688119452, "gaussian": 0.7763932399}


def local_polynomial(
    at: np.ndarray,
    x: np.ndarray,
    Y: np.ndarray,
    h: np.ndarray,
    degree: int,
    kernel: str,
    derivative: int = 0,
) -> np.ndarray:
    """Local polynomial fit (or its first derivative) of each column of ``Y``
    at the points ``at``; ``h`` has one bandwidth per column."""
    Y = Y[:, None] if Y.ndim == 1 else Y
    h = np.broadcast_to(np.asarray(h, dtype=float), (Y.shape[1],))
    out = np.empty((len(at), Y.shape[1]))
    fun = KERNELS[kernel]
    for width in np.unique(h):
        cols = np.flatnonzero(h == width)
        for s in range(0, len(at), 500):
            z = (x[None, :] - at[s : s + 500, None]) / width
            w = fun(z)
            powers = [w]
            for _ in range(2 * degree):
                powers.append(powers[-1] * z)
            sums = np.stack([q.sum(axis=1) for q in powers], axis=1)
            idx = np.arange(degree + 1)
            M = sums[:, idx[:, None] + idx[None, :]]
            T = np.stack([powers[j] @ Y[:, cols] for j in idx], axis=1)
            good = np.linalg.cond(M) < 1e12
            fit = np.full(T.shape, np.nan)
            fit[good] = np.linalg.solve(M[good], T[good])
            out[s : s + 500, cols] = fit[:, derivative] / width**derivative
    return out


def rule_of_thumb(x: np.ndarray, Y: np.ndarray, kernel: str) -> np.ndarray:
    """Rule-of-thumb bandwidth of a local linear fit for each column: the
    asymptotically best constant width with a global quartic as pilot, over
    the middle 90 percent of the range of ``x``."""
    n = len(x)
    center, scale = x.mean(), x.std()
    V = np.vander((x - center) / scale, 5, increasing=True)
    coef = _lstsq(V, Y, rcond=None)[0]
    s2 = ((Y - V @ coef) ** 2).mean(axis=0)
    lo, hi = x.min(), x.max()
    nodes, weights = np.polynomial.legendre.leggauss(8)
    t = ((lo + hi) / 2 + 0.45 * (hi - lo) * nodes - center) / scale
    second = np.column_stack([2 + 0 * t, 6 * t, 12 * t * t]) @ coef[2:] / scale**2
    curvature = weights @ second**2 / 2
    floor = 1e-10 * np.abs(Y).max(axis=0) / (hi - lo) ** 2
    width = (s2 / (n * np.maximum(curvature, floor**2))) ** 0.2 * _ROT[kernel]
    return np.asarray(np.clip(width, None, hi - lo))


def instrument_residual(
    d: np.ndarray, X1: np.ndarray, Z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-stage fitted treatment net of the covariates: ``q = Zt pi``; also
    ``Zt`` (instruments net of ``X1``) and ``pi``."""
    Zt = Z - X1 @ _lstsq(X1, Z, rcond=None)[0]
    pi = _lstsq(Zt, d, rcond=None)[0]
    return Zt @ pi, Zt, pi


def effect_rows(
    family: KFamily,
    X1: np.ndarray,
    stage: FirstStage,
    policy: Optional[np.ndarray],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Each effect as a ratio of sample means ``mean(C) beta / mean(b)``.

    Returns ``C`` (columns: ``X1`` times ``b1 - b0``, then the ``k``
    coefficients), ``b``, and their derivatives in the first-stage index.
    """
    p, f, df = stage.p, stage.f, stage.df
    one = np.ones_like(p)
    K, k, dk = family.K(p), family.k(p), family.dk(p)
    zero = np.zeros_like(p)
    mte = np.column_stack([X1, k])
    slope = np.column_stack([0.0 * X1, dk * f[:, None]])

    def scaled(w: np.ndarray, dw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return mte * w[:, None], mte * dw[:, None] + slope * w[:, None]

    out = {
        "ATE": (np.column_stack([X1, 0.0 * K]), one, 0.0 * mte, zero),
        "ATT": (np.column_stack([X1 * p[:, None], K]), p, mte * f[:, None], f),
        "ATU": (
            np.column_stack([X1 * (1 - p)[:, None], -K]),
            1 - p,
            -mte * f[:, None],
            -f,
        ),
    }
    if policy is not None:
        out["PRTE"] = (
            np.column_stack([X1 * (policy - p)[:, None], family.K(policy) - K]),
            policy - p,
            -mte * f[:, None],
            -f,
        )
    for name, w, dw in (("MPRTE1", f, df), ("MPRTE2", one, zero), ("MPRTE3", p, f)):
        C, dC = scaled(w, dw)
        out[name] = (C, w, dC, dw)
    return out


def grid_weights(
    u: np.ndarray,
    X: np.ndarray,
    d: np.ndarray,
    stage: FirstStage,
    q: np.ndarray,
    policy: Optional[np.ndarray],
    link: str,
    stata: bool,
    rescale: bool,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Weights of each effect on the points ``u`` and its covariate means.

    The average of ``MTE(x, U)`` over ``U < P`` puts weight ``P(P > u)`` on
    ``u`` and ``p`` on the row's ``x``, and so on for the other effects; the
    margins use the share of rows with ``p`` nearest to each point.
    """
    p, f, n = stage.p, stage.f, len(d)
    above = (p[None, :] > u[:, None]).astype(float)
    step = (u[-1] - u[0]) / max(len(u) - 1, 1)
    G = round(1 / step) - 1  # points of the whole unit interval, 99 by default

    def mean_x(w: np.ndarray) -> np.ndarray:
        return np.asarray(w @ X / w.sum())

    late_scale = (n - 1) / n if stata else 1.0
    raw = {
        "ATE": (np.ones(len(u)), 1.0, X.mean(axis=0)),
        "ATT": (above.mean(axis=1), p.mean(), mean_x(p)),
        "ATU": (1 - above.mean(axis=1), 1 - p.mean(), mean_x(1 - p)),
        "LATE": (
            above @ q / n,
            (q * d).mean() / late_scale,
            mean_x(q * d if stata else q * p) * late_scale,
        ),
    }
    if policy is not None:
        shift = (policy[None, :] > u[:, None]).mean(axis=1) - above.mean(axis=1)
        raw["PRTE"] = (shift, (policy - p).mean(), mean_x(policy - p))
    near = ((p[None, :] > u[:, None] - step / 2) & (p <= u[:, None] + step / 2)).mean(
        axis=1
    )
    interior = ((p > step / 2) & (p <= 1 - step / 2)).mean()
    near = near / max(interior, _EPS)
    if link == "probit":
        density = stats.norm.pdf(stats.norm.ppf(u))
    else:
        density = u * (1 - u) if link == "logit" else np.ones(len(u))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, (w, scale, xs) in raw.items():
        w = w / (scale * G)
        out[name] = (w / w.sum() if rescale else w, xs)
    margins: List[Tuple[str, np.ndarray, float, np.ndarray]] = [
        ("MPRTE1", near * density, f.mean(), mean_x(f)),
        ("MPRTE2", near, 1.0, X.mean(axis=0)),
        ("MPRTE3", near * u, p.mean(), X.mean(axis=0) if stata else mean_x(p)),
    ]
    for name, w, scale, xs in margins:
        out[name] = (w / w.sum() if rescale and not stata else w / scale, xs)
    return out
