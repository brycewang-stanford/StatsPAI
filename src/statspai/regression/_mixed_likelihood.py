"""Simulated likelihood of the mixed logit with its closed-form scores."""

from __future__ import annotations

from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import numpy as np
from scipy import optimize

from ._mixed_distributions import RandomCoefficients

__all__ = ["DrawLevel", "draw_level", "simulated_scores", "maximise"]


class DrawLevel(NamedTuple):
    """What a person's choices say at each draw of the coefficients."""

    ll: np.ndarray  #: log-likelihood per person
    weight: np.ndarray  #: posterior weight of each draw (people, draws)
    residual: np.ndarray  #: chosen minus choice probability (rows, draws)
    prob: np.ndarray  #: choice probability (rows, draws)
    person_starts: np.ndarray


def draw_level(util: np.ndarray, D: Dict[str, Any]) -> DrawLevel:
    """Likelihood and choice probabilities for utilities ``(rows, draws)``.

    The rows are sorted by person, then by situation (``_prepare``).
    """
    sit = np.asarray(D["sit_starts"])[:-1]
    sit_idx = np.asarray(D["sit_idx"])
    top = np.maximum.reduceat(util, sit, axis=0)
    e = np.exp(util - top[sit_idx])
    total = np.add.reduceat(e, sit, axis=0)
    prob = e / total[sit_idx]
    y = np.asarray(D["y"]) > 0.5
    log_p = util[y] - top - np.log(total)
    people = np.flatnonzero(np.diff(np.r_[-1, np.asarray(D["sit_to_ind"])]))
    by_person = np.add.reduceat(log_p, people, axis=0)
    high = by_person.max(axis=1, keepdims=True)
    rel = np.exp(by_person - high)
    mean = rel.mean(axis=1)
    row_starts = np.flatnonzero(np.diff(np.r_[-1, np.asarray(D["ind_of_row"])]))
    return DrawLevel(
        high[:, 0] + np.log(mean),
        rel / rel.sum(axis=1, keepdims=True),
        y[:, None].astype(float) - prob,
        prob,
        row_starts,
    )


def draw_score(x: np.ndarray, level: DrawLevel) -> np.ndarray:
    """Derivative of each person's log-likelihood at each draw with respect
    to the coefficient of ``x``: ``(people, draws)``."""
    return np.asarray(
        np.add.reduceat(x[:, None] * level.residual, level.person_starts, axis=0)
    )


def simulated_scores(
    theta: np.ndarray,
    D: Dict[str, Any],
    rc: RandomCoefficients,
    draws: np.ndarray,
    scores: bool = True,
    positive: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], DrawLevel]:
    """Log-likelihood and scores per person at ``theta = [fixed | random]``."""
    Xf, Xr = np.asarray(D["Xf"]), np.asarray(D["Xr"])
    kf = Xf.shape[1]
    beta, parts = rc.evaluate(theta[kf:], draws, scores, positive)
    util = np.einsum("nk,nrk->nr", Xr, beta[np.asarray(D["ind_of_row"])])
    if kf:
        util = util + (Xf @ theta[:kf])[:, None]
    level = draw_level(util, D)
    if not scores or parts is None:
        return level.ll, None, level
    S = np.empty((len(level.ll), len(theta)))
    for j in range(kf):
        S[:, j] = (level.weight * draw_score(Xf[:, j], level)).sum(axis=1)
    cache: Dict[int, np.ndarray] = {}
    for p, (k, dbeta) in enumerate(parts):
        if k not in cache:
            cache[k] = level.weight * draw_score(Xr[:, k], level)
        S[:, kf + p] = (cache[k] * dbeta).sum(axis=1)
    return level.ll, S, level


def simulated_hessian(
    theta: np.ndarray, D: Dict[str, Any], rc: RandomCoefficients, draws: np.ndarray
) -> np.ndarray:
    """Differences of the closed-form total score, the censored draws held as
    they are at ``theta``: central, forward for a scale next to zero."""
    positive = None
    if "censored_normal" in rc.dists:
        kf = np.asarray(D["Xf"]).shape[1]
        positive = rc.evaluate(theta[kf:], draws, jacobian=False)[0] > 0

    def total(t: np.ndarray) -> np.ndarray:
        S = simulated_scores(t, D, rc, draws, positive=positive)[1]
        assert S is not None
        return np.asarray(S.sum(axis=0))

    k = len(theta)
    out = np.empty((k, k))
    scales = set((np.asarray(D["Xf"]).shape[1] + rc.scale_positions()).tolist())
    for j in range(k):
        if j in scales and theta[j] < 1e-3:
            e = np.zeros(k)
            e[j] = 1e-5
            out[j] = -3.0 * total(theta) + 4.0 * total(theta + e) - total(theta + 2 * e)
            out[j] /= 2e-5
            continue
        est = []
        for h in (1e-4, 2e-4):
            hi, lo = theta.copy(), theta.copy()
            step = h * max(1.0, abs(theta[j]))
            hi[j] += step
            lo[j] -= step
            est.append((total(hi) - total(lo)) / (hi[j] - lo[j]))
        out[j] = (4.0 * est[0] - est[1]) / 3.0
    return np.asarray(0.5 * (out + out.T))


def _climb(
    theta: np.ndarray,
    ll: float,
    total: Callable[[np.ndarray], np.ndarray],
    loglik: Callable[[np.ndarray], float],
    hessian: Callable[[np.ndarray], np.ndarray],
    lower: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Newton steps in the coordinates that are not held at their bound."""
    H = hessian(theta)
    for _ in range(30):
        g = total(theta)
        free = ~((theta <= lower) & (g <= 0))
        sub = -H[np.ix_(free, free)]
        w, U = np.linalg.eigh(sub)
        if not np.all(np.isfinite(w)):
            break
        w = np.maximum(np.abs(w), 1e-8 * max(1.0, float(np.abs(w).max())))
        step = np.zeros_like(theta)
        step[free] = U @ ((U.T @ g[free]) / w)
        if float(g @ step) < 1e-20:
            break
        for halving in range(25):
            cand = np.maximum(theta + 0.5**halving * step, lower)
            new = loglik(cand)
            if new > ll:
                break
        else:
            break
        done = new - ll < 1e-13 * max(1.0, abs(ll)) and halving == 0
        theta, ll = cand, new
        H = hessian(theta)
        if done:
            break
    return theta, ll, H


def maximise(
    D: Dict[str, Any],
    rc: RandomCoefficients,
    draws: np.ndarray,
    theta0: np.ndarray,
    maxiter: int,
    tol: float,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, Any]:
    """Maximum over the scales ``s >= 0`` from the closed-form gradient.

    L-BFGS-B, then Newton steps in the coordinates that are not at zero.
    With a censored normal the simulated likelihood has a kink wherever a
    draw crosses zero and a line search can stop at one, so the pair is
    repeated while it gains. Returns ``(theta, log-likelihood, scores,
    Hessian, scipy result)``.
    """

    def neg(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        ll, S, _ = simulated_scores(theta, D, rc, draws)
        assert S is not None
        if verbose:
            print(f"  f={-ll.sum():.6f}")
        return -float(ll.sum()), -S.sum(axis=0)

    def total(theta: np.ndarray) -> np.ndarray:
        S = simulated_scores(theta, D, rc, draws)[1]
        assert S is not None
        return np.asarray(S.sum(axis=0))

    def loglik(theta: np.ndarray) -> float:
        return float(simulated_scores(theta, D, rc, draws, scores=False)[0].sum())

    def hessian(theta: np.ndarray) -> np.ndarray:
        return simulated_hessian(theta, D, rc, draws)

    lower = np.full(len(theta0), -np.inf)
    lower[np.asarray(D["Xf"]).shape[1] + rc.scale_positions()] = 0.0
    bounds = [(None if not np.isfinite(b) else b, None) for b in lower]
    theta, ll, first = np.asarray(theta0, dtype=float), -np.inf, None
    for _ in range(5 if "censored_normal" in rc.dists else 1):
        opt = optimize.minimize(
            neg,
            theta,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "gtol": tol, "ftol": 1e-14, "maxcor": 20},
        )
        first = opt if first is None else first
        new_theta, new_ll, H = _climb(
            np.asarray(opt.x, dtype=float),
            -float(opt.fun),
            total,
            loglik,
            hessian,
            lower,
        )
        gain = new_ll - ll
        theta, ll = new_theta, new_ll
        if gain < 1e-9 * max(1.0, abs(ll)):
            break
    S = simulated_scores(theta, D, rc, draws)[1]
    assert S is not None
    return theta, ll, S, H, first
