"""Hamiltonian Monte Carlo for a smooth log density with a gradient: used
where the posterior is curved and no conditional is standard."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy import linalg


def hmc_state(u: np.ndarray, cov: np.ndarray) -> Dict[str, Any]:
    """Starting state: position, inverse mass matrix and step size."""
    return {"u": np.array(u, float), "cov": np.array(cov, float), "step": 0.3}


def hmc_chain(
    rng: np.random.Generator,
    density: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    state: Dict[str, Any],
    burnin: int,
    n_iter: int,
    path: float = 2.0,
    max_steps: int = 40,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    """``burnin + n_iter`` iterations; returns every position, the state
    after the last and the mean acceptance probability after the burn-in.

    The step size (target acceptance 0.8) and the mass matrix adapt in the
    burn-in and are fixed afterwards. The length of every trajectory is
    drawn at random around ``path`` so that no direction is periodic.

    One trajectory in five has its step divided by a random factor between
    1 and 30. One step size fits the bulk of a skewed posterior; in a tail
    that is much narrower the proposals are all rejected, and without short
    steps the chain repeats one point hundreds of times.
    """
    u, cov = state["u"].copy(), state["cov"].copy()
    log_step = np.log(state["step"])
    k = len(u)
    root = linalg.cholesky(cov, lower=True)
    f, g = density(u)
    out = np.empty((burnin + n_iter, k))
    smooth = log_step
    marks = {
        int(0.3 * burnin): int(0.1 * burnin),
        int(0.65 * burnin): int(0.3 * burnin),
    }
    since = 0
    total = 0.0
    for it in range(burnin + n_iter):
        start: Optional[int] = marks.get(it) if it < burnin and it > 20 * k else None
        if start is not None:
            part = out[start:it]
            emp = np.cov(part, rowvar=False).reshape(k, k)
            w = len(part) / (len(part) + 5.0 * k)
            cov = w * emp + (1.0 - w) * cov
            root = linalg.cholesky(cov, lower=True)
            since = 0
        if it == burnin and burnin:
            log_step = smooth
        step = float(np.exp(log_step)) * (0.8 + 0.4 * rng.random())
        length = path * (0.5 + rng.random())
        n_leap = int(np.clip(np.ceil(length / step), 1, max_steps))
        reduced = rng.random() < 0.2
        if reduced:
            step *= 30.0 ** -rng.random()
        # momentum in the coordinates where the mass is the identity
        p0 = rng.standard_normal(k)
        q, p = u, p0 + 0.5 * step * (root.T @ g)
        fq, gq = f, g
        for leap in range(n_leap):
            q = q + step * (root @ p)
            fq, gq = density(q)
            if not np.isfinite(fq):
                break
            p = p + (step if leap < n_leap - 1 else 0.5 * step) * (root.T @ gq)
        gain = fq - f - 0.5 * float(p @ p - p0 @ p0)
        prob = float(np.exp(min(gain, 0.0))) if np.isfinite(gain) else 0.0
        if rng.random() < prob:
            u, f, g = q, fq, gq
        out[it] = u
        if it < burnin and reduced:
            continue  # its acceptance says nothing about the step size
        if it < burnin:
            since += 1
            log_step += (prob - 0.8) / np.sqrt(since)
            eta = since**-0.75
            smooth = eta * log_step + (1.0 - eta) * smooth
        else:
            total += prob
    if not n_iter:
        log_step = smooth
    end = {"u": u.copy(), "cov": cov, "step": float(np.exp(log_step))}
    return out, end, total / max(n_iter, 1)


__all__ = ["hmc_chain", "hmc_state"]
