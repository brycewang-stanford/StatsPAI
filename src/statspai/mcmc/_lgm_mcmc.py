"""Markov chain for a latent Gaussian model.

Two moves per iteration.

1. The hyperparameters and the whole latent field together: ``theta'`` is a
   random-walk proposal and ``x'`` is drawn from the Gaussian approximation
   of the field at ``theta'`` (the one-block sampler of Knorr-Held and Rue
   2002). The variance of a smooth and its coefficients never have to wait
   for each other, which is what makes one-at-a-time samplers of these
   models slow.
2. The field given ``theta`` by elliptical slice sampling with that Gaussian
   as its base measure: no tuning, and it always moves. With normal outcomes the
   Gaussian is the full conditional and the move is an independent draw.

Both leave the exact posterior invariant; the approximation is only a
proposal.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..exceptions import ConvergenceFailure
from ._lgm import Approximation, LatentGaussian
from ._nested_laplace import Explorer


class FieldSampler:
    """Proposal of the hyperparameters and the state of one chain."""

    def __init__(self, model: LatentGaussian) -> None:
        self.model = model
        self.d = model.d
        ex = Explorer(model)
        self.theta0, self.prop = ex.mode()
        self.x0 = ex.warm

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        theta = self.theta0.copy()
        if jitter and self.d:
            theta = theta + self.prop @ rng.standard_normal(self.d)
        ap = self.model.approximate(theta, self.x0)
        return {
            "theta": theta,
            "x": ap.mean + ap.draw(rng),
            "guess": ap.mean,
            "step": 2.4 / np.sqrt(max(self.d, 1)),
        }

    def run(
        self,
        rng: np.random.Generator,
        state: Dict[str, Any],
        burnin: int,
        draws: int,
        thin: int,
        keep_burnin: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float, np.ndarray]:
        """Kept draws of ``theta`` and ``x``, the last state, the acceptance
        rate of the joint move after burn-in and the burn-in rows of
        ``theta`` and ``x`` side by side."""
        mdl, d = self.model, self.d
        theta = np.array(state["theta"], dtype=float)
        ap = mdl.approximate(theta, np.asarray(state["guess"], dtype=float))
        e = np.asarray(state["x"], dtype=float) - ap.mean
        lr = mdl.log_ratio(ap, ap.mean + e, e)
        step = float(state["step"])
        out_t = np.empty((draws, d))
        out_x = np.empty((draws, mdl.p))
        burn = np.empty((burnin if keep_burnin else 0, d + mdl.p))
        hits = 0
        base = 2.4 / np.sqrt(max(d, 1))
        target = 0.40 if d == 1 else 0.28
        gaussian = mdl.lik.gaussian
        n_iter = burnin + draws * thin
        for it in range(n_iter):
            took = False
            if d:
                cand = theta + step * (self.prop @ rng.standard_normal(d))
                new = self._try(cand, ap)
                if new is not None:
                    e_new = new.draw(rng)
                    lr_new = mdl.log_ratio(new, new.mean + e_new, e_new)
                    gap = lr_new + new.log_theta - lr - ap.log_theta
                    if np.log(rng.random()) < gap:
                        theta, ap, e, lr = cand, new, e_new, lr_new
                        took = True
                if it < burnin:
                    # Robbins-Monro on the log of the step, frozen afterwards.
                    # Part of the rejections come from the field, not from the
                    # length of the step: shortening it without bound to reach
                    # the target rate would stop theta from moving
                    step *= float(np.exp((took - target) / np.sqrt(it + 1.0)))
                    step = min(max(step, 0.7 * base), 1.8 * base)
                else:
                    hits += took
            if gaussian:
                e = ap.draw(rng)
            else:
                e, lr = self._slice(rng, ap, e, lr)
            if it >= burnin:
                if (it - burnin) % thin == 0:
                    r = (it - burnin) // thin
                    out_t[r] = theta
                    out_x[r] = ap.mean + e
            elif keep_burnin:
                burn[it, :d] = theta
                burn[it, d:] = ap.mean + e
        last = {"theta": theta, "x": ap.mean + e, "guess": ap.mean, "step": step}
        return out_t, out_x, last, hits / max(n_iter - burnin, 1), burn

    def _try(self, theta: np.ndarray, ap: Approximation) -> Optional[Approximation]:
        if np.max(np.abs(theta)) > 60.0:
            return None
        try:
            return self.model.approximate(theta, ap.mean)
        except ConvergenceFailure:
            return None

    def _slice(
        self, rng: np.random.Generator, ap: Approximation, e: np.ndarray, lr: float
    ) -> Tuple[np.ndarray, float]:
        nu = ap.draw(rng)
        level = lr + np.log(rng.random())
        phi = rng.uniform(0.0, 2.0 * np.pi)
        lo, hi = phi - 2.0 * np.pi, phi
        for _ in range(200):
            cand = e * np.cos(phi) + nu * np.sin(phi)
            val = self.model.log_ratio(ap, ap.mean + cand, cand)
            if val > level:
                return cand, val
            if phi < 0.0:
                lo = phi
            else:
                hi = phi
            phi = rng.uniform(lo, hi)
        return e, lr


__all__ = ["FieldSampler"]
