"""What :func:`sp.cmtest` needs from a :func:`sp.survreg` fit.

The fit is kept as plain arrays (the result stays picklable) and the
likelihood is rebuilt from :mod:`._families`, so the tests differentiate
the same formulas the estimator maximised.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import _families as fam
from ._survreg_frailty import unshared_frailty


class DurationDesign:
    """Arrays of a parametric duration fit, in its estimation parameters:
    ``x'b``, the ancillary parameters, then ``log(theta)`` of an unshared
    frailty."""

    def __init__(
        self,
        family: str,
        metric: str,
        times: np.ndarray,
        entry: np.ndarray,
        events: np.ndarray,
        X: np.ndarray,
        Z_blocks: List[np.ndarray],
        frailty: Optional[str],
        theta: np.ndarray,
        names: List[str],
    ) -> None:
        self.family, self.metric = family, metric
        self.times, self.entry, self.events = times, entry, events
        self.X, self.Z_blocks = X, Z_blocks
        self.frailty, self.theta, self.names = frailty, theta, names

    def parts(
        self, theta: np.ndarray, times: np.ndarray, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(log f, log S)`` at ``times``, frailty integrated out."""
        pos = X.shape[1]
        eta, anc = X @ theta[:pos], []
        for Z in self.Z_blocks:
            anc.append(Z @ theta[pos : pos + Z.shape[1]])
            pos += Z.shape[1]
        log_f, log_S = fam.family_parts(
            self.family, self.metric, times, eta, tuple(anc)
        )
        if self.frailty is not None:
            log_f, log_S = unshared_frailty(log_f, log_S, theta[-1], self.frailty)
        return log_f, log_S

    def obs(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Per-observation log likelihood."""
        log_f, log_S = self.parts(theta, self.times, X)
        ll = np.where(self.events, log_f, log_S)
        late = self.entry > 0
        if late.any():
            at = np.where(late, self.entry, 1.0)
            ll = ll - np.where(late, self.parts(theta, at, X)[1], 0.0)
        return np.asarray(ll)

    def cumulated_hazard(self, theta: np.ndarray) -> np.ndarray:
        """``-log S(t)``, from the entry time on with delayed entry. At the
        true parameters it is a unit exponential variable, censored where
        the duration is."""
        e = -self.parts(theta, self.times, self.X)[1]
        late = self.entry > 0
        if late.any():
            at = np.where(late, self.entry, 1.0)
            e = e + np.where(late, self.parts(theta, at, self.X)[1], 0.0)
        return np.asarray(e)
