"""The loop shared by the Gibbs and Metropolis samplers of this package that
keep their state in one object."""

from __future__ import annotations

from typing import Any, Dict, List, Protocol, Tuple

import numpy as np

from ._chains import ChainRun
from ._core import spawn_rngs


class Sampler(Protocol):
    """A Markov chain: ``step`` returns the next state and the share of its
    Metropolis proposals that were accepted (one for a pure Gibbs step)."""

    def start(self, rng: np.random.Generator, jitter: bool) -> Any:
        """See the class docstring."""

    def step(self, rng: np.random.Generator, state: Any) -> Tuple[Any, float]:
        """See the class docstring."""

    def row(self, state: Any, rng: np.random.Generator) -> np.ndarray:
        """See the class docstring."""


def run_sampler(
    ctl: ChainRun,
    sampler: Any,
    parts: Dict[str, Any],
    *,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Any,
    default_burnin: int,
) -> Tuple[List[np.ndarray], float]:
    """Kept rows of every chain and the mean acceptance rate. A sampler with
    an ``adapt(rate, state, i)`` method is tuned during the burn-in only; one
    with ``keep(state)`` sees every kept state, for posterior means of
    quantities too many to store."""
    ctl.setup(
        parts,
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=default_burnin,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    adapt = getattr(sampler, "adapt", None)
    keep = getattr(sampler, "keep", None)
    pieces, rates = [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        state = ctl.starts[c]
        if state is None:
            state = sampler.start(rng, ctl.chains > 1)
        burn = []
        for i in range(ctl.burnin):
            state, acc = sampler.step(rng, state)
            if adapt is not None:
                state = adapt(acc, state, i)
            if ctl.keep_burnin:
                burn.append(sampler.row(state, rng))
        rows, total = [], 0.0
        for _ in range(ctl.draws):
            for _ in range(ctl.thin):
                state, acc = sampler.step(rng, state)
                total += acc
            rows.append(sampler.row(state, rng))
            if keep is not None:
                keep(state)
        rate = total / max(ctl.draws * ctl.thin, 1)
        pieces.append(np.array(rows, dtype=float))
        rates.append(rate)
        ctl.end(
            c, state, burn=np.array(burn, dtype=float) if burn else None, accept=rate
        )
    return pieces, float(np.mean(rates))


__all__ = ["Sampler", "run_sampler"]
