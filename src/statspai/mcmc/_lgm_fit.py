"""Running the latent-field sampler for a public function."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ._chains import ChainRun
from ._core import spawn_rngs
from ._lgm import LatentGaussian
from ._lgm_mcmc import FieldSampler


def run_field(
    ctl: ChainRun,
    model: LatentGaussian,
    parts: Dict[str, Any],
    *,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Any,
    default_burnin: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Draws of ``theta`` and of the field for every chain, with the chain
    record in ``ctl``; the field draws of an earlier run come first."""
    ctl.setup(
        parts,
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=default_burnin,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=False,
    )
    sampler = FieldSampler(model)
    thetas, fields, rates = [], [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        state = ctl.starts[c]
        if state is None:
            state = sampler.start(rng, ctl.chains > 1)
        t, x, last, acc, burn = sampler.run(
            rng, state, ctl.burnin, ctl.draws, ctl.thin, ctl.keep_burnin
        )
        thetas.append(t)
        fields.append(x)
        rates.append(acc)
        ctl.end(c, last, burn=burn, accept=acc)
    return thetas, fields, float(np.mean(rates))


__all__ = ["run_field"]
