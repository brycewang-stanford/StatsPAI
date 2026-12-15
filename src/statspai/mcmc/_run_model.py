"""Run a model object of :mod:`statspai.mcmc._models` through its chains and
assemble the result (``sp.bayes_cox``, ``sp.bayes_ordered_treatment``)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._chains import ChainRun
from ._core import spawn_rngs
from ._results import posterior_table


def run_model(
    ctl: ChainRun,
    mdl: Any,
    key: Mapping[str, Any],
    *,
    cls: Any,
    model: str,
    formula: str,
    prior: Dict[str, Any],
    info: Dict[str, Any],
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Optional[int],
    level: float,
    default_burnin: int = 2000,
) -> Any:
    """Sample every chain with ``mdl.sample`` and build a ``cls`` result."""
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    ctl.setup(
        dict(key),
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=default_burnin,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=bool(mdl.exact_continuation),
        init_names=mdl.names,
        support=lambda row: bool(np.isfinite(mdl.log_kernel(mdl.to_u(row[None])[0]))),
        support_text="the starting values must have a finite posterior density",
    )
    pieces: List[np.ndarray] = []
    accepts: List[float] = []
    extras: Dict[str, List[Any]] = {}
    for c in range(ctl.chains):
        ctl.begin(c)
        start = ctl.starts[c]
        if start is not None and not ctl.continuing:
            start = mdl.to_u(np.asarray(start, dtype=float)[None])[0]
        elif start is not None:
            start = np.asarray(ctl.prev_state(c), dtype=float)
        out = mdl.sample(ctl.rngs[c], ctl.n_iter, jitter=ctl.chains > 1, start=start)
        keep = slice(ctl.burnin, ctl.n_iter, ctl.thin)
        pieces.append(out["draws"][keep])
        accepts.append(float(out["accept"]))
        for k, v in out["extras"].items():
            extras.setdefault(k, []).append(v)
        ctl.end(
            c,
            out["state"],
            start=np.asarray(out["start"], dtype=float),
            burn=out["draws"][: ctl.burnin] if ctl.burnin else None,
            accept=accepts[-1],
        )
    prev = ctl.prev
    arr = ctl.stack(
        pieces,
        None if prev is None else prev.draws.to_numpy(),
        None if prev is None else prev.chain,
    )
    d_df = pd.DataFrame(arr, columns=mdl.names)
    idx = ctl.chain_index()
    table, diag = posterior_table(d_df, idx, ctl.chains, level)
    info = {**info, **{k: float(np.mean(v)) for k, v in extras.items()}}
    res = cls(
        model=model,
        formula=formula,
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=idx,
        n_obs=mdl.n,
        n_draws=len(d_df),
        burnin=burnin,
        thin=ctl.thin,
        chains=ctl.chains,
        sampler=mdl.sampler,
        acceptance_rate=ctl.rate(
            float(np.mean(accepts)), None if prev is None else prev.acceptance_rate
        ),
        prior=prior,
        level=level,
        model_info=info,
        diagnostics_info=diag,
        _model=mdl,
        _seed=seed,
    )
    ctl.attach(res, mdl.names, info)
    ctl.done(diag["min_ess"], diag["max_split_rhat"])
    return res
