"""Assembly shared by the choice, mixture and scale-usage samplers: the
posterior table, the chain record and the convergence warning of a result."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np
import pandas as pd

from ..exceptions import ConvergenceWarning
from ._chains import ChainRun
from ._results import posterior_table
from .regress import BayesRegressResult


def assemble(
    cls: Type[BayesRegressResult],
    ctl: ChainRun,
    pieces: Sequence[np.ndarray],
    names: List[str],
    *,
    level: float,
    burnin: int,
    info: Dict[str, Any],
    watch: Optional[Sequence[str]] = None,
    stacklevel: int = 3,
    **fields: Any,
) -> Any:
    """Build ``cls`` from the kept rows of every chain.

    ``watch`` limits the effective-sample-size warning to these
    parameters (all by default).
    """
    prev = ctl.prev
    rows = ctl.stack(
        pieces,
        None if prev is None else prev.draws.to_numpy(),
        None if prev is None else prev.chain,
    )
    draws = pd.DataFrame(rows, columns=names)
    chain = ctl.chain_index()
    table, diag = posterior_table(draws, chain, ctl.chains, level)
    res = cls(
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=draws,
        chain=chain,
        n_draws=len(draws),
        burnin=burnin,
        thin=ctl.thin,
        chains=ctl.chains,
        level=level,
        model_info=info,
        diagnostics_info=diag,
        **fields,
    )
    ctl.attach(res, names, info)
    ess = table["ess"] if watch is None else table["ess"].loc[list(watch)]
    low, rhat = float(ess.min()), float(diag["max_split_rhat"])
    diag["min_ess"] = low
    ctl.done(low, rhat)
    msgs = []
    if low < 100:
        msgs.append(f"effective sample size is {low:.0f} for '{ess.idxmin()}'")
    if np.isfinite(rhat) and rhat > 1.05:
        msgs.append(f"split potential scale reduction factor is {rhat:.3f}")
    if msgs:
        text = (
            "The chain may not have converged or mixes slowly: "
            + "; ".join(msgs)
            + ". Increase draws / burnin or thin the chain."
        )
        diag["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=stacklevel)
    return res


__all__ = ["assemble"]
