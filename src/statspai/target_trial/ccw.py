"""
Clone-Censor-Weight (CCW) for sustained-treatment strategies.

When the target trial contrasts *sustained* treatment strategies
(e.g. "start statin at time 0 and continue forever" vs "never start"),
each person-time row in the observational data is compatible with
zero, one, or two strategies until they deviate. CCW solves this by:

1. **Clone** each subject once per compatible strategy.
2. **Censor** a clone at the moment they deviate from their assigned
   strategy.
3. **Re-weight** uncensored clones via IPCW: a pooled logistic model
   for remaining uncensored at each time, given the covariates at that
   time, and a weight equal to the cumulative product of the inverse
   fitted probabilities up to that time.

This removes the selection bias that artificial censoring would
otherwise introduce, as long as the censoring model captures all
time-varying confounders.

References
----------
hernan2016specifying
cain2010when
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility


@dataclass
class CloneCensorWeightResult(ResultProtocolMixin):
    """Cloned, censored and IP-of-censoring-weighted target-trial data.

    Produced by :func:`clone_censor_weight`. ``cloned_data`` holds one row
    per (id, time, strategy) surviving artificial censoring, with an
    ``_ipcw`` weight column; ``weights_summary`` reports the mean / min /
    max weight.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for sid in range(50):
    ...     for t in range(4):
    ...         rows.append({"id": sid, "time": t,
    ...                      "treat": int(rng.random() < 0.6),
    ...                      "age": 40 + rng.normal()})
    >>> df = pd.DataFrame(rows)
    >>> strategies = {
    ...     "always_treat": lambda g: g["treat"].to_numpy() == 1,
    ...     "never_treat": lambda g: g["treat"].to_numpy() == 0,
    ... }
    >>> res = sp.clone_censor_weight(df, id_col="id", time_col="time",
    ...                              treatment_col="treat", strategies=strategies)
    >>> type(res).__name__
    'CloneCensorWeightResult'
    >>> res.n_originals
    50
    >>> res.strategies
    ['always_treat', 'never_treat']
    """

    cloned_data: pd.DataFrame
    strategies: list[str]
    n_originals: int
    n_clones: int
    weights_summary: dict

    def __repr__(self) -> str:
        return (
            f"CloneCensorWeightResult(n_originals={self.n_originals}, "
            f"n_clones={self.n_clones}, strategies={self.strategies})"
        )


@accepts_aliases(time="time_col")
def clone_censor_weight(
    data: pd.DataFrame,
    id_col: str,
    time_col: str,
    treatment_col: str,
    strategies: dict[str, Callable[[pd.DataFrame], np.ndarray]],
    censor_covariates: Sequence[str] | None = None,
    stabilize: bool = True,
) -> CloneCensorWeightResult:
    """Clone-censor-weight each subject across target-trial strategies.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format (one row per subject-time).
    id_col, time_col, treatment_col : str
        Column names identifying subject, time, and treatment exposure.
    strategies : dict[str, Callable]
        Map strategy name → predicate taking a subject's DataFrame and
        returning a boolean np.ndarray (True where the observed
        treatment is *consistent* with the strategy at that time).
    censor_covariates : list[str], optional
        Covariates used to estimate IP-of-censoring weights after
        cloning. Defaults to all non-key columns. An empty list fits no
        censoring model and every weight is 1. Include ``time_col`` here
        for a time-specific censoring hazard.
    stabilize : bool, default True
        Use stabilized IPC weights (each factor multiplied by the pooled
        share of at-risk rows that remain uncensored).

    Notes
    -----
    Per strategy, every clone row up to and including its first deviation
    is at risk of artificial censoring (a clone that deviates at its
    first row is censored at time zero). A pooled logistic model of
    remaining uncensored on ``censor_covariates`` is fitted on those
    rows, and the weight of an uncensored row at time ``t`` is
    ``prod_{j <= t} 1 / P(C_j = 0 | L_j)`` over the clone's rows
    (``cole2008constructing``, appendix 1; equal to
    ``ipw::ipwtm(type = "cens", family = "binomial")``). The deviation rows
    are then dropped, so ``cloned_data`` holds the uncensored follow-up.
    ``_censored`` flags clones that are censored at some time.

    Before 1.43 the model was fitted on the uncensored rows only, with a
    clone-level "ever censored" outcome, and each row's weight was the
    inverse of that single probability (no cumulative product, and the
    clones censored at time zero did not enter the model); those weights
    did not correct for artificial censoring.

    Returns
    -------
    CloneCensorWeightResult
        ``cloned_data`` holds one row per (id, time, strategy) surviving
        artificial censoring, with an ``_ipcw`` weight column.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for sid in range(50):
    ...     for t in range(4):
    ...         rows.append({"id": sid, "time": t,
    ...                      "treat": int(rng.random() < 0.6),
    ...                      "age": 40 + rng.normal()})
    >>> df = pd.DataFrame(rows)
    >>> strategies = {
    ...     "always_treat": lambda g: g["treat"].to_numpy() == 1,
    ...     "never_treat": lambda g: g["treat"].to_numpy() == 0,
    ... }
    >>> res = sp.clone_censor_weight(df, id_col="id", time_col="time",
    ...                              treatment_col="treat", strategies=strategies)
    >>> res.n_originals
    50
    >>> res.strategies
    ['always_treat', 'never_treat']
    >>> "_ipcw" in res.cloned_data.columns
    True
    """
    from .ccw_internal import _artificial_censor, _compute_ipcw

    required = {id_col, time_col, treatment_col}
    if not required.issubset(data.columns):
        raise KeyError(f"data must contain columns {required}")

    long = data.sort_values([id_col, time_col]).reset_index(drop=True)
    clones_frames: list[pd.DataFrame] = []

    for strat_name, predicate in strategies.items():
        df_s = long.copy()
        df_s["_strategy"] = strat_name
        df_s["_consistent"] = False
        for subject_id, block in df_s.groupby(id_col, sort=False):
            mask = predicate(block)
            df_s.loc[block.index, "_consistent"] = mask
        df_s = _artificial_censor(df_s, id_col=id_col, time_col=time_col)
        clones_frames.append(df_s)

    cloned = pd.concat(clones_frames, ignore_index=True)

    if censor_covariates is None:
        censor_covariates = [
            c for c in data.columns if c not in {id_col, time_col, treatment_col}
        ]
    unusable = [
        c
        for c in censor_covariates
        if c in data.columns
        and (not pd.api.types.is_numeric_dtype(data[c]) or data[c].isna().any())
    ]
    if unusable:
        raise MethodIncompatibility(
            f"clone_censor_weight: censoring covariate(s) {unusable} are not "
            "numeric or have missing values.",
            recovery_hint="Name the covariates of the censoring model in "
            "censor_covariates= (the default is every column besides id, time "
            "and treatment), or code and complete these columns.",
            diagnostics={"columns": unusable},
        )

    cloned = _compute_ipcw(
        cloned,
        id_col=id_col,
        time_col=time_col,
        censor_covariates=list(censor_covariates),
        stabilize=stabilize,
    )

    _result = CloneCensorWeightResult(
        cloned_data=cloned,
        strategies=list(strategies.keys()),
        n_originals=data[id_col].nunique(),
        n_clones=int(cloned.shape[0]),
        weights_summary={
            "mean": float(cloned["_ipcw"].mean()),
            "max": float(cloned["_ipcw"].max()),
            "min": float(cloned["_ipcw"].min()),
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.target_trial.clone_censor_weight",
            params={
                "id_col": id_col,
                "time_col": time_col,
                "treatment_col": treatment_col,
                "strategies": list(strategies.keys()),
                "censor_covariates": (
                    list(censor_covariates) if censor_covariates else None
                ),
                "stabilize": stabilize,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
