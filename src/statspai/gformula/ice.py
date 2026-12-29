"""
Iterative Conditional Expectation (ICE) parametric g-formula.

Given K time points with treatments A_0, ..., A_{K-1}, time-varying
confounders L_0, ..., L_{K-1}, and a scalar outcome Y, the ICE
estimator sequentially regresses Y on the history (A_k, L_k) under
the observed data distribution and recursively plugs in the
intervention of interest to obtain

    E[Y(a_0, ..., a_{K-1})] = E_{L_0} E_{L_1 | A_0 = a_0, L_0}
                              ... E[Y | hist, A_{K-1} = a_{K-1}].

Reference
---------
Bang, H. & Robins, J.M. (2005). "Doubly Robust Estimation in Missing
Data and Causal Inference Models." *Biometrics*, 61(4).
Hernan & Robins. *Causal Inference: What If*, ch. 21.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import require_complete
from .._result_serialize import ResultProtocolMixin
from ..core._critical import Z95
from ..core._linalg import lstsq as _lstsq


@dataclass
class ICEResult(ResultProtocolMixin):
    """Result of the iterative conditional expectation (ICE) g-formula.

    Returned by :func:`sp.gformula_ice_fn`. Holds the estimated mean
    outcome under the intervention ``strategy`` together with its
    standard error and confidence interval.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> l0 = rng.normal(size=n)
    >>> a0 = rng.binomial(1, 0.5, size=n)
    >>> l1 = 0.5 * l0 + 0.3 * a0 + rng.normal(size=n)
    >>> a1 = rng.binomial(1, 0.5, size=n)
    >>> y = (1.0 + 0.8 * a0 + 1.2 * a1 + 0.5 * l0 + 0.4 * l1
    ...      + rng.normal(size=n))
    >>> df = pd.DataFrame({"id": range(n), "L0": l0, "A0": a0,
    ...                    "L1": l1, "A1": a1, "Y": y})
    >>> res = sp.gformula_ice_fn(
    ...     df, id_col="id", time_col="id",
    ...     treatment_cols=["A0", "A1"],
    ...     confounder_cols=[["L0"], ["L1"]],
    ...     outcome_col="Y", treatment_strategy=[1, 1])
    >>> isinstance(res, sp.ICEResult)
    True
    >>> res.strategy
    [1, 1]
    """

    strategy: list
    value: float
    se: float
    ci: tuple[float, float]
    method: str = "parametric-g-formula-ICE"
    per_timepoint_means: list[float] | None = None
    #: The bootstrap replicates of ``value`` (``None`` without a bootstrap).
    #: Two fits with the same ``seed`` and data draw the same resamples, so
    #: their replicate-wise difference is a paired bootstrap of a contrast.
    bootstrap_draws: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> str:
        return (
            f"g-formula ICE (strategy={self.strategy})\n"
            f"  E[Y({self.strategy})] = {self.value:.4f} "
            f"(SE {self.se:.4f}, 95% CI [{self.ci[0]:.4f}, {self.ci[1]:.4f}])"
        )


@accepts_aliases(time="time_col")
def ice(
    data: pd.DataFrame,
    id_col: str,
    time_col: str,
    treatment_cols: Sequence[str],
    confounder_cols: Sequence[Sequence[str]] | Sequence[str],
    outcome_col: str,
    treatment_strategy: Any,
    bootstrap: int = 0,
    seed: int | None = None,
) -> ICEResult:
    """Parametric g-formula estimate of E[Y(a_0, ..., a_{K-1})].

    Parameters
    ----------
    data : pd.DataFrame
        Wide-format dataframe: one row per subject, with columns
        listed in ``treatment_cols``, ``confounder_cols``, and the
        scalar ``outcome_col``.
    id_col : str
    time_col : str
        Present for documentation / downstream hooks; ICE itself
        works on the wide-format table.
    treatment_cols : list[str]
        Treatment column at each time point, in order.
    confounder_cols : list[list[str]] | list[str]
        Confounders available at each time point. May be a flat list
        (same confounders at every time point) or a nested list
        (time-specific confounders). The regression at each time uses the
        whole history, so a column named again at a later time is counted
        once.
    outcome_col : str
        Terminal outcome measured at the end of follow-up.
    treatment_strategy : list | callable
        A static strategy: a sequence of treatment values (e.g.
        ``[1, 1, 1]`` = always-treat), a scalar applied at every time
        point, or a callable ``f(t)`` returning the value at time ``t``.
        Strategies that depend on the evolving covariate history are
        not supported here; use :func:`statspai.ltmle` with a callable
        regime for those.
    bootstrap : int, default 0
        Number of nonparametric bootstrap replicates for SE. 0 reports
        the analytic M-estimation sandwich: the K sequential OLS normal
        equations and the final mean are stacked, and the variance of
        the plug-in mean propagates each stage's coefficient uncertainty
        through the later-stage pseudo-outcomes (divisor ``n``; the
        interval is then Wald). Before 1.29 ``bootstrap=0`` reported
        ``sd(Y) / sqrt(n)`` -- the standard error of the *observed*
        outcome mean, unrelated to the g-formula estimate.
    seed : int, optional
        Random seed for bootstrap.

    Returns
    -------
    ICEResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> l0 = rng.normal(size=n)
    >>> a0 = rng.binomial(1, 0.5, size=n)
    >>> l1 = 0.5 * l0 + 0.3 * a0 + rng.normal(size=n)
    >>> a1 = rng.binomial(1, 0.5, size=n)
    >>> y = (1.0 + 0.8 * a0 + 1.2 * a1 + 0.5 * l0 + 0.4 * l1
    ...      + rng.normal(size=n))
    >>> df = pd.DataFrame({"id": range(n), "L0": l0, "A0": a0,
    ...                    "L1": l1, "A1": a1, "Y": y})
    >>> res = sp.gformula_ice_fn(
    ...     df, id_col="id", time_col="id",
    ...     treatment_cols=["A0", "A1"],
    ...     confounder_cols=[["L0"], ["L1"]],
    ...     outcome_col="Y", treatment_strategy=[1, 1])
    >>> isinstance(res, sp.ICEResult)
    True
    >>> res.strategy
    [1, 1]
    >>> bool(res.se > 0 and res.ci[0] < res.value < res.ci[1])
    True
    >>> print(res.summary())  # doctest: +SKIP
    """
    K = len(treatment_cols)
    if not isinstance(confounder_cols[0], (list, tuple)):
        flat = [str(c) for c in confounder_cols]
        conf: list[list[str]] = [list(flat) for _ in range(K)]
    else:
        conf = [list(c) for c in confounder_cols]
    # The regression at time k conditions on the whole history, so a column
    # listed again at a later time (a baseline covariate, or every column of
    # a flat list) is already there. Keeping the repeat makes the design
    # collinear and the sandwich singular.
    seen: set[str] = set()
    for k_, cols_ in enumerate(conf):
        conf[k_] = [c for c in dict.fromkeys(cols_) if c not in seen]
        seen.update(conf[k_])

    strategy = _resolve_strategy(treatment_strategy, K)
    require_complete(
        data,
        [outcome_col, *treatment_cols, *(c for cs in conf for c in cs)],
        function="gformula.ice",
        why="every period is fitted on the same people",
    )

    val = _ice_once(data, treatment_cols, conf, outcome_col, strategy)

    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        n = len(data)
        vals: list[float] = []
        for _ in range(bootstrap):
            idx = rng.integers(0, n, n)
            bd = data.iloc[idx].reset_index(drop=True)
            vals.append(_ice_once(bd, treatment_cols, conf, outcome_col, strategy))
        vals_arr = np.asarray(vals, dtype=float)
        se = float(vals_arr.std(ddof=1))
        ci = (
            float(np.quantile(vals_arr, 0.025)),
            float(np.quantile(vals_arr, 0.975)),
        )
    else:
        se = _ice_sandwich_se(data, treatment_cols, conf, outcome_col, strategy)
        ci = (val - Z95 * se, val + Z95 * se)

    _result = ICEResult(
        strategy=list(strategy),
        value=float(val),
        se=se,
        ci=(float(ci[0]), float(ci[1])),
        bootstrap_draws=vals_arr if bootstrap > 0 else None,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.gformula.ice",
            params={
                "id_col": id_col,
                "time_col": time_col,
                "treatment_cols": list(treatment_cols),
                "outcome_col": outcome_col,
                "bootstrap": bootstrap,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def gformula_ice(*args: Any, **kwargs: Any) -> ICEResult:
    """Alias for :func:`ice` to match Stata's gformula naming."""
    return ice(*args, **kwargs)


# --------------------------------------------------------------------------- #
#  Internal sequential regression
# --------------------------------------------------------------------------- #


def _ice_once(
    data: pd.DataFrame,
    treatment_cols: Sequence[str],
    confounder_cols: Sequence[Sequence[str]],
    outcome_col: str,
    strategy: Sequence[Any],
) -> float:
    df = data.copy()
    # pseudo outcome: start with Y_K = Y
    pseudo = df[outcome_col].to_numpy(dtype=float)
    K = len(treatment_cols)

    # Walk backwards from t=K-1 ... 0
    for t in reversed(range(K)):
        hist: list[str] = []
        for s in range(t + 1):
            hist.extend(confounder_cols[s])
            hist.append(treatment_cols[s])
        # Fit linear regression of pseudo on hist (+ intercept)
        X = df[hist].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(X)), X])
        beta, *_ = _lstsq(X, pseudo, rcond=None)

        # Plug-in the strategy's A_t value
        X_intervened = X.copy()
        # Column index of A_t in hist is (t-th A slot): count L's before + t A's
        a_offset = 1  # intercept
        col_idx = None
        for s in range(t):
            a_offset += len(confounder_cols[s]) + 1
        # after loop, a_offset points to L_t's start; add len(L_t) for A_t
        col_idx = a_offset + len(confounder_cols[t])
        a_t_val = strategy[t]
        X_intervened[:, col_idx] = a_t_val

        pseudo = X_intervened @ beta

    return float(pseudo.mean())


def _ice_designs(
    data: pd.DataFrame,
    treatment_cols: Sequence[str],
    confounder_cols: Sequence[Sequence[str]],
    strategy: Sequence[Any],
) -> Any:
    """Per-stage observed design X_t and intervened design X*_t."""
    K = len(treatment_cols)
    out = []
    for t in range(K):
        hist: list[str] = []
        for s_ in range(t + 1):
            hist.extend(confounder_cols[s_])
            hist.append(treatment_cols[s_])
        X = np.column_stack([np.ones(len(data)), data[hist].to_numpy(dtype=float)])
        a_offset = 1
        for s_ in range(t):
            a_offset += len(confounder_cols[s_]) + 1
        col_idx = a_offset + len(confounder_cols[t])
        X_star = X.copy()
        X_star[:, col_idx] = strategy[t]
        out.append((X, X_star))
    return out


def _ice_sandwich_se(
    data: pd.DataFrame,
    treatment_cols: Sequence[str],
    confounder_cols: Sequence[Sequence[str]],
    outcome_col: str,
    strategy: Sequence[Any],
) -> float:
    """Stacked-estimating-equation standard error of the ICE mean.

    Parameters ``beta_{K-1}, ..., beta_0`` (sequential OLS) and ``psi``.
    Stage ``t`` solves ``E[X_t (q_{t+1} - X_t beta_t)] = 0`` with
    ``q_K = Y`` and ``q_{t+1} = X*_{t+1} beta_{t+1}``; ``psi`` solves
    ``E[X*_0 beta_0 - psi] = 0``. The influence functions follow the
    triangular Jacobian backwards:
    ``IF_{beta_t} = M_t^{-1} [X_t e_t + E(X_t X*_{t+1}') IF_{beta_{t+1}}]``
    with ``M_t = E(X_t X_t')``, and
    ``IF_psi = X*_0 beta_0 - psi + E(X*_0)' IF_{beta_0}``.
    """
    designs = _ice_designs(data, treatment_cols, confounder_cols, strategy)
    K = len(treatment_cols)
    n = len(data)
    q = data[outcome_col].to_numpy(dtype=float)
    if_next = None  # IF of beta_{t+1}, shape (n, p_{t+1})
    X_star_next = None
    for t in reversed(range(K)):
        X, X_star = designs[t]
        beta = _lstsq(X, q, rcond=None)[0]
        resid = q - X @ beta
        M = X.T @ X / n
        rhs = X * resid[:, None]
        if if_next is not None:
            rhs = rhs + if_next @ (X_star_next.T @ X / n)
        if_t = np.linalg.solve(M, rhs.T).T
        q = X_star @ beta
        if_next, X_star_next = if_t, X_star
    psi = float(q.mean())
    if_psi = (q - psi) + if_next @ X_star_next.mean(axis=0)
    return float(np.sqrt(np.mean(if_psi**2) / n))


def _resolve_strategy(strategy: Any, K: int) -> list:
    if callable(strategy):
        return [strategy(t) for t in range(K)]
    if isinstance(strategy, (list, tuple, np.ndarray)):
        if len(strategy) != K:
            raise ValueError(f"strategy length {len(strategy)} != K={K}")
        return list(strategy)
    if isinstance(strategy, (int, float)):
        return [float(strategy)] * K
    raise TypeError("treatment_strategy must be list[int|float], callable, or scalar")
