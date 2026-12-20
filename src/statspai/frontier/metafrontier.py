"""
Metafrontier analysis (O'Donnell-Rao-Battese 2008).

Given ``K`` groups with potentially different technologies, fit a group
frontier per group and then solve for a *metafrontier* ``beta^*`` that
envelopes every fitted group frontier from above (for a production
frontier) or from below (for a cost frontier), while staying as close
as possible to each group's estimates.

Decomposition (production):
    TE_i^{meta}  =  TE_i^{group}  x  TGR_i
where
    TGR_i = exp(x_i' beta^{group(i)} - x_i' beta^{meta})   in  (0, 1]
is the technology-gap ratio between i's group frontier and the
metafrontier.

We implement the LP formulation (O'Donnell-Rao-Battese 2008, Eq. 13):

    minimise_{beta_meta}   sum_{i in pooled sample}  x_i' (beta_meta - beta^{k(i)})
    subject to             x_i' beta_meta  >=  x_i' beta^k   for all i, all k.

(Sum of *positive* gaps because the constraints force every difference
to be non-negative for production.)  For cost frontiers we flip the
inequality direction.

References
----------
O'Donnell, C.J., Rao, D.S.P. & Battese, G.E. (2008).  "Metafrontier
    frameworks for the study of firm-level efficiencies and technology
    ratios."  Empirical Economics 34, 231-255.
Battese, G.E., Rao, D.S.P. & O'Donnell, C.J. (2004).  "A Metafrontier
    Production Function for Estimation of Technical Efficiencies and
    Technology Gaps for Firms Operating Under Different Technologies."
    J. Productivity Analysis 21, 91-103.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._term_names import INTERCEPT
from ..exceptions import MethodIncompatibility
from . import _core as _fc
from .sfa import FrontierResult
from .sfa import frontier as _frontier


@dataclass
class MetafrontierResult(ResultProtocolMixin):
    """Container for a metafrontier fit.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2008)
    >>> rows = []
    >>> for g in ("A", "B"):
    ...     shift = 0.0 if g == "A" else 0.3      # group B has a higher frontier
    ...     for _ in range(40):
    ...         x1 = rng.normal(0, 1)
    ...         u = abs(rng.normal(0, 0.3))
    ...         v = rng.normal(0, 0.15)
    ...         y = 1.0 + shift + 0.5 * x1 + v - u
    ...         rows.append({"y": y, "x1": x1, "group": g})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.metafrontier(df, y="y", x=["x1"], group="group")
    >>> isinstance(res, sp.MetafrontierResult)
    True
    >>> sorted(res.beta_groups)
    ['A', 'B']
    >>> bool((res.tgr >= 0).all() and (res.tgr <= 1).all())
    True
    """

    beta_meta: pd.Series
    beta_groups: Dict[Any, pd.Series]
    group_frontiers: Dict[Any, FrontierResult]
    tgr: pd.Series  # technology-gap ratio per obs
    te_meta: pd.Series  # TE_meta per obs
    te_group: pd.Series  # TE_group per obs
    data_info: Dict[str, Any]
    lp_status: str

    def summary(self) -> str:
        lines = [
            "=" * 80,
            "Metafrontier (O'Donnell-Rao-Battese 2008)",
            "=" * 80,
            f"Groups        : {list(self.group_frontiers.keys())}",
            f"N observations: {self.data_info['n_obs']}",
            f"LP status     : {self.lp_status}",
            "",
            "Metafrontier coefficients:",
        ]
        lines.append(self.beta_meta.to_string())
        lines.append("")
        lines.append("Group-specific mean TGR / TE_group / TE_meta:")
        group_summary = pd.DataFrame(
            {
                "mean_tgr": self.tgr.groupby(self.data_info["group_vec"]).mean(),
                "mean_te_group": self.te_group.groupby(
                    self.data_info["group_vec"]
                ).mean(),
                "mean_te_meta": self.te_meta.groupby(
                    self.data_info["group_vec"]
                ).mean(),
            }
        )
        lines.append(group_summary.round(4).to_string())
        return "\n".join(lines)


def metafrontier(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    group: str,
    *,
    dist: str = "half-normal",
    cost: bool = False,
    te_method: str = "bc",
    lp_tol: float = 1e-7,
    envelope: str = "all",
    **frontier_kwargs: Any,
) -> MetafrontierResult:
    """Estimate a metafrontier across ``K`` groups.

    Parameters
    ----------
    data : pandas.DataFrame
    y, x, group : str / list of str
    dist : inefficiency distribution for the group-level frontiers.
    cost : bool, default False
    te_method : {'bc', 'jlms'}
    lp_tol : float, default 1e-7
        Primal / dual feasibility tolerance forwarded to HiGHS.  With
        thousands of constraints and floating-point group betas, HiGHS
        can declare numerical infeasibility on mathematically feasible
        problems; loosening ``lp_tol`` (e.g., ``1e-6``) typically
        recovers these cases.
    envelope : {'all', 'own'}, default 'all'
        Which envelopment constraints the LP imposes.

        * ``'all'`` -- ``x_i' beta_meta >= x_i' beta^k`` at every pooled
          observation ``i`` for every group ``k``: the metafrontier lies on
          or above each group frontier wherever any firm operates.
        * ``'own'`` -- ``x_i' beta_meta >= x_i' beta^{k(i)}`` only against
          observation ``i``'s own group frontier.  This is the constraint
          set of R ``metafrontier::metafrontier(objective = "lp")``, which
          its documentation attributes to O'Donnell, Rao & Battese (2008).

        The two coincide when the group frontiers do not cross inside the
        data; when they cross, ``'all'`` gives a (weakly) higher
        metafrontier and hence (weakly) lower technology-gap ratios.
    frontier_kwargs : forwarded to :func:`frontier` for each group
        (e.g., ``usigma``, ``vsigma``, ``emean``, ``vce``, ``cluster``).

    Returns
    -------
    :class:`MetafrontierResult`

    Notes
    -----
    .. versionchanged:: 1.61.0
        Estimates no longer depend on the units of the outcome or the
        covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2008)
    >>> rows = []
    >>> for g in ("A", "B"):
    ...     shift = 0.0 if g == "A" else 0.3      # group B has a higher frontier
    ...     for _ in range(40):
    ...         x1 = rng.normal(0, 1)
    ...         u = abs(rng.normal(0, 0.3))
    ...         v = rng.normal(0, 0.15)
    ...         y = 1.0 + shift + 0.5 * x1 + v - u
    ...         rows.append({"y": y, "x1": x1, "group": g})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.metafrontier(df, y="y", x=["x1"], group="group")
    >>> sorted(res.beta_groups)
    ['A', 'B']
    >>> "Metafrontier" in res.summary()
    True
    """
    check_columns(
        data, {"y": y, "x": list(x), "group": group}, function="sp.metafrontier"
    )
    if envelope not in ("all", "own"):
        raise MethodIncompatibility(
            f"envelope must be 'all' or 'own', got {envelope!r}."
        )
    required = [y] + list(x) + [group]
    df = data[list(dict.fromkeys(required))].dropna().copy()

    # ------------------------------------------------------------------
    # Step 1: fit a frontier per group.
    # ------------------------------------------------------------------
    group_ids = df[group].unique()
    group_frontiers: Dict[Any, FrontierResult] = {}
    beta_groups: Dict[Any, pd.Series] = {}
    for g in group_ids:
        sub = df[df[group] == g].copy()
        if len(sub) < len(x) + 3:
            raise ValueError(
                f"Group {g!r} has only {len(sub)} observations; need at "
                f"least {len(x) + 3}."
            )
        res = _frontier(
            sub,
            y=y,
            x=x,
            dist=dist,
            cost=cost,
            te_method=te_method,
            **frontier_kwargs,
        )
        group_frontiers[g] = res
        beta_groups[g] = res.params.loc[[INTERCEPT] + list(x)].copy()

    # ------------------------------------------------------------------
    # Step 2: assemble design matrices and solve the LP for beta_meta.
    # ------------------------------------------------------------------
    n = len(df)
    X = np.concatenate([np.ones((n, 1)), df[x].to_numpy(dtype=float)], axis=1)
    p = X.shape[1]

    # Each obs i has a group g(i): x_i' beta^{g(i)} is its own-group frontier.
    own_beta = np.vstack([beta_groups[g].to_numpy() for g in df[group].to_numpy()])
    own_frontier = np.einsum("ij,ij->i", X, own_beta)

    # Objective: min sum_i (x_i' beta_meta - own_frontier_i).
    # For cost (sign=+1), flip to min sum_i (own_frontier_i - x_i' beta_meta).
    if cost:
        c = -X.sum(axis=0)  # maximise x_i' beta_meta, which is min(-c'beta).
    else:
        c = X.sum(axis=0)  # minimise x_i' beta_meta.

    # Constraints: for every i and every group k, x_i' beta_meta  >= x_i' beta^k
    # (flip sign for cost).
    A_ub_rows = []
    b_ub_rows = []
    targets = (
        [own_frontier]
        if envelope == "own"
        else [X @ beta_groups[g].to_numpy() for g in group_ids]
    )
    for Xbk in targets:
        if cost:
            # x_i' beta_meta <= x_i' beta^k    =>    X @ beta_meta - Xbk <= 0
            A_ub_rows.append(X)
            b_ub_rows.append(Xbk)
        else:
            # x_i' beta_meta >= x_i' beta^k    =>    -X @ beta_meta + Xbk <= 0
            A_ub_rows.append(-X)
            b_ub_rows.append(-Xbk)
    A_ub = np.concatenate(A_ub_rows, axis=0)
    b_ub = np.concatenate(b_ub_rows, axis=0)

    # HiGHS applies lp_tol as an absolute tolerance, so solve in units where
    # the regressors and the frontier are near 1 (powers of two; no change
    # for ordinary log data).
    s_x = _fc.column_scales(X)
    c_y = _fc.unit_scale(float(np.std(b_ub)), 2.0**-5, 2.0**6)
    c, A_ub, b_ub = c / s_x, A_ub / s_x, b_ub / c_y

    # beta_meta unbounded; default bounds are (0, None), so override them.
    bounds = [(None, None)] * p

    lp_options = {
        "primal_feasibility_tolerance": lp_tol,
        "dual_feasibility_tolerance": lp_tol,
        "presolve": True,
    }
    lp = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options=lp_options,
    )
    # Near-infeasible retry: if HiGHS flags infeasibility at the tight
    # tolerance, try once more with a looser tolerance before raising.
    if not lp.success and lp_tol < 1e-5:
        lp_options_loose = dict(lp_options)
        lp_options_loose["primal_feasibility_tolerance"] = 1e-5
        lp_options_loose["dual_feasibility_tolerance"] = 1e-5
        lp_retry = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options=lp_options_loose,
        )
        if lp_retry.success:
            lp = lp_retry
    if not lp.success or lp.x is None:
        # Suggest a tolerance 10x looser than whatever the user passed,
        # capped at 1e-3 (below this the LP solution is not trustworthy).
        suggested_tol = min(max(lp_tol * 10.0, 1e-6), 1e-3)
        raise RuntimeError(
            f"Metafrontier LP failed: {lp.message}. "
            f"Try lp_tol={suggested_tol:.0e} (current: {lp_tol:.0e}), "
            f"check for near-collinear group betas, or reduce group count."
        )
    beta_meta_arr = lp.x * c_y / s_x
    beta_meta = pd.Series(
        beta_meta_arr, index=beta_groups[group_ids[0]].index, name="beta_meta"
    )

    # ------------------------------------------------------------------
    # Step 3: technology-gap ratios and meta-efficiencies.
    # ------------------------------------------------------------------
    meta_frontier_hat = X @ beta_meta_arr
    # TGR per obs: ratio of group frontier to meta frontier, in (0, 1].
    # Production (max output): TGR_i = exp(x_i'b^{k(i)} - x_i'b_meta).
    # Cost (min cost): the metafrontier lies *below* the group frontier,
    # so TGR_i = exp(x_i'b_meta - x_i'b^{k(i)}).
    gap = own_frontier - meta_frontier_hat
    if cost:
        gap = -gap
    tgr = np.exp(gap)
    tgr = np.clip(tgr, 0.0, 1.0)
    tgr_series = pd.Series(tgr, index=df.index, name="tgr")

    # TE_group = the BC efficiency from the group frontier, aligned to df rows.
    te_group_arr = np.empty(n)
    for g in group_ids:
        mask_df = df[group] == g
        res_g = group_frontiers[g]
        te_g = res_g.efficiency(method=te_method)
        te_group_arr[mask_df.to_numpy()] = te_g.values
    te_group_series = pd.Series(te_group_arr, index=df.index, name="te_group")
    te_meta_series = pd.Series(te_group_arr * tgr, index=df.index, name="te_meta")

    data_info = {
        "n_obs": n,
        "group_col": group,
        "group_vec": df[group].to_numpy(),
        "regressors": list(x),
        "dep_var": y,
        "envelope": envelope,
    }
    return MetafrontierResult(
        beta_meta=beta_meta,
        beta_groups=beta_groups,
        group_frontiers=group_frontiers,
        tgr=tgr_series,
        te_meta=te_meta_series,
        te_group=te_group_series,
        data_info=data_info,
        lp_status=str(lp.message),
    )


__all__ = ["metafrontier", "MetafrontierResult"]
