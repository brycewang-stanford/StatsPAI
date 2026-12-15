"""Covariate imbalance before and after matching, averaged over matched sets.

Haviland, Nagin and Rosenbaum [@haviland2007combining] compare a covariate
between treated and control units twice, on one scale: the difference of the
two means in the whole sample, and the average over matched sets of the
within-set difference, both divided by the standard deviation of the sample
*before* matching. Guo's Stata program ``imbalance`` (SSC) computes the same two
numbers; it was run as a black box on shared data.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["matched_set_balance", "MatchedSetBalanceResult"]

_WEIGHTS = ("equal", "treated", "control", "precision")


class MatchedSetBalanceResult(ResultProtocolMixin):
    """Result of :func:`sp.matched_set_balance`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per covariate: ``dx`` and ``dxm`` (absolute standardized
        differences before and after matching), ``diff_before``,
        ``diff_after`` (signed, in the units of the covariate) and ``sd``.
    model_info : dict
        Numbers of sets, of matched and unmatched rows, and the weighting.

    Examples
    --------
    >>> import pandas as pd, statspai as sp
    >>> df = pd.DataFrame({"d": [1, 0, 1, 0], "x": [1.0, 2.0, 3.0, 5.0],
    ...                    "set": [1, 1, 2, 2]})
    >>> res = sp.matched_set_balance(df, "d", ["x"], strata="set")
    >>> isinstance(res, sp.MatchedSetBalanceResult)
    True
    >>> float(res.table.loc["x", "diff_after"])
    -1.5
    """

    _citation_keys = ("haviland2007combining",)

    def __init__(self, table: pd.DataFrame, info: Dict[str, Any]) -> None:
        self.table = table
        self.model_info = info

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """The table with the covariate names as a column."""
        return self.table.reset_index()

    def summary(self) -> str:
        """Text table of the absolute standardized differences."""
        i = self.model_info
        return "\n".join(
            [
                "Covariate imbalance before (dx) and after (dxm) matching",
                "=" * 66,
                self.table.to_string(float_format=lambda v: f"{v:.4f}"),
                "",
                f"{i['n_sets']} matched sets, {i['n_matched']} matched rows, "
                f"{i['n_unmatched']} rows outside the sets; "
                f"set weights: {i['set_weights']}",
            ]
        )


@_expands_categorical("covariates")
def matched_set_balance(
    data: pd.DataFrame,
    treat: str,
    covariates: List[str],
    strata: str,
    *,
    set_weights: str = "equal",
) -> MatchedSetBalanceResult:
    """Standardized covariate differences before and after matching, by matched set.

    ``dx = |mean_t - mean_c| / S`` compares the groups before matching.
    ``dxm`` is the weighted average over matched sets of the within-set
    difference ``mean_t(s) - mean_c(s)``, in absolute value, divided by the
    same ``S = sqrt((sd_t^2 + sd_c^2) / 2)`` of the sample before matching,
    so matching cannot improve the number by changing the spread
    [@haviland2007combining]. This suits variable-ratio and full matching,
    where a plain difference of matched means weights sets by their size.

    Parameters
    ----------
    data : pandas.DataFrame
        The whole sample before matching, one row per unit.
    treat : str
        0/1 treatment.
    covariates : list of str
        Covariates to check. Categorical columns are expanded.
    strata : str
        Matched-set identifier; missing for the units that were not matched,
        which enter ``dx`` and ``S`` only. A set without both a treated and a
        control unit is ignored. Call :func:`sp.full_match` or
        :func:`sp.match` for the sets.
    set_weights : {'equal', 'treated', 'control', 'precision'}, default 'equal'
        Weight of a set in ``dxm``: one; its number of treated units (the
        effect on the treated); its number of controls; or ``n_t n_c / (n_t +
        n_c)``. ``'equal'`` is Stata ``imbalance``. ``'equal'`` and
        ``'treated'`` coincide when every set holds one treated unit, as in
        the 1-to-k matching of the original paper, and differ after full
        matching.

    Returns
    -------
    MatchedSetBalanceResult
        ``.table``, ``.summary()``, ``.tidy()``.

    Notes
    -----
    SSC ``imbalance`` treats the rows with a *missing* set identifier as one
    more matched set. They are left out here; run the program on the matched
    rows, or give those rows a common identifier, to compare the two.

    References
    ----------
    [@haviland2007combining]

    Examples
    --------
    >>> import pandas as pd, statspai as sp
    >>> df = pd.DataFrame({"d": [1, 0, 0, 1, 0, 0],
    ...                    "x": [2.0, 1.0, 2.0, 4.0, 4.0, 0.0],
    ...                    "set": [1, 1, 1, 2, 2, None]})
    >>> res = sp.matched_set_balance(df, "d", ["x"], strata="set")
    >>> res.table[["dx", "dxm"]].round(4).values.tolist()
    [[0.7972, 0.1594]]
    """
    covariates = list(covariates)
    check_columns(
        data,
        {"treat": treat, "covariates": covariates, "strata": strata},
        function="sp.matched_set_balance",
    )
    if set_weights not in _WEIGHTS:
        raise MethodIncompatibility(
            f"matched_set_balance: set_weights must be one of {list(_WEIGHTS)}; "
            f"got {set_weights!r}."
        )
    frame = data[[treat, *covariates]].assign(_set=data[strata].to_numpy())
    frame = frame.loc[data[[treat, *covariates]].notna().all(axis=1).to_numpy()]
    d = frame[treat].to_numpy(dtype=float)
    if not np.isin(d, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"matched_set_balance: {treat!r} must be 0/1.",
            recovery_hint="Recode the treatment, or compare two levels at a time.",
        )
    if min((d == 1).sum(), (d == 0).sum()) < 2:
        raise DataInsufficient(
            "matched_set_balance: the standard deviation before matching needs "
            "two treated and two control units.",
            recovery_hint="Pass the whole sample, not the matched sets only.",
        )
    X = frame[covariates].to_numpy(dtype=float)
    codes, _ = pd.factorize(frame["_set"])
    matched = codes >= 0
    size = int(codes.max()) + 1 if matched.any() else 0
    n_t = np.bincount(codes[matched], weights=d[matched], minlength=size)
    n_c = np.bincount(codes[matched], weights=1.0 - d[matched], minlength=size)
    usable = (n_t > 0) & (n_c > 0)
    if not usable.any():
        raise DataInsufficient(
            f"matched_set_balance: no set in {strata!r} holds both a treated and "
            "a control unit.",
            recovery_hint="Check that strata= identifies matched sets.",
        )
    nt, nc = n_t[usable], n_c[usable]
    weight = {
        "equal": np.ones(len(nt)),
        "treated": nt,
        "control": nc,
        "precision": nt * nc / (nt + nc),
    }[set_weights]
    rows = []
    for j in range(X.shape[1]):
        x = X[:, j]
        x1, x0 = x[d == 1], x[d == 0]
        sd = float(np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2))
        before = float(x1.mean() - x0.mean())
        sum_t = np.bincount(codes[matched], (x * d)[matched], minlength=size)
        sum_c = np.bincount(codes[matched], (x * (1 - d))[matched], minlength=size)
        gaps = sum_t[usable] / nt - sum_c[usable] / nc
        after = float(weight @ gaps / weight.sum())
        flat = sd <= 1e-12 * max(float(np.abs(x).max()), 1e-300)
        rows.append(
            (
                np.nan if flat else abs(before) / sd,
                np.nan if flat else abs(after) / sd,
                before,
                after,
                sd,
            )
        )
    table = pd.DataFrame(
        rows,
        index=pd.Index(covariates, name="variable"),
        columns=["dx", "dxm", "diff_before", "diff_after", "sd"],
    )
    in_sets = int((n_t + n_c)[usable].sum())
    info = {
        "n_obs": len(d),
        "n_sets": int(usable.sum()),
        "n_sets_one_sided": int((~usable).sum()),
        "n_matched": in_sets,
        "n_unmatched": len(d) - in_sets,
        "set_weights": set_weights,
    }
    return MatchedSetBalanceResult(table, info)
