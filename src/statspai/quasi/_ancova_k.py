"""ANCOVA with more than two groups: the joint F test of the group effect.

Backs :func:`statspai.ancova` when ``group`` has three or more levels and
no ``group_value`` picks a treated level. The model is ``outcome ~ i.group
+ covariates``; the headline is the Wald F test that every group dummy is
zero, which with ``robust='nonrobust'`` is the partial F of the group term
in Stata's ``anova outcome i.group c.covariate`` and otherwise Stata's
``regress ..., vce(robust)`` followed by ``testparm i.group``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..core.results import CausalResult


def _sorted_levels(col: pd.Series) -> List[Any]:
    levels = list(pd.unique(col.dropna()))
    try:
        return sorted(levels)
    except TypeError:
        return sorted(levels, key=str)


def fit_k_groups(
    data: pd.DataFrame,
    *,
    outcome: str,
    group: str,
    covariates: Sequence[str],
    robust: str,
    cluster: Optional[str],
    alpha: float,
    term: Any,
    unique_col: Any,
) -> CausalResult:
    """Fit ``outcome ~ group dummies + covariates`` and test the dummies."""
    from ..regression import regress

    levels = _sorted_levels(data[group])
    reference = levels[0]
    work = data.copy()
    dummies: List[str] = []
    for i, level in enumerate(levels[1:], start=1):
        name = unique_col(work, f"_sp_group{i}")
        work[name] = np.where(
            data[group].isna(), np.nan, (data[group] == level).astype(float)
        )
        dummies.append(name)
    rhs = dummies + [
        term(c, not pd.api.types.is_numeric_dtype(work[c])) for c in covariates
    ]
    formula = f"{outcome} ~ " + " + ".join(rhs)
    fit = regress(formula, data=work, robust=robust, cluster=cluster)
    wald = fit.test(" = ".join(dummies) + " = 0")
    q = int(wald["df1"])
    if q < len(dummies):
        raise RuntimeError(
            "ancova: some group dummies are collinear with the covariates, "
            "so the group effect is not identified."
        )
    tidy = fit.tidy(conf_level=1.0 - alpha).set_index("term")
    rows = tidy.loc[
        dummies, ["estimate", "std_error", "p_value", "conf_low", "conf_high"]
    ]
    rows.index = [f"{lv} vs {reference}" for lv in levels[1:]]
    rows.index.name = "contrast"
    model_info = {
        "design": "ANCOVA (k groups)",
        "group_column": group,
        "levels": levels,
        "reference_level": reference,
        "covariates": list(covariates),
        "robust": robust,
        "formula": formula,
        "F": float(wald["statistic"]),
        "df_num": q,
        "df_denom": wald["df2"],
        "distribution": wald["distribution"],
        "headline": "joint test that every group mean, adjusted for the "
        "covariates, equals the reference group's; se and ci are not "
        "defined for it (NaN). The adjusted contrasts are in detail.",
        "assumptions": [
            "Common slopes: the covariate effects are the same in every group.",
            "Correct functional form (linear, additive covariate adjustment).",
        ],
    }
    return CausalResult(
        method="ANCOVA (k groups)",
        estimand="F (group effect)",
        estimate=float(wald["statistic"]),
        se=float("nan"),
        pvalue=float(wald["pvalue"]),
        ci=(float("nan"), float("nan")),
        alpha=alpha,
        n_obs=int(fit.data_info.get("nobs", len(work))),
        detail=rows.reset_index(),
        model_info=model_info,
    )
