"""Formula front end of the random-effects binary panel models.

``sp.panel_probit(data, formula="y ~ x + C(g) + x:z", id=...)`` builds the
design with the shared formula engine (patsy plus the Stata / R idioms of
``core.utils.create_design_matrices``), omits collinear columns with a
note, and records the formula and the factor levels, so that ``sp.margins``
re-evaluates the design (discrete changes for ``C(g)``, derivatives through
interactions) on the ``Pr(y=1 | u=0)`` scale, Stata's ``predict(pu0)``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._term_names import INTERCEPT
from ..exceptions import ColumnNotFound, MethodIncompatibility


def binary_formula_design(
    formula: str,
    data: pd.DataFrame,
    id_col: str,
    cluster: Optional[str],
    function: str,
) -> Tuple[pd.DataFrame, str, List[str], Dict[str, Any]]:
    """Return ``(frame, outcome, regressors, extra)`` for ``formula``.

    ``frame`` holds the panel id (and ``cluster``), the outcome and one
    column per design column except the intercept, which the
    random-effects fitter adds itself; ``extra`` carries the ``model_info``
    / ``data_info`` entries the post-estimation tools read.
    """
    from ..core._collinear import drop_collinear
    from ..core.utils import bar_block, create_design_matrices
    from ..postestimation._design import fitted_factor_levels

    if not isinstance(formula, str) or "~" not in formula:
        raise MethodIncompatibility(
            f"{function}: formula must be a string 'y ~ x1 + x2'; got {formula!r}.",
            recovery_hint="Write the model as 'y ~ x1 + C(g) + x1:x2'.",
        )
    if bar_block(formula) is not None:
        raise MethodIncompatibility(
            f"{function}: the random effect is the panel id (id=); a '|' "
            "block in the formula is not supported.",
            recovery_hint="Drop the '| ...' part and pass id=.",
        )
    keep = [id_col] + ([cluster] if cluster is not None and cluster != id_col else [])
    missing = [c for c in keep if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            {"id/cluster": missing[0]}, list(data.columns), context=function
        )
    frame = data.loc[data[keep].notna().all(axis=1)]
    # rows are matched by position: the labels of ``data`` need not be unique
    y_df, X_df = create_design_matrices(formula, frame.reset_index(drop=True))
    rows = frame.iloc[np.asarray(X_df.index, dtype=int)]
    y = np.asarray(y_df, dtype=float).reshape(len(X_df), -1)[:, -1]
    outcome = str(y_df.columns[-1]) if hasattr(y_df, "columns") else "y"
    names = [INTERCEPT if str(c) == "Intercept" else str(c) for c in X_df.columns]
    if INTERCEPT not in names:
        raise MethodIncompatibility(
            f"{function}: the random-effects model needs an intercept; the "
            "formula removes it.",
            recovery_hint="Drop '- 1' / '0 +' from the formula.",
        )
    X, names, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        names,
        function,
        formula=formula,
        design_info=getattr(X_df, "design_info", None),
    )
    j_const = names.index(INTERCEPT)
    regressors = [n for j, n in enumerate(names) if j != j_const]
    taken = set(keep) | {outcome}
    clash = [n for n in regressors if n in taken]
    if clash:
        raise MethodIncompatibility(
            f"{function}: design column(s) {clash} share a name with the "
            "outcome or the id / cluster column.",
            recovery_hint="Rename the column in the data.",
        )
    cols: Dict[str, Any] = {c: rows[c].to_numpy() for c in keep}
    cols[outcome] = y
    for j, n in enumerate(names):
        if j != j_const:
            cols[n] = X[:, j]
    fit_frame = pd.DataFrame(cols, index=rows.index)
    extra: Dict[str, Any] = {
        "model_info": {"formula": formula, "omitted": omitted},
        "data_info": {"sample_index": rows.index},
    }
    design_info = getattr(X_df, "design_info", None)
    if design_info is not None:
        levels = fitted_factor_levels(design_info, data.columns)
        if levels:
            extra["data_info"]["factor_levels"] = levels
    return fit_frame, outcome, regressors, extra
