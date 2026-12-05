"""Formula front end of ``sp.fracreg``.

The design is built by the shared formula engine (patsy plus the Stata /
R idioms of ``core.utils.create_design_matrices``), collinear columns are
omitted with a note, and the formula and factor levels are recorded so that
``sp.margins`` and ``predict(data)`` re-evaluate the design on new rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._term_names import INTERCEPT
from ..exceptions import ColumnNotFound


def formula_design(
    formula: str, data: pd.DataFrame, cluster: Optional[str]
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str], str, Dict[str, Any]]:
    """Return ``(rows, y, X, names, outcome, extra)`` for ``formula``.

    ``rows`` holds the rows of ``data`` the fit uses (complete in the
    formula's variables and in ``cluster``); ``extra`` carries the
    ``model_info`` / ``data_info`` entries the post-estimation tools read.
    """
    from ..core._collinear import drop_collinear
    from ..core.utils import create_design_matrices
    from ..postestimation._design import fitted_factor_levels

    frame = data
    if cluster is not None:
        if cluster not in data.columns:
            raise ColumnNotFound.from_missing(
                {"cluster": cluster}, list(data.columns), context="fracreg"
            )
        frame = data.loc[data[cluster].notna()]
    # rows are matched by position: the labels of ``data`` need not be unique
    y_df, X_df = create_design_matrices(formula, frame.reset_index(drop=True))
    rows = frame.iloc[np.asarray(X_df.index, dtype=int)]
    y = np.asarray(y_df, dtype=float).reshape(len(X_df), -1)[:, -1]
    outcome = str(y_df.columns[-1]) if hasattr(y_df, "columns") else "y"
    names = [INTERCEPT if str(c) == "Intercept" else str(c) for c in X_df.columns]
    X, names, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        names,
        "fracreg",
        formula=formula,
        design_info=getattr(X_df, "design_info", None),
    )
    extra: Dict[str, Any] = {
        "model_info": {"formula": formula, "omitted": omitted},
        "data_info": {"X": X, "y": y, "var_names": list(names)},
    }
    design_info = getattr(X_df, "design_info", None)
    if design_info is not None:
        levels = fitted_factor_levels(design_info, data.columns)
        if levels:
            extra["data_info"]["factor_levels"] = levels
    if len(rows) == len(y):
        extra["data_info"]["sample_index"] = rows.index
    return rows, y, X, list(names), outcome, extra
