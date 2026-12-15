"""A formula's right-hand side that can be evaluated again on other rows.

Marginal effects and predictions set a covariate to one value for everybody.
Evaluating the formula afresh on such a frame loses the factor levels and the
memory of stateful transforms (``center(x)``, ``poly(x, 2)``); patsy's design
information keeps both.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.utils import _coerce_string_extension_dtypes, create_design_matrices
from ..exceptions import MethodIncompatibility

_CONSTANT = ("Intercept", "const")


def design_names(X: pd.DataFrame) -> List[str]:
    """Column names with Stata's ``_cons`` for the intercept."""
    return ["_cons" if str(c) in _CONSTANT else str(c) for c in X.columns]


def rebuild(
    rhs: str, info: Optional[Any], frame: pd.DataFrame, who: str
) -> pd.DataFrame:
    """Design of ``rhs`` on ``frame``: by ``info`` (a patsy ``DesignInfo``)
    when the fit had one, otherwise by evaluating the formula. Rows with a
    missing term are left out, as at the fit."""
    if info is None:
        one = "_one_"
        _, X = create_design_matrices(f"{one} ~ {rhs}", frame.assign(**{one: 1.0}))
        assert isinstance(X, pd.DataFrame)
        return X  # carries design_info when patsy built it
    from patsy import PatsyError, build_design_matrices

    try:
        return pd.DataFrame(
            build_design_matrices(
                [info],
                _coerce_string_extension_dtypes(frame, info),
                return_type="dataframe",
            )[0]
        )
    except (PatsyError, KeyError, NameError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{who}: the new rows do not reproduce the fitted design ({exc}).",
            recovery_hint="Give every covariate of the formula, with factor "
            "levels seen in the estimation sample.",
        ) from exc


def first_design(rhs: str, frame: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[Any]]:
    """The design on the estimation sample and what is needed to rebuild it."""
    X = rebuild(rhs, None, frame, "")
    return X, getattr(X, "design_info", None)


def columns_of(X: pd.DataFrame, names: List[str], who: str) -> np.ndarray:
    """The columns ``names`` of ``X``, in that order."""
    have = design_names(X)
    lost = [c for c in names if c not in have]
    if lost:
        raise MethodIncompatibility(
            f"{who}: newdata does not produce the fitted design columns {lost}.",
            recovery_hint="Use factor levels seen in the estimation sample.",
            diagnostics={"design_columns": have},
        )
    return np.asarray(X, dtype=float)[:, [have.index(c) for c in names]]
