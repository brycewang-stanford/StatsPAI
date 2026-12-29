"""One-choice-per-case data for the likelihood estimators of this family.

``prepare_choice`` turns a long-format frame (one row per case and
alternative) into the arrays ``case x alternative`` that ``sp.hevlogit`` and
``sp.score_test`` work on. It refuses what would silently change the sample:
cases without exactly one choice are dropped with a warning, as Stata's
``cmclogit`` does.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._ml_engine import group_constant

__all__ = ["ChoiceData", "prepare_choice", "to_cube"]


class ChoiceData(NamedTuple):
    """Cases in the order of their sorted identifier."""

    names: List[str]  #: columns of the design
    X: np.ndarray  #: (cases, alternatives, columns); 0 where unavailable
    present: np.ndarray  #: (cases, alternatives)
    chosen: np.ndarray  #: position of the chosen alternative
    levels: List[Any]  #: alternatives, in sort order
    frame: pd.DataFrame  #: the estimation sample, one row per alternative
    case_code: np.ndarray  #: row -> case
    alt_code: np.ndarray  #: row -> alternative
    clusters: Optional[np.ndarray]  #: one label per case
    state: Dict[str, Any]  #: what rebuilds the design on new data


def to_cube(
    X: np.ndarray, case_code: np.ndarray, alt_code: np.ndarray, n: int, J: int
) -> np.ndarray:
    """Rows of a long matrix placed in a ``(case, alternative, column)`` array."""
    cube = np.zeros((n, J, X.shape[1]))
    cube[case_code, alt_code] = X
    return cube


def _complete_cases(df: pd.DataFrame, y: str, group: str, who: str) -> pd.DataFrame:
    values = df[y].to_numpy(dtype=float)
    if not np.isin(values, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"{who}: {y!r} must be 1 for the chosen alternative and 0 for the "
            "others.",
            recovery_hint="Recode the choice as 0/1.",
        )
    g = df.groupby(group, sort=False)[y]
    ok = ((g.transform("sum") == 1) & (g.transform("size") > 1)).to_numpy()
    if not ok.all():
        n_bad = int(df.loc[~ok, group].nunique())
        warnings.warn(
            f"{who}: {n_bad} case(s) dropped: no choice, several choices, or a "
            "single alternative.",
            UserWarning,
            stacklevel=4,
        )
    if not ok.any():
        raise DataInsufficient(
            f"{who}: no case has exactly one chosen alternative among two or " "more.",
            recovery_hint="Check group= and the choice variable.",
        )
    return df.loc[ok]


def prepare_choice(
    data: pd.DataFrame,
    y: str,
    names: Sequence[str],
    group: str,
    alt: str,
    case_vars: Optional[Sequence[str]],
    base: Any,
    alt_constants: bool,
    cluster: Optional[str],
    who: str,
) -> ChoiceData:
    """The arrays of a choice model with alternatives ``alt``."""
    from .._input_validation import require_finite
    from ..core.utils import refuse_label_columns
    from ._choice_design import expand_choice_design

    cv = [case_vars] if isinstance(case_vars, str) else list(case_vars or [])
    needed = list(
        dict.fromkeys([y, group, alt, *names, *cv] + ([cluster] if cluster else []))
    )
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns), context=who)
    refuse_label_columns(data, [y, *names, *cv], function=who)
    df = data[needed].dropna()
    require_finite(df, [y, *names, *cv], function=who)
    df = _complete_cases(df, y, group, who)
    df, cols, state = expand_choice_design(
        df, y, group, alt, list(names), cv, base, alt_constants
    )
    if not cols:
        raise MethodIncompatibility(
            f"{who}: the model has no regressor.",
            recovery_hint="Give alternative-specific variables, or keep "
            "alt_constants=True.",
        )
    case_code = pd.factorize(df[group], sort=True)[0]
    position = {lev: j for j, lev in enumerate(state["levels"])}
    alt_code = df[alt].map(position).to_numpy()
    order = np.lexsort((alt_code, case_code))
    df, case_code, alt_code = df.iloc[order], case_code[order], alt_code[order]
    n, J = int(case_code[-1]) + 1, len(position)
    X = df[cols].to_numpy(dtype=float)
    cube = to_cube(X, case_code, alt_code, n, J)
    present = np.zeros((n, J), bool)
    present[case_code, alt_code] = True
    picked = df[y].to_numpy(dtype=float) == 1.0
    chosen = np.zeros(n, int)
    chosen[case_code[picked]] = alt_code[picked]
    # only differences within a case identify a coefficient
    within = (cube - cube[np.arange(n), chosen][:, None, :])[present]
    scale = np.maximum(np.abs(X).max(axis=0), 1e-300)
    flat = [
        c for c, w, s in zip(cols, np.abs(within).max(axis=0), scale) if w <= 1e-12 * s
    ]
    if flat or _matrix_rank(within / scale) < len(cols):
        raise MethodIncompatibility(
            f"{who}: "
            + (
                f"{flat} do not vary within any case."
                if flat
                else "the regressors are collinear within cases."
            ),
            recovery_hint="A variable that is constant within cases belongs in "
            "case_vars=, which interacts it with the alternatives.",
            diagnostics={"constant_within_case": flat},
        )
    starts = np.flatnonzero(np.r_[True, case_code[1:] != case_code[:-1]])
    clusters = group_constant(df[cluster].to_numpy(), starts, who) if cluster else None
    return ChoiceData(
        cols,
        cube,
        present,
        chosen,
        list(position),
        df,
        case_code,
        alt_code,
        clusters,
        state,
    )
