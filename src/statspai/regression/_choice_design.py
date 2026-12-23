"""Case-specific variables and alternative constants for ``sp.clogit``.

Stata ``cmclogit`` (and the older ``asclogit``) take, besides the
alternative-specific regressors, an alternative identifier and
case-specific variables (``casevars()``), and add alternative-specific
constants. In the conditional logit those are interactions of the
non-base alternative dummies with the case variables and with one: this
module builds those columns, so the fit itself is the ordinary
conditional logit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._term_names import INTERCEPT
from ..exceptions import MethodIncompatibility

__all__ = ["expand_choice_design", "build_choice_columns"]


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(float(a) == float(b))
    except (TypeError, ValueError):
        return str(a) == str(b)


def build_choice_columns(
    frame: pd.DataFrame, state: Dict[str, Any]
) -> Tuple[np.ndarray, List[str]]:
    """The design matrix of a ``clogit(alt=...)`` fit on ``frame``."""
    alt = state["alt"]
    cols: List[np.ndarray] = []
    names: List[str] = []
    for v in state["alt_vars"]:
        cols.append(frame[v].to_numpy(dtype=float))
        names.append(v)
    a = frame[alt].to_numpy()
    for lev in state["levels"]:
        if _same(lev, state["base"]):
            continue
        dummy = np.array([_same(v, lev) for v in a], dtype=float)
        for cv in state["case_vars"]:
            cols.append(dummy * frame[cv].to_numpy(dtype=float))
            names.append(f"{lev}:{cv}")
        if state["constants"]:
            cols.append(dummy)
            names.append(f"{lev}:{INTERCEPT}")
    gone = set(state.get("omitted", ()))  # collinear terms the fit left out
    if gone:
        cols = [c for c, nm in zip(cols, names) if nm not in gone]
        names = [nm for nm in names if nm not in gone]
    X = np.column_stack(cols) if cols else np.zeros((len(frame), 0))
    return X, names


def expand_choice_design(
    data: pd.DataFrame,
    y: str,
    group: str,
    alt: str,
    alt_vars: Sequence[str],
    case_vars: Optional[Sequence[str]],
    base: Any,
    constants: bool,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Add the case-variable interactions and alternative constants.

    Returns the frame with the new columns, the full regressor list and the
    state ``sp.margins`` needs to rebuild the design.
    """
    case_vars = [case_vars] if isinstance(case_vars, str) else list(case_vars or [])
    needed = [y, group, alt] + list(alt_vars) + case_vars
    missing = [c for c in dict.fromkeys(needed) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"clogit: column(s) {missing} are not in data.",
            recovery_hint="Check alt=, case_vars= and the regressors.",
        )
    frame = data.dropna(subset=list(dict.fromkeys(needed))).copy()
    if frame.duplicated([group, alt]).any():
        raise MethodIncompatibility(
            f"clogit: an alternative appears twice within a {group!r} case.",
            recovery_hint="Each case needs one row per alternative.",
        )
    for cv in case_vars:
        varies = frame.groupby(group)[cv].nunique(dropna=False) > 1
        if varies.any():
            raise MethodIncompatibility(
                f"clogit: case_vars {cv!r} varies within case "
                f"{varies[varies].index[0]!r}; a case-specific variable is "
                "constant within each case.",
                recovery_hint="Pass it among the alternative-specific "
                "regressors (formula / x=) instead.",
            )
    levels = sorted(pd.unique(frame[alt]).tolist(), key=lambda v: (str(type(v)), v))
    if base is None:
        # Stata cmclogit: the first alternative in sort order
        base = levels[0]
    elif not any(_same(base, lev) for lev in levels):
        raise MethodIncompatibility(
            f"clogit: base={base!r} is not an alternative of {alt!r}; "
            f"alternatives are {levels}.",
            recovery_hint="Pass one of the listed alternatives.",
        )
    else:
        base = next(lev for lev in levels if _same(base, lev))
    state: Dict[str, Any] = {
        "alt": alt,
        "levels": levels,
        "base": base,
        "case_vars": case_vars,
        "alt_vars": list(alt_vars),
        "constants": bool(constants),
        "group": group,
        "y": y,
    }
    X, names = build_choice_columns(frame, state)
    clash = [n for n in names[len(alt_vars) :] if n in data.columns]
    if clash:
        raise MethodIncompatibility(
            f"clogit: generated column name(s) {clash} already exist in data.",
            recovery_hint="Rename those columns.",
        )
    for j, nm in enumerate(names[len(alt_vars) :], start=len(alt_vars)):
        frame[nm] = X[:, j]
    state["names"] = names
    return frame, names, state
