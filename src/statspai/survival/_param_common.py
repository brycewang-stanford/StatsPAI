"""Input handling and prediction shared by :func:`sp.stintreg`,
:func:`sp.mestreg` and :func:`sp.discrete_hazard`."""

from __future__ import annotations

import re
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import require_columns, require_finite
from ..exceptions import DataInsufficient, MethodIncompatibility

INTERCEPT = "_cons"
_SURV = re.compile(r"^\s*Surv\s*\(([^()]*)\)\s*$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def split_formula(formula: str, function: str) -> Tuple[List[str], str]:
    """Left-hand column names and the right-hand side of a formula whose
    left side is ``a``, ``a + b`` or ``Surv(a, b[, c])``."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise MethodIncompatibility(
            f"{function}: formula must be a string with one '~', got {formula!r}."
        )
    lhs, rhs = formula.split("~")
    m = _SURV.match(lhs)
    names = [v.strip() for v in (m.group(1).split(",") if m else lhs.split("+"))]
    if not all(_NAME.match(v) for v in names):
        raise MethodIncompatibility(
            f"{function}: cannot read the left-hand side {lhs.strip()!r}.",
            recovery_hint="Name plain columns: 'a ~ x', 'a + b ~ x' or "
            "'Surv(a, b) ~ x'.",
        )
    return names, rhs.strip()


def expand_rhs(
    rhs: str, data: pd.DataFrame, function: str
) -> Tuple[pd.DataFrame, List[str]]:
    """Columns of a right-hand side (``x1 + C(g) + I(x1**2)``) added to a
    copy of ``data``; rows with a missing regressor are left out."""
    from ..core.utils import formula_to_columns

    if rhs in ("", "1"):
        return data, []
    if re.search(r"(^|[+\s])(0|-\s*1)(\s*$|\s*\+)", rhs):
        raise MethodIncompatibility(
            f"{function}: the model always has a constant; drop the '0' / '-1' "
            "from the formula."
        )
    one = "_one_"
    while one in data.columns:
        one = "_" + one
    # by position: the index of the data may repeat
    plain = data.reset_index(drop=True).assign(**{one: 1.0})
    frame, _, names = formula_to_columns(f"{one} ~ {rhs}", plain)
    frame = frame.drop(columns=[one])
    frame.index = data.index[frame.index]
    return frame, names


def as_list(value: Any) -> List[str]:
    """``None`` / a name / a list of names as a list."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def numeric_columns(
    data: pd.DataFrame, names: Sequence[str], function: str
) -> pd.DataFrame:
    """Check that the named regressors exist, are numeric and finite."""
    from ..core.utils import refuse_label_columns

    require_columns(data, list(names), function=function)
    if names:
        refuse_label_columns(data, list(names), function=function)
        require_finite(data, list(names), function=function)
    return data


def complete_rows(
    data: pd.DataFrame, names: Sequence[str], function: str
) -> pd.DataFrame:
    """Rows without a missing value in ``names`` (by position)."""
    if len(data) == 0:
        raise DataInsufficient(
            f"{function}: the data has no rows.",
            recovery_hint="Pass a non-empty DataFrame.",
        )
    keep = data[list(dict.fromkeys(names))].notna().all(axis=1).to_numpy()
    if not keep.any():
        raise DataInsufficient(
            f"{function}: no complete row is left after dropping missing values.",
            recovery_hint="Check the columns used for missing values.",
            diagnostics={"n_rows": int(len(data))},
        )
    return data.loc[keep]


def design(data: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """Constant followed by the named columns."""
    return np.column_stack(
        [np.ones(len(data))] + [data[v].to_numpy(dtype=float) for v in names]
    )


def factor_levels(names: Sequence[str], data: pd.DataFrame) -> Dict[str, List[Any]]:
    """Levels seen at fit time of the columns behind ``C(g)[T.k]`` terms."""
    from ..postestimation._design import CAT_TERM_RE

    out: Dict[str, List[Any]] = {}
    for name in names:
        for part in str(name).split(":"):
            m = CAT_TERM_RE.match(part.strip())
            if m and m.group(1) in data.columns and m.group(1) not in out:
                out[m.group(1)] = pd.unique(data[m.group(1)].dropna()).tolist()
    return out


def new_design(
    names: Sequence[str],
    rhs: Optional[str],
    levels: Dict[str, List[Any]],
    newdata: pd.DataFrame,
    function: str,
) -> np.ndarray:
    """Design matrix (constant first) of fitted terms on new rows."""
    from ..postestimation._design import design_for
    from ..postestimation._design_levels import reject_unseen_levels

    reject_unseen_levels(levels, newdata, context=f"{function}.predict()")
    direct = [str(v) for v in names]
    if all(v in newdata.columns for v in direct):
        numeric_columns(newdata, direct, f"{function}.predict()")
        return design(newdata, direct)
    proxy = types.SimpleNamespace(
        params=pd.Series(0.0, index=direct),
        model_info={"formula": f"_y ~ {rhs}"} if rhs else {},
        data_info={},
    )
    built = np.asarray(design_for(proxy, newdata).build(newdata), dtype=float)
    return np.column_stack([np.ones(len(newdata)), built])


def quasi_newton(
    obs_loglik: Any, start: np.ndarray, maxiter: int = 500, gtol: float = 1e-6
) -> Tuple[np.ndarray, float]:
    """BFGS on complex-step scores; ``(theta, log-likelihood)``. The caller
    finishes with Newton steps."""
    from scipy import optimize

    from ..regression._optim_helpers import complex_step_scores

    def fun(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = float(np.sum(np.real(obs_loglik(t))))
        return -v if np.isfinite(v) else 1e300

    def jac(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            g = -complex_step_scores(obs_loglik, t).sum(axis=0)
        return np.asarray(np.where(np.isfinite(g), g, 0.0))

    res = optimize.minimize(
        fun,
        np.asarray(start, dtype=float),
        jac=jac,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": gtol},
    )
    return np.asarray(res.x, dtype=float), -float(res.fun)
