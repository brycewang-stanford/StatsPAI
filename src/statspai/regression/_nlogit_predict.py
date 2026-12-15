"""Choice probabilities and ``result.predict`` after ``sp.nlogit``.

With ``V_j`` the systematic utility of alternative ``j`` of nest ``k``,

    P(j | k) = exp(V_j / lambda_k) / sum_{l in k} exp(V_l / lambda_k)
    P(k)     = exp(lambda_k I_k) / sum_m exp(lambda_m I_m)

and the derivative of ``P_j`` along a change ``r_l`` of the utilities is

    dP_j = P_j [ r_j / lambda_k + (1 - 1 / lambda_k) sum_{l in k} P(l | k) r_l
                 - sum_l P_l r_l ].

The functions work on rows (one per case and alternative), so the choice
sets of new data may leave alternatives out.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._choice_design import _same

__all__ = ["bound_nlogit_predict", "nlogit_columns", "nlogit_parts", "NestedParts"]

_WHAT = {
    "mean": "pr",
    "pr": "pr",
    "link": "xb",
    "xb": "xb",
    "condp": "condp",
    "nest": "nest",
    "iv": "iv",
}


class NestedParts(NamedTuple):
    """Row-level pieces of the nested logit probabilities."""

    prob: np.ndarray  #: P(j)
    within: np.ndarray  #: P(j | nest)
    nest: np.ndarray  #: P(nest)
    iv: np.ndarray  #: inclusive value of the row's nest
    lam: np.ndarray  #: dissimilarity parameter of the row's nest
    nest_code: np.ndarray  #: code of the (case, nest) cell


def case_columns(
    frame: pd.DataFrame, alt_idx: np.ndarray, state: Dict[str, Any]
) -> Tuple[np.ndarray, List[str]]:
    """Interactions of the case variables with the non-base alternatives."""
    cols, names = [], []
    for cv in state["case_vars"]:
        values = frame[cv].to_numpy(dtype=float)
        for j, lev in enumerate(state["levels"]):
            if _same(lev, state["base"]):
                continue
            cols.append(values * (alt_idx == j))
            names.append(f"{lev}:{cv}")
    X = np.column_stack(cols) if cols else np.zeros((len(frame), 0))
    return X, names


def alternative_index(frame: pd.DataFrame, state: Dict[str, Any]) -> np.ndarray:
    """Position of each row's alternative in the fit's list."""
    levels = state["levels"]
    lookup: Dict[Any, int] = {}
    for a in pd.unique(frame[state["alt"]]):
        hit = [i for i, lev in enumerate(levels) if _same(a, lev)]
        if not hit:
            raise MethodIncompatibility(
                f"nlogit: the data have an alternative {a!r} the model was not "
                "fitted on.",
                recovery_hint=f"Alternatives of the fit: {list(levels)}.",
                diagnostics={"alternative": a},
            )
        lookup[a] = hit[0]
    return np.asarray(frame[state["alt"]].map(lookup).to_numpy(dtype=int))


def nlogit_columns(
    frame: pd.DataFrame, state: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """``(X, alternative index)``: the columns of the utility coefficients
    (regressors, case-variable interactions, constants)."""
    alt_idx = alternative_index(frame, state)
    X_alt = frame[state["alt_vars"]].to_numpy(dtype=float).reshape(len(frame), -1)
    X_case, _ = case_columns(frame, alt_idx, state)
    parts = [X_alt, X_case]
    if state["constants"]:
        parts.append(
            np.column_stack(
                [
                    (alt_idx == j).astype(float)
                    for j, lev in enumerate(state["levels"])
                    if not _same(lev, state["base"])
                ]
            )
        )
    return np.column_stack(parts), alt_idx


def nest_lambdas(theta: np.ndarray, state: Dict[str, Any]) -> np.ndarray:
    """One dissimilarity parameter per nest."""
    lam = np.ones(len(state["nest_names"]))
    for name, value in state["fixed_lambda"].items():
        lam[state["nest_names"].index(name)] = value
    tail = theta[state["k_utility"] :]
    for i, k in enumerate(state["free_nests"]):
        lam[k] = tail[0] if state["common_lambda"] else tail[i]
    return lam


def nlogit_parts(
    theta: np.ndarray,
    X: np.ndarray,
    alt_idx: np.ndarray,
    case: np.ndarray,
    state: Dict[str, Any],
) -> NestedParts:
    """Probabilities of every row; ``case`` holds codes ``0..n-1``."""
    V = X @ theta[: state["k_utility"]]
    nest = np.asarray(state["nest_of"])[alt_idx]
    lam_all = nest_lambdas(theta, state)
    K, n = lam_all.size, int(case.max()) + 1
    lam = lam_all[nest]
    cell = case * K + nest
    scaled = V / lam
    top = np.full(n * K, -np.inf)
    np.maximum.at(top, cell, scaled)
    e = np.exp(scaled - top[cell])
    total = np.bincount(cell, weights=e, minlength=n * K)
    within = e / total[cell]
    with np.errstate(divide="ignore"):
        iv = np.log(total) + top  # -inf for a nest absent from the case
        w = np.tile(lam_all, n) * iv
    w = w.reshape(n, K)
    w = np.where(np.isfinite(w), w, -np.inf)
    ew = np.exp(w - w.max(axis=1, keepdims=True))
    p_nest = (ew / ew.sum(axis=1, keepdims=True)).ravel()[cell]
    return NestedParts(within * p_nest, within, p_nest, iv[cell], lam, cell)


def nlogit_direction(
    parts: NestedParts, rate: np.ndarray, case: np.ndarray
) -> np.ndarray:
    """``dP_j`` when every row's utility moves at ``rate``."""
    in_nest = np.bincount(parts.nest_code, weights=parts.within * rate)
    overall = np.bincount(case, weights=parts.prob * rate)
    return np.asarray(
        parts.prob
        * (
            rate / parts.lam
            + (1.0 - 1.0 / parts.lam) * in_nest[parts.nest_code]
            - overall[case]
        )
    )


def bound_nlogit_predict(
    state: Dict[str, Any],
    data: Optional[pd.DataFrame] = None,
    what: str = "mean",
    alpha: float = 0.05,
    newdata: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Predictions of a ``sp.nlogit`` fit, one per row of the long data.

    ``what='mean'`` (also ``'pr'``): the probability that the case chooses
    the row's alternative (Stata ``predict, pr``). ``'condp'``: the
    probability of the alternative given its nest (``predict, condp``).
    ``'nest'``: the probability of the nest. ``'iv'``: the inclusive value
    of the nest (``predict, iv``). ``'link'`` / ``'xb'``: the systematic
    utility ``V_j``; Stata's ``xb`` reports it by level.

    Without ``data``, the rows of the estimation sample in fit order (sorted
    by case and alternative). New data need the case, the alternative and
    the regressors; a case may list fewer alternatives than the fit, and the
    probabilities are then those of the smaller choice set. ``alpha`` is
    unused.
    """
    key = _WHAT.get(str(what).lower())
    if key is None:
        raise MethodIncompatibility(
            f"predict(): what={what!r} is not available after nlogit; use one "
            f"of {list(_WHAT)}.",
            recovery_hint="Standard errors of average probabilities: "
            "sp.margins_at(result, data=..., at={}).",
            diagnostics={"what": repr(what)},
        )
    if data is not None and newdata is not None:
        raise MethodIncompatibility(
            "nlogit predict(): pass the new data once, as data= or newdata=.",
            recovery_hint="Drop one of data= / newdata=.",
        )
    data = newdata if data is None else data
    frame = state["frame"] if data is None else data
    if not isinstance(frame, pd.DataFrame):
        raise MethodIncompatibility(
            "predict(): new data after nlogit must be a long-format pandas "
            "DataFrame.",
            recovery_hint="One row per case and alternative.",
            diagnostics={"data_type": type(frame).__name__},
        )
    need = [state["group"], state["alt"]] + state["alt_vars"] + state["case_vars"]
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing, list(frame.columns), context="nlogit predict()"
        )
    ok = frame[need].notna().all(axis=1).to_numpy()
    if not ok.all():
        raise MethodIncompatibility(
            f"predict(): {int((~ok).sum())} row(s) have missing values, and a "
            "probability needs every alternative of the case.",
            recovery_hint="Drop or fill the incomplete cases first.",
        )
    if frame.duplicated([state["group"], state["alt"]]).any():
        raise MethodIncompatibility(
            "predict(): an alternative appears twice within a case.",
            recovery_hint="One row per case and alternative.",
        )
    case = pd.factorize(frame[state["group"]], sort=False)[0]
    X, alt_idx = nlogit_columns(frame, state)
    theta = np.asarray(state["theta"], dtype=float)
    if key == "xb":
        return np.asarray(X @ theta[: state["k_utility"]])
    parts = nlogit_parts(theta, X, alt_idx, case, state)
    return {
        "pr": parts.prob,
        "condp": parts.within,
        "nest": parts.nest,
        "iv": parts.iv,
    }[key]
