"""``result.predict`` after ``sp.clogit``.

Stata ``predict`` after ``clogit`` defaults to ``pc1``, the probability of a
positive outcome conditional on one positive outcome within the group,
``exp(x'b) / sum_{j in group} exp(x_j'b)``; ``xb`` is the index. The
generic ``EconometricResults.predict`` has no group structure: through 1.47
``what='mean'`` returned the index under the name of a probability, and
``predict()`` without data raised although the probabilities were stored.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .._default_change import external_stacklevel
from ..exceptions import MethodIncompatibility

_PROB = ("mean", "pc1", "pr")
_INDEX = ("link", "xb")


def group_softmax(eta: np.ndarray, groups: Any) -> np.ndarray:
    """``exp(eta) / sum over the group``, overflow-safe."""
    eta = np.asarray(eta, dtype=float)
    codes = pd.factorize(np.asarray(groups), sort=True)[0]
    n_g = int(codes.max()) + 1 if codes.size else 0
    top = np.full(n_g, -np.inf)
    np.maximum.at(top, codes, eta)
    e = np.exp(eta - top[codes])
    den = np.bincount(codes, weights=e, minlength=n_g)
    return np.asarray(e / den[codes])


def _design(
    data: pd.DataFrame,
    names: Tuple[str, ...],
    choice_state: Optional[Dict[str, Any]],
) -> np.ndarray:
    if choice_state is not None:
        from ._choice_design import build_choice_columns

        X, built = build_choice_columns(data, choice_state)
        if tuple(built) != tuple(names):
            raise MethodIncompatibility(
                "predict(): the new data do not rebuild the clogit(alt=) "
                f"design ({built} against the fitted {list(names)}).",
                recovery_hint="Pass long-format data with the alternatives "
                "and columns the model was fitted with.",
            )
        return np.asarray(X, dtype=float)
    return np.asarray(data[list(names)].to_numpy(dtype=float))


def bound_clogit_predict(
    beta: np.ndarray,
    names: Tuple[str, ...],
    group: str,
    choice_state: Optional[Dict[str, Any]],
    X_fit: np.ndarray,
    groups_fit: np.ndarray,
    data: Optional[pd.DataFrame] = None,
    what: str = "mean",
    alpha: float = 0.05,
    newdata: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Predictions of a ``sp.clogit`` fit (picklable via partial).

    ``what='mean'`` (also ``'pc1'``, ``'pr'``): Stata's default ``pc1``,
    the choice probability ``exp(x'b) / sum_{j in group} exp(x_j'b)``.
    ``what='link'`` (also ``'xb'``): the index ``x'b``. Without data, the
    rows of the estimation sample in fit order; with ``data=`` (or
    ``newdata=``), every row of the frame, which must hold the group column
    (the probabilities are normalised within each group of the new data).
    Rows with a missing regressor or group are NaN, as Stata's missing
    prediction, with a warning. ``alpha`` is accepted for the signature of
    ``EconometricResults.predict`` and unused.
    """
    key = str(what).lower()
    if key not in _PROB + _INDEX:
        raise MethodIncompatibility(
            f"predict(): what={what!r} is not available after clogit; use "
            "'mean' (pc1, the choice probability) or 'link' (xb).",
            recovery_hint="Interval predictions after clogit: sp.margins.",
            diagnostics={"what": repr(what)},
        )
    if data is not None and newdata is not None:
        raise MethodIncompatibility(
            "clogit predict(): pass the new data once, as data= or newdata=.",
            recovery_hint="Drop one of data= / newdata=.",
        )
    data = newdata if data is None else data
    beta = np.asarray(beta, dtype=float)
    if data is None:
        eta = np.asarray(X_fit, dtype=float) @ beta
        return eta if key in _INDEX else group_softmax(eta, groups_fit)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "predict(): new data after clogit must be a pandas DataFrame "
            "in long format (one row per alternative).",
            recovery_hint="Pass a DataFrame with the group column and "
            "the regressors.",
            diagnostics={"data_type": data.__class__.__name__},
        )
    need = [group]
    if choice_state is not None:
        need += (
            [choice_state["alt"]]
            + list(choice_state["alt_vars"])
            + list(choice_state["case_vars"])
        )
    else:
        need += list(names)
    missing = [c for c in dict.fromkeys(need) if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"predict(): column(s) {missing} are not in the new data.",
            recovery_hint="Pass long-format data with the group column and "
            "the regressors of the fit.",
            diagnostics={"missing": missing},
        )
    ok = data[list(dict.fromkeys(need))].notna().all(axis=1).to_numpy()
    out = np.full(len(data), np.nan)
    if not ok.all():
        warnings.warn(
            f"predict(): {int((~ok).sum())} row(s) with a missing regressor "
            "or group get a missing prediction.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    if not ok.any():
        return out
    frame = data.loc[ok]
    eta = _design(frame, names, choice_state) @ beta
    out[ok] = eta if key in _INDEX else group_softmax(eta, frame[group].to_numpy())
    return out
