"""``result.predict()`` for models whose parameters include ancillary terms.

``EconometricResults.predict`` multiplies every parameter by a data
column, so a fit that also reports ``ln_sigma``, ``lnalpha`` or a variance
equation asked for those as columns ("Prediction data missing column(s):
['ln_sigma']"). The estimators here bind a predict that builds each
equation's index from its own terms and returns Stata's ``predict``
statistics.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["bind_predict", "refuse_predict"]


def _frame(result: Any, data: Optional[pd.DataFrame], newdata: Any) -> pd.DataFrame:
    if data is not None and newdata is not None:
        raise MethodIncompatibility(
            "predict: pass data= or newdata=, not both.",
            recovery_hint="Use one of them.",
        )
    frame = data if data is not None else newdata
    if frame is None:
        from ..postestimation.marginaleffects import _fitted_frame

        frame = _fitted_frame(result)
        if frame is None:
            raise MethodIncompatibility(
                "predict: the data the model was fitted on is no longer "
                "available; pass data=.",
                recovery_hint="Pass data=<frame with the regressors>.",
            )
    return frame


def bind_predict(
    result: Any,
    equations: Dict[str, Sequence[str]],
    statistics: Dict[str, Callable[[Dict[str, np.ndarray]], np.ndarray]],
    default: str,
    model: str,
) -> None:
    """Attach ``result.predict(data=None, what=default)``.

    ``equations`` maps an equation name to its parameter names (in
    ``result.params``) and the term each one multiplies, written as
    ``"param_name=term"`` or a plain term name when they coincide;
    ``statistics`` maps a ``what=`` value to a function of the equation
    indices.
    """
    params = result.params
    eqs: Dict[str, List[tuple]] = {}
    for eq, items in equations.items():
        pairs = []
        for it in items:
            pname, term = it.split("=", 1) if "=" in it else (it, it)
            pairs.append((pname, term))
        eqs[eq] = pairs

    def predict(
        data: Optional[pd.DataFrame] = None,
        what: str = default,
        *,
        newdata: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        from ..postestimation._design import _TermDesign

        if what not in statistics:
            raise MethodIncompatibility(
                f"predict after {model}: what={what!r} is not one of "
                f"{sorted(statistics)}.",
                recovery_hint=f"The default is what={default!r}.",
            )
        frame = _frame(result, data, newdata)
        idx: Dict[str, np.ndarray] = {}
        for eq, pairs in eqs.items():
            terms = [t for _, t in pairs]
            X = _TermDesign(terms, frame).build(frame)
            b = np.array([float(params[p]) for p, _ in pairs])
            idx[eq] = np.asarray(X @ b, dtype=float)
        return np.asarray(statistics[what](idx), dtype=float)

    predict.__doc__ = (
        f"Predictions after {model}: what= one of {sorted(statistics)} "
        f"(default {default!r}); data= (or newdata=) defaults to the "
        "estimation data."
    )
    object.__setattr__(result, "predict", predict)


def refuse_predict(result: Any, model: str, reason: str) -> None:
    """Attach a ``predict`` that explains why there is none."""

    def predict(*args: Any, **kwargs: Any) -> np.ndarray:
        raise MethodIncompatibility(
            f"predict is not available after {model}: {reason}",
            recovery_hint="Compute the prediction from result.params.",
        )

    object.__setattr__(result, "predict", predict)
