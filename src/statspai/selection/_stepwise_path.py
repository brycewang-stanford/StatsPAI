"""The greedy sequence of models behind ``sp.stepwise(..., path=True)``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..exceptions import MethodIncompatibility


def greedy_path(
    candidates: List[str],
    method: str,
    evaluate: Any,
    sigma2_full: float,
) -> pd.DataFrame:
    """The greedy sequence of models by residual sum of squares: forward
    from the intercept to every candidate, or backward the other way."""
    current: List[str] = [] if method == "forward" else list(candidates)
    rows: List[Dict[str, Any]] = []

    def _row(cols: List[str], st: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "size": len(cols),
            "variables": list(cols),
            "rss": st["rss"],
            "r_squared": st["r_squared"],
            "adj_r_squared": st["adj_r_squared"],
            "aic": st["aic"],
            "bic": st["bic"],
            "cp": st["rss"] / sigma2_full - st["n"] + 2 * st["k"],
        }

    st = evaluate(current)
    if st is None:
        raise MethodIncompatibility(
            "stepwise: path=True needs the starting model to be estimable."
        )
    rows.append(_row(current, st))
    while (method == "forward" and len(current) < len(candidates)) or (
        method == "backward" and current
    ):
        moves = (
            [current + [v] for v in candidates if v not in current]
            if method == "forward"
            else [[c for c in current if c != v] for v in current]
        )
        best: Optional[Tuple[float, List[str], Dict[str, Any]]] = None
        for cols in moves:
            trial = evaluate(cols)
            if trial is not None and (best is None or trial["rss"] < best[0]):
                best = (trial["rss"], cols, trial)
        if best is None:
            break
        current = best[1]
        rows.append(_row(current, best[2]))
    return pd.DataFrame(rows)
