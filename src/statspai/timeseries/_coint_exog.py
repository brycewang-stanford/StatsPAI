"""Exogenous regressors and centred seasonal dummies for the Johansen
procedure (:func:`statspai.johansen`, :func:`statspai.vec`).

Both enter the short-run block ``Z2`` unrestricted: they are partialled
out of the differences and of the lagged levels before the reduced-rank
regression, as ``urca::ca.jo(season=, dumvar=)`` and Stata's ``vecrank`` /
``vec, sindicators()`` do.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from .var import _consecutive_rows

__all__ = ["centred_seasonals", "levels_and_exog"]


def centred_seasonals(n: int, season: int, start: int = 0) -> np.ndarray:
    """``n x (season - 1)`` centred seasonal dummies: row ``i`` belongs to
    season ``(start + i) mod season``; column ``j`` is ``1 - 1/season`` in
    season ``j`` and ``-1/season`` otherwise (``urca::ca.jo``'s ``season=``,
    whose first row is the first season). The last season has no column."""
    pos = (start + np.arange(int(n))) % int(season)
    out = np.full((int(n), int(season) - 1), -1.0 / season)
    for j in range(int(season) - 1):
        out[pos == j, j] += 1.0
    return out


def _season_count(season: Any, who: str) -> Optional[int]:
    if season is None:
        return None
    if isinstance(season, (bool, np.bool_)) or int(season) != season or season < 2:
        raise MethodIncompatibility(
            f"{who}: season={season!r} must be an integer of at least 2 "
            "(4 for quarterly data, 12 for monthly).",
            recovery_hint="Use season=4 for quarterly data.",
        )
    return int(season)


def levels_and_exog(
    data: pd.DataFrame,
    names: List[str],
    exog: Optional[Sequence[str]],
    season: Any,
    who: str,
) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[Tuple[int, int]]]:
    """The levels of ``names``, the exogenous block (``exog`` columns then
    the centred seasonal dummies), its column labels, and ``(season,
    position of the first sample row in data)`` (None without ``season``).

    Rows with a missing value at the start or end of the sample are
    trimmed, in any of the columns; one inside the sample is refused.
    The seasonal phase counts the rows of ``data``: its first row is the
    first season.
    """
    if isinstance(exog, str):
        exog = [exog]
    exog_names = [str(v) for v in (exog or [])]
    missing = [v for v in exog_names if v not in data.columns]
    if (
        missing
        or set(exog_names) & set(names)
        or len(set(exog_names)) < len(exog_names)
    ):
        raise MethodIncompatibility(
            f"{who}: exog={exog_names} must name distinct columns of the data "
            f"that are not among the series {names}"
            + (f"; not found: {missing}" if missing else "")
            + ".",
            recovery_hint="Check the names passed to exog=.",
        )
    s = _season_count(season, who)
    frame = data[names + exog_names]
    positions = pd.Series(np.arange(len(data)), index=data.index)
    kept = _consecutive_rows(frame, who)
    levels = kept[names].to_numpy(dtype=float)
    blocks = [kept[exog_names].to_numpy(dtype=float)]
    labels = list(exog_names)
    phase: Optional[Tuple[int, int]] = None
    if s is not None:
        start = int(positions.loc[kept.index[:1]].iloc[0]) if len(kept) else 0
        blocks.append(centred_seasonals(len(kept), s, start))
        labels += [f"sd{j + 1}" for j in range(s - 1)]
        phase = (s, start)
    extra = np.column_stack(blocks) if labels else np.empty((len(kept), 0))
    return levels, extra, labels, phase


def check_full_rank(Z: np.ndarray, labels: List[str], who: str) -> None:
    """Refuse a short-run block whose columns are linearly dependent (an
    exogenous column that repeats a lagged difference, the constant or a
    seasonal dummy)."""
    if Z.shape[1] == 0:
        return
    rank = _matrix_rank(Z)
    if rank < Z.shape[1]:
        raise MethodIncompatibility(
            f"{who}: the short-run regressors (lagged differences, "
            f"{labels} and the deterministic terms) are linearly dependent "
            f"(rank {rank} of {Z.shape[1]}).",
            recovery_hint="Drop the exog column that repeats another "
            "regressor; a full set of seasonal dummies with a constant is "
            "collinear (season= leaves one season out).",
        )
