"""Fine balance in optimal pair matching, by expanding the distance matrix."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from .distance import user_distance
from .two_criteria import _prepare


def _cells(frame: pd.DataFrame, on: Union[str, Sequence[str]], who: str) -> np.ndarray:
    """Codes of the joint levels of ``on``, in sorted order of the levels."""
    columns: List[str] = [on] if isinstance(on, str) else list(on)
    missing = [c for c in columns if c not in frame.columns]
    if missing or not columns:
        raise MethodIncompatibility(
            f"{who}: {missing or 'no'} column(s) to balance in data.",
            recovery_hint="Name one or more nominal covariates.",
        )
    if frame[columns].isna().any().any():
        raise MethodIncompatibility(
            f"{who}: {columns} has missing values.",
            recovery_hint="Give missing its own level, for instance with fillna.",
        )
    return np.asarray(
        frame.groupby(columns, sort=True, observed=True).ngroup().to_numpy()
    )


def expand_for_fine_balance(
    cost: np.ndarray, level_t: np.ndarray, level_c: np.ndarray, penalty: float
) -> Tuple[np.ndarray, int]:
    """Append the extra rows (and the idle columns they need).

    A level with ``e`` more controls than treated units gets ``e`` extra
    rows, at distance 0 from its own controls and ``penalty`` from the
    others: the extras absorb the surplus, which leaves as many controls of
    the level as there are treated units. When some level has too few
    controls, the extras outnumber the controls to discard by that
    shortage; as many idle columns, free for extras and closed to treated
    units, take them up. Returns the matrix and the shortage.
    """
    k = int(max(level_t.max(), level_c.max())) + 1
    surplus = np.bincount(level_c, minlength=k) - np.bincount(level_t, minlength=k)
    owner = np.repeat(np.arange(k), np.maximum(surplus, 0))
    shortage = int(np.maximum(-surplus, 0).sum())
    extra = np.where(owner[:, None] == level_c[None, :], 0.0, penalty)
    full = np.vstack([cost, extra])
    if shortage:
        idle = np.zeros((full.shape[0], shortage))
        idle[: cost.shape[0]] = np.inf
        full = np.hstack([full, idle])
    return full, shortage


def fine_balance_distance(
    distance: Union[pd.DataFrame, np.ndarray],
    data: pd.DataFrame,
    treat: str,
    on: Union[str, Sequence[str]],
    *,
    mult: float = 100.0,
    near: bool = False,
) -> pd.DataFrame:
    """Expand a distance matrix so that optimal pairing is finely balanced.

    Fine balance gives a nominal covariate the same distribution among the
    treated and among their matched controls, whoever is paired with whom
    [@rosenbaum2007minimum]. The expansion adds one "extra" treated unit for
    every control that has to be discarded: an extra costs nothing to pair
    with a control of its own level and ``mult`` times the largest distance
    with any other. Match the result optimally and drop the pairs of the
    extras. :func:`statspai.optimal_match` does all of this with ``fine=``.

    Parameters
    ----------
    distance : DataFrame or ndarray
        Treated-by-control distances, as :func:`statspai.match_distance`
        returns; an array has treated units and controls in data order.
    data : DataFrame
        One row per unit. Rows with a missing ``treat`` are ignored.
    treat : str
        0/1 treatment indicator.
    on : str or list of str
        Nominal covariate(s); several are balanced jointly.
    mult : float, default 100
        Penalty as a multiple of the largest finite distance. With penalties
        already in ``distance`` 1 or 2 is enough.
    near : bool, default False
        When a level has fewer controls than treated units, fine balance is
        impossible and the default is an error. ``True`` adds idle columns
        instead, so that an optimal match comes as close to fine balance as
        the data allow.

    Returns
    -------
    DataFrame
        The distances with the extras appended, labelled ``extra_1``, ...
        (and ``idle_1``, ... for the columns of ``near=True``). ``inf``
        forbids a pairing.

    Notes
    -----
    Equal to R ``DOS2::fine`` up to the labels, with the levels in sorted
    order; ``near=True`` is an extension.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"z": [1, 1, 0, 0, 0, 0], "x": [1.0, 2, 1, 2, 3, 4],
    ...                    "g": list("abaabb")})
    >>> D = sp.match_distance(df, "z", {"type": "integer", "on": "x",
    ...                                 "penalty": 1})
    >>> sp.fine_balance_distance(D, df, "z", "g", mult=2)
               2    3    4    5
    0        0.0  1.0  2.0  3.0
    1        1.0  0.0  1.0  2.0
    extra_1  0.0  0.0  6.0  6.0
    extra_2  6.0  6.0  0.0  0.0

    References
    ----------
    [@rosenbaum2007minimum], [@rosenbaum2010design]
    """
    who = "fine_balance_distance"
    frame, treated = _prepare(data, treat, who)
    if not mult > 0:
        raise MethodIncompatibility(
            f"{who}: mult must be positive; got {mult}.",
            recovery_hint="Use 100, or 1 for an already penalised distance.",
        )
    everyone = np.ones(len(frame), dtype=bool)
    cost = user_distance(distance, frame.index, treated, everyone, who)
    n_t, n_c = cost.shape
    if n_t >= n_c:
        raise MethodIncompatibility(
            f"{who}: fine balance chooses among spare controls, but there are "
            f"{n_c} controls for {n_t} treated units.",
            recovery_hint="Use sp.full_match when controls are scarce.",
        )
    levels = _cells(frame, on, who)
    finite = cost[np.isfinite(cost)]
    top = float(finite.max()) if finite.size else 0.0
    full, shortage = expand_for_fine_balance(
        cost, levels[treated], levels[~treated], mult * (top if top > 0 else 1.0)
    )
    if shortage and not near:
        raise MethodIncompatibility(
            f"{who}: fine balance on {on!r} is infeasible: {shortage} treated "
            "unit(s) have no control of their level to count on.",
            recovery_hint="Pass near=True for the closest possible balance, or "
            "coarsen the levels.",
            diagnostics={"shortage": shortage},
        )
    labels: List[Any] = list(frame.index[treated])
    labels += [f"extra_{i + 1}" for i in range(full.shape[0] - n_t)]
    columns: List[Any] = list(frame.index[~treated])
    columns += [f"idle_{i + 1}" for i in range(shortage)]
    return pd.DataFrame(full, index=labels, columns=columns)


__all__ = ["fine_balance_distance"]
