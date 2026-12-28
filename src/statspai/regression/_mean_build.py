"""Rows, weights and designs of the cost regressions (:mod:`._mean_result`)."""

from __future__ import annotations

from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._agent_summary import resolve_weights_as
from ..core._collinear import drop_collinear
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._design_rebuild import columns_of, rebuild
from ._erm_build import _design, _split, _words


class Prepared(NamedTuple):
    frame: pd.DataFrame
    depvar: str
    y: np.ndarray
    w: np.ndarray
    weights_read: Optional[str]
    clusters: Optional[np.ndarray]
    X: List[np.ndarray]
    names: List[List[str]]
    texts: List[str]
    infos: List[Any]


def prepare(
    who: str,
    formula: str,
    others: Sequence[Optional[str]],
    data: pd.DataFrame,
    cluster: Optional[str],
    weights: Optional[str],
    weights_as: Optional[str],
    alpha: float,
) -> Prepared:
    """Complete rows and one design per equation: the index, then ``others``
    (right-hand sides; ``None`` is a constant)."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a DataFrame.",
            recovery_hint=f'sp.{who}("cost ~ x", df)',
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"sp.{who}: alpha must lie in (0, 1).")
    depvar, rhs = _split(formula, f"sp.{who}", "formula")
    texts = [rhs] + ["1" if t is None else str(t).lstrip("~ ") for t in others]
    read = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry=f"sp.{who}",
    )
    named = [depvar] + [c for c in (cluster, weights) if c is not None]
    lost = [c for c in named if c not in data.columns]
    if lost:
        raise ColumnNotFound(
            f"sp.{who}: column(s) {lost} not in data.",
            recovery_hint="Check the spelling against data.columns.",
        )
    used = sorted({c for t in texts for c in _words(t) if c in data.columns})
    ok = data[used + named].notna().all(axis=1).to_numpy()
    if weights is not None:
        v = data[weights].to_numpy(dtype=float)
        if not np.isfinite(v[ok]).all() or np.any(v[ok] < 0) or not np.any(v[ok] > 0):
            raise MethodIncompatibility(
                f"sp.{who}: weights must be finite and non-negative with a "
                "positive sum.",
                recovery_hint="Drop or fix the rows with negative or infinite "
                "weights.",
            )
        ok = ok & (v > 0)
    frame = data.loc[ok]
    X, names, infos = [], [], []
    for t in texts:
        D, cols, info = _design(t, frame, True, f"sp.{who}")
        D, cols, _, _ = drop_collinear(D, cols, f"sp.{who}")
        X.append(D)
        names.append(cols)
        infos.append(info)
    n, k = len(frame), sum(D.shape[1] for D in X)
    if n <= k + 2:
        raise DataInsufficient(
            f"sp.{who}: {n} complete rows for {k} coefficients.",
            recovery_hint="Use fewer covariates.",
        )
    return Prepared(
        frame=frame,
        depvar=depvar,
        y=frame[depvar].to_numpy(dtype=float),
        w=np.ones(n) if weights is None else frame[weights].to_numpy(dtype=float),
        weights_read=read,
        clusters=None if cluster is None else frame[cluster].to_numpy(),
        X=X,
        names=names,
        texts=texts,
        infos=infos,
    )


def designer(p: Prepared, who: str) -> Callable[[pd.DataFrame], List[np.ndarray]]:
    """The designs of all equations on other rows. The last frame is kept:
    a numerical gradient asks for the same one many times."""
    last: Tuple[Any, Any] = (None, None)

    def build(frame: pd.DataFrame) -> List[np.ndarray]:
        nonlocal last
        if last[0] is not frame:
            out = []
            for text, info, cols in zip(p.texts, p.infos, p.names):
                D = rebuild(text, info, frame, f"sp.{who}")
                if len(D) != len(frame):
                    raise DataInsufficient(
                        f"sp.{who}: some rows have a missing covariate.",
                        recovery_hint="Drop them from newdata first.",
                    )
                out.append(columns_of(D, cols, f"sp.{who}"))
            last = (frame, out)
        return last[1]  # type: ignore[no-any-return]

    return build
