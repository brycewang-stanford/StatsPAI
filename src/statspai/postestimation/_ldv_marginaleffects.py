"""marginaleffects-style predictions and comparisons after LDV models.

``sp.predictions`` / ``sp.avg_predictions`` / ``sp.comparisons`` /
``sp.avg_comparisons`` after ``mlogit``, ``ologit`` / ``oprobit``,
``gologit``, the count models' ``pr(k)`` statistics and the other models
:mod:`._ldv_models` adapts. A multiple-outcome model returns one row per
outcome, in a ``group`` column as R ``marginaleffects`` does after
``MASS::polr`` / ``nnet::multinom``.

The quantities are the ones :mod:`._ldv_margins` computes (same adapters,
same delta method with the full ML covariance); only the vocabulary is
marginaleffects': unit-level rows by default, unweighted averages, a
numeric regressor contrasted ``+1``, a 0/1 regressor ``1 - 0`` and a
factor's levels against its first level.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import MethodIncompatibility
from ._covariance import AttrArray
from ._ldv_margins import _Context
from ._ldv_models import _LDVModel

__all__ = ["ldv_predictions", "ldv_comparisons"]


def _groups(
    frame: pd.DataFrame, by: Optional[Union[str, Sequence[str]]], fn: str
) -> Tuple[List[str], List[Tuple[Any, ...]], List[np.ndarray]]:
    if by is None:
        return [], [()], [np.ones(len(frame), dtype=bool)]
    cols = [by] if isinstance(by, str) else list(by)
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise MethodIncompatibility(
            f"{fn}: by= column(s) {missing} are not in the data.",
            recovery_hint="Pass newdata= containing the by= columns.",
        )
    keys = frame[cols].drop_duplicates().sort_values(cols)
    labels, masks = [], []
    for row in keys.itertuples(index=False):
        key = tuple(row)
        mask = np.ones(len(frame), dtype=bool)
        for c, v in zip(cols, key):
            mask &= (frame[c] == v).to_numpy()
        labels.append(key)
        masks.append(mask)
    return cols, labels, masks


def _finish(
    meta: pd.DataFrame,
    est: np.ndarray,
    J: np.ndarray,
    V: np.ndarray,
    conf_level: float,
    fn: str,
    scale: str,
) -> pd.DataFrame:
    se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", J, V, J), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = est / se
    q = stats.norm.ppf(0.5 + conf_level / 2)
    out = meta.reset_index(drop=True).copy()
    out["estimate"] = est
    out["std_error"] = se
    out["statistic"] = stat
    out["p_value"] = 2 * stats.norm.sf(np.abs(stat))
    out["conf_low"] = est - q * se
    out["conf_high"] = est + q * se
    out.attrs.update(
        {
            "function": fn,
            "jacobian": AttrArray(J),
            "vcov_coefficients": AttrArray(V),
            "jacobian_index": tuple(out.index),
            "df": np.inf,
            "conf_level": conf_level,
            "prediction_scale": scale,
        }
    )
    return out


def _context(
    model: _LDVModel, newdata: Optional[pd.DataFrame], predict: Optional[str]
) -> _Context:
    return _Context(model, newdata, None, None, predict, None)


def _unit_or_average(
    ctx: _Context,
    pieces: List[Tuple[Dict[str, Any], Any]],
    by: Any,
    average: bool,
    fn: str,
    conf_level: float,
) -> pd.DataFrame:
    """Evaluate ``pieces`` (meta, f(theta) -> (n, m) matrix) and tabulate.

    Unit level: one row per (data row, outcome); averaged: one row per
    (piece, by-group, outcome).
    """
    frame = ctx.frame
    multi = ctx.multi
    outs = ctx.outcomes
    by_cols, by_keys, by_masks = _groups(frame, by, fn)
    metas: List[pd.DataFrame] = []
    funcs = []
    for meta, f in pieces:
        if average or by_cols:
            for key, mask in zip(by_keys, by_masks):
                for out in outs:
                    row = dict(meta)
                    row.update(dict(zip(by_cols, key)))
                    if multi:
                        row["group"] = out
                    metas.append(pd.DataFrame([row]))

                def g(th: np.ndarray, _f: Any = f) -> np.ndarray:
                    M = _f(th)
                    return np.concatenate([M[m].mean(axis=0) for m in by_masks])

            funcs.append(g)
        else:
            base = frame.reset_index(drop=True)
            for j, out in enumerate(outs):
                block = base.copy()
                for c, v in reversed(list(meta.items())):
                    block.insert(0, c, v)
                block.insert(0, "rowid", np.arange(len(base)))
                if multi:
                    block.insert(1, "group", out)
                metas.append(block)

            def g2(th: np.ndarray, _f: Any = f) -> np.ndarray:
                return np.asarray(_f(th)).T.reshape(-1)

            funcs.append(g2)

    def f_all(th: np.ndarray) -> np.ndarray:
        return np.concatenate([g(th) for g in funcs])

    est, _, J = ctx.inference(f_all)
    meta_all = pd.concat(metas, ignore_index=True)
    return _finish(
        meta_all,
        est,
        J,
        ctx.model.V,
        conf_level,
        fn,
        ctx.model.expression(ctx.opt),
    )


def ldv_predictions(
    model: _LDVModel,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    average: bool = False,
    conf_level: float = 0.95,
    predict: Optional[str] = None,
) -> pd.DataFrame:
    """Predictions (unit-level, or averaged overall / by group)."""
    fn = "avg_predictions" if average else "predictions"
    ctx = _context(model, newdata, predict)
    Xs = ctx.build(ctx.frame)

    def f(th: np.ndarray) -> np.ndarray:
        return ctx.prediction(th, Xs)

    return _unit_or_average(ctx, [({}, f)], by, average, fn, conf_level)


def _contrasts(ctx: _Context, var: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    frame = ctx.frame
    if var in ctx.factor_vars:
        if var not in ctx.factors:
            raise MethodIncompatibility(
                f"comparisons: the levels of factor {var!r} cannot be read "
                "from the data.",
                recovery_hint="Pass newdata= with the raw factor column.",
            )
        levels, base = ctx.factors[var]
        first = levels[0]
        return [
            (
                f"{lev} - {first}",
                frame.assign(**{var: first}),
                frame.assign(**{var: lev}),
            )
            for lev in levels[1:]
        ]
    values = pd.to_numeric(frame[var], errors="coerce")
    if values.isna().any():
        raise MethodIncompatibility(
            f"comparisons: {var!r} is not numeric and not a factor of the model.",
            recovery_hint="Check the variable name.",
        )
    if set(np.unique(values)) <= {0, 1}:
        return [("1 - 0", frame.assign(**{var: 0}), frame.assign(**{var: 1}))]
    return [("+1", frame, frame.assign(**{var: values + 1}))]


def ldv_comparisons(
    model: _LDVModel,
    variables: Union[str, Sequence[str], None] = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    average: bool = True,
    conf_level: float = 0.95,
    predict: Optional[str] = None,
) -> pd.DataFrame:
    """Contrasts of predictions (``+1`` / ``1 - 0`` / level vs first)."""
    fn = "avg_comparisons" if average else "comparisons"
    ctx = _context(model, newdata, predict)
    if variables is None:
        names = [v for v in ctx.variables if v in ctx.frame.columns]
    else:
        names = [variables] if isinstance(variables, str) else list(variables)
        unknown = [v for v in names if v not in ctx.variables]
        if unknown:
            raise MethodIncompatibility(
                f"{fn}: {unknown} do not enter the model.",
                recovery_hint=f"Variables in the model: {ctx.variables}.",
            )
    pieces = []
    for var in names:
        for label, lo, hi in _contrasts(ctx, var):
            X_lo, X_hi = ctx.build(lo), ctx.build(hi)

            def f(th: np.ndarray, _a: Any = X_lo, _b: Any = X_hi) -> np.ndarray:
                return np.asarray(ctx.prediction(th, _b) - ctx.prediction(th, _a))

            pieces.append(({"term": var, "contrast": label}, f))
    return _unit_or_average(ctx, pieces, by, average, fn, conf_level)
