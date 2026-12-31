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
factor's levels against its first level, unless ``variables={name:
change}`` says otherwise (:mod:`._contrast_specs`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import MethodIncompatibility
from ._bayes_predictions import (
    PosteriorModel,
    posterior_comparisons,
    posterior_predictions,
)
from ._contrast_specs import (
    column_from_stored_design,
    design_levels,
    factor_changes,
    is_binary,
    numeric_change,
    sample_unavailable,
)
from ._covariance import AttrArray
from ._design import _fitted_frame, known_factor_levels, reject_unseen_levels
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
    if isinstance(model, PosteriorModel):
        return posterior_predictions(
            model,
            newdata,
            by=by,
            average=average,
            conf_level=conf_level,
            predict=predict,
        )
    fn = "avg_predictions" if average else "predictions"
    ctx = _context(model, newdata, predict)
    _Sample(model, ctx, newdata, fn)  # refuses factor levels the fit never saw
    Xs = ctx.build(ctx.frame)

    def f(th: np.ndarray) -> np.ndarray:
        return ctx.prediction(th, Xs)

    return _unit_or_average(ctx, [({}, f)], by, average, fn, conf_level)


class _Sample:
    """The estimation sample of an LDV fit, for what a contrast reads from
    it whatever rows ``newdata`` holds: the kind of a variable, the levels
    of a factor, and the sd / quartiles / range of a numeric one."""

    def __init__(
        self, model: _LDVModel, ctx: _Context, newdata: Optional[pd.DataFrame], fn: str
    ) -> None:
        self.model, self.ctx, self.fn = model, ctx, fn
        self.fit: Optional[_Context] = ctx
        if newdata is not None:
            reachable = _fitted_frame(model.result) is not None
            self.fit = _context(model, None, None) if reachable else None
            # an unseen level has no dummy: it would be given the reference
            # level's prediction
            known = known_factor_levels(model.result)
            if not known and self.fit is not None:
                known = {v: design_levels(self.fit, v) or [] for v in self.fit.factors}
            reject_unseen_levels(
                {v: lv for v, lv in known.items() if lv}, newdata, context=fn
            )

    def column(self, var: str) -> Optional[pd.Series]:
        if self.fit is not None and var in self.fit.frame.columns:
            return self.fit.frame[var]
        return column_from_stored_design(self.model.result, var)

    def sample_column(self, var: str, change: Any) -> pd.Series:
        col = self.column(var)
        if col is None:
            raise sample_unavailable(self.fn, var, change)
        return col

    def levels(self, var: str) -> List[Any]:
        for ctx in (self.fit, self.ctx):
            levels = design_levels(ctx, var)
            if levels is not None:
                return levels
        raise MethodIncompatibility(
            f"{self.fn}: the levels of factor {var!r} cannot be read from the data.",
            recovery_hint="Keep the estimation DataFrame alive, or pass newdata= "
            "with the raw factor column, the reference level included.",
            diagnostics={"variable": var},
        )


def _contrasts(
    ctx: _Context, sample: _Sample, var: str, spec: Any, fn: str
) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    frame = ctx.frame

    def frames(label: str, low: Any, high: Any) -> Any:
        return label, frame.assign(**{var: low}), frame.assign(**{var: high})

    if var in ctx.factor_vars:
        return [frames(*c) for c in factor_changes(fn, var, spec, sample.levels(var))]
    values = pd.to_numeric(frame[var], errors="coerce")
    if values.isna().any():
        raise MethodIncompatibility(
            f"{fn}: {var!r} is not numeric and not a factor of the model.",
            recovery_hint="Check the variable name.",
        )
    if spec is None:
        col = sample.column(var)
        from_fit = col is not None
        if is_binary(fn, var, values if col is None else col, from_fit):
            return [frames("1 - 0", 0, 1)]
    return [
        frames(
            *numeric_change(
                fn, var, spec, values, lambda: sample.sample_column(var, spec)
            )
        )
    ]


def ldv_comparisons(
    model: _LDVModel,
    variables: Union[str, Sequence[str], Dict[str, Any], None] = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    average: bool = True,
    conf_level: float = 0.95,
    predict: Optional[str] = None,
) -> pd.DataFrame:
    """Contrasts of predictions (``+1`` / ``1 - 0`` / level vs first, or
    the change ``variables={name: change}`` asks for)."""
    if isinstance(model, PosteriorModel):
        return posterior_comparisons(
            model,
            variables,
            newdata,
            by=by,
            average=average,
            conf_level=conf_level,
            predict=predict,
        )
    fn = "avg_comparisons" if average else "comparisons"
    ctx = _context(model, newdata, predict)
    if variables is None:
        specs: Dict[str, Any] = {
            v: None for v in ctx.variables if v in ctx.frame.columns
        }
    else:
        if isinstance(variables, str):
            variables = [variables]
        specs = (
            dict(variables)
            if isinstance(variables, dict)
            else {v: None for v in variables}
        )
        unknown = [v for v in specs if v not in ctx.variables]
        if unknown:
            raise MethodIncompatibility(
                f"{fn}: {unknown} do not enter the model.",
                recovery_hint=f"Variables in the model: {ctx.variables}.",
            )
    pieces = []
    sample = _Sample(model, ctx, newdata, fn)
    for var, spec in specs.items():
        for label, lo, hi in _contrasts(ctx, sample, var, spec, fn):
            X_lo, X_hi = ctx.build(lo), ctx.build(hi)
            if spec is not None:
                ctx.extra_designs += [X_lo, X_hi]

            def f(th: np.ndarray, _a: Any = X_lo, _b: Any = X_hi) -> np.ndarray:
                return np.asarray(ctx.prediction(th, _b) - ctx.prediction(th, _a))

            pieces.append(({"term": var, "contrast": label}, f))
    return _unit_or_average(ctx, pieces, by, average, fn, conf_level)
