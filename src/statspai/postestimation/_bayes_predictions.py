"""Average predictions and contrasts of a Bayesian regression fit.

``sp.avg_predictions``, ``sp.predictions``, ``sp.avg_comparisons`` and
``sp.comparisons`` after ``sp.bayes_mixed`` and ``sp.bayes_regress``. No
delta method is involved: the quantity is computed for every posterior
draw from the fit's ``posterior_epred`` and summarised over the draws.

``estimate`` is the posterior mean (what ``fit.params`` and
``fit.predict()`` report), ``std_error`` the posterior standard deviation
and ``conf_low`` / ``conf_high`` the equal-tailed credible interval. R's
``marginaleffects`` centres on the posterior median after ``brms`` by
default; the two agree as the posterior becomes symmetric. ``statistic``
and ``p_value`` have no posterior counterpart and are missing.

Whether a hierarchical fit's predictions include the group effects is
decided by ``posterior_epred`` of that fit, not here.
"""

from __future__ import annotations

import re
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._contrast_specs import factor_changes, is_binary, numeric_change

__all__ = [
    "PosteriorModel",
    "posterior_model",
    "posterior_predictions",
    "posterior_comparisons",
    "posterior_slopes",
]

#: draws x rows evaluated at a time
_CELLS = 5_000_000

#: models whose posterior_epred is a latent index, not an expected outcome
_CATEGORICAL = ("oprobit", "ologit", "mlogit")


class PosteriorModel:
    """A fit whose predictions come as posterior draws."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.kind = str(getattr(result, "model", "Bayesian"))

    def refuse(self, what: str) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"{what}: not available after a Bayesian fit.",
            recovery_hint="Use sp.avg_predictions, sp.avg_comparisons or "
            "sp.margins (average slopes), which summarise the posterior draws.",
        )

    # -- data -------------------------------------------------------------
    def stored_frame(self) -> Optional[pd.DataFrame]:
        """The estimation sample's columns, when the fit keeps them."""
        frame = getattr(self.result, "_frame", None)
        return frame if isinstance(frame, pd.DataFrame) else None

    def frame(self, newdata: Optional[pd.DataFrame], fn: str) -> pd.DataFrame:
        if newdata is not None:
            return newdata
        frame = self.stored_frame()
        if frame is None:
            raise MethodIncompatibility(
                f"{fn}: this fit does not keep the data it was estimated on.",
                recovery_hint="Pass "
                f"{'data' if fn == 'margins' else 'newdata'}=<the estimation data>.",
            )
        return frame

    def variables(self, frame: pd.DataFrame) -> List[str]:
        """Columns of ``frame`` on the right-hand side of the formula."""
        rhs = str(getattr(self.result, "formula", "")).split("~", 1)[-1]
        found = []
        for c in frame.columns:
            m = re.search(rf"(?<![\w.]){re.escape(str(c))}(?!\w)", rhs)
            if m is not None:
                found.append((m.start(), str(c)))
        return [c for _, c in sorted(found)]

    def is_factor(self, var: str, column: pd.Series) -> bool:
        rhs = str(getattr(self.result, "formula", ""))
        declared = re.search(rf"\bC\(\s*{re.escape(var)}\s*[,)]", rhs) is not None
        return declared or not pd.api.types.is_numeric_dtype(column)

    # -- draws ------------------------------------------------------------
    def epred(self, frame: pd.DataFrame) -> np.ndarray:
        """Draws (rows) by observations (columns) of the expected outcome."""
        out = np.asarray(self.result.posterior_epred(frame), dtype=float)
        if out.ndim != 2 or out.shape[1] != len(frame):
            raise MethodIncompatibility(
                "predictions: this Bayesian fit does not return one expected "
                "outcome per row.",
                recovery_hint="Use result.posterior_epred() directly.",
            )
        return out

    def blocks(self, n_rows: int) -> List[slice]:
        draws = max(len(self.result.draws), 1)
        size = max(_CELLS // draws, 1)
        return [slice(i, min(i + size, n_rows)) for i in range(0, n_rows, size)]


def posterior_model(result: Any) -> Optional[PosteriorModel]:
    """The adapter of a ``sp.bayes_mixed`` / ``sp.bayes_regress`` fit."""
    if not type(result).__module__.startswith("statspai.mcmc"):
        return None
    from ..mcmc.regress import BayesRegressResult

    if not isinstance(result, BayesRegressResult) or result._model is None:
        return None
    return PosteriorModel(result)


def _check(
    model: PosteriorModel, fn: str, type_: Optional[str], conf_level: float
) -> None:
    if type_ is not None:
        raise MethodIncompatibility(
            f"{fn}: type={type_!r} is not available after a Bayesian fit.",
            recovery_hint="type='response' is the expected outcome; "
            "result.posterior_linpred() has the linear index.",
        )
    if model.kind in _CATEGORICAL:
        raise MethodIncompatibility(
            f"{fn}: not available after a Bayesian {model.kind}, whose outcome "
            "has one probability per category.",
            recovery_hint="Use result.predict(data, what='probabilities').",
        )
    if not 0.0 < conf_level < 1.0:
        raise MethodIncompatibility(
            f"{fn}: conf_level must lie in (0, 1), got {conf_level!r}.",
            recovery_hint="conf_level=0.95 is the default.",
        )


def _summaries(draws: np.ndarray, conf_level: float) -> Dict[str, np.ndarray]:
    tail = 0.5 * (1.0 - conf_level)
    low, high = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    return {
        "estimate": draws.mean(axis=0),
        "std_error": draws.std(axis=0, ddof=1),
        "statistic": np.full(draws.shape[1], np.nan),
        "p_value": np.full(draws.shape[1], np.nan),
        "conf_low": low,
        "conf_high": high,
    }


def _evaluate(
    model: PosteriorModel,
    frame: pd.DataFrame,
    pieces: List[Tuple[Dict[str, Any], Optional[pd.DataFrame], pd.DataFrame, float]],
    by: Optional[Union[str, Sequence[str]]],
    average: bool,
    conf_level: float,
    fn: str,
) -> pd.DataFrame:
    """Tabulate ``scale * (E[y | high] - E[y | low])`` (``low`` may be None)."""
    from ._ldv_marginaleffects import _groups

    by_cols, by_keys, by_masks = _groups(frame, by, fn)
    parts: List[pd.DataFrame] = []
    for meta, low, high, scale in pieces:
        if average or by_cols:
            sums = np.zeros((len(model.result.draws), len(by_masks)))
            for block in model.blocks(len(frame)):
                values = model.epred(high.iloc[block])
                if low is not None:
                    values = values - model.epred(low.iloc[block])
                for g, mask in enumerate(by_masks):
                    sums[:, g] += values[:, mask[block]].sum(axis=1)
            averages = scale * sums / np.array([m.sum() for m in by_masks])
            table = pd.DataFrame(_summaries(averages, conf_level))
            for c, v in reversed(list(zip(by_cols, zip(*by_keys)))):
                table.insert(0, c, list(v))
        else:
            rows = []
            for block in model.blocks(len(frame)):
                values = model.epred(high.iloc[block])
                if low is not None:
                    values = values - model.epred(low.iloc[block])
                rows.append(pd.DataFrame(_summaries(scale * values, conf_level)))
            table = pd.concat(
                [
                    frame.reset_index(drop=True),
                    pd.concat(rows, ignore_index=True),
                ],
                axis=1,
            )
            table.insert(0, "rowid", np.arange(len(frame)))
        for c, v in reversed(list(meta.items())):
            table.insert(0, c, v)
        parts.append(table)
    return _labelled(model, pd.concat(parts, ignore_index=True), conf_level, fn)


def _labelled(
    model: PosteriorModel, out: pd.DataFrame, conf_level: float, fn: str
) -> pd.DataFrame:
    out.attrs.update(
        {
            "function": fn,
            "conf_level": conf_level,
            "prediction_scale": "posterior mean of the expected outcome",
            "draws": len(model.result.draws),
        }
    )
    return out


def posterior_predictions(
    model: PosteriorModel,
    newdata: Optional[pd.DataFrame],
    *,
    by: Any,
    average: bool,
    conf_level: float,
    predict: Optional[str],
) -> pd.DataFrame:
    """Posterior of the expected outcome, by row or averaged."""
    fn = "avg_predictions" if average else "predictions"
    _check(model, fn, predict, conf_level)
    if newdata is None and by is None and model.stored_frame() is None:
        # the fit keeps its design matrix even when not the data frame
        draws = np.asarray(model.result.posterior_epred(), dtype=float)
        if average:
            draws = draws.mean(axis=1, keepdims=True)
        out = pd.DataFrame(_summaries(draws, conf_level))
        if not average:
            out.insert(0, "rowid", np.arange(len(out)))
        return _labelled(model, out, conf_level, fn)
    frame = model.frame(newdata, fn)
    return _evaluate(
        model, frame, [({}, None, frame, 1.0)], by, average, conf_level, fn
    )


def _same_column(column: pd.Series) -> pd.Series:
    return column


def _requested(
    model: PosteriorModel, frame: pd.DataFrame, variables: Any, fn: str
) -> Dict[str, Any]:
    known = model.variables(frame)
    if variables is None:
        return {v: None for v in known}
    if isinstance(variables, str):
        variables = [variables]
    specs = (
        dict(variables) if isinstance(variables, dict) else {v: None for v in variables}
    )
    unknown = [v for v in specs if v not in known]
    if unknown:
        raise MethodIncompatibility(
            f"{fn}: {unknown} do not enter the model.",
            recovery_hint=f"Variables in the model: {known}.",
        )
    return specs


def posterior_comparisons(
    model: PosteriorModel,
    variables: Any,
    newdata: Optional[pd.DataFrame],
    *,
    by: Any,
    average: bool,
    conf_level: float,
    predict: Optional[str],
) -> pd.DataFrame:
    """Posterior of contrasts of the expected outcome."""
    fn = "avg_comparisons" if average else "comparisons"
    _check(model, fn, predict, conf_level)
    frame = model.frame(newdata, fn)
    stored = model.stored_frame()
    sample = frame if stored is None else stored
    pieces: List[Tuple[Dict[str, Any], Optional[pd.DataFrame], pd.DataFrame, float]] = (
        []
    )
    for var, spec in _requested(model, frame, variables, fn).items():
        column = sample[var] if var in sample.columns else frame[var]
        if model.is_factor(var, column):
            levels = (
                list(column.cat.categories)
                if isinstance(column.dtype, pd.CategoricalDtype)
                else sorted(column.dropna().unique())
            )
            changes = factor_changes(fn, var, spec, levels)
        elif spec is None and is_binary(fn, var, column, True):
            changes = [("1 - 0", 0, 1)]
        else:
            x = frame[var].astype(float)
            changes = [numeric_change(fn, var, spec, x, partial(_same_column, column))]
        for label, low, high in changes:
            pieces.append(
                (
                    {"term": var, "contrast": label},
                    frame.assign(**{var: low}),
                    frame.assign(**{var: high}),
                    1.0,
                )
            )
    return _evaluate(model, frame, pieces, by, average, conf_level, fn)


def posterior_slopes(
    model: PosteriorModel,
    data: Optional[pd.DataFrame],
    variables: Optional[List[str]],
    at: Optional[Dict[str, Any]],
    alpha: float,
) -> pd.DataFrame:
    """Posterior of average slopes, in the columns of ``sp.margins``."""
    fn = "margins"
    _check(model, fn, None, 1.0 - alpha)
    frame = model.frame(data, fn)
    if at:
        _requested(model, frame, list(at), fn)
        frame = frame.assign(**at)
    specs = _requested(model, frame, variables, fn)
    pieces: List[Tuple[Dict[str, Any], Optional[pd.DataFrame], pd.DataFrame, float]] = (
        []
    )
    for var in specs:
        column = frame[var]
        if model.is_factor(var, column):
            if variables is None:
                continue
            raise MethodIncompatibility(
                f"margins: {var!r} is a factor; a slope needs a number.",
                recovery_hint="Use sp.avg_comparisons for its level contrasts.",
            )
        x = column.astype(float)
        spread = float(x.std(ddof=0)) or max(float(np.abs(x).max()), 1.0)
        h = 1e-4 * spread
        pieces.append(
            (
                {"variable": var},
                frame.assign(**{var: x - h}),
                frame.assign(**{var: x + h}),
                0.5 / h,
            )
        )
    table = _evaluate(model, frame, pieces, None, True, 1.0 - alpha, fn)
    return table.rename(
        columns={
            "estimate": "dy/dx",
            "std_error": "se",
            "statistic": "z",
            "p_value": "pvalue",
            "conf_low": "ci_lower",
            "conf_high": "ci_upper",
        }
    )
