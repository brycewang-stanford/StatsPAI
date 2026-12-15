"""Conformal prediction intervals and sets for ``sp.predictions`` tables.

Score of a row: the absolute residual (intervals), or one minus the
predicted probability of the observed class (sets). Split conformal takes
the score's quantile on rows left out of the fit [@lei2018distribution].
CV+ scores every training row with the model fitted without its fold
[@barber2021predictive]; for classes, a class is kept when fewer than
``(1 - alpha)(n + 1)`` training rows conform better than it would
[@romano2020classification].
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..conformal_causal._conformal_core import (
    fold_labels,
    order_statistic_rank,
    plus_interval,
    split_quantile,
)
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
    warn,
)
from ._hypotheses_core import _row_positions
from ._me_model import _fitted_frame
from ._me_recipe import Recipe
from ._ml_model import is_predictor

__all__ = ["conformal_table"]

_FN = "inferences"
_SCORES = ("residual_abs", "softmax")
_DROP = (
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
    "statistic_noninf",
    "statistic_nonsup",
    "p_value_noninf",
    "p_value_nonsup",
    "p_value_equiv",
)


class _Task:
    """What is predicted: a number, or one of ``classes``."""

    def __init__(self, recipe: Recipe, table: pd.DataFrame, outcome: Optional[str]):
        from .margins import _outcome_name

        self.recipe = recipe
        result = recipe.result
        name = outcome or _outcome_name(result) or getattr(result, "_y_name", None)
        if not isinstance(name, str):
            raise MethodIncompatibility(
                f"{_FN}: which column holds the outcome is not recorded for "
                f"{type(result).__name__}.",
                recovery_hint="Pass y='<column>'.",
            )
        self.outcome = name
        self.classes: Optional[List[Any]] = None
        self.by_class = "group" in table.columns and "rowid" in table.columns
        if self.by_class:
            self.classes = list(dict.fromkeys(table["group"]))
        elif is_predictor(result):
            labels = getattr(result, "classes_", None)
            if labels is not None and callable(getattr(result, "predict_proba", None)):
                self.classes = list(labels)
        elif table.attrs.get("prediction_scale") in ("logit", "probit", "cloglog"):
            self.classes = [0, 1]

    def probabilities(self, table: pd.DataFrame) -> np.ndarray:
        """Rows by classes."""
        p = table["estimate"].to_numpy(dtype=float)
        if not self.by_class:
            return np.column_stack([1.0 - p, p])
        assert self.classes is not None
        return np.asarray(p.reshape(len(self.classes), -1).T)

    def observed(self, table: pd.DataFrame) -> np.ndarray:
        """The outcome of the rows ``table`` was computed for."""
        rows = table
        if self.by_class:
            rows = table[table["group"] == table["group"].iloc[0]]
        if self.outcome in rows.columns:
            return np.asarray(rows[self.outcome])
        from patsy import PatsyError, dmatrix

        try:
            built = np.asarray(dmatrix(f"0 + {self.outcome}", rows, NA_action="raise"))
        except (PatsyError, NameError, KeyError) as exc:
            raise MethodIncompatibility(
                f"{_FN}: the outcome {self.outcome!r} cannot be computed from the "
                "calibration rows.",
                recovery_hint="The rows need the outcome column(s) of the model.",
            ) from exc
        return np.asarray(built[:, 0], dtype=float)

    def scores(self, table: pd.DataFrame, score: str) -> np.ndarray:
        y = self.observed(table)
        if score == "residual_abs":
            fitted = table["estimate"].to_numpy(dtype=float)
            return np.asarray(np.abs(y.astype(float) - fitted))
        assert self.classes is not None
        position = {str(c): j for j, c in enumerate(self.classes)}
        position.update({_plain(c): j for j, c in enumerate(self.classes)})
        codes = [position.get(_plain(v), -1) for v in y]
        unknown = sorted({str(v) for v, c in zip(y, codes) if c < 0})
        if unknown:
            raise MethodIncompatibility(
                f"{_FN}: outcome value(s) {unknown[:5]} are not classes of the "
                f"model ({[str(c) for c in self.classes]}).",
                recovery_hint="Drop the rows, or fit the model on data that has "
                "every class.",
            )
        P = self.probabilities(table)
        return np.asarray(1.0 - P[np.arange(len(y)), codes])


def _plain(value: Any) -> str:
    """1, 1.0 and '1' are the same class."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if number.is_integer() else repr(number)


def _predict(recipe: Recipe, fit: Any, rows: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return recipe.rerun(fit, rows)


def _complete(rows: pd.DataFrame, task: _Task) -> pd.DataFrame:
    """Rows whose outcome is known."""
    from .margins import _outcome_columns

    columns = _outcome_columns(task.outcome, rows)
    if not columns:
        raise MethodIncompatibility(
            f"{_FN}: the rows have no outcome column {task.outcome!r}.",
            recovery_hint="Conformal inference compares predictions with observed "
            "outcomes; keep the outcome in data_calib= / data_train=.",
        )
    return rows[rows[columns].notna().all(axis=1)]


def conformal_table(
    x: pd.DataFrame,
    recipe: Recipe,
    method: str,
    level: float,
    *,
    data_train: Optional[pd.DataFrame],
    data_calib: Optional[pd.DataFrame],
    outcome: Optional[str],
    score: Optional[str],
    folds: int,
    estimator: Any,
    seed: Optional[int],
) -> pd.DataFrame:
    if recipe.kind != "predictions" or recipe.transforms or not recipe.unit_level:
        raise MethodIncompatibility(
            f"{_FN}: a conformal interval is for the outcome of a row, so it "
            "needs the unit-level table of sp.predictions.",
            recovery_hint="sp.inferences(sp.predictions(fit, newdata=new), "
            f"{method!r}, ...); for averages and contrasts use 'bootstrap'.",
        )
    if recipe.settings.get("type", "response") not in ("response", "probs"):
        raise MethodIncompatibility(
            f"{_FN}: conformal intervals need predictions on the scale of the "
            f"outcome, not type={recipe.settings['type']!r}.",
            recovery_hint="Use type='response' in sp.predictions.",
        )
    if recipe.newdata is None:
        raise MethodIncompatibility(
            f"{_FN}: the rows predicted are those the model was fitted on; a "
            "conformal interval covers the outcome of new rows.",
            recovery_hint="sp.predictions(fit, newdata=<new rows>). To check "
            "coverage, hold rows out of the fit.",
        )
    positions = _row_positions(x)
    task = _Task(recipe, x, outcome)
    if score is None:
        score = "residual_abs" if task.classes is None else "softmax"
    if score not in _SCORES or (score == "softmax" and task.classes is None):
        raise MethodIncompatibility(
            f"{_FN}: conformal_score={score!r} is not available for this model.",
            recovery_hint="'residual_abs' for a numeric outcome, 'softmax' for "
            "class probabilities.",
            diagnostics={"classes": task.classes},
        )
    if task.by_class and (score != "softmax" or positions is not None):
        raise MethodIncompatibility(
            f"{_FN}: a model with several classes needs conformal_score='softmax' "
            "and the whole table of predictions (every class of every row).",
            recovery_hint="Choose the rows in newdata=, not in the table.",
        )
    alpha = 1.0 - level
    args = (x, recipe, task, score, alpha)
    if method == "conformal_split":
        unused = {"data_train": data_train, "estimator": estimator}
        used = [k for k, v in unused.items() if v is not None]
        if used:
            raise MethodIncompatibility(
                f"{_FN}: {used} have no use with method='conformal_split'.",
                recovery_hint="The model is not fitted again; pass data_calib=.",
            )
        ends, sets, n = _split(*args, data_calib)
    else:
        if data_calib is not None:
            raise MethodIncompatibility(
                f"{_FN}: data_calib= has no use with method='conformal_cv+', "
                "which calibrates on the folds of the training data.",
                recovery_hint="Drop it, or use method='conformal_split'.",
            )
        ends, sets, n = _cv_plus(*args, data_train, estimator, folds, seed)
    out = x.drop(columns=[c for c in _DROP if c in x.columns and c != "estimate"])
    if sets is not None:
        if task.by_class:
            out = out[out["group"] == out["group"].iloc[0]].drop(
                columns=["group", "estimate"]
            )
            out = out.reset_index(drop=True)
        out["pred_set"] = sets
    else:
        assert ends is not None
        out["pred_low"], out["pred_high"] = ends
    out.attrs = {
        "function": x.attrs.get("function", "predictions"),
        "inference": method,
        "conf_level": level,
        "conformal_score": score,
        "n_calibration": n,
    }
    if method == "conformal_cv+":
        out.attrs["folds"] = int(folds)
    return out


_Ends = Optional[Tuple[np.ndarray, np.ndarray]]
_Sets = Optional[List[Tuple[Any, ...]]]


def _as_sets(keep: np.ndarray, task: _Task) -> _Sets:
    assert task.classes is not None
    return [tuple(c for c, k in zip(task.classes, row) if k) for row in keep]


def _split(
    x: pd.DataFrame,
    recipe: Recipe,
    task: _Task,
    score: str,
    alpha: float,
    data_calib: Optional[pd.DataFrame],
) -> Tuple[_Ends, _Sets, int]:
    if not isinstance(data_calib, pd.DataFrame):
        raise MethodIncompatibility(
            f"{_FN}: method='conformal_split' needs data_calib=, rows with the "
            "outcome that the model was not fitted on.",
            recovery_hint="Split the sample, fit on one part and pass the other, "
            "or use method='conformal_cv+'.",
        )
    _warn_if_fitted_on(recipe, data_calib)
    rows = _complete(data_calib, task)
    scores = task.scores(_predict(recipe, recipe.result, rows), score)
    q = split_quantile(scores, alpha)
    _warn_if_unbounded(len(scores), alpha)
    if score == "residual_abs":
        centre = x["estimate"].to_numpy(dtype=float)
        return (centre - q, centre + q), None, len(scores)
    keep = 1.0 - task.probabilities(x) <= q
    return None, _as_sets(keep, task), len(scores)


def _cv_plus(
    x: pd.DataFrame,
    recipe: Recipe,
    task: _Task,
    score: str,
    alpha: float,
    data_train: Optional[pd.DataFrame],
    estimator: Any,
    folds: int,
    seed: Optional[int],
) -> Tuple[_Ends, _Sets, int]:
    from ._refit import Refitter

    refit = Refitter(recipe, estimator, data_train, task.outcome, _FN)
    frame = _complete(refit.frame, task).reset_index(drop=True)
    n = len(frame)
    if isinstance(folds, bool) or int(folds) != folds or not 2 <= folds <= n:
        raise MethodIncompatibility(
            f"{_FN}: folds must be a whole number from 2 to {n}, the number of "
            f"training rows; got {folds!r}.",
            recovery_hint="folds=10 is usual.",
        )
    label = fold_labels(n, int(folds), np.random.default_rng(seed))
    residual = np.empty(n)
    positions = _row_positions(x)
    # (points, training rows) or (points, classes, training rows)
    left_out: Optional[np.ndarray] = None
    for k in range(int(folds)):
        held = label == k
        fit = refit(frame[~held].reset_index(drop=True))
        mine = _predict(recipe, fit, frame[held].reset_index(drop=True))
        there = _predict(recipe, fit, recipe.newdata)  # type: ignore[arg-type]
        own = task.scores(mine, score)
        if len(own) != held.sum():
            raise DataInsufficient(
                f"{_FN}: training rows with missing regressors cannot be scored.",
                recovery_hint="Drop incomplete rows from data_train=.",
            )
        residual[held] = own
        if score == "residual_abs":
            value = there["estimate"].to_numpy(dtype=float)
        else:
            _same_classes(task, there)
            value = 1.0 - task.probabilities(there)
        if positions is not None:
            value = value[positions]
        if left_out is None:
            left_out = np.empty(value.shape + (n,))
        left_out[..., held] = value[..., None]
    assert left_out is not None
    _warn_if_unbounded(n, alpha)
    if score == "residual_abs":
        return plus_interval(left_out, residual, alpha), None, n
    beaten = np.sum(residual[None, None, :] < left_out, axis=2)
    _, k_high = order_statistic_rank(n, alpha)
    return None, _as_sets(beaten < k_high, task), n


def _same_classes(task: _Task, table: pd.DataFrame) -> None:
    if not task.by_class:
        return
    seen = list(dict.fromkeys(table["group"]))
    if [str(c) for c in seen] != [str(c) for c in task.classes or []]:
        raise DataInsufficient(
            f"{_FN}: a class is missing from a training fold (fitted classes "
            f"{[str(c) for c in seen]}).",
            recovery_hint="Use more folds, or merge rare classes.",
        )


def _warn_if_unbounded(n: int, alpha: float) -> None:
    if order_statistic_rank(n, alpha)[1] > n:
        warn(
            AssumptionWarning,
            f"{_FN}: {n} calibration rows are too few for a coverage of "
            f"{1 - alpha:g}; the interval is infinite (or the set holds every "
            "class).",
            recovery_hint=f"At least {int(np.ceil(1 / alpha - 1e-9)) - 1} rows "
            "are needed at this level.",
            stacklevel=6,
        )


def _warn_if_fitted_on(recipe: Recipe, data_calib: pd.DataFrame) -> None:
    """Calibration rows that the model has seen have too small residuals."""
    frame = _fitted_frame(recipe.result)
    if frame is None or len(data_calib) == 0:
        return
    shared = [c for c in data_calib.columns if c in frame.columns]
    inside = data_calib.index.isin(frame.index)
    if not shared or not inside.any() or not frame.index.is_unique:
        return
    mine = data_calib.loc[inside, shared].reset_index(drop=True)
    theirs = frame.loc[data_calib.index[inside], shared].reset_index(drop=True)
    seen = int((mine.astype(object) == theirs.astype(object)).all(axis=1).sum())
    if seen > 0.5 * len(data_calib):
        warn(
            AssumptionWarning,
            f"{_FN}: {seen} of the {len(data_calib)} calibration rows are rows the "
            "model was fitted on; their residuals are too small, and the "
            "intervals will cover less than the level says.",
            recovery_hint="Fit on other rows, or use method='conformal_cv+'.",
            stacklevel=5,
        )
