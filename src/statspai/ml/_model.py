"""What the fitted prediction models share: predictions on a DataFrame,
test error, partial dependence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, TypeVar, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._frame import Predictors, Training, _evaluate, wrap_prediction

__all__ = ["PredictionModel"]

R = TypeVar("R")


@dataclass(repr=False)
class PredictionModel(ResultProtocolMixin):
    """Base of the results of the prediction functions.

    Attributes
    ----------
    task : {'regression', 'classification'}
    classes : list or None
        Classes of the outcome, in the order of the columns of
        ``predict(type='prob')``.
    y : str
    x : list of str
    n_obs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> d = pd.DataFrame({"a": np.arange(20.0)}).assign(y=lambda t: 2 * t.a)
    >>> fit = sp.knn(d, "y", ["a"], k=1)
    >>> fit.task, fit.n_obs
    ('regression', 20)
    """

    task: str
    classes: Optional[List[Any]]
    y: str
    x: List[str]
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)
    _predictors: Optional[Predictors] = field(default=None, repr=False)

    _function = "model"

    # implemented by each model, on a frame of complete predictor rows
    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted means, or an ``n x K`` table of class scores that add up
        to one (shares of votes, probabilities)."""
        raise NotImplementedError

    def _class(self, frame: pd.DataFrame) -> np.ndarray:
        score = self._score(frame)
        best = score >= score.max(axis=1, keepdims=True) * (1 - 1e-12)
        return np.asarray(best.argmax(axis=1))

    def _complete(self, data: Any) -> Any:
        assert self._predictors is not None
        frame = self._predictors.raw(data)
        missing = frame.isna().any(axis=1).to_numpy()
        return frame.loc[~missing], missing

    @accepts_frames
    def predict(self, data: Any, type: str = "auto") -> Any:
        """Predictions for new rows. A number, or for classes the predicted
        class (``type='class'``, the default) or a DataFrame with one column
        per class (``'prob'``). A row with a missing predictor gets a
        missing prediction; a level that was not in the training data is an
        error."""
        if type not in ("auto", "response", "class", "prob"):
            raise MethodIncompatibility(
                f"{self._function}: type must be 'class', 'prob' or 'response', "
                f"got {type!r}."
            )
        if type in ("class", "prob") and self.classes is None:
            raise MethodIncompatibility(
                f"{self._function}: type={type!r} needs an outcome with classes.",
                recovery_hint="Fit with task='classification'.",
            )
        frame, missing = self._complete(data)
        if self.classes is None:
            out = self._score(frame)
            return wrap_prediction(out, data, missing, None, "response")
        if type == "prob":
            out = self._score(frame)
            return wrap_prediction(out, data, missing, self.classes, "prob")
        return wrap_prediction(self._class(frame), data, missing, self.classes, "class")

    @accepts_frames
    def test_error(self, data: Any) -> float:
        """Error on other data that hold the outcome: the mean squared error,
        or the share of rows put in a wrong class."""
        guess = self.predict(data)
        info = self.model_info.get("_outcome_info")
        actual = data[self.y] if info is None else _evaluate(info, data)
        use = (guess.notna() & actual.notna()).to_numpy()
        if self.classes is not None:
            a = np.asarray(actual[use], dtype=object)
            return float(np.mean(a != np.asarray(guess[use], dtype=object)))
        gap = actual[use].to_numpy(dtype=float) - guess[use].to_numpy(dtype=float)
        return float(np.mean(gap**2))

    @accepts_frames
    def partial_dependence(
        self,
        data: Any,
        variable: str,
        grid: Union[None, int, Sequence[Any]] = None,
    ) -> pd.DataFrame:
        """Average prediction over the rows of ``data`` with ``variable`` set
        to each value of ``grid`` (levels of a category; for a number its
        values, or with an integer that many quantiles, 20 by default). For
        classes, one column of mean scores per class."""
        if variable not in self.x:
            raise ColumnNotFound.from_missing(
                [variable], self.x, context=f"{self._function} partial_dependence()"
            )
        assert self._predictors is not None
        frame, _ = self._complete(data)
        values: List[Any]
        if variable in self._predictors.levels:
            values = list(self._predictors.levels[variable]) if grid is None else []
            if not values:
                values = list(np.atleast_1d(np.asarray(grid, dtype=object)))
        elif grid is None or isinstance(grid, (int, np.integer)):
            q = np.linspace(0, 1, 20 if grid is None else int(grid))
            values = list(np.unique(np.quantile(frame[variable].astype(float), q)))
        else:
            values = [float(v) for v in grid]
        rows = []
        for v in values:
            changed = frame.copy()
            changed[variable] = v
            rows.append(np.atleast_1d(self._score(changed).mean(axis=0)))
        names = ["prediction"] if self.classes is None else list(self.classes)
        out = pd.DataFrame(rows, columns=names)
        out.insert(0, variable, values)
        return out

    def _head(self, title: str) -> List[str]:
        lines = [
            title,
            "-" * 60,
            f"Outcome           : {self.y} ({self.task})",
            f"Observations      : {self.n_obs}",
            f"Predictors        : {len(self.x)}",
        ]
        if self.classes is not None:
            shown = ", ".join(map(str, self.classes[:8]))
            lines.append(f"Classes           : {shown}")
        return lines

    def summary(self) -> str:
        return "\n".join(self._head(self._function))

    def __repr__(self) -> str:
        return self.summary()


def common_fields(t: Training) -> Dict[str, Any]:
    return {
        "task": "classification" if t.classification else "regression",
        "classes": t.classes,
        "y": t.outcome,
        "x": list(t.predictors.names),
        "n_obs": t.n,
        "_predictors": t.predictors,
    }


def importance_lines(table: pd.DataFrame, top: int = 15) -> List[str]:
    shown = table.head(top).to_string(float_format=lambda v: f"{v:.4g}")
    more = [f"... and {len(table) - top} more"] if len(table) > top else []
    return ["", "Importance", shown, *more]


def confusion(actual: np.ndarray, guess: np.ndarray, classes: List[Any]) -> Any:
    """Counts with the actual class in the rows, and the error of each."""
    K = len(classes)
    table = np.zeros((K, K), dtype=int)
    np.add.at(table, (actual.astype(int), guess.astype(int)), 1)
    out = pd.DataFrame(
        table, index=pd.Index(classes, name="actual"), columns=list(classes)
    )
    total = table.sum(axis=1)
    out["error"] = 1.0 - np.diag(table) / np.where(total > 0, total, 1)
    return out


def attach(result: R, t: Training, data: pd.DataFrame, name: str, **params: Any) -> R:
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function=f"sp.ml.{name}",
        params={"y": t.outcome, "x": list(t.predictors.names), **params},
        data=data,
    )
    return result
