"""Machine-learning models in ``sp.predictions`` / ``sp.comparisons``.

Any fitted object with ``predict`` (a regressor) or ``predict_proba`` (a
classifier) and no coefficient vector is evaluated through
:class:`_MLModel`, which offers what :class:`~._me_model._Model` offers to
the engine, without a Jacobian: the tables have estimates and no standard
errors. ``sp.inferences(method="bootstrap")`` refits the estimator to get
them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._me_model import Step, StepValue, _fitted_frame, _Model, _sorted_values

__all__ = ["class_probabilities", "feature_columns", "is_predictor"]


def is_predictor(obj: Any) -> bool:
    """Whether ``obj`` predicts but has no table of coefficients."""
    if obj is None or isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray, type)):
        return False
    if isinstance(getattr(obj, "params", None), pd.Series):
        return False
    from ._ldv_margins import ldv_model

    if ldv_model(obj) is not None:
        return False
    return callable(getattr(obj, "predict", None)) or callable(
        getattr(obj, "predict_proba", None)
    )


def feature_columns(model: Any) -> Optional[List[str]]:
    """Names of the columns the estimator was fitted on, when it has them."""
    for attribute in ("feature_names_in_", "feature_name_", "feature_names_"):
        names = getattr(model, attribute, None)
        if names is not None and len(names):
            return [str(n) for n in names]
    return None


def class_probabilities(
    model: Any, frame: pd.DataFrame, fn: str
) -> Tuple[List[Any], np.ndarray]:
    """``(classes, probabilities)`` of a classifier on ``frame``."""
    if not callable(getattr(model, "predict_proba", None)):
        raise MethodIncompatibility(
            f"{fn}: {type(model).__name__} is a classifier without "
            "predict_proba; a predicted label has no difference or average.",
            recovery_hint="Wrap it in sklearn.calibration.CalibratedClassifierCV, "
            "or use a classifier with predict_proba.",
        )
    P = np.asarray(model.predict_proba(_inputs(model, frame, fn)), dtype=float)
    if P.ndim != 2 or P.shape[0] != len(frame):
        raise MethodIncompatibility(
            f"{fn}: predict_proba returned shape {P.shape} for {len(frame)} rows; "
            "one column per class is needed.",
            recovery_hint="Multi-output classifiers are not supported.",
        )
    classes = getattr(model, "classes_", None)
    labels = list(range(P.shape[1])) if classes is None else list(classes)
    return [v.item() if hasattr(v, "item") else v for v in labels], P


def _inputs(model: Any, frame: pd.DataFrame, fn: str) -> Any:
    """The columns of ``frame`` the estimator takes, as it takes them."""
    names = feature_columns(model)
    if names is not None:
        missing = [c for c in names if c not in frame.columns]
        if missing:
            raise MethodIncompatibility(
                f"{fn}: the model was fitted on columns {missing}, which are not "
                "in newdata.",
                recovery_hint="Pass newdata= with every feature of the model.",
                diagnostics={"missing": missing},
            )
        return frame[names]
    count = getattr(model, "n_features_in_", None)
    if count is None:
        return frame
    if int(count) != frame.shape[1]:
        raise MethodIncompatibility(
            f"{fn}: the model was fitted on an array of {int(count)} unnamed "
            f"columns and newdata has {frame.shape[1]}; which are its features "
            "is not recorded.",
            recovery_hint="Fit the estimator on a DataFrame (it then records the "
            "column names), or pass newdata= with exactly its features in order.",
        )
    return frame.to_numpy()


def _is_classifier(model: Any) -> bool:
    if callable(getattr(model, "predict_proba", None)):
        return True
    return str(getattr(model, "_estimator_type", "")) == "classifier" or (
        getattr(model, "classes_", None) is not None
    )


class _Columns:
    """The part of a design backend the engine asks about: which variables
    there are and which are categorical."""

    def __init__(self, variables: List[str], frame: pd.DataFrame) -> None:
        self.variables = variables
        self._frame = frame
        self.factors: Dict[str, Any] = {}

    def is_factor(self, var: str) -> bool:
        col = self._frame[var]
        return not pd.api.types.is_numeric_dtype(col) or (
            pd.api.types.is_bool_dtype(col)
        )


class _MLModel(_Model):
    has_coefficients = False

    def __init__(
        self,
        result: Any,
        newdata: Optional[pd.DataFrame],
        fn: str,
        type: str,
    ) -> None:
        if type not in ("response", "probs"):
            raise MethodIncompatibility(
                f"{fn}: type={type!r} is not available for "
                f"{result.__class__.__name__}.",
                recovery_hint="Use 'response' (predict(), or the probability of "
                "the second class of a two-class classifier) or 'probs' (one row "
                "per class).",
            )
        frame = _fitted_frame(result) if newdata is None else newdata
        if frame is None:
            raise MethodIncompatibility(
                f"{fn}: {result.__class__.__name__} does not keep the data it was "
                "fitted on; pass newdata=.",
                recovery_hint="Pass newdata=<the rows to evaluate>, for example "
                "the training or the test DataFrame.",
            )
        if not isinstance(frame, pd.DataFrame):
            raise MethodIncompatibility(
                f"{fn}: newdata= must be a DataFrame, whose columns name the "
                "features.",
                recovery_hint="pd.DataFrame(X, columns=[...]).",
            )
        if len(frame) == 0:
            raise MethodIncompatibility(f"{fn}: newdata has no rows.")
        self.result, self.fn, self.vcov = result, fn, False
        self.fe, self.fe_free, self.fe_delta = False, True, None
        self.link = "prediction"
        self.beta, self.V = np.zeros(0), np.zeros((0, 0))
        self.frame = frame.reset_index(drop=True)
        self._source, self._newdata = None, frame
        names = feature_columns(result)
        present = [str(c) for c in self.frame.columns]
        variables = present if names is None else [c for c in names if c in present]
        self.design = _Columns(variables, self.frame)
        self._cache: List[Tuple[pd.DataFrame, List[Any], np.ndarray]] = []
        self.classes: Optional[List[Any]] = None
        if _is_classifier(result):
            self.classes = self._probabilities(self.frame)[0]
            if len(self.classes) != 2 or type == "probs":
                self.outcomes = list(self.classes)
        elif type == "probs":
            raise MethodIncompatibility(
                f"{fn}: type='probs' needs a classifier; "
                f"{result.__class__.__name__} is a regressor.",
                recovery_hint="Use type='response'.",
            )

    def _probabilities(self, frame: pd.DataFrame) -> Tuple[List[Any], np.ndarray]:
        for seen, classes, P in self._cache:
            if seen is frame:
                return classes, P
        classes, P = class_probabilities(self.result, frame, self.fn)
        self._cache = [(frame, classes, P)] + self._cache[:2]
        return classes, P

    def predictor(self, frame: pd.DataFrame, type: str, outcome: Any = None) -> Step:
        value = self._values(frame, outcome)

        def step(beta: np.ndarray, grad: bool) -> StepValue:
            return value, None

        return step

    def _values(self, frame: pd.DataFrame, outcome: Any) -> np.ndarray:
        if self.classes is not None:
            classes, P = self._probabilities(frame)
            column = 1 if outcome is None else classes.index(outcome)
            return np.asarray(P[:, column], dtype=float)
        raw = self.result.predict(_inputs(self.result, frame, self.fn))
        try:
            value = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            value = np.empty((0, 0))
        if value.ndim == 2 and value.shape[1] == 1:
            value = value[:, 0]
        if value.shape != (len(frame),):
            raise MethodIncompatibility(
                f"{self.fn}: predict() of {self.result.__class__.__name__} does "
                f"not return one number per row (shape {np.shape(raw)} for "
                f"{len(frame)} rows).",
                recovery_hint="Use a model with one numeric prediction per row.",
            )
        return value

    # -- what a contrast reads from the sample: here, the rows given -------
    def sample_frame(self) -> Optional[pd.DataFrame]:
        return self.frame

    def sample_column(self, var: str, change: Any) -> pd.Series:
        return self.frame[var]

    def factor_levels(self, var: str) -> List[Any]:
        col = self.frame[var]
        if isinstance(col.dtype, pd.CategoricalDtype):
            return list(col.cat.categories)
        return _sorted_values(col)

    def observed_levels(self, var: str) -> List[Any]:
        return _sorted_values(self.frame[var])
