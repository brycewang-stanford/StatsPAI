"""Fit the model of a marginaleffects-style table again on other rows."""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import numpy as np
import pandas as pd

from ..core._call_record import get_call_record
from ..exceptions import MethodIncompatibility
from ._me_model import _fitted_frame
from ._me_recipe import Recipe
from ._ml_model import feature_columns, is_predictor

__all__ = ["Refitter"]


class Refitter:
    """``refit(frame) -> fit`` and the rows it was fitted on.

    Three sources, in this order: a function the caller gives
    (``estimator=``), the recorded call of a StatsPAI fit, and
    ``clone().fit()`` of a machine-learning estimator (which then needs the
    training data and the name of the outcome).
    """

    def __init__(
        self,
        recipe: Recipe,
        estimator: Optional[Callable[[pd.DataFrame], Any]],
        data_train: Optional[pd.DataFrame],
        outcome: Optional[str],
        fn: str,
    ) -> None:
        self.fn, self.fit = fn, recipe.result
        self.outcome = outcome
        self.is_ml = is_predictor(self.fit)
        self.exact = not self.is_ml and estimator is None
        self._estimator = estimator
        self._record = None if estimator is not None else get_call_record(self.fit)
        self._features: List[str] = []
        if data_train is not None and not isinstance(data_train, pd.DataFrame):
            raise MethodIncompatibility(f"{fn}: data_train= must be a DataFrame.")
        self.frame = self._training_rows(data_train)
        if estimator is not None:
            if not callable(estimator) or hasattr(estimator, "fit"):
                raise MethodIncompatibility(
                    f"{fn}: estimator= is a function that takes a DataFrame and "
                    "returns the fitted model.",
                    recovery_hint="estimator=lambda d: sp.logit('y ~ x', data=d)",
                )
        elif self.is_ml:
            self._prepare_ml()
        elif self._record is None:
            raise MethodIncompatibility(
                f"{fn}: the call that fitted this model was not recorded, so it "
                "cannot be repeated on other rows.",
                recovery_hint="Pass estimator=, a function that fits the model to "
                "a DataFrame: estimator=lambda d: sp.logit('y ~ x', data=d).",
            )
        else:
            self._check_record()

    # -- the data ---------------------------------------------------------
    def _training_rows(self, data_train: Optional[pd.DataFrame]) -> pd.DataFrame:
        frame = _fitted_frame(self.fit) if data_train is None else data_train
        if frame is None and self.is_ml:
            raise self._ml_needs_data()
        if frame is None:
            raise MethodIncompatibility(
                f"{self.fn}: the data the model was fitted on cannot be reached.",
                recovery_hint="Pass data_train=<the DataFrame it was fitted on>.",
            )
        if self.is_ml or not hasattr(self.fit, "params"):
            return frame.reset_index(drop=True)
        from ._design import design_for
        from ._glmm_scale import glmm_sample
        from .margins import _estimation_sample

        # resample the estimation sample: rows with a missing value would
        # change the number of observations from one replicate to the next
        frame = glmm_sample(self.fit, frame)
        try:
            design = design_for(self.fit, frame)
        except MethodIncompatibility:
            return frame.reset_index(drop=True)
        sample, _ = _estimation_sample(self.fit, frame, design, restrict=True)
        return sample.reset_index(drop=True)

    # -- the three ways to fit --------------------------------------------
    def _check_record(self) -> None:
        record = self._record
        assert record is not None
        arrays = [
            name
            for name, value in list(enumerate(record.args))
            + list(record.kwargs.items())
            if isinstance(value, (np.ndarray, pd.Series)) and np.size(value) > 1
        ]
        if record.kwargs.get("svy") is not None:
            raise MethodIncompatibility(
                f"{self.fn}: the rows of a survey-design fit cannot be resampled "
                "as if they were independent.",
                recovery_hint="Use the design-based standard errors of the table.",
            )
        if arrays or len(record.frames()) != 1:
            raise MethodIncompatibility(
                f"{self.fn}: sp.{record.function} was called with arrays, which do "
                "not follow the rows when they are resampled.",
                recovery_hint="Put them in columns of one DataFrame and pass their "
                "names, or pass estimator=.",
            )

    def _ml_needs_data(self) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"{self.fn}: refitting {type(self.fit).__name__} needs the training "
            "data and the column that holds the outcome.",
            recovery_hint="Pass data_train=<the training DataFrame, outcome "
            "included> and y='<its column>'.",
            diagnostics={"outcome": self.outcome},
        )

    def _prepare_ml(self) -> None:
        if self.outcome is None or self.outcome not in self.frame.columns:
            raise self._ml_needs_data()
        names = feature_columns(self.fit)
        if names is None:
            names = [str(c) for c in self.frame.columns if c != self.outcome]
            count = getattr(self.fit, "n_features_in_", len(names))
            if count != len(names):
                raise MethodIncompatibility(
                    f"{self.fn}: the model has {count} unnamed features and "
                    f"data_train has {len(names)} columns besides the outcome.",
                    recovery_hint="Fit the estimator on a DataFrame, or pass "
                    "estimator=.",
                )
        missing = [c for c in names if c not in self.frame.columns]
        if missing:
            raise MethodIncompatibility(
                f"{self.fn}: data_train has no column {missing}.",
                recovery_hint="Pass the rows the estimator was fitted on.",
            )
        self._features = names

    def __call__(self, frame: pd.DataFrame) -> Any:
        if self._estimator is not None:
            return self._estimator(frame)
        if self.is_ml:
            from sklearn.base import clone

            fresh = clone(self.fit)
            X: Any = frame[self._features]
            if feature_columns(self.fit) is None:
                X = X.to_numpy()
            return fresh.fit(X, frame[self.outcome].to_numpy())
        import statspai as sp

        assert self._record is not None
        args, kwargs = self._record.restore(data=frame)
        return getattr(sp, self._record.function)(*args, **kwargs)

    def check(self, again: np.ndarray, estimate: np.ndarray) -> None:
        """``again``: the table from a refit on the original rows. A StatsPAI
        fit must give ``estimate`` back, or its replicates would not be
        replicates of it."""
        if not self.exact:
            return
        top = np.nanmax(np.abs(estimate), initial=0.0)
        scale = np.maximum(np.abs(estimate), 1e-3 * top) + 1e-300
        if not np.allclose(
            again / scale, estimate / scale, rtol=0.0, atol=1e-5, equal_nan=True
        ):
            raise MethodIncompatibility(
                f"{self.fn}: repeating the recorded call does not give the "
                "estimates of the table back, so its replicates would not be "
                "replicates of them.",
                recovery_hint="Has the DataFrame changed since the fit? Fit the "
                "model again, or pass data_train= or estimator=.",
                diagnostics={"max_difference": float(np.nanmax(abs(again - estimate)))},
            )
