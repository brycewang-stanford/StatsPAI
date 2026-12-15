"""Evaluation engines of ``sp.mchange``.

One interface over the two margins back ends of this package: single-index
models (:class:`~.margins._MarginsContext`) and the limited-dependent-
variable, two-part count and survival adapters
(:class:`~._ldv_margins._Context`). An engine averages a prediction, or the
difference of two, over the estimation sample (or evaluates it at the
means) and returns delta-method inference from one joint Jacobian.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["make_engine"]

#: one row per outcome: (estimate, std_error, statistic, p, low, high)
Rows = List[Tuple[float, float, float, float, float, float]]


def _unpack(row: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    return (
        float(row["dy/dx"]),
        float(row["se"]),
        float(row["z"]),
        float(row["pvalue"]),
        float(row["ci_lower"]),
        float(row["ci_upper"]),
    )


class _Engine(ABC):
    multi = False
    outcomes: List[Any] = [None]
    frame: pd.DataFrame
    #: estimation sample before ``at=``
    sample: pd.DataFrame
    weights: Optional[np.ndarray] = None
    variables: List[str]
    label: str = ""
    #: degrees of freedom of the reference distribution
    df: float = float("inf")

    @abstractmethod
    def levels(self, var: str) -> Optional[List[Any]]:
        """Levels of a factor of the model, base first; None for a number."""

    @abstractmethod
    def mean_prediction(self, setting: Dict[str, Any]) -> np.ndarray:
        """Mean prediction (one value per outcome) at ``setting``."""

    @abstractmethod
    def change(self, var: str, low: Any, high: Any) -> Rows:
        """Change of the prediction when ``var`` moves from low to high."""

    @abstractmethod
    def slope(self, var: str) -> Rows:
        """Marginal change of the prediction in ``var``."""


def _base_first(levels: List[Any], base: Any) -> List[Any]:
    from .margins import _same_level

    rest = [lev for lev in levels if not _same_level(lev, base)]
    return [base] + rest


class _Index(_Engine):
    """Linear, binary and log-link models: one index, one mean."""

    def __init__(
        self, result: Any, data: Any, at: Any, atmeans: bool, alpha: float
    ) -> None:
        from .margins import _SCALE_LABEL, _MarginsContext

        self.ctx = _MarginsContext(result, data, at=at, alpha=alpha)
        base = _MarginsContext(result, data, alpha=alpha) if at else self.ctx
        self.method = "mem" if atmeans else "ame"
        self.ctx.check_fe("mchange", self.ctx.link != "identity", self.method)
        self.frame = self.ctx.frame
        self.sample = base.frame
        weights = self.ctx.weights
        if isinstance(weights, str):
            raise MethodIncompatibility(
                f"mchange: the fit used weights={weights!r}, and that column is "
                "not in the data.",
                recovery_hint="Pass data= containing the weight column.",
            )
        self.weights = weights
        self.variables = [
            v for v in self.ctx.design.variables if v in self.frame.columns
        ]
        self.label = str(_SCALE_LABEL.get(self.ctx.link, self.ctx.link))
        self.df = float(self.ctx.df)

    def levels(self, var: str) -> Optional[List[Any]]:
        design = self.ctx.design
        if not design.is_factor(var):
            return None
        levels, base = design.factors[var]
        return _base_first(list(levels), base)

    def _point(self, setting: Dict[str, Any]) -> Tuple[Any, np.ndarray, np.ndarray]:
        from .margins import _mu_and_slope

        eta, X = self.ctx.index_at(setting, self.method)
        mu, slope = _mu_and_slope(self.ctx.link, eta)
        return mu, slope, X

    def mean_prediction(self, setting: Dict[str, Any]) -> np.ndarray:
        return np.array([float(self.ctx.mean(self._point(setting)[0]))])

    def change(self, var: str, low: Any, high: Any) -> Rows:
        mu0, s0, X0 = self._point({var: low})
        mu1, s1, X1 = self._point({var: high})
        est = float(self.ctx.mean(mu1 - mu0))
        grad = self.ctx.mean(s1[:, None] * X1 - s0[:, None] * X0)
        row = self.ctx.inference_row(var, est, self.ctx.ext(grad, s1 - s0))
        return [_unpack(row)]

    def slope(self, var: str) -> Rows:
        from .margins import _link_derivatives

        X, D = self.ctx.design_and_derivative(var, self.method, 1e-5)
        beta = self.ctx.beta
        eta = X @ beta + self.ctx.offset(self.method)
        d1, d2 = _link_derivatives(self.ctx.link, eta)
        direction = D @ beta
        est = float(self.ctx.mean(d1 * direction))
        grad = self.ctx.mean((d2 * direction)[:, None] * X + d1[:, None] * D)
        row = self.ctx.inference_row(var, est, self.ctx.ext(grad, d2 * direction))
        return [_unpack(row)]


class _Ldv(_Engine):
    """Models with several indices or several outcomes."""

    def __init__(
        self, model: Any, data: Any, at: Any, atmeans: bool, predict: Any, alpha: float
    ) -> None:
        from ._ldv_margins import _Context, _require_no_interactions

        self.ctx = _Context(model, data, at, None, predict, None)
        self.atmeans = atmeans
        self.alpha = alpha
        if atmeans:
            _require_no_interactions(self.ctx)
        self.frame = self.ctx.frame
        self.sample = self.ctx.sample
        self.weights = self.ctx.weights
        self.variables = [v for v in self.ctx.variables if v in self.frame.columns]
        self.multi = bool(self.ctx.multi)
        self.outcomes = list(self.ctx.outcomes)
        self.label = str(model.expression(self.ctx.opt))

    def levels(self, var: str) -> Optional[List[Any]]:
        if var not in self.ctx.factor_vars:
            return None
        if var not in self.ctx.factors:
            raise MethodIncompatibility(
                f"mchange: the levels of factor {var!r} cannot be read.",
                recovery_hint="Pass data= with the raw factor column.",
            )
        levels, base = self.ctx.factors[var]
        return _base_first(list(levels), base)

    def _designs(self, setting: Dict[str, Any]) -> List[np.ndarray]:
        Xs = self.ctx.build(self.frame.assign(**setting))
        return self.ctx.at_means(Xs) if self.atmeans else Xs

    def _average(self, unit: np.ndarray) -> np.ndarray:
        return np.asarray(unit[0] if self.atmeans else self.ctx.mean(unit))

    def mean_prediction(self, setting: Dict[str, Any]) -> np.ndarray:
        Xs = self._designs(setting)
        return self._average(self.ctx.prediction(self.ctx.model.theta, Xs))

    def _rows(self, f: Any) -> Rows:
        from .margins import _inference_dict

        est, se, _ = self.ctx.inference(f)
        return [
            _unpack(_inference_dict(float(b), float(s), np.inf, self.alpha, ""))
            for b, s in zip(est, se)
        ]

    def change(self, var: str, low: Any, high: Any) -> Rows:
        X0, X1 = self._designs({var: low}), self._designs({var: high})
        # the stencil steps must allow for regressors far from the sample
        self.ctx.extra_designs = [X0, X1]
        self.ctx._theta_steps = None

        def f(th: np.ndarray) -> np.ndarray:
            return self._average(
                self.ctx.prediction(th, X1) - self.ctx.prediction(th, X0)
            )

        return self._rows(f)

    def slope(self, var: str) -> Rows:
        Xs = self._designs({})
        Ds = self.ctx.derivative(var, self.frame, 1e-5)
        if self.atmeans:
            Ds = self.ctx.at_means(Ds)
        t = self.ctx.step(Ds)
        self.ctx.extra_designs = []
        self.ctx._theta_steps = None
        return self._rows(lambda th: self._average(self.ctx.slope(th, Xs, Ds, t)))


def make_engine(
    result: Any,
    data: Optional[pd.DataFrame],
    at: Optional[Dict[str, Any]],
    atmeans: bool,
    predict: Optional[str],
    alpha: float,
) -> _Engine:
    """The engine for ``result`` and one ``predict=`` statistic."""
    from ._choice_margins import choice_state
    from ._design import _fitted_frame
    from ._ldv_count import count_model
    from ._ldv_models import ldv_model
    from .margins import _reject_ldv_options

    if choice_state(result) is not None:
        raise MethodIncompatibility(
            "mchange: after a choice model the effect of a regressor depends on "
            "the alternative it belongs to.",
            recovery_hint="Use sp.margins(result, data=...) for the effects by "
            "outcome and alternative, or sp.margins_at(..., contrast='first') "
            "for a discrete change.",
        )
    model = ldv_model(result) or count_model(result, predict)
    if model is not None:
        return _Ldv(model, data, at, atmeans, predict, alpha)
    _reject_ldv_options(predict, None, "mchange", result)
    if data is None:
        data = _fitted_frame(result)
    return _Index(result, data, at, atmeans, alpha)
