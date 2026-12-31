"""The model context behind ``sp.predictions`` / ``comparisons`` / ``slopes``.

Split from ``marginaleffects.py``: the fitted model seen as a function of
its coefficients (:class:`_Model`), the rows it is evaluated on
(counterfactual copies, low / high frames of a contrast), averaging with the
Jacobian carried along, and the returned table.

A quantity is kept as a list of *steps*, functions ``(beta, grad) ->
(estimates, Jacobian or None)``. The delta method calls each once with the
Jacobian; ``sp.inferences(method="simulation")`` calls the same steps at
drawn coefficients without it.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import refuse_weights
from ..exceptions import AssumptionWarning, MethodIncompatibility
from ._contrast_specs import (
    column_from_stored_design,
    design_levels,
    factor_changes,
    is_binary,
    numeric_change,
    sample_unavailable,
)
from ._covariance import AttrArray, inference_df, require_covariance
from ._design import (
    design_for,
    known_factor_levels,
    reject_perfect_rows,
    reject_unseen_levels,
    rows_without_prediction,
)
from ._glmm_scale import GLMM_PREDICTION, glmm_sample, is_glmm
from .margins import (
    _estimation_sample,
    _IndexScaleView,
    _link_derivatives,
    _mu_and_slope,
    _offset,
    _response_link,
)

#: estimates and, when asked for, their Jacobian
StepValue = Tuple[np.ndarray, Optional[np.ndarray]]
#: a quantity as a function of the coefficients: ``(beta, grad)``
Step = Callable[[np.ndarray, bool], StepValue]


# ---------------------------------------------------------------------------
# Model context
# ---------------------------------------------------------------------------


def _fitted_frame(result: Any) -> Optional[pd.DataFrame]:
    """The DataFrame the model was fitted on, if the result still reaches it."""
    from ..core._call_record import get_call_record

    record = get_call_record(result)
    if record is None:
        return None
    for ref in record.frames().values():
        frame = ref.get()
        if frame is not None:
            return frame
    return None


class _Model:
    #: outcomes with a prediction each (a classifier with several classes);
    #: ``[None]`` for the one prediction of an index model
    outcomes: Sequence[Any] = (None,)
    #: whether the model has coefficients to differentiate
    has_coefficients = True

    def __init__(
        self,
        result: Any,
        newdata: Optional[pd.DataFrame],
        fn: str,
        vcov: bool = True,
    ) -> None:
        from ..fixest._fixef import has_fixed_effects
        from ._ldv_margins import ldv_model

        if ldv_model(result) is not None:
            info = getattr(result, "model_info", None) or {}
            kind = info.get("model_type") or type(result).__name__
            raise MethodIncompatibility(
                f"{fn}: not available after this model ({kind}): its predictions "
                "are not one linear index through a link.",
                recovery_hint="sp.margins(result, data=...) gives the same "
                "derivatives there, sp.margins_at the predictions at chosen "
                "values; predict= names the quantity (Stata's margins).",
            )
        self.result = result
        self.fn = fn
        self.vcov = bool(vcov)
        self.fe = has_fixed_effects(result)
        # whether the estimates are free of the absorbed fixed effects (set
        # by the caller; a contrast or slope of a linear index is)
        self.fe_free = False
        # set by prepare_fe when the effects count as parameters
        self.fe_delta: Any = None
        self.link = _response_link(result)
        params = getattr(result, "params", None)
        if not isinstance(params, pd.Series):
            raise MethodIncompatibility(
                f"{fn}: needs a regression-type result with a params Series.",
                recovery_hint="Use it after sp.regress / sp.logit / sp.probit / "
                "sp.poisson / sp.glm / sp.nbreg.",
            )
        self.beta = params.to_numpy(dtype=float)
        self.cov_source = result
        if (getattr(result, "model_info", None) or {}).get("irr"):
            self.beta = np.log(self.beta)
            self.cov_source = _IndexScaleView(result)
        self._source = _fitted_frame(result)
        self._newdata = newdata
        self._sample: Optional[pd.DataFrame] = None
        self._sample_design: Any = None
        if newdata is None:
            frame = self._source
            if frame is None:
                raise MethodIncompatibility(
                    f"{fn}: the data the model was fitted on is no longer "
                    "available; pass newdata=.",
                    recovery_hint="Pass newdata=<the estimation data>.",
                )
            frame = glmm_sample(result, frame)
            self.design = design_for(result, frame)
            frame, _ = _estimation_sample(result, frame, self.design, restrict=True)
        else:
            frame = newdata
            # A level the fit never saw would be given the base level's
            # dummies, so its prediction would be the base level's.
            known = known_factor_levels(result)
            if not known and self._source is not None:
                known = known_factor_levels(result, design_for(result, self._source))
            reject_unseen_levels(known, frame, context=fn)
            self.design = design_for(result, frame)
            needed = [v for v in self.design.variables if v in frame.columns]
            frame = frame.loc[frame[needed].notna().all(axis=1)] if needed else frame
            gone = rows_without_prediction(result, frame)
            if gone is not None:
                warnings.warn(
                    f"{fn}: {int(gone.sum())} row(s) of newdata are in a category "
                    "that predicts the outcome perfectly. The fit left the "
                    "category out and has no prediction for it; the rows are "
                    "left out.",
                    UserWarning,
                    stacklevel=4,
                )
                frame = frame.loc[~gone]
        if len(frame) == 0:
            raise MethodIncompatibility(f"{fn}: no complete rows to evaluate.")
        self.frame = frame.reset_index(drop=True)
        self.V = require_covariance(self.cov_source, np.ones((1, self.beta.size)), fn)

    # -- the sample the model was fitted on -------------------------------
    def sample_frame(self) -> Optional[pd.DataFrame]:
        """The estimation sample, or None when it is out of reach."""
        if self._newdata is None:
            return self.frame
        if self._source is None:
            return None
        if self._sample is None:
            source = glmm_sample(self.result, self._source)
            design = design_for(self.result, source)
            self._sample, _ = _estimation_sample(
                self.result, source, design, restrict=True
            )
            self._sample_design = design
        return self._sample

    def sample_column(self, var: str, change: Any) -> pd.Series:
        """``var`` in the estimation sample, or a refusal naming ``change``."""
        sample = self.sample_frame()
        if sample is not None and var in sample.columns:
            return cast(pd.Series, sample[var])
        stored = column_from_stored_design(self.result, var)
        if stored is None:
            raise sample_unavailable(self.fn, var, change)
        return stored

    def factor_levels(self, var: str) -> List[Any]:
        """Levels of a factor in the fitted model, the reference first.

        Never the levels ``newdata`` happens to show: a grid of one level
        is still contrasted with the model's reference, as in
        marginaleffects.
        """
        sample = self.sample_frame()
        design = self.design if self._newdata is None else self._sample_design
        levels = design_levels(design, var)
        if levels is not None:
            return levels
        recorded = known_factor_levels(self.result).get(var)
        if recorded:
            return list(recorded)
        levels = design_levels(self.design, var)
        if levels is not None:
            return levels
        if sample is not None and var in sample.columns:
            return _sorted_values(sample[var])
        if var in self.frame.columns and pd.api.types.is_bool_dtype(self.frame[var]):
            return [False, True]
        raise MethodIncompatibility(
            f"{self.fn}: the levels of the factor {var!r} cannot be read: the "
            "fit did not record them, its estimation data is no longer "
            "reachable, and newdata does not show the reference level.",
            recovery_hint="Keep the estimation DataFrame alive, or add a row "
            "with the reference level to newdata.",
            diagnostics={"variable": var},
        )

    def observed_levels(self, var: str) -> List[Any]:
        """Every value of a factor the estimation sample shows."""
        sample = self.sample_frame()
        if sample is not None and var in sample.columns:
            return _sorted_values(sample[var])
        return self.factor_levels(var)

    def check_fe_inference(self) -> None:
        """Refuse standard errors that would ignore the effects' uncertainty.

        As R marginaleffects does on a fixest model: a prediction, or any
        quantity of a non-linear model, depends on the estimated fixed
        effects, whose sampling variance the coefficient covariance does
        not carry. Contrasts and slopes of a linear index do not.
        """
        if self.fe and self.vcov and not self.fe_free and self.fe_delta is None:
            raise MethodIncompatibility(
                f"{self.fn}: the fit absorbed fixed effects, and this quantity "
                "depends on their estimates, whose uncertainty the coefficient "
                "covariance does not carry (marginaleffects refuses the same "
                "standard errors on a fixest model).",
                recovery_hint="Pass vcov=False for the estimates without "
                "standard errors, or include the effects as C() terms in a "
                "model without absorption.",
            )

    def prepare_fe(self, averaged: bool) -> None:
        """Count the absorbed effects as parameters for an average that
        depends on them, as Stata's ``margins`` after ``poisson y x i.g``
        (``_fe_delta.py``). The Jacobian then carries one more column, the
        derivative with respect to the row's linear index, which
        :func:`_average` spreads over the evaluation rows."""
        if not (self.fe and self.vcov and not self.fe_free):
            return
        if not averaged:
            self.check_fe_inference()
        from ._fe_delta import build_fe_delta

        source = self._source if self._source is not None else self._newdata
        self.fe_delta = build_fe_delta(self.result, source, self.design, self.fn)
        self._D_eval = self.fe_delta.eval_codes(self.frame, self.fn)

    def _with_index(self, jac: np.ndarray, slope: np.ndarray) -> np.ndarray:
        if self.fe_delta is None:
            return jac
        return np.column_stack([jac, np.broadcast_to(slope, (jac.shape[0],))])

    # -- predictions on the response or link scale -----------------------
    def predictor(self, frame: pd.DataFrame, type: str, outcome: Any = None) -> Step:
        """Unit predictions as a function of the coefficients."""
        reject_perfect_rows(self.result, frame, self.fn)
        X = self.design.build(frame)
        offset = _offset(self.result, frame)
        link = self.link

        def step(beta: np.ndarray, grad: bool) -> StepValue:
            eta = X @ beta + offset
            if type == "link":
                jac = self._with_index(X, np.ones(len(eta))) if grad else None
                return eta, jac
            mu, dmu = _mu_and_slope(link, eta)
            jac = self._with_index(dmu[:, None] * X, dmu) if grad else None
            return mu, jac

        return step

    def slope(self, frame: pd.DataFrame, var: str, eps: float, type: str) -> Step:
        """Unit derivative d prediction / d var as a function of the
        coefficients."""
        X = self.design.build(frame)
        D = self.design.derivative(frame, var, eps)
        offset = _offset(self.result, frame)
        link = self.link

        def step(beta: np.ndarray, grad: bool) -> StepValue:
            deta = D @ beta
            if type == "link":
                jac = self._with_index(D, np.zeros(len(deta))) if grad else None
                return deta, jac
            f1, f2 = _link_derivatives(link, X @ beta + offset)
            jac = None
            if grad:
                jac = (f2 * deta)[:, None] * X + f1[:, None] * D
                jac = self._with_index(jac, f2 * deta)
            return f1 * deta, jac

        return step


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _sorted_values(values: pd.Series) -> List[Any]:
    """Distinct values in a fixed order, whatever their type."""
    return sorted(pd.unique(values.dropna()), key=lambda v: (str(type(v)), v))


def _resolve_df(df: Any, result: Any) -> float:
    if df is None:
        return np.inf
    if isinstance(df, str):
        if df != "model":
            raise MethodIncompatibility("df must be None, 'model' or a number.")
        return inference_df(result)
    return float(df)


def inference_columns(
    est: np.ndarray, se: np.ndarray, df: float, conf_level: float, null: Any = 0.0
) -> Dict[str, np.ndarray]:
    """Statistic, p-value and interval of estimates with standard errors."""
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (est - null) / se
    dist = stats.norm if not np.isfinite(df) else stats.t(df)
    q = dist.ppf(0.5 + conf_level / 2)
    return {
        "std_error": se,
        "statistic": stat,
        "p_value": 2 * dist.sf(np.abs(stat)),
        "conf_low": est - q * se,
        "conf_high": est + q * se,
    }


def _table(
    model: _Model,
    steps: Sequence[Step],
    meta: pd.DataFrame,
    *,
    df: float,
    conf_level: float,
    fn: str,
    recipe: Any = None,
) -> pd.DataFrame:
    """Evaluate ``steps`` at the estimates and tabulate them with ``meta``."""
    grad = model.vcov
    if grad:
        model.check_fe_inference()
    values = [step(model.beta, grad) for step in steps]
    est = np.concatenate([v[0] for v in values])
    out = meta.reset_index(drop=True).copy()
    out["estimate"] = est
    attrs: Dict[str, Any] = {
        "function": fn,
        "conf_level": conf_level,
        "prediction_scale": model.link,
    }
    if recipe is not None:
        # with no Jacobian, what tells sp.inferences which rows a subset holds
        attrs["jacobian_index"] = tuple(out.index)
        recipe.steps = list(steps)
        recipe.beta, recipe.V = model.beta, model.V
        recipe.coefficients_only = not model.fe or model.fe_free
        attrs["recipe"] = recipe
    if grad:
        jac = np.vstack([cast(np.ndarray, v[1]) for v in values])
        V_coef = model.V
        if model.fe_delta is not None:
            from ._fe_delta import factor

            k = model.beta.size
            cov = model.fe_delta.cov(jac[:, :k], jac[:, k:], model._D_eval)
            # the hypotheses() attrs: a factor of the estimates' covariance
            jac, V_coef = factor(cov), np.eye(cov.shape[0])
        se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", jac, V_coef, jac), 0.0))
        for name, column in inference_columns(est, se, df, conf_level).items():
            out[name] = column
        attrs.update(
            {
                # wrapped: a bare ndarray in attrs breaks print / pd.concat
                "jacobian": AttrArray(jac),
                "vcov_coefficients": AttrArray(V_coef),
                # the rows the Jacobian describes, so a subset of the table
                # is tested with its own rows
                "jacobian_index": tuple(out.index),
                "df": df,
            }
        )
    out.attrs.update(attrs)
    if model.has_coefficients and is_glmm(model.result):
        out.attrs["random_effects"] = GLMM_PREDICTION
    return out


def _weights(model: _Model, wts: Any) -> Optional[np.ndarray]:
    if wts is None or wts is False:
        return None
    if wts is True:
        from ._design import model_setting

        spec = model_setting(model.result, "weights")
        if not isinstance(spec, str) or spec not in model.frame.columns:
            raise MethodIncompatibility(
                f"{model.fn}: wts=True asks for the fit's weights, but the fit "
                "had no weight column in this data.",
                recovery_hint="Pass wts='<column>' instead.",
            )
        wts = spec
    if isinstance(wts, str):
        if wts not in model.frame.columns:
            raise MethodIncompatibility(f"{model.fn}: weight column {wts!r} not found.")
        w = np.array(model.frame[wts], dtype=float)
    else:
        w = np.array(wts, dtype=float).ravel()
    if w.size != len(model.frame):
        raise MethodIncompatibility(f"{model.fn}: wts has the wrong length.")
    refuse_weights(w, f"wts {wts!r}" if isinstance(wts, str) else "wts", model.fn)
    lost = np.isnan(w)
    if lost.any():
        # a row without a weight has no place in a weighted average, as in
        # Stata margins; a zero weight says the same and needs no warning
        warnings.warn(
            f"{model.fn}: {int(lost.sum())} row(s) with a missing weight have no "
            "part in the averages.",
            AssumptionWarning,
            stacklevel=4,
        )
        w[lost] = 0.0
    return w


def _weights_for_grid(model: _Model, wts: Any, n_rows: int) -> Optional[np.ndarray]:
    """Weights for a frame that may hold several counterfactual copies.

    An array given for the original rows is repeated for each copy.
    """
    copies = len(model.frame) // max(n_rows, 1)
    if copies > 1 and wts is not None and not isinstance(wts, (str, bool)):
        w = np.asarray(wts, dtype=float).ravel()
        if w.size == n_rows:
            return np.tile(w, copies)
    return _weights(model, wts)


class _Averager:
    """Average unit quantities within ``keys`` (+ ``by``) groups.

    The groups are read once from ``meta``; :attr:`meta` labels them. With
    ``fe`` the last Jacobian column is the derivative with respect to each
    row's linear index; it is returned per evaluation row (weighted), so the
    averaged Jacobian has ``k + n`` columns (``_fe_delta.py``).
    """

    def __init__(
        self,
        meta: pd.DataFrame,
        by: Optional[Sequence[str]],
        w: Optional[np.ndarray],
        keys: Sequence[str],
        fe: bool = False,
    ) -> None:
        groups = list(dict.fromkeys(list(keys) + list(by or [])))
        self.n, self.fe = len(meta), fe
        weights = np.ones(self.n) if w is None else w
        self.parts: List[Tuple[np.ndarray, np.ndarray]] = []
        if not groups:
            self.parts.append((np.arange(self.n), weights / weights.sum()))
            self.meta = pd.DataFrame(index=[0])
            return
        rows = []
        # one name, not a list of one: pandas 4 keys the latter by 1-tuples
        by_arg = groups[0] if len(groups) == 1 else groups
        frame = meta[groups].reset_index(drop=True)
        found = frame.groupby(by_arg, sort=True, dropna=False, observed=True).groups
        for key, idx in found.items():
            idx = np.asarray(list(idx))
            self.parts.append((idx, weights[idx] / weights[idx].sum()))
            key = key if isinstance(key, tuple) else (key,)
            rows.append(dict(zip(groups, key)))
        self.meta = pd.DataFrame(rows)

    def mean(self, est: np.ndarray) -> np.ndarray:
        return np.array([ww @ est[idx] for idx, ww in self.parts])

    def jacobian(self, jac: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if jac is None:
            return None
        rows = []
        for idx, ww in self.parts:
            if not self.fe:
                rows.append(ww @ jac[idx])
                continue
            u = np.zeros(self.n)
            u[idx] = ww * jac[idx, -1]
            rows.append(np.concatenate([ww @ jac[idx, :-1], u]))
        return np.vstack(rows)

    def __call__(self, value: StepValue) -> StepValue:
        return self.mean(value[0]), self.jacobian(value[1])

    def step(self, unit: Step) -> Step:
        """The average of a unit-level step."""
        return lambda beta, grad: self(unit(beta, grad))


def _check_by(model: _Model, by: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if by is None:
        return []
    by = [by] if isinstance(by, str) else list(by)
    missing = [b for b in by if b not in model.frame.columns]
    if missing:
        raise MethodIncompatibility(
            f"{model.fn}: by= column(s) {missing} not in the data."
        )
    return by


def _resolve_newdata(
    newdata: Optional[pd.DataFrame], data: Optional[pd.DataFrame], fn: str
) -> Optional[pd.DataFrame]:
    """``data=`` is another name for ``newdata=`` (as in ``sp.margins``)."""
    if data is None:
        return newdata
    if newdata is not None:
        raise MethodIncompatibility(
            f"{fn}: pass newdata= or data=, not both.",
            recovery_hint="They name the same argument; keep one.",
        )
    return data


def _counterfactual_grid(model: _Model, variables: Any) -> List[str]:
    """Replace ``model.frame`` by its counterfactual copies.

    Every row is repeated once per combination of the values in
    ``variables`` with those columns overwritten, as marginaleffects'
    ``predictions(variables = list(x = c(0, 1)))`` does. Returns the
    names of the manipulated columns.
    """
    if variables is None:
        return []
    fn = model.fn
    if isinstance(variables, str):
        variables = [variables]
    if not isinstance(variables, dict):
        variables = {v: None for v in variables}
    if not variables:
        return []
    fr = model.frame
    names: List[str] = []
    grids: List[List[Any]] = []
    for var, values in variables.items():
        if var not in fr.columns or var not in model.design.variables:
            raise MethodIncompatibility(
                f"{fn}: variables= names {var!r}, which is not a regressor "
                "of the model in this data.",
                recovery_hint="Regressors: "
                + ", ".join(str(v) for v in model.design.variables),
                diagnostics={"variable": var},
            )
        if values is None:
            kind = _variable_kind(model, var)
            if kind == "numeric":
                raise MethodIncompatibility(
                    f"{fn}: variables= needs the values to set for the "
                    f"numeric regressor {var!r}.",
                    recovery_hint=f"E.g. variables={{{var!r}: [0, 1]}}.",
                    diagnostics={"variable": var},
                )
            values = [0, 1] if kind == "binary" else model.observed_levels(var)
        elif np.isscalar(values):
            values = [values]
        values = list(values)
        if not values:
            raise MethodIncompatibility(
                f"{fn}: variables= has no value for {var!r}.",
                recovery_hint=f"E.g. variables={{{var!r}: [0, 1]}}.",
                diagnostics={"variable": var},
            )
        names.append(var)
        grids.append(values)
    import itertools

    pieces = []
    for combo in itertools.product(*grids):
        piece = fr.copy()
        for var, value in zip(names, combo):
            piece[var] = value
        pieces.append(piece)
    stacked = pd.concat(pieces, ignore_index=True)
    known = known_factor_levels(model.result)
    if not known and model._source is not None:
        known = known_factor_levels(
            model.result, design_for(model.result, model._source)
        )
    if known:
        reject_unseen_levels(known, stacked, context=fn)
    model.frame = stacked
    return names


def _variable_kind(model: _Model, var: str) -> str:
    """How ``var`` is contrasted: ``'factor'``, ``'binary'`` or ``'numeric'``.

    The kind is read from the data the model was fitted on, as
    marginaleffects reads it from the model frame: a 0/1 treatment
    evaluated on the treated rows only (``newdata`` with one level) is
    still contrasted 1 - 0, not by +1.
    """
    if model.design.is_factor(var):
        return "factor"
    source = model._source
    from_fit = source is not None and var in source.columns
    col = cast(Any, source)[var] if from_fit else model.frame[var]
    if not from_fit:
        stored = column_from_stored_design(model.result, var)
        if stored is not None:
            col, from_fit = stored, True
    if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        return "factor"
    return "binary" if is_binary(model.fn, var, col, from_fit) else "numeric"


def _changes(model: _Model, var: str, spec: Any) -> List[Tuple[str, Any, Any]]:
    """``(label, low, high)`` of each contrast of one variable: the values
    written in its column."""
    kind = _variable_kind(model, var)
    if kind == "factor":
        return factor_changes(model.fn, var, spec, model.factor_levels(var))
    if kind == "binary" and spec is None:
        return [("1 - 0", 0, 1)]
    x = model.frame[var].astype(float)
    return [
        numeric_change(model.fn, var, spec, x, lambda: model.sample_column(var, spec))
    ]


def _low_high(
    model: _Model, changes: Dict[str, Tuple[Any, Any]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The evaluation rows with every variable of ``changes`` set to its low,
    and to its high, value."""
    lo, hi = model.frame.copy(), model.frame.copy()
    for var, (low, high) in changes.items():
        lo[var], hi[var] = low, high
    return lo, hi


def _variable_specs(model: _Model, variables: Any, fn: str) -> Dict[str, Any]:
    if variables is None:
        names = list(model.design.variables)
        return {v: None for v in names if v in model.frame.columns}
    if isinstance(variables, str):
        variables = [variables]
    if isinstance(variables, dict):
        specs = dict(variables)
    else:
        specs = {v: None for v in variables}
    unknown = [v for v in specs if v not in model.design.variables]
    if unknown:
        raise MethodIncompatibility(
            f"{fn}: {unknown} are not variables of the model.",
            recovery_hint=f"Model variables: {list(model.design.variables)}.",
        )
    return specs
