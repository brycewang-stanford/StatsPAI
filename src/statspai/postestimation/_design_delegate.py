"""Design of a pyfixest-backed fit, rebuilt from pyfixest's own record.

``sp.feols`` / ``sp.fepois`` / ``sp.feglm`` hand formulas the native
engine does not fit to pyfixest, which parses them with formulaic. Its
column names (``poly(x, 2)[1]``) and its transforms (``center``,
``scale``, ``bs``, ``poly``) are not patsy's, so
:func:`statspai.postestimation._design.design_for` cannot rebuild such a
design from the formula text. pyfixest keeps the fitted ``ModelSpec``,
with the state every transform memorised on the estimation sample; this
module evaluates that record on new rows.

Everything read here is pyfixest's internal layout (0.60 and 0.70). When a
piece is missing, :func:`delegate_design` returns ``None`` and the caller keeps
its own refusal.
"""

from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

_BARE_FACTOR = re.compile(r"^C\(\s*([A-Za-z_]\w*)\s*\)$")


class _DelegateDesign:
    """Design evaluated with the ``ModelSpec`` pyfixest fitted."""

    backend = "pyfixest"

    def __init__(
        self,
        spec: Any,
        materialise: Any,
        context: Dict[str, Any],
        terms: Sequence[str],
        frame: pd.DataFrame,
    ) -> None:
        self._spec = spec
        self._materialise = materialise
        self._context = context
        self._terms = [str(t) for t in terms]
        columns = {str(c) for c in frame.columns}
        built = {str(c) for c in spec.column_names}
        data_vars = [
            str(v)
            for v in (getattr(spec, "variables_by_source", None) or {}).get("data", ())
            if str(v) in columns
        ]
        factors: Dict[str, Tuple[List[Any], Any]] = {}
        inside_factor: set = set()
        for code, (kind, state) in (getattr(spec, "encoder_state", None) or {}).items():
            if str(getattr(kind, "value", kind)) != "categorical":
                continue
            used = [
                v for v in data_vars if re.search(rf"\b{re.escape(v)}\b", str(code))
            ]
            inside_factor.update(used)
            match = _BARE_FACTOR.match(str(code))
            cats = list((state or {}).get("categories") or [])
            if match is None or not cats:
                continue
            absent = [c for c in cats if f"{code}[T.{c}]" not in built]
            if len(absent) == 1:
                factors[match.group(1)] = (cats, absent[0])
        self.factors = factors
        # a variable inside a categorical term that is not a plain C(var)
        # has no derivative and no level contrast here
        self._ambiguous = inside_factor - set(factors)
        self.variables = sorted(v for v in data_vars if v not in inside_factor) + list(
            factors
        )

    def build(self, frame: pd.DataFrame) -> np.ndarray:
        data = frame.reset_index(drop=True)
        try:
            matrix, unseen = self._materialise(self._spec, data, self._context)
        except Exception as exc:  # formulaic and pandas raise many types
            raise MethodIncompatibility(
                "margins: pyfixest's record of the fitted formula could not "
                f"be evaluated on this data ({type(exc).__name__}: {exc}).",
                recovery_hint="Pass a DataFrame with every variable of the "
                "fitted formula.",
            ) from exc
        if np.asarray(unseen, dtype=bool).any():
            raise MethodIncompatibility(
                "margins: the data holds a factor level the model was not "
                "fitted on; there is no coefficient for it.",
                recovery_hint="Drop these rows or recode them to a fitted level.",
            )
        if len(matrix) != len(data):
            raise MethodIncompatibility(
                "margins: the data has missing values in the model's "
                f"regressors ({len(data) - len(matrix)} row(s)).",
                recovery_hint="Drop the rows with missing regressors first.",
            )
        return np.asarray(matrix[self._terms], dtype=float)

    def derivative(self, frame: pd.DataFrame, var: str, eps: float) -> np.ndarray:
        """Central difference of the whole design in the raw variable."""
        if var in self._ambiguous or var in self.factors:
            raise MethodIncompatibility(
                f"margins: {var!r} enters as a factor; its derivative is "
                "not defined.",
            )
        x = frame[var].to_numpy(dtype=float)
        h = eps * np.maximum(np.abs(x), 1.0)
        up = frame.copy()
        dn = frame.copy()
        up[var] = x + h
        dn[var] = x - h
        grad: np.ndarray = (self.build(up) - self.build(dn)) / (2.0 * h)[:, None]
        return grad

    def is_factor(self, var: str) -> bool:
        return var in self.factors


def _spec_and_evaluator(fit: Any) -> Optional[Tuple[Any, Any, Dict[str, Any]]]:
    """``(rhs spec, materialise, context)`` of a pyfixest fit, or ``None``.

    Two layouts are known. pyfixest 0.70 keeps ``fit.model.model_spec`` and
    a helper that also flags rows with unseen factor levels. pyfixest 0.60
    (the last line for Python 3.10) keeps ``fit._model_spec.second_stage``
    and its context in ``fit._context``; unseen levels are flagged here
    from the categories the spec recorded.
    """
    module = sys.modules.get(type(fit).__module__)
    keys = getattr(module, "_ModelMatrixKey", None)
    materialise = getattr(module, "materialize_model_spec_with_unseen_mask", None)
    transforms = getattr(module, "FORMULAIC_TRANSFORMS", None)
    if keys is not None and materialise is not None and transforms is not None:
        try:
            spec = fit.model.model_spec[keys.main].rhs
            context = dict(transforms) | dict(fit.options.context)
        except (AttributeError, KeyError, TypeError):
            return None
        return None if spec is None else (spec, materialise, context)

    if getattr(fit, "_icovars", None) is not None:
        return None  # 0.60 does not evaluate i() terms on new data
    try:
        spec = fit._model_spec.second_stage.rhs
    except AttributeError:
        return None
    if spec is None:
        return None
    raw_context = getattr(fit, "_context", None)
    context = dict(raw_context) if isinstance(raw_context, dict) else {}

    def _materialise(rhs: Any, data: pd.DataFrame, ctx: Dict[str, Any]) -> Any:
        matrix = rhs.get_model_matrix(data, context=ctx)
        unseen = np.zeros(len(data), dtype=bool)
        states = getattr(rhs, "encoder_state", None) or {}
        for code, (kind, state) in states.items():
            match = _BARE_FACTOR.match(str(code))
            cats = (state or {}).get("categories")
            if (
                str(getattr(kind, "value", kind)) != "categorical"
                or match is None
                or not cats
                or match.group(1) not in data.columns
            ):
                continue
            column = data[match.group(1)]
            unseen |= (~column.isin(list(cats)) & column.notna()).to_numpy()
        return matrix, unseen

    return spec, _materialise, context


def delegate_design(
    result: Any, terms: Sequence[str], frame: pd.DataFrame
) -> Optional[_DelegateDesign]:
    """The design of a pyfixest-backed ``result`` on ``frame``, or ``None``.

    ``None`` when the result was not fitted by pyfixest, when this pyfixest
    does not expose the pieces read here, or when its columns are not the
    result's coefficients.
    """
    fit = getattr(result, "_pyfixest_fit", None)
    if fit is None:
        return None
    found = _spec_and_evaluator(fit)
    if found is None:
        return None
    spec, materialise, context = found
    wanted = [str(t) for t in terms]
    if not set(wanted) <= {str(c) for c in spec.column_names}:
        return None
    return _DelegateDesign(spec, materialise, context, wanted, frame)
