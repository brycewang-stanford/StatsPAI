"""What a formula's stateful transforms memorised at fit time, kept as
plain data.

``poly(x, 2)``, ``ns(x, df=4)``, ``bs()``, ``cr()``, ``center()``,
``standardize()`` ... read their basis or centring off the rows they are
first evaluated on. A design rebuilt on other rows has to evaluate them
with the fit's state, or every column differs from the one the
coefficients belong to. patsy keeps that state in the ``DesignInfo``,
which it refuses to pickle and which holds the evaluation namespace; the
result keeps only the transforms' own attributes (R keeps
``attr(, "coefs")`` of ``poly()`` and the knots of ``ns()`` in the model's
``terms`` the same way), and :func:`frozen_model_desc` puts them back into
the formula, so that ``predict(data=new)`` and ``sp.margins`` work after
the estimation frame is gone, also in another process.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from patsy import EvalFactor, ModelDesc, Term

from ._formula_depth import shallow_formula

__all__ = [
    "STATEFUL_CALL",
    "fit_state_snapshot",
    "fit_state_unavailable",
    "frozen_model_desc",
    "remember_fit_state",
    "stored_fit_state",
]

# patsy transforms whose basis or centring is read off the data they first
# see: rebuilt on other rows they give other columns
STATEFUL_CALL = re.compile(
    r"(?<![\w.])(poly|ns|bs|cr|cc|te|center|standardize|scale)\("
)

# {factor code: {patsy object name: (transform class, attributes)}}
Snapshot = Dict[str, Dict[str, Tuple[type, Dict[str, Any]]]]


def _attributes(obj: Any) -> Optional[Dict[str, Any]]:
    """The fitted attributes of one stateful-transform object, or None when
    they cannot be read as plain data."""
    getter = getattr(obj, "fit_state", None)
    if callable(getter):
        state = getter()
    elif hasattr(obj, "__dict__") and not hasattr(type(obj), "__slots__"):
        state = dict(vars(obj))
    else:
        return None
    return copy.deepcopy(state)


def fit_state_snapshot(design_info: Any) -> Optional[Snapshot]:
    """The state of every stateful transform of ``design_info``.

    None when the design has no stateful transform, or when one of them
    keeps its state in a form that cannot be copied as attributes (then the
    caller has nothing to restore and refuses as before).
    """
    out: Snapshot = {}
    for factor, info in getattr(design_info, "factor_infos", {}).items():
        state = getattr(info, "state", None)
        transforms = state.get("transforms") if isinstance(state, dict) else None
        if not transforms:
            continue
        kept: Dict[str, Tuple[type, Dict[str, Any]]] = {}
        for name, obj in transforms.items():
            attrs = _attributes(obj)
            if attrs is None:
                return None
            kept[str(name)] = (type(obj), attrs)
        out[str(factor.code)] = kept
    return out or None


def _restore(cls: type, attrs: Dict[str, Any]) -> Any:
    obj = cls.__new__(cls)
    obj.__dict__.update(copy.deepcopy(attrs))
    return obj


class _FrozenFactor(EvalFactor):
    """A formula factor whose stateful transforms carry the fit's state.

    It is the factor patsy would build from ``code`` (same name, same
    column labels, equal to it), except that memorising it on new rows is
    skipped: the transform objects patsy creates for it are replaced by the
    fit's.
    """

    def __init__(
        self, code: str, origin: Any, frozen: Dict[str, Tuple[type, Dict[str, Any]]]
    ) -> None:
        super().__init__(code, origin)
        self._frozen = frozen

    def memorize_passes_needed(self, state: Dict[str, Any], eval_env: Any) -> int:
        from ..exceptions import MethodIncompatibility

        super().memorize_passes_needed(state, eval_env)
        made = set(state["transforms"])
        if made != set(self._frozen):
            raise MethodIncompatibility(
                f"The stateful transforms of {self.code!r} ({sorted(made)}) "
                f"are not the ones recorded at fit time "
                f"({sorted(self._frozen)}).",
                recovery_hint="Pass the estimation data as data=.",
            )
        for name, (cls, attrs) in self._frozen.items():
            state["transforms"][name] = _restore(cls, attrs)
        return 0  # nothing to memorise: the state is the fit's


def frozen_model_desc(rhs: str, snapshot: Snapshot) -> Any:
    """The right-hand side ``rhs`` as a patsy ``ModelDesc`` whose factors
    with stateful transforms evaluate them with the state in ``snapshot``.

    Every factor is frozen, those without a recorded state with none: one
    that creates a stateful transform the fit did not record raises
    ``MethodIncompatibility`` when the design is built, rather than
    memorising it on the new rows.
    """
    desc = ModelDesc.from_formula(shallow_formula(rhs))
    terms = []
    for term in desc.rhs_termlist:
        factors = []
        for factor in term.factors:
            if isinstance(factor, EvalFactor):
                factor = _FrozenFactor(
                    factor.code, factor.origin, snapshot.get(factor.code, {})
                )
            factors.append(factor)
        terms.append(Term(factors))
    return ModelDesc([], terms)


#: Attribute of a result holding the fit's record of its stateful transforms.
FIT_STATE_ATTR = "_statspai_fit_state"


def remember_fit_state(result: Any) -> None:
    """Record on ``result`` what its formula's stateful transforms
    memorised at fit time, while the estimation frame is still alive.

    Called by ``@records_call`` right after the fit. The state is read off
    the design memorised on the fitted frame, as
    ``postestimation._design.design_for`` memorises it while the frame is
    alive, and only when that design reproduces the stored design matrix;
    a prediction from the record therefore equals the one made with the
    frame. When the formula has no stateful transform nothing is recorded;
    when the design cannot be rebuilt or does not reproduce the fit the
    record says why, and ``design_for`` refuses new rows as before.
    """
    from patsy import PatsyError

    from ..postestimation._design import (
        _fitted_frame,
        _structural_formula,
        model_formula,
    )

    formula = model_formula(result)
    params = getattr(result, "params", None)
    if formula is None or params is None or not hasattr(params, "index"):
        return
    structural = _structural_formula(formula)
    if not STATEFUL_CALL.search(structural):
        return
    fitted = _fitted_frame(result)
    if fitted is None:
        return
    # only the columns the formula can name: the rest of a wide frame costs
    # time and changes nothing patsy reads
    fitted = fitted[[c for c in fitted.columns if str(c) in formula]]
    terms = [str(t) for t in params.index]
    snapshot = None
    try:
        info, reason = _fitted_design_info(result, structural, terms, fitted)
        if info is not None:
            snapshot = fit_state_snapshot(info)
            reason = "a transform keeps its state in a form that cannot be copied"
    except (PatsyError, ValueError, TypeError, KeyError, IndexError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    record: Dict[str, Any] = {"formula": structural, "transforms": snapshot}
    if snapshot is None:
        record["unavailable"] = reason
    held = getattr(result, FIT_STATE_ATTR, None)
    if isinstance(held, dict):
        # a dict the fit put there and also handed to a bound predict
        # (one that rebuilds the design on a stand-in for the result)
        held.clear()
        held.update(record)
        return
    try:
        object.__setattr__(result, FIT_STATE_ATTR, record)
    except (AttributeError, TypeError):  # slotted / immutable result
        return


def _fitted_design_info(
    result: Any, structural: str, terms: List[str], fitted: Any
) -> Tuple[Optional[Any], str]:
    """``(DesignInfo, '')`` of ``structural`` as the fit memorised it on
    ``fitted``, verified against the stored design, else ``(None, reason)``.

    The common case takes one patsy pass: memorised on the whole frame, the
    matrix patsy builds on the way reproduces ``data_info['X']`` on the
    rows that also have the outcome. Otherwise the verification of
    ``design_for`` decides (it also tries the fit's own sample).
    """
    import numpy as np
    import patsy

    from ..postestimation._design import (
        _canon,
        _close,
        _column_order,
        _rhs,
        _verified_fitted_design,
        omitted_columns,
    )
    from .utils import _coerce_string_extension_dtypes, formula_eval_env

    rhs = _rhs(structural)
    omitted = omitted_columns(result)
    data_info = getattr(result, "data_info", None) or {}
    X = data_info.get("X")
    if fitted.index.is_unique:
        built = patsy.dmatrix(
            rhs,
            _coerce_string_extension_dtypes(fitted, rhs, undecided="keep"),
            eval_env=formula_eval_env(),
            NA_action="drop",
            return_type="dataframe",
        )
        info = built.design_info
        if X is None:
            # nothing to check the frame against (a likelihood fit whose
            # parameters include ancillary ones): the fit has just read it
            return info, ""
        order = _column_order(info, [_canon(t) for t in terms], omitted)
        X = np.asarray(X, dtype=float)
        if order is not None:
            matrix = built.to_numpy(dtype=float)[:, order]
            dep = data_info.get("dependent_var")
            if isinstance(dep, str) and dep in fitted.columns:
                matrix = matrix[fitted[dep].reindex(built.index).notna().to_numpy()]
            if matrix.shape == X.shape and _close(matrix, X):
                return info, ""
    design = _verified_fitted_design(result, structural, terms, fitted, omitted)
    if design is None:
        return None, "the fitted frame does not reproduce the stored design"
    return design.design_info, ""


def stored_fit_state(result: Any, formula: str) -> Optional[Snapshot]:
    """The transforms state :func:`remember_fit_state` recorded for
    ``formula``, or None."""
    record = getattr(result, FIT_STATE_ATTR, None)
    if not isinstance(record, dict) or record.get("formula") != formula:
        return None
    snapshot = record.get("transforms")
    return snapshot if isinstance(snapshot, dict) and snapshot else None


def fit_state_unavailable(result: Any) -> str:
    """Why no transforms state is available on ``result``."""
    record = getattr(result, FIT_STATE_ATTR, None)
    if isinstance(record, dict) and record.get("unavailable"):
        return str(record["unavailable"])
    return "not recorded at fit time"
