"""Counterfactual design matrices for response-scale postestimation.

``sp.margins`` needs ``X(frame)`` -- the model's design evaluated on an
arbitrary (counterfactual) covariate frame -- and, for continuous variables,
its derivative.  Two backends produce it:

``_TermDesign``
    Parses the coefficient names themselves (plain columns, the intercept,
    treatment-coded ``C(g)[T.level]`` dummies and ``a:b`` interactions).
    Derivatives are analytic.  Used whenever every term is of that form, so
    results for such models are unchanged from the pre-1.32 implementation.

``_FormulaDesign``
    Rebuilds the design with patsy from the fitted formula, so ``I(x**2)``,
    ``np.log(x)``, ``center(x)`` and factor codings are honoured.  The design
    is differentiated numerically (central differences on the *raw* variable),
    which is the chain rule through every transform.  The formula is the
    picklable recipe stored at fit time (``model_info['formula']`` or the
    provenance record); patsy ``DesignInfo`` itself cannot be pickled.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from patsy import PatsyError

from ..core._formula_state import STATEFUL_CALL as _STATEFUL_CALL
from ..core._formula_state import fit_state_unavailable, stored_fit_state
from ..core._levels import level_categorical
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._design_levels import (  # noqa: F401  (re-exported)
    _names_in,
    _structural_formula,
    _without_absorbed_part,
    fitted_factor_levels,
    known_factor_levels,
    reject_unseen_levels,
)

_INTERCEPT_TOKENS = ("Intercept", "const", "_cons")

# Treatment-coded dummy, e.g. ``C(group)[T.2]`` or ``group[T.b]``.
CAT_TERM_RE = re.compile(r"^(?:C\(\s*)?([^\W\d]\w*)\s*(?:,[^)]*)?\)?\[T\.(.+)\]$")
_IDENT_RE = re.compile(r"^[^\W\d]\w*$")


def factor_value(level: str, obs_val: Any) -> float:
    """1.0 if ``obs_val`` is the dummy's ``level``."""
    try:
        return 1.0 if float(obs_val) == float(level) else 0.0
    except (TypeError, ValueError):
        return 1.0 if str(obs_val) == str(level) else 0.0


def model_formula(result: Any) -> Optional[str]:
    """The formula a result was fitted from, if it recorded one."""
    mi = getattr(result, "model_info", None) or {}
    f = mi.get("formula")
    if isinstance(f, str) and "~" in f:
        return f
    prov = getattr(result, "_provenance", None)
    params = getattr(prov, "params", None) or {}
    f = params.get("formula") if isinstance(params, dict) else None
    if isinstance(f, str) and "~" in f:
        return f
    return None


def model_setting(result: Any, key: str) -> Any:
    """``offset`` / ``exposure`` / ``weights`` as recorded at fit time.

    Estimators disagree on where they put these (``model_info`` for GLM /
    logit, ``data_info`` for ``sp.poisson``, the provenance record for
    ``sp.regress``); reading only ``model_info`` silently dropped a Poisson
    exposure from the prediction (AME off by the mean exposure).
    """
    for holder in ("model_info", "data_info"):
        d = getattr(result, holder, None) or {}
        if d.get(key) is not None:
            return d[key]
    prov = getattr(result, "_provenance", None)
    params = getattr(prov, "params", None) or {}
    if isinstance(params, dict) and params.get(key) is not None:
        return params[key]
    if key == "offset":
        # a GLMM result (sp.meglm ...) keeps the column name itself
        return getattr(result, "_offset_name", None)
    return None


def _simple_part(part: str) -> bool:
    return (
        part in _INTERCEPT_TOKENS
        or CAT_TERM_RE.match(part) is not None
        or _IDENT_RE.match(part) is not None
    )


_NEEDS_DATA_HINT = (
    "A formula with factor, transformed or interaction terms is rebuilt from "
    "the original columns: pass data=<the frame the model was fitted on>."
)


class _TermDesign:
    """Design from coefficient names (plain / C()-dummy / interaction terms)."""

    backend = "terms"

    def __init__(self, terms: Sequence[str], frame: pd.DataFrame) -> None:
        self.terms = [str(t) for t in terms]
        variables: List[str] = []
        levels: Dict[str, List[str]] = {}
        for term in self.terms:
            for part in term.split(":"):
                if part in _INTERCEPT_TOKENS:
                    continue
                m = CAT_TERM_RE.match(part)
                name = m.group(1) if m is not None else part
                if m is not None:
                    lv = levels.setdefault(name, [])
                    if m.group(2) not in lv:
                        lv.append(m.group(2))
                if name not in variables:
                    variables.append(name)
        self.variables = variables
        self._dummy_levels = levels
        self.factors: Dict[str, Tuple[List[Any], Any]] = {}
        self.read_levels(frame)

    def read_levels(self, frame: pd.DataFrame) -> None:
        """Pair the dummies with the values in ``frame``; the one value
        without a dummy is the base level."""
        self.factors = {}
        for var, dummies in self._dummy_levels.items():
            if var not in frame.columns:
                continue  # raw column absent (data=None): not usable as factor
            observed = pd.unique(frame[var].dropna())
            base = [v for v in observed if not any(factor_value(d, v) for d in dummies)]
            coded = [
                next((v for v in observed if factor_value(d, v)), d) for d in dummies
            ]
            if len(base) == 1:
                self.factors[var] = (list(base) + coded, base[0])

    def _part(self, part: str, frame: pd.DataFrame) -> np.ndarray:
        n = len(frame)
        if part in _INTERCEPT_TOKENS:
            return np.ones(n)
        m = CAT_TERM_RE.match(part)
        if m is not None:
            base, level = m.group(1), m.group(2)
            if base not in frame.columns:
                raise ColumnNotFound.from_missing(
                    [base],
                    list(frame.columns),
                    message=f"margins: {base!r} is not in the data.",
                    extra_hint=_NEEDS_DATA_HINT,
                )
            return np.array([factor_value(level, v) for v in frame[base]], dtype=float)
        if part not in frame.columns:
            raise ColumnNotFound.from_missing(
                [part],
                list(frame.columns),
                message=f"margins: {part!r} is not in the data.",
                extra_hint=_NEEDS_DATA_HINT,
            )
        out: np.ndarray = frame[part].to_numpy(dtype=float)
        return out

    def build(self, frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for term in self.terms:
            v = np.ones(len(frame))
            for part in term.split(":"):
                v = v * self._part(part, frame)
            cols.append(v)
        return np.column_stack(cols)

    def derivative(self, frame: pd.DataFrame, var: str, eps: float) -> np.ndarray:
        """``d X / d var`` (product rule over ``a:b``), analytic."""
        cols = []
        for term in self.terms:
            parts = term.split(":")
            deriv = np.zeros(len(frame))
            for i, part in enumerate(parts):
                if part != var:
                    continue
                others: np.ndarray = np.ones(len(frame))
                for j, other in enumerate(parts):
                    if j != i:
                        others = others * self._part(other, frame)
                deriv = deriv + others
            cols.append(deriv)
        return np.column_stack(cols)

    def is_factor(self, var: str) -> bool:
        return var in self._dummy_levels


class _FormulaDesign:
    """Design rebuilt by patsy from the fitted formula.

    ``omitted`` names design columns the fit dropped (collinear or all
    zero; ``model_info['omitted']``) and ``reasons`` gives the reason of
    each; ``levels`` is the fit's record of factor levels
    (``data_info['factor_levels']``); ``frozen`` is the fit's record of
    its stateful transforms (:func:`remember_fit_state`), evaluated as
    they are instead of memorised on ``frame``. All are optional.
    """

    backend = "formula"

    def __init__(
        self,
        formula: str,
        frame: pd.DataFrame,
        names: Sequence[str],
        omitted: Optional[Dict[str, str]] = None,
        levels: Optional[Dict[str, Any]] = None,
        frozen: Optional[Dict[str, Any]] = None,
    ):
        # factor levels imposed on every frame, when the data's own levels
        # did not give the model's columns
        self._levels: Dict[str, Tuple[str, List[Any]]] = {}
        rhs = _rhs(formula)
        di = _design_info(rhs, frame, formula, frozen)
        wanted = [_canon(str(n)) for n in names]
        order = _column_order(di, wanted, omitted or {})
        if order is None:
            # New rows need not show every level of a factor (a forecast
            # for one category); patsy reads the levels off the rows it
            # sees. Rebuild the coding with the levels of the fit.
            spec = _model_levels(frame, di, wanted, levels)
            recoded = _apply_levels(frame, spec, strict=False) if spec else None
            if recoded is not None:
                di2 = _design_info(rhs, recoded, formula, frozen)
                order2 = _column_order(di2, wanted, omitted or {})
                if order2 is not None:
                    di, order = di2, order2
                    self._levels = spec
        if order is None:
            raise MethodIncompatibility(
                "margins: rebuilding the formula on this data gives design "
                f"columns {list(di.column_names)}, but the model has "
                f"{list(names)} (typically a factor level absent from, or "
                "added to, the data passed to margins).",
                recovery_hint="Pass the estimation sample as data=.",
            )
        built = [_canon(c) for c in di.column_names]
        self._order: Optional[List[int]] = (
            None if built == wanted else [built.index(c) for c in wanted]
        )
        # columns the fit found all zero: a new row that is not zero there
        # gets an effect of zero that the data never identified
        self._zero_omitted = [
            built.index(c)
            for c, why in (omitted or {}).items()
            if c in built and c not in wanted and "zero" in str(why).lower()
        ]
        self.design_info = di
        self._columns = set(frame.columns)
        numeric_vars: List[str] = []
        factor_vars: Dict[str, Tuple[List[Any], Any]] = {}
        for factor, info in di.factor_infos.items():
            used = _names_in(factor.code, self._columns)
            if info.type == "categorical" and _is_column_factor(factor.code, used):
                cats = list(info.categories)
                base = _base_level(di, factor, cats)
                for v in used:
                    factor_vars[v] = (cats, base)
            else:
                # numeric, or a categorical *function* of the data such as
                # I(x == 3): the variable is continuous, and the design
                # (indicator included) is re-evaluated from it
                for v in used:
                    if v not in numeric_vars:
                        numeric_vars.append(v)
        both = sorted(set(numeric_vars) & set(factor_vars))
        self._ambiguous = set(both)
        self.factors = {k: v for k, v in factor_vars.items() if k not in both}
        self.variables = [v for v in numeric_vars if v not in both] + [
            v for v in self.factors if v not in numeric_vars
        ]

    def build(self, frame: pd.DataFrame) -> np.ndarray:
        import patsy

        from ..core.utils import _coerce_string_extension_dtypes

        if self._levels:
            frame = _apply_levels(frame, self._levels, strict=True)
        from ..core._formula_dtypes import formula_factor_codes
        from ..core._formula_missing import undecided_rows

        if undecided_rows(frame, formula_factor_codes(self.design_info)) is not None:
            raise MethodIncompatibility(
                "A comparison in the formula reads a missing value on some "
                "rows, so the design has no value there.",
                recovery_hint="Drop the rows with missing values first.",
            )
        (X,) = patsy.build_design_matrices(
            [self.design_info],
            _coerce_string_extension_dtypes(frame, self.design_info, undecided="keep"),
            NA_action="raise",
        )
        X = np.asarray(X, dtype=float)
        if self._zero_omitted:
            _warn_identified_zero(self.design_info, X, self._zero_omitted)
        return X if self._order is None else X[:, self._order]

    def derivative(self, frame: pd.DataFrame, var: str, eps: float) -> np.ndarray:
        """Central difference of the whole design in the raw variable."""
        if var in self._ambiguous:
            raise MethodIncompatibility(
                f"margins: {var!r} enters both as a factor and numerically; "
                "its marginal effect is not defined.",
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


def _canon(c: str) -> str:
    return "Intercept" if c in _INTERCEPT_TOKENS else c


def _rhs(formula: str) -> str:
    from ..core.utils import r_formula_idioms

    return r_formula_idioms(formula.split("~", 1)[1].strip())


def _design_info(
    rhs: str, frame: pd.DataFrame, formula: str, frozen: Optional[Dict[str, Any]]
) -> Any:
    """patsy's ``DesignInfo`` of ``rhs``, memorised on ``frame``; the
    stateful transforms recorded in ``frozen`` keep the fit's state."""
    import patsy

    from ..core._formula_state import frozen_model_desc
    from ..core.utils import (
        _coerce_string_extension_dtypes,
        formula_eval_env,
        raise_if_formula_names_missing,
    )

    frame = _coerce_string_extension_dtypes(frame, rhs, undecided="keep")
    try:
        spec = rhs if frozen is None else frozen_model_desc(rhs, frozen)
        return patsy.dmatrix(
            spec, frame, eval_env=formula_eval_env(), NA_action="drop"
        ).design_info
    except MethodIncompatibility:
        raise
    except Exception as exc:  # patsy raises many types
        raise_if_formula_names_missing(rhs, frame, exc, context="margins")
        raise MethodIncompatibility(
            f"margins: could not rebuild the design of {formula!r} on the "
            f"supplied data ({type(exc).__name__}: {exc}).",
            recovery_hint="Pass the estimation data (all formula variables).",
        ) from exc


def _column_order(di: Any, wanted: List[str], omitted: Dict[str, str]) -> Any:
    """Positions of the model's columns in the rebuilt design, or None
    when they cannot be matched. The rebuilt design may hold, besides the
    model's columns, an intercept the model does not have (ordered and
    other models without a constant) and the columns the fit omitted;
    they are left out. Anything else is a mismatch.
    """
    built = [_canon(c) for c in di.column_names]
    if built == wanted:
        return list(range(len(built)))
    if len(set(built)) != len(built) or not set(wanted) <= set(built):
        return None
    extra = [c for c in built if c not in wanted]
    for c in extra:
        if c == "Intercept" and "Intercept" not in wanted:
            continue
        if c in omitted:
            continue
        return None
    return [built.index(c) for c in wanted]


def _is_column_factor(code: str, used: List[str]) -> bool:
    """Whether a categorical factor is one data column (``g``, ``C(g)``,
    ``C(g, Treatment(2))``), rather than a function of the data such as
    ``I(x == 3)``."""
    if len(used) != 1:
        return False
    return code.strip() == used[0] or bool(
        re.match(rf"^C\(\s*{re.escape(used[0])}\s*[,)]", code.strip())
    )


# stands for the reference level of a factor when the new rows do not
# show it and the fit did not record it; it never names a column
_REFERENCE = "\x00reference"


def _model_levels(
    frame: pd.DataFrame, di: Any, wanted: List[str], levels: Optional[Dict[str, Any]]
) -> Dict[str, Tuple[str, List[Any]]]:
    """The fit's levels of each single-column factor of the design.

    ``{column: ('record', levels)}`` from the fit's record (``levels``), or
    ``{column: ('dummies', names)}`` with the levels the model's treatment
    dummies name, when there is no record; then the reference level is
    whatever value of the rows matches none of them.
    """
    out: Dict[str, Tuple[str, List[Any]]] = {}
    columns = set(map(str, frame.columns))
    for factor, info in di.factor_infos.items():
        if info.type != "categorical":
            continue
        code = str(factor.code)
        used = _names_in(code, columns)
        if not _is_column_factor(code, used) or used[0] in out:
            continue
        var = used[0]
        if isinstance(levels, dict) and isinstance(levels.get(var), list):
            out[var] = ("record", list(levels[var]))
            continue
        prefix = code + "[T."
        dummies: List[str] = []
        for name in wanted:
            for part in name.split(":"):
                if part.startswith(prefix) and part.endswith("]"):
                    lv = part[len(prefix) : -1]
                    if lv not in dummies:
                        dummies.append(lv)
        if dummies:
            out[var] = ("dummies", dummies)
    return out


def _apply_levels(
    frame: pd.DataFrame, spec: Dict[str, Tuple[str, List[Any]]], strict: bool
) -> Optional[pd.DataFrame]:
    """``frame`` with each factor of ``spec`` cast to a ``Categorical``
    holding the fit's levels.

    Without a record of the levels, at most one value of the rows may match
    none of the model's dummies: it is the reference level. Two such
    values mean a level the model was not fitted on: None, or with
    ``strict`` an error.
    """
    out: Dict[str, Any] = {}
    for var, (kind, cats) in spec.items():
        if var not in frame.columns:
            continue
        values = frame[var]
        if kind == "record":
            out[var] = level_categorical(values, cats)
            continue
        mapped: List[Any] = []
        others = set()
        for v in values:
            if pd.isna(v):
                mapped.append(np.nan)
                continue
            hit = next((d for d in cats if factor_value(d, v)), None)
            if hit is None:
                others.add(str(v))
                hit = _REFERENCE
            mapped.append(hit)
        if len(others) > 1:
            if not strict:
                return None
            raise MethodIncompatibility(
                f"{var!r} takes the values {sorted(others)}, of which the "
                f"model has no dummy; only one of them can be the reference "
                f"level (dummies: {cats}).",
                recovery_hint="Pass rows whose levels the model was fitted on.",
                diagnostics={"variable": var, "levels_without_dummy": sorted(others)},
            )
        out[var] = pd.Categorical(mapped, categories=[_REFERENCE] + list(cats))
    return frame.assign(**out) if out else frame


def _warn_identified_zero(di: Any, X: np.ndarray, cols: List[int]) -> None:
    """Warn when a column the fit omitted as all zero is not zero here."""
    import warnings

    from ..exceptions import AssumptionWarning

    hit = [
        str(di.column_names[j]) for j in cols if X.size and np.any(np.abs(X[:, j]) > 0)
    ]
    if hit:
        warnings.warn(
            AssumptionWarning(
                f"The fit omitted {hit} because the column was all zero in "
                "the estimation sample; these rows are not zero there, and "
                "the prediction gives that term an effect of zero, which "
                "the data did not identify.",
                recovery_hint="Predict only for rows inside the support of "
                "the estimation sample, or refit on data that has them.",
                diagnostics={"columns": hit},
            ),
            stacklevel=4,
        )


def _base_level(di: Any, factor: Any, cats: List[Any]) -> Any:
    """Level whose contrast row is all zero (treatment reference)."""
    for term, subterms in di.term_codings.items():
        for sub in subterms:
            cm = sub.contrast_matrices.get(factor)
            if cm is None:
                continue
            rows = np.asarray(cm.matrix)
            zero = [i for i in range(rows.shape[0]) if not np.any(rows[i])]
            if len(zero) == 1:
                return cats[zero[0]]
    return cats[0]


def design_for(result: Any, frame: pd.DataFrame) -> Any:
    """Pick the backend that can evaluate this model's design on ``frame``."""
    terms = [str(t) for t in result.params.index]
    simple = all(_simple_part(p) for t in terms for p in t.split(":"))
    if simple:
        return _TermDesign(terms, frame)
    formula = model_formula(result)
    if formula is None:
        odd = [p for t in terms for p in t.split(":") if not _simple_part(p)]
        raise MethodIncompatibility(
            f"margins: model terms {odd} are transformations and the fit did "
            "not record its formula, so the design cannot be re-evaluated.",
            recovery_hint="Refit with a formula-based estimator (sp.regress, "
            "sp.logit, sp.probit, sp.glm) and pass data=.",
        )
    try:
        return _formula_design_for(result, formula, terms, frame)
    except MethodIncompatibility:
        # pyfixest fitted this formula (formulaic names and transforms):
        # its own record of the design evaluates new rows
        from ._design_delegate import delegate_design

        delegated = delegate_design(result, terms, frame)
        if delegated is None:
            raise
        return delegated


def _formula_design_for(
    result: Any, formula: str, terms: List[str], frame: pd.DataFrame
) -> Any:
    """The patsy design of ``formula`` on ``frame`` (see :func:`design_for`)."""
    structural = _structural_formula(formula)
    omitted = omitted_columns(result)
    fitted = _design_from_fitted_frame(result, structural, terms, frame, omitted)
    if fitted is not None:
        return fitted
    levels = (getattr(result, "data_info", None) or {}).get("factor_levels")
    stateful = _STATEFUL_CALL.findall(structural)
    frozen = stored_fit_state(result, structural) if stateful else None
    if frozen is not None and _fitted_frame(result) is not frame:
        # the fitted frame is gone (or edited): evaluate poly() / ns() /
        # center() ... with the state the fit recorded
        return _FormulaDesign(
            structural, frame, terms, omitted=omitted, levels=levels, frozen=frozen
        )
    design = _FormulaDesign(structural, frame, terms, omitted=omitted, levels=levels)
    if stateful:
        _require_fit_state(result, design, frame, sorted(set(stateful)))
    return design


def equation_design(
    result: Any, formula: str, terms: Sequence[str], frame: pd.DataFrame
) -> _FormulaDesign:
    """The design of one equation of ``result`` (its coefficient names
    ``terms``) rebuilt from ``formula`` on ``frame``, which may hold
    counterfactual values.

    ``poly()`` / ``ns()`` / ``center()`` ... are evaluated with the state
    the fit recorded; memorised on ``frame`` they would centre on, or fit
    the basis to, the counterfactual values. Without a record the design is
    refused unless ``frame`` is the estimation data.
    """
    structural = _structural_formula(formula)
    calls = sorted(set(_STATEFUL_CALL.findall(structural)))
    frozen = stored_fit_state(result, structural) if calls else None
    design = _FormulaDesign(structural, frame, terms, frozen=frozen)
    if calls and frozen is None:
        _require_fit_state(result, design, frame, calls)
    return design


def _require_fit_state(
    result: Any, design: "_FormulaDesign", frame: pd.DataFrame, calls: List[str]
) -> None:
    """Refuse a design whose stateful transforms were memorised on rows
    that are not the estimation sample.

    The fitted frame was not reachable (the result keeps only a weak
    reference to it) and the fit recorded no state of its transforms
    (``core._formula_state.remember_fit_state``: an estimator without
    ``@records_call``, or a design that could not be rebuilt at fit time),
    so ``design`` memorised ``poly()`` / ``bs()`` / ``center()`` ... on
    ``frame``. That is right only when ``frame`` is
    the estimation data, which the stored design matrix confirms; on new
    rows the basis differs and every prediction with it is wrong.
    """
    if _fitted_frame(result) is frame:
        return
    data_info = getattr(result, "data_info", None) or {}
    X = data_info.get("X")
    if X is not None:
        X = np.asarray(X, dtype=float)
        cols = [v for v in design.variables if v in frame.columns]
        dep = data_info.get("dependent_var")
        if isinstance(dep, str) and dep in frame.columns:
            cols.append(dep)
        rows = frame.loc[frame[cols].notna().all(axis=1)] if cols else frame
        try:
            rebuilt = design.build(rows)
        except (MethodIncompatibility, ValueError, KeyError, TypeError):
            rebuilt = None
        if rebuilt is not None and rebuilt.shape == X.shape:
            scale = max(1.0, float(np.nanmax(np.abs(X)))) if X.size else 1.0
            if np.allclose(rebuilt, X, rtol=1e-8, atol=1e-10 * scale):
                return
    names = ", ".join(f"{c}()" for c in calls)
    raise MethodIncompatibility(
        f"The formula uses {names}, whose columns are memorised on the data "
        "the model was fitted on. That data is no longer reachable from the "
        "result, and rebuilt on these rows the columns would differ from "
        "the ones the coefficients belong to.",
        recovery_hint=(
            "Keep the estimation DataFrame alive while predicting (the "
            "result holds only a weak reference to it), or create the "
            "transformed columns in the data before fitting."
        ),
        diagnostics={
            "stateful_transforms": calls,
            "fit_state_unavailable": fit_state_unavailable(result),
        },
    )


def omitted_columns(result: Any) -> Dict[str, str]:
    """``{design column: reason}`` of the columns the fit omitted.

    Read from ``model_info['omitted']``, a list of names or of
    ``{'variable': ..., 'reason': ...}`` records, and from the names in
    ``model_info['perfect_prediction_omitted']`` (logit, probit, cloglog).
    """
    info = getattr(result, "model_info", None) or {}
    raw = info.get("omitted") or ()
    out: Dict[str, str] = {
        str(name): "predicts the outcome perfectly"
        for name in info.get("perfect_prediction_omitted") or ()
    }
    if not isinstance(raw, (list, tuple)):
        return out
    for item in raw:
        if isinstance(item, dict):
            name = item.get("variable", item.get("name"))
            if name is not None:
                out[str(name)] = str(item.get("reason", ""))
        elif isinstance(item, str):
            out[item] = ""
    return out


def _fitted_frame(result: Any) -> Optional[pd.DataFrame]:
    """The DataFrame the model was fitted on, if the result still reaches it."""
    from ..core._call_record import get_call_record

    record = get_call_record(result)
    if record is None:
        return None
    for ref in record.frames().values():
        found = ref.get()
        if isinstance(found, pd.DataFrame):
            return found
    return None


def _design_from_fitted_frame(
    result: Any,
    formula: str,
    terms: Sequence[str],
    frame: pd.DataFrame,
    omitted: Optional[Dict[str, str]] = None,
) -> Optional[_FormulaDesign]:
    """The formula's design as memorised on the frame the model was fitted
    on, to be evaluated on ``frame``.

    patsy memorises stateful transforms (``center``, ``standardize``,
    ``bs`` ...) and factor levels on the frame it first sees. Rebuilt on new
    rows, ``center(x)`` would centre on their mean and a factor missing from
    them would change the columns. The fitted frame gives the coding the
    coefficients belong to; it is used only when, evaluated on the fit's
    rows, it reproduces the stored design (the frame may have been edited
    since). None when ``frame`` is that frame or it is not available.
    """
    fitted = _fitted_frame(result)
    if fitted is None or fitted is frame:
        return None
    design = _verified_fitted_design(result, formula, terms, fitted, omitted)
    if design is None or any(v not in frame.columns for v in design.variables):
        return None
    return design


def _verified_fitted_design(
    result: Any,
    formula: str,
    terms: Sequence[str],
    fitted: pd.DataFrame,
    omitted: Optional[Dict[str, str]] = None,
) -> Optional[_FormulaDesign]:
    """The formula's design as the fit memorised it on ``fitted``, the
    frame the model was fitted on, if evaluated on the fit's rows it
    reproduces the stored design; None when it does not or cannot be
    rebuilt.

    The fit memorised its transforms either on the whole frame or, when it
    dropped rows before building the design (a missing weight or cluster
    variable), on its own sample; with the sample's row labels
    (``data_info['sample_index']``) both are tried, and the one that
    reproduces the stored design is the fit's.
    """
    try:
        design = _FormulaDesign(formula, fitted, terms, omitted=omitted)
    except _REBUILD_ERRORS:
        return None
    data_info = getattr(result, "data_info", None) or {}
    X = data_info.get("X")
    if X is None:
        return design
    X = np.asarray(X, dtype=float)
    pos = _sample_positions(result, fitted, X.shape[0])
    if pos is not None:
        rows = fitted.iloc[pos]
        if _reproduces(design, rows, X):
            return design
        try:
            # memorised in frame order, as the fit read its rows
            own = _FormulaDesign(
                formula, fitted.iloc[np.sort(pos)], terms, omitted=omitted
            )
        except _REBUILD_ERRORS:
            return None
        return own if _reproduces(own, rows, X) else None
    cols = list(design.variables)
    dep = data_info.get("dependent_var")
    if isinstance(dep, str) and dep in fitted.columns:
        cols.append(dep)
    rows = fitted.loc[fitted[cols].notna().all(axis=1)] if cols else fitted
    try:
        rebuilt = design.build(rows)
    except _REBUILD_ERRORS:
        return None
    if rebuilt.shape != X.shape:
        # the fit dropped further rows (weights, clusters, singletons) and
        # did not record which: its sample cannot be matched row by row;
        # the coding stands
        return design
    return design if _close(rebuilt, X) else None


# pandas raises KeyError / TypeError / ValueError on columns the fitted
# frame no longer has in usable form.
_REBUILD_ERRORS = (PatsyError, ValueError, KeyError, TypeError, IndexError)


def _close(rebuilt: np.ndarray, X: np.ndarray) -> bool:
    scale = max(1.0, float(np.nanmax(np.abs(X)))) if X.size else 1.0
    return bool(np.allclose(rebuilt, X, rtol=1e-8, atol=1e-10 * scale))


def _reproduces(design: _FormulaDesign, rows: pd.DataFrame, X: np.ndarray) -> bool:
    """Whether ``design`` evaluated on ``rows`` is the stored design ``X``."""
    try:
        rebuilt = design.build(rows)
    except _REBUILD_ERRORS:
        return False
    return rebuilt.shape == X.shape and _close(rebuilt, X)


def recorded_sample(
    result: Any, frame: pd.DataFrame, design: Any
) -> Optional[pd.DataFrame]:
    """The rows of ``frame`` the model was fitted on, by the labels the fit
    recorded; None when it recorded none, or when the design rebuilt on these
    rows is not the stored one (other data with the same row labels)."""
    X = (getattr(result, "data_info", None) or {}).get("X")
    if X is None:
        return None
    X = np.asarray(X, dtype=float)
    pos = _sample_positions(result, frame, X.shape[0])
    if pos is None or not _reproduces(design, frame.iloc[pos], X):
        return None
    return frame.iloc[np.sort(pos)]


class _WithColumns:
    """``result`` seen with the design columns ``names`` instead of its own."""

    def __init__(self, result: Any, names: Sequence[str]):
        self._result = result
        self.params = pd.Series(0.0, index=list(names))

    def __getattr__(self, name: str) -> Any:
        if name == "_result":  # not yet set (copy, pickle)
            raise AttributeError(name)
        return getattr(self._result, name)


def rows_without_prediction(
    result: Any, frame: pd.DataFrame, reasons: Optional[List[str]] = None
) -> Optional[np.ndarray]:
    """Rows of ``frame`` whose outcome a regressor predicts perfectly.

    The fit dropped such rows with the regressor (an indicator, a level of a
    factor, any other variable) and has no coefficient for it. Stata
    ``predict`` gives them a missing value. None when there is no such row, or
    when ``frame`` does not hold the regressor. ``reasons`` is extended by the
    rules that have such rows (``"d != 0"``).
    """
    from ..regression._perfect_prediction import Rule

    records = (getattr(result, "model_info", None) or {}).get(
        "perfect_prediction_rules"
    ) or ()
    if not records:
        return None
    rules = [Rule(**record) for record in records]
    # the columns of the whole design that the rules read
    names = [str(c) for c in result.params.index]
    names += sorted({c for rule in rules for c in rule.columns} - set(names))
    try:
        full = design_for(_WithColumns(result, names), frame)
        X = np.asarray(full.build(frame), dtype=float)
    except MethodIncompatibility:
        return None
    hit = np.zeros(len(frame), dtype=bool)
    for rule in rules:
        gone = rule.certain(X, names)
        if gone.any():
            hit |= gone
            if reasons is not None:
                reasons.append(f"{rule.label} != {rule.keep:g}")
    return hit if hit.any() else None


def reject_perfect_rows(result: Any, frame: pd.DataFrame, context: str) -> None:
    """Raise when ``frame`` was set to a value that has no prediction.

    ``margins_at(at={"g": 1})`` where the fit left level 1 out as a perfect
    predictor would return the base level's margin (Stata: not estimable).
    """
    reasons: List[str] = []
    if rows_without_prediction(result, frame, reasons) is None:
        return
    raise MethodIncompatibility(
        f"{context}: no prediction where {', '.join(reasons)}. The outcome is "
        "certain there in the sample, so the fit left these rows and the "
        "regressor out and has no coefficient for it (Stata: not estimable).",
        recovery_hint="Leave that value out, or refit with "
        "perfect_prediction='keep' for a probability near 0 or 1.",
        diagnostics={"rules": reasons},
    )


def _sample_positions(
    result: Any, fitted: pd.DataFrame, n: int
) -> Optional[np.ndarray]:
    """Positions in ``fitted`` of the fit's rows, in fit order, from the
    labels it recorded; None when it recorded none or they do not identify
    ``n`` rows of ``fitted``."""
    labels = (getattr(result, "data_info", None) or {}).get("sample_index")
    if labels is None or not fitted.index.is_unique:
        return None
    try:
        pos = fitted.index.get_indexer(pd.Index(labels))
    except (TypeError, ValueError):
        return None
    if len(pos) != n or (pos < 0).any():
        return None
    return np.asarray(pos)


__all__ = [
    "CAT_TERM_RE",
    "design_for",
    "equation_design",
    "factor_value",
    "fitted_factor_levels",
    "known_factor_levels",
    "model_formula",
    "model_setting",
    "recorded_sample",
    "reject_perfect_rows",
    "reject_unseen_levels",
    "rows_without_prediction",
]
