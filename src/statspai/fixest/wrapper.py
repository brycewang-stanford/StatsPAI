"""
``sp.feols`` / ``sp.fepois`` / ``sp.feglm``: fixest-style estimation.

Plain ``sp.feols`` / ``sp.fepois`` calls run on StatsPAI's own engine
(:mod:`statspai.fixest._native`); the rest delegates to pyfixest. Either
way the result is StatsPAI's ``EconometricResults``, compatible with
``sp.regtable`` and the rest of the StatsPAI ecosystem.
"""

import contextlib
import dataclasses
import functools
import importlib.util
import inspect
import re
import threading
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import MissingPolicy, checks_input
from ..core._call_record import records_call
from ..core._design_guardrails import check_design as _check_design
from ..core._linalg import lstsq as _lstsq
from ..core._vcov_spec import markout_clusters, stata_vce_to_fixest
from ..core._vcov_spellings import (
    backend_rejection,
    is_backend_vcov_rejection,
    normalises_fixest_vcov,
)
from ..core.results import EconometricResults
from ..core.ssc_presets import complete_for_pyfixest
from ..core.utils import (
    _widen_narrow_integers,
    r_formula_idioms,
    raise_if_formula_names_missing,
)
from ..exceptions import (
    ColumnNotFound,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)
from ..fast._validation import COLLINEAR_EIG, EXACT_EIG
from ..output._lineage import records_provenance
from ._input_checks import check_fixest_input, translate_backend_failure
from ._pyfixest_compat import pf_formula
from ._recentre import restore, shift_data
from .adapter import _multi_fit_to_results, _pyfixest_to_econometric_results

#: vcov sentinels (case-insensitive) that select the wild cluster bootstrap.
_WILD_VCOV = frozenset({"wild", "wildbootstrap", "wild_cluster", "wcr", "boottest"})

#: fixest-style varying-slope FE, e.g. ``firm[year]`` / ``firm[[year]]``.
_VARYING_SLOPE_RE = re.compile(r"([^\W\d]\w*)\s*\[\[?\s*([^\]]+?)\s*\]\]?")

#: Stata-style varying-slope FE, e.g. ``i.pref#c.year``.
_STATA_SLOPE_RE = re.compile(r"i\.\s*([^\W\d]\w*)\s*#\s*c\.\s*([^\W\d]\w*)")


_FIXEST_FACTOR = re.compile(r"(?<![\w.])i\s*\(")
_FIXEST_STEPWISE = re.compile(r"^\s*(?:c?sw0?|mvsw)\s*\((.*)\)\s*$", re.S)


def _split_top_level(text: str, sep: str) -> List[str]:
    """Split ``text`` on ``sep`` outside parentheses and brackets."""
    parts, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:k])
            start = k + 1
    parts.append(text[start:])
    return parts


def _float_generated_fixest(data: Any, fml: Any) -> Any:
    """Cast integer columns read by ``I(...)``-type terms to float64.

    The fixest grammar is not patsy's, so the formula is cut at the
    top-level ``|`` and each ``~`` part (the main equation and an IV first
    stage) is parsed on its own; fixed-effect parts are left alone.
    fixest's ``i(f, ...)`` is a factor, so it is read as ``C(...)`` and its
    columns keep their integer level names, and the arguments of the
    stepwise wrappers ``sw()`` / ``csw()`` are read one by one. Without
    the cast ``I(pop**3)`` wraps around in int64 once ``pop`` passes about
    two million and the coefficient is garbage with no error.
    """
    if not isinstance(fml, str) or not isinstance(data, pd.DataFrame):
        return data
    from ..core._formula_dtypes import (
        coerce_formula_value_columns,
        float_generated_code_columns,
    )
    from ..core._formula_missing import undecided_rows
    from ..core.utils import _READS_ALL_ROWS

    codes = _fixest_codes(fml)
    # Decimal / Python-int object columns are numbers (pyfixest made them
    # factors), and int64 beyond 2**53 is flagged before float64 rounds it
    data = coerce_formula_value_columns(data, codes, stacklevel=5)
    undecided = undecided_rows(data, codes)
    if undecided is not None:
        outcome = fml.split("~", 1)[0].strip()
        if (
            _READS_ALL_ROWS.search(fml)
            and outcome in data.columns
            and not re.search(
                rf"(?<!\w){re.escape(outcome)}(?!\w)", fml.split("~", 1)[1]
            )
        ):
            # z.mean() is taken over every row with z, as in R; a missing
            # outcome takes the row out after the terms are evaluated
            y = data[outcome].astype(float).mask(undecided)
            data = data.assign(**{outcome: y})
        else:
            data = data.loc[~undecided]
    return float_generated_code_columns(data, codes)


def _fixest_codes(fml: str) -> List[str]:
    """Factor codes of the ``~`` parts of a fixest formula (patsy grammar)."""
    from ..core._formula_dtypes import formula_factor_codes

    codes: List[str] = []
    for part in _split_top_level(fml, "|"):
        if "~" not in part:
            continue
        for code in formula_factor_codes(_FIXEST_FACTOR.sub("C(", part)):
            inner = _FIXEST_STEPWISE.match(code)
            if inner:
                codes.extend(a.strip() for a in _split_top_level(inner.group(1), ","))
            else:
                codes.append(code)
    return codes


def _require_frame_columns(
    data: pd.DataFrame,
    terms: List[str],
    named: Dict[str, Any],
    context: str,
) -> None:
    """Raise ColumnNotFound for formula terms / named columns absent from data."""
    missing: Dict[str, Any] = {t: t for t in terms if t not in data.columns}
    missing.update({k: v for k, v in named.items() if v not in data.columns})
    if missing:
        raise ColumnNotFound.from_missing(missing, data.columns, context=context)


def _name_lookup_errors() -> Tuple[Type[BaseException], ...]:
    """What pyfixest raises for a name that is not a column.

    A formula term it cannot find surfaces from formulaic as a
    ``FormulaicError``; a misspelled cluster column as a ``KeyError``.
    """
    try:
        from formulaic.errors import FormulaicError
    except ImportError:  # pragma: no cover - formulaic ships with pyfixest
        return (LookupError, ValueError)
    return (LookupError, ValueError, FormulaicError)


def _formula_syntax_errors() -> Tuple[Type[BaseException], ...]:
    """pyfixest's own formula-syntax exception (0.70 and later)."""
    try:
        from pyfixest.errors import FormulaSyntaxError
    except ImportError:
        return ()
    return (FormulaSyntaxError,)


def _formula_rejection(exc: BaseException, entry: str) -> MethodIncompatibility:
    """A StatsPAI exception for a formula pyfixest refuses to parse.

    pyfixest 0.70 requires every fixed-effect column name to be a Python
    identifier: ``| `g id``` and ``| Q("g id")``, which 0.60 accepted, are
    refused.
    """
    text = str(exc).rstrip(".")
    about_fe = "fixed-effect" in text.lower() or "fixed effect" in text.lower()
    return MethodIncompatibility(
        f"{entry}: pyfixest rejected the formula ({text}).",
        recovery_hint=(
            "Rename the fixed-effect column to a Python identifier, e.g. "
            "data.rename(columns={'g id': 'g_id'}); pyfixest 0.70 and later "
            "take no other fixed-effect names."
            if about_fe
            else "Check the formula syntax; the backend message is above."
        ),
        diagnostics={"backend_message": text},
    )


def _raise_if_names_missing(
    pf_kwargs: Dict[str, Any], exc: BaseException, context: str
) -> None:
    """Re-raise a pyfixest name-lookup failure as ColumnNotFound.

    Covers a misspelled formula variable and a misspelled cluster column
    (``vcov={"CRV1": "firm"}`` / ``cluster="firm"``), which pyfixest reports
    as a bare ``KeyError``.  Returns when neither explains ``exc``.

    Also turns pyfixest's bare "Demeaning failed after N iterations" into a
    typed error that says how to get an answer.
    """
    if (
        isinstance(exc, ValueError)
        and "Demeaning failed" in str(exc)
        and context != "sp.fepois"  # sp.fepois points to sp.ppmlhdfe itself
    ):
        raise NumericalInstability(
            f"{context}: pyfixest's fixed-effect demeaning stopped before "
            f"converging ({exc}). This happens on poorly connected "
            "fixed-effect graphs (chains of groups linked by few "
            "observations, many singleton groups).",
            recovery_hint=(
                "Fit a formula the native engine takes (y ~ x1 + x2 | fe1 + "
                "fe2 with backend='auto'; it finishes unconverged projections "
                "with a sparse direct solve), or use sp.hdfe_ols, or pass "
                "fixef_maxiter= larger than the default."
            ),
            diagnostics={"pyfixest_error": str(exc)},
        ) from exc
    data = pf_kwargs.get("data")
    fml = pf_kwargs.get("fml")
    if not isinstance(data, pd.DataFrame):
        return
    if isinstance(fml, str):
        raise_if_formula_names_missing(fml, data, exc, context=context)
    vcov = pf_kwargs.get("vcov")
    if isinstance(exc, KeyError) and isinstance(vcov, dict):
        parts = [
            p.strip()
            for v in vcov.values()
            if isinstance(v, str)
            for p in re.split(r"[+^]", v)
            if p.strip()
        ]
        labels = (
            ["cluster"]
            if len(parts) == 1
            else [f"cluster[{i}]" for i in range(len(parts))]
        )
        missing = {lab: p for lab, p in zip(labels, parts) if p not in data.columns}
        if missing:
            raise ColumnNotFound.from_missing(
                missing, data.columns, context=context
            ) from exc


def _fe_part(fml: str) -> str:
    """Return the fixed-effects segment of a fixest formula (empty if none).

    ``y ~ x | fe1 + fe2`` -> ``fe1 + fe2``. For IV formulas
    (``y ~ x | fe | d ~ z``) only the FE segment is returned.
    """
    parts = fml.split("|")
    return parts[1] if len(parts) > 1 else ""


def _fixest_twoway(vcov: Any, fml: str, entry: str) -> Any:
    """fixest's ``vcov='twoway'``: clustering by the first two fixed effects.

    Returns ``{'CRV1': 'fe1+fe2'}`` (reghdfe ``vce(cluster fe1 fe2)``) for
    ``'twoway'``, ``vcov`` unchanged otherwise.
    """
    if not (isinstance(vcov, str) and vcov.strip().lower() == "twoway"):
        return vcov
    fe = _fe_part(fml) if isinstance(fml, str) else ""
    names = [] if "~" in fe else [f.strip() for f in fe.split("+") if f.strip()]
    if len(names) >= 2 and all(re.fullmatch(r"[^\W\d]\w*", f) for f in names[:2]):
        return {"CRV1": f"{names[0]}+{names[1]}"}
    raise MethodIncompatibility(
        f"{entry}: vcov='twoway' clusters by the first two fixed effects (as "
        f"in fixest), but the formula absorbs {len(names)} plain fixed "
        "effect(s).",
        recovery_hint="Name the two cluster columns: vcov={'CRV1': 'a + b'} "
        "(Stata vce(cluster a b)).",
        diagnostics={"vcov": "twoway", "fixed_effects": names},
    )


def _has_varying_slopes(fml: str) -> bool:
    fe = _fe_part(fml)
    return bool(fe) and (
        _VARYING_SLOPE_RE.search(fe) is not None
        or _STATA_SLOPE_RE.search(fe) is not None
    )


def _translate_varying_slopes(fml: str) -> Tuple[str, bool]:
    """fixest FE syntax -> ``sp.hdfe_ols`` absorb syntax.

    ``f[x]`` -> ``f + i.f#c.x`` (fixed effect and slope); ``f[[x]]`` ->
    ``i.f#c.x`` (slope only); ``f[x1, x2]`` gives one slope per variable.
    Returns ``(formula, needs_constant)``: R fixest keeps a global intercept
    when every absorbed term is a pure slope (``y ~ x | f[[z]]``), whereas
    Stata ``reghdfe absorb(i.f#c.z)`` does not, so a constant FE is added.
    """
    parts = fml.split("|")
    if len(parts) < 2:
        raise MethodIncompatibility(
            "feols(backend='native') cannot fit this formula: the native "
            "engine reads plain columns, a:b / a*b products, i() and C() "
            f"terms, and it found none of the others' fixed effects in {fml!r}.",
            recovery_hint="Use backend='auto' (the default), which hands "
            "the formula to pyfixest, or build the transformed column first.",
            diagnostics={"formula": fml},
        )
    fe_terms = [t.strip() for t in parts[1].split("+") if t.strip()]
    out: List[str] = []
    has_intercept_fe = False
    for term in fe_terms:
        m = re.fullmatch(r"([^\W\d]\w*)\s*(\[\[?)\s*([^\]]+?)\s*\]\]?", term)
        if m is None:
            out.append(term)
            if not _STATA_SLOPE_RE.fullmatch(term):
                has_intercept_fe = True
            continue
        factor, brackets, vars_ = m.group(1), m.group(2), m.group(3)
        if brackets == "[":
            out.append(factor)
            has_intercept_fe = True
        for v in (x.strip() for x in vars_.split(",") if x.strip()):
            out.append(f"i.{factor}#c.{v}")
    rest = "|".join(parts[2:])
    new = parts[0].rstrip() + " | " + " + ".join(out)
    if rest:
        new += " |" + rest
    return new, not has_intercept_fe


#: Default of ``collin_tol``; any other value was chosen by the caller.
_COLLIN_TOL = 1e-10


def _chose_collin_tol(collin_tol: float, native_only: bool, entry: str) -> bool:
    """Whether the caller chose ``collin_tol``, which only pyfixest applies.

    The native engine has a collinearity rule of its own, free of the units
    of the regressors, so a chosen tolerance sends the call to pyfixest and
    is refused where only the native engine can fit.
    """
    chosen = collin_tol != _COLLIN_TOL
    if chosen and native_only:
        raise MethodIncompatibility(
            f"{entry}: collin_tol={collin_tol!r} is not used by the native engine, "
            "whose collinearity rule does not depend on the units of the data.",
            recovery_hint="Drop collin_tol=, or use backend='pyfixest', which "
            "applies the rule of fixest's collin.tol.",
            diagnostics={"collin_tol": collin_tol},
        )
    return chosen


def _native_eligible(
    fml: str, vcov: Any, ssc: Any, extra: Dict[str, Any], weights: Any = None
) -> bool:
    """Whether ``backend='native'`` can fit this ``feols`` call."""
    if ssc is not None or extra or fml.count("|") > 1:
        return False
    if weights is not None and isinstance(vcov, str) and vcov.lower() != "iid":
        return False  # the native robust menu is unweighted
    if any(tok in fml for tok in ("sw(", "csw(", "sw0(", "csw0(", "C(", "i(")):
        return False
    if vcov is None or isinstance(vcov, dict):
        return vcov is None or (
            len(vcov) == 1 and str(next(iter(vcov))).upper() in ("CRV1", "CLUSTER")
        )
    return str(vcov).lower() in ("iid", "hetero", "hc1", "robust")


def _native_vcov(p: Any) -> Any:
    """The ``vcov`` a native plan answers, in the form the notes read."""
    if p.hac is not None:
        return p.hac.kind
    if p.vcov == "cr1":
        if isinstance(p.cluster, list):
            return {"CRV1": "+".join(p.cluster)}
        return {"CRV1": p.cluster}
    return "hetero" if p.vcov == "hc1" else "iid"


def _fit_without_redundant(
    p: Any,
    exc: Exception,
    fit: Callable[[Any], EconometricResults],
    entry: str,
    drop: bool = True,
) -> Tuple[Any, EconometricResults]:
    """Refit after dropping the columns the native engine found redundant.

    Regressors that are only close to collinear stay: the fit is repeated in
    coordinates in which they are not (``_basis.py``). ``drop=False`` raises
    for the redundant ones.

    What fixest does: a regressor the fixed effects absorb goes, and of a
    collinear set the later member goes (Stata's
    ``reghdfe`` notes the omission too). Each refusal names one set, so the
    fit is repeated until a design is accepted. In an IV formula an
    exogenous regressor or an excluded instrument can go (after the
    exogenous regressors, as in fixest); a relation that involves an
    endogenous regressor is left to the caller.
    """
    from . import _basis, _native

    omitted: List[str] = []
    close: Dict[str, Any] = {}
    while True:
        if _basis.near(exc) is not None and not p.endog:
            found = dict(getattr(exc, "diagnostics", None) or {})
            moved = _basis.change(p, exc)
            if moved is not None:
                try:
                    out = fit(moved)
                except NumericalInstability as again:
                    if not _native.refused(again):
                        raise
                else:
                    p, close = moved, found
                    break
            if p.near_eig > COLLINEAR_EIG:
                # no better coordinates: the plain fit, down to the old limit
                p = dataclasses.replace(p, near_eig=COLLINEAR_EIG)
                try:
                    out = fit(p)
                    break
                except NumericalInstability as again:
                    if not _native.refused(again):
                        raise
                    exc = again
                    continue
        if not drop:
            raise exc
        diag = getattr(exc, "diagnostics", None) or {}
        # refusals name the columns of i() and C() terms as the user does
        cols = list(p.rhs) + list(p.instr)
        label = {c: p.renames.get(c, c) for c in cols}
        named = set(diag.get("absorbed") or ())
        if not named and diag.get("collinear"):
            rank = {label[c]: j for j, c in enumerate(cols)}
            members = diag.get("dependent") or diag["collinear"]
            if not set(members) & set(p.endog):
                members = [c for c in members if c in rank]
                named = {max(members, key=lambda c: rank[c])} if members else set()
        keep = [c for c in p.rhs if label[c] not in named]
        instr = [c for c in p.instr if label[c] not in named]
        if (
            named & set(p.endog)
            or len(instr) < len(p.endog)
            or not (keep or p.endog)
            or len(keep) + len(instr) == len(cols)
        ):
            raise exc
        omitted += [label[c] for c in cols if label[c] in named]
        p = dataclasses.replace(p, rhs=keep, instr=instr)
        try:
            out = fit(p)
        except NumericalInstability as again:
            if not _native.refused(again):
                raise
            exc = again
            continue
        break
    if close.get("min_eigenvalue", 1.0) <= COLLINEAR_EIG:
        out.model_info["nearly_collinear"] = close["collinear"]
        _basis.note(entry, close["collinear"], close["min_eigenvalue"], stacklevel=4)
    if not omitted:
        return p, out
    out.model_info["omitted"] = omitted
    warnings.warn(
        StatsPAIWarning(
            f"{entry}: omitted {omitted} because of collinearity (with the "
            "fixed effects or with regressors listed earlier).",
            recovery_hint="Drop them from the formula to silence this note.",
            diagnostics={"omitted": omitted},
        ),
        stacklevel=4,
    )
    return p, out


def _omit_or_delegate(
    p: Any,
    exc: Exception,
    fit: Callable[[Any], EconometricResults],
    entry: str,
    delegate: bool,
    strict: bool = False,
) -> Optional[Tuple[Any, EconometricResults]]:
    """Answer a refusal of the native engine: refit, or ``None`` to delegate.

    ``strict`` (``backend='native'``) raises for a redundant regressor.

    A regressor that the fixed effects absorb, or that is an exact linear
    combination of others, is left out here. pyfixest compares what is left
    of its sum of squares with an absolute ``collin_tol``; the rounding error
    of a regressor measured in hundreds exceeds it, and the regressor stayed
    in with meaningless coefficients. Regressors that are only nearly
    collinear are kept, and fitted here too, so that the answer does not
    depend on whether pyfixest is installed. What goes to pyfixest when it is
    (``delegate``) are the IV designs that cannot be reduced here.
    """
    from . import _basis

    if strict or not delegate:
        return _fit_without_redundant(p, exc, fit, entry, drop=not strict)
    diag = getattr(exc, "diagnostics", None) or {}
    settled = not p.endog and _basis.near(exc) is not None
    if not (diag.get("absorbed") or diag.get("dependent") or settled):
        return None
    try:
        return _fit_without_redundant(p, exc, fit, entry)
    except NumericalInstability as again:
        diag = getattr(again, "diagnostics", None) or {}
        if not p.endog and (diag.get("absorbed") or diag.get("dependent")):
            raise
        return None


def _redundant(fit: Any) -> Tuple[Tuple[int, int], ...]:
    """Columns, and exact dependencies among them, of the regressors and of
    the instruments of a pyfixest fit."""
    from ._pyfixest_compat import pf_get

    out = []
    for name in ("_X", "_Z"):
        X = pf_get(fit, name)
        if X is None or np.ndim(X) != 2 or np.shape(X)[1] < 1:
            continue
        X = np.asarray(X, dtype=float)
        gram = X.T @ X
        ss = np.diag(gram)
        extra = 0
        if len(ss) > 1 and np.isfinite(gram).all() and (ss > 0).all():
            scale = 1.0 / np.sqrt(ss)
            low = np.linalg.eigvalsh(gram * scale[:, None] * scale)
            floor = max(EXACT_EIG, 10 * len(ss) * np.finfo(float).eps)
            extra = int((low <= floor).sum())
        out.append((len(ss), extra))
    return tuple(out)


def _pyfixest_independent(
    run: Callable[[float], Any], collin_tol: float, entry: str
) -> Any:
    """``run(collin_tol)``, with larger tolerances when an exact copy stays in.

    The tolerance of pyfixest is absolute, and the rounding error left of an
    exact copy grows with the units of the data. A larger tolerance could
    also drop a valid regressor in small units, so the second fit counts
    only when it has lost as many columns as there were dependencies. Only
    the default is raised; a tolerance the caller chose is left alone.
    """
    from ._pyfixest_compat import pf_get

    if collin_tol != _COLLIN_TOL:
        return run(collin_tol)
    first: Optional[Tuple[Tuple[int, int], ...]] = None
    cause: Optional[Exception] = None
    try:
        fit = run(collin_tol)
        if hasattr(fit, "all_fitted_models"):
            return fit
        first = _redundant(fit)
        if not any(extra for _, extra in first):
            return fit
    except np.linalg.LinAlgError as exc:
        cause = exc
    for tol in (1e-8, 1e-6, 1e-4, 1e-2, 0.9):
        try:
            fit = run(tol)
        except (np.linalg.LinAlgError, ValueError):
            continue
        now = _redundant(fit)
        if any(extra for _, extra in now):
            continue
        if first is not None:
            fair = [k for k, _ in now] == [k - extra for k, extra in first]
        else:
            # A singular design that one column less makes regular: that
            # column was in the dependency. With more there is no telling.
            fair = all(
                len(pf_get(fit, name) or ()) <= 1
                for name in ("_collin_vars", "_collin_vars_z")
            )
        if fair:
            return fit
        break
    if cause is not None:
        raise cause
    raise NumericalInstability(
        f"{entry}: a regressor or an instrument is an exact linear combination "
        "of the others, and the rounding error of these large values hides it "
        "from pyfixest.",
        recovery_hint="Leave the redundant regressor out, or divide the "
        "regressors by a constant so that they are of order one.",
    )


def _refuse_missing_columns(
    reason: Any, data: pd.DataFrame, entry: str, strict: bool
) -> None:
    """Raise ``ColumnNotFound`` when the native plan stopped at absent columns.

    Left to pyfixest when that is installed and may fit the call: it names
    the column, and :func:`_raise_if_names_missing` turns that into the same
    error.
    """
    from . import _native

    if isinstance(reason, _native.MissingColumns) and (
        strict or not _pyfixest_installed()
    ):
        raise ColumnNotFound.from_missing(
            list(reason.names),
            # not the columns materialize_calls made for np.log(x) terms
            [c for c in data.columns if not str(c).startswith("__fx")],
            context=entry,
        )


def _native_feols(
    fml: str,
    data: pd.DataFrame,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    lean: bool,
    extra: Dict[str, Any],
    strict: bool,
) -> Optional[Union[EconometricResults, List[EconometricResults]]]:
    """``sp.feols`` on StatsPAI's engine, or ``None`` to delegate.

    ``None`` when the call needs something only pyfixest implements, or
    when the native fit refuses absorbed / collinear regressors that
    fixest drops and pyfixest is installed to drop them.
    """
    from . import _native

    models = _native.expand_multiple(fml)
    if models is not None:
        return _native_feols_multi(
            models,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            lean=lean,
            extra=extra,
            strict=strict,
        )
    p = _native.plan(
        fml,
        data,
        vcov=vcov,
        cluster=cluster,
        weights=weights,
        ssc=ssc,
        fixef_rm=fixef_rm,
        extra=extra,
        multiway_ok=True,
        iv_ok=True,
    )
    if not isinstance(p, _native.Plan):
        _refuse_missing_columns(p, data, "sp.feols", strict)
        return None
    try:
        out = _native.fit_feols(p, fml, lean=lean)
    except Exception as exc:
        if not _native.refused(exc):
            raise
        refit = _omit_or_delegate(
            p,
            exc,
            lambda q: _native.fit_feols(q, fml, lean=lean),
            "sp.feols",
            delegate=_pyfixest_installed() and p.hac is None,
            strict=strict,
        )
        if refit is None:
            return None
        p, out = refit
    v = _native_vcov(p)
    _note_cluster_sizes(out, p.data, v)
    _note_weights(out, p.data, v, weights)
    _note_multiway_adjustment(
        out, v, int(out.model_info.get("multiway_negative_eigenvalues", 0) or 0)
    )
    _check_design(
        out,
        data,
        formula=fml,
        entry="sp.feols",
        fe=p.fe,
        cluster=p.cluster,
        vcov=p.vcov if p.hac is None else p.hac.kind,
        weights=weights,
    )
    return out


def _native_feols_coef_only(
    fml: str,
    data: pd.DataFrame,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    lean: bool,
    backend: str,
    conley: Tuple[Any, Any, Any],
    extra: Dict[str, Any],
) -> EconometricResults:
    """``sp.feols(coef_only=True)``: the native OLS fit with no variance."""
    from . import _native

    asked = []
    if vcov is not None and not (isinstance(vcov, str) and vcov.lower() == "iid"):
        asked.append(f"vcov={vcov!r}")
    for name, value in (("cluster", cluster), ("ssc", ssc)):
        if value is not None:
            asked.append(f"{name}={value!r}")
    if any(v is not None for v in conley):
        asked.append("conley_lat= / conley_lon= / conley_cutoff=")
    if backend == "pyfixest":
        asked.append("backend='pyfixest'")
    if _native.expand_multiple(fml) is not None:
        asked.append("multiple estimation syntax")
    if _has_varying_slopes(fml):
        asked.append("varying slopes")
    if asked:
        raise MethodIncompatibility(
            "feols(coef_only=True) returns the native OLS coefficients "
            "without a variance, so it cannot be combined with "
            + ", ".join(asked)
            + ".",
            recovery_hint=(
                "Drop those options (one model, vcov='iid' or unset), or drop "
                "coef_only=True when the design leaves residual degrees of "
                "freedom."
            ),
            diagnostics={"conflicting_options": asked},
        )
    p = _native.plan(
        fml,
        data,
        vcov="iid",
        cluster=None,
        weights=weights,
        ssc=None,
        fixef_rm=fixef_rm,
        extra=extra,
        multiway_ok=False,
        iv_ok=False,
    )
    if not isinstance(p, _native.Plan):
        _refuse_missing_columns(p, data, "sp.feols", strict=True)
        raise MethodIncompatibility(
            f"feols(coef_only=True) runs on the native engine, which cannot "
            f"fit this call: {p}.",
            recovery_hint=(
                "Simplify the formula to OLS terms the native engine reads, "
                "or drop coef_only=True."
            ),
            diagnostics={"native_refusal": str(p)},
        )
    out = _native.fit_feols(p, fml, lean=lean, coef_only=True)
    _note_weights(out, p.data, "iid", weights)
    _check_design(
        out,
        data,
        formula=fml,
        entry="sp.feols",
        fe=p.fe,
        cluster=None,
        vcov="iid",
        weights=weights,
        count_specification=False,
    )
    return out


def _native_feols_multi(
    models: List[str],
    data: pd.DataFrame,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    lean: bool,
    extra: Dict[str, Any],
    strict: bool = False,
) -> Optional[List[EconometricResults]]:
    """A multiple-estimation ``sp.feols`` call on the native engine.

    All or nothing: ``None`` (delegate the whole call) unless every model
    is one the native engine fits on complete rows, so the list never mixes
    engines or samples. Like the delegate's list, the per-call notes
    (cluster sizes, weights) are not attached.
    """
    from . import _native

    plans = []
    for f in models:
        p = _native.plan(
            f,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            extra=extra,
            multiway_ok=True,
            iv_ok=True,
        )
        if not isinstance(p, _native.Plan) or p.n_missing:
            _refuse_missing_columns(p, data, "sp.feols", strict)
            return None
        plans.append((p, f))
    out: List[EconometricResults] = []
    for p, f in plans:
        try:
            out.append(_native.fit_feols(p, f, lean=lean))
        except Exception as exc:
            if not _native.refused(exc):
                raise
            refit = _omit_or_delegate(
                p,
                exc,
                lambda q, f=f: _native.fit_feols(q, f, lean=lean),
                "sp.feols",
                delegate=_pyfixest_installed(),
                strict=strict,
            )
            if refit is None:
                return None
            out.append(refit[1])
    return out


def _native_fepois(
    fml: str,
    data: pd.DataFrame,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    iwls_tol: float,
    iwls_maxiter: int,
    extra: Dict[str, Any],
    strict: bool,
) -> Optional[EconometricResults]:
    """``sp.fepois`` on StatsPAI's engine, or ``None`` to delegate."""
    from . import _native

    p = _native.plan(
        fml,
        data,
        vcov=vcov,
        cluster=cluster,
        weights=weights,
        ssc=ssc,
        fixef_rm=fixef_rm,
        extra=extra,
        poisson=True,
        multiway_ok=True,
        ssc_ok=True,
    )
    if not isinstance(p, _native.Plan):
        _refuse_missing_columns(p, data, "sp.fepois", strict)
        if strict:
            raise MethodIncompatibility(
                f"fepois(backend='native') cannot fit this call: {p}.",
                recovery_hint="Use backend='auto' to let pyfixest fit it.",
            )
        return None
    try:
        out = _native.fit_fepois(p, fml, tol=iwls_tol, maxiter=iwls_maxiter)
    except Exception as exc:
        if not _native.refused(exc):
            raise
        refit = _omit_or_delegate(
            p,
            exc,
            lambda q: _native.fit_fepois(q, fml, tol=iwls_tol, maxiter=iwls_maxiter),
            "sp.fepois",
            delegate=_pyfixest_installed(),
            strict=strict,
        )
        if refit is None:
            return None
        p, out = refit
    _note_multiway_adjustment(
        out,
        _native_vcov(p),
        int(out.model_info.get("multiway_negative_eigenvalues", 0) or 0),
        "fepois",
    )
    _check_design(
        out,
        data,
        formula=fml,
        entry="sp.fepois",
        fe=p.fe,
        cluster=p.cluster,
        vcov=p.vcov,
        weights=weights,
        poisson=True,
    )
    return out


def _native_feglm(
    fml: str,
    data: pd.DataFrame,
    *,
    family: str,
    vcov: Any,
    cluster: Optional[str],
    extra: Dict[str, Any],
    strict: bool,
    bias_correction: bool = False,
) -> Optional[EconometricResults]:
    """``sp.feglm`` (logit / probit) on StatsPAI's engine, or ``None``."""
    from . import _native

    fam = str(family).lower()
    negbin = fam == "negbin"
    rest = dict(extra)
    weights = rest.pop("weights", None)
    p: Any
    if fam not in ("logit", "probit", "negbin"):
        p = f"family={family!r} (native: 'logit', 'probit', 'negbin')"
    else:
        p = _native.plan(
            fml,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=rest.pop("ssc", None),
            fixef_rm="none",
            extra=rest,
            binomial=not negbin,
            poisson=negbin,
            multiway_ok=True,
        )
    if bias_correction and fam not in ("logit", "probit"):
        raise MethodIncompatibility(
            f"feglm: bias_correction=True is defined for family='logit' / "
            f"'probit', not {family!r}.",
            recovery_hint="Use family='logit' or 'probit', or drop bias_correction=.",
        )
    if not isinstance(p, _native.Plan):
        _refuse_missing_columns(
            p, data, "sp.feglm", strict or negbin or bias_correction
        )
        if strict or negbin or bias_correction:
            # pyfixest has no negative binomial: nothing to delegate to
            raise MethodIncompatibility(
                f"feglm(family={family!r}) cannot fit this call natively: {p}.",
                recovery_hint=(
                    "Write the call as 'y ~ x1 + x2 | fe1 + fe2' with numeric "
                    "regressors and vcov in 'iid' / 'hetero' / {'CRV1': 'a'} "
                    "/ {'CRV1': 'a + b'}"
                    + ("." if negbin else ", or use backend='auto'.")
                ),
            )
        return None

    def fit(q: Any) -> EconometricResults:
        if negbin:
            from ._native_negbin import fit_fenegbin

            return fit_fenegbin(q, fml)
        return _native.fit_feglm(q, fml, family=fam, bias_correction=bias_correction)

    try:
        out = fit(p)
    except Exception as exc:
        if not _native.refused(exc):
            raise
        refit = _omit_or_delegate(
            p,
            exc,
            fit,
            "sp.feglm",
            # pyfixest has neither of the two
            delegate=not (negbin or bias_correction) and _pyfixest_installed(),
            strict=strict,
        )
        if refit is None:
            return None
        p, out = refit
    _note_multiway_adjustment(
        out,
        _native_vcov(p),
        int(out.model_info.get("multiway_negative_eigenvalues", 0) or 0),
        "feglm",
    )
    return out


def _pyfixest_installed() -> bool:
    try:
        return importlib.util.find_spec("pyfixest") is not None
    except (ImportError, ValueError):  # a module entry of None / no spec
        return False


def _feols_varying_slopes(
    fml: str,
    data: pd.DataFrame,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    extra: Dict[str, Any],
) -> EconometricResults:
    """Varying-slope FE through the native kernel, reported like feols."""
    from ..panel.feols import hdfe_ols as _hdfe_ols

    if extra:
        raise MethodIncompatibility(
            f"feols with varying slopes does not support {sorted(extra)}.",
            recovery_hint="Drop them, or absorb the slopes with sp.hdfe_ols.",
        )
    if ssc is not None:
        raise MethodIncompatibility(
            "feols with varying slopes uses the native HDFE kernel, which "
            "does not take pyfixest ssc= objects.",
            recovery_hint="Drop ssc=, or call sp.hdfe_ols directly.",
        )
    if "|" in fml.split("|", 2)[-1] and fml.count("|") > 1:
        raise MethodIncompatibility(
            "feols with varying slopes does not support an IV part.",
        )
    kw: Dict[str, Any] = {}
    label = "iid"
    if isinstance(vcov, dict):
        ((kind, cl),) = vcov.items()
        if str(kind).upper() not in ("CRV1", "CLUSTER"):
            raise MethodIncompatibility(
                f"feols with varying slopes supports vcov='iid', 'hetero' or "
                f"{{'CRV1': col}}; got {vcov!r}."
            )
        cluster = cl
    elif isinstance(vcov, str):
        v = vcov.lower()
        if v in ("hetero", "hc1", "robust"):
            if cluster is not None:
                raise MethodIncompatibility(
                    f"feols: vcov={vcov!r} and cluster={cluster!r} were both "
                    "given; the heteroskedasticity-robust variance would "
                    "drop the clustering.",
                    recovery_hint="Pass cluster= alone (or "
                    f"vcov={{'CRV1': {cluster!r}}}) for cluster-robust "
                    f"standard errors, or vcov={vcov!r} alone.",
                    diagnostics={"vcov": vcov, "cluster": cluster},
                )
            kw["vce"] = "robust"
            label = "hetero"
        elif v not in ("iid",):
            raise MethodIncompatibility(
                f"feols with varying slopes supports vcov='iid', 'hetero' or "
                f"{{'CRV1': col}}; got {vcov!r}."
            )
    if cluster is not None:
        kw["cluster"] = cluster
        label = f"CRV1:{cluster}"
    translated, needs_constant = _translate_varying_slopes(fml)
    work = data
    if needs_constant:
        # fixest keeps (and reports) the intercept when only slopes are
        # absorbed; carry it as an explicit regressor.
        work = data.assign(__const__=1.0)
        lhs, rhs = translated.split("|", 1)
        dep, regs = lhs.split("~", 1)
        translated = f"{dep.strip()} ~ __const__ + {regs.strip()} |{rhs}"
    res = _hdfe_ols(
        translated,
        data=work,
        weights=weights,
        drop_singletons=(fixef_rm == "singleton"),
        tol=1e-12,
        **kw,
    )
    params = res.params.rename({"__const__": "Intercept"})
    ses = res.std_errors.rename({"__const__": "Intercept"})
    names = list(params.index)
    k = len(names)
    V = np.asarray(res.vcov, dtype=float)
    data_info: Dict[str, Any] = {
        "nobs": int(res.n_obs),
        "df_model": k,
        "df_resid": int(res.df_resid),
        "var_cov": V if V.shape == (k, k) else None,
        "var_names": names,
        "residuals": np.asarray(res.residuals),
    }
    n_cl = (res.cluster_info or {}).get("n_clusters")
    if cluster is not None and n_cl:
        data_info["df_inference"] = int(min(n_cl)) - 1
    model_info: Dict[str, Any] = {
        "model_type": "OLS (StatsPAI native HDFE)",
        "method": "High-Dimensional Fixed Effects"
        + (" (varying slopes)" if _has_varying_slopes(fml) else ""),
        "formula": fml,
        "absorbed_formula": translated,
        "vcov_type": label,
        "fixed_effects": _fe_part(fml),
        "backend": "statspai-native",
        "implementation": "native",
        "cluster": cluster,
    }
    if cluster is not None and n_cl:
        model_info["n_clusters"] = int(min(n_cl))
        _eff = (res.cluster_info or {}).get("n_clusters_effective")
        if _eff is not None:
            model_info["n_clusters_effective"] = float(_eff)
    diagnostics = {
        "R-squared": float(res.r2),
        "Adj. R-squared": float(res.r2_a),
        "R-squared (within)": float(res.r2_within),
        "Adj. R-squared (within)": float(res.r2_a_within),
    }
    return EconometricResults(
        params=params.rename(None),
        std_errors=ses.rename(None),
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def _reject_silent_varying_slopes(fml: str) -> None:
    """Fail loudly on varying-slope FE syntax that pyfixest silently ignores.

    pyfixest (as of 0.50.1) *parses* ``y ~ d | county + pref[year]`` without
    error but never absorbs the slope: the fit is bit-identical to
    ``y ~ d | county``. Stata's ``reghdfe absorb(county i.pref#c.year)``
    absorbs it, so the two disagree — silently, and by a wide margin.

    Returning a quietly-wrong coefficient is the worst possible outcome, so we
    refuse to run and point at the two paths that are actually correct.
    """
    fe = _fe_part(fml)
    if not fe:
        return

    slope = _VARYING_SLOPE_RE.search(fe)
    stata = _STATA_SLOPE_RE.search(fe)
    if slope is None and stata is None:
        return

    factor, var = (slope or stata).groups()  # type: ignore[union-attr]
    shown = (slope or stata).group(0)  # type: ignore[union-attr]
    raise MethodIncompatibility(
        f"feols() cannot absorb the varying slope {shown!r}: the pyfixest "
        f"backend accepts this syntax but silently drops the slope, returning "
        f"the same estimate as if you had omitted it entirely.\n"
        f"Two paths give the correct (Stata reghdfe-equivalent) answer:\n"
        f"  1. Estimate the slope instead of absorbing it — move it to the "
        f"right-hand side:\n"
        f"       sp.feols('... + i({factor}, {var}) | <other FE>', data=...)\n"
        f"  2. Absorb it with StatsPAI's own HDFE kernel:\n"
        f"       sp.hdfe_ols('... | <other FE> + i.{factor}#c.{var}', data=...)"
    )


_MULTI_REF_RE = re.compile(
    r"i\(\s*(?P<f>[^\W\d]\w*)\s*(?:,\s*(?P<v>[^\W\d]\w*)\s*)?,"
    r"\s*ref\s*=\s*(?:\[(?P<lst>[^\]]*)\]|c\((?P<rc>[^)]*)\))\s*\)"
)


def _parse_ref_levels(text: str, column: pd.Series) -> List[Any]:
    """Reference levels written in a formula, typed like the column."""
    out: List[Any] = []
    for tok in (t.strip().strip("'\"") for t in text.split(",") if t.strip()):
        match = [v for v in pd.unique(column.dropna()) if str(v) == tok]
        if not match:
            try:
                num = float(tok)
                match = [v for v in pd.unique(column.dropna()) if v == num]
            except ValueError:
                match = []
        if not match:
            raise MethodIncompatibility(
                f"i(..., ref=[...]): level {tok!r} is not a value of "
                f"'{column.name}'.",
            )
        out.append(match[0])
    return out


def _expand_multi_ref(
    fml: str, data: pd.DataFrame
) -> Tuple[str, pd.DataFrame, Dict[str, str]]:
    """``i(f, ref=[a, b])`` (fixest ``ref = c(a, b)``) for pyfixest.

    pyfixest takes one reference level. Omitting the dummies of levels
    ``a`` and ``b`` is the same model as merging ``b`` into ``a`` and using
    that merged level as the base, so the term is rewritten on a copy of the
    factor with ``b -> a`` and the coefficient names are mapped back.
    Returns the new formula, the (possibly augmented) data and the
    name mapping ``{pyfixest name: user-facing name}``.
    """
    renames: Dict[str, str] = {}
    if "ref" not in fml:
        return fml, data, renames
    work = data
    counter = 0

    def repl(m: "re.Match[str]") -> str:
        nonlocal work, counter
        f, v = m.group("f"), m.group("v")
        levels = _parse_ref_levels(m.group("lst") or m.group("rc") or "", data[f])
        if len(levels) == 1:  # ref=[a] is ref=a
            ref1 = repr(levels[0]) if isinstance(levels[0], str) else str(levels[0])
            return f"i({f}, {v}, ref={ref1})" if v else f"i({f}, ref={ref1})"
        counter += 1
        # No leading underscores: pyfixest drops ``__x`` terms silently.
        tmp = f"{f}_multiref{counter}"
        while tmp in data.columns:
            counter += 1
            tmp = f"{f}_multiref{counter}"
        if work is data:
            work = data.copy()
        base = levels[0]
        work[tmp] = data[f].where(~data[f].isin(levels[1:]), base)
        for lev in pd.unique(data[f].dropna()):
            if lev in levels:
                continue
            suffix = f":{v}" if v else ""
            renames[f"{tmp}::{lev}{suffix}"] = f"{f}::{lev}{suffix}"
        ref = repr(base) if isinstance(base, str) else str(base)
        return f"i({tmp}, {v}, ref={ref})" if v else f"i({tmp}, ref={ref})"

    new = _MULTI_REF_RE.sub(repl, fml)
    return new, work, renames


def _rename_terms(res: Any, renames: Dict[str, str]) -> Any:
    """Map coefficient names on a fitted result (see ``_expand_multi_ref``)."""
    if not renames:
        return res
    for attr in (
        "params",
        "std_errors",
        "tvalues",
        "pvalues",
        "conf_int_lower",
        "conf_int_upper",
    ):
        val = getattr(res, attr, None)
        if isinstance(val, pd.Series):
            setattr(res, attr, val.rename(index=lambda n: renames.get(str(n), n)))
    di = getattr(res, "data_info", None)
    if isinstance(di, dict) and isinstance(di.get("var_names"), list):
        di["var_names"] = [renames.get(str(n), n) for n in di["var_names"]]
    return res


def _note_cluster_sizes(result: Any, data: pd.DataFrame, vcov: Any) -> None:
    """Record the effective number of clusters of a one-way clustered fit.

    Warns, as ``sp.regress`` and ``sp.panel`` do, when many clusters are
    few in effect. The key is read from ``data`` as passed, so rows the
    fit dropped still count; for a diagnostic of cluster sizes that is
    close enough.
    """
    if not isinstance(vcov, dict) or len(vcov) != 1:
        return
    column = next(iter(vcov.values()))
    if not isinstance(column, str) or column not in getattr(data, "columns", ()):
        return
    from ..core._agent_summary import warn_if_clusters_unequal

    keys = data[column].dropna()
    if keys.empty:
        return
    info = dict(getattr(result, "model_info", None) or {})
    info["n_clusters_effective"] = warn_if_clusters_unequal(keys, column, stacklevel=4)
    # Few clusters ever treated: plain regressors only (a term such as
    # i(x) or a transformed variable is not a column of ``data``).
    names = [str(n) for n in getattr(result, "params", pd.Series(dtype=float)).index]
    plain = [n for n in names if n in data.columns]
    if plain:
        # The cluster key may itself be a regressor (clustering on a
        # discrete running variable, on years of schooling): select each
        # column once, or ``frame[column]`` comes back two-dimensional.
        frame = data[list(dict.fromkeys(plain + [column]))].dropna()
        try:
            X = frame[plain].to_numpy(dtype=float)
        except (TypeError, ValueError):
            X = None  # a non-numeric regressor column: nothing to scan
        if X is not None and len(frame):
            from ..core._agent_summary import warn_if_few_ever_treated

            few = warn_if_few_ever_treated(
                X, plain, frame[column].to_numpy(), column, stacklevel=4
            )
            if few:
                info["few_treated_clusters"] = few
    result.model_info = info


def _note_weights(result: Any, data: pd.DataFrame, vcov: Any, weights: Any) -> None:
    """Record the Kish effective sizes of a weighted fit, and warn.

    Same diagnostic as ``sp.panel`` and ``sp.hdfe_ols``. Weights and the
    cluster key are read from ``data`` on the rows where both are present.
    """
    if not isinstance(weights, str) or weights not in getattr(data, "columns", ()):
        return
    info = dict(getattr(result, "model_info", None) or {})
    label = str(info.get("vcov_type", "")).lower()
    column = None
    if isinstance(vcov, dict) and len(vcov) == 1:
        column = next(iter(vcov.values()))
        if not isinstance(column, str) or column not in data.columns:
            column = None
    frame = data[[weights] + ([column] if column else [])].dropna()
    if frame.empty:
        return
    if label == "iid":
        kind = "classical"
    elif label in ("hetero", "hc1", "hc2", "hc3"):
        kind = "robust" if label == "hetero" else label
    elif column is not None:
        kind = "cluster"
    else:
        kind = "other"
    from ..core._agent_summary import note_weight_diagnostics

    note_weight_diagnostics(
        info,
        frame[weights].to_numpy(dtype=float),
        kind,
        entry="sp.feols",
        robust_option="vcov='hetero' or vcov={'CRV1': <cluster>}",
        classical_reading="analytic weights (Stata [aw=])",
        cluster_keys=frame[column].to_numpy() if column else None,
        cluster=column,
        stacklevel=5,
    )
    result.model_info = info


def _leverage_ssc(vcov: Any, ssc: Any) -> Any:
    """No further factor on HC2 / HC3 unless ``ssc=`` asks for one.

    The leverage is the whole correction (R ``fixest`` and ``sandwich``, Stata
    ``vce(hc2 | hc3)``, ``sp.regress``); pyfixest multiplies by ``n / (n - K)``
    on top of it.
    """
    if ssc is None and isinstance(vcov, str) and vcov.upper() in ("HC2", "HC3"):
        return {"k_adj": False, "k_fixef": "nonnested", "G_adj": False, "G_df": "min"}
    return ssc


def _one_variance(vcov: Any, cluster: Optional[str], entry: str) -> Optional[str]:
    """``cluster=`` beside a ``vcov=`` that does not use it is an error.

    The fit took ``vcov=`` and dropped the clustering without a word, so a
    call that names a cluster printed unclustered standard errors. R fixest
    refuses the pair too. The menus that read ``cluster=`` (CR2 / CR3,
    jackknife, wild bootstrap) and a ``vcov=`` that names the same columns
    are not a conflict. Returns the ``cluster`` still to be read: ``None``
    when ``vcov`` says the same, so both spellings take one route.
    """
    if cluster is None or vcov is None:
        return cluster
    if isinstance(vcov, dict):
        named = {c.strip() for v in vcov.values() for c in str(v).split("+")}
        if named == {c.strip() for c in str(cluster).split("+")}:
            return None
    elif not isinstance(vcov, str):
        return cluster
    elif vcov.lower() not in (
        {"iid", "hetero", "robust", "hc0", "hc1", "hc2", "hc3", "twoway"}
        | {"dk", "nw", "conley"}
    ):
        return cluster
    raise MethodIncompatibility(
        f"{entry}: vcov={vcov!r} and cluster={cluster!r} were both given and ask "
        "for different variances.",
        recovery_hint=f"Pass cluster={cluster!r} alone for cluster-robust standard "
        f"errors, or vcov={vcov!r} alone.",
        diagnostics={"vcov": vcov, "cluster": cluster},
    )


def _require_hac_ids(
    vcov: Any, kwargs: Dict[str, Any], data: Any, entry: str, delegated: bool = True
) -> None:
    """Driscoll-Kraay / Newey-West need the panel's time (and unit) ids.

    pyfixest reads them from ``vcov_kwargs``; without them it failed with
    ``KeyError: None`` (``sp.vcov(fit, 'DK')`` reached that). The unit is
    optional where the variance does not use it and StatsPAI computes it:
    Driscoll-Kraay in ``sp.feols`` (``delegated=False``).
    """
    if not isinstance(vcov, str) or vcov.upper() not in ("DK", "NW"):
        return
    kind = vcov.upper()
    vk = kwargs.get("vcov_kwargs") or {}
    unit_needed = kind == "DK" and delegated
    need = ["time_id", "lag"] + (["panel_id"] if unit_needed else [])
    missing = [k for k in need if vk.get(k) is None]
    example = "vcov_kwargs={'time_id': 'year', 'panel_id': 'firm', 'lag': 2}"
    label = "Driscoll-Kraay" if kind == "DK" else "Newey-West"
    if missing:
        raise MethodIncompatibility(
            f"{entry}: vcov={vcov!r} ({label}) needs {missing} in vcov_kwargs: "
            "the time variable, the unit variable (panel HAC) and the number "
            "of lags.",
            recovery_hint=f"sp.{entry}(..., vcov={kind!r}, {example}); after a "
            "fit, refit with these arguments (sp.vcov cannot add them).",
            diagnostics={"vcov": vcov, "missing": missing},
        )
    if isinstance(data, pd.DataFrame):
        absent = {
            k: vk[k]
            for k in ("time_id", "panel_id")
            if vk.get(k) is not None and vk[k] not in data.columns
        }
        if absent:
            raise ColumnNotFound.from_missing(absent, list(data.columns))


def _check_pyfixest() -> Any:
    """Import pyfixest or raise a structured ``MissingDependencyError``.

    The error is an ``ImportError`` (back-compatible) and a
    ``StatsPAIError`` whose diagnostics carry the install command.
    """
    from .._optional_deps import require_optional

    return require_optional(
        "pyfixest",
        extra="fixest",
        purpose="high-dimensional fixed effects estimation",
    )


def _prefer_compiled_demeaner(pf_fn: Any, pf_kwargs: Dict[str, Any]) -> None:
    """Ask pyfixest for its compiled demeaner unless the caller chose one.

    pyfixest's default is the numba alternating-projection demeaner, which
    converges slowly with many sparse fixed-effect levels: on 400,000 rows
    with 100,000 firm effects it took 41 s where ``demeaner_backend='rust'``
    took 0.2 s, with the same coefficients and standard errors (both stop
    at ``fixef_tol``). pyfixest 0.60 made the compiled demeaner its default
    and turned ``demeaner_backend`` into a deprecated legacy argument that
    may not be combined with its typed ``demeaner=``, so nothing is added
    when the function takes ``demeaner``. Releases without the option or
    without the compiled core keep their default.
    """
    if "demeaner_backend" in pf_kwargs or "demeaner" in pf_kwargs:
        return
    params = inspect.signature(pf_fn).parameters
    if "demeaner" in params or "demeaner_backend" not in params:
        return
    if importlib.util.find_spec("pyfixest.core._core_impl") is None:
        return
    pf_kwargs["demeaner_backend"] = "rust"


def _know_formula_functions(pf_fn: Any, pf_kwargs: Dict[str, Any]) -> None:
    """Let a formula call ``sqrt``, ``log1p`` and ``expm1`` without ``np.``.

    ``sp.regress("y ~ sqrt(x)")`` reads them; formulaic knows ``log`` and ``exp``
    only, and stopped at the others.
    """
    if "context" in pf_kwargs or "context" not in inspect.signature(pf_fn).parameters:
        return
    from ._formula_calls import FORMULA_FUNCTIONS

    pf_kwargs["context"] = {f: FORMULA_FUNCTIONS[f] for f in _NOT_IN_FORMULAIC}


_NOT_IN_FORMULAIC = ("sqrt", "log1p", "expm1")


def _refuse_bad_weights(data: pd.DataFrame, weights: Any, entry: str) -> None:
    """Refuse negative weights and weights that are never positive.

    StatsPAI's engine leaves these to pyfixest, whose answer to weights that
    are all zero changed twice: an error about the outcome, then one of its
    own classes.
    """
    if isinstance(weights, str) and weights in data.columns:
        from .._input_validation import refuse_weights

        values = np.asarray(data[weights], dtype=float)
        refuse_weights(values, f"weights {weights!r}", entry)


def _check_glm_weights(pf_fn: Any, weights: Any) -> None:
    """Can the installed pyfixest fit a weighted GLM?

    ``pyfixest.feglm`` has no ``weights`` up to 0.60, the newest version for
    Python 3.10.
    """
    if weights is not None and "weights" not in inspect.signature(pf_fn).parameters:
        raise MethodIncompatibility(
            "sp.feglm: the installed pyfixest cannot fit a weighted GLM, and "
            "this call needs it.",
            recovery_hint="backend='native' says which part of the call "
            "StatsPAI's engine does not take; or install a newer pyfixest "
            "(Python 3.11 or later).",
        )


def _fit_glm_to_the_end(pf_fn: Any, pf_kwargs: Dict[str, Any]) -> Any:
    """Fit a pyfixest GLM one step past ``iwls_tol``.

    pyfixest stops on the relative change of the deviance, which is
    quadratic in the error of the coefficients, and forms the covariance
    with the weights of the last iterate but one. At ``iwls_tol=1e-8`` the
    coefficients were right to 1e-8 and the standard errors only to 1e-5
    (7e-5 for a two-way clustered Poisson fit of 800 rows). The tolerance is
    therefore tightened by 1e-4, down to 1e-12, which costs one iteration;
    a fit that cannot meet it is repeated at the tolerance asked for. With
    nearly collinear regressors the last steps change the deviance by less
    than its rounding error, which pyfixest reports as a failed step-halving.
    """
    asked = float(pf_kwargs.get("iwls_tol", 1e-8))
    tight = min(asked, max(asked * 1e-4, 1e-12))
    if tight < asked:
        try:
            return pf_fn(**{**pf_kwargs, "iwls_tol": tight})
        except Exception as exc:
            if type(exc).__name__ != "NonConvergenceError" and (
                "Step-halving failed" not in str(exc)
            ):
                raise
    return pf_fn(**pf_kwargs)


_FIRST_STAGE_PATCH_LOCK = threading.RLock()


@contextlib.contextmanager
def _first_stage_demeaner(fml: str, pf_kwargs: Dict[str, Any]) -> Iterator[None]:
    """Fit an IV model's first stage with the model's own demeaner.

    pyfixest's ``Feiv.first_stage`` refits the first stage through
    ``pyfixest.estimation.feols`` without passing ``demeaner_backend`` on,
    so it ran the numba demeaner (and the numba count of fixed effects
    nested in the clusters) while the model ran the compiled one. With
    1,000,000 rows, two fixed effects and clustering on one of them that
    first stage took 17 s, 10 s of it compiling numba code, where the model
    took under a second; the first-stage coefficients and F statistic agree
    to 1e-14 between the two demeaners. The function is swapped for the
    duration of the fit only, under a lock so that concurrent fits do not
    restore each other's copy.
    """
    backend = pf_kwargs.get("demeaner_backend")
    if backend is None or "|" not in fml or "~" not in fml.split("|", 1)[1]:
        yield
        return
    try:
        module = importlib.import_module("pyfixest.estimation")
    except ImportError:
        yield
        return
    with _FIRST_STAGE_PATCH_LOCK:
        original = getattr(module, "feols", None)
        if original is None or "demeaner" in inspect.signature(original).parameters:
            # pyfixest 0.60+ hands the first stage the model's resolved
            # ``demeaner=``; adding the legacy argument would be refused.
            yield
            return
        setattr(module, "feols", functools.partial(original, demeaner_backend=backend))
        try:
            yield
        finally:
            setattr(module, "feols", original)


_FE_TERM = re.compile(r"__fixed_effect__\((.+?)\)$")


def _written_order_encoder(original: Any) -> Any:
    """Wrap pyfixest's ``_encode_fixed_effects`` to keep the written order.

    pyfixest builds the fixed-effect formula from ``set(fixed_effects.split
    ("+"))``, so the order in which the alternating projections sweep the
    effects follows Python's string hashing and changes from one process to
    the next (``PYTHONHASHSEED``). The projections stop at ``fixef_tol``, so
    the residuals, and with them every standard error, then differed between
    runs of the same call: by 4e-9 relative for a one-way clustered SE on
    20,000 rows with two effects, and up to 1.7e-6 for two-way clustering.
    The wrapper sorts the terms back into the order the formula writes
    them; output it does not recognise is passed through unchanged.
    """

    @functools.wraps(original)
    def encode(fixed_effects: str, data: pd.DataFrame) -> str:
        out = str(original(fixed_effects=fixed_effects, data=data))
        written = [
            t.replace("^", "_")
            for t in dict.fromkeys(re.split(r"\s*\+\s*", fixed_effects.strip()))
        ]
        if not out.endswith(" - 1"):
            return out
        terms = out[: -len(" - 1")].split(" + ")
        names = [m.group(1) if (m := _FE_TERM.match(t)) else None for t in terms]
        if None in names or sorted(names) != sorted(written):  # type: ignore[type-var]
            return out
        by_name = dict(zip(names, terms))
        return " + ".join(by_name[w] for w in written) + " - 1"

    return encode


@contextlib.contextmanager
def _written_fe_order() -> Iterator[None]:
    """Run a pyfixest fit with its fixed effects in the written order."""
    try:
        module = importlib.import_module("pyfixest.estimation.formula.model_matrix")
    except ImportError:
        yield
        return
    with _FIRST_STAGE_PATCH_LOCK:
        original = getattr(module, "_encode_fixed_effects", None)
        if original is None:
            yield
            return
        setattr(module, "_encode_fixed_effects", _written_order_encoder(original))
        try:
            yield
        finally:
            setattr(module, "_encode_fixed_effects", original)


# --------------------------------------------------------------------------- #
#  feols — OLS / IV with high-dimensional fixed effects
# --------------------------------------------------------------------------- #


def _feols_wild(
    fml: str,
    data: pd.DataFrame,
    cluster: str,
    *,
    reps: int,
    weight_type: str,
    seed: Optional[int],
    weights: Optional[str],
    ssc: Optional[Any],
    fixef_rm: str,
    collin_tol: float,
    lean: bool,
    extra: Dict[str, Any],
) -> EconometricResults:
    """Native ``feols(..., vce="wild")`` — Stata ``boottest``-style inference.

    Fits the model once with cluster-robust (CRV1) SEs — which also stores the
    within-transformed design on the result (see ``fixest/adapter.py``) — then
    runs the WCR wild cluster bootstrap (Cameron-Gelbach-Miller 2008) on that
    partialled-out design for every non-absorbed coefficient.  Point estimates
    are the feols estimates; p-values and confidence intervals come from the
    bootstrap.  This is the verified within wild bootstrap (byte-identical to
    ``sp.regress`` on FE-demeaned data), promoted from the standalone
    ``sp.wild_cluster_boot`` to a first-class ``vce=`` option.
    """
    base = feols(
        fml,
        data,
        vcov={"CRV1": cluster},
        weights=weights,
        ssc=ssc,
        fixef_rm=fixef_rm,
        collin_tol=collin_tol,
        lean=lean,
        **extra,
    )
    if isinstance(base, list):
        raise MethodIncompatibility(
            "feols(vce='wild') does not support multiple-estimation formulas "
            "(csw/sw/csw0). Fit each model separately."
        )

    from ..inference.jackknife import wild_cluster_boot

    se = base.std_errors.copy()
    pvals = pd.Series(np.nan, index=base.params.index, dtype=float)
    ci_lo = pd.Series(np.nan, index=base.params.index, dtype=float)
    ci_hi = pd.Series(np.nan, index=base.params.index, dtype=float)
    iv = (base.data_info or {}).get("iv")
    targets = list(base.params.index)
    if iv is not None:
        # 2SLS: the WRE bootstrap of the endogenous coefficients (as
        # sp.ivreg(vce='wild')); the exogenous ones keep their CRV1
        # inference. (Before, least squares on the structural design was
        # bootstrapped and reported as the IV fit's.)
        targets = list(iv["endog_names"])
        pvals = pd.Series(
            np.asarray(base.pvalues, dtype=float), index=base.params.index
        )
        from .._deferred import stats as _st

        dfi = base.data_info.get("df_inference") or base.data_info.get("df_resid")
        crit = float(_st.t.ppf(0.975, dfi) if dfi else _st.norm.ppf(0.975))
        ci_lo = base.params - crit * base.std_errors
        ci_hi = base.params + crit * base.std_errors
    boot_extra: Dict[str, Any] = {} if iv is not None else {"confidence_set": True}
    for var in targets:
        out = wild_cluster_boot(
            base,
            data,
            cluster=cluster,
            variable=str(var),
            n_boot=reps,
            weight_type=weight_type,
            seed=seed,
            **boot_extra,
        )
        pvals[var] = out["p_boot"]
        # Least squares: the set of null values the bootstrap test does
        # not reject (what Stata boottest prints), so the interval agrees
        # with the p-value beside it. 2SLS: the WRE routine's own set.
        ci_lo[var], ci_hi[var] = out.get("ci_inverted", out["ci_boot"])
        if iv is None and ssc is None:
            se[var] = out["se_cluster"]
        # IV: the fit's CRV1 standard error stands (the bootstrap's own
        # studentisation does not charge the absorbed effects), and so does
        # the one an explicit ssc= asked for

    base.std_errors = se
    base.pvalues = pvals
    base.conf_int_lower = ci_lo
    base.conf_int_upper = ci_hi
    base.data_info = dict(
        base.data_info or {},
        stored_ci={
            "alpha": 0.05,
            "method": (
                "wild cluster bootstrap confidence sets (null values the "
                "test does not reject, as Stata boottest)"
                if iv is None
                else "WRE wild cluster bootstrap confidence sets"
            ),
            **({} if iv is None else {"coefficients": [str(v) for v in targets]}),
        },
    )
    base.model_info = dict(base.model_info)
    base.model_info["vcov_type"] = (
        f"wild cluster bootstrap (Cameron-Gelbach-Miller 2008, {reps} reps, "
        f"{weight_type})"
        if iv is None
        else "WRE wild cluster bootstrap (Davidson-MacKinnon 2010, "
        f"{reps} reps, {weight_type}; endogenous coefficients)"
    )
    if iv is not None:
        base.model_info["wild_endogenous"] = targets
    base.model_info["n_boot"] = reps
    base.model_info["cluster"] = cluster
    return base


def _absorbed_terms(
    fml: str, data: pd.DataFrame, weights: Optional[str]
) -> Optional[Tuple[List[Any], Any]]:
    """``(terms, root_w)`` of the fixed effects in ``fml`` for the CR2 / CR3
    adjustment (the design feols stores is scaled by ``root_w``)."""
    if not _fe_part(fml).strip():
        return None
    from ..inference._absorbed_hat import terms_of_formula

    terms = terms_of_formula(_fe_part(fml), data)
    root_w = None if weights is None else np.sqrt(data[weights].to_numpy(float))
    return terms, root_w


def _feols_bias_reduced(
    fml: str,
    data: pd.DataFrame,
    kind: str,
    *,
    cluster: Optional[str],
    conley_lat: Optional[str],
    conley_lon: Optional[str],
    conley_cutoff: Optional[float],
    weights: Optional[str],
    ssc: Optional[Any],
    fixef_rm: str,
    collin_tol: float,
    lean: bool,
    extra: Dict[str, Any],
) -> EconometricResults:
    """CR2/CR3/jackknife (Pustejovsky-Tipton) or Conley spatial HAC on feols.

    Fits the FE model once (populating the stored within design), then applies
    the requested bias-reduced / spatial estimator to the partialled-out design.
    CR2/CR3 equal the regression on the fixed-effect dummies (R clubSandwich,
    Stata ``vce(hc2 clustvar)``); Conley matches Stata acreg on the FE-demeaned
    data.
    """
    from .._deferred import stats as _stats
    from ..inference.jackknife import conley_vcov_ols, cr_vcov_ols

    if any("~" in part for part in str(fml).split("|")[1:]):
        # the stored design is not the least-squares design of a 2SLS fit
        raise MethodIncompatibility(
            f"feols(vce={kind!r}) is defined for least squares, not for the "
            "instrumental-variable part of this formula.",
            recovery_hint=f"Use sp.ivreg(..., vce={kind!r}), with absorb= for "
            "the fixed effects.",
            diagnostics={"formula": str(fml), "vce": kind},
            alternative_functions=["sp.ivreg"],
        )
    if kind == "conley":
        if conley_lat is None or conley_lon is None or conley_cutoff is None:
            raise MethodIncompatibility(
                "feols(vce='conley') requires conley_lat=, conley_lon=, and "
                "conley_cutoff= (planar distance cutoff in km)."
            )
        _require_frame_columns(
            data,
            [],
            {"conley_lat": conley_lat, "conley_lon": conley_lon},
            "feols(vce='conley')",
        )
        base = feols(
            fml,
            data,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            collin_tol=collin_tol,
            lean=lean,
            **extra,
        )
    else:
        if cluster is None:
            raise MethodIncompatibility(
                f"feols(vce={kind!r}) requires cluster=... (a cluster-robust "
                "small-sample correction)."
            )
        _require_frame_columns(data, [], {"cluster": cluster}, f"feols(vce={kind!r})")
        base = feols(
            fml,
            data,
            vcov={"CRV1": cluster},
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            collin_tol=collin_tol,
            lean=lean,
            **extra,
        )
    if isinstance(base, list):
        raise MethodIncompatibility(
            f"feols(vce={kind!r}) does not support multiple-estimation formulas."
        )

    if kind == "conley":
        se = conley_vcov_ols(base, data, conley_lat, conley_lon, conley_cutoff)
        label = f"Conley spatial HAC (acreg planar, {conley_cutoff} km)"
    else:
        power = 0.5 if kind == "cr2" else 1.0
        cl_codes = pd.Categorical(data[cluster]).codes
        # small_sample=False is clubSandwich's convention
        se = cr_vcov_ols(
            base,
            cl_codes,
            power=power,
            small_sample=False,
            absorbed=_absorbed_terms(fml, data, weights),
        )
        label = {
            "cr2": "CR2 cluster-robust (clubSandwich, Pustejovsky-Tipton 2018)",
            "cr3": "CR3 cluster-robust (clubSandwich jackknife-type)",
            "jackknife": "CR3 cluster-robust (clubSandwich jackknife-type)",
        }[kind]

    base.std_errors = se
    if kind == "conley":
        z = base.params / se
        base.tvalues = z
        base.pvalues = pd.Series(2 * _stats.norm.sf(np.abs(z)), index=base.params.index)
        crit = _stats.norm.ppf(0.975)
        base.conf_int_lower = base.params - crit * se
        base.conf_int_upper = base.params + crit * se
    else:
        # t(G - 1), as for the one-way cluster variance and as Stata's
        # vce(hc2 clustvar); the normal was used through 1.36.0.
        from ..inference.jackknife import set_cluster_t_inference

        set_cluster_t_inference(base, se, len(np.unique(cl_codes)))
    base.model_info = dict(base.model_info)
    base.model_info["vcov_type"] = label
    if cluster is not None:
        base.model_info["cluster"] = cluster
    return base


#: vcov sentinels selecting the GLM bias-reduced cluster menu (CR2/CR3/jackknife).
_GLM_BR_VCOV = frozenset({"cr2", "cr3", "jackknife"})


def _sm_glm_family(family_str: Optional[str]) -> Any:
    """Map a pyfixest family string to a statsmodels GLM family instance."""
    from statsmodels.api import families as _fam

    f = (family_str or "poisson").lower()
    if f == "poisson":
        return _fam.Poisson()
    if f in ("logit", "binomial"):
        return _fam.Binomial()
    if f == "probit":
        return _fam.Binomial(link=_fam.links.Probit())
    if f == "gaussian":
        return _fam.Gaussian()
    raise MethodIncompatibility(
        f"vce='CR2'/'CR3' not supported for family={family_str!r}; "
        "supported: poisson, logit, probit, gaussian.",
        recovery_hint="Use cluster= (CRV1) or vce='wild' instead.",
    )


def _feglm_bias_reduced(
    fml: str,
    data: pd.DataFrame,
    kind: str,
    *,
    family_str: Optional[str],
    cluster: Optional[str],
    is_pois: bool,
    ssc: Optional[Any],
    fixef_rm: str,
    collin_tol: float,
    extra: Dict[str, Any],
) -> EconometricResults:
    """CR2/CR3 (Pustejovsky-Tipton) cluster-robust SEs for fepois / feglm.

    Reproduces R ``clubSandwich::vcovCR(glm, type="CR2"/"CR3")`` to machine
    precision by fitting the GLM with the fixed effects as **dummies** and
    applying the IRLS-weighted bias-reduced adjustment (see
    :func:`statspai.inference.jackknife.glm_cr_vcov`). Unlike OLS, the
    weighted-projection FWL equivalence does *not* carry the CR2 leverage
    through fixed-effect absorption, so the dummy design is required to match
    the reference — feasible for modest FE dimensionality only.
    """
    from .._deferred import stats as _stats
    from ..inference.jackknife import glm_cr_vcov

    who = "fepois" if is_pois else "feglm"
    if cluster is None:
        raise MethodIncompatibility(
            f"{who}(vce={kind!r}) requires cluster=... (a cluster-robust "
            "small-sample correction).",
            recovery_hint="Pass cluster='firm' (or another id column).",
        )
    _require_frame_columns(data, [], {"cluster": cluster}, f"{who}(vce={kind!r})")

    # Canonical estimate + full result object from the native estimator.
    if is_pois:
        base = fepois(
            fml,
            data,
            vcov={"CRV1": cluster},
            ssc=ssc,
            fixef_rm=fixef_rm,
            collin_tol=collin_tol,
            **extra,
        )
    else:
        base = feglm(fml, data, family=family_str, vcov={"CRV1": cluster}, **extra)
    if isinstance(base, list):
        raise MethodIncompatibility(
            f"{who}(vce={kind!r}) does not support multiple-estimation formulas."
        )

    # Parse the formula into outcome / regressors / fixed effects.
    lhs, rhs = fml.split("~", 1)
    y_var = lhs.strip()
    fe_vars: List[str] = []
    if "|" in rhs:
        cov_part, fe_part = rhs.split("|", 1)
        fe_vars = [t.strip() for t in fe_part.replace("+", " ").split() if t.strip()]
    else:
        cov_part = rhs
    cov_vars = [
        t.strip() for t in cov_part.split("+") if t.strip() and t.strip() != "1"
    ]

    need = [y_var] + cov_vars + fe_vars + [cluster]
    _require_frame_columns(
        data, [y_var] + cov_vars + fe_vars, {"cluster": cluster}, f"{who}(vce={kind!r})"
    )
    work = data.loc[:, need].dropna().reset_index(drop=True)

    base_n = int(base.data_info.get("nobs", len(work)))
    if base_n != len(work):
        raise MethodIncompatibility(
            f"{who}(vce={kind!r}): the fitted sample ({base_n} obs) differs from "
            f"the complete-case design ({len(work)} obs) — singleton / separation "
            "dropping breaks the CR2/CR3 dummy-design alignment.",
            recovery_hint="Use cluster= (CRV1) or vce='wild' for this model.",
        )

    # Align result coefficients to design columns by name (simple regressors
    # only; the constant is named "Intercept" by pyfixest in the no-FE case).
    colmap = {nm: i for i, nm in enumerate(cov_vars)}
    colmap["Intercept"] = len(cov_vars)
    try:
        cov_pos = [colmap[str(nm)] for nm in base.params.index]
    except KeyError:
        raise MethodIncompatibility(
            f"{who}(vce={kind!r}) supports simple additive regressors only; "
            "factor() / interaction terms are not yet handled.",
            recovery_hint="Use cluster= (CRV1) or vce='wild' for this model.",
        )

    y = work[y_var].to_numpy(dtype=float)
    Xc = work[cov_vars].to_numpy(dtype=float)
    blocks: List[np.ndarray] = [Xc, np.ones((len(work), 1))]
    for fe in fe_vars:
        d = pd.get_dummies(work[fe], prefix=fe, drop_first=True).astype(float).values
        if d.shape[1]:
            blocks.append(d)
    X = np.column_stack(blocks)

    # Full-dummy CR2/CR3 costs O(p^3) in the bread (p = regressors + FE dummies)
    # plus O(n_g^3) per cluster; guard against high-dimensional FE.
    if X.shape[1] >= len(work) or X.shape[1] > 1000:
        raise MethodIncompatibility(
            f"{who}(vce={kind!r}): the fixed-effects dummy design has "
            f"{X.shape[1]} columns — too many for the full-dummy CR2/CR3 "
            "(which cannot absorb the FE without losing the leverage the "
            "reference needs).",
            recovery_hint="Use cluster= (CRV1) or vce='wild' for "
            "high-dimensional fixed effects.",
        )

    fam = _sm_glm_family("poisson" if is_pois else family_str)
    codes = pd.factorize(work[cluster])[0]
    power = 0.5 if kind == "cr2" else 1.0
    se_full = glm_cr_vcov(X, y, fam, codes, power=power)
    se = pd.Series(
        [float(se_full[cov_pos[i]]) for i in range(len(cov_pos))],
        index=list(base.params.index),
    )

    z = base.params / se
    base.std_errors = se
    base.tvalues = z
    base.pvalues = pd.Series(2 * _stats.norm.sf(np.abs(z)), index=base.params.index)
    crit = _stats.norm.ppf(0.975)
    base.conf_int_lower = base.params - crit * se
    base.conf_int_upper = base.params + crit * se
    base.model_info = dict(base.model_info)
    base.model_info["vcov_type"] = {
        "cr2": "CR2 cluster-robust (clubSandwich glm, Pustejovsky-Tipton 2018)",
        "cr3": "CR3 cluster-robust (clubSandwich glm jackknife-type)",
        "jackknife": "CR3 cluster-robust (clubSandwich glm jackknife-type)",
    }[kind]
    base.model_info["cluster"] = cluster
    return base


def _feglm_wild(
    fml: str,
    data: pd.DataFrame,
    *,
    family_str: Optional[str],
    cluster: Optional[str],
    is_pois: bool,
    n_boot: int,
    weight_type: str,
    seed: Optional[int],
    ssc: Optional[Any],
    fixef_rm: str,
    collin_tol: float,
    extra: Dict[str, Any],
) -> EconometricResults:
    """Score wild cluster bootstrap p-values for fepois / feglm.

    Runs the restricted (null-imposed) score wild cluster bootstrap of
    Kline-Santos (2012) — the method Stata ``boottest`` uses after ``poisson`` /
    ``logit`` — on the fixed-effects-as-dummies design with ``boottest``'s
    exact studentization (cluster-share-centered CRVE denominator + strict
    exceedance counting; see
    :func:`statspai.inference.jackknife.glm_score_wild_boot`). In the
    enumerated regime (``2^G <= wild_reps``) the p-values are **bit-exact**
    matches to Stata ``boottest`` (verified for Poisson and logit). Point
    estimates and SE/CI stay the cluster-robust (CRV1) values; only the
    p-values are replaced by the wild-bootstrap p-values.
    """
    from ..inference.jackknife import glm_score_wild_boot

    who = "fepois" if is_pois else "feglm"
    if cluster is None:
        raise MethodIncompatibility(
            f"{who}(vce='wild') requires cluster=... — the wild *cluster* "
            "bootstrap resamples cluster scores.",
            recovery_hint="Pass cluster='firm' (or another id column).",
        )
    _require_frame_columns(data, [], {"cluster": cluster}, f"{who}(vce='wild')")

    if is_pois:
        base = fepois(
            fml,
            data,
            vcov={"CRV1": cluster},
            ssc=ssc,
            fixef_rm=fixef_rm,
            collin_tol=collin_tol,
            **extra,
        )
    else:
        base = feglm(fml, data, family=family_str, vcov={"CRV1": cluster}, **extra)
    if isinstance(base, list):
        raise MethodIncompatibility(
            f"{who}(vce='wild') does not support multiple-estimation formulas."
        )

    lhs, rhs = fml.split("~", 1)
    y_var = lhs.strip()
    fe_vars: List[str] = []
    if "|" in rhs:
        cov_part, fe_part = rhs.split("|", 1)
        fe_vars = [t.strip() for t in fe_part.replace("+", " ").split() if t.strip()]
    else:
        cov_part = rhs
    cov_vars = [
        t.strip() for t in cov_part.split("+") if t.strip() and t.strip() != "1"
    ]

    need = [y_var] + cov_vars + fe_vars + [cluster]
    _require_frame_columns(
        data, [y_var] + cov_vars + fe_vars, {"cluster": cluster}, f"{who}(vce='wild')"
    )
    work = data.loc[:, need].dropna().reset_index(drop=True)
    if int(base.data_info.get("nobs", len(work))) != len(work):
        raise MethodIncompatibility(
            f"{who}(vce='wild'): the fitted sample differs from the complete-case "
            "design (singleton / separation dropping) — cannot align the wild "
            "bootstrap design.",
            recovery_hint="Use cluster= (CRV1) for this model.",
        )
    # The constant, a coefficient when nothing is absorbed, follows them.
    column = {nm: i for i, nm in enumerate(cov_vars)}
    column["Intercept"] = len(cov_vars)
    if any(str(nm) not in column for nm in base.params.index):
        raise MethodIncompatibility(
            f"{who}(vce='wild') supports simple additive regressors only; "
            "factor() / interaction terms are not yet handled.",
            recovery_hint="Use cluster= (CRV1) for this model.",
        )

    y = work[y_var].to_numpy(dtype=float)
    Xc = work[cov_vars].to_numpy(dtype=float)
    blocks: List[np.ndarray] = [Xc, np.ones((len(work), 1))]
    for fe in fe_vars:
        d = pd.get_dummies(work[fe], prefix=fe, drop_first=True).astype(float).values
        if d.shape[1]:
            blocks.append(d)
    X = np.column_stack(blocks)
    if X.shape[1] >= len(work) or X.shape[1] > 1000:
        raise MethodIncompatibility(
            f"{who}(vce='wild'): the fixed-effects dummy design has "
            f"{X.shape[1]} columns — too many for the dummy-design score "
            "bootstrap (which refits the GLM per coefficient).",
            recovery_hint="Use cluster= (CRV1) for high-dimensional fixed effects.",
        )

    fam = _sm_glm_family("poisson" if is_pois else family_str)
    codes = pd.factorize(work[cluster])[0]
    pvals = {}
    for nm in base.params.index:
        out = glm_score_wild_boot(
            X,
            y,
            fam,
            codes,
            test_idx=column[str(nm)],
            n_boot=n_boot,
            weight_type=weight_type,
            seed=seed,
        )
        pvals[nm] = out["p_boot"]

    base.pvalues = pd.Series(
        [pvals[nm] for nm in base.params.index], index=base.params.index
    )
    base.model_info = dict(base.model_info)
    base.model_info["vcov_type"] = (
        f"score wild cluster bootstrap (Kline-Santos 2012, {weight_type}); "
        "point estimates + SE/CI are cluster-robust CRV1"
    )
    base.model_info["cluster"] = cluster
    base.model_info["n_boot"] = n_boot
    return base


def _feglm_conley(
    fml: str,
    data: pd.DataFrame,
    *,
    family_str: Optional[str],
    is_pois: bool,
    conley_lat: Optional[str],
    conley_lon: Optional[str],
    conley_cutoff: Optional[float],
    ssc: Optional[Any],
    fixef_rm: str,
    collin_tol: float,
    extra: Dict[str, Any],
) -> EconometricResults:
    """Conley spatial-HAC SEs for fepois / feglm (conleyreg convention).

    Score sandwich on the FE-as-dummies design with R ``conleyreg``'s
    spherical (haversine, R=6371.01 km) uniform kernel — the reference
    implementation for GLM Conley (Stata ``acreg`` supports OLS/2SLS only).
    Matches ``conleyreg::conleyreg(model="poisson"/"logit",
    kernel="uniform", dist_comp="spherical")`` to ~1e-7. Guarded against
    high-dimensional FE like the CR2/CR3 path.
    """
    from .._deferred import stats as _stats
    from ..inference.jackknife import glm_conley_vcov

    who = "fepois" if is_pois else "feglm"
    if conley_lat is None or conley_lon is None or conley_cutoff is None:
        raise MethodIncompatibility(
            f"{who}(vce='conley') requires conley_lat=, conley_lon= and "
            "conley_cutoff= (km).",
            recovery_hint="Pass the coordinate columns and distance cutoff.",
        )
    _require_frame_columns(
        data,
        [],
        {"conley_lat": conley_lat, "conley_lon": conley_lon},
        f"{who}(vce='conley')",
    )

    if is_pois:
        base = fepois(
            fml, data, ssc=ssc, fixef_rm=fixef_rm, collin_tol=collin_tol, **extra
        )
    else:
        base = feglm(fml, data, family=family_str, **extra)
    if isinstance(base, list):
        raise MethodIncompatibility(
            f"{who}(vce='conley') does not support multiple-estimation formulas."
        )

    lhs, rhs = fml.split("~", 1)
    y_var = lhs.strip()
    fe_vars: List[str] = []
    if "|" in rhs:
        cov_part, fe_part = rhs.split("|", 1)
        fe_vars = [t.strip() for t in fe_part.replace("+", " ").split() if t.strip()]
    else:
        cov_part = rhs
    cov_vars = [
        t.strip() for t in cov_part.split("+") if t.strip() and t.strip() != "1"
    ]

    need = [y_var] + cov_vars + fe_vars + [conley_lat, conley_lon]
    _require_frame_columns(
        data,
        [y_var] + cov_vars + fe_vars,
        {"conley_lat": conley_lat, "conley_lon": conley_lon},
        f"{who}(vce='conley')",
    )
    work = data.loc[:, need].dropna().reset_index(drop=True)
    if int(base.data_info.get("nobs", len(work))) != len(work):
        raise MethodIncompatibility(
            f"{who}(vce='conley'): the fitted sample differs from the "
            "complete-case design — cannot align coordinates.",
            recovery_hint="Use cluster= (CRV1) for this model.",
        )
    # column map: covariates first, then the constant (pyfixest names it
    # "Intercept" in the no-FE case)
    colmap = {nm: i for i, nm in enumerate(cov_vars)}
    colmap["Intercept"] = len(cov_vars)
    try:
        cov_pos = [colmap[str(nm)] for nm in base.params.index]
    except KeyError:
        raise MethodIncompatibility(
            f"{who}(vce='conley') supports simple additive regressors only.",
            recovery_hint="Use cluster= (CRV1) for this model.",
        )

    y = work[y_var].to_numpy(dtype=float)
    Xc = work[cov_vars].to_numpy(dtype=float)
    blocks: List[np.ndarray] = [Xc, np.ones((len(work), 1))]
    for fe in fe_vars:
        d = pd.get_dummies(work[fe], prefix=fe, drop_first=True).astype(float).values
        if d.shape[1]:
            blocks.append(d)
    X = np.column_stack(blocks)
    if X.shape[1] >= len(work) or X.shape[1] > 1000:
        raise MethodIncompatibility(
            f"{who}(vce='conley'): the fixed-effects dummy design has "
            f"{X.shape[1]} columns — too many for the reference-matching "
            "spatial HAC (conleyreg's construction is dummy-based).",
            recovery_hint="Use cluster= (CRV1) for high-dimensional " "fixed effects.",
        )

    fam = _sm_glm_family("poisson" if is_pois else family_str)
    se_full = glm_conley_vcov(
        X,
        y,
        fam,
        work[conley_lat].to_numpy(dtype=float),
        work[conley_lon].to_numpy(dtype=float),
        float(conley_cutoff),
    )
    se = pd.Series(
        [float(se_full[cov_pos[i]]) for i in range(len(cov_pos))],
        index=list(base.params.index),
    )

    z = base.params / se
    base.std_errors = se
    base.tvalues = z
    base.pvalues = pd.Series(2 * _stats.norm.sf(np.abs(z)), index=base.params.index)
    crit = _stats.norm.ppf(0.975)
    base.conf_int_lower = base.params - crit * se
    base.conf_int_upper = base.params + crit * se
    base.model_info = dict(base.model_info)
    base.model_info["vcov_type"] = (
        f"Conley spatial HAC (conleyreg spherical, {conley_cutoff} km)"
    )
    return base


# a name in a formula, but not a function (``C(``, ``log(``) or a keyword
# (``ref=``): a column may carry the same name without being in the model
_IDENT_RE = re.compile(r"[^\W\d][\w.]*(?![\w.])(?!\s*(?:\(|=(?!=)))")


def _formula_columns(fml: str, data: pd.DataFrame) -> List[str]:
    """The columns of ``data`` that the formula names, in order."""
    return [c for c in dict.fromkeys(_IDENT_RE.findall(fml)) if c in data.columns]


def _without_fe_singletons(
    fml: str, data: pd.DataFrame, fixef_rm: Optional[str]
) -> Tuple[pd.DataFrame, str, int]:
    """Drop fixed-effect singletons from ``data`` up front.

    The extended ``vce=`` menu (wild bootstrap, CR2 / CR3 / jackknife,
    Conley) refits on ``data`` and aligns cluster codes or coordinates with
    its rows, so the sample must already be the estimation sample. With
    ``fixef_rm='singleton'`` the rows in a fixed-effect group of one are
    removed here, repeatedly until none is left (fixest and reghdfe drop
    them iteratively), and the fit then runs with ``fixef_rm='none'`` on
    the remaining rows: the same estimator on the same sample. Returns the
    frame, the ``fixef_rm`` to fit with and the number of rows removed.
    Formulas whose effects are not plain columns (or ``a^b`` of columns)
    are passed through unchanged.
    """
    if fixef_rm != "singleton" or not isinstance(data, pd.DataFrame):
        return data, fixef_rm or "none", 0
    seg = _fe_part(fml) if isinstance(fml, str) else ""
    if not seg.strip() or "~" in seg:
        return data, fixef_rm, 0
    codes: List[np.ndarray] = []
    # singletons are counted among the rows the fit keeps: those with every
    # formula variable present (fixest drops missing values first)
    used = _formula_columns(fml, data)
    # a copy: under pandas 3 copy-on-write .to_numpy() is read-only, and
    # the loop narrows this mask in place
    rows = data[used].notna().all(axis=1).to_numpy().copy()
    for term in (t.strip() for t in seg.split("+")):
        if not term:
            continue
        cols = [c.strip() for c in term.split("^")]
        if any(c not in data.columns for c in cols):
            return data, fixef_rm, 0
        rows &= data[cols].notna().all(axis=1).to_numpy()
        if len(cols) == 1:
            codes.append(pd.factorize(data[cols[0]])[0])
        else:
            codes.append(
                data[cols].groupby(cols, dropna=False, sort=False).ngroup().to_numpy()
            )
    if not codes:
        return data, fixef_rm, 0
    from ..fast.demean import _detect_singletons_numpy

    idx = np.flatnonzero(rows)
    keep_sub = _detect_singletons_numpy([c[idx] for c in codes], len(idx))
    drop = np.zeros(len(data), dtype=bool)
    drop[idx[~keep_sub]] = True
    n_drop = int(drop.sum())
    if n_drop == 0:
        return data, "none", 0
    return data.loc[~drop], "none", n_drop


def _complete_menu_rows(
    fml: str, data: pd.DataFrame, *columns: Optional[str]
) -> pd.DataFrame:
    """The rows of ``data`` with every variable of the call present.

    The extended ``vce=`` menu matches cluster codes, weights or coordinates
    with the rows the fit kept, so the rows the fit would drop for a missing
    value leave before it instead.
    """
    if not isinstance(data, pd.DataFrame) or not isinstance(fml, str):
        return data
    used = _formula_columns(fml, data)
    used += [c for c in columns if c is not None and c in data.columns]
    ok = data[list(dict.fromkeys(used))].notna().all(axis=1).to_numpy()
    return data if ok.all() else data.loc[ok]


def _refuse_unused_ssc(ssc: Any, vcov: str, entry: str) -> None:
    """``ssc=`` sets the factors of iid / robust / CRV1 variances only."""
    if ssc is None or vcov.lower() in _WILD_VCOV:
        return
    raise MethodIncompatibility(
        f"{entry}: ssc= has no effect on vce={vcov!r}, whose small-sample "
        "adjustment is part of the estimator.",
        recovery_hint="Drop ssc=, or use a cluster-robust variance "
        "(vcov={'CRV1': '<cluster>'}), which ssc= rescales.",
        diagnostics={"vce": vcov, "ssc": ssc},
    )


_Fit = TypeVar("_Fit")


def _note_dropped_singletons(out: _Fit, n_drop: int) -> _Fit:
    """Record the singletons :func:`_without_fe_singletons` removed."""
    if n_drop:
        fits: List[Any] = list(out) if isinstance(out, list) else [out]
        for r in fits:
            r.model_info = dict(r.model_info or {})
            r.model_info["n_dropped_singletons"] = int(n_drop)
    return out


@records_call("feols")
@accepts_aliases(vce="vcov")
@checks_input("feols", outcome=("fml",))
@records_provenance("sp.feols")
@normalises_fixest_vcov("feols")
@markout_clusters
def feols(
    fml: str,
    data: pd.DataFrame,
    vcov: Optional[Union[str, Dict[str, str]]] = None,
    *,
    weights: Optional[str] = None,
    ssc: Optional[Any] = None,
    fixef_rm: Optional[str] = "singleton",
    collin_tol: float = _COLLIN_TOL,
    lean: bool = False,
    cluster: Optional[str] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    backend: str = "auto",
    weights_as: Optional[str] = None,
    missing: MissingPolicy = "drop",
    coef_only: bool = False,
    **kwargs: Any,
) -> Union[EconometricResults, List[EconometricResults]]:
    """
    Estimate OLS / IV with high-dimensional fixed effects.

    Uses the Frisch-Waugh-Lovell theorem for fast absorption of
    high-dimensional fixed effects.

    Parameters
    ----------
    fml : str
        A pyfixest-style formula. Examples:

        - ``"Y ~ X1 + X2"`` — plain OLS
        - ``"Y ~ X1 | firm + year"`` — two-way fixed effects
        - ``"Y ~ 1 | firm | X1 ~ Z1"`` — IV with fixed effects
        - ``"Y ~ X1 | csw0(firm, year)"`` — multiple estimations
        - ``"Y ~ X1 | firm + state[year]"`` — varying slopes: state fixed
          effects plus state-specific year trends (``state[[year]]`` for the
          slopes alone). pyfixest does not absorb these, so such formulas run
          on StatsPAI's own HDFE kernel (``model_info['backend'] ==
          'statspai-native'``), matching R ``fixest`` for ``vcov`` iid /
          hetero / ``{'CRV1': col}`` and ``weights=``.

    data : pd.DataFrame
        Input dataset.
    vcov : str or dict, optional
        Variance-covariance estimator (``vce=`` is the canonical alias).

        - ``"iid"`` — classical
        - ``"HC1"``, ``"HC2"``, ``"HC3"`` — heteroskedasticity-robust
        - ``{"CRV1": "firm"}`` — cluster-robust
        - ``{"CRV1": "firm + year"}`` — two-way clustering
        - ``"twoway"`` — fixest's shorthand for two-way clustering by the
          first two absorbed fixed effects (``y ~ x | firm + year`` gives
          ``{"CRV1": "firm+year"}``, reghdfe ``vce(cluster firm year)``);
          refused when fewer than two are absorbed
        - other spellings of the same request give identical results:
          dict keys ``CL1`` / ``CR1`` / ``cluster`` (``CL3`` / ``CR3`` for
          CRV3), list values, and the strings ``"cluster firm"``,
          ``"vce(cluster firm)"``, ``"cluster:firm"``, ``"cluster(firm)"``,
          ``"~firm"``. An unknown spelling raises ``MethodIncompatibility``.
        - ``vce="CR2"`` / ``"CR3"`` / ``"jackknife"`` (with ``cluster=``) —
          Pustejovsky-Tipton bias-reduced cluster-robust, equal to the
          regression on the fixed-effect dummies (R ``clubSandwich``, Stata
          ``vce(hc2 clustvar)``) also when a fixed effect is not nested in
          the clusters. Least squares only; for 2SLS use ``sp.ivreg``.
        - ``vce="wild"`` (with ``cluster=``) — WCR wild cluster bootstrap
          (Cameron-Gelbach-Miller 2008); validated against Stata ``boottest``.
        - ``vce="conley"`` (with ``conley_lat=/conley_lon=/conley_cutoff=``)
          — Conley spatial HAC (Stata ``acreg`` planar-distance convention).
        - ``"DK"`` / ``"NW"`` with ``vcov_kwargs={'time_id': 't',
          'panel_id': 'id', 'lag': L}`` — Driscoll-Kraay / Newey-West panel
          HAC with Bartlett weights on StatsPAI's engine, also with
          ``weights=``, ``ssc=`` and the IV form. The conventions are R
          ``fixest``'s (``DK(L)`` / ``NW(L)`` with ``panel.id = ~id + t``):
          the lag counts the ordered periods of the sample, the factor is
          ``(n-1)/(n-K) * T/(T-1)`` with every absorbed effect in ``K``, and
          the t tests have ``T - 1`` degrees of freedom. Without absorbed
          effects ``"DK"`` is Stata ``xtscc, lag(L)``; ``xtscc, fe`` leaves
          the unit effects out of ``K``. ``lag`` and ``time_id`` are
          required; ``panel_id`` is needed by ``"NW"`` when periods repeat.
    weights : str, optional
        Column name for regression weights. Alone they are analytic
        weights (Stata ``[aw=]``, R ``fixest`` ``weights=``).
    weights_as : {'analytic', 'sampling'}, optional
        What the weights are. ``'analytic'`` is what ``weights=`` alone
        already means. ``'sampling'`` (Stata ``[pw=]``) gives the same
        coefficients with ``vcov='hetero'``, unless ``vcov=``, ``vce=``
        or ``cluster=`` asks for another. Saying which also silences the
        warning about dispersed weights under the classical variance.
        ``'frequency'`` is refused.
    ssc : dict, optional
        Small-sample correction of the variance.
        A dict with any of pyfixest's four switches (or ``sp.ssc(preset)``,
        which builds one by Stata command). The native engine applies it
        with iid / hetero / one-way CRV1 (no pyfixest needed, so
        ``ssc=sp.ssc('areg')`` gives Stata ``areg, vce(cluster c)``);
        two-way clustering and the IV form go through pyfixest. Left at
        ``None`` the fit uses fixest's default,
        ``{'k_adj': True, 'k_fixef': 'nonnested', 'G_adj': True,
        'G_df': 'min'}``:

        - ``k_adj`` (bool): multiply the variance by ``(n - 1) / (n - K)``.
        - ``k_fixef`` (``'nonnested'`` / ``'full'`` / ``'none'``): which
          absorbed fixed-effect levels count in ``K``; ``'nonnested'``
          leaves out levels nested in the cluster variable, ``'full'``
          counts them all, ``'none'`` none.
        - ``G_adj`` (bool): multiply a clustered variance by
          ``G / (G - 1)``.
        - ``G_df`` (``'min'`` / ``'conventional'``): with two cluster
          variables, one ``min(G) / (min(G) - 1)`` for every term, or each
          term's own ``G / (G - 1)``.

        Stata equivalents: ``sp.ssc('areg')`` (``k_fixef='full'``) is
        ``areg ..., absorb(fe) vce(cluster c)`` and the dummy-variable
        ``regress``, even when ``fe`` is nested in ``c``; ``sp.ssc('reghdfe')``
        and ``sp.ssc('xtreg')`` (``k_fixef='nonnested'``, the default) are
        ``reghdfe`` and ``xtreg, fe vce(cluster c)``;
        ``sp.ssc('ivregress')`` turns every factor off.
    fixef_rm : {'singleton', 'none'}, default 'singleton'
        Singleton fixed-effect groups: ``"singleton"`` drops the
        observations in a fixed-effect group of one, repeatedly until none
        is left, as R ``fixest``, Stata ``reghdfe`` and pyfixest do by
        default; ``"none"`` keeps them. Coefficients are the same either
        way; the number of observations and the degrees of freedom behind
        the standard errors are not.

        .. versionchanged:: 1.40.0
            The default was ``"none"`` (singletons kept) before 1.40.
    collin_tol : float, default 1e-10
        At the default, exact linear combinations are dropped and regressors
        that are only close to collinear are kept, whatever their units; a
        note names the closest ones (``model_info['nearly_collinear']``).
        Any other value sends the call to pyfixest, where a regressor is
        dropped when less than this is left of its sum of squares after the
        regressors before it. That is ``collin.tol`` of R ``fixest`` (1e-9
        there since 0.13), an absolute number: whether a regressor stays
        depends on its units. ``backend='native'`` refuses another value.

        .. versionchanged:: 1.64.0
            The default was 1e-6.
        .. versionchanged:: 2.0.1
            Close regressors are kept also without pyfixest.
    lean : bool, default False
        If True, drop large intermediate arrays to save memory.
    cluster : str, optional
        Cluster id column for the extended ``vce=`` menu; also a shorthand
        for one-way ``{"CRV1": cluster}``.
    wild_reps : int, default 999
        Bootstrap replications for ``vce="wild"``.
    wild_weight_type : str, default "rademacher"
        Wild weight distribution (``"rademacher"``, ``"webb"``, ``"mammen"``).
    seed : int, optional
        RNG seed for ``vce="wild"``.
    conley_lat, conley_lon : str, optional
        Coordinate columns (decimal degrees) for ``vce="conley"``.
    conley_cutoff : float, optional
        Conley distance cutoff in km for ``vce="conley"``.
    backend : {'auto', 'pyfixest', 'native'}, default 'auto'
        ``'auto'`` fits on StatsPAI's own engine (``sp.fast.feols``, on
        the Rust kernels when ``statspai-hdfe`` is installed) whenever the
        call is ``y ~ x1 + ... | fe1 + ...`` with numeric regressors and
        ``i(factor[, var], ref=value)`` terms, or the IV form
        ``y ~ x | fe | d1 + ... ~ z1 + ...`` with absorbed effects;
        ``vcov`` in ``iid`` / ``hetero`` / ``{'CRV1': 'a'}`` /
        ``{'CRV1': 'a + b'}``; no ``ssc=`` or extra pyfixest keyword.
        Multiple estimation (``y1 + y2 ~``, ``sw()``, ``csw()``, ...) is
        native when every model is. Absorbed regressors and exact linear
        combinations are omitted with a note (``model_info['omitted']``);
        regressors that are only close to collinear are kept.
        Other calls go through pyfixest.
        ``model_info['backend']`` says which ran. The native IV first-stage
        F is fixest's ``ivwald1``. The native fit follows fixest's
        conventions: same coefficients, SEs within the
        demeaning tolerance, rows with missing values dropped first.
        ``'pyfixest'`` always delegates. ``'native'`` uses StatsPAI's
        engine for everything it supports, including varying slopes
        (``sp.hdfe_ols``), and refuses the rest. With ``'native'``, or
        ``'auto'`` when pyfixest is not installed, whole terms
        ``np.<f>(...)`` / ``numpy.<f>(...)`` / ``I(...)`` (outcome,
        regressors, IV part) are evaluated by StatsPAI and keep their names
        (``model_info['generated_terms']``); infinite values (``np.log(0)``)
        drop their rows, as in fixest. A call that still needs pyfixest
        raises ``MissingDependencyError`` naming the part that does.
    **kwargs
        Additional arguments passed to ``pyfixest.feols()``.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    coef_only : bool, default False
        Return the coefficients without estimating a variance. Needed when
        a full-rank design has exactly as many complete observations as
        parameters, the fixed effects counted (zero residual degrees of
        freedom), which otherwise raises ``DataInsufficient``. Standard
        errors, t statistics, p-values, intervals, the adjusted R-squared
        family and (at zero residual df) the log likelihood, AIC and BIC
        are NaN; ``model_info['inference']`` is ``'unavailable'`` with the
        reason in ``model_info['inference_reason']``. Runs on the native
        engine for a single OLS model; refuses a variance choice
        (``vcov=`` other than ``'iid'``, ``cluster=``, ``ssc=``, Conley),
        IV, multiple estimation and ``backend='pyfixest'``.

    Returns
    -------
    EconometricResults or list of EconometricResults
        Single result for simple formulas, list for multiple estimations
        (e.g. ``csw0``/``sw``/``sw0`` syntax).

    Examples
    --------
    Two-way fixed effects with clustered SEs:

    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> firm = rng.integers(0, 8, n)
    >>> year = rng.integers(0, 5, n)
    >>> x1 = rng.normal(size=n)
    >>> y = 1.0 + 0.5 * x1 + 0.1 * firm + 0.2 * year + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "x1": x1, "firm": firm, "year": year})
    >>> res = sp.feols("y ~ x1 | firm + year", data=df, vcov={"CRV1": "firm"})  # doctest: +SKIP
    >>> "x1" in res.params.index  # doctest: +SKIP
    True

    Multiple estimation (``csw0`` returns a list, one fit per FE set):

    >>> results = sp.feols("y ~ x1 | csw0(firm, year)", data=df)  # doctest: +SKIP
    >>> summaries = [r.summary() for r in results]  # doctest: +SKIP

    Use with outreg2 to build a regression table:

    >>> r1 = sp.feols("y ~ x1", data=df)  # doctest: +SKIP
    >>> r2 = sp.feols("y ~ x1 | firm", data=df)  # doctest: +SKIP
    >>> sp.outreg2(r1, r2, filename="table.xlsx")  # doctest: +SKIP
    """
    if fixef_rm is None:  # explicit None: the default
        fixef_rm = "singleton"
    vcov = stata_vce_to_fixest(vcov, function="feols")
    ssc = _leverage_ssc(vcov, ssc)
    cluster = _one_variance(vcov, cluster, "sp.feols")
    _require_hac_ids(vcov, kwargs, data, "feols", delegated=False)
    if weights_as is not None:
        # Resolve the declaration once, then run the ordinary call inside
        # it: the fit has several return paths and the weight diagnostic
        # sits at the end of each.
        from ..core._agent_summary import declaring_weights_as, resolve_weights_as

        declared = resolve_weights_as(
            weights_as,
            has_weights=weights is not None,
            native="analytic",
            entry="sp.feols",
        )
        if (
            declared == "sampling"
            and vcov is None
            and cluster is None
            and kwargs.get("vce") is None
        ):
            vcov = "hetero"
        with declaring_weights_as(declared):
            out: Union[EconometricResults, List[EconometricResults]] = feols(
                fml,
                data,
                vcov,
                weights=weights,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                lean=lean,
                cluster=cluster,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                backend=backend,
                coef_only=coef_only,
                **kwargs,
            )
            return out
    # The native varying-slope parser (sp.hdfe_ols) reads Stata's i.f /
    # c.x / ib2.f / i.f#c.x itself on both sides of '|', so that route gets
    # the formula as written rather than the patsy translation.
    fml_as_written = fml
    fml = r_formula_idioms(fml, fixest_fe=True)
    vcov = _fixest_twoway(vcov, fml, "sp.feols")
    # numpy integer arithmetic wraps around silently: I(x**2) on an int16
    # column (what pd.read_stata returns for a Stata int) is garbage.
    data = _widen_narrow_integers(data)
    data = _float_generated_fixest(data, fml)
    # ``i(rel, ref=[-1, -5])``: several reference levels (fixest's
    # ``ref = c(-1, -5)``); pyfixest takes one, so rewrite and map back.
    if isinstance(fml, str) and isinstance(data, pd.DataFrame):
        fml2, data2, renames = _expand_multi_ref(fml, data)
        if fml2 != fml:
            res: Union[EconometricResults, List[EconometricResults]] = feols(
                fml2,
                data2,
                vcov=vcov,
                weights=weights,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                lean=lean,
                cluster=cluster,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                backend=backend,
                coef_only=coef_only,
                **kwargs,
            )
            fits = res if isinstance(res, list) else [res]
            for r in fits:
                if renames and not any(str(n) in renames for n in r.params.index):
                    raise MethodIncompatibility(
                        "feols: the i(..., ref=[...]) terms were not estimated; "
                        "check the factor has levels besides the references.",
                    )
                _rename_terms(r, renames)
            return res
    if backend not in ("auto", "pyfixest", "native"):
        raise MethodIncompatibility(
            f"feols: backend must be 'auto', 'pyfixest' or 'native', got {backend!r}."
        )
    check_fixest_input(
        fml,
        data,
        entry="sp.feols",
        weights=weights,
        cluster=cluster,
        extra=[conley_lat, conley_lon],
        coef_only=coef_only,
    )
    # np.log(x) / I(x**2) terms: pyfixest evaluates them; without it (or
    # with backend='native') evaluate them here so the native engine can fit.
    if (
        backend == "native" or (backend == "auto" and not _pyfixest_installed())
    ) and not _has_varying_slopes(fml):
        from ._formula_calls import materialize_calls, restore_names

        mat = materialize_calls(fml, data)
        if mat is not None:
            fml_g, data_g, generated = mat
            res = feols(
                fml_g,
                data_g,
                vcov=vcov,
                weights=weights,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                lean=lean,
                cluster=cluster,
                wild_reps=wild_reps,
                wild_weight_type=wild_weight_type,
                seed=seed,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                backend=backend,
                coef_only=coef_only,
                **kwargs,
            )
            for r in res if isinstance(res, list) else [res]:
                restore_names(r, generated, fml)
            return res
    own_tol = _chose_collin_tol(
        collin_tol,
        coef_only or backend == "native" or _has_varying_slopes(fml),
        "feols",
    )
    if coef_only:
        return _native_feols_coef_only(
            fml,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            lean=lean,
            backend=backend,
            conley=(conley_lat, conley_lon, conley_cutoff),
            extra=kwargs,
        )
    if backend != "pyfixest" and not own_tol and not _has_varying_slopes(fml):
        native = _native_feols(
            fml,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            lean=lean,
            extra=kwargs,
            strict=backend == "native",
        )
        if native is not None:
            return native
    if backend == "native" or _has_varying_slopes(fml):
        # Varying slopes always take this path: pyfixest parses fixest's
        # varying-slope syntax but silently drops the slope (see
        # _reject_silent_varying_slopes).
        return _feols_varying_slopes(
            fml_as_written,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            extra=kwargs,
        )
    _require_hac_ids(vcov, kwargs, data, "feols")  # pyfixest reads both ids
    if (
        backend == "pyfixest"
        and len(data) >= 1_000_000
        and _native_eligible(fml, vcov, ssc, kwargs, weights)
    ):
        warnings.warn(
            f"feols: {len(data):,} rows through pyfixest; backend='native' fits "
            "this regression on StatsPAI's HDFE kernel with the same "
            "coefficients and SEs (within ~1e-9), typically 10-60x faster.",
            UserWarning,
            stacklevel=3,
        )

    # Wild cluster bootstrap path (Stata ``boottest`` / ``vce()``-style):
    #   sp.feols("y ~ x | firm", data=df, vce="wild", cluster="firm")
    if isinstance(vcov, str) and vcov.lower() in _WILD_VCOV:
        if cluster is None:
            raise MethodIncompatibility(
                "feols(vce='wild') requires cluster=... — the wild *cluster* "
                "bootstrap resamples residuals within clusters."
            )
        _require_frame_columns(data, [], {"cluster": cluster}, "feols(vce='wild')")
        data_w, fixef_rm_w, n_single = _without_fe_singletons(
            fml, _complete_menu_rows(fml, data, weights, cluster), fixef_rm
        )
        return _note_dropped_singletons(
            _feols_wild(
                fml,
                data_w,
                cluster,
                reps=wild_reps,
                weight_type=wild_weight_type,
                seed=seed,
                weights=weights,
                ssc=ssc,
                fixef_rm=fixef_rm_w,
                collin_tol=collin_tol,
                lean=lean,
                extra=kwargs,
            ),
            n_single,
        )

    # Bias-reduced / spatial SEs on the FE-absorbed (within) design. feols stores
    # its within-transformed design on the result, so CR2/CR3 (Bell-McCaffrey /
    # jackknife-type) and Conley spatial HAC operate on the partialled-out model.
    # CR2/CR3 match R clubSandwich (plm) to machine precision; Conley matches
    # Stata acreg run on the FE-demeaned data.
    if isinstance(vcov, str) and vcov.lower() in (
        "cr2",
        "cr3",
        "jackknife",
        "conley",
    ):
        _refuse_unused_ssc(ssc, vcov, "sp.feols")
        spatial = (conley_lat, conley_lon) if vcov.lower() == "conley" else (cluster,)
        data_b, fixef_rm_b, n_single = _without_fe_singletons(
            fml, _complete_menu_rows(fml, data, weights, *spatial), fixef_rm
        )
        return _note_dropped_singletons(
            _feols_bias_reduced(
                fml,
                data_b,
                vcov.lower(),
                cluster=cluster,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                weights=weights,
                ssc=ssc,
                fixef_rm=fixef_rm_b,
                collin_tol=collin_tol,
                lean=lean,
                extra=kwargs,
            ),
            n_single,
        )

    # Grammar convenience: `cluster="firm"` is shorthand for one-way CRV1, so the
    # SE keyword reads the same as `sp.regress(..., cluster=...)`. A `vcov=` that
    # asks for something else was refused above.
    if cluster is not None and vcov is None:
        vcov = {"CRV1": cluster}

    _refuse_bad_weights(data, weights, "sp.feols")
    if not _pyfixest_installed():
        from ._formula_calls import no_native_route_error

        cause: Optional[BaseException] = None
        try:
            _check_pyfixest()
        except ImportError as exc:
            cause = exc
        raise no_native_route_error(
            fml,
            data,
            vcov=vcov,
            cluster=None,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            extra=kwargs,
            entry="sp.feols",
        ) from cause
    pf = _check_pyfixest()

    data_fit, shifts = shift_data(fml, data, [vcov, cluster, weights, kwargs])
    pf_kwargs: Dict[str, Any] = {
        "fml": pf_formula(fml),
        "data": data_fit,
        "fixef_rm": fixef_rm,
        "collin_tol": collin_tol,
        "lean": lean,
        **kwargs,
    }
    if vcov is not None:
        pf_kwargs["vcov"] = vcov
    if weights is not None:
        pf_kwargs["weights"] = weights
    if ssc is not None:
        pf_kwargs["ssc"] = complete_for_pyfixest(ssc)

    _prefer_compiled_demeaner(pf.feols, pf_kwargs)
    _know_formula_functions(pf.feols, pf_kwargs)
    try:
        with _written_fe_order(), _first_stage_demeaner(fml, pf_kwargs):
            fit = _pyfixest_independent(
                lambda tol: pf.feols(**{**pf_kwargs, "collin_tol": tol}),
                collin_tol,
                "sp.feols",
            )
    except AssertionError as exc:
        raise backend_rejection(exc, pf_kwargs.get("vcov"), entry="sp.feols") from exc
    except _formula_syntax_errors() as exc:
        raise _formula_rejection(exc, "sp.feols") from exc
    except (ZeroDivisionError, np.linalg.LinAlgError) as exc:
        translate_backend_failure(exc, "sp.feols")
        raise
    except _name_lookup_errors() as exc:
        if is_backend_vcov_rejection(exc):
            raise backend_rejection(
                exc, pf_kwargs.get("vcov"), entry="sp.feols"
            ) from exc
        _raise_if_names_missing(pf_kwargs, exc, "sp.feols")
        translate_backend_failure(exc, "sp.feols")
        raise

    # Multiple estimation returns FixestMulti
    if hasattr(fit, "all_fitted_models"):
        return _multi_fit_to_results(fit, vcov=None)

    n_negative = _adjust_multiway_vcov(fit, vcov)
    out = _pyfixest_to_econometric_results(fit)
    _iv_report_layout(fit, out)
    _note_cluster_sizes(out, data, vcov)
    _note_weights(out, data, vcov, weights)
    _note_multiway_adjustment(out, vcov, n_negative)
    if weights is None:
        _note_iv_diagnostics(fit, out)
    restore(out, fit, shifts)
    _check_design(
        out,
        data,
        formula=fml,
        entry="sp.feols",
        cluster=cluster,
        vcov=vcov,
        weights=weights,
    )
    return out


def _iv_report_layout(fit: Any, out: Any) -> None:
    """Order an IV fit as the native engine and ``sp.iv`` report it:
    Intercept, endogenous, exogenous (R fixest's order)."""
    from ._pyfixest_compat import pf_get

    if not pf_get(fit, "_is_iv", False):
        return
    names = [str(c) for c in out.params.index]
    try:
        instruments = {str(c) for c in fit._coefnames_z}
    except AttributeError:
        return
    endog = [c for c in names if c not in instruments]
    exog = [c for c in names if c in instruments]
    if not endog:
        return
    from ..regression.iv import _iv_report_order

    layout = exog + endog
    pos = [names.index(layout[j]) for j in _iv_report_order(exog, endog)]
    if pos == list(range(len(names))):
        return
    state = out.__dict__
    for attr in (
        "params",
        "std_errors",
        "tvalues",
        "pvalues",
        "conf_int_lower",
        "conf_int_upper",
    ):
        value = state.get(attr)
        if isinstance(value, pd.Series) and len(value) == len(names):
            state[attr] = value.iloc[pos]
    V = (out.data_info or {}).get("var_cov")
    if V is not None and np.shape(V) == (len(names), len(names)):
        out.data_info["var_cov"] = np.asarray(V)[np.ix_(pos, pos)]


def _note_iv_diagnostics(fit: Any, out: Any) -> None:
    """First-stage F, Sargan and Wu-Hausman statistics of an IV fit.

    The statistics R's fixest reports as ``fitstat(m, ~ ivf1 + sargan +
    wh)``, all under homoskedastic errors, computed on the design pyfixest
    has already projected the fixed effects out of. They are stored under
    the names ``sp.ivreg`` uses, which is where ``sp.estat`` looks.
    """
    from ._pyfixest_compat import pf_get

    if not pf_get(fit, "_is_iv", False):
        return
    try:
        names = [str(c) for c in fit._coefnames]
        exog = {str(c) for c in fit._coefnames_z}
        endo = [j for j, c in enumerate(names) if c not in exog]
        first = None
        if len(endo) == 1:
            # pyfixest fits the first stage while it estimates an IV model;
            # refitting it here recomputed the same numbers (bit for bit)
            # at the cost of a second fixed-effects regression. (0.60 only
            # fills it in on request; 0.70 always fits it.)
            f1 = pf_get(fit, "_f_stat_1st_stage")
            if f1 is None and callable(getattr(fit, "first_stage", None)):
                fit.first_stage()
            _cluster_first_stage_like_model(fit)
            f1 = pf_get(fit, "_f_stat_1st_stage")
            p1 = pf_get(fit, "_p_value_1st_stage")
            first = (float(f1), None if p1 is None else float(p1))
            if first[0] < 0:
                # pyfixest inverts the raw multiway matrix of the first
                # stage: a negative variance gives a negative "F"
                first = (float("nan"), float("nan"))
                from ..inference._psd import warn_multiway

                warn_multiway(
                    f"feols, first stage of {names[endo[0]]!r}",
                    1,
                    np.array([[np.nan]]),
                    also="The first-stage F is NaN for the same reason.",
                )
            else:
                first = _first_stage_by_rank(fit, first)
        _iv_diagnostics_core(
            out,
            Y=np.asarray(pf_get(fit, "_Y"), dtype=float).ravel(),
            X=np.asarray(pf_get(fit, "_X"), dtype=float),
            Z=np.asarray(pf_get(fit, "_Z"), dtype=float),
            u=np.asarray(fit._u_hat, dtype=float).ravel(),
            names=names,
            endo=endo,
            k_total=int(pf_get(fit, "_df_k", len(names)) or len(names)),
            first=first,
        )
    except (
        np.linalg.LinAlgError,
        ValueError,
        TypeError,
        AttributeError,
        ZeroDivisionError,
    ) as exc:  # diagnostics must not cost the user the fit
        from ..workflow._degradation import record_degradation

        record_degradation(
            out, section="feols_iv_diagnostics", exc=exc, detail="IV diagnostics"
        )


def _cluster_first_stage_like_model(fit: Any) -> None:
    """Cluster pyfixest's first stage on every variable of the model.

    ``Feiv.first_stage`` of pyfixest 0.60 passes on the first cluster variable
    only, so the F of a model clustered two ways was that of one-way errors.
    """
    from ._pyfixest_compat import pf_get

    stage = pf_get(fit, "_model_1st_stage")
    clusters = [str(c) for c in (pf_get(fit, "_clustervar") or [])]
    if stage is None or len(clusters) < 2:
        return
    if len(pf_get(stage, "_clustervar") or []) == len(clusters):
        return
    stage.vcov({str(pf_get(fit, "_vcov_type_detail")): "+".join(clusters)})
    fit.IV_weakness_test(["f_stat"])


def _first_stage_by_rank(
    fit: Any, first: Tuple[float, Optional[float]]
) -> Tuple[float, Optional[float]]:
    """pyfixest's first-stage F, retested when its covariance is singular.

    With fewer clusters than instruments pyfixest divides a pseudo-inverse
    form by the full count, which is the test of no hypothesis.
    """
    from .._deferred import stats
    from ..core._joint_wald import is_singular, wald_or_drop
    from ._pyfixest_compat import pf_get

    stage = pf_get(fit, "_model_1st_stage")
    if stage is None:
        return first
    exog = {str(c) for c in fit._coefnames}
    names = [str(c) for c in stage._coefnames]
    at = [i for i, c in enumerate(names) if c not in exog]
    V = np.asarray(pf_get(stage, "_vcov"), dtype=float)[np.ix_(at, at)]
    beta = np.asarray(stage._beta_hat, dtype=float).ravel()[at]
    if not is_singular(V, np.abs(beta)):
        return first
    wald, k, _ = wald_or_drop(
        beta, V, "sp.feols: the first-stage F", names=[names[i] for i in at]
    )
    if not k:
        return float("nan"), None
    df2 = len(np.asarray(stage._u_hat)) - len(names)
    return wald / k, float(stats.f.sf(wald / k, k, df2)) if df2 > 0 else None


def _iv_diagnostics_core(
    out: Any,
    *,
    Y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    u: np.ndarray,
    names: List[str],
    endo: List[int],
    k_total: int,
    first: Optional[Tuple[float, Optional[float]]],
) -> None:
    """First-stage F, Sargan and Wu-Hausman on the residualised design.

    ``Y`` / ``X`` / ``Z`` / ``u`` are the outcome, second-stage regressors,
    instruments (exogenous regressors included) and residuals after the
    fixed effects are projected out (and scaled by the square root of the
    weights); ``first`` is the first-stage F and its p-value.
    """
    from .._deferred import stats

    n = len(Y)
    if not endo or X.shape[0] != n or Z.shape[0] != n:
        return
    diag = out.diagnostics
    info = dict(out.model_info)
    if first is not None:
        f1, p1 = first
        diag[f"First-stage F ({names[endo[0]]})"] = f1
        info["first_stage_f"] = f1
        if p1 is not None:
            diag[f"First-stage F p-value ({names[endo[0]]})"] = float(p1)
            info["first_stage_f_pvalue"] = float(p1)
    df_over = Z.shape[1] - X.shape[1]
    if df_over > 0:
        fitted = Z @ _lstsq(Z, u, rcond=None)[0]
        sargan = n * float(u @ fitted) / float(u @ u)
        diag["Sargan statistic"] = sargan
        diag["Sargan p-value"] = float(stats.chi2.sf(sargan, df_over))
        diag["Sargan df"] = int(df_over)
    E = X[:, endo]
    V = E - Z @ _lstsq(Z, E, rcond=None)[0]
    XA = np.column_stack([X, V])
    rss1 = float(np.sum((Y - XA @ _lstsq(XA, Y, rcond=None)[0]) ** 2))
    rss0 = float(np.sum((Y - X @ _lstsq(X, Y, rcond=None)[0]) ** 2))
    q = len(endo)
    df2 = n - max(k_total, X.shape[1]) - q
    if df2 > 0 and rss1 > 0:
        wh = ((rss0 - rss1) / q) / (rss1 / df2)
        diag["Hausman F-stat"] = float(wh)
        diag["Hausman p-value"] = float(stats.f.sf(wh, q, df2))
    out.model_info = info


def _adjust_multiway_vcov(fit: Any, vcov: Any) -> int:
    """Make a multiway clustered covariance positive semi-definite.

    The inclusion-exclusion estimator can have negative eigenvalues when
    one clustering dimension is small. R's fixest then sets them to zero
    (``vcov_fix = TRUE``, its default, after Cameron, Gelbach and Miller
    2011); pyfixest reports the matrix as computed, with a missing standard
    error where a variance is negative. The adjustment is applied to the
    fit, pyfixest recomputes its inference from the adjusted matrix, and
    the number of eigenvalues that were negative is returned.
    """
    if not isinstance(vcov, dict):
        return 0
    spec = str(next(iter(vcov.values()), ""))
    from ._pyfixest_compat import pf_get, pf_set_vcov

    V = pf_get(fit, "_vcov")
    if "+" not in spec or V is None or not hasattr(fit, "get_inference"):
        return 0
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or not np.all(np.isfinite(V)):
        return 0
    from ..inference.jackknife import psd_adjust

    fixed, n_negative = psd_adjust(V)
    if n_negative:
        pf_set_vcov(fit, fixed)
    return n_negative


def _note_multiway_adjustment(
    out: Any, vcov: Any, n_negative: int, entry: str = "feols"
) -> None:
    if not n_negative:
        return
    from ..inference._psd import warn_multiway

    if isinstance(getattr(out, "diagnostics", None), dict):
        out.diagnostics["Multiway VCOV negative eigenvalues"] = n_negative
    spec = str(next(iter(vcov.values()), ""))
    se = out.std_errors
    warn_multiway(
        f"{entry} (clustered on {spec!r})",
        n_negative,
        np.diag(np.asarray(se, dtype=float)),
        list(se.index),
    )


# --------------------------------------------------------------------------- #
#  fepois — Poisson regression with high-dimensional fixed effects
# --------------------------------------------------------------------------- #


@records_call("fepois")
@accepts_aliases(vce="vcov")
@checks_input("fepois", outcome=("fml",))
@records_provenance("sp.fepois")
@normalises_fixest_vcov("fepois")
@markout_clusters
def fepois(
    fml: str,
    data: pd.DataFrame,
    vcov: Optional[Union[str, Dict[str, str]]] = None,
    *,
    weights: Optional[str] = None,
    ssc: Optional[Any] = None,
    fixef_rm: Optional[str] = "singleton",
    collin_tol: float = _COLLIN_TOL,
    iwls_tol: float = 1e-8,
    iwls_maxiter: int = 25,
    cluster: Optional[str] = None,
    wild_reps: int = 9999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    backend: str = "auto",
    missing: MissingPolicy = "drop",
    **kwargs: Any,
) -> Union[EconometricResults, List[EconometricResults]]:
    """
    Estimate Poisson regression with high-dimensional fixed effects.

    Parameters
    ----------
    fml : str
        pyfixest formula. E.g. ``"Y ~ X1 | firm"``.
    data : pd.DataFrame
        Input dataset.
    vcov : str or dict, optional
        Variance-covariance estimator (``vce=`` is the canonical alias).
        Besides the pyfixest values (``"iid"``, ``"HC1"``,
        ``{"CRV1": "firm"}``, ...; ``"twoway"`` clusters by the first two
        absorbed fixed effects, as in fixest), accepts the extended menu:

        - ``vce="CR2"`` / ``"CR3"`` / ``"jackknife"`` (with ``cluster=``) —
          clubSandwich glm bias-reduced cluster-robust SEs on the
          FE-as-dummies design; matches R ``clubSandwich::vcovCR(glm)``.
        - ``vce="wild"`` (with ``cluster=``) — restricted score wild cluster
          bootstrap (Kline-Santos 2012) with Stata ``boottest``'s exact
          studentization; bit-exact vs ``boottest`` in the enumerated regime.
    weights : str, optional
        Column name for regression weights (not supported with the extended
        ``vce=`` menu).
    ssc : dict, optional
        Small-sample correction of the variance.
        A dict with any of pyfixest's four switches (or ``sp.ssc(preset)``,
        which builds one by Stata command); the native engine applies it
        (no pyfixest needed), pyfixest does when the call delegates. Left at
        ``None`` the fit uses fixest's default,
        ``{'k_adj': True, 'k_fixef': 'nonnested', 'G_adj': True,
        'G_df': 'min'}``:

        - ``k_adj`` (bool): multiply the variance by ``(n - 1) / (n - K)``.
        - ``k_fixef`` (``'nonnested'`` / ``'full'`` / ``'none'``): which
          absorbed fixed-effect levels count in ``K``; ``'nonnested'``
          leaves out levels nested in the cluster variable, ``'full'``
          counts them all, ``'none'`` none.
        - ``G_adj`` (bool): multiply a clustered variance by
          ``G / (G - 1)``.
        - ``G_df`` (``'min'`` / ``'conventional'``): with two cluster
          variables, one ``min(G) / (min(G) - 1)`` for every term, or each
          term's own ``G / (G - 1)``.

        Stata equivalents: ``vcov='iid', ssc={'k_adj': False}`` is the
        conditional-ML variance of ``xtpoisson ..., fe``, and
        ``sp.ssc('xtpoisson')`` matches it after ``vce(robust)`` as well
        (fixest's default
        ``(n - 1) / (n - K)`` counts the absorbed levels in ``K``, so its
        iid SE is larger by ``sqrt((n - 1) / (n - K))``).
    fixef_rm : {'singleton', 'none'}, default 'singleton'
        Singleton fixed-effect groups: ``"singleton"`` drops the
        observations in a fixed-effect group of one, as R ``fixest`` and
        pyfixest do by default; ``"none"`` keeps them.

        .. versionchanged:: 1.40.0
            The default was ``"none"`` (singletons kept) before 1.40.
    collin_tol : float, default 1e-10
        At the default, exact linear combinations are dropped and regressors
        that are only close to collinear are kept, whatever their units (see
        :func:`feols`). Any other value sends the call to pyfixest, which
        compares it with what is left of a regressor's weighted sum of
        squares, as ``collin.tol`` of R ``fixest`` does (1e-9 there since
        0.13). ``backend='native'`` refuses another value.

        .. versionchanged:: 1.64.0
            The default was 1e-6.
        .. versionchanged:: 2.0.1
            Close regressors are kept also without pyfixest.
    iwls_tol : float, default 1e-8
        IWLS convergence tolerance, on the relative change of the deviance.
        The pyfixest engine is asked for a tolerance ``1e-4`` times smaller,
        because its covariance lags one iteration behind.
    iwls_maxiter : int, default 25
        Max IWLS iterations.
    cluster : str, optional
        Cluster id column for the extended ``vce=`` menu; also a shorthand
        for one-way ``{"CRV1": cluster}``.
    wild_reps : int, default 9999
        Replications for ``vce="wild"``. When ``2**G <= wild_reps`` the full
        Rademacher grid is enumerated (deterministic).
    wild_weight_type : str, default "rademacher"
        Wild weight distribution (``"rademacher"`` or ``"webb"``).
    seed : int, optional
        RNG seed for sampled (non-enumerated) ``vce="wild"`` draws.
    backend : {'auto', 'pyfixest', 'native'}, default 'auto'
        ``'auto'`` fits on StatsPAI's own PPML-HDFE engine
        (``sp.fast.fepois``, on the Rust kernels when ``statspai-hdfe`` is
        installed) whenever the call is ``y ~ x1 + ... | fe1 + ...`` with
        numeric regressors, ``vcov`` in ``iid`` / ``hetero`` /
        ``{'CRV1': 'a'}`` / ``{'CRV1': 'a + b'}``, an optional dict
        ``ssc=`` and no extra pyfixest keyword, and through pyfixest
        otherwise. Both follow
        fixest: observations in a fixed-effect group whose outcomes are
        all zero are dropped, rows with missing values are dropped,
        singletons are dropped unless ``fixef_rm='none'``.
        ``model_info['backend']`` says which
        ran. ``'pyfixest'`` always delegates; ``'native'`` refuses calls
        the native engine cannot fit.
    **kwargs
        Additional arguments passed to ``pyfixest.fepois()``.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    EconometricResults or list of EconometricResults

    Examples
    --------
    Poisson regression (PPML-style) with firm fixed effects:

    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> firm = rng.integers(0, 8, n)
    >>> x1 = rng.normal(size=n)
    >>> mu = np.exp(0.3 + 0.5 * x1 + 0.1 * firm)
    >>> df = pd.DataFrame({"y": rng.poisson(mu), "x1": x1, "firm": firm})
    >>> res = sp.fepois("y ~ x1 | firm", data=df)  # doctest: +SKIP
    >>> "x1" in res.params.index  # doctest: +SKIP
    True

    Bias-reduced cluster-robust SEs (matches R ``clubSandwich::vcovCR``):

    >>> res = sp.fepois("y ~ x1 | firm", data=df, vce="CR2",  # doctest: +SKIP
    ...                 cluster="firm")
    """
    if fixef_rm is None:  # explicit None: the default
        fixef_rm = "singleton"
    vcov = stata_vce_to_fixest(vcov, function="fepois")
    ssc = _leverage_ssc(vcov, ssc)
    cluster = _one_variance(vcov, cluster, "sp.fepois")
    _require_hac_ids(vcov, kwargs, data, "fepois")
    # numpy integer arithmetic wraps around silently: I(x**2) on an int16
    # column (what pd.read_stata returns for a Stata int) is garbage.
    fml = r_formula_idioms(fml, fixest_fe=True)
    vcov = _fixest_twoway(vcov, fml, "sp.fepois")
    data = _widen_narrow_integers(data)
    data = _float_generated_fixest(data, fml)
    _reject_silent_varying_slopes(fml)
    if backend not in ("auto", "pyfixest", "native"):
        raise MethodIncompatibility(
            f"fepois: backend must be 'auto', 'pyfixest' or 'native', got {backend!r}."
        )
    check_fixest_input(fml, data, entry="sp.fepois", weights=weights, cluster=cluster)
    if backend != "pyfixest" and not _chose_collin_tol(
        collin_tol, backend == "native", "fepois"
    ):
        native = _native_fepois(
            fml,
            data,
            vcov=vcov,
            cluster=cluster,
            weights=weights,
            ssc=ssc,
            fixef_rm=fixef_rm,
            iwls_tol=iwls_tol,
            iwls_maxiter=iwls_maxiter,
            extra=kwargs,
            strict=backend == "native",
        )
        if native is not None:
            return native

    # The extended menu aligns cluster codes / coordinates with the rows of
    # ``data``: remove singletons first so ``data`` is the estimation sample.
    n_single = 0
    if isinstance(vcov, str) and vcov.lower() in (
        {"conley"} | _WILD_VCOV | _GLM_BR_VCOV
    ):
        _refuse_unused_ssc(ssc, vcov, "sp.fepois")
        spatial = (conley_lat, conley_lon) if vcov.lower() == "conley" else (cluster,)
        data, fixef_rm, n_single = _without_fe_singletons(
            fml, _complete_menu_rows(fml, data, *spatial), fixef_rm
        )

    # Conley spatial HAC (conleyreg spherical convention).
    if isinstance(vcov, str) and vcov.lower() == "conley":
        if weights is not None:
            raise MethodIncompatibility(
                "fepois(vce='conley') does not support weights=.",
                recovery_hint="Drop weights= or use cluster= (CRV1).",
            )
        return _note_dropped_singletons(
            _feglm_conley(
                fml,
                data,
                family_str="poisson",
                is_pois=True,
                conley_lat=conley_lat,
                conley_lon=conley_lon,
                conley_cutoff=conley_cutoff,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                extra=kwargs,
            ),
            n_single,
        )

    # Score wild cluster bootstrap p-values (Kline-Santos 2012, boottest-style).
    if isinstance(vcov, str) and vcov.lower() in (_WILD_VCOV | _GLM_BR_VCOV):
        if weights is not None:
            raise MethodIncompatibility(
                f"fepois(vce={vcov!r}) does not support weights= — the "
                "extended SE menu (wild / CR2 / CR3) is unweighted.",
                recovery_hint="Drop weights= or use cluster= (CRV1).",
            )
    if isinstance(vcov, str) and vcov.lower() in _WILD_VCOV:
        return _note_dropped_singletons(
            _feglm_wild(
                fml,
                data,
                family_str="poisson",
                cluster=cluster,
                is_pois=True,
                n_boot=wild_reps,
                weight_type=wild_weight_type,
                seed=seed,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                extra=kwargs,
            ),
            n_single,
        )

    # Bias-reduced cluster SEs (CR2 / CR3 / jackknife) via the clubSandwich glm
    # adjustment on the FE-as-dummies design — matches R clubSandwich exactly.
    if isinstance(vcov, str) and vcov.lower() in _GLM_BR_VCOV:
        return _note_dropped_singletons(
            _feglm_bias_reduced(
                fml,
                data,
                vcov.lower(),
                family_str="poisson",
                cluster=cluster,
                is_pois=True,
                ssc=ssc,
                fixef_rm=fixef_rm,
                collin_tol=collin_tol,
                extra=kwargs,
            ),
            n_single,
        )

    # Grammar convenience: cluster="firm" is one-way CRV1 (reads like sp.regress).
    if cluster is not None and vcov is None:
        vcov = {"CRV1": cluster}

    _refuse_bad_weights(data, weights, "sp.fepois")
    pf = _check_pyfixest()

    data_fit, shifts = shift_data(fml, data, [vcov, weights, kwargs])
    pf_kwargs: Dict[str, Any] = {
        "fml": pf_formula(fml),
        "data": data_fit,
        "fixef_rm": fixef_rm,
        "collin_tol": collin_tol,
        "iwls_tol": iwls_tol,
        "iwls_maxiter": iwls_maxiter,
        **kwargs,
    }
    if vcov is not None:
        pf_kwargs["vcov"] = vcov
    if weights is not None:
        pf_kwargs["weights"] = weights
    if ssc is not None:
        pf_kwargs["ssc"] = complete_for_pyfixest(ssc)

    try:
        _prefer_compiled_demeaner(pf.fepois, pf_kwargs)
        _know_formula_functions(pf.fepois, pf_kwargs)
        with _written_fe_order():
            fit = _pyfixest_independent(
                lambda tol: _fit_glm_to_the_end(
                    pf.fepois, {**pf_kwargs, "collin_tol": tol}
                ),
                collin_tol,
                "sp.fepois",
            )
    except AssertionError as exc:
        raise backend_rejection(exc, pf_kwargs.get("vcov"), entry="sp.fepois") from exc
    except _formula_syntax_errors() as exc:
        raise _formula_rejection(exc, "sp.fepois") from exc
    except (ZeroDivisionError, np.linalg.LinAlgError) as exc:
        translate_backend_failure(exc, "sp.fepois")
        raise
    except _name_lookup_errors() as exc:
        if is_backend_vcov_rejection(exc):
            raise backend_rejection(
                exc, pf_kwargs.get("vcov"), entry="sp.fepois"
            ) from exc
        _raise_if_names_missing(pf_kwargs, exc, "sp.fepois")
        translate_backend_failure(exc, "sp.fepois")
        if not isinstance(exc, ValueError) or "Demeaning failed" not in str(exc):
            raise
        # pyfixest's alternating projections give up on some crossed
        # multi-way designs (five crossed effects on 10^5 rows in a
        # replication) that sp.ppmlhdfe solves; say so instead of leaving
        # the user with a backend message.
        raise NumericalInstability(
            f"sp.fepois: the pyfixest backend could not absorb the fixed "
            f"effects ({exc}).",
            recovery_hint=(
                "Use sp.ppmlhdfe(formula, data=..., absorb=..., cluster=...), "
                "the native PPML-HDFE solver with Stata ppmlhdfe's defaults "
                "(singleton and separation rules); its point estimates and "
                "clustered SEs match ppmlhdfe."
            ),
            diagnostics={"backend": "pyfixest", "formula": fml},
            alternative_functions=["sp.ppmlhdfe"],
        ) from exc

    if hasattr(fit, "all_fitted_models"):
        return _multi_fit_to_results(fit, vcov=None)

    out = _pyfixest_to_econometric_results(fit)
    restore(out, fit, shifts)
    return out


# --------------------------------------------------------------------------- #
#  feglm — GLM with high-dimensional fixed effects
# --------------------------------------------------------------------------- #


@records_call("feglm")
@accepts_aliases(vce="vcov")
@checks_input("feglm", outcome=("fml",))
@records_provenance("sp.feglm")
@normalises_fixest_vcov("feglm")
@markout_clusters
def feglm(
    fml: str,
    data: pd.DataFrame,
    family: str = "gaussian",
    vcov: Optional[Union[str, Dict[str, str]]] = None,
    *,
    cluster: Optional[str] = None,
    wild_reps: int = 9999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    conley_lat: Optional[str] = None,
    conley_lon: Optional[str] = None,
    conley_cutoff: Optional[float] = None,
    backend: str = "auto",
    bias_correction: bool = False,
    missing: MissingPolicy = "drop",
    **kwargs: Any,
) -> Union[EconometricResults, List[EconometricResults]]:
    """
    Estimate GLM (logit, probit, negative binomial, Gaussian) with
    high-dimensional fixed effects.

    Parameters
    ----------
    fml : str
        pyfixest formula.
    data : pd.DataFrame
        Input dataset.
    family : str, default "gaussian"
        GLM family: ``"gaussian"``, ``"logit"``, ``"probit"``, or
        ``"negbin"``: the negative binomial (NB2, variance
        ``mu + mu^2 / theta``) with the fixed effects estimated as
        parameters, as ``fixest::fenegbin`` fits it (not Stata's conditional
        ``xtnbreg, fe``). ``theta`` is estimated jointly; it and its
        standard error are in ``model_info['theta']`` /
        ``model_info['theta_se']`` (fixest lists it as the coefficient
        ``.theta``). Rows its effects fit perfectly (groups with only zero
        outcomes, singletons) are dropped, as fixest does; ``weights=`` are
        likelihood weights. Native engine only: the ``vce=`` options that
        go through pyfixest are refused for it.
    vcov : str or dict, optional
        Variance-covariance estimator (``vce=`` is the canonical alias). Also
        accepts ``vce="CR2"``/``"CR3"``/``"jackknife"`` (with ``cluster=``)
        for the clubSandwich bias-reduced cluster-robust SEs, and
        ``vce="wild"`` (with ``cluster=``) for the restricted score wild
        cluster bootstrap (Kline-Santos 2012; bit-exact vs Stata ``boottest``
        in the enumerated regime).
    cluster : str, optional
        Cluster id column for the extended ``vce=`` menu (also a shorthand
        for one-way ``{"CRV1": cluster}``).
    wild_reps : int, default 9999
        Replications for ``vce="wild"``. When ``2**G <= wild_reps`` the full
        Rademacher grid is enumerated (deterministic).
    wild_weight_type : str, default "rademacher"
        Wild weight distribution (``"rademacher"`` or ``"webb"``).
    seed : int, optional
        RNG seed for sampled (non-enumerated) ``vce="wild"`` draws.
    backend : {'auto', 'pyfixest', 'native'}, default 'auto'
        ``'auto'`` fits ``family='logit'`` / ``'probit'`` on StatsPAI's own
        IRLS engine whenever the call is ``y ~ x1 + ... | fe1 + ...`` with
        numeric regressors, ``vcov`` in ``iid`` / ``hetero`` /
        ``{'CRV1': 'a'}`` / ``{'CRV1': 'a + b'}`` and at most ``weights=``
        among the extra keywords, and through pyfixest otherwise (``family='gaussian'``
        always). The native fit follows ``fixest::feglm``: observations in
        a fixed-effect group whose outcomes are all 0 or all 1 are dropped,
        p-values are normal, and IRLS runs to a relative deviance change of
        1e-10. ``'pyfixest'`` always delegates; ``'native'`` refuses calls
        the native engine cannot fit.
    bias_correction : bool, default False
        With ``family='logit'`` / ``'probit'`` and unit (and period)
        effects, correct the slopes for the incidental-parameter bias
        (order ``1/T`` from unit effects, ``1/N`` from period effects) by
        the analytical correction for strictly exogenous regressors, as
        R ``alpaca::biasCorr(L = 0)`` does, and report the variance at
        the corrected slopes without small-sample factors (alpaca's
        convention): ``vcov`` ``'iid'``, ``'hetero'`` or one-way
        ``{'CRV1': c}``. The uncorrected slopes and the shift are in
        ``model_info['coef_uncorrected']`` / ``['bias_shift']``.
        Unweighted fits with one or two absorbed effects; native engine.
        The correction assumes regressors uncorrelated with past and
        future errors (no lagged outcomes). Bib key:
        ``fernandezval2016individual``.
    **kwargs
        Additional arguments passed to ``pyfixest.feglm()``.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    EconometricResults or list of EconometricResults

    Examples
    --------
    Logit GLM with firm fixed effects:

    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> firm = rng.integers(0, 8, n)
    >>> x1 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.2 + 0.8 * x1)))
    >>> y = (rng.random(n) < p).astype(int)
    >>> df = pd.DataFrame({"y": y, "x1": x1, "firm": firm})
    >>> res = sp.feglm("y ~ x1 | firm", data=df, family="logit")  # doctest: +SKIP
    >>> "x1" in res.params.index  # doctest: +SKIP
    True
    """
    vcov = stata_vce_to_fixest(vcov, function="feglm")
    leverage = _leverage_ssc(vcov, kwargs.get("ssc"))
    if leverage is not None:
        kwargs["ssc"] = leverage
    cluster = _one_variance(vcov, cluster, "sp.feglm")
    _require_hac_ids(vcov, kwargs, data, "feglm")
    # numpy integer arithmetic wraps around silently: I(x**2) on an int16
    # column (what pd.read_stata returns for a Stata int) is garbage.
    fml = r_formula_idioms(fml, fixest_fe=True)
    data = _widen_narrow_integers(data)
    data = _float_generated_fixest(data, fml)
    _reject_silent_varying_slopes(fml)
    if backend not in ("auto", "pyfixest", "native"):
        raise MethodIncompatibility(
            f"feglm: backend must be 'auto', 'pyfixest' or 'native', got {backend!r}."
        )
    check_fixest_input(fml, data, entry="sp.feglm", cluster=cluster)
    if bias_correction and backend == "pyfixest":
        raise MethodIncompatibility(
            "feglm(bias_correction=True) runs on StatsPAI's engine.",
            recovery_hint="Drop backend='pyfixest'.",
        )
    if backend == "pyfixest" and str(family).lower() == "negbin":
        raise MethodIncompatibility(
            "feglm(family='negbin') runs on StatsPAI's engine; pyfixest has "
            "no negative binomial.",
            recovery_hint="Drop backend='pyfixest'.",
        )
    if backend != "pyfixest":
        native = _native_feglm(
            fml,
            data,
            family=family,
            vcov=vcov,
            cluster=cluster,
            extra=kwargs,
            strict=backend == "native",
            bias_correction=bool(bias_correction),
        )
        if native is not None:
            return native

    if isinstance(vcov, str) and vcov.lower() in (
        {"conley"} | _WILD_VCOV | _GLM_BR_VCOV
    ):
        if kwargs.get("weights") is not None:
            raise MethodIncompatibility(
                f"feglm(vce={vcov!r}) does not support weights= — the "
                "extended SE menu (wild / CR2 / CR3 / Conley) is unweighted.",
                recovery_hint="Drop weights= or use cluster= (CRV1).",
            )
        _refuse_unused_ssc(kwargs.get("ssc"), vcov, "sp.feglm")
        spatial = (conley_lat, conley_lon) if vcov.lower() == "conley" else (cluster,)
        data = _complete_menu_rows(fml, data, *spatial)

    # Conley spatial HAC (conleyreg spherical convention).
    if isinstance(vcov, str) and vcov.lower() == "conley":
        return _feglm_conley(
            fml,
            data,
            family_str=family,
            is_pois=False,
            conley_lat=conley_lat,
            conley_lon=conley_lon,
            conley_cutoff=conley_cutoff,
            ssc=None,
            fixef_rm="none",
            collin_tol=_COLLIN_TOL,
            extra=kwargs,
        )

    # Score wild cluster bootstrap p-values (Kline-Santos 2012, boottest-style).
    if isinstance(vcov, str) and vcov.lower() in _WILD_VCOV:
        return _feglm_wild(
            fml,
            data,
            family_str=family,
            cluster=cluster,
            is_pois=False,
            n_boot=wild_reps,
            weight_type=wild_weight_type,
            seed=seed,
            ssc=None,
            fixef_rm="none",
            collin_tol=_COLLIN_TOL,
            extra=kwargs,
        )

    # Bias-reduced cluster SEs (CR2 / CR3 / jackknife) via the clubSandwich glm
    # adjustment on the FE-as-dummies design — matches R clubSandwich exactly.
    if isinstance(vcov, str) and vcov.lower() in _GLM_BR_VCOV:
        return _feglm_bias_reduced(
            fml,
            data,
            vcov.lower(),
            family_str=family,
            cluster=cluster,
            is_pois=False,
            ssc=None,
            fixef_rm="none",
            collin_tol=_COLLIN_TOL,
            extra=kwargs,
        )

    if cluster is not None and vcov is None:
        vcov = {"CRV1": cluster}

    _refuse_bad_weights(data, kwargs.get("weights"), "sp.feglm")
    pf = _check_pyfixest()
    _check_glm_weights(pf.feglm, kwargs.get("weights"))

    data_fit, shifts = shift_data(fml, data, [vcov, kwargs])
    pf_kwargs: Dict[str, Any] = {
        "fml": pf_formula(fml),
        "data": data_fit,
        "family": family,
        **kwargs,
    }
    if vcov is not None:
        pf_kwargs["vcov"] = vcov

    _prefer_compiled_demeaner(pf.feglm, pf_kwargs)
    _know_formula_functions(pf.feglm, pf_kwargs)
    try:
        with _written_fe_order():
            fit = _fit_glm_to_the_end(pf.feglm, pf_kwargs)
    except AssertionError as exc:
        raise backend_rejection(exc, pf_kwargs.get("vcov"), entry="sp.feglm") from exc
    except _formula_syntax_errors() as exc:
        raise _formula_rejection(exc, "sp.feglm") from exc
    except (ZeroDivisionError, np.linalg.LinAlgError) as exc:
        translate_backend_failure(exc, "sp.feglm")
        raise
    except _name_lookup_errors() as exc:
        if is_backend_vcov_rejection(exc):
            raise backend_rejection(
                exc, pf_kwargs.get("vcov"), entry="sp.feglm"
            ) from exc
        _raise_if_names_missing(pf_kwargs, exc, "sp.feglm")
        translate_backend_failure(exc, "sp.feglm")
        raise

    if hasattr(fit, "all_fitted_models"):
        return _multi_fit_to_results(fit, vcov=None)

    out = _pyfixest_to_econometric_results(fit)
    restore(out, fit, shifts)
    return out


# --------------------------------------------------------------------------- #
#  etable — convenience re-export
# --------------------------------------------------------------------------- #


def etable(
    *results: EconometricResults,
    **kwargs: Any,
) -> Any:
    """
    Display a pyfixest-style regression table for StatsPAI results.

    If every result carries a ``_pyfixest_fit`` reference, uses pyfixest's
    native ``etable``. Otherwise returns one row per term with
    ``"coef*** (se)"`` cells, formatted by :func:`sp.regtable` so both tables
    report identical numbers.

    Parameters
    ----------
    *results : EconometricResults
        One or more fitted results.
    **kwargs
        Passed to ``pyfixest.etable()``.

    Returns
    -------
    str or DataFrame

    Examples
    --------
    Side-by-side comparison of nested specifications:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 200
    >>> df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
    ...                    "firm": rng.integers(0, 10, n)})
    >>> df["wage"] = 1.0 + 0.5 * df["x1"] - 0.3 * df["x2"] + rng.normal(0, 0.5, n)
    >>> r1 = sp.regress("wage ~ x1", data=df)
    >>> r2 = sp.regress("wage ~ x1 + x2", data=df)
    >>> tab = sp.etable(r1, r2)  # DataFrame: one coefficient column per model
    >>> list(tab.columns)
    ['(1)', '(2)']

    With ``sp.feols`` fits (requires the ``fixest`` extra), pyfixest's
    native styled table is returned instead:

    >>> f1 = sp.feols("wage ~ x1 | firm", data=df)  # doctest: +SKIP
    >>> f2 = sp.feols("wage ~ x1 + x2 | firm", data=df)  # doctest: +SKIP
    >>> tab = sp.etable(f1, f2)  # doctest: +SKIP

    A list works too: ``sp.etable([r1, r2])``.
    """
    # ``sp.etable([r1, r2])`` used to be read as a single "result" with no
    # ``params`` and returned an empty DataFrame; so did any non-result
    # argument. Both are caller errors that must be visible.
    if len(results) == 1 and isinstance(results[0], (list, tuple)):
        results = tuple(results[0])
    if not results:
        raise TypeError("etable() needs at least one fitted result.")
    not_results = [
        (i + 1, type(r).__name__)
        for i, r in enumerate(results)
        if getattr(r, "params", None) is None and not hasattr(r, "_pyfixest_fit")
    ]
    if not_results:
        # TypeError is the released contract (1.29.0); the message names each
        # offending position and says how to recover.
        which = ", ".join(f"argument {i} ({name})" for i, name in not_results)
        raise TypeError(
            "etable() expects fitted results (e.g. from sp.regress, sp.feols, "
            f"sp.logit); {which} has no coefficients. Recovery: pass only "
            "fitted model results to sp.etable."
        )

    pf_fits = [
        getattr(r, "_pyfixest_fit") for r in results if hasattr(r, "_pyfixest_fit")
    ]

    # pyfixest's styled table only when *every* result is a pyfixest fit; a
    # mixed call used to drop the non-pyfixest columns without a word.
    if pf_fits and len(pf_fits) == len(results):
        pf = _check_pyfixest()
        return pf.etable(pf_fits, **kwargs)

    # Non-pyfixest results: sp.regtable's cells folded into pyfixest's compact
    # "coef (se)" layout, one row per term. One formatter for every table
    # entry point, so stars, rounding and term extraction cannot drift apart.
    from ..output.regression_table import regtable

    table = regtable(*results, **{k: kwargs[k] for k in ("fmt",) if k in kwargs})
    terms = table._resolve_vars(table._all_models_flat())
    frame = table.to_dataframe().iloc[: 2 * len(terms)]
    rows: Dict[str, Dict[str, str]] = {}
    for k, term in enumerate(terms):
        coef, se = frame.iloc[2 * k], frame.iloc[2 * k + 1]
        rows[str(term)] = {
            col: f"{coef[col]} {se[col]}".strip() if coef[col] else ""
            for col in frame.columns
        }
    return pd.DataFrame(rows).T
