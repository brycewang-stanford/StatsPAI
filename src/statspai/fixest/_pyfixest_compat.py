"""Read a pyfixest fit across the 0.60 to 0.70 attribute move.

pyfixest 0.70.0 (released 2026-11-08) moved a fit's state out of private
attributes (``fit._X``, ``fit._df_k``, ``fit._is_iv`` ...) into typed
sub-objects (``fit.within_data``, ``fit.variance_covariance``, ``fit.model``
...) and removed the old names outright: reading one raises
``AttributeError``. Every ``getattr(fit, "_X", None)`` in StatsPAI then
returned the default, so the optional pieces built on them (IV first-stage
F, Sargan and Wu-Hausman; the fixed-effect-aware residual df; the within
design for the SE menu) disappeared without an error.

pip still resolves 0.60 on Python 3.10 (0.70 needs 3.11), so both layouts
are in use. Reads of a removed private name go through :func:`pf_get`,
which tries the 0.70 location first and falls back to the 0.60 attribute.
Names pyfixest 0.70 kept as silent aliases are left as they are.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import re
from typing import Any, Dict, Tuple

from ._formula_calls import _split_top

# old private name -> path of its 0.70 replacement (pyfixest's own
# deprecation registry, ``estimation/models/_deprecated_attributes.py``).
_PATHS: Dict[str, Tuple[str, ...]] = {
    "_X": ("within_data", "design"),
    "_Y": ("within_data", "response"),
    "_Z": ("within_data", "instruments"),
    "_df_k": ("variance_covariance", "df_k"),
    "_df_t": ("variance_covariance", "df_t"),
    "_vcov": ("variance_covariance", "vcov"),
    "_is_iv": ("model", "is_iv"),
    "_f_stat_1st_stage": ("first_stage", "diagnostics", "f_stat"),
    "_model_1st_stage": ("first_stage", "model"),
    "_p_value_1st_stage": ("first_stage", "diagnostics", "p_value"),
    "_vcov_type_detail": ("variance_covariance", "spec", "vcov_type_detail"),
    "_weights_name": ("options", "weights"),
    "_collin_vars": ("collinearity", "dropped_coef_names"),
    "_collin_vars_z": ("collinearity_instruments", "dropped_coef_names"),
}

_MISSING = object()


def pf_get(fit: Any, name: str, default: Any = None) -> Any:
    """``getattr(fit, name, default)`` that also finds the 0.70 location."""
    path = _PATHS.get(name)
    if path is not None:
        obj: Any = fit
        for part in path:
            obj = getattr(obj, part, _MISSING)
            if obj is _MISSING:
                break
        if obj is not _MISSING:
            return obj
    return getattr(fit, name, default)


def pf_set_vcov(fit: Any, vcov: Any) -> None:
    """Replace a fit's coefficient covariance and recompute its inference.

    0.70 keeps the covariance in a frozen ``VarianceCovariance`` dataclass
    and makes ``fit._vcov`` read-only; 0.60 has only ``fit._vcov``.
    """
    cov = getattr(fit, "variance_covariance", None)
    if cov is not None and dataclasses.is_dataclass(cov):
        fit.variance_covariance = dataclasses.replace(cov, vcov=vcov)
    else:
        fit._vcov = vcov
    fit.get_inference()


@functools.lru_cache(maxsize=1)
def _bracket_syntax() -> bool:
    """Whether the installed pyfixest reads ``y ~ x + [d ~ z] | fe``."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        major, minor = version("pyfixest").split(".")[:2]
        return (int(major), int(minor)) >= (0, 70)
    except (PackageNotFoundError, ValueError):
        return False


class _SpelledOut(ast.NodeTransformer):
    """``a | b`` and ``~a`` as the numpy calls they stand for."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.BitOr):
            return node
        return _np_call("bitwise_or", node.left, node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Invert):
            return node
        return _np_call("invert", node.operand)


def _np_call(name: str, *args: ast.expr) -> ast.Call:
    func = ast.Attribute(ast.Name("np", ast.Load()), name, ast.Load())
    return ast.Call(func, list(args), [])


def _without_bar_and_tilde(fml: str) -> str:
    """The formula with no ``|`` or ``~`` inside a function call.

    pyfixest 0.60 cuts a formula at every ``|`` and ``~``, also at those of
    ``I((x > 0) | (g == 1))`` and ``I(~(x > 0))``.
    """
    out, at = [], 0
    for call in re.finditer(r"[A-Za-z_][\w.]*\(", fml):
        if call.start() < at:
            continue
        depth = 0
        for end in range(call.end() - 1, len(fml)):
            depth += {"(": 1, ")": -1}.get(fml[end], 0)
            if depth == 0:
                break
        term = fml[call.start() : end + 1]
        if depth == 0 and re.search(r"[|~]", term):
            try:
                term = ast.unparse(_SpelledOut().visit(ast.parse(term, mode="eval")))
            except SyntaxError:  # left for pyfixest to explain
                pass
        out += [fml[at : call.start()], term]
        at = end + 1
    return "".join(out) + fml[at:]


def pf_formula(fml: str) -> str:
    """A fixest-style formula in the spelling the installed pyfixest wants.

    pyfixest 0.70 deprecates two parts of R fixest's grammar, with an error
    announced for a later release: the instrument part ``y ~ x | fe | d ~ z``
    (now ``y ~ x + [d ~ z] | fe``) and ``f1^f2`` between fixed effects (now
    ``f1:f2``). StatsPAI keeps documenting R's grammar, so it is translated
    here rather than passed on with a warning the caller cannot act on.
    Anything but the well-formed cases is returned unchanged, for pyfixest to
    accept or to explain.
    """
    if not isinstance(fml, str):
        return fml
    if not _bracket_syntax():
        return _without_bar_and_tilde(fml)
    parts = [part.strip() for part in _split_top(fml, "|")]
    if len(parts) < 2 or "" in parts:
        return fml
    main, rest = parts[0], parts[1:]
    if len(_split_top(rest[-1], "~")) == 2 and len(rest) <= 2:
        sides = [side.strip() for side in _split_top(rest.pop(), "~")]
        if "" in sides or any(len(_split_top(part, "~")) > 1 for part in rest):
            return fml
        main = f"{main} + [{sides[0]} ~ {sides[1]}]"
    elif len(rest) != 1:
        return fml
    if rest:
        rest[0] = ":".join(piece.strip() for piece in _split_top(rest[0], "^"))
    return " | ".join([main] + rest)
