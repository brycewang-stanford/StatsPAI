"""Model syntax of :func:`statspai.gsem`: the lavaan statements of
:func:`statspai.path_analysis` with patsy terms for observed covariates."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, NoReturn, Optional, Sequence, Set, Tuple, Union

from ..exceptions import MethodIncompatibility

#: ``None`` (free), ``("fix", value)``, ``("label", name)`` or ``("free",)``
Mod = Optional[Tuple[Any, ...]]

_NAME = r"[^\W\d]\w*"


@dataclass
class GsemSpec:
    """The statements of one model, sorted by kind."""

    #: response -> observed terms of its equation, ``None`` without a ``~`` line
    terms: Dict[str, List[Tuple[str, Mod]]] = field(default_factory=dict)
    #: (response or latent variable, latent variable, modifier)
    paths: List[Tuple[str, str, Mod]] = field(default_factory=list)
    #: latent variable -> observed terms of its equation
    latent_terms: Dict[str, List[Tuple[str, Mod]]] = field(default_factory=dict)
    variances: Dict[str, Mod] = field(default_factory=dict)
    covariances: Dict[Tuple[str, str], Mod] = field(default_factory=dict)
    latent: List[str] = field(default_factory=list)


def _fail(text: str, hint: str) -> NoReturn:
    raise MethodIncompatibility(f"gsem: {text}", recovery_hint=hint)


def split_plus(rhs: str) -> List[str]:
    """Terms at the top level of a sum; a ``- 1`` stays a term of its own."""
    out, depth, cur = [], 0, ""
    for ch in rhs:
        depth += (ch in "([") - (ch in ")]")
        if depth == 0 and ch in "+-":
            if cur.strip():
                out.append(cur.strip())
            cur = "-" if ch == "-" else ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _modifier(term: str, known: Set[str]) -> Tuple[str, Mod]:
    """Split ``2*x`` or ``a*x``; ``x*z`` with both known is an interaction."""
    m = re.fullmatch(rf"([+-]?[\d.]+(?:[eE][+-]?\d+)?|{_NAME})\s*\*\s*(.+)", term)
    if not m or m[1] in known:
        return term, None
    body = m[2].strip()
    try:
        return body, ("fix", float(m[1]))
    except ValueError:
        pass
    if m[1] == "NA":
        return body, ("free",)
    if not re.fullmatch(rf"`?{_NAME}`?", body):
        _fail(
            f"cannot read the term {term!r}: {m[1]!r} is neither a column nor a "
            "latent variable, and a label goes with a single variable.",
            "Write 'a*x' for a label, 'x1*x2' for an interaction of columns.",
        )
    return body, ("label", m[1])


def parse_gsem(
    model: Union[str, Sequence[str]],
    columns: Sequence[str],
    latent: Optional[Union[str, Sequence[str]]],
) -> GsemSpec:
    """Read the statements; ``columns`` are the names of the data."""
    text = model if isinstance(model, str) else "\n".join(model)
    lines = [ln.split("#", 1)[0].strip() for ln in text.replace(";", "\n").splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        _fail("the model is empty.", "Write one equation per line, 'y ~ x + L'.")
    spec = GsemSpec()
    names = [latent] if isinstance(latent, str) else list(latent or [])
    for ln in lines:
        if "=~" in ln:
            names.append(ln.split("=~", 1)[0].strip())
    for nm in names:
        if not re.fullmatch(_NAME, nm):
            _fail(f"{nm!r} is not a valid name for a latent variable.", "Use letters.")
        if nm in columns:
            _fail(
                f"the latent variable {nm!r} is also a column of data.",
                "Rename the latent variable.",
            )
        if nm not in spec.latent:
            spec.latent.append(nm)
    known = set(spec.latent) | set(map(str, columns))
    for ln in lines:
        if "=~" in ln:
            lhs, rhs = (s.strip() for s in ln.split("=~", 1))
            for term in split_plus(rhs):
                var, mod = _modifier(term, known)
                spec.paths.append((var, lhs, mod))
                if var not in spec.latent:
                    spec.terms.setdefault(var, [])
        elif "~~" in ln:
            lhs, rhs = (s.strip() for s in ln.split("~~", 1))
            for term in split_plus(rhs):
                var, mod = _modifier(term, known)
                _covariance_line(spec, lhs, var, mod, ln)
        elif "~" in ln:
            lhs, rhs = (s.strip() for s in ln.split("~", 1))
            for dep in (d.strip() for d in lhs.split("+")):
                _equation(spec, dep, rhs, known)
        else:
            _fail(f"cannot read {ln!r}.", "Expected '~', '=~' or '~~'.")
    for name in spec.terms:
        if name not in columns:
            _fail(
                f"the response {name!r} is neither a column of data nor a latent "
                "variable.",
                "Name latent variables in latent=, or define them with '=~'.",
            )
    if not spec.terms:
        _fail("the model has no observed response.", "Add an equation 'y ~ x + L'.")
    used = {lat for _, lat, _ in spec.paths}
    idle = [nm for nm in spec.latent if nm not in used]
    if idle:
        _fail(
            f"the latent variable(s) {idle} enter no equation.",
            "Add them to an equation, or leave them out of latent=.",
        )
    return spec


def _equation(spec: GsemSpec, dep: str, rhs: str, known: Set[str]) -> None:
    dep = dep.strip("`")
    target = spec.latent_terms if dep in spec.latent else spec.terms
    store = target.setdefault(dep, [])
    for term in split_plus(rhs):
        var, mod = _modifier(term, known)
        if var in spec.latent:
            spec.paths.append((dep, var, mod))
        elif any(re.search(rf"\b{re.escape(v)}\b", var) for v in spec.latent):
            _fail(
                f"a latent variable enters linearly; cannot read {term!r}.",
                "Interactions with a latent variable are not supported.",
            )
        else:
            store.append((var, mod))


def _covariance_line(spec: GsemSpec, a: str, b: str, mod: Mod, line: str) -> None:
    if a == b:
        if a not in spec.latent and a not in spec.terms:
            spec.terms.setdefault(a, [])
        spec.variances[a] = mod
        return
    if a not in spec.latent or b not in spec.latent:
        _fail(
            f"{line!r}: only latent variables can covary.",
            "Give two responses a common latent variable instead.",
        )
    if mod is not None and mod != ("fix", 0.0) and mod != ("free",):
        _fail(
            f"{line!r}: a covariance is free or fixed at zero.",
            "Write 'L ~~ K' or 'L ~~ 0*K'.",
        )
    spec.covariances[(a, b)] = mod
