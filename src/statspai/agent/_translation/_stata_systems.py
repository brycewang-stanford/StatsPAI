"""Translations of the system estimators ``reg3`` and ``sureg``.

``reg3 (y1 p x1 x2) (y2 p x3), exog(z) endog(p)`` is ``sp.three_sls``
(``ireg3`` is its ``method="iterative"``);
``sureg (y1 x1 x2) (y2 x2 x3)`` (and ``reg3, sure``) is ``sp.sureg``.

Equations are read as Stata's ``[R] reg3`` describes them: ``([eqname:]
depvar varlist)`` or ``([eqname:] depvar(s) = varlist)``; an equation is
named after its dependent variable unless it has a name. In ``reg3`` every
dependent variable is endogenous, ``endog()`` adds more, and the
instruments are all other variables of the system plus ``exog()``, or
exactly ``inst()`` when it is given. With those rules the translation of
``reg3 (y1 p x1 x2) (y2 p x3), exog(z) endog(p) constraints(1 2)`` gives
Stata 18's coefficients and covariance to 1e-10
(``tests/test_stata_translation_systems.py``, the frozen
``gmm_system_stata.csv``).

``constraints(#)`` refers to ``constraint define`` lines; ``sp.stata``
writes their text into the option before the handler sees it (as for
``cnsreg``), a single translated line that still holds a number is refused.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ._stata import _emit, _emit_error
from ._stata_lexer import StataCommand

__all__ = ["HANDLERS", "LITERAL", "parse_equations"]

_NAME = re.compile(r"[^\W\d]\w*\Z")


def parse_equations(
    text: str, command: str
) -> Tuple[Optional[str], List[Tuple[str, str, List[str]]]]:
    """``(name, depvar, regressors)`` of each parenthesised equation.

    Returns ``(error, equations)``. ``(y1 y2 = x)`` gives one equation per
    dependent variable, as Stata does.
    """
    out: List[Tuple[str, str, List[str]]] = []
    depth, start = 0, -1
    groups: List[str] = []
    rest = []
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return f"{command}: unbalanced parentheses in {text!r}", []
            if depth == 0:
                groups.append(text[start:i])
        elif depth == 0 and not ch.isspace():
            rest.append(ch)
    if depth != 0:
        return f"{command}: unbalanced parentheses in {text!r}", []
    if rest:
        return (
            f"{command}: text outside the equations ({''.join(rest)!r}); write "
            "every equation in parentheses",
            [],
        )
    if len(groups) < 2:
        return f"{command}: a system needs at least two equations", []
    for group in groups:
        body, comma, eq_opts = group.partition(",")
        if comma and eq_opts.strip():
            return (
                f"{command}: equation options ({eq_opts.strip()!r}) are not "
                "translated; sp.three_sls / sp.sureg give every equation a "
                "constant",
                [],
            )
        name = None
        if ":" in body:
            name, _, body = body.partition(":")
            name = name.strip()
            if not _NAME.match(name):
                return f"{command}: equation name {name!r} is not a name", []
        if "=" in body:
            left, _, right = body.partition("=")
            deps, rhs = left.split(), right.split()
        else:
            words = body.split()
            deps, rhs = words[:1], words[1:]
        words = deps + rhs
        bad = [w for w in words if not _NAME.match(w)]
        if bad:
            return (
                f"{command}: {bad} are not plain variable names (factor "
                "variables, operators and wildcards are not translated); "
                "create the columns first",
                [],
            )
        if not deps:
            return f"{command}: an equation without a dependent variable", []
        if name is not None and len(deps) > 1:
            return f"{command}: a named equation has one dependent variable", []
        for dep in deps:
            out.append((name or dep, dep, list(rhs)))
    names = [eq[0] for eq in out]
    if len(set(names)) != len(names):
        return f"{command}: two equations have the same name {names}", []
    return None, out


def _constraints(cmd: StataCommand, args: Dict[str, Any]) -> Optional[str]:
    raw = cmd.options.get("constraints")
    if raw is None:
        return None
    if re.fullmatch(r"[\d\s/-]+", str(raw)):
        return (
            f"{cmd.command}: constraints({raw}) refers to `constraint define` "
            "lines that are not part of this command; sp.stata reads them "
            "when they come first"
        )
    args["constraints"] = [p.strip() for p in str(raw).split("|") if p.strip()]
    return None


def _common(cmd: StataCommand, args: Dict[str, Any], notes: List[str]) -> Optional[str]:
    """``dfk``, ``small``, ``constraints()``, ``level()``; display options.
    The text of an error, or ``None``."""
    opts = cmd.options
    if "[" in " ".join(cmd.varlist):
        return (
            f"{cmd.command}: weights are not translated (sp.three_sls and "
            "sp.sureg take no weights)"
        )
    if "dfk" in opts:
        args["dfk"] = True
    if "dfk2" in opts:
        return f"{cmd.command}: dfk2 is not translated (sp has dfk only)"
    if "small" in opts:
        args["small"] = True
    err = _constraints(cmd, args)
    if err is not None:
        return err
    level = opts.get("level")
    if level:
        try:
            args["alpha"] = round(1 - float(level) / 100, 10)
        except ValueError:
            return f"{cmd.command}: level({level}) is not a number"
    return None


def _call(tool: str, args: Dict[str, Any]) -> str:
    pairs = [f"equations={args['equations']!r}", "data=df"] + [
        f"{k}={v!r}" for k, v in args.items() if k != "equations"
    ]
    return f"sp.{tool}({', '.join(pairs)})"


def _h_reg3(cmd: StataCommand) -> Dict[str, Any]:
    """``reg3 (eq) (eq) ... [, exog() endog() inst() 2sls sure ols ...]``."""
    err, eqs = parse_equations(" ".join(cmd.varlist), "reg3")
    if err is not None:
        return _emit_error(err, command="reg3", suggestions=["three_sls"])
    opts = cmd.options
    for refused, why in (
        ("allexog", "every right-hand-side variable exogenous"),
        ("mvreg", "the mvreg small-sample covariance"),
    ):
        if refused in opts:
            return _emit_error(
                f"reg3: {refused} ({why}) is not translated",
                command="reg3",
                suggestions=["three_sls", "sureg"],
            )
    args: Dict[str, Any] = {}
    notes: List[str] = []
    if "sure" in opts or "ols" in opts:
        # reg3, sure is sureg; reg3, ols is equation-by-equation OLS
        args["equations"] = {name: (dep, rhs) for name, dep, rhs in eqs}
        if "ols" in opts:
            args["method"] = "ols"
        elif "ireg3" in opts:
            args["method"] = "iterative"
        err = _common(cmd, args, notes)
        if err is not None:
            return _emit_error(err, command="reg3", suggestions=["sureg"])
        return _emit(
            "sureg",
            args,
            _call("sureg", args),
            notes,
            semantics=["reg3, sure / ols: no instruments, sp.sureg."],
        )
    deps = [dep for _, dep, _ in eqs]
    endog = list(dict.fromkeys(deps + (opts.get("endog") or "").split()))
    inst_opt = (opts.get("inst") or "").split()
    exog_opt = (opts.get("exog") or "").split()
    if inst_opt and exog_opt:
        return _emit_error(
            "reg3: inst() and exog() together are not allowed (Stata r(198))",
            command="reg3",
            suggestions=["three_sls"],
        )
    system_exog = [v for _, _, rhs in eqs for v in rhs if v not in endog] + exog_opt
    instruments = list(dict.fromkeys(inst_opt or system_exog))
    equations = {
        name: (dep, [v for v in rhs if v not in endog], [v for v in rhs if v in endog])
        for name, dep, rhs in eqs
    }
    args["equations"] = equations
    args["instruments"] = instruments
    if "2sls" in opts:
        args["method"] = "2sls"
    elif "ireg3" in opts:
        args["method"] = "iterative"
        # iter() is the shortest spelling Stata takes
        given = [k for k in ("iterate", "iterat", "itera", "iter") if k in opts]
        if given:
            steps = str(opts.get(given[0])).strip()
            if not steps.isdigit():
                return _emit_error(
                    f"reg3: iterate({steps}) is not a number of iterations",
                    command="reg3",
                    suggestions=["three_sls"],
                )
            # iterate(0) stops after one step, as iterate(1) does
            args["maxiter"] = max(int(steps), 1)
    err = _common(cmd, args, notes)
    if err is not None:
        return _emit_error(err, command="reg3", suggestions=["three_sls"])
    semantics = [
        "Endogenous: every dependent variable"
        + (f" and endog({opts.get('endog')})" if opts.get("endog") else "")
        + "; instruments: "
        + ("inst()" if inst_opt else "the other variables of the system"
           + (" and exog()" if exog_opt else "")),
    ]  # fmt: skip
    return _emit(
        "three_sls", args, _call("three_sls", args), notes, semantics=semantics
    )


def _h_sureg(cmd: StataCommand) -> Dict[str, Any]:
    """``sureg (eq) (eq) ... [, isure dfk small constraints() corr]``."""
    err, eqs = parse_equations(" ".join(cmd.varlist), "sureg")
    if err is not None:
        return _emit_error(err, command="sureg", suggestions=["sureg"])
    args: Dict[str, Any] = {"equations": {name: (dep, rhs) for name, dep, rhs in eqs}}
    if "isure" in cmd.options:
        args["method"] = "iterative"
    notes: List[str] = []
    err = _common(cmd, args, notes)
    if err is not None:
        return _emit_error(err, command="sureg", suggestions=["sureg"])
    return _emit("sureg", args, _call("sureg", args), notes)


HANDLERS = {"reg3": _h_reg3, "sureg": _h_sureg}
#: handlers that read their own varlist (parenthesised equations)
LITERAL = frozenset(HANDLERS.values())
