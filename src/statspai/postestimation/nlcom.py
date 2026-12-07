"""Nonlinear combinations of coefficients by the delta method.

``sp.nlcom(result, "x1 / (1 - x2)")`` evaluates a smooth function of the
estimated coefficients and gives it a standard error from the first-order
expansion ``g(b) ~ g(beta) + G (b - beta)``: ``Var = G V G'`` with ``G`` the
gradient at the estimates. Stata's ``nlcom`` and R's ``car::deltaMethod`` are
the references.

The expression is tokenised and evaluated with its gradient (forward-mode
differentiation) by an operator-precedence loop; nothing is handed to
``eval``, only arithmetic and a short list of functions are accepted, and
the length or nesting of the expression is not bounded by the interpreter's
recursion limit.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from ..exceptions import MethodIncompatibility
from ._covariance import coefficient_scale, require_covariance
from .hypothesis import _params, _resolve_name, _shield_names

__all__ = ["nlcom"]

_B_OPEN = re.compile(r"(?<![A-Za-z0-9_])_b\[")
#: ``[eq]_b[name]`` and ``[eq]name`` (Stata after sureg / reg3 / mlogit);
#: the lookbehind keeps ``_b[a[1]]_b[...]``-style text out of it
_EQ_B = re.compile(r"(?<![A-Za-z0-9_\]])\[([A-Za-z_][\w.]*)\]_b\[([^\[\]]+)\]")
_EQ_NAME = re.compile(r"(?<![A-Za-z0-9_\]])\[([A-Za-z_][\w.]*)\]([A-Za-z_]\w*)")


def _swap_b_references(expression: str, replace: Any) -> str:
    """``expression`` with every ``_b[name]`` replaced by ``replace(name)``.

    The closing bracket is the one that balances the opening one, so a
    name with brackets of its own (``_b[C(race)[T.2]]``) is read whole.
    """
    out: List[str] = []
    pos = 0
    while True:
        found = _B_OPEN.search(expression, pos)
        if found is None:
            out.append(expression[pos:])
            return "".join(out)
        depth, end = 1, found.end()
        while end < len(expression) and depth:
            depth += {"[": 1, "]": -1}.get(expression[end], 0)
            end += 1
        if depth:
            raise MethodIncompatibility(
                f"nlcom({expression!r}): the '_b[' at position "
                f"{found.start()} is never closed.",
                recovery_hint="Write a coefficient as _b[name], closing "
                "every bracket the name opens.",
            )
        out.append(expression[pos : found.start()])
        out.append(replace(expression[found.end() : end - 1]))
        pos = end


_Dual = Tuple[float, np.ndarray]


def _inverse_cdf(dist: Any) -> Tuple[Any, Any]:
    """(value, derivative in p) of a two-argument inverse ``f(df, p)``."""

    def value(df: float, p: float) -> float:
        return float(dist.ppf(p, df))

    def slope(df: float, p: float) -> float:
        return float(1.0 / dist.pdf(dist.ppf(p, df), df))

    return value, slope


#: name -> (value, derivative in the last argument) of the functions of a
#: constant first argument and an expression: Stata's invt(df, p) and
#: invchi2(df, p). The degrees of freedom must not involve a coefficient.
_TWO_ARGUMENT = {
    "invt": _inverse_cdf(sp_stats.t),
    "invchi2": _inverse_cdf(sp_stats.chi2),
}


def _functions() -> Dict[str, Any]:
    """name -> (value, derivative) of the unary functions accepted."""
    return {
        "invnormal": (
            sp_stats.norm.ppf,
            lambda v: 1.0 / sp_stats.norm.pdf(sp_stats.norm.ppf(v)),
        ),
        "exp": (np.exp, np.exp),
        "ln": (np.log, lambda v: 1.0 / v),
        "log": (np.log, lambda v: 1.0 / v),
        "sqrt": (np.sqrt, lambda v: 0.5 / np.sqrt(v)),
        "abs": (np.abs, np.sign),
        "normal": (sp_stats.norm.cdf, sp_stats.norm.pdf),
        "normalden": (sp_stats.norm.pdf, lambda v: -v * sp_stats.norm.pdf(v)),
        "invlogit": (
            lambda v: 1.0 / (1.0 + np.exp(-v)),
            lambda v: np.exp(-v) / (1.0 + np.exp(-v)) ** 2,
        ),
    }


_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<op>\*\*|[-+*/(),]))"
)
#: binding strength: + -, then * /, then a sign, then ** (right to left),
#: as in Python and Stata (``-a**2`` is ``-(a**2)``, ``2**-1`` is 0.5)
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "u+": 3, "u-": 3, "**": 4}


class _NotAnExpression(Exception):
    """The text is not an arithmetic expression (``nlcom`` words the error)."""


def _tokens(text: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    pos, end = 0, len(text.rstrip())
    while pos < end:
        found = _TOKEN.match(text, pos)
        if found is None:
            raise _NotAnExpression(
                f"unexpected {text[pos:].lstrip()[:1]!r} at position {pos}"
            )
        kind = str(found.lastgroup)
        token = found.group(kind)
        if kind in ("number", "name") and out and out[-1][0] in ("number", "name"):
            if found.start(kind) == pos:  # ``2x``, ``1.5.2``: no separator
                raise _NotAnExpression(f"unexpected {token!r} at position {pos}")
        out.append((kind, token))
        pos = found.end()
    return out


def _evaluate(
    text: str, beta: np.ndarray, lookup: Dict[str, int], expression: str
) -> _Dual:
    """Value and gradient of ``text`` at ``beta``.

    An operator-precedence (shunting-yard) evaluation with two explicit
    stacks: nothing recurses, so neither a flat chain of thousands of terms
    (a sample average written out observation by observation) nor deep
    nesting can reach the interpreter's recursion limit. ``ast.parse``,
    used before, builds a tree as deep as the chain is long.
    """
    k = beta.size
    zero = np.zeros(k)
    table = _functions()
    n_args = {name: 1 for name in table}
    for name in _TWO_ARGUMENT:
        n_args[name] = 2

    def bad(what: str) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"nlcom({expression!r}): {what}.",
            recovery_hint="Use + - * / ** (or ^), parentheses, numbers, "
            "coefficient names (or _b[name]) and "
            + ", ".join(sorted(table))
            + ", invt(df, p), invchi2(df, p).",
        )

    values: List[_Dual] = []
    # operators, "(" and ("call", name) markers for an open function call
    pending: List[Any] = []

    def apply(op: str) -> None:
        if op in ("u+", "u-"):
            v, g = values.pop()
            values.append((-v, -g) if op == "u-" else (v, g))
            return
        b, gb = values.pop()
        a, ga = values.pop()
        if op == "+":
            values.append((a + b, ga + gb))
        elif op == "-":
            values.append((a - b, ga - gb))
        elif op == "*":
            values.append((a * b, ga * b + gb * a))
        elif op == "/":
            if b == 0:
                raise bad("division by zero at the estimates")
            values.append((a / b, ga / b - gb * a / b**2))
        else:  # "**"
            if np.any(gb):
                if a <= 0:
                    raise bad("a non-positive base with an estimated exponent")
                value = a**b
                values.append((value, value * (gb * np.log(a) + ga * b / a)))
                return
            if a < 0 and not float(b).is_integer():
                raise bad("a negative base with a fractional power")
            if a == 0 and b < 1 and np.any(ga):
                raise bad("a power below one of a quantity that is zero")
            if a == 0 and b < 0:
                raise bad("a negative power of zero")
            values.append((a**b, ga * b * a ** (b - 1) if np.any(ga) else ga))

    try:
        tokens = _tokens(text)
    except _NotAnExpression as exc:
        # a character outside the grammar (quotes, brackets, comparisons)
        raise bad(f"it is not an arithmetic expression ({exc})") from exc

    def invalid(what: str) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"nlcom({expression!r}) is not a valid expression ({what}).",
            recovery_hint="Write coefficient names that are not plain "
            "identifiers as _b[name].",
        )

    operand_next = True  # an operand (or a sign) is expected
    n_tok = len(tokens)
    for position, (kind, token) in enumerate(tokens):
        if operand_next:
            if kind == "number":
                values.append((float(token), zero))
                operand_next = False
            elif kind == "name":
                opens = position + 1 < n_tok and tokens[position + 1] == ("op", "(")
                if opens:
                    if token not in n_args:
                        raise bad(f"function {token!r} is not available")
                    # ("call", name, number of arguments read so far)
                    pending.append(("call", token, 1))
                else:
                    if token not in lookup:
                        raise bad(f"unknown coefficient {token!r}")
                    grad = zero.copy()
                    grad[lookup[token]] = 1.0
                    values.append((float(beta[lookup[token]]), grad))
                    operand_next = False
            elif token == "(":
                pending.append("(")
            elif token in ("+", "-"):
                pending.append("u" + token)
            else:
                raise invalid(f"unexpected {token!r}")
            continue
        if kind != "op" or token == "(":
            raise invalid(f"an operator is missing before {token!r}")
        if token == ",":
            while pending and pending[-1] != "(":
                apply(pending.pop())
            if len(pending) < 2 or not isinstance(pending[-2], tuple):
                raise bad("a ',' outside the arguments of a function")
            _, fname, seen = pending[-2]
            if seen >= n_args[fname]:
                raise bad(f"{fname}() takes {n_args[fname]} argument(s)")
            pending[-2] = ("call", fname, seen + 1)
            operand_next = True
            continue
        if token == ")":
            while pending and pending[-1] != "(":
                apply(pending.pop())
            if not pending:
                raise invalid("unmatched ')'")
            pending.pop()
            if pending and isinstance(pending[-1], tuple):
                _, name, seen = pending.pop()
                if seen != n_args[name]:
                    raise bad(f"{name}() takes {n_args[name]} argument(s), got {seen}")
                v, g = values.pop()
                if name in _TWO_ARGUMENT:
                    first, g_first = values.pop()
                    if np.any(g_first):
                        raise bad(
                            f"the degrees of freedom of {name}() must not "
                            "involve a coefficient"
                        )
                    f2, df2 = _TWO_ARGUMENT[name]
                    with np.errstate(all="ignore"):
                        value, slope = f2(first, v), df2(first, v)
                    if not np.isfinite(value) or not np.isfinite(slope):
                        raise bad(f"{name}() is not defined at the estimates")
                    values.append((value, g * slope))
                    continue
                f, df = table[name]
                with np.errstate(all="ignore"):
                    value, slope = float(f(v)), float(df(v))
                if not np.isfinite(value) or not np.isfinite(slope):
                    raise bad(f"{name}() is not defined at the estimates")
                values.append((value, g * slope))
            continue
        rank = _PRECEDENCE[token]
        while (
            pending
            and isinstance(pending[-1], str)
            and pending[-1] != "("
            and (
                _PRECEDENCE[pending[-1]] > rank
                or (_PRECEDENCE[pending[-1]] == rank and token != "**")
            )
        ):
            apply(pending.pop())
        pending.append(token)
        operand_next = True
    if operand_next:
        raise invalid("it is empty or ends in an operator" if tokens else "it is empty")
    while pending:
        op = pending.pop()
        if not isinstance(op, str) or op == "(":
            raise invalid("'(' was never closed")
        apply(op)
    return values[0]


def _posted_estimates(b: Any, V: Any) -> Any:
    """A minimal fitted-model object from estimates ``b`` and covariance ``V``.

    Stata's ``ereturn post b V``: what ``nlcom`` needs is the coefficient
    vector with its names and their covariance matrix.
    """
    from ..core.results import EconometricResults

    if isinstance(b, pd.Series):
        params = b.astype(float)
    elif isinstance(b, dict):
        params = pd.Series(b, dtype=float)
    else:
        arr = np.asarray(b, dtype=float).ravel()
        if not isinstance(V, pd.DataFrame):
            raise MethodIncompatibility(
                "nlcom((b, V)): b has no coefficient names; pass b as a "
                "pandas Series or a dict, or V as a DataFrame labelled with "
                "the names.",
                recovery_hint='e.g. b = pd.Series({"mu": 0.01, "sigma": 0.1}).',
            )
        params = pd.Series(arr, index=[str(c) for c in V.columns])
    params.index = [str(n) for n in params.index]
    names = list(params.index)
    if len(set(names)) != len(names):
        raise MethodIncompatibility(
            "nlcom((b, V)): the coefficient names are not unique.",
            recovery_hint="Give every coefficient its own name.",
            diagnostics={"names": names},
        )
    if isinstance(V, pd.DataFrame):
        rows = [str(r) for r in V.index]
        cols = [str(c) for c in V.columns]
        if sorted(rows) != sorted(names) or sorted(cols) != sorted(names):
            raise MethodIncompatibility(
                "nlcom((b, V)): the rows and columns of V must carry the "
                "names of b.",
                recovery_hint="Label V with b's names, or pass V as an array "
                "in b's order.",
                diagnostics={"b": names, "V_rows": rows, "V_columns": cols},
            )
        frame = V.copy()
        frame.index, frame.columns = rows, cols
        Vm = frame.loc[names, names].to_numpy(dtype=float)
    else:
        Vm = np.asarray(V, dtype=float)
    k = len(names)
    if Vm.shape != (k, k):
        raise MethodIncompatibility(
            f"nlcom((b, V)): V is {Vm.shape} but b has {k} coefficients.",
            recovery_hint="Pass a k x k covariance matrix in b's order.",
            diagnostics={"V_shape": list(Vm.shape), "k": k},
        )
    if not (np.isfinite(Vm).all() and np.isfinite(params.to_numpy()).all()):
        raise MethodIncompatibility(
            "nlcom((b, V)): b or V contains NaN or infinite values.",
            recovery_hint="Pass finite estimates and covariances.",
        )
    scale = max(float(np.max(np.abs(Vm))), 1e-300)
    if not np.allclose(Vm, Vm.T, rtol=0.0, atol=1e-10 * scale):
        raise MethodIncompatibility(
            "nlcom((b, V)): V is not symmetric.",
            recovery_hint="Pass a covariance matrix (symmetric, positive "
            "semi-definite).",
        )
    if float(np.linalg.eigvalsh((Vm + Vm.T) / 2).min()) < -1e-10 * scale:
        raise MethodIncompatibility(
            "nlcom((b, V)): V is not positive semi-definite.",
            recovery_hint="Pass a covariance matrix (symmetric, positive "
            "semi-definite).",
        )
    return EconometricResults(
        params=params,
        std_errors=pd.Series(np.sqrt(np.diag(Vm)), index=names),
        model_info={"model_type": "posted estimates (b, V)"},
        data_info={"var_cov": Vm},
    )


def nlcom(result: Any, expression: str, alpha: float = 0.05) -> Dict[str, Any]:
    """Nonlinear combination of coefficients with a delta-method standard error.

    Equivalent to Stata's ``nlcom`` and R's ``car::deltaMethod``. For a
    linear combination use :func:`lincom`, whose inference is exact given
    the covariance matrix.

    Parameters
    ----------
    result : EconometricResults, CausalResult or (b, V)
        Fitted model with ``.params`` and a covariance matrix. After
        ``irr=True`` the names refer to the coefficients ``b``, not
        ``exp(b)``, as in Stata. A pair ``(b, V)`` posts estimates made
        elsewhere, as Stata's ``ereturn post b V`` or R's
        ``car::deltaMethod(b, g, vcov.)``: ``b`` a pandas Series or dict
        of named estimates, ``V`` their covariance matrix (a DataFrame
        labelled with the names, or an array in ``b``'s order; symmetric
        and positive semi-definite).
    expression : str
        A function of the coefficients, written with their names or with
        ``_b[name]`` (required when a name is not a plain identifier, such
        as ``_b[C(race)[T.2]]`` or Stata's ``_b[2.race]``). ``_cons`` names
        the intercept. A name that is not an identifier may also be
        written as it is (``"-age / (2 * I(age ** 2))"``; blanks inside it
        do not matter), as in :func:`lincom`. Operators ``+ - * / **``
        (``^`` is read as a power),
        parentheses, numbers and the functions ``exp``, ``ln`` / ``log``,
        ``sqrt``, ``abs``, ``normal``, ``normalden``, ``invnormal``,
        ``invlogit``, and Stata's ``invt(df, p)`` and ``invchi2(df, p)``
        (quantiles of the t and chi-squared distributions; ``df`` must not
        involve a coefficient).

        - ``"x1 / x2"`` — a ratio of two coefficients
        - ``"x / (1 - L_y)"`` — the long-run effect in a partial-adjustment
          model ``y = a + b x + c L.y``
        - ``"-x1 / (2 * x1sq)"`` — the turning point of a quadratic
        - ``"exp(x1) - 1"`` — a semi-elasticity as a percentage change
        - ``"mu + sigma * invnormal(0.05)"`` — a normal 5% quantile (VaR)
    alpha : float, default 0.05
        ``1 - alpha`` is the confidence level.

    Returns
    -------
    dict
        ``estimate``, ``se``, ``statistic`` (and ``z``), ``pvalue``, ``ci``,
        ``distribution`` (always ``"z"``: the approximation is asymptotic,
        as in Stata), ``gradient`` (a Series over the coefficients) and
        ``expression``.

    Raises
    ------
    MethodIncompatibility
        An unknown coefficient or function, a syntax error, an expression
        with no coefficients, or one not defined at the estimates.

    Notes
    -----
    The delta method is a first-order approximation. For a ratio whose
    denominator is not well separated from zero it can be poor, and the
    interval is symmetric where the sampling distribution is not; a
    Fieller interval or the bootstrap is then the better tool. The Wald
    test of a nonlinear hypothesis is also not invariant to how the
    hypothesis is written.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> y = 1.0 + 2.0 * x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    >>> fit = sp.regress("y ~ x1 + x2", data=df)
    >>> out = sp.nlcom(fit, "x1 / x2")
    >>> bool(out["ci"][0] < 4.0 < out["ci"][1])
    True
    >>> sorted(out)  # doctest: +NORMALIZE_WHITESPACE
    ['ci', 'distribution', 'estimate', 'expression', 'gradient',
     'pvalue', 'se', 'statistic', 'z']

    Estimates posted from elsewhere (Stata ``ereturn post b V``):

    >>> b = pd.Series({"mu": 0.01, "sigma": 0.1})
    >>> V = np.diag([0.1**2 / 100, 0.1**2 / 200])
    >>> var = sp.nlcom((b, V), "mu + sigma * invnormal(0.05)")
    >>> round(var["estimate"], 6)
    -0.154485
    """
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"nlcom: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="alpha is 1 minus the confidence level, e.g. 0.05.",
        )
    if isinstance(result, tuple) and len(result) == 2:
        result = _posted_estimates(*result)
    result = coefficient_scale(result)
    params = _params(result)
    beta = params.to_numpy(dtype=float)
    names: List[str] = [str(n) for n in params.index]

    # _b[...] may hold any coefficient name; swap each for an identifier
    lookup: Dict[str, int] = {}

    def placeholder(name: str) -> str:
        position = _resolve_name(name.strip(), params, expression)
        key = f"_coef_{position}_"
        lookup[key] = position
        return key

    # Stata's multi-equation spelling [eq]_b[name] / [eq]name is the
    # coefficient StatsPAI labels eq:name
    spelled = _EQ_B.sub(r"_b[\1:\2]", expression)
    spelled = _EQ_NAME.sub(r"_b[\1:\2]", spelled)
    text = _swap_b_references(spelled, placeholder)
    # names that are not identifiers (``I(age ** 2)``, ``C(g)[T.2]``,
    # ``x:z``) may be written without _b[], as lincom accepts them: each
    # verbatim occurrence becomes a plain token, longest name first
    text, shielded = _shield_names(text, params)
    for position, token in enumerate(shielded.index):
        if token != names[position]:
            lookup[str(token)] = position
    text = text.replace("^", "**")
    for position, name in enumerate(names):
        if name.isidentifier():
            lookup.setdefault(name, position)
    for alias in ("_cons", "Intercept", "const"):
        if alias.isidentifier() and alias not in lookup:
            try:
                lookup[alias] = _resolve_name(alias, params, expression)
            except MethodIncompatibility:
                pass
    estimate, gradient = _evaluate(text.strip(), beta, lookup, expression)
    if not np.any(gradient):
        raise MethodIncompatibility(
            f"nlcom({expression!r}) contains no coefficients.",
            recovery_hint=f"Available terms: {names}.",
        )
    V = require_covariance(result, gradient.reshape(1, -1), f"nlcom({expression!r})")
    se = float(np.sqrt(max(float(gradient @ V @ gradient), 0.0)))
    statistic = estimate / se if se > 0 else float("nan")
    crit = float(sp_stats.norm.ppf(1 - alpha / 2))
    return {
        "estimate": float(estimate),
        "se": se,
        "statistic": statistic,
        "z": statistic,
        "distribution": "z",
        "pvalue": float(2 * sp_stats.norm.sf(abs(statistic))),
        "ci": (estimate - crit * se, estimate + crit * se),
        "gradient": pd.Series(gradient, index=params.index),
        "expression": expression,
    }
