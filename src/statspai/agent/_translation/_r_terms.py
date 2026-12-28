"""R expressions inside a model formula, written the way ``sp`` formulas read them.

A formula here takes R's operators, ``factor()``, ``I()``, ``log()`` and the like as
they are. The rest of R does not evaluate in Python (``%in%``, ``ifelse``,
``as.numeric``, ``&``), or does with another meaning: ``&`` binds tighter than
``==``, and ``x^2`` outside ``I()`` is ``x`` in ``lm`` and a square in ``fixest``.

:func:`rewrite_formula` parses the formula with R's grammar and replaces only the
pieces that need it, so a formula without any comes back as it was written. What has
no counterpart raises :class:`RTermError`; the caller turns that into a refusal.

Evidence: ``tests/reference_parity/test_r_formula_terms_parity.py``.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

__all__ = [
    "RTermError",
    "data_restriction",
    "read_formula_arguments",
    "removed_columns",
    "rewrite_formula",
    "rewrite_value",
    "row_filter",
]


class RTermError(ValueError):
    """The R expression has no counterpart in a formula of ``sp``."""


class _Unreadable(RTermError):
    """Not an expression this reader knows; the text is passed on as it is."""


_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?L?)"
    r"|(?P<str>\"[^\"]*\"|'[^']*')"
    r"|(?P<name>(?:[^\W\d]|\.)[\w.]*(?:::(?:[^\W\d]|\.)[\w.]*)?|`[^`]+`)"
    r"|(?P<op>%[^%\s]*%|\|\||&&|<=|>=|==|!=|\*\*|\[\[|\]\]|[-+*/^:()\[\],~|&!<>=$])"
    r")"
)

# R's operators from loose to tight; the unary ones are handled where they occur
_LEVEL = {"~": 1, "|": 2, "||": 2, "&": 3, "&&": 3}
_LEVEL.update({op: 5 for op in ("==", "!=", "<", ">", "<=", ">=")})
_LEVEL.update({"+": 6, "-": 6, "*": 7, "/": 7, ":": 9, "^": 11, "**": 11})
_NOT, _SPECIAL, _MINUS = 4, 8, 10


class _Node(NamedTuple):
    kind: str  # num str name call index unary binary paren
    text: str  # operator, name or literal
    args: Tuple[Any, ...]
    start: int
    end: int
    names: Tuple[Optional[str], ...] = ()


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: List[Tuple[str, str, int, int]] = []
        at = 0
        while text[at:].strip():
            m = _TOKEN.match(text, at)
            if m is None:
                raise _Unreadable(f"could not read {text[at:].strip()[:30]!r}")
            kind = str(m.lastgroup)
            self.tokens.append((kind, m.group(kind), m.start(kind), m.end(kind)))
            at = m.end()
        self.i = 0

    def peek(self) -> str:
        if self.i >= len(self.tokens):
            return ""
        kind, text = self.tokens[self.i][:2]
        return text if kind == "op" else ""

    def take(self, op: Optional[str] = None) -> Tuple[str, str, int, int]:
        if self.i >= len(self.tokens) or (op is not None and self.peek() != op):
            raise _Unreadable(f"could not read the formula {self.text!r}")
        self.i += 1
        return self.tokens[self.i - 1]

    def parse(self) -> _Node:
        node = self.expression(0)
        if self.i != len(self.tokens):
            raise _Unreadable(f"could not read the formula {self.text!r}")
        return node

    def expression(self, floor: int) -> _Node:
        left = self.prefix()
        while True:
            op = self.peek()
            level = _SPECIAL if op.startswith("%") else _LEVEL.get(op)
            if level is None or level < floor:
                return left
            self.take()
            # ^ associates to the right, and takes a unary minus on its right
            right = self.expression(_MINUS if level == 11 else level + 1)
            left = _Node("binary", op, (left, right), left.start, right.end)

    def prefix(self) -> _Node:
        op = self.peek()
        if op in ("-", "+", "!", "~"):
            start = self.take()[2]
            inner = self.expression({"!": _NOT, "~": 2}.get(op, _MINUS))
            return _Node("unary", op, (inner,), start, inner.end)
        if op == "(":
            start = self.take()[2]
            inner = self.expression(0)
            return _Node("paren", "(", (inner,), start, self.take(")")[3])
        kind, text, start, end = self.take()
        if kind == "op":
            raise _Unreadable(f"could not read the formula {self.text!r}")
        node = _Node(kind, text, (), start, end)
        while self.peek() in ("(", "[", "[[", "$"):
            if self.peek() == "$":  # df$x is the column x
                self.take()
                kind, text, _, end = self.take()
                if kind != "name" or node.kind != "name" or node.names:
                    raise _Unreadable(f"could not read the formula {self.text!r}")
                node = _Node("name", text, (), start, end, ("$",))
            elif self.peek() == "(":
                args, names, end = self.arguments()
                node = _Node("call", node.text, args, start, end, names)
            else:  # fixest's fe[slope] and fe[[slope]]: left alone
                close = {"[": "]", "[[": "]]"}[self.take()[1]]
                inner = self.expression(0)
                while self.peek() == ",":
                    self.take()
                    inner = self.expression(0)
                node = _Node("index", close, (node, inner), start, self.take(close)[3])
        return node

    def arguments(self) -> Tuple[Tuple[_Node, ...], Tuple[Optional[str], ...], int]:
        self.take("(")
        args: List[_Node] = []
        names: List[Optional[str]] = []
        while self.peek() != ")":
            name = None
            ahead = self.tokens[self.i + 1 : self.i + 2]
            if ahead and ahead[0][:2] == ("op", "="):
                name = self.take()[1]
                self.take("=")
            args.append(self.expression(0))
            names.append(name)
            if self.peek() != ")":
                self.take(",")
        return tuple(args), tuple(names), self.take(")")[3]


# ----------------------------------------------------- values, inside I() or f()
_KEEP = frozenset("I log exp sqrt abs log2 log10 log1p expm1".split())
_NUMPY = {
    **{f: f for f in "sin cos tan sinh cosh tanh floor sign".split()},
    **{"ceiling": "ceil", "trunc": "trunc", "asin": "arcsin", "acos": "arccos"},
    **{"atan": "arctan", "as.integer": "trunc"},
    **{"asinh": "arcsinh", "acosh": "arccosh", "atanh": "arctanh"},
}
_REDUCE = {"mean": "mean()", "median": "median()", "min": "min()", "max": "max()"}
_REDUCE.update({"sd": "std()", "var": "var()", "sum": "sum()"})
_CONSTANT = {"TRUE": "True", "T": "True", "FALSE": "False", "F": "False"}
_CONSTANT.update({"pi": "np.pi", "Inf": "np.inf", "NULL": "None", "NA": "np.nan"})
_COMPARE = ("==", "!=", "<", ">", "<=", ">=")
_LOGICAL = ("&", "&&", "|", "||", "!", "%in%")

# Functions of base R and stats that analysts write in formulas and that need the
# whole column in R's own way
_REFUSED = {
    "interaction": "build the crossed factor as a column",
    "quantile": "compute the quantile first",
    "ave": "compute the group value as a column",
    "lag": "build the lag as a column within the unit",
    "lead": "build the lead as a column within the unit",
    "diff": "build the difference as a column within the unit",
    "cumsum": "build it as a column",
    "rank": "build it as a column",
    "paste": "build it as a column",
    "nchar": "build it as a column",
    "case_when": "build it as a column",
    "ntile": "build it as a column",
    "as.logical": "compare with a value instead",
    "log.wt": "write the logarithm out",
}


def _is_logical(node: _Node) -> bool:
    if node.kind == "paren":
        return _is_logical(node.args[0])
    if node.kind == "call":
        return node.text == "is.na"
    return node.kind in ("binary", "unary") and node.text in _COMPARE + _LOGICAL


def _columns(node: _Node) -> List[str]:
    """Columns whose missing value makes the expression missing in R."""
    if node.kind == "name":
        return [] if node.text in _CONSTANT else [node.text]
    if node.kind == "call" and node.text == "is.na" or node.text == "%in%":
        return []
    found: List[str] = []
    for arg in node.args:
        found += [c for c in _columns(arg) if c not in found]
    return found


def _named(node: _Node, formals: Tuple[str, ...]) -> Dict[str, _Node]:
    """The arguments of a call under R's names for them."""
    free = [f for f in formals if f not in node.names]
    out: Dict[str, _Node] = {}
    for arg, name in zip(node.args, node.names):
        if name is None:
            if not free:
                raise RTermError(f"{node.text}() has more arguments than expected")
            name = free.pop(0)
        if name not in formals:
            raise RTermError(f"{node.text}({name} =) inside a formula")
        out[name] = arg
    return out


def _literal(node: _Node) -> str:
    """A level or number written out: ``2``, ``"2"``, ``-1``, ``"a"``."""
    if (
        node.kind == "unary"
        and node.text == "-"
        and (node.args[0].kind == "num" or node.args[0].text == "Inf")
    ):
        return "-" + _literal(node.args[0])
    if node.kind == "num":
        return node.text.rstrip("L")
    if node.kind == "str":
        inside = node.text[1:-1]
        return inside if re.fullmatch(r"-?\d+(\.\d+)?", inside) else repr(inside)
    if node.kind == "name" and node.text in _CONSTANT:
        return _CONSTANT[node.text]
    raise RTermError("a level or a break has to be written out as a constant")


def _vector(node: _Node) -> List[str]:
    if node.kind == "call" and node.text == "c":
        return [_literal(a) for a in node.args]
    if node.kind == "binary" and node.text == ":":
        low, high = (_literal(a) for a in node.args)
        if re.fullmatch(r"-?\d+", low) and re.fullmatch(r"-?\d+", high):
            step = 1 if int(low) <= int(high) else -1
            return [str(k) for k in range(int(low), int(high) + step, step)]
    return [_literal(node)]


def _enclosed(word: str) -> bool:
    """Whether the first parenthesis closes at the last character."""
    depth = 0
    for i, ch in enumerate(word):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if depth == 0:
            return i == len(word) - 1
    return False


def _wrap(word: str) -> str:
    return word if re.fullmatch(r"[\w.]+", word) else f"({word})"


def _open_test(node: _Node) -> bool:
    """A condition R can decide although a column of it is missing: ``FALSE & NA``
    is ``FALSE``, ``TRUE | NA`` is ``TRUE``."""
    if node.kind == "call" and node.text == "is.na":
        return True
    if node.kind == "binary" and node.text in ("&", "&&", "|", "||"):
        return True
    return any(_open_test(a) for a in node.args)


def _missing(test: _Node) -> str:
    """Keeps a row whose condition is missing out of the sample. The rows of a
    compound condition are found by the formula itself (core/_formula_missing.py)."""
    if _open_test(test):
        return ""
    return "".join(f" + 0 * {c}" for c in _columns(test))


def _value(node: _Node) -> str:
    """One R expression as Python, with R's precedence and missing values."""
    kind, text, args = node.kind, node.text, node.args
    if kind == "num":
        return text.rstrip("L")
    if kind == "str":
        return repr(text[1:-1])
    if kind == "name":
        if text in _CONSTANT:
            return _CONSTANT[text]
        if not text.isidentifier():
            raise RTermError(f"the column {text!r} is not a Python name; rename it")
        return text
    if kind == "paren":
        return f"({_value(args[0])})"
    if kind == "unary":
        if text == "~":
            raise RTermError("a formula inside a term")
        if text == "!":
            inner = args[0]
            word = _value(inner)
            return f"(~({word}))" if _is_logical(inner) else f"({_wrap(word)} == 0)"
        return f"{text}{_value(args[0])}"
    if kind == "binary":
        return _binary(node)
    if kind == "call":
        return _call(node)
    raise RTermError("[ ] inside a term")


def _binary(node: _Node) -> str:
    text, (left, right) = node.text, node.args
    if text == "%in%":
        return f"{_wrap(_value(left))}.isin([{', '.join(_quoted(right))}])"
    if text in ("&", "&&", "|", "||"):
        sides = [_value(a) for a in node.args]
        for i, side in enumerate(node.args):
            if not _is_logical(side):
                sides[i] = f"{_wrap(sides[i])} != 0"
        return f"(({sides[0]}) {text[0]} ({sides[1]}))"
    op = {"^": "**", "%%": "%", "%/%": "//"}.get(text, text)
    if op.startswith("%") and len(op) > 1 or op in (":", "~"):
        raise RTermError(f"{text} inside a term")
    if text in ("%%", "%/%"):  # tighter than * and / in R, the same in Python
        return f"({_wrap(_value(left))} {op} {_wrap(_value(right))})"
    return f"{_value(left)} {op} {_value(right)}"


def _quoted(node: _Node) -> List[str]:
    """Values of ``%in%``: a quoted level stays a string."""
    items = node.args if node.kind == "call" and node.text == "c" else (node,)
    if any(a.kind == "str" for a in items):
        return [repr(a.text[1:-1]) if a.kind == "str" else _literal(a) for a in items]
    return _vector(node)


def _call(node: _Node) -> str:
    fn, args = node.text, node.args
    if fn in _REFUSED:
        raise RTermError(f"{fn}() inside a formula; {_REFUSED[fn]}")
    if fn == "log" and len(args) == 2:
        given = _named(node, ("x", "base"))
        return f"(np.log({_value(given['x'])}) / np.log({_value(given['base'])}))"
    if fn in _KEEP:
        return f"{fn}({', '.join(_value(a) for a in args)})"
    if fn in ("ifelse", "if_else", "fifelse"):
        given = _named(node, ("test", "yes", "no"))
        if len(given) != 3:
            raise RTermError("ifelse() needs a test and two values")
        test = _value(given["test"])
        if not _is_logical(given["test"]):
            test = f"{_wrap(test)} != 0"
        words = f"{test}, {_value(given['yes'])}, {_value(given['no'])}"
        return f"(np.where({words}){_missing(given['test'])})"
    if fn in ("pmin", "pmax"):
        if any(node.names) or len(args) < 2:
            raise RTermError(f"{fn}() with named arguments")
        word = _value(args[0])
        for arg in args[1:]:
            word = f"np.{fn[1:]}imum({word}, {_value(arg)})"
        return word
    if fn in ("as.numeric", "as.double", "as.integer") and len(args) == 1:
        inner = args[0]
        if inner.kind == "call" and inner.text in ("factor", "as.factor", "cut"):
            raise RTermError(f"{fn}() of a factor gives its codes; build a column")
        if _is_logical(inner):
            return f"(1 * ({_value(inner)}){_missing(inner)})"
        if fn != "as.integer":
            return f"(1.0 * {_wrap(_value(inner))})"
    if fn in _NUMPY and len(args) == 1:
        return f"np.{_NUMPY[fn]}({_value(args[0])})"
    if fn in _REDUCE and args and node.names[1:] in ((), ("na.rm",)):
        inner = args[0]
        if inner.kind != "name":
            raise RTermError(f"{fn}() of an expression; build the column first")
        return f"{_value(inner)}.{_REDUCE[fn]}"
    if fn == "is.na" and len(args) == 1 and args[0].kind == "name":
        return f"{_value(args[0])}.isna()"
    if fn == "round" and len(args) == 1:
        return f"np.round({_value(args[0])})"
    raise RTermError(f"{fn}() inside a formula; build the column first")


# ------------------------------------------------------------- terms of the formula
_CONTRASTS = {
    "contr.treatment": "Treatment",
    "contr.sum": "Sum",
    "contr.helmert": "Helmert",
    "contr.poly": "Poly",
}


def _factor_column(node: _Node) -> str:
    if node.kind == "call" and node.text in ("factor", "as.factor"):
        if len(node.args) == 1:
            node = node.args[0]
    if node.kind != "name":
        raise RTermError("a factor built inside the formula; build the column first")
    return _value(node)


def _relevel(node: _Node) -> str:
    given = _named(node, ("x", "ref"))
    if len(given) != 2:
        raise RTermError("relevel() needs ref =")
    column = _factor_column(given["x"])
    return f"C({column}, Treatment(reference={_literal(given['ref'])}))"


def _contrast(node: _Node) -> str:
    column, how = _factor_column(node.args[0]), node.args[1]
    base = ""
    if how.kind == "call" and how.text == "contr.treatment" and how.names == ("base",):
        # base = is a position among the levels, not a level
        raise RTermError("contr.treatment(base =); use relevel(x, ref = <level>)")
    name = how.text if how.kind == "name" else ""
    if name not in _CONTRASTS:
        raise RTermError("C() with this contrast")
    return f"C({column}, {_CONTRASTS[name]}{base})"


def _cut(node: _Node) -> str:
    given = _named(node, ("x", "breaks", "labels", "include.lowest", "right"))
    x = _value(given["x"])
    breaks = _vector(given["breaks"])
    if len(breaks) < 2:
        raise RTermError("cut() into a number of intervals; give the break points")
    values = sorted(float(b.replace("np.", "")) for b in breaks)
    flags = {k: _literal(given[k]) for k in ("include.lowest", "right") if k in given}
    right = flags.get("right", "True") == "True"
    closed = flags.get("include.lowest", "False") == "True"
    low, high = values[0], values[-1]
    edges = ", ".join(_plain(v) for v in values)
    words = f"np.digitize({x}, [{edges}], right={right})"
    lower = f">{'=' if closed or not right else ''} {_plain(low)}"
    upper = f"<{'=' if closed or right else ''} {_plain(high)}"
    if closed:  # the outer point belongs to the interval next to it
        words = f"np.clip({words}, 1, {len(values) - 1})"
    inside = f"({_wrap(x)} {lower}) & ({_wrap(x)} {upper})"
    codes = f"np.where({inside}, {words}, np.nan)"
    if "labels" not in given:
        return f"C({codes})"
    if _literal(given["labels"]) == "False":  # the number of the interval
        return f"I({codes})"
    raise RTermError("cut(labels =); leave the labels out, the fit is the same")


def _number_or_flag(node: _Node, what: str) -> str:
    word = _literal(node)
    if not re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?|True|False|None", word):
        raise RTermError(f"{what} has to be written out as a number")
    return word


def _smooth(node: _Node) -> str:
    """``bs()`` and ``ns()`` under the argument names of the transforms here."""
    formals = ("x", "df", "knots") + (("degree",) if node.text == "bs" else ())
    given = _named(node, formals + ("intercept", "Boundary.knots"))
    if "x" not in given:
        raise RTermError(f"{node.text}() without a variable")
    words = {
        k: _number_or_flag(given[k], f"{k} = of {node.text}()")
        for k in ("df", "degree", "intercept")
        if k in given
    }
    knots = [] if "knots" not in given else _vector(given["knots"])
    if knots == ["None"]:
        knots = []
    if words.get("df") == "None":
        del words["df"]
    out = [_value(given["x"])]
    if knots:  # R reads the knots and leaves df aside
        out.append(f"knots=[{', '.join(knots)}]")
    elif "df" in words:
        out.append(f"df={words['df']}")
    else:  # R's default: no interior knot
        shift = int(words.get("intercept") == "True")
        base = int(words.get("degree", "3")) if node.text == "bs" else 1
        out.append(f"df={base + shift}")
    if "degree" in words:
        out.append(f"degree={words['degree']}")
    if "intercept" in words:
        name = "include_intercept" if node.text == "bs" else "intercept"
        out.append(f"{name}={words['intercept']}")
    if "Boundary.knots" in given:
        ends = _vector(given["Boundary.knots"])
        if len(ends) != 2:
            raise RTermError("Boundary.knots = needs two numbers")
        low, high = sorted(ends, key=float)
        out.append(f"lower_bound={low}, upper_bound={high}")
    return f"{node.text}({', '.join(out)})"


def _scaled(node: _Node) -> str:
    given = _named(node, ("x", "center", "scale"))
    flags = {k: _literal(given[k]) for k in ("center", "scale") if k in given}
    if any(v not in ("True", "False") for v in flags.values()):
        raise RTermError("scale() by a number; write I((x - a) / b)")
    if flags.get("center") == "False":
        raise RTermError("scale(center = FALSE); write I(x / sqrt(mean of squares))")
    rescale = ", rescale=False" if flags.get("scale") == "False" else ""
    return f"scale({_value(given['x'])}{rescale})"


def _factor(node: _Node) -> str:
    """``factor(g, levels = c(3, 1, 2))``: the first level is the reference."""
    given = _named(node, ("x", "levels", "labels"))
    if given["x"].kind != "name":
        raise RTermError("a factor of an expression; build the column first")
    column = _value(given["x"])
    if "labels" in given:
        labels = _vector(given["labels"])
        if len(set(labels)) != len(labels):
            raise RTermError("factor(labels =) that merges levels")
    if "levels" not in given:
        return f"C({column})"
    levels = _vector(given["levels"])
    if len(set(levels)) != len(levels):
        raise RTermError("factor(levels =) with a level twice")
    return f"C({column}, levels=[{', '.join(levels)}])"


def _ordered(node: _Node) -> str:
    """R gives an ordered factor the polynomial contrasts."""
    if len(node.args) != 1:
        raise RTermError(f"{node.text}(levels =); order the levels in the column")
    return f"C({_factor_column(node.args[0])}, Poly)"


def _bound(node: _Node) -> str:
    """``cbind(x, z)`` among the terms is one term per column."""
    if any(node.names):
        raise RTermError("cbind() with names inside a formula")
    words = []
    for arg in node.args:
        if arg.kind == "call" and arg.text in _TERM_CALLS:
            raise RTermError(f"cbind({arg.text}()) inside a formula")
        words.append(_value(arg) if arg.kind == "name" else f"I({_value(arg)})")
    return f"({' + '.join(words)})"


def _plain(v: float) -> str:
    if v in (float("inf"), float("-inf")):
        return "np.inf" if v > 0 else "-np.inf"
    return repr(int(v)) if v == int(v) else repr(v)


# Calls that a formula of sp (or the handler of the R function) reads itself
_TERM_CALLS = frozenset(
    "factor as.factor ns bs poly scale i sunab s te ti t2 lo sw sw0 csw csw0 "
    "mvsw Surv strata cluster tt frailty ridge pspline ordered as.ordered cbind "
    "rms C one_of offset l d f".split()
)
_TERM_REWRITE: Dict[str, Callable[[_Node], str]] = {"relevel": _relevel, "cut": _cut}
_TERM_REWRITE.update({"fct_relevel": _relevel, "bs": _smooth, "ns": _smooth})
_TERM_REWRITE.update({"ordered": _ordered, "as.ordered": _ordered, "cbind": _bound})


def _foreign(node: _Node) -> bool:
    """Whether a value holds something Python reads otherwise, or not at all."""
    if node.kind == "num":
        return node.text.endswith("L")
    if node.kind == "name":
        return node.text in _CONSTANT or bool(node.names)
    if node.kind == "binary" and (node.text in _LOGICAL or node.text[0] == "%"):
        return True
    if node.kind == "unary" and node.text == "!":
        return True
    if node.kind == "call" and node.text not in _KEEP:
        return True
    if node.kind == "call" and node.text == "log" and len(node.args) > 1:
        return True
    return any(_foreign(a) for a in node.args)


def _bare_caret(node: _Node, inside: bool = False) -> bool:
    """Whether ``^`` stands where formulas do not read it as a power: in a call
    other than ``I()``."""
    if node.kind == "binary" and node.text == "^" and inside:
        return True
    inside = inside or (node.kind == "call" and node.text != "I")
    return any(_bare_caret(a, inside) for a in node.args)


class _Rewriter:
    def __init__(self, text: str, square: bool) -> None:
        self.text = text
        self.square = square  # fixest: x^2 in the regressors is a power
        self.edits: List[Tuple[int, int, str]] = []
        self.offsets: List[str] = []

    def put(self, node: _Node, word: str) -> None:
        self.edits.append((node.start, node.end, word))

    def apply(self, start: int, end: int) -> str:
        out, at = [], start
        for a, b, word in sorted(self.edits):
            if a >= start and b <= end:
                out += [self.text[at:a], word]
                at = b
        return "".join(out) + self.text[at:end]

    def value(self, node: _Node) -> None:
        if _foreign(node) or _bare_caret(node):
            word = _value(node)
            bare = node.kind == "call" and node.text in _KEEP | set(_NUMPY)
            if node.kind == "paren":
                word = f"I{word}"
            elif not (bare and word.startswith(f"{node.text}(")) and (
                not word.startswith("np.")
            ):
                closed = word.startswith("(") and _enclosed(word)
                word = f"I{word}" if closed else f"I({word})"
            self.put(node, word)
        elif self.square and node.kind == "binary" and node.text in _COMPARE:
            self.put(node, f"I({_value(node)})")

    def term(self, node: _Node) -> None:
        kind, text, args = node.kind, node.text, node.args
        if kind == "binary" and text == "/" and args[0].kind == "num":
            raise RTermError("a number over a term; write I(1 / x)")
        if self.square and kind == "binary" and text in ("*", "/", ":"):
            for side in args:
                if side.kind == "paren" and _is_logical(side):
                    raise RTermError(
                        "fixest reads x:(z > 0) as (x:z) > 0; write I(z > 0)"
                    )
        if kind == "binary" and text in ("+", "-", "*", "/", ":"):
            self.term(args[0])
            self.term(args[1])
        elif kind == "binary" and text in ("^", "**"):
            self.power(node)
        elif kind == "binary" and text == "%in%":
            raise RTermError("%in% between terms is R's a:b; write I(a %in% b)")
        elif kind in ("paren", "unary") and text != "!":
            # (1 | g) of lme4 stays; (x > 0) is a value
            if text == "(" and args[0].kind == "binary" and args[0].text in ("|", "||"):
                return
            if text == "(" and _is_logical(args[0]):
                if self.square and not _foreign(node):
                    self.put(node, f"I{_value(node)}")
                self.value(node)
            else:
                self.term(args[0])
        elif self.square and kind == "call" and text in ("cut", "ns", "l", "d", "f"):
            raise RTermError(f"{text}() in a fixest formula; build the column first")
        elif self.square and kind == "call" and text == "scale":
            words = _scaled(node)  # refuses center = FALSE
            inner = _named(node, ("x", "center", "scale"))["x"]
            if inner.kind != "name":
                raise RTermError("scale() of an expression; build the column first")
            x = _value(inner)
            over = "" if "rescale=False" in words else f" / {x}.std()"
            self.put(node, f"I(({x} - {x}.mean()){over})")
        elif self.square and kind == "call" and text in ("ordered", "as.ordered"):
            raise RTermError(f"{text}() in a fixest formula; build the column first")
        elif (
            self.square
            and kind == "call"
            and text == "bs"
            and "intercept" in (node.names)
        ):
            raise RTermError("bs(intercept = TRUE) next to the constant")
        elif (
            self.square
            and kind == "call"
            and text in ("factor", "as.factor")
            and (len(args) > 1)
        ):
            raise RTermError("factor(levels =) in a fixest formula; use i(g, ref = 1)")
        elif kind == "call" and text in _TERM_REWRITE:
            self.put(node, _TERM_REWRITE[text](node))
        elif kind == "call" and text == "C" and len(args) > 1:
            self.put(node, _contrast(node))
        elif kind == "call" and text == "i":
            self.interact(node)
        elif (
            kind == "call"
            and text in ("factor", "as.factor")
            and args
            and args[0].kind != "name"
            and _foreign(args[0])
        ):
            if self.square or len(args) > 1:
                raise RTermError("a factor of an expression; build the column first")
            self.put(node, f"C({_value(args[0])})")
        elif kind == "call" and text in ("factor", "as.factor") and len(args) > 1:
            self.put(node, _factor(node))
        elif kind == "call" and text == "scale" and (len(args) > 1 or _foreign(node)):
            self.put(node, _scaled(node))
        elif kind == "call" and text in _TERM_CALLS or kind in ("index", "num"):
            for arg in args:
                self.flags(arg)
        elif kind == "call" and "::" in text:
            raise RTermError(f"{text}() inside a formula")
        elif kind == "name":
            if node.names:
                self.put(node, text)
        else:
            self.value(node)

    def interact(self, node: _Node) -> None:
        """fixest's ``i(factor, variable, ref)``: the third argument by name."""
        for place, (arg, name) in enumerate(zip(node.args, node.names)):
            if arg.kind == "name" and arg.text.startswith("i."):
                raise RTermError("i(f, i.g): cross the two factors in one column")
            if name is None and place == 2:
                self.edits.append((arg.start, arg.start, "ref = "))
            elif name is None and place > 2:
                raise RTermError("i() with more than three unnamed arguments")
            self.flags(arg)

    def flags(self, node: _Node) -> None:
        """TRUE, FALSE and df$x as arguments of a call that sp reads itself."""
        if node.kind == "name" and node.names:
            self.put(node, node.text)
        if node.kind == "name" and node.text in ("TRUE", "FALSE", "T", "F"):
            self.put(node, _CONSTANT[node.text])

    def power(self, node: _Node) -> None:
        base, order = node.args
        if order.kind != "num" or not order.text.rstrip("L").isdigit():
            if self.square:
                self.put(node, f"I({_value(node)})")
                return
            raise RTermError("^ outside I() needs a whole number")
        if self.square:
            self.put(node, f"I({_value(node)})")
            return
        if base.kind == "paren":  # crossing to an order
            self.term(base)
            inside = self.apply(base.start, base.end)
            self.edits = [e for e in self.edits if e[0] < base.start or e[1] > base.end]
            self.put(node, f"{inside}**{order.text.rstrip('L')}")
        else:  # x^2 is x crossed with itself, x
            self.term(base)
            inside = self.apply(base.start, base.end)
            self.edits = [e for e in self.edits if e[0] < base.start or e[1] > base.end]
            self.put(node, inside)

    # ---------------------------------------------------------------- offset()
    def take_offsets(self, node: _Node) -> _Node:
        """Lift ``+ offset(e)`` out of a sum of terms."""
        if node.kind != "binary" or node.text not in ("+", "-"):
            return node
        left, right = node.args
        if left.kind == "call" and left.text == "offset" and len(left.args) == 1:
            if node.text == "-":
                raise RTermError("offset() followed by a removed term")
            self.offsets.append(self.text[left.args[0].start : left.args[0].end])
            self.edits.append((left.start, right.start, ""))
            return self.take_offsets(right)
        if right.kind == "call" and right.text == "offset":
            if node.text == "-" or len(right.args) != 1:
                raise RTermError("- offset()")
            self.offsets.append(self.text[right.args[0].start : right.args[0].end])
            self.edits.append((left.end, right.end, ""))
            return self.take_offsets(left)
        kept = self.take_offsets(left)
        return node._replace(args=(kept, right))


def rewrite_value(text: str) -> str:
    """One R expression (not a formula) as a Python expression."""
    return _value(_Parser(text).parse())


def _refuse_lone_crossing(node: _Node) -> None:
    """``factor(a):factor(b)`` without its main effects.

    R keeps a dummy for every cell and leaves the last one out as collinear; the
    design here spans the same space with other coefficients.
    """
    terms: List[_Node] = []

    def split(n: _Node) -> None:
        if n.kind == "binary" and n.text in ("+", "-"):
            split(n.args[0])
            split(n.args[1])
        else:
            terms.append(n)

    def factors(n: _Node) -> List[str]:
        if n.kind == "binary" and n.text == ":":
            return factors(n.args[0]) + factors(n.args[1])
        if n.kind == "call" and n.text in ("factor", "as.factor") and n.args:
            return [n.args[0].text]
        if n.kind == "call" and n.text == "I" and _is_logical(n.args[0]):
            return [f"I({n.start})"]
        if n.kind == "paren" and _is_logical(n):
            return [f"I({n.start})"]
        return [""]

    split(node)
    alone = [factors(t)[0] for t in terms if t.kind == "call"]
    for term in terms:
        crossed = factors(term)
        if len(crossed) > 1 and all(crossed) and not set(crossed) & set(alone):
            raise RTermError(
                "factor(a):factor(b) without factor(a) or factor(b); write "
                "factor(a) * factor(b), the same fit"
            )


def _removed_columns(node: _Node) -> List[str]:
    """Columns only a removed term names, as ``x`` in ``y ~ x + z - x`` and
    ``y ~ . - x``. R takes them out of the model and still leaves out the rows on
    which they are missing."""
    kept: List[_Node] = []
    gone: List[_Node] = []

    def split(n: _Node, minus: bool) -> None:
        if n.kind == "binary" and n.text in ("+", "-"):
            split(n.args[0], minus)
            split(n.args[1], minus != (n.text == "-"))
        else:
            (gone if minus else kept).append(n)

    split(node, False)
    dropped = [n for n in gone if n.kind != "num"]
    same = [n._replace(start=0, end=0) for n in dropped if n.kind == "name"]
    used: Set[str] = set()
    for n in kept:
        if n._replace(start=0, end=0) not in same:
            used |= set(_columns(n))
    found = [c for n in dropped for c in _columns(n) if c.isidentifier()]
    return [c for c in dict.fromkeys(found) if c not in used]


def removed_columns(text: str) -> List[str]:
    """:func:`_removed_columns` of the right-hand side of a model formula."""
    if "~" not in text or "-" not in text:
        return []
    try:
        root = _Parser(text).parse()
    except (_Unreadable, RTermError):
        return []
    if root.kind != "binary" or root.text != "~":
        return []
    right = root.args[1]
    return [] if right.text == "|" else _removed_columns(right)


def rewrite_formula(
    text: str, square: bool = False, columns_after_bar: bool = False
) -> Tuple[str, List[str]]:
    """``(formula, offsets)``; ``square`` is fixest's reading of ``x^2``."""
    root = _Parser(text).parse()
    # y ~ x | fe | d ~ z: the first ~ is the one of the model
    while root.kind == "binary" and root.args[0].text == "~":
        root = root.args[0]
    if root.kind != "binary" or root.text != "~":
        return text, []
    out = _Rewriter(text, square)
    left, right = root.args
    if square and left.kind == "call" and left.text == "c":
        out.put(left, " + ".join(text[a.start : a.end] for a in left.args))
    elif not (left.kind == "call" and left.text in ("cbind", "Surv", "c")):
        out.term(left)
    # after a bar come columns in fixest and lfe, and terms (the instruments, the
    # zero equation) elsewhere
    parts = right
    while parts.kind == "binary" and parts.text == "|":
        if not columns_after_bar:
            out.term(parts.args[1])
        parts = parts.args[0]
    if parts.kind == "call" and parts.text == "offset":
        out.offsets.append(text[parts.args[0].start : parts.args[0].end])
        out.put(parts, "1")
        parts = _Node("num", "1", (), parts.start, parts.end)
    _refuse_lone_crossing(parts)
    out.term(out.take_offsets(parts))
    return out.apply(0, len(text)), out.offsets


# fixest reads x^2 in the regressors as a power
_FIXEST = frozenset(
    "feols fepois feglm femlm feNmlm fenegbin feols.fit feglm.fit".split()
)
# Functions whose formula is not one of columns and terms of these
_OWN_SYNTAX = frozenset("gam bam gamm s te brm stan_glm nls nlme gsynth loess".split())


_TREATMENT_FIRST = frozenset({"matchit", "weightit"})


def read_formula_arguments(
    fn: str, pos: List[str], kw: Dict[str, str]
) -> Tuple[List[str], Dict[str, str]]:
    """The arguments of the call ``fn(...)`` with its model formula rewritten.

    An ``offset()`` among the terms becomes the argument ``offset =``, which is what
    it is in R. Raises :class:`RTermError` for a term without counterpart.
    """
    if fn in _OWN_SYNTAX:
        return pos, kw
    offsets: List[str] = []

    def read(text: str) -> str:
        bare = text.strip()
        if "~" not in bare or bare[0] in "~\"'":
            return text
        treatment = ""
        if fn in _TREATMENT_FIRST:
            # a column of the call, which its handler reads
            treatment, right = bare.split("~", 1)
            bare = f"d ~{right}"
        try:
            out, found = rewrite_formula(
                bare, fn in _FIXEST, fn in _FIXEST or fn == "felm"
            )
        except _Unreadable:
            return text
        offsets.extend(found)
        return treatment + out[2:] if treatment else out

    pos = [read(p) for p in pos[:1]] + pos[1:]
    names = ("formula", "fml", "model", "fixed")
    kw = {k: read(v) if k in names else v for k, v in kw.items()}
    if offsets:
        if len(offsets) > 1 or "offset" in kw:
            raise RTermError("more than one offset; add them up in one column")
        kw["offset"] = offsets[0]
    return pos, kw


# ------------------------------------------------------------ data = <expression>
_SAME_ROWS = r"(?:as\.data\.frame|data\.frame|as_tibble|tibble|as\.data\.table)"
_DATA_NAME = r"(?:[^\W\d]|\.)[\w.]*"


def data_restriction(text: str) -> Optional[str]:
    """What ``data = <text>`` does besides naming a frame; ``None`` for nothing.

    ``subset(df, g == 1)``, ``df[df$g == 1, ]``, ``df %>% filter(g == 1)`` and
    ``na.omit(df)`` choose rows; the call translated here reads ``df``. The answer is
    the advice for the note, with the filter written out when it can be.
    """
    bare = text.strip()
    if re.fullmatch(rf"{_DATA_NAME}|{_SAME_ROWS}\(\s*{_DATA_NAME}\s*\)", bare):
        return None
    if re.fullmatch(rf"(?:stats::)?na\.omit\(\s*{_DATA_NAME}\s*\)", bare):
        return "it drops the rows with any missing value first: df = df.dropna()"
    shapes = (
        rf"(?:dplyr::)?(?:subset|filter)\(\s*{_DATA_NAME}\s*,(?P<rows>.*)\)",
        rf"{_DATA_NAME}\s*(?:%>%|\|>)\s*(?:dplyr::)?(?:filter|subset)\((?P<rows>.*)\)",
        rf"{_DATA_NAME}\[(?P<rows>.*),\s*\]",
    )
    for shape in shapes:
        m = re.fullmatch(shape, bare, flags=re.S)
        if m:
            return row_filter(m.group("rows"))
    return "build that frame first and pass it as data"


def row_filter(text: str) -> str:
    """The pandas filter of an R condition, for a note."""
    try:
        rows = rewrite_value(text)
    except RTermError:
        return "filter the data frame first"
    return f"filter the data frame first: df = df[df.eval({rows!r}, engine='python')]"
