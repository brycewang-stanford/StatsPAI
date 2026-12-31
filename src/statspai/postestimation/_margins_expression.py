"""``margins, expression()``: margins of a function of the linear prediction.

Stata's ``margins, expression(exp(xb()))`` reports margins of a quantity
computed from the model's predictions instead of the default prediction.
Here the expression is a function of the linear index ``xb`` alone
(``xb()`` / ``predict(xb)``) and of the default prediction ``predict()``
(itself a function of ``xb`` through the inverse link), so it slots into
the index-model margins machinery as a replacement inverse link: the
margins code needs ``f(xb)``, ``f'(xb)`` and ``f''(xb)``.

A string expression is parsed here (no ``eval``) and differentiated
exactly with second-order forward-mode dual numbers. A callable ``f(xb)``
is differentiated by central differences.
"""

from __future__ import annotations

import re
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
from scipy import special

from .._deferred import stats
from ..exceptions import MethodIncompatibility

__all__ = ["MarginsExpression"]


class _Dual:
    """Value with first and second derivative in ``xb`` (arrays)."""

    __slots__ = ("v", "d", "dd")

    def __init__(self, v: Any, d: Any = 0.0, dd: Any = 0.0) -> None:
        self.v, self.d, self.dd = v, d, dd

    @staticmethod
    def lift(x: Any) -> "_Dual":
        return x if isinstance(x, _Dual) else _Dual(x, 0.0, 0.0)

    def chain(self, f0: Any, f1: Any, f2: Any) -> "_Dual":
        """``g(self)`` with ``g``, ``g'``, ``g''`` evaluated at ``self.v``."""
        return _Dual(f0, f1 * self.d, f2 * self.d**2 + f1 * self.dd)

    def __add__(self, o: Any) -> "_Dual":
        o = _Dual.lift(o)
        return _Dual(self.v + o.v, self.d + o.d, self.dd + o.dd)

    def __sub__(self, o: Any) -> "_Dual":
        o = _Dual.lift(o)
        return _Dual(self.v - o.v, self.d - o.d, self.dd - o.dd)

    def __mul__(self, o: Any) -> "_Dual":
        o = _Dual.lift(o)
        return _Dual(
            self.v * o.v,
            self.d * o.v + self.v * o.d,
            self.dd * o.v + 2 * self.d * o.d + self.v * o.dd,
        )

    def __neg__(self) -> "_Dual":
        return _Dual(-self.v, -self.d, -self.dd)

    def recip(self) -> "_Dual":
        v = self.v
        return self.chain(1.0 / v, -1.0 / v**2, 2.0 / v**3)

    def __truediv__(self, o: Any) -> "_Dual":
        return self * _Dual.lift(o).recip()

    def __pow__(self, o: Any) -> "_Dual":
        o = _Dual.lift(o)
        if np.all(np.asarray(o.d) == 0) and np.all(np.asarray(o.dd) == 0):
            p = o.v
            v = self.v
            return self.chain(v**p, p * v ** (p - 1), p * (p - 1) * v ** (p - 2))
        return _exp(o * _log(self))


def _exp(x: _Dual) -> _Dual:
    e = np.exp(x.v)
    return x.chain(e, e, e)


def _log(x: _Dual) -> _Dual:
    v = x.v
    return x.chain(np.log(v), 1.0 / v, -1.0 / v**2)


def _sqrt(x: _Dual) -> _Dual:
    r = np.sqrt(x.v)
    return x.chain(r, 0.5 / r, -0.25 / (r * x.v))


def _normal(x: _Dual) -> _Dual:
    pdf = stats.norm.pdf(x.v)
    return x.chain(stats.norm.cdf(x.v), pdf, -x.v * pdf)


def _normalden(x: _Dual) -> _Dual:
    pdf = stats.norm.pdf(x.v)
    return x.chain(pdf, -x.v * pdf, (x.v**2 - 1.0) * pdf)


def _invlogit(x: _Dual) -> _Dual:
    p = special.expit(x.v)
    f1 = p * (1.0 - p)
    return x.chain(p, f1, f1 * (1.0 - 2.0 * p))


def _invcloglog(x: _Dual) -> _Dual:
    e = np.exp(x.v)
    f1 = e * np.exp(-e)
    return x.chain(1.0 - np.exp(-e), f1, f1 * (1.0 - e))


_FUNCTIONS = {
    "exp": _exp,
    "ln": _log,
    "log": _log,
    "sqrt": _sqrt,
    "normal": _normal,
    "normalden": _normalden,
    "invlogit": _invlogit,
    "invcloglog": _invcloglog,
}

_INVERSE_LINK = {
    "identity": lambda x: x,
    "logit": _invlogit,
    "probit": _normal,
    "cloglog": _invcloglog,
    "log": _exp,
}

_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[^\W\d]\w*)|(?P<op>[-+*/^(),]))"
)


def _tokenize(text: str) -> List[Tuple[str, str]]:
    pos, out = 0, []
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise MethodIncompatibility(
                f"margins(expression=): cannot read {text[pos:]!r} in {text!r}.",
                recovery_hint="Use numbers, + - * / ^, parentheses, xb(), "
                "predict(xb), predict() and exp / ln / sqrt / normal / "
                "normalden / invlogit.",
            )
        kind = m.lastgroup or "op"
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


class _Parser:
    """Recursive-descent parser building a function of the index."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0

    def peek(self) -> Tuple[str, str]:
        return self.toks[self.i] if self.i < len(self.toks) else ("end", "")

    def take(self, value: str) -> None:
        if self.peek()[1] != value:
            raise MethodIncompatibility(
                f"margins(expression=): expected {value!r} in {self.text!r}.",
            )
        self.i += 1

    def parse(self) -> Callable[[_Dual, _Dual], _Dual]:
        node = self.expr()
        if self.peek()[0] != "end":
            raise MethodIncompatibility(
                f"margins(expression=): unexpected {self.peek()[1]!r} in "
                f"{self.text!r}.",
            )
        return node

    def expr(self) -> Callable[[_Dual, _Dual], _Dual]:
        node = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.peek()[1]
            self.i += 1
            rhs = self.term()
            node = _binary(op, node, rhs)
        return node

    def term(self) -> Callable[[_Dual, _Dual], _Dual]:
        node = self.unary()
        while self.peek()[1] in ("*", "/"):
            op = self.peek()[1]
            self.i += 1
            rhs = self.unary()
            node = _binary(op, node, rhs)
        return node

    def unary(self) -> Callable[[_Dual, _Dual], _Dual]:
        if self.peek()[1] == "-":
            self.i += 1
            inner = self.unary()
            return lambda xb, mu: -inner(xb, mu)
        if self.peek()[1] == "+":
            self.i += 1
            return self.unary()
        return self.power()

    def power(self) -> Callable[[_Dual, _Dual], _Dual]:
        base = self.atom()
        if self.peek()[1] == "^":
            self.i += 1
            exponent = self.unary()  # right associative, Stata's -2^2 = -4
            return _binary("^", base, exponent)
        return base

    def atom(self) -> Callable[[_Dual, _Dual], _Dual]:
        kind, value = self.peek()
        if kind == "num":
            self.i += 1
            c = float(value)
            return lambda xb, mu: _Dual(c)
        if value == "(":
            self.i += 1
            node = self.expr()
            self.take(")")
            return node
        if kind == "name":
            self.i += 1
            self.take("(")
            if value == "xb":
                self.take(")")
                return lambda xb, mu: xb
            if value == "predict":
                arg = ""
                if self.peek()[0] == "name":
                    arg = self.peek()[1]
                    self.i += 1
                self.take(")")
                if arg == "xb":
                    return lambda xb, mu: xb
                if arg == "":
                    return lambda xb, mu: mu
                raise MethodIncompatibility(
                    f"margins(expression=): predict({arg}) is not available; "
                    "use predict(xb) or predict() (the default prediction).",
                )
            fn = _FUNCTIONS.get(value)
            if fn is None:
                raise MethodIncompatibility(
                    f"margins(expression=): unknown function {value!r} in "
                    f"{self.text!r} (variables are not allowed: the "
                    "expression is a function of xb()).",
                    recovery_hint=f"Functions: {sorted(_FUNCTIONS)}.",
                )
            inner = self.expr()
            self.take(")")
            return lambda xb, mu: fn(_Dual.lift(inner(xb, mu)))
        raise MethodIncompatibility(
            f"margins(expression=): unexpected {value or 'end'!r} in {self.text!r}.",
        )


def _binary(
    op: str,
    lhs: Callable[[_Dual, _Dual], _Dual],
    rhs: Callable[[_Dual, _Dual], _Dual],
) -> Callable[[_Dual, _Dual], _Dual]:
    if op == "+":
        return lambda xb, mu: _Dual.lift(lhs(xb, mu)) + rhs(xb, mu)
    if op == "-":
        return lambda xb, mu: _Dual.lift(lhs(xb, mu)) - rhs(xb, mu)
    if op == "*":
        return lambda xb, mu: _Dual.lift(lhs(xb, mu)) * rhs(xb, mu)
    if op == "/":
        return lambda xb, mu: _Dual.lift(lhs(xb, mu)) / rhs(xb, mu)
    return lambda xb, mu: _Dual.lift(lhs(xb, mu)) ** rhs(xb, mu)


class MarginsExpression:
    """A function of the linear index used in place of the inverse link."""

    def __init__(
        self, expression: Union[str, Callable[[np.ndarray], Any]], base_link: str
    ) -> None:
        if base_link not in _INVERSE_LINK:
            raise MethodIncompatibility(
                f"margins(expression=): unsupported model link {base_link!r}.",
            )
        self.base_link = base_link
        self._fn: Optional[Callable[[np.ndarray], Any]]
        self._node: Optional[Callable[[_Dual, _Dual], _Dual]]
        if isinstance(expression, str):
            self.label = expression
            self._node = _Parser(expression).parse()
            self._fn = None
        elif callable(expression):
            self.label = getattr(expression, "__name__", "expression")
            self._node = None
            self._fn = expression
        else:
            raise MethodIncompatibility(
                "margins: expression must be a string such as 'exp(xb())' "
                f"or a callable of the linear index; got {type(expression)!r}.",
            )

    def _eval(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        eta = np.asarray(eta, dtype=float)
        if self._node is not None:
            xb = _Dual(eta, np.ones_like(eta), np.zeros_like(eta))
            mu = _INVERSE_LINK[self.base_link](xb)
            out = _Dual.lift(self._node(xb, mu))
            shape = eta.shape
            return (
                np.broadcast_to(np.asarray(out.v, float), shape).copy(),
                np.broadcast_to(np.asarray(out.d, float), shape).copy(),
                np.broadcast_to(np.asarray(out.dd, float), shape).copy(),
            )
        assert self._fn is not None
        h = 1e-4 * (1.0 + np.abs(eta))
        f0 = np.asarray(self._fn(eta), dtype=float)
        fu = np.asarray(self._fn(eta + h), dtype=float)
        fd = np.asarray(self._fn(eta - h), dtype=float)
        if f0.shape != eta.shape:
            raise MethodIncompatibility(
                "margins(expression=): the callable must return one value per "
                f"row (shape {eta.shape}); got shape {f0.shape}.",
            )
        return f0, (fu - fd) / (2 * h), (fu - 2 * f0 + fd) / h**2

    def mu_and_slope(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f0, f1, _ = self._eval(eta)
        self._check(f0)
        return f0, f1

    def derivatives(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f0, f1, f2 = self._eval(eta)
        self._check(f0)
        return f1, f2

    def is_affine(self, eta: np.ndarray) -> bool:
        """Whether the expression is linear in the index on these rows
        (Stata then keeps the fit's t reference distribution)."""
        f0, f1, f2 = self._eval(eta)
        if self._node is not None:
            return bool(np.all(f2 == 0))
        return bool(np.all(np.abs(f2) <= 1e-5 * (1.0 + np.abs(f0))))

    def _check(self, f0: np.ndarray) -> None:
        if not np.all(np.isfinite(f0)):
            raise MethodIncompatibility(
                f"margins(expression={self.label!r}) is not finite on some "
                "rows of the estimation sample.",
            )
