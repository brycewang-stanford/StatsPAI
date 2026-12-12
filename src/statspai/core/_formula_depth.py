"""Formulas with hundreds of terms.

patsy reads ``a + b + c + ...`` as a left-nested tree and evaluates it by
recursion, two frames a term, so a formula of about 500 terms runs into
Python's recursion limit. ``+`` is associative: writing the same sum as
``(a + b + ...) + (...) + ...`` gives the same terms in the same order from a
shallow tree.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

__all__ = ["shallow_formula"]

_CHUNK = 40
# below this the formula is passed on as written
_MAX_PLUS = 200


def _split_top_level(text: str) -> Optional[List[Tuple[str, str]]]:
    """``[(operator, operand), ...]`` at bracket depth 0, or None.

    Operators are ``+`` and ``-``; the first operand has the operator ``+``.
    None when quotes or brackets do not balance: patsy reports that.
    """
    parts: List[Tuple[str, str]] = []
    op, start, depth = "+", 0, 0
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = ""
        elif ch in "\"'`":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif ch in "+-" and depth == 0:
            # a sign inside an operand (``x ** -1``) is not a separator
            if not text[start:i].strip() or text[:i].rstrip()[-1:] in "*:/":
                return None
            parts.append((op, text[start:i].strip()))
            op, start = ch, i + 1
        i += 1
    if quote or depth or not text[start:].strip():
        return None
    parts.append((op, text[start:].strip()))
    return parts


def _group(operands: List[str]) -> str:
    while len(operands) > _CHUNK:
        operands = [
            "(" + " + ".join(operands[i : i + _CHUNK]) + ")"
            for i in range(0, len(operands), _CHUNK)
        ]
    return " + ".join(operands)


def shallow_formula(formula: str) -> str:
    """``formula`` with a long sum grouped, for the patsy parser only.

    Short formulas come back unchanged. The terms, their names and their
    order are the same. ``0``, ``1`` and anything after a ``-`` act on the
    sum built so far, so they stay outside the groups.
    """
    if formula.count("+") < _MAX_PLUS:
        return formula
    lhs, tilde, rhs = formula.partition("~")
    if not tilde:
        lhs, rhs = "", formula
    parts = _split_top_level(rhs)
    if parts is None:
        return formula
    out = ""
    run: List[str] = []

    def flush() -> None:
        nonlocal out, run
        if run:
            grouped = _group(run)
            out = f"{out} + {grouped}" if out else grouped
            run = []

    for op, operand in parts:
        if op == "+" and operand not in ("0", "1"):
            run.append(operand)
            continue
        flush()
        out = f"{out} {op} {operand}" if out else operand
    flush()
    return f"{lhs.rstrip()} ~ {out}" if tilde else out
