"""Stata's contrast operators as weight matrices over factor levels.

Each operator maps the ``k`` level margins ``m`` of a factor to a set of
contrasts ``W m`` (Stata ``[R] contrast``, "contrast operators"):

* ``r`` -- each level against a reference level;
* ``a`` / ``ar`` -- each level against the next / the previous level;
* ``g`` / ``gw`` -- each level against the (frequency-weighted) mean of all
  levels;
* ``h`` / ``hw`` -- Helmert: each level against the (weighted) mean of the
  later levels;
* ``j`` / ``jw`` -- reverse Helmert: each level against the (weighted) mean
  of the earlier levels;
* ``p`` / ``q`` -- orthogonal polynomials in the level values / in the level
  order (linear, quadratic, ...), each scaled to unit length and divided by
  ``sqrt(k)`` as Stata does;
* a user matrix of weights (Stata ``{var w1 w2 ...}``).
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["OPERATORS", "operator_weights", "parse_contrast_spec"]

OPERATORS = ("r", "a", "ar", "g", "gw", "h", "hw", "j", "jw", "p", "q")

_POLY_NAMES = ("linear", "quadratic", "cubic", "quartic")


def _lab(level: Any) -> str:
    if isinstance(level, (float, np.floating)) and float(level).is_integer():
        return str(int(level))
    return str(level)


def _poly(values: np.ndarray) -> np.ndarray:
    """Rows: orthonormal polynomial contrasts of degree 1..k-1, / sqrt(k)."""
    k = values.size
    v = (values - values.mean()) / (values.std() or 1.0)
    V = np.vander(v, k, increasing=True)
    Q, R = np.linalg.qr(V)
    Q = Q * np.sign(np.diag(R))
    out: np.ndarray = Q[:, 1:].T / np.sqrt(k)
    return out


def operator_weights(
    op: Any,
    levels: List[Any],
    shares: Optional[np.ndarray] = None,
    reference: Any = None,
    variable: str = "",
) -> Tuple[np.ndarray, List[str]]:
    """``(W, labels)``: the contrast weights (rows) over ``levels``."""
    k = len(levels)
    labs = [_lab(lv) for lv in levels]
    if not isinstance(op, str):
        W = np.atleast_2d(np.asarray(op, dtype=float))
        if W.shape[1] != k:
            raise MethodIncompatibility(
                f"contrast: custom weights need one entry per level of "
                f"{variable!r} ({k} levels {labs}); got {W.shape[1]}.",
            )
        return W, [f"custom {i + 1}" for i in range(W.shape[0])]
    if op not in OPERATORS:
        raise MethodIncompatibility(
            f"contrast: unknown operator {op!r}; use one of {list(OPERATORS)} "
            "or a list of weights.",
        )
    if op in ("gw", "hw", "jw"):
        if shares is None:
            raise MethodIncompatibility(
                f"contrast: operator {op!r} needs the level frequencies.",
            )
        w = np.asarray(shares, dtype=float)
    else:
        w = np.ones(k)
    rows: List[np.ndarray] = []
    names: List[str] = []
    eye = np.eye(k)
    if op == "r":
        ref = 0
        if reference is not None:
            hits = [i for i, lv in enumerate(levels) if _same(lv, reference)]
            if not hits:
                raise MethodIncompatibility(
                    f"contrast: reference level {reference!r} is not observed "
                    f"in {variable!r} (levels {levels}).",
                )
            ref = hits[0]
        for i in range(k):
            if i != ref:
                rows.append(eye[i] - eye[ref])
                base = _lab(levels[ref]) if reference is None else reference
                names.append(f"{labs[i]} vs {base}")
    elif op == "a":
        for i in range(k - 1):
            rows.append(eye[i] - eye[i + 1])
            names.append(f"{labs[i]} vs {labs[i + 1]}")
    elif op == "ar":
        for i in range(1, k):
            rows.append(eye[i] - eye[i - 1])
            names.append(f"{labs[i]} vs {labs[i - 1]}")
    elif op in ("g", "gw"):
        mean = w / w.sum()
        for i in range(k):
            rows.append(eye[i] - mean)
            names.append(f"{labs[i]} vs grand mean")
    elif op in ("h", "hw"):
        for i in range(k - 1):
            later = np.zeros(k)
            later[i + 1 :] = w[i + 1 :] / w[i + 1 :].sum()
            rows.append(eye[i] - later)
            names.append(f"{labs[i]} vs later levels")
    elif op in ("j", "jw"):
        for i in range(1, k):
            earlier = np.zeros(k)
            earlier[:i] = w[:i] / w[:i].sum()
            rows.append(eye[i] - earlier)
            names.append(f"{labs[i]} vs earlier levels")
    else:  # p, q
        if op == "p":
            try:
                values = np.asarray([float(lv) for lv in levels])
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    f"contrast: operator 'p' uses the numeric level values of "
                    f"{variable!r}; its levels {labs} are not numeric.",
                    recovery_hint="Use operator 'q' (polynomial in level order).",
                ) from exc
        else:
            values = np.arange(1.0, k + 1.0)
        P = _poly(values)
        for d in range(k - 1):
            rows.append(P[d])
            names.append(_POLY_NAMES[d] if d < 4 else f"degree {d + 1}")
    if not rows:
        return np.zeros((0, k)), []
    return np.vstack(rows), names


def _same(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


_SPEC = re.compile(
    r"^\s*(?:(?P<op>[a-z]+)\.)?(?P<var>[A-Za-z_][A-Za-z_0-9]*)\s*"
    r"(?:(?P<sep>[@#])\s*(?:(?P<op2>[a-z]+)\.)?(?P<var2>[A-Za-z_][A-Za-z_0-9]*))?\s*$"
)


def parse_contrast_spec(
    text: str, columns: Sequence[str]
) -> Optional[Tuple[Optional[str], str, Optional[str], Optional[str], Optional[str]]]:
    """Parse Stata-style ``op.var``, ``op.var@by`` or ``op.var#op2.var2``.

    Returns ``(op, var, sep, op2, var2)`` or ``None`` when ``text`` is a
    plain column name.
    """
    if text in columns:
        return None
    m = _SPEC.match(text)
    if m is None:
        return None
    op, op2 = m.group("op"), m.group("op2")
    for o in (op, op2):
        if o is not None and o not in OPERATORS:
            raise MethodIncompatibility(
                f"contrast: unknown operator {o!r} in {text!r}; use one of "
                f"{list(OPERATORS)}.",
            )
    if m.group("sep") == "@" and op2 is not None:
        raise MethodIncompatibility(
            f"contrast: the variable after '@' takes no operator ({text!r}).",
        )
    if op is None and m.group("sep") is None:
        return None
    return op, m.group("var"), m.group("sep"), op2, m.group("var2")
