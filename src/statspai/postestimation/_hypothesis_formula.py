"""Formula, weight-matrix and number hypotheses of ``sp.hypotheses``.

``"difference ~ reference"`` is R ``marginaleffects``' formula hypothesis
(GPL-3, run as a black box): the left side says how two estimates are
compared, the right side which ones, and ``| g`` keeps the comparisons
within the groups of a column. Every result is a function of the vector of
estimates with an analytic gradient, so its standard error uses their joint
covariance.
"""

from __future__ import annotations

import re
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = [
    "FormulaHypothesis",
    "Restrictions",
    "formula_restrictions",
    "is_formula",
    "matrix_restrictions",
    "row_labels",
]

LEFT_SIDES = ("difference", "ratio")
RIGHT_SIDES = (
    "reference",
    "revreference",
    "sequential",
    "revsequential",
    "pairwise",
    "revpairwise",
    "meandev",
    "meanotherdev",
    "trt_vs_ctrl",
    "poly",
    "helmert",
)
_DOT_PRODUCT = ("poly", "helmert")
_STAT_COLUMNS = {
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
}


class FormulaHypothesis(NamedTuple):
    """``left ~ right | group``, parsed."""

    left: str
    right: str
    group: Tuple[str, ...]


class Restrictions(NamedTuple):
    """Functions of the estimates: values, gradient rows and labels."""

    labels: pd.DataFrame
    value: np.ndarray
    gradient: np.ndarray
    null: float


def is_formula(hypothesis: Any) -> bool:
    return isinstance(hypothesis, str) and "~" in hypothesis


def parse_formula(text: str) -> FormulaHypothesis:
    """Parse ``"difference ~ reference | g"``; refuse anything else."""
    left, _, rest = text.partition("~")
    right, _, group = rest.partition("|")
    left, right = left.strip().lower(), right.strip().lower()
    groups = tuple(g.strip() for g in re.split(r"[+,]", group) if g.strip())
    hint = (
        f"Write 'left ~ right' or 'left ~ right | column' with left one of "
        f"{list(LEFT_SIDES)} (or empty) and right one of {list(RIGHT_SIDES)}."
    )
    if left not in ("",) + LEFT_SIDES or right not in RIGHT_SIDES:
        raise MethodIncompatibility(
            f"hypotheses: cannot read the formula hypothesis {text!r}.",
            recovery_hint=hint,
            diagnostics={"left": left, "right": right, "group": list(groups)},
        )
    if "|" in text and not groups:
        raise MethodIncompatibility(
            f"hypotheses: {text!r} has no column after '|'.", recovery_hint=hint
        )
    if right in _DOT_PRODUCT and left:
        raise MethodIncompatibility(
            f"hypotheses: {right!r} contrasts are weighted sums of the "
            f"estimates; they take no {left!r} on the left.",
            recovery_hint=f"Write '~ {right}'.",
        )
    return FormulaHypothesis(left or "difference", right, groups)


def row_labels(table: Optional[pd.DataFrame], n: int, group: Sequence[str]) -> List:
    """A name for each estimate.

    A short table (averages) is named by the columns that tell its rows
    apart; other estimates are ``b1``, ``b2`` ... by position.
    """
    plain = [f"b{i + 1}" for i in range(n)]
    if table is None:
        return plain
    if "rowid" in table.columns or table.attrs.get("unit_level", False):
        return plain
    cols = [
        c
        for c in table.columns
        if c not in _STAT_COLUMNS
        and c not in group
        and table[c].nunique(dropna=False) > 1
    ]
    if not cols:
        return plain
    names = [" ".join(str(v) for v in row) for row in table[cols].to_numpy(object)]
    keyed = [tuple(r) for r in table[list(group) + cols].to_numpy(object)]
    return names if len(set(map(str, keyed))) == n else plain


def _pairs(right: str, n: int) -> List[Tuple[int, int]]:
    """``(high, low)`` positions of the two-estimate comparisons."""
    kind = right[3:] if right.startswith("rev") else right
    if kind == "reference":
        pairs = [(i, 0) for i in range(1, n)]
    elif kind == "sequential":
        pairs = [(i, i - 1) for i in range(1, n)]
    elif right == "revpairwise":
        return [(i, j) for j in range(1, n) for i in range(j)]
    else:
        pairs = [(j, i) for i in range(n) for j in range(i + 1, n)]
    return [(b, a) for a, b in pairs] if right.startswith("rev") else pairs


def _two_sides(
    right: str, names: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, str]]]:
    """Weight rows ``A`` (first side) and ``B`` (second side) with labels."""
    n = len(names)
    eye = np.eye(n)
    if right == "meandev":
        side: np.ndarray = np.full((n, n), 1.0 / n)
        return eye, side, [(f"({m})", "Mean") for m in names]
    if right == "meanotherdev":
        side = (np.ones((n, n)) - eye) / (n - 1)
        return eye, side, [(f"({m})", "Mean (other)") for m in names]
    if right == "trt_vs_ctrl":
        treated = np.full((1, n), 1.0 / (n - 1))
        treated[0, 0] = 0.0
        return treated, eye[:1], [("Mean(Trt)", "Ctrl")]
    pairs = _pairs(right, n)
    a = eye[[i for i, _ in pairs]]
    b = eye[[j for _, j in pairs]]
    return a, b, [(f"({names[i]})", f"({names[j]})") for i, j in pairs]


_POLY_NAMES = ("Linear", "Quadratic", "Cubic", "Quartic", "Quintic")


def _dot_product(right: str, n: int) -> Tuple[np.ndarray, List[str]]:
    """Orthonormal polynomial contrasts, or Helmert contrasts (level ``k+1``
    times ``k`` minus the sum of the first ``k``), one row each."""
    if right == "helmert":
        W = np.zeros((n - 1, n))
        for k in range(1, n):
            W[k - 1, :k] = -1.0
            W[k - 1, k] = k
        return W, [f"Helmert {k}" for k in range(1, n)]
    x = np.arange(n, dtype=float) - (n - 1) / 2.0
    q, r = np.linalg.qr(np.vander(x, n, increasing=True))
    q = q * np.sign(np.diag(r))
    names = [
        _POLY_NAMES[k] if k < len(_POLY_NAMES) else f"Order {k + 1}"
        for k in range(n - 1)
    ]
    return q[:, 1:].T, names


def formula_restrictions(
    text: str, beta: np.ndarray, table: Optional[pd.DataFrame], names: Sequence[str]
) -> Restrictions:
    """Evaluate a formula hypothesis at the estimates ``beta``."""
    parsed = parse_formula(text)
    n = beta.size
    group_frame: Optional[pd.DataFrame] = None
    blocks: List[Tuple[Tuple[Any, ...], np.ndarray]] = [((), np.arange(n))]
    if parsed.group:
        missing = [g for g in parsed.group if table is None or g not in table.columns]
        if missing:
            have = [] if table is None else [str(c) for c in table.columns]
            raise MethodIncompatibility(
                f"hypotheses: {missing} in {text!r} are not columns of the "
                "table of estimates.",
                recovery_hint="Group by a column the table shows (add it to by=): "
                f"{[c for c in have if c not in _STAT_COLUMNS]}.",
            )
        assert table is not None
        group_frame = table[list(parsed.group)].reset_index(drop=True)
        keys = [tuple(r) for r in group_frame.to_numpy(object)]
        blocks = []
        for key in dict.fromkeys(keys):
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            blocks.append((key, idx))
    labels = list(names) or row_labels(table, n, parsed.group)
    largest = max(len(idx) for _, idx in blocks)
    pairs = largest * (largest - 1) / 2 if "pairwise" in parsed.right else largest
    if pairs * n * len(blocks) > 5e7:
        raise MethodIncompatibility(
            f"hypotheses: {text!r} on {n} estimates is {pairs:,.0f} contrasts "
            "per group.",
            recovery_hint="Average first (avg_predictions / avg_comparisons with "
            "by=), or evaluate at a few rows (newdata=sp.datagrid(...)).",
            diagnostics={"n_estimates": int(n)},
        )
    values: List[np.ndarray] = []
    grads: List[np.ndarray] = []
    metas: List[pd.DataFrame] = []
    for key, idx in blocks:
        m = len(idx)
        if m < 2:
            raise MethodIncompatibility(
                f"hypotheses: {text!r} compares estimates, and there is a "
                f"single one{f' in the group {key}' if key else ''}.",
                recovery_hint="Use a table with two or more rows (per group).",
            )
        b = beta[idx]
        local = [labels[i] for i in idx]
        if parsed.right in _DOT_PRODUCT:
            W, shown = _dot_product(parsed.right, m)
            value, local_grad = W @ b, W
        else:
            A, B, sides = _two_sides(parsed.right, local)
            first, second = A @ b, B @ b
            if parsed.left == "difference":
                value, local_grad = first - second, A - B
                shown = [f"{p} - {q}" for p, q in sides]
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    value = first / second
                    local_grad = A / second[:, None] - B * (first / second**2)[:, None]
                shown = [f"{p} / {q}" for p, q in sides]
        G = np.zeros((len(value), n))
        G[:, idx] = local_grad
        meta = pd.DataFrame({"hypothesis": shown})
        for column, level in zip(parsed.group, key):
            meta[column] = [level] * len(shown)
        values.append(value)
        grads.append(G)
        metas.append(meta)
    return Restrictions(
        pd.concat(metas, ignore_index=True),
        np.concatenate(values),
        np.vstack(grads),
        1.0 if parsed.left == "ratio" else 0.0,
    )


def matrix_restrictions(weights: Any, n: int, fn: str = "hypotheses") -> Restrictions:
    """Weighted sums of the estimates: one column of ``weights`` each.

    A vector is one sum; the columns of a DataFrame name theirs. ``value``
    is left to the caller (``gradient @ estimates``).
    """
    if isinstance(weights, pd.DataFrame):
        names = [str(c) for c in weights.columns]
        W = weights.to_numpy(dtype=float)
    else:
        W = np.asarray(weights, dtype=float)
        W = W[:, None] if W.ndim == 1 else W
        names = ["custom"] * (W.shape[1] if W.ndim == 2 else 0)
    if W.ndim != 2 or W.shape[0] != n:
        raise MethodIncompatibility(
            f"{fn}: the weights need one row per estimate ({n}); got shape "
            f"{W.shape}.",
            recovery_hint="Each column of the matrix is one weighted sum of "
            "the estimates, e.g. [1, -1, 0].",
        )
    return Restrictions(
        pd.DataFrame({"term": names}), np.zeros(W.shape[1]), W.T.copy(), 0.0
    )
