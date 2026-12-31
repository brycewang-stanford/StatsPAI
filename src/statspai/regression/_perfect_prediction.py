"""Stata's perfect-prediction rule for binary-response models.

Before it fits, Stata ``logit`` / ``probit`` / ``cloglog`` look at one
regressor at a time. When a value ``k`` exists such that every success lies
on one side of it and every failure on the other (``k`` itself holds both),
the coefficient is infinite and only the rows at ``k`` inform the others:
the regressor is omitted and the other rows leave the sample. For an
indicator this is the familiar ``"d != 0 predicts failure perfectly"`` and
its mirror image ``"d != 1 predicts success perfectly"``.

When not even one value holds both outcomes, the regressor separates them
completely, nothing is left to estimate and Stata stops with r(2000)
("outcome = x > 3 predicts data perfectly"). So does the caller here. Two
regressors that separate the outcomes only together are not looked at, in
Stata as here: that is found after the fit (``_warn_if_separated``).

Three details follow Stata 18 (161 + 200 small designs, see
``tests/reference_parity/test_perfect_prediction_rule_Stata_parity.py``):

* every cell of a factor term is looked at, the reference level included,
  although the design matrix has no column for it;
* the rule comes before the omission of collinear regressors;
* it is repeated, since rows that leave can make another regressor perfect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    """``label`` was omitted and only the rows where it equals ``keep`` stay.

    The regressor is a column of the design (one entry in ``columns``) or a
    cell of a factor term. A cell is told from the design by its
    ``pattern``: its rows are the multiples of ``pattern`` on ``columns``,
    and the multiple is the regressor's value (1, or the value of the
    continuous variable that the factor is interacted with).
    """

    label: str
    columns: Tuple[str, ...]
    pattern: Tuple[float, ...]
    keep: float

    def certain(self, X: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """Rows of the design ``X`` whose outcome the regressor settles."""
        position = {str(c): j for j, c in enumerate(names)}
        part = X[:, [position[c] for c in self.columns]]
        p = np.asarray(self.pattern, dtype=float)
        value = part @ p / float(p @ p)
        if len(p) > 1:
            size = np.maximum(np.abs(part).max(axis=1), np.abs(value))
            off = np.abs(part - np.outer(value, p)).max(axis=1)
            value = np.where(off <= 1e-9 * size, value, 0.0)
        rows: np.ndarray = np.abs(value - self.keep) > 1e-12 * max(1.0, abs(self.keep))
        return rows


@dataclass
class PerfectPrediction:
    """What the rule did: the rows that stay, the columns that go.

    ``separated`` is ``(regressor, sentence)`` when one regressor separates
    the outcomes completely; the scan stops there.
    """

    keep: np.ndarray
    omitted: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)
    separated: Optional[Tuple[str, str]] = None


class _Columns:
    """Regressors that are columns of the design."""

    def __init__(self, X: np.ndarray, names: Sequence[str], idx: Sequence[int]):
        self.X, self.names = X, names
        self.idx = np.asarray(idx, dtype=int)

    def ranges(
        self, rows: np.ndarray, only: Any = slice(None)
    ) -> Tuple[np.ndarray, np.ndarray]:
        part = self.X[np.ix_(rows, self.idx[only])]
        return part.min(axis=0), part.max(axis=0)

    def value(self, c: int) -> np.ndarray:
        out: np.ndarray = self.X[:, self.idx[c]]
        return out

    def describe(self, c: int, keep: float) -> Tuple[Rule, List[str]]:
        name = str(self.names[self.idx[c]])
        return Rule(name, (name,), (1.0,), keep), [name]


class _Cells:
    """The cells of one factor term, times its continuous part if any."""

    def __init__(
        self,
        X: np.ndarray,
        names: Sequence[str],
        own: Sequence[int],
        span: Sequence[int],
        codes: np.ndarray,
        labels: List[str],
        num: np.ndarray,
    ):
        self.X, self.names, self.own, self.span = X, names, own, list(span)
        self.codes, self.labels, self.num = codes, labels, num

    def ranges(
        self, rows: np.ndarray, only: Any = slice(None)
    ) -> Tuple[np.ndarray, np.ndarray]:
        size = len(self.labels)
        codes, num = self.codes[rows], self.num[rows]
        lo, hi = np.full(size, np.inf), np.full(size, -np.inf)
        np.minimum.at(lo, codes, num)
        np.maximum.at(hi, codes, num)
        # the regressor is zero on the rows of the other cells
        others = np.bincount(codes, minlength=size) < len(codes)
        lo[others] = np.minimum(lo[others], 0.0)
        hi[others] = np.maximum(hi[others], 0.0)
        return lo[only], hi[only]

    def value(self, c: int) -> np.ndarray:
        return np.where(self.codes == c, self.num, 0.0)

    def describe(self, c: int, keep: float) -> Tuple[Rule, List[str]]:
        inside = np.flatnonzero((self.codes == c) & (self.num != 0))
        row = inside[np.argmax(np.abs(self.num[inside]))]
        pattern = self.X[row, self.span] / self.num[row]
        used = tuple(str(self.names[j]) for j in self.span)
        value = self.value(c)
        same = [
            str(self.names[j])
            for j in self.own
            if np.allclose(self.X[:, j], value, rtol=1e-12, atol=0.0)
        ]
        label = same[0] if same else self.labels[c]
        return Rule(label, used, tuple(float(v) for v in pattern), keep), same


def _regressors(
    X: np.ndarray,
    names: Sequence[str],
    design_info: Any,
    frame: Optional[pd.DataFrame],
    order: Sequence[int],
) -> List[Any]:
    """The regressors the rule looks at, in the order the formula has them."""
    terms = getattr(design_info, "term_slices", None)
    if not terms or frame is None:
        return [_Columns(X, names, order)]
    infos = design_info.factor_infos
    kinds = {f: info.type for f, info in infos.items()}
    slices = {t: list(range(s.start, s.stop)) for t, s in terms.items()}
    first = {j: pos for pos, j in enumerate(order)}
    out: List[Any] = []
    values: Dict[Any, np.ndarray] = {}
    for term in sorted(
        slices, key=lambda t: min((first[j] for j in slices[t]), default=0)
    ):
        own = slices[term]
        cats = [f for f in term.factors if kinds[f] == "categorical"]
        nums = [f for f in term.factors if kinds[f] != "categorical"]
        evaluated = None
        if cats:
            evaluated = _evaluate(cats, nums, infos, frame, values)
        if evaluated is None:
            out.append(_Columns(X, names, own))
            continue
        codes, labels, num = evaluated
        # patsy codes a term so that, with the terms it contains, it spans
        # all of its cells: on these columns every cell has its own pattern
        span = [
            j
            for other, idx in slices.items()
            for j in idx
            if {f for f in other.factors if kinds[f] != "categorical"} == set(nums)
            and {f for f in other.factors if kinds[f] == "categorical"} <= set(cats)
        ]
        out.append(_Cells(X, names, own, span, codes, labels, num))
    return out


def _evaluate(
    cats: List[Any],
    nums: List[Any],
    infos: Any,
    frame: pd.DataFrame,
    seen: Dict[Any, np.ndarray],
) -> Optional[Tuple[np.ndarray, List[str], np.ndarray]]:
    """Cell number, cell labels and continuous part of a term on ``frame``;
    ``None`` when a factor cannot be evaluated again on these rows."""
    from patsy import NAAction, PatsyError
    from patsy.categorical import categorical_to_int

    codes = np.zeros(len(frame), dtype=np.int64)
    num = np.ones(len(frame))
    names = [""]
    try:
        for f in cats + nums:
            if f not in seen:
                raw = f.eval(infos[f].state, frame)
                if f in cats:
                    seen[f] = np.asarray(
                        categorical_to_int(raw, infos[f].categories, NAAction())
                    )
                else:
                    seen[f] = np.asarray(raw, dtype=float)
            v = seen[f]
            if v.ndim == 2 and v.shape[1] == 1:
                v = v[:, 0]
            if v.shape != (len(frame),):
                return None
            if f in cats:
                if (v < 0).any():
                    return None
                levels = infos[f].categories
                codes = codes * len(levels) + v
                names = [
                    f"{a}:{f.name()}[{b}]" if a else f"{f.name()}[{b}]"
                    for a in names
                    for b in levels
                ]
                # keep the cells that occur, so that a term of many factors
                # does not enumerate all of its combinations
                found, codes = np.unique(codes, return_inverse=True)
                names = [names[i] for i in found]
            else:
                num = num * v
                names = [f"{a}:{f.name()}" for a in names]
    except (PatsyError, NameError, KeyError, TypeError, ValueError):
        return None
    return codes, names, num


def perfect_prediction(
    y: np.ndarray,
    X: np.ndarray,
    names: Sequence[str],
    design_info: Any = None,
    frame: Optional[pd.DataFrame] = None,
    order: Optional[Sequence[int]] = None,
    used: Optional[np.ndarray] = None,
) -> PerfectPrediction:
    """Apply the rule to the design ``X`` of a 0/1 outcome ``y``.

    ``design_info`` and ``frame`` (the variables on the rows of ``X``) give
    the cells of the factor terms; without them only the columns of ``X``
    are looked at. ``order`` is the order in which the formula writes the
    columns. Rows not in ``used`` (weight zero) have no say.
    """
    n, k = X.shape
    result = PerfectPrediction(np.ones(n, dtype=bool))
    active = np.ones(n, dtype=bool) if used is None else np.asarray(used, dtype=bool)
    if not np.isin(y, (0.0, 1.0)).all():
        return result  # refused later, with its own message
    groups = _regressors(
        X, names, design_info, frame, list(range(k)) if order is None else list(order)
    )
    changed = True
    while changed:
        changed = False
        for group in groups:
            for c in _flagged(group, y, active):
                value = group.value(c)
                found = _split(value[active], y[active])
                if found is None:
                    continue
                keep, how = found
                rule, columns = group.describe(c, keep)
                if how.startswith("="):
                    result.separated = (
                        rule.label,
                        f"outcome = {rule.label} {how[1:]} {keep:g} predicts "
                        "data perfectly",
                    )
                    return result
                gone = active & (value != keep)
                active &= ~gone
                result.keep &= value == keep
                result.rules.append(rule)
                result.omitted.extend(
                    v for v in columns or [rule.label] if v not in result.omitted
                )
                result.notes.append(
                    _note(rule.label, keep, how, y[gone], int(gone.sum()))
                )
                changed = True
    return result


def _flagged(group: Any, y: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Regressors of ``group`` that the rule may omit on the current rows."""
    zeros = np.flatnonzero(active & (y == 0))
    ones = np.flatnonzero(active & (y == 1))
    if not len(zeros) or not len(ones):
        return np.empty(0, dtype=int)
    # Ranges only widen with more rows: a regressor whose ranges overlap in
    # more than a point on the first rows cannot be flagged on all of them.
    # One that is constant on the first rows (a rare indicator) does not
    # overlap in this sense, and all of its rows are read.
    lo0, hi0 = group.ranges(zeros[:1000])
    lo1, hi1 = group.ranges(ones[:1000])
    open_ = np.flatnonzero(~((lo1 < hi0) & (lo0 < hi1)))
    if not len(open_):
        return open_
    lo0, hi0 = group.ranges(zeros, open_)
    lo1, hi1 = group.ranges(ones, open_)
    varies = np.minimum(lo0, lo1) < np.maximum(hi0, hi1)
    out: np.ndarray = open_[varies & ((hi0 <= lo1) | (hi1 <= lo0))]
    return out


def _split(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, str]]:
    """``(k, how)`` when ``x`` separates the outcomes except at ``k``.

    ``how`` is the side of ``k`` on which the outcome is 1. When no value
    holds both outcomes, ``k`` is the largest value of the lower group and
    ``how`` starts with ``=``: the separation is complete.
    """
    x0, x1 = x[y == 0], x[y == 1]
    if not len(x0) or not len(x1) or x.min() == x.max():
        return None
    if x0.max() == x1.min():
        return float(x0.max()), ">"
    if x1.max() == x0.min():
        return float(x1.max()), "<"
    if x0.max() < x1.min():
        return float(x0.max()), "=>"
    if x1.max() < x0.min():
        return float(x1.max()), "=<="
    return None


def _note(label: str, keep: float, how: str, outcome: np.ndarray, gone: int) -> str:
    if outcome.min() == outcome.max():
        what = "success" if outcome[0] == 1 else "failure"
        head = f"{label} != {keep:g} predicts {what} perfectly"
    else:
        head = (
            f"outcome = {label} {how} {keep:g} predicts data perfectly "
            f"except for the {label} == {keep:g} subsample"
        )
    return f"{head}; {label} omitted and {gone} obs not used"
