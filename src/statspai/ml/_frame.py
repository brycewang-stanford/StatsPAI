"""Outcome and predictors of the prediction models: formula or names, types,
factor levels, numeric matrices, folds."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility

_FACTOR = re.compile(r"^(?:C|factor|i)\(\s*`?([^()`]+?)`?\s*\)$")


def is_categorical(s: pd.Series) -> bool:
    return bool(
        pd.api.types.is_bool_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
    )


def _levels(s: pd.Series) -> List[Any]:
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().unique())
        return [c for c in s.cat.categories if c in present]
    values = list(pd.unique(s.dropna()))
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


@dataclass
class Predictors:
    """The predictors as they were at fit time, and how to rebuild them."""

    names: List[str]
    sources: Dict[str, str]  # column the predictor comes from
    levels: Dict[str, List[Any]]  # categorical predictors only
    ordered: List[str]
    computed: Dict[str, Any] = field(default_factory=dict)  # patsy design infos
    function: str = ""

    def raw(self, data: pd.DataFrame) -> pd.DataFrame:
        """The predictors of new data, missing values left in place."""
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                f"{self.function}: predictions need a DataFrame with the "
                f"predictors {self.names[:5]}.",
                recovery_hint="Pass pd.DataFrame(values, columns=names).",
            )
        need = sorted({self.sources[c] for c in self.names if c in self.sources})
        check_columns(data, {"x": need}, function=self.function)
        out = {}
        for c in self.names:
            if c in self.computed:
                out[c] = _evaluate(self.computed[c], data)
            else:
                out[c] = data[self.sources[c]]
        frame = pd.DataFrame(out, index=data.index)
        for c, levels in self.levels.items():
            seen = set(levels)
            new = [v for v in pd.unique(frame[c].dropna()) if v not in seen]
            if new:
                raise MethodIncompatibility(
                    f"{self.function}: {c!r} takes values in the new data that "
                    f"were not in the training data: {new[:5]}.",
                    recovery_hint="Drop those rows or refit with them.",
                )
        for c in self.names:
            if c not in self.levels and is_categorical(frame[c]):
                raise MethodIncompatibility(
                    f"{self.function}: {c!r} was numeric in the training data "
                    "and is not in the new data.",
                    recovery_hint="Convert it with pd.to_numeric.",
                )
        return frame

    def codes(self, frame: pd.DataFrame) -> np.ndarray:
        """``n x p`` floats: numbers as they are, categories as their code."""
        out = np.empty((len(frame), len(self.names)))
        for j, c in enumerate(self.names):
            if c in self.levels:
                code = pd.Categorical(frame[c], categories=self.levels[c]).codes
                out[:, j] = np.where(code < 0, np.nan, code)
            else:
                out[:, j] = frame[c].to_numpy(dtype=float, na_value=np.nan)
        return out

    def dummies(
        self, frame: pd.DataFrame, drop_first: bool = False
    ) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """``(matrix, column names, position of the predictor behind each)``:
        an indicator for every level (all but the first with ``drop_first``);
        a two-level predictor takes one indicator either way."""
        codes = self.codes(frame)
        cols: List[np.ndarray] = []
        names: List[str] = []
        owner: List[int] = []
        for j, c in enumerate(self.names):
            if c not in self.levels:
                cols.append(codes[:, j])
                names.append(c)
                owner.append(j)
                continue
            skip = drop_first or len(self.levels[c]) <= 2
            for k, level in enumerate(self.levels[c]):
                if skip and k == 0:
                    continue
                hit = (codes[:, j] == k).astype(float)
                cols.append(np.where(np.isnan(codes[:, j]), np.nan, hit))
                names.append(f"{c}[{level}]")
                owner.append(j)
        M = np.column_stack(cols) if cols else np.empty((len(frame), 0))
        return M, names, np.array(owner, dtype=int)


@dataclass
class Training:
    """Complete cases of one problem."""

    y: np.ndarray  # floats, or codes of ``classes``
    classes: Optional[List[Any]]
    outcome: str
    frame: pd.DataFrame
    predictors: Predictors
    keep: np.ndarray  # rows of the data that were used
    weights: np.ndarray

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def classification(self) -> bool:
        return self.classes is not None


def _evaluate(info: Any, data: pd.DataFrame) -> pd.Series:
    import patsy

    M = patsy.build_design_matrices([info], data, NA_action=patsy.NAAction(NA_types=[]))
    return pd.Series(np.asarray(M[0])[:, 0], index=data.index)


def _formula_terms(
    rhs: str, data: pd.DataFrame, outcome: str, function: str
) -> Tuple[List[str], Dict[str, Any]]:
    """Predictors of a right-hand side: ``.``, names, ``C(name)`` and
    expressions, joined by ``+``; ``- name`` removes one."""
    parts: List[str] = []
    depth, start = 0, 0
    quoted = False
    for i, ch in enumerate(rhs):
        if ch == "`":
            quoted = not quoted
        elif not quoted and ch in "([":
            depth += 1
        elif not quoted and ch in ")]":
            depth -= 1
        elif not quoted and depth == 0 and ch in "+-" and rhs[start:i].strip():
            parts.append(rhs[start:i].strip())
            start = i
    parts.append(rhs[start:].strip())
    terms: List[str] = []
    computed: Dict[str, Any] = {}
    for part in parts:
        minus = part.startswith("-")
        name = part.lstrip("+-").strip()
        if name in ("0", "1"):
            continue
        if not name:
            raise MethodIncompatibility(f"{function}: empty term in {rhs!r}.")
        got: List[str]
        if name == ".":
            got = [str(c) for c in data.columns if c != outcome]
        else:
            got = [name.strip("`")]
        if minus:
            terms = [t for t in terms if t not in got]
            continue
        for t in got:
            if t not in terms:
                terms.append(t)
    return terms, computed


def _design_info(expression: str, data: pd.DataFrame, function: str) -> Any:
    import patsy

    if re.search(r"[:*/]", re.sub(r"\([^()]*\)|`[^`]*`", "", expression)):
        raise MethodIncompatibility(
            f"{function}: the term {expression!r} is an interaction; the model "
            "finds those by itself.",
            recovery_hint="List the predictors joined by '+'; write I(a * b) "
            "for a product column.",
        )
    functions = {
        k: getattr(np, k)
        for k in ("log", "log1p", "log10", "log2", "exp", "sqrt", "abs", "sin", "cos")
    }
    try:
        M = patsy.dmatrix(
            f"0 + {expression}",
            data,
            eval_env=patsy.EvalEnvironment([{**functions, "np": np}]),
            NA_action=patsy.NAAction(NA_types=[]),
        )
    except patsy.PatsyError as exc:
        raise MethodIncompatibility(
            f"{function}: cannot read the term {expression!r} ({exc}).",
            recovery_hint="Write 'y ~ a + b + log(c)' or pass y= and x=.",
        ) from exc
    if M.shape[1] != 1:
        raise MethodIncompatibility(
            f"{function}: the term {expression!r} gives {M.shape[1]} columns; "
            "a predictor must be one column.",
            recovery_hint="Write C(name) for a categorical column.",
        )
    return M.design_info


def read_training(
    data: Any,
    y: Optional[str],
    x: Union[None, str, Sequence[str]],
    formula: Optional[str],
    task: str,
    weights: Optional[str],
    function: str,
) -> Training:
    """Complete cases with the outcome and predictors typed."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{function}: data must be a DataFrame.",
            recovery_hint="Pass pd.DataFrame(values, columns=names).",
        )
    if task not in ("auto", "regression", "classification"):
        raise MethodIncompatibility(
            f"{function}: task must be 'auto', 'regression' or "
            f"'classification', got {task!r}."
        )
    if formula is None and isinstance(y, str) and "~" in y and x is None:
        formula, y = y, None
    factors: List[str] = []
    infos: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                f"{function}: pass either formula= or y= and x=, not both."
            )
        if formula.count("~") != 1:
            raise MethodIncompatibility(
                f"{function}: formula must read 'y ~ a + b', got {formula!r}."
            )
        left, right = (p.strip() for p in formula.split("~"))
        hit = _FACTOR.match(left)
        if hit:
            left, task = hit.group(1), "classification"
        left = left.strip("`")
        outcome = left
        names, _ = _formula_terms(right, data, left, function)
        clean: List[str] = []
        for t in names:
            hit = _FACTOR.match(t)
            if t in data.columns:
                name, sources[t] = t, t
            elif hit:
                name = hit.group(1).strip()
                sources[name] = name
                factors.append(name)
            elif re.fullmatch(r"[\w.]+", t):
                name, sources[t] = t, t  # reported below as a missing column
            else:
                name, infos[t] = t, _design_info(t, data, function)
            if name not in clean:
                clean.append(name)
        names = clean
        check_columns(data, {"formula": list(sources.values())}, function=function)
        if left in data.columns:
            target = data[left]
        elif re.fullmatch(r"[\w.]+", left):
            check_columns(data, {"y": left}, function=function)
            raise AssertionError  # check_columns raised
        else:
            target = _evaluate(_design_info(left, data, function), data)
    else:
        if y is None or x is None:
            raise MethodIncompatibility(
                f"{function}: pass y= and x=, or formula='y ~ a + b'.",
                recovery_hint="formula='y ~ .' uses every other column.",
            )
        names = [x] if isinstance(x, str) else list(x)
        check_columns(data, {"y": y, "x": names}, function=function)
        outcome, target = y, data[y]
        sources = {c: c for c in names}
    if outcome in names:
        raise MethodIncompatibility(
            f"{function}: the outcome {outcome!r} is also a predictor.",
            recovery_hint="Remove it from x.",
        )
    if not names:
        raise MethodIncompatibility(f"{function}: at least one predictor is required.")
    if len(set(names)) != len(names):
        raise MethodIncompatibility(f"{function}: a predictor is listed twice.")
    frame = pd.DataFrame(
        {
            c: _evaluate(infos[c], data) if c in infos else data[sources[c]]
            for c in names
        },
        index=data.index,
    )
    w = np.ones(len(data))
    if weights is not None:
        check_columns(data, {"weights": weights}, function=function)
        w = data[weights].to_numpy(dtype=float, na_value=np.nan)
        if (w < 0).any():
            raise MethodIncompatibility(f"{function}: weights must not be negative.")
    for c in names:
        if pd.api.types.is_datetime64_any_dtype(frame[c]):
            raise MethodIncompatibility(
                f"{function}: {c!r} is a date; pass a number (a year, days since).",
            )
    keep = (frame.notna().all(axis=1) & target.notna()).to_numpy()
    keep = keep & np.isfinite(w) & (w > 0)
    dropped = len(data) - int(keep.sum())
    if dropped:
        warnings.warn(
            f"{function}: {dropped} of {len(data)} rows dropped (missing values"
            + (" or zero weights)." if weights else ")."),
            UserWarning,
            stacklevel=4,
        )
    frame, target = frame.loc[keep], target.loc[keep]
    if len(frame) < 2:
        raise DataInsufficient(f"{function}: fewer than two complete rows.")
    levels = {
        c: _levels(frame[c]) for c in names if c in factors or is_categorical(frame[c])
    }
    ordered = [
        c
        for c in levels
        if isinstance(frame[c].dtype, pd.CategoricalDtype) and frame[c].cat.ordered
    ]
    text = is_categorical(target)
    classes: Optional[List[Any]] = None
    if task == "classification" or (task == "auto" and text):
        classes = _levels(target)
        values = pd.Categorical(target, categories=classes).codes.astype(float)
        if len(classes) < 2:
            raise DataInsufficient(f"{function}: the outcome has a single class.")
        if not text and len(classes) > 30:
            raise MethodIncompatibility(
                f"{function}: {outcome!r} is numeric with {len(classes)} distinct "
                "values; classification is for classes.",
                recovery_hint="Use task='regression'.",
            )
    elif text:
        raise MethodIncompatibility(
            f"{function}: {outcome!r} is not numeric; task='regression' needs a "
            "number.",
            recovery_hint="Use task='classification'.",
        )
    else:
        values = target.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise MethodIncompatibility(f"{function}: the outcome is not finite.")
    predictors = Predictors(names, sources, levels, ordered, infos, function)
    if not np.isfinite(predictors.codes(frame)).all():
        raise MethodIncompatibility(
            f"{function}: the predictors hold infinite values.",
            recovery_hint="Replace them or drop the rows.",
        )
    return Training(values, classes, outcome, frame, predictors, keep, w[keep])


def folds_of(
    t: Training,
    data: pd.DataFrame,
    foldid: Union[None, str, Sequence[Any]],
    n_folds: int,
    rng: np.random.Generator,
    function: str,
) -> np.ndarray:
    """Fold number of each row used: the caller's, or drawn at random and
    balanced within the classes of the outcome."""
    if foldid is not None:
        if isinstance(foldid, str):
            check_columns(data, {"foldid": foldid}, function=function)
            raw = data[foldid].to_numpy()
        else:
            raw = np.asarray(foldid)
        if len(raw) == len(t.keep):
            raw = raw[t.keep]
        elif len(raw) != t.n:
            raise MethodIncompatibility(
                f"{function}: foldid has {len(raw)} values for {len(t.keep)} rows."
            )
        if pd.isna(raw).any():
            raise MethodIncompatibility(f"{function}: foldid holds missing values.")
        codes = np.asarray(pd.factorize(raw, sort=True)[0])
        if codes.max() < 1:
            raise MethodIncompatibility(f"{function}: foldid needs two folds or more.")
        return codes
    if not 2 <= int(n_folds) <= t.n:
        raise MethodIncompatibility(
            f"{function}: n_folds must lie between 2 and the {t.n} rows.",
            recovery_hint="n_folds=10 is usual.",
        )
    out = np.empty(t.n, dtype=int)
    groups = t.y if t.classification else np.zeros(t.n)
    at = 0
    for g in np.unique(groups):
        rows = rng.permutation(np.flatnonzero(groups == g))
        out[rows] = (at + np.arange(len(rows))) % int(n_folds)
        at += len(rows)
    return out


def error_of(t: Training, rows: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Loss of each of ``rows``: squared error, or 1 for a wrong class."""
    if t.classification:
        return np.asarray((prediction != t.y[rows]).astype(float))
    return np.asarray((prediction - t.y[rows]) ** 2)


def wrap_prediction(
    out: np.ndarray, data: pd.DataFrame, missing: np.ndarray, classes: Any, kind: str
) -> Any:
    """Predictions of the complete rows spread over all rows of ``data``."""
    n = len(data)
    if kind == "prob":
        full = np.full((n, out.shape[1]), np.nan)
        full[~missing] = out
        return pd.DataFrame(full, index=data.index, columns=list(classes))
    if classes is not None and kind == "class":
        labels = np.empty(n, dtype=object)
        labels[~missing] = np.asarray(classes, dtype=object)[out.astype(int)]
        if missing.any():
            labels[missing] = np.nan
            return pd.Series(labels, index=data.index)
        return pd.Series(labels, index=data.index).infer_objects()
    full1 = np.full(n, np.nan)
    full1[~missing] = out
    return pd.Series(full1, index=data.index)
