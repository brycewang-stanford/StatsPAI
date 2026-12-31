"""Package-level fail-loud input-validation primitives.

A recurring reliability defect across StatsPAI estimators is the pattern::

    df = data[[col_a, col_b, *covs]].dropna()
    ... linear algebra on df ...

which (a) surfaces a typo'd column name as a cryptic
``KeyError: "['x'] not in index"`` rather than a named, actionable error,
and (b) silently returns a NaN/garbage estimate when the frame is empty,
all-NaN, or has fewer complete rows than parameters — the "吞异常返回 NaN"
anti-pattern design principle 7 forbids.

These two helpers centralise the guard (CLAUDE.md §4: shared primitive, not
re-implemented per estimator).  Every failure raises
:class:`~statspai.exceptions.StatsPAIError` (the agent-native umbrella,
carrying a ``recovery_hint`` and ``diagnostics``); the too-few-rows case
uses :class:`~statspai.exceptions.DataInsufficient`, which is *also* a
:class:`ValueError`.  So ``except sp.StatsPAIError`` catches every case and
``except ValueError`` still catches the data-size failures.
"""

from __future__ import annotations

import re
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import pandas as pd

from .exceptions import (
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIError,
)


def warn_unused(function: str, names: Iterable[str], stacklevel: int = 3) -> None:
    """Say that arguments were accepted and do nothing (a typo, usually)."""
    names = sorted(names)
    if names:
        warnings.warn(
            f"{function}: {', '.join(n + '=' for n in names)} is not an argument "
            "of this function and was ignored.",
            UserWarning,
            stacklevel=stacklevel,
        )


def require_choice(
    value: Any, choices: Iterable[Any], *, argument: str, function: str
) -> None:
    """Refuse a value that is not among the choices of an option.

    An unknown string that falls through to an ``else`` branch gives the
    numbers of another choice without a word.
    """
    known = list(choices)
    if not any(value is c or value == c for c in known):
        listed = ", ".join(repr(c) for c in known)
        raise MethodIncompatibility(
            f"{function}: {argument} must be one of {listed}; got {value!r}.",
            recovery_hint=f"Pass {argument}={known[0]!r} or another listed value.",
            diagnostics={"argument": argument, "value": str(value)},
        )


def require_columns(
    data: pd.DataFrame, columns: Sequence[str], *, function: str
) -> None:
    """Validate that ``data`` is a frame carrying every required column.

    A wrong type raises :class:`~statspai.exceptions.StatsPAIError`; a missing
    column raises :class:`~statspai.exceptions.ColumnNotFound` (a
    :class:`~statspai.exceptions.DataInsufficient`, hence a ``ValueError``
    *and* a ``StatsPAIError``, with ``diagnostics["did_you_mean"]``) whose
    message contains the
    conventional ``"Missing columns"`` phrase plus the offending names — far
    more actionable than the bare ``KeyError: "['typo'] not in index"`` pandas
    would otherwise raise, while staying back-compatible with callers that
    ``except ValueError`` on the long-standing missing-column contract.
    """
    if not isinstance(data, pd.DataFrame):
        raise StatsPAIError(
            f"{function}: `data` must be a pandas DataFrame, got "
            f"{type(data).__name__}.",
            recovery_hint="Pass a pandas DataFrame whose columns include the "
            "variables named in the call.",
            diagnostics={"received_type": type(data).__name__},
        )
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            message=f"{function}: Missing columns {missing} — not found in data.",
        )


def missing_named_columns(
    columns: Union[Mapping[str, Any], Sequence[Any]], available: Iterable[Any]
) -> Dict[str, Any]:
    """``{label: column}`` for every requested column absent from ``available``.

    ``columns`` is either ``{argument_label: column_or_columns}`` or a plain
    sequence of column names (each labelled by itself).  ``None`` values are
    skipped; a list / tuple value under ``label`` is expanded element-wise to
    ``label[i]`` so the label says which entry of the user's list is wrong.
    Unhashable values (an array passed where a name is also accepted) are
    not column names and are skipped.
    """
    avail = set(available)

    def _absent(col: Any) -> bool:
        # arrays / Series passed in place of a name are not column names
        try:
            return col is not None and col not in avail
        except TypeError:
            return False

    if isinstance(columns, Mapping):
        items = list(columns.items())
    else:
        items = [(str(c), c) for c in columns]
    missing: Dict[str, Any] = {}
    for label, value in items:
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            for i, col in enumerate(value):
                if _absent(col):
                    missing[f"{label}[{i}]"] = col
        elif _absent(value):
            missing[str(label)] = value
    return missing


def check_columns(
    data: pd.DataFrame,
    columns: Union[Mapping[str, Any], Sequence[Any]],
    *,
    function: Optional[str] = None,
    message: Optional[str] = None,
    recovery_hint: Optional[str] = None,
    extra_hint: Optional[str] = None,
    extra_diagnostics: Optional[Dict[str, Any]] = None,
) -> None:
    """Raise :class:`~statspai.exceptions.ColumnNotFound` for absent columns.

    The column-name guard every estimator needs, with ``did_you_mean``
    suggestions.  ``columns`` follows :func:`missing_named_columns`:
    ``{"y": y, "treat": treat, "covariates": covariates}`` labels each
    missing column with the argument the caller typed.

    Examples
    --------
    >>> import pandas as pd
    >>> from statspai._input_validation import check_columns
    >>> from statspai.exceptions import ColumnNotFound
    >>> df = pd.DataFrame({"wage": [1.0], "x1": [0.0]})
    >>> try:
    ...     check_columns(df, {"y": "wage", "covariates": ["x11"]})
    ... except ColumnNotFound as e:
    ...     print(e.diagnostics["did_you_mean"])
    {'covariates[0]': 'x1'}
    """
    missing = missing_named_columns(columns, data.columns)
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            message=message,
            recovery_hint=recovery_hint,
            context=function,
            extra_hint=extra_hint,
            extra_diagnostics=extra_diagnostics,
        )


#: The one message every estimator gives for ``inf`` in the data, so the
#: same input is refused the same way whichever estimator reads it.
ZERO_DF_COEF_ONLY_HINT = (
    "With as many complete observations as parameters a full-rank design "
    "still identifies the coefficients, but no residual variance, standard "
    "error, t statistic, p-value or interval exists. Pass coef_only=True to "
    "get the coefficients with every inferential field NaN, or provide more "
    "observations / drop regressors."
)

INFINITE_VALUES_HINT = (
    "Infinite values are not missing values, so they are neither dropped "
    "nor passed to the estimator. Fix the step that produced them (a log "
    "of zero, a division by zero), or recode them as missing with "
    "data.replace([np.inf, -np.inf], np.nan) to have those rows dropped "
    "like any other missing value. A column read only as category labels "
    "(the first argument of C() / i() / factor(), or a fixed effect after "
    "'|') may hold inf, e.g. event time -inf for never-treated units; "
    "every other use of that column must then be categorical too."
)


def _infinite_count(values: Any) -> int:
    """Number of ``+inf`` / ``-inf`` entries in a column (NaN not counted)."""
    import numpy as np

    if isinstance(values, pd.Series):
        dtype = values.dtype
        if isinstance(dtype, np.dtype):
            if dtype.kind not in "fc":
                if dtype.kind != "O":
                    return 0  # integers, bools, datetimes hold no inf
                return int(
                    sum(
                        1
                        for v in values.to_numpy()
                        if isinstance(v, float) and np.isinf(v)
                    )
                )
            arr = values.to_numpy()
        else:
            if not pd.api.types.is_float_dtype(dtype):
                return 0
            arr = values.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = np.asarray(values)
        if arr.dtype.kind not in "fc":
            return 0
    if arr.size == 0 or np.isfinite(arr).all():
        return 0
    return int(np.isinf(arr).sum())


def infinite_values_by_column(
    data: pd.DataFrame, columns: Iterable[Any]
) -> Dict[str, int]:
    """``{column: number of ±inf values}`` for the named columns that hold any.

    Names that are ``None`` or not columns of ``data`` are skipped (the
    caller's column check reports those). Missing values are not counted:
    they are the caller's listwise-deletion business, ``inf`` is not.
    """
    out: Dict[str, int] = {}
    if not isinstance(data, pd.DataFrame):
        return out
    seen = set()
    for col in columns:
        try:
            if col is None or col in seen or col not in data.columns:
                continue
        except TypeError:  # an unhashable array passed in place of a name
            continue
        seen.add(col)
        series = data[col]
        if isinstance(series, pd.DataFrame):  # duplicated column name
            continue
        n_inf = _infinite_count(series)
        if n_inf:
            out[str(col)] = n_inf
    return out


def raise_infinite(
    counts: Mapping[str, int], *, function: str, n_rows: Optional[int] = None
) -> None:
    """Raise the shared refusal for ``counts`` (``{column: n_inf}``) if any."""
    if not counts:
        return
    from .exceptions import DataInsufficient

    total = int(sum(counts.values()))
    cols = ", ".join(f"{c!r} ({n})" for c, n in counts.items())
    diagnostics: Dict[str, Any] = {
        "infinite_by_column": dict(counts),
        "n_infinite": total,
    }
    if n_rows is not None:
        diagnostics["n_rows_infinite"] = int(n_rows)
    raise DataInsufficient(
        f"{function}: {total} infinite value(s) in the data -- by column: " f"{cols}.",
        recovery_hint=INFINITE_VALUES_HINT,
        diagnostics=diagnostics,
    )


def require_finite(
    data: pd.DataFrame, columns: Iterable[Any], *, function: str
) -> None:
    """Refuse ``+inf`` / ``-inf`` in the columns an estimator uses.

    The package-wide policy for non-finite values: a missing value (NaN) is
    handled by the estimator's own missing-data rule (usually listwise
    deletion with an ``AssumptionWarning``), while an infinite value raises
    :class:`~statspai.exceptions.DataInsufficient` naming each column and its
    count. ``inf`` almost always comes from a transformation that failed
    (``log(0)``, ``x / 0``), so dropping it silently would hide the error and
    propagating it returns a meaningless number.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from statspai._input_validation import require_finite
    >>> from statspai.exceptions import DataInsufficient
    >>> df = pd.DataFrame({"y": [1.0, np.inf, 2.0], "x": [0.0, 1.0, np.nan]})
    >>> try:
    ...     require_finite(df, ["y", "x"], function="demo")
    ... except DataInsufficient as e:
    ...     print(e.diagnostics["infinite_by_column"])
    {'y': 1}
    """
    counts = infinite_values_by_column(data, columns)
    if not counts:
        return
    import numpy as np

    hit = np.zeros(len(data), dtype=bool)
    for col in counts:
        values = pd.to_numeric(data[col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        hit |= np.isinf(values)
    raise_infinite(counts, function=function, n_rows=int(hit.sum()))


def clean_frame(
    data: pd.DataFrame,
    columns: Sequence[str],
    *,
    function: str,
    n_params: int,
    missing: str = "drop",
) -> pd.DataFrame:
    """Validate columns, drop incomplete rows, enforce an identification floor.

    Returns the complete-case sub-frame (index reset).  Raises
    :class:`~statspai.exceptions.DataInsufficient` when ``n_params`` or fewer
    complete rows remain — the point below which the downstream linear algebra
    is under-determined and would otherwise emit a silent NaN estimate — and
    when a used column holds ``inf`` (:func:`require_finite`; infinite values
    are refused, not dropped as missing). ``missing="raise"`` refuses
    incomplete rows instead of dropping them (:func:`raise_on_missing`).
    """
    require_columns(data, columns, function=function)
    require_finite(data, columns, function=function)
    if check_missing_policy(missing, function=function) == "raise":
        raise_on_missing(data, columns, function=function)
    df = data[list(columns)].dropna().reset_index(drop=True)
    if len(df) <= n_params:
        raise DataInsufficient(
            f"{function}: only {len(df)} complete row(s) after dropping "
            f"missing values, but the model estimates {n_params} parameter(s) "
            "— need strictly more complete observations than parameters.",
            recovery_hint="Provide more non-missing observations or drop "
            "covariates.",
            diagnostics={"n_complete": int(len(df)), "n_params": int(n_params)},
        )
    return df


# --------------------------------------------------------------------- #
#  Missing-data policy and the shared estimator input contract
# --------------------------------------------------------------------- #


class TooFewClusters(DataInsufficient, MethodIncompatibility):
    """A cluster variable with fewer than two values.

    Both a :class:`DataInsufficient` and a :class:`MethodIncompatibility`,
    because the estimators whose own checks it replaced raised one or the
    other; every existing ``except`` clause keeps catching it.
    """

    code = "data_insufficient"


#: Values of the shared ``missing=`` option.
MISSING_POLICIES = ("drop", "raise")

#: Roles a ``missing=`` mapping may name. ``"response"`` is the outcome
#: (the left side of a formula, or the outcome argument); ``"predictors"``
#: is every other column the call uses: regressors, covariates, treatment,
#: instruments, weights, cluster, unit and time identifiers.
MISSING_ROLES = ("response", "predictors")

#: The annotation of the shared ``missing=`` parameter: one rule for every
#: used column, or a rule per role (``{"response": "raise"}``).
MissingPolicy = Union[Literal["drop", "raise"], Mapping[str, Literal["drop", "raise"]]]

#: The hint every ``missing="raise"`` refusal gives.
MISSING_RAISE_HINT = (
    "missing='raise' refuses incomplete rows instead of deleting them. "
    "Handle the missing values first (impute them with sp.mice, or drop the "
    "rows yourself with data.dropna(subset=[...]) so the sample is a "
    "decision you made), or pass missing='drop' to have the estimator "
    "delete incomplete rows listwise and report the count."
)


def check_missing_policy(missing: Any, *, function: str) -> str:
    """Validate a ``missing=`` value; returns it. Raises on anything else."""
    if isinstance(missing, str) and missing in MISSING_POLICIES:
        return missing
    from .exceptions import MethodIncompatibility

    raise MethodIncompatibility(
        f"{function}: missing must be 'drop' or 'raise', got {missing!r}.",
        recovery_hint="Pass missing='drop' (the default: delete incomplete "
        "rows listwise with a warning) or missing='raise' (refuse data with "
        "missing values in the columns the call uses).",
        diagnostics={"missing": repr(missing), "allowed": list(MISSING_POLICIES)},
    )


_ROLE_POLICY_HINT = (
    "Pass missing='drop', missing='raise', or a dict giving 'drop' or "
    "'raise' per role, e.g. missing={'response': 'raise', 'predictors': "
    "'drop'}. The roles are 'response' (the outcome) and 'predictors' "
    "(every other column the call uses, weights and cluster included); a "
    "role left out of the dict follows the default, 'drop'."
)


def resolve_missing_policy(
    missing: Any, *, function: str
) -> Union[str, Dict[str, str]]:
    """Validate ``missing=`` in either form.

    A string must be ``"drop"`` or ``"raise"`` and is returned as is. A
    mapping must name at least one role of :data:`MISSING_ROLES`, each with
    ``"drop"`` or ``"raise"``; it is returned with every role filled in (a
    role left out is ``"drop"``, the default). Anything else raises
    :class:`~statspai.exceptions.MethodIncompatibility`.

    Examples
    --------
    >>> from statspai._input_validation import resolve_missing_policy
    >>> resolve_missing_policy({"response": "raise"}, function="demo")
    {'response': 'raise', 'predictors': 'drop'}
    """
    if isinstance(missing, str):
        if missing in MISSING_POLICIES:
            return missing
    elif isinstance(missing, Mapping):
        unknown = [k for k in missing if k not in MISSING_ROLES]
        bad = {
            str(k): v
            for k, v in missing.items()
            if k in MISSING_ROLES and not (isinstance(v, str) and v in MISSING_POLICIES)
        }
        if missing and not unknown and not bad:
            return {role: str(missing.get(role, "drop")) for role in MISSING_ROLES}
        if not missing:
            problem = "the dict names no role"
        elif unknown:
            problem = f"unknown role(s) {[str(k) for k in unknown]}"
        else:
            problem = f"role value(s) {bad} are not 'drop' or 'raise'"
        raise MethodIncompatibility(
            f"{function}: missing={dict(missing)!r} is not a valid rule per "
            f"role: {problem}.",
            recovery_hint=_ROLE_POLICY_HINT,
            diagnostics={
                "missing": repr(dict(missing)),
                "allowed": list(MISSING_POLICIES),
                "allowed_roles": list(MISSING_ROLES),
                "unknown_roles": [str(k) for k in unknown],
                "invalid_values": {k: repr(v) for k, v in bad.items()},
            },
        )
    raise MethodIncompatibility(
        f"{function}: missing must be 'drop', 'raise' or a dict of those per "
        f"role, got {missing!r}.",
        recovery_hint=_ROLE_POLICY_HINT,
        diagnostics={
            "missing": repr(missing),
            "allowed": list(MISSING_POLICIES),
            "allowed_roles": list(MISSING_ROLES),
        },
    )


def missing_values_by_column(
    data: pd.DataFrame, columns: Iterable[Any]
) -> Dict[str, int]:
    """``{column: number of missing values}`` for the named columns with any.

    Missing means ``NaN`` / ``None`` / ``pd.NA`` / ``NaT`` (``isna``);
    ``inf`` is not missing (see :func:`require_finite`). Names that are
    ``None`` or not columns of ``data`` are skipped.
    """
    out: Dict[str, int] = {}
    if not isinstance(data, pd.DataFrame):
        return out
    seen = set()
    for col in columns:
        try:
            if col is None or col in seen or col not in data.columns:
                continue
        except TypeError:
            continue
        seen.add(col)
        series = data[col]
        if isinstance(series, pd.DataFrame):  # duplicated column name
            continue
        n = int(series.isna().sum())
        if n:
            out[str(col)] = n
    return out


def raise_on_missing(
    data: pd.DataFrame,
    columns: Iterable[Any],
    *,
    function: str,
    extra: Optional[Mapping[str, int]] = None,
    roles: Optional[Mapping[str, Sequence[str]]] = None,
    policy: Optional[Mapping[str, str]] = None,
) -> None:
    """The ``missing="raise"`` refusal: name each column and its count.

    ``extra`` adds counts for inputs that are not columns of ``data`` (a
    weights array, say), keyed by the argument name. Does nothing when no
    value is missing. With a rule per role, ``roles`` maps each role set to
    ``"raise"`` to its columns (and ``extra`` keys), and ``policy`` is the
    full rule; the diagnostics then add ``missing_by_role`` and
    ``missing_roles``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from statspai._input_validation import raise_on_missing
    >>> from statspai.exceptions import DataInsufficient
    >>> df = pd.DataFrame({"y": [1.0, 2.0, np.nan], "x": [np.nan, 1.0, 2.0]})
    >>> try:
    ...     raise_on_missing(df, ["y", "x"], function="demo")
    ... except DataInsufficient as e:
    ...     print(e.diagnostics["missing_by_column"], e.diagnostics["n_rows_missing"])
    {'y': 1, 'x': 1} 2
    """
    columns = [c for c in dict.fromkeys(c for c in columns if c is not None)]
    counts = missing_values_by_column(data, columns)
    extra_counts = {str(k): int(v) for k, v in (extra or {}).items() if v}
    if not counts and not extra_counts:
        return
    present = [c for c in columns if str(c) in counts]
    n_rows = int(data[present].isna().any(axis=1).sum()) if present else 0
    by_column = {**counts, **extra_counts}
    total = int(sum(by_column.values()))
    listing = ", ".join(f"{c!r} ({n})" for c, n in by_column.items())
    diagnostics: Dict[str, Any] = {
        "missing_policy": "raise" if policy is None else dict(policy),
        "missing_by_column": by_column,
        "n_missing": total,
        "n_rows_missing": n_rows,
    }
    where = "the columns this call uses"
    if roles is not None:
        by_role = {
            role: {str(c): by_column[str(c)] for c in cols if str(c) in by_column}
            for role, cols in roles.items()
        }
        by_role = {role: cols for role, cols in by_role.items() if cols}
        diagnostics["missing_by_role"] = by_role
        diagnostics["missing_roles"] = list(by_role)
        where = "the " + " and ".join(by_role) + " column(s)"
    raise DataInsufficient(
        f"{function}: missing="
        + ("'raise'" if policy is None else repr(dict(policy)))
        + f" and the data hold {total} missing value(s) in {where}"
        + (f", in {n_rows} row(s)" if n_rows else "")
        + f" -- by column: {listing}.",
        recovery_hint=MISSING_RAISE_HINT,
        diagnostics=diagnostics,
    )


def require_complete(
    data: pd.DataFrame,
    columns: Iterable[Any],
    *,
    function: str,
    why: str,
    recovery_hint: Optional[str] = None,
) -> None:
    """Refuse missing values where dropping the row would change the question.

    For estimators whose rows belong together (the periods of a person, the
    alternatives of a choice, the arms of a stage) and for rows that must line
    up with an earlier fit. ``why`` is the end of the sentence "… and <why>".
    A cross-section should drop its incomplete rows and say so instead.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from statspai._input_validation import require_complete
    >>> from statspai.exceptions import DataInsufficient
    >>> df = pd.DataFrame({"a": [1.0, np.nan], "b": [0.0, 1.0]})
    >>> try:
    ...     require_complete(df, ["a", "b"], function="demo", why="needs them all")
    ... except DataInsufficient as e:
    ...     print(e.diagnostics["missing_by_column"])
    {'a': 1}
    """
    counts = missing_values_by_column(data, columns)
    if not counts:
        return
    listing = ", ".join(f"{c!r} ({n})" for c, n in counts.items())
    raise DataInsufficient(
        f"{function}: missing values in {listing}, and {why}.",
        recovery_hint=recovery_hint
        or "Drop the units with a missing value, or impute it, before the call.",
        diagnostics={"missing_by_column": counts, "n_missing": sum(counts.values())},
    )


def require_complete_panel(wide: pd.DataFrame, *, function: str, value: str) -> None:
    """Refuse a unit-by-period table with an empty cell.

    ``wide`` has one row per unit. An empty cell is a missing value or an
    absent row of the long panel; synthetic-control weights cannot be solved
    with either.
    """
    empty = wide.isna().to_numpy()
    if not empty.any():
        return
    units = [wide.index[i] for i in range(len(wide)) if empty[i].any()]
    raise DataInsufficient(
        f"{function}: {value!r} is missing in {int(empty.sum())} unit-period "
        f"cell(s), for unit(s) {units[:5]}{' ...' if len(units) > 5 else ''}. "
        "The weights need every unit in every period.",
        recovery_hint="Drop those units or periods, or fill the cells, before "
        "the call.",
        diagnostics={"n_missing": int(empty.sum()), "units": units[:50]},
    )


#: Parameters that select an option, never a column. Their values are not
#: scanned for column names (``crit_dist="t"`` must not pick up a column
#: called ``t``).
_OPTION_PARAMS = frozenset(
    {
        "aggregation",
        "alpha",
        "backend",
        "balance",
        "base_period",
        "bootstrap",
        "bwselect",
        "control_group",
        "crit_dist",
        "engine",
        "estimand",
        "estimator",
        "family",
        "inference",
        "information",
        "kernel",
        "link",
        "marginal_effects",
        "masspoints",
        "method",
        "missing",
        "model",
        "outcome_model",
        "parity",
        "ps_model",
        "pretest",
        "pretrend_method",
        "scale",
        "se_method",
        "ssc",
        "weights_as",
        "window_rule",
    }
)

_NAME_TOKEN = re.compile(r"[^\W\d][\w.]*")
_QUOTED_NAME = re.compile(r"""Q\(\s*(['"])(.+?)\1\s*\)|`([^`]+)`""")


#: the first argument of a factor wrapper: ``C(t``, ``i(t``, ``factor(t``
_FACTOR_ARG = re.compile(
    r"(?<![\w.])(?:C|i|factor|as\.factor|as_factor)\(\s*([^\W\d][\w.]*)"
)


def label_only_columns(formula: Any, columns: Any) -> set:
    """Columns a formula reads only as category labels, never as numbers.

    A column is a label when it is the first argument of ``C()``, ``i()``,
    ``factor()`` or ``as.factor()``, or a fixed effect after ``|`` (fixest
    syntax; a ``|`` part with ``~`` in it is the instrument block, whose
    names are numbers). ``inf`` in such a column is a category level, not
    a failed transformation: the Gow and Lubberink event-study code codes a
    never-treated firm's event time as ``-inf`` inside ``C(t,
    Treatment(reference=-1))``, as R's ``i(t, ref = -1)`` code does. The
    infinite-value refusal of :func:`require_finite` skips these columns.
    A column that also appears anywhere else in the formula (``C(t) + t``)
    is not a label column.
    """
    if not isinstance(formula, str) or "~" not in formula:
        return set()
    rhs = formula.split("~", 1)[1]
    parts = rhs.split("|")
    numeric_text = [parts[0]]
    labels: set = set()
    for part in parts[1:]:
        if "~" in part:
            numeric_text.append(part)  # endogenous ~ instruments
        else:
            labels.update(t for t in _NAME_TOKEN.findall(part) if t in columns)
    body = " ".join(numeric_text)
    labels.update(
        m.group(1) for m in _FACTOR_ARG.finditer(body) if m.group(1) in columns
    )
    if not labels:
        return set()
    remainder = _FACTOR_ARG.sub(" ", body)
    lhs = formula.split("~", 1)[0]
    still_numeric = set(_NAME_TOKEN.findall(remainder + " " + lhs))
    return {c for c in labels if c not in still_numeric}


def _named_columns(value: Any, columns: Any) -> list:
    """Column names of ``columns`` that ``value`` refers to.

    A string is a column name, or a formula / option string whose name
    tokens (including ``Q("...")`` and backtick-quoted names) are matched
    against the columns. Lists, tuples and dict values are searched
    element-wise; anything else (numbers, arrays, learners) names nothing.
    """
    found: list = []
    if isinstance(value, str):
        if value in columns:
            return [value]
        for m in _QUOTED_NAME.finditer(value):
            name = m.group(2) or m.group(3)
            if name in columns:
                found.append(name)
        for token in _NAME_TOKEN.findall(value):
            if token in columns:
                found.append(token)
        return found
    if isinstance(value, Mapping):
        for v in value.values():
            found += _named_columns(v, columns)
        return found
    if isinstance(value, (list, tuple)):
        for v in value:
            found += _named_columns(v, columns)
    return found


def _is_option_parameter(param: Any) -> bool:
    """A parameter with a string default or a ``Literal`` annotation."""
    import inspect

    default = param.default
    if isinstance(default, str) and default:
        return True
    annotation = param.annotation
    if annotation is inspect.Parameter.empty:
        return False
    return "Literal" in str(annotation)


def _array_missing(value: Any, n_rows: int) -> int:
    """Missing values in a row-aligned array argument (a weights vector)."""
    import numpy as np

    if isinstance(value, pd.Series) or (
        isinstance(value, np.ndarray) and value.ndim == 1
    ):
        if len(value) != n_rows:
            return 0
        return int(pd.isna(pd.Series(np.asarray(value, dtype=object))).sum())
    return 0


def _outcome_columns(value: Any, columns: Any) -> list:
    """Columns an outcome argument names: the left side of a formula."""
    if isinstance(value, str) and "~" in value and value not in columns:
        return _named_columns(value.split("~", 1)[0], columns)
    return _named_columns(value, columns)


def _require_numeric_outcome(
    data: pd.DataFrame, columns: Sequence[str], *, function: str
) -> None:
    """Refuse a text outcome where the estimator needs numbers.

    Numeric, boolean and categorical columns pass (a categorical is the
    estimator's business); an ``object`` / string column passes only when
    every non-missing value is a number (``Decimal`` from SQL, Python
    ``int`` from JSON), as the formula layer reads those as numbers.
    """
    from .core._formula_dtypes import _is_number_object
    from .exceptions import MethodIncompatibility

    for col in columns:
        series = data[col]
        if isinstance(series, pd.DataFrame):
            continue
        dtype = series.dtype
        if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            continue
        if isinstance(dtype, pd.CategoricalDtype):
            continue
        if not (
            pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
        ):
            continue
        if pd.api.types.is_object_dtype(dtype) and _is_number_object(series.to_numpy()):
            continue
        examples = list(pd.unique(series.dropna()))[:3]
        raise MethodIncompatibility(
            f"{function}: the outcome {col!r} holds text (dtype {dtype}), "
            f"e.g. {examples}; this estimator needs a numeric outcome.",
            recovery_hint=(
                "Convert the outcome to numbers first, e.g. "
                "pd.to_numeric(data[col]) for numbers stored as text, or "
                "(data[col] == 'yes').astype(int) for a two-level label. "
                "For an ordered outcome use sp.ologit / sp.oprobit with an "
                "ordered pd.Categorical."
            ),
            diagnostics={"column": str(col), "dtype": str(dtype)},
        )


def check_estimator_input(
    data: Any,
    arguments: Mapping[str, Any],
    *,
    function: str,
    signature: Any = None,
    missing: Union[str, Mapping[str, str]] = "drop",
    outcome: Sequence[str] = (),
    nan_ok: Sequence[str] = (),
    inf_ok: Sequence[str] = (),
    data_arg: str = "data",
) -> Optional[Dict[str, Any]]:
    """The input checks every core estimator runs before it fits.

    ``arguments`` maps parameter names to the values of the call (the
    bound arguments, ``**kwargs`` flattened in). The columns the call uses
    are read from them: plain column names, lists of names, formula tokens
    and the cluster spellings ``cluster=`` / ``clustervars=`` /
    ``vce="cluster v"`` / ``vcov={"CRV1": "v"}``. Option parameters (a
    string default, a ``Literal`` annotation, or a name in
    ``_OPTION_PARAMS``) are skipped. In order, the call is refused when

    1. ``data`` has no rows;
    2. a used column holds no non-missing value;
    3. an ``outcome`` column holds text;
    4. a used column holds ``inf`` (:func:`require_finite`);
    5. a cluster column takes fewer than two values;
    6. ``missing="raise"`` and a used column holds a missing value.

    ``missing`` may instead be a rule per role, as returned by
    :func:`resolve_missing_policy`: the ``outcome`` columns are the
    ``"response"`` role and every other used column (array arguments such
    as a weights vector included) is ``"predictors"``. Step 6 then applies
    to the roles set to ``"raise"``, and the return value records the
    missing values of the roles set to ``"drop"``, which the estimator
    deletes by its own rule: ``{"policy": ..., "missing_by_role": {role:
    {column: count}}, "n_rows_missing": ...}``. A string policy returns
    ``None``.

    Columns named by a parameter in ``nan_ok`` are exempt from 2 and 6
    (``NaN`` there carries meaning: a never-treated cohort, an unobserved
    outcome in a selection model); ``inf_ok`` exempts from 4 (``g = inf``
    for never treated). Only ``DataFrame`` input is checked.
    """
    if not isinstance(data, pd.DataFrame):
        return None
    import inspect

    by_role = isinstance(missing, Mapping)
    collect_arrays = by_role or missing == "raise"

    params = signature.parameters if signature is not None else {}
    columns = data.columns
    used: Dict[str, list] = {}  # parameter -> columns
    array_missing: Dict[str, int] = {}
    for name, value in arguments.items():
        if name == data_arg or name in _OPTION_PARAMS or value is None:
            continue
        spec = params.get(name)
        if spec is not None and spec.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        if spec is not None and _is_option_parameter(spec):
            continue
        cols = _named_columns(value, columns)
        if cols:
            used[name] = list(dict.fromkeys(cols))
        elif collect_arrays and name not in nan_ok:
            n_missing = _array_missing(value, len(data))
            if n_missing:
                array_missing[name] = n_missing

    from .core._missing_cells import all_missing
    from .core._vcov_spec import _named_clusters, _named_clusters_plain

    clusters: list = []
    for key in ("robust", "vce", "vcov"):
        clusters += _named_clusters(arguments.get(key))
    for key in ("cluster", "clustervars"):
        clusters += _named_clusters_plain(arguments.get(key))
    clusters = [c for c in dict.fromkeys(clusters) if c in columns]
    if clusters:
        used.setdefault("cluster", [])
        used["cluster"] = list(dict.fromkeys(used["cluster"] + clusters))

    def _columns(exclude: Sequence[str]) -> list:
        out: list = []
        for name, cols in used.items():
            if name not in exclude:
                out += cols
        return list(dict.fromkeys(out))

    # 1. zero rows
    if len(data) == 0:
        raise DataInsufficient(
            f"{function}: `data` is empty (no rows); a fit needs at least one row.",
            recovery_hint="Check the filter or merge that produced the frame; "
            "it removed every row.",
            diagnostics={"n_rows": 0, "columns_used": _columns(())},
        )
    # 2. an entirely missing column
    nan_cols = _columns(nan_ok)
    empty = [
        c
        for c in nan_cols
        for column in [data[c]]
        if not isinstance(column, pd.DataFrame) and all_missing(column)
    ]
    if empty:
        roles = {c: name for name, cols in reversed(list(used.items())) for c in cols}
        listing = ", ".join(f"{c!r} ({roles.get(c, 'used')}=)" for c in empty)
        raise DataInsufficient(
            f"{function}: column(s) {listing} hold no non-missing value (entirely "
            "NaN), so no row can enter the estimation.",
            recovery_hint="An entirely missing column usually means a failed "
            "merge or a misspelt key upstream. Check how the column was "
            "built, or leave it out of the call.",
            diagnostics={"all_missing_columns": [str(c) for c in empty]},
        )
    # 3. a text outcome
    outcome_cols: list = []
    for name in outcome:
        value = arguments.get(name)
        if value is not None:
            outcome_cols += _outcome_columns(value, columns)
    if outcome_cols:
        _require_numeric_outcome(
            data, list(dict.fromkeys(outcome_cols)), function=function
        )
    # 4. infinite values (a column read only as category labels -- C(t),
    # i(t), a fixed effect -- may hold inf as a level)
    labels: set = set()
    formula_params = [
        name
        for name, value in arguments.items()
        if isinstance(value, str) and "~" in value and name in used
    ]
    for name in formula_params:
        labels |= label_only_columns(arguments[name], columns)
    if labels:
        elsewhere = {
            c
            for name, cols in used.items()
            if name not in formula_params and name != "cluster"
            for c in cols
        }
        labels -= elsewhere
    require_finite(
        data, [c for c in _columns(inf_ok) if c not in labels], function=function
    )
    # 5. a single cluster
    for c in clusters:
        n_levels = int(data[c].nunique(dropna=True))
        if n_levels < 2:
            raise TooFewClusters(
                f"{function}: the cluster variable {c!r} takes {n_levels} "
                "value(s); cluster-robust standard errors need at least two "
                "clusters.",
                recovery_hint="Cluster on a variable with several groups, or "
                "drop cluster= for heteroskedasticity-robust errors. With "
                "few clusters (under about 30) see sp.wild_cluster_bootstrap.",
                diagnostics={"cluster": str(c), "n_clusters": n_levels},
            )
    # 6. the missing-data policy
    if not by_role:
        if missing == "raise":
            raise_on_missing(data, nan_cols, function=function, extra=array_missing)
        return None
    assert isinstance(missing, Mapping)
    response = set(outcome_cols)
    role_columns: Dict[str, list] = {
        "response": [c for c in nan_cols if c in response]
        + [a for a in array_missing if a in outcome],
        "predictors": [c for c in nan_cols if c not in response]
        + [a for a in array_missing if a not in outcome],
    }
    strict = {r: cols for r, cols in role_columns.items() if missing[r] == "raise"}
    if strict:
        raise_on_missing(
            data,
            [c for cols in strict.values() for c in cols if c in columns],
            function=function,
            extra={
                a: n
                for a, n in array_missing.items()
                if any(a in v for v in strict.values())
            },
            roles=strict,
            policy=missing,
        )
    lenient = {r: cols for r, cols in role_columns.items() if missing[r] == "drop"}
    record_by_role: Dict[str, Dict[str, int]] = {}
    lenient_frame_cols: List[Any] = []
    for role, cols in lenient.items():
        frame_cols = [c for c in cols if c in columns]
        lenient_frame_cols += frame_cols
        counts = missing_values_by_column(data, frame_cols)
        counts.update({str(a): array_missing[a] for a in cols if a in array_missing})
        record_by_role[role] = counts
    lenient_frame_cols = list(dict.fromkeys(lenient_frame_cols))
    n_rows = (
        int(data[lenient_frame_cols].isna().any(axis=1).sum())
        if lenient_frame_cols
        else 0
    )
    return {
        "policy": dict(missing),
        "missing_by_role": record_by_role,
        "n_rows_missing": n_rows,
    }


#: Parameters naming a per-row auxiliary column (weights, offset, exposure)
#: that estimators read after building their sample from the variables.
_AUXILIARY_ROW_PARAMS = (
    "weights",
    "weight",
    "aweights",
    "pweights",
    "fweights",
    "iweights",
    "offset",
    "exposure",
)


#: weight arguments whose zero rows Stata drops from the sample
#: (``[aweight=]``, ``[pweight=]``, ``[fweight=]``; ``iweight`` keeps them)
_ZERO_DROPPED_WEIGHTS = ("weights", "weight", "aweights", "pweights", "fweights")

#: the functions under :func:`checks_input` whose references drop zero-weight
#: rows (Stata's ``regress`` / ``glm`` / ``logit`` ... and R ``fixest``). Others
#: keep them: R ``rdrobust`` counts a zero-weight row in N and the bandwidth
#: selector. Functions outside ``checks_input`` wear :func:`weight_rule`.
_ZERO_WEIGHT_DROPPERS = frozenset(
    {
        "regress",
        "ivreg",
        "iv",
        "feols",
        "fepois",
        "feglm",
        "panel",
        "glm",
        "logit",
        "probit",
        "poisson",
        "qreg",
        "tobit",
    }
)


def _drop_zero_weight_rows(
    bound: Any,
    arguments: Mapping[str, Any],
    *,
    data_arg: str,
    function: str,
    recorded: bool = True,
) -> int:
    """Drop rows whose weight column is exactly zero, as Stata does.

    Stata's ``regress y x [aweight=w]`` leaves a ``w == 0`` row out of the
    sample (Mixtape example 9.4: one state with ``totpop = 0``, N = 736),
    while the estimators refused the data ("weights must be strictly
    positive"). A negative weight is still the estimator's to refuse.
    Returns the number of rows dropped. ``recorded``: the result has a
    ``data_info`` to write it in.
    """
    if function not in _ZERO_WEIGHT_DROPPERS:
        return 0
    frame = bound.arguments.get(data_arg)
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        return 0
    cols = [
        v
        for key in _ZERO_DROPPED_WEIGHTS
        for v in [arguments.get(key)]
        if isinstance(v, str) and v in frame.columns
    ]
    if not cols:
        return 0
    values = frame[cols].apply(pd.to_numeric, errors="coerce")
    if bool((values < 0).any().any()):
        return 0
    zero = (values == 0).any(axis=1).to_numpy()
    n_zero = int(zero.sum())
    if n_zero == 0 or n_zero == len(frame):
        return 0
    import warnings

    from .exceptions import AssumptionWarning

    note = "result.data_info['n_zero_weight_dropped'] records the count."
    warnings.warn(
        f"{function}: {n_zero} row(s) with zero weight in "
        f"{', '.join(map(repr, cols))} left out of the sample, as Stata "
        "does for aweight / pweight / fweight" + ("; " + note if recorded else "."),
        AssumptionWarning,
        stacklevel=3,
    )
    bound.arguments[data_arg] = frame.loc[~zero]
    return n_zero


def _drop_rows_of_array_weights(
    bound: Any,
    arguments: Mapping[str, Any],
    *,
    data_arg: str,
    function: str,
    missing: bool,
) -> int:
    """Rows of weight zero or missing go when the weights are an array too.

    ``checks_input`` handles a weight column with the other columns; an array
    with one entry per row of the data takes the rows of the data, and of every
    other array of that length, with it. Any other length, and a negative
    weight, is the function's to refuse. Returns the number of zeros, or -1
    when only rows of missing weight went.
    """
    from .exceptions import AssumptionWarning

    frame = bound.arguments.get(data_arg)
    if not isinstance(frame, pd.DataFrame):
        return 0
    zero = function in _ZERO_WEIGHT_DROPPERS
    absent, null = (np.zeros(len(frame), dtype=bool) for _ in range(2))
    for key in _ZERO_DROPPED_WEIGHTS:
        value = arguments.get(key)
        values = None if isinstance(value, str) else _weight_values(value, None)
        if values is None or len(values) != len(frame) or not (values > 0).any():
            continue
        if missing:
            absent |= np.isnan(values)
        if zero and not (values < 0).any():
            null |= values == 0
    gone = absent | null
    n_missing, n_zero = int(absent.sum()), int((null & ~absent).sum())
    if not gone.any():
        return 0
    counts = ((n_missing, "a missing weight"), (n_zero, "zero weight"))
    said = [f"{n} row(s) with {what}" for n, what in counts if n]
    warnings.warn(
        f"{function}: dropped {' and '.join(said)} (weights); the sample size "
        "and the degrees of freedom do not count them.",
        AssumptionWarning,
        stacklevel=3,
    )

    def cut(place: Dict[str, Any]) -> None:
        for name, value in place.items():
            per_row = (np.ndarray, pd.Series, pd.DataFrame, pd.Index)
            if name in _ZERO_DROPPED_WEIGHTS and not isinstance(value, str):
                place[name] = _take_rows(value, ~gone)
            elif isinstance(value, per_row):
                place[name] = _take_rows(value, ~gone)

    for name, param in bound.signature.parameters.items():
        if param.kind is param.VAR_KEYWORD and name in bound.arguments:
            bound.arguments[name] = dict(bound.arguments[name])
            cut(bound.arguments[name])
    cut(bound.arguments)
    return n_zero or -1


_Fn = TypeVar("_Fn", bound=Callable[..., Any])


def _weight_values(value: Any, frame: Any) -> Any:
    """The weights as floats, or None when they are not one number a row."""
    if isinstance(value, str):
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            return None
        if value not in frame.columns:
            return None
        value = frame[value]
    if value is None or not hasattr(value, "__len__"):
        return None
    if isinstance(value, (dict, pd.DataFrame)):
        return None
    try:
        out = pd.to_numeric(pd.Series(np.asarray(value).ravel()), errors="coerce")
        lost = out.isna().to_numpy() & ~pd.isna(np.asarray(value, dtype=object)).ravel()
    except (TypeError, ValueError):
        return None
    if lost.any():  # text: the function's own message says so
        return None
    return out.to_numpy(dtype=float, na_value=np.nan)


def _take_rows(value: Any, keep: Any) -> Any:
    """The kept rows of an argument with one entry per row, else ``value``."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return value
    if not hasattr(value, "__len__"):
        return value
    if len(value) != len(keep):
        if isinstance(value, (list, tuple)):  # a list of arrays, one per regime
            return type(value)(
                _take_rows(v, keep) if isinstance(v, np.ndarray) else v for v in value
            )
        return value
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.loc[keep]
    return np.asarray(value)[keep]


def _take_labelled(value: Any, keep: Any, index: Any) -> Any:
    """:func:`_take_rows` for a frame its function matches to the data by label.

    Labels in another order lose the rows of the same name. Any others go by
    position, and the function refuses labels that match only in part.
    """
    if (
        isinstance(value, (pd.DataFrame, pd.Series))
        and value.index.is_unique
        and index.is_unique
        and value.index.isin(index).all()
    ):
        return value.loc[value.index.isin(index[keep])]
    return _take_rows(value, keep)


def weight_rule(
    function: str,
    *,
    weights: Sequence[str] = ("weights",),
    data_arg: str = "data",
    rows: Sequence[str] = (),
    by_label: Sequence[str] = (),
    missing: str = "drop",
    zero: str = "drop",
    bad: str = "function",
    unit: Optional[str] = None,
    recorded: bool = False,
    blank: bool = False,
) -> Callable[[_Fn], _Fn]:
    """Decorator: the one rule for observation weights.

    * a row with a **missing** weight leaves the sample, with a warning (R
      model frames, Stata's ``marksample``);
    * a row of **zero** weight leaves it too, with a warning. It adds nothing
      to a weighted sum, but it was counted: in ``N``, in the residual
      degrees of freedom, in the ``N / (N - 1)`` of a robust variance and,
      when a whole cluster has weight zero, in ``G / (G - 1)``. Stata drops
      it for every weighted command but ``svy``, and so does R ``lm``;
    * a **negative** or infinite weight, or weights without a positive one,
      are refused.

    ``weights`` names the arguments, each a column of ``data_arg`` or one
    number per row; ``rows`` names the other arguments with one entry per
    row, which lose the same rows; ``by_label`` those the function matches to
    the data by index label. ``missing="keep"`` / ``zero="keep"`` leave
    the rows to a function that treats them itself or whose reference counts
    them. ``bad="refuse"`` refuses negative, infinite and all-zero weights
    here, for a function without a check of its own. ``unit`` names the
    argument with the unit column of a panel in which a row serves other rows
    too (a base period, a lag): only a unit none of whose weights is positive
    leaves then, and the function reads the other rows. ``recorded``: the result
    has a ``data_info`` to write ``n_zero_weight_dropped`` in. ``blank``: for a
    function that deletes the rows of missing weight itself, because its result
    has one entry per row of the data; the zeros are only turned into missing.
    ``tests/test_weights_contract.py`` holds every function to this.
    """
    import functools
    import inspect

    from .exceptions import AssumptionWarning

    def deco(fn: _Fn) -> _Fn:
        sig = inspect.signature(fn)

        extra = [
            name
            for name, param in sig.parameters.items()
            if param.kind is inspect.Parameter.VAR_KEYWORD
        ]

        def cleaned(bound: Any) -> int:
            # the arguments by name, with those that arrived in **kwargs
            places = [bound.arguments]
            for name in extra:
                if name in bound.arguments:
                    bound.arguments[name] = dict(bound.arguments[name])
                    places.append(bound.arguments[name])
            given = {k: v for place in places for k, v in place.items()}
            total_zero = 0
            for name in weights:
                value = given.get(name)
                values = _weight_values(value, given.get(data_arg))
                if values is None or len(values) == 0:
                    continue
                label = f"weights {value!r}" if isinstance(value, str) else name
                if bad == "refuse":
                    refuse_weights(values, label, function)
                ids = given.get(unit) if unit else None
                if isinstance(ids, str) and ids in given[data_arg].columns:
                    alive = values > 0 if zero == "drop" else ~np.isnan(values)
                    alive = pd.Series(alive).groupby(
                        pd.factorize(given[data_arg][ids])[0]
                    )
                    empty = ~alive.transform("any").to_numpy()
                    lost = [("a missing weight", int(np.isnan(values[~empty]).sum()))]
                    if zero == "drop":
                        lost.append(("zero weight", int((values[~empty] == 0).sum())))
                    said = [f"{n} row(s) with {what}" for what, n in lost if n]
                    if said:
                        warnings.warn(
                            f"{function}: {' and '.join(said)} belong to a unit "
                            f"with other weights ({label}); the unit stays, and "
                            "these rows are not used where the weight is read.",
                            AssumptionWarning,
                            stacklevel=3,
                        )
                    if not empty.any() or empty.all() or (values < 0).any():
                        continue
                    n_units = int(given[data_arg].loc[empty, ids].nunique())
                    warnings.warn(
                        f"{function}: dropped {n_units} unit(s) "
                        f"({int(empty.sum())} rows) without a "
                        f"{'positive ' if zero == 'drop' else ''}weight "
                        f"({label}).",
                        AssumptionWarning,
                        stacklevel=3,
                    )
                    for place in places:
                        if data_arg in place:
                            place[data_arg] = place[data_arg].loc[~empty]
                            given[data_arg] = place[data_arg]
                    continue
                gone = np.zeros(len(values), dtype=bool)
                if missing == "drop":
                    gone |= np.isnan(values)
                n_missing = int(gone.sum())
                if n_missing == len(values):
                    raise DataInsufficient(
                        f"{function}: every row has a missing weight ({label}).",
                        recovery_hint="Check the merge that built the weights.",
                    )
                # with a negative weight, or no positive one, the function
                # refuses the data
                if zero == "drop" and (values > 0).any() and not (values < 0).any():
                    gone |= values == 0
                n_zero = int(gone.sum()) - n_missing
                if not gone.any():
                    continue
                said = []
                if n_missing:
                    said.append(f"{n_missing} row(s) with a missing weight")
                if n_zero:
                    said.append(f"{n_zero} row(s) with zero weight")
                warnings.warn(
                    f"{function}: dropped {' and '.join(said)} ({label}); the "
                    "sample size and the degrees of freedom do not count them.",
                    AssumptionWarning,
                    stacklevel=3,
                )
                total_zero += n_zero
                if blank:
                    values = np.where(gone, np.nan, values)
                    if isinstance(value, str):
                        frame = given[data_arg].copy(deep=False)
                        frame[value] = values
                        name, values = data_arg, frame
                    for place in places:
                        if name in place:
                            place[name] = given[name] = values
                    continue
                index = getattr(given.get(data_arg), "index", None)
                for place in places:
                    for other in (data_arg, *rows, *by_label, *weights):
                        if other in place:
                            place[other] = (
                                _take_labelled(place[other], ~gone, index)
                                if other in by_label and index is not None
                                else _take_rows(place[other], ~gone)
                            )
                            given[other] = place[other]
            return total_zero

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                bound = sig.bind_partial(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)
            n_zero = cleaned(bound)
            result = fn(*bound.args, **bound.kwargs)
            note = getattr(result, "data_info", None) if recorded else None
            if n_zero and isinstance(note, dict):
                note["n_zero_weight_dropped"] = n_zero
            return result

        return cast(_Fn, wrapper)

    return deco


def _rows_without_offset(
    function: str, given: Mapping[str, Any], offsets: Sequence[str], data_arg: str
) -> Optional[np.ndarray]:
    """Mask of the rows whose offset is missing, after saying so; else None."""
    from ._default_change import external_stacklevel
    from .exceptions import AssumptionWarning

    shape = getattr(given.get(data_arg), "shape", None)
    n = int(shape[0]) if shape else 0
    gone = np.zeros(n, dtype=bool)
    said = []
    for name in offsets:
        value = given.get(name)
        values = _weight_values(value, given.get(data_arg))
        if values is None or len(values) != n:
            continue
        absent = np.isnan(values)
        if absent.any():
            gone |= absent
            said.append(f"{name}={value!r}" if isinstance(value, str) else name)
    if not said:
        return None
    if gone.all():
        raise DataInsufficient(
            f"{function}: every row has a missing value in {', '.join(said)}.",
            recovery_hint="Check the merge that built the column.",
        )
    warnings.warn(
        f"{function}: {int(gone.sum())} row(s) with a missing value in "
        f"{', '.join(said)} dropped, as Stata and R do.",
        AssumptionWarning,
        stacklevel=external_stacklevel(),
    )
    return gone


def offset_rule(
    function: str,
    *,
    offsets: Sequence[str] = ("offset", "exposure"),
    data_arg: str = "data",
    rows: Sequence[str] = (),
    drop: bool = True,
) -> Callable[[_Fn], _Fn]:
    """Decorator: a row with a missing offset or exposure leaves the sample.

    It goes with a warning, as a row with a missing regressor does in Stata
    (``marksample``) and in an R model frame. A zero, negative or infinite
    exposure and an infinite offset stay the function's to refuse, as in
    Stata.

    ``offsets`` names the arguments, each a column of ``data_arg`` or one
    number per row; ``rows`` the other arguments with one entry per row, which
    lose the same rows. ``drop=False``: the function deletes the incomplete
    rows itself, and only the warning is given here.
    """
    import functools
    import inspect

    def deco(fn: _Fn) -> _Fn:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                bound = sig.bind_partial(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)
            given = bound.arguments
            gone = _rows_without_offset(function, given, offsets, data_arg)
            if gone is None or not drop:
                return fn(*args, **kwargs)
            for name in (data_arg, *offsets, *rows):
                if name in given:
                    given[name] = _take_rows(given[name], ~gone)
            return fn(*bound.args, **bound.kwargs)

        # ``warnings`` does not count a frame with this name, so the fixed
        # stacklevels inside ``fn`` keep pointing at the user's call
        wrapper.__code__ = wrapper.__code__.replace(
            co_filename="<statspai offset rule; importlib._bootstrap convention>"
        )
        return cast(_Fn, wrapper)

    return deco


def without_zero_weights(
    values: Any, *, function: str, label: str = "weights", say_missing: bool = False
) -> Any:
    """The weights with zero turned into missing, and a warning.

    For a function that collects its arguments in one frame and deletes the
    incomplete rows of it: a row of zero weight then goes the same way, as
    under :func:`weight_rule`. ``say_missing``: the function does not itself
    say that rows with a missing weight go. Weights that are negative or
    nowhere positive are returned as they are, for the function to refuse.
    """
    from .exceptions import AssumptionWarning

    w = np.array(values, dtype=float)
    if (w < 0).any() or not (w > 0).any():
        return w
    counts = [("zero weight", int((w == 0).sum()))]
    if say_missing:
        counts.append(("a missing weight", int(np.isnan(w).sum())))
    said = [f"{n} row(s) with {what}" for what, n in counts if n]
    if said:
        warnings.warn(
            f"{function}: dropped {' and '.join(said)} ({label}); the sample "
            "size and the degrees of freedom do not count them.",
            AssumptionWarning,
            stacklevel=3,
        )
    w[w == 0] = np.nan
    return w


def refuse_weights(values: Any, label: str, function: str) -> None:
    """Raise for weights that are negative, infinite or never positive."""
    n_negative, n_infinite = int((values < 0).sum()), int(np.isinf(values).sum())
    if n_negative or n_infinite:
        raise MethodIncompatibility(
            f"{function}: weights must be finite and non-negative; {label}: "
            f"{n_negative} negative and {n_infinite} infinite value(s).",
            recovery_hint="Recode the weights; a row to leave out has weight "
            "zero or a missing one.",
            diagnostics={"n_negative": n_negative, "n_infinite": n_infinite},
        )
    if not (values > 0).any():
        raise DataInsufficient(
            f"{function}: no weight is positive ({label}).",
            recovery_hint="Pass weights with positive total mass.",
        )


def _refuse_datetime_formula_args(
    frame: Any, arguments: Mapping[str, Any], *, function: str
) -> None:
    """Refuse a date column that a formula argument reads as a number.

    The patsy entries refuse it in ``_coerce_string_extension_dtypes``;
    the estimators with their own formula parser (``feols``, ``ivreg``,
    ``panel``, ``poisson``, ``qreg``) read the column as nanoseconds or
    fail inside numpy. A date used as a label (``C(date)``, a fixed effect
    after ``|``) is fine.
    """
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        return
    from .core._formula_dtypes import datetime_columns, raise_datetime_regressors

    dated = datetime_columns(frame)
    if not dated:
        return
    for value in arguments.values():
        if not (isinstance(value, str) and "~" in value):
            continue
        used = set(_named_columns(value, dated))
        if not used:
            continue
        used -= label_only_columns(value, frame.columns)
        if used:
            raise_datetime_regressors(
                [c for c in dated if c in used], function=function
            )


def checks_input(
    function: str,
    *,
    outcome: Sequence[str] = (),
    nan_ok: Sequence[str] = (),
    inf_ok: Sequence[str] = (),
    data_arg: str = "data",
) -> Any:
    """Decorator: run :func:`check_estimator_input` before the estimator.

    The wrapped function declares ``missing: MissingPolicy = "drop"`` in
    its signature; the decorator validates the value and applies the
    policy, so the function body never looks at it. The registry gives
    every decorated function the shared ``missing`` parameter card
    (``__statspai_checks_input__`` marks the wrapper). With a rule per
    role (``missing={"response": "raise"}``) the decorator also writes the
    record of :func:`check_estimator_input` to
    ``result.diagnostics["missing_by_role"]``. Place it
    below ``accepts_aliases`` / ``accepts_vce`` (it reads canonical names)
    and above decorators that rewrite the data (``markout_clusters``,
    ``_expands_categorical``, ``_calendar_time_aware``), so it sees the
    caller's frame.
    """
    import functools
    import inspect

    def deco(fn: Any) -> Any:
        sig = inspect.signature(fn)
        if "missing" not in sig.parameters:
            raise TypeError(f"{function}: checks_input needs a missing= parameter")
        default = sig.parameters["missing"].default

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                bound = sig.bind_partial(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)
            arguments: Dict[str, Any] = {}
            for name, value in bound.arguments.items():
                if sig.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                    arguments.update(value)
                else:
                    arguments[name] = value
            policy = resolve_missing_policy(
                arguments.get("missing", default), function=function
            )
            record = check_estimator_input(
                arguments.get(data_arg),
                arguments,
                function=function,
                signature=sig,
                missing=policy,
                outcome=outcome,
                nan_ok=nan_ok,
                inf_ok=inf_ok,
                data_arg=data_arg,
            )
            _refuse_datetime_formula_args(
                arguments.get(data_arg), arguments, function=function
            )
            # A missing weight (or offset / exposure) is a missing value in a
            # used column: under "drop" the row leaves the sample, as the
            # other used columns' rows do (Stata's marksample, R's na.omit).
            # Estimators build their sample from the formula / variable
            # columns and checked these columns afterwards, so five of them
            # refused the data and three dropped the row; the drop is done
            # here, once, for all.
            frame = arguments.get(data_arg)
            drops_predictors = policy == "drop" or (
                isinstance(policy, Mapping) and policy.get("predictors") == "drop"
            )
            if drops_predictors and isinstance(frame, pd.DataFrame):
                weight_cols = [
                    v
                    for key in _AUXILIARY_ROW_PARAMS
                    for v in [arguments.get(key)]
                    if isinstance(v, str) and v in frame.columns
                ]
                if weight_cols:
                    gone = frame[weight_cols].isna().any(axis=1)
                    if bool(gone.any()):
                        import warnings

                        from .exceptions import AssumptionWarning

                        warnings.warn(
                            f"{function}: {int(gone.sum())} row(s) with a "
                            "missing value in "
                            f"{', '.join(map(repr, weight_cols))} dropped "
                            "listwise; pass missing='raise' to refuse them "
                            "instead.",
                            AssumptionWarning,
                            stacklevel=2,
                        )
                        bound.arguments[data_arg] = frame.loc[~gone.to_numpy()]
                        args, kwargs = bound.args, dict(bound.kwargs)
            n_zero_weight = _drop_zero_weight_rows(
                bound, arguments, data_arg=data_arg, function=function
            ) or _drop_rows_of_array_weights(
                bound,
                arguments,
                data_arg=data_arg,
                function=function,
                missing=drops_predictors,
            )
            if n_zero_weight:
                args, kwargs = bound.args, dict(bound.kwargs)
            result = fn(*args, **kwargs)
            if n_zero_weight > 0:
                _note = getattr(result, "data_info", None)
                if isinstance(_note, dict):
                    _note["n_zero_weight_dropped"] = n_zero_weight
            if record is not None:
                diagnostics = getattr(result, "diagnostics", None)
                if isinstance(diagnostics, dict):
                    diagnostics["missing_by_role"] = record
            return result

        wrapper.__statspai_checks_input__ = True  # type: ignore[attr-defined]
        return wrapper

    return deco
