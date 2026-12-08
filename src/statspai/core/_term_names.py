"""Coefficient labels shared by the regression family.

The constant of a single-equation model is ``Intercept`` (patsy's and R's
spelling, and the name ``sp.regress``, ``sp.glm`` and ``sp.feols`` always
used). Before 1.48 some estimators called it ``_cons`` (Stata) or ``const``
(statsmodels / linearmodels), and ``sp.panel`` / ``sp.iv`` reported
``C(g)[T.2]`` as ``g[2]`` and ``I(x ** 2)`` as ``I[x ** 2]``. A result
renamed that way remembers the old labels: ``result.params["_cons"]`` still
returns the intercept, with a ``DeprecationWarning`` naming the new label.

Only the coefficient Series (``params``, ``std_errors``, ``tvalues``,
``pvalues``) resolve the old labels. Arithmetic on them, ``.copy()`` and
the covariance / confidence-interval frames carry the new labels only.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Hashable, Iterable, Mapping, Optional, TypeVar

import pandas as pd

__all__ = [
    "INTERCEPT",
    "INTERCEPT_SPELLINGS",
    "LEGACY_INTERCEPTS",
    "REMOVED_IN",
    "RENAMED_IN_SYSTEMS",
    "TermAliasSeries",
    "aliased",
    "attach_term_aliases",
    "intercept_aliases",
    "relabel_terms",
    "rename_intercept",
    "renamed_message",
    "table_intercept_map",
]

INTERCEPT = "Intercept"
LEGACY_INTERCEPTS = ("_cons", "const")
#: Spellings of a single-equation constant in Stata, statsmodels /
#: linearmodels and R; tables read each of them as ``Intercept``.
INTERCEPT_SPELLINGS = ("_cons", "const", "(Intercept)")
RENAMED_IN = "1.48"
#: release that renamed the constant of the multi-equation models
#: (heckman, heckprobit, betareg, frontier, var)
RENAMED_IN_SYSTEMS = "1.49"
REMOVED_IN = "1.50"

_R = TypeVar("_R")


def renamed_message(
    owner: Optional[str], old: str, new: str, renamed_in: Optional[str] = None
) -> str:
    """The ``DeprecationWarning`` text for a retired coefficient label."""
    return (
        f"{owner or 'this result'}: the coefficient label {old!r} is {new!r} "
        f"since StatsPAI {renamed_in or RENAMED_IN}; the old label keeps "
        f"working until {REMOVED_IN} at the earliest. Use {new!r}."
    )


_SERIES_ATTRS = ("params", "std_errors", "bse", "tvalues", "pvalues")


class _AliasLoc:
    """``.loc`` of a :class:`TermAliasSeries`: old labels are translated,
    everything else is the pandas indexer."""

    __slots__ = ("_owner", "_real")

    def __init__(self, owner: "TermAliasSeries") -> None:
        self._owner = owner
        self._real = pd.Series.loc.fget(owner)  # type: ignore[attr-defined]

    def __getitem__(self, key: Any) -> Any:
        return self._real[self._owner._translate(key)]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._real[self._owner._translate(key)] = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class TermAliasSeries(pd.Series):
    """A coefficient Series that still answers to retired labels."""

    _metadata = ["_term_aliases", "_term_owner", "_term_renamed_in"]

    @property
    def _constructor(self) -> Any:  # derived objects are plain Series
        return pd.Series

    def _translate(self, key: Any) -> Any:
        aliases: Mapping[str, str] = getattr(self, "_term_aliases", None) or {}
        if not aliases:
            return key

        def one(k: Any) -> Any:
            if isinstance(k, str) and k in aliases and k not in self.index:
                new = aliases[k]
                versions = getattr(self, "_term_renamed_in", None) or {}
                warnings.warn(
                    renamed_message(
                        getattr(self, "_term_owner", None), k, new, versions.get(k)
                    ),
                    DeprecationWarning,
                    stacklevel=4,
                )
                return new
            return k

        if isinstance(key, list):
            return [one(k) for k in key]
        return one(key)

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(self._translate(key))

    def __contains__(self, key: object) -> bool:
        return bool(super().__contains__(self._translate(key)))

    @property
    def loc(self) -> Any:  # type: ignore[override]
        return _AliasLoc(self)


def aliased(
    series: Any,
    aliases: Optional[Mapping[str, str]],
    owner: Optional[str],
    renamed_in: Optional[Mapping[str, str]] = None,
) -> Any:
    """``series`` as a :class:`TermAliasSeries` when ``aliases`` name a
    label it no longer has; anything else is returned unchanged.
    ``renamed_in`` maps an old label to the release that retired it
    (default :data:`RENAMED_IN`)."""
    if not aliases or not isinstance(series, pd.Series):
        return series
    live = {
        old: new
        for old, new in aliases.items()
        if old not in series.index and new in series.index
    }
    if not live:
        return series
    out = TermAliasSeries(series)
    out._term_aliases = live
    out._term_owner = owner
    out._term_renamed_in = {
        old: v for old, v in (renamed_in or {}).items() if old in live
    }
    return out


def attach_term_aliases(
    result: _R,
    aliases: Mapping[str, str],
    owner: str,
    renamed_in: Optional[str] = None,
) -> _R:
    """Record retired labels on ``result`` and wrap its coefficient Series.

    Instance attributes (``result.params = ...``) are wrapped here; result
    classes whose ``params`` is a property read ``result._term_aliases``
    (and ``result._term_renamed_in``) through :func:`aliased`.
    ``renamed_in`` is the release that retired these labels (default
    :data:`RENAMED_IN`). Returns ``result``.
    """
    if not aliases:
        return result
    merged: Dict[str, str] = dict(getattr(result, "_term_aliases", None) or {})
    merged.update(aliases)
    versions: Dict[str, str] = dict(getattr(result, "_term_renamed_in", None) or {})
    if renamed_in is not None:
        versions.update({old: renamed_in for old in aliases})
    try:
        setattr(result, "_term_aliases", merged)
        setattr(result, "_term_owner", owner)
        setattr(result, "_term_renamed_in", versions)
    except AttributeError:  # pragma: no cover - slotted foreign results
        return result
    state = getattr(result, "__dict__", {})
    for attr in _SERIES_ATTRS:
        if attr in state and isinstance(state[attr], pd.Series):
            state[attr] = aliased(state[attr], merged, owner, versions)
    return result


_LABELLED_SERIES = _SERIES_ATTRS + ("conf_int_lower", "conf_int_upper")


def _relabel_value(value: Any, mapping: Mapping[str, str]) -> Any:
    """``value`` with coefficient labels replaced; other values unchanged."""
    if isinstance(value, pd.DataFrame):
        out = value
        if any(str(i) in mapping for i in value.index):
            out = out.rename(index=lambda i: mapping.get(str(i), i))
        if any(str(c) in mapping for c in value.columns):
            out = out.rename(columns=lambda c: mapping.get(str(c), c))
        return out
    if isinstance(value, pd.Series):
        if any(str(i) in mapping for i in value.index):
            return value.rename(index=lambda i: mapping.get(str(i), i))
        return value
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_relabel_value(v, mapping) for v in value]
    if isinstance(value, dict) and "variable" in value:
        return {
            **value,
            "variable": mapping.get(str(value["variable"]), value["variable"]),
        }
    return value


# model_info / data_info entries that hold coefficient labels
_LABEL_KEYS = (
    "omitted",
    "nonfinite_se_terms",
    "few_treated_clusters",
    "vcov",
    "var_cov_labelled",
    "var_names",
    "endog_vars",
    "exog_vars",
)


def relabel_terms(
    result: _R,
    mapping: Mapping[str, str],
    owner: str,
    renamed_in: Optional[str] = None,
) -> _R:
    """Rename coefficient labels on a finished result, old -> new.

    Renames the coefficient Series, labelled covariance frames and the label
    lists in ``model_info`` / ``data_info``, then records the old labels as
    aliases (:func:`attach_term_aliases`). A label that is not on the result
    is ignored. Numbers and their order are untouched. Returns ``result``.
    """
    params = getattr(result, "params", None)
    if not isinstance(params, pd.Series):
        return result
    present = {str(i) for i in params.index}
    live = {
        old: new
        for old, new in mapping.items()
        if old != new and old in present and new not in present
    }
    if not live:
        return result
    state = getattr(result, "__dict__", {})
    for attr in _LABELLED_SERIES:
        if isinstance(state.get(attr), pd.Series):
            state[attr] = _relabel_value(state[attr], live)
    for store in ("model_info", "data_info"):
        info = state.get(store)
        if not isinstance(info, dict):
            continue
        for key in _LABEL_KEYS:
            if key in info:
                info[key] = _relabel_value(info[key], live)
    return attach_term_aliases(result, live, owner, renamed_in)


def intercept_aliases(names: Iterable[Hashable]) -> Dict[str, str]:
    """``{"_cons": "Intercept", "const": "Intercept"}`` when ``names`` hold
    ``Intercept``; empty otherwise."""
    return (
        {old: INTERCEPT for old in LEGACY_INTERCEPTS}
        if INTERCEPT in [str(n) for n in names]
        else {}
    )


def table_intercept_map(index: Iterable[Hashable]) -> Dict[str, str]:
    """``{old: "Intercept"}`` when ``index`` has one foreign spelling of the
    constant and no ``Intercept``, so tables put every constant on one row."""
    names = [str(n) for n in index]
    if INTERCEPT in names:
        return {}
    found = [n for n in names if n in INTERCEPT_SPELLINGS]
    return {found[0]: INTERCEPT} if len(found) == 1 else {}


def rename_intercept(names: Iterable[Hashable]) -> list:
    """``names`` with a bare ``_cons`` / ``const`` replaced by
    ``Intercept``."""
    return [INTERCEPT if str(n) in LEGACY_INTERCEPTS else n for n in names]
