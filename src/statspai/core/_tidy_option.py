"""``tidy=True`` for table functions whose columns follow another program.

``sp.margins`` heads its effect column ``dy/dx`` and ``sp.corrgram`` writes
``AC`` and ``Prob>Q``, as Stata prints them. With ``tidy=True`` the same
table comes back under the column names of ``result.tidy()``
(``term, estimate, std_error, statistic, p_value, conf_low, conf_high``),
so tables from several functions can be stacked.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, TypeVar

import pandas as pd

_F = TypeVar("_F", bound=Callable[..., Any])

#: marginal-effect tables; any spelling of the estimate column maps to one name
MARGINS_TIDY: Dict[str, str] = {
    "variable": "term",
    "dy/dx": "estimate",
    "ey/ex": "estimate",
    "ey/dx": "estimate",
    "dy/ex": "estimate",
    "margin": "estimate",
    "contrast": "estimate",
    "se": "std_error",
    "z": "statistic",
    "pvalue": "p_value",
    "ci_lower": "conf_low",
    "ci_upper": "conf_high",
}


def rename_tidy(table: pd.DataFrame, names: Dict[str, str]) -> pd.DataFrame:
    """``table`` with its columns renamed by ``names``; the numbers, the row
    order, the other columns and ``attrs`` stay.

    A column already carrying one of the new names (a regressor called
    ``estimate`` in ``at=``) becomes ``at_<name>``.
    """
    targets = {names[c] for c in table.columns if c in names}
    mapping = {c: names.get(c, f"at_{c}" if c in targets else c) for c in table.columns}
    out = table.rename(columns=mapping)
    out.attrs = dict(table.attrs)
    return out


def tidy_option(names: Dict[str, str]) -> Callable[[_F], _F]:
    """Decorator that carries out the ``tidy`` keyword of a table function.

    The function lists ``tidy: bool = False`` in its own signature and
    ignores it, so that the option shows in ``help()`` and the registry.
    """

    def decorate(func: _F) -> _F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            tidy = kwargs.pop("tidy", False)
            out = func(*args, **kwargs)
            return rename_tidy(out, names) if tidy else out

        return wrapper  # type: ignore[return-value]

    return decorate


__all__ = ["MARGINS_TIDY", "rename_tidy", "tidy_option"]
