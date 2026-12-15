"""Reading the levels of a categorical term without a Python loop.

patsy finds the levels of ``C(g)`` by visiting the rows one at a time, twice
(once for the set of levels, once for the codes). On 700,000 rows and three
factors that is most of the run time of a regression. A ``pandas.Categorical``
carries its levels and codes, and patsy reads both directly, so a long column
is handed over in that form while a design matrix is being built.

Nothing else changes. The levels are the ones patsy would have found, in the
order it sorts them and as the same Python objects, so the column names and
the ``DesignInfo`` are identical. The conversion is switched on only inside
:func:`fast_factor_levels`: a prediction on new data goes through the stored
``DesignInfo`` with the switch off, where a level that the new data lack must
not become a mismatch of categories.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator, List

import numpy as np
import pandas as pd

__all__ = ["C", "fast_factor_levels", "categorical_labels"]

#: rows below which patsy's own loop is quick enough to keep
_MIN_ROWS = 5_000

_SWITCH = threading.local()


def _as_categorical(values: Any) -> Any:
    """``values`` as a Categorical when that is the same factor, else as is."""
    if not isinstance(values, (pd.Series, np.ndarray)) or values.ndim != 1:
        return values
    if len(values) < _MIN_ROWS or not isinstance(values.dtype, np.dtype):
        return values
    kind = values.dtype.kind
    if kind not in "iufO":
        return values
    codes, uniques = pd.factorize(np.asarray(values), sort=False)
    if kind == "O" and not all(type(u) is str for u in uniques):
        return values  # mixed objects: patsy decides what they mean
    # iterating a Series gives Python scalars, iterating an array numpy's
    levels = uniques.tolist() if isinstance(values, pd.Series) else list(uniques)
    order = sorted(range(len(levels)), key=levels.__getitem__)
    position = np.empty(len(levels) + 1, dtype=np.int64)
    position[order] = np.arange(len(levels))
    position[-1] = -1  # the code of a missing value
    index = pd.Index(np.empty(0, dtype=object))
    if levels:
        holder = np.empty(len(levels), dtype=object)
        holder[:] = [levels[i] for i in order]
        index = pd.Index(holder, dtype=object)
    out = pd.Categorical.from_codes(position[codes], categories=index)
    return pd.Series(out, index=values.index) if hasattr(values, "index") else out


def C(data: Any, contrast: Any = None, levels: Any = None) -> Any:
    """patsy's ``C``, with a long column passed on as a Categorical.

    patsy reads the codes of a Categorical only when it is not wrapped in the
    box its own ``C`` returns, so the Categorical itself is returned here,
    with the contrast where patsy looks for it (an attribute).
    """
    from patsy.categorical import C as patsy_c

    if contrast is None and isinstance(data, pd.Series):
        contrast = vars(data).get("contrast")  # C(C(x, Sum)) keeps Sum
    if levels is None and getattr(_SWITCH, "on", False):
        fast = _as_categorical(data)
        if (
            isinstance(fast, pd.Series)
            and isinstance(fast.dtype, pd.CategoricalDtype)
            and len(fast) >= _MIN_ROWS
        ):
            fast = fast.copy(deep=False)
            object.__setattr__(fast, "contrast", contrast)
            return fast
    return patsy_c(data, contrast, levels)


@contextmanager
def fast_factor_levels() -> Iterator[None]:
    """Let ``C(...)`` read levels from a Categorical inside this block."""
    before = getattr(_SWITCH, "on", False)
    _SWITCH.on = True
    try:
        yield
    finally:
        _SWITCH.on = before


def categorical_labels(data: pd.DataFrame, codes: List[str]) -> pd.DataFrame:
    """Text columns that only bare terms read, as Categoricals.

    ``y ~ x + state`` expands ``state`` like ``C(state)``. A column that a
    function call reads as well (``I(state == "CA")``) is left alone.
    """
    if len(data) < _MIN_ROWS or not data.columns.is_unique:
        return data
    bare = {c.strip() for c in codes}
    called = " ".join(c for c in bare if not c.isidentifier())
    out = {}
    for name in bare:
        if name not in data.columns or data[name].dtype != object:
            continue
        if name in called:
            continue
        new = _as_categorical(data[name])
        if new is not data[name] and isinstance(new.dtype, pd.CategoricalDtype):
            out[name] = new
    return data.assign(**out) if out else data
