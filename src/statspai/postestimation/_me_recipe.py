"""How a marginaleffects-style table was computed, for ``sp.inferences``.

The table of ``sp.predictions`` / ``comparisons`` / ``slopes`` /
``hypotheses`` carries a :class:`Recipe` in ``.attrs['recipe']``. It can
recompute the estimates at other coefficients (simulation) or from another
fit (bootstrap, cross-validation), and applies the later transformations
(a subset of rows, hypotheses) in the same order.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["Recipe", "get_recipe"]

_STATS = (
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
)


def id_columns(table: pd.DataFrame) -> List[str]:
    return [str(c) for c in table.columns if c not in _STATS]


def _keys(table: pd.DataFrame, cols: Sequence[str]) -> List[Tuple[str, ...]]:
    return [tuple(map(str, row)) for row in table[list(cols)].to_numpy(object)]


class Recipe:
    """The computation behind a table (see the module docstring).

    ``rerun(result, newdata)`` repeats the public call on another fit and
    returns its table. ``newdata`` is what the caller passed (None: the
    fit's own sample); ``rows`` are the rows evaluated. ``unit_level`` says
    the table has one estimate per row, and ``kind`` is ``'predictions'``,
    ``'comparisons'``, ``'slopes'`` or ``'hypotheses'``.
    """

    def __init__(
        self,
        kind: str,
        fn: str,
        result: Any,
        newdata: Optional[pd.DataFrame],
        rerun: Callable[[Any, Optional[pd.DataFrame]], pd.DataFrame],
        unit_level: bool,
        **settings: Any,
    ) -> None:
        self.kind, self.fn, self.result = kind, fn, result
        self.newdata, self.rerun, self.unit_level = newdata, rerun, unit_level
        # whether the table the later transformations start from is unit-level
        self.base_unit_level = unit_level
        self.settings: Dict[str, Any] = settings
        self.rows: Optional[pd.DataFrame] = None
        self.ids: Optional[pd.DataFrame] = None
        # filled by the index-model engine (_me_model._table)
        self.steps: Optional[List[Any]] = None
        self.beta: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None
        self.coefficients_only = True
        self.transforms: List[Callable[[np.ndarray], np.ndarray]] = []

    # -- a recipe is shared by the copies pandas makes of the table's attrs
    def __deepcopy__(self, memo: Any) -> "Recipe":
        return self

    def __copy__(self) -> "Recipe":
        return self

    def __reduce__(self) -> Any:
        # it holds the fit and closures: a table read back from disk or from
        # another process has lost it, and sp.inferences says so
        return (_lost, ())

    def __repr__(self) -> str:
        return f"Recipe({self.fn})"

    # -- derived tables ---------------------------------------------------
    def then(self, transform: Callable[[np.ndarray], np.ndarray]) -> "Recipe":
        new = Recipe.__new__(Recipe)
        new.__dict__.update(self.__dict__)
        new.transforms = list(self.transforms) + [transform]
        new.unit_level = False
        return new

    def _finish(self, est: np.ndarray) -> np.ndarray:
        for transform in self.transforms:
            est = transform(est)
        return est

    # -- recomputation ----------------------------------------------------
    def at_coefficients(self, beta: np.ndarray) -> np.ndarray:
        """The estimates at other coefficients (``steps`` must be set)."""
        assert self.steps is not None
        with np.errstate(all="ignore"):
            est = np.concatenate([step(beta, False)[0] for step in self.steps])
            return self._finish(est)

    def from_fit(self, result: Any, newdata: Optional[pd.DataFrame]) -> np.ndarray:
        """The estimates from another fit, in the rows of the original table;
        a row the new fit does not produce is NaN."""
        table = self.rerun(result, newdata)
        est = table["estimate"].to_numpy(dtype=float)
        if self.ids is not None and len(self.ids.columns):
            cols = list(self.ids.columns)
            found = dict(zip(_keys(table, cols), est))
            est = np.array([found.get(k, np.nan) for k in _keys(self.ids, cols)])
        with np.errstate(all="ignore"):
            return self._finish(est)


def _lost() -> None:
    return None


def get_recipe(table: Any, fn: str = "inferences") -> Recipe:
    recipe = getattr(table, "attrs", {}).get("recipe")
    if not isinstance(recipe, Recipe):
        raise MethodIncompatibility(
            f"{fn}: needs a table returned by sp.predictions, sp.comparisons, "
            "sp.slopes (or their avg_ versions) or sp.hypotheses in this "
            "session; a table read back from a file does not say how it was "
            "computed.",
            recovery_hint="Call the marginaleffects function again and pass its "
            "table: sp.inferences(sp.avg_comparisons(fit), method='bootstrap').",
        )
    return recipe
