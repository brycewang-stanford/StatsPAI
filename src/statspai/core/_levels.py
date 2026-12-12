"""Codes of values against a fixed list of levels.

``pd.Categorical(values, categories=levels)`` gave code -1 to a value
outside ``levels``; pandas 3.1 deprecates that and pandas 4 raises. New data
meeting a fitted model is exactly that case, and each caller has its own
answer to an unseen level, so the lookup is done here.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

__all__ = ["level_codes", "level_categorical"]


def level_codes(values: Any, levels: Sequence[Any]) -> np.ndarray:
    """Position of each value in ``levels``; -1 when missing or not there."""
    wanted = pd.Index(np.asarray(values, dtype=object), dtype=object)
    codes: np.ndarray = pd.Index(levels, dtype=object).get_indexer(wanted)
    codes[np.asarray(pd.isna(wanted))] = -1
    return codes


def level_categorical(values: Any, levels: Sequence[Any]) -> pd.Categorical:
    """``values`` as a categorical on ``levels``, unseen values missing."""
    return pd.Categorical.from_codes(level_codes(values, levels), categories=levels)
