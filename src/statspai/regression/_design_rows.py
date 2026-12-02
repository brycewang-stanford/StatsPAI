"""Positions of the fitted rows in the caller's data.

A formula design comes back indexed by the labels of the rows it kept. An
auxiliary column (weights, cluster, offset) must then be taken at the same
rows, and looking the labels up (``data.loc[labels]``, ``reindex``) is
wrong when labels repeat, as after ``pd.concat`` or ``df.loc[...]`` row
replication: every repeated label returns all of its rows. The two
helpers here make the lookup positional.
"""

from typing import Tuple

import numpy as np
import pandas as pd


def design_frame(data: pd.DataFrame) -> pd.DataFrame:
    """The frame to build the design from: ``data`` itself when its index
    is unique, otherwise a view of it indexed by row position."""
    if data.index.is_unique:
        return data
    return data.reset_index(drop=True)


def design_rows(
    data: pd.DataFrame, frame: pd.DataFrame, kept: pd.Index
) -> Tuple[np.ndarray, pd.Index]:
    """Positions in ``data`` of the rows a design built from ``frame``
    kept, and their labels in ``data``.

    ``frame`` is what :func:`design_frame` returned for ``data`` and
    ``kept`` the index of the design matrices.
    """
    if frame is data:
        pos = np.asarray(data.index.get_indexer(kept))
        if (pos < 0).any():  # pragma: no cover - labels come from data
            raise ValueError("fitted rows not found in data")
        return pos, kept
    pos = np.asarray(kept, dtype=int)
    return pos, data.index[pos]
