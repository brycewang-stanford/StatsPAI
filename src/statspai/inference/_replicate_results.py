"""Coefficient-table result of the bootstrap and jackknife of a vector.

``sp.bootstrap`` and ``sp.jackknife`` return a small scalar container when
the statistic is a number and a regular coefficient table when it is a
vector. The scalar containers have ``.bias``; this subclass gives the
coefficient table the same attribute (and the replicates), so code does not
depend on the length of the statistic.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..core.results import EconometricResults

__all__ = ["ReplicateResults"]


class ReplicateResults(EconometricResults):
    """:class:`EconometricResults` whose covariance comes from replicates."""

    @property
    def bias(self) -> pd.Series:
        """Estimated bias of every statistic: ``mean(replicates) - estimate``
        for the bootstrap (R ``boot``), ``(n - 1)(mean(replicates) -
        estimate)`` for the jackknife."""
        out: pd.Series = self.model_info["bias"]
        return out

    @property
    def replicates(self) -> Optional[pd.DataFrame]:
        """The replicates, one row each and one column per statistic."""
        info = self.model_info
        draws = info.get("boot_distribution", info.get("replicates"))
        return draws if isinstance(draws, pd.DataFrame) else None
