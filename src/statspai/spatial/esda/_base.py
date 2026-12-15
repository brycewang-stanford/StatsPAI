"""Shared ESDA result plumbing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ...exceptions import DataInsufficient, MethodIncompatibility


@dataclass
class SpatialStatistic:
    name: str
    value: float
    expectation: float
    variance: float
    z_score: float
    p_norm: float
    p_sim: Optional[float] = None
    simulations: Optional[np.ndarray] = None
    extras: dict = field(default_factory=dict)

    @property
    def I(self) -> float:  # noqa: E743 (Moran's I convention)
        return self.value

    @property
    def C(self) -> float:
        return self.value

    @property
    def G(self) -> float:
        return self.value

    def summary(self) -> str:
        lines = [
            f"{self.name}",
            "-" * 40,
            f"Statistic      : {self.value: .6f}",
            f"E[statistic]   : {self.expectation: .6f}",
            f"Var[statistic] : {self.variance: .6f}",
            f"z              : {self.z_score: .4f}",
            f"p (normal)     : {self.p_norm: .4f}",
        ]
        if self.p_sim is not None:
            lines.append(f"p (permutation): {self.p_sim: .4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def permutation_pvalue(observed: float, sims: np.ndarray) -> float:
    """Two-sided empirical p-value, centred on the mean of the replicates."""
    sims = np.asarray(sims)
    centre = sims.mean()
    larger = np.sum(np.abs(sims - centre) >= abs(observed - centre))
    return float((larger + 1) / (len(sims) + 1))


def finite_vector(x: Any, name: str, fn: str, n: Optional[int] = None) -> np.ndarray:
    """``x`` as a 1-D float array, refusing missing / infinite values.

    Rows cannot be dropped in the spatial functions because the weights are
    indexed by row, so a missing value is an error rather than a deletion.
    """
    arr = np.asarray(x, dtype=float).ravel()
    if n is not None and arr.size != n:
        raise MethodIncompatibility(
            f"{fn}: {name} has {arr.size} values, {n} are needed.",
            recovery_hint="Pass one value per unit, in the row order of the weights.",
        )
    bad = int(np.sum(~np.isfinite(arr)))
    if bad:
        raise DataInsufficient(
            f"{fn}: {name} has {bad} missing or infinite value(s).",
            recovery_hint="Impute them, or drop the units from the data and from "
            "the weights (W.subset).",
        )
    return arr
