"""The 95% normal critical value, in one place.

Several estimators wrote the literal ``1.96``. R and Stata use the quantile,
1.959964, so the half-width of those intervals was off by 1.8e-5 of itself.
Write ``Z95`` instead of the literal, and ``normal_crit(alpha)`` when the
function takes a level. The literal stays only where the reference program
itself uses it (``DoubleML``'s median aggregation, ``rddinterf``, ``DRDID``).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri, stdtrit

#: ``Phi^{-1}(0.975)``
Z95: float = 1.959963984540054


def normal_crit(alpha: float) -> float:
    """``Phi^{-1}(1 - alpha / 2)``."""
    return float(ndtri(1.0 - alpha / 2.0))


def wald_intervals(
    names: Sequence[str],
    estimates: Sequence[float],
    ses: Sequence[float],
    alpha: float,
    df: Optional[float] = None,
) -> pd.DataFrame:
    """``estimate -+ q(1 - alpha / 2) se``: normal, or t with ``df``."""
    if not 0.0 < float(alpha) < 1.0:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"alpha must lie in (0, 1); got {alpha!r}.",
            recovery_hint="Use alpha=0.05 for 95% intervals.",
            diagnostics={"alpha": repr(alpha)},
        )
    q = normal_crit(alpha) if df is None else float(stdtrit(df, 1.0 - alpha / 2.0))
    b, s = np.asarray(estimates, dtype=float), np.asarray(ses, dtype=float)
    return pd.DataFrame({"lower": b - q * s, "upper": b + q * s}, index=list(names))


def level_label(alpha: Optional[float]) -> str:
    """``"95%"`` for ``alpha=0.05``: what a printed interval calls itself."""
    return f"{100.0 * (1.0 - (0.05 if alpha is None else float(alpha))):g}%"
