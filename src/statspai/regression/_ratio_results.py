"""Results reported as ratios ``exp(b)`` (``irr=True``).

The reported standard error is the delta-method ``exp(b) se(b)``, but the
test and the interval are those of the coefficient, as in Stata's ``irr`` /
``eform`` output: ``z = b / se(b)`` tests ``exp(b) = 1``, and the interval is
``exp(b -/+ crit se(b))``. Built from the ratio and its standard error they
would test ``exp(b) = 0`` and give a symmetric interval that can cross zero.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core.results import EconometricResults

__all__ = ["RatioResults"]


class RatioResults(EconometricResults):
    """``EconometricResults`` whose ``params`` are ``exp(b)``.

    Ancillary parameters (names that start with ``/``, or listed in
    ``data_info["not_ratios"]``) are not exponentiated by the fits and keep
    the rule of the base class.
    """

    def _log_scale(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(is a ratio, b, se(b))``."""
        plain = set(self.data_info.get("not_ratios") or ())
        ratio = np.array(
            [not str(n).startswith("/") and n not in plain for n in self.params.index]
        )
        value = self.params.to_numpy(dtype=float)
        se = self.std_errors.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(ratio, np.log(np.where(ratio, value, 1.0)), value)
            se_b = np.where(ratio, se / value, se)
        return ratio, b, se_b

    def _bounds(self, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
        ratio, b, se_b = self._log_scale()
        half = stats.t.ppf(1 - alpha / 2, self._coefficient_df()) * se_b
        with np.errstate(over="ignore"):
            lower = np.where(ratio, np.exp(b - half), b - half)
            upper = np.where(ratio, np.exp(b + half), b + half)
        return lower, upper

    def _compute_statistics(self) -> None:
        super()._compute_statistics()
        index = self.params.index
        _, b, se_b = self._log_scale()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = b / se_b
        self.tvalues = pd.Series(z, index=index)
        self.pvalues = pd.Series(
            2 * stats.t.sf(np.abs(z), self._coefficient_df()), index=index
        )
        lower, upper = self._bounds(self.alpha)
        self.conf_int_lower = pd.Series(lower, index=index)
        self.conf_int_upper = pd.Series(upper, index=index)

    def conf_int(
        self, alpha: Optional[float] = None, method: str = "wald"
    ) -> pd.DataFrame:
        """Intervals of the ratios: the exponentiated ends of those of ``b``.

        See :meth:`EconometricResults.conf_int` for ``alpha`` and
        ``method``.
        """
        out = super().conf_int(alpha, method)
        if method != "wald" or "stored_ci" in self.data_info:
            return out
        lower, upper = self._bounds(self.alpha if alpha is None else float(alpha))
        return pd.DataFrame(
            dict(zip(out.columns, (lower, upper))), index=self.params.index
        )
