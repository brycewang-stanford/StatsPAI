"""Pieces shared by the nonlinear and count time-series models.

Argument checks, the coefficient table and the covariance of a
likelihood given by its per-observation terms. Used by ``sp.tar``,
``sp.star``, ``sp.charma``, ``sp.price_change_model``, ``sp.tvecm``,
``sp.stvar``, ``sp.glarma`` and ``sp.acm``.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from . import _garch_numerics as _gn

VCE_KINDS = ("oim", "opg", "robust")


def check_int(value: Any, name: str, fn: str, minimum: int = 0) -> int:
    """``value`` as an int of at least ``minimum``, or a typed error."""
    try:
        bad = isinstance(value, (bool, np.bool_)) or int(value) != value
    except (TypeError, ValueError):
        bad = True
    if bad or value < minimum:
        raise MethodIncompatibility(
            f"{fn}: {name} must be an integer of at least {minimum}, got {value!r}.",
            recovery_hint=f"Pass {name} as a whole number.",
        )
    return int(value)


def check_choice(value: Any, name: str, fn: str, allowed: Sequence[str]) -> str:
    """``value`` if it is one of ``allowed``, or a typed error."""
    if not isinstance(value, str) or value not in allowed:
        raise MethodIncompatibility(
            f"{fn}: {name} must be one of {list(allowed)}, got {value!r}.",
            recovery_hint=f"Choose {name} from {list(allowed)}.",
        )
    return value


def check_trim(trim: Any, fn: str) -> Tuple[float, float]:
    """``(a, b)`` quantile range of the threshold search from a number
    (``(trim, 1 - trim)``) or a pair."""
    try:
        if np.isscalar(trim):
            a, b = float(cast(Any, trim)), 1.0 - float(cast(Any, trim))
        else:
            a, b = (float(v) for v in trim)
    except (TypeError, ValueError):
        a, b = 1.0, 0.0
    if not 0.0 <= a < b <= 1.0:
        raise MethodIncompatibility(
            f"{fn}: trim={trim!r} must be a share below 0.5 or a pair "
            "(lower, upper) of quantiles.",
            recovery_hint="trim=0.1 searches between the 10% and 90% quantiles.",
        )
    return a, b


def lag_matrix(x: np.ndarray, lags: int, start: int) -> np.ndarray:
    """Columns ``x[t-1] .. x[t-lags]`` for ``t = start .. n-1``."""
    n = x.shape[0]
    if lags == 0:
        return np.empty((n - start, 0))
    return np.column_stack([x[start - j : n - j] for j in range(1, lags + 1)])


class CoefMixin(ResultProtocolMixin):
    """``params`` / ``std_errors`` with the usual derived columns."""

    params: pd.Series
    std_errors: pd.Series

    @property
    def tvalues(self) -> pd.Series:
        """Estimates over their standard errors."""
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided normal p-values."""
        z = self.tvalues.to_numpy(float)
        return pd.Series(2.0 * stats.norm.sf(np.abs(z)), index=self.params.index)

    @property
    def conf_int_lower(self) -> pd.Series:
        """Lower 95% normal limits."""
        return self.conf_int()["lower"]

    @property
    def conf_int_upper(self) -> pd.Series:
        """Upper 95% normal limits."""
        return self.conf_int()["upper"]

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Normal confidence limits of level ``1 - alpha``."""
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"conf_int: alpha={alpha!r} must lie between 0 and 1.",
                recovery_hint="alpha=0.05 gives 95% limits.",
            )
        half = stats.norm.ppf(1.0 - alpha / 2.0) * self.std_errors
        return pd.DataFrame({"lower": self.params - half, "upper": self.params + half})

    def coef_lines(self) -> List[str]:
        """The coefficient table as lines of text."""
        width = max([len(str(k)) for k in self.params.index] + [8]) + 2
        out = [
            f"{'':<{width}s}{'coef':>13s}{'std err':>13s}{'z':>9s}{'P>|z|':>9s}",
        ]
        z, p = self.tvalues, self.pvalues
        for i, name in enumerate(self.params.index):
            out.append(
                f"{str(name):<{width}s}{self.params.iloc[i]:13.6g}"
                f"{self.std_errors.iloc[i]:13.6g}{z.iloc[i]:9.3f}{p.iloc[i]:9.4f}"
            )
        return out


def likelihood_vcov(
    terms: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    scale: np.ndarray,
    vce: str,
) -> Optional[np.ndarray]:
    """Covariance of a maximum-likelihood estimate from its
    per-observation log-likelihood ``terms``: inverse negative Hessian
    (``'oim'``), inverse outer product of the scores (``'opg'``) or the
    sandwich (``'robust'``). ``None`` when the information is not positive
    definite."""

    def total(th: np.ndarray) -> float:
        return float(-terms(th).sum())

    info = None
    if vce in ("oim", "robust"):
        info = _gn.numeric_hessian(total, theta, scale, richardson=True)
    meat = None
    if vce in ("opg", "robust"):
        s = _gn.numeric_scores(terms, theta, scale)
        meat = s.T @ s
    bread = info if info is not None else meat
    assert bread is not None
    if not np.all(np.isfinite(bread)):
        return None
    try:
        np.linalg.cholesky(bread / np.sqrt(np.outer(np.diag(bread), np.diag(bread))))
        inv = np.linalg.inv(bread)
    except np.linalg.LinAlgError:
        return None
    out = inv if vce != "robust" else inv @ meat @ inv
    return (out + out.T) / 2.0
