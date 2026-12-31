"""Invariant residual distribution test for nonlinear ICP.

Algorithm 5 of Heinze-Deml, Peters and Meinshausen (2018): pool the
environments, regress the response on a subset of the predictors, and compare
the residuals of each environment with those of the others. The regression is
the additive model of :func:`statspai.gam` with mgcv's default choices (thin
plate splines, generalized cross-validation).
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import AssumptionWarning, MethodIncompatibility

#: R ``wilcox.test`` uses the exact distribution below this size
_WILCOXON_EXACT = 50


class ResidualTester:
    """p-values of the residual test for subsets of the columns of ``X``."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        env: np.ndarray,
        regression: str,
        test: str,
        k: int,
    ) -> None:
        self.y = y
        self.masks = [env == e for e in np.unique(env)]
        self.regression = regression
        self.test = test
        self.k = int(k)
        if self.k < 4:
            raise MethodIncompatibility(
                f"icp: gam_k={k} is too small for a spline.",
                recovery_hint="Use gam_k >= 4; the default is 10.",
                diagnostics={"gam_k": k},
            )
        self.names = list(X.columns)
        self.data = pd.DataFrame(
            {
                f"x{j}": np.asarray(X.iloc[:, j], dtype=float)
                for j in range(len(self.names))
            }
        )
        self.data["y"] = y
        self.n_fits: dict[str, int] = {}
        self.exhausted: dict[str, int] = {}

    def pvalue(self, subset: Sequence[Any]) -> tuple[float, str]:
        resid = self._residuals([self.names.index(v) for v in subset])
        if min(int(m.sum()) for m in self.masks) < 2:
            return 0.0, "environment too small"
        if self.test == "ks":
            return _against_the_rest(resid, self.masks, _ks), "K-S residual invariance"
        location = _against_the_rest(resid, self.masks, _wilcoxon)
        spread = float(
            stats.levene(*[resid[m] for m in self.masks], center="mean").pvalue
        )
        return (
            min(1.0, 2.0 * min(location, spread)),
            "Wilcoxon / Levene residual invariance",
        )

    def report(self) -> None:
        """One warning for all the fits whose basis was nearly used up."""
        if not self.exhausted:
            return
        what = ", ".join(
            f"{v} ({m} of {self.n_fits[v]} fits)" for v, m in self.exhausted.items()
        )
        warnings.warn(
            f"nonlinear icp: the curve of {what} uses nearly all of its "
            f"{self.k} basis functions. Structure left in the residuals can "
            "reject the true parents. Try a larger gam_k.",
            AssumptionWarning,
            stacklevel=4,
        )

    def _residuals(self, cols: list[int]) -> np.ndarray:
        if self.regression == "linear":
            H = np.column_stack(
                [np.ones(self.y.size)] + [self.data[f"x{j}"] for j in cols]
            )
            beta, *_ = _lstsq(H, self.y, rcond=None)
            return np.asarray(self.y - H @ beta, dtype=float)
        levels = {j: int(self.data[f"x{j}"].nunique()) for j in cols}
        smooth = [j for j in cols if levels[j] >= self.k]
        groups = [j for j in cols if 1 < levels[j] < self.k]
        if not smooth:
            H = np.column_stack(
                [np.ones(self.y.size)]
                + [
                    pd.get_dummies(self.data[f"x{j}"], drop_first=True, dtype=float)
                    for j in groups
                ]
            )
            beta, *_ = _lstsq(H, self.y, rcond=None)
            return np.asarray(self.y - H @ beta, dtype=float)
        from ..regression.gam import gam

        terms = [f"C(x{j})" for j in groups]
        terms += [f's(x{j}, bs="tp")' for j in smooth]
        with warnings.catch_warnings():
            # the basis-size note of gam(): counted here, said once at the end
            warnings.filterwarnings(
                "ignore", message=r"gam: .*basis may be too small", category=UserWarning
            )
            fit = gam("y ~ " + " + ".join(terms), self.data, k=self.k, method="gcv")
        edf = np.asarray(fit.smooth_terms["edf"], dtype=float)
        for j, used in zip(smooth, edf):
            name = str(self.names[j])
            self.n_fits[name] = self.n_fits.get(name, 0) + 1
            if used > 0.95 * (self.k - 1):
                self.exhausted[name] = self.exhausted.get(name, 0) + 1
        return np.asarray(self.y - np.asarray(fit.predict(self.data)), dtype=float)


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.ks_2samp(a, b).pvalue)


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    small = max(a.size, b.size) < _WILCOXON_EXACT
    ties = np.unique(np.concatenate([a, b])).size < a.size + b.size
    how = "exact" if small and not ties else "asymptotic"
    return float(stats.mannwhitneyu(a, b, method=how).pvalue)


def _against_the_rest(
    resid: np.ndarray, masks: list[np.ndarray], two_sample: Any
) -> float:
    """Smallest p-value of one environment against the others, times the
    number of tests. Two environments make a single test."""
    first = masks[:1] if len(masks) == 2 else masks
    smallest: float = min(two_sample(resid[m], resid[~m]) for m in first)
    return min(1.0, len(first) * smallest)
