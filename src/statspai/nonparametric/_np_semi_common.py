"""Shared pieces of the kernel tests and the semiparametric estimators:
sample preparation, kernel weights on a sample, bandwidth choice, the
bootstrap weights and the result object of a test.

Kernels, local polynomial fits and the bandwidth search are the ones of
``_np_kernels`` / ``_np_mixed`` / ``_np_locfit`` / ``_np_search``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_locfit import LocalPolynomial
from ._np_mixed import MixedData, ProductKernel, as_name_list
from ._np_search import reference_bandwidths, resolve_bandwidth, search_bandwidths

__all__ = [
    "KernelTestResult",
    "RefitSpec",
    "Regressors",
    "Smoother",
    "complete_rows",
    "cluster_codes",
    "wild_weights",
    "upper_pvalue",
    "check_choice",
    "check_count",
]


# -- arguments -----------------------------------------------------------
def check_choice(value: Any, allowed: Sequence[str], what: str, fn: str) -> str:
    """``value`` if it is one of ``allowed``, else a typed error."""
    if value not in allowed:
        raise MethodIncompatibility(
            f"{fn}: {what} must be one of {list(allowed)}, got {value!r}.",
            recovery_hint=f"Pass {what}={allowed[0]!r}.",
        )
    return str(value)


def check_count(value: Any, what: str, fn: str, low: int = 0) -> int:
    """An integer option that must be at least ``low``."""
    if isinstance(value, bool) or int(value) != value or value < low:
        raise MethodIncompatibility(
            f"{fn}: {what} must be an integer of at least {low}, got {value!r}.",
            recovery_hint=f"Pass {what}={max(low, 1)} or more.",
        )
    return int(value)


def complete_rows(
    data: pd.DataFrame, names: Sequence[str], fn: str, needed: int = 10
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Rows without a missing value in ``names`` and their positions."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame, got {type(data).__name__}.",
            recovery_hint="Pass the data frame and the column names.",
        )
    cols = list(dict.fromkeys(names))
    check_columns(data, {v: v for v in cols}, function=fn)
    ok = data[cols].notna().all(axis=1).to_numpy()
    n = int(ok.sum())
    if n < needed:
        raise DataInsufficient(
            f"{fn}: {n} complete observations; at least {needed} are needed.",
            recovery_hint="Check the missing values of the variables used.",
            diagnostics={"n": n, "needed": needed},
        )
    return data.loc[ok, cols].reset_index(drop=True), np.flatnonzero(ok)


def numeric_columns(frame: pd.DataFrame, names: Sequence[str], fn: str) -> np.ndarray:
    """``(n, k)`` float matrix of numeric columns."""
    for v in names:
        if not pd.api.types.is_numeric_dtype(frame[v]):
            raise MethodIncompatibility(
                f"{fn}: column {v!r} is not numeric.",
                recovery_hint="Recode it to 0/1 indicators for the linear part.",
            )
    require_finite(frame, list(names), function=fn)
    return np.asarray(frame[list(names)].to_numpy(dtype=float)).reshape(
        len(frame), len(names)
    )


def cluster_codes(values: Any) -> Tuple[np.ndarray, int]:
    """Codes ``0..G-1`` and ``G``."""
    _, code = np.unique(np.asarray(values), return_inverse=True)
    code = np.asarray(code).reshape(-1)
    return code, int(code.max()) + 1


# -- bootstrap -----------------------------------------------------------
_GOLDEN = (1.0 + np.sqrt(5.0)) / 2.0


def wild_weights(
    rng: np.random.Generator,
    n: int,
    draws: int,
    kind: str = "mammen",
    code: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``(n, draws)`` wild bootstrap multipliers, mean 0 and variance 1:
    Mammen's two points (third moment 1) or Rademacher signs. With
    ``code`` one multiplier per cluster."""
    m = n if code is None else int(code.max()) + 1
    u = rng.random((m, draws))
    if kind == "rademacher":
        v = np.where(u < 0.5, 1.0, -1.0)
    else:
        v = np.where(u < _GOLDEN / np.sqrt(5.0), 1.0 - _GOLDEN, _GOLDEN)
    return np.asarray(v if code is None else v[code])


def upper_pvalue(stat: float, boot: np.ndarray) -> float:
    """``(1 + #{T* >= T}) / (B + 1)`` over the finite replications."""
    b = boot[np.isfinite(boot)]
    if b.size == 0 or not np.isfinite(stat):
        return float("nan")
    tol = 1e-12 * max(1.0, abs(stat))
    return float((1 + np.sum(b >= stat - tol)) / (b.size + 1))


# -- kernels on a sample -------------------------------------------------
class Regressors:
    """Mixed continuous / categorical variables of one sample with their
    product kernel."""

    def __init__(
        self,
        frame: pd.DataFrame,
        names: List[str],
        fn: str,
        unordered: Sequence[str] = (),
        ordered: Sequence[str] = (),
        kernel: str = "gaussian",
        unordered_kernel: str = "li-racine",
        ordered_kernel: str = "li-racine",
        kinds: Optional[List[str]] = None,
    ) -> None:
        if not names:
            raise MethodIncompatibility(
                f"{fn}: no variable was given.",
                recovery_hint="Name at least one column.",
            )
        un, od = list(unordered), list(ordered)
        self.fn = fn
        kinds = kinds or MixedData.declare(
            frame,
            names,
            [v for v in un if v in names],
            [v for v in od if v in names],
            fn,
        )
        self.names = names
        self.data = MixedData.from_frame(frame, names, kinds, fn)
        self.kernel = ProductKernel(
            self.data, kernel, 2, unordered_kernel, ordered_kernel, fn
        )
        self.x, self.c = self.data.xc, self.data.codes
        self.n, self.q = self.x.shape
        self.order = [*self.data.c_names, *self.data.d_names]

    @classmethod
    def of_matrix(
        cls, x: np.ndarray, names: List[str], fn: str, kernel: str = "gaussian"
    ) -> "Regressors":
        """Continuous variables held in a matrix."""
        frame = pd.DataFrame(np.asarray(x, dtype=float), columns=names)
        return cls(frame, names, fn, kernel=kernel, kinds=["c"] * len(names))

    # bandwidths .........................................................
    def rule(self, constant: float = 1.06, scale: str = "sd") -> np.ndarray:
        """Normal-reference ``constant * sd * n^(-1/(4 + q))``; a discrete
        smoothing parameter of 0 (cells kept apart)."""
        if scale == "sd":
            sd = np.std(self.x, axis=0, ddof=1)
            h = constant * sd * self.n ** (-1.0 / (4.0 + self.q))
        else:
            h = reference_bandwidths(self.x, self.n, 2, constant)
        if np.any(~(h > 0)):
            flat = [v for v, b in zip(self.data.c_names, h) if not b > 0]
            raise DataInsufficient(
                f"{self.fn}: {flat} does not vary.",
                recovery_hint="Drop the constant variable.",
            )
        return np.concatenate([h, np.zeros(self.c.shape[1])])

    def given(self, value: Any) -> np.ndarray:
        """Numeric bandwidths of the user as the internal vector."""
        if np.isscalar(value) and len(self.names) > 1:
            value = [float(value)] * len(self.names)  # type: ignore[arg-type]
        return resolve_bandwidth(
            value,
            self.data.c_names,
            self.data.d_names,
            self.names,
            self.kernel.upper,
            self.fn,
        )

    def named(self, bw: np.ndarray) -> Dict[str, float]:
        given = dict(zip(self.order, bw.tolist()))
        return {v: float(given[v]) for v in self.names}

    def weights(
        self,
        bw: np.ndarray,
        x0: Optional[np.ndarray] = None,
        c0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Product kernel weights (not divided by the bandwidths)."""
        x0 = self.x if x0 is None else x0
        c0 = self.c if c0 is None else c0
        return self.kernel.weights(x0, c0, self.x, self.c, bw)

    def volume(self, bw: np.ndarray) -> float:
        """Product of the continuous bandwidths."""
        return float(np.prod(bw[: self.q]))


class Smoother:
    """Local polynomial regression on a set of regressors."""

    def __init__(self, regs: Regressors, y: np.ndarray, degree: int) -> None:
        self.regs = regs
        self.fit = LocalPolynomial(regs.kernel, regs.x, regs.c, y, degree)

    def bandwidth(self, how: Any, what: str) -> Tuple[np.ndarray, str]:
        """Bandwidth vector from ``'cv'``, ``'aicc'``, ``'rot'`` or numbers."""
        if isinstance(how, str):
            check_choice(how, ("cv", "aicc", "rot"), "bandwidth", self.regs.fn)
            if how == "rot":
                return self.regs.rule(), "rot"
            bw, _ = search_bandwidths(
                lambda b, g: self.fit.criterion(b, how, g),
                self.regs.kernel,
                self.regs.x,
                f"{self.regs.fn} ({what})",
                size=float(np.var(self.fit.y)) if how == "cv" else 1.0,
            )
            return bw, how
        return self.regs.given(how), "user"

    def matrix(self, bw: np.ndarray, deriv: bool = False) -> List[np.ndarray]:
        """``[L, slope rows...]`` at the observations, ``g = L y``."""
        return self.at(self.regs.x, self.regs.c, bw, deriv)

    def at(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray, deriv: bool = False
    ) -> List[np.ndarray]:
        parts: List[List[np.ndarray]] = []
        for sl in self.fit._chunks(x0.shape[0]):
            parts.append(self.fit.smoother(x0[sl], c0[sl], bw, deriv=deriv))
        return [np.vstack([p[k] for p in parts]) for k in range(len(parts[0]))]


def need_identified(L: np.ndarray, fn: str, what: str) -> np.ndarray:
    """Refuse a smoother with a point that has no usable neighbours."""
    bad = ~np.isfinite(L).all(axis=1)
    if bad.any():
        raise DataInsufficient(
            f"{fn}: the {what} is not identified at {int(bad.sum())} of "
            f"{L.shape[0]} points: too few neighbours within the bandwidth.",
            recovery_hint="Use a larger bandwidth or the gaussian kernel.",
            diagnostics={"points": int(bad.sum())},
        )
    return L


def name_list(value: Any, what: str, fn: str, required: bool = True) -> List[str]:
    """Column names given as a string or a sequence."""
    out = as_name_list(value, what, fn)
    if required and not out:
        raise MethodIncompatibility(
            f"{fn}: {what} is empty.", recovery_hint=f"Name a column in {what}=."
        )
    return out


# -- results -------------------------------------------------------------
@dataclass
class KernelTestResult(ResultProtocolMixin):
    """Result of a kernel-based nonparametric test.

    Returned by ``sp.npdeneq_test``, ``sp.npdens_test``,
    ``sp.npindep_test``, ``sp.npsym_test``, ``sp.silverman_test``,
    ``sp.npspec_test``, ``sp.npsig_test`` and ``sp.nphet_test``.

    Attributes
    ----------
    test, method : str
        What is tested and how.
    null_hypothesis, alternative : str
        The two hypotheses in words.
    statistic : float
        The (standardised, where a standard error exists) statistic; large
        values reject.
    pvalue : float
        Resampling p-value, or the asymptotic one with ``n_boot=0``.
    pvalue_asymptotic : float
        One-sided N(0, 1) p-value; missing where no normal limit is used.
    raw : float
        The statistic before standardisation.
    bandwidth : dict
        Bandwidth of each variable.
    n_obs, n_boot : int
        Sample size and number of resamples.
    critical_values : dict
        90%, 95% and 99% quantiles of the resampled statistic.
    boot_statistics : ndarray
        The resampled statistics.
    details : dict
        Further quantities of the particular test.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> r = sp.npsym_test(rng.exponential(size=100), n_boot=99, seed=1)
    >>> type(r).__name__
    'KernelTestResult'
    >>> r.reject(0.05)
    True
    """

    test: str
    method: str
    null_hypothesis: str
    alternative: str
    statistic: float
    pvalue: float
    pvalue_asymptotic: float
    raw: float
    bandwidth: Dict[str, float]
    n_obs: int
    n_boot: int
    critical_values: Dict[str, float] = field(default_factory=dict)
    boot_statistics: np.ndarray = field(default_factory=lambda: np.zeros(0))
    details: Dict[str, Any] = field(default_factory=dict)
    _keys: Tuple[str, ...] = ()

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def __post_init__(self) -> None:
        if self._keys:
            self.__dict__["_citation_keys"] = tuple(self._keys)
        b = np.asarray(self.boot_statistics, dtype=float)
        b = b[np.isfinite(b)]
        if b.size and not self.critical_values:
            q = np.quantile(b, [0.9, 0.95, 0.99])
            self.critical_values = {
                "90%": float(q[0]),
                "95%": float(q[1]),
                "99%": float(q[2]),
            }

    def reject(self, alpha: float = 0.05) -> bool:
        """Whether the null hypothesis is rejected at level ``alpha``."""
        return bool(self.pvalue <= alpha)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One-row table of the test.

        The table has no intervals, so ``conf_level`` changes nothing.
        """
        return pd.DataFrame(
            {
                "test": [self.test],
                "method": [self.method],
                "statistic": [self.statistic],
                "p_value": [self.pvalue],
                "p_value_asymptotic": [self.pvalue_asymptotic],
                "n_obs": [self.n_obs],
                "n_boot": [self.n_boot],
            }
        )

    def summary(self) -> str:
        """Formatted report."""
        lines = [
            self.test,
            "=" * 66,
            f"  Method               : {self.method}",
            f"  Null hypothesis      : {self.null_hypothesis}",
            f"  Alternative          : {self.alternative}",
            f"  Observations         : {self.n_obs}",
        ]
        if self.bandwidth:
            txt = ", ".join(f"{k} = {v:.5g}" for k, v in self.bandwidth.items())
            lines.append(f"  Bandwidth            : {txt}")
        lines.append(f"  Statistic            : {self.statistic:.5f}")
        if self.n_boot:
            lines.append(
                f"  p-value (resampled)  : {self.pvalue:.4f}  "
                f"({self.n_boot} resamples)"
            )
            cv = ", ".join(f"{k} {v:.4f}" for k, v in self.critical_values.items())
            lines.append(f"  Critical values      : {cv}")
        if np.isfinite(self.pvalue_asymptotic):
            lines.append(f"  p-value (asymptotic) : {self.pvalue_asymptotic:.4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


@dataclass
class RefitSpec:
    """What a specification test needs of an estimated model: the outcome,
    the fitted values, a function that re-estimates the model on other
    outcomes (``(n, B)`` in and out, bandwidths held fixed) and the
    regressors."""

    y: np.ndarray
    fitted: np.ndarray
    refit: Callable[[np.ndarray], np.ndarray]
    frame: pd.DataFrame
    names: List[str]
    rows: np.ndarray
    label: str = "model"
