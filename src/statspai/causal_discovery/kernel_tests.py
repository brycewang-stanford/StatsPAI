"""Kernel tests of independence and conditional independence.

``hsic_test``
    Joint independence of two or more (groups of) variables, by the
    Hilbert-Schmidt independence criterion ([@gretton2007kernel],
    [@pfister2018kernel]).
``kci_test``
    ``x`` independent of ``y`` given ``z``, by the kernel conditional
    independence test ([@zhang2011kernel]); the test
    ``sp.pc_algorithm(ci_test="kci")`` and ``sp.fci(ci_test="kci")`` run.

Both were written from the articles. R ``dHSIC`` (GPL) was run as a black
box; the kernel widths of the conditional test are those of the authors'
code, as the MIT-licensed ``causal-learn`` documents them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _kernels as _k

__all__ = ["hsic_test", "kci_test", "IndependenceTestResult"]

Columns = Union[str, Sequence[str]]


@dataclass
class IndependenceTestResult(ResultProtocolMixin):
    """Outcome of :func:`hsic_test` or :func:`kci_test`.

    Attributes
    ----------
    method : str
        Name of the test and of its null distribution.
    null : str
        The hypothesis tested, e.g. ``"x _||_ y | z"``.
    statistic : float
    pvalue : float
    n_obs : int
        Complete rows used.
    bandwidths : dict
        Gaussian kernel widths by variable (HSIC only).
    model_info : dict
        Options of the run.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=150)
    >>> df = pd.DataFrame({"x": x, "y": x**2 + 0.3 * rng.normal(size=150)})
    >>> res = sp.hsic_test(df, "x", "y")
    >>> res.null
    'x _||_ y'
    >>> bool(res.pvalue < 0.001)
    True
    """

    method: str
    null: str
    statistic: float
    pvalue: float
    n_obs: int
    bandwidths: Dict[str, float] = field(default_factory=dict)
    model_info: Dict[str, Any] = field(default_factory=dict)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One-row table of the test."""
        return pd.DataFrame(
            [
                {
                    "null": self.null,
                    "statistic": self.statistic,
                    "pvalue": self.pvalue,
                    "n_obs": self.n_obs,
                    "method": self.method,
                }
            ]
        )

    def summary(self) -> str:
        """Printed form of the test."""
        return "\n".join(
            [
                self.method,
                "=" * 60,
                f"H0: {self.null}",
                f"statistic = {self.statistic:.6g}   "
                f"p-value = {self.pvalue:.4g}   n = {self.n_obs}",
            ]
        )

    def __str__(self) -> str:
        return self.summary()


def _as_group(spec: Any, name: str, function: str) -> List[str]:
    group = [spec] if isinstance(spec, str) else list(spec)
    if not group:
        raise MethodIncompatibility(
            f"{function}: {name}= is empty.",
            recovery_hint=f"Name at least one column in {name}=.",
        )
    return group


def _matrix(
    data: pd.DataFrame, groups: Dict[str, List[str]], function: str, n_min: int
) -> Tuple[pd.DataFrame, List[str]]:
    """Complete numeric rows of the columns named, with the usual refusals."""
    columns = [c for g in groups.values() for c in g]
    check_columns(data, groups, function=f"sp.{function}")
    twice = sorted({c for c in columns if columns.count(c) > 1})
    if twice:
        raise MethodIncompatibility(
            f"{function}: column(s) {twice} appear in two of the groups.",
            recovery_hint="Give each column one role.",
            diagnostics={"repeated_columns": twice},
        )
    frame = data[columns]
    text = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        raise MethodIncompatibility(
            f"{function}: the Gaussian kernel needs numeric columns; {text} are not.",
            recovery_hint=(
                "Recode them as numbers, or test categorical columns with "
                "sp.pc_algorithm(ci_test='chi-square')."
            ),
            diagnostics={"non_numeric_columns": text},
        )
    require_finite(frame, columns, function=f"sp.{function}")
    frame = frame.dropna().astype(float)
    if len(frame) < n_min:
        raise DataInsufficient(
            f"{function}: {len(frame)} complete rows; at least {n_min} needed.",
            recovery_hint="Use more rows, or columns with fewer missing values.",
            diagnostics={"n_rows": int(len(frame))},
        )
    flat = [c for c in columns if np.ptp(frame[c].to_numpy()) == 0]
    if flat:
        raise DataInsufficient(
            f"{function}: column(s) {flat} are constant.",
            recovery_hint="Drop the constant column(s).",
            diagnostics={"constant_columns": flat},
        )
    return frame, columns


def _label(group: Sequence[str]) -> str:
    return group[0] if len(group) == 1 else "(" + ", ".join(group) + ")"


def hsic_test(
    data: pd.DataFrame,
    x: Columns,
    y: Columns,
    *more: Columns,
    method: Literal["gamma", "permutation", "spectral"] = "gamma",
    bandwidth: Union[str, float] = "median",
    n_perm: int = 1000,
    seed: Optional[int] = 0,
) -> IndependenceTestResult:
    """
    HSIC test of independence, for any form of dependence.

    The statistic is ``n`` times the Hilbert-Schmidt independence criterion
    with Gaussian kernels, zero in the population exactly when the
    variables are independent. Correlation tests see only linear
    dependence; this one sees ``y = x**2``, or a spread that changes with
    ``x``. With more than two variables the null is joint independence
    (the dHSIC of Pfister et al. 2018).

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
    x, y : str or list of str
        The two variables. A list is one multivariate variable.
    *more : str or list of str
        Further variables for a test of joint independence.
    method : {'gamma', 'permutation', 'spectral'}, default 'gamma'
        Null distribution. ``'gamma'`` matches two moments and is instant
        but approximate (anti-conservative in the far tail and with many
        variables). ``'permutation'`` shuffles the variables and has exact
        level. ``'spectral'`` simulates the weighted chi-square limit from
        the kernel eigenvalues, for two variables.
    bandwidth : 'median' or float, default 'median'
        Width ``h`` of the kernel ``exp(-d**2 / (2 h**2))``, in the units
        of the data. ``'median'`` is ``sqrt(m / 2)`` with ``m`` the median
        squared distance.
    n_perm : int, default 1000
        Permutations, or draws of the simulated limit.
    seed : int or None, default 0
        Seed of the permutations or draws.

    Returns
    -------
    IndependenceTestResult
        ``statistic``, ``pvalue``, ``bandwidths``.

    Notes
    -----
    Statistic, bandwidths and the gamma p-value equal those of R
    ``dHSIC::dhsic.test(method = "gamma")`` up to 1,000 rows; above that
    ``dHSIC`` takes the median distance from part of the rows and this
    function from all of them.

    Testing the residuals of a fitted regression against its regressor
    with the same rows makes the p-value approximate: the residuals are
    estimated. :func:`anm` does this on purpose and offers a split sample.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(size=200)
    >>> df = pd.DataFrame({"x": x, "y": x**2 + rng.normal(size=200)})
    >>> bool(abs(df.corr().iloc[0, 1]) < 0.15)
    True
    >>> bool(sp.hsic_test(df, "x", "y").pvalue < 0.001)
    True

    References
    ----------
    [@gretton2007kernel], [@pfister2018kernel]
    """
    if method not in ("gamma", "permutation", "spectral"):
        raise MethodIncompatibility(
            f"hsic_test: method={method!r} is not one of 'gamma', "
            "'permutation', 'spectral'.",
            recovery_hint="Use method='gamma' or method='permutation'.",
        )
    if bandwidth != "median" and not (
        isinstance(bandwidth, (int, float)) and bandwidth > 0
    ):
        raise MethodIncompatibility(
            f"hsic_test: bandwidth={bandwidth!r} must be 'median' or a "
            "positive number.",
            recovery_hint="Use bandwidth='median'.",
        )
    specs = [x, y, *more]
    names = ["x", "y"] + [f"more[{i}]" for i in range(len(more))]
    groups = {n: _as_group(s, n, "hsic_test") for n, s in zip(names, specs)}
    if method == "spectral" and len(groups) > 2:
        raise MethodIncompatibility(
            "hsic_test: method='spectral' is for two variables.",
            recovery_hint="Use method='permutation' for joint independence.",
        )
    frame, _ = _matrix(data, groups, "hsic_test", 4 * len(groups))
    n = len(frame)
    kernels = []
    widths: Dict[str, float] = {}
    for g in groups.values():
        D2 = _k.squared_distances(frame[g].to_numpy())
        h = _k.median_bandwidth(D2) if bandwidth == "median" else float(bandwidth)
        widths[_label(g)] = h
        kernels.append(np.exp(-D2 / (2.0 * h**2)))
    stat = n * _k.hsic_statistic(kernels)
    rng = np.random.default_rng(seed)
    if method == "gamma":
        pvalue = _k.gamma_pvalue(stat, *_k.hsic_gamma_moments(kernels))
    elif method == "spectral":
        ex, ey = (_k._eigenvalues(_k.center(K)) for K in kernels)
        weights = np.outer(ex, ey).ravel() / n**2
        pvalue = _k._mixture_pvalue(stat, weights, int(n_perm), rng)
    else:
        pvalue = _permutation_pvalue(kernels, stat, int(n_perm), rng)
    return IndependenceTestResult(
        method=f"HSIC independence test ({method} null)",
        null=" _||_ ".join(_label(g) for g in groups.values()),
        statistic=float(stat),
        pvalue=float(pvalue),
        n_obs=n,
        bandwidths=widths,
        model_info={
            "method": method,
            "bandwidth": bandwidth,
            "n_perm": None if method == "gamma" else int(n_perm),
            "seed": seed,
            "n_dropped": int(len(data) - n),
        },
    )


def _permutation_pvalue(
    kernels: List[np.ndarray], stat: float, n_perm: int, rng: np.random.Generator
) -> float:
    """Permutation p-value: every variable but the first is shuffled."""
    n = kernels[0].shape[0]
    at_least = 0
    floor = stat - 1e-12 * max(1.0, abs(stat))
    if len(kernels) == 2:
        # Only the joint term moves when one variable is shuffled.
        Kx, Ky = (_k.center(K) for K in kernels)
        for _ in range(n_perm):
            p = rng.permutation(n)
            at_least += float(np.sum(Kx * Ky[np.ix_(p, p)])) / n >= floor
    else:
        for _ in range(n_perm):
            shuffled = [kernels[0]]
            for K in kernels[1:]:
                p = rng.permutation(n)
                shuffled.append(K[np.ix_(p, p)])
            at_least += n * _k.hsic_statistic(shuffled) >= floor
    return float((1 + at_least) / (n_perm + 1))


def kci_test(
    data: pd.DataFrame,
    x: Columns,
    y: Columns,
    z: Optional[Columns] = None,
    *,
    method: Literal["gamma", "spectral"] = "gamma",
    width: Union[str, float] = "empirical",
    n_null: int = 5000,
    seed: Optional[int] = 0,
) -> IndependenceTestResult:
    """
    Kernel test of conditional independence (KCI).

    Tests ``x`` independent of ``y`` given ``z`` without assuming linear
    relations or Gaussian noise, where the partial correlation behind
    ``ci_test="fisherz"`` can both miss a nonlinear dependence and keep one
    that conditioning on ``z`` removes.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
    x, y : str or list of str
        The two variables tested. A list is one multivariate variable.
    z : str or list of str, optional
        Conditioning variables. Without them the test is of marginal
        independence.
    method : {'gamma', 'spectral'}, default 'gamma'
        Null distribution: a gamma law with the first two moments, or
        ``n_null`` draws of the weighted chi-square limit (what the paper
        calls the spectral or bootstrap approach).
    width : {'empirical', 'median'} or float, default 'empirical'
        Width of the Gaussian kernels on standardised data.
        ``'empirical'`` is the authors' rule by sample size (1.2, 0.7, 0.4
        for n below 200, below 1200, above, times the root of the number
        of conditioning variables; 0.8, 0.5, 0.3 without conditioning).
    n_null : int, default 5000
        Draws under ``method='spectral'``.
    seed : int or None, default 0
        Seed of those draws.

    Returns
    -------
    IndependenceTestResult
        ``statistic`` is the trace of the product of the two residual
        kernel matrices; the paper divides it by ``n``.

    Notes
    -----
    Equal to ``causal-learn``'s ``KCI_CInd`` / ``KCI_UInd`` under the same
    width rule, except that ``causal-learn`` drops the kernel eigenvalues
    below 1e-5 of the largest before it forms the null moments, which moves
    its p-value by about 1e-5 of itself.

    Time grows with the cube of ``n`` (0.1 s at 1,000 rows). The power of
    the test falls quickly with the number of conditioning variables, and
    its level is approximate: with strong dependence on several ``z`` the
    ridge regression leaves some of it in the residuals and the test
    rejects too often.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.uniform(-2, 2, size=300)
    >>> df = pd.DataFrame({"z": z,
    ...                    "x": np.cos(2 * z) + 0.3 * rng.normal(size=300),
    ...                    "y": z**2 + 0.3 * rng.normal(size=300)})
    >>> bool(sp.kci_test(df, "x", "y").pvalue < 0.001)
    True
    >>> bool(sp.kci_test(df, "x", "y", "z").pvalue > 0.05)
    True

    References
    ----------
    [@zhang2011kernel]
    """
    options = _k.check_kci_options(
        {"width": width, "method": method, "n_null": n_null, "seed": seed}, "kci_test"
    )
    groups = {"x": _as_group(x, "x", "kci_test"), "y": _as_group(y, "y", "kci_test")}
    if z is not None and (isinstance(z, str) or len(list(z))):
        groups["z"] = _as_group(z, "z", "kci_test")
    frame, columns = _matrix(data, groups, "kci_test", 10)
    place = {c: i for i, c in enumerate(columns)}
    index = {k: [place[c] for c in g] for k, g in groups.items()}
    engine = _k.KernelCITest(frame.to_numpy(), **options)  # type: ignore[arg-type]
    stat, pvalue = engine.test(index["x"], index["y"], index.get("z", []))
    null = f"{_label(groups['x'])} _||_ {_label(groups['y'])}"
    if "z" in groups:
        null += " | " + ", ".join(groups["z"])
    return IndependenceTestResult(
        method=f"Kernel conditional independence test ({method} null)",
        null=null,
        statistic=stat,
        pvalue=pvalue,
        n_obs=len(frame),
        model_info={**options, "n_dropped": int(len(data) - len(frame))},
    )
