"""
Bridge dispatcher and result class.

A bridging theorem identifies the same causal estimand via two paths
that rest on different identifying assumptions. The empirical signature
of agreement is that path A and path B should give numerically close
point estimates. Disagreement is a red flag: at least one of the two
identifying assumptions fails.

This module ships a unified ``sp.bridge(kind=..., ...)`` dispatcher
that runs both paths, performs an agreement test on the difference,
and reports a combined number (a precision-weighted average of the two
paths when they agree; path A and a warning otherwise). ``alpha`` is the
level of that test and of the intervals.

A path that cannot be computed stops the call with an error (``cb_ipw``
warns and reports the other path with ``NaN`` for the comparison). No path
is ever filled with the number of the other one.

The paths are short linear versions written for the comparison. They are
not the estimators of the papers each bridge cites. The combined number
is stored as ``estimate_dr``, but averaging two estimators does not make
the result doubly robust: if one path is biased, the average carries that
bias in proportion to the weight of the path.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient

# Registered bridge implementations. New bridges register themselves at
# import time by inserting (kind, callable) into _BRIDGES.
_BRIDGES: Dict[str, Callable[..., "BridgeResult"]] = {}


def _register(
    kind: str,
) -> Callable[[Callable[..., "BridgeResult"]], Callable[..., "BridgeResult"]]:
    """Decorator: register a bridge implementation under ``kind``."""

    def deco(
        fn: Callable[..., "BridgeResult"],
    ) -> Callable[..., "BridgeResult"]:
        _BRIDGES[kind] = fn
        return fn

    return deco


@dataclass
class BridgeResult(ResultProtocolMixin):
    """
    Result of a bridging-theorem comparison.

    Attributes
    ----------
    kind : str
        Which bridge was applied (``did_sc`` / ``ewm_cate`` / ...).
    path_a_name, path_b_name : str
        Human-readable names of the two estimation paths.
    estimate_a, estimate_b : float
        Point estimates from each path.
    se_a, se_b : float
        Standard errors from each path.
    diff, diff_se, diff_p : float
        Difference, its SE (computed as if the paths were independent,
        which overstates it when they are positively correlated, the
        usual case on shared data), and the two-sided p-value for
        H0: paths agree.
    estimate_dr : float
        Combined estimate: the precision-weighted average when
        ``diff_p > alpha``, ``estimate_a`` with a warning otherwise. The
        name is historical. The average has no double-robustness
        property.
    se_dr : float
        SE of ``estimate_dr``, again as if the paths were independent.
        For the average that understates it when the paths are
        positively correlated.
    n_obs : int
    detail : dict
        Extra path-specific metadata. For ``dr_calib``, ``surrogate_pci``
        and ``ewm_cate`` it counts the bootstrap draws each path lost
        (``n_boot_<path>_failed``) and lists the distinct reasons
        (``boot_errors``). For ``did_sc`` it has the number of placebo
        units behind each standard error.
    reference : str
    alpha : float
        Level of the agreement test and of ``ci_a``, ``ci_b``, ``ci_diff``
        and ``ci_dr``, which are normal intervals at ``1 - alpha``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> units = [f"u{i}" for i in range(6)] + ["CA"]
    >>> rows = []
    >>> for u in units:
    ...     base = rng.normal(10, 1)
    ...     for yr in range(1985, 1995):
    ...         eff = 2.0 if (u == "CA" and yr >= 1990) else 0.0
    ...         rows.append({"state": u, "year": yr,
    ...                      "gdp": base + 0.1 * (yr - 1985) + eff
    ...                             + rng.normal(0, 0.2)})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.bridge(kind="did_sc", data=df, y="gdp", unit="state",
    ...                 time="year", treated_unit="CA", treatment_time=1990)
    >>> type(res).__name__
    'BridgeResult'
    >>> res.kind
    'did_sc'
    >>> bool(res.agreement)  # True when the two paths concur
    True
    """

    kind: str
    path_a_name: str
    path_b_name: str
    estimate_a: float
    estimate_b: float
    se_a: float
    se_b: float
    diff: float
    diff_se: float
    diff_p: float
    estimate_dr: float
    se_dr: float
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)
    reference: str = ""
    alpha: float = 0.05

    @property
    def agreement(self) -> bool:
        """True iff equality of the paths is not rejected at ``alpha``."""
        return bool(self.diff_p > self.alpha)

    def _interval(self, estimate: float, se: float) -> Tuple[float, float]:
        half = float(stats.norm.ppf(1 - self.alpha / 2)) * se
        return estimate - half, estimate + half

    @property
    def ci_a(self) -> Tuple[float, float]:
        """Interval of path A at level ``1 - alpha``."""
        return self._interval(self.estimate_a, self.se_a)

    @property
    def ci_b(self) -> Tuple[float, float]:
        """Interval of path B at level ``1 - alpha``."""
        return self._interval(self.estimate_b, self.se_b)

    @property
    def ci_diff(self) -> Tuple[float, float]:
        """Interval of the difference at level ``1 - alpha``."""
        return self._interval(self.diff, self.diff_se)

    @property
    def ci_dr(self) -> Tuple[float, float]:
        """Interval of the combined estimate at level ``1 - alpha``."""
        return self._interval(self.estimate_dr, self.se_dr)

    def summary(self) -> str:
        flag = "AGREE" if self.agreement else "DISAGREE"
        if not np.isfinite(self.diff_p):
            flag = "NOT TESTED"
        level = f"{100 * (1 - self.alpha):g}% CI"

        def ci(bounds: Tuple[float, float]) -> str:
            return f"{level} [{bounds[0]:+.4f}, {bounds[1]:+.4f}]"

        rows = [
            "=" * 72,
            f"Bridging theorem: {self.kind}",
            f"Reference: {self.reference}" if self.reference else "",
            "-" * 72,
            f"  Path A ({self.path_a_name}):"
            f" {self.estimate_a:+.4f}  (SE {self.se_a:.4f}, {ci(self.ci_a)})",
            f"  Path B ({self.path_b_name}):"
            f" {self.estimate_b:+.4f}  (SE {self.se_b:.4f}, {ci(self.ci_b)})",
            "-" * 72,
            f"  Δ = A − B = {self.diff:+.4f}"
            f"  (SE {self.diff_se:.4f}, p = {self.diff_p:.3f})",
            f"  Verdict at alpha = {self.alpha:g}: {flag}",
            f"  Combined: {self.estimate_dr:+.4f}"
            f"  (SE {self.se_dr:.4f}, {ci(self.ci_dr)})",
            f"  N = {self.n_obs}",
            "=" * 72,
        ]
        return "\n".join(r for r in rows if r)

    def __repr__(self) -> str:  # pragma: no cover - thin wrapper
        return self.summary()


def _agreement_test(
    est_a: float,
    se_a: float,
    est_b: float,
    se_b: float,
) -> Tuple[float, float, float]:
    """Wald test for H0: est_a == est_b, assuming independence.

    Returns (diff, diff_se, diff_p). Conservative when the two paths are
    positively correlated (covariance ignored, inflating the SE).
    """
    diff = float(est_a - est_b)
    diff_se = float(np.sqrt(max(se_a, 0.0) ** 2 + max(se_b, 0.0) ** 2))
    if diff_se <= 0:
        return diff, 0.0, 1.0
    z = diff / diff_se
    p = float(2 * stats.norm.sf(abs(z)))
    return diff, diff_se, p


def _dr_combine(
    est_a: float,
    se_a: float,
    est_b: float,
    se_b: float,
    diff_p: float,
    alpha: float,
) -> Tuple[float, float]:
    """Precision-weighted combined estimate.

    If paths agree (diff_p > alpha), return inverse-variance weighted
    average. Otherwise warn and return path A.
    """
    if diff_p <= alpha:
        warnings.warn(
            f"Bridge paths disagree (p = {diff_p:.3f} ≤ {alpha:g}). "
            f"Returning path A only; investigate which assumption "
            f"is failing.",
            RuntimeWarning,
            stacklevel=3,
        )
        return float(est_a), float(se_a)
    # keeps the weights finite; relative, so that they are free of units
    floor = 1e-12 * max(abs(est_a), abs(est_b), se_a, se_b) or 1.0
    var_a = max(se_a, floor) ** 2
    var_b = max(se_b, floor) ** 2
    w_a = 1.0 / var_a
    w_b = 1.0 / var_b
    est = (w_a * est_a + w_b * est_b) / (w_a + w_b)
    se = float(np.sqrt(1.0 / (w_a + w_b)))
    return float(est), se


def _bootstrap_paths(
    paths: Dict[str, Callable[[np.ndarray], float]],
    point: Sequence[float],
    *,
    n: int,
    n_boot: int,
    rng: np.random.Generator,
    label: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Row bootstrap of several paths on the same resamples.

    Every draw takes one index vector from ``rng`` and hands it to each
    path in turn. A path that raises ``ValueError`` / ``LinAlgError`` (one
    treatment arm missing from the resample, a singular fit) or returns a
    non-finite value loses that draw, which stays ``NaN`` in its array.
    Other exceptions propagate.

    Returns the arrays by path name and a dict for ``BridgeResult.detail``
    with ``n_boot``, ``n_boot_<path>_failed`` and ``boot_errors``. The
    warning about lost draws is left to
    :func:`statspai.core._bootstrap.bootstrap_se`, which every caller runs
    on the arrays.

    Raises
    ------
    DataInsufficient
        When fewer than half of the draws of a path succeed although the
        path has a point estimate (``point``). A standard error from the
        surviving minority describes the resamples that happened to work.
    """
    draws = {name: np.full(n_boot, np.nan) for name in paths}
    errors: Dict[str, int] = {}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        for name, fn in paths.items():
            try:
                value = float(fn(idx))
                reason = "" if np.isfinite(value) else "non-finite estimate"
            except (ValueError, np.linalg.LinAlgError) as exc:
                value, reason = float("nan"), f"{type(exc).__name__}: {exc}"
            if reason:
                key = f"{name}: {reason}"
                errors[key] = errors.get(key, 0) + 1
            else:
                draws[name][b] = value

    info: Dict[str, Any] = {"n_boot": int(n_boot), "boot_errors": errors}
    for (name, arr), est in zip(draws.items(), point):
        n_failed = int(n_boot - np.isfinite(arr).sum())
        info[f"n_boot_{name}_failed"] = n_failed
        if np.isfinite(est) and n_failed > 0 and 2 * n_failed > n_boot:
            raise DataInsufficient(
                f"{label}: {n_failed} of {n_boot} bootstrap draws failed for "
                f"the {name} path, so its standard error is not reported. "
                f"Reasons: {errors}.",
                recovery_hint=(
                    "Use more data, fewer covariates, or a sample in which "
                    "both treatment arms are larger."
                ),
                diagnostics={"path": name, **info},
            )
    return draws, info


def bridge(kind: str, **kwargs: Any) -> BridgeResult:
    """
    Run two estimators that target the same quantity and compare them.

    The two paths are simple linear versions written for the comparison.
    They are not the estimators of the papers each ``kind`` cites. Read the
    agreement test. The combined number (``estimate_dr``) is a
    precision-weighted average and is not doubly robust.

    Parameters
    ----------
    kind : {'did_sc', 'ewm_cate', 'cb_ipw', 'kink_rdd',
            'dr_calib', 'surrogate_pci'}
        Which bridge to run.
    **kwargs
        Bridge-specific keyword arguments. See the per-bridge
        implementations in :mod:`statspai.bridge` for details. Every bridge
        takes ``alpha`` (default 0.05), the level of the agreement test and
        of the intervals.

    Returns
    -------
    BridgeResult
        Two path estimates, the agreement test and their combination.

    Raises
    ------
    DataInsufficient
        For ``dr_calib``, ``surrogate_pci`` and ``ewm_cate``: more than
        half of the bootstrap draws of a path failed. With fewer failures
        the standard error uses the draws that succeeded, a
        ``RuntimeWarning`` gives the count, and ``detail`` keeps it. Also
        when a path cannot be computed on the sample (too few rows around
        the cutoff, too few control units, an arm with too few rows).

    Notes
    -----
    .. versionchanged:: 1.61.0
        ``alpha`` sets the level of the agreement test and the intervals; it
        had no effect. A failed path raises; ``did_sc``, ``surrogate_pci``
        and ``kink_rdd`` used to report the other path twice, so the paths
        agreed by construction. The difference-in-differences standard error
        of ``did_sc`` is a placebo standard error over the control units, and
        the slopes of ``kink_rdd`` have HC1 standard errors.

    Examples
    --------
    DID vs. Synthetic Control on a panel where one unit gets treated
    at time T:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> units = [f"u{i}" for i in range(6)] + ["CA"]
    >>> rows = []
    >>> for u in units:
    ...     base = rng.normal(10, 1)
    ...     for yr in range(1985, 1995):
    ...         eff = 2.0 if (u == "CA" and yr >= 1990) else 0.0
    ...         rows.append({"state": u, "year": yr,
    ...                      "gdp": base + 0.1 * (yr - 1985) + eff
    ...                             + rng.normal(0, 0.2)})
    >>> df = pd.DataFrame(rows)
    >>> result = sp.bridge(
    ...     kind="did_sc", data=df,
    ...     y="gdp", unit="state", time="year",
    ...     treated_unit="CA", treatment_time=1990,
    ... )
    >>> result.kind
    'did_sc'
    >>> bool(result.agreement)
    True
    """
    # Lazy import: each bridge module registers itself on import. These names
    # are bound only for the registration side effect (never referenced), so
    # F401 is suppressed on each line.
    from . import cb_ipw as _cb_ipw  # noqa: F401
    from . import did_sc as _did_sc  # noqa: F401
    from . import dr_calib as _dr_calib  # noqa: F401
    from . import ewm_cate as _ewm_cate  # noqa: F401
    from . import kink_rdd as _kink_rdd  # noqa: F401
    from . import surrogate_pci as _surrogate_pci  # noqa: F401

    if kind not in _BRIDGES:
        raise ValueError(
            f"Unknown bridge kind={kind!r}. Available: " f"{sorted(_BRIDGES.keys())}"
        )
    return _BRIDGES[kind](**kwargs)
