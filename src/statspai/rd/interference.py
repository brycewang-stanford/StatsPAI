"""
Regression discontinuity with spillovers between connected units.

Standard RDD assumes SUTVA. When units are connected through a network,
the treatment of unit i can affect the outcome of unit j. This module has
two modes.

* **Network mode** (``neighbors=`` given): the distance-based local
  polynomial estimator of Dal Torrione, Arduini and Forastiere (2024,
  arXiv 2410.02727). An exposure mapping turns the neighbours' treatments
  into a neighbourhood treatment, each contrast of two effective treatments
  ``(own, neighbourhood)`` has a boundary in the space of the unit's own and
  its neighbours' running variables, the signed distance to that boundary
  is the running variable, and the variance adds the score products of
  units linked in a dependency graph. Ported from the authors' R package
  ``rddinterf`` 0.1.0 (MIT) and checked against it (see the docstring).
* **Reduced form** (only ``neighbour_running=`` given): two separate
  one-dimensional sharp local-linear fits, at the cutoff of the own score and
  at the cutoff of a neighbour-score column the caller supplies. This is not
  the paper's estimator.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats as _stats

from .._input_validation import require_choice
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _interference_lp as _lp
from . import _interference_network as _net
from ._core import _kernel_fn, _kernel_wls_hc1

_REDUCED_FORM = "two_local_linear"
_NETWORK = "network_boundary"


@dataclass
class RDInterferenceResult(ResultProtocolMixin):
    """Result of :func:`rd_interference`.

    ``method`` says which estimator produced it.

    * ``'network_boundary'`` (``neighbors=`` given): ``estimates`` is a table
      with one row per estimand, ``ov_direct`` (discontinuity in the own
      score), ``ov_indirect`` (discontinuity in the neighbour score closest to
      the cutoff) and one row per contrast, with the estimate, standard error,
      confidence interval, p-value, effective sample sizes, bandwidths and
      boundary codimension. ``direct_effect`` / ``spillover_effect`` repeat
      the ``ov_direct`` / ``ov_indirect`` rows.
    * ``'two_local_linear'`` (only ``neighbour_running=``): ``direct_effect``
      is the jump at the cutoff of the own score and ``spillover_effect`` the
      jump at the cutoff of the neighbour score, each from its own
      local-linear fit with an HC1 standard error; ``estimates`` is ``None``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> r = rng.uniform(-1, 1, size=n)
    >>> rn = rng.uniform(-1, 1, size=n)
    >>> y = (0.5 * (r >= 0) + 0.3 * (rn >= 0)
    ...      + 0.2 * r + 0.1 * rn + rng.normal(scale=0.3, size=n))
    >>> df = pd.DataFrame({"y": y, "run": r, "nbr_run": rn})
    >>> res = sp.rd_interference(df, y="y", running="run",
    ...                          neighbour_running="nbr_run")
    >>> isinstance(res, sp.RDInterferenceResult)
    True
    >>> isinstance(res.summary(), str)
    True
    """

    direct_effect: float
    direct_se: float
    spillover_effect: float
    spillover_se: float
    n_obs: int
    bandwidth: float
    method: str = _REDUCED_FORM
    estimates: Optional[pd.DataFrame] = None
    exposure: Optional[str] = None
    estimator: Optional[str] = None
    p: Optional[int] = None
    q: Optional[int] = None
    cutoff: float = 0.0
    alpha: float = 0.05
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        keys = (
            ("daltorrione2024regression",)
            if self.method == _NETWORK
            else ("imbens2008regression",)
        )
        object.__setattr__(self, "_citation_keys", keys)

    def summary(self) -> str:
        if self.method == _NETWORK and self.estimates is not None:
            return self._network_summary()
        z_crit = float(_stats.norm.ppf(1 - self.alpha / 2))
        level = int(round(100 * (1 - self.alpha)))
        return (
            "Own and neighbour-score discontinuities (two local-linear fits)\n"
            + "=" * 64
            + "\n"
            "  Reduced form: not the network boundary estimator of Dal Torrione,\n"
            "  Arduini and Forastiere (2024); pass neighbors= for that.\n"
            f"  N = {self.n_obs},  h = {self.bandwidth:.4f}\n"
            f"  Direct    : {self.direct_effect:+.4f} (SE {self.direct_se:.4f})\n"
            f"             {level}% CI "
            f"[{self.direct_effect - z_crit * self.direct_se:+.4f}, "
            f"{self.direct_effect + z_crit * self.direct_se:+.4f}]\n"
            f"  Spillover : {self.spillover_effect:+.4f} (SE {self.spillover_se:.4f})\n"
            f"             {level}% CI "
            f"[{self.spillover_effect - z_crit * self.spillover_se:+.4f}, "
            f"{self.spillover_effect + z_crit * self.spillover_se:+.4f}]\n"
        )

    def _network_summary(self) -> str:
        est = self.estimates
        assert est is not None
        label = {
            "conventional": "Conventional local polynomial",
            "robust": "Robust bias-corrected local polynomial",
        }.get(str(self.estimator), str(self.estimator))
        level = int(round(100 * (1 - self.alpha)))
        lines = [
            "Regression discontinuity under interference "
            "(Dal Torrione, Arduini and Forastiere 2024)",
            "=" * 72,
            f"  Estimator: {label}",
            f"  Exposure mapping: {self.exposure}",
            f"  Cutoff: {self.cutoff:g},  p = {self.p}, q = {self.q},  "
            f"N = {self.n_obs}",
            "",
            f"  {'':<14}{'Estimate':>10}{'S.E.':>9}  {level}% CI{'':<12}"
            f"{'p':>7}{'N.l':>6}{'N.r':>6}{'h':>8}",
        ]
        for name, row in est.iterrows():
            if not np.isfinite(row["estimate"]):
                lines.append(f"  {str(name):<14}{'not estimable':>19}")
                continue
            lines.append(
                f"  {str(name):<14}{row['estimate']:>10.4f}{row['se']:>9.4f}  "
                f"[{row['ci_lower']:+.3f}, {row['ci_upper']:+.3f}]"
                f"{row['pvalue']:>7.3f}{int(row['n_left']):>6d}"
                f"{int(row['n_right']):>6d}{row['h']:>8.4f}"
            )
        lines.append(
            "  ov_direct: own score; ov_indirect: neighbour score closest to "
            "the cutoff."
        )
        return "\n".join(lines) + "\n"


def rd_interference(
    data: pd.DataFrame,
    y: str,
    running: str,
    neighbour_running: Optional[str] = None,
    cutoff: float = 0.0,
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
    neighbors: Optional[Any] = None,
    exposure: Optional[
        Literal["one.treated", "sum.treated", "frac.treated", "majority"]
    ] = None,
    contrasts: Optional[Mapping[str, Sequence[Sequence[float]]]] = None,
    dependency: Optional[Any] = None,
    estimator: Literal["conventional", "robust"] = "conventional",
    p: int = 1,
    q: Optional[int] = None,
    h: Optional[Union[float, Mapping[str, float]]] = None,
    b: Optional[Union[float, Mapping[str, float]]] = None,
    subset: Optional[Union[str, Sequence[bool]]] = None,
    overall_direct: bool = True,
    overall_indirect: bool = True,
    bc_covariance: Literal["exact", "rddinterf"] = "exact",
) -> RDInterferenceResult:
    """
    RD effects when outcomes depend on the treatments of connected units.

    **With** ``neighbors=`` this is the distance-based local polynomial
    estimator of Dal Torrione, Arduini and Forastiere (2024), as in their R
    package ``rddinterf`` 0.1.0. Each unit is treated when its own
    ``running >= cutoff``; an ``exposure`` mapping turns the neighbours'
    treatments into a neighbourhood treatment ``g``, so every unit has an
    effective treatment ``(d, g)``. A contrast ``[[d, g], [d', g']]``
    compares the units in the two effective treatments: its running variable
    is each unit's Euclidean distance to the boundary between the two
    regions, in the space of its own and its neighbours' scores, positive for
    ``(d, g)`` and negative for ``(d', g')``. The effect is the sharp local
    polynomial discontinuity at zero distance, and its variance adds the
    score products of every pair of units linked in the dependency graph
    (network-robust). Also reported: ``ov_direct``, the discontinuity in the
    own score over all units, and ``ov_indirect``, the discontinuity in the
    neighbour score closest to the cutoff. Bandwidths are selected per
    estimand by the authors' selector, whose rate depends on the boundary
    codimension, unless ``h`` / ``b`` are given.

    **Without** ``neighbors=`` the function is a reduced form, not the
    paper's estimator: two separate kernel-weighted regressions of ``y`` on
    (1, score, treated, treated x score), one at the cutoff of ``running``
    (direct) and one at the cutoff of the precomputed ``neighbour_running``
    column (spillover); neither conditions on the other score.

    .. versionchanged:: 1.62.0
       ``neighbors=`` and the options after it implement the paper's
       estimator. Calls without ``neighbors=`` are unchanged.

    .. versionchanged:: 1.61.0
       Reduced-form standard errors are the HC1 sandwich of the
       kernel-weighted fit (R ``sandwich::vcovHC(type = "HC1")`` on
       ``lm(weights =)``, Stata ``regress [aw], vce(robust)``).

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit. In network mode the rows are the units that
        ``neighbors`` and ``dependency`` index by position.
    y : str
        Outcome. In network mode missing outcomes drop out of each fit.
    running : str
        Own running variable. Must be finite in network mode.
    neighbour_running : str, optional
        Reduced form only: a precomputed neighbour-score column (e.g. the
        average neighbour running variable). Required when ``neighbors`` is
        not given.
    cutoff : float, default 0.0
        Treatment is ``running >= cutoff``.
    bandwidth : float, optional
        Reduced form: the bandwidth of both fits, default the IQR of the own
        running variable. Network mode: a synonym for ``h``.
    kernel : str, default 'triangular'
        Reduced-form kernel. The network estimator is defined with the
        triangular kernel only.
    alpha : float, default 0.05
        Confidence intervals use ``norm.ppf(1 - alpha / 2)``. rddinterf
        prints 95% intervals with the literal 1.96.
    neighbors : list of lists of int, or n x n matrix, optional
        The network. Either one list per row of ``data`` with the 0-based row
        positions of that unit's neighbours (the interference set), or an
        adjacency matrix (numpy, scipy sparse or DataFrame) whose nonzero
        off-diagonal entries in row ``i`` are unit ``i``'s neighbours. Giving
        it selects the network estimator.
    exposure : {'one.treated', 'sum.treated', 'frac.treated', 'majority'}, optional
        Exposure mapping (rddinterf spelling), required with ``contrasts``:
        at least one neighbour treated, the number treated, the fraction
        treated, at least half treated.
    contrasts : dict, optional
        ``{name: [[d, g], [d', g']]}``: effective treatments to compare, the
        first placed right of the distance cutoff. E.g. under
        ``'one.treated'``, ``{'direct': [[1, 0], [0, 0]], 'spillover':
        [[0, 1], [0, 0]]}``. Without it only the two overall effects are
        estimated.
    dependency : n x n matrix, optional
        Binary dependency graph ``W`` for the variance (numpy, scipy sparse
        or DataFrame, rows ordered like ``data``). Default
        ``1{I + A + A' > 0}`` from ``neighbors``: each unit depends on
        itself and on every unit linked to it in either direction. A zero
        diagonal drops a unit's own score from the variance and is warned.
    estimator : {'conventional', 'robust'}, default 'conventional'
        ``'robust'`` subtracts the bias estimated with a ``q``-th order fit on
        bandwidth ``b`` and uses the matching variance (rddinterf default
        ``'conventional'``).
    p : int, default 1
        Order of the local polynomial.
    q : int, optional
        Order of the bias-correction fit, at least ``p + 1``; default
        ``p + 1``.
    h : float or dict, optional
        Estimation bandwidth, one number for every estimand or
        ``{estimand name: number}``; estimands not named get the automatic
        one.
    b : float or dict, optional
        Bias-correction bandwidth, same forms as ``h``.
    subset : str or array of bool, optional
        Network mode: a boolean column or mask; only these units enter the
        fits (their neighbours' scores still define distances).
    overall_direct : bool, default True
        Estimate ``ov_direct``.
    overall_indirect : bool, default True
        Estimate ``ov_indirect``.
    bc_covariance : {'exact', 'rddinterf'}, default 'exact'
        Robust estimator only: the covariance across the cutoff. ``'exact'``
        pairs the covariance of the right intercept with the left bias term
        with the left bias constant (and vice versa), so the variance equals
        the network quadratic form of the estimator's own linear weights.
        ``'rddinterf'`` reproduces rddinterf 0.1.0, which multiplies those two
        terms by the other side's constant. They agree whenever no dependency
        link crosses the cutoff (e.g. an identity ``W``).

    Returns
    -------
    RDInterferenceResult
        ``method='network_boundary'`` with ``estimates`` (one row per
        estimand) in network mode; ``method='two_local_linear'`` otherwise.

    Notes
    -----
    Network-mode checks against R ``rddinterf`` 0.1.0 on the same bytes
    (``tests/reference_parity/test_rd_interference_rddinterf_parity.py``):
    estimates, standard errors, intervals (at 1.96), boundary means,
    effective sample sizes and automatic bandwidths, for the four exposure
    mappings, both estimators, ``p = 2``, manual and per-estimand
    bandwidths, a nonzero cutoff and a subset, agree to 1e-9 relative;
    robust standard errors under ``bc_covariance='rddinterf'``.

    Where rddinterf stops with an error (a unit in a contrast that has no
    neighbours, or whose neighbourhood size makes a fraction impossible, has
    no distance to the boundary) these units are dropped from that contrast
    and a warning gives the count (``diagnostics['undefined_distance']``).
    When a contrast pools neighbourhood sizes whose boundaries have different
    codimensions, the pooled estimator converges to an effect over the
    minimum-codimension strata; it is warned, as in rddinterf. Estimands that
    cannot be fitted (too few units on a side, singular moments, bandwidth
    selection failure without a manual ``h``) are NaN rows with a warning.

    References
    ----------
    daltorrione2024regression; imbens2008regression (reduced form).

    Examples
    --------
    Reduced form with a precomputed neighbour score:

    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> r = rng.uniform(-1, 1, size=n)    # own running variable
    >>> rn = rng.uniform(-1, 1, size=n)   # avg neighbour running variable
    >>> y = (0.5 * (r >= 0) + 0.3 * (rn >= 0)
    ...      + 0.2 * r + 0.1 * rn + rng.normal(scale=0.3, size=n))
    >>> df = pd.DataFrame({"y": y, "run": r, "nbr_run": rn})
    >>> res = sp.rd_interference(df, y="y", running="run",
    ...                          neighbour_running="nbr_run")
    >>> res.method
    'two_local_linear'

    The network estimator on a ring:

    >>> nbrs = [[(i - 1) % n, (i + 1) % n] for i in range(n)]
    >>> d = (r >= 0).astype(float)
    >>> g = np.array([max(d[j] for j in nb) for nb in nbrs])
    >>> df["y2"] = 1 + d + 0.3 * g + 0.5 * r + rng.normal(scale=0.2, size=n)
    >>> fit = sp.rd_interference(
    ...     df, y="y2", running="run", neighbors=nbrs, exposure="one.treated",
    ...     contrasts={"direct": [[1, 0], [0, 0]],
    ...                "spillover": [[0, 1], [0, 0]]})
    >>> list(fit.estimates.index)
    ['ov_direct', 'ov_indirect', 'direct', 'spillover']
    """
    if exposure is not None:
        require_choice(
            exposure,
            ("one.treated", "sum.treated", "frac.treated", "majority"),
            argument="exposure",
            function="rd_interference",
        )
    require_choice(
        estimator,
        ("conventional", "robust"),
        argument="estimator",
        function="rd_interference",
    )
    require_choice(
        bc_covariance,
        ("exact", "rddinterf"),
        argument="bc_covariance",
        function="rd_interference",
    )
    if neighbors is not None:
        return _network_fit(
            data,
            y=y,
            running=running,
            cutoff=cutoff,
            alpha=alpha,
            kernel=kernel,
            neighbors=neighbors,
            exposure=exposure,
            contrasts=contrasts,
            dependency=dependency,
            estimator=estimator,
            p=p,
            q=q,
            h=h if h is not None else bandwidth,
            b=b,
            subset=subset,
            overall_direct=overall_direct,
            overall_indirect=overall_indirect,
            bc_covariance=bc_covariance,
        )
    if neighbour_running is None:
        raise MethodIncompatibility(
            "rd_interference needs either neighbors= (the network estimator "
            "of Dal Torrione, Arduini and Forastiere) or neighbour_running= "
            "(a precomputed neighbour score for the two-fit reduced form)",
            recovery_hint="Pass neighbors= (one list of neighbour row positions per row) for the network estimator, or neighbour_running= for the reduced form.",
        )
    idle = {
        "exposure": exposure is not None,
        "contrasts": contrasts is not None,
        "dependency": dependency is not None,
        "estimator": estimator != "conventional",
        "p": p != 1,
        "q": q is not None,
        "h": h is not None,
        "b": b is not None,
        "subset": subset is not None,
        "overall_direct": not overall_direct,
        "overall_indirect": not overall_indirect,
        "bc_covariance": bc_covariance != "exact",
    }
    given = sorted(name for name, used in idle.items() if used)
    if given:
        raise MethodIncompatibility(
            f"rd_interference: {', '.join(given)} belong(s) to the network "
            "estimator and would be ignored without neighbors=.",
            recovery_hint="Pass neighbors= for the network estimator. The "
            "reduced form (neighbour_running=) is two local linear fits; its "
            "options are bandwidth=, kernel=, cutoff= and alpha=.",
            diagnostics={"options": given},
        )
    # Reduced form: two one-dimensional local-linear fits.
    df = data[[y, running, neighbour_running]].dropna().reset_index(drop=True)
    R = df[running].to_numpy(float) - cutoff
    Rn = df[neighbour_running].to_numpy(float) - cutoff
    Y = df[y].to_numpy(float)
    if bandwidth is None:
        bandwidth = float(np.subtract(*np.percentile(R, [75, 25])))
    h_rf = float(bandwidth)

    def jump(score: np.ndarray) -> tuple:
        treat = (score >= 0).astype(int)
        w = _kernel_fn(score / h_rf, kernel)
        m = w > 0
        X = np.column_stack([np.ones(m.sum()), score[m], treat[m], score[m] * treat[m]])
        try:
            beta, cov = _kernel_wls_hc1(X, Y[m], w[m])
            return float(beta[2]), float(np.sqrt(max(cov[2, 2], 0.0)))
        except np.linalg.LinAlgError:  # pragma: no cover
            return float("nan"), float("nan")  # pragma: no cover

    direct, se_direct = jump(R)
    spillover, se_spillover = jump(Rn)
    return RDInterferenceResult(
        direct_effect=direct,
        direct_se=se_direct,
        spillover_effect=spillover,
        spillover_se=se_spillover,
        n_obs=len(df),
        bandwidth=h_rf,
        method=_REDUCED_FORM,
        cutoff=float(cutoff),
        alpha=float(alpha),
    )


# --------------------------------------------------------------------------- #
#  Network boundary estimator
# --------------------------------------------------------------------------- #

_COLUMNS = [
    "estimate",
    "se",
    "ci_lower",
    "ci_upper",
    "pvalue",
    "n_left",
    "n_right",
    "h",
    "b",
    "mean_left",
    "mean_right",
    "codimension",
    "n_sample",
]


def _network_fit(
    data: pd.DataFrame,
    *,
    y: str,
    running: str,
    cutoff: float,
    alpha: float,
    kernel: str,
    neighbors: Any,
    exposure: Optional[str],
    contrasts: Optional[Mapping[str, Any]],
    dependency: Any,
    estimator: str,
    p: int,
    q: Optional[int],
    h: Any,
    b: Any,
    subset: Any,
    overall_direct: bool,
    overall_indirect: bool,
    bc_covariance: str,
) -> RDInterferenceResult:
    if kernel != "triangular":
        raise MethodIncompatibility(
            "the network boundary estimator is defined with the triangular "
            f"kernel only (got kernel={kernel!r})",
            recovery_hint="Drop kernel= or pass kernel='triangular' in network mode.",
        )
    if estimator not in ("conventional", "robust"):
        raise MethodIncompatibility(
            "estimator must be 'conventional' or 'robust'",
            recovery_hint="Pass estimator='conventional' or estimator='robust'.",
        )
    if bc_covariance not in ("exact", "rddinterf"):
        raise MethodIncompatibility(
            "bc_covariance must be 'exact' or 'rddinterf'",
            recovery_hint="Pass bc_covariance='exact' (default) or 'rddinterf' to reproduce the R package.",
        )
    if not (isinstance(p, (int, np.integer)) and p >= 0):
        raise MethodIncompatibility(
            "p must be a non-negative integer",
            recovery_hint="Pass p as a whole number such as 1 (local linear).",
        )
    p = int(p)
    q = p + 1 if q is None else int(q)
    if q < p + 1:
        raise MethodIncompatibility(
            "q must be at least p + 1",
            recovery_hint="Leave q=None (p + 1) or pass a q larger than p.",
        )
    if not math.isfinite(float(cutoff)):
        raise MethodIncompatibility(
            "cutoff must be one finite number",
            recovery_hint="Pass the cutoff of the running variable as one finite number.",
        )
    cutoff = float(cutoff)
    cmap = _net.parse_contrasts(contrasts)
    if cmap and exposure not in _net.EXPOSURES:
        raise MethodIncompatibility(
            "exposure must be one of "
            + ", ".join(repr(e) for e in _net.EXPOSURES)
            + " when contrasts are given",
            recovery_hint="Pass one of the listed exposure mappings with contrasts=.",
        )
    if not (cmap or overall_direct or overall_indirect):
        raise MethodIncompatibility(
            "nothing to estimate: give contrasts or keep an overall effect",
            recovery_hint="Pass contrasts= or leave overall_direct / overall_indirect at True.",
        )

    n = len(data)
    Xi = pd.to_numeric(data[running], errors="raise").to_numpy(float)
    if not np.all(np.isfinite(Xi)):
        raise DataInsufficient(
            f"{running!r} must be finite for every unit in network mode: the "
            "rows are the network's nodes, so none can be dropped",
            recovery_hint="Fill or impute the running variable for every node; dropping a row would change the network.",
        )
    Y = pd.to_numeric(data[y], errors="raise").to_numpy(float)
    if np.any(np.isinf(Y)):
        raise DataInsufficient(
            f"{y!r} contains infinite values",
            recovery_hint="Replace infinite outcomes with NaN (they are then left out of the fits) or with finite values.",
        )
    nbrs = _net.parse_neighbors(neighbors, n)
    W = _net.dependency_matrix(dependency, nbrs, n)
    if np.any(W.diagonal() == 0):
        warnings.warn(
            "the dependency graph has zero diagonal entries: those units' own "
            "score products are left out of the variance",
            UserWarning,
            stacklevel=3,
        )
    if subset is None:
        sub = np.ones(n, dtype=bool)
    else:
        sub_raw = data[subset] if isinstance(subset, str) else subset
        sub = np.asarray(sub_raw)
        if sub.dtype != bool or sub.shape != (n,):
            raise MethodIncompatibility(
                "subset must be a boolean column or mask with one entry per row",
                recovery_hint="Pass subset as a boolean column name or a boolean array of length len(data).",
            )

    D = (Xi >= cutoff).astype(float)
    Xc = Xi - cutoff
    finite_y = np.isfinite(Y)
    rows: Dict[str, Dict[str, Any]] = {}
    diagnostics: Dict[str, Any] = {
        "undefined_distance": {},
        "failed": {},
        "codimension_warning": {},
        "boundaries": {},
        "dependency_default": dependency is None,
    }

    def fit(name: str, run: np.ndarray, keep: np.ndarray, sbar: float) -> None:
        use = keep & np.isfinite(run) & finite_y
        idx = np.flatnonzero(use)
        X_s, Y_s = run[idx], Y[idx]
        G_s = W[idx][:, idx]
        auto = _lp.select_bandwidths(X_s, Y_s, G_s, p, q, sbar)
        h_use = _net.resolve_bandwidth(h, name)
        b_use = _net.resolve_bandwidth(b, name)
        for label, val in (("h", h_use), ("b", b_use)):
            if val is not None and not (math.isfinite(val) and val > 0):
                raise MethodIncompatibility(
                    "bandwidths must be positive finite numbers",
                    recovery_hint="Pass h= and b= as positive numbers, or leave them None to select them from the data.",
                )
        h_val = h_use if h_use is not None else (auto["h"] if auto else np.nan)
        b_val = b_use if b_use is not None else (auto["b"] if auto else np.nan)
        row: Dict[str, Any] = {c: np.nan for c in _COLUMNS}
        row.update(h=h_val, b=b_val, codimension=sbar, n_sample=int(idx.size))
        reason = None
        needs_b = estimator == "robust"
        if not np.isfinite(h_val) or (needs_b and not np.isfinite(b_val)):
            reason = "automatic bandwidth selection failed; give h (and b)"
        else:
            try:
                if estimator == "conventional":
                    out = _lp.estimate_conv(h_val, X_s, Y_s, G_s, p)
                else:
                    out = _lp.estimate_bc(
                        h_val, b_val, X_s, Y_s, G_s, p, q, cross=bc_covariance
                    )
            except _lp._FitFailed as exc:
                reason = str(exc)
            else:
                se = math.sqrt(out["var"]) if out["var"] >= 0 else float("nan")
                z = float(_stats.norm.ppf(1 - alpha / 2))
                row.update(
                    estimate=out["est"],
                    se=se,
                    ci_lower=out["est"] - z * se,
                    ci_upper=out["est"] + z * se,
                    pvalue=(
                        float(2 * _stats.norm.sf(abs(out["est"] / se)))
                        if se > 0
                        else float("nan")
                    ),
                    n_left=out["N_l"],
                    n_right=out["N_r"],
                    mean_left=out["mean_left"],
                    mean_right=out["mean_right"],
                )
                if not se >= 0:
                    reason = "negative variance estimate"
        if reason is not None:
            diagnostics["failed"][name] = reason
            warnings.warn(
                f"rd_interference: estimand {name!r} could not be estimated "
                f"({reason}); its row is NaN",
                UserWarning,
                stacklevel=4,
            )
        rows[name] = row

    if overall_direct:
        fit("ov_direct", Xc, sub.copy(), 1.0)
    if overall_indirect:
        Xmin = _net.nearest_neighbour_score(Xc, nbrs)
        fit("ov_indirect", Xmin, sub & np.isfinite(Xmin), 1.0)

    if cmap:
        assert exposure is not None
        Gi = _net.neighbourhood_treatment(D, nbrs, exposure)
        all_sizes = sorted({len(nb) for nb in nbrs})
        for name, (d, g, dp, gp) in cmap.items():
            treated = (D == d) & (Gi == g)
            control = (D == dp) & (Gi == gp)
            keep = (treated | control) & sub
            codims = {m: _net.codimension(exposure, d, g, dp, gp, m) for m in all_sizes}
            active = [m for m in _net.sizes_in(nbrs, keep) if m in codims]
            use_c = [codims[m] for m in active] if active else list(codims.values())
            finite = sorted({c for c in use_c if np.isfinite(c)})
            if len(finite) > 1:
                msg = (
                    f"Contrast '{name}' pools neighbourhood strata with boundary "
                    f"codimensions {', '.join(f'{c:g}' for c in finite)}. When "
                    "codimension varies, the pooled estimator converges to an "
                    "effect over the minimum-codimension strata."
                )
                diagnostics["codimension_warning"][name] = finite
                warnings.warn(msg, UserWarning, stacklevel=3)
            sbar = float("nan") if any(np.isnan(use_c)) else float(min(use_c))
            diagnostics["boundaries"][name] = {
                int(m): {
                    "codimension": codims[m],
                    "description": _net.boundary_description(exposure, d, g, dp, gp, m),
                }
                for m in all_sizes
            }
            run = _net.signed_distance(
                Xc, nbrs, keep, treated, control, (d, g, dp, gp), exposure
            )
            undefined = int(np.sum(keep & ~np.isfinite(run)))
            if undefined:
                diagnostics["undefined_distance"][name] = undefined
                warnings.warn(
                    f"rd_interference: {undefined} unit(s) in contrast {name!r} "
                    "have no distance to its boundary (no neighbours, or a "
                    "neighbourhood size that the fraction does not divide) and "
                    "are left out of it; rddinterf stops with an error here",
                    UserWarning,
                    stacklevel=3,
                )
            fit(name, run, keep, sbar)

    table = pd.DataFrame.from_dict(rows, orient="index")[_COLUMNS]
    table.index.name = "estimand"

    def pick(key: str, col: str) -> float:
        return float(table.loc[key, col]) if key in table.index else float("nan")

    first = table.index[0]
    return RDInterferenceResult(
        direct_effect=pick("ov_direct", "estimate"),
        direct_se=pick("ov_direct", "se"),
        spillover_effect=pick("ov_indirect", "estimate"),
        spillover_se=pick("ov_indirect", "se"),
        n_obs=n,
        bandwidth=float(table.loc[first, "h"]),
        method=_NETWORK,
        estimates=table,
        exposure=exposure,
        estimator=estimator,
        p=p,
        q=q,
        cutoff=cutoff,
        alpha=float(alpha),
        diagnostics=diagnostics,
    )
