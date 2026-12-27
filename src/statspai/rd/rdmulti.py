"""
Multi-cutoff and multi-score RD designs.

Implements RD designs with multiple cutoffs (rdmc) and
multiple running variables / geographic RD (rdms).

Equivalent to Stata/R's ``rdmulti`` package (Cattaneo, Keele, Titiunik &
Vazquez-Bare 2016, 2021).

References
----------
Cattaneo, M.D., Keele, L., Titiunik, R. & Vazquez-Bare, G. (2016).
"Interpreting Regression Discontinuity Designs with Multiple Cutoffs."
*Journal of Politics*, 78(4), 1229-1248. doi:10.1086/686802
[@cattaneo2016interpreting]

Cattaneo, M.D., Keele, L., Titiunik, R. & Vazquez-Bare, G. (2021).
"Extrapolating Treatment Effects in Multi-Cutoff Regression Discontinuity
Designs." *Journal of the American Statistical Association*, 116(536),
1941-1952. doi:10.1080/01621459.2020.1751646
[@cattaneo2021extrapolating]

Keele, L. & Titiunik, R. (2015).
"Geographic Boundaries as Regression Discontinuities."
*Political Analysis*, 23(1), 127-155. doi:10.1093/pan/mpu014
[@keele2015geographic]
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..core.results import CausalResult
from ..did._core import drop_unusable_rows
from ..exceptions import MethodIncompatibility
from ._core import _kernel_fn, _kernel_wls_hc1

#: Column holding the score minus the cutoff in the frames given to rdrobust.
_XC = "__statspai_xc"


def _centred(frame: pd.DataFrame, x: str, c: float) -> pd.DataFrame:
    """``frame`` with the score centred at ``c`` in the column ``_XC``.

    ``rdmulti`` gives ``rdrobust`` the centred score with a cutoff of zero,
    which is not the same call as the score with ``c``: rdrobust 4.0.0
    measures nearest-neighbour distances on the score it is given, and
    whether two neighbours of a grid point are tied can turn on the last
    bit [BB: rdmulti 2.0.0, ``rdmc`` and ``rdms`` on a score rounded to
    three decimals equal ``rdrobust(y, x - c)`` in all 27 cases where it
    differs from ``rdrobust(y, x, c = c)``].
    """
    return frame.assign(**{_XC: frame[x].to_numpy(dtype=float) - c})


def _robust_row(
    est: float,
    est_bc: float,
    se_conv: float,
    se_rb: float,
    n: int,
    bandwidth: float,
    z_crit: float,
) -> Dict[str, Any]:
    """One cutoff row on the rdmulti convention.

    The point estimate is conventional and the interval and p-value are the
    robust bias-corrected ones. ``se`` is the standard error of ``estimate``,
    so ``estimate / se`` is the conventional z statistic.
    """
    return {
        "estimate": est,
        "se": se_conv,
        "ci_lower": est_bc - z_crit * se_rb,
        "ci_upper": est_bc + z_crit * se_rb,
        "p_value": float(2 * stats.norm.sf(abs(est_bc / se_rb))),
        "n": n,
        "bandwidth": bandwidth,
        "estimate_robust": est_bc,
        "se_robust": se_rb,
        "ci_robust": (est_bc - z_crit * se_rb, est_bc + z_crit * se_rb),
        "estimate_conventional": est,
        "se_conventional": se_conv,
        "ci_conventional": (est - z_crit * se_conv, est + z_crit * se_conv),
        "inference": "robust",
    }


class RDMultiResult(ResultProtocolMixin):
    """Results from multi-cutoff/multi-score RD.

    Returned by :func:`rdmc`. Holds per-cutoff estimates in
    ``cutoff_results`` plus the pooled estimate / SE / CI, and exposes
    :meth:`summary` and a forest :meth:`plot`.

    Each row of ``cutoff_results`` carries ``estimate``, ``se``,
    ``ci_lower``, ``ci_upper``, ``p_value``, ``n`` and ``bandwidth``, and
    ``inference`` says how to read them:

    - ``inference == 'robust'`` (``cutoff_var=`` path and :func:`rdms`),
      the rdmulti convention: ``estimate`` and ``se`` are the
      **conventional** point estimate and its standard error, while
      ``ci_lower`` / ``ci_upper`` and ``p_value`` are **robust
      bias-corrected**, so the interval is centred on ``estimate_robust``,
      not on ``estimate``. The explicitly named fields never mix the two:
      ``estimate_conventional`` / ``se_conventional`` /
      ``ci_conventional`` and ``estimate_robust`` / ``se_robust`` /
      ``ci_robust``. Report ``estimate`` with ``se`` or with the robust
      interval, as ``rdmc`` / ``rdms`` print it.

      .. versionchanged:: 1.53.0
         ``se`` is ``se_conventional``. It was ``se_robust``, which belongs
         to ``estimate_robust``; reading it warned since 1.48.0.
    - ``inference == 'conventional'`` (shared ``cutoffs=`` path): a plain
      local-linear fit, every field is conventional.

    ``pooled_se`` keeps the robust standard error that ``pooled_ci`` uses;
    ``pooled_se_conventional`` is the one that goes with
    ``pooled_estimate``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 900
    >>> running_var = rng.uniform(0, 100, n)
    >>> cutoffs = [30, 60]
    >>> nearest = np.array([min(cutoffs, key=lambda c: abs(rv - c))
    ...                     for rv in running_var])
    >>> treated = (running_var >= nearest).astype(float)
    >>> score = 1.0 + 0.02 * running_var + 2.0 * treated + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"score": score, "running_var": running_var})
    >>> result = sp.rdmc(df, y="score", x="running_var", cutoffs=[30, 60])
    >>> isinstance(result, sp.RDMultiResult)
    True
    >>> result.n_cutoffs
    2
    """

    def __init__(
        self,
        cutoff_results: List[Dict[str, Any]],
        pooled_estimate: float,
        pooled_se: float,
        pooled_ci: Tuple[float, float],
        n_cutoffs: int,
        n_total: int,
        method: str,
        pooled_pvalue: Optional[float] = None,
        pooled_estimate_robust: Optional[float] = None,
        normalized: Optional[Dict[str, Any]] = None,
        inference: str = "conventional",
        pooled_se_conventional: Optional[float] = None,
        alpha: float = 0.05,
    ) -> None:
        self.alpha = alpha  # the intervals have level 1 - alpha
        self.cutoff_results = cutoff_results  # list of dicts
        self.pooled_estimate = pooled_estimate
        self.pooled_se = pooled_se
        self.pooled_ci = pooled_ci
        self.n_cutoffs = n_cutoffs
        self.n_total = n_total
        self.method = method
        # Unit-specific-cutoff path only: the weighted estimate's robust
        # p-value and bias-corrected centre, and the estimate on the
        # normalized score (rdmulti's "Pooled" row).
        self.pooled_pvalue = pooled_pvalue
        self.pooled_estimate_robust = pooled_estimate_robust
        self.normalized = normalized
        self.inference = inference
        self.pooled_se_conventional = (
            pooled_se if inference == "conventional" else pooled_se_conventional
        )

    @staticmethod
    def _label(cr: Dict[str, Any]) -> str:
        """Row label: the cutoff, or the boundary point's own label."""
        return str(cr["label"]) if "label" in cr else f"{cr['cutoff']:.2f}"

    def summary(self) -> str:
        points = any("label" in cr for cr in self.cutoff_results)
        w = max([10] + [len(self._label(cr)) for cr in self.cutoff_results])
        se_key = "se_robust" if self.inference == "robust" else "se"
        se_head = "Robust SE" if self.inference == "robust" else "SE"
        rule = 55 + w
        lines = [
            ("Multi-Score" if points else "Multi-Cutoff")
            + f" Regression Discontinuity ({self.method})",
            "=" * rule,
            f"Number of {'boundary points' if points else 'cutoffs'}: "
            f"{self.n_cutoffs}",
            f"Total observations: {self.n_total}",
            "",
            f"{'Point' if points else 'Cutoff':<{w}s} {'N':>6s} {'Estimate':>10s} "
            f"{se_head:>10s} {level_label(self.alpha) + ' CI':>22s} {'p-value':>10s}",
            "-" * rule,
        ]
        for cr in self.cutoff_results:
            ci = f"[{cr['ci_lower']:.4f}, {cr['ci_upper']:.4f}]"
            lines.append(
                f"{self._label(cr):<{w}s} {cr['n']:>6d} {cr['estimate']:>10.4f} "
                f"{cr[se_key]:>10.4f} {ci:>22s} "
                f"{cr['p_value']:>10.4f}"
            )

        lines.append("-" * rule)
        ci_pooled = f"[{self.pooled_ci[0]:.4f}, {self.pooled_ci[1]:.4f}]"
        label = "Weighted" if self.normalized is not None else "Pooled"
        pooled_p = (
            f" {self.pooled_pvalue:>10.4f}" if self.pooled_pvalue is not None else ""
        )
        has_pooled = bool(np.isfinite(self.pooled_estimate))
        if has_pooled:
            lines.append(
                f"{label:<{w}s} {self.n_total:>6d} {self.pooled_estimate:>10.4f} "
                f"{self.pooled_se:>10.4f} {ci_pooled:>22s}{pooled_p}"
            )
        if self.normalized is not None:
            nz: Dict[str, Any] = self.normalized
            ci_nz = f"[{nz['ci_lower']:.4f}, {nz['ci_upper']:.4f}]"
            lines.append(
                f"{'Pooled':<{w}s} {nz['n']:>6d} {nz['estimate']:>10.4f} "
                f"{nz['se_robust']:>10.4f} {ci_nz:>22s} "
                f"{nz['p_value']:>10.4f}"
            )
        lines.append("=" * rule)
        if self.inference == "robust":
            lines.append(
                "Estimates are conventional; SE, CI and p-value are robust "
                "bias-corrected."
            )
            if self.normalized is not None:
                lines.append(
                    "Weighted: effective-sample-size weights. Pooled: one RD on "
                    "the normalized score."
                )
            elif points and has_pooled:
                lines.append("Pooled: one RD on the distance to the boundary (xnorm).")
        return "\n".join(lines)

    def plot(self, ax: Optional[Any] = None, **kwargs: Any) -> Any:
        """Forest plot of cutoff-specific and pooled estimates."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:  # pragma: no cover
            raise ImportError("matplotlib required for plotting")  # pragma: no cover

        if ax is None:
            fig, ax = plt.subplots(
                figsize=(8, max(4, len(self.cutoff_results) * 0.5 + 2))
            )

        labels = [f"c = {self._label(cr)}" for cr in self.cutoff_results] + ["Pooled"]
        estimates = [cr["estimate"] for cr in self.cutoff_results] + [
            self.pooled_estimate
        ]
        ci_lowers = [cr["ci_lower"] for cr in self.cutoff_results] + [self.pooled_ci[0]]
        ci_uppers = [cr["ci_upper"] for cr in self.cutoff_results] + [self.pooled_ci[1]]

        y_pos = range(len(labels))
        errors = [
            [e - cl for e, cl in zip(estimates, ci_lowers)],
            [cu - e for e, cu in zip(estimates, ci_uppers)],
        ]

        ax.errorbar(
            estimates,
            y_pos,
            xerr=errors,
            fmt="o",
            color="steelblue",
            capsize=3,
            elinewidth=1.5,
        )
        ax.scatter(
            [self.pooled_estimate],
            [len(labels) - 1],
            color="red",
            s=80,
            zorder=5,
            marker="D",
        )
        ax.axvline(0, color="gray", ls="--", lw=0.5)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Treatment Effect")
        ax.set_title("Multi-Cutoff RD Estimates")
        plt.tight_layout()
        return ax


def _local_linear_rd(
    y: np.ndarray,
    x: np.ndarray,
    c: float,
    h: float,
    kernel: str = "triangular",
) -> Tuple[float, float, int]:
    """Local linear RD estimate at cutoff c with bandwidth h (HC1 SE)."""
    x_centered = x - c

    # Kernel weights (canonical definition in ._core)
    w = _kernel_fn(x_centered / h, kernel)

    mask = w > 0
    if mask.sum() < 4:
        return np.nan, np.nan, 0  # pragma: no cover

    y_m, x_m, w_m = y[mask], x_centered[mask], w[mask]
    D_m = (x_m >= 0).astype(float)

    # Local linear: y = a + b*x + tau*D + delta*D*x
    X = np.column_stack([np.ones(len(x_m)), x_m, D_m, D_m * x_m])
    try:
        beta, cov = _kernel_wls_hc1(X, y_m, w_m)
        tau = beta[2]
        se = np.sqrt(max(cov[2, 2], 0.0))
    except np.linalg.LinAlgError:  # pragma: no cover
        tau, se = np.nan, np.nan  # pragma: no cover

    return float(tau), float(se), int(mask.sum())


def rdmc(
    data: pd.DataFrame,
    y: str,
    x: str,
    cutoffs: Optional[List[float]] = None,
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    pooling: str = "ivw",
    alpha: float = 0.05,
    cutoff_var: Optional[str] = None,
    **rdrobust_kwargs: object,
) -> RDMultiResult:
    """
    Multi-cutoff RD design.

    Estimates treatment effects at multiple cutoffs and pools them.

    Two designs, and they are not the same estimator:

    * **Unit-specific cutoffs** (``cutoff_var=``): each unit faces its own
      cutoff, given by a column. This is the design of Cattaneo, Titiunik,
      Vazquez-Bare & Keele (2016) and what ``rdmulti::rdmc()`` implements --
      its ``C`` argument. Each cutoff is estimated on **only the units
      assigned to it**, by delegating to :func:`statspai.rdrobust`, so it
      inherits the CCT bandwidth cascade and robust bias correction.
    * **Shared running variable** (``cutoffs=`` alone, the default): one
      running variable crossed by several thresholds, every unit entering
      every threshold's local regression under a common rule-of-thumb
      bandwidth. For that design with the CCT bandwidth and robust
      inference, use ``sp.rdms(data, y, x1, cutoff1=[...])``.

      .. versionchanged:: 1.61.0
         The standard errors are the HC1 sandwich of the kernel-weighted
         fit (R ``sandwich::vcovHC(lm(weights=), "HC1")``). They treated
         the kernel weights as precision weights before and were about 20%
         too small under a triangular kernel with a constant error
         variance. The ``"ivw"`` pooled estimate
         moves with them.

    Before 1.21 only the second was available, while the docstring claimed
    equivalence to ``rdmulti::rdmc()``. On a design with unit-specific
    cutoffs and effects of 2.0 / 5.0 / -3.0, the shared-running-variable
    path returned 0.22 / 0.51 / 0.66 -- because units belonging to one
    cutoff were pooled into every other cutoff's window, averaging the
    effects away. Pass ``cutoff_var=`` for the R-equivalent estimator.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    x : str
        Running variable.
    cutoffs : list of float
        Cutoff values.
    bandwidth : float, optional
        Bandwidth for local polynomial. If None, uses Silverman rule.
    kernel : str, default 'triangular'
        'triangular', 'uniform' or 'epanechnikov'; with ``cutoffs=`` also
        'gaussian' (every row then has a positive weight).
    pooling : str, default 'ivw'
        Pooling method: 'ivw' (inverse-variance weighted) or 'equal'. For
        ``cutoffs=`` only.
    alpha : float, default 0.05
    cutoff_var : str, optional
        Column with the cutoff each unit faces.
    **rdrobust_kwargs
        With ``cutoff_var=``: options of :func:`statspai.rdrobust` for the
        fit at every cutoff (``p``, ``vce``, ``cluster``, ``covs`` ...).

    Returns
    -------
    RDMultiResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 900
    >>> running_var = rng.uniform(0, 100, n)
    >>> cutoffs = [30, 60]
    >>> nearest = np.array([min(cutoffs, key=lambda c: abs(rv - c))
    ...                     for rv in running_var])
    >>> treated = (running_var >= nearest).astype(float)
    >>> score = 1.0 + 0.02 * running_var + 2.0 * treated + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"score": score, "running_var": running_var})
    >>> result = sp.rdmc(df, y="score", x="running_var", cutoffs=[30, 60])
    >>> result.n_cutoffs
    2
    >>> summary_text = result.summary()
    >>> ax = result.plot()  # doctest: +SKIP
    """
    if pooling not in ("ivw", "equal"):
        raise MethodIncompatibility(
            f"rdmc: pooling must be 'ivw' or 'equal'; got {pooling!r}."
        )
    if cutoff_var is not None and pooling != "ivw":
        raise MethodIncompatibility(
            "rdmc: pooling= applies to cutoffs= only. With cutoff_var= the "
            "pooled row is that of R rdmulti::rdmc.",
            recovery_hint="Leave pooling out; the estimate of every cutoff is "
            "in cutoff_results.",
        )
    if cutoff_var is not None:
        return _rdmc_unit_cutoffs(
            data,
            y=y,
            x=x,
            cutoff_var=cutoff_var,
            cutoffs=cutoffs,
            alpha=alpha,
            kernel=kernel,
            bandwidth=bandwidth,
            **rdrobust_kwargs,
        )
    if cutoffs is None:
        raise ValueError(
            "rdmc needs either cutoffs= (shared running variable) or "
            "cutoff_var= (unit-specific cutoffs, the rdmulti::rdmc design)"
        )
    if rdrobust_kwargs:
        extra = sorted(rdrobust_kwargs)
        raise MethodIncompatibility(
            f"rdmc: {', '.join(extra)} would be ignored. With cutoffs= the "
            "effects are local linear fits with HC1 standard errors, and "
            "bandwidth=, kernel=, pooling= and alpha= are the options.",
            recovery_hint="For the options of sp.rdrobust at each cutoff of a "
            "shared score use sp.rdms(data, y, x, cutoff1=[...]); for "
            "unit-specific cutoffs pass cutoff_var=.",
            diagnostics={"options": extra},
        )

    # as rdrobust: rows without an outcome or a score are left out
    used = drop_unusable_rows(data[[y, x]], columns=[y, x], function="rdmc")
    y_data = used[y].values.astype(float)
    x_data = used[x].values.astype(float)

    if bandwidth is None:
        bandwidth_value = float(1.06 * np.std(x_data) * len(x_data) ** (-1 / 5))
    else:
        bandwidth_value = float(bandwidth)

    cutoff_results = []
    z_crit = stats.norm.ppf(1 - alpha / 2)

    for c in cutoffs:
        tau, se, n_local = _local_linear_rd(y_data, x_data, c, bandwidth_value, kernel)
        p_val = 2 * stats.norm.sf(abs(tau / se)) if se > 0 else np.nan

        cutoff_results.append(
            {
                "cutoff": c,
                "estimate": tau,
                "se": se,
                "ci_lower": tau - z_crit * se,
                "ci_upper": tau + z_crit * se,
                "p_value": p_val,
                "n": n_local,
                "bandwidth": bandwidth_value,
                "estimate_conventional": tau,
                "se_conventional": se,
                "ci_conventional": (tau - z_crit * se, tau + z_crit * se),
                "inference": "conventional",
            }
        )

    # Pool estimates
    valid = [cr for cr in cutoff_results if np.isfinite(cr["se"]) and cr["se"] > 0]
    if len(valid) > 0:
        if pooling == "ivw":
            weights = np.array([1 / cr["se"] ** 2 for cr in valid])
            weights /= weights.sum()
            pooled = sum(w * cr["estimate"] for w, cr in zip(weights, valid))
            pooled_se = np.sqrt(1 / sum(1 / cr["se"] ** 2 for cr in valid))
        else:
            pooled = np.mean([cr["estimate"] for cr in valid])
            pooled_se = np.sqrt(np.mean([cr["se"] ** 2 for cr in valid]) / len(valid))
    else:
        pooled, pooled_se = np.nan, np.nan  # pragma: no cover

    pooled_ci = (pooled - z_crit * pooled_se, pooled + z_crit * pooled_se)

    return RDMultiResult(
        cutoff_results=cutoff_results,
        pooled_estimate=pooled,
        pooled_se=pooled_se,
        pooled_ci=pooled_ci,
        n_cutoffs=len(cutoffs),
        n_total=len(y_data),
        method="Multi-Cutoff RD (rdmc)",
        alpha=float(alpha),
    )


def _rdmc_unit_cutoffs(
    data: pd.DataFrame,
    y: str,
    x: str,
    cutoff_var: str,
    cutoffs: Optional[List[float]],
    alpha: float,
    kernel: str,
    bandwidth: Optional[float],
    **rdrobust_kwargs: object,
) -> RDMultiResult:
    """``rdmulti::rdmc``'s estimator: one rdrobust fit per assigned cutoff.

    Each unit belongs to exactly one cutoff, so cutoff ``c``'s effect is
    estimated on ``data[cutoff_var] == c`` alone. Pooling follows rdmulti:
    the weights are the effective sample sizes ``Nh_c / sum(Nh)``, and the
    pooled variance is ``sum(w_c^2 * V_c)``.
    """
    from .rdrobust import rdrobust as _rdrobust

    cvals = data[cutoff_var].to_numpy()
    if cutoffs is None:
        cutoffs = sorted(pd.unique(cvals[pd.notna(cvals)]).tolist())
    z_crit = stats.norm.ppf(1 - alpha / 2)
    kw: Dict[str, Any] = dict(rdrobust_kwargs)
    if bandwidth is not None:
        kw.setdefault("h", float(bandwidth))
    # The per-cutoff fits are sub-samples of one design; the density check
    # and its warning belong to the user's own call on the full sample.
    kw.setdefault("manipulation_test", False)

    def _row(fit: CausalResult, n_h: int, h: float) -> Dict[str, Any]:
        # rdmulti reports the conventional point estimate with robust
        # bias-corrected inference. A conventional interval at an
        # MSE-optimal bandwidth ignores the smoothing bias and undercovers,
        # which is the reason rdrobust exists.
        detail = fit.detail
        assert detail is not None
        return _robust_row(
            float(detail["estimate"][0]),
            float(detail["estimate"][1]),
            float(detail["se"][0]),
            float(detail["se"][1]),
            n_h,
            h,
            z_crit,
        )

    cutoff_results = []
    for c in cutoffs:
        sub = data.loc[cvals == c]
        if len(sub) < 10:
            raise ValueError(
                f"cutoff {c} has only {len(sub)} units assigned by "
                f"{cutoff_var!r}; too few to estimate an RD effect"
            )
        fit = _rdrobust(
            _centred(sub, x, float(c)), y=y, x=_XC, c=0.0, kernel=kernel, **kw
        )
        h = float(np.ravel(fit.model_info["bandwidth_h"])[0])
        ok = sub[[y, x]].notna().all(axis=1).to_numpy()
        xs = sub[x].to_numpy(dtype=float)[ok] - float(c)
        row: Dict[str, Any] = {"cutoff": float(c)}
        row.update(_row(fit, int(np.sum(np.abs(xs) <= h)), h))
        cutoff_results.append(row)

    # rdmulti weights by effective sample size, not inverse variance.
    nh = np.array([cr["n"] for cr in cutoff_results], dtype=float)
    w = nh / nh.sum()
    pooled = float(np.sum(w * np.array([cr["estimate"] for cr in cutoff_results])))
    pooled_bc = float(
        np.sum(w * np.array([cr["estimate_robust"] for cr in cutoff_results]))
    )
    pooled_se = float(
        np.sqrt(
            np.sum(w**2 * np.array([cr["se_robust"] ** 2 for cr in cutoff_results]))
        )
    )
    pooled_se_conv = float(
        np.sqrt(
            np.sum(
                w**2 * np.array([cr["se_conventional"] ** 2 for cr in cutoff_results])
            )
        )
    )
    for cr, wi in zip(cutoff_results, w):
        cr["weight"] = float(wi)

    # rdmulti's "Pooled" row: every unit's score measured from its own
    # cutoff, then one RD at zero. It weights cutoffs by how much data each
    # has near its threshold, implicitly.
    norm_frame = data.assign(
        **{"__xnorm": data[x].to_numpy(dtype=float) - cvals.astype(float)}
    )
    norm_frame = norm_frame.loc[np.isin(cvals, cutoffs)]
    nfit = _rdrobust(norm_frame, y=y, x="__xnorm", c=0.0, kernel=kernel, **kw)
    nh_norm = float(np.ravel(nfit.model_info["bandwidth_h"])[0])
    nok = norm_frame[[y, "__xnorm"]].notna().all(axis=1).to_numpy()
    nx = norm_frame["__xnorm"].to_numpy(dtype=float)[nok]
    normalized = _row(nfit, int(np.sum(np.abs(nx) <= nh_norm)), nh_norm)

    return RDMultiResult(
        cutoff_results=cutoff_results,
        pooled_estimate=pooled,
        pooled_se=pooled_se,
        pooled_ci=(pooled_bc - z_crit * pooled_se, pooled_bc + z_crit * pooled_se),
        n_cutoffs=len(cutoffs),
        n_total=len(data),
        method="Multi-Cutoff RD (rdmc, unit-specific cutoffs)",
        pooled_pvalue=float(2 * stats.norm.sf(abs(pooled_bc / pooled_se))),
        pooled_estimate_robust=pooled_bc,
        normalized=normalized,
        inference="robust",
        pooled_se_conventional=pooled_se_conv,
        alpha=float(alpha),
    )


def rdms(
    data: pd.DataFrame,
    y: str,
    x1: str,
    x2: Optional[str] = None,
    cutoff1: Union[float, Sequence[float]] = 0,
    cutoff2: Union[float, Sequence[float]] = 0,
    treat: Optional[str] = None,
    bandwidth: Optional[float] = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
    xnorm: Optional[str] = None,
    ranges: Optional[Sequence[Tuple[float, float]]] = None,
    **rdrobust_kwargs: object,
) -> Union[CausalResult, RDMultiResult]:
    """
    Multi-score / Geographic RD design at one or several boundary points.

    With sequences for ``cutoff1`` and ``cutoff2`` every boundary point is
    estimated in turn and an :class:`RDMultiResult` comes back, one row per
    point, as ``rdmulti::rdms`` prints it. ``xnorm=`` names a column
    holding each unit's signed distance to the boundary as a whole (the
    perpendicular distance, positive for treated units); the RD on that
    score is reported as the pooled estimate. With scalar cutoffs and no
    ``xnorm`` the single-point :class:`CausalResult` is returned, as
    before.

    Without ``x2`` the design is one score with **cumulative cutoffs**:
    every unit is exposed to each threshold it has passed (a dose that
    steps up at ``cutoff1[0]``, ``cutoff1[1]``, ...). Each cutoff is then a
    sharp RD on ``x1``, on the whole sample or, with ``ranges``, on the
    units whose score lies in that cutoff's ``(lower, upper)`` interval.

    Collapses the two-score design onto the score the reference uses --
    Euclidean distance to the boundary point, signed by treatment status,

        ``d = sqrt((x1 - cutoff1)^2 + (x2 - cutoff2)^2) * (2 * treat - 1)``

    -- and estimates a sharp RD at ``d = 0`` by delegating to
    :func:`statspai.rdrobust`. That is what ``rdmulti::rdms()`` does, so
    the CCT bandwidth cascade, the robust bias correction and the
    heteroskedasticity-robust variance all come with it.

    Following the reference, the reported estimate is the **bias-corrected**
    point estimate with the **robust** interval (``Estimate[2]`` with
    ``ci[3, ]`` in R's return), not the conventional pair; the conventional
    numbers are in ``model_info["conventional"]``.

    .. versionchanged:: 1.27.0
       ⚠️ **Numerical output changed. Re-run anything that used this
       function.** It previously fitted a 2D local linear in ``(x1, x2)``
       inside a Euclidean window whose width came from Silverman's
       *kernel density* rule of thumb, with a homoskedastic variance and
       no bias correction. On a 6,000-row design with known effects of
       1.5 / 2.0 / 2.5 at three boundary points it used 13 / 8 / 27
       observations where ``rdmulti::rdms`` used 519 / 725 / 743, and
       returned 1.322 / **4.804** / 2.326 against the reference's
       1.396 / 1.778 / 2.463 -- the middle point 170% out, with a standard
       error of 4.21 against 0.13. See MIGRATION.md.

    .. versionadded:: 1.27.0
       ``treat=``, the treatment indicator (``zvar`` in R). Treatment on a
       two-dimensional boundary is not implied by the coordinates, which is
       why the reference requires it. Omitting it falls back to
       ``x1 >= cutoff1`` **and warns**, because that is an assumption about
       the design rather than a fact about the data.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    x1 : str
        First running variable (e.g., latitude distance to boundary).
    x2 : str, optional
        Second running variable (e.g., longitude distance to boundary).
        Omit it for one score with cumulative cutoffs.
    cutoff1 : float, default 0
        Cutoff for x1.
    cutoff2 : float, default 0
        Cutoff for x2.
    treat : str, optional
        Column holding the 0/1 treatment indicator (R's ``zvar``). Strongly
        recommended: without it treatment is assumed to be
        ``x1 >= cutoff1`` and a warning is issued.
    bandwidth : float, optional
        Fixed bandwidth on the signed-distance score. When omitted the CCT
        MSE-optimal cascade selects it, as the reference does.
    kernel : str, default 'triangular'
    alpha : float, default 0.05
    xnorm : str, optional
        Column with the signed distance to the boundary (positive on the
        treated side). Adds the pooled estimate: a sharp RD at zero on that
        score.
    ranges : sequence of (lower, upper), optional
        Cumulative cutoffs only: for each cutoff, the interval of the score
        whose units enter its estimate. Use it to keep a neighbouring
        cutoff out of a cutoff's estimation window. Default: all units.
    **rdrobust_kwargs
        Forwarded to :func:`statspai.rdrobust` (``p``, ``bwselect``,
        ``vce``, ``cluster``, ``covs``, ...).

    Returns
    -------
    CausalResult or RDMultiResult
        A :class:`RDMultiResult` when ``cutoff1`` / ``cutoff2`` are
        sequences or ``xnorm`` is given: ``cutoff_results`` holds, per
        boundary point, the conventional estimate and its standard error
        with the robust bias-corrected interval and p-value (robust SE in
        ``se_robust``); ``pooled_estimate`` is the ``xnorm``
        RD (NaN without ``xnorm``). Otherwise a :class:`CausalResult`:
        ``estimate`` / ``se`` / ``ci`` are the bias-corrected point estimate
        with robust inference. ``model_info`` carries the selected
        bandwidths, effective sample sizes either side, the conventional
        estimates, and ``treat_assumed`` recording whether the treatment
        convention was inferred.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 800
    >>> dist_lat = rng.uniform(-5, 5, n)
    >>> dist_lon = rng.uniform(-5, 5, n)
    >>> treated = (dist_lat >= 0).astype(float)
    >>> outcome = (1.0 + 1.5 * treated + 0.1 * dist_lat
    ...            + 0.1 * dist_lon + rng.normal(0, 1, n))
    >>> df = pd.DataFrame({"outcome": outcome,
    ...                    "dist_lat": dist_lat, "dist_lon": dist_lon})
    >>> result = sp.rdms(df, y="outcome", x1="dist_lat", x2="dist_lon",
    ...                  bandwidth=3.0)
    >>> summary_text = result.summary()
    """
    if x2 is None:
        return _rdms_cumulative(
            data,
            y=y,
            x=x1,
            cutoffs=cutoff1,
            ranges=ranges,
            bandwidth=bandwidth,
            kernel=kernel,
            alpha=alpha,
            xnorm=xnorm,
            **rdrobust_kwargs,
        )
    if ranges is not None:
        raise MethodIncompatibility(
            "rdms: ranges= applies to one score with cumulative cutoffs (no x2)."
        )
    multi = not np.isscalar(cutoff1) or not np.isscalar(cutoff2) or xnorm is not None
    if multi:
        return _rdms_points(
            data,
            y=y,
            x1=x1,
            x2=x2,
            cutoff1=cutoff1,
            cutoff2=cutoff2,
            treat=treat,
            bandwidth=bandwidth,
            kernel=kernel,
            alpha=alpha,
            xnorm=xnorm,
            **rdrobust_kwargs,
        )
    cutoff1 = float(cutoff1)  # type: ignore[arg-type]
    cutoff2 = float(cutoff2)  # type: ignore[arg-type]
    if treat is None:
        treat_values = (data[x1].to_numpy(dtype=float) >= cutoff1).astype(float)
        warnings.warn(
            "rdms: no treat= column given, so treatment is being taken as "
            f"({x1} >= {cutoff1}). That is an assumption about the design, "
            "not a property of the data -- a geographic boundary is rarely a "
            "threshold in one coordinate. rdmulti::rdms requires the "
            "indicator (its `zvar`) for exactly this reason. Pass treat= to "
            "state it.",
            UserWarning,
            stacklevel=2,
        )
    else:
        treat_values = data[treat].to_numpy(dtype=float)
        bad = ~np.isin(treat_values[np.isfinite(treat_values)], (0.0, 1.0))
        if bad.any():
            raise ValueError(
                f"rdms: treat= column {treat!r} must be 0/1; found "
                f"{np.unique(treat_values[np.isfinite(treat_values)])[:5]}"
            )

    y_data = data[y].to_numpy(dtype=float)
    x1_data = data[x1].to_numpy(dtype=float)
    x2_data = data[x2].to_numpy(dtype=float)

    # The reference's own construction:
    #     xc = sqrt((X - C)^2 + (X2 - C2)^2) * (2 * zvar - 1)
    # i.e. Euclidean distance to the boundary point, signed by treatment
    # status. That collapses the two-score design onto a single score, and
    # the effect at the boundary point is then an ordinary sharp RD at zero
    # on it -- which is why delegating to rdrobust is not a shortcut but the
    # thing rdmulti::rdms does.
    signed_distance = np.sqrt((x1_data - cutoff1) ** 2 + (x2_data - cutoff2) ** 2) * (
        2.0 * treat_values - 1.0
    )

    # the other columns stay for cluster=, covs=, weights= and fuzzy=
    frame = data.assign(__y=y_data, __d=signed_distance)
    ok = np.isfinite(frame["__y"]) & np.isfinite(frame["__d"])
    n_dropped = int((~ok).sum())
    if n_dropped:
        warnings.warn(
            f"rdms: dropped {n_dropped} row(s) with a missing outcome, "
            f"coordinate or treatment indicator.",
            UserWarning,
            stacklevel=2,
        )
    frame = frame.loc[ok]

    from .rdrobust import rdrobust as _rdrobust

    fit = _rdrobust(
        frame,
        y="__y",
        x="__d",
        c=0.0,
        kernel=kernel,
        alpha=alpha,
        **({"h": float(bandwidth), "b": float(bandwidth)} if bandwidth else {}),
        **rdrobust_kwargs,
    )

    mi = fit.model_info
    # rdmulti::rdms reports the bias-corrected point estimate with the
    # robust interval (`Estimate[2]` with `ci[3, ]`), not the conventional
    # pair, so the same convention is carried here.
    robust = mi["robust"]
    return CausalResult(
        method="Multi-score RD (rdms)",
        estimand="ATE at boundary point",
        estimate=float(robust["estimate"]),
        se=float(robust["se"]),
        pvalue=float(robust.get("pvalue", np.nan)),
        ci=(float(robust["ci"][0]), float(robust["ci"][1])),
        alpha=alpha,
        n_obs=int(len(frame)),
        model_info={
            "cutoff1": cutoff1,
            "cutoff2": cutoff2,
            "kernel": mi["kernel"],
            "bandwidth_h": mi["bandwidth_h"],
            "bandwidth_b": mi["bandwidth_b"],
            "bwselect": mi["bwselect"],
            "n_effective_left": mi["n_effective_left"],
            "n_effective_right": mi["n_effective_right"],
            "conventional": mi["conventional"],
            "treat_assumed": treat is None,
            "score": "signed Euclidean distance to (cutoff1, cutoff2)",
        },
    )


def _rdms_points(
    data: pd.DataFrame,
    *,
    y: str,
    x1: str,
    x2: str,
    cutoff1: Union[float, Sequence[float]],
    cutoff2: Union[float, Sequence[float]],
    treat: Optional[str],
    bandwidth: Optional[float],
    kernel: str,
    alpha: float,
    xnorm: Optional[str],
    **rdrobust_kwargs: object,
) -> RDMultiResult:
    """``rdms`` at several boundary points, plus the ``xnorm`` pooled row."""
    from .rdrobust import rdrobust as _rdrobust

    c1 = np.atleast_1d(np.asarray(cutoff1, dtype=float))
    c2 = np.atleast_1d(np.asarray(cutoff2, dtype=float))
    if c1.size == 1 and c2.size > 1:
        c1 = np.repeat(c1, c2.size)
    if c2.size == 1 and c1.size > 1:
        c2 = np.repeat(c2, c1.size)
    if c1.size != c2.size or c1.ndim != 1 or c2.ndim != 1:
        raise MethodIncompatibility(
            "rdms: cutoff1 and cutoff2 must list the same number of boundary "
            f"points; got {c1.size} and {c2.size}."
        )
    if treat is None:
        raise MethodIncompatibility(
            "rdms: treat= is required with several boundary points or xnorm=. "
            "Treatment on a two-dimensional boundary is not implied by the "
            "coordinates."
        )
    z_crit = stats.norm.ppf(1 - alpha / 2)

    rows: List[Dict[str, Any]] = []
    point_kw: Dict[str, Any] = dict(rdrobust_kwargs)
    for a, b in zip(c1, c2):
        fit = rdms(
            data,
            y=y,
            x1=x1,
            x2=x2,
            cutoff1=float(a),
            cutoff2=float(b),
            treat=treat,
            bandwidth=bandwidth,
            kernel=kernel,
            alpha=alpha,
            **point_kw,
        )
        assert isinstance(fit, CausalResult)
        mi = fit.model_info
        row: Dict[str, Any] = {
            "cutoff": (float(a), float(b)),
            "label": f"({a:g},{b:g})",
        }
        row.update(
            _robust_row(
                float(mi["conventional"]["estimate"]),
                float(fit.estimate),
                float(mi["conventional"]["se"]),
                float(fit.se),
                int(mi["n_effective_left"] + mi["n_effective_right"]),
                float(np.ravel(mi["bandwidth_h"])[0]),
                z_crit,
            )
        )
        rows.append(row)

    pooled, pooled_bc, pooled_se = float("nan"), float("nan"), float("nan")
    pooled_se_conv = float("nan")
    pooled_p: Optional[float] = None
    n_total = int(len(data))
    if xnorm is not None:
        kw: Dict[str, Any] = dict(rdrobust_kwargs)
        if bandwidth is not None:
            kw.setdefault("h", float(bandwidth))
            kw.setdefault("b", float(bandwidth))
        kw.setdefault("manipulation_test", False)
        nfit = _rdrobust(data, y=y, x=xnorm, c=0.0, kernel=kernel, alpha=alpha, **kw)
        detail = nfit.detail
        assert detail is not None
        pooled = float(detail["estimate"][0])
        pooled_bc = float(detail["estimate"][1])
        pooled_se_conv = float(detail["se"][0])
        pooled_se = float(detail["se"][1])
        pooled_p = float(2 * stats.norm.sf(abs(pooled_bc / pooled_se)))
    return RDMultiResult(
        cutoff_results=rows,
        pooled_estimate=pooled,
        pooled_se=pooled_se,
        pooled_ci=(pooled_bc - z_crit * pooled_se, pooled_bc + z_crit * pooled_se),
        n_cutoffs=len(rows),
        n_total=n_total,
        method="Multi-score RD (rdms, boundary points)",
        pooled_pvalue=pooled_p,
        pooled_estimate_robust=pooled_bc if xnorm is not None else None,
        inference="robust",
        pooled_se_conventional=pooled_se_conv,
        alpha=float(alpha),
    )


def _rdms_cumulative(
    data: pd.DataFrame,
    *,
    y: str,
    x: str,
    cutoffs: Union[float, Sequence[float]],
    ranges: Optional[Sequence[Tuple[float, float]]],
    bandwidth: Optional[float],
    kernel: str,
    alpha: float,
    xnorm: Optional[str],
    **rdrobust_kwargs: object,
) -> RDMultiResult:
    """One score, cumulative cutoffs: a sharp RD at each cutoff.

    ``rdmulti::rdms(Y, X, C)``. By default every unit enters every cutoff's
    fit, the bandwidth doing the localizing; ``ranges`` restricts cutoff
    ``j`` to units with the score in ``[lower_j, upper_j]``.
    """
    from .rdrobust import rdrobust as _rdrobust

    cuts = np.atleast_1d(np.asarray(cutoffs, dtype=float))
    if cuts.ndim != 1 or cuts.size < 1:
        raise MethodIncompatibility("rdms: cutoff1 must list the cutoffs.")
    if ranges is not None and len(ranges) != cuts.size:
        raise MethodIncompatibility(
            f"rdms: ranges= lists {len(ranges)} intervals for {cuts.size} cutoffs."
        )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    kw: Dict[str, Any] = dict(rdrobust_kwargs)
    if bandwidth is not None:
        kw.setdefault("h", float(bandwidth))
    kw.setdefault("manipulation_test", False)
    xv = data[x].to_numpy(dtype=float)

    def _fit(frame: pd.DataFrame, score: str, c: float) -> Dict[str, Any]:
        fit = _rdrobust(
            _centred(frame, score, float(c)),
            y=y,
            x=_XC,
            c=0.0,
            kernel=kernel,
            alpha=alpha,
            **kw,
        )
        detail = fit.detail
        assert detail is not None
        mi = fit.model_info
        return _robust_row(
            float(detail["estimate"][0]),
            float(detail["estimate"][1]),
            float(detail["se"][0]),
            float(detail["se"][1]),
            int(mi["n_effective_left"] + mi["n_effective_right"]),
            float(np.ravel(mi["bandwidth_h"])[0]),
            z_crit,
        )

    rows: List[Dict[str, Any]] = []
    for j, c in enumerate(cuts):
        frame = data
        if ranges is not None:
            lo, hi = float(ranges[j][0]), float(ranges[j][1])
            if not lo < c < hi:
                raise MethodIncompatibility(
                    f"rdms: the range ({lo:g}, {hi:g}) does not contain cutoff "
                    f"{c:g}."
                )
            frame = data.loc[(xv >= lo) & (xv <= hi)]
        row: Dict[str, Any] = {"cutoff": float(c)}
        row.update(_fit(frame, x, float(c)))
        if ranges is not None:
            row["range"] = (float(ranges[j][0]), float(ranges[j][1]))
        rows.append(row)

    pooled = pooled_bc = pooled_se = pooled_se_conv = float("nan")
    pooled_p: Optional[float] = None
    if xnorm is not None:
        prow = _fit(data, xnorm, 0.0)
        pooled, pooled_bc = prow["estimate"], prow["estimate_robust"]
        pooled_se, pooled_p = prow["se_robust"], prow["p_value"]
        pooled_se_conv = prow["se_conventional"]
    return RDMultiResult(
        cutoff_results=rows,
        pooled_estimate=pooled,
        pooled_se=pooled_se,
        pooled_ci=(pooled_bc - z_crit * pooled_se, pooled_bc + z_crit * pooled_se),
        n_cutoffs=len(rows),
        n_total=int(len(data)),
        method="Cumulative-cutoff RD (rdms, one score)",
        pooled_pvalue=pooled_p,
        pooled_estimate_robust=pooled_bc if xnorm is not None else None,
        inference="robust",
        pooled_se_conventional=pooled_se_conv,
        alpha=float(alpha),
    )
