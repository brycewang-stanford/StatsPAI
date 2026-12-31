"""
Bunching at Notches (Kleven & Waseem 2013).

Estimates behavioural responses to notches — discontinuous jumps in a
tax/benefit schedule (e.g., income tax brackets with discrete jumps,
social program eligibility thresholds).

At a notch there is:
1. Excess bunching just below the notch (people cluster to avoid the jump).
2. A hole (missing mass) in the distribution just above the notch.

The upper end of the region that bunchers leave is found by moving it up one
bin at a time, refitting the counterfactual each time, until the missing
mass above the notch equals the excess mass below it. The share of people
who stay in the strictly dominated range above the notch measures
optimisation frictions, and scales the observed response to the response
without frictions (Kleven and Waseem's "bunching-hole" method).

References
----------
Kleven, H. J. and Waseem, M. (2013).
"Using Notches to Uncover Optimization Frictions and Structural
Elasticities: Theory and Evidence from Pakistan."
QJE, 128(2), 669-723. [@kleven2013using]
"""

import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import optimize
from .._deferred import stats as sp_stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility

# ======================================================================
# NotchResult
# ======================================================================


class NotchResult(ResultProtocolMixin):
    """
    Result container for notch bunching analysis.

    Attributes
    ----------
    excess_bunching : float
        Excess mass B in the bunching region (at or below the notch).
    missing_mass : float
        Missing mass M between the notch and the upper end of the excluded
        region (the "hole").
    marginal_buncher : float
        Where the marginal buncher would be without the notch:
        ``notch + B * bin_width / ((1 - a) * cf)``.
    elasticity : float or None
        Elasticity implied by the marginal buncher (if notch_size provided).
    friction_share : float or None
        Share ``a`` of people left in the strictly dominated range (if
        notch_size provided).
    convergence_point : float or None
        Upper end of the excluded region when it was estimated (the point
        where missing mass equals excess mass); None when it was given.
    se_marginal_buncher : float or None
        Bootstrap standard error of the marginal buncher.
    se_bunching : float
        Bootstrap standard error of excess bunching.
    se_elasticity : float or None
        Bootstrap standard error of elasticity (if notch_size provided).
    pvalue : float
        P-value for H0: excess_bunching = 0.
    ci : tuple of (float, float)
        Confidence interval for excess bunching.
    notch_point : float
        Location of the notch.
    bin_centers : np.ndarray
        Bin centres of the histogram.
    observed : np.ndarray
        Observed bin counts.
    counterfactual : np.ndarray
        Counterfactual polynomial counts.
    n_obs : int
        Number of observations.
    causal_result : CausalResult
        Full CausalResult object for interoperability.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> from statspai.bunching.notch import NotchResult
    >>> rng = np.random.default_rng(0)
    >>> income = rng.normal(50000, 12000, 5000)
    >>> # induce excess bunching just below the 50,000 notch
    >>> shift = rng.uniform(0, 1, 5000) < 0.3
    >>> income[shift & (income > 50000) & (income < 53000)] = 49800
    >>> df = pd.DataFrame({'income': income})
    >>> result = sp.notch(df, x='income', notch_point=50000,
    ...                   notch_size=0.10, bin_width=500, n_boot=50)
    >>> isinstance(result, NotchResult)
    True
    >>> isinstance(result.summary(), str)
    True

    References
    ----------
    [@kleven2013using]
    """

    def __init__(
        self,
        excess_bunching: float,
        missing_mass: float,
        marginal_buncher: float,
        elasticity: Optional[float],
        se_bunching: float,
        se_elasticity: Optional[float],
        pvalue: float,
        ci: Tuple[float, float],
        alpha: float,
        notch_point: float,
        bin_centers: np.ndarray,
        observed: np.ndarray,
        counterfactual: np.ndarray,
        n_obs: int,
        causal_result: CausalResult,
        notch_size: Optional[float] = None,
        friction_share: Optional[float] = None,
        convergence_point: Optional[float] = None,
        se_marginal_buncher: Optional[float] = None,
    ) -> None:
        self.excess_bunching = excess_bunching
        self.missing_mass = missing_mass
        self.marginal_buncher = marginal_buncher
        self.elasticity = elasticity
        self.se_bunching = se_bunching
        self.se_elasticity = se_elasticity
        self.pvalue = pvalue
        self.ci = ci
        self.alpha = alpha
        self.notch_point = notch_point
        self.bin_centers = bin_centers
        self.observed = observed
        self.counterfactual = counterfactual
        self.n_obs = n_obs
        self.causal_result = causal_result
        self.notch_size = notch_size
        self.friction_share = friction_share
        self.convergence_point = convergence_point
        self.se_marginal_buncher = se_marginal_buncher

    # ------------------------------------------------------------------
    # summary
    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Return a formatted summary table."""
        lines = [
            "=" * 65,
            "  Bunching at Notch Estimator (Kleven & Waseem 2013)",
            "=" * 65,
            f"  Notch point           : {self.notch_point:,.2f}",
            f"  Observations          : {self.n_obs:,}",
            f"  Significance level    : {self.alpha}",
            "-" * 65,
            f"  Excess bunching (B)   : {self.excess_bunching:,.2f}"
            f"   (SE = {self.se_bunching:,.2f})",
            f"  Missing mass (M)      : {self.missing_mass:,.2f}",
            f"  Marginal buncher      : {self.marginal_buncher:,.2f}",
        ]
        if self.convergence_point is not None:
            lines.append(f"  Convergence point     : {self.convergence_point:,.2f}")
        if self.friction_share is not None:
            lines.append(f"  Friction share (a)    : {self.friction_share:.4f}")

        if self.elasticity is not None:
            lines.append(
                f"  Elasticity            : {self.elasticity:.4f}"
                + (
                    f"   (SE = {self.se_elasticity:.4f})"
                    if self.se_elasticity is not None
                    else ""
                )
            )
            if self.notch_size is not None:
                lines.append(f"  Notch size (dt)       : {self.notch_size}")

        ci_lo, ci_hi = self.ci
        lines += [
            "-" * 65,
            f"  p-value               : {self.pvalue:.4f}",
            f"  {100 * (1 - self.alpha):g}% CI (B)          "
            f"  : [{ci_lo:,.2f}, {ci_hi:,.2f}]",
            "=" * 65,
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # plot
    # ------------------------------------------------------------------
    def plot(
        self,
        figsize: Tuple[float, float] = (10, 6),
        title: Optional[str] = None,
    ) -> Any:
        """
        Plot observed histogram with counterfactual overlay.

        Returns
        -------
        (fig, ax) : matplotlib figure and axes
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for plotting.")

        fig, ax = plt.subplots(figsize=figsize)

        # Bar plot of observed
        bw = np.median(np.diff(self.bin_centers)) if len(self.bin_centers) > 1 else 1
        ax.bar(
            self.bin_centers,
            self.observed,
            width=bw * 0.9,
            color="#B0C4DE",
            edgecolor="white",
            alpha=0.85,
            label="Observed",
        )

        # Counterfactual line
        ax.plot(
            self.bin_centers,
            self.counterfactual,
            color="#E74C3C",
            linewidth=2,
            label="Counterfactual",
        )

        # Shade excess bunching (below notch, observed > counterfactual)
        below = self.bin_centers <= self.notch_point
        excess_mask = below & (self.observed > self.counterfactual)
        if np.any(excess_mask):
            ax.fill_between(
                self.bin_centers[excess_mask],
                self.counterfactual[excess_mask],
                self.observed[excess_mask],
                alpha=0.4,
                color="#3498DB",
                label="Excess bunching",
            )

        # Shade missing mass (above notch, counterfactual > observed)
        above = self.bin_centers > self.notch_point
        hole_mask = above & (self.counterfactual > self.observed)
        if np.any(hole_mask):
            ax.fill_between(
                self.bin_centers[hole_mask],
                self.observed[hole_mask],
                self.counterfactual[hole_mask],
                alpha=0.4,
                color="#E74C3C",
                label="Missing mass",
            )

        # Vertical line at notch
        ax.axvline(
            self.notch_point,
            color="#2C3E50",
            linestyle="--",
            linewidth=1.5,
            label=f"Notch ({self.notch_point:,.0f})",
        )

        # Marginal buncher marker
        if self.marginal_buncher > self.notch_point:
            ax.axvline(
                self.marginal_buncher,
                color="#27AE60",
                linestyle=":",
                linewidth=1.2,
                label=f"Marginal buncher ({self.marginal_buncher:,.0f})",
            )

        ax.set_xlabel("Running variable")
        ax.set_ylabel("Count")
        ax.set_title(title or "Bunching at Notch Analysis")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig, ax

    # ------------------------------------------------------------------
    # Jupyter HTML
    # ------------------------------------------------------------------
    def _repr_html_(self) -> str:
        """Rich HTML display for Jupyter notebooks."""
        rows = [
            ("Notch point", f"{self.notch_point:,.2f}"),
            ("Excess bunching (B)", f"{self.excess_bunching:,.2f}"),
            ("Missing mass (M)", f"{self.missing_mass:,.2f}"),
            ("Marginal buncher", f"{self.marginal_buncher:,.2f}"),
        ]
        if self.elasticity is not None:
            rows.append(("Elasticity", f"{self.elasticity:.4f}"))
        rows += [
            ("SE (B)", f"{self.se_bunching:,.4f}"),
            ("p-value", f"{self.pvalue:.4f}"),
            (
                f"{100 * (1 - self.alpha):g}% CI",
                f"[{self.ci[0]:,.2f}, {self.ci[1]:,.2f}]",
            ),
            ("N", f"{self.n_obs:,}"),
        ]

        html = (
            '<div style="font-family:Helvetica Neue,Arial,sans-serif;'
            "max-width:520px;border:1px solid #E5E7EB;border-radius:8px;"
            'overflow:hidden;margin:6px 0">'
            '<div style="background:linear-gradient(135deg,#1a1a2e 0%,'
            '#16213e 100%);color:#fff;padding:12px 16px">'
            '<h3 style="margin:0;font-size:15px">Bunching at Notch</h3>'
            '<div style="font-size:11px;color:#94A3B8;margin-top:2px">'
            "Kleven &amp; Waseem (2013)</div></div>"
            '<table style="width:100%;border-collapse:collapse;'
            'font-size:13px">'
        )
        for label, val in rows:
            html += (
                f'<tr style="border-bottom:1px solid #F1F5F9">'
                f'<td style="padding:6px 14px;color:#64748B">{label}</td>'
                f'<td style="padding:6px 14px;text-align:right;'
                f'font-weight:600;color:#1a1a2e">{val}</td></tr>'
            )
        html += "</table></div>"
        return html


# ======================================================================
# Core estimation helpers
# ======================================================================


class _NotchFit(NamedTuple):
    """One pass of the estimator over a vector of bin counts."""

    excess: float  # B, over the excluded bins at or below the notch
    missing: float  # M, over the excluded bins above the notch
    upper: int  # bins above the notch that are excluded
    converged: bool  # missing mass reached the excess mass
    counterfactual: np.ndarray
    height: float  # counterfactual count in the bin ending at the notch
    friction: float  # share left in the dominated range (nan if unknown)
    response: float  # move of the marginal buncher, frictions removed
    observed_response: float  # the same without the friction correction


class _NotchDesign:
    """Bins around the notch and the polynomial fits for every upper end.

    Bin ``k`` is ``(notch + (k - 1) w, notch + k w]``: the notch is the
    closed upper end of bin 0, so people exactly at the notch, who pay the
    low rate, are on the low side.
    """

    def __init__(
        self, bins: np.ndarray, lower: int, upper: Optional[int], poly: int
    ) -> None:
        self.bins = bins
        self.below = (bins >= lower) & (bins <= 0)
        self.above = bins > 0
        self.zero = int(np.flatnonzero(bins == 0)[0])
        self.poly = poly
        self.forced = upper
        scale = float(np.abs(bins).max()) or 1.0
        self.V = np.polynomial.chebyshev.chebvander(bins / scale, poly)
        self._maps: Dict[int, np.ndarray] = {}
        if upper is None:
            self.candidates: List[int] = [
                int(u)
                for u in bins[self.above]
                if u < bins.max() and (~self._excluded(int(u))).sum() > poly + 1
            ]
        else:
            self.candidates = [upper]
        n_left = (
            int((~self._excluded(self.candidates[0])).sum()) if (self.candidates) else 0
        )
        if n_left <= poly + 1:
            raise DataInsufficient(
                "sp.notch: too few bins outside the excluded region for a "
                f"polynomial of order {poly}.",
                recovery_hint="Lower poly_order, use narrower bins or a "
                "narrower exclude_range.",
                diagnostics={"n_bins": int(len(bins)), "n_bins_used": n_left},
            )

    def _excluded(self, upper: int) -> np.ndarray:
        return np.asarray(self.below | (self.above & (self.bins <= upper)))

    def counterfactual(self, counts: np.ndarray, upper: int) -> np.ndarray:
        if upper not in self._maps:
            keep = ~self._excluded(upper)
            q, r = np.linalg.qr(self.V[keep])
            full = np.zeros((self.V.shape[1], len(self.bins)))
            full[:, keep] = np.linalg.solve(r, q.T)
            self._maps[upper] = full
        return np.asarray(self.V @ (self._maps[upper] @ counts))

    def fit(self, counts: np.ndarray, width: float, dominated: int) -> _NotchFit:
        """Kleven and Waseem's equation (13) and the search for z_U.

        ``dominated`` is the last bin of the strictly dominated range (0
        when the size of the notch is unknown).
        """
        path = []
        chosen = None
        for u in self.candidates:
            cf = self.counterfactual(counts, u)
            gap = counts - cf
            excess = float(gap[self.below].sum())
            missing = float(-gap[self.above & (self.bins <= u)].sum())
            path.append((excess, missing, u, cf))
            if self.forced is None and missing >= excess:
                # Missing mass jumps past the excess mass between two bins.
                # The last bin before the jump is kept, as bunchit does.
                chosen = path[-2] if len(path) > 1 else path[-1]
                break
        converged = chosen is not None
        if chosen is None:
            chosen = min(path, key=lambda q: abs(q[0] - q[1]))
        excess, missing, upper, cf = chosen
        height = float(cf[self.zero])
        friction = float("nan")
        if dominated > 0:
            range_ = self.above & (self.bins <= dominated)
            stay = float(cf[range_].sum())
            friction = float(counts[range_].sum()) / stay if stay > 0 else np.nan
        moved = max(excess, 0.0) * width / height if height > 0 else float("nan")
        full = moved
        if dominated > 0:
            full = moved / (1.0 - friction) if friction < 1.0 else float("nan")
        return _NotchFit(
            excess, missing, int(upper), converged, cf, height, friction, full, moved
        )


def _reduced_form_elasticity(move: float, dt: float, t0: float) -> float:
    """Elasticity with respect to the implicit marginal net-of-tax rate.

    ``move`` is the response of the marginal buncher over the notch point.
    The notch is read as a kink with the marginal rate that would cost the
    same over the interval, by the trapezoid rule: Kleven and Waseem's
    equation (12), ``move^2 / (dt / (1 - t0))``, divided by ``2 + move``.
    """
    return move**2 / (2.0 + move) / (dt / (1.0 - t0))


def _parametric_elasticity(move: float, dt: float, t0: float) -> float:
    """Solve Kleven and Waseem's equation (5) (proportional notch) for e.

    The marginal buncher with quasi-linear, iso-elastic utility is
    indifferent between the notch point and the best interior point. Zero
    when the response does not exceed the dominated range, which people
    leave at any elasticity.
    """
    if not np.isfinite(move):
        return float("nan")
    ratio = 1.0 / (1.0 + move)
    keep = 1.0 - dt / (1.0 - t0)

    def gain(e: float) -> float:
        return float(
            ratio
            - ratio ** (1.0 + 1.0 / e) / (1.0 + 1.0 / e)
            - keep ** (1.0 + e) / (1.0 + e)
        )

    if ratio >= keep:
        return 0.0
    hi = 1.0
    while gain(hi) < 0 and hi < 1e4:
        hi *= 2.0
    lo = hi / 2.0
    while gain(lo) > 0 and lo > 1e-8:
        lo /= 2.0
    if gain(lo) * gain(hi) > 0:
        return float("nan")
    return float(optimize.brentq(gain, lo, hi, xtol=1e-14, rtol=1e-13))


# ======================================================================
# Public API
# ======================================================================


def notch(
    data: pd.DataFrame,
    x: str,
    notch_point: float,
    notch_size: Optional[float] = None,
    bin_width: float = 500,
    poly_order: int = 7,
    exclude_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
    t0: float = 0.0,
    elasticity_method: str = "reduced_form",
) -> NotchResult:
    """
    Bunching at Notches estimator (Kleven & Waseem 2013).

    Estimates behavioural responses to a notch, a threshold where the
    **average** tax rate jumps, by comparing the observed distribution with
    a counterfactual polynomial.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset. The counterfactual is fitted to all of it: pass the
        rows within a window around the notch.
    x : str
        Running variable name (e.g., 'income').
    notch_point : float
        Location of the notch. People exactly at the notch are on the low-tax
        side.
    notch_size : float, optional
        Jump of the average tax rate at the notch (``t1 - t0``). Needed for
        the dominated range, the friction share and the elasticity.
    bin_width : float, default 500
        Bin width for the histogram. Bins are ``(notch + (k-1) w,
        notch + k w]``.
    poly_order : int, default 7
        Polynomial order for the counterfactual distribution.
    exclude_range : tuple of (float, float), optional
        Range around the notch left out of the counterfactual fit. The lower
        end is read off the histogram (default ``notch_point - 3 *
        bin_width``). The upper end is estimated when the range is None or
        its second element is None; a number fixes it.
    n_boot : int, default 500
        Number of bootstrap replications for standard errors. Observations
        are resampled and the upper end is estimated again in each draw.
    seed : int, default 42
        Random seed for reproducibility.
    alpha : float, default 0.05
        Significance level.
    t0 : float, default 0.0
        Average tax rate at or below the notch.
    elasticity_method : {'reduced_form', 'parametric'}, default 'reduced_form'
        ``'reduced_form'`` reads the notch as the kink that costs the same.
        ``'parametric'`` solves the indifference condition of the marginal
        buncher under quasi-linear, iso-elastic utility (equation 5 of
        Kleven and Waseem).

    Returns
    -------
    NotchResult
        Result object with excess_bunching, missing_mass, marginal_buncher,
        friction_share and elasticity (if notch_size given), bootstrap SEs,
        and methods for .summary(), .plot(), and Jupyter HTML display.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.uniform(8000, 12000, 40000)
    >>> # the average tax rate goes from 10% to 13% at 10,000; 80% of the
    >>> # people up to 10,600 move to the notch
    >>> moves = (z > 10000) & (z <= 10600) & (rng.uniform(size=40000) < 0.8)
    >>> z[moves] = 10000
    >>> df = pd.DataFrame({'income': z})
    >>> result = sp.notch(df, x='income', notch_point=10000, t0=0.10,
    ...                   notch_size=0.03, bin_width=50, poly_order=3,
    ...                   exclude_range=(9950, None), n_boot=50)
    >>> bool(abs(result.marginal_buncher - 10600) < 60)
    True
    >>> bool(abs(result.friction_share - 0.2) < 0.03)
    True
    >>> fig, ax = result.plot()  # doctest: +SKIP

    Notes
    -----
    1. Counts per bin are regressed on a polynomial, leaving out the bins
       between the lower end and an upper end ``z_U``.
    2. The excess mass ``B`` is observed minus counterfactual over the
       excluded bins at or below the notch, the missing mass ``M``
       counterfactual minus observed over those above.
    3. ``z_U`` starts at the first bin above the notch and moves up, with a
       new fit each time, until ``M`` reaches ``B``. The last bin before
       ``M`` passes ``B`` is used. A warning says so when that never
       happens (the bin where the two are closest is used) and when ``M``
       is still below half of ``B`` in that last bin.
    4. With ``notch_size``, nobody should be between the notch and ``z_D =
       notch * (1 - t0) / (1 - t0 - notch_size)``: they would consume more
       and work less at the notch. The share ``a`` still there (observed
       over counterfactual count, whole bins) measures frictions.
    5. The marginal buncher is ``notch + B * bin_width / ((1 - a) * cf)``,
       ``cf`` the counterfactual count in the bin that ends at the notch.
       Without ``notch_size`` ``a`` is set to 0, which understates the
       response when there are frictions.

    Estimates equal R ``bunching::bunchit(notch = TRUE, binv = "max",
    correct = FALSE)``. Its elasticity uses the response without the friction
    correction, reported here as ``model_info['elasticity_observed']``;
    ``elasticity`` uses the corrected one. ``model_info[
    'elasticity_convergence']`` uses ``z_U``, Kleven and Waseem's upper
    bound. No integration-constraint correction is applied.

    .. versionchanged:: 1.61.0
        The upper end of the excluded region is estimated (it was fixed at
        ``notch_point + 5 * bin_width``), the marginal buncher comes from the
        excess mass and the friction share (it was the bin where the positive
        gaps of one fixed fit added up to ``B``, and could be the last bin of
        the data), and the elasticity follows the paper (it was ``(x* - z*) /
        (z* dt)``, which is not an elasticity of any tax rate). Bins are
        aligned with the notch and closed on the right, so a mass exactly at
        the notch counts as bunching and not as part of the hole.
    """
    check_columns(data, {"x": x}, function="sp.notch")
    if elasticity_method not in ("reduced_form", "parametric"):
        raise MethodIncompatibility(
            f"sp.notch: unknown elasticity_method {elasticity_method!r}.",
            recovery_hint="Use 'reduced_form' or 'parametric'.",
        )
    if not bin_width > 0:
        raise MethodIncompatibility(
            f"sp.notch: bin_width must be positive; got {bin_width}.",
            recovery_hint="Use a width in the units of the running variable.",
        )
    has_size = notch_size is not None and notch_size > 0 and notch_point > 0
    dt = float(notch_size) if has_size and notch_size is not None else 0.0
    if has_size and not (0 <= t0 < 1 and t0 + dt < 1):
        raise MethodIncompatibility(
            f"sp.notch: tax rates t0={t0} and t0 + notch_size={t0 + dt} must "
            "lie in [0, 1).",
            recovery_hint="notch_size is the jump of the average tax rate, "
            "as a fraction.",
        )

    z = data[x].dropna().values.astype(np.float64)
    n = len(z)

    # ------------------------------------------------------------------
    # 1. Bins (notch + (k - 1) w, notch + k w]
    # ------------------------------------------------------------------
    if n == 0 or not (z.min() <= notch_point < z.max()):
        raise DataInsufficient(
            "sp.notch: the data must lie on both sides of the notch.",
            recovery_hint="Check notch_point and the units of the running " "variable.",
            diagnostics={"n": int(n)},
        )
    steps = (z - notch_point) / bin_width
    nearest = np.rint(steps)
    # a value on an edge up to rounding belongs to the bin it closes
    steps = np.where(np.abs(steps - nearest) < 1e-9, nearest, steps)
    k = np.ceil(steps).astype(int)
    if nearest.min() == steps.min() < 0:
        # A window such as z >= 8000 starts on an edge: those people open
        # the first bin instead of forming one of their own.
        k[steps == steps.min()] += 1
    k_lo = min(int(k.min()), 0)
    counts = np.bincount(k - k_lo).astype(np.float64)
    bins = np.arange(k_lo, k_lo + len(counts))
    bin_centers = notch_point + (bins - 0.5) * bin_width

    # ------------------------------------------------------------------
    # 2. Excluded region
    # ------------------------------------------------------------------
    exc_lo: float = notch_point - 3 * bin_width
    exc_hi: Optional[float] = None
    if exclude_range is not None:
        if exclude_range[0] is not None:
            exc_lo = float(exclude_range[0])
        if exclude_range[1] is not None:
            exc_hi = float(exclude_range[1])
    in_low = bins[(bin_centers >= exc_lo) & (bins <= 0)]
    lower = int(in_low.min()) if len(in_low) else 0
    upper: Optional[int] = None
    if exc_hi is not None:
        in_high = bins[(bins > 0) & (bin_centers <= exc_hi)]
        upper = int(in_high.max()) if len(in_high) else 0

    # ------------------------------------------------------------------
    # 3. Estimate
    # ------------------------------------------------------------------
    z_dom = notch_point * (1.0 - t0) / (1.0 - t0 - dt) if has_size else notch_point
    dominated = int(np.ceil((z_dom - notch_point) / bin_width - 1e-9))
    design = _NotchDesign(bins, lower, upper, poly_order)
    est = design.fit(counts, bin_width, dominated)
    cf = est.counterfactual
    z_upper = notch_point + est.upper * bin_width
    exclude_mask = design._excluded(est.upper)
    x_star = float(notch_point + est.response)

    def _elasticity(response: float) -> float:
        fn = (
            _parametric_elasticity
            if elasticity_method == "parametric"
            else _reduced_form_elasticity
        )
        return fn(response / notch_point, dt, t0)

    elasticity = _elasticity(est.response) if has_size else None

    problems = []
    if upper is None and not est.converged:
        problems.append(
            f"the missing mass above the notch ({est.missing:.1f}) never "
            f"reaches the excess mass below it ({est.excess:.1f}), so the "
            f"upper end of the excluded region ({z_upper:g}) is only where "
            "the two are closest"
        )
    if (
        upper is None
        and est.converged
        and 0 < est.excess
        and (est.missing < 0.5 * est.excess)
    ):
        problems.append(
            f"the missing mass jumps from {est.missing:.1f} past the excess "
            f"mass ({est.excess:.1f}) within one bin, so the upper end "
            f"({z_upper:g}) does not balance the two"
        )
    if est.excess <= 0:
        problems.append("there is no excess mass below the notch")
    if has_size and not est.friction < 1.0:
        problems.append(
            "the dominated range holds at least as many people as the "
            f"counterfactual (share {est.friction:.2f}), so there is no hole "
            "and the marginal buncher is not identified"
        )
    elif has_size and est.friction < 0.0:
        problems.append(
            "the counterfactual is negative above the notch (friction share "
            f"{est.friction:.2f})"
        )
    if has_size and est.friction < 1.0 and x_star < z_dom and est.excess > 0:
        problems.append(
            f"the marginal buncher ({x_star:g}) lies inside the dominated "
            f"range, which ends at {z_dom:g}"
        )
    if problems:
        warnings.warn(
            "sp.notch: "
            + "; ".join(problems)
            + ". Check `exclude_range`, `poly_order`, `notch_size`, `t0` and "
            "the range of the data passed in.",
            AssumptionWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------------
    # 4. Bootstrap standard errors: resampling observations is a
    #    multinomial draw of the bin counts
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    draws = [
        design.fit(d.astype(np.float64), bin_width, dominated)
        for d in rng.multinomial(n, counts / n, size=int(n_boot))
    ]

    def _sd(values: List[float]) -> float:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

    excess_B, missing_M = est.excess, est.missing
    se_B = _sd([d.excess for d in draws])
    se_x_star = _sd([d.response for d in draws])
    se_elast = _sd([_elasticity(d.response) for d in draws]) if has_size else None
    n_boot_unidentified = int(sum(not np.isfinite(d.response) for d in draws))

    # ------------------------------------------------------------------
    # 7. Inference
    # ------------------------------------------------------------------
    if se_B > 0:
        z_stat = excess_B / se_B
        pvalue = float(2 * sp_stats.norm.sf(abs(z_stat)))
    else:
        pvalue = float("nan")

    z_crit = sp_stats.norm.ppf(1 - alpha / 2)
    ci = (excess_B - z_crit * se_B, excess_B + z_crit * se_B)

    # ------------------------------------------------------------------
    # 8. Build CausalResult for interop
    # ------------------------------------------------------------------
    detail = pd.DataFrame(
        {
            "bin_center": bin_centers,
            "observed": counts,
            "counterfactual": cf,
            "excess": counts - cf,
            "in_excluded_region": exclude_mask,
        }
    )

    model_info: Dict[str, Any] = {
        "notch_point": notch_point,
        "notch_size": notch_size,
        "t0": t0,
        "bin_width": bin_width,
        "poly_order": poly_order,
        "exclude_range": (notch_point + (lower - 1) * bin_width, z_upper),
        "upper_estimated": upper is None,
        "upper_converged": bool(est.converged) if upper is None else None,
        "excess_bunching": excess_B,
        "excess_bunching_normalized": excess_B / est.height,
        "missing_mass": missing_M,
        "counterfactual_at_notch": est.height,
        "marginal_buncher": x_star,
        "se_marginal_buncher": se_x_star,
        "n_boot": int(n_boot),
        "n_boot_unidentified": n_boot_unidentified,
        "design": "notch",
    }
    if has_size:
        model_info.update(
            {
                "dominated_region_end": z_dom,
                "friction_share": est.friction,
                "se_friction_share": _sd([d.friction for d in draws]),
                "elasticity": elasticity,
                "elasticity_method": elasticity_method,
                "elasticity_observed": _elasticity(est.observed_response),
                "elasticity_convergence": (
                    _elasticity(z_upper - notch_point) if upper is None else None
                ),
            }
        )

    cr = CausalResult(
        method="Bunching at Notch (Kleven & Waseem 2013)",
        estimand="Excess Mass at Notch",
        estimate=float(excess_B),
        se=se_B,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="notch",
    )

    return NotchResult(
        excess_bunching=float(excess_B),
        missing_mass=float(missing_M),
        marginal_buncher=float(x_star),
        elasticity=elasticity,
        se_bunching=se_B,
        se_elasticity=se_elast,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        notch_point=notch_point,
        bin_centers=bin_centers,
        observed=counts,
        counterfactual=cf,
        n_obs=n,
        causal_result=cr,
        notch_size=notch_size,
        friction_share=est.friction if has_size else None,
        convergence_point=z_upper if upper is None else None,
        se_marginal_buncher=se_x_star,
    )


# ======================================================================
# Citation
# ======================================================================

CausalResult._CITATIONS["notch"] = (
    "@article{kleven2013using,\n"
    "  title={Using Notches to Uncover Optimization Frictions and "
    "Structural Elasticities: Theory and Evidence from Pakistan},\n"
    "  author={Kleven, Henrik Jacobsen and Waseem, Mazhar},\n"
    "  journal={The Quarterly Journal of Economics},\n"
    "  volume={128},\n"
    "  number={2},\n"
    "  pages={669--723},\n"
    "  year={2013},\n"
    "  publisher={MIT Press}\n"
    "}"
)
