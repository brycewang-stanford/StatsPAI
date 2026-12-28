"""
Unified plotting for all Synthetic Control variants.

``synthplot(result, type=...)`` auto-detects the SCM variant from
``model_info`` and dispatches to the appropriate visualisation.

Plot types
----------
* **trajectory** — treated vs synthetic outcome over time (all variants)
* **gap** — treatment effect (gap) over time (all variants)
* **both** — two-panel: trajectory on top, gap on bottom
* **weights** — horizontal bar chart of donor weights
* **placebo** — placebo distribution + treated rank
* **rmspe** — post/pre RMSPE ratio histogram (Abadie et al. 2010)
* **conformal** — period-level effects with conformal CI bands
* **staggered** — cohort-specific ATT comparison
* **factors** — latent factor loadings (gsynth only)
* **distributional** — quantile treatment effects (DiSCo only)
* **multi_outcome** — per-outcome ATT comparison
* **prediction_interval** / **pi** — effects with prediction intervals
* **sensitivity** / **loo** — multi-panel sensitivity diagnostics
* **compare** — overlay multiple ``CausalResult`` objects
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..core.results import CausalResult

# ====================================================================== #
#  Colour palette — publication-quality defaults
# ====================================================================== #

_PALETTE = {
    "treated": "#2C3E50",
    "synthetic": "#E74C3C",
    "gap_fill": "#3498DB",
    "treatment_line": "#95A5A6",
    "placebo": "#BDC3C7",
    "ci_band": "#E74C3C",
    "bar": "#3498DB",
    "cohort_colors": [
        "#E74C3C",
        "#3498DB",
        "#2ECC71",
        "#9B59B6",
        "#F39C12",
        "#1ABC9C",
        "#E67E22",
        "#34495E",
    ],
}


# ====================================================================== #
#  Main entry point
# ====================================================================== #


def synthplot(
    result: Union[CausalResult, List[CausalResult]],
    type: str = "trajectory",
    ax: Any = None,
    figsize: Optional[tuple[float, float]] = None,
    title: Optional[str] = None,
    top_n: int = 15,
    labels: Optional[List[str]] = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """
    Unified plot function for all Synthetic Control variants.

    Automatically detects the SCM variant and renders the appropriate
    visualisation. Works with results from ``synth(method=...)``,
    ``sdid()``, ``augsynth()``, ``gsynth()``, ``staggered_synth()``,
    ``conformal_synth()``, and all other variants.

    Parameters
    ----------
    result : CausalResult or list of CausalResult
        Output of any ``synth()`` variant. Pass a list for ``type='compare'``.
    type : str, default 'trajectory'
        Plot type:

        * ``'trajectory'`` — treated vs synthetic over time.
        * ``'gap'`` — effect (gap) over time.
        * ``'both'`` — two-panel: trajectory + gap.
        * ``'weights'`` — donor weight bar chart.
        * ``'placebo'`` — placebo ATT distribution.
        * ``'placebo_gap'`` — placebo gap spaghetti plot (Abadie et al. 2010).
        * ``'rmspe'`` — post/pre RMSPE ratio histogram (Abadie et al. 2010).
        * ``'conformal'`` — period-level effects + conformal CIs.
        * ``'staggered'`` — cohort-level ATT comparison.
        * ``'factors'`` — latent factor loadings (gsynth only).
        * ``'compare'`` — overlay multiple results.
    ax : matplotlib Axes, optional
        Pre-existing axes for single-panel plots.
    figsize : tuple, optional
        Figure size. Auto-selected if None.
    title : str, optional
        Override the auto-generated title.
    top_n : int, default 15
        Number of donors to show in weight plots.
    labels : list of str, optional
        Labels for ``type='compare'``.
    **kwargs
        Additional arguments passed to individual plotters. Notable:

        * ``pre_band=True`` — for ``type='trajectory'`` / ``'gap'`` /
          ``'both'``: overlay a ±1.96 × pre-RMSPE noise envelope.
        * ``pi_band=True`` — for ``type='trajectory'``: overlay the
          prediction-interval / conformal CI ribbon around the
          synthetic counterfactual when the result carries one
          (``sp.scpi`` / ``sp.conformal_synth``).

    Returns
    -------
    (fig, ax) or (fig, axes)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> result = sp.synth(
    ...     df, outcome="y", unit="unit", time="time",
    ...     treated_unit=0, treatment_time=7, method="classic",
    ...     placebo=True,
    ... )
    >>> fig, ax = sp.synthplot(result)                  # trajectory
    >>> fig, ax = sp.synthplot(result, type='gap')      # gap plot
    >>> fig, axes = sp.synthplot(result, type='both')   # two-panel
    >>> fig, ax = sp.synthplot(result, type='weights')  # donor weights
    >>> fig, ax = sp.synthplot(result, type='placebo')  # placebo dist

    Compare methods:

    >>> r2 = sp.synth(
    ...     df, outcome="y", unit="unit", time="time",
    ...     treated_unit=0, treatment_time=7, method="demeaned",
    ...     placebo=False,
    ... )
    >>> fig, ax = sp.synthplot(
    ...     [result, r2], type='compare',
    ...     labels=['Classic', 'De-meaned'],
    ... )
    """
    _ensure_matplotlib()

    type_ = type.lower().strip()

    # --- Multi-result: compare ---
    if type_ == "compare":
        results = result if isinstance(result, list) else [result]
        return _plot_compare(
            results,
            labels=labels,
            ax=ax,
            figsize=figsize or (11, 7),
            title=title,
            **kwargs,
        )

    # Single result from here
    if isinstance(result, list):
        result = result[0]

    # --- Dispatch ---
    if type_ == "both":
        return _plot_both(result, figsize=figsize or (10, 9), title=title, **kwargs)
    if type_ == "trajectory":
        return _plot_trajectory(
            result, ax=ax, figsize=figsize or (10, 6.5), title=title, **kwargs
        )
    if type_ == "gap":
        return _plot_gap(
            result, ax=ax, figsize=figsize or (10, 5), title=title, **kwargs
        )
    if type_ == "weights":
        return _plot_weights(
            result, top_n=top_n, ax=ax, figsize=figsize or (8, 5), title=title, **kwargs
        )
    if type_ in ("placebo", "placebo_dist"):
        return _plot_placebo(
            result, ax=ax, figsize=figsize or (9, 6), title=title, **kwargs
        )
    if type_ == "placebo_gap":
        return _plot_placebo_gap(
            result, ax=ax, figsize=figsize or (10, 6), title=title, **kwargs
        )
    if type_ == "conformal":
        return _plot_conformal(
            result, ax=ax, figsize=figsize or (10, 6), title=title, **kwargs
        )
    if type_ == "staggered":
        return _plot_staggered(
            result, ax=ax, figsize=figsize or (9, 6), title=title, **kwargs
        )
    if type_ in ("rmspe", "rmspe_ratio"):
        return _plot_rmspe(
            result, ax=ax, figsize=figsize or (9, 6), title=title, **kwargs
        )
    if type_ in ("factors", "loadings"):
        return _plot_factors(
            result, ax=ax, figsize=figsize or (10, 5), title=title, **kwargs
        )
    if type_ in ("distributional", "quantile_effect"):
        return _plot_distributional(
            result, ax=ax, figsize=figsize or (10, 6), title=title, **kwargs
        )
    if type_ == "multi_outcome":
        return _plot_multi_outcome(
            result, ax=ax, figsize=figsize or (10, 6), title=title, **kwargs
        )
    if type_ in ("prediction_interval", "pi"):
        return _plot_prediction_interval(
            result, ax=ax, figsize=figsize or (10, 6), title=title, **kwargs
        )
    if type_ in ("sensitivity", "loo"):
        return _plot_sensitivity(
            result, ax=ax, figsize=figsize or (10, 8), title=title, **kwargs
        )

    raise ValueError(
        f"Unknown plot type {type_!r}. Choose from: 'trajectory', 'gap', "
        f"'both', 'weights', 'placebo', 'placebo_gap', 'rmspe', 'conformal', "
        f"'staggered', 'factors', 'compare', 'distributional', "
        f"'multi_outcome', 'prediction_interval', 'sensitivity'."
    )


# ====================================================================== #
#  Data extraction — normalise model_info across all variants
# ====================================================================== #


# The ~20 estimators behind ``sp.synth(method=...)`` do not agree on what
# they call the two series inside ``trajectory`` / ``effects_by_period``:
# gsynth/cluster say ``treated`` + ``synthetic``, bsts says ``observed`` +
# ``counterfactual``, fdid/kernel/kernel_ridge/bayesian say ``treated`` +
# ``counterfactual``. The plotting layer used to hard-code one spelling per
# branch, so ``sp.synth_compare(...).plot()`` raised ``KeyError`` as soon as
# a method using the other spelling was in the pool — which the DEFAULT
# method list always is. Resolve the alias here instead of renaming any
# estimator's output column: that would be a breaking change for anyone
# reading these frames directly (CLAUDE.md §12).
_TREATED_COLS = ("treated", "observed")
_SYNTH_COLS = ("synthetic", "counterfactual")


def _column(frame: Any, *names: str) -> np.ndarray:
    """Return the first present column among ``names`` as an ndarray."""
    for name in names:
        if name in frame:
            col = frame[name]
            return col.values if hasattr(col, "values") else np.asarray(col)
    raise KeyError(
        f"none of {names!r} found in trajectory frame; got "
        f"{list(getattr(frame, 'columns', frame))}"
    )


def _extract_trajectories(
    result: CausalResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """
    Extract (times, Y_treated, Y_synth, treatment_time, label) from
    any SCM variant's CausalResult.
    """
    mi = result.model_info

    # --- Classic / demeaned / robust / conformal ---
    if "gap_table" in mi:
        gt = mi["gap_table"]
        return (
            gt["time"].values,
            gt["treated"].values,
            gt["synthetic"].values,
            mi.get("treatment_time"),
            mi.get("treated_unit", "Treated"),
        )

    # --- SDID ---
    if "Y_obs" in mi and isinstance(mi["Y_obs"], pd.Series):
        return (
            np.array(mi["all_times"]),
            mi["Y_obs"].values,
            mi["Y_synth"].values,
            mi.get("treat_time"),
            (
                str(mi.get("treated_units", ["Treated"])[0])
                if isinstance(mi.get("treated_units"), list)
                else "Treated"
            ),
        )

    # --- GSynth / BSTS ---
    if "trajectory" in mi:
        tj = mi["trajectory"]
        return (
            _column(tj, "time"),
            _column(tj, *_TREATED_COLS),
            _column(tj, *_SYNTH_COLS),
            mi.get("treatment_time"),
            mi.get("treated_unit", "Treated"),
        )

    # --- Augmented ---
    if "effects_by_period" in mi and "Y_synth" not in mi:
        ep = mi["effects_by_period"]
        return (
            _column(ep, "time"),
            _column(ep, *_TREATED_COLS),
            _column(ep, *_SYNTH_COLS),
            mi.get("treatment_time"),
            mi.get("treated_unit", "Treated"),
        )

    # --- Fallback: raw arrays ---
    if "Y_treated" in mi and "Y_synth" in mi:
        return (
            np.array(mi["times"]),
            np.asarray(mi["Y_treated"]),
            np.asarray(mi["Y_synth"]),
            mi.get("treatment_time"),
            mi.get("treated_unit", "Treated"),
        )

    raise ValueError(
        "Cannot extract trajectory data from this result"
    )  # pragma: no cover


def _extract_weights(result: CausalResult) -> tuple[np.ndarray, np.ndarray]:
    """Extract (unit_names, weights) as sorted arrays."""
    mi = result.model_info

    # DataFrame with 'unit' and 'weight' columns
    for key in ("weights", "unit_weights"):
        w = mi.get(key)
        if isinstance(w, pd.DataFrame) and "weight" in w.columns:
            w = w[w["weight"].abs() > 1e-6].copy()
            w = w.sort_values("weight", ascending=False, key=abs)
            return w["unit"].values, w["weight"].values

    # Dict
    if isinstance(mi.get("weights"), dict):
        items = sorted(mi["weights"].items(), key=lambda x: abs(x[1]), reverse=True)
        items = [(k, v) for k, v in items if abs(v) > 1e-6]
        if items:
            return (
                np.array([k for k, v in items]),
                np.array([v for k, v in items]),
            )

    raise ValueError("No weight data found in this result")  # pragma: no cover


# ====================================================================== #
#  Individual plotters
# ====================================================================== #


def _plot_trajectory(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6.5),
    title: Optional[str] = None,
    *,
    pi_band: bool = False,
    pre_band: bool = False,
    **kw: Any,
) -> tuple[Any, Any]:
    """Treated-vs-synthetic trajectory plot.

    Parameters
    ----------
    pi_band : bool, default False
        Overlay the prediction-interval / conformal CI band on the
        synthetic counterfactual when the result carries
        ``period_results`` with ``pi_lower`` / ``pi_upper`` columns
        (e.g. ``sp.scpi`` per Cattaneo, Feng & Titiunik 2021;
        ``sp.conformal_synth`` per Chernozhukov, Wüthrich & Zhu 2021).
    pre_band : bool, default False
        Overlay a ±1.96 × pre-treatment RMSPE band around the synthetic
        counterfactual. Useful for visualising whether post-period gaps
        exceed the noise envelope implied by the pre-period fit
        (the convention popularised by Abadie, Diamond & Hainmueller
        2010, §III).
    """
    import matplotlib.pyplot as plt

    times, y_tr, y_syn, t_time, label = _extract_trajectories(result)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # --- pre-treatment equivalence band (drawn under everything) ---
    if pre_band:
        from .exports import _pre_rmspe

        pre = _pre_rmspe(result)
        if not np.isnan(pre):
            band = 1.96 * pre
            ax.fill_between(
                times,
                np.asarray(y_syn) - band,
                np.asarray(y_syn) + band,
                alpha=0.10,
                color=_PALETTE["gap_fill"],
                label=r"$\pm 1.96 \times$pre-RMSPE",
                zorder=1,
            )

    # --- prediction-interval band around synthetic (post period) ---
    if pi_band:
        mi = result.model_info
        pr = mi.get("period_results")
        if (
            isinstance(pr, pd.DataFrame)
            and "pi_lower" in pr.columns
            and "pi_upper" in pr.columns
        ):
            pi_times = np.asarray(pr["time"].values)
            time_to_idx = {t: i for i, t in enumerate(times)}
            keep = np.array([t in time_to_idx for t in pi_times])
            if keep.any():
                pi_times_use = pi_times[keep]
                yt_at = np.array([y_tr[time_to_idx[t]] for t in pi_times_use])
                pi_lo = pr["pi_lower"].to_numpy()[keep]
                pi_hi = pr["pi_upper"].to_numpy()[keep]
                level_pct = f"{(1 - getattr(result, 'alpha', 0.05)) * 100:g}"
                ax.fill_between(
                    pi_times_use,
                    yt_at - pi_hi,  # lower bound on synthetic
                    yt_at - pi_lo,  # upper bound on synthetic
                    alpha=0.18,
                    color=_PALETTE["ci_band"],
                    label=f"{level_pct}% PI on counterfactual",
                    zorder=2,
                )

    ax.plot(
        times,
        y_tr,
        color=_PALETTE["treated"],
        linewidth=2.2,
        label=str(label),
        zorder=3,
    )
    ax.plot(
        times,
        y_syn,
        color=_PALETTE["synthetic"],
        linewidth=2.2,
        linestyle="--",
        label="Synthetic",
        zorder=3,
    )

    # Shade post-treatment gap
    if t_time is not None:
        post = np.array([t >= t_time for t in times])
        if post.any() and not pi_band:
            ax.fill_between(
                np.asarray(times)[post],
                y_tr[post],
                y_syn[post],
                alpha=0.12,
                color=_PALETTE["ci_band"],
                label="Treatment effect",
                zorder=2,
            )
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    # SDID time weight shading
    mi = result.model_info
    if mi.get("estimator") == "sdid" and "time_weights" in mi:
        tw = mi["time_weights"]
        pre_t = mi["pre_times"]
        max_w = tw.max() if tw.max() > 0 else 1
        for t_val, w_val in zip(pre_t, tw.values):
            ax.axvspan(
                t_val - 0.4, t_val + 0.4, alpha=0.06 * (w_val / max_w), color="blue"
            )

    att = result.estimate
    method_short = _method_short_label(result)
    ax.set_title(title or f"{method_short}: ATT = {att:.3f}", fontsize=13)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Outcome", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_gap(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 5),
    title: Optional[str] = None,
    *,
    pre_band: bool = False,
    **kw: Any,
) -> tuple[Any, Any]:
    """Treatment-effect (gap) plot.

    Parameters
    ----------
    pre_band : bool, default False
        Overlay a ±1.96 × pre-treatment RMSPE band around zero. Used as
        a quick visual sanity check: if the post-period gap exits this
        envelope the effect is meaningfully larger than the typical
        pre-period prediction error.
    """
    import matplotlib.pyplot as plt

    times, y_tr, y_syn, t_time, label = _extract_trajectories(result)
    gap = y_tr - y_syn

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if pre_band:
        from .exports import _pre_rmspe

        pre = _pre_rmspe(result)
        if not np.isnan(pre):
            band = 1.96 * pre
            ax.fill_between(
                times,
                -band,
                band,
                alpha=0.10,
                color=_PALETTE["gap_fill"],
                label=r"$\pm 1.96 \times$pre-RMSPE",
                zorder=1,
            )

    ax.plot(times, gap, color=_PALETTE["treated"], linewidth=2, zorder=3)
    ax.fill_between(times, 0, gap, alpha=0.12, color=_PALETTE["gap_fill"], zorder=2)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)

    if t_time is not None:
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    # Conformal / scpi: per-period CI / PI bands when present
    mi = result.model_info
    pr = mi.get("period_results")
    if isinstance(pr, pd.DataFrame):
        cols = pr.columns
        lo_col = next(
            (c for c in ("ci_lower", "pi_lower", "lower") if c in cols),
            None,
        )
        hi_col = next(
            (c for c in ("ci_upper", "pi_upper", "upper") if c in cols),
            None,
        )
        if lo_col is not None and hi_col is not None:
            band_label = "Conformal CI" if "ci_lower" in cols else "Prediction interval"
            level_pct = f"{(1 - getattr(result, 'alpha', 0.05)) * 100:g}"
            ax.fill_between(
                pr["time"].values,
                pr[lo_col].values,
                pr[hi_col].values,
                alpha=0.15,
                color=_PALETTE["ci_band"],
                label=f"{level_pct}% {band_label}",
                zorder=2,
            )
            ax.legend(fontsize=9, frameon=False)

    method_short = _method_short_label(result)
    ax.set_title(
        title or f"{method_short}: Gap (ATT = {result.estimate:.3f})",
        fontsize=13,
    )
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Gap (Treated - Synthetic)", fontsize=11)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_both(
    result: CausalResult,
    figsize: tuple[float, float] = (10, 9),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1.2, 1]}
    )

    _plot_trajectory(result, ax=axes[0], **kw)
    _plot_gap(result, ax=axes[1], **kw)

    # Remove duplicate x-label on top panel
    axes[0].set_xlabel("")

    if title:
        fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    return fig, axes


def _plot_weights(
    result: CausalResult,
    top_n: int = 15,
    ax: Any = None,
    figsize: tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    names, weights = _extract_weights(result)

    # Limit to top_n
    if len(names) > top_n:
        names = names[:top_n]
        weights = weights[:top_n]

    # Sort ascending for horizontal bar
    order = np.argsort(np.abs(weights))
    names = names[order]
    weights = weights[order]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    colors = [_PALETTE["bar"] if w >= 0 else "#E74C3C" for w in weights]
    ax.barh(
        [str(n) for n in names], weights, color=colors, edgecolor="white", linewidth=0.5
    )
    ax.axvline(x=0, color="gray", linewidth=0.5, zorder=0)
    ax.set_xlabel("Weight", fontsize=11)

    method_short = _method_short_label(result)
    ax.set_title(title or f"Donor Weights ({method_short})", fontsize=13)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_placebo(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (9, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Placebo ATT distribution: histogram + treated unit marker."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    placebos = mi.get("placebo_atts") or mi.get("placebo_distribution")
    if placebos is None:
        raise ValueError(  # pragma: no cover
            "No placebo data. Run with placebo=True to generate."
        )
    placebos = np.asarray(placebos)
    att = result.estimate

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Histogram
    n_bins = min(max(len(placebos) // 2, 8), 30)
    ax.hist(
        placebos,
        bins=n_bins,
        color=_PALETTE["placebo"],
        edgecolor="white",
        alpha=0.7,
        label="Placebo ATTs",
        zorder=2,
    )

    # Treated unit line
    ax.axvline(
        x=att,
        color=_PALETTE["synthetic"],
        linewidth=2.5,
        linestyle="--",
        label=f"Treated: {att:.3f}",
        zorder=3,
    )

    # Rank annotation
    rank = int(np.sum(np.abs(placebos) >= abs(att))) + 1
    total = len(placebos) + 1
    ax.annotate(
        f"Rank: {rank}/{total}\np = {result.pvalue:.3f}",
        xy=(att, ax.get_ylim()[1] * 0.85),
        fontsize=10,
        fontweight="bold",
        ha="left" if att > np.median(placebos) else "right",
        color=_PALETTE["synthetic"],
    )

    method_short = _method_short_label(result)
    ax.set_title(title or f"Placebo Distribution ({method_short})", fontsize=13)
    ax.set_xlabel("ATT", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_placebo_gap(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6),
    title: Optional[str] = None,
    rmspe_threshold: Optional[float] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """
    Spaghetti plot: all placebo gap paths overlaid with treated gap.

    This is the standard visualisation from Abadie, Diamond & Hainmueller
    (2010, Figure 4). Each grey line is one placebo unit's gap path;
    the treated unit is highlighted in bold.

    Parameters
    ----------
    rmspe_threshold : float, optional
        Exclude placebos whose pre-treatment RMSPE exceeds this multiple
        of the treated unit's pre-RMSPE. Abadie (2010) recommends 2.
    """
    import matplotlib.pyplot as plt

    times, y_tr, y_syn, t_time, label = _extract_trajectories(result)
    gap = y_tr - y_syn
    mi = result.model_info

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Full placebo gap trajectories (if stored)
    placebo_gaps = mi.get("placebo_gaps")
    if placebo_gaps is not None and placebo_gaps.shape[1] > 0:
        # Optional: filter by pre-RMSPE ratio
        keep = np.ones(placebo_gaps.shape[1], dtype=bool)
        if rmspe_threshold is not None:
            treated_pre_mspe = mi.get("pre_treatment_mspe", 0)
            treated_pre_rmspe = np.sqrt(treated_pre_mspe) if treated_pre_mspe > 0 else 0
            placebo_pre_mspes = mi.get("placebo_pre_mspes", [])
            if placebo_pre_mspes and treated_pre_rmspe > 0:
                for j, pm in enumerate(placebo_pre_mspes):
                    if np.sqrt(pm) > rmspe_threshold * treated_pre_rmspe:
                        keep[j] = False

        n_shown = int(keep.sum())
        for j in range(placebo_gaps.shape[1]):
            if not keep[j]:
                continue  # pragma: no cover
            ax.plot(
                times,
                placebo_gaps[:, j],
                color=_PALETTE["placebo"],
                linewidth=0.7,
                alpha=0.4,
                zorder=1,
            )

        # Label for legend
        ax.plot(
            [],
            [],
            color=_PALETTE["placebo"],
            linewidth=0.7,
            alpha=0.4,
            label=f"Placebos (n={n_shown})",
        )
    else:
        # Fallback: show quantile bands from scalar ATTs
        placebos = mi.get("placebo_atts") or mi.get("placebo_distribution")
        if placebos is not None:
            placebos = np.asarray(placebos)
            q25, q75 = np.quantile(placebos, 0.25), np.quantile(placebos, 0.75)
            ax.axhspan(
                q25,
                q75,
                alpha=0.08,
                color=_PALETTE["placebo"],
                label="Placebo IQR",
                zorder=1,
            )

    # Treated gap on top
    ax.plot(
        times, gap, color=_PALETTE["treated"], linewidth=2.5, label=str(label), zorder=3
    )

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    if t_time is not None:
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    method_short = _method_short_label(result)
    suffix = ""
    if rmspe_threshold is not None:
        suffix = f" (pre-RMSPE ≤ {rmspe_threshold}×)"
    ax.set_title(title or f"Placebo Gaps ({method_short}){suffix}", fontsize=13)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Gap (Treated - Synthetic)", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_rmspe(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (9, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """
    RMSPE ratio histogram: post-RMSPE / pre-RMSPE distribution.

    Standard inference visualisation from Abadie, Diamond & Hainmueller
    (2010). Shows the treated unit's rank in the placebo distribution.
    """
    import matplotlib.pyplot as plt

    mi = result.model_info
    placebo_ratios = mi.get("placebo_ratios")
    treated_ratio = mi.get("treated_ratio")

    if placebo_ratios is None or treated_ratio is None:
        raise ValueError(  # pragma: no cover
            "No RMSPE ratio data. Run with placebo=True to generate."
        )

    placebo_ratios = np.asarray(placebo_ratios)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    n_bins = min(max(len(placebo_ratios) // 2, 8), 30)

    ax.hist(
        placebo_ratios,
        bins=n_bins,
        color=_PALETTE["placebo"],
        edgecolor="white",
        alpha=0.7,
        label="Placebos",
        zorder=2,
    )
    ax.axvline(
        x=treated_ratio,
        color=_PALETTE["synthetic"],
        linewidth=2.5,
        linestyle="--",
        label=f"Treated: {treated_ratio:.2f}",
        zorder=3,
    )

    # Rank annotation
    rank = int(np.sum(placebo_ratios >= treated_ratio)) + 1
    total = len(placebo_ratios) + 1
    ax.annotate(
        f"Rank: {rank}/{total}\np = {result.pvalue:.3f}",
        xy=(treated_ratio, ax.get_ylim()[1] * 0.85),
        fontsize=10,
        fontweight="bold",
        ha="left" if treated_ratio > np.median(placebo_ratios) else "right",
        color=_PALETTE["synthetic"],
    )

    method_short = _method_short_label(result)
    ax.set_title(
        title or f"RMSPE Ratio Distribution ({method_short})",
        fontsize=13,
    )
    ax.set_xlabel("Post-RMSPE / Pre-RMSPE", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_conformal(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Period-level effects with conformal confidence intervals."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    pr = mi.get("period_results")
    if pr is None:
        raise ValueError(  # pragma: no cover
            "No conformal period_results. Use inference='conformal'."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    times = pr["time"].values
    effects = pr["effect"].values
    ci_lo = pr["ci_lower"].values
    ci_hi = pr["ci_upper"].values
    pvals = pr["pvalue"].values

    # Effect line + markers coloured by significance
    sig = pvals < result.alpha
    ax.plot(times, effects, color=_PALETTE["treated"], linewidth=2, zorder=3)
    ax.scatter(
        times[sig],
        effects[sig],
        color=_PALETTE["synthetic"],
        s=50,
        zorder=4,
        label=f"p < {result.alpha}",
    )
    ax.scatter(
        times[~sig],
        effects[~sig],
        color=_PALETTE["placebo"],
        s=50,
        zorder=4,
        label=f"p \u2265 {result.alpha}",
    )

    # CI band
    ax.fill_between(
        times,
        ci_lo,
        ci_hi,
        alpha=0.15,
        color=_PALETTE["ci_band"],
        label=f"{(1 - result.alpha) * 100:g}% Conformal CI",
    )

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)

    ax.set_title(
        title or f"Conformal Inference: ATT = {result.estimate:.3f}",
        fontsize=13,
    )
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Treatment Effect", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_staggered(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (9, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Cohort-level ATT comparison for staggered adoption."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    cohort_df = mi.get("cohort_effects")
    unit_df = mi.get("unit_effects")

    if cohort_df is None and unit_df is None:
        raise ValueError(  # pragma: no cover
            "No staggered cohort data. Use method='staggered'."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if cohort_df is not None and len(cohort_df) > 0:
        colors = _PALETTE["cohort_colors"]
        cohort_times = cohort_df["cohort_time"].values
        cohort_atts = cohort_df["att"].values

        # Bar chart of cohort ATTs
        bar_colors = [colors[i % len(colors)] for i in range(len(cohort_times))]
        ax.bar(
            [str(t) for t in cohort_times],
            cohort_atts,
            color=bar_colors,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )

        # Add unit-level jitter points if available
        if unit_df is not None:
            for i, (ct, _) in enumerate(zip(cohort_times, cohort_atts)):
                units = unit_df[unit_df["cohort_time"] == ct]
                x_jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(units))
                ax.scatter(
                    i + x_jitter,
                    units["att"].values,
                    color="white",
                    edgecolor=bar_colors[i],
                    s=40,
                    linewidth=1.2,
                    zorder=4,
                )

        # Overall ATT line
        ax.axhline(
            y=result.estimate,
            color=_PALETTE["treated"],
            linestyle="--",
            linewidth=1.5,
            zorder=2,
            label=f"Overall ATT = {result.estimate:.3f}",
        )

        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, zorder=1)
        ax.set_xlabel("Cohort (adoption time)", fontsize=11)
        ax.set_ylabel("ATT", fontsize=11)
    else:
        # Fallback: just unit-level
        assert unit_df is not None
        ax.barh(
            unit_df["unit"].astype(str),
            unit_df["att"],
            color=_PALETTE["bar"],
        )
        ax.axvline(
            x=result.estimate,
            color=_PALETTE["treated"],
            linestyle="--",
            linewidth=1.5,
            label=f"Overall ATT = {result.estimate:.3f}",
        )
        ax.set_xlabel("ATT", fontsize=11)

    ax.set_title(title or "Staggered SCM: Cohort Effects", fontsize=13)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_factors(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 5),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Latent factor time paths for gsynth."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    F_pre = mi.get("factors_pre")
    F_post = mi.get("factors_post")

    if F_pre is None or F_post is None:
        raise ValueError("No factor data. Use method='gsynth'.")  # pragma: no cover

    F_pre_arr = np.asarray(F_pre)
    F_post_arr = np.asarray(F_post)
    n_factors = F_pre_arr.shape[1]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Combine pre + post factors
    all_times = mi.get(
        "times",
        np.arange(F_pre_arr.shape[0] + F_post_arr.shape[0]),
    )

    colors = _PALETTE["cohort_colors"]
    for k in range(n_factors):
        F_all = np.concatenate([F_pre_arr[:, k], F_post_arr[:, k]])
        ax.plot(
            all_times,
            F_all,
            color=colors[k % len(colors)],
            linewidth=1.8,
            label=f"Factor {k + 1}",
            zorder=3,
        )

    t_time = mi.get("treatment_time")
    if t_time is not None:
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    ax.set_title(title or f"Latent Factors ({n_factors})", fontsize=13)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Factor Value", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_compare(
    results: List[CausalResult],
    labels: Optional[List[str]] = None,
    ax: Any = None,
    figsize: tuple[float, float] = (11, 7),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Overlay treated vs synthetic for multiple methods."""
    import matplotlib.pyplot as plt

    if labels is None:
        labels = [_method_short_label(r) for r in results]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    colors = _PALETTE["cohort_colors"]
    t_time = None
    y_treated = None

    for i, (res, lab) in enumerate(zip(results, labels)):
        times, y_tr, y_syn, tt, unit_label = _extract_trajectories(res)

        # Plot treated line only once
        if y_treated is None:
            ax.plot(
                times,
                y_tr,
                color=_PALETTE["treated"],
                linewidth=2.5,
                label=str(unit_label),
                zorder=4,
            )
            y_treated = y_tr
            t_time = tt

        # Plot each synthetic
        c = colors[i % len(colors)]
        att = res.estimate
        ax.plot(
            times,
            y_syn,
            color=c,
            linewidth=1.8,
            linestyle="--",
            label=f"{lab} (ATT={att:.2f})",
            zorder=3,
        )

    if t_time is not None:
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    ax.set_title(title or "Method Comparison", fontsize=13)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Outcome", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="best")
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


# ====================================================================== #
#  Helpers
# ====================================================================== #


def _method_short_label(result: CausalResult) -> str:
    """Extract a short method label from the result."""
    mi = result.model_info
    # Check common keys
    if mi.get("variant"):
        v = mi["variant"]
        labels = {
            "demeaned": "De-meaned SCM",
            "detrended": "De-trended SCM",
            "unconstrained": "Unconstrained SCM",
            "elastic_net": "Elastic-Net SCM",
            "penalized": "Penalized SCM",
        }
        return str(labels.get(v, v))
    if mi.get("estimator_label"):
        return str(mi["estimator_label"])
    if mi.get("inference_method") == "conformal":
        return "Conformal SCM"
    if mi.get("n_factors") is not None:
        return f"GSynth ({mi['n_factors']}F)"
    if mi.get("n_cohorts") is not None:
        return "Staggered SCM"
    if "model_type" in mi and "Augmented" in str(mi["model_type"]):
        return "Augmented SCM"

    # Fallback: parse result.method
    m = result.method
    if "Demeaned" in m or "De-meaned" in m:
        return "De-meaned SCM"
    if "De-trended" in m or "Detrended" in m:
        return "De-trended SCM"
    if "Unconstrained" in m:
        return "Unconstrained SCM"
    if "Augmented" in m:
        return "Augmented SCM"
    if "Generalized" in m:
        return "GSynth"
    if "Staggered" in m:
        return "Staggered SCM"
    if "Conformal" in m:
        return "Conformal SCM"
    if "SDID" in m or "Synthetic Difference" in m:
        return "SDID"
    if "Matrix Completion" in m:
        return "MC-SCM"
    if "Distributional" in m:
        return "DiSCo"
    if "Multiple Outcomes" in m or "Multi-Outcome" in m:
        return "Multi-Outcome SCM"
    if "Prediction Interval" in m:
        return "SCPI"
    return "SCM"


def _plot_distributional(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Distributional treatment effects across quantiles."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    qe = mi.get("quantile_effects")
    if qe is None:
        raise ValueError(
            "No quantile_effects. Use discos() result."
        )  # pragma: no cover

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    taus = qe["quantile"].values
    effects = qe["effect"].values

    ax.plot(taus, effects, color=_PALETTE["treated"], linewidth=2.2, zorder=3)

    if "ci_lower" in qe.columns and "ci_upper" in qe.columns:
        ax.fill_between(
            taus,
            qe["ci_lower"].values,
            qe["ci_upper"].values,
            alpha=0.15,
            color=_PALETTE["ci_band"],
            label=f"{(1 - result.alpha) * 100:g}% CI",
            zorder=2,
        )

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_xlabel("Quantile (τ)", fontsize=11)
    ax.set_ylabel("Distributional Treatment Effect", fontsize=11)
    ax.set_title(
        title or f"Distributional Effects (avg = {result.estimate:.3f})",
        fontsize=13,
    )
    if "ci_lower" in qe.columns:
        ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_multi_outcome(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Per-outcome ATT comparison for multi-outcome SCM."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    oe = mi.get("per_outcome_effects")
    if oe is None:
        raise ValueError(
            "No per_outcome_effects. Use multi_outcome_synth() result."
        )  # pragma: no cover

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    colors = _PALETTE["cohort_colors"]
    outcomes = oe["outcome"].values
    atts = oe["att"].values
    ses = oe.get("se", pd.Series(np.zeros(len(atts)))).values

    y_pos = np.arange(len(outcomes))
    bar_colors = [colors[i % len(colors)] for i in range(len(outcomes))]

    ax.barh(
        y_pos,
        atts,
        xerr=1.96 * ses,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5,
        capsize=4,
        zorder=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(outcomes, fontsize=10)
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(
        x=result.estimate,
        color=_PALETTE["treated"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        zorder=2,
        label=f"Overall: {result.estimate:.3f}",
    )
    ax.set_xlabel("ATT", fontsize=11)
    ax.set_title(title or "Multi-Outcome SCM: Per-Outcome Effects", fontsize=13)
    ax.legend(fontsize=9.5, frameon=False)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_prediction_interval(
    result: CausalResult,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 6),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Period-level effects with prediction intervals."""
    import matplotlib.pyplot as plt

    mi = result.model_info
    pr = mi.get("period_results")
    if pr is None:
        # Fallback to gap_table
        pr = mi.get("gap_table")
        if pr is None:
            raise ValueError("No period_results or gap_table.")  # pragma: no cover

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    times = pr["time"].values
    effects = pr.get("effect", pr.get("gap")).values

    ax.plot(
        times,
        effects,
        color=_PALETTE["treated"],
        linewidth=2.2,
        marker="o",
        markersize=4,
        zorder=3,
    )

    # Prediction interval bands
    if "pi_lower" in pr.columns and "pi_upper" in pr.columns:
        ax.fill_between(
            times,
            pr["pi_lower"].values,
            pr["pi_upper"].values,
            alpha=0.12,
            color=_PALETTE["ci_band"],
            label=f"{(1 - result.alpha) * 100:g}% PI",
            zorder=2,
        )
        ax.legend(fontsize=9.5, frameon=False)

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)

    t_time = mi.get("treatment_time")
    if t_time is not None:
        ax.axvline(
            x=t_time,
            color=_PALETTE["treatment_line"],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            zorder=1,
        )

    method_short = _method_short_label(result)
    ax.set_title(
        title or f"{method_short}: ATT = {result.estimate:.3f}",
        fontsize=13,
    )
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Treatment Effect", fontsize=11)
    _clean_spines(ax)
    fig.tight_layout()
    return fig, ax


def _plot_sensitivity(
    result: Any,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 8),
    title: Optional[str] = None,
    **kw: Any,
) -> tuple[Any, Any]:
    """Multi-panel sensitivity analysis plot."""
    import matplotlib.pyplot as plt

    # result here is a dict from synth_sensitivity(), not a CausalResult
    if isinstance(result, dict):
        sens = result
    elif hasattr(result, "model_info"):
        sens = result.model_info.get("sensitivity")
        if sens is None:
            raise ValueError(
                "No sensitivity data. Use synth_sensitivity() result."
            )  # pragma: no cover
    else:
        raise ValueError("Expected dict from synth_sensitivity()")  # pragma: no cover

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Panel 1: LOO ATT distribution
    loo = sens.get("loo")
    if loo is not None and len(loo) > 0:
        loo_atts = loo["att"].values if isinstance(loo, pd.DataFrame) else np.array(loo)
        axes[0, 0].hist(
            loo_atts,
            bins=min(len(loo_atts), 20),
            color=_PALETTE["bar"],
            edgecolor="white",
            alpha=0.7,
        )
        if "original_att" in sens:
            axes[0, 0].axvline(
                x=sens["original_att"],
                color=_PALETTE["synthetic"],
                linewidth=2,
                linestyle="--",
                label="Original ATT",
            )
            axes[0, 0].legend(fontsize=8, frameon=False)
        axes[0, 0].set_title("Leave-One-Out ATTs", fontsize=11)
        axes[0, 0].set_xlabel("ATT", fontsize=9)
    _clean_spines(axes[0, 0])

    # Panel 2: Time placebos
    tp = sens.get("time_placebos") or sens.get("time_placebo")
    if tp is not None and len(tp) > 0:
        if isinstance(tp, pd.DataFrame):
            axes[0, 1].bar(
                tp["placebo_time"].astype(str),
                tp["att"],
                color=_PALETTE["placebo"],
                edgecolor="white",
            )
        axes[0, 1].axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        axes[0, 1].set_title("Time Placebo ATTs", fontsize=11)
        axes[0, 1].set_xlabel("Placebo Treatment Time", fontsize=9)
        axes[0, 1].tick_params(axis="x", rotation=45, labelsize=7)
    _clean_spines(axes[0, 1])

    # Panel 3: Donor pool ATT distribution
    dp = sens.get("donor_pool") or sens.get("donor_sensitivity")
    if dp is not None and len(dp) > 0:
        dp_atts = dp["att"].values if isinstance(dp, pd.DataFrame) else np.array(dp)
        axes[1, 0].hist(
            dp_atts,
            bins=min(len(dp_atts), 25),
            color=_PALETTE["gap_fill"],
            edgecolor="white",
            alpha=0.7,
        )
        if "original_att" in sens:
            axes[1, 0].axvline(
                x=sens["original_att"],
                color=_PALETTE["synthetic"],
                linewidth=2,
                linestyle="--",
            )
        axes[1, 0].set_title("Donor Pool Sensitivity", fontsize=11)
        axes[1, 0].set_xlabel("ATT", fontsize=9)
    _clean_spines(axes[1, 0])

    # Panel 4: RMSPE-filtered p-values
    rp = sens.get("rmspe_filter")
    if rp is not None and len(rp) > 0:
        if isinstance(rp, pd.DataFrame):
            axes[1, 1].plot(
                rp["threshold"],
                rp["pvalue"],
                color=_PALETTE["treated"],
                linewidth=2,
                marker="o",
                markersize=5,
            )
            axes[1, 1].axhline(
                y=0.05, color="gray", linestyle="--", linewidth=0.8, label="p = 0.05"
            )
            axes[1, 1].axhline(
                y=0.10, color="gray", linestyle=":", linewidth=0.8, label="p = 0.10"
            )
            axes[1, 1].legend(fontsize=8, frameon=False)
        axes[1, 1].set_title("RMSPE-Filtered P-values", fontsize=11)
        axes[1, 1].set_xlabel("Pre-RMSPE Threshold (×treated)", fontsize=9)
        axes[1, 1].set_ylabel("P-value", fontsize=9)
    _clean_spines(axes[1, 1])

    fig.suptitle(title or "Synthetic Control Sensitivity Analysis", fontsize=14)
    fig.tight_layout()
    return fig, axes


def _clean_spines(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ensure_matplotlib() -> None:
    try:
        import importlib

        importlib.import_module("matplotlib")
    except ImportError:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "matplotlib is required for plotting. " "Install: pip install matplotlib"
        )
