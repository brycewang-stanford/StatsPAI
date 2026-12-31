"""R ``modelsummary`` compatibility surface — thin facade over :func:`regtable`.

Historically this module shipped its own ~700-line renderer pipeline
(``_build_coef_rows`` / ``_build_stat_rows`` / ``_to_text`` /
``_to_latex`` / ``_to_html`` / ``_to_excel`` / ``_to_word`` …) that
re-implemented coefficient extraction, star formatting, three-line
table styling and every export format — duplicating code already
maintained by :func:`statspai.output.regtable`.

In the PR-B output consolidation (see
``docs/rfc/output_pr_b_consolidation.md``) we collapse the module to a
thin facade that translates R-flavoured kwargs and forwards to
:func:`regtable`. The user-visible API (``modelsummary`` function name
and parameter spelling) is preserved; the *rendered output* now matches
:func:`regtable` exactly — strictly cleaner (book-tab three-line table,
publication-quality star legend, fixed labels) but NOT byte-identical
to the legacy bespoke renderer.

:func:`coefplot` is independent of the table renderer and is kept here
unchanged.

A :class:`DeprecationWarning` is emitted on first call pointing users
to :func:`sp.regtable`. Plan to remove the facade in two minor releases
(per CLAUDE.md §3.8).

Migration notes
---------------
- ``stars=True`` / ``stars=False`` work the same. The dict form
  (``stars={"*": 0.10, "**": 0.05, "***": 0.01}``) is reinterpreted —
  only the threshold *values* are used, the symbol overrides are
  dropped (regtable's ladder is ``*/**/***`` by convention; symbol
  control is via ``notation='symbols'`` for ``†/‡/§``).
- ``se_type='parentheses'`` (default) and ``se_type='none'``
  (coefficients only) work as before. ``se_type='brackets'`` is no
  longer a separate render mode —
  emits ``UserWarning`` and falls back to parentheses. Use
  ``show_ci=True`` (which renders ``[lo, hi]``) if you want brackets
  to convey actual information.
- ``output='dataframe'`` returns a :class:`pandas.DataFrame` (same as
  before).
- ``output='<filename>.xlsx|.docx'`` writes the file and returns a
  confirmation string.
- All other ``output=`` strings (``"text"``, ``"latex"``, ``"html"``,
  ``"markdown"``) return the rendered string.
- Stat keys map: ``nobs`` → ``N``; ``r_squared`` / ``adj_r_squared``
  / ``f_stat`` / ``aic`` / ``bic`` → their canonical regtable
  equivalents.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..exceptions import MethodIncompatibility
from ._format import unwrap_single_sequence

_DEPRECATION_MSG = (
    "modelsummary() is now a thin wrapper over sp.regtable() and will "
    "be removed in a future minor release. Migrate to "
    "sp.regtable(*models, ...) for the same output with full control "
    "over labels, journal templates, and SE formats. "
    "See docs/rfc/output_pr_b_consolidation.md for migration."
)


def _warn_once() -> None:
    warnings.warn(_DEPRECATION_MSG, DeprecationWarning, stacklevel=3)


# Stat-key translation: modelsummary R-style → regtable canonical.
# Regtable's ``_STAT_ALIASES`` already accepts ``nobs``/``aic``/``bic``,
# but not the longer ``r_squared`` / ``adj_r_squared`` / ``f_stat``
# variants R users type. Normalise here so the facade doesn't surprise
# anyone migrating from R modelsummary.
_STATS_TRANSLATION = {
    "nobs": "N",
    "n": "N",
    "r_squared": "r2",
    "rsquared": "r2",
    "r2": "r2",
    "adj_r_squared": "adj_r2",
    "adj_rsquared": "adj_r2",
    "adj_r2": "adj_r2",
    "f_stat": "F",
    "fstat": "F",
    "f": "F",
    "aic": "aic",
    "bic": "bic",
    # Modelsummary-only keys with no regtable equivalent — silently
    # dropped here; users wanting these can build a custom regtable
    # ``add_rows={}`` or extract from the result directly.
    "method": None,
    "bandwidth": None,
    "estimand": None,
}


def _translate_stats(stats: Optional[List[str]]) -> Optional[List[str]]:
    if stats is None:
        return None
    out: List[str] = []
    for s in stats:
        canonical = _STATS_TRANSLATION.get(s.lower(), s)
        if canonical is None:
            continue  # silently drop modelsummary-only keys
        if canonical not in out:
            out.append(canonical)
    return out


@accepts_aliases(_strict=True, model_labels="model_names")
def modelsummary(
    *models: Any,
    model_names: Optional[List[str]] = None,
    stars: Union[bool, Dict[str, float]] = True,
    se_type: str = "parentheses",
    show_ci: bool = False,
    stats: Optional[List[str]] = None,
    output: str = "text",
    title: str = "",
    notes: Optional[List[str]] = None,
    fmt: Union[str, int, None] = None,
    digits: Optional[int] = None,
    coef_map: Optional[Dict[str, str]] = None,
    add_rows: Optional[Dict[str, List[str]]] = None,
) -> Union[str, pd.DataFrame]:
    """Multi-model comparison table — R ``modelsummary`` compatibility surface.

    .. deprecated::
        Now a thin wrapper over :func:`statspai.output.regtable`. Use
        ``sp.regtable(*models, ...)`` directly for full control. See
        the module docstring for parameter mapping.

    Parameters mirror R ``modelsummary``; see the module docstring for
    the exact mapping to regtable. Like the R function, a single list
    (or tuple) of fitted models is accepted in place of positional
    arguments: ``sp.modelsummary([m1, m2])`` == ``sp.modelsummary(m1, m2)``.

    Parameters
    ----------
    *models
        Fitted model results, one table column each (or one list of them).
    model_names : list of str, optional
        Column header labels; defaults to ``(1), (2), ...``. Passed to
        regtable's ``model_labels``.
    stars : bool or dict, default True
        Append significance stars. A dict such as
        ``{"*": 0.10, "**": 0.05, "***": 0.01}`` sets the thresholds; only
        its values are used, the symbols stay ``*`` / ``**`` / ``***``.
    se_type : str, default 'parentheses'
        ``'parentheses'`` shows the standard error in parentheses;
        ``'none'`` prints coefficients only (no statistic rows, no
        "Standard errors in parentheses" footer). ``'brackets'`` warns
        and falls back to parentheses; use ``show_ci=True`` for
        ``[lo, hi]`` intervals.
    show_ci : bool, default False
        Show the confidence interval beneath each coefficient instead of
        the standard error.
    stats : list of str, optional
        Summary rows. R spellings are translated (``nobs`` -> ``N``,
        ``r_squared`` -> ``r2``, ``adj_r_squared`` -> ``adj_r2``,
        ``f_stat`` -> ``F``); ``method`` / ``bandwidth`` / ``estimand``
        have no regtable equivalent and are dropped.
    output : str, default 'text'
        ``'text'``, ``'latex'``, ``'html'`` or ``'markdown'`` return the
        rendered string; ``'dataframe'`` returns a DataFrame; a path ending
        in ``.tex``, ``.html``, ``.md``, ``.txt``, ``.csv``, ``.xlsx`` or
        ``.docx`` writes that file and returns a confirmation string. Any
        other value raises ``MethodIncompatibility``.
    title : str, default ''
        Table title / caption.
    notes : list of str, optional
        Notes printed beneath the table.
    fmt : str or int, optional
        Numeric format for coefficients and standard errors, as in
        :func:`statspai.regtable`.
    digits : int, optional
        Number of decimals; ``digits=3`` is ``fmt="%.3f"``.
    coef_map : dict, optional
        Rename and reorder coefficients ``{"raw_name": "Label"}``; only the
        listed coefficients are shown, as in R ``modelsummary``.
    add_rows : dict, optional
        Extra rows beneath the coefficients, ``{"Row label": [cell per
        model]}``.

    Examples
    --------
    Render a side-by-side regression table from two fitted models:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({"x": rng.normal(0, 1, n), "z": rng.normal(0, 1, n)})
    >>> df["y"] = 1.0 + 2.0 * df["x"] - 0.5 * df["z"] + rng.normal(0, 1, n)
    >>> m1 = sp.regress("y ~ x", data=df)
    >>> m2 = sp.regress("y ~ x + z", data=df)
    >>> tbl = sp.modelsummary(m1, m2, model_names=["Model 1", "Model 2"])
    >>> isinstance(tbl, str)
    True
    >>> "x" in tbl
    True

    Request a tidy DataFrame instead of formatted text (one column per
    model):

    >>> wide = sp.modelsummary(m1, m2, output="dataframe")
    >>> type(wide).__name__
    'DataFrame'
    >>> wide.shape[1]
    2
    """
    # R's modelsummary takes a *list* of models; accept that calling
    # convention too so `sp.modelsummary([m1, m2])` and
    # `sp.modelsummary(m1, m2)` are equivalent.
    models = unwrap_single_sequence(models)

    if len(models) == 0:
        raise ValueError("At least one model required.")

    _warn_once()

    from .regression_table import regtable

    # ── star handling ────────────────────────────────────────────────
    if isinstance(stars, dict):
        if stars:
            star_levels = tuple(sorted(stars.values()))
            show_stars = True
        else:
            star_levels = None
            show_stars = False
    else:
        star_levels = None
        show_stars = bool(stars)

    # ── SE / CI handling ─────────────────────────────────────────────
    if show_ci:
        rt_se_type = "ci"
    else:
        st = se_type.lower()
        if st == "brackets":
            warnings.warn(
                "modelsummary(se_type='brackets') is no longer a "
                "separate render mode; SE will display in parentheses. "
                "Use show_ci=True to render [lo, hi] instead.",
                UserWarning,
                stacklevel=3,
            )
            rt_se_type = "se"
        elif st == "none":
            rt_se_type = "none"
        else:
            rt_se_type = "se"

    # ── stat keys translation ────────────────────────────────────────
    rt_stats = _translate_stats(stats)

    # ── model labels ─────────────────────────────────────────────────
    rt_labels = list(model_names) if model_names else None

    # ── build the regtable call ──────────────────────────────────────
    kwargs: Dict[str, Any] = dict(
        model_labels=rt_labels,
        title=title or None,
        notes=notes,
        stars=show_stars,
        se_type=rt_se_type,
        fmt=fmt,
        digits=digits,
        coef_map=coef_map,
        add_rows=add_rows,
    )
    if star_levels is not None:
        kwargs["star_levels"] = star_levels
    if rt_stats is not None:
        kwargs["stats"] = rt_stats

    table = regtable(list(models), **kwargs)

    # ── output dispatch ──────────────────────────────────────────────
    return _dispatch_output(table, output)


#: File extensions ``output=`` writes to, as R ``modelsummary`` does.
_FILE_RENDERERS = {
    ".tex": "to_latex",
    ".html": "to_html",
    ".htm": "to_html",
    ".md": "to_markdown",
    ".markdown": "to_markdown",
    ".txt": "to_text",
    ".csv": None,  # via to_dataframe()
}


def _dispatch_output(table: Any, output: str) -> Union[str, pd.DataFrame]:
    """Render or write ``table`` according to ``output=``.

    Keywords return the rendering; a path writes the file and returns a
    confirmation. ``output="x.tex"`` / ``".html"`` / ``".md"`` used to fall
    through to the text renderer and write nothing, and a misspelt keyword
    silently returned text.
    """
    from pathlib import Path

    from ..exceptions import MethodIncompatibility

    out = str(output).lower()
    keywords = {
        "text": "to_text",
        "dataframe": None,
        "data.frame": None,
        "latex": "to_latex",
        "tex": "to_latex",
        "html": "to_html",
        "markdown": "to_markdown",
        "md": "to_markdown",
    }
    if out in keywords:
        method = keywords[out]
        return table.to_dataframe() if method is None else getattr(table, method)()
    suffix = Path(out).suffix
    if suffix == ".xlsx":
        table.to_excel(output)
        return f"Table exported to: {output}"
    if suffix == ".docx":
        table.to_word(output)
        return f"Table exported to: {output}"
    if suffix in _FILE_RENDERERS:
        method = _FILE_RENDERERS[suffix]
        if method is None:
            # pandas writes the CSV itself: its line terminator is already
            # os.linesep, which a text-mode write turned into "\r\r\n" on
            # Windows.
            table.to_dataframe().to_csv(output, encoding="utf-8")
        else:
            Path(output).write_text(str(getattr(table, method)()), encoding="utf-8")
        return f"Table exported to: {output}"
    raise MethodIncompatibility(
        f"output={output!r} is neither a format keyword nor a file path "
        "with a known extension.",
        recovery_hint=(
            "Use 'text', 'latex', 'html', 'markdown' or 'dataframe', or a "
            "path ending in .tex, .html, .md, .txt, .csv, .docx or .xlsx."
        ),
        diagnostics={"output": output},
    )


# ======================================================================
# coefplot — independent of the table renderer; kept verbatim
# ======================================================================


def coefplot(
    *models: Any,
    model_names: Optional[List[str]] = None,
    variables: Optional[List[str]] = None,
    ax: Any = None,
    figsize: tuple = (8, 6),
    colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    alpha: float = 0.05,
    drop: Optional[Sequence[str]] = None,
) -> Any:
    """
    Forest plot comparing coefficients across models.

    Parameters
    ----------
    *models
        Model result objects.
    model_names : list of str, optional
    variables : list of str, optional
        Which variables to plot. Default: all shared variables.
    ax : matplotlib Axes, optional
    figsize : tuple
    colors : list of str, optional
    title : str, optional
    alpha : float
        Significance level for CIs. Each model's interval is its own: the
        stored bounds at the fit-time level, otherwise ``b ± crit · se`` on
        the fit's reference distribution (``t(G - 1)`` under clustering,
        ``t(N - K)`` for OLS, the normal for likelihood fits), as
        ``sp.regtable(se_type='ci')`` prints.
    drop : sequence of str, optional
        Coefficients to leave out, as Stata ``coefplot, drop(_cons)``:
        ``drop=["Intercept"]``. Like Stata's ``coefplot``, the intercept is
        plotted unless dropped.

    Returns
    -------
    (fig, ax)

    Notes
    -----
    Coefficients of models on different scales (OLS slopes, logit
    log-odds, Poisson log-rates) are not comparable on one axis; a
    ``UserWarning`` names the scales when the models mix them.

    Examples
    --------
    Forest plot of the slope on ``x`` across two nested models:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({"x": rng.normal(0, 1, n), "z": rng.normal(0, 1, n)})
    >>> df["y"] = 1.0 + 2.0 * df["x"] - 0.5 * df["z"] + rng.normal(0, 1, n)
    >>> m1 = sp.regress("y ~ x", data=df)
    >>> m2 = sp.regress("y ~ x + z", data=df)
    >>> fig, ax = sp.coefplot(m1, m2, model_names=["M1", "M2"], variables=["x"])
    >>> ax.get_xlabel()
    'Coefficient Estimate'
    >>> fig.savefig("coefplot.png")  # doctest: +SKIP
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")

    if model_names is None:
        model_names = [f"Model {i + 1}" for i in range(len(models))]
    if colors is None:
        colors = [
            "#2C3E50",
            "#E74C3C",
            "#3498DB",
            "#2ECC71",
            "#9B59B6",
            "#F39C12",
            "#1ABC9C",
            "#E67E22",
        ]

    coef_data = [_extract_coefs(m) for m in models]
    interval_fns = [_interval_fn(m) for m in models]
    _warn_mixed_scales(models, model_names)

    # Variables to plot. A bare string is one name (set("Intercept") would
    # be a set of letters, and the intercept stayed in the plot).
    if isinstance(variables, str):
        variables = [variables]
    if isinstance(drop, str):
        drop = [drop]
    if variables is None:
        all_v: set = set()
        for cd in coef_data:
            all_v.update(cd.keys())
        variables = sorted(all_v)
    if drop:
        dropped = set(drop)
        variables = [v for v in variables if v not in dropped]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    n_vars = len(variables)
    n_models = len(models)
    offsets = np.linspace(-0.15 * (n_models - 1), 0.15 * (n_models - 1), n_models)

    open_ends = []  # (estimate, position, direction, color)
    for m_idx, (cd, name) in enumerate(zip(coef_data, model_names)):
        interval = interval_fns[m_idx]
        color = colors[m_idx % len(colors)]
        positions = []
        estimates = []
        ci_lo = []
        ci_hi = []

        for v_idx, var in enumerate(variables):
            if var in cd:
                coef, se, _ = cd[var]
                lo_v, hi_v = interval(var, coef, se, alpha)
                positions.append(v_idx + offsets[m_idx])
                estimates.append(coef)
                ci_lo.append(lo_v)
                ci_hi.append(hi_v)

        if positions:
            pos = np.array(positions)
            est = np.array(estimates, dtype=float)
            lo = np.array(ci_lo, dtype=float)
            hi = np.array(ci_hi, dtype=float)
            for limit, sign in ((lo, -1), (hi, 1)):
                for j in np.flatnonzero(np.isinf(limit)):
                    open_ends.append((est[j], pos[j], sign, color))
                    limit[j] = est[j]  # drawn as an arrow below
            ax.scatter(est, pos, color=color, s=40, zorder=5, label=name)
            ax.errorbar(
                est,
                pos,
                xerr=[est - lo, hi - est],
                fmt="none",
                color=color,
                capsize=3,
                linewidth=1,
                zorder=3,
            )

    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
    if open_ends:
        # A side without a limit runs to the edge of the axis.
        edges = ax.get_xlim()
        for x, y, sign, color in open_ends:
            ax.plot(
                [x, edges[0] if sign < 0 else edges[1]],
                [y, y],
                color=color,
                linewidth=1,
                marker="<" if sign < 0 else ">",
                markevery=[1],
                clip_on=False,
                zorder=3,
            )
        ax.set_xlim(edges)
    ax.set_yticks(range(n_vars))
    ax.set_yticklabels(variables)
    ax.invert_yaxis()
    ax.set_xlabel("Coefficient Estimate")
    ax.set_title(title or "Coefficient Plot")
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig, ax


def _coef_scale(model: Any) -> str:
    """The scale a model's coefficients live on, for the mixed-axis warning."""
    mi = getattr(model, "model_info", {}) or {}
    if not isinstance(mi, dict):
        return "linear"
    link = str(mi.get("link") or "").lower()
    family = str(mi.get("family") or "").lower()
    mtype = str(mi.get("model_type") or "").lower()
    text = " ".join((link, family, mtype))
    if "logit" in text or (family == "binomial" and link in ("", "logit")):
        return "log-odds (logit)"
    if "probit" in text:
        return "probit index"
    if "poisson" in text or "negative binomial" in text or "negbin" in text:
        return "log rate (count model)"
    if link == "log":
        return "log link"
    if "cox" in text:
        return "log hazard ratio"
    return "linear"


def _warn_mixed_scales(models: Sequence[Any], names: Sequence[str]) -> None:
    scales = {name: _coef_scale(m) for m, name in zip(models, names)}
    if len(set(scales.values())) > 1:
        detail = ", ".join(f"{n}: {sc}" for n, sc in scales.items())
        warnings.warn(
            "coefplot puts coefficients on different scales on one axis "
            f"({detail}); they are not comparable. Plot them separately, or "
            "convert to a common scale (e.g. sp.margins / average marginal "
            "effects) first.",
            UserWarning,
            stacklevel=3,
        )


def _coefplot_tikz_escape(s: str) -> str:
    """Minimal LaTeX escaping for axis labels / legend entries."""
    out = str(s)
    for ch, rep in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(ch, rep)
    return out


def coefplot_tikz(
    *models: Any,
    model_names: Optional[List[str]] = None,
    variables: Optional[List[str]] = None,
    coef_labels: Optional[Dict[str, str]] = None,
    level: float = 0.95,
    title: Optional[str] = None,
    xlabel: str = "Coefficient estimate",
    standalone: bool = False,
) -> str:
    """Return ``pgfplots`` / TikZ source for a coefficient forest plot.

    The vector-graphics, LaTeX-native counterpart to :func:`coefplot` (which
    returns a Matplotlib ``(fig, ax)`` you can ``fig.savefig("plot.pdf")`` /
    ``.png``). Each model becomes one ``\\addplot`` series of point estimates
    with horizontal confidence-interval error bars; variables run down the
    y-axis with a dashed reference line at zero — the same forest layout as
    :func:`coefplot`, emitted as editable LaTeX.

    Parameters
    ----------
    *models
        Model result objects (``EconometricResults`` / ``CausalResult`` /
        any object exposing ``params`` / ``std_errors``).
    model_names : list of str, optional
        Legend labels. Default ``Model 1``, ``Model 2``, …
    variables : list of str, optional
        Which coefficients to plot. Default: every shared variable, sorted.
    coef_labels : dict, optional
        Rename variables on the y-axis, e.g. ``{"x": "Treatment"}``.
    level : float, default 0.95
        Confidence level for the error bars: each model's own interval at
        that level, as :func:`coefplot` draws it (``t(G - 1)`` under
        clustering, ``t(N - K)`` for OLS, the normal for likelihood fits).
    title : str, optional
        Plot title. Default ``"Coefficient plot"``.
    xlabel : str, default ``"Coefficient estimate"``
        x-axis label.
    standalone : bool, default False
        When ``True``, wrap the ``tikzpicture`` in a compilable
        ``standalone`` document (with the required ``\\usepackage{pgfplots}``).
        Otherwise return just the ``tikzpicture`` to ``\\input`` into a paper
        (needs ``\\usepackage{pgfplots}`` in the preamble).

    Returns
    -------
    str
        ``pgfplots`` source.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> df = pd.DataFrame({"x": rng.normal(0, 1, n), "z": rng.normal(0, 1, n)})
    >>> df["y"] = 1.0 + 2.0 * df["x"] - 0.5 * df["z"] + rng.normal(0, 1, n)
    >>> m1 = sp.regress("y ~ x + z", data=df)
    >>> tikz = sp.coefplot_tikz(m1, coef_labels={"x": "Treatment"})
    >>> isinstance(tikz, str)
    True
    >>> open("coefplot.tex", "w").write(tikz)         # doctest: +SKIP
    """
    if model_names is None:
        model_names = [f"Model {i + 1}" for i in range(len(models))]
    coef_data = [_extract_coefs(m) for m in models]
    interval_fns = [_interval_fn(m) for m in models]
    if variables is None:
        all_v: set = set()
        for cd in coef_data:
            all_v.update(cd.keys())
        variables = sorted(all_v)
    coef_labels = coef_labels or {}

    n_vars = len(variables)
    n_models = len(models)
    if n_models > 1:
        offsets = np.linspace(-0.15 * (n_models - 1), 0.15 * (n_models - 1), n_models)
    else:
        offsets = np.zeros(1)

    yt_labels = ", ".join(
        _coefplot_tikz_escape(coef_labels.get(v, v)) for v in variables
    )

    lines: List[str] = []
    if standalone:
        lines += [
            "\\documentclass{standalone}",
            "\\usepackage{pgfplots}",
            "\\pgfplotsset{compat=1.18}",
            "\\begin{document}",
        ]
    lines.append("\\begin{tikzpicture}")
    lines.append("\\begin{axis}[")
    lines.append(f"  title={{{_coefplot_tikz_escape(title or 'Coefficient plot')}}},")
    lines.append(f"  xlabel={{{_coefplot_tikz_escape(xlabel)}}},")
    lines.append(f"  ytick={{{','.join(str(i) for i in range(n_vars))}}},")
    lines.append(f"  yticklabels={{{yt_labels}}},")
    lines.append("  y dir=reverse,")
    lines.append(f"  ymin=-0.5, ymax={n_vars - 0.5:g},")
    lines.append("  axis lines=left,")
    lines.append("  legend pos=south east, legend cell align=left,")
    lines.append("]")
    # Zero reference line.
    lines.append(
        f"\\draw[gray,dashed] (axis cs:0,-0.5) -- (axis cs:0,{n_vars - 0.5:g});"
    )
    for m_idx, (cd, name) in enumerate(zip(coef_data, model_names)):
        coords: List[str] = []
        open_ends: List[str] = []
        for v_idx, var in enumerate(variables):
            if var not in cd:
                continue
            coef, se, _ = cd[var]
            if not np.isfinite(coef):
                continue
            lo_v, hi_v = interval_fns[m_idx](var, coef, se, 1.0 - level)
            err_hi = hi_v - coef if np.isfinite(hi_v) else 0.0
            err_lo = coef - lo_v if np.isfinite(lo_v) else 0.0
            y = v_idx + offsets[m_idx]
            for limit, edge in ((lo_v, 0), (hi_v, 1)):
                if np.isinf(limit):  # no limit on this side: to the axis edge
                    open_ends.append(
                        f"\\draw[->] (axis cs:{coef:.6g},{y:g}) -- ({{axis cs:"
                        f"{coef:.6g},{y:g}}} -| {{rel axis cs:{edge},0}});"
                    )
            if abs(err_hi - err_lo) <= 1e-9 * max(abs(err_hi), abs(err_lo), 1e-300):
                coords.append(f"({coef:.6g},{y:g}) +- ({err_hi:.6g},0)")
            else:
                coords.append(
                    f"({coef:.6g},{y:g}) += ({err_hi:.6g},0) -= ({err_lo:.6g},0)"
                )
        if not coords:
            continue
        lines.append(
            "\\addplot+[only marks, error bars/.cd, x dir=both, x explicit] "
            "coordinates {"
        )
        lines.append("  " + " ".join(coords))
        lines.append("};")
        lines += open_ends
        lines.append(f"\\addlegendentry{{{_coefplot_tikz_escape(name)}}}")
    lines.append("\\end{axis}")
    lines.append("\\end{tikzpicture}")
    if standalone:
        lines.append("\\end{document}")
    return "\n".join(lines)


def _interval_fn(
    model: Any,
) -> Callable[[str, float, float, float], Tuple[float, float]]:
    """``(var, coef, se, alpha) -> (lo, hi)``: the model's own interval.

    The fit's stored bounds at its fit-time level, otherwise
    ``b ± crit · se`` on the reference distribution the fit used (``t(G-1)``
    under clustering, ``t(N-K)`` for OLS, the normal for likelihood fits);
    the rule ``sp.regtable(se_type='ci')`` prints. Models the table cannot
    read fall back to the normal.
    """
    from .._deferred import stats as sp_stats
    from .estimates import _ci_bounds, _extract_model_data

    try:
        md = _extract_model_data(model)
    except (MethodIncompatibility, TypeError, ValueError, AttributeError):
        md = None

    def interval(var: str, coef: float, se: float, alpha: float) -> Tuple[float, float]:
        if md is not None and var in md.params.index:
            lo, hi = _ci_bounds(md, var, alpha)
            # An infinite limit is what the fit reported (an unbounded placebo
            # or Anderson-Rubin interval); only NaN means there is none.
            if not (np.isnan(lo) or np.isnan(hi)):
                return float(lo), float(hi)
        if se is None or not np.isfinite(se):
            return float("nan"), float("nan")
        z = float(sp_stats.norm.ppf(1 - alpha / 2))
        return coef - z * se, coef + z * se

    return interval


def _extract_coefs(model: Any) -> Dict[str, tuple]:
    """Extract {var_name: (coef, se, pvalue)} from a model object.

    Used by :func:`coefplot`. Coefficient extraction for the table
    pipeline now lives in ``regression_table`` / ``estimates``.
    """
    result: Dict[str, tuple] = {}

    params = getattr(model, "params", None)
    std_errors = getattr(model, "std_errors", None)
    pvalues = getattr(model, "pvalues", None)

    if params is None:
        return result

    if isinstance(params, pd.Series):
        for var in params.index:
            coef = float(params[var])
            se = (
                float(std_errors[var])
                if (std_errors is not None and var in std_errors.index)
                else np.nan
            )
            pv = np.nan
            if pvalues is not None:
                if isinstance(pvalues, pd.Series) and var in pvalues.index:
                    pv = float(pvalues[var])
                elif isinstance(pvalues, np.ndarray):
                    idx = list(params.index).index(var)
                    if idx < len(pvalues):
                        pv = float(pvalues[idx])
            result[var] = (coef, se, pv)
        return result

    # CausalResult-style (single estimate)
    estimand = getattr(model, "estimand", None)
    estimate = getattr(model, "estimate", None)
    se_val = getattr(model, "se", None)
    pv_val = getattr(model, "pvalue", None)
    if estimand is not None and estimate is not None:
        result[str(estimand)] = (
            float(estimate),
            float(se_val) if se_val is not None else np.nan,
            float(pv_val) if pv_val is not None else np.nan,
        )
    return result
