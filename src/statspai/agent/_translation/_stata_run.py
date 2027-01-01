"""Run Stata command lines against a DataFrame: ``sp.stata("...", data=df)``.

:func:`statspai.from_stata` translates one command into a tool call; this
module executes the translation and returns the fitted result, so a Stata
user can paste the lines they already know.  Anything the translator could
not map faithfully (an unknown command, an option or ``if`` / ``in``
qualifier the call does not carry over, or a translation carrying a
``<placeholder>`` the user must fill in) raises instead of running a
different model.
"""

from __future__ import annotations

import inspect
import re
import threading
import warnings
from difflib import SequenceMatcher
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from ...core._linalg import pinv as _pinv
from ...exceptions import MethodIncompatibility
from . import _stata_nocons as _nocons
from ._stata_datastep import DataSteps, row_mask
from ._stata_emacros import estimation_macros
from ._stata_expr import StataExprError, coefficient_key, evaluate
from ._stata_flow import (
    drop_temporaries,
    flow_line,
    macro_line,
    macro_name_expanded,
    macro_value,
)
from ._stata_irf import irf_line
from ._stata_macro import DisplayedNumber, display_items, display_text, tool_line
from ._stata_matrix import matrix_line
from ._stata_multi import file_key, multi_line
from ._stata_postrun import record_sample
from ._stata_programs import program_line
from ._stata_session import (
    absorbed_constant,
    expand_frequency,
    prepare_weights,
    pscore_after,
    pscore_before,
    psmatch2_after,
    run_session_command,
    stata_percentile,
    teffects_after,
    teffects_before,
    xtreg_extras,
)
from ._stata_stack import stack_after, stacked_rows
from ._stata_tsops import (
    check_delta,
    derived_column,
    has_ts_operator,
    rewrite_ts_operators,
)

__all__ = ["stata", "StataSession"]

#: Tools that describe the data without fitting anything. As in Stata,
#: where ``summarize`` is r-class and leaves ``e()`` alone, they do not
#: replace the estimation result later post-estimation commands apply to.
_DESCRIPTIVE_TOOLS = frozenset(
    {
        "sumstats", "pwcorr", "ttest", "bitest", "unitroot", "corrgram", "varsoc",
        "ranksum", "signrank", "kwallis", "spearman", "ktau", "ksmirnov",
        "median_test", "robvar", "oneway", "loneway", "pscore",
        "xtsum", "xtserial", "sdtest", "ztest", "prtest", "sktest", "swilk", "ci",
        "cronbach_alpha", "hegy_test",
    }  # fmt: skip
)

#: Commands that set up the session or only print: skipping them leaves
#: every later estimate unchanged. (``use`` is not here: it replaces the
#: data, so a snippet containing it is refused.)
_SKIPPED = re.compile(
    r"\s*(?:set\s+(?:more|linesize|matsize|scheme|graphics|type\s+double)|"
    r"log\s|cap(?:ture)?\s+log\s|label\s|format\s|"
    r"d(?:e(?:s(?:c(?:r(?:i(?:be?)?)?)?)?)?)?(?=\s|,|$)|"
    r"list\b|browse\b|notes?\b|codebook\b|labelbook\b|version\s|"
    r"inspect\b|lv\b|svydescribe\b|svydes\b|lookfor\b|outfile\s|"
    r"clear\s+(?:matrix|mata)\s*$|"
    r"macro\s+drop|eststo\s+clear|graph\s+(?:export|save)|"
    r"return\s+list\b|ereturn\s+list\b|sysdir\b|help\s|xtdes(?:cribe)?\b|"
    r"irf\s+(?:create|set|drop|describe)\b|"
    r"pause\b)",
    re.I,
)

#: ``quietly {`` / ``capture {`` / ``noisily {``: a block that changes what
#: is shown (or whether an error stops the do-file), not what is computed
_QUIET_BLOCK = re.compile(
    r"\s*(?:qui(?:e(?:t(?:ly?)?)?)?|n(?:o(?:i(?:s(?:i(?:ly?)?)?)?)?)?|"
    r"cap(?:t(?:u(?:re?)?)?)?)\s*\{\s*$",
    re.I,
)
_CAPTURE = re.compile(
    r"\s*cap(?:t(?:u(?:re?)?)?)?\s+(?:n(?:o(?:i(?:s(?:i(?:ly?)?)?)?)?)?\s+)?"
    r"(?!log\b|program\b|\{)(\S.*)\Z",
    re.I | re.S,
)
_QUIETLY = re.compile(
    r"\s*(?:qui(?:e(?:t(?:ly?)?)?)?|noi(?:s(?:i(?:ly?)?)?)?)\s+(?!\{)(\S.*)\Z",
    re.I | re.S,
)
_EXIT = re.compile(r"\s*exit\s*(?:,\s*clear\s*)?$", re.I)


#: Commands that draw or write a file. They do not change any estimate, so
#: the snippet goes on; a warning says the graph or file was not produced.
_NOT_PRODUCED = re.compile(
    r"\s*(?:(?:twoway|tw|scatter|line|histogram|hist|kdensity|tsline|xtline|"
    r"ac|pac|rvfplot|rvpplot|avplots?|lvr2plot|qnorm|pnorm|coefplot|xteventplot|"
    r"teoverlap|lsens|estat\s+classification\s*,[^,]*\bgraph)\b|"
    r"teffects\s+overlap\b|tebalance\s+(?:box|density)\b|"
    r"(?:irf|fcast)\s+(?:c?graph|ograph)\b|graph\s+"
    r"(?:twoway|bar|box|combine)|export\s|outsheet\s|save\s|saveold\s)",
    re.I,
)

#: predict's options, each with the abbreviations Stata accepts
_PREDICT_KINDS: Dict[str, str] = {"xb": "xb", "pr": "pr", "p": "pr", "hat": "leverage"}
_PREDICT_KINDS.update({"residuals"[:k]: "residuals" for k in range(1, 10)})
_PREDICT_KINDS.update({"leverage"[:k]: "leverage" for k in range(3, 9)})

_SCALAR = re.compile(
    r"\s*sca(?:l(?:a(?:r)?)?)?\s+(?:define\s+)?([^\W\d]\w*)\s*=(?!=)\s*(.+)\Z",
    re.S | re.I,
)
_DISPLAY = re.compile(r"\s*di(?:s(?:p(?:l(?:a(?:y)?)?)?)?)?\s+(.+)\Z", re.S | re.I)


#: `` `r(name)' `` / `` `e(name)' ``: a stored result used as a macro
_RESULT_MACRO = re.compile(r"`([re]\([^\W\d]\w*\))'")
#: ``local name = exp`` (not ``local name exp``, which stores the text)
_MACRO_EXPRESSION = re.compile(
    r"^(gl(?:o(?:b(?:al?)?)?)?|loc(?:al?)?)\s+([^\W\d]\w*)\s*=(.*)$", re.I
)


#: Commands that load a dataset from disk; sp.stata is given the data.
_DATA_LOADING_COMMANDS = frozenset(
    {"use", "import", "insheet", "sysuse", "webuse", "infile", "infix"}
)


def _r_ranksum(out: Any) -> Dict[str, float]:
    t, e = out.table, out.estimates
    return {"z": out.statistic, "p": out.pvalue, "N": float(out.n_obs),
            "N_1": float(t["obs"].iloc[0]), "N_2": float(t["obs"].iloc[1]),
            "sum_obs": float(t["rank_sum"].iloc[0]),
            "sum_exp": float(t["expected"].iloc[0]),
            "Var_a": e["adjusted_variance"], "porder": e["porder"]}  # fmt: skip


def _r_signrank(out: Any) -> Dict[str, float]:
    t, e = out.table, out.estimates
    return {"z": out.statistic, "p": out.pvalue, "N": float(out.n_obs),
            "sum_pos": float(t.loc["positive", "rank_sum"]),
            "sum_neg": float(t.loc["negative", "rank_sum"]),
            "N_pos": float(t.loc["positive", "obs"]),
            "N_neg": float(t.loc["negative", "obs"]),
            "N_tie": float(t.loc["zero", "obs"]),
            "Var_a": e["adjusted_variance"]}  # fmt: skip


def _r_median(out: Any) -> Dict[str, float]:
    r = {"chi2": out.statistic, "p": out.pvalue, "N": float(out.n_obs),
         "groups": float(out.table.shape[1] - 1)}  # fmt: skip
    if "chi2_corrected" in out.estimates:
        r["chi2_cc"] = out.estimates["chi2_corrected"]
        r["p_cc"] = out.estimates["p_corrected"]
    return r


def _r_oneway(out: Any) -> Dict[str, float]:
    e = out.estimates
    r = {"F": out.statistic, "N": float(out.n_obs), "mss": e["ss_between"],
         "rss": e["ss_within"], "df_m": float(e["df_between"]),
         "df_r": float(e["df_within"])}  # fmt: skip
    if "bartlett_chi2" in e:
        r["chi2bart"], r["df_bart"] = e["bartlett_chi2"], float(e["df_between"])
    return r


#: r() after the classical tests, under the names Stata stores
_CLASSIC_R: Dict[str, Any] = {
    "ranksum": _r_ranksum,
    "signrank": _r_signrank,
    "kwallis": lambda o: {"chi2": o.estimates["chi2_unadjusted"],
                          "chi2_adj": o.statistic, "df": float(o.df)},
    "spearman": lambda o: {"rho": o.statistic, "p": o.pvalue, "N": float(o.n_obs)},
    "ktau": lambda o: {"tau_a": o.estimates["tau_a"], "tau_b": o.statistic,
                       "score": o.estimates["score"],
                       "se_score": o.estimates["se_score"], "p": o.pvalue,
                       "N": float(o.n_obs)},
    "ksmirnov": lambda o: {"D_1": float(o.table["D"].iloc[0]),
                           "p_1": float(o.table["pvalue"].iloc[0]),
                           "D_2": float(o.table["D"].iloc[1]),
                           "p_2": float(o.table["pvalue"].iloc[1]),
                           "D": o.statistic, "p": o.pvalue},
    "median_test": _r_median,
    "robvar": lambda o: {"w0": o.statistic, "p_w0": o.pvalue,
                         "w50": o.estimates["W50"], "p_w50": o.estimates["p_W50"],
                         "w10": o.estimates["W10"], "p_w10": o.estimates["p_W10"],
                         "N": float(o.n_obs)},
    "oneway": _r_oneway,
    "loneway": lambda o: {"rho": o.estimates["icc"], "se": o.estimates["icc_se"],
                          "lb": o.estimates["icc_ci"][0],
                          "ub": o.estimates["icc_ci"][1],
                          "sd_b": o.estimates["sd_between"],
                          "sd_w": o.estimates["sd_within"],
                          "rho_t": o.estimates["reliability"],
                          "N": float(o.n_obs)},
}  # fmt: skip


def _return_code(message: str) -> float:
    """The Stata return code an error message stands for: the one it
    names (``r(9)``), else 111 for something not found, 110 for something
    already defined, 198 otherwise."""
    named = re.search(r"\br\((\d+)\)", message)
    if named:
        return float(named.group(1))
    low = message.lower()
    if "not found" in low or "not in the data" in low or "no such" in low:
        return 111.0
    if "already" in low:
        return 110.0
    if "no observations" in low:
        return 2000.0
    return 198.0


def _macro_number(value: float) -> str:
    """A number as Stata writes it into a macro, format ``%18.0g``: as many
    significant digits as fit in 17 characters beside the sign, at most 17.
    The mean 0.41178860374999998 becomes ``.41178860375`` and 1/3 becomes
    ``.3333333333333333``, so a line that reads the macro back computes
    with the number Stata computes with, not with the stored double."""
    if value != value:
        return "."
    magnitude = abs(float(value))
    text = "0"
    for digits in range(17, 0, -1):
        text = format(magnitude, f".{digits}g")
        if text.startswith("0."):
            text = text[1:]
        if len(text) <= 17:
            break
    return ("-" if value < 0 else "") + text


def _qualified(
    line: str, data: pd.DataFrame, stored: Dict[str, Any], *, mask: bool = False
) -> Any:
    """``data`` restricted by the ``if`` / ``in`` qualifier of ``line``
    (``mask=True``: the selected rows as booleans)."""
    from . import _stata_options as _opts
    from ._stata_lexer import parse as _parse

    _, _, core = _opts.peel_prefixes(line)
    cmd = _parse(core)
    rows = row_mask(data, cmd.if_cond, cmd.in_range, stored)
    return rows if mask else data.loc[rows]


#: Notes from sp.from_stata telling its caller to filter the data first.
_FILTER_NOTE = re.compile(r"pre-filter df|filter df first")

_PLACEHOLDER = re.compile(r"<[A-Za-z_][A-Za-z0-9_ ]*>")
_PIPE_NOTE = re.compile(r"\bpipe\b")


_IWEIGHT = re.compile(r"\[\s*(iw|iweights?)\s*=\s*([^\W\d]\w*)\s*\]", re.I)
_FACTOR_TERM = re.compile(r"C\((\w+)(?:,[^\]]*)?\)\[(?:T\.)?(.+)\]\Z")


def _term_column(term: str, data: pd.DataFrame) -> Optional[np.ndarray]:
    """The regressor behind a coefficient name such as ``C(g)[T.2.0]:x``.

    Each ``:``-separated piece is a column or the indicator of one level of
    a factor; the regressor is their product, missing where any of the
    variables is. ``None`` when a piece is neither.
    """
    out = np.ones(len(data))
    for piece in term.split(":"):
        if piece in data.columns:
            column = data[piece].to_numpy(dtype=float, na_value=np.nan)
        else:
            m = _FACTOR_TERM.match(piece)
            if m is None or m.group(1) not in data.columns:
                return None
            raw = data[m.group(1)]
            level = m.group(2)
            if pd.api.types.is_numeric_dtype(raw) or pd.api.types.is_bool_dtype(raw):
                try:
                    hit = raw.to_numpy(dtype=float, na_value=np.nan) == float(level)
                except ValueError:
                    return None
            else:
                hit = raw.astype(str).to_numpy() == level
            column = np.where(raw.isna().to_numpy(), np.nan, hit.astype(float))
        out = out * column
    return out


_DISPLAY_NOISE = re.compile(
    r"`\"[^`]*?\"'|(?<!\[)\"[^\"]*\"|\bas\s+(?:text|txt|result|res|error|err|input)\b|"
    r"%[-0-9.,]*[a-zA-Z]+\b|\b_n(?:ewline)?\b(?:\(\d+\))?|\b_skip\(\d+\)|"
    r"\b_col(?:umn)?\(\d+\)|\b_continue\b|\b_dup\(\d+\)|"
    r"\bin\s+(?:smcl|red|green|yellow|white)\b"
)


def _display_expression(text: str) -> str:
    """What `display` is asked to evaluate, without the text around it:
    quoted strings, ``as text`` / ``as result``, formats and spacing
    directives are dropped. One expression may remain."""
    return _DISPLAY_NOISE.sub(" ", text).strip()


def _e_scalars(result: Any) -> Dict[str, float]:
    """``e(rss)``, ``e(mss)``, ``e(rmse)``, ``e(df_r)``, ``e(df_m)``, ``e(F)``
    and ``e(ll)`` where the result carries what they are computed from."""
    out: Dict[str, float] = {}
    info = getattr(result, "data_info", None) or {}
    diag = getattr(result, "diagnostics", None) or {}
    for key, name in (("df_r", "df_resid"), ("df_m", "df_model")):
        got = info.get(name)
        if isinstance(got, (int, float, np.integer, np.floating)):
            out[key] = float(got)
    rss, tss = info.get("rss"), info.get("tss")
    if isinstance(rss, float) and isinstance(tss, float):
        out["rss"], out["mss"] = rss, tss - rss
        if out.get("df_r", 0) > 0:
            out["rmse"] = float(np.sqrt(rss / out["df_r"]))
    for key, name in (("F", "F-statistic"), ("ll", "Log-Likelihood")):
        got = diag.get(name)
        if isinstance(got, (int, float, np.integer, np.floating)) and np.isfinite(got):
            out[key] = float(got)
    model = getattr(result, "model_info", None) or {}
    # clustered: e(N_clust) is G and e(df_r) is G - 1 (Stata 18 after
    # regress / areg / reghdfe / xtreg, fe with vce(cluster)); e(rmse)
    # keeps N - k. A fit with z inference (logit, ivregress, xtreg, re)
    # stores no e(df_r) at all.
    clusters = model.get("n_clusters", info.get("n_clusters"))
    held = getattr(result, "cluster_info", None)
    if clusters is None and isinstance(held, dict) and held.get("n_clusters"):
        clusters = min(held["n_clusters"])
    if isinstance(clusters, (int, float, np.integer, np.floating)):
        out["N_clust"] = float(clusters)
        df_inf = info.get("df_inference", getattr(result, "df_inference", None))
        if isinstance(df_inf, (int, float, np.integer, np.floating)) and np.isfinite(
            df_inf
        ):
            out["df_r"] = float(df_inf)
    if info.get("inference") == "z":
        out.pop("df_r", None)
    y = info.get("y")
    weighted = info.get("weights") is not None or model.get("weights") is not None
    if (
        model.get("family") == "binomial"
        and y is not None
        and "ll" in out
        and not weighted
    ):
        # the constant-only model of a binary outcome has a closed form
        yy = np.asarray(y, dtype=float)
        ones, n = float(yy.sum()), float(yy.size)
        if 0 < ones < n:
            ll_0 = ones * np.log(ones / n) + (n - ones) * np.log(1 - ones / n)
            out["ll_0"] = float(ll_0)
            out["chi2"] = float(2 * (out["ll"] - ll_0))
            out["r2_p"] = float(1 - out["ll"] / ll_0)
    return out


def _accepts(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False


def _uses_estimation_sample(fn: Any, result: Any) -> bool:
    """True when ``fn`` can run on ``result`` alone, averaging over the
    fitted model's own estimation sample as Stata's post-estimation
    commands do over ``e(sample)``.  Passing the raw data instead would
    bring back rows the fit dropped (missing values, markout)."""
    try:
        param = inspect.signature(fn).parameters["data"]
    except (KeyError, TypeError, ValueError):
        return False
    if param.default is inspect.Parameter.empty:
        return False
    info = getattr(result, "data_info", None) or {}
    X, names = info.get("X"), info.get("var_names")
    params = getattr(result, "params", None)
    if X is None or names is None or params is None:
        return False
    names = list(names)
    return (
        getattr(X, "ndim", 0) == 2
        and X.shape[1] == len(names)
        and names == [str(p) for p in params.index]
        and not any("[" in n or ":" in n for n in names)
    )


def _with_panel(
    line: str,
    out: Dict[str, Any],
    panel: Tuple[Optional[str], Optional[str]],
    columns: Any,
) -> Dict[str, Any]:
    """Fill a ``<panel_id>`` placeholder from an earlier ``xtset``.

    The handlers that need the panel id take Stata's own ``i()`` option, so
    the declaration is appended to the command and it is translated again.
    """
    from ._stata import from_stata
    from ._stata_lexer import _split_options

    unit, time = panel
    notes = " ".join(out.get("notes") or []) + str(out.get("python_code") or "")
    if unit is None or not out.get("ok") or "<panel_id>" not in notes:
        return out
    sep = " " if _split_options(line)[1] else ", "
    if time is not None:
        both = from_stata(f"{line}{sep}i({unit}) t({time})", columns=columns)
        if both.get("ok") and "t" not in (both.get("untranslated_options") or []):
            return both
    return from_stata(f"{line}{sep}i({unit})", columns=columns)


def _with_survival(
    line: str,
    out: Dict[str, Any],
    survival: Optional[Tuple[Any, ...]],
    columns: Any,
) -> Dict[str, Any]:
    """Fill the ``<stset>`` placeholders of ``streg`` from an earlier ``stset``.

    A declaration with a weight, an interval start or an id (``stset t
    [pw=w], failure(d) time0(t0) id(i)``) is read by ``stcox`` only; the
    other survival commands are refused rather than fitted without it.
    """
    from ._stata import from_stata
    from ._stata_lexer import _split_options

    if survival is None or not out.get("ok"):
        return out
    if "<stset" not in str(out.get("python_code") or ""):
        return out
    sep = " " if _split_options(line)[1] else ", "
    time, event = survival[0], survival[1]
    extras: Dict[str, str] = dict(survival[2]) if len(survival) > 2 else {}
    tail = f"stset_time({time}) stset_failure({event})"
    if extras:
        if str(out.get("tool") or "") != "cox":
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: the stset declaration carries "
                f"{sorted(extras)}, which only the stcox translation reads.",
                recovery_hint="Declare `stset timevar, failure(eventvar)` "
                "without weights / id / time0 / enter for this command.",
                diagnostics={"command": line, "stset": sorted(extras)},
            )
        if "weight" in extras:
            tail += f" stset_weight({extras['weight']})"
        start = extras.get("time0") or extras.get("enter")
        if start:
            tail += f" stset_time0({start})"
        if "id" in extras:
            tail += f" stset_id({extras['id']})"
    return from_stata(f"{line}{sep}{tail}", columns=columns)


def _check_event_codes(
    line: str,
    out: Dict[str, Any],
    survival: Optional[Tuple[str, str]],
    data: Optional[pd.DataFrame],
) -> None:
    """Refuse a survival fit whose event variable has codes the call misreads.

    ``stset t, failure(e)`` makes every nonzero ``e`` a failure and
    ``failure(e == 1)`` only the code 1; ``sp.cox`` / ``sp.survreg`` read a
    0/1 indicator, and ``sp.finegray`` reads every nonzero code other than
    ``cause`` as competing, where ``stcrreg`` censors the codes not named in
    ``compete()``. A variable with other codes is refused rather than read
    one way when Stata reads it another.
    """
    if data is None or not out.get("ok"):
        return
    required = dict(out.get("requires_codes") or {})
    tool = str(out.get("tool") or "")
    if (
        survival is not None
        and tool in ("cox", "survreg", "stteffects")
        and not required
    ):
        required = {survival[1]: [0, 1]}
    for var, allowed in required.items():
        if var not in data.columns:
            continue
        codes = pd.unique(data[var].dropna())
        extra = sorted(
            float(c) if float(c) != int(c) else int(c)
            for c in codes
            if c not in set(allowed)
        )
        if extra:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: the event variable {var!r} "
                f"takes the codes {extra[:6]} besides {allowed}; the sp call "
                "would read them differently from Stata's stset / compete().",
                recovery_hint=f"Generate an indicator with the codes {allowed} "
                "(e.g. `generate fail = cause == 1`) and stset on it.",
                diagnostics={"command": line, "codes": [float(c) for c in extra]},
            )


def stata(
    commands: str,
    data: Optional[pd.DataFrame] = None,
    *,
    result: Any = None,
    files: Optional[Dict[str, pd.DataFrame]] = None,
    return_data: bool = False,
) -> Any:
    """Execute Stata estimation / post-estimation commands on a DataFrame.

    Parameters
    ----------
    commands : str
        One Stata command, or a do-file snippet: commands separated by
        newlines or ``;``, with ``///`` continuations, ``*`` / ``//`` /
        ``/* */`` comments and ``#delimit ;``. ``global`` / ``local``
        macros whose value is written out are expanded, and ``xtset id
        [time]`` supplies the panel of a later ``xtreg, fe`` / ``xtabond``.
        Post-estimation commands (``margins``, ``test``, ``lincom`` ...)
        apply to the most recent estimation result.

        ``if`` / ``in`` qualifiers are applied with Stata's rules for
        missing values (a missing value is larger than any number, so
        ``if x > 0`` keeps the rows where ``x`` is missing). The data steps
        ``generate``, ``replace``, ``keep``, ``drop``, ``sort``,
        ``preserve`` and ``restore`` run on a private copy of ``data``;
        ``generate`` stores single precision unless the line says
        ``double``, as Stata does. ``predict`` gives fitted values or
        residuals after a linear fit. ``scalar name = exp`` and
        ``display exp`` evaluate one numeric expression, which may use
        ``_b[x]``, ``_se[x]``, ``e(N)`` / ``e(r2)`` / ``e(r2_a)`` and the
        ``r()`` results of ``summarize``, ``test`` and ``ttest``. Session
        settings and output-only lines (``set more off``, ``log``,
        ``label``, ``describe`` ...) are skipped; graph and export commands
        are skipped with a warning.

        Loops and branches are run as Stata runs them (``forvalues``,
        ``foreach``, ``while``, ``if { } else { }``, ``continue``), with
        the macros they need: ``local x = exp``, `` `=exp' ``, ``local
        ++i``, ``tempvar`` / ``tempfile``, and programs called with
        arguments. ``egen``, ``collapse``, ``count``, ``by g:`` data steps,
        matrices filled cell by cell (``matrix A = J(r, c, .)``, ``matrix
        A[i, j] = exp``, ``e(b)``, ``d * V * d'``, ``svmat``) and frames
        are run too.

        Nothing is read from or written to disk. ``save name`` keeps a
        copy in the session; ``use``, ``append using``, ``merge ... using``
        work on those copies and on the frames passed in
        ``files``. ``use`` of a file that is neither is refused: pass the
        data in.

        After ``tsset time`` (or ``xtset id time``), or when ``data``
        carries a declaration made by ``sp.xtset`` (read as if the snippet
        began with that ``xtset`` line, including its sort), the time-series
        operators ``L.x``, ``L2.x``, ``F.x``, ``D.x``, ``L(1/4).x`` are
        resolved against the time variable, within panel, as Stata does: a
        lag is missing where the earlier period is absent. The term
        ``L2.x`` enters the model as a column named ``x_L2``.
    data : pandas.DataFrame, optional
        The dataset estimation commands run on. Required unless every
        command is a post-estimation command applied to ``result``.
    result : fitted result, optional
        The estimation result that leading post-estimation commands apply
        to.
    files : dict of str to DataFrame, optional
        Other datasets the commands name: ``merge 1:1 id using wages``,
        ``append using wave2`` and ``use wages`` look ``wages`` up here
        (the file name without folder and ``.dta``). Nothing is read from
        disk.
    return_data : bool, default False
        Also return the dataset as the commands left it (after
        ``generate``, ``reshape``, ``collapse``, ``merge`` ...), as a
        :class:`StataRun` ``(output, data)``. The caller's ``data`` is never
        changed; the returned frame is a copy. Variables made by
        ``generate`` hold single-precision values, as in Stata, and data
        still preserved at the end are restored first, as at the end of a
        do-file.

    Returns
    -------
    object
        The output of the last command: a fitted result for estimation
        commands, the post-estimation output otherwise. With
        ``return_data=True``, a :class:`StataRun` named tuple ``(output,
        data)``. A returned result object carries ``stata_run``: the
        number of estimation commands the snippet ran
        (``n_estimation_commands``) and the earlier ones whose results
        were not returned (``earlier_commands_not_returned``); run those
        one by one to get their results.

    Raises
    ------
    MethodIncompatibility
        When a command is not supported by :func:`statspai.from_stata`, or
        its translation needs information the line does not carry (for
        example the panel identifier of ``xtreg, fe``, which Stata takes
        from an earlier ``xtset`` when the snippet has none), or the snippet
        uses an undefined macro, a macro only Stata can evaluate (an
        extended macro function), ``syntax`` or ``mata``,
        or an expression outside the implemented set (``e(sample)``,
        string functions).
    TypeError
        When an estimation command is run without ``data``, or a
        post-estimation command before any estimation result exists.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
    >>> df["y"] = 1 + 0.5 * df.x1 - 0.2 * df.x2 + rng.normal(size=200)
    >>> r = sp.stata("regress y x1 x2, vce(robust)", data=df)
    >>> direct = sp.regress("y ~ x1 + x2", data=df, vce="robust")
    >>> bool((r.std_errors == direct.std_errors).all())
    True
    >>> m = sp.stata('''
    ...     global rhs "x1 x2"
    ...     regress y $rhs, ///
    ...         r            // robust
    ... ''', data=df)
    >>> bool((m.std_errors == r.std_errors).all())
    True
    >>> out = sp.stata("regress y x1 x2; lincom x1 + x2", data=df)
    >>> out == sp.lincom(sp.regress("y ~ x1 + x2", data=df), "x1 + x2")
    True
    >>> run = sp.stata("generate double z = x1 + x2; keep if z > 0",
    ...                data=df, return_data=True)
    >>> bool((run.data["z"] > 0).all()), len(df) == 200
    (True, True)
    """
    from ._stata_script import split_commands

    lines = split_commands(commands)
    if not lines:
        raise ValueError("sp.stata: no command given.")
    session = StataSession(data, result=result)
    for name, frame in (files or {}).items():
        session.files[file_key(str(name))] = frame
    for line in lines:
        if _EXIT.match(line):
            break  # `exit` ends a do-file; Stata runs nothing after it
        session.run(line)
    # the end of the do-file: its `tempvar` variables go
    drop_temporaries(session)
    _record_run(session)
    if return_data:
        steps = session._steps
        frame = None
        if steps is not None:
            # a do-file that ends with the data preserved gets them back
            # (Stata restores at the end of the do-file)
            frame = (steps._stack[0][0] if steps._stack else steps.data).copy()
        return StataRun(session.output, frame)
    return session.output


#: What the most recent ``sp.stata`` call of this thread ran, for callers
#: (the MCP layer) whose output type cannot carry the record itself.
_LAST_RUN = threading.local()

_MULTIPLE_ESTIMATIONS_HINT = (
    "sp.stata returns the output of the last command only. To get the "
    "result of an earlier estimation command, run it in its own sp.stata "
    "call (with the data steps it needs before it)."
)


def stata_run_record(n_commands: List[str]) -> Dict[str, Any]:
    """``{n_estimation_commands, returned_command, ...}`` for a snippet."""
    record: Dict[str, Any] = {
        "n_estimation_commands": len(n_commands),
        "returned_command": n_commands[-1] if n_commands else None,
        "earlier_commands_not_returned": list(n_commands[:-1]),
    }
    if len(n_commands) > 1:
        record["hint"] = _MULTIPLE_ESTIMATIONS_HINT
    return record


def _record_run(session: "StataSession") -> None:
    """Attach the list of estimation commands to what ``sp.stata`` returns.

    A do-file with several ``regress`` lines returns the last fit; the
    earlier ones ran and are gone. The return shape stays as it is. The
    record is set as ``result.stata_run`` on a result object (``.attrs``
    on a DataFrame) and kept for :func:`last_stata_run`.
    """
    record = stata_run_record(session.estimation_commands)
    _LAST_RUN.record = record
    output = session.output
    if isinstance(output, pd.DataFrame):
        if len(session.estimation_commands) > 1:
            output.attrs["stata_run"] = record
        return
    if output is None or isinstance(output, (int, float, str, bool, dict, list, tuple)):
        return
    try:
        output.stata_run = record
    except (AttributeError, TypeError):
        pass  # a frozen or slotted object: last_stata_run() still has it


def last_stata_run() -> Optional[Dict[str, Any]]:
    """The record of this thread's most recent ``sp.stata`` call."""
    record: Optional[Dict[str, Any]] = getattr(_LAST_RUN, "record", None)
    return record


class StataRun(NamedTuple):
    """What ``sp.stata(..., return_data=True)`` returns."""

    #: the output of the last command
    output: Any
    #: the dataset as the commands left it (``None`` without data)
    data: Optional[pd.DataFrame]


_FACTOR_ARGUMENT = re.compile(
    r"C\(([^\W\d]\w*)(?:, Treatment\((-?\d+(?:\.\d+)?)\))?\)\Z"
)


#: ``i.g`` / ``c.x##c.z`` in an option that was passed on as written
_FACTOR_SYNTAX = re.compile(r"^(?:i|c|ibn|ib\d+|\d+)\.[^\W\d]|#", re.I)
#: the arguments that hold such an option; others read ``i.g`` themselves
_RAW_VARLISTS = frozenset({"z", "covs", "inflate", "het", "covariates"})
_FULL_RANK_LEVEL = re.compile(r"C\((\w+)(?:, Treatment\([^)]*\))?\)\[(-?\d+)(?:\.0)?\]")
_NAMED_BASE = re.compile(r"(?<![\w.])ib\((last|freq|first)\)\.([^\W\d]\w*)", re.I)


def _named_bases(line: str, data: pd.DataFrame, stored: Dict[str, Any]) -> str:
    """``ib(last).g`` / ``ib(freq).g`` / ``ib(first).g`` written as
    ``ib#.g`` with the level they name in the estimation sample: the
    largest level, the most frequent one (the smallest of several), the
    smallest (Stata 18 reports e.g. ``1.g 2b.g 3.g`` after ``ib(freq).g``)."""
    head = line.split(",", 1)[0]
    sample = (
        _qualified(line, data, stored) if re.search(r"\s(?:if|in)\s", head) else data
    )
    used = [n for n in dict.fromkeys(re.findall(r"[^\W\d]\w*", head))
            if n in sample.columns]  # fmt: skip
    if used:
        sample = sample.loc[sample[used].notna().all(axis=1)]

    def level(m: "re.Match[str]") -> str:
        name = m.group(2)
        if name not in sample.columns:
            return m.group(0)
        counts = pd.to_numeric(sample[name], errors="coerce").dropna().value_counts()
        if counts.empty:
            return m.group(0)
        rule = m.group(1).lower()
        if rule == "freq":
            top = counts[counts == counts.max()]
            value = float(min(top.index))
        else:
            value = float(max(counts.index) if rule == "last" else min(counts.index))
        if value != round(value) or value < 0:
            raise StataExprError(
                f"{name}: factor variables may not contain noninteger or "
                "negative values (Stata r(452))"
            )
        return f"ib{int(value)}.{name}"

    return _NAMED_BASE.sub(level, line)


def _check_factor_levels(data: pd.DataFrame, arguments: Dict[str, Any]) -> None:
    """Stata refuses ``i.g`` where ``g`` takes a negative or non-integer
    value in the sample (r(452), "factor variables may not contain
    noninteger values" / "... negative values")."""
    texts = [v for v in arguments.values() if isinstance(v, str)]
    for value in arguments.values():
        if isinstance(value, list):
            texts.extend(v for v in value if isinstance(v, str))
    formula = " ".join(texts)
    factors = dict.fromkeys(re.findall(r"C\(\s*([^\W\d]\w*)", formula))
    used = [n for n in dict.fromkeys(re.findall(r"[^\W\d]\w*", formula))
            if n in data.columns]  # fmt: skip
    if not factors or not used:
        return
    rows = data[used].notna().all(axis=1)
    for name in factors:
        if name not in data.columns:
            continue
        col = data.loc[rows, name]
        if not pd.api.types.is_numeric_dtype(col):
            continue
        x = col.to_numpy(dtype=float, na_value=np.nan)
        x = x[~np.isnan(x)]
        if np.any(x != np.round(x)):
            raise StataExprError(
                f"{name}: factor variables may not contain noninteger values "
                "(Stata r(452))"
            )
        if np.any(x < 0):
            raise StataExprError(
                f"{name}: factor variables may not contain negative values "
                "(Stata r(452))"
            )


def _factor_columns(data: pd.DataFrame, arguments: Dict[str, Any]) -> pd.DataFrame:
    """Indicator columns for ``i.g`` in an argument that lists columns.

    A formula reads ``C(g)``; an estimator that takes its covariates as a
    list of column names (``psmatch2 d i.g x``, ``teffects ... (d i.g)``)
    needs the indicators to exist. They are built here, one per level but
    the base (the smallest, or the one named by ``ib#.``), and the
    argument is rewritten to name them. Rows with a missing level stay
    missing, so the estimator drops them as Stata does.
    """
    built: Dict[str, List[str]] = {}
    for key, value in list(arguments.items()):
        if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            continue
        if key in _RAW_VARLISTS and any(
            v not in data.columns and _FACTOR_SYNTAX.search(v) for v in value
        ):
            from ._stata import _fv_token

            value = [(_fv_token(v) or v) if v not in data.columns else v for v in value]
            arguments[key] = value
        if any(
            v not in data.columns
            and _nocons.is_product(v)
            and not _FACTOR_ARGUMENT.match(v)
            for v in value
        ):
            data, arguments[key] = _nocons.product_columns(data, value)
            continue
        if not any(_FACTOR_ARGUMENT.match(v) for v in value):
            continue
        names: List[str] = []
        for term in value:
            m = _FACTOR_ARGUMENT.match(term)
            if m is None or m.group(1) not in data.columns:
                names.append(term)
                continue
            if term not in built:
                source = data[m.group(1)]
                levels = sorted(source.dropna().unique())
                base = levels[0] if m.group(2) is None else float(m.group(2))
                cols = {}
                for level in levels:
                    if level == base:
                        continue
                    label = (
                        f"{level:g}"
                        if isinstance(level, (int, float, np.number))
                        else str(level)
                    )
                    name = f"_I{m.group(1)}_{label}".replace(".", "_").replace("-", "m")
                    cols[name] = np.where(
                        source.isna(), np.nan, (source == level) * 1.0
                    )
                data = data.assign(**cols)
                built[term] = list(cols)
            names.extend(built[term])
        arguments[key] = names
    return data


def _declared_delta(line: str) -> float:
    """The ``delta(#)`` of a ``tsset`` / ``xtset`` line (1 without one)."""
    options = line.partition(",")[2]
    # up to the last ")": every "(" read below closes, so the scan is linear
    options = options[: options.rfind(")") + 1]
    found = re.findall(r"\bdel(?:ta?)?\(([^)]*)\)", options, re.I)
    if not found:
        return 1.0
    delta = found[-1].strip()
    try:
        return float(delta)
    except ValueError:
        raise StataExprError(
            f"delta({delta}) is not implemented; a number of time units is"
        ) from None


def _apply_report_level(result: Any, alpha: float, line: str) -> None:
    """``level(#)`` on a command whose sp function takes no ``alpha``.

    The level does not change the fit, only the intervals reported. A fit
    whose intervals are estimate -/+ critical value x SE (EconometricResults)
    takes the level here, so ``conf_int()`` / ``summary()`` report it as Stata
    does. Any other result keeps the intervals it was built with, and the
    caller is told so instead of reading 95% intervals as the level asked for.
    """
    from ...core.results import EconometricResults

    level = round(100 * (1 - alpha), 8)
    stored = (
        (getattr(result, "data_info", None) or {}).get("stored_ci")
        if isinstance(result, EconometricResults)
        else None
    )
    if isinstance(result, EconometricResults) and not stored:
        result.alpha = alpha
        result.model_info["alpha"] = alpha
        # conf_int_lower / conf_int_upper are cached at the fit-time level
        result._compute_statistics()
        return
    current = getattr(result, "alpha", None)
    shown = (
        f"{100 * (1 - float(current)):g}%"
        if isinstance(current, (int, float))
        else "the default level"
    )
    message = (
        f"sp.stata: {line.strip()!r} asked for level({level:g}), but this "
        f"result's intervals were computed at {shown} and cannot be "
        "rescaled; they are returned unchanged."
    )
    warnings.warn(message, UserWarning, stacklevel=4)
    diagnostics = getattr(result, "diagnostics", None)
    if isinstance(diagnostics, dict):
        diagnostics["level_not_applied"] = message


def _weighted_sample(data: pd.DataFrame, weights: Any) -> pd.DataFrame:
    """The rows Stata keeps under a weight clause.

    An observation whose weight is missing or zero is not part of the
    estimation sample in Stata (``[pw = ipw]`` after trimming the propensity
    score, a kernel weight that is zero outside the bandwidth). The sp
    estimators refuse such weights instead, so the rows are dropped here.
    Negative weights are left for the estimator to refuse, as Stata does.
    """
    if not isinstance(weights, str) or weights not in data.columns:
        return data
    w = pd.to_numeric(data[weights], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(w) & (w != 0)
    return data if keep.all() else data.loc[keep]


class StataSession:
    """State carried from one Stata command to the next.

    ``sp.stata`` is one session run over the lines of a snippet. The session
    holds what Stata would hold between commands: the data in memory (after
    ``generate`` / ``keep`` / ``sort``), the ``xtset`` declaration, the
    defined macros and the most recent estimation result.

    Attributes
    ----------
    data : pandas.DataFrame or None
        The data as the next command will see it. The caller's DataFrame is
        never modified; the first data step works on a copy.
    last : object
        The most recent estimation result (what ``test`` / ``margins`` use).
    last_data : pandas.DataFrame or None
        The rows that result was fitted on.
    output : object
        What the most recent command returned.
    """

    def __init__(self, data: Optional[pd.DataFrame] = None, *, result: Any = None):
        from ._stata_script import MacroTable

        self._steps = None if data is None else DataSteps(data)
        self._macros = MacroTable()
        self.panel: Tuple[Optional[str], Optional[str]] = (None, None)
        self.survival: Optional[Tuple[Any, ...]] = None
        self.last = result
        self.last_data = data
        self.output: Any = result
        #: every estimation command run, in order, as typed
        self.estimation_commands: List[str] = []
        self._last_call: Optional[Dict[str, Any]] = None
        self._quiet_blocks = 0
        #: the block being collected (`forvalues ... {` up to its `}`)
        self._flow: Optional[Dict[str, Any]] = None
        #: whether the `if` block just run was taken, for a following `else`
        self._if_taken: Optional[bool] = None
        self._temp_count = 0
        self._program_depth = 0
        #: datasets of the session by name (`save`, or files= of sp.stata)
        self.files: Dict[str, pd.DataFrame] = {}
        #: a caller's way to find a dataset by name (the log replay's)
        self.file_loader: Any = None
        #: frames other than the one in memory, and the links between them
        self.frames: Dict[str, Any] = {}
        self.frame = "default"
        self.links: Dict[Tuple[str, str], str] = {}
        self._macros.evaluator = lambda name: macro_value(self, name)
        #: models named by `estimates store`: name -> (result, data, call)
        self.estimates: Dict[str, Tuple[Any, Any, Any]] = {}
        #: `constraint define #`: number -> text of the restriction
        self.constraints: Dict[int, str] = {}
        #: columns a command needed for its own run (a weight expression)
        self._scratch: list = []
        #: True while the data in memory hold random draws
        self.simulated = False
        #: programs defined by `program name ... end`: name -> body lines
        self.programs: Dict[str, list] = {}
        self._defining: Optional[Tuple[str, list]] = None
        #: `return scalar` values of the program being run
        self._returned: Optional[Dict[str, float]] = None
        self._translations: Dict[Any, Dict[str, Any]] = {}
        #: what earlier commands left behind: r(), e(), _b[], _se[], scalars.
        #: "rng" feeds rnormal() / runiform(); `set seed` reseeds it.
        self.stored: Dict[str, Any] = {
            "r": {},
            "scalars": {},
            "rng": np.random.default_rng(),
        }
        if self._steps is not None:
            self._steps.stored = self.stored
            self._steps.adopt_missing_codes(self._steps.data)
        if result is not None:
            self._store_estimates(result)
        if data is not None:
            self._adopt_xtset(data)

    def warn(self, message: str) -> None:
        warnings.warn(message, UserWarning, stacklevel=4)

    def _declare_panel(self, line: str) -> bool:
        """Run a ``tsset`` / ``xtset`` line; False when ``line`` is neither."""
        from ._stata_script import panel_declaration

        declared = panel_declaration(line)
        if declared is None:
            return False
        try:
            delta = _declared_delta(line)
            if self._steps is not None and declared[1] is not None:
                check_delta(self._steps.data, declared[0], declared[1], delta)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Declare the step the time variable has.",
                diagnostics={"command": line},
            ) from exc
        self.stored["ts_delta"] = delta
        self.panel = declared
        self.stored["time_var"] = declared[1]
        self.stored["panel_var"] = declared[0]
        if self._steps is not None:
            # tsset / xtset leave the data sorted by panel and time
            keys = [k for k in declared if k and k in self._steps.data.columns]
            if keys and not self._steps.data.empty:
                self._steps._sort(keys, None)
        return True

    def _adopt_xtset(self, data: pd.DataFrame) -> None:
        """Take the panel declaration ``sp.xtset`` stored on ``data``.

        A Stata dataset carries its ``xtset`` with it, so ``use`` restores
        it; ``sp.xtset`` stores it in ``data.attrs``, which ``sp.stata``
        reads the same way: as if the snippet began with ``xtset id time,
        delta(#)`` (or ``tsset time``), including the sort by panel and
        time. A declaration naming columns the data no longer has (attrs
        travel with column subsets) is ignored with a warning.
        """
        from ...utils.tsops import get_xtset

        decl = get_xtset(data)
        if not decl:
            return
        unit, time = decl.get("id"), decl.get("time")
        names = [v for v in (unit, time) if v]
        absent = [v for v in names if v not in data.columns]
        if not names or absent:
            self.warn(
                f"sp.stata: the sp.xtset declaration names {absent or names}, "
                "which the data do not have; it is ignored."
            )
            return
        delta = float(decl.get("delta") or 1.0)
        line = f"xtset {unit} {time or ''}" if unit else f"tsset {time}"
        if delta != 1.0:
            line = f"{line.strip()}, delta({delta:.17g})"
        self._declare_panel(line.strip())

    def use(self, data: pd.DataFrame) -> None:
        """Replace the data in memory, as Stata's ``use file, clear`` does.

        ``sp.stata`` itself never reads a file; a caller that has loaded one
        hands it over here. The panel declaration is dropped with the data.
        """
        if self._steps is None:
            self._steps = DataSteps(data)
            self._steps.stored = self.stored
            self._steps.adopt_missing_codes(data)
        else:
            self._steps.replace_data(data.copy())
            self._steps._float = set()
        self.simulated = False
        self.panel = (None, None)
        self.survival = None
        self.stored.pop("time_var", None)
        self.stored.pop("ts_delta", None)
        self.stored.pop("panel_var", None)
        self._adopt_xtset(data)

    def append(self, other: pd.DataFrame) -> None:
        """Add the rows of ``other`` below the data (``append using``).

        Variables present on one side only are missing on the other.
        """
        if self._steps is None:
            self.use(other)
            return
        self._steps.replace_data(
            pd.concat([self._steps.data, other], ignore_index=True, sort=False)
        )

    def _importance_weights(self, line: str) -> str:
        """``regress ... [iw = w]`` as ``[aw = w]`` when the two coincide.

        `regress` with importance weights divides the residual sum of
        squares by ``sum(w) - k``; with analytic weights the weights are
        first rescaled to sum to N. When the nonzero weights already sum to
        the number of observations that carry them -- which is how matching
        weights such as ``cem_weights`` are built -- the two are the same
        regression. Otherwise the line is left for the translation to refuse.
        """
        m = _IWEIGHT.search(line)
        data = self.data
        if m is None or data is None or m.group(2) not in data.columns:
            return line
        if not re.match(r"\s*(?:qui(?:etly)?\s+)?reg(?:ress)?\b", line):
            return line
        w = pd.to_numeric(data[m.group(2)], errors="coerce").to_numpy(dtype=float)
        w = w[np.isfinite(w) & (w != 0)]
        if w.size == 0 or np.any(w < 0) or abs(w.sum() - w.size) > 1e-6 * w.size:
            return line
        return line[: m.start()] + f"[aw={m.group(2)}]" + line[m.end() :]

    def value(self, expr: str) -> float:
        """A scalar Stata expression, e.g. ``_b[x] * r(mean)``."""
        frame = self.data
        if frame is None or frame.empty:
            # a scalar does not need data in memory (`clear`, then `scalar`)
            columns = [] if frame is None else list(frame.columns)
            frame = pd.DataFrame({c: [np.nan] for c in columns} or {"_": [0.0]})
        # a scalar expression is evaluated in the first observation; one
        # that counts rows or subscripts (`_N`, `x[_N]`) needs all of them
        whole = re.search(r"\b_[nN]\b|\[", expr) is not None
        out = evaluate(expr, frame if whole else frame.iloc[:1], self.stored)
        if out.dtype == object:
            raise StataExprError("the expression is a string, not a number")
        return float(out[0])

    def _store_estimates(self, result: Any) -> None:
        params = getattr(result, "params", None)
        ses = getattr(result, "std_errors", None)
        if (self._last_call or {}).get("tool") == "xtevent":
            # params is the average effect; e(b) has the event times
            table = result.model_info["coef_table"]
            params, ses = table["estimate"], table["se"]
        if params is None:
            return
        if isinstance(params, np.ndarray):
            # results that keep bare arrays (sp.finegray) name them in
            # `covariates` and their standard errors in `bse`
            names = list(getattr(result, "covariates", None) or [])
            if len(names) != params.size:
                return
            params = pd.Series(params, index=names)
            if isinstance(ses, np.ndarray):
                ses = pd.Series(ses, index=names)
            elif ses is None and getattr(result, "bse", None) is not None:
                ses = pd.Series(np.asarray(result.bse), index=names)
        b = {str(k): float(v) for k, v in dict(params).items()}
        se = {} if ses is None else {str(k): float(v) for k, v in dict(ses).items()}
        for alias in ("Intercept", "const"):
            if alias in b:
                b["_cons"] = b[alias]
                if alias in se:
                    se["_cons"] = se[alias]
        # the Stata spelling of a factor level or an interaction, so that
        # _b[1.d#3.t] finds the column the estimator named its own way
        for held in (b, se):
            for name in list(held):
                held.setdefault(coefficient_key(name), held[name])
                # a factor coded without a base (ibn.g, or i.g#c.x without
                # i.g) is named C(g)[1.0]; Stata calls it 1.g / 1.g#c.x
                full = _FULL_RANK_LEVEL.sub(r"\2.\1", name)
                if full != name:
                    held.setdefault(coefficient_key(full), held[name])
        e: Dict[str, float] = {}
        for key, attr in (("N", "nobs"), ("r2", "r2"), ("r2_a", "r2_adj")):
            got = getattr(result, attr, None)
            if isinstance(got, (int, float, np.integer, np.floating)):
                e[key] = float(got)
        e.update(_e_scalars(result))
        # e(rank): the number of coefficients estimated (omitted terms are
        # not in params)
        e.setdefault("rank", float(len(dict(params))))
        self.stored["_b"], self.stored["_se"], self.stored["e"] = b, se, e

    def _store_r(self, tool: str, arguments: Dict[str, Any], frame: Any) -> None:
        """r() after an r-class command, at full precision."""
        r: Dict[str, float] = {}
        out = self.output
        weights = arguments.get("weights")
        if tool == "sumstats" and isinstance(frame, pd.DataFrame) and weights:
            # with analytic weights r() holds the weighted statistics
            import statspai as sp

            names = arguments.get("vars") or [c for c in frame.columns if c != weights]
            wanted = ["n", "mean", "sd", "variance", "min", "max", "skewness",
                      "kurtosis", "p1", "p5", "p10", "p25", "p50", "p75", "p90",
                      "p95", "p99"]  # fmt: skip
            got: Any = sp.sumstats(frame, vars=[names[-1]], stats=wanted,
                                   weights=weights, output="numeric")  # fmt: skip
            row = got.iloc[0].to_numpy(dtype=float)
            r = dict(zip(["N", "mean", "sd", "Var", "min", "max", "skewness",
                          "kurtosis", "p1", "p5", "p10", "p25", "p50", "p75", "p90",
                          "p95", "p99"], (float(v) for v in row)))  # fmt: skip
            w = pd.to_numeric(frame[weights], errors="coerce")
            r["sum_w"] = float(w[frame[names[-1]].notna() & (w > 0)].sum())
            r["sum"] = r["mean"] * r["N"]
        elif tool == "sumstats" and isinstance(frame, pd.DataFrame):
            names = arguments.get("vars") or list(frame.columns)
            col = frame[names[-1]]
            if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                x = col.dropna().to_numpy(dtype=float)
                r = {"N": float(x.size)}
                if not x.size:
                    # no observations: Stata leaves the moments missing
                    r.update(mean=np.nan, sd=np.nan, Var=np.nan, min=np.nan,
                             max=np.nan, sum=0.0, sum_w=0.0)  # fmt: skip
                if x.size:
                    r.update(mean=float(x.mean()), sum=float(x.sum()),
                             min=float(x.min()), max=float(x.max()))  # fmt: skip
                if x.size > 1:
                    r.update(sd=float(x.std(ddof=1)), Var=float(x.var(ddof=1)))
                if x.size:
                    # what `summarize, detail` adds
                    for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
                        r[f"p{q}"] = stata_percentile(x, q)
                    dev = x - x.mean()
                    m2 = float(np.mean(dev**2))
                    if m2 > 0:
                        r["skewness"] = float(np.mean(dev**3) / m2**1.5)
                        r["kurtosis"] = float(np.mean(dev**4) / m2**2)
        elif tool == "test" and isinstance(out, dict):
            df = out.get("df")
            q, resid = df if isinstance(df, tuple) else (df, None)
            r = {"p": float(out["pvalue"]), "df": float(q)}
            if out.get("distribution") == "F":
                r["F"] = float(out["statistic"])
                if resid is not None:
                    r["df_r"] = float(resid)
            else:
                r["chi2"] = float(out["statistic"])
        elif tool == "pwcorr" and isinstance(frame, pd.DataFrame):
            names = [v for v in (arguments.get("variables") or arguments.get("vars")
                                 or []) if v in frame.columns]  # fmt: skip
            if len(names) >= 2:
                pair = frame[names[:2]].dropna()
                if arguments.get("listwise") or len(names) == 2:
                    pair = frame[names].dropna()[names[:2]]
                values = pair.to_numpy(dtype=float)
                r = {"N": float(len(pair)),
                     "rho": float(np.corrcoef(values.T)[0, 1])}  # fmt: skip
        elif tool in _CLASSIC_R:
            r = _CLASSIC_R[tool](out)
        elif tool == "cronbach_alpha" and hasattr(out, "average_interitem"):
            # alpha: r(cov), or r(rho) with std
            what = "rho" if out.standardized else "cov"
            r = {"alpha": float(out.alpha), "k": float(out.n_items),
                 what: float(out.average_interitem)}  # fmt: skip
        elif tool == "estat" and isinstance(out, dict) and "statistic" in out:
            label = str(out.get("statistic_label") or "")
            key = "F" if label.startswith("F") else "chi2"
            r = {key: float(out["statistic"])}
            if out.get("pvalue") is not None:
                # csdid's pre-trend test stores r(pchi2)
                name = "pchi2" if arguments.get("test") == "pretrend" else "p"
                r[name] = float(out["pvalue"])
            for name in ("df", "df1", "df2"):
                if isinstance(out.get(name), (int, float, np.integer, np.floating)):
                    r[{"df1": "df_m", "df2": "df_r"}.get(name, name)] = float(out[name])
        elif tool == "lincom" and isinstance(out, dict) and "estimate" in out:
            # Stata 18: r(t) and r(df) after a fit with t inference, r(z)
            # (and no r(df)) after logit, xtreg, re and the like
            lb, ub = out["ci"]
            alpha = float(arguments.get("alpha", 0.05))
            r = {"estimate": float(out["estimate"]), "se": float(out["se"]),
                 "p": float(out["pvalue"]), "lb": float(lb), "ub": float(ub),
                 "level": round(100 * (1 - alpha), 8)}  # fmt: skip
            if out.get("distribution") == "t" and out.get("df") is not None:
                r["t"], r["df"] = float(out["statistic"]), float(out["df"])
            else:
                r["z"] = float(out["statistic"])
        elif tool == "ttest":
            r = {"t": float(out.statistic), "df_t": float(out.df),
                 "p": float(out.pvalue), "se": float(out.se)}  # fmt: skip
        elif tool == "bitest":
            r = {"N": float(out.n_obs), "k": float(out.successes),
                 "P_p": float(out.p_null), "p": float(out.pvalue),
                 "p_l": float(out.pvalue_less),
                 "p_u": float(out.pvalue_greater)}  # fmt: skip
            if out.k_opposite is not None:
                r["k_opp"] = float(out.k_opposite)
        iid = out.get("iid_errors") if isinstance(out, dict) else None
        if isinstance(iid, dict):
            # `estat overid` after ivregress: r(sargan), r(basmann), r(score)
            for key, name in (("sargan", "sargan"), ("basmann", "basmann"),
                              ("anderson_rubin", "ar"), ("basmann_f", "basmann_f")):  # fmt: skip
                if key in iid:
                    r[name] = iid[key]
                    r[f"p_{name}"] = iid[f"{key}_pvalue"]
            if "score" in out:
                r["score"], r["p_score"] = out["score"], out["score_pvalue"]
        self.stored["r"] = r

    @property
    def data(self) -> Optional[pd.DataFrame]:
        return None if self._steps is None else self._steps.data

    def run(self, line: str) -> bool:
        """Run one command. Returns ``False`` for a line that produces no
        output (a macro definition, ``xtset``, a data step, a setting)."""
        try:
            if self._defining is not None:
                # inside `program ... end`: the line belongs to the body
                handled = program_line(self, line)
                return bool(handled)
            # one number per command, so that regexs() can tell whether the
            # regexm() it reads ran in the same command
            self.stored["_command"] = self.stored.get("_command", 0) + 1
            if self._flow is None:
                # `local m`v' = 5`: the macro's name is built first
                line = macro_name_expanded(self, line)
                try:
                    tooled = tool_line(self, line)
                except StataExprError as exc:
                    raise MethodIncompatibility(
                        f"sp.stata: cannot run {line!r}: {exc}.",
                        recovery_hint="Write this step in Python around "
                        "sp.stata(...) or the sp.* call.",
                        diagnostics={"command": line},
                    ) from exc
                if tooled is not None:
                    return tooled
            flowed = flow_line(self, line)
            if flowed is not None:
                return flowed
            if macro_line(self, line):
                return False
            if _QUIET_BLOCK.match(line):
                self._quiet_blocks += 1
                return False
            if self._quiet_blocks and line.strip() == "}":
                self._quiet_blocks -= 1
                return False
            captured = _CAPTURE.match(line)
            if captured is not None:
                # `capture cmd`: an error Stata would raise (a variable that
                # is not there, `restore` without `preserve`) is swallowed;
                # a command this runner cannot translate still stops it
                try:
                    produced = self.run(captured.group(1))
                    self.stored["_rc"] = 0.0
                    return produced
                except MethodIncompatibility as exc:
                    if isinstance(exc.__cause__, StataExprError):
                        self.stored["_rc"] = _return_code(str(exc))
                        return False
                    raise
                except KeyError:
                    # a variable that is not there
                    self.stored["_rc"] = 111.0
                    return False
            quiet = _QUIETLY.match(line)
            if quiet is not None:
                line = quiet.group(1)
            return self._run(line)
        finally:
            if self._scratch and self._steps is not None:
                held = [c for c in self._scratch if c in self._steps.data.columns]
                if held:
                    before = self._steps.data
                    self._steps.data = before.drop(columns=held)
                    sample = self.stored.get("e_sample")
                    if sample is not None and sample[0] == id(before):
                        # the same rows: e(sample) still describes them
                        self.stored["e_sample"] = (id(self._steps.data),) + tuple(
                            sample[1:]
                        )
                self._scratch = []
            if self.stored.pop("random_draws", False):
                self.simulated = True
                warnings.warn(
                    "sp.stata: the random numbers come from numpy, not from "
                    "Stata's generator, so a simulated dataset differs from "
                    "Stata's draw by draw (same design, another sample).",
                    UserWarning,
                    stacklevel=3,
                )

    def _run(self, line: str) -> bool:
        import statspai as sp

        from ._stata import from_stata
        from ._stata_choice import choice_line
        from ._stata_models import constraint_line, constraints_written_out, rotate_line
        from ._stata_programs import run_simulate
        from ._stata_resample import estat_bootstrap_line, resample_line
        from ._stata_script import ScriptError, control_flow, survival_declaration

        handled_program = program_line(self, line)
        if handled_program is not None:
            return handled_program
        everything = re.match(
            r"(\s*su(?:m(?:m(?:a(?:r(?:i(?:ze?)?)?)?)?)?)?)\s+_all\b(.*)\Z",
            line,
            re.S | re.I,
        )
        if everything is not None:
            line = everything.group(1) + everything.group(2)  # no varlist: all
        simulated = run_simulate(self, line)
        if simulated is not None:
            return simulated
        data = self.data
        columns = None if data is None else list(data.columns)
        flow = control_flow(line)
        if flow is not None:
            raise MethodIncompatibility(
                f"sp.stata: {line!r} is control flow ({flow}); loops, programs "
                "and blocks are not run.",
                recovery_hint="Write the loop in Python around sp.stata(...) "
                "or the sp.* call.",
                diagnostics={"command": line},
            )
        try:
            line = self._results_in_macros(line)
            if self._define_from_expression(line) or self._macros.define(line):
                return False
            line = self._macros.expand(line)
        except ScriptError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}",
                recovery_hint="Define the macro with `global name ...` / "
                "`local name ...` above the command, or write it out.",
                diagnostics={"command": line},
            ) from exc
        typed_line = line  # as written, for e(cmdline)
        logistic = re.match(r"(\s*)logistic\b(.*)\Z", line, re.S | re.I)
        if logistic is not None:
            # the same model as `logit`; only the table shows exp(b)
            body = logistic.group(2)
            line = f"{logistic.group(1)}logit{body}" + (
                ", or" if "," not in body else " or"
            )
        try:
            st = survival_declaration(line)
        except ScriptError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                diagnostics={"command": line},
            ) from exc
        if st is not None:
            self.survival = st
            return False
        if self._steps is None and re.match(r"\s*restore\s*$", line):
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: `restore` without a `preserve`.",
                diagnostics={"command": line},
            ) from StataExprError("`restore` without a `preserve`")
        try:
            multi = multi_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Do this step in pandas and pass the prepared "
                "DataFrame as data=.",
                diagnostics={"command": line},
            ) from exc
        if multi is not None:
            return multi
        try:
            matrix = matrix_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Hold the table in numpy or pandas instead.",
                diagnostics={"command": line},
            ) from exc
        if matrix is not None:
            return matrix
        if self._declare_panel(line):
            return False
        if self._steps is not None:
            try:
                if self._steps.apply_label(line):
                    return False
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Attach the labels in Python with "
                    "sp.label_var / sp.label_values and drop the line.",
                    diagnostics={"command": line},
                ) from exc
        try:
            resampled = resample_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Call sp.jackknife(data, statistic) or "
                "sp.bootstrap(data, statistic) with the statistic as a function.",
                diagnostics={"command": line},
            ) from exc
        if resampled is not None:
            return resampled
        try:
            tabled = estat_bootstrap_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Run the bootstrap in the same session first.",
                diagnostics={"command": line},
            ) from exc
        if tabled is not None:
            return tabled
        try:
            chosen = choice_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Build the alternative-specific columns and "
                "call sp.clogit(data, y=, x=, group=) directly.",
                diagnostics={"command": line},
            ) from exc
        if chosen is not None:
            return chosen
        try:
            irf_done = irf_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Call result.irf(...) / result.fevd(...) on the "
                "fitted VAR directly.",
                diagnostics={"command": line},
            ) from exc
        if irf_done is not None:
            return irf_done
        try:
            rotated = rotate_line(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Call .rotate('varimax' | 'promax') on the "
                "result of sp.factor.",
                diagnostics={"command": line},
            ) from exc
        if rotated is not None:
            return rotated
        if _SKIPPED.match(line):
            # session settings and output-only commands: nothing to run
            return False
        if re.match(r"\s*vif\s*(?:,|$)", line, re.I):
            # the name the command had before it became `estat vif`
            line = "estat " + line.strip()
        if _NOT_PRODUCED.match(line):
            warnings.warn(
                f"sp.stata: skipped {line.split()[0]!r}: graphs are not drawn "
                "and files are not written. No estimate depends on it.",
                UserWarning,
                stacklevel=3,
            )
            return False
        if constraint_line(self.constraints, line):
            return False
        try:
            line = constraints_written_out(self.constraints, line)
        except KeyError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: constraint {exc.args[0]} is "
                "not defined.",
                recovery_hint="Put `constraint define # ...` above the command.",
                diagnostics={"command": line},
            ) from exc
        fweight: Optional[str] = None
        try:
            handled = run_session_command(self, line)
            if handled is None:
                line, fweight = prepare_weights(self, line)
        except StataExprError as exc:
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {exc}.",
                recovery_hint="Do this step in pandas and pass the prepared "
                "DataFrame as data=.",
                diagnostics={"command": line},
            ) from exc
        if handled is not None:
            return handled
        data = self.data
        columns = None if data is None else list(data.columns)
        if self.panel[1] is not None and has_ts_operator(line):
            # L.x / D.x / L(1/4).x against the declared time variable
            naming_only = re.match(r"\s*(?:test|lincom)\b", line) is not None
            try:
                made = None if self._steps is None else self._steps.ts_derived
                line, columns_added = rewrite_ts_operators(
                    line,
                    None if naming_only else data,
                    self.panel,
                    made,
                    self.stored.get("ts_delta", 1.0),
                )
                if self._steps is not None:
                    self._steps.ts_panel = self.panel
                    for name, values in columns_added.items():
                        if name not in self._steps.data.columns:
                            # a helper for this line only: Stata has no
                            # variable x_L1, so `x*` must not find one
                            self._scratch.append(name)
                        self._steps.add_column(name, values, double=True, refresh=True)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Build the lag as a column in pandas and "
                    "pass the prepared DataFrame.",
                    diagnostics={"command": line},
                ) from exc
            data = self.data
            columns = None if data is None else list(data.columns)
        scalar = _SCALAR.match(line)
        show = None if scalar else _DISPLAY.match(line)
        if scalar is not None:
            expr = scalar.group(2).strip()
        elif show is not None:
            # text, formats and several items: the line as Stata prints it
            try:
                items = display_items(self, show.group(1))
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Compute the value in Python from the result.",
                    diagnostics={"command": line},
                ) from exc
            numbers = [i for i in items if not isinstance(i, str)]
            dated = any(fmt and fmt.lstrip("%-0123456789.").startswith("t")
                        for _, fmt in numbers)  # fmt: skip
            if len(numbers) == 1 and not dated:
                # one number, with or without text around it: the number,
                # which prints (str) as the line Stata prints
                self.output = DisplayedNumber(numbers[0][0], display_text(items))
            else:
                self.output = display_text(items)
            return True
        if scalar is not None or show is not None:
            try:
                number = self.value(expr)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Only a single numeric expression is "
                    "evaluated; compute it in Python from the result.",
                    diagnostics={"command": line},
                ) from exc
            if scalar:
                self.stored["scalars"][scalar.group(1)] = number
                return False
            self.output = number
            return True
        if self._steps is not None:
            try:
                if self._predict(line) or self._steps.apply(line):
                    return False
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Do this step in pandas, pass the prepared "
                    "DataFrame as data= and drop the line.",
                    diagnostics={"command": line},
                ) from exc
        line = self._scalars_in_restriction(line)
        line = self._boundary_points(line)
        if data is not None and _NAMED_BASE.search(line):
            try:
                line = _named_bases(line, data, self.stored)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Name the base level: ib#.var.",
                    diagnostics={"command": line},
                ) from exc
        line = self._importance_weights(line)
        key = (line, tuple(columns or ()), self.panel, self.survival)
        out = self._translations.get(key)
        if out is None:
            out = _with_panel(
                line, from_stata(line, columns=columns), self.panel, columns
            )
            out = _with_survival(line, out, self.survival, columns)
            if out.get("ok") and "<stset" in str(out.get("python_code") or ""):
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: the data are not "
                    "declared as survival data.",
                    recovery_hint="Put `stset timevar, failure(eventvar)` "
                    "above the command.",
                    diagnostics={"command": line},
                )
            if len(self._translations) < 512:
                self._translations[key] = out
        out = dict(out)
        if not out.get("ok"):
            # only a near spelling is offered as a typo (`regres` for
            # `regress`), not a different command (`xtserial` for `tsfill`)
            suggestions = [
                s
                for s in out.get("suggestions") or []
                if SequenceMatcher(None, str(out.get("command") or ""), s).ratio()
                >= 0.75
            ]
            if str(out.get("command") or "") in _DATA_LOADING_COMMANDS:
                # The first line of most do-files. The data are the
                # ``data=`` argument, so the line is to be removed, not
                # "done in pandas" (an MCP client has no pandas).
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: sp.stata does not read "
                    "files; it runs on the dataset passed as data=.",
                    recovery_hint=(
                        "Remove this line and pass the file it names as the "
                        "data: sp.stata(commands, data=sp.read_data(path)) in "
                        "Python, or data_path= / data_id= on the tool call."
                    ),
                    diagnostics={"command": line, "translation": out},
                )
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: {out.get('error')}",
                recovery_hint=(
                    f"Did you mean: {', '.join(suggestions)}?"
                    if suggestions
                    else "This command is not supported by sp.stata; do the "
                    "step in pandas or call the sp.* function directly "
                    "(sp.from_stata lists what it translates)."
                ),
                diagnostics={"command": line, "translation": out},
            )
        notes = list(out.get("notes") or [])
        blocking = [n for n in notes if _PLACEHOLDER.search(n)]
        if blocking:
            raise MethodIncompatibility(
                f"sp.stata: {line!r} cannot be run as written. {blocking[0]}",
                recovery_hint=f"Run it directly: {out.get('python_code')}",
                diagnostics={"command": line, "translation": out},
            )
        lost = list(out.get("untranslated_options") or [])
        if out.get("verify_relative_time") and "varlist" in lost and data is not None:
            from ._stata_extra import verify_relative_time

            why = verify_relative_time(out["verify_relative_time"], data)
            if why is not None:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {why}.",
                    recovery_hint="Pass every relative-period indicator but "
                    "-1, or call sp.sun_abraham(event_window=...) directly.",
                    diagnostics={"command": line, "translation": out},
                )
            lost.remove("varlist")
        if out.get("omit_base"):
            lost.remove("noconstant")  # done on the data below
        if out.get("from_previous_iv") and "model" in lost:
            # bare `weakiv`: the model is the IV fit before it, tested on
            # that fit's estimation sample
            from ._stata_ivinfer import fill_from_previous_iv

            filled = fill_from_previous_iv(getattr(self, "_last_call", None))
            if isinstance(filled, str) or self.last_data is None:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: "
                    + (filled if isinstance(filled, str) else "no data")
                    + ".",
                    recovery_hint="Write the model into the line: `weakiv "
                    "ivreg2 y x (d = z), robust`, or call sp.weakrobust.",
                    diagnostics={"command": line, "translation": out},
                )
            out["arguments"] = {**filled, **dict(out.get("arguments") or {})}
            lost.remove("model")
            data = self.last_data
        sample = out.get("unapplied_sample")
        code = str(out.get("python_code") or "")
        chained = out["tool"] == "marginsplot" or code.startswith(
            f"sp.{out['tool']}(result"
        )
        run_data = data
        if sample and not lost and not chained and data is not None:
            # apply the qualifier with Stata's missing-value rules
            try:
                if out.get("sample_as_subset"):
                    # xtevent reads leads and lags from every row
                    rows = _qualified(line, data, self.stored, mask=True)
                    out["arguments"] = {**out["arguments"], "subset": rows}
                else:
                    run_data = _qualified(line, data, self.stored)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: {line!r} cannot be run as written: "
                    f"`{sample}` is not applied ({exc}).",
                    recovery_hint="Filter the DataFrame first (Stata treats "
                    "missing as +infinity in comparisons; pandas does not) "
                    f"and drop the qualifier. Then: {out.get('python_code')}",
                    diagnostics={"command": line, "translation": out},
                ) from exc
            sample = None
            notes = [n for n in notes if not _FILTER_NOTE.search(n)]
        if fweight is not None and run_data is not None and not chained:
            try:
                run_data = expand_frequency(run_data, fweight)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Check the frequency-weight variable.",
                    diagnostics={"command": line},
                ) from exc
        if lost or sample:
            what = []
            if lost:
                what.append("option(s) " + ", ".join(lost) + " are not translated")
            if sample:
                what.append(f"`{sample}` is not applied")
            raise MethodIncompatibility(
                f"sp.stata: {line!r} cannot be run as written: "
                + "; ".join(what)
                + ". Running it would fit a different model.",
                recovery_hint=(
                    (
                        "Filter the DataFrame first (Stata treats missing as "
                        "+infinity in comparisons; pandas does not) and drop "
                        "the qualifier. "
                        if sample
                        else ""
                    )
                    + f"Then run it directly: {out.get('python_code')}"
                ),
                diagnostics={"command": line, "translation": out},
            )
        if out.get("rows_need") and run_data is not None and not chained:
            held = [c for c in out["rows_need"] if c in run_data.columns]
            run_data = run_data.dropna(subset=held)
        if out.get("stack") and run_data is not None:
            run_data = stacked_rows(run_data, out["stack"], line)
        _check_event_codes(line, out, self.survival, run_data)
        for note in notes:
            # "pipe the previous result" is advice for callers of
            # sp.from_stata; this runner does the piping itself.
            if chained and _PIPE_NOTE.search(note):
                continue
            warnings.warn(f"sp.stata: {note}", UserWarning, stacklevel=3)

        fn: Any = sp
        for part in str(out["tool"]).split("."):
            fn = getattr(fn, part)
        arguments = dict(out.get("arguments") or {})
        if out["tool"] == "marginsplot":
            if not isinstance(self.output, pd.DataFrame):
                raise TypeError(
                    f"sp.stata: {line!r} plots the output of a preceding "
                    "`margins` command in the same call."
                )
            self.output = fn(self.output)
        elif chained:
            if self.last is None:
                raise TypeError(
                    f"sp.stata: {line!r} is a post-estimation command; run an "
                    "estimation command first or pass result=."
                )
            if out["tool"] == "wild_cluster_boot":
                # boottest bootstraps the clusters of the regression before it
                fitted = (getattr(self, "_last_call", None) or {}).get("arguments")
                fitted_cluster = (fitted or {}).get("cluster")
                asked = arguments.get("cluster")
                if asked is None and isinstance(fitted_cluster, str):
                    arguments["cluster"] = fitted_cluster
                elif asked is None or (
                    fitted_cluster is not None and asked != fitted_cluster
                ):
                    raise MethodIncompatibility(
                        f"sp.stata: cannot run {line!r}: "
                        + (
                            "the regression before it is not clustered and "
                            "the line names no cluster."
                            if asked is None
                            else f"it bootstraps {asked!r} but the regression "
                            f"before it is clustered on {fitted_cluster!r}."
                        ),
                        recovery_hint="Cluster the regression on one variable "
                        "(`, cluster(g)`), or call "
                        "sp.subcluster_wild_bootstrap for a bootstrap "
                        "cluster finer than the error cluster.",
                        diagnostics={"command": line, "translation": out},
                    )
            if (
                _accepts(fn, "data")
                and "data" not in arguments
                and not _uses_estimation_sample(fn, self.last)
            ):
                if self.last_data is None and "data=df" in code:
                    raise TypeError(f"sp.stata: {line!r} needs data=<DataFrame>.")
                if self.last_data is not None:
                    # the rows the model was fitted on, not the full frame
                    arguments["data"] = self.last_data
            self.output = fn(self.last, **arguments)
            self._store_r(str(out["tool"]), arguments, None)
        elif out["tool"] in ("bitest", "sdtest", "ztest", "ttest", "prtest") and (
            "n" in arguments
        ):
            # the immediate form: counts on the command line, no data
            self.output = fn(**arguments)
            self._store_r(str(out["tool"]), arguments, None)
        elif out["tool"] == "power_ttest":
            # `power twomeans ...` computes from its arguments, no data
            self.output = fn(**arguments)
        else:
            if run_data is None:
                raise TypeError(f"sp.stata: {line!r} needs data=<DataFrame>.")
            is_teffects = re.match(r"\s*(?:\w+\s+)*teffects\b", line) is not None
            if is_teffects:
                try:
                    teffects_before(self, line, out, run_data)
                except StataExprError as exc:
                    raise MethodIncompatibility(
                        f"sp.stata: cannot run {line!r}: {exc}.",
                        recovery_hint="Drop the flagged observations "
                        "(`... if name == 0`) and run the command again.",
                        diagnostics={"command": line},
                    ) from exc
            if out["tool"] == "pscore":
                try:
                    pscore_before(self, line)
                except StataExprError as exc:
                    raise MethodIncompatibility(
                        f"sp.stata: cannot run {line!r}: {exc}.",
                        recovery_hint="Drop the variable or choose another name.",
                        diagnostics={"command": line},
                    ) from exc
            run_data = _weighted_sample(run_data, arguments.get("weights"))
            try:
                _check_factor_levels(run_data, arguments)
            except StataExprError as exc:
                raise MethodIncompatibility(
                    f"sp.stata: cannot run {line!r}: {exc}.",
                    recovery_hint="Recode the variable to the integers 0, 1, "
                    "2, ... (`egen newvar = group(var)`).",
                    diagnostics={"command": line},
                ) from exc
            if out.get("omit_base"):
                run_data = _nocons.omit_base(run_data, arguments, out["omit_base"])
            elif out.get("omit_last") and "formula" in arguments:
                _nocons.omit_last(run_data, arguments, out["omit_last"])
            run_data = _factor_columns(run_data, arguments)
            self.output = fn(data=run_data, **arguments)
            if out.get("report_alpha") is not None:
                _apply_report_level(self.output, float(out["report_alpha"]), line)
            if out["tool"] == "pscore":
                pscore_after(self, line)
            if out["tool"] not in _DESCRIPTIVE_TOOLS:
                self.last = self.output
                self.last_data = run_data
                self._last_call = out
                self.estimation_commands.append(" ".join(typed_line.split()))
                self._store_estimates(self.output)
                if out.get("stack"):
                    stack_after(self, run_data)
                record_sample(self, run_data)
                if re.match(r"\s*(?:\w+\s*:\s*)*(?:qui\w*\s+)?xtreg\b", line):
                    xtreg_extras(self, out, run_data)
                estimation_macros(self, typed_line, logistic is not None)
                if out["tool"] == "hdfe_ols":
                    absorbed_constant(self, out, run_data)
                if out.get("save_fe") or out.get("akm_generate"):
                    from ._stata_akm import felsdvreg_after, saved_effects_after

                    try:
                        if out.get("save_fe"):
                            saved_effects_after(self, out, run_data)
                        else:
                            felsdvreg_after(self, out, run_data)
                    except StataExprError as exc:
                        raise MethodIncompatibility(
                            f"sp.stata: cannot run {line!r}: {exc}.",
                            recovery_hint="Drop or rename the variable the "
                            "command saves into, or reset the index.",
                            diagnostics={"command": line},
                        ) from exc
                if out["tool"] == "psmatch2":
                    psmatch2_after(self, run_data)
                kept = re.search(r",.*\bkeep\(\s*\"?([^)\"]+?)\"?\s*\)", line, re.S)
                if out["tool"] == "synth" and kept:
                    # synth, keep(name): the paths, as the file Stata writes
                    info = getattr(self.output, "model_info", None) or {}
                    if all(k in info for k in ("times", "Y_treated", "Y_synth")):
                        self.files[file_key(kept.group(1))] = pd.DataFrame(
                            {
                                "_time": np.asarray(info["times"], dtype=float),
                                "_Y_treated": np.asarray(info["Y_treated"], float),
                                "_Y_synthetic": np.asarray(info["Y_synth"], float),
                            }
                        )
                if is_teffects:
                    try:
                        teffects_after(self, line, out, run_data)
                    except StataExprError as exc:
                        raise MethodIncompatibility(
                            f"sp.stata: cannot run {line!r}: {exc}.",
                            recovery_hint="Drop generate() and read the "
                            "matches from result.model_info['matched_data'].",
                            diagnostics={"command": line},
                        ) from exc
            else:
                self._store_r(str(out["tool"]), arguments, run_data)
            post = out.get("postprocess")
            if post and self.last is self.output:
                # `regress, beta`: e(b) stays unstandardised and Stata stores
                # the Beta column as e(beta); the fit is returned as is and
                # carries e(beta) in model_info['beta'].
                post_fn: Any = sp
                for part in str(post["tool"]).split("."):
                    post_fn = getattr(post_fn, part)
                derived = post_fn(self.output, **dict(post.get("arguments") or {}))
                if post.get("returned"):
                    # `csdid, agg(event)`: the line shows the aggregation and
                    # a later `estat` still starts from the fit
                    self.output = derived
                key = post.get("attach")
                if key:
                    drop = post.get("drop") or ()
                    self.output.model_info[key] = {
                        str(k): float(v)
                        for k, v in derived.params.items()
                        if str(k) not in drop
                    }
        return True

    def _results_in_macros(self, line: str) -> str:
        """Write out `` `r(mean)' `` / `` `e(N)' ``: a stored result used as
        a macro. The value is the one the session holds from the command
        that left it; a result that is not there is left for the macro
        table to refuse."""

        def repl(m: "re.Match[str]") -> str:
            try:
                out = evaluate(m.group(1), pd.DataFrame({"_": [0.0]}), self.stored)
                return _macro_number(float(out[0]))
            except (StataExprError, TypeError, ValueError):
                return m.group(0)

        return _RESULT_MACRO.sub(repl, line)

    def _define_from_expression(self, line: str) -> bool:
        """``local name = exp`` / ``global name = exp`` with a numeric
        expression the session can evaluate (``r(mean)``, ``_b[x] * 2``,
        ``2010 + 5``). The macro holds the number as text, as in Stata.
        Anything else is left to the macro table, which records the value as
        unknown so that a later use is refused."""
        m = _MACRO_EXPRESSION.match(line.strip())
        if m is None:
            return False
        expr = m.group(3).strip()
        if not expr or expr.startswith(('"', '`"')):
            return False  # a string: the macro table stores the text
        from ._stata_script import ScriptError

        # Only what the session holds decides the value: stored results,
        # coefficients, scalars and arithmetic. An expression that reads the
        # data (`x[1]`, `_N`) is left to the macro table to refuse.
        if re.search(r"\b_[Nn]\b", expr):
            return False
        try:
            expr = self._macros.expand(expr)
            out = evaluate(expr, pd.DataFrame({"_": [0.0]}), self.stored)
        except (ScriptError, StataExprError):
            return False
        if out.dtype == object:
            return False
        number = float(out[0])
        table = (
            self._macros.globals
            if m.group(1).lower().startswith("g")
            else self._macros.locals
        )
        table[m.group(2)] = _macro_number(number)
        return True

    def _scalars_in_restriction(self, line: str) -> str:
        """Write named scalars into a ``test`` / ``lincom`` restriction.

        ``test d1*x + d2*x2 = 0`` with ``scalar d1 = ...`` is legal Stata;
        sp.test reads names as coefficients, so the scalars are replaced by
        their values. A name that is also a coefficient stays a coefficient.
        """
        scalars = self.stored.get("scalars") or {}
        if not scalars or not re.match(r"\s*(?:test|lincom)\b", line):
            return line
        coefficients = self.stored.get("_b") or {}
        for name, number in scalars.items():
            if name in coefficients:
                continue
            line = re.sub(
                rf"(?<![\w.]){re.escape(name)}(?![\w(\[])", repr(float(number)), line
            )
        return line

    def _boundary_points(self, line: str) -> str:
        """Write values that ``rdms`` / ``rdmcplot`` keep in variables into
        the command.

        ``rdms y x1 x2 d, cvar(p1 p2)`` reads its boundary points from the
        leading non-missing values of ``p1`` and ``p2``; ``rdms y x,
        cvar(c) range(lo hi)`` its cutoffs and ranges the same way; and
        ``rdmcplot``'s ``pvar()`` / ``nbinsvar()`` / ... hold one setting
        per cutoff. The translation has no data, so the values are appended
        here as ``cutoff1()``, ``range1()``, ``pvec()`` and so on. Anything
        unexpected is left to the handler, which says what it needs.
        """
        data = self.data
        head = re.match(r"\s*(rdms|rdmcplot)\b", line)
        if head is None or data is None:
            return line

        def leading(name: str, as_text: bool = False) -> Optional[str]:
            if name not in data.columns:
                return None
            col = data[name].dropna()
            if as_text:
                col = col[col.astype(str).str.strip() != ""]
                return " ".join(str(v).strip() for v in col) or None
            try:
                return " ".join(repr(float(v)) for v in col) or None
            except (TypeError, ValueError):
                return None

        extra = []
        if head.group(1) == "rdms":
            cvar = re.search(r"\bc(?:var)?\(\s*(\w+)(?:\s+(\w+))?\s*\)", line)
            if cvar is None or "cutoff1(" in line:
                return line
            for i, name in enumerate(g for g in cvar.groups() if g):
                values = leading(name)
                if values is None:
                    return line
                extra.append(f"cutoff{i + 1}({values})")
            rng = re.search(r"\brange\(\s*(\w+)\s+(\w+)\s*\)", line)
            if rng is not None:
                for i, name in enumerate(rng.groups()):
                    values = leading(name)
                    if values is None:
                        return line
                    extra.append(f"range{i + 1}({values})")
        else:
            for var_opt, vec_opt, text in (
                ("pvar", "pvec", False),
                ("nbinsvar", "nbinsvec", False),
                ("nbinsrightvar", "nbinsrightvec", False),
                ("hvar", "hvec", False),
                ("binselectvar", "binselectvec", True),
            ):
                named = re.search(rf"\b{var_opt}\(\s*(\w+)\s*\)", line)
                if named is None or f"{vec_opt}(" in line:
                    continue
                values = leading(named.group(1), as_text=text)
                if values is not None:
                    extra.append(f"{vec_opt}({values})")
        return f"{line} {' '.join(extra)}" if extra else line

    def _predict(self, line: str) -> bool:
        """``predict [type] newvar [if] [, xb | residuals | leverage | pr]``.

        Stata predicts for every row whose regressors are observed, not only
        the estimation sample; so does this. Covered: the linear prediction,
        residuals and leverage after a linear fit, and the linear index or
        the probability (the default) after ``logit`` / ``probit``. A
        coefficient may be a plain column, an ``i.`` indicator or a product
        of those; with absorbed effects the line is refused.
        """
        from ..._deferred import stats as _stats
        from ._stata_lexer import StataParseError
        from ._stata_lexer import parse as _parse

        try:
            cmd = _parse(line)
        except StataParseError:
            return False
        if cmd.command != "predict":
            return False
        if self.last is None or self._last_call is None or self._steps is None:
            raise StataExprError("`predict` needs an estimation command before it")
        if (self._last_call or {}).get("tool") == "match":
            return self._predict_pscore(cmd)
        kinds = [_PREDICT_KINDS.get(k, k) for k in cmd.options if k]
        unknown = [k for k in kinds if k not in _PREDICT_KINDS.values()]
        if unknown or len(kinds) > 1:
            raise StataExprError(
                f"`predict` option(s) {sorted(cmd.options)} are not implemented; "
                "xb, residuals, leverage and pr are"
            )
        names = list(cmd.varlist)
        double = False
        if len(names) == 2 and names[0] in ("float", "double"):
            double = names[0] == "double"
            names = names[1:]
        if len(names) != 1:
            raise StataExprError("expected `predict [type] newvar`")
        tool = self._last_call.get("tool")
        arguments = self._last_call.get("arguments") or {}
        formula = str(arguments.get("formula") or "")
        binary = tool in ("logit", "probit")
        if tool not in ("regress", "ivreg", "logit", "probit") or "~" not in formula:
            raise StataExprError(
                f"`predict` after sp.{tool} is not implemented (linear, logit "
                "and probit models only)"
            )
        kind = kinds[0] if kinds else ("pr" if binary else "xb")
        if (kind == "pr") != binary and kind in ("pr", "residuals", "leverage"):
            raise StataExprError(f"`predict, {kind}` does not apply after sp.{tool}")
        data = self._steps.data
        params = getattr(self.last, "params")
        total: np.ndarray = np.zeros(len(data))
        design = []
        for term, beta in params.items():
            if term in ("Intercept", "const", "_cons"):
                column = np.ones(len(data))
            elif term in data.columns:
                column = data[term].to_numpy(dtype=float, na_value=np.nan)
            else:
                built = _term_column(str(term), data)
                if built is None and str(term) in self._steps.ts_derived:
                    # L.x / D.x of the fit, read again from the data now
                    built = derived_column(
                        data,
                        self.panel,
                        *self._steps.ts_derived[str(term)],
                        self.stored.get("ts_delta", 1.0),
                    )
                if built is None:
                    raise StataExprError(
                        f"`predict`: coefficient {term!r} is not built from "
                        "columns of the data (plain columns, i. indicators "
                        "and their products are covered)"
                    )
                column = built
            design.append(column)
            total = total + float(beta) * column
        if kind == "residuals":
            outcome = formula.split("~", 1)[0].strip()
            if outcome not in data.columns:
                raise StataExprError(f"`predict`: outcome {outcome!r} is not a column")
            total = data[outcome].to_numpy(dtype=float, na_value=np.nan) - total
        elif kind == "leverage":
            info = getattr(self.last, "data_info", None) or {}
            X = info.get("X")
            if X is None or arguments.get("weights") or tool != "regress":
                raise StataExprError(
                    "`predict, leverage` needs an unweighted sp.regress fit"
                )
            X = np.asarray(X, dtype=float)
            rows = np.column_stack(design)
            if X.shape[1] != rows.shape[1]:
                raise StataExprError("`predict, leverage`: design does not match")
            inverse = _pinv(X.T @ X)
            total = np.einsum("ij,jk,ik->i", rows, inverse, rows)
        elif kind == "pr":
            link = _stats.logistic.cdf if tool == "logit" else _stats.norm.cdf
            total = link(total)
        if cmd.if_cond or cmd.in_range:
            keep = row_mask(data, cmd.if_cond, cmd.in_range, self.stored)
            total = np.where(keep, total, np.nan)
        self._steps.add_column(names[0], total, double=double)
        return True

    def _predict_pscore(self, cmd: Any) -> bool:
        """``predict newvar, ps [tlevel(#)]`` after ``teffects psmatch``:
        the estimated propensity score (of treatment level 1 by default)."""
        options = dict(cmd.options)
        level = str(options.pop("tlevel", "1") or "1").strip()
        if set(options) != {"ps"} or level not in ("0", "1") or len(cmd.varlist) != 1:
            raise StataExprError(
                "after teffects psmatch only `predict newvar, ps [tlevel(0|1)]` "
                "is implemented"
            )
        info = getattr(self.last, "model_info", None) or {}
        matched = info.get("matched_data")
        data = self.last_data
        if matched is None or "_pscore" not in matched or data is None:
            raise StataExprError("`predict, ps` follows `teffects psmatch`")
        if len(matched) != len(data) or self._steps is None:
            raise StataExprError("`predict, ps`: the fit dropped rows")
        ps = matched["_pscore"].to_numpy(dtype=float)
        column = pd.Series(np.nan, index=self._steps.data.index)
        shared = data.index.intersection(column.index)
        if len(shared) != len(data):
            raise StataExprError("`predict, ps`: the data changed since the fit")
        column.loc[data.index] = ps if level == "1" else 1.0 - ps
        self._steps.add_column(cmd.varlist[0], column.to_numpy(), double=False)
        return True
