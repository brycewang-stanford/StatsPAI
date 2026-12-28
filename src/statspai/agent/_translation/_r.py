"""R command → StatsPAI tool-call translator.

Targets the most common R econometrics calls: ``feols`` (fixest),
``felm`` (lfe), ``lm`` (base), ``did`` (Callaway-Sant'Anna's R port),
``synth`` (Synth package). The R input is parsed with a small
regex-based scanner — we don't pull a full R parser dependency for
five common shapes.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._payload import mark_completeness


def _emit(
    tool: str,
    arguments: Dict[str, Any],
    python_code: str,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "tool": tool,
        "arguments": dict(arguments),
        "python_code": python_code,
        "notes": list(notes or []),
        "ok": True,
    }


def _emit_error(message: str, **extra: Any) -> Dict[str, Any]:
    return {"tool": None, "ok": False, "error": message, **extra}


# ---------------------------------------------------------------------------
# Argument parser — handles ``foo(arg1 = "x", arg2 = c("a","b"))`` shapes
# ---------------------------------------------------------------------------


def _split_top_level(s: str, delim: str = ",") -> List[str]:
    """Split on ``delim`` outside any parens / quotes."""
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    in_q: Optional[str] = None
    for ch in s:
        if in_q:
            buf.append(ch)
            if ch == in_q:
                in_q = None
            continue
        if ch in "\"'":
            in_q = ch
            buf.append(ch)
            continue
        if ch in "([":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == delim and depth == 0:
            out.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def _parse_call(line: str) -> Optional[Tuple[str, List[str], Dict[str, str]]]:
    """Parse ``fn(arg1, arg2, key=val, ...)`` into name + positional + kwargs.

    Returns ``None`` if ``line`` doesn't match a function-call shape.
    """
    line = line.strip().rstrip(";").strip()
    # ``pkg::fn(...)`` / ``pkg:::fn(...)``: the namespace only picks the package
    m = re.match(
        r"^(?:[^\W\d][\w.]*\s*<-\s*)?"  # fit <- f(...)
        r"(?:[A-Za-z][\w.]*:::?)?([^\W\d][\w.]*)\s*\((.*)\)\s*$",
        line,
        flags=re.S,
    )
    if not m:
        return None
    fn = m.group(1)
    body = m.group(2)
    parts = _split_top_level(body, ",")
    pos: List[str] = []
    kw: Dict[str, str] = {}
    for p in parts:
        # ``key = value`` (the space around ``=`` is normal R style)
        eq = re.match(r"^([^\W\d][\w.]*)\s*=\s*(.+)$", p, flags=re.S)
        if eq:
            kw[eq.group(1)] = eq.group(2).strip()
        else:
            pos.append(p)
    return fn, pos, kw


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        return s[1:-1]
    return s


def _parse_c_vector(s: str) -> List[str]:
    """``c("a", "b", "c")`` or ``c(a, b)`` → list of stripped strings."""
    s = s.strip()
    m = re.match(r"^c\s*\((.*)\)\s*$", s, flags=re.S)
    if not m:
        return [_strip_quotes(s)]
    parts = _split_top_level(m.group(1), ",")
    return [_strip_quotes(p) for p in parts]


# ---------------------------------------------------------------------------
# fixest formula → (lhs, rhs, fe_terms, iv_lhs, iv_rhs)
# ---------------------------------------------------------------------------


def _parse_fixest_formula(formula: str) -> Dict[str, Any]:
    """Decompose a fixest ``y ~ x | id^year | (d ~ z) | id`` formula.

    Pipes split: outcome+covariates | fixed effects | IV part | clusters.
    Missing trailing pipes ⇒ those parts are empty.
    """
    # Strip wrapping quotes if the formula was passed as a string
    formula = _strip_quotes(formula).strip()
    parts = [p.strip() for p in formula.split("|")]
    main = parts[0] if parts else ""
    fe_part = parts[1].strip() if len(parts) >= 2 else ""
    iv_part = parts[2].strip() if len(parts) >= 3 else ""
    cluster_part = parts[3].strip() if len(parts) >= 4 else ""

    fe_terms: List[str] = []
    if fe_part:
        for term in re.split(r"\s*\+\s*", fe_part):
            # ``id^year`` → ``id^year`` (interaction); we keep verbatim.
            fe_terms.append(term.strip())

    iv_lhs = iv_rhs = ""
    if iv_part:
        m = re.match(r"^\(?\s*(.+?)\s*~\s*(.+?)\s*\)?\s*$", iv_part)
        if m:
            iv_lhs, iv_rhs = m.group(1).strip(), m.group(2).strip()

    return {
        "main": main,
        "fe_terms": fe_terms,
        "iv_lhs": iv_lhs,
        "iv_rhs": iv_rhs,
        "cluster_terms": [
            t.strip() for t in re.split(r"\s*\+\s*", cluster_part) if t.strip()
        ],
    }


# ---------------------------------------------------------------------------
# Per-function handlers
# ---------------------------------------------------------------------------


def _pyfixest_fml(
    main: str,
    fe_terms: List[str],
    iv_lhs: Optional[str] = None,
    iv_rhs: Optional[str] = None,
) -> str:
    """Reassemble a pyfixest formula that :func:`sp.feols` accepts.

    ``sp.feols`` takes the fixed effects and IV inside the formula, not as
    separate arguments: ``depvar ~ exog | fe1 + fe2 | endog ~ instruments``
    (each ``|`` section optional). Note the IV section has NO parentheses —
    ``y ~ x | id | (d ~ z)`` is a pyfixest syntax error, ``y ~ x | id | d ~ z``
    is correct. Building the fml here (rather than emitting a non-existent
    ``sp.fixest(formula, fe=...)`` call) is what makes the translated payload
    actually runnable.
    """
    parts = [main.strip()]
    if fe_terms:
        parts.append(" + ".join(fe_terms))
    if iv_lhs and iv_rhs:
        parts.append(f"{iv_lhs.strip()} ~ {iv_rhs.strip()}")
    return " | ".join(parts)


def _clean_cluster_terms(terms: List[str]) -> List[str]:
    """Strip R one-sided-formula sugar (``~id``) and quotes so a cluster name
    matches a real column: ``~id`` / ``"id"`` → ``id``."""
    out = []
    for t in terms:
        if not t:
            continue
        t = _strip_quotes(t.strip()).lstrip("~").strip()
        # ``cluster = ~id + year`` is two clustering variables
        out.extend(p.strip() for p in t.split("+") if p.strip())
    return out


_R_NAME = r"(?:[^\W\d]|\.)[\w.]*"


def _feols_sunab(
    decomp: Dict[str, Any],
    kw: Dict[str, str],
    clusters: List[str],
    vcov_r: Optional[str],
) -> Dict[str, Any]:
    """fixest ``feols(y ~ [x +] sunab(cohort, period) | unit + period)`` ->
    ``sp.sun_abraham``.

    fixest's per-relative-period coefficients are ``sp.sun_abraham``'s event
    study with ``share_variance=False`` (fixest leaves out the variance of
    the estimated cohort shares): on a staggered panel with three cohorts
    and fixest 0.14.0 (``cluster = ~id``) every coefficient and standard
    error agrees to 1e-9 (``tests/test_translation_from_r_additions.py``).
    Only the two-way unit + period design is translated; ``sunab()``
    options (``ref.p``, ``ref.c``, ``att``, ``bin``, ``no_agg``), other
    fixed effects and an IV part are refused.
    """
    main = decomp["main"]
    start = re.search(r"\bsunab\s*\(", main)
    assert start is not None  # the caller checked
    depth, end = 1, start.end()
    while end < len(main) and depth:
        depth += {"(": 1, ")": -1}.get(main[end], 0)
        end += 1
    call, inner = main[start.start() : end], main[start.end() : end - 1]
    sun_args = [a.strip() for a in _split_top_level(inner, ",")]
    if len(sun_args) != 2 or not all(re.fullmatch(_R_NAME, a) for a in sun_args):
        return _emit_error(
            f"sunab({inner}) is not translated: only sunab(cohort, period) "
            "with two column names is (ref.p / ref.c / att / bin / no_agg "
            "have no sp.sun_abraham argument here).",
            command="feols",
            suggestions=["sun_abraham"],
        )
    cohort, period = sun_args
    if decomp["iv_lhs"]:
        return _emit_error(
            "feols with sunab() and an IV part is not translated.",
            command="feols",
            suggestions=["sun_abraham"],
        )
    fe = [t.strip() for t in decomp["fe_terms"] if t.strip()]
    units = [t for t in fe if t != period]
    if (
        len(fe) != 2
        or period not in fe
        or len(units) != 1
        or not re.fullmatch(_R_NAME, units[0])
    ):
        return _emit_error(
            "sunab() is translated for the two-way design `| unit + "
            f"{period}` only; got fixed effects {fe!r}. sp.sun_abraham "
            "absorbs exactly unit and period effects.",
            command="feols",
            suggestions=["sun_abraham"],
        )
    unit = units[0]
    lhs, _, rhs = main.partition("~")
    y = lhs.strip()
    rest = [t.strip() for t in rhs.replace(call, "").split("+") if t.strip()]
    if not re.fullmatch(_R_NAME, y) or not all(re.fullmatch(_R_NAME, t) for t in rest):
        return _emit_error(
            "feols with sunab(): the outcome and the other regressors must be "
            "column names to be passed as sp.sun_abraham(covariates=...).",
            command="feols",
            suggestions=["sun_abraham"],
        )
    args: Dict[str, Any] = {"y": y, "g": cohort, "t": period, "i": unit}
    if rest:
        args["covariates"] = rest
    notes = [
        "fixest's coefficients year::-k / year::k are the rows of "
        "result.model_info['event_study']; summary(m, agg = 'att') is "
        "model_info['att_fixest_att'] (aggregation='fixest_att' makes it the "
        "headline). result.estimate is the average over the post-treatment "
        "relative periods, not fixest's agg = 'att'.",
        "Never-treated units: fixest takes any cohort outside the observed "
        "periods (10000, Inf); sp.sun_abraham reads 0, NaN or Inf as never "
        "treated. Recode a large sentinel such as 10000 to 0 first, or it is "
        "read as a cohort that is treated after the sample ends.",
    ]
    untranslated: List[str] = []
    if vcov_r is not None and not vcov_r.strip().startswith("~"):
        return _emit_error(
            f"feols(vcov = {vcov_r}) with sunab() is not translated: "
            "sp.sun_abraham reports cluster-robust standard errors only "
            "(cluster = ~unit is the translatable spelling).",
            command="feols",
            suggestions=["sun_abraham"],
        )
    if len(clusters) > 1:
        return _emit_error(
            "sunab() with multi-way clustering is not translated: "
            "sp.sun_abraham clusters on one variable.",
            command="feols",
            suggestions=["sun_abraham"],
        )
    if clusters:
        if clusters[0] != unit:
            args["cluster"] = clusters[0]
    else:
        untranslated.append("vcov")
        notes.append(
            "No vcov / cluster was given: fixest then uses its default "
            "variance (IID in fixest 0.14), which sp.sun_abraham does not "
            "offer; the call clusters on the unit (fixest's cluster = "
            f"~{unit}). The coefficients are the same."
        )
    if "weights" in kw:
        w = _column(_strip_quotes(kw["weights"]).lstrip("~").strip())
        if w:
            args["weights"] = w
        else:
            untranslated.append("weights")
            notes.append(
                f"R `weights = {kw['weights']}` is an expression, not a column."
            )
    # fixest's conventions: fixed cohort shares in the variance and t(G-1)
    # p-values and intervals with clustered SEs.
    args["parity"] = "r"
    pairs = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("sun_abraham", args, f"sp.sun_abraham(data=df, {pairs})", notes)
    if untranslated:
        out["untranslated_arguments"] = untranslated
    return out


def _h_feols(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    formula = pos[0] if pos else kw.get("fml") or kw.get("formula")
    if not formula:
        return _emit_error("feols requires a formula as the first argument")
    offset_notes: List[str] = []
    if kw.get("__fn__") != "count":
        formula = _less_offset(_strip_quotes(formula), kw, offset_notes)
    decomp = _parse_fixest_formula(formula)
    main = decomp["main"]
    fe_terms = decomp["fe_terms"]
    iv_lhs, iv_rhs = decomp["iv_lhs"], decomp["iv_rhs"]
    clusters = decomp["cluster_terms"]
    cluster_kw = kw.get("cluster")
    if cluster_kw and not clusters:
        clusters = _parse_c_vector(cluster_kw)
    # fixest's signature is feols(fml, data, vcov, ...): a positional
    # argument after the formula is the covariance when ``data`` is named
    # (``feols(y ~ x | f, ~ firm + year, data = df)``), otherwise the third.
    vcov_r = kw.get("vcov")
    if vcov_r is None:
        rest = pos[1:] if "data" in kw else pos[2:]
        if rest:
            vcov_r = rest[0]
    if vcov_r is None and "se" in kw:  # the older name of the same choice
        vcov_r = kw["se"]
    vcov_py: Any = None
    vcov_note: Optional[str] = None
    vcov_kwargs: Dict[str, Any] = {}
    if vcov_r is not None:
        v = vcov_r.strip()
        panel = _hac_request(v, kw)
        if panel is not None:
            vcov_py, vcov_kwargs = panel
        elif v.startswith("~"):
            clusters = [t.strip() for t in v.lstrip("~").split("+")]
        else:
            name = _strip_quotes(v).lower()
            named = {
                "iid": "iid",
                "standard": "iid",
                "hetero": "hetero",
                "hc1": "hetero",
                "white": "hetero",
                "hc2": "HC2",
                "hc3": "HC3",
            }
            absorbed = [t for t in fe_terms if re.fullmatch(_R_NAME, t)]
            needed = {"cluster": 1, "twoway": 2, "threeway": 3, "fourway": 4}.get(name)
            if name in ("hc2", "hc3") and fe_terms:
                vcov_note = (
                    f"R `vcov = {v}` with absorbed effects: write them as factor() in "
                    f"sp.regress(..., vcov={name.upper()!r})."
                )
            elif name in named and v != name:
                vcov_py = named[name]
            elif needed and len(absorbed) == len(fe_terms) >= needed and not clusters:
                clusters = absorbed[:needed]
            elif needed and clusters:
                pass  # cluster = names the columns
            elif needed:
                vcov_note = (
                    f"R `vcov = {v}` clusters on the fixed effects; name the "
                    "cluster column(s) with cluster= or vcov={'CRV1': '...'}."
                )
            else:
                vcov_note = f"R `vcov = {v}` was not translated; see sp.feols `vcov=`."
    clusters = _clean_cluster_terms(clusters)
    if any("^" in c for c in clusters):
        return _emit_error(
            f"clusters {clusters}: build the crossed cluster as a column first",
            command="feols",
        )
    if str(vcov_py) in ("HC2", "HC3") and "weights" in kw:
        vcov_note = (
            f"R fixest computes a weighted {vcov_py} with the leverage of the "
            "unweighted design; sp.feols gives that of sandwich::vcovHC and Stata."
        )
    if re.search(r"\bsunab\s*\(", main):
        return _feols_sunab(decomp, kw, clusters, vcov_r)

    # Target the real, registered ``sp.feols`` (there is no ``sp.fixest``
    # callable — it is a package). feols carries FE / IV inside the formula.
    fml = _pyfixest_fml(main, fe_terms, iv_lhs, iv_rhs)
    args: Dict[str, Any] = {"fml": fml}
    notes: List[str] = list(offset_notes)
    unread_weights = False
    if len(clusters) == 1:
        args["cluster"] = clusters[0]
    elif clusters:
        # two-way (or more) clustering goes through vcov=, one string
        args["vcov"] = {"CRV1": " + ".join(clusters)}
    elif vcov_py is not None:
        args["vcov"] = vcov_py
    if vcov_kwargs:
        args["vcov_kwargs"] = vcov_kwargs
    if vcov_note:
        notes.append(vcov_note)
    small = _fixest_ssc(kw)
    if small:
        args["ssc"] = small
    singles = _strip_quotes(kw.get("fixef.rm", "")).strip()
    if singles == "none":
        args["fixef_rm"] = "none"
    elif singles and singles not in ("perfect_fit", "singletons", "singleton"):
        notes.append(f"R `fixef.rm = {singles}` has no counterpart here.")
    if "weights" in kw:
        # fixest takes a one-sided formula (``~w``) or a vector; only a
        # column name can be carried over.
        w = _column(_strip_quotes(kw["weights"]).lstrip("~").strip())
        if w:
            args["weights"] = w
        else:
            notes.append(
                f"R `weights = {kw['weights']}` is an expression, not a "
                "column; compute it as a column and pass weights=<column>."
            )
            unread_weights = True
    code_pairs = [repr(fml), "data=df"]
    for key in ("cluster", "vcov", "vcov_kwargs", "ssc", "fixef_rm", "weights"):
        if key in args:
            code_pairs.append(f"{key}={args[key]!r}")
    python = f"sp.feols({', '.join(code_pairs)})"
    out = _emit("feols", args, python, notes)
    untranslated = (["weights"] if unread_weights else []) + (
        ["vcov"] if vcov_note else []
    )
    if "ssc" in kw and small is None:
        untranslated.append("ssc")
        notes.append(f"R `ssc = {kw['ssc']}` was not translated; see sp.ssc.")
    if untranslated:
        out["untranslated_arguments"] = untranslated
    return out


def _hac_request(v: str, kw: Dict[str, str]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """``NW(2) ~ id + t`` / ``DK(2) ~ t``, the ids also from ``panel.id =``.

    Without a lag R takes ``floor(n_t ^ (1/4))`` from the data; that call is not
    translated.
    """
    m = re.fullmatch(r"(NW|DK|newey_west|driscoll_kraay)\((\d+)L?\)\s*(?:~(.*))?", v)
    if m is None:
        return None
    ids = [t.strip() for t in (m.group(3) or "").split("+") if t.strip()]
    if not ids and "panel.id" in kw:
        text = kw["panel.id"].strip().lstrip("~")
        ids = [_strip_quotes(t) for p in text.split("+") for t in _parse_c_vector(p)]
    kind = "NW" if m.group(1) in ("NW", "newey_west") else "DK"
    if not all(re.fullmatch(_R_NAME, t) for t in ids):
        return None
    out: Dict[str, Any] = {"lag": int(m.group(2))}
    if len(ids) == 2:
        out["panel_id"], out["time_id"] = ids
    elif len(ids) == 1:
        out["time_id"] = ids[0]
    else:
        return None
    return kind, out


_SSC_NAMES = {
    **{"adj": "k_adj", "K.adj": "k_adj", "fixef.K": "k_fixef", "K.fixef": "k_fixef"},
    **{"cluster.adj": "G_adj", "G.adj": "G_adj"},
    **{"cluster.df": "G_df", "G.df": "G_df"},
}


def _fixest_ssc(kw: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """``ssc = ssc(adj = FALSE, cluster.df = "conventional")``, all four switches."""
    m = re.fullmatch(r"(?:ssc|dof)\((.*)\)", kw.get("ssc", "").strip(), flags=re.S)
    if m is None:
        return None
    out: Dict[str, Any] = {
        "k_adj": True,
        "k_fixef": "nonnested",
        "G_adj": True,
        "G_df": "min",
    }
    for part in _split_top_level(m.group(1)):
        name, eq, value = part.partition("=")
        key = _SSC_NAMES.get(name.strip())
        value = _strip_quotes(value.strip())
        if not eq or key is None:
            return None
        if key in ("k_adj", "G_adj"):
            if value not in ("TRUE", "FALSE", "T", "F"):
                return None
            out[key] = value.startswith("T")
        else:
            allowed = {"nested": "nonnested", "nonnested": "nonnested"}
            allowed.update({"none": "none", "full": "full"})
            if key == "G_df":
                allowed = {"min": "min", "conventional": "conventional"}
            if value not in allowed:
                return None
            out[key] = allowed[value]
    return out


def _h_felm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """felm uses the same | structure as feols but is from the lfe package."""
    out = _h_feols(pos, kw, _)
    vcov = (out.get("arguments") or {}).get("vcov")
    if isinstance(vcov, dict) and "+" in vcov.get("CRV1", ""):
        # lfe gives every term of the multiway sum its own G / (G - 1)
        ssc = {"k_adj": True, "k_fixef": "nonnested", "G_adj": True}
        ssc["G_df"] = "conventional"
        out["arguments"]["ssc"] = ssc
        out["python_code"] = out["python_code"][:-1] + f", ssc={ssc!r})"
    return out


class _Tracked(Dict[str, str]):
    """Keyword arguments of the R call that remember which were looked at."""

    def __init__(self, *a: Any, **k: Any) -> None:
        super().__init__(*a, **k)
        self.seen: set = set()

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        self.seen.add(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> str:
        self.seen.add(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self.seen.add(key)
        return super().__contains__(key)


_R_HINTS = {
    "subset": "filter the data frame first (data=df[...])",
    "na.action": "StatsPAI drops incomplete rows, as na.omit does",
    "offset": "sp.glm takes offset=<column>",
    "weights": "compute the weights as a column and pass weights=<column>",
    "effect": "plm effect='twoways' adds time effects; the call above has "
    "entity effects only",
    "bstrap": "did::att_gt bootstraps by default; sp.callaway_santanna "
    "reports analytical standard errors unless bstrap=True",
}


def _less_removed_rows(out: Dict[str, Any], columns: List[str]) -> None:
    """``y ~ . - x``: R leaves out the rows on which the removed ``x`` is missing."""
    code = out.get("python_code", "")
    subset = f"subset={columns!r}"
    if re.search(r"\bdata=df(?=[,)])", code):
        code = re.sub(r"\bdata=df(?=[,)])", f"data=df.dropna({subset})", code)
        out["python_code"] = code
        said = "is written out as df.dropna()"
    else:
        said = f"is yours to add: df = df.dropna({subset})"
    names = ", ".join(columns)
    out["notes"].append(
        f"R leaves out the rows on which {names} is missing although the formula "
        f"removes it; that {said}."
    )


def _note_untranslated(
    out: Dict[str, Any], kw: Dict[str, str], keys: List[str]
) -> None:
    listed = out.setdefault("untranslated_arguments", [])
    for k in keys:
        if k in listed:
            continue
        listed.append(k)
        hint = _R_HINTS.get(k)
        if k == "subset":
            hint = row_filter(dict.__getitem__(kw, k).strip().lstrip("~"))
        elif k == "data":
            hint = data_restriction(dict.__getitem__(kw, k))
        out["notes"].append(
            f"R argument `{k} = {dict.__getitem__(kw, k)}` was not translated"
            + (f"; {hint}." if hint else ".")
        )
    if not listed:
        del out["untranslated_arguments"]


class _TrackedList(List[str]):
    """Unnamed arguments of the R call that remember which were read."""

    def __init__(self, *a: Any) -> None:
        super().__init__(*a)
        self.seen: set = set()

    def __getitem__(self, i: Any) -> Any:
        self.seen.update(range(len(self))[i] if isinstance(i, slice) else [i])
        return super().__getitem__(i)

    def __iter__(self) -> Any:
        self.seen.update(range(len(self)))
        return super().__iter__()


def _unread(
    out: Dict[str, Any], kw: Dict[str, str], read: Tuple[str, ...]
) -> Dict[str, Any]:
    """Record R arguments the handler did not carry into the call.

    An argument that changes the estimate (``subset``, ``offset``,
    ``na.action``) must not vanish: it is listed in
    ``untranslated_arguments`` with a note, the way ``sp.from_stata`` lists
    ``untranslated_options``.
    """
    left = [k for k in kw if k not in read and k not in ("data", "__fn__")]
    _note_untranslated(out, kw, left)
    return out


def _column(expr: Optional[str]) -> Optional[str]:
    """A bare column name, or None for anything that is an R expression.

    ``weights = w`` names a column and translates; ``weights =
    as.numeric(w)`` or ``weights = 1 / p`` does not, and is then reported
    as untranslated instead of being passed on as a column called
    ``'1 / p'``.
    """
    if not expr:
        return None
    name = _strip_quotes(expr).strip()
    of_frame = re.fullmatch(rf"{_R_NAME}\$({_R_NAME})", name)
    if of_frame:  # weights = df$w
        return of_frame.group(1)
    return name if re.fullmatch(r"(?:[^\W\d]|\.)[\w.]*", name) else None


def _offset_argument(kw: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """``offset = log(e)`` -> ``('exposure', 'e')``; a column -> ``('offset', x)``."""
    if "offset" not in kw:
        return None
    text = kw["offset"].strip().lstrip("~").strip()
    logged = re.fullmatch(r"log\((.*)\)", text)
    column = _column(logged.group(1) if logged else text)
    return (("exposure" if logged else "offset"), column) if column else None


def _less_offset(formula: str, kw: Dict[str, str], notes: List[str]) -> str:
    """Least squares with an offset is the regression of ``y - offset``."""
    if "offset" not in kw:
        return formula
    lhs, _, rest = formula.partition("~")
    try:
        shift = rewrite_value(kw["offset"].strip().lstrip("~").strip())
        outcome = rewrite_value(lhs.strip())
    except RTermError:
        return formula
    notes.append(
        "The offset is subtracted from the outcome: same coefficients and standard "
        "errors; the R-squared is that of the shifted outcome."
    )
    return f"I({outcome} - ({shift})) ~{rest}"


def _h_lm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("lm requires a formula as the first argument")
    notes: List[str] = []
    shifted = _less_offset(_strip_quotes(formula), kw, notes)
    read = ["formula"] + (["offset"] if notes else [])
    formula = shifted
    if re.match(r"\s*cbind\(", formula):
        return _emit_error(
            "lm with several outcomes, cbind(y1, y2): fit one regression for each",
            command="lm",
        )
    args: Dict[str, Any] = {"formula": formula}
    code = f"sp.regress({formula!r}, data=df"
    weights = _column(kw.get("weights"))
    if weights:
        read.append("weights")
        args["weights"] = weights
        code += f", weights={weights!r}"
    return _unread(_emit("regress", args, code + ")", notes), kw, tuple(read))


def _h_did(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """Brantly Callaway's did::att_gt R API → sp.callaway_santanna."""
    yname = _strip_quotes(kw.get("yname", ""))
    gname = _strip_quotes(kw.get("gname", ""))
    tname = _strip_quotes(kw.get("tname", ""))
    idname = _strip_quotes(kw.get("idname", ""))
    missing = [
        n
        for n, v in (
            ("yname", yname),
            ("gname", gname),
            ("tname", tname),
            ("idname", idname),
        )
        if not v
    ]
    if missing:
        return _emit_error(f"R `did::att_gt` translation needs {missing} kwargs.")
    args: Dict[str, Any] = {
        "y": yname,
        "g": gname,
        "t": tname,
        "i": idname,
    }
    notes: List[str] = []
    est_method = _strip_quotes(kw.get("est_method", "dr"))
    if est_method not in {"dr", "ipw", "reg"}:
        return _emit_error(
            f"did::att_gt est_method {est_method!r} has no counterpart",
            command="att_gt",
        )
    args["estimator"] = est_method
    # Arguments that change the estimate. R's defaults are written out
    # where StatsPAI's differ (base_period).
    control = _strip_quotes(kw.get("control_group", "nevertreated"))
    if control not in ("nevertreated", "notyettreated"):
        return _emit_error(
            f"did::att_gt control_group {control!r} is not one of "
            "'nevertreated', 'notyettreated'",
            command="att_gt",
        )
    args["control_group"] = control
    base = _strip_quotes(kw.get("base_period", "varying"))
    if base not in ("varying", "universal"):
        return _emit_error(
            f"did::att_gt base_period {base!r} is not 'varying' or 'universal'",
            command="att_gt",
        )
    args["base_period"] = base
    if "base_period" not in dict.keys(kw):
        notes.append(
            "did::att_gt defaults to base_period = 'varying'; it is written "
            "out because sp.callaway_santanna defaults to 'universal'."
        )
    anticipation = _strip_quotes(kw.get("anticipation", "0"))
    if anticipation.isdigit():
        if int(anticipation):
            args["anticipation"] = int(anticipation)
    else:
        return _emit_error(
            f"did::att_gt anticipation {anticipation!r} is not an integer",
            command="att_gt",
        )
    xformla = _strip_quotes(kw.get("xformla", "")).replace(" ", "")
    if xformla and xformla not in ("NULL", "~1"):
        terms = xformla.lstrip("~").split("+")
        if all(re.fullmatch(r"(?:[^\W\d]|\.)[\w.]*", t) for t in terms):
            args["x"] = terms
        else:
            return _emit_error(
                f"did::att_gt xformla {xformla!r} has terms that are not plain "
                "columns; build them as columns first",
                command="att_gt",
            )
    for r_name, sp_name in (("weightsname", "weights"), ("clustervars", "clustervars")):
        value = (
            _column(kw.get(r_name)) if kw.get(r_name) not in (None, "NULL") else None
        )
        if value:
            args[sp_name] = value
        elif kw.get(r_name) not in (None, "NULL"):
            return _emit_error(
                f"did::att_gt {r_name} = {kw[r_name]} is not a single column",
                command="att_gt",
            )
    for flag in ("panel", "allow_unbalanced_panel"):
        if flag in kw:
            args[flag] = _strip_quotes(kw[flag]).upper() in ("TRUE", "T")
    pairs = ", ".join(f"{k}={v!r}" for k, v in args.items())
    python = f"sp.callaway_santanna(data=df, {pairs})"
    return _emit("callaway_santanna", args, python, notes)


_R_FAMILY = re.compile(
    r"""^(?:stats::)?(?P<name>[A-Za-z.]+)\s*
        (?:\(\s*(?:link\s*=\s*)?(?P<link>["']?[A-Za-z]*["']?)\s*\))?$""",
    re.VERBOSE,
)
_R_DEFAULT_LINK = {
    "binomial": "logit",
    "quasibinomial": "logit",
    "poisson": "log",
    "quasipoisson": "log",
    "gaussian": "identity",
    "gamma": "inverse",
    "inverse.gaussian": "1/mu^2",
}


def _h_glm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """R ``glm(y ~ x, family = binomial(), data = df)`` → ``sp.logit`` /
    ``sp.probit`` / ``sp.poisson`` when the family and link resolve to one
    of those, ``sp.glm`` otherwise.

    The family is read the ways R accepts it: ``binomial``,
    ``binomial()``, ``"binomial"``, ``binomial("probit")``,
    ``binomial(link = "probit")``. ``quasibinomial`` and ``quasipoisson``
    are ``sp.glm(..., scale='x2')``.
    """
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("glm requires a formula as the first argument")
    formula = _strip_quotes(formula)
    raw = _strip_quotes(kw["family"]).strip() if kw.get("family") else "gaussian"
    m = _R_FAMILY.match(raw)
    if m is None:
        return _emit_error(
            f"glm family {raw!r} was not understood", command="glm", family=raw
        )
    name = m.group("name").lower()
    link = _strip_quotes(m.group("link") or "") or _R_DEFAULT_LINK.get(name)
    notes: List[str] = []
    # R divides by the estimated dispersion (Pearson) in the two quasi families
    quasi = name in ("quasibinomial", "quasipoisson")
    if quasi:
        name = name[len("quasi") :]
    weights = _column(kw.get("weights"))
    extra = f", weights={weights!r}" if weights else ""
    read = ("formula", "family") + (("weights",) if weights else ())
    offset = _offset_argument(kw)
    if offset:
        extra += f", {offset[0]}={offset[1]!r}"
        read += ("offset",)
    elif "offset" in kw:
        return _emit_error(
            f"glm: the offset {kw['offset']!r} is an expression; make it a column",
            command="glm",
        )
    if re.match(r"\s*cbind\(", formula):
        return _emit_error(
            "glm with cbind(successes, failures): add the columns share = successes "
            "/ (successes + failures) and total, then glm(share ~ x, binomial, "
            "weights = total)",
            command="glm",
        )

    def _out(tool: str, args: Dict[str, Any], code: str) -> Dict[str, Any]:
        if weights:
            args["weights"] = weights
        if offset:
            args[offset[0]] = offset[1]
        return _unread(_emit(tool, args, code, notes), kw, read)

    # R's standard errors come from Fisher scoring, the expected information.
    # It equals the observed one for the canonical link only.
    canonical = {**_R_DEFAULT_LINK, "gamma": "inverse"}.get(name) == link
    info = "" if canonical else ", information='expected'"
    if name == "binomial" and link in ("logit", "probit") and not quasi and not offset:
        args = {"formula": formula}
        if info:
            args["information"] = "expected"
        return _out(link, args, f"sp.{link}({formula!r}, data=df{info}{extra})")
    if name == "poisson" and link == "log" and not quasi:
        return _out(
            "poisson", {"formula": formula}, f"sp.poisson({formula!r}, data=df{extra})"
        )
    family = {"inverse.gaussian": "inverse_gaussian"}.get(name, name)
    if family not in (
        "gaussian",
        "binomial",
        "poisson",
        "gamma",
        "inverse_gaussian",
    ):
        return _emit_error(
            f"glm family {raw!r} has no sp.glm counterpart", command="glm", family=raw
        )
    args = {"formula": formula, "family": family}
    code = f"sp.glm({formula!r}, data=df, family={family!r}"
    if link and link != _R_DEFAULT_LINK.get(name):
        args["link"] = link
        code += f", link={link!r}"
    if quasi:
        args["scale"] = "x2"
        code += ", scale='x2'"
    if info:
        args["information"] = "expected"
        code += info
    return _out("glm", args, code + extra + ")")


def _h_plm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """R `plm(y ~ x, data=df, model='within', index=c('id','t'))` →
    ``sp.panel(data=df, formula=..., entity=..., time=..., method=...)``.

    sp.panel's signature is keyword-only for the model side — passing the
    formula positionally would collide with the implicit ``data`` parameter.
    The old code emitted the formula as a positional arg, which silently
    shadowed ``data`` and produced a dead on-ramp.
    """
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("plm requires a formula as the first argument")
    formula = _strip_quotes(formula)
    model = (
        _strip_quotes(kw.get("model", "within")).lower()
        if kw.get("model")
        else "within"
    )
    index = kw.get("index")
    panel_keys: List[str] = []
    if index:
        panel_keys = _parse_c_vector(index)
    if not panel_keys:
        return _emit_error(
            "plm needs `index=c(id_col)` (and optionally `t_col`) to identify "
            "the panel structure; sp.panel(entity=..., time=...) takes those "
            "column names directly.",
            command="plm",
        )
    effect = _strip_quotes(kw.get("effect", "individual")).lower()
    method = {
        ("within", "individual"): "within",
        ("within", "twoways"): "twoway",
        ("random", "individual"): "random",
        ("between", "individual"): "between",
        ("pooling", "individual"): "pooled",
    }.get((model, effect))
    components = _strip_quotes(kw.get("random.method", "swar"))
    known = components in ("swar", "amemiya", "walhus", "nerlove")
    if method is None or (model == "random" and not known):
        return _emit_error(
            f"plm(model = {model!r}, effect = {effect!r}) is not translated. "
            "model = 'fd' keeps a constant in R, which sp.panel(method='fd') "
            "does not; time effects alone are sp.feols('y ~ x | t'); "
            "random.method is 'swar', 'amemiya', 'walhus' or 'nerlove'.",
            command="plm",
            model=model,
            effect=effect,
        )
    if method == "twoway" and len(panel_keys) < 2:
        return _emit_error(
            "plm(effect = 'twoways') needs index = c('id', 't')", command="plm"
        )
    args: Dict[str, Any] = {"formula": formula, "entity": panel_keys[0]}
    if len(panel_keys) > 1:
        args["time"] = panel_keys[1]
    args["method"] = method
    code_pairs = ["data=df", f"formula={formula!r}", f"entity={panel_keys[0]!r}"]
    if "time" in args:
        code_pairs.append(f"time={args['time']!r}")
    code_pairs.append(f"method={method!r}")
    if method == "random":
        # the default of sp.panel is Stata's, which differs in unbalanced panels
        args["random_method"] = components
        code_pairs.append(f"random_method={components!r}")
    python = f"sp.panel({', '.join(code_pairs)})"
    read = ("formula", "model", "index", "effect", "random.method")
    return _unread(_emit("panel", args, python), kw, read)


def _matching_covariates(rhs: str) -> Optional[List[str]]:
    """The terms of ``~ rhs`` as ``covariates=`` takes them, or None."""
    import patsy

    if not rhs:
        return []
    plain: List[str] = [c.strip() for c in rhs.split("+")]
    if all(re.fullmatch(r"\.?[^\W\d][\w.]*", c) for c in plain):
        return plain  # columns, with the dots R names may have
    rhs = re.sub(r"\bas\.factor\(", "factor(", rhs)
    if re.search(r"(?<!\d)\.(?!\d)|[^\W\d]\w*(?<!\bnp)\.\w", rhs):
        return None
    try:
        terms = patsy.ModelDesc.from_formula(f"~ {rhs}").rhs_termlist
    except patsy.PatsyError:
        return None

    def written(factor: Any) -> Optional[str]:
        code = str(factor.name())
        if re.fullmatch(r"[^\W\d]\w*", code):
            return code
        categorical = re.fullmatch(r"(?:factor|C)\((\w+)\)", code)
        if categorical:
            return f"C({categorical.group(1)})"
        # I(...) in covariates= does arithmetic, comparisons and these functions
        code = re.sub(r"\bnp\.(?=(?:log|exp|sqrt|abs)\()", "", code)
        called = set(re.findall(r"([\w.]+)\(", code))
        if called - {"I", "log", "exp", "sqrt", "abs"} or "'" in code:
            return None
        return code if code.startswith("I(") else f"I({code})"

    out: List[str] = []
    for term in terms:
        names = [written(f) for f in term.factors]
        if None in names:
            return None
        if names:
            out.append(":".join(str(n) for n in names))
    return out


def _h_matchit(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """R ``MatchIt::matchit(treat ~ x1 + x2, data = df)`` → ``sp.match``.

    The left-hand side of a ``matchit`` formula is the *treatment*;
    ``matchit`` only builds the matched sample and never sees an outcome.
    ``sp.match`` matches and estimates in one call, so it needs the outcome
    column as well: the translation leaves ``y`` out, lists it under
    ``missing_arguments`` and says so in a note. (Until 1.38.0 the
    treatment was passed as the outcome too, which asked for the effect of
    the treatment on itself.)

    ``matchit`` matches without replacement and targets the ATT by
    default; both are written out because ``sp.match`` matches with
    replacement by default.
    """
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("matchit requires a formula as the first argument")
    parts = [s.strip() for s in _strip_quotes(formula).split("~", 1)]
    if len(parts) != 2:
        return _emit_error(
            "matchit expects a two-sided formula `treat ~ x1 + x2`", command="matchit"
        )
    treat, rhs = parts
    negated = treat.startswith("!")
    if negated:
        treat = treat.lstrip("!").strip()
    if treat and not re.fullmatch(r"[^\W\d]\w*", treat):
        return _emit_error(
            f"matchit: the treatment {treat!r} is computed in the formula; "
            "sp.match needs a column, so make it one first",
            command="matchit",
        )
    covariates = _matching_covariates(rhs)
    if covariates is None:
        return _emit_error(
            f"matchit: the covariates {rhs!r} cannot be read as a list of terms; "
            "name the columns, and make computed ones columns first",
            command="matchit",
        )
    if not treat or not covariates:
        return _emit_error(
            "matchit formula must declare the treatment (`treat ~`) and at "
            "least one covariate; got " + formula,
            command="matchit",
        )
    method = (
        _strip_quotes(kw.get("method", "nearest")).lower()
        if kw.get("method")
        else "nearest"
    )
    # Map MatchIt method names → sp.match's actual method names.
    method_alias = {
        "nearest": "nearest",
        "cem": "cem",
        "subclass": "subclass",
        "optimal": "optimal",
        "full": "full",
        "genetic": "genetic",
        "mahalanobis": "mahalanobis",
        "cardinality": "cardinality",
        "cbps": "cbps",
    }
    if method == "exact":
        return _emit_error(
            "matchit(method = 'exact') compares within the cells of the covariates: "
            "make the cell a column (df.groupby([...]).ngroup()) and call "
            "sp.match(method='stratify', strata=<cell>)",
            command="matchit",
        )
    sp_method = method_alias.get(method, method)
    source = "df"
    if negated:
        # matchit(!d ~ x) treats the units with d == FALSE
        source = f"df.assign(not_{treat}=1 - df[{treat!r}].astype(int))"
        treat = f"not_{treat}"
    args: Dict[str, Any] = {
        "treat": treat,
        "covariates": covariates,
        "method": sp_method,
    }
    notes: List[str] = [
        "matchit() only matches; sp.match also estimates the effect and "
        "needs the outcome column. Add y='<outcome>'."
    ]
    if method != sp_method:
        notes.append(
            f"MatchIt method '{method}' mapped to sp.match method='{sp_method}'."
        )
    read = ["formula", "method", "distance"]
    if sp_method == "nearest":
        read += ["replace", "ratio", "estimand"]
        replace = _strip_quotes(kw.get("replace", "FALSE")).upper() in ("TRUE", "T")
        args["replace"] = replace
        ratio = _strip_quotes(kw.get("ratio", "1"))
        if ratio.isdigit():
            args["n_matches"] = int(ratio)
        else:
            read.remove("ratio")
        estimand = _strip_quotes(kw.get("estimand", "ATT")).upper()
        if estimand in ("ATT", "ATC", "ATE"):
            args["estimand"] = estimand
        else:
            read.remove("estimand")
        if not replace:
            # Without replacement the order in which treated units pick
            # their match decides the pairs. MatchIt starts from the
            # largest propensity score; sp.match has another default, so
            # MatchIt's is written out.
            order = _strip_quotes(kw.get("m.order", "largest")).lower()
            if order in ("largest", "smallest", "data", "closest", "farthest"):
                read.append("m.order")
                args["m_order"] = order
            else:
                notes.append(
                    f"m.order = {order!r} has no sp.match counterpart; the "
                    "pairs, and the estimate, will differ from MatchIt's."
                )
    distance = kw.get("distance")
    if distance:
        # MatchIt names the distance by how it is estimated; sp.match takes
        # 'propensity' / 'mahalanobis' / 'euclidean' / 'exact'. The value
        # used to be copied through, and MatchIt's default spelled out
        # (distance = "glm") gave a payload sp.match refuses.
        r_distance = _strip_quotes(distance).lower()
        if r_distance in ("glm", "logit", "ps"):
            args["distance"] = "propensity"
            link = _strip_quotes(kw.get("link", "logit")).lower()
            if link in ("logit", "probit"):
                if "link" in kw:
                    read.append("link")
                if link == "probit":
                    args["ps_model"] = "probit"
            else:
                notes.append(
                    f"link = {link!r} has no sp.match counterpart; the "
                    "propensity score is a logit here."
                )
        elif r_distance in ("mahalanobis", "euclidean"):
            args["distance"] = r_distance
        else:
            read.remove("distance")
            notes.append(
                f"distance = {r_distance!r} has no sp.match counterpart "
                "(sp.match takes 'propensity', 'mahalanobis', 'euclidean' or "
                "'exact'); it is not passed and the default applies."
            )
    if negated:
        notes.append(
            f"The formula's treatment is negated: the matched (treated) "
            f"units are those with {treat[4:]} == FALSE, built here as "
            f"the column {treat!r}."
        )
    if sp_method == "nearest" and "caliper" in kw:
        try:
            width = float(_strip_quotes(kw["caliper"]))
        except ValueError:
            width = None
        std = _strip_quotes(kw.get("std.caliper", "TRUE")).upper() in ("TRUE", "T")
        if width is not None:
            read += ["caliper", "std.caliper"]
            args["caliper"] = width
            # MatchIt's caliper is in standard deviations of the distance
            # unless std.caliper = FALSE
            args["caliper_scale"] = "sd" if std else "raw"
    code_pairs = [f"data={source}"] + [f"{k}={v!r}" for k, v in args.items()]
    out = _emit("match", args, f"sp.match({', '.join(code_pairs)})", notes)
    out["missing_arguments"] = ["y"]
    out = _unread(out, kw, tuple(read))
    return out


def _dollar_column(expr: str) -> Optional[str]:
    """``df$col`` or ``df[["col"]]`` -> ``col``; a bare name stays."""
    e = expr.strip()
    m = re.fullmatch(r"(?:[^\W\d]|\.)[\w.]*\$((?:[^\W\d]|\.)[\w.]*)", e)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(?:[^\W\d]|\.)[\w.]*\[\[\s*[\"']([^\"']+)[\"']\s*\]\]", e)
    if m:
        return m.group(1)
    return _column(e)


def _column_list(expr: str) -> Optional[List[str]]:
    """Columns of an R matrix / data-frame expression, or None.

    ``df$z``, ``cbind(df$z1, df$z2)``, ``df[, c("z1", "z2")]`` and
    ``df[c("z1", "z2")]`` (optionally inside ``as.matrix()``) name columns;
    anything computed does not.
    """
    e = expr.strip()
    m = re.fullmatch(r"as\.matrix\s*\((.*)\)", e, flags=re.S)
    if m:
        e = m.group(1).strip()
    m = re.fullmatch(r"cbind\s*\((.*)\)", e, flags=re.S)
    if m:
        cols = [_dollar_column(p) for p in _split_top_level(m.group(1), ",")]
        return cols if cols and all(cols) else None  # type: ignore[return-value]
    m = re.fullmatch(
        r"(?:[^\W\d]|\.)[\w.]*\[\s*(?:,\s*)?(c\s*\(.*\))\s*\]", e, flags=re.S
    )
    if m:
        cols = _parse_c_vector(m.group(1))
        return cols if cols and all(_column(c) for c in cols) else None
    one = _dollar_column(e)
    return [one] if one else None


def _h_pmg(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``plm::pmg(y ~ x, data, index = "year")`` -> ``sp.fama_macbeth``.

    ``pmg`` averages group-by-group regressions over the *first* index;
    with the time variable there it is the Fama-MacBeth estimator.
    """
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("pmg requires a formula as the first argument")
    formula = _strip_quotes(formula)
    index = _parse_c_vector(kw["index"]) if kw.get("index") else []
    if not index:
        return _emit_error(
            "pmg needs index= naming the variable the regressions are run "
            "by (the time variable for Fama-MacBeth).",
            command="pmg",
        )
    model = _strip_quotes(kw.get("model", "mg")).lower()
    if model != "mg":
        return _emit_error(
            f"pmg(model = {model!r}) is a common-correlated-effects "
            "estimator; only the default mean-groups model maps to "
            "sp.fama_macbeth.",
            command="pmg",
        )
    args = {"formula": formula, "time": index[0]}
    out = _emit(
        "fama_macbeth",
        args,
        f"sp.fama_macbeth({formula!r}, data=df, time={index[0]!r})",
        [
            "pmg runs one regression per value of the first index and "
            "averages; sp.fama_macbeth reports t(T - 1) p-values where "
            "pmg's summary uses the normal."
        ],
    )
    return _unread(out, kw, ("formula", "index", "model"))


def _h_lmrob(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``robustbase::lmrob(y ~ x, data)`` -> ``sp.robreg(method='mm')``."""
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("lmrob requires a formula as the first argument")
    formula = _strip_quotes(formula)
    method = _strip_quotes(kw.get("method", "MM")).upper()
    if method != "MM":
        return _emit_error(
            f"lmrob(method = {method!r}) is not translated; sp.robreg "
            "covers the MM estimator.",
            command="lmrob",
        )
    # lmrob's defaults: 95% efficiency, the rounded S constant, its own
    # covariance (.vcov.avar1, no small-sample factor)
    args: Dict[str, Any] = {
        "formula": formula,
        "method": "mm",
        "tuning": 4.685061,
        "tuning_s": 1.54764,
        "vce": "avar1",
        "small": False,
    }
    notes: List[str] = []
    read = ["formula", "method"]
    control = kw.get("control")
    if control:
        m = re.search(r"tuning\.psi\s*=\s*([0-9.eE+-]+)", control)
        rest = re.sub(r"tuning\.psi\s*=\s*[0-9.eE+-]+", "", control)
        only_psi = re.fullmatch(r"\s*lmrob\.control\s*\(\s*\)\s*", rest) is not None
        if m:
            args["tuning"] = float(m.group(1))
        if m and only_psi:
            read.append("control")
    code = ", ".join(
        [repr(formula), "data=df"]
        + [f"{k}={v!r}" for k, v in args.items() if k != "formula"]
    )
    notes.append(
        "The S step is a random search; sp.robreg and lmrob agree on the "
        "coefficients when both reach the global minimum. vce='avar1' is "
        "lmrob's default covariance."
    )
    return _unread(_emit("robreg", args, f"sp.robreg({code})", notes), kw, tuple(read))


def _h_rlm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``MASS::rlm(y ~ x, data)`` -> ``sp.robreg(method='m', vce='huber')``."""
    formula = pos[0] if pos else kw.get("formula")
    if not formula:
        return _emit_error("rlm requires a formula as the first argument")
    formula = _strip_quotes(formula)
    if _strip_quotes(kw.get("method", "M")).upper() != "M":
        return _emit_error(
            "rlm(method = 'MM') starts from lqs' S estimate, a different "
            "search from sp.robreg's; use sp.robreg(method='mm') and expect "
            "the scale to differ in the fourth digit.",
            command="rlm",
        )
    psi_r = kw.get("psi", "psi.huber").strip()
    table = {"psi.huber": ("huber", 1.345), "psi.bisquare": ("bisquare", 4.685)}
    if psi_r not in table:
        return _emit_error(
            f"rlm(psi = {psi_r}) is not translated; sp.robreg has the Huber "
            "and bisquare functions.",
            command="rlm",
        )
    psi, tuning = table[psi_r]
    args = {
        "formula": formula,
        "method": "m",
        "psi": psi,
        "tuning": tuning,
        "vce": "huber",
    }
    code = ", ".join(
        [repr(formula), "data=df"]
        + [f"{k}={v!r}" for k, v in args.items() if k != "formula"]
    )
    notes = [
        "rlm stops when the residuals change by less than acc = 1e-4; "
        "sp.robreg iterates to 1e-10, so expect agreement to about four "
        "digits unless rlm is run with a small acc."
    ]
    out = _emit("robreg", args, f"sp.robreg({code})", notes)
    return _unread(out, kw, ("formula", "method", "psi"))


def _h_rdrobust(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``rdrobust(y, x, c = 0, fuzzy = d)`` with ``df$col`` vectors."""
    y_r = pos[0] if pos else kw.get("y")
    x_r = pos[1] if len(pos) > 1 else kw.get("x")
    if not y_r or not x_r:
        return _emit_error("rdrobust requires the outcome and the running variable")
    y, x = _dollar_column(y_r), _dollar_column(x_r)
    if not y or not x:
        return _emit_error(
            "rdrobust takes vectors; the translation needs them as columns "
            "(`df$y`, `df$x`). Put computed vectors in the data frame first.",
            command="rdrobust",
        )
    args: Dict[str, Any] = {"y": y, "x": x}
    notes: List[str] = []
    read = ["y", "x"]
    untranslated: List[str] = []
    if "c" in kw:
        c = kw["c"].strip()
        read.append("c")
        try:
            args["c"] = float(c)
        except ValueError:
            notes.append(f"`c = {c}` is an R variable; pass its value as c=.")
            untranslated.append("c")
    if "fuzzy" in kw:
        read.append("fuzzy")
        f = _dollar_column(kw["fuzzy"])
        if f:
            args["fuzzy"] = f
        else:
            untranslated.append("fuzzy")
    for key in ("p", "q", "deriv"):
        if key in kw and kw[key].strip().lstrip("-").isdigit():
            read.append(key)
            args[key] = int(kw[key].strip())
    for key in ("kernel", "bwselect", "vce", "masspoints"):
        if key in kw:
            read.append(key)
            args[key] = _strip_quotes(kw[key]).lower()
    for key in ("h", "b"):
        if key in kw:
            try:
                args[key] = float(kw[key])
                read.append(key)
            except ValueError:
                pass
    if "cluster" in kw:
        read.append("cluster")
        cl = _dollar_column(kw["cluster"])
        if cl:
            args["cluster"] = cl
        else:
            untranslated.append("cluster")
    if "covs" in kw:
        read.append("covs")
        covs = _column_list(kw["covs"])
        if covs:
            args["covs"] = covs
        else:
            untranslated.append("covs")
            notes.append(
                f"`covs = {kw['covs']}` does not name columns; put the "
                "covariates in the data frame and pass covs=[...]."
            )
    if "weights" in kw:
        read.append("weights")
        wcol = _dollar_column(kw["weights"])
        if wcol:
            args["weights"] = wcol
        else:
            untranslated.append("weights")
    code = ", ".join(["df"] + [f"{k}={v!r}" for k, v in args.items()])
    out = _emit("rdrobust", args, f"sp.rdrobust({code})", notes)
    if untranslated:
        out["untranslated_arguments"] = untranslated
    return _unread(out, kw, tuple(read))


def _h_binom_test(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``binom.test(x, n, p)`` -> ``sp.bitest(successes=, n=, p=)``."""
    names = ("x", "n", "p")
    vals: Dict[str, str] = {}
    for name, value in zip(names, pos):
        vals[name] = value
    for name in names:
        if name in kw:
            vals[name] = kw[name]
    try:
        x, n = int(float(vals["x"])), int(float(vals["n"]))
        p = float(vals.get("p", "0.5"))
    except (KeyError, ValueError):
        return _emit_error(
            "binom.test needs numeric x (successes) and n (trials); a "
            "two-element vector or a table is not translated.",
            command="binom.test",
        )
    args = {"successes": x, "n": n, "p": p}
    out = _emit("bitest", args, f"sp.bitest(successes={x}, n={n}, p={p!r})", [])
    return _unread(out, kw, names)


def _h_linear_hypothesis(
    pos: List[str], kw: Dict[str, str], _: List[str]
) -> Dict[str, Any]:
    """``car::linearHypothesis(fm, "a = b")`` -> ``sp.test(result, 'a = b')``."""
    hyp = pos[1] if len(pos) > 1 else kw.get("hypothesis.matrix")
    if not pos or not hyp:
        return _emit_error(
            "linearHypothesis needs the fitted model and the hypothesis",
            command="linearHypothesis",
        )
    kw.get("model"), pos[0]  # the fitted model is `result`
    hyps = _parse_c_vector(hyp)
    if not all(isinstance(h, str) and "=" in h for h in hyps) and not all(
        re.fullmatch(r"[\w.:()\[\]]+", h) for h in hyps
    ):
        return _emit_error(
            "Only hypotheses written as strings ('x1 = x2', 'x1 = 0') are "
            "translated, not a restriction matrix.",
            command="linearHypothesis",
        )
    arg: Any = hyps[0] if len(hyps) == 1 else hyps
    out = _emit(
        "test",
        {"hypothesis": arg},
        f"sp.test(result, {arg!r})",
        [
            "`result` is the fitted StatsPAI model. Coefficient names follow "
            "StatsPAI's labels: R's `acc_decile10` for a factor level is "
            "`C(acc_decile)[10]` here; check result.params.index."
        ],
    )
    return _unread(out, kw, ("hypothesis.matrix",))


def _h_synth(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """R `Synth::synth(data.prep.obj=dataprep_out)` → translation note
    pointing at sp.synth's flat API.

    R's Synth requires a separate ``dataprep()`` call producing the
    object that ``synth()`` then consumes. We don't have access to
    that earlier call here, so emit a structured hint instead of a
    half-finished translation.
    """
    return _emit_error(
        "R `Synth::synth` translation needs explicit unit / time / treated / "
        "treatment_time mapping which the R API splits across "
        "`dataprep()` and `synth()`. Please call sp.synth() directly with "
        "outcome / unit / time / treated_unit / treatment_time kwargs. "
        "If the dataprep() call is in scope, the relevant fields are: "
        "predictors → predictors, dependent → outcome, unit.variable → "
        "unit, time.variable → time, treatment.identifier → "
        "treated_unit, time.predictors.prior[max] + 1 → treatment_time.",
        command="synth",
    )


def _h_staggered(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """Roth & Sant'Anna's staggered:: R API -> the design-based estimators.

    ``staggered`` names its columns i / t / g / y directly, and expresses the
    plug-in as ``beta = 1`` where StatsPAI says ``efficient=False``. The
    never-treated coding differs too: R demands ``g = Inf`` and silently
    misreads ``g = 0``, while StatsPAI accepts either — so a translated call
    is safe even when the R original would not have been.
    """
    fn = kw.pop("__fn__", "staggered")
    y = _strip_quotes(kw.get("y", ""))
    g = _strip_quotes(kw.get("g", ""))
    t = _strip_quotes(kw.get("t", ""))
    i = _strip_quotes(kw.get("i", ""))
    missing = [n for n, v in (("y", y), ("g", g), ("t", t), ("i", i)) if not v]
    if missing:
        return _emit_error(f"R `staggered::{fn}` translation needs {missing} kwargs.")

    target = {
        "staggered": "staggered_rollout",
        "staggered_cs": "staggered_cs",
        "staggered_sa": "staggered_sa",
    }[fn]
    args: Dict[str, Any] = {"y": y, "g": g, "t": t, "i": i}

    estimand = _strip_quotes(kw.get("estimand", "simple"))
    if estimand in {"simple", "cohort", "calendar", "eventstudy"}:
        args["estimand"] = estimand
    if estimand == "eventstudy" and "eventTime" in kw:
        args["event_time"] = kw["eventTime"]

    extra = ""
    if target == "staggered_rollout":
        # beta = 1 is the plug-in; beta absent (NULL) is the efficient default.
        if _strip_quotes(kw.get("beta", "")) == "1":
            args["efficient"] = False
            extra += ", efficient=False"
        if _strip_quotes(kw.get("use_last_treated_only", "")).upper() == "TRUE":
            args["use_last_treated_only"] = True
            extra += ", use_last_treated_only=True"
        if _strip_quotes(kw.get("use_DiD_A0", "")).upper() == "FALSE":
            args["use_did_a0"] = False
            extra += ", use_did_a0=False"
    if _strip_quotes(kw.get("compute_fisher", "")).upper() == "TRUE":
        args["fisher"] = True
        extra += ", fisher=True"

    python = (
        f"sp.{target}(data=df, y={y!r}, g={g!r}, t={t!r}, i={i!r}, "
        f"estimand={args.get('estimand', 'simple')!r}{extra})"
    )
    return _emit(target, args, python)


def _h_didff(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """Sant'Anna's didFF:: R API -> sp.functional_form_test / distributional_did."""
    fn = kw.pop("__fn__", "didFF")
    yname = _strip_quotes(kw.get("yname", ""))
    gname = _strip_quotes(kw.get("gname", ""))
    tname = _strip_quotes(kw.get("tname", ""))
    idname = _strip_quotes(kw.get("idname", ""))
    missing = [
        n
        for n, v in (
            ("yname", yname),
            ("gname", gname),
            ("tname", tname),
            ("idname", idname),
        )
        if not v
    ]
    if missing:
        return _emit_error(f"R `didFF::{fn}` translation needs {missing} kwargs.")

    distributional = (
        fn == "distDD" or _strip_quotes(kw.get("distDD", "")).upper() == "TRUE"
    )
    target = "distributional_did" if distributional else "functional_form_test"
    args: Dict[str, Any] = {"y": yname, "g": gname, "t": tname, "i": idname}

    extra = ""
    if "nbins" in kw:
        args["n_bins"] = kw["nbins"]
        extra += f", n_bins={kw['nbins']}"
    if "weightsname" in kw:
        args["weights"] = _strip_quotes(kw["weightsname"])
        extra += f", weights={args['weights']!r}"
    aggte_type = _strip_quotes(kw.get("aggte_type", ""))
    if aggte_type in {"simple", "group", "dynamic", "calendar"}:
        args["aggregation"] = aggte_type
        extra += f", aggregation={aggte_type!r}"
    # didFF's rules where they are not StatsPAI's defaults: incomplete units
    # are dropped first, and the divisor of the standard errors.
    if _strip_quotes(kw.get("panel", "TRUE")).upper() in ("FALSE", "F"):
        args["panel"] = False
        extra += ", panel=False"
    else:
        keep = _strip_quotes(kw.get("allow_unbalanced_panel", "FALSE")).upper()
        args["balance"] = "none" if keep in ("TRUE", "T") else "full"
        extra += f", balance={args['balance']!r}"
    args["variance_convention"] = "didff"
    extra += ", variance_convention='didff'"

    python = (
        f"sp.{target}(data=df, y={yname!r}, g={gname!r}, "
        f"t={tname!r}, i={idname!r}{extra})"
    )
    return _emit(target, args, python)


R_FUNCTION_MAP: Dict[
    str, Callable[[List[str], Dict[str, str], List[str]], Dict[str, Any]]
] = {
    "feols": _h_feols,
    "felm": _h_felm,
    "lm": _h_lm,
    "glm": _h_glm,
    "plm": _h_plm,
    "matchit": _h_matchit,
    "pmg": _h_pmg,
    "lmrob": _h_lmrob,
    "rlm": _h_rlm,
    "rdrobust": _h_rdrobust,
    "binom.test": _h_binom_test,
    "linearHypothesis": _h_linear_hypothesis,
    "att_gt": _h_did,
    "did": _h_did,
    "synth": _h_synth,
    "staggered": _h_staggered,
    "staggered_cs": _h_staggered,
    "staggered_sa": _h_staggered,
    "didFF": _h_didff,
    "distDD": _h_didff,
}


_READS_ITS_NAME = frozenset("heckit selection anova Anova glmnet cv.glmnet".split())

# Functions that show a fit and change nothing in it
_PRINTS = frozenset("summary print tidy coeftable coef".split())


def _printed_fit(fn: str, pos: List[str], kw: Dict[str, str]) -> Optional[str]:
    """``summary(feols(...), cluster = ~id)`` -> ``feols(..., cluster = ~id)``.

    fixest takes the variance at the print; elsewhere an argument of ``summary``
    stays an argument, and is then reported as not carried over.
    """
    call = pos[0].strip()
    if _parse_call(call) is None or not call.endswith(")"):
        return None
    extra = ", ".join(f"{k} = {v}" for k, v in kw.items())
    return f"{call[:-1]}, {extra})" if extra else call


def _unpiped(line: str) -> str:
    """``df %>% lm(y ~ x, data = .)`` and ``df |> lm(y ~ x, data = _)``."""
    m = re.fullmatch(rf"\s*({_R_NAME})\s*(?:%>%|\|>)\s*(.*)", line, flags=re.S)
    if m is None or re.search(r"%>%|\|>", m.group(2)):
        return line
    call = re.sub(
        r"(\b(?:data|df)\s*=\s*)[._](?=\s*[,)])", rf"\g<1>{m.group(1)}", m.group(2)
    )
    return call if call != m.group(2) else line


def from_r(line: str) -> Dict[str, Any]:
    """Translate one R / fixest / felm call to a StatsPAI tool-call payload.

    Parameters
    ----------
    line : str
        Single R expression of the form ``fn(...)``. Multi-line
        scripts must be split by the caller.

    Returns
    -------
    dict
        Same shape as :func:`from_stata`. R arguments the call does not
        carry over are listed in ``untranslated_arguments`` (with a note)
        and, under the key both translators share, in ``dropped``;
        ``complete`` is True only when nothing was dropped.

    Examples
    --------
    >>> import statspai as sp
    >>> out = sp.from_r("feols(y ~ x | id, data = df)")
    >>> out["ok"]
    True
    >>> out["python_code"]
    "sp.feols('y ~ x | id', data=df)"
    """
    parsed = _parse_call(_unpiped(line))
    if parsed is not None and parsed[0] in _PRINTS and len(parsed[1]) == 1:
        inner = _printed_fit(*parsed)
        if inner is not None:
            return from_r(inner)
    if parsed is None:
        return _emit_error(
            "R input did not match `fn(...)` shape. Pass one R "
            "expression at a time (no assignment, no piping)."
        )
    fn, pos, kw = parsed
    handler = R_FUNCTION_MAP.get(fn)
    if handler is None and fn in R_GUIDANCE:
        msg, funcs = R_GUIDANCE[fn]
        return _emit_error(
            f"{fn!r} is not translated line by line: {msg}",
            command=fn,
            suggestions=[],
            statspai_functions=funcs,
        )
    if handler is None:
        from difflib import get_close_matches

        suggestions = get_close_matches(
            fn, list(R_FUNCTION_MAP.keys()), n=5, cutoff=0.55
        )
        return _emit_error(
            f"unsupported R function {fn!r}", command=fn, suggestions=suggestions
        )
    # A few handlers serve several R entry points that differ only in which
    # StatsPAI function they map to (staggered / staggered_cs / staggered_sa,
    # didFF / distDD), so they need to know which name was called.
    if handler in (_h_staggered, _h_didff) or fn in _READS_ITS_NAME:
        kw = {**kw, "__fn__": fn}
    model = next((kw[k] for k in ("formula", "fml") if k in kw), (pos or [""])[0])
    removed = [] if model[:1] in "~\"'" else removed_columns(model)
    try:
        pos, kw = read_formula_arguments(fn, pos, kw)
    except RTermError as exc:
        return _emit_error(f"{fn}: {exc}.", command=fn)
    names = name_positionals(fn, pos, kw)
    if pos and FORMALS.get(fn) and names[0] != FORMALS[fn][0]:
        # f(df, formula = y ~ x): the first argument was named
        kw = {**kw, **{n: v for n, v in zip(names, pos) if n}}
        pos, names = [], []
    given = _TrackedList(pos)
    tracked = _Tracked(kw)
    out = handler(given, tracked, [])
    # An unnamed argument the handler did not look at gets the name R gives it,
    # rq(y ~ x, 0.25, df) is tau = 0.25, and the call is read again.
    left = [i for i in range(len(pos)) if i not in given.seen]
    unnamed = [pos[i] for i in left if not names[i]]
    named = {names[i]: pos[i] for i in left if names[i] not in DATA_NAMES | {""}}
    if named:
        kw = {**kw, **named}
        tracked = _Tracked(kw)
        out = handler(_TrackedList(pos), tracked, [])
    if unnamed and out.get("ok") and fn in FORMALS:
        _note_untranslated(out, {v: v for v in unnamed}, unnamed)
    if out.get("ok"):
        # Whatever the handler never looked at cannot be in the call it
        # emitted. Say so instead of returning a clean "ok".
        never_read = [
            k for k in kw if k not in tracked.seen and k not in ("data", "__fn__")
        ]
        if never_read:
            _note_untranslated(out, kw, never_read)
        frames = [v for k, v in kw.items() if k in DATA_NAMES]
        frames += [v for n, v in zip(names, pos) if n in DATA_NAMES]
        if frames and data_restriction(frames[0]) is not None:
            _note_untranslated(out, {"data": frames[0]}, ["data"])
        if removed:
            _less_removed_rows(out, removed)
    return mark_completeness(out)


# Handlers kept in their own module import the helpers above, so the import
# has to come after them.
from ._r_designs import HANDLERS as _DESIGN_HANDLERS  # noqa: E402
from ._r_formals import DATA_NAMES, FORMALS, name_positionals  # noqa: E402
from ._r_models import HANDLERS as _MODEL_HANDLERS  # noqa: E402
from ._r_more import HANDLERS as _MORE_HANDLERS  # noqa: E402
from ._r_more import R_GUIDANCE  # noqa: E402
from ._r_terms import (  # noqa: E402
    RTermError,
    data_restriction,
    read_formula_arguments,
    removed_columns,
    rewrite_value,
    row_filter,
)
from ._r_tests import HANDLERS as _TEST_HANDLERS  # noqa: E402

R_FUNCTION_MAP.update(_MORE_HANDLERS)
R_FUNCTION_MAP.update(_MODEL_HANDLERS)
R_FUNCTION_MAP.update(_TEST_HANDLERS)
R_FUNCTION_MAP.update(_DESIGN_HANDLERS)

# These translate the fit inside the call with from_r, so they come last.
from ._r_checks import HANDLERS as _CHECK_HANDLERS  # noqa: E402

R_FUNCTION_MAP.update(_CHECK_HANDLERS)

__all__ = ["from_r", "R_FUNCTION_MAP", "R_GUIDANCE"]
