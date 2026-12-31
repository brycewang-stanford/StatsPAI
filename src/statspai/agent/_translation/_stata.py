"""Stata command → StatsPAI tool-call translator.

Every entry in :data:`STATA_COMMAND_MAP` is ``stata_cmd → handler``.
Each handler takes a parsed :class:`StataCommand` and returns the
canonical translation dict ``{tool, arguments, python_code, notes}``.

Tier 1 (this file): the commands that cover the bulk of real Stata
econometrics work — `regress` / `xtreg` / `reghdfe` / `ivregress` /
`ivreg2` / `csdid` / `didregress` / `did_imputation` / `synth` /
`rdrobust` — plus follow-on migration helpers such as `teffects`,
`psmatch2`, `ppmlhdfe`, and dynamic-panel commands.

Design principles
-----------------

* **Hand-curated, not generic** — Stata options have semantics
  (``vce(cluster id)`` ≠ ``cluster(id)`` is a real distinction in
  some commands). Translating each command means we control the
  mapping precisely.
* **No silent guesses** — when an option has no clean StatsPAI
  equivalent, it is surfaced back to the user. Handlers read options by
  full name; :mod:`._stata_options` expands Stata's abbreviations before
  they run and reports every option no handler looked at, so nothing is
  dropped quietly.
* **Round-trippable** — the output's ``python_code`` should always
  be valid Python; ``arguments`` should always be JSON-serialisable.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import _stata_nocons as _nocons
from . import _stata_options as _opts
from ._payload import mark_completeness
from ._stata_lexer import StataCommand, StataParseError
from ._stata_lexer import parse as _parse_stata

Handler = Callable[[StataCommand], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _emit(
    tool: str,
    arguments: Dict[str, Any],
    python_code: str,
    notes: Optional[List[str]] = None,
    *,
    semantics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "tool": tool,
        "arguments": dict(arguments),
        "python_code": python_code,
        "notes": list(notes or []),
        "ok": True,
    }
    if semantics:
        payload["semantics"] = list(semantics)
    return payload


def _emit_error(message: str, **extra: Any) -> Dict[str, Any]:
    return {
        "tool": None,
        "ok": False,
        "error": message,
        **extra,
    }


def _abbrev_match(short: str, full: str) -> bool:
    """Stata-style abbreviation: ``reg`` matches ``regress``, etc.

    Right-padded prefix match on a chosen full form. Pure prefix
    match would over-fire (``re`` matching ``regress`` AND ``rdrobust``);
    we never call this on ambiguous prefixes — see the lookup logic in
    ``_resolve_command``.
    """
    return full.startswith(short)


def _split_varlist_y_x(varlist: List[str]) -> tuple:
    """Stata's ``y x1 x2 x3`` convention — first is outcome, rest covariates."""
    if not varlist:
        return None, []
    return varlist[0], list(varlist[1:])


def _build_formula(y: str, xs: List[str]) -> str:
    """Wilkinson formula. Empty xs ⇒ intercept-only (``y ~ 1``)."""
    if not xs:
        return f"{y} ~ 1"
    return f"{y} ~ " + " + ".join(xs)


def _vce_cluster(cmd: StataCommand) -> Optional[str]:
    """Extract a cluster column from ``vce(cluster <var>)`` or
    ``cluster(<var>)``. Returns ``None`` when neither is present."""
    vce = cmd.options.get("vce")
    if vce:
        parts = vce.split()
        if parts and parts[0].lower() == "cluster" and len(parts) >= 2:
            return parts[1]
    cluster = cmd.options.get("cluster")
    if cluster:
        return cluster.split()[0]
    return None


def _robust_kind(cmd: StataCommand) -> str:
    """Map Stata's ``robust`` / ``vce(robust)`` / ``vce(hc3)`` → sp.regress robust."""
    if "robust" in cmd.options or _opt_matches(cmd.options.get("vce"), "robust"):
        return "hc1"
    vce = cmd.options.get("vce")
    if vce:
        head = vce.split()[0].lower()
        if head in {"hc0", "hc1", "hc2", "hc3"}:
            return head
    return "nonrobust"


def _opt_matches(value: Optional[str], target: str) -> bool:
    if not value:
        return False
    return value.split()[0].lower() == target


# ---------------------------------------------------------------------------
# Tier-1 handlers
# ---------------------------------------------------------------------------


def _h_regress(cmd: StataCommand) -> Dict[str, Any]:
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("regress requires an outcome variable", command="regress")
    formula = _build_formula(y, xs)
    semantics: List[str] = []
    if "noconstant" in cmd.options:
        if not xs:
            return _emit_error(
                "regress, noconstant needs at least one regressor",
                command="regress",
                suggestions=[],
            )
        formula += " - 1"
        semantics.append(
            "noconstant -> `- 1` in the formula. R-squared is then the "
            "uncentred one (1 - RSS / sum of y squared), as Stata reports."
        )
    cluster = _vce_cluster(cmd)
    robust = _robust_kind(cmd)
    args: Dict[str, Any] = {"formula": formula}
    # Stata 18: vce(hc2 [clustvar] [, dfadjust]). The cluster variable makes
    # it the CR2 variance, and dfadjust asks for Bell-McCaffrey degrees of
    # freedom; reading only the leading `hc2` would return plain HC2.
    vce_raw = str(cmd.options.get("vce") or "")
    vce_head, _, vce_sub = vce_raw.partition(",")
    vce_words = vce_head.split()
    vce_sub_words = vce_sub.split()
    if (
        vce_words
        and vce_words[0].lower() in {"hc2", "hc3"}
        and (len(vce_words) > 1 or vce_sub_words)
    ):
        kind = vce_words[0].lower()
        if (
            kind != "hc2"
            or len(vce_words) > 2
            or [w.lower() for w in vce_sub_words] not in ([], ["dfadjust"])
        ):
            return _emit_error(
                f"regress: vce({vce_raw}) is not translated; sp.regress has "
                "vce='cr2' / 'cr3' with cluster= and dfadjust=True for the "
                "Bell-McCaffrey degrees of freedom of HC2 / CR2.",
                command="regress",
            )
        if len(vce_words) == 2:
            args["vce"] = "cr2"
            args["cluster"] = vce_words[1]
        else:
            args["robust"] = "hc2"
        if vce_sub_words:
            args["dfadjust"] = True
            if len(vce_words) == 1 and cmd.weight and cmd.weight[0] == "pw":
                # the degrees of freedom of [pw=] depend on the weights' unit
                args["weights_as"] = "sampling"
        semantics.append(
            "vce(hc2 clustvar) -> vce='cr2', cluster=: the bias-reduced "
            "cluster variance with t(G - 1); dfadjust -> dfadjust=True, each "
            "coefficient's own Bell-McCaffrey degrees of freedom."
        )
    else:
        if robust != "nonrobust":
            args["robust"] = robust
        several = _several_clusters(cmd)
        if len(several) > 2:
            return _emit_error(
                f"regress: vce(cluster {' '.join(several)}) is not translated; "
                "sp.regress clusters on one or two variables.",
                command="regress",
                suggestions=[],
            )
        if several:
            args["cluster"], args["cluster_df"] = several, "per_term"
            semantics.append(_MULTIWAY_NOTE)
        elif cluster:
            args["cluster"] = cluster
    code_kwargs = ", ".join(
        [f"{k}={v!r}" for k, v in args.items() if k != "formula"] + ["data=df"]
    )
    python = f"sp.regress({formula!r}, {code_kwargs})"
    notes: List[str] = []
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling."
        )
    if cmd.in_range:
        notes.append(f"Stata `in {cmd.in_range}` dropped — use df.iloc[...].")
    beta = "beta" in cmd.options
    if beta:
        semantics.append(
            "beta -> sp.standardize_coefs(result): the Beta column Stata "
            "prints is b * sd(x) / sd(y) on the estimation sample (its "
            "e(beta)). As in Stata the fit itself (e(b), later test / "
            "predict) stays unstandardised; sp.stata returns that fit with "
            "e(beta) in model_info['beta']. The call below is the fit; "
            "report_code gives the standardised table."
        )
    out = _emit("regress", args, python, notes, semantics=semantics)
    if beta:
        out["postprocess"] = {
            "tool": "standardize_coefs",
            "arguments": {},
            "attach": "beta",
            "drop": ["Intercept"],
        }
        out["report_code"] = f"sp.standardize_coefs({python})"
    return out


def _h_qreg(cmd: StataCommand) -> Dict[str, Any]:
    """``qreg y x [, quantile(#)]`` -> ``sp.qreg``.

    Only the default variance is translated: Stata's ``qreg`` default
    (iid, fitted density, Hall-Sheather bandwidth) is ``sp.qreg``'s. A
    ``vce()`` option is left unread, so it is reported as untranslated
    and ``sp.stata`` refuses to run the command.
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _emit_error("qreg requires an outcome and a regressor", command="qreg")
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {"formula": formula}
    raw = cmd.options.get("quantile")
    if raw is not None:
        try:
            q = float(str(raw).strip())
        except ValueError:
            return _emit_error(f"qreg: quantile({raw}) is not a number", command="qreg")
        # [R] qreg: a value of 1 or more is read as a percentage.
        if q >= 1:
            q = q / 100.0
        if not 0 < q < 1:
            return _emit_error(
                f"qreg: quantile({raw}) is outside (0, 100)", command="qreg"
            )
        args["quantile"] = q
    pairs = [repr(formula)] + [f"{k}={v!r}" for k, v in args.items() if k != "formula"]
    python = f"sp.qreg(df, {', '.join(pairs)})"
    notes: List[str] = []
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling."
        )
    if cmd.in_range:
        notes.append(f"Stata `in {cmd.in_range}` dropped — use df.iloc[...].")
    semantics = ["The constant is reported as `const`, Stata's `_cons`."]
    return _emit("qreg", args, python, notes, semantics=semantics)


_XTGEE_FAMILY = {"gaussian": 3, "binomial": 1, "poisson": 1, "gamma": 3}
_XTGEE_LINK = {
    "identity": ("identity", 1),
    "log": ("log", 3),
    "logit": ("logit", 4),
    "probit": ("probit", 1),
    "cloglog": ("cloglog", 1),
    "reciprocal": ("inverse", 3),
}
_XTGEE_CORR = {
    "independent": ("independence", 3),
    "exchangeable": ("exchangeable", 3),
    "unstructured": ("unstructured", 3),
}


def _stata_word(raw: str, table: Dict[str, Any]) -> Optional[str]:
    """The table entry ``raw`` abbreviates, by each entry's minimum length."""
    word = raw.strip().lower()
    for full, spec in table.items():
        least = spec[1] if isinstance(spec, tuple) else spec
        if len(word) >= least and full.startswith(word):
            return full
    return None


def _h_xtgee(cmd: StataCommand) -> Dict[str, Any]:
    """``xtgee y x, family() link() corr() [nmp vce(robust)]`` -> ``sp.gee``.

    Stata's conventions are written into the call: the moment divisors are
    ``N`` unless ``nmp`` (``dof_correction=False``), the scale is held at
    one for the binomial and Poisson families (``scale=1.0``), and the
    default covariance is the model-based one (``vce='model'``).
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("xtgee requires an outcome", command="xtgee")
    formula = _build_formula(y, xs)
    panel_id = cmd.options.get("i") or "<panel_id>"
    args: Dict[str, Any] = {"formula": formula, "id": panel_id}
    time = cmd.options.get("t")
    if time:
        args["time"] = time

    family = "gaussian"
    raw = cmd.options.get("family")
    if raw is not None:
        hit = _stata_word(
            str(raw).split()[0] if str(raw).split() else "", _XTGEE_FAMILY
        )
        if hit is None or len(str(raw).split()) > 1:
            return _emit_error(
                f"xtgee: family({raw}) has no sp.gee counterpart "
                "(gaussian, binomial with one trial, poisson, gamma)",
                command="xtgee",
            )
        family = hit
    if family != "gaussian":
        args["family"] = family
    raw = cmd.options.get("link")
    if raw is not None:
        hit = _stata_word(str(raw), _XTGEE_LINK)
        if hit is None:
            return _emit_error(
                f"xtgee: link({raw}) has no sp.gee counterpart", command="xtgee"
            )
        args["link"] = _XTGEE_LINK[hit][0]

    raw = cmd.options.get("corr")
    corstr = "exchangeable"  # [XT] xtgee: the default is corr(exchangeable)
    if raw is not None:
        words = str(raw).lower().split()
        if words and words[0] in ("ar", "ar1") and words[1:] in ([], ["1"]):
            corstr = "ar1"
        elif words[:1] == ["ar"] and len(words) == 2 and words[1].isdigit():
            # corr(ar k), k >= 2: Stata's AR(k) estimator, sp.gee corstr='ark'
            corstr = f"ar{int(words[1])}"
        else:
            hit = _stata_word(words[0], _XTGEE_CORR) if len(words) == 1 else None
            if hit is None:
                return _emit_error(
                    f"xtgee: corr({raw}) has no sp.gee counterpart "
                    "(independent, exchangeable, ar #, unstructured)",
                    command="xtgee",
                )
            corstr = _XTGEE_CORR[hit][0]
    if corstr != "independence":
        args["corstr"] = corstr

    semantics: List[str] = []
    if "force" in cmd.options:
        cmd.options.get("force")
        if corstr.startswith("ar"):
            # rows taken as consecutive whatever their times
            args["gaps"] = "position"
    if not time and (corstr.startswith("ar") or corstr == "unstructured"):
        semantics.append(
            "xtgee places the rows by the time variable of `xtset`. Pass it as "
            "time=: without it sp.gee takes the j-th row of every panel as "
            "period j, which differs when panels start late or have gaps."
        )
    if corstr.startswith("ar") and corstr[2:].isdigit() and int(corstr[2:]) > 1:
        semantics.append(
            f"xtgee, corr(ar {corstr[2:]}) leaves out the panels with "
            f"{corstr[2:]} or fewer rows and sp.gee keeps them: on panels "
            "that short, drop them first to get Stata's numbers."
        )
    robust = "robust" in cmd.options or _opt_matches(cmd.options.get("vce"), "robust")
    cluster = _vce_cluster(cmd)
    vce_raw = cmd.options.get("vce")
    if vce_raw and not (robust or cluster or _opt_matches(vce_raw, "conventional")):
        return _emit_error(
            f"xtgee: vce({vce_raw}) has no sp.gee counterpart "
            "(conventional, robust)",
            command="xtgee",
        )
    if cluster and cluster != panel_id:
        return _emit_error(
            f"xtgee: vce(cluster {cluster}) names a variable other than the "
            "panel id; the GEE sandwich clusters on the panel",
            command="xtgee",
        )
    if robust or cluster:
        args["vce"] = "robust"
        args["ssc"] = "stata"
        semantics.append(
            "xtgee, vce(robust) multiplies the sandwich by G/(G-1); written "
            "as ssc='stata' (the default ssc='r' is R gee's, without it)."
        )
    else:
        args["vce"] = "model"
    if "nmp" in cmd.options:
        cmd.options.get("nmp")
    else:
        args["dof_correction"] = False
    raw = cmd.options.get("scale")
    if raw is not None:
        word = str(raw).strip().lower()
        if word != "x2":
            try:
                args["scale"] = float(word)
            except ValueError:
                return _emit_error(
                    f"xtgee: scale({raw}) is not x2 or a number", command="xtgee"
                )
    elif family in ("binomial", "poisson"):
        args["scale"] = 1.0
        semantics.append(
            f"xtgee holds the scale at 1 for family({family}); written as "
            "scale=1.0. It affects the model-based standard errors only."
        )
    semantics.append("The constant is reported as `Intercept`, Stata's `_cons`.")
    pairs = [repr(formula), "data=df"] + [
        f"{k}={v!r}" for k, v in args.items() if k != "formula"
    ]
    python = f"sp.gee({', '.join(pairs)})"
    notes: List[str] = []
    if panel_id == "<panel_id>":
        notes.append(
            "Couldn't recover the panel-id from this command alone "
            "(Stata's `xtset id` lives in another line). Replace "
            "<panel_id> with the actual unit id column."
        )
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling."
        )
    if cmd.in_range:
        notes.append(f"Stata `in {cmd.in_range}` dropped — use df.iloc[...].")
    return _emit("gee", args, python, notes, semantics=semantics)


def _h_boxcox(cmd: StataCommand) -> Dict[str, Any]:
    """``boxcox y x [, model(lhsonly)]`` -> ``sp.boxcox``.

    Only the left-hand-side model, Stata's default, has a counterpart;
    ``model(rhsonly | lambda | theta)`` and ``notrans()`` are refused.
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("boxcox requires an outcome", command="boxcox")
    raw = cmd.options.get("model")
    if raw is not None and not "lhsonly".startswith(str(raw).strip().lower()):
        return _emit_error(
            f"boxcox: model({raw}) transforms the regressors; sp.boxcox "
            "transforms the outcome only (model(lhsonly))",
            command="boxcox",
        )
    if raw is not None and len(str(raw).strip()) < 3:
        return _emit_error(f"boxcox: model({raw}) is ambiguous", command="boxcox")
    if cmd.options.get("notrans") is not None:
        return _emit_error(
            "boxcox: notrans() mixes transformed and untransformed regressors, "
            "which only matters outside model(lhsonly)",
            command="boxcox",
        )
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {"formula": formula}
    python = f"sp.boxcox({formula!r}, data=df)"
    notes: List[str] = []
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling."
        )
    if cmd.in_range:
        notes.append(f"Stata `in {cmd.in_range}` dropped — use df.iloc[...].")
    semantics = [
        "Stata's /theta is `lambda_`; its three LR tests are in `.tests`.",
        "Stata prints a Wald interval for theta; `.ci` is the profile-"
        "likelihood interval.",
    ]
    return _emit("boxcox", args, python, notes, semantics=semantics)


def _pyfixest_fml(
    main: str,
    fe_terms: List[str],
    iv_lhs: Optional[str] = None,
    iv_rhs: Optional[str] = None,
) -> str:
    """Reassemble a pyfixest formula that :func:`sp.feols` accepts:
    ``depvar ~ exog | fe1 + fe2 | endog ~ instruments`` (each ``|`` section
    optional; the IV section has NO parentheses). Building this — instead of
    emitting a non-existent ``sp.fixest(formula, fe=...)`` call — is what makes
    the translated payload actually runnable via sp.feols."""
    parts = [main.strip()]
    if fe_terms:
        parts.append(" + ".join(fe_terms))
    if iv_lhs and iv_rhs:
        parts.append(f"{iv_lhs.strip()} ~ {iv_rhs.strip()}")
    return " | ".join(parts)


def _feols_code(
    fml: str, cluster: Optional[str] = None, fixef_rm: Optional[str] = None
) -> str:
    """Runnable ``sp.feols(...)`` snippet for the translated payload."""
    pairs = [repr(fml), "data=df"]
    if cluster:
        pairs.append(f"cluster={cluster!r}")
    if fixef_rm:
        pairs.append(f"fixef_rm={fixef_rm!r}")
    return f"sp.feols({', '.join(pairs)})"


def _h_xtreg(cmd: StataCommand) -> Dict[str, Any]:
    """``xtreg y x1 x2, fe vce(cluster id)`` → ``sp.feols`` with entity FE."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("xtreg requires an outcome variable", command="xtreg")
    if "fd" in cmd.options:
        return _emit_error(
            "xtreg, fd is not translated — call sp.panel(method='fd') directly.",
            command="xtreg",
        )
    if "pa" in cmd.options:
        # [XT] xtreg: the population-averaged model is xtgee with the
        # Gaussian family and the identity link (exchangeable by default)
        import dataclasses

        out = _h_xtgee(dataclasses.replace(cmd, command="xtgee"))
        if out.get("ok"):
            out.setdefault("semantics", []).insert(
                0,
                "xtreg, pa is xtgee, family(gaussian) link(identity): the "
                "same estimator and standard errors.",
            )
        return out
    if "fe" not in cmd.options:
        # xtreg without `fe` is the random-effects estimator
        from ._stata_panel import xtreg_random

        return xtreg_random(cmd, y, xs)

    # Stata convention: panel id set via ``xtset id [t]``; we can't see
    # that here, so the user must supply ``id`` via the option or we
    # leave a placeholder.
    panel_id = cmd.options.get("i") or cmd.options.get("id") or "<panel_id>"
    main = _build_formula(y, xs)
    cluster = _vce_cluster(cmd)
    notes: List[str] = []
    if not cluster and _robust_kind(cmd) == "hc1":
        # [XT] xtreg: with fe, vce(robust) is vce(cluster panelvar)
        cluster = panel_id
        notes.append(
            "xtreg, fe vce(robust) clusters on the panel id in Stata; "
            f"translated to cluster={panel_id!r}."
        )
    # Keep the placeholder IN the formula: dropping it would print a pooled
    # OLS call (``y ~ x``) that runs and silently is not the fixed-effects model.
    fml = _pyfixest_fml(main, [panel_id])
    # Stata keeps a panel with one observation: it does not move the slopes but
    # counts in N and in the clusters, and sp.feols drops it by default
    args: Dict[str, Any] = {"fml": fml, "fixef_rm": "none"}
    several = _several_clusters(cmd)
    if cluster and not several:
        args["cluster"] = cluster
    if panel_id == "<panel_id>":
        notes.append(
            "Couldn't recover the panel-id from this command alone "
            "(Stata's `xtset id` lives in another line). Replace "
            "<panel_id> with the actual unit id column."
        )
    semantics = [
        "xtreg, fe also prints _cons, the average of the fixed effects; "
        "sp.feols absorbs it, so the result has slope coefficients only."
    ]
    if several:
        problem, terms = _hdfe_terms(list(xs), "xtreg")
        if problem is not None or not xs:
            return _emit_error(
                f"xtreg, fe vce(cluster {' '.join(several)}): "
                f"{problem or 'at least one regressor is needed'}",
                command="xtreg",
                suggestions=[],
            )
        formula = f"{_build_formula(y, terms)} | {panel_id}"
        args = {
            "formula": formula,
            "drop_singletons": False,
            "cluster": several,
            "cluster_df": "per_term",
        }
        kw = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "formula")
        semantics = [
            semantics[0].replace("sp.feols", "sp.hdfe_ols"),
            _MULTIWAY_NOTE,
            "Stata stops with r(498) unless the panels are nested within "
            "every cluster variable; this call does not check that.",
        ]
        if cmd.weight and cmd.weight[0] == "pw":
            semantics.append(
                "With pweights and several cluster variables Stata 18 leaves "
                "the constant out of the parameter count, so its standard "
                "errors are smaller by the factor sqrt((N-K)/(N-K+1)), K "
                "counting the constant. This call gives those of [aw=], which "
                "are also Stata's with one cluster variable."
            )
        code = f"sp.hdfe_ols({formula!r}, data=df, {kw})"
        return _emit("hdfe_ols", args, code, notes, semantics=semantics)
    code = _feols_code(fml, cluster, fixef_rm="none")
    return _emit("feols", args, code, notes, semantics=semantics)


_ABSORB_NAME = r"[^\W\d]\w*"


def _absorb_terms(absorb: str) -> Tuple[List[str], Optional[str]]:
    """Stata ``absorb()`` terms -> ``sp.hdfe_ols`` absorb syntax.

    ``a#b`` / ``i.a#i.b`` -> ``a^b`` (one FE per combination);
    ``i.g#c.x`` / ``c.x#i.g`` -> ``i.g#c.x`` (slope only) and ``##`` ->
    ``i.g##c.x`` (FE and slope). The ``name=`` of a saved effect and the
    ``, savefe`` suboption are read by ``_stata_akm.plan_saved_effects``
    (the handler carries them over or reports them). Returns
    ``(terms, error)``.
    """
    spec = absorb.split(",", 1)[0]
    out: List[str] = []
    for raw in spec.split():
        tok = raw.split("=", 1)[1] if "=" in raw else raw
        m = re.fullmatch(
            rf"(?:i\.)?({_ABSORB_NAME})(##|#)c\.({_ABSORB_NAME})", tok
        ) or re.fullmatch(rf"c\.({_ABSORB_NAME})(##|#)(?:i\.)?({_ABSORB_NAME})", tok)
        if m:
            if tok.startswith("c."):
                x, op, g = m.group(1), m.group(2), m.group(3)
            else:
                g, op, x = m.group(1), m.group(2), m.group(3)
            out.append(f"i.{g}{op}c.{x}")
            continue
        parts = tok.split("#")
        names = [re.fullmatch(rf"(?:i\.)?({_ABSORB_NAME})", q) for q in parts]
        if all(names):
            out.append("^".join(n.group(1) for n in names))  # type: ignore[union-attr]
            continue
        return [], f"absorb() term {raw!r} is not translated"
    return out, None


def _cluster_words(options: Mapping[str, Any]) -> List[str]:
    parts = str(options.get("vce") or "").split()
    if len(parts) >= 2 and parts[0].lower().startswith("cl"):
        return parts[1:]
    return str(options.get("cluster") or "").split()


def _cluster_vars(cmd: StataCommand) -> List[str]:
    """All cluster variables of ``vce(cluster a b)`` / ``cluster(a b)``."""
    return _cluster_words(cmd.options)


def _several_clusters(cmd: StataCommand) -> List[str]:
    """The cluster variables when there are two or more, otherwise ``[]``."""
    names = list(dict.fromkeys(_cluster_vars(cmd)))
    return names if len(names) > 1 else []


_MULTIWAY_NOTE = (
    "vce(cluster a b) in regress, areg and xtreg, fe (Stata 18): each term of "
    "the multiway variance has its own G/(G-1), which is "
    "cluster_df='per_term'; the tests use t(min(G) - 1)."
)

#: Commands that read only the first name of ``vce(cluster a b)`` in Stata
#: itself (18.0: e(clustvar) is ``a``), so that the first name is right.
_STATA_READS_FIRST_CLUSTER = frozenset({"ivregress"})
#: Commands with multiway clustering in ``vce()`` and one name in ``cluster()``.
_MULTIWAY_IN_VCE_ONLY = frozenset({"regress", "areg", "xtreg"})


def _lost_clusters(
    command: str, options: Mapping[str, Any], payload: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Refuse a call that clusters on the first of several names only.

    The standard errors would be those of another variance, with nothing in
    the result to show it. Handlers that carry every name, or report the
    option as untranslated, pass.
    """
    names = list(dict.fromkeys(_cluster_words(options)))
    if len(names) < 2 or command in _STATA_READS_FIRST_CLUSTER:
        return None
    listed = " ".join(names)
    if command in _MULTIWAY_IN_VCE_ONLY and not options.get("vce"):
        return _emit_error(
            f"{command}: Stata takes one variable in cluster(); several go in "
            f"vce(cluster {listed}).",
            command=command,
            suggestions=[],
        )
    if names[0] not in [
        v for k, v in payload["arguments"].items() if "cluster" in k.lower()
    ]:
        return None
    return _emit_error(
        f"{command}: clustering on several variables ({listed}) is not "
        "translated; the call would cluster on the first one only.",
        command=command,
        suggestions=[],
    )


_PATSY_FACTOR = re.compile(r"^C\(([^\W\d]\w*)\)$")
_PATSY_POWER = re.compile(r"^I\(([^\W\d]\w*)\*\*(\d+)\)$")
_PATSY_FACTOR_BASE = re.compile(r"^C\(([^\W\d]\w*), Treatment\((\d+(?:\.\d+)?)\)\)$")


def _hdfe_product(term: str) -> Optional[str]:
    """``C(d):C(t, Treatment(3)):x`` in the grammar of ``sp.hdfe_ols``:
    ``i.d:ib3.t:x``. None when a part is neither a factor nor a name."""
    out: List[str] = []
    for part in term.split(":"):
        m = _PATSY_FACTOR.match(part)
        mb = _PATSY_FACTOR_BASE.match(part)
        if m:
            out.append(f"i.{m.group(1)}")
        elif mb:
            out.append(f"ib{mb.group(2)}.{mb.group(1)}")
        elif re.fullmatch(r"[^\W\d]\w*", part):
            out.append(part)
        elif _PATSY_POWER.match(part):
            # sp.hdfe_ols writes the square of x as x:x
            mp = _PATSY_POWER.match(part)
            out.extend([mp.group(1)] * int(mp.group(2)))  # type: ignore[union-attr]
        else:
            return None
    return ":".join(out)


def _hdfe_terms(terms: List[str], command: str) -> Tuple[Optional[str], List[str]]:
    """Regressors in the grammar of ``sp.hdfe_ols``.

    The shared normalisation writes ``i.g`` as patsy's ``C(g)``, which the
    formula parser of ``sp.hdfe_ols`` does not read: its categorical marker
    is ``i.g`` (smallest level omitted, as in Stata) or ``ib<k>.g``. A
    factor inside an interaction is refused rather than emitted as a call
    that cannot run.
    """
    out: List[str] = []
    # a##b arrives as one string, "C(a) + C(b) + C(a):C(b)"; a name written
    # twice (`x i.g##c.x`) is one regressor in Stata
    flat = list(dict.fromkeys(t for joined in terms for t in joined.split(" + ")))
    present = {frozenset(t.split(":")) for t in flat}
    for term in flat:
        m = _PATSY_FACTOR.match(term)
        mb = _PATSY_FACTOR_BASE.match(term)
        pieces = term.split(":")
        # sp.hdfe_ols drops the base level of a factor inside a product.
        # That is Stata's coding only when the product without the factor
        # is in the model too (`i.g##c.x`); `i.g#c.x` alone has a slope for
        # every level of g.
        nested = all(
            frozenset(pieces[:i] + pieces[i + 1 :]) in present
            for i, piece in enumerate(pieces)
            if piece.startswith("C(")
        )
        if m:
            out.append(f"i.{m.group(1)}")
        elif mb:
            out.append(f"ib{mb.group(2)}.{mb.group(1)}")
        elif ("C(" in term or "I(" in term) and nested and _hdfe_product(term):
            out.append(_hdfe_product(term))  # type: ignore[arg-type]
        elif (
            len(pieces) == 2
            and sum(_PATSY_FACTOR.match(p) is not None for p in pieces) == 1
            and all(_PATSY_FACTOR.match(p) or _NAME.match(p) for p in pieces)
        ):
            # C(g):x without x on its own: a slope for every level of g,
            # Stata's i.g#c.x, which sp.hdfe_ols writes the same way
            fac = next(m for m in map(_PATSY_FACTOR.match, pieces) if m)
            x = next(p for p in pieces if not _PATSY_FACTOR.match(p))
            out.append(f"i.{fac.group(1)}#c.{x}")
        elif "C(" in term:
            return (
                f"{command}: the factor-variable term {term!r} (a factor "
                "inside an interaction) is not translated "
                "to sp.hdfe_ols. Create the indicator columns and list them, "
                "or absorb the factor.",
                terms,
            )
        else:
            out.append(term)
    return None, out


def _weighted_robust_feols(
    cmd: StataCommand,
    command: str,
    main: str,
    fe_list: List[str],
    endog: Optional[List[str]] = None,
    instruments: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """reghdfe / ivreghdfe with weights and a robust variance -> ``sp.feols``.

    ``sp.hdfe_ols`` offers the robust variance unweighted only. ``sp.feols``
    with ``vcov='hetero'`` and ``fixef_rm='singleton'`` drops singleton
    groups and counts the absorbed levels as reghdfe does; Stata 18
    (reghdfe 6, ivreghdfe) agrees with it for ``[pw=]``, ``[aw=] ...,
    vce(robust)``, one and two absorbed factors, with and without
    singletons (``tests/test_stata_translation_pweights.py``).
    """
    if any("c." in term for term in fe_list):
        return _emit_error(
            f"{command} with weights, a robust variance and an absorbed slope "
            f"({', '.join(t for t in fe_list if 'c.' in t)}) is not translated: "
            "sp.hdfe_ols's robust variance is unweighted and sp.feols has no "
            "slope fixed effects in this grammar.",
            command=command,
            suggestions=[],
        )
    keep = "keepsingletons" in cmd.options
    fml = _pyfixest_fml(
        main,
        fe_list,
        " + ".join(endog) if endog else None,
        " + ".join(instruments) if instruments else None,
    )
    args: Dict[str, Any] = {
        "fml": fml,
        "vcov": "hetero",
        "fixef_rm": "none" if keep else "singleton",
    }
    python = (
        f"sp.feols({fml!r}, data=df, vcov='hetero', " f"fixef_rm={args['fixef_rm']!r})"
    )
    kind = cmd.weight[0] if cmd.weight else ""
    notes = [
        f"{command} with [{kind}=] and a robust variance -> sp.feols(vcov="
        "'hetero', fixef_rm='singleton'): sp.hdfe_ols's robust variance is "
        "unweighted; sp.feols drops singletons and applies reghdfe's "
        "small-sample factor."
    ]
    return _emit("feols", args, python, notes)


def _h_reghdfe(cmd: StataCommand) -> Dict[str, Any]:
    """``reghdfe y x, absorb(id year#q) cluster(id)`` -> ``sp.hdfe_ols``.

    ``sp.hdfe_ols`` is StatsPAI's reghdfe: same singleton pruning, absorbed
    degrees of freedom, cluster small-sample factor and ``t(G - 1)``
    reference. (``sp.feols`` also drops singletons by default since 1.40.)
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("reghdfe requires an outcome variable", command="reghdfe")
    absorb = cmd.options.get("absorb") or ""
    fe_list, err = _absorb_terms(absorb)
    if err is not None:
        return _emit_error(err, command="reghdfe", suggestions=[])
    from ._stata_akm import plan_saved_effects

    save_fe, save_err = plan_saved_effects(absorb, fe_list)
    clusters = _cluster_vars(cmd)
    robust = "robust" in cmd.options or _opt_matches(cmd.options.get("vce"), "robust")
    if cmd.weight is not None and robust and not clusters:
        out = _weighted_robust_feols(
            cmd, "reghdfe", _build_formula(y, list(xs)), fe_list
        )
        if out.get("ok") and (save_fe or save_err):
            out["untranslated_options"] = list(
                out.get("untranslated_options") or []
            ) + ["absorb(name=...) / savefe"]
            out["notes"].append(
                "The saved fixed effects are not created: this weighted robust "
                "fit runs in sp.feols, whose fixef() uses fixest's "
                "normalisation, not reghdfe's."
            )
        return out
    err, xs = _hdfe_terms(list(xs), "reghdfe")
    if err is not None:
        return _emit_error(err, command="reghdfe", suggestions=[])
    main = _build_formula(y, xs)
    formula = main + (" | " + " + ".join(fe_list) if fe_list else "")
    args: Dict[str, Any] = {"formula": formula}
    if clusters:
        args["cluster"] = clusters[0] if len(clusters) == 1 else clusters
        if len(clusters) > 1 and fe_list:
            # reghdfe scales every term of the multi-way sum by
            # G_min/(G_min - 1), sp.hdfe_ols's default since 1.41; spelled
            # out so the translation does not depend on the version.
            args["cluster_df"] = "min"
    elif robust:
        args["vce"] = "robust"
    if "keepsingletons" in cmd.options:
        args["drop_singletons"] = False
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "formula")
    python = f"sp.hdfe_ols({formula!r}, data=df" + (f", {kw})" if kw else ")")
    notes: List[str] = []
    if len(clusters) > 1 and not fe_list:
        notes.append(
            "Multi-way clusters without absorb(): sp.hdfe_ols scales each "
            "term by its own G/(G - 1), reghdfe by G_min/(G_min - 1); the "
            "standard errors differ by that factor."
        )
    if not fe_list:
        notes.append(
            "reghdfe with no absorb() collapses to OLS — "
            "consider sp.regress instead."
        )
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling (Stata treats "
            "missing as +infinity in comparisons; pandas does not)."
        )
    out = _emit("hdfe_ols", args, python, notes)
    if save_err is not None:
        out["untranslated_options"] = ["absorb(name=...) / savefe"]
        out["notes"].append(save_err)
    elif save_fe:
        out["save_fe"] = dict(save_fe)
        out["notes"].append(
            "Saved fixed effects "
            + ", ".join(f"{v} <- {t}" for v, t in save_fe.items())
            + ": fit.fixef(absorb_constant=False) is reghdfe's normalisation "
            "(_cons in .attrs['constant']). reghdfe leaves them missing "
            "outside e(sample); the code maps every row whose level was "
            "estimated (sp.stata reproduces the missing rows)."
        )
    return out


def _h_areg(cmd: StataCommand) -> Dict[str, Any]:
    """``areg y x, absorb(g) vce(cluster c)`` -> ``sp.hdfe_ols`` with
    ``drop_singletons=False, absorb_dof='areg'``.

    ``areg`` counts the absorbed groups in the degrees of freedom of every
    variance estimator, clustered ones included, and keeps singleton
    groups: it is the dummy-variable regression. ``sp.hdfe_ols`` follows
    ``reghdfe`` on both points by default, and reproduces ``areg`` with
    the two options above without building the dummies (a regression with
    4,000 groups takes milliseconds instead of minutes). The combinations
    that path does not offer (a robust variance with weights, HC2 / HC3)
    go to ``sp.regress`` with ``C(g)``. Checked against Stata 18 for the
    default, ``vce(robust)``, ``vce(cluster)`` on the absorbed variable and
    on another one, each with and without weights, on data with singleton
    groups.
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("areg requires an outcome variable", command="areg")
    absorb = (cmd.options.get("absorb") or "").strip()
    m = re.fullmatch(rf"(?:i\.)?({_ABSORB_NAME})", absorb)
    if m is None:
        return _emit_error(
            f"areg absorbs exactly one categorical variable; got absorb({absorb}). "
            "Several fixed effects or interactions are reghdfe syntax.",
            command="areg",
            suggestions=[],
        )
    group = m.group(1)
    cluster = _vce_cluster(cmd)
    robust = _robust_kind(cmd)
    weighted = cmd.weight is not None
    if (
        cmd.weight is not None
        and cmd.weight[0] == "pw"
        and not cluster
        and robust == "nonrobust"
    ):
        robust = "hc1"  # pweights imply vce(robust)
    absorbing = bool(xs) and (
        cluster is not None
        or robust == "nonrobust"
        or (robust == "hc1" and not weighted)
    )
    hdfe_xs: List[str] = []
    if absorbing:
        # sp.hdfe_ols writes a factor as i.f, not C(f); a term it cannot
        # express sends the command to the dummy-variable regression
        err_terms, hdfe_xs = _hdfe_terms(list(xs), "areg")
        absorbing = err_terms is None
    notes: List[str] = []
    semantics: List[str] = []
    several = _several_clusters(cmd)
    if several and not absorbing:
        # Stata repairs a covariance matrix with a negative eigenvalue, and
        # with the dummies in the matrix the repair gives other numbers
        return _emit_error(
            f"areg: vce(cluster {' '.join(several)}) is translated only for "
            "regressors that sp.hdfe_ols can write.",
            command="areg",
            suggestions=[],
        )
    if absorbing:
        formula = f"{_build_formula(y, hdfe_xs)} | {group}"
        args: Dict[str, Any] = {
            "formula": formula,
            "drop_singletons": False,
            "absorb_dof": "areg",
        }
        if several:
            args["cluster"], args["cluster_df"] = several, "per_term"
            semantics.append(_MULTIWAY_NOTE)
        elif cluster:
            args["cluster"] = cluster
        elif robust == "hc1":
            args["vce"] = "robust"
        tool = "hdfe_ols"
        notes.append(
            f"areg absorb({group}) -> sp.hdfe_ols with drop_singletons=False "
            "and absorb_dof='areg': areg keeps singleton groups and counts "
            "every absorbed group in the degrees of freedom, clustered "
            "standard errors included (reghdfe, sp.hdfe_ols's default, does "
            "neither)."
        )
    else:
        formula = _build_formula(y, xs + [f"C({group})"])
        args = {"formula": formula}
        if robust != "nonrobust":
            args["robust"] = robust
        if cluster:
            args["cluster"] = cluster
        tool = "regress"
        notes += [
            f"areg absorb({group}) -> C({group}) dummies in sp.regress: this "
            "variance (robust with weights, HC2 / HC3) is not offered by the "
            "absorbing path of sp.hdfe_ols.",
            "The slope coefficients and their SEs equal areg's. The constant "
            "does not: areg's _cons is the intercept at the average absorbed "
            "effect, while `Intercept` here is the first group's level and the "
            f"C({group})[...] rows are contrasts with it. Do not report "
            "`Intercept` as areg's _cons.",
        ]
    code_kwargs = ", ".join(
        [f"{k}={v!r}" for k, v in args.items() if k != "formula"] + ["data=df"]
    )
    python = f"sp.{tool}({formula!r}, {code_kwargs})"
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — pre-filter df via "
            f"`df = df.query({cmd.if_cond!r})` before calling."
        )
    return _emit(tool, args, python, notes, semantics=semantics)


_SUM_STATS = {
    "n": "n",
    "count": "n",
    "mean": "mean",
    "sd": "sd",
    "min": "min",
    "max": "max",
    "sum": "sum",
    "range": "range",
    "variance": "variance",
    "var": "variance",
    "semean": "semean",
    "cv": "cv",
    "skewness": "skewness",
    "kurtosis": "kurtosis",
    "iqr": "iqr",
    "p1": "p1",
    "p5": "p5",
    "p10": "p10",
    "p25": "p25",
    "p50": "median",
    "median": "median",
    "p75": "p75",
    "p90": "p90",
    "p95": "p95",
    "p99": "p99",
}

#: What ``summarize, detail`` prints, in sp.sumstats names.
_DETAIL_STATS = [
    "n", "mean", "sd", "variance", "skewness", "kurtosis", "min", "max",
    "p1", "p5", "p10", "p25", "median", "p75", "p90", "p95", "p99",
]  # fmt: skip


def _h_summarize(cmd: StataCommand) -> Dict[str, Any]:
    """``summarize`` / ``sum2docx ... using f.docx, stats(...)`` -> ``sp.sumstats``."""
    toks = list(cmd.varlist)
    path = None
    if "using" in toks:
        i = toks.index("using")
        if i + 1 < len(toks):
            path = toks[i + 1].strip('"')
        toks = toks[:i]
    stats = ["n", "mean", "sd", "min", "max"]  # summarize's columns
    # Read only the spellings of ``detail``: walking over the tracked options
    # would count every one as read, and a misspelt option would leave no trace.
    spelt = [k for k in dict.keys(cmd.options) if k and "detail".startswith(k)]
    detail = any(k in cmd.options for k in spelt)
    if detail:
        stats = list(_DETAIL_STATS)
    spec = cmd.options.get("stats") or cmd.options.get("statistics")
    if spec:
        stats = []
        for tok in re.sub(r"\([^)]*\)", "", spec).split():
            key = _SUM_STATS.get(tok.lower())
            if key is None:
                return _emit_error(
                    f"summary statistic {tok!r} is not translated",
                    command=cmd.command,
                    suggestions=[],
                )
            stats.append(key)
    output = path or "numeric"
    args: Dict[str, Any] = {"stats": stats, "output": output}
    if any(st.startswith("p") or st in ("median", "iqr") for st in stats):
        # Stata's own rule for a percentile between two order statistics
        args["percentile_method"] = "stata"
    if toks:
        args["vars"] = toks
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    notes: List[str] = []
    if cmd.if_cond:
        notes.append(
            f"Stata `if {cmd.if_cond}` dropped — filter df first "
            f"(`df = df.query({cmd.if_cond!r})`)."
        )
    if spec and "(" in spec:
        notes.append(
            "Display formats such as mean(%9.3f) are not carried over; pass "
            "digits= for a fixed number of decimals."
        )
    semantics: List[str] = []
    if detail and not spec:
        semantics.append(
            "summarize, detail also lists the four smallest and largest "
            "values; those are not in the sp.sumstats call."
        )
    return _emit("sumstats", args, f"sp.sumstats(df, {kw})", notes, semantics=semantics)


def _h_tabstat(cmd: StataCommand) -> Dict[str, Any]:
    """``tabstat x y, statistics(mean sd p50) by(g)`` -> ``sp.sumstats``."""
    if not cmd.varlist:
        return _emit_error("tabstat requires a variable list", command="tabstat")
    spec = cmd.options.get("statistics") or "mean"
    stats: List[str] = []
    for tok in spec.split():
        low = tok.lower()
        if low == "q":  # the three quartiles
            stats += ["p25", "median", "p75"]
            continue
        key = _SUM_STATS.get(low)
        if key is None:
            return _emit_error(
                f"tabstat statistic {tok!r} is not translated",
                command="tabstat",
                suggestions=[],
            )
        stats.append(key)
    args: Dict[str, Any] = {"stats": stats, "output": "numeric"}
    if any(st.startswith("p") or st in ("median", "iqr") for st in stats):
        args["percentile_method"] = "stata"
    args["vars"] = list(cmd.varlist)
    semantics: List[str] = []
    by = cmd.options.get("by")
    if by:
        args["by"] = by.split()[0]
        # Stata heads each group with its value; without this sp.sumstats
        # calls the levels of any 0/1 variable "Control" and "Treated"
        args["by_labels"] = {}
        if "nototal" not in cmd.options:
            args["total"] = True
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit("sumstats", args, f"sp.sumstats(df, {kw})", semantics=semantics)


def _h_table(cmd: StataCommand) -> Dict[str, Any]:
    """``table g, statistic(mean x y) [statistic(sd x y) ...]`` (Stata 17
    and later) -> ``sp.sumstats(by=g)``: statistics of one list of
    variables by the levels of one row variable. ``statistic(frequency)``
    is the count. Column and layer dimensions and ``command()`` are not
    translated."""
    # a repeated option survives only once in cmd.options: read them all
    specs = re.findall(r"\bstat(?:i(?:s(?:t(?:ic?)?)?)?)?\(([^)]*)\)", cmd.raw, re.I)
    for key in list(cmd.options):
        if key and len(key) >= 4 and "statistic".startswith(key):
            cmd.options.get(key)
    rows = [v for v in cmd.varlist if v not in ("(", ")")]
    stats: List[str] = []
    variables: Optional[List[str]] = None
    bad = len(rows) != 1 or not specs
    for spec in specs:
        words = spec.split()
        low = words[0].lower() if words else ""
        if low in ("frequency", "freq", "percent") and len(words) == 1:
            # the number of rows of a group, whatever they hold: not a
            # statistic of a variable, so not one sp.sumstats computes
            bad = True
            break
        stat = _SUM_STATS.get(low)
        if stat is None or len(words) < 2:
            bad = True
            break
        if variables is not None and variables != words[1:]:
            bad = True  # each statistic of another varlist: another layout
            break
        variables = words[1:]
        stats.append(stat)
    if bad or variables is None:
        return _emit_error(
            "only `table rowvar, statistic(stat varlist) ...` is translated "
            "(one row variable, statistics of one variable list); use "
            "sp.sumstats(df, by=...) or df.groupby(...).agg(...) for other "
            "layouts.",
            command="table",
            suggestions=[],
        )
    args: Dict[str, Any] = {"stats": stats, "output": "numeric"}
    if any(st.startswith("p") or st in ("median", "iqr") for st in stats):
        args["percentile_method"] = "stata"
    args["vars"] = variables
    args["by"] = rows[0]
    # the groups are headed by their values, not "Control" / "Treated"
    args["by_labels"] = {}
    args["total"] = True
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit("sumstats", args, f"sp.sumstats(df, {kw})")


def _h_correlate(cmd: StataCommand) -> Dict[str, Any]:
    """``correlate x y z`` / ``pwcorr x y z, obs`` -> ``sp.pwcorr``.

    ``correlate`` uses one common sample (casewise deletion); ``pwcorr``
    uses every pair's own sample unless ``listwise`` is given.
    """
    command = cmd.command or "correlate"
    listwise = command == "correlate" or "listwise" in cmd.options
    args: Dict[str, Any] = {"output": "dataframe", "listwise": listwise}
    if cmd.varlist:
        args["vars"] = list(cmd.varlist)
    if command == "pwcorr":
        if "obs" in cmd.options:
            args["obs"] = True
        # sig / star() / print() only choose what is printed next to each
        # coefficient; the p-values are on the returned frame either way.
        for shown in ("sig", "star", "print"):
            cmd.options.get(shown)
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    semantics = [
        "The p-values and pairwise observation counts are on the returned "
        "DataFrame as .attrs['pvalues'] and .attrs['nobs']."
    ]
    return _emit("pwcorr", args, f"sp.pwcorr(df, {kw})", semantics=semantics)


#: Stata commands StatsPAI covers but ``from_stata`` cannot translate line by
#: line (they wrap another command or read stored estimates).
_UNTRANSLATED_GUIDANCE: Dict[str, Tuple[str, List[str]]] = {
    # 2026-10-19: commands with an sp counterpart whose options do not map
    # one to one; the guidance names the function and the arguments.
    "xtabond2": (
        "`xtabond2` maps to sp.xtabond(data, y=, x=, id=, time=, "
        "method='system' (default of xtabond2; `noleveleq` is "
        "'difference'), gmm_lags=, predetermined=, endogenous=, collapse=, "
        "orthogonal=, twostep=, robust=, iv_equation='both', h=3); its "
        "gmm() / iv() instrument lists have to be rewritten as those "
        "arguments, which a line-by-line translation cannot check.",
        ["xtabond"],
    ),
    "ivlpirf": (
        "`ivlpirf` (StataNow) maps to sp.local_projections(data, "
        "outcome=, shock=<endogenous>, instruments=[...], lags=, "
        "endog_order=, horizons=<step() - 1>, vce=); the Stata 18 used for "
        "checking has no ivlpirf, so the option mapping is unverified and "
        "the line is not translated.",
        ["local_projections"],
    ),
    "rwolf": (
        "`rwolf` (Romano-Wolf) maps to sp.romano_wolf(data, y=[...], "
        "x=<indepvar()>, controls=, cluster=, n_boot=<reps()>, seed=); it "
        "resamples, so the p-values match only in distribution.",
        ["romano_wolf"],
    ),
    "spregress": (
        "`spregress` reads an spmatrix; build the weights matrix W and call "
        "sp.sar(W, data, 'y ~ x') for dvarlag(W) (spatial lag) models.",
        ["sar"],
    ),
    "permute": (
        "`permute` wraps another estimation command; use sp.ri_test(data, y=, "
        "treat=, cluster=, n_perms=, stat=callable) with a statistic that "
        "refits the model on the permuted treatment.",
        ["ri_test"],
    ),
    "esttab": (
        "`esttab` tabulates stored estimates; pass the fitted results to "
        "sp.etable([r1, r2, ...]) (or sp.esttab).",
        ["etable", "esttab"],
    ),
    "estout": (
        "`estout` tabulates stored estimates; use sp.etable([...]).",
        ["etable"],
    ),
    "outreg2": (
        "`outreg2` tabulates stored estimates; use sp.outreg2 / sp.etable "
        "with the fitted results.",
        ["outreg2", "etable"],
    ),
    "coefplot": (
        "`coefplot` plots stored estimates; use sp.coefplot(result).",
        ["coefplot"],
    ),
    "xttest0": (
        "`xttest0` reads the random-effects fit before it: call "
        ".bp_lm_test() on the result of sp.panel(..., method='re') (the "
        "Breusch-Pagan Lagrange multiplier test for random effects; its "
        "'statistic' is xttest0's chibar2(01), its 'pvalue' is the "
        "two-sided chi2(1) one, twice the Prob > chibar2 xttest0 prints). "
        "sp.stata runs `xttest0` after `xtreg, re` in a session.",
        ["panel"],
    ),
    "ritest": (
        "`ritest` wraps another estimation command; use sp.ri_test(data, y=, "
        "treat=, strata=, cluster=, n_perms=, stat='ols', covariates=, "
        "absorb=) for the coefficient of a regression re-estimated on each "
        "re-randomization.",
        ["ri_test", "fisher_exact"],
    ),
    "honestdid": (
        "`honestdid` reads e(b) / e(V) of the last event study; pass the "
        "fitted result (or the coefficients and their covariance) to "
        "sp.honest_did_from_moments(betahat, sigma, num_pre_periods=, "
        "l_vec=, m_grid=, method='smoothness' | 'relative_magnitude').",
        ["honest_did", "honest_did_from_moments"],
    ),
    "pretrends": (
        "`pretrends` reads e(b) / e(V) of the last event study; use "
        "sp.pretrends_power / sp.pretrends_slope_for_power, which take a "
        "fitted event study or its coefficients and covariance.",
        ["pretrends_power", "pretrends_slope_for_power"],
    ),
    "fect": (
        "`fect` maps to sp.fect(data, y=, treat=, unit=, time=, "
        "method='fe' | 'ife' | 'mc', r=, vce=); its options are spelled "
        "differently enough that the call is best written directly.",
        ["fect"],
    ),
    "xthdidregress": (
        "`xthdidregress` fits one ATT per cohort and period. `ra` / `ipw` / "
        "`aipw` are sp.callaway_santanna(estimator='reg' | 'ipw' | 'dr', "
        "control_group=) followed by sp.aggte(type='simple' | 'group' | "
        "'calendar' | 'dynamic') for `estat aggregation`; `twfe` is "
        "sp.etwfe with sp.etwfe_emfx.",
        ["callaway_santanna", "aggte", "etwfe", "etwfe_emfx"],
    ),
    "hdidregress": (
        "`hdidregress` is the repeated-cross-section form of xthdidregress; "
        "use sp.callaway_santanna(panel=False) or sp.etwfe(panel=False).",
        ["callaway_santanna", "etwfe"],
    ),
    "synth_runner": (
        "`synth_runner` runs synth on the treated unit and on every donor; "
        "sp.synth(..., placebo=True) does both and reports the rank p-value "
        "of the post/pre RMSPE ratio, with the placebo gaps in model_info.",
        ["synth", "synth_time_placebo"],
    ),
    "ddml": (
        "`ddml` is a multi-line workflow (init, learners, crossfit, "
        "estimate); the whole of it is one call, sp.dml(data, y=, treat=, "
        "covariates=, model='plr' | 'irm' | 'pliv' | 'iivm', ml_g=, ml_m=, "
        "n_folds=).",
        ["dml"],
    ),
    "qddml": (
        "`qddml` is sp.dml(data, y=, treat=, covariates=, model=, ml_g=, "
        "ml_m=, n_folds=) in one call.",
        ["dml"],
    ),
    "poregress": (
        "`poregress` is partialling-out lasso with a plug-in penalty; the "
        "counterpart is sp.rlasso_effect (rigorous lasso, post-double "
        "selection or partialling out). Penalty rules differ in detail, so "
        "selected controls and the estimate can differ.",
        ["rlasso_effect", "dml"],
    ),
    "dsregress": (
        "`dsregress` is double-selection lasso; use sp.rlasso_effect("
        "method='double selection').",
        ["rlasso_effect"],
    ),
    "xporegress": (
        "`xporegress` is cross-fit partialling-out lasso; use sp.dml("
        "model='plr') with lasso learners.",
        ["dml"],
    ),
    "telasso": (
        "`telasso` is augmented IPW with lasso-selected models; use "
        "sp.dml(model='irm') or sp.aipw with the chosen learners.",
        ["dml", "aipw"],
    ),
    "tebalance": (
        "`tebalance summarize` after teffects nnmatch is the `detail` table "
        "of sp.match(method='nnmatch'); for other estimators use "
        "sp.balance_diagnostics.",
        ["match", "balance_diagnostics"],
    ),
    "teoverlap": (
        "`teoverlap` plots the propensity-score densities by arm; use "
        "sp.overlap_plot(data, treatment=, covariates=).",
        ["overlap_plot"],
    ),
    "suest": (
        "`suest` combines stored estimates; sp.suest(data, equations=["
        "'y1 ~ x + i.g | fe', 'y2 ~ x + i.g | fe'], cluster=['a', 'b']) fits "
        "the equations and returns their joint covariance, with "
        ".test_equal() / .wald() for cross-equation hypotheses (Stata's "
        "G/(G-1) factor; absorbed effects swept per equation).",
        ["suest"],
    ),
    "pdslasso": (
        "`pdslasso y d (x1-xp)` is post-double-selection rigorous lasso: "
        "sp.rlasso_effect(x=[controls], y=, d=, method='double selection', "
        "data=df, cluster=). `ivlasso` has no counterpart yet.",
        ["rlasso_effect", "rlasso_effects"],
    ),
    "rlasso": (
        "lassopack's `rlasso y x1-xp` is sp.rlasso(...) (rigorous, "
        "plug-in penalty lasso); for the effect of one regressor with "
        "selected controls use sp.rlasso_effect.",
        ["rlasso", "rlasso_effect"],
    ),
    "iebaltab": (
        "`iebaltab x1 x2, grpvar(treat)` is the balance table "
        "sp.balance_table(data, treat=, covariates=[...]); "
        "sp.balance_vs_randomization adds a randomization-based test.",
        ["balance_table", "balance_vs_randomization"],
    ),
    "randtreat": (
        "`randtreat, generate(t) strata(s)` assigns treatment; use "
        "sp.randomize(data, n_arms=, prob=, strata=, cluster=, seed=), which "
        "returns the assignment column and its balance check. Misfit "
        "handling follows its own rule, so assignments differ from Stata's "
        "draw even with the same seed.",
        ["randomize"],
    ),
    "shapley2": (
        "`shapley2, stat(r2)` after regress is sp.shapley_r2(data, y=, x=[...], "
        "groups={name: [...]}) on the same regressors (exact over all "
        "subsets). shapley2 stores each subset R-squared as a float, so "
        "the two agree to about 1e-7.",
        ["shapley_r2"],
    ),
    "kalpha": (
        "`kalpha c1 c2 c3, scale(n|o|i|r)` is sp.krippendorff_alpha(df[[c1, "
        "c2, c3]], level='nominal' | 'ordinal' | 'interval' | 'ratio', "
        "bootstrap=True, seed=) with units in rows and coders in columns.",
        ["krippendorff_alpha"],
    ),
    "kappaetc": (
        "`kappaetc` reports several agreement coefficients; Krippendorff's "
        "alpha is sp.krippendorff_alpha and Cohen's kappa for two raters is "
        "sp.cohen_kappa.",
        ["krippendorff_alpha", "cohen_kappa"],
    ),
    "swindex": (
        "`swindex y1 y2 y3, generate(idx) normby(treat) flip(y3)` is "
        "sp.summary_index(data, outcomes=[...], treat=, method='anderson', "
        "reverse=[...]); `norescale` / `fullrescale` are rescale='none' / "
        "'full'. method='klk' gives the Kling-Liebman-Katz equal-weight index.",
        ["summary_index"],
    ),
    "qqvalue": (
        "`qqvalue p, method(m)` is sp.adjust_pvalues(p, method=): bonferroni, "
        "sidak, holm and hochberg keep their names, simes is 'bh' and "
        "yekutieli is 'by'. Anderson's sharpened q-values are "
        "sp.sharpened_qvalues(p) (or method='bky').",
        ["adjust_pvalues", "sharpened_qvalues"],
    ),
    "fmm": (
        "`fmm k: regress | logit | poisson y x, lcprob(z)` is sp.fmm('y ~ x', "
        "data, k, family='gaussian' | 'logit' | 'poisson', "
        "class_covariates=['z'], vce=); estat lcprob / lcmean are "
        ".class_probs / .class_means. Classes are ordered by their mean, so "
        "the labels may be a permutation of Stata's.",
        ["fmm"],
    ),
    "ivmediate": (
        "`ivmediate y x, mediator(m) treatment(t) instrument(z) absorb(f)` is "
        "sp.iv_mediate(data, y=, treat=, mediator=, instrument=, "
        "covariates=[...], absorb=, cluster=, equations='independent'), "
        "which is ivmediate's variance of the indirect effect; "
        "equations='joint' keeps the covariance between the equations.",
        ["iv_mediate"],
    ),
    "weakivtest": (
        "`weakivtest` is sp.effective_f_test(data, endog=, instruments=, "
        "exog=, y=), which reports the effective F and the Montiel Olea-Pflueger "
        "critical values.",
        ["effective_f_test"],
    ),
    "panelview": (
        "`panelview` is sp.panel_view(data, unit=, time=, treat=, y=).",
        ["panel_view"],
    ),
    "event_plot": (
        "`event_plot` plots stored event-study estimates; call .plot() on "
        "the fitted result or sp.enhanced_event_study_plot.",
        ["enhanced_event_study_plot"],
    ),
}


_IV_BLOCK = re.compile(r"\(\s*([^()=]*?)\s*=\s*([^()]*?)\s*\)")


def _parse_iv_varlist(
    tokens: List[str], command: str
) -> Union[Tuple[str, List[str], List[str], List[str]], Dict[str, Any]]:
    """Split a Stata IV varlist into ``(y, exog, endog, instruments)``.

    Stata accepts exogenous regressors on either side of the single
    ``(endog = instruments)`` block -- ``ivregress 2sls y x1 (d = z) x2`` is
    as valid as ``y x1 x2 (d = z)`` -- and every list may hold several
    variables. Returns an ``_emit_error`` payload when the shape is wrong.
    """
    expected = "expected `y [exog...] (endog... = instruments...) [exog...]`"
    shown = " ".join(tokens)

    def bad() -> Dict[str, Any]:
        return _emit_error(
            f"could not parse {command} syntax {shown!r}; {expected}",
            command=command,
        )

    # The head arrives tokenised: the equation's "(", "=" and ")" are tokens
    # of their own, and a translated factor term (``C(g)``, ``x + z + x:z``)
    # is one token whatever it contains.
    if tokens.count("(") != 1 or tokens.count(")") != 1 or tokens.count("=") != 1:
        return bad()
    lo, eq, hi = tokens.index("("), tokens.index("="), tokens.index(")")
    if not lo < eq < hi:
        return bad()
    before, after = tokens[:lo], tokens[hi + 1 :]
    endog, instruments = tokens[lo + 1 : eq], tokens[eq + 1 : hi]
    if not before or not endog or not instruments or "," in tokens:
        return bad()
    return before[0], before[1:] + after, endog, instruments


def _h_ivreg2(cmd: StataCommand) -> Dict[str, Any]:
    """``ivreg2 y x1 (d = z1 z2), cluster(id)`` → ``sp.ivreg``.

    Also serves ``ivregress`` and the legacy ``ivreg``. ``sp.ivreg`` reports
    small-sample standard errors, which is what ``ivreg`` always does and
    what ``ivreg2`` / ``ivregress`` do under ``small``.

    ``ivreg2 ..., liml`` / ``fuller(#)`` and ``cluster(a b)`` go to
    ``sp.iv``, the last with ``psd_correct=False``: ivreg2 reports the raw
    two-way matrix. ``ivregress`` accepts ``vce(cluster a b)`` and clusters
    on ``a`` alone (Stata 18).
    """
    command = cmd.command or "ivreg2"
    if not cmd.varlist:
        return _emit_error(f"{command} requires an outcome variable", command=command)
    tokens = list(cmd.varlist)
    method: Optional[str] = None
    if cmd.command == "ivregress" and tokens:
        head = tokens[0].lower()
        if head in {"2sls", "liml", "gmm"}:
            method = head
            tokens = tokens[1:]
    parsed = _parse_iv_varlist(tokens, command)
    if isinstance(parsed, dict):
        return parsed
    y, exog, endog, instruments = parsed
    formula = f"{y} ~ "
    if exog:
        formula += " + ".join(exog) + " + "
    formula += f"({' + '.join(endog)} ~ {' + '.join(instruments)})"

    if cmd.command == "ivregress" and method == "gmm":
        return _ivregress_gmm(cmd, formula)

    # `perfect` only switches off ivregress's check that no endogenous
    # regressor is a linear combination of the instruments (experience =
    # age - education - 6 with age as an instrument); the estimator is the
    # same and sp.iv makes no such check
    if cmd.command == "ivregress":
        cmd.options.pop("perfect", None)
    clusters = _cluster_vars(cmd)
    multiway = command == "ivreg2" and len(clusters) > 1
    cluster: Any = clusters if multiway else (clusters[0] if clusters else None)
    args: Dict[str, Any] = {"formula": formula}
    if command == "ivreg2":
        if "fuller" in cmd.options:
            try:
                args["fuller_alpha"] = float(cmd.options.get("fuller") or "")
            except ValueError:
                return _emit_error(
                    "ivreg2: fuller() needs a number, as in fuller(1)",
                    command=command,
                )
            method = "fuller"
            # fuller() is LIML with an adjusted k; `liml` next to it adds nothing
            cmd.options.pop("liml", None)
        elif "liml" in cmd.options:
            method = "liml"
    if method:
        args["method"] = method
    robust = _robust_kind(cmd)
    # ``ivreg`` is small-sample by construction; the other two only with
    # ``small``. Read the option either way so it is accounted for.
    small = "small" in cmd.options or command == "ivreg"
    # Without `small`, ivregress and ivreg2 report large-sample statistics:
    # RSS / N, HC0 for `robust`, no finite-sample factor on clustered SEs,
    # z rather than t. sp.iv(small=False) reproduces all of that for 2SLS
    # and LIML; for the other estimators only the robust case has an exact
    # counterpart (HC0).
    large_sample_lost = False
    if not small:
        if method in (None, "2sls", "liml", "fuller"):
            args["small"] = False
        elif robust == "hc1" and not cluster:
            robust = "hc0"
        else:
            large_sample_lost = True
    if robust != "nonrobust":
        args["robust"] = robust
    if cluster:
        args["cluster"] = cluster
    if multiway:
        args["psd_correct"] = False
    notes: List[str] = []
    if multiway:
        notes.append(
            f"Mapped ivreg2 cluster({' '.join(clusters)}) to multiway clustering "
            "with psd_correct=False: ivreg2 reports the raw matrix, sp.iv "
            "projects it by default."
        )
    elif cluster:
        notes.append(f"Mapped Stata cluster({cluster}) to sp.ivreg cluster=.")
        if len(clusters) > 1:
            notes.append(
                f"{command} clusters on {cluster} alone: Stata 18 ignores the "
                "further names in vce(cluster ...)."
            )
    if "first" in cmd.options:
        notes.append(
            "`first` (first-stage display) not translated; the sp "
            "result already exposes first_stage_F via diagnostics."
        )
    if args.get("small") is False:
        notes.append(
            "small=False: large-sample standard errors, as Stata reports "
            "without the `small` option."
        )
    if large_sample_lost:
        notes.append(
            f"sp.ivreg standard errors follow `{command} ..., small` (N-K "
            "divisor; cluster SEs add (N-1)/(N-K)). Without `small`, Stata "
            "reports large-sample SEs, which sp.iv(small=False) reproduces "
            f"for 2SLS and LIML only; for {method} they differ by a "
            "degrees-of-freedom factor of about sqrt(N/(N-K))."
        )
    if command == "ivregress" and method in {"liml", "gmm"}:
        notes.append(
            f"Mapped official `ivregress {method}` syntax to "
            f"sp.ivreg(..., method={method!r})."
        )
    code_pairs = ["data=df"]
    for key in (
        "method",
        "fuller_alpha",
        "robust",
        "cluster",
        "psd_correct",
        "small",
    ):
        if key in args:
            code_pairs.append(f"{key}={args[key]!r}")
    # sp.iv also for ivreg2's estimators and for two-way clustering, where
    # its t(G_min - 1) is the reference distribution of ivreg2, small
    tool = (
        "iv"
        if args.get("small") is False
        or multiway
        or (command == "ivreg2" and method is not None)
        else "ivreg"
    )
    python = f"sp.{tool}({formula!r}, {', '.join(code_pairs)})"
    return _emit(tool, args, python, notes)


def _gmm_matrix_type(value: Optional[str]) -> Optional[Tuple[str, Optional[str]]]:
    """``wmatrix()`` / ``vce()`` of ``ivregress gmm`` as (type, cluster variable).

    The types are ``robust``, ``cluster clustvar``, ``unadjusted`` and
    ``hac ...`` ([R] ivregress); ``None`` is returned for anything else,
    ``hac`` included, which has no counterpart in ``sp.iv``.
    """
    words = (value or "").split()
    if not words:
        return None
    head = words[0].lower()
    if head in ("r", "robust"):
        return ("robust", None)
    if head in ("un", "unadjusted"):
        return ("unadjusted", None)
    if head in ("cl", "cluster") and len(words) == 2:
        return ("cluster", words[1])
    return None


def _ivregress_gmm(cmd: StataCommand, formula: str) -> Dict[str, Any]:
    """``ivregress gmm`` -> ``sp.iv(method='gmm')``, or ``'igmm'``.

    The weight matrix is ``wmatrix()``, else the type of ``vce()`` when
    that is a cluster, else ``robust``; the variance is ``vce()``, else
    the weight matrix's type (Stata 18, checked on the Card data). Each
    pair below is pinned against ``ivregress gmm`` in
    ``tests/reference_parity/test_iv_gmm_stata_parity.py``.
    """
    opts = cmd.options
    lost: List[str] = []
    notes = ["Mapped official `ivregress gmm` syntax to sp.iv(..., method='gmm')."]
    vce: Optional[Tuple[str, Optional[str]]] = None
    if opts.get("vce") is not None:
        vce = _gmm_matrix_type(opts.get("vce"))
        if vce is None:
            lost.append("vce")
    elif "robust" in opts:
        vce = ("robust", None)
    elif opts.get("cluster"):
        vce = ("cluster", str(opts.get("cluster")).split()[0])
    weight: Optional[Tuple[str, Optional[str]]]
    if opts.get("wmatrix") is not None:
        weight = _gmm_matrix_type(opts.get("wmatrix"))
        if weight is None:
            lost.append("wmatrix")
    elif vce is not None and vce[0] == "cluster":
        weight = vce
    else:
        weight = ("robust", None)
    if vce is None and "vce" not in lost:
        vce = weight
    small = "small" in opts

    method = "igmm" if "igmm" in opts else "gmm"
    if method == "igmm":
        notes = [
            "Mapped `ivregress gmm, igmm` to sp.iv(..., method='igmm'), iterated "
            "until no coefficient moves by 1e-10 standard errors; Stata stops "
            "at a relative change of 1e-6 (eps() / weps() tighten it)."
        ]
    args: Dict[str, Any] = {"formula": formula, "method": method}
    if weight is not None and vce is not None:
        pair = (weight[0], vce[0])
        if pair == ("robust", "robust"):
            args["wmatrix"] = "robust"
            args["robust"] = "hc1"
        elif pair == ("robust", "unadjusted"):
            args["wmatrix"] = "robust"
            args["robust"] = "hc1"
            args["gmm_vcov"] = "efficient"
        elif pair == ("cluster", "cluster") and weight[1] == vce[1]:
            args["wmatrix"] = "cluster"
            args["cluster"] = weight[1]
        elif pair == ("unadjusted", "unadjusted"):
            args["wmatrix"] = "unadjusted"
            args["gmm_vcov"] = "efficient"
        elif pair == ("unadjusted", "robust"):
            # the sandwich around the unadjusted weight matrix
            args["wmatrix"] = "unadjusted"
        elif pair in (("robust", "cluster"), ("unadjusted", "cluster")):
            # the weight matrix ignores the clusters, the variance does not
            args["wmatrix"] = weight[0]
            args["cluster"] = vce[1]
        else:
            lost.append("vce" if opts.get("vce") is not None else "wmatrix")
            notes.append(
                f"wmatrix({weight[0]}) with vce({vce[0]}) has no counterpart in "
                "sp.iv: the call below is not that estimator."
            )
    if not small:
        args["small"] = False
        notes.append(
            "small=False: large-sample standard errors, as Stata reports "
            "without the `small` option."
        )
    code_pairs = ["data=df"] + [
        f"{key}={args[key]!r}"
        for key in ("method", "wmatrix", "robust", "cluster", "gmm_vcov", "small")
        if key in args
    ]
    out = _emit("iv", args, f"sp.iv({formula!r}, {', '.join(code_pairs)})", notes)
    out["untranslated_options"] = lost
    if "vce" not in lost and "wmatrix" not in lost:
        # The variance Stata asked for is the one the call computes, also
        # where that takes no robust= / cluster= argument (wmatrix(unadjusted)).
        out["_vce_is_sp_default"] = True
    return out


def _h_ivreghdfe(cmd: StataCommand) -> Dict[str, Any]:
    """``ivreghdfe``; saved fixed effects (``absorb(name=var)`` /
    ``savefe``) of the IV fit are reported, not created: the IV path of
    ``sp.hdfe_ols`` keeps no fixed-effect state."""
    out = _h_ivreghdfe_fit(cmd)
    if out.get("ok") and any("=" in tok for tok in cmd.varlist):
        from ._stata_akm import saved_effects

        named, savefe = saved_effects(cmd.options.get("absorb") or "")
        if named or savefe:
            out["untranslated_options"] = list(
                out.get("untranslated_options") or []
            ) + ["absorb(name=...) / savefe"]
            out["notes"].append(
                "The saved fixed effects of ivreghdfe are not created: the IV "
                "fit of sp.hdfe_ols has no fixef()."
            )
    return out


def _h_ivreghdfe_fit(cmd: StataCommand) -> Dict[str, Any]:
    """``ivreghdfe y x (d = z), absorb(id year)`` -> ``sp.hdfe_ols`` IV part.

    ``sp.hdfe_ols("y ~ x | fe | d ~ z")`` absorbs with the reghdfe engine and
    reports ivreg2's statistics (KP rk LM / Wald F, Cragg-Donald F,
    Anderson-Rubin, Hansen J) in ``result.iv_diagnostics``.
    """
    if not cmd.varlist:
        return _emit_error(
            "ivreghdfe requires an outcome variable", command="ivreghdfe"
        )
    if not any("=" in tok for tok in cmd.varlist):
        # no (endog = instruments) block: ivreghdfe then runs reghdfe
        out = _h_reghdfe(cmd)
        if out.get("ok"):
            out["notes"].append(
                "ivreghdfe without an (endog = instruments) block is reghdfe."
            )
        return out
    parsed = _parse_iv_varlist(list(cmd.varlist), "ivreghdfe")
    if isinstance(parsed, dict):
        return parsed
    y, exog, endog, instruments = parsed
    absorb = cmd.options.get("absorb") or ""
    fe_list, err = _absorb_terms(absorb)
    if err is not None:
        return _emit_error(err, command="ivreghdfe", suggestions=[])
    notes = [
        "Mapped Stata ivreghdfe to sp.hdfe_ols's IV part; first-stage and "
        "weak-instrument statistics are in result.iv_diagnostics."
    ]
    clusters = _cluster_vars(cmd)
    if not fe_list:
        fml = _pyfixest_fml(
            _build_formula(y, exog), [], " + ".join(endog), " + ".join(instruments)
        )
        args: Dict[str, Any] = {"fml": fml}
        if clusters:
            args["cluster"] = clusters[0]
        notes.append("ivreghdfe without absorb() is IV without HDFE (sp.feols).")
        return _emit("feols", args, _feols_code(fml, args.get("cluster")), notes)
    if len(clusters) > 1:
        return _emit_error(
            "ivreghdfe with multi-way clustering is not translated; "
            "sp.hdfe_ols IV supports one-way clusters.",
            command="ivreghdfe",
            suggestions=[],
        )
    robust = "robust" in cmd.options or _opt_matches(cmd.options.get("vce"), "robust")
    if cmd.weight is not None and robust and not clusters:
        out = _weighted_robust_feols(
            cmd, "ivreghdfe", _build_formula(y, list(exog)), fe_list, endog, instruments
        )
        if out.get("ok"):
            out["notes"].append(
                "The first-stage and weak-instrument statistics of ivreghdfe "
                "are not part of sp.feols's result."
            )
        return out
    err, exog = _hdfe_terms(list(exog), "ivreghdfe")
    if err is not None:
        return _emit_error(err, command="ivreghdfe", suggestions=[])
    formula = (
        f"{_build_formula(y, exog)} | {' + '.join(fe_list)} | "
        f"{' + '.join(endog)} ~ {' + '.join(instruments)}"
    )
    args = {"formula": formula}
    if clusters:
        args["cluster"] = clusters[0]
    elif robust:
        args["vce"] = "robust"
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "formula")
    python = f"sp.hdfe_ols({formula!r}, data=df" + (f", {kw})" if kw else ")")
    return _emit("hdfe_ols", args, python, notes)


def _h_csdid(cmd: StataCommand) -> Dict[str, Any]:
    """``csdid y [x], ivar(id) time(t) gvar(g)`` → ``sp.callaway_santanna``.

    The two commands differ in their defaults, so csdid's are written out:
    ``base_period='varying'`` unless ``long2``, and with ``notyet`` the
    cohort cutoff ``notyet_cutoff='cohort'`` unless ``asinr``.
    """
    # csdid method() -> estimator=; the table in docs/guides/
    # callaway_santanna.md, shared with sp.callaway_santanna(method=).
    # method(ipw) is Abadie's IPW, StatsPAI's 'ipw_abadie'.
    from ...did.callaway_santanna import CSDID_METHODS as _CSDID_METHODS

    if not cmd.varlist:
        return _emit_error("csdid requires an outcome variable", command="csdid")
    opts = cmd.options
    y, xs = cmd.varlist[0], list(cmd.varlist[1:])
    i = opts.get("ivar") or opts.get("id")
    t = opts.get("tvar") or opts.get("time")
    g = opts.get("gvar") or opts.get("cohort")
    missing = [name for name, val in (("ivar", i), ("tvar", t), ("gvar", g)) if not val]
    if missing:
        return _emit_error(
            f"csdid translation needs {missing} option(s); supply them "
            "via Stata's `ivar()` / `tvar()` / `gvar()`.",
            command="csdid",
        )
    notes: List[str] = []
    lost: List[str] = []
    args: Dict[str, Any] = {"y": y, "i": i, "t": t, "g": g}
    if xs:
        args["x"] = xs
    method = (opts.get("method") or "dripw").split()[0].lower()
    if method in _CSDID_METHODS:
        args["estimator"] = _CSDID_METHODS[method]
    else:
        return _emit_error(
            f"csdid method({method}) has no sp.callaway_santanna estimator; "
            f"translated methods: {sorted(_CSDID_METHODS)}.",
            command="csdid",
        )
    bare = [name for name in _CSDID_METHODS if name in opts]
    if bare:
        # csdid's syntax ends in `*`, so a method written as a bare option
        # (as drdid takes it) is accepted and discarded: the fit is the
        # one method() or the default selects.
        notes.append(
            f"csdid takes the estimator as method(); the bare option "
            f"{', '.join(bare)} is accepted by csdid and has no effect, so "
            f"the call is method({method}), as Stata runs it."
        )
    if "long" in opts:
        lost.append("long")
        notes.append(
            "csdid `long` flips the sign of the pre-treatment cells, which "
            "sp.callaway_santanna does not mirror; translated as `long2`."
        )
    args["base_period"] = (
        "universal" if "long2" in opts or "long" in lost else "varying"
    )
    if "notyet" in opts:
        args["control_group"] = "notyettreated"
        args["notyet_cutoff"] = "asinr" if "asinr" in opts else "cohort"
    # csdid's own default is pscoretrim(1): no control is dropped for a high
    # propensity score. sp.callaway_santanna's is 0.995, R did's.
    args["pscore_trim"] = 1.0
    if opts.get("pscoretrim") is not None:
        try:
            args["pscore_trim"] = float(opts.get("pscoretrim") or "")
        except ValueError:
            lost.append("pscoretrim")
            notes.append(f"pscoretrim({opts.get('pscoretrim')}) is not a number.")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(
        "callaway_santanna", args, f"sp.callaway_santanna(data=df, {kw})", notes
    )
    out["untranslated_options"] = lost
    out["semantics"] = [
        "csdid defaults written out: base_period='varying' (short gaps) "
        "unless long2; notyet_cutoff='cohort' unless asinr; "
        "pscore_trim=1.0 (csdid drops no control for a high propensity "
        "score unless pscoretrim() says so). csdid's method(ipw) is "
        "estimator='ipw_abadie'."
    ]
    return out


def _h_didregress(cmd: StataCommand) -> Dict[str, Any]:
    """``didregress (y x) (D), group(g) time(t)`` -> ``sp.didregress``.

    ``xtdidregress`` is the same call with ``id=`` set to the panel unit of
    ``xtset``, which switches the variance to the ``xtreg, fe`` convention.
    ``aggregate(dlang | dlang, varying | standard)`` is
    ``aggregate='dlang' | 'dlang_varying' | 'standard'``; for the Donald-Lang
    fits ``dlang_df='stata'`` reproduces Stata's t degrees of freedom (the
    ``sp.didregress`` default counts the absorbed group effects). Stata
    refuses ``aggregate(dlang)`` with ``vce(cluster)`` or
    ``wildbootstrap``, and so does the translation. Other options that
    change the estimator (``wildbootstrap()``, ``nogteffects``) are not
    read, so they are reported as untranslated.
    """
    eqs = _equations(list(cmd.varlist))
    if not eqs or len(eqs) != 2 or eqs[0][1] or eqs[1][1]:
        return _emit_error(
            "didregress expects `(outcome [covariates]) (treatment)` equations.",
            command=cmd.command,
        )
    outcome_tokens, treat_tokens = eqs[0][0], eqs[1][0]
    if not outcome_tokens or len(treat_tokens) != 1:
        return _emit_error(
            "didregress needs an outcome and exactly one treatment variable "
            "(the `continuous` treatment form is not translated).",
            command=cmd.command,
        )
    group = cmd.options.get("group")
    time = cmd.options.get("time")
    missing = [name for name, val in (("group", group), ("time", time)) if not val]
    if missing:
        return _emit_error(
            f"{cmd.command} translation needs {missing} option(s); supply "
            "`group()` and `time()`.",
            command=cmd.command,
        )
    assert group is not None and time is not None
    if len(group.split()) != 1:
        return _emit_error(
            f"{cmd.command} with several group() variables (a triple "
            "difference) is not translated; see sp.ddd.",
            command=cmd.command,
        )
    args: Dict[str, Any] = {
        "y": outcome_tokens[0],
        "treat": treat_tokens[0],
        "group": group.split()[0],
        "time": time.split()[0],
    }
    covariates = outcome_tokens[1:]
    if covariates:
        args["covariates"] = covariates
    notes: List[str] = []
    if cmd.command == "xtdidregress":
        unit = cmd.options.get("i") or cmd.options.get("unit")
        args["id"] = unit.split()[0] if unit else "<panel_id>"
        cmd.options.get("t")
        if unit is None:
            notes.append(_PANEL_NOTE)
    cluster = _vce_cluster(cmd)
    lost: List[str] = []
    raw_agg = cmd.options.get("aggregate")
    if raw_agg is not None:
        words = raw_agg.replace(",", " ").lower().split()
        aggregate = {
            ("dlang",): "dlang",
            ("dlang", "varying"): "dlang_varying",
            ("standard",): "standard",
        }.get(tuple(words))
        if aggregate is None:
            lost.append("aggregate")
            notes.append(
                f"aggregate({raw_agg}) is not dlang, `dlang, varying` or "
                "standard; not carried over."
            )
        elif aggregate.startswith("dlang") and (
            cluster or "wildbootstrap" in cmd.options
        ):
            what = "vce(cluster)" if cluster else "wildbootstrap"
            return _emit_error(
                f"{cmd.command}: Stata does not allow aggregate(dlang) with "
                f"{what}; the Donald-Lang variance is the OLS variance of the "
                "cell regression.",
                command=cmd.command,
                suggestions=[],
            )
        else:
            args["aggregate"] = aggregate
            if aggregate.startswith("dlang"):
                args["dlang_df"] = "stata"
                notes.append(
                    "dlang_df='stata': Stata's t reference leaves the absorbed "
                    "group effects out of the degrees of freedom; "
                    "sp.didregress's default ('residual') counts them."
                )
    if cluster:
        args["cluster"] = cluster
    notes.append(
        "One coefficient for all treated periods. `estat ptrends` and "
        "`estat granger` are sp.estat(result, 'ptrends' | 'granger')."
    )
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("didregress", args, f"sp.didregress(data=df, {kw})", notes)
    if lost:
        out["untranslated_options"] = lost
    return out


def _numlist(text: str) -> Optional[List[int]]:
    """A Stata numlist of integers: ``0 1 2``, ``0/3``, ``-4(2)4``."""
    out: List[int] = []
    for tok in text.replace(",", " ").split():
        m = re.fullmatch(r"(-?\d+)(?:/(-?\d+)|\((\d+)\)(-?\d+))?", tok)
        if not m:
            return None
        lo = int(m.group(1))
        if m.group(2) is not None:
            hi, step = int(m.group(2)), 1
        elif m.group(4) is not None:
            hi, step = int(m.group(4)), int(m.group(3))
        else:
            hi, step = lo, 1
        if step < 1 or hi < lo:
            return None
        out.extend(range(lo, hi + 1, step))
    return out or None


def _h_did_imputation(cmd: StataCommand) -> Dict[str, Any]:
    """``did_imputation Y i t Ei`` → ``sp.did_imputation``.

    Borusyak-Jaravel-Spiess imputation estimator. The Stata command is
    positional: outcome, unit-id, time, and the cohort/first-treatment column
    (``Ei``; 0 or missing = never treated). sp.did_imputation takes these as
    ``y`` / ``group`` / ``time`` / ``first_treat`` — matching its signature so
    the payload runs.
    """
    if len(cmd.varlist) < 4:
        return _emit_error(
            "did_imputation is positional: `did_imputation Y i t Ei` (outcome, "
            "unit-id, time, first-treatment cohort).",
            command="did_imputation",
        )
    y, group, time, first_treat = cmd.varlist[:4]
    args: Dict[str, Any] = {
        "y": y,
        "group": group,
        "time": time,
        "first_treat": first_treat,
    }
    opts = cmd.options
    notes: List[str] = []
    lost: List[str] = []
    for name in ("horizons", "horizon"):
        if opts.get(name):
            values = _numlist(opts.get(name) or "")
            if values is None:
                lost.append(name)
                notes.append(f"{name}({opts.get(name)}) is not a numlist of integers.")
            else:
                args["horizon"] = values
    if opts.get("pretrends") is not None:
        try:
            args["pretrends"] = int(opts.get("pretrends") or "")
        except ValueError:
            lost.append("pretrends")
            notes.append(f"pretrends({opts.get('pretrends')}) is not an integer.")
    if "autosample" in opts:
        args["autosample"] = True
    # minn(#) suppresses horizons whose effective number of treated
    # observations (inverse Herfindahl of the weights) is below # -- 30 when
    # the option is left out, so a translation that passes nothing reports
    # horizons Stata hides. Unweighted, the effective number is the count
    # sp.did_imputation(min_n=) uses; the pre-trend coefficients are kept by
    # both. min_n only applies to an event study (horizon=).
    minn_text = (opts.get("minn") or "").strip() if "minn" in opts else "30"
    weighted = cmd.weight is not None or bool(opts.get("wtr"))
    try:
        minn = int(minn_text)
    except ValueError:
        minn = None
    if minn is None or minn < 0:
        lost.append("minn")
        notes.append(f"minn({minn_text}) is not a non-negative integer.")
    elif minn > 0 and "horizon" in args:
        if weighted:
            lost.append("minn")
            notes.append(
                f"minn({minn}) counts the effective number of treated "
                "observations, which is below their count once weights "
                "enter; sp.did_imputation(min_n=) counts them, so the "
                "threshold is not carried over."
            )
        else:
            args["min_n"] = minn
            if "minn" not in opts:
                notes.append(
                    "min_n=30 is Stata's default minn(30): horizons with "
                    "fewer than 30 treated observations are not reported. "
                    "minn(0) / min_n=0 reports them all."
                )
    if opts.get("controls"):
        args["controls"] = (opts.get("controls") or "").split()
    effects = (opts.get("fe") or "").split()
    if effects == ["."]:
        args["fe"] = []
    elif effects and all(re.fullmatch(r"\w+(#\w+)*", e) for e in effects):
        if sorted(effects) != sorted([group, time]):  # else the default
            args["fe"] = effects
    elif effects:
        lost.append("fe")
        notes.append(f"fe({opts.get('fe')}) is not translated; pass sp's fe=.")
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("did_imputation", args, f"sp.did_imputation(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


_SYNTH_PREDICTOR = re.compile(r"^([^\W\d]\w*)\((.+)\)$")


def _synth_periods(text: str) -> Optional[List[int]]:
    """Periods of a synth predictor: ``1988``, ``1980(1)1988``, ``1980&1985``."""
    out: List[int] = []
    for piece in text.replace("&", " ").split():
        values = _numlist(piece)
        if values is None:
            return None
        out.extend(values)
    return out or None


def _panel_options(cmd: StataCommand) -> Tuple[Optional[str], Optional[str]]:
    """Unit and time columns from ``i()`` / ``t()``, which ``sp.stata``
    appends from an earlier ``xtset`` / ``tsset``."""
    opts = cmd.options
    unit = opts.get("i") or opts.get("unit")
    time = opts.get("t") or opts.get("time")
    return (unit.split()[0] if unit else None, time.split()[0] if time else None)


_PANEL_NOTE = (
    "The panel variables come from `tsset` / `xtset` on another line. "
    "Replace <panel_id> and <panel_time> with the unit and time columns "
    "(sp.stata does when the snippet declares them)."
)


def _h_synth(cmd: StataCommand) -> Dict[str, Any]:
    """``synth y x1 x2 y(1988) y(1975(1)1980), trunit() trperiod()`` ->
    ``sp.synth(method='classic')``.

    A plain predictor is averaged over ``xperiod()`` (the whole
    pre-treatment period when the option is absent); ``var(periods)``
    is averaged over those periods. Without ``nested`` Stata takes the
    predictor weights from a regression, which is ``v_method='regression'``.
    """
    if not cmd.varlist:
        return _emit_error("synth requires an outcome variable", command="synth")
    opts = cmd.options
    outcome = cmd.varlist[0]
    trunit = opts.get("trunit")
    trperiod = opts.get("trperiod")
    if not (trunit and trperiod):
        return _emit_error(
            "synth needs `trunit(<id>)` and `trperiod(<year>)`.", command="synth"
        )
    unit, time = _panel_options(cmd)
    notes: List[str] = []
    lost: List[str] = []

    xperiod: Optional[List[int]] = None
    if opts.get("xperiod") is not None:
        xperiod = _synth_periods(opts.get("xperiod") or "")
        if xperiod is None:
            lost.append("xperiod")
    covariates: List[str] = []
    special: List[Tuple[str, Any, str]] = []
    for tok in cmd.varlist[1:]:
        m = _SYNTH_PREDICTOR.match(tok)
        if m:
            periods = _synth_periods(m.group(2))
            if periods is None:
                return _emit_error(
                    f"synth: cannot read the periods of predictor {tok!r}.",
                    command="synth",
                    suggestions=[],
                )
            special.append(
                (m.group(1), periods[0] if len(periods) == 1 else periods, "mean")
            )
        elif xperiod is not None:
            special.append((tok, xperiod, "mean"))
        else:
            covariates.append(tok)

    args: Dict[str, Any] = {
        "outcome": outcome,
        "unit": unit or "<panel_id>",
        "time": time or "<panel_time>",
        "treated_unit": _coerce_scalar(trunit),
        "treatment_time": _coerce_scalar(trperiod),
        "method": "classic",
        # Stata's synth fits the treated unit only; the in-space placebo
        # runs are a separate step there (synth_runner, synth2)
        "placebo": False,
    }
    if covariates:
        args["covariates"] = covariates
    if special:
        args["special_predictors"] = special
    if covariates or special:
        if "nested" in opts:
            args["v_method"] = "nested"
            if "allopt" in opts:
                notes.append(
                    "allopt: sp.synth restarts the nested search from several "
                    "starting values by default."
                )
        else:
            args["v_method"] = "regression"
    else:
        "nested" in opts  # nothing to weight without predictors
    for name in ("mspeperiod", "resultsperiod", "counit", "customV"):
        if opts.get(name) is not None:
            lost.append(name)
    if unit is None or time is None:
        notes.append(_PANEL_NOTE)
    notes.append(
        "Stata stores the donor weights rounded to three decimals and builds "
        "e(Y_synthetic) from the rounded weights; sp.synth uses the exact ones."
    )
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("synth", args, f"sp.synth(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


_SDID_VCE = {"placebo", "bootstrap", "jackknife", "noinference"}


def _h_sdid(cmd: StataCommand) -> Dict[str, Any]:
    """``sdid y unit time treat, vce(placebo) reps() seed() method()`` ->
    ``sp.sdid``."""
    if len(cmd.varlist) < 4:
        return _emit_error(
            "sdid is positional: `sdid Y unit time treatment, vce(...)`.",
            command="sdid",
        )
    y, unit, time, treat = cmd.varlist[:4]
    opts = cmd.options
    args: Dict[str, Any] = {"outcome": y, "unit": unit, "time": time, "treat": treat}
    lost: List[str] = []
    notes: List[str] = []
    vce = (opts.get("vce") or "").split()
    if vce:
        if vce[0].lower() in _SDID_VCE:
            args["se_method"] = vce[0].lower()
        else:
            lost.append("vce")
    method = (opts.get("method") or "").split()
    if method:
        if method[0].lower() in {"sdid", "did", "sc"}:
            args["method"] = method[0].lower()
        else:
            lost.append("method")
    for name, key in (("reps", "n_reps"), ("seed", "seed")):
        if opts.get(name) is not None:
            try:
                args[key] = int(opts.get(name) or "")
            except ValueError:
                lost.append(name)
    if opts.get("covariates"):
        spec = (opts.get("covariates") or "").replace(",", " , ").split()
        names = spec[: spec.index(",")] if "," in spec else spec
        how = spec[spec.index(",") + 1 :] if "," in spec else []
        if [h.lower() for h in how] == ["projected"]:
            args["covariates"] = names
            args["covariate_method"] = "projected"
        elif args.get("se_method") == "noinference":
            # sdid z-scores the covariates unless told not to
            args["covariates"] = names
            args["covariate_method"] = (
                "optimized" if "unstandardized" in opts else "optimized_standardized"
            )
        else:
            lost.append("covariates")
            notes.append(
                "covariates() without `projected` is Stata's `optimized` "
                "method. sp.sdid(covariate_method='optimized_standardized', "
                "se_method='noinference') gives its point estimate; the "
                "resampling standard errors are not implemented for it. "
                "`covariates(x, projected)` translates with them."
            )
    if "seed" in args:
        notes.append(
            "The seed fixes the placebo / bootstrap draws within StatsPAI; the "
            "draws are not Stata's, so the standard error agrees up to "
            "resampling noise."
        )
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("sdid", args, f"sp.sdid(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


def _h_mediate(cmd: StataCommand) -> Dict[str, Any]:
    """``mediate (y x) (m x [, logit]) (treat)`` -> ``sp.mediate`` with the
    potential-outcome estimator (``inference='robust'``)."""
    eqs = _equations(list(cmd.varlist))
    if not eqs or len(eqs) != 3 or not all(eq[0] for eq in eqs):
        return _emit_error(
            "mediate expects `(outcome x) (mediator x) (treatment)` equations.",
            command="mediate",
        )
    (out_vars, out_opts), (med_vars, med_opts), (treat_vars, treat_opts) = eqs
    if out_opts and [o.lower() for o in out_opts] != ["linear"]:
        return _emit_error(
            f"mediate: the outcome model {' '.join(out_opts)!r} is not "
            "translated; sp.mediate(inference='robust') has a linear outcome "
            "model.",
            command="mediate",
            suggestions=[],
        )
    link = [o.lower() for o in med_opts] or ["linear"]
    if len(link) != 1 or link[0] not in {"linear", "logit", "probit"}:
        return _emit_error(
            f"mediate: the mediator model {' '.join(med_opts)!r} is not "
            "translated (linear, logit and probit are).",
            command="mediate",
            suggestions=[],
        )
    if len(treat_vars) != 1 or treat_opts:
        return _emit_error(
            "mediate: only a binary treatment without options is translated.",
            command="mediate",
            suggestions=[],
        )
    if out_vars[1:] != med_vars[1:]:
        return _emit_error(
            "mediate with different covariates in the outcome and mediator "
            "equations is not translated: sp.mediate takes one covariate list.",
            command="mediate",
            suggestions=[],
        )
    covariates = out_vars[1:]
    bad = [c for c in covariates if not re.fullmatch(r"(?:C\()?[^\W\d]\w*\)?", c)]
    if bad:
        return _emit_error(
            f"mediate: covariate term(s) {bad} are not translated; create "
            "them as columns first.",
            command="mediate",
            suggestions=[],
        )
    opts = cmd.options
    args: Dict[str, Any] = {
        "y": out_vars[0],
        "treat": treat_vars[0],
        "mediator": med_vars[0],
        "covariates": covariates,
        "inference": "robust",
        "interaction": "nointeraction" not in opts,
        "mediator_model": link[0],
    }
    lost: List[str] = []
    vce = (opts.get("vce") or "").split()
    if vce and vce[0].lower() != "robust":
        lost.append("vce")
    for shown in ("all", "nie", "nde", "pnie", "tnde", "te", "pomeans", "aequations"):
        shown in opts  # which effects are printed; sp.mediate reports all
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    notes = [
        "Estimates agree with Stata to 1e-9. Effect standard errors agree to "
        "about 1e-4: Stata's variance uses numerical derivatives, sp.mediate "
        "the exact sandwich."
    ]
    out = _emit("mediate", args, f"sp.mediate(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


def _h_bacondecomp(cmd: StataCommand) -> Dict[str, Any]:
    """``bacondecomp y treat, ddetail`` -> ``sp.bacon_decomposition``."""
    if len(cmd.varlist) < 2:
        return _emit_error(
            "bacondecomp needs an outcome and a treatment indicator.",
            command="bacondecomp",
        )
    if len(cmd.varlist) > 2:
        return _emit_error(
            "bacondecomp with control variables is not translated: "
            "sp.bacon_decomposition decomposes the two-way fixed effects "
            "coefficient without controls.",
            command="bacondecomp",
            suggestions=[],
        )
    y, treat = cmd.varlist[:2]
    unit, time = _panel_options(cmd)
    args: Dict[str, Any] = {
        "y": y,
        "treat": treat,
        "time": time or "<panel_time>",
        "id": unit or "<panel_id>",
    }
    notes: List[str] = []
    if unit is None or time is None:
        notes.append(_PANEL_NOTE)
    notes.append(
        "With no never-treated group, bacondecomp's table uses the last "
        "cohort as if it were never treated and need not add up to the "
        "two-way fixed effects coefficient; sp.bacon_decomposition lists "
        "every 2x2 comparison and its weighted sum is that coefficient."
    )
    for shown in ("ddetail", "nograph", "stub", "robust", "gropt"):
        cmd.options.get(shown)
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit(
        "bacon_decomposition", args, f"sp.bacon_decomposition(data=df, {kw})", notes
    )


_RD_KERNELS = {"tri": "triangular", "uni": "uniform", "epa": "epanechnikov"}


def _rd_numbers(raw: Optional[str]) -> Any:
    """``h(5)`` -> 5.0; ``h(5 8)`` -> (5.0, 8.0); anything else -> None."""
    try:
        vals = [float(v) for v in (raw or "").split()]
    except ValueError:
        return None
    if len(vals) == 1:
        return vals[0]
    return tuple(vals) if len(vals) == 2 else None


def _rd_vce(text: str) -> Optional[Dict[str, Any]]:
    """``vce()`` of rdrobust / rdbwselect as ``sp`` arguments, or None.

    ``nncluster v [#]`` gives the numbers of ``cluster v`` in the current
    Stata command, whatever the number of neighbours.
    """
    words = text.split()
    kind = words[0].lower()
    if kind == "cluster" and len(words) == 2:
        return {"cluster": words[1]}
    if kind == "nncluster" and (
        len(words) == 2 or (len(words) == 3 and words[2].isdigit())
    ):
        return {"cluster": words[1]}
    if kind in {"hc0", "hc1", "hc2", "hc3"} and len(words) == 1:
        return {"vce": kind}
    if kind == "nn" and words[1:] in ([], ["3"]):
        return {"vce": "nn"}
    if kind == "nn" and len(words) == 2 and words[1].isdigit() and int(words[1]):
        return {"vce": "nn", "nnmatch": int(words[1])}
    return None


def _h_rdrobust(cmd: StataCommand) -> Dict[str, Any]:
    """``rdrobust y x, c(0) h(5) vce(cluster id)`` → ``sp.rdrobust``.

    The options keep their Stata names in ``sp.rdrobust``; ``vce(cluster
    v)`` becomes ``cluster=``, ``level(#)`` becomes ``alpha=``. An option
    value that cannot be carried over is reported in ``notes``.
    """
    if len(cmd.varlist) < 2:
        return _emit_error(
            "rdrobust requires y + running variable: `rdrobust y x, c(<v>)`",
            command="rdrobust",
        )
    y, x = cmd.varlist[0], cmd.varlist[1]
    opts = cmd.options
    notes: List[str] = []

    def text(name: str) -> str:
        return opts.get(name) or ""

    lost: List[str] = []

    def skipped(name: str) -> None:
        lost.append(name)
        notes.append(
            f"{name}({opts.get(name)}) is not translated; sp.rdrobust keeps "
            "its default."
        )

    c_raw = opts.get("c", "0")
    try:
        c = float(c_raw) if c_raw is not None else 0.0
    except (TypeError, ValueError):
        return _emit_error(f"rdrobust c({c_raw}) is not a number", command="rdrobust")
    args: Dict[str, Any] = {"y": y, "x": x, "c": c}
    if opts.get("fuzzy"):
        fz = text("fuzzy").split()
        args["fuzzy"] = fz[0]
        if len(fz) > 1:
            notes.append(f"fuzzy(... {' '.join(fz[1:])}) suboption is not translated.")
    for name in ("deriv", "p", "q"):
        if opts.get(name) is not None:
            try:
                args[name] = int(text(name))
            except ValueError:
                skipped(name)
    if opts.get("kernel"):
        kernel = _RD_KERNELS.get(text("kernel").split()[0].lower()[:3])
        if kernel:
            args["kernel"] = kernel
        else:
            skipped("kernel")
    if opts.get("bwselect"):
        args["bwselect"] = text("bwselect").split()[0].lower()
    for name in ("h", "b"):
        if opts.get(name) is not None:
            val = _rd_numbers(opts[name])
            if val is None:
                skipped(name)
            else:
                args[name] = val
    if opts.get("rho") is not None:
        val = _rd_numbers(opts["rho"])
        if isinstance(val, float):
            args["rho"] = val
        else:
            skipped("rho")
    if "h" in args and (
        args.get("b", args["h"]) != args["h"] or args.get("rho", 1.0) != 1.0
    ):
        notes.append(
            "b differs from h: sp.rdrobust's bias-corrected row is then not "
            "exactly Stata's (see the rho note in sp.rdrobust)."
        )
    if opts.get("covs"):
        args["covs"] = text("covs").split()
    vce = _rd_vce(text("vce")) if opts.get("vce") else {}
    if vce is None:
        skipped("vce")
    else:
        args.update(vce)
    if opts.get("masspoints"):
        mp = text("masspoints").split()[0].lower()
        if mp in {"adjust", "check", "off"}:
            args["masspoints"] = mp
        else:
            skipped("masspoints")
    if opts.get("weights"):
        args["weights"] = text("weights").split()[0]
    for name in ("scalepar", "scaleregul"):
        if opts.get(name) is not None:
            try:
                args[name] = float(text(name))
            except ValueError:
                skipped(name)
    if opts.get("level") is not None:
        try:
            args["alpha"] = round(1 - float(text("level")) / 100, 10)
        except ValueError:
            skipped("level")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items() if k not in ("y", "x", "c"))
    python = f"sp.rdrobust(data=df, y={y!r}, x={x!r}, c={c}" + (
        f", {kw})" if kw else ")"
    )
    out = _emit("rdrobust", args, python, notes)
    out["untranslated_options"] = lost
    if vce:
        out["_vce_is_sp_default"] = True
    return out


def _h_rdbwselect(cmd: StataCommand) -> Dict[str, Any]:
    """``rdbwselect y x, c(0) bwselect(cerrd) vce(cluster id)`` -> ``sp.rdbwselect``.

    Options keep their Stata names; ``vce(cluster v)`` becomes ``cluster=``
    and ``all`` becomes ``all=True``. ``vce(nn 3)``, the default of both, is
    left out; ``weights()`` is reported as not carried over.
    """
    if len(cmd.varlist) < 2:
        return _emit_error(
            "rdbwselect requires y + running variable: `rdbwselect y x, c(<v>)`",
            command="rdbwselect",
        )
    y, x = cmd.varlist[0], cmd.varlist[1]
    opts = cmd.options
    notes: List[str] = []
    lost: List[str] = []

    def text(name: str) -> str:
        return opts.get(name) or ""

    def skipped(name: str) -> None:
        lost.append(name)
        notes.append(
            f"{name}({opts.get(name)}) is not translated; sp.rdbwselect keeps "
            "its default."
        )

    c_raw = opts.get("c", "0")
    try:
        c = float(c_raw) if c_raw is not None else 0.0
    except (TypeError, ValueError):
        return _emit_error(
            f"rdbwselect c({c_raw}) is not a number", command="rdbwselect"
        )
    args: Dict[str, Any] = {"y": y, "x": x, "c": c}
    if opts.get("fuzzy"):
        fz = text("fuzzy").split()
        args["fuzzy"] = fz[0]
        if len(fz) > 1:
            notes.append(f"fuzzy(... {' '.join(fz[1:])}) suboption is not translated.")
    for name in ("deriv", "p", "q"):
        if opts.get(name) is not None:
            try:
                args[name] = int(text(name))
            except ValueError:
                skipped(name)
    if opts.get("kernel"):
        kernel = _RD_KERNELS.get(text("kernel").split()[0].lower()[:3])
        if kernel:
            args["kernel"] = kernel
        else:
            skipped("kernel")
    if opts.get("bwselect"):
        args["bwselect"] = text("bwselect").split()[0].lower()
    if opts.get("covs"):
        args["covs"] = text("covs").split()
    vce = _rd_vce(text("vce")) if opts.get("vce") else {}
    if vce is None:
        skipped("vce")
    elif vce != {"vce": "nn"}:  # sp.rdbwselect's variance estimator
        args.update(vce)
    if "all" in opts:
        args["all"] = True
    if opts.get("masspoints"):
        mp = text("masspoints").split()[0].lower()
        if mp in {"adjust", "check", "off"}:
            args["masspoints"] = mp
        else:
            skipped("masspoints")
    if opts.get("weights") is not None:
        skipped("weights")
    if opts.get("scaleregul") is not None:
        try:
            args["scaleregul"] = float(text("scaleregul"))
        except ValueError:
            skipped("scaleregul")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items() if k not in ("y", "x", "c"))
    python = f"sp.rdbwselect(data=df, y={y!r}, x={x!r}, c={c}" + (
        f", {kw})" if kw else ")"
    )
    out = _emit("rdbwselect", args, python, notes)
    out["untranslated_options"] = lost
    if vce:
        out["_vce_is_sp_default"] = True
    return out


# ---------------------------------------------------------------------------
# Tier-2 handlers — observational + RD ancillary + diagnostics
# ---------------------------------------------------------------------------


def _h_probit(cmd: StataCommand) -> Dict[str, Any]:
    return _h_glm_like(cmd, sp_fn="probit", display_name="probit")


def _h_logit(cmd: StataCommand) -> Dict[str, Any]:
    return _h_glm_like(cmd, sp_fn="logit", display_name="logit")


def _h_poisson(cmd: StataCommand) -> Dict[str, Any]:
    return _h_glm_like(cmd, sp_fn="poisson", display_name="poisson")


def _h_nbreg(cmd: StataCommand) -> Dict[str, Any]:
    return _h_glm_like(cmd, sp_fn="nbreg", display_name="nbreg")


def _h_xtnbreg(cmd: StataCommand) -> Dict[str, Any]:
    """``xtnbreg y x, fe i(id)`` → ``sp.xtnbreg``.

    Stata's ``xtset`` declaration is not visible from one command line, so
    the translator accepts explicit ``i(id)`` / ``id(id)`` and otherwise
    emits a placeholder plus a note.
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("xtnbreg requires an outcome variable", command="xtnbreg")

    panel_id = cmd.options.get("i") or cmd.options.get("id") or "<panel_id>"
    model = "fe" if "fe" in cmd.options else "re" if "re" in cmd.options else "re"
    formula = _build_formula(y, xs)
    cluster = _vce_cluster(cmd)

    args: Dict[str, Any] = {
        "formula": formula,
        "entity": panel_id if panel_id != "<panel_id>" else None,
        "model": model,
    }
    if cluster:
        args["cluster"] = cluster
    if "irr" in cmd.options or "eform" in cmd.options:
        args["irr"] = True
    offset_opt = cmd.options.get("offset")
    if offset_opt:
        args["offset"] = offset_opt.split()[0]
    exposure_opt = cmd.options.get("exposure")
    if exposure_opt:
        args["exposure"] = exposure_opt.split()[0]

    notes: List[str] = []
    if panel_id == "<panel_id>":
        notes.append(
            "Couldn't recover the panel-id from this command alone "
            "(Stata's `xtset id` lives in another line). Replace "
            "<panel_id> with the actual unit id column."
        )
    if model == "fe":
        notes.append(
            "StatsPAI fits fixed-effects xtnbreg as an unconditional "
            "NB model with explicit panel dummies; this preserves "
            "the count likelihood and avoids routing through OLS."
        )
    else:
        notes.append(
            "No `fe` option detected; StatsPAI maps xtnbreg to a "
            "random-intercept NB-2 GLMM (`sp.menbreg`) via "
            "`sp.xtnbreg(model='re')`."
        )

    code_pairs = [
        "data=df",
        f"entity={panel_id!r}",
        f"model={model!r}",
    ]
    if cluster:
        code_pairs.append(f"cluster={cluster!r}")
    if args.get("irr"):
        code_pairs.append("irr=True")
    if "offset" in args:
        code_pairs.append(f"offset={args['offset']!r}")
    if "exposure" in args:
        code_pairs.append(f"exposure={args['exposure']!r}")
    python = f"sp.xtnbreg({formula!r}, {', '.join(code_pairs)})"
    return _emit("xtnbreg", args, python, notes)


def _h_glm_like(cmd: StataCommand, *, sp_fn: str, display_name: str) -> Dict[str, Any]:
    """Common scaffold for probit / logit / poisson / nbreg."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error(
            f"{display_name} requires an outcome variable", command=display_name
        )
    formula = _build_formula(y, xs)
    cluster = _vce_cluster(cmd)
    robust = _robust_kind(cmd)
    if robust == "hc1":
        # Stata's vce(robust) for a maximum-likelihood command carries
        # N/(N-1), which is sp's robust='robust'; HC1's N/(N-K) is regress's.
        robust = "robust"
    args: Dict[str, Any] = {"formula": formula}
    if robust != "nonrobust":
        args["robust"] = robust
    if cluster:
        args["cluster"] = cluster
    # python_code and arguments must describe the SAME call (round-trip
    # contract). Build code_pairs from the same args we just populated so
    # copy-paste and dispatch can never diverge.
    code_pairs = ["data=df"]
    if "cluster" in args:
        code_pairs.append(f"cluster={cluster!r}")
    if "robust" in args:
        code_pairs.append(f"robust={robust!r}")
    for opt in ("exposure", "offset"):
        val = cmd.options.get(opt)
        if val and sp_fn in ("poisson", "nbreg"):
            args[opt] = val.split()[0]
            code_pairs.append(f"{opt}={args[opt]!r}")
        elif val:
            return _emit_error(
                f"{display_name}: option {opt}() is not carried over by "
                f"sp.{sp_fn}.",
                command=display_name,
                suggestions=[],
            )
    python = f"sp.{sp_fn}({formula!r}, " + ", ".join(code_pairs) + ")"
    return _emit(sp_fn, args, python)


def _h_tobit(cmd: StataCommand) -> Dict[str, Any]:
    """``tobit y x, ll(0) ul(100)`` → ``sp.tobit(y=..., x=[...], ll=, ul=)``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("tobit requires an outcome variable", command="tobit")
    # sp.tobit takes y / x / ll / ul explicitly — not a formula (matching its
    # signature is what makes the payload runnable).
    args: Dict[str, Any] = {"y": y, "x": list(xs)}
    # Stata censors only on the sides that are written; sp.tobit defaults
    # to ll=0, so both limits are always written out.
    for limit in ("ll", "ul"):
        if limit not in cmd.options:
            args[limit] = None
            continue
        raw = cmd.options.get(limit)
        if raw is not None and raw.strip() == ".":
            args[limit] = None  # Stata's missing value: no limit on this side
            continue
        try:
            args[limit] = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return _emit_error(
                f"tobit: {limit}"
                + (
                    " without a value censors at the smallest (largest) "
                    "observed outcome, which one translated line cannot see"
                    if raw is None
                    else f"({raw}) is not a number; a limit that varies by "
                    "observation is not translated"
                )
                + f"; write {limit}(#)",
                command="tobit",
                suggestions=[],
            )
    code_pairs = ["data=df", f"y={y!r}", f"x={list(xs)!r}"]
    code_pairs += [f"{limit}={args[limit]!r}" for limit in ("ll", "ul")]
    # sp.tobit's vce='robust' / cluster= carry Stata's ML factors
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
        code_pairs.append(f"cluster={cluster!r}")
    elif _robust_kind(cmd) == "hc1":
        args["vce"] = "robust"
        code_pairs.append("vce='robust'")
    python = f"sp.tobit({', '.join(code_pairs)})"
    return _emit("tobit", args, python)


def _h_ivprobit(cmd: StataCommand) -> Dict[str, Any]:
    """``ivprobit y x (d = z)`` / ``ivtobit y x (d = z), ll(0)``.

    Maximum likelihood unless ``twostep`` is given, as in Stata. ``ivtobit``
    censors only on the sides named by ``ll()`` / ``ul()``, whereas
    ``sp.ivtobit`` defaults to ``ll=0``, so both limits are always written out.
    """
    command = cmd.command or "ivprobit"
    if not cmd.varlist:
        return _emit_error(f"{command} requires an outcome variable", command=command)
    parsed = _parse_iv_varlist(list(cmd.varlist), command)
    if isinstance(parsed, dict):
        return parsed
    y, exog, endog, instruments = parsed
    args: Dict[str, Any] = {
        "y": y,
        "x": list(exog),
        "endog": list(endog),
        "instruments": list(instruments),
    }
    lost: List[str] = []
    notes: List[str] = []
    if command == "ivtobit":
        for name in ("ll", "ul"):
            args[name] = None
            if name not in cmd.options:
                continue
            raw = cmd.options.get(name)
            try:
                args[name] = float(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                lost.append(name)
                notes.append(
                    f"`{name}` without a number censors at the sample "
                    f"{'minimum' if name == 'll' else 'maximum'} of {y}; pass "
                    f"that value as {name}= to sp.ivtobit."
                )
    cmd.options.get("mle")  # the default, spelled out
    if "twostep" in cmd.options:
        args["method"] = "twostep"
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
    elif _robust_kind(cmd) == "hc1":
        args["vce"] = "robust"
    code = ", ".join(["data=df"] + [f"{k}={v!r}" for k, v in args.items()])
    out = _emit(command, args, f"sp.{command}({code})", notes)
    if lost:
        out["untranslated_options"] = lost
    return out


def _h_ivpoisson(cmd: StataCommand) -> Dict[str, Any]:
    """``ivpoisson gmm y x (d = z), multiplicative`` → ``sp.ivpoisson``.

    Only the GMM estimator has a counterpart; ``ivpoisson cfunction`` is a
    different estimator and is refused rather than mapped to it.
    """
    tokens = list(cmd.varlist)
    estimator = tokens[0].lower() if tokens else ""
    if estimator not in ("gmm", "cfunction", "cfunc"):
        return _emit_error(
            "ivpoisson needs its estimator first: `ivpoisson gmm ...`",
            command="ivpoisson",
        )
    if estimator != "gmm":
        return _emit_error(
            "`ivpoisson cfunction` (control function) has no sp counterpart; "
            "sp.ivpoisson is the GMM estimator (`ivpoisson gmm`).",
            command="ivpoisson",
        )
    parsed = _parse_iv_varlist(tokens[1:], "ivpoisson")
    if isinstance(parsed, dict):
        return parsed
    y, exog, endog, instruments = parsed
    args: Dict[str, Any] = {
        "y": y,
        "x": list(exog),
        "endog": list(endog),
        "instruments": list(instruments),
    }
    cmd.options.get("additive")  # the default, spelled out
    if "multiplicative" in cmd.options:
        args["errors"] = "multiplicative"
    cmd.options.get("twostep")
    for flag in ("onestep", "igmm"):
        if flag in cmd.options:
            args["method"] = flag
    notes: List[str] = []
    lost: List[str] = []
    cluster = _vce_cluster(cmd)
    vce_raw = (cmd.options.get("vce") or "").strip().lower()
    known = vce_raw in ("", "r", "robust") or vce_raw.startswith("unadj")
    if not cluster and not known:
        lost.append("vce")
        notes.append(
            f"vce({vce_raw}) has no sp.ivpoisson counterpart; the call below "
            "reports robust standard errors."
        )
    wmat = cmd.options.get("wmatrix")
    wmat_raw = (wmat or "").strip().lower()
    if cluster:
        args["cluster"] = cluster
    elif vce_raw.startswith("unadj"):
        args["vce"] = "unadjusted"
    # wmatrix() follows vce() unless given, in Stata and in sp.ivpoisson.
    want_w = "cluster" if cluster else ("unadjusted" if "vce" in args else "robust")
    got_w = (
        want_w
        if wmat is None
        else (
            "cluster"
            if wmat_raw.startswith("cl")
            else "unadjusted" if wmat_raw.startswith("unadj") else "robust"
        )
    )
    if got_w != want_w:
        if got_w == "cluster":
            w_cluster = wmat_raw.split()[-1] if len(wmat_raw.split()) > 1 else ""
            if cluster and w_cluster and w_cluster != cluster.lower():
                lost.append("wmatrix")
                notes.append(
                    "wmatrix() and vce() cluster on different variables; "
                    "sp.ivpoisson takes one cluster variable."
                )
            elif not cluster:
                lost.append("wmatrix")
                notes.append(
                    "wmatrix(cluster ...) without vce(cluster ...) is not "
                    "carried: sp.ivpoisson takes the cluster variable from "
                    "cluster=."
                )
            else:
                args["wmatrix"] = got_w
        else:
            args["wmatrix"] = got_w
    code = ", ".join(["data=df"] + [f"{k}={v!r}" for k, v in args.items()])
    out = _emit("ivpoisson", args, f"sp.ivpoisson({code})", notes)
    if lost:
        out["untranslated_options"] = lost
    return out


def _h_etpoisson(cmd: StataCommand) -> Dict[str, Any]:
    """``etpoisson y x, treat(d = z)`` → ``sp.etpoisson``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error(
            "etpoisson requires an outcome variable", command="etpoisson"
        )
    treat = cmd.options.get("treat")
    import re

    m = re.match(r"^\s*(\S+)\s*=\s*(.+)$", treat or "")
    if not m:
        return _emit_error(
            "etpoisson needs `treat(treatvar = covariates)`", command="etpoisson"
        )
    args: Dict[str, Any] = {
        "y": y,
        "x": list(xs),
        "treat": m.group(1),
        "z": [v for v in m.group(2).split() if v],
    }
    notes: List[str] = []
    lost: List[str] = []
    if "intpoints" in cmd.options:
        raw = cmd.options.get("intpoints")
        try:
            args["intpoints"] = int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            lost.append("intpoints")
            notes.append(f"intpoints({raw}) is not a number; the default (24) is used.")
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
    elif _robust_kind(cmd) == "hc1":
        args["vce"] = "robust"
    code = ", ".join(["data=df"] + [f"{k}={v!r}" for k, v in args.items()])
    out = _emit("etpoisson", args, f"sp.etpoisson({code})", notes)
    if lost:
        out["untranslated_options"] = lost
    return out


_STREG_DISTS = {
    "weibull": "weibull",
    "w": "weibull",
    "exponential": "exponential",
    "e": "exponential",
    "exp": "exponential",
    "lognormal": "lognormal",
    "lnormal": "lognormal",
    "ln": "lognormal",
    "loglogistic": "loglogistic",
    "llogistic": "loglogistic",
    "ll": "loglogistic",
    "gompertz": "gompertz",
    "gom": "gompertz",
    "ggamma": "ggamma",
    "gg": "ggamma",
}


def _h_streg(cmd: StataCommand) -> Dict[str, Any]:
    """``streg x, dist(weibull) [time]`` (after ``stset``) → ``sp.survreg``.

    The log-normal and log-logistic models have the accelerated failure-time
    metric only. For the Weibull and the exponential that is Stata's ``time``
    option; without it Stata fits the proportional-hazards form, which is
    ``metric='ph'``, and so is the Gompertz model.
    """
    xs = list(cmd.varlist)
    raw = (cmd.options.get("distribution") or "").strip().lower()
    dist = _STREG_DISTS.get(raw)
    if dist is None:
        return _emit_error(
            f"streg distribution({raw or '<none>'}) has no sp.survreg "
            "counterpart; weibull, exponential, gompertz, lognormal, "
            "loglogistic and ggamma do.",
            command="streg",
        )
    aft = "time" in cmd.options or "tratio" in cmd.options
    if dist == "gompertz" and aft:
        return _emit_error(
            "streg, dist(gompertz) has no accelerated failure-time form: "
            "`time` / `tratio` is an error in Stata too.",
            command="streg",
        )
    ph = not aft and dist in ("weibull", "exponential", "gompertz")
    duration = cmd.options.get("stset_time") or "<stset time>"
    event = cmd.options.get("stset_failure") or "<stset failure>"
    args: Dict[str, Any] = {
        "duration": duration,
        "event": event,
        "x": xs,
        "dist": dist,
    }
    notes: List[str] = []
    if ph:
        args["metric"] = "ph"
        if "nohr" not in cmd.options:
            notes.append(
                "streg prints hazard ratios unless `nohr` is given; the "
                "coefficients here are log hazard ratios (the ratio is "
                "exp(b))."
            )
    if "frailty" in cmd.options:
        fr = (cmd.options.get("frailty") or "").strip().lower()
        if fr not in ("gamma", "g"):
            return _emit_error(
                f"streg, frailty({fr}) has no sp.survreg counterpart; "
                "frailty(gamma) does.",
                command="streg",
            )
        args["frailty"] = "gamma"
    group = (cmd.options.get("shared") or "").strip()
    if group:
        args["shared"] = group
    # covariates of the shape (ln_p, ln_sigma, ln_gamma) and of kappa
    for option, key in (("ancillary", "ancillary"), ("anc2", "ancillary2")):
        names = (cmd.options.get(option) or "").split()
        if names:
            args[key] = names
    if "ancillary2" in args and dist != "ggamma":
        return _emit_error(
            "streg: anc2() is the second ancillary parameter of "
            "distribution(ggamma) only.",
            command="streg",
        )
    if dist == "exponential" and "ancillary" in args:
        return _emit_error(
            "streg: the exponential has no ancillary parameter.",
            command="streg",
        )
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
    elif _robust_kind(cmd) == "hc1":
        args["robust"] = "robust"
    elif group and ph and dist in ("weibull", "gompertz") and "ancillary" not in args:
        # the standard errors streg prints for a shared frailty in the
        # hazard metric (sp.survreg's robust='streg'; see its Notes)
        args["robust"] = "streg"
    if duration.startswith("<"):
        notes.append(
            "streg reads the duration and the event indicator from `stset`. "
            "Run it through sp.stata after `stset timevar, failure(eventvar)`, "
            "or replace the <stset ...> placeholders."
        )
    notes.append(
        "sp.survreg lists _cons first; streg's log likelihood is "
        "model_info['ll_log_time']."
        if ph
        else "sp.survreg lists _cons first and reports log(sigma): Stata's "
        "ln_p for the Weibull is minus log(sigma), and its log likelihood is "
        "model_info['ll_log_time']."
    )
    code = ", ".join(["data=df"] + [f"{k}={v!r}" for k, v in args.items()])
    return _emit("survreg", args, f"sp.survreg({code})", notes)


def _h_heckman(cmd: StataCommand) -> Dict[str, Any]:
    """``heckman y x, select([employed =] age kids) [twostep vce()]`` →
    ``sp.heckman(y=..., x=[...], select=..., z=[...], method=...)``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("heckman requires an outcome variable", command="heckman")
    select = cmd.options.get("select")
    if not select:
        return _emit_error(
            "heckman needs `select(<eq>)` (selection equation).", command="heckman"
        )
    # Stata syntax: ``select(d = z1 z2)``
    # ``select(z1 z2)`` without a selection variable: selected where the
    # outcome is observed (sp.heckman's select=None)
    head, eq, tail = select.partition("=")
    if eq and len(head.split()) != 1:
        return _emit_error(
            "heckman select() must be `[selectvar =] covariates`", command="heckman"
        )
    select_var = head.strip() if eq else None
    z_vars = (tail if eq else head).split()
    if not z_vars:
        return _emit_error("heckman select() names no covariates", command="heckman")
    # Stata's heckman is maximum likelihood unless `twostep` is given;
    # sp.heckman's own default is the two-step estimator, so the method is
    # always written out.
    method = "twostep" if "twostep" in cmd.options else "ml"
    # sp.heckman takes y / x / select / z explicitly — matching its signature.
    args: Dict[str, Any] = {"y": y, "x": list(xs)}
    code_pairs = ["data=df", f"y={y!r}", f"x={list(xs)!r}"]
    if select_var is not None:
        args["select"] = select_var
        code_pairs.append(f"select={select_var!r}")
    args.update(z=z_vars, method=method)
    code_pairs += [f"z={z_vars!r}", f"method={method!r}"]
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
        code_pairs.append(f"cluster={cluster!r}")
    elif _robust_kind(cmd) == "hc1":
        args["vce"] = "robust"
        code_pairs.append("vce='robust'")
    return _emit("heckman", args, f"sp.heckman({', '.join(code_pairs)})")


def _h_truncreg(cmd: StataCommand) -> Dict[str, Any]:
    """``truncreg y x, ll(0) ul(100)`` -> ``sp.truncreg(y=, x=, ll=, ul=)``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("truncreg requires an outcome variable", command="truncreg")
    args: Dict[str, Any] = {"y": y, "x": list(xs)}
    code_pairs = ["data=df", f"y={y!r}", f"x={list(xs)!r}"]
    for limit in ("ll", "ul"):
        raw = cmd.options.get(limit)
        if raw is None:
            continue
        try:
            args[limit] = float(raw)
        except (TypeError, ValueError):
            return _emit_error(
                f"truncreg: {limit}({raw}) is not a number; a truncation "
                "point that varies by observation is not translated",
                command="truncreg",
                suggestions=[],
            )
        code_pairs.append(f"{limit}={args[limit]}")
    cluster = _vce_cluster(cmd)
    if cluster:
        args["cluster"] = cluster
        code_pairs.append(f"cluster={cluster!r}")
    elif _robust_kind(cmd) == "hc1":
        args["robust"] = "robust"
        code_pairs.append("robust='robust'")
    return _emit("truncreg", args, f"sp.truncreg({', '.join(code_pairs)})")


_GLM_FAMILIES = (
    ("gaussian", 3, "gaussian"),
    ("normal", 3, "gaussian"),
    ("binomial", 1, "binomial"),
    ("bernoulli", 2, "binomial"),
    ("poisson", 1, "poisson"),
    ("gamma", 3, "gamma"),
    ("igaussian", 2, "inverse_gaussian"),
    ("ivg", 3, "inverse_gaussian"),
)
_GLM_LINKS = (
    ("identity", 1, "identity"),
    ("logit", 4, "logit"),
    ("log", 3, "log"),
    ("probit", 1, "probit"),
    ("cloglog", 1, "cloglog"),
)


def _glm_keyword(raw: str, table: Tuple[Tuple[str, int, str], ...]) -> Optional[str]:
    word = raw.strip().lower()
    for full, shortest, target in table:
        if len(word) >= shortest and full.startswith(word):
            return target
    return None


#: Stata's vce(hac kernel #) kernels for glm, as sp.glm reads them
_GLM_HAC = ("nwest", "gallant", "anderson")


def _h_glm(cmd: StataCommand) -> Dict[str, Any]:
    """``glm y x, family(poisson) link(log) scale(x2)`` -> ``sp.glm``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("glm requires an outcome variable", command="glm")
    formula = _build_formula(y, xs)
    raw_family = cmd.options.get("family")
    family = "gaussian"
    if raw_family is not None:
        parts = str(raw_family).split()
        found = _glm_keyword(parts[0], _GLM_FAMILIES) if len(parts) == 1 else None
        if found is None:
            return _emit_error(
                f"glm: family({raw_family}) is not translated (a binomial "
                "denominator and the negative binomial with a fixed "
                "parameter have no counterpart in sp.glm)",
                command="glm",
                suggestions=["nbreg"],
            )
        family = found
    args: Dict[str, Any] = {"formula": formula, "family": family}
    code_pairs = ["data=df", f"family={family!r}"]
    raw_link = cmd.options.get("link")
    if raw_link is not None:
        link = _glm_keyword(str(raw_link), _GLM_LINKS)
        if link is None:
            return _emit_error(
                f"glm: link({raw_link}) is not translated",
                command="glm",
                suggestions=[],
            )
        args["link"] = link
        code_pairs.append(f"link={link!r}")
    raw_scale = cmd.options.get("scale")
    cluster = _vce_cluster(cmd)
    robust = _robust_kind(cmd)
    if raw_scale is not None:
        word = str(raw_scale).strip().lower()
        scale: Any
        if word in ("x2", "dev"):
            scale = word
        else:
            try:
                scale = float(word)
            except ValueError:
                return _emit_error(
                    f"glm: scale({raw_scale}) is not x2, dev or a number",
                    command="glm",
                    suggestions=[],
                )
        if cluster or robust != "nonrobust":
            return _emit_error(
                "glm: scale() with a robust or clustered covariance is not "
                "translated (the sandwich does not use the scale)",
                command="glm",
                suggestions=[],
            )
        args["scale"] = scale
        code_pairs.append(f"scale={scale!r}")
    hac = str(cmd.options.get("vce") or "").lower().split()
    semantics: List[str] = []
    if hac[:1] == ["hac"]:
        if len(hac) != 3 or hac[1] not in _GLM_HAC or not hac[2].isdigit():
            return _emit_error(
                f"glm: vce({cmd.options.get('vce')}) is translated with a "
                "kernel (nwest, gallant, anderson) and a lag number; Stata's "
                "default lag (N - 2) and `opt` are not sp.glm's",
                command="glm",
                suggestions=[],
            )
        if raw_scale is not None:
            return _emit_error(
                "glm: scale() with vce(hac) is not translated", command="glm"
            )
        args["vce"] = " ".join(hac)
        code_pairs.append(f"vce={args['vce']!r}")
        semantics.append(
            "vce(hac) needs tsset data in Stata; sp.glm takes the rows in "
            "their order, so sort df by panel and time first."
        )
    elif cluster:
        args["cluster"] = cluster
        code_pairs.append(f"cluster={cluster!r}")
    elif robust == "hc1":
        # Stata's vce(robust) for glm carries N/(N-1): sp's robust='robust'
        args["robust"] = "robust"
        code_pairs.append("robust='robust'")
    raw_cns = cmd.options.get("constraints")
    if raw_cns is not None:
        if re.fullmatch(r"[\d\s/-]+", str(raw_cns)):
            return _emit_error(
                f"glm: constraints({raw_cns}) refers to `constraint define` "
                "lines that are not part of this command; sp.stata reads them "
                "when they come first",
                command="glm",
                suggestions=[],
            )
        cns = [c.strip() for c in str(raw_cns).split("|") if c.strip()]
        args["constraints"] = cns
        code_pairs.append(f"constraints={cns!r}")
    for opt in ("exposure", "offset"):
        val = cmd.options.get(opt)
        if val:
            args[opt] = val.split()[0]
            code_pairs.append(f"{opt}={args[opt]!r}")
    python = f"sp.glm({formula!r}, " + ", ".join(code_pairs) + ")"
    return _emit("glm", args, python, semantics=semantics)


def _h_rdplot(cmd: StataCommand) -> Dict[str, Any]:
    """``rdplot y x, c() p() nbins() binselect() kernel() h() ci() shade``."""
    if len(cmd.varlist) < 2:
        return _emit_error(
            "rdplot needs y + running variable: `rdplot y x, c(<v>)`", command="rdplot"
        )
    y, x = cmd.varlist[0], cmd.varlist[1]
    opts = cmd.options
    c_raw = opts.get("c", "0")
    try:
        c = float(c_raw) if c_raw is not None else 0.0
    except (TypeError, ValueError):
        c = 0.0
    args: Dict[str, Any] = {"y": y, "x": x, "c": c}
    lost: List[str] = []
    notes: List[str] = []
    if opts.get("p") is not None:
        try:
            args["p"] = int(opts.get("p") or "")
        except ValueError:
            lost.append("p")
    if opts.get("nbins") is not None:
        bins = (opts.get("nbins") or "").split()
        try:
            counts = [int(b) for b in bins]
        except ValueError:
            counts = []
        if len(counts) in (1, 2) and len(set(counts)) == 1:
            args["nbins"] = counts[0]
        else:
            lost.append("nbins")
            notes.append(
                f"nbins({opts.get('nbins')}): sp.rdplot takes one bin count "
                "for both sides."
            )
    if opts.get("binselect"):
        args["binselect"] = (opts.get("binselect") or "").split()[0].lower()
    if opts.get("kernel"):
        kernel = _RD_KERNELS.get((opts.get("kernel") or "").split()[0].lower()[:3])
        if kernel:
            args["kernel"] = kernel
        else:
            lost.append("kernel")
    if opts.get("h") is not None:
        val = _rd_numbers(opts.get("h"))
        if isinstance(val, float):
            args["h"] = val
        else:
            lost.append("h")
    if opts.get("ci") is not None:
        try:
            args["ci_level"] = round(float(opts.get("ci") or "") / 100, 10)
        except ValueError:
            lost.append("ci")
    else:
        # rdplot draws no confidence intervals unless ci() is given.
        args["hide_ci"] = True
    if "shade" in opts:
        args["shade_ci"] = True
    if opts.get("covs"):
        args["covs"] = (opts.get("covs") or "").split()
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("rdplot", args, f"sp.rdplot(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


def _h_rddensity(cmd: StataCommand) -> Dict[str, Any]:
    if not cmd.varlist:
        return _emit_error("rddensity requires a running variable", command="rddensity")
    x = cmd.varlist[0]
    opts = cmd.options
    c_raw = opts.get("c", "0")
    try:
        c = float(c_raw) if c_raw is not None else 0.0
    except (TypeError, ValueError):
        c = 0.0
    args: Dict[str, Any] = {"x": x, "c": c}
    lost: List[str] = []
    if opts.get("p") is not None:
        try:
            args["p"] = int(opts.get("p") or "")
        except ValueError:
            lost.append("p")
    if opts.get("h") is not None:
        val = _rd_numbers(opts.get("h"))
        if val is None:
            lost.append("h")
        else:
            args["h"] = val
    for name in ("bino_w", "bino_wstep"):
        if opts.get(name) is not None:
            val = _rd_numbers(opts.get(name))
            if val is None:
                lost.append(name)
            else:
                args[name] = val
    for name, cast in (("bino_n", int), ("bino_nw", int), ("bino_p", float)):
        if opts.get(name) is not None:
            try:
                args[name] = cast(opts.get(name) or "")
            except ValueError:
                lost.append(name)
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("rddensity", args, f"sp.rddensity(data=df, {kw})")
    out["untranslated_options"] = lost
    return out


def _equations(tokens: List[str]) -> Optional[List[Tuple[List[str], List[str]]]]:
    """Parenthesised equations of a tokenised head.

    ``( y x1 x2 ) ( treat z , logit )`` -> ``[(['y', 'x1', 'x2'], []),
    (['treat', 'z'], ['logit'])]``: the variables and the words after the
    equation's own comma. ``None`` when the tokens are not a sequence of
    equations.
    """
    eqs: List[Tuple[List[str], List[str]]] = []
    i = 0
    while i < len(tokens):
        if tokens[i] != "(":
            return None
        try:
            j = tokens.index(")", i)
        except ValueError:
            return None
        body = tokens[i + 1 : j]
        if "(" in body:
            return None
        if "," in body:
            k = body.index(",")
            eqs.append((body[:k], [t for t in body[k + 1 :] if t != ","]))
        else:
            eqs.append((body, []))
        i = j + 1
    return eqs


def _vce_nn(vce: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """``vce(robust, nn(3))`` -> ``('robust', 3)``.

    ``vce(iid)`` -> ``('iid', None)``.
    """
    if not vce:
        return None, None
    kind = vce.replace(",", " ").split()[0].lower()
    m = re.search(r"nn\(\s*(\d+)\s*\)", vce, flags=re.I)
    return kind, (int(m.group(1)) if m else None)


def _h_teffects(cmd: StataCommand) -> Dict[str, Any]:
    """``teffects nnmatch (y x) (treat)`` / ``teffects psmatch (y) (treat z)``
    / ``teffects ipw`` / ``teffects aipw``.

    ``nnmatch`` goes to ``sp.match(method='nnmatch')``, the same estimator
    (ties kept, Abadie-Imbens variance, ``biasadj()`` / ``ematch()``).
    ``psmatch`` goes to propensity-score matching with ties kept and, for
    the ATET, the Abadie-Imbens (2016) standard error Stata reports; the
    treatment model may be ``logit`` (the default) or ``probit``. ``ipw``
    and ``aipw`` ask for the stacked M-estimation standard error Stata
    reports, and ``aipw`` for the fit without cross-fitting.
    ``ra`` and ``ipwra`` fit a separate outcome model in each treatment arm,
    which no single sp call reproduces, so they are refused.
    """
    if not cmd.varlist:
        return _emit_error(
            "teffects: expected `teffects <method> (out_eq) (treat_eq) [, opts]`",
            command="teffects",
        )
    method = cmd.varlist[0].lower()
    eqs = _equations(list(cmd.varlist[1:]))
    if not eqs or len(eqs) != 2 or not eqs[0][0] or not eqs[1][0]:
        return _emit_error(
            "teffects: expected `teffects <method> (out_eq) (treat_eq) [, opts]`",
            command="teffects",
        )
    (out_vars, out_opts), (treat_vars, treat_opts) = eqs
    y, out_xs = out_vars[0], out_vars[1:]
    treat, treat_xs = treat_vars[0], treat_vars[1:]
    opts = cmd.options
    estimand = "ATT" if "atet" in opts else "ATE"
    "ate" in opts  # the default; reading it marks it as handled
    notes: List[str] = []
    lost: List[str] = []

    if method in {"ra", "ipwra"}:
        # a linear outcome regression in each arm; ipwra weights it with a
        # logit propensity score. Any other model is refused.
        if out_opts and [o.lower() for o in out_opts] != ["linear"]:
            return _emit_error(
                f"teffects {method}: the outcome model "
                f"{' '.join(out_opts)!r} is not translated; the linear one is.",
                command="teffects",
                suggestions=[],
            )
        if treat_opts and [o.lower() for o in treat_opts] != ["logit"]:
            return _emit_error(
                f"teffects {method}: the treatment model "
                f"{' '.join(treat_opts)!r} is not translated; logit is.",
                command="teffects",
                suggestions=[],
            )
        if not out_xs or any("(" in v or ":" in v for v in out_xs + treat_xs):
            return _emit_error(
                f"teffects {method} needs outcome covariates written as "
                "columns: `teffects ra (y x1 x2) (treat)`.",
                command="teffects",
                suggestions=[],
            )
        if (method == "ra") == bool(treat_xs):
            return _emit_error(
                "teffects ra takes no treatment-model covariates and "
                "teffects ipwra needs them.",
                command="teffects",
            )
        ra_args: Dict[str, Any] = {
            "y": y,
            "treat": treat,
            "covariates": out_xs,
            "estimand": estimand,
            "by_arm": True,
        }
        if method == "ipwra":
            ra_args["ps_covariates"] = treat_xs
        ra_args["se_method"] = "analytic"
        kw = ", ".join(f"{k}={v!r}" for k, v in ra_args.items())
        return _emit(
            "g_computation",
            ra_args,
            f"sp.g_computation(data=df, {kw})",
            semantics=[
                "The untreated potential-outcome mean Stata prints as POmean "
                "is result.model_info['pomean0']."
            ],
        )
    if out_opts:
        return _emit_error(
            f"teffects: the outcome-model option {' '.join(out_opts)!r} is "
            "not translated.",
            command="teffects",
            suggestions=[],
        )

    if method == "nnmatch":
        if treat_xs or treat_opts:
            return _emit_error(
                "teffects nnmatch takes the matching covariates in the outcome "
                "equation: `teffects nnmatch (y x1 x2) (treat)`.",
                command="teffects",
            )
        if not out_xs:
            return _emit_error(
                "teffects nnmatch needs matching covariates: "
                "`teffects nnmatch (y x1 x2) (treat)`.",
                command="teffects",
            )
        args: Dict[str, Any] = {
            "y": y,
            "treat": treat,
            "covariates": out_xs,
            "method": "nnmatch",
            "estimand": estimand,
        }
        raw_nn = opts.get("nneighbor")
        if raw_nn is not None:
            try:
                args["n_matches"] = int(raw_nn)
            except (TypeError, ValueError):
                lost.append("nneighbor")
        metric = opts.get("metric")
        if metric is not None:
            head = metric.split()[0].lower() if metric.split() else ""
            full = next(
                (
                    m
                    for m in ("mahalanobis", "ivariance", "euclidean")
                    if head and m.startswith(head) and len(head) >= 3
                ),
                None,
            )
            if full is None:
                lost.append("metric")
                notes.append(
                    f"metric({metric}) is not one sp.match(method='nnmatch') has."
                )
            else:
                args["metric"] = full
        if opts.get("ematch"):
            args["exact"] = (opts.get("ematch") or "").split()
        if opts.get("biasadj"):
            args["bias_adjust"] = (opts.get("biasadj") or "").split()
        if opts.get("caliper") is not None:
            try:
                args["caliper"] = float(opts.get("caliper") or "")
            except ValueError:
                lost.append("caliper")
        if opts.get("dtolerance") is not None:
            try:
                args["dtol"] = float(opts.get("dtolerance") or "")
            except ValueError:
                lost.append("dtolerance")
        kind, h = _vce_nn(opts.get("vce"))
        if kind == "iid":
            args["vce"] = "iid"
        elif kind == "robust":
            args["vce"] = "robust"
            if h is not None:
                args["vce_nn"] = h
        elif kind is not None:
            lost.append("vce")
        if opts.get("osample") is not None:
            notes.append(
                "osample(): sp.match raises when a unit has no admissible "
                "match; the exception's `unmatched` attribute is the flag "
                "Stata would store. For the ATET only treated units are "
                "flagged, whereas Stata also flags controls no treated unit "
                "can use."
            )
        if opts.get("generate") is not None:
            notes.append(
                "generate(): the matching weights are in "
                "result.model_info['match_weights']."
            )
        kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
        out = _emit("match", args, f"sp.match(data=df, {kw})", notes)
        out["untranslated_options"] = lost
        return out

    if method == "psmatch":
        if out_xs:
            return _emit_error(
                "teffects psmatch takes only the outcome in its first "
                "equation: `teffects psmatch (y) (treat x1 x2)`.",
                command="teffects",
            )
        if not treat_xs:
            return _emit_error(
                "teffects psmatch needs propensity-score covariates: "
                "`teffects psmatch (y) (treat x1 x2)`.",
                command="teffects",
            )
        model = treat_opts[0].lower() if treat_opts else "logit"
        if model not in ("logit", "probit") or len(treat_opts) > 1:
            return _emit_error(
                f"teffects psmatch with the treatment model "
                f"{' '.join(treat_opts)!r} is not translated; sp.match "
                "estimates the propensity score by logit or probit.",
                command="teffects",
                suggestions=[],
            )
        args = {
            "y": y,
            "treat": treat,
            "covariates": treat_xs,
            "distance": "propensity",
            "estimand": estimand,
            "ties": "all",
        }
        if model == "probit":
            args["ps_model"] = "probit"
        raw_nn = opts.get("nneighbor")
        if raw_nn is not None:
            try:
                args["n_matches"] = int(raw_nn)
            except (TypeError, ValueError):
                lost.append("nneighbor")
        if opts.get("caliper") is not None:
            try:
                args["caliper"] = float(opts.get("caliper") or "")
            except ValueError:
                lost.append("caliper")
        kind, h = _vce_nn(opts.get("vce"))
        if kind not in (None, "robust"):
            lost.append("vce")
        args["se_method"] = "abadie_imbens_2016"
        if h is not None:
            args["ai_matches"] = max(h - 1, 1)
        notes.append(
            "Standard error: Abadie-Imbens (2016), which charges for the "
            "estimated propensity score, as teffects psmatch reports."
        )
        if opts.get("generate") is not None:
            notes.append(
                "generate(): sp.stata creates the match variables (the row "
                "numbers of each treated unit's nearest controls); from the "
                "call itself they are in "
                "result.model_info['matched_data'] (_n1, _n2, ...)."
            )
        if opts.get("osample") is not None:
            notes.append(
                "osample(): sp.stata creates the variable and stops, as "
                "Stata does, when an observation has too few matches within "
                "the caliper; the call itself keeps the treated units it "
                "can match."
            )
        kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
        out = _emit("match", args, f"sp.match(data=df, {kw})", notes)
        out["untranslated_options"] = lost
        return out

    t_model = [t.lower() for t in treat_opts] or ["logit"]
    if method == "ipw" and t_model in (["logit"], ["probit"]):
        args = {
            "y": y,
            "treat": treat,
            "covariates": treat_xs,
            "estimand": estimand,
            "se_method": "sandwich",
        }
        if t_model == ["probit"]:
            args["ps_model"] = "probit"
        kind, _ = _vce_nn(opts.get("vce"))
        if kind not in (None, "robust"):
            lost.append("vce")
        kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
        out = _emit(
            "ipw",
            args,
            f"sp.ipw(data=df, {kw})",
            [
                "Standard error: the stacked M-estimation (sandwich) variance "
                "of the treatment model and the weighted means, as teffects "
                "ipw reports."
            ],
        )
        out["untranslated_options"] = lost
        return out
    if t_model != ["logit"]:
        return _emit_error(
            f"teffects {method} with the treatment model "
            f"{' '.join(treat_opts)!r} is not translated.",
            command="teffects",
            suggestions=[],
        )
    if method == "aipw":
        if estimand != "ATE":
            return _emit_error(
                "teffects aipw estimates the ATE or the potential-outcome "
                "means; it has no atet.",
                command="teffects",
                suggestions=[],
            )
        if out_xs != treat_xs:
            return _emit_error(
                "teffects aipw with different covariates in the outcome and "
                "treatment models is not translated: sp.aipw takes one "
                "covariate list for both. A model written without covariates "
                "has only a constant in Stata.",
                command="teffects",
                suggestions=[],
            )
        args = {
            "y": y,
            "treat": treat,
            "covariates": treat_xs,
            "estimand": estimand,
            "trim": 0,  # Stata does not clip the propensity scores
            "cross_fit": False,
            "se_method": "sandwich",
        }
        kind, _ = _vce_nn(opts.get("vce"))
        if kind not in (None, "robust"):
            lost.append("vce")
        kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
        out = _emit(
            "aipw",
            args,
            f"sp.aipw(data=df, {kw})",
            [
                "teffects aipw fits both models on the full sample: "
                "cross_fit=False, with the stacked M-estimation standard "
                "error."
            ],
        )
        out["untranslated_options"] = lost
        return out
    return _emit_error(
        f"teffects method {method!r} not supported "
        f"(known: nnmatch / psmatch / ipw / aipw)",
        command="teffects",
    )


def _h_psmatch2(cmd: StataCommand) -> Dict[str, Any]:
    """``psmatch2 d x, out(y) n(1)`` → ``sp.psmatch2``."""
    # Stata reads `psmatch2 d (x1 x2)` as `psmatch2 d x1 x2`
    names = [v for v in cmd.varlist if v not in ("(", ")")]
    given = (cmd.options.get("pscore") or "").strip()
    if not names or (len(names) < 2 and not given):
        return _emit_error(
            "psmatch2 requires treatment plus covariates (`psmatch2 d x1 x2`) "
            "or a fitted score (`psmatch2 d, pscore(ps)`)",
            command="psmatch2",
        )
    treat = names[0]
    covariates = names[1:]
    args: Dict[str, Any] = {"treat": treat}
    if covariates:
        args["covariates"] = covariates
    if given:
        # the matching runs on this variable; no treatment model is fitted
        args["pscore"] = given
    notes: List[str] = []

    outcome = (
        cmd.options.get("outcome") or cmd.options.get("out") or cmd.options.get("y")
    )
    if outcome:
        args["outcome"] = outcome.split()[0]
    else:
        notes.append(
            "psmatch2 outcome() omitted; sp.psmatch2 will build the matched "
            "frame but the cross-sectional ATT is undefined."
        )

    neighbor = cmd.options.get("neighbor") or cmd.options.get("n")
    if neighbor:
        try:
            args["neighbor"] = int(neighbor)
        except (TypeError, ValueError):
            notes.append(
                f"Could not parse neighbor count {neighbor!r}; using default 1."
            )

    if "kernel" in cmd.options:
        args["method"] = "kernel"
        kernel = (cmd.options.get("kerneltype") or "epan").split()[0].lower()
        if kernel == "epanechnikov":
            kernel = "epan"
        args["kernel"] = kernel
        bwidth = cmd.options.get("bwidth") or cmd.options.get("bw")
        if bwidth:
            try:
                args["bwidth"] = float(bwidth)
            except (TypeError, ValueError):
                notes.append(f"Could not parse bwidth {bwidth!r}; using default.")
    elif "radius" in cmd.options:
        args["method"] = "radius"

    caliper = cmd.options.get("caliper")
    if caliper:
        try:
            args["caliper"] = float(caliper)
        except (TypeError, ValueError):
            notes.append(f"Could not parse caliper {caliper!r}; ignoring it.")

    if "common" in cmd.options:
        args["common_support"] = "minmax"
    ai = cmd.options.get("ai")
    if ai:
        try:
            args["ai"] = int(ai)
        except (TypeError, ValueError):
            notes.append(f"Could not parse ai({ai}); using default standard error.")
    if "noreplacement" in cmd.options or "noreplace" in cmd.options:
        args["replace"] = False
    lost: List[str] = []
    cmd.options.get("probit")  # psmatch2's default
    if given:
        cmd.options.get("logit")
    elif "logit" not in cmd.options:
        args["ps_model"] = "probit"
        notes.append(
            "Stata psmatch2 estimates the propensity score by probit unless "
            "`logit` is given: ps_model='probit'."
        )
    if "ties" in cmd.options:
        args["ties"] = True
    if "ate" in cmd.options:
        args["ate"] = True

    code_pairs = ["data=df", f"treat={treat!r}"]
    for key in (
        "covariates",
        "pscore",
        "outcome",
        "neighbor",
        "method",
        "kernel",
        "bwidth",
        "caliper",
        "common_support",
        "ai",
        "replace",
        "ps_model",
        "ties",
        "ate",
    ):
        if key in args:
            code_pairs.append(f"{key}={args[key]!r}")
    python = f"sp.psmatch2({', '.join(code_pairs)})"
    out = _emit("psmatch2", args, python, notes)
    out["untranslated_options"] = lost
    return out


#: ``margins`` options with a faithful ``sp.margins`` counterpart. Anything
#: else (``over()``, ``predict()``, ``vce(unconditional)`` ...) asks for a
#: different quantity, so it is refused rather than dropped.
_MARGINS_OPTIONS = frozenset(
    {"dydx", "eyex", "eydx", "dyex", "expression", "atmeans", "at", "post",
     "noatlegend"}
)  # fmt: skip
_MARGINS_SLOPES = ("dydx", "eyex", "eydx", "dyex")


def _h_margins(cmd: StataCommand) -> Dict[str, Any]:
    """Stata ``margins, dydx(...) | eyex() | eydx() | dyex() [expression()]
    [atmeans] [at(v=#)]`` -> ``sp.margins``; ``margins, expression()`` ->
    ``sp.margins_at``.

    Marginal effects translate, and the average of an ``expression()``.
    Bare ``margins`` / ``margins <factor>`` are predictive margins, a
    different quantity from ``sp.margins``'s average marginal effects
    (``sp.stata`` runs them on the data).
    """
    given = [s for s in _MARGINS_SLOPES if cmd.options.get(s)]
    expression = cmd.options.get("expression")
    if len(given) > 1:
        return _emit_error(
            f"margins: only one of {given} at a time translates; write one "
            "margins line for each.",
            command="margins",
        )
    if not given and not expression:
        return _emit_error(
            "only `margins, dydx(...)` (or eyex / eydx / dyex, or "
            "expression()) translates; predictive margins "
            "(`margins` / `margins <factor>`) map to sp.margins_at(result, "
            "data=df, at={...}) or sp.contrast.",
            command="margins",
        )
    unsupported = sorted(set(cmd.options) - _MARGINS_OPTIONS)
    if unsupported or cmd.varlist:
        return _emit_error(
            f"margins {'options ' + str(unsupported) if unsupported else 'varlist'}"
            " not translated; call sp.margins(result, ...) directly.",
            command="margins",
        )
    args: Dict[str, Any] = {}
    if given:
        slope = given[0]
        wanted = (cmd.options.get(slope) or "").split()
        if not {"*", "_all"} & set(wanted):
            args["variables"] = wanted
        if slope != "dydx":
            args["slope"] = slope
    elif "atmeans" in cmd.options:
        return _emit_error(
            "margins, expression() atmeans is not translated; drop atmeans or "
            "call sp.margins_at(result, data=df, at={<means>}, expression=...).",
            command="margins",
        )
    if expression:
        args["expression"] = str(expression).strip()
    if "atmeans" in cmd.options:
        args["method"] = "mem"
    at_opt = cmd.options.get("at")
    if at_opt:
        at: Dict[str, Any] = {}
        # `at(x = 100)` and `at(x=100)` are the same specification
        for part in re.sub(r"\s*=\s*", "=", at_opt).split():
            name, sep, value = part.partition("=")
            if not (sep and name and value) or "(" in value:
                return _emit_error(
                    f"at({cmd.options['at']}) not translated: only "
                    "`at(var=# var=# ...)` with one value per variable.",
                    command="margins",
                )
            at[name] = _coerce_scalar(value)
        args["at"] = at
    notes = [
        "sp.margins takes a fitted result, not data — pipe the "
        "previous estimator's result_id (or fit a model first)."
    ]
    if not given:
        # the average of the expression over the estimation sample
        at_args = {"at": args.pop("at", {}), **args}
        pairs = ["result", "data=df"] + [f"{k}={v!r}" for k, v in at_args.items()]
        return _emit("margins_at", at_args, f"sp.margins_at({', '.join(pairs)})", notes)
    pairs = ["result"] + [f"{k}={v!r}" for k, v in args.items()]
    return _emit("margins", args, f"sp.margins({', '.join(pairs)})", notes)


def _h_marginsplot(cmd: StataCommand) -> Dict[str, Any]:
    """Stata ``marginsplot`` → ``sp.marginsplot(margins_table)``."""
    notes = ["sp.marginsplot plots the table sp.margins returned; pipe that in."]
    return _emit("marginsplot", {}, "sp.marginsplot(result)", notes)


def _h_contrast(cmd: StataCommand) -> Dict[str, Any]:
    """Stata ``contrast x`` → ``sp.contrast(result, data, variable)``."""
    if len(cmd.varlist) != 1 or cmd.options:
        return _emit_error(
            "only `contrast <one variable>` translates; call "
            "sp.contrast(result, data=df, variable=...) directly.",
            command="contrast",
        )
    variable = cmd.varlist[0].split(".")[-1]  # Stata factor prefix ``i.x``
    args: Dict[str, Any] = {"variable": variable}
    notes = [
        "sp.contrast takes a fitted result and the estimation data; pipe the "
        "previous estimator's result_id."
    ]
    python = f"sp.contrast(result, data=df, variable={variable!r})"
    return _emit("contrast", args, python, notes)


def _h_test(cmd: StataCommand) -> Dict[str, Any]:
    """Stata ``test x1 x2`` / ``test x1 = x2`` → ``sp.test(result, hypothesis)``.

    ``sp.test`` parses Stata's own restriction syntax (joint ``x1 x2``,
    chained ``x1 = x2 = 0``, grouped ``(x1 = 0) (x2 = 1)``, ``_b[x]``), so the
    command text is passed through verbatim.
    """
    if not cmd.varlist:
        return _emit_error("test requires a restriction, e.g. `test x1 = x2`")
    if cmd.options:
        return _emit_error(
            f"test options {sorted(cmd.options)} are not translated; call "
            "sp.test(result, hypothesis) directly.",
            command="test",
        )
    hypothesis = _FV_COEFFICIENT.sub(_fv_coefficient, " ".join(cmd.varlist))
    # Stata drops a restriction on an omitted (collinear) term and tests
    # the rest ("constraint 1 dropped"); sp.test refuses it unless asked.
    args: Dict[str, Any] = {"hypothesis": hypothesis, "omitted": "skip"}
    notes = ["sp.test takes a fitted result; pipe the previous estimator's result_id."]
    python = f"sp.test(result, hypothesis={args['hypothesis']!r}, omitted='skip')"
    return _emit("test", args, python, notes)


#: An interaction of continuous variables named the way Stata prints it,
#: ``c.x#c.z``: the fitted result calls that coefficient ``x:z``.
_FV_COEFFICIENT = re.compile(r"(?<![\w.])c\.[^\W\d]\w*(?:#c\.[^\W\d]\w*)+(?![\w.(])")


def _fv_coefficient(m: "re.Match[str]") -> str:
    parts = [p[2:] for p in m.group(0).split("#")]
    if len(set(parts)) == 1:
        return f"I({parts[0]}**{len(parts)})"
    return ":".join(parts)


def _h_lincom(cmd: StataCommand) -> Dict[str, Any]:
    """Stata ``lincom x1 - 2*x2`` → ``sp.lincom(result, expression)``."""
    if not cmd.varlist:
        return _emit_error("lincom requires an expression, e.g. `lincom x1 + x2`")
    args: Dict[str, Any] = {"expression": " ".join(cmd.varlist)}
    level = cmd.options.pop("level", None) if cmd.options else None
    if cmd.options:
        return _emit_error(
            f"lincom options {sorted(cmd.options)} are not translated; call "
            "sp.lincom(result, expression) directly.",
            command="lincom",
        )
    if level is not None:
        args["alpha"] = round(1 - float(level) / 100, 10)
    notes = [
        "sp.lincom takes a fitted result; pipe the previous estimator's result_id."
    ]
    pairs = ["result"] + [f"{k}={v!r}" for k, v in args.items()]
    return _emit("lincom", args, f"sp.lincom({', '.join(pairs)})", notes)


def _h_testparm(cmd: StataCommand) -> Dict[str, Any]:
    """``testparm i.race x1`` → ``sp.test(result, 'i.race x1')``: every
    coefficient the varlist names is zero."""
    if not cmd.varlist:
        return _emit_error("testparm requires a varlist", command="testparm")
    if cmd.options:
        return _emit_error(
            f"testparm options {sorted(cmd.options)} are not translated; call "
            "sp.test(result, hypothesis) directly.",
            command="testparm",
        )
    if any(ch in tok for tok in cmd.varlist for ch in "*?-"):
        return _emit_error(
            "testparm: wildcards and ranges in the varlist are not translated; "
            "list the variables.",
            command="testparm",
        )
    args: Dict[str, Any] = {"hypothesis": " ".join(cmd.varlist), "omitted": "skip"}
    return _emit(
        "test",
        args,
        f"sp.test(result, hypothesis={args['hypothesis']!r}, omitted='skip')",
    )


_B_OPERATOR = re.compile(r"_b\[\s*([^\]]+?)\s*\]")


def _top_level_groups(text: str) -> List[str]:
    """The parenthesised groups of ``(a) (b) ...`` when ``text`` is nothing
    but such groups; ``[]`` for anything else, such as ``(a + b) / (1 - c)``,
    which is one expression."""
    groups, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                if text[start:i].strip():
                    return []
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return []
            if depth == 0:
                groups.append(text[start : i + 1])
                start = i + 1
    if depth != 0 or text[start:].strip():
        return []
    return groups


def _h_nlcom(cmd: StataCommand) -> Dict[str, Any]:
    """``nlcom _b[x1]/_b[x2]`` → ``sp.nlcom(result, '_b[x1]/_b[x2]')``."""
    text = " ".join(cmd.varlist).strip()
    groups = _top_level_groups(text)
    if len(groups) == 1:
        text = text[1:-1].strip()  # `nlcom (exp)`: one expression in parentheses
    name, colon, body = text.partition(":")
    if colon and re.fullmatch(r"[^\W\d]\w*", name.strip()):
        text = body.strip()  # `nlcom ratio: _b[x1]/_b[x2]`: a display label
    if not text or len(groups) > 1:
        return _emit_error(
            "nlcom: one expression per call is translated, e.g. "
            "`nlcom _b[x1]/_b[x2]`",
            command="nlcom",
        )
    if "_se[" in text or re.search(r"\[[^\]]*\]_b\[", text):
        return _emit_error(
            "nlcom: _se[] and equation-qualified [eq]_b[] references are not "
            "translated",
            command="nlcom",
        )
    args: Dict[str, Any] = {"expression": text}
    level = cmd.options.pop("level", None) if cmd.options else None
    if cmd.options:
        return _emit_error(
            f"nlcom options {sorted(cmd.options)} are not translated; call "
            "sp.nlcom(result, expression) directly.",
            command="nlcom",
        )
    if level is not None:
        args["alpha"] = round(1 - float(level) / 100, 10)
    pairs = ["result"] + [f"{k}={v!r}" for k, v in args.items()]
    return _emit("nlcom", args, f"sp.nlcom({', '.join(pairs)})")


def _h_xtset(cmd: StataCommand) -> Dict[str, Any]:
    """``xtset id year`` / ``tsset`` — Stata panel declaration. No sp
    equivalent: pass ``entity=`` / ``time=`` (or id/time kwargs) to
    estimators like ``sp.panel`` directly. Fail loud so agents do not
    silently run with a missing panel structure."""
    if not cmd.varlist:
        return _emit_error(
            "xtset requires a panel id (and optionally time)", command="xtset"
        )
    panel_id = cmd.varlist[0]
    panel_time = cmd.varlist[1] if len(cmd.varlist) > 1 else None
    note = (
        "sp has no xtset/tsset equivalent. Pass "
        f"entity={panel_id!r}"
        + (f" and time={panel_time!r}" if panel_time else "")
        + " to estimators like sp.panel / sp.xtreg / sp.feols "
        "(entity / id) directly."
    )
    return _emit_error(note, command="xtset", suggestions=["panel", "feols"])


# ---------------------------------------------------------------------------
# Tier-3 handlers — long-tail GMM / multinomial / bunching / boottest /
# Poisson HDFE / mi_estimate
# ---------------------------------------------------------------------------


def _h_ppmlhdfe(cmd: StataCommand) -> Dict[str, Any]:
    """``ppmlhdfe y x, absorb(id year) cluster(id)`` → ``sp.ppmlhdfe`` (or
    sp.poisson with FE if ppmlhdfe unavailable). Correia-Guimarães-Zylkin
    Poisson PML with HDFE."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("ppmlhdfe requires an outcome variable", command="ppmlhdfe")
    absorb = cmd.options.get("absorb") or ""
    from ._stata_akm import saved_effects

    saved, savefe = saved_effects(absorb)
    # `name=var` saves the effect; the column is `var`. Suboptions after
    # the comma (`, savefe`) are not fixed effects.
    fe_list = [v.split("=", 1)[-1] for v in absorb.split(",", 1)[0].split() if v]
    cluster: Any = _several_clusters(cmd) or _vce_cluster(cmd)
    if isinstance(cluster, list) and len(cluster) > 2:
        return _emit_error(
            f"ppmlhdfe: cluster({' '.join(cluster)}) is not translated; "
            "sp.ppmlhdfe clusters on one or two variables.",
            command="ppmlhdfe",
            suggestions=[],
        )
    formula = _build_formula(y, xs)
    # sp.ppmlhdfe's fixed-effects argument is ``absorb`` — a "+"-joined STRING
    # ("orig + dest + year"), not a list under the name ``fe``. The old ``fe``
    # list was silently dropped by dispatch (wrong name) so the FE vanished and
    # the fit degenerated to plain Poisson with no error — silent wrong results.
    absorb_str = " + ".join(fe_list)
    args: Dict[str, Any] = {"formula": formula}
    if absorb_str:
        args["absorb"] = absorb_str
    if cluster:
        args["cluster"] = cluster
    code_pairs = ["data=df"]
    if absorb_str:
        code_pairs.append(f"absorb={absorb_str!r}")
    if cluster:
        code_pairs.append(f"cluster={cluster!r}")
    python = f"sp.ppmlhdfe({formula!r}, {', '.join(code_pairs)})"
    notes: List[str] = []
    if not fe_list:
        notes.append(
            "ppmlhdfe with no absorb() degenerates to "
            "sp.poisson — consider using that directly."
        )
    if not cluster and (
        "robust" in cmd.options or _opt_matches(cmd.options.get("vce"), "robust")
    ):
        # ppmlhdfe's default variance is vce(robust), and so is sp.ppmlhdfe's;
        # written out when Stata names it (a [pw=] implies it too).
        args["robust"] = "robust"
        python = python[:-1] + ", robust='robust')"
    out = _emit("ppmlhdfe", args, python, notes)
    if saved or savefe:
        out["untranslated_options"] = ["absorb(name=...) / savefe"]
        out["notes"].append(
            "The saved fixed effects of ppmlhdfe are not created by this "
            "translation."
        )
    return out


def _h_mlogit(cmd: StataCommand) -> Dict[str, Any]:
    """``mlogit choice age income, baseoutcome(1)`` → ``sp.mlogit``.

    StatsPAI ships a dedicated multinomial-logit estimator; target it directly
    (sp.glm has no 'multinomial' family and would reject ``base_outcome`` — the
    old glm fallback was a dead on-ramp).

    The base outcome is Stata's: ``baseoutcome(#)`` names a *value* of the
    outcome (``base_value=#``; ``sp.mlogit``'s ``base=`` is a position), and
    without the option ``mlogit`` takes the most frequent outcome
    (``base='most_frequent'``; ``sp.mlogit``'s own default is the first).
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("mlogit requires an outcome variable", command="mlogit")
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {"formula": formula}
    notes: List[str] = []
    untranslated: List[str] = []
    base = cmd.options.get("baseoutcome")
    if base is None:
        args["base"] = "most_frequent"
        notes.append(
            "base='most_frequent': without baseoutcome() Stata's mlogit takes "
            "the outcome with the most observations as the base; sp.mlogit's "
            "own default is the first category."
        )
        base_code = "base='most_frequent'"
    else:
        value = _coerce_scalar(base)
        if isinstance(value, str):
            # a value label: the data are not at hand to map it to a value
            untranslated.append("baseoutcome")
            notes.append(
                f"baseoutcome({base}) is not a number; give the value of the "
                "outcome (sp.mlogit(..., base_value=<value>))."
            )
            base_code = ""
        else:
            args["base_value"] = value
            notes.append(
                f"base_value={value!r}: baseoutcome() names the value of the "
                "outcome; sp.mlogit's base= is a position among the sorted "
                "categories."
            )
            base_code = f"base_value={value!r}"
    code_kwargs = ", ".join(["data=df"] + ([base_code] if base_code else []))
    python = f"sp.mlogit({formula!r}, {code_kwargs})"
    out = _emit("mlogit", args, python, notes)
    if untranslated:
        out["untranslated_options"] = untranslated
    return out


def _h_oprobit(cmd: StataCommand) -> Dict[str, Any]:
    """``oprobit grade x1 x2`` -> ``sp.oprobit``."""
    return _h_glm_like(cmd, sp_fn="oprobit", display_name="oprobit")


def _h_ologit(cmd: StataCommand) -> Dict[str, Any]:
    """``ologit grade x1 x2 [, or]`` -> ``sp.ologit``."""
    return _h_glm_like(cmd, sp_fn="ologit", display_name="ologit")


def _h_cloglog(cmd: StataCommand) -> Dict[str, Any]:
    """``cloglog d x1 x2`` -> ``sp.cloglog``."""
    return _h_glm_like(cmd, sp_fn="cloglog", display_name="cloglog")


def _h_xtabond_family(cmd: StataCommand, *, sp_kind: str) -> Dict[str, Any]:
    """Common scaffold for ``xtabond`` / ``xtdpdsys`` (Arellano-Bond /
    Blundell-Bond difference / system GMM) → ``sp.xtabond`` /
    ``sp.xtdpdsys``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error(f"{sp_kind} requires an outcome variable", command=sp_kind)
    # sp.xtdpdsys reproduces Stata's xtdpdsys by default (exogenous regressors
    # in the differenced equation, h(2)); the translation maps straight onto it.
    panel_id = cmd.options.get("i") or cmd.options.get("id") or "<panel_id>"
    args: Dict[str, Any] = {
        "y": y,
        "x": xs,
        "id": panel_id if panel_id != "<panel_id>" else None,
        "twostep": "twostep" in cmd.options,
        "robust": "robust" in cmd.options
        or _opt_matches(cmd.options.get("vce"), "robust"),
    }
    lost: List[str] = []
    notes: List[str] = []
    panel_time = cmd.options.get("t") or cmd.options.get("time")
    if panel_time:
        args["time"] = panel_time
    lags_opt = cmd.options.get("lags")
    if lags_opt:
        try:
            args["lags"] = int(lags_opt)
        except (TypeError, ValueError):
            lost.append("lags")
            notes.append(f"lags({lags_opt}) is not an integer.")
    if panel_id == "<panel_id>":
        notes.append(
            "Stata's `xtset id [t]` set the panel id; replace "
            "<panel_id> with your unit-id column."
        )
    code_pairs = [
        "data=df",
        f"y={y!r}",
        f"x={xs!r}",
    ]
    if args["id"]:
        code_pairs.append(f"id={args['id']!r}")
    if panel_time:
        code_pairs.append(f"time={panel_time!r}")
    if "lags" in args:
        code_pairs.append(f"lags={args['lags']}")
    if args["twostep"]:
        code_pairs.append("twostep=True")
    # Stata's xtabond has a constant, which also counts in the residual
    # variance behind the one-step standard errors; sp.xtabond's default has none
    noconstant = "noconstant" in cmd.options
    if noconstant or sp_kind == "xtabond":
        args["constant"] = not noconstant
        code_pairs.append(f"constant={not noconstant}")
    # written out: the sp default is robust=True, Stata's is not
    code_pairs.append(f"robust={args['robust']}")
    python = f"sp.{sp_kind}({', '.join(code_pairs)})"
    out = _emit(sp_kind, args, python, notes)
    out["untranslated_options"] = lost
    return out


def _h_xtabond(cmd: StataCommand) -> Dict[str, Any]:
    return _h_xtabond_family(cmd, sp_kind="xtabond")


def _h_xtdpdsys(cmd: StataCommand) -> Dict[str, Any]:
    return _h_xtabond_family(cmd, sp_kind="xtdpdsys")


def _h_bunching(cmd: StataCommand) -> Dict[str, Any]:
    """``bunching y, c(0) bw(0.05)`` → ``sp.bunching``. Chetty-style
    bunching estimators (Saez 2010, Kleven-Waseem 2013)."""
    if not cmd.varlist:
        return _emit_error(
            "bunching requires a running-variable column", command="bunching"
        )
    running_var = cmd.varlist[0]
    cutoff = cmd.options.get("c", "0")
    try:
        threshold = float(cutoff) if cutoff is not None else 0.0
    except (TypeError, ValueError):
        threshold = 0.0
    bandwidth = cmd.options.get("bw") or cmd.options.get("bandwidth")
    # sp.bunching takes running_var / threshold / bin_width — matching its
    # signature so the payload runs.
    args: Dict[str, Any] = {"running_var": running_var, "threshold": threshold}
    if bandwidth:
        try:
            args["bin_width"] = float(bandwidth)
        except (TypeError, ValueError):
            pass
    code_pairs = ["data=df", f"running_var={running_var!r}", f"threshold={threshold}"]
    if "bin_width" in args:
        code_pairs.append(f"bin_width={args['bin_width']}")
    python = f"sp.bunching({', '.join(code_pairs)})"
    return _emit("bunching", args, python)


def _h_mi_estimate(cmd: StataCommand) -> Dict[str, Any]:
    """``mi estimate: <inner_command>`` → multiple-imputation wrapper.

    We don't try to translate Stata's nested ``mi estimate: reg y x``
    grammar; we just emit a hint pointing the agent at sp.mi_estimate
    and ask them to fit the underlying model first.
    """
    notes = [
        "Stata's `mi estimate: <cmd>` wraps an inner command — "
        "translate the inner command first, then wrap with "
        "sp.mi_estimate(model_fn, data=df_imputed_list)."
    ]
    return _emit(
        "mi_estimate",
        {"hint": "translate inner command first"},
        "# sp.mi_estimate wraps a sequence of fits — see docs.",
        notes,
    )


_BOOTTEST_WEIGHTS = ("rademacher", "webb", "mammen")


def _h_boottest(cmd: StataCommand) -> Dict[str, Any]:
    """``boottest x [= c], reps(999) weight(webb)`` -> ``sp.wild_cluster_boot``.

    ``boottest`` tests a coefficient of the regression before it with the
    wild cluster bootstrap, null imposed (Roodman, MacKinnon, Nielsen and
    Webb 2019). ``sp.wild_cluster_boot`` is that test: same restricted
    residuals, same symmetric p-value, the Rademacher draws enumerated when
    there are fewer of them than replications.
    """
    tokens = [t for t in cmd.varlist if t != ","]
    # `x`, `x = c` and `x=c` (one token) are the same hypothesis
    stated = re.fullmatch(
        r"([^\W\d][\w.]*)(?:=([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?))?",
        re.sub(r"\s*=\s*", "=", " ".join(tokens)),
    )
    if stated is None:
        return _emit_error(
            "boottest: only a single-coefficient hypothesis is translated: "
            "`boottest x` or `boottest x = c`.",
            command="boottest",
            suggestions=[],
        )
    variable = stated.group(1)
    h0 = float(stated.group(2)) if stated.group(2) else 0.0
    args: Dict[str, Any] = {"variable": variable}
    lost: List[str] = []
    notes: List[str] = []
    cluster = cmd.options.get("cluster") or _vce_cluster(cmd)
    bootcluster = cmd.options.get("bootcluster")
    if cluster and len(cluster.split()) == 1:
        args["cluster"] = cluster.split()[0]
    elif cluster:
        lost.append("cluster")
        notes.append("Multiway clustering in boottest is not translated.")
    if bootcluster is not None:
        named = bootcluster.split()
        if "cluster" not in args and len(named) == 1:
            # one bootstrap cluster and no cluster(): the estimation
            # command's own, or this one (checked when the line is run)
            args["cluster"] = named[0]
        elif named != [args.get("cluster")]:
            lost.append("bootcluster")
            notes.append(
                "bootcluster() differs from the error cluster (the "
                "subcluster bootstrap); sp.subcluster_wild_bootstrap does "
                "that."
            )
    reps = cmd.options.get("reps")
    if reps is not None:
        try:
            args["n_boot"] = int(reps)
        except (TypeError, ValueError):
            lost.append("reps")
    weight = cmd.options.get("weight")
    if weight is not None:
        head = weight.split()[0].lower() if weight.split() else ""
        if head in _BOOTTEST_WEIGHTS:
            args["weight_type"] = head
        else:
            lost.append("weight")
            notes.append(
                f"weight({weight}) is not one sp.wild_cluster_boot has "
                "(rademacher, webb, mammen)."
            )
    seed = cmd.options.get("seed")
    if seed is not None:
        try:
            args["seed"] = int(seed)
            notes.append(
                "The seed fixes the draws within StatsPAI; they are not "
                "Stata's draws. With few clusters the Rademacher weights "
                "are enumerated and the p-value is exact on both sides."
            )
        except (TypeError, ValueError):
            lost.append("seed")
    level = cmd.options.get("level")
    if level is not None:
        try:
            args["alpha"] = round(1 - float(level) / 100, 10)
        except (TypeError, ValueError):
            lost.append("level")
    if h0:
        args["h0"] = h0
    if "noci" not in cmd.options:
        # boottest prints the confidence set obtained by inverting the test
        args["confidence_set"] = True
    notes.append(
        "sp.wild_cluster_boot takes the fitted regression as its first "
        "argument — pipe the previous estimator's result. The confidence "
        "set boottest prints is ci_inverted (ci_boot is the percentile-t "
        "interval); boottest interpolates its endpoints on a grid, so they "
        "can differ by up to about 2% of a standard error."
    )
    if "cluster" not in args and "cluster" not in lost:
        notes.append(
            "cluster= is the cluster variable of the estimation command; "
            "sp.stata takes it from the regression before."
        )
    pairs = ["result", "data=df"] + [f"{k}={v!r}" for k, v in args.items()]
    out = _emit(
        "wild_cluster_boot", args, f"sp.wild_cluster_boot({', '.join(pairs)})", notes
    )
    out["untranslated_options"] = lost
    return out


def _h_newey(cmd: StataCommand) -> Dict[str, Any]:
    """``newey y x, lag(4)`` -> ``sp.regress(..., robust='hac', hac_lags=4,
    hac_small=True)``: OLS with Newey-West standard errors, which Stata
    scales by N/(N-K)."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("newey requires an outcome variable", command="newey")
    raw = cmd.options.get("lag")
    try:
        lag = int(str(raw).strip())
    except (TypeError, ValueError):
        return _emit_error(
            "newey requires lag(#), the number of autocovariances",
            command="newey",
            suggestions=[],
        )
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {
        "formula": formula,
        "robust": "hac",
        "hac_lags": lag,
        "hac_small": True,
    }
    unit, time = cmd.options.get("i"), cmd.options.get("t")
    notes: List[str] = []
    if unit and time:
        # panel data: autocovariances within units, at exact time lags,
        # with or without gaps, which is what `force` permits
        "force" in cmd.options
        args["hac_panel"] = [unit, time]
        python = (
            f"sp.regress({formula!r}, robust='hac', hac_lags={lag}, "
            f"hac_small=True, hac_panel={[unit, time]!r}, data=df)"
        )
        semantics = [
            "newey on xtset data takes the autocovariances within panels; "
            "hac_panel= does the same and does not need sorted rows."
        ]
        return _emit("regress", args, python, notes, semantics=semantics)
    python = (
        f"sp.regress({formula!r}, robust='hac', hac_lags={lag}, "
        "hac_small=True, data=df)"
    )
    semantics = [
        "Rows are taken in the DataFrame's order; sort by the time variable "
        "of `tsset` first. newey refuses a series with gaps unless `force` "
        "is given; the sp call does not check."
    ]
    # `force` is left unread on purpose: without the panel declaration the
    # call above does not do what it asks, and the option is reported as
    # untranslated. dict.__contains__ looks without marking it as read.
    if dict.__contains__(cmd.options, "force"):
        notes.append(
            "`force` is how newey is run on panel data. If the data are "
            "`xtset <panel_id> <time>`, add hac_panel=('<panel_id>', "
            "'<time>') so that lags do not run from one panel into the next."
        )
    return _emit("regress", args, python, notes, semantics=semantics)


def _h_xtfmb(cmd: StataCommand) -> Dict[str, Any]:
    """``xtfmb y x [, lag(#)]`` -> ``sp.fama_macbeth(..., time=, lags=)``.

    The cross-sections are the periods of ``xtset``; the panel variable
    plays no part in the estimator.
    """
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("xtfmb requires an outcome variable", command="xtfmb")
    formula = _build_formula(y, xs)
    cmd.options.get("i")  # the unit of xtset; Fama-MacBeth does not use it
    time = cmd.options.get("t") or "<time>"
    args: Dict[str, Any] = {"formula": formula, "time": time}
    raw = cmd.options.get("lag")
    if raw is not None:
        try:
            args["lags"] = int(str(raw).strip())
        except ValueError:
            return _emit_error(f"xtfmb: lag({raw}) is not an integer", command="xtfmb")
    pairs = [repr(formula), "data=df"] + [
        f"{k}={v!r}" for k, v in args.items() if k != "formula"
    ]
    notes: List[str] = []
    if time == "<time>":
        notes.append(
            "Couldn't recover the time variable from this command alone "
            "(Stata's `xtset <panel_id> <time>` lives in another line). "
            "Replace <time> with the period column."
        )
    semantics = [
        "With lag() xtfmb sets the covariances between coefficients to "
        "zero; sp.fama_macbeth keeps the Newey-West ones. The standard "
        "errors are the same, joint tests are not.",
        "The constant is reported as `Intercept`, Stata's `_cons`.",
    ]
    return _emit(
        "fama_macbeth",
        args,
        f"sp.fama_macbeth({', '.join(pairs)})",
        notes,
        semantics=semantics,
    )


def _h_robreg(cmd: StataCommand) -> Dict[str, Any]:
    """``robreg m|s|mm y x [, efficiency() k() bp() biweight]`` (Jann) ->
    ``sp.robreg``. The M estimator's LAD start and fixed scale are
    written out; they are not sp.robreg's defaults."""
    if not cmd.varlist or cmd.varlist[0] not in ("m", "s", "mm"):
        sub = cmd.varlist[0] if cmd.varlist else ""
        return _emit_error(
            f"robreg {sub}: only the m, s and mm estimators have an "
            "sp.robreg counterpart (not ls, q, lms, lqs, lts).",
            command="robreg",
            suggestions=[],
        )
    method = cmd.varlist[0]
    y, xs = _split_varlist_y_x(cmd.varlist[1:])
    if y is None:
        return _emit_error("robreg requires an outcome variable", command="robreg")
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {"formula": formula, "method": method}

    def number(name: str) -> Optional[float]:
        raw = cmd.options.get(name)
        if raw is None:
            return None
        return float(str(raw).strip())

    try:
        eff, k, bp = number("efficiency"), number("k"), number("bp")
    except ValueError:
        return _emit_error(
            "robreg: efficiency(), k() and bp() take numbers", command="robreg"
        )
    if method == "m":
        args["psi"] = "bisquare" if "biweight" in cmd.options else "huber"
        "huber" in cmd.options  # the default objective function
        args["init"] = "lad"
        args["scale"] = "fixed"
    if method in ("m", "mm"):
        if k is not None:
            args["tuning"] = k
        elif eff is not None:
            args["efficiency"] = eff / 100.0
    if method in ("s", "mm") and bp is not None:
        args["breakdown"] = bp / 100.0
    if method == "s" and k is not None:
        args["tuning_s"] = k
    pairs = [repr(formula), "data=df"] + [
        f"{key}={value!r}" for key, value in args.items() if key != "formula"
    ]
    semantics = [
        "The constant is reported as `Intercept`, Stata's `_cons`.",
        "The S step is a random search on both sides; the estimates agree "
        "when both reach the global minimum of the scale.",
    ]
    if method == "m":
        semantics.append(
            "robreg m takes its scale from the LAD residuals that are not "
            "exactly zero; sp.robreg leaves out the p interpolated points. "
            "The two can differ by one order statistic."
        )
    return _emit("robreg", args, f"sp.robreg({', '.join(pairs)})", semantics=semantics)


def _h_dfuller(cmd: StataCommand) -> Dict[str, Any]:
    """``dfuller y, lags(4) trend`` -> ``sp.unitroot(df, 'y', test='adf')``."""
    if len(cmd.varlist) != 1:
        return _emit_error(
            "dfuller takes one variable", command="dfuller", suggestions=[]
        )
    args: Dict[str, Any] = {"y": cmd.varlist[0], "test": "adf", "lags": 0}
    raw = cmd.options.get("lags")
    if raw is not None:
        try:
            args["lags"] = int(str(raw).strip())
        except ValueError:
            return _emit_error(
                f"dfuller: lags({raw}) is not an integer", command="dfuller"
            )
    if "trend" in cmd.options:
        args["trend"] = "ct"
    elif "noconstant" in cmd.options:
        args["trend"] = "n"
    # `drift` changes the null distribution (a t distribution): left unread,
    # so it is reported as untranslated.
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    semantics = [
        "The series is read in the DataFrame's row order; sort by the time "
        "variable of `tsset` first.",
        "The statistic is Stata's. Critical values are MacKinnon's response "
        "surface, not the interpolated Fuller table dfuller prints, so they "
        "differ in the second decimal; the p-value is MacKinnon's, as "
        "Stata's.",
    ]
    return _emit("unitroot", args, f"sp.unitroot(df, {kw})", semantics=semantics)


_TTEST_EQ = re.compile(r"([^\W\d]\w*)\s*={1,2}\s*(\S+)")


def _stata_probability(text: str) -> Optional[float]:
    """``0.3`` or ``1/2``, as Stata accepts for a probability."""
    parts = text.split("/")
    try:
        value = float(parts[0]) / float(parts[1]) if len(parts) == 2 else float(text)
    except (ValueError, ZeroDivisionError):
        return None
    return value if 0 < value < 1 else None


def _h_bitest(cmd: StataCommand) -> Dict[str, Any]:
    """``bitest z == 0.3`` -> ``sp.bitest(df, "z", p=0.3)``."""
    eq = _TTEST_EQ.fullmatch(" ".join(cmd.varlist).strip())
    prob = _stata_probability(eq.group(2)) if eq else None
    if eq is None or prob is None:
        return _emit_error(
            "bitest: expected `bitest varname == #p` with 0 < #p < 1",
            command="bitest",
            suggestions=[],
        )
    args: Dict[str, Any] = {"y": eq.group(1), "p": prob}
    return _emit("bitest", args, f"sp.bitest(df, {eq.group(1)!r}, p={prob!r})")


def _h_bitesti(cmd: StataCommand) -> Dict[str, Any]:
    """``bitesti 41 25 1/2`` -> ``sp.bitest(n=41, successes=25, p=0.5)``."""
    tokens = list(cmd.varlist)
    prob = _stata_probability(tokens[2]) if len(tokens) == 3 else None
    try:
        n, k = int(tokens[0]), int(tokens[1])
    except (ValueError, IndexError):
        prob = None
        n = k = 0
    if prob is None or not 0 <= k <= n or n < 1:
        return _emit_error(
            "bitesti: expected `bitesti #N #successes #p` with 0 < #p < 1",
            command="bitesti",
            suggestions=[],
        )
    args: Dict[str, Any] = {"n": n, "successes": k, "p": prob}
    return _emit("bitest", args, f"sp.bitest(n={n}, successes={k}, p={prob!r})")


def _h_ttest(cmd: StataCommand) -> Dict[str, Any]:
    """``ttest y == 5`` / ``ttest y, by(g) unequal`` / ``ttest y == x`` ->
    ``sp.ttest``."""
    text = " ".join(cmd.varlist).strip()
    args: Dict[str, Any] = {}
    eq = _TTEST_EQ.fullmatch(text)
    two_samples = False
    if eq:
        args["y"] = eq.group(1)
        try:
            args["mu"] = float(eq.group(2))
        except ValueError:
            args["other"] = eq.group(2)
            if "unpaired" in cmd.options:
                args["paired"] = False
                two_samples = True
    elif len(cmd.varlist) == 1 and cmd.options.get("by"):
        args["y"] = cmd.varlist[0]
        args["by"] = str(cmd.options["by"]).split()[0]
        two_samples = True
        cmd.options.get("unpaired")  # by() groups are unpaired already
    else:
        return _emit_error(
            "ttest: expected `ttest y == #`, `ttest y, by(group)` or "
            "`ttest y == x [, unpaired]`",
            command="ttest",
            suggestions=[],
        )
    if two_samples:
        # only meaningful for two independent samples; elsewhere they stay
        # unread and are reported as untranslated
        if "welch" in cmd.options:
            args["welch"] = True
        elif "unequal" in cmd.options:
            args["unequal"] = True
        cmd.options.get("unequal")
    level = cmd.options.get("level")
    if level is not None:
        try:
            args["alpha"] = round(1 - float(level) / 100, 10)
        except (TypeError, ValueError):
            return _emit_error(
                f"ttest: level({level}) is not a number", command="ttest"
            )
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit("ttest", args, f"sp.ttest(df, {kw})")


# ---------------------------------------------------------------------------
# Command dispatch table
# ---------------------------------------------------------------------------

#: Map Stata command name (lower-case, full form) → handler. Aliases
#: (Stata's own abbreviations: ``reg`` for ``regress``) are added
#: explicitly to keep the dispatch O(1) instead of running prefix
#: matching at lookup time.
STATA_COMMAND_MAP: Dict[str, Handler] = {
    # Tier 1 — flagship 8 (60% of econ workflows)
    "regress": _h_regress,
    "reg": _h_regress,
    "xtreg": _h_xtreg,
    "xtgee": _h_xtgee,
    "boxcox": _h_boxcox,
    "qreg": _h_qreg,
    "reghdfe": _h_reghdfe,
    "areg": _h_areg,
    "ivreg2": _h_ivreg2,
    "ivregress": _h_ivreg2,  # close-enough mapping
    "ivreg": _h_ivreg2,  # pre-Stata-10 syntax, still common in teaching files
    "ivreghdfe": _h_ivreghdfe,
    "csdid": _h_csdid,
    "didregress": _h_didregress,
    "xtdidregress": _h_didregress,
    "did_imputation": _h_did_imputation,
    "synth": _h_synth,
    "sdid": _h_sdid,
    "mediate": _h_mediate,
    "bacondecomp": _h_bacondecomp,
    "rdrobust": _h_rdrobust,
    "rdbwselect": _h_rdbwselect,
    # Tier 2 — follow-on commands (push coverage to ~85%)
    "probit": _h_probit,
    "logit": _h_logit,
    "poisson": _h_poisson,
    "nbreg": _h_nbreg,
    "xtnbreg": _h_xtnbreg,
    "tobit": _h_tobit,
    "ivprobit": _h_ivprobit,
    "ivtobit": _h_ivprobit,
    "ivpoisson": _h_ivpoisson,
    "etpoisson": _h_etpoisson,
    "streg": _h_streg,
    "heckman": _h_heckman,
    "truncreg": _h_truncreg,
    "glm": _h_glm,
    "rdplot": _h_rdplot,
    "rddensity": _h_rddensity,
    "teffects": _h_teffects,
    "psmatch2": _h_psmatch2,
    "table": _h_table,
    "margins": _h_margins,
    "marginsplot": _h_marginsplot,
    "contrast": _h_contrast,
    "test": _h_test,
    "testparm": _h_testparm,
    "nlcom": _h_nlcom,
    "lincom": _h_lincom,
    "xtset": _h_xtset,
    "tsset": _h_xtset,
    # Tier 3 — long-tail (8 handlers)
    "ppmlhdfe": _h_ppmlhdfe,
    "mlogit": _h_mlogit,
    "oprobit": _h_oprobit,
    "ologit": _h_ologit,
    "cloglog": _h_cloglog,
    "xtabond": _h_xtabond,
    "xtdpdsys": _h_xtdpdsys,
    "bunching": _h_bunching,
    "mi": _h_mi_estimate,  # ``mi estimate: <inner>`` — we get the head
    "boottest": _h_boottest,
    "summarize": _h_summarize,
    "sum": _h_summarize,
    "su": _h_summarize,
    "sum2docx": _h_summarize,
    "tabstat": _h_tabstat,
    "correlate": _h_correlate,
    "pwcorr": _h_correlate,
    "ttest": _h_ttest,
    "bitest": _h_bitest,
    "bitesti": _h_bitesti,
    "dfuller": _h_dfuller,
    "newey": _h_newey,
    "xtfmb": _h_xtfmb,
    "robreg": _h_robreg,
}


#: Stata lets a command be cut down to its documented minimal abbreviation
#: (``regress`` to ``reg``, ``summarize`` to ``su``). ``full name -> shortest
#: accepted length``; only commands whose abbreviation rule is in the Stata
#: manual entry are listed.
_COMMAND_ABBREVIATIONS: Dict[str, int] = {
    "regress": 3,
    "summarize": 2,
    "correlate": 3,
    "probit": 4,
    "logit": 4,
    "poisson": 3,
    "tobit": 3,
    "test": 2,
}


def _resolve_command(name: str) -> str:
    """Expand a Stata command abbreviation; unknown names pass through."""
    if name in STATA_COMMAND_MAP:
        return name
    for full, shortest in _COMMAND_ABBREVIATIONS.items():
        if shortest <= len(name) < len(full) and full.startswith(name):
            return full
    return name


def _coerce_scalar(s: str) -> Any:
    """Convert ``"123"`` / ``"1.5"`` / ``"USA"`` to int / float / str."""
    s = s.strip().strip('"').strip("'")
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Semantic normalisation shared by every handler
# ---------------------------------------------------------------------------
#
# The handlers were written against plain varlists. Two pieces of ordinary
# Stata grammar used to pass through verbatim -- factor-variable notation
# (``i.g``, ``c.x#c.x``) and the weight clause (``[aw=w]``) -- and ended up
# inside the formula with ``ok=True``, i.e. a confident but broken
# translation. They are now translated or refused before any handler runs.

_WEIGHT_RE = re.compile(
    r"\[\s*(aw|aweights?|pw|pweights?|fw|fweights?|iw|iweights?)\s*=\s*"
    r"([^\W\d]\w*)\s*\]",
    re.I,
)
_TS_OP_RE = re.compile(r"^(?:[LDFS]\d*|[LDF]\([^)]*\))\.[^\W\d]", re.I)
#: Tokens that use factor-variable syntax (anything else -- plain names,
#: lincom / test expressions -- passes through untouched).
_FV_RE = re.compile(r"^(?:i|c|ibn|ib\d+|\d+)\.(?:[^\W\d]|\()|#", re.I)


def _fv_part(tok: str) -> Optional[str]:
    """One factor-variable component -> formula syntax (None: unsupported)."""
    m = re.fullmatch(r"i\.([^\W\d]\w*)", tok)
    if m:
        return f"C({m.group(1)})"
    m = re.fullmatch(r"ib(\d+)\.([^\W\d]\w*)", tok)
    if m:
        return f"C({m.group(2)}, Treatment({m.group(1)}))"
    m = re.fullmatch(r"ibn\.([^\W\d]\w*)", tok)
    if m:
        return f"C({m.group(1)})"
    m = re.fullmatch(r"c\.([^\W\d]\w*)", tok)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(\d+)\.([^\W\d]\w*)", tok)
    if m:
        # 1.post: the indicator of that level, as a number so that it stays
        # one column inside an interaction.
        # `0 * u` keeps a missing u missing: Stata drops the row, and
        # `u == 1` alone would be false there
        return f"I(1 * ({m.group(2)} == {m.group(1)}) + 0 * {m.group(2)})"
    if re.fullmatch(r"[^\W\d]\w*", tok):
        return tok
    return None


def _fv_crossed(tok: str) -> Optional[str]:
    """A component of ``a#b`` / ``a##b``: a variable written without a
    prefix there is a factor (``i.a``), not a continuous regressor."""
    if re.fullmatch(r"[^\W\d]\w*", tok):
        return f"C({tok})"
    return _fv_part(tok)


def _fv_level_one(raw: List[str]) -> Optional[Tuple[str, str]]:
    """``[i.f, 1.d]`` (either order; ``ibn.f`` / bare ``f`` too) ->
    ``(f, d)``; None for anything else."""
    if len(raw) != 2:
        return None
    for fac, lev in (raw, raw[::-1]):
        mf = re.fullmatch(r"(?:i\.|ibn\.)?([^\W\d]\w*)", fac)
        ml = re.fullmatch(r"1\.([^\W\d]\w*)", lev)
        if mf and ml and mf.group(1) != ml.group(1):
            return mf.group(1), ml.group(1)
    return None


def _fv_token(tok: str) -> Optional[str]:
    """A varlist token in factor-variable notation -> formula syntax."""
    if "##" in tok:
        # a##b##c is the full factorial: every main effect, every two-way
        # product and the three-way one. Each subset goes through the '#'
        # rule, which keeps c.x##c.x as x + I(x**2) (x*x would collapse to
        # x in the formula language).
        raw = tok.split("##")
        terms: List[str] = []
        for size in range(1, len(raw) + 1):
            for combo in itertools.combinations(raw, size):
                t = _fv_token("#".join(combo)) if size > 1 else _fv_crossed(combo[0])
                if t is None:
                    return None
                if t not in terms:
                    terms.append(t)
        return " + ".join(terms)
    if "#" in tok:
        raw = tok.split("#")
        # `i.f#1.d` (also `ibn.f#1.d`, `f#1.d`, `1.d#i.f`): Stata builds one
        # column per level of f, every level kept, each the indicator of that
        # level times the indicator d == 1. With d a 0/1 column that is
        # C(f):d, which both formula grammars code with every level of f
        # (the note in _rewrite_factor_vars says so). Other levels (`2.d`)
        # and longer products keep the refusal below.
        lone = _fv_level_one(raw)
        if lone is not None:
            return f"C({lone[0]}):{lone[1]}"
        # In `a#b` a variable without a prefix is a factor (i.a). Next to a
        # single level (`treat#1.pre`) Stata then builds one column per level
        # of `a`, which a product of two columns does not reproduce.
        if any(re.fullmatch(r"\d+\.[^\W\d]\w*", t) for t in raw) and any(
            re.fullmatch(r"(?:i\.|ibn\.)?[^\W\d]\w*", t) for t in raw
        ):
            return None
        parts: List[str] = []
        powers: Dict[str, int] = {}
        for r in raw:
            part = _fv_crossed(r)
            if part is None:
                return None
            if part in powers:
                # c.x#c.x is the square of x (x:x would collapse to x); a
                # factor crossed with itself is the factor.
                if r.startswith("c."):
                    powers[part] += 1
                continue
            powers[part] = 1
            parts.append(part)
        return ":".join(p if powers[p] == 1 else f"I({p}**{powers[p]})" for p in parts)
    return _fv_part(tok)


_VARLIST_RANGE = re.compile(r"^([^\W\d]\w*)-([^\W\d]\w*)$")
_NAME = re.compile(r"[^\W\d]\w*$")


def _tokenise_head(text: str) -> List[str]:
    """Split a command's varlist into tokens, equation punctuation apart.

    A parenthesis that opens an *equation* -- ``(d = z1 z2)``,
    ``(y x1 x2) (treat)`` -- becomes a token of its own, as do the ``=`` and
    ``,`` inside it and the closing parenthesis, so ``(y x)(treat)`` and
    ``(d=z)`` read the same as their spaced-out spellings. A parenthesis
    attached to what precedes it belongs to that token and is kept whole,
    blanks included: ``cigsale(1988)``, ``beer(1984(1)1988)``,
    ``c.(x x2)``, ``d##c.(x x2)#i.g`` -- unless it holds an ``=`` or is
    followed directly by another parenthesis, which only an equation is.
    """
    tokens: List[str] = []
    cur: List[str] = []
    eq_depth = 0
    i, n = 0, len(text)
    # where each parenthesis closes (the end of the text when it does not)
    closes: Dict[int, int] = {}
    opened: List[int] = []
    for k, ch in enumerate(text):
        if ch == "(":
            opened.append(k)
        elif ch == ")" and opened:
            closes[opened.pop()] = k

    def flush() -> None:
        if cur:
            tokens.append("".join(cur))
            cur.clear()

    while i < n:
        ch = text[i]
        if ch.isspace():
            flush()
        elif ch == "(":
            j = closes.get(i, n)
            # A parenthesis glued to a name is still an equation when it
            # holds an `=` (``x(d=z)``) or another one follows it directly
            # (``psmatch(y)(treat x)``).
            glued_equation = text.find("=", i, j) >= 0 or text[j + 1 : j + 2] == "("
            if cur and not glued_equation:
                # attached: copy through the matching parenthesis
                cur.append(text[i : j + 1])
                i = j
            else:
                flush()
                tokens.append("(")
                eq_depth += 1
        elif ch == ")" and eq_depth > 0:
            flush()
            tokens.append(")")
            eq_depth -= 1
        elif ch in "=," and eq_depth > 0:
            flush()
            tokens.append(ch)
        else:
            cur.append(ch)
        i += 1
    flush()
    return _join_spaced_ranges(tokens)


def _join_spaced_ranges(tokens: List[str]) -> List[str]:
    """``a - b`` (and ``a -b``, ``a- b``) is the varlist range ``a-b``."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if (
            tok == "-"
            and out
            and nxt is not None
            and _NAME.match(out[-1])
            and _NAME.match(nxt)
        ):
            out[-1] = f"{out[-1]}-{nxt}"
            i += 2
            continue
        if (
            tok.endswith("-")
            and _NAME.match(tok[:-1] or "-")
            and nxt
            and _NAME.match(nxt)
        ):
            out.append(tok + nxt)
            i += 2
            continue
        if (
            tok.startswith("-")
            and _NAME.match(tok[1:] or "-")
            and out
            and _NAME.match(out[-1])
        ):
            out[-1] = out[-1] + tok
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


_FV_GROUP = re.compile(r"^((?:i|c|ibn|ib\d+)\.)\((.*)\)$", re.I | re.S)


def _split_fv_operators(tok: str) -> Tuple[List[str], List[str]]:
    """Split a factor-variable term on ``#`` / ``##`` outside parentheses."""
    parts: List[str] = []
    ops: List[str] = []
    depth, start, i = 0, 0, 0
    while i < len(tok):
        ch = tok[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "#" and depth == 0:
            op = "##" if tok[i : i + 2] == "##" else "#"
            parts.append(tok[start:i])
            ops.append(op)
            i += len(op)
            start = i
            continue
        i += 1
    parts.append(tok[start:])
    return parts, ops


def _expand_prefixed_list(
    text: str, columns: Optional[Sequence[str]]
) -> Tuple[Optional[str], List[str]]:
    """``c.x1-x9 i.g`` -> ``['c.x1', ..., 'c.x9', 'i.g']``: in a
    parenthesised list each term keeps its own operator, and a range takes
    the operator of its first variable."""
    out: List[str] = []
    for item in _join_spaced_ranges(text.split()):
        m = re.fullmatch(r"((?:i|c|ibn|ib\d+)\.)?(.+)", item, re.I)
        prefix, rest = (m.group(1) or "", m.group(2)) if m else ("", item)
        err, names = _expand_abbreviations([rest], columns)
        if err is not None:
            return err, []
        if not names or not all(_NAME.match(nm) for nm in names):
            return f"factor-variable term {item!r} is not translated", []
        out.extend(prefix + nm for nm in names)
    return None, out


def _expand_fv_groups(
    tok: str, columns: Optional[Sequence[str]]
) -> Tuple[Optional[str], List[str]]:
    """Distribute grouped factor notation over its varlist.

    ``c.(x x2)`` is ``c.x c.x2``; ``d##c.(x x2)`` is
    ``d c.x c.x2 d#c.x d#c.x2`` and ``c.(a b)#i.g`` is ``c.a#i.g c.b#i.g``,
    in Stata's order (main effects first). The varlist inside a group may
    use ranges and wildcards, expanded against ``columns``.
    """
    if "(" not in tok:
        return None, [tok]
    parts, ops = _split_fv_operators(tok)
    choices: List[List[str]] = []
    for part in parts:
        m = _FV_GROUP.match(part)
        if not m:
            bare = re.fullmatch(r"\((.*)\)", part, re.S)
            if bare:
                # a list of terms that carry their own prefix:
                # (c.x1-x9) is c.x1 c.x2 ... c.x9
                err, terms = _expand_prefixed_list(bare.group(1), columns)
                if err is not None:
                    return err, [tok]
                choices.append(terms)
                continue
            if "(" in part:
                return f"factor-variable term {tok!r} is not translated", [tok]
            choices.append([part])
            continue
        inner = _join_spaced_ranges(m.group(2).split())
        err, names = _expand_abbreviations(inner, columns)
        if err is not None:
            return err, [tok]
        if not names or not all(_NAME.match(nm) for nm in names):
            return f"factor-variable term {tok!r} is not translated", [tok]
        choices.append([m.group(1) + nm for nm in names])
    if len(parts) == 1:
        return None, choices[0]
    if len(parts) > 2 and "##" in ops:
        return f"factor-variable term {tok!r} is not translated", [tok]
    out: List[str] = []
    if ops == ["##"]:
        for side in choices:
            # a main effect of `d##c.(x x2)`: d without a prefix is a factor
            out.extend("i." + t if _NAME.match(t) else t for t in side)

    for combo in itertools.product(*choices):
        out.append("#".join(combo))
    # a##b with one variable a side keeps its own compact translation
    if ops == ["##"] and all(len(c) == 1 for c in choices):
        return None, ["##".join(c[0] for c in choices)]
    seen: List[str] = []
    for term in out:
        if term not in seen:
            seen.append(term)
    return None, seen


def _expand_abbreviations(
    toks: List[str], columns: Optional[Sequence[str]]
) -> Tuple[Optional[str], List[str]]:
    """Expand Stata varlist wildcards (``x*``, ``x?``) and ranges (``a-b``).

    They name columns of the dataset, so they can only be expanded against
    it: ``*`` / ``~`` match any run of characters and ``?`` one character,
    in dataset order; ``a-b`` is every column from ``a`` to ``b``. Without
    ``columns`` they are refused -- left in place, ``t2pre*`` reads as an
    interaction in a formula, a confident but wrong translation.
    """
    import fnmatch

    out: List[str] = []
    for tok in toks:
        rng = _VARLIST_RANGE.match(tok)
        wild = any(ch in tok for ch in "*?~") and not tok.startswith("(")
        if not (rng or wild):
            out.append(tok)
            continue
        if columns is None:
            return (
                f"varlist abbreviation {tok!r} names dataset columns; pass "
                "columns=list(df.columns) to expand it (sp.stata does), or "
                "list the variables",
                toks,
            )
        cols = [str(c) for c in columns]
        if rng:
            a, b = rng.group(1), rng.group(2)
            if a not in cols or b not in cols or cols.index(a) > cols.index(b):
                return f"varlist range {tok!r} does not match the dataset order", toks
            out.extend(cols[cols.index(a) : cols.index(b) + 1])
            continue
        pattern = tok.replace("~", "*")
        hits = [c for c in cols if fnmatch.fnmatchcase(c, pattern)]
        if not hits:
            return f"varlist wildcard {tok!r} matches no column", toks
        out.extend(hits)
    return None, out


#: Commands whose arguments are variables and nothing else, so that a word
#: which is not a column can only be an abbreviated variable name.
_VARLIST_COMMANDS = frozenset(
    {
        "regress", "logit", "probit", "poisson", "nbreg", "tobit", "newey",
        "qreg", "ivregress", "ivreg2", "ivreghdfe", "reghdfe", "areg", "xtreg",
        "xtgee", "boxcox",
        "ologit", "oprobit", "mlogit", "summarize", "correlate", "pwcorr",
        "teffects", "psmatch2", "heckman", "truncreg", "etregress", "prais",
        "cnsreg", "pca", "factor", "intreg", "rreg", "tpoisson", "zip",
        "hetprobit", "betareg", "heckprobit", "clogit", "xtlogit",
        "mprobit", "oaxaca", "sqreg",
    }
)  # fmt: skip

#: Options whose value is a varlist (``select(z1 z2)``, ``treat(d = z)``,
#: ``vce(cluster id)``) whatever the command: a word in them that is not a
#: column can only be an abbreviated variable name.
_VARLIST_OPTIONS = ("select", "treat", "cluster", "absorb", "by")


def _takes_varlist(command: str) -> bool:
    """Whether ``command`` (in any spelling: ``reg``, ``su``) is handled by
    the handler of one of the ``_VARLIST_COMMANDS``."""
    handler = STATA_COMMAND_MAP.get(_resolve_command(command))
    return handler is not None and handler in {
        STATA_COMMAND_MAP[c] for c in _VARLIST_COMMANDS if c in STATA_COMMAND_MAP
    }


_FV_NAME = re.compile(r"^((?:(?:i|c|ibn|ib\d+|\d+)\.)?)([^\W\d]\w*)$")


def _unabbreviate(
    toks: List[str], columns: List[str]
) -> Tuple[Optional[str], List[str]]:
    """Spell out abbreviated variable names (``statessq`` for
    ``statessquireindex``).

    Stata accepts any prefix of a variable name that fits one variable
    only, and stops with "ambiguous abbreviation" when it fits several.
    Words that are neither a column nor a prefix of one are left alone for
    the estimator to report.
    """
    known = set(columns)
    out: List[str] = []
    for tok in toks:
        parts = tok.split("#")
        for i, part in enumerate(parts):
            m = _FV_NAME.match(part)
            if m is None or m.group(2) in known:
                continue
            hits = [c for c in columns if c.startswith(m.group(2))]
            if len(hits) > 1:
                return (
                    f"{m.group(2)!r} is an ambiguous abbreviation: it fits "
                    f"{hits[:4]}",
                    toks,
                )
            if hits:
                parts[i] = m.group(1) + hits[0]
        # a##b splits into "a", "", "b": joining restores the operators
        out.append("#".join(parts))
    return None, out


def _unabbreviate_options(
    options: Dict[str, Optional[str]], columns: List[str]
) -> Optional[str]:
    """Spell out abbreviated variable names inside the options that hold a
    varlist, in place. Returns an error for an ambiguous abbreviation."""
    for name in _VARLIST_OPTIONS:
        value = options.get(name)
        if not value:
            continue
        err, words = _unabbreviate(str(value).split(), columns)
        if err is not None:
            return f"{name}(): {err}"
        options[name] = " ".join(words)
    vce = (options.get("vce") or "").split()
    if len(vce) >= 2 and "cluster".startswith(vce[0].lower()) and len(vce[0]) >= 2:
        err, words = _unabbreviate(vce[1:], columns)
        if err is not None:
            return f"vce(): {err}"
        options["vce"] = " ".join([vce[0]] + words)
    return None


def _factor_prefixes(toks: List[str]) -> Tuple[Optional[str], List[str]]:
    """Factor-variable operators beyond ``i.`` / ``ib#.`` / ``ibn.`` / ``c.``.

    ``ib(first).g`` is ``i.g``. ``ib(last).g`` / ``ib(freq).g`` name a level
    of the data, which sp.stata fills in before the line gets here; a line
    on its own cannot. ``i(2 3).g`` (Stata 18 makes the first listed level
    the base and drops the others' indicators) and ``o.x`` (an omitted
    term reported as 0) are refused rather than handed to the formula
    parser.
    """
    out: List[str] = []
    for tok in toks:
        parts = []
        for part in tok.split("#"):
            m = re.fullmatch(r"ib\(\s*first\s*\)\.([^\W\d]\w*)", part, re.I)
            parts.append(f"i.{m.group(1)}" if m else part)
        tok = "#".join(parts)
        if re.search(r"(?:^|#)ib\(\s*(?:last|freq)\s*\)\.", tok, re.I):
            return (
                f"{tok!r}: ib(last). / ib(freq). name a level of the data; "
                "sp.stata fills it in, a line on its own cannot -- write "
                "ib#.var with that level",
                toks,
            )
        if re.search(r"(?:^|#)(?:i|ib)\(", tok) or re.match(r"[^\s(]*\)\.", tok):
            return (
                f"factor-variable level list in {tok!r} (i(numlist).var / "
                "ib(...).var) is not translated; build the indicators with "
                "`generate` and list them",
                toks,
            )
        if re.search(r"(?:^|#)(?:\d+o|o\d*)\.[^\W\d]", tok):
            return (
                f"the omitted operator in {tok!r} (o.var) is not translated; "
                "leave the variable out of the list",
                toks,
            )
        out.append(tok)
    return None, out


def _normalise_command(
    cmd: StataCommand, columns: Optional[Sequence[str]] = None
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Strip the weight clause and translate factor notation in place.

    Returns ``(error, info)``; ``info`` carries ``weight`` = (kind, var) and
    ``semantics`` notes.
    """
    info: Dict[str, Any] = {"weight": None, "semantics": []}
    joined = " ".join(cmd.varlist)
    m = _WEIGHT_RE.search(joined)
    if m:
        info["weight"] = (m.group(1).lower()[:2], m.group(2))
        joined = (joined[: m.start()] + " " + joined[m.end() :]).strip()
    elif "[" in joined:
        return (
            "the weight clause in "
            + repr(joined)
            + " is an expression or an unknown weight type; sp.stata evaluates "
            "a weight expression, a single translated line cannot -- create "
            "the weight as a column first",
            info,
        )
    toks = _tokenise_head(joined)
    err, toks = _factor_prefixes(toks)
    if err is not None:
        return err, info
    err, toks = _expand_abbreviations(toks, columns)
    if err is not None:
        return err, info
    if columns is not None and _takes_varlist(cmd.command):
        err, toks = _unabbreviate(toks, [str(c) for c in columns])
        if err is not None:
            return err, info
    grouped: List[str] = []
    for tok in toks:
        err, pieces = (
            _expand_fv_groups(tok, columns) if _FV_RE.search(tok) else (None, [tok])
        )
        if err is not None:
            return err, info
        grouped.extend(pieces)
    toks = grouped
    out: List[str] = []
    factor_used = False
    info["based"] = based = []  # the terms of i.g / ib#.g, which omit a base
    level_one: List[Tuple[str, str]] = []
    for tok in toks:
        if _TS_OP_RE.match(tok):
            return (
                f"time-series operator {tok!r} is not resolved here. "
                "sp.stata resolves L. / F. / D. on existing variables once "
                "`tsset time` or `xtset id time` has been given; otherwise "
                "create the lag / difference as a column first",
                info,
            )
        if not _FV_RE.search(tok):
            out.append(tok)
            continue
        new = _fv_token(tok)
        if new is None:
            return f"factor-variable term {tok!r} is not translated", info
        factor_used = factor_used or "C(" in new
        based.extend(new.split(" + "))
        if "#" in tok and "##" not in tok and _fv_level_one(tok.split("#")):
            fac, lev = _fv_level_one(tok.split("#"))  # type: ignore[misc]
            level_one.append((tok, lev))
            info["semantics"].append(
                f"{tok} -> C({fac}):{lev}, one column per level of {fac} times "
                f"{lev}: Stata's coding when {lev} is a 0/1 indicator (1.{lev} "
                f"is read as the column {lev}). If {lev} takes other values, "
                f"create the indicator of {lev} == 1 first."
            )
        out.append(new)
    # one ibn.g gives every g of the command its full set of levels
    unbased = {v for tok in toks for v in re.findall(r"(?i)\bibn\.(\w+)", tok)}
    based[:] = [t for t in based if not any(f"C({v}" in t for v in unbased)]
    info["unbased"] = sorted(v for v in unbased if f"C({v})" in out)
    # A product of two factors is coded the way Stata codes it only when
    # the lower-order terms are in the model (a##b, or a b a#b). On its own,
    # `a#b` is one indicator per cell in Stata but a main effect plus nested
    # contrasts in the formula language: the same fit under other
    # coefficients, so `_b[1.a#1.b]` would not be Stata's number.
    # The excluded instruments of `(d = i.a#i.b)` are exempt: only their
    # span enters the estimate, and no coefficient is reported for them.
    err = _fv_cell_error(out)
    if err is not None:
        return err, info
    # With d itself in the model, `d i.f#1.d` is collinear and Stata drops the
    # LAST level of f from the product; both formula grammars drop the first.
    # Same fit, other coefficients, so refuse rather than mislabel them.
    for tok, lev in level_one:
        if lev in out or f"C({lev})" in out:
            return (
                f"factor-variable term {tok!r} next to {lev!r} itself is not "
                f"translated: Stata omits the last level of the product there, "
                f"the formula the first. Drop {lev!r} (the product then has a "
                f"column for every level) or write the levels you want as "
                f"columns",
                info,
            )
    cmd.varlist = out
    if factor_used:
        info["semantics"].append(
            "i.var -> C(var): the base (omitted) level is the lowest one, as "
            "Stata's default; ib#. is mapped to Treatment(#)."
        )
    return None, info


def _fv_cell_error(out: List[str]) -> Optional[str]:
    """Refuse a product of factors whose main effects are not in the model.

    ``out`` is the translated varlist (formula terms, with ``(`` / ``=`` /
    ``)`` marking an instrument equation).
    """
    in_instruments, instruments = False, set()
    for term in out:
        if term == ")":
            in_instruments = False
        elif in_instruments:
            instruments.update(term.split(" + "))
        elif term == "=":
            in_instruments = True
    flat = [t for term in out for t in term.split(" + ")]
    present = {frozenset(t.split(":")) for t in flat}
    for term in flat:
        if term in instruments:
            continue
        pieces = term.split(":")
        factors = [i for i, piece in enumerate(pieces) if piece.startswith("C(")]
        if len(factors) < 2:
            continue
        absent = [
            i for i in factors if frozenset(pieces[:i] + pieces[i + 1 :]) not in present
        ]
        # With one of two main effects in the model (`i.b i.a#i.b`) the
        # formula codes the product as the levels of `a` within each level
        # of `b`: the indicators Stata keeps, one for one. That stops being
        # true when `a` is crossed with a second factor as well (`i.a#i.b
        # i.a#i.c`): the two products overlap and each program drops other
        # cells.
        if len(absent) == 1 and len(pieces) == 2 and len(factors) == 2:
            lone = pieces[1 - absent[0]]
            shared = [
                t
                for t in flat
                if t not in instruments and t != term and lone in t.split(":")
            ]
            if not any(":" in t for t in shared):
                continue
        if absent:
            return (
                f"the factor-variable term {term!r} crosses factors whose "
                "main effects are not in the model; Stata then fits one "
                "indicator per cell, which the formula does not reproduce "
                "coefficient by coefficient. Write a##b, or build the cell "
                "variable with `egen cell = group(a b)` and use i.cell"
            )
    return None


def translate_fv_terms(
    terms: Sequence[str],
    others: Sequence[str] = (),
    columns: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """Factor-variable terms -> formula terms, one output per input term.

    The formula layer's entry to the translation ``sp.from_stata`` uses
    (``y ~ i.g##c.x``). ``others`` are the formula's other terms, which
    count as main effects in the check that a product of factors has its
    lower-order terms. Returns ``(error, translated)``.
    """
    out: List[str] = []
    for term in terms:
        err, toks = _factor_prefixes([term])
        if err is not None:
            return err, []
        err, toks = _expand_abbreviations(toks, columns)
        if err is not None:
            return err, []
        pieces: List[str] = []
        for tok in toks:
            err, grouped = (
                _expand_fv_groups(tok, columns) if _FV_RE.search(tok) else (None, [tok])
            )
            if err is not None:
                return err, []
            for g in grouped:
                new = _fv_token(g) if _FV_RE.search(g) else g
                if new is None:
                    return f"factor-variable term {g!r} is not translated", []
                pieces.append(new)
        out.append(" + ".join(pieces))
    err = _fv_cell_error(out + [o for o in others if ":" not in o])
    if err is not None:
        return err, []
    return None, out


#: Tools that take ``weights=`` through ``**kwargs``, so the signature check
#: below cannot see it. Each entry is pinned by a test that the weights
#: change the estimate (a ``**kwargs`` that swallowed them would not).
_WEIGHTS_VIA_KWARGS = frozenset({"ivreg", "iv"})

#: Stata estimation commands whose ``[pweight=]`` implies ``vce(robust)``
#: (``xtreg, fe``: ``vce(cluster panelvar)``). Stata 18 reports the same
#: e(V) for ``cmd [pw=w]`` and ``cmd [pw=w], vce(robust)`` for each of them
#: (checked 2026-10-19 on tests/stata_translation_holdout/holdout_cross.csv;
#: ivreg2 / ivreg take ``robust``, which the handlers read as vce(robust)).
#: ``from_stata`` adds ``vce(robust)`` to such a command when it names no
#: variance, so the handler's own vce(robust) mapping decides the sp
#: argument. qreg is not listed: ``sp.qreg`` switches to the robust
#: variance itself when given weights, as Stata's qreg does.
_PW_IMPLIES_ROBUST = frozenset(
    {
        "regress",
        "reg",
        "areg",
        "reghdfe",
        "ivregress",
        "ivreg2",
        "ivreg",
        "ivreghdfe",
        "logit",
        "probit",
        "poisson",
        "nbreg",
        "cloglog",
        "ologit",
        "oprobit",
        "mlogit",
        "tobit",
        "glm",
        "ppmlhdfe",
        "heckman",
        "truncreg",
        "ivprobit",
        "ivpoisson",
        "ivtobit",
        "etregress",
        "etpoisson",
        "xtreg",
        "robreg",
    }
)

#: Commands Stata 18 refuses with ``[pweight=]`` (r(101)); translating the
#: line would run a model Stata does not fit.
_PW_NOT_ALLOWED = {
    "newey": "newey takes aweights only",
    "prais": "prais does not take pweights",
    "rdrobust": "rdrobust takes its weights in the weights() option",
    "xtnbreg": "xtnbreg does not take pweights",
}

#: Commands Stata 18 refuses with ``[aweight=]`` (r(101)).
_AW_NOT_ALLOWED = frozenset(
    "logit probit cloglog poisson nbreg gnbreg heckman heckprobit heckprob qreg "
    "ppmlhdfe teffects".split()
)
#: Commands whose error variance is sigma^2 / w under ``[aweight=]``: not the
#: weighted likelihood that a ``weights=`` argument stands for.
_AW_SCALES_VARIANCE = frozenset({"tobit", "intreg", "truncreg"})


def _aweight_error(command: str, varlist_options: Dict[str, Any]) -> Optional[str]:
    """Why ``[aw=]`` cannot be passed on as ``weights=``, or None."""
    if command in _AW_NOT_ALLOWED:
        return f"Stata's {command} does not take aweights (r(101)); use [pw=] or [iw=]"
    if command in _AW_SCALES_VARIANCE:
        return (
            f"in {command} an aweight divides the error variance of the row, "
            "which no argument here does; [pw=] weights the likelihood"
        )
    family = str(dict.get(varlist_options, "family") or "gaussian").split()[0]
    known = [
        f
        for f in ("binomial", "bernoulli", "poisson", "nbinomial")
        if f.startswith(family.lower())
    ]
    if command == "glm" and known:
        return (
            f"glm, family({family}) rescales aweights to sum to the number of "
            "rows, which changes the standard errors; divide the weight by its "
            "mean over the sample and write [iw=]"
        )
    return None


_VARIANCE_OPTIONS = ("vce", "robust", "cluster")


def _pweight_variance(
    command: str, weight: Optional[Tuple[str, str]], options: Dict[str, Any]
) -> Optional[str]:
    """The ``vce()`` a ``[pw=]`` implies for ``command``, or None.

    None when the command names its variance itself, the weight is not a
    pweight, or Stata's command does not tie pweights to vce(robust).
    ``dict.__contains__`` keeps the probe from counting as reading the
    options.
    """
    if weight is None or weight[0] != "pw" or command not in _PW_IMPLIES_ROBUST:
        return None
    if any(dict.__contains__(options, k) for k in _VARIANCE_OPTIONS):
        return None
    if command == "xtreg" and not dict.__contains__(options, "fe"):
        return None  # xtreg, re does not take pweights; refused below
    if command == "ivregress" and dict.__contains__(options, "wmatrix"):
        return None  # ivregress gmm: the variance follows wmatrix()
    return "robust"


def _with_kwarg(code: str, text: str) -> str:
    """Insert ``text`` (``"weights='w'"``) into a one-call snippet.

    After ``data=df`` when the call names it so, else before the closing
    parenthesis (``sp.qreg(df, ...)`` takes the data positionally): the
    code must name every argument the payload carries.
    """
    if "data=df" in code:
        return code.replace("data=df", f"data=df, {text}", 1)
    if code.endswith(")"):
        return f"{code[:-1]}, {text})"
    return code


#: Tools whose ``weights_as='frequency'`` is Stata's ``[fw=]`` in full.
_FW_AS_FREQUENCY = frozenset(
    {"regress", "logit", "probit", "cloglog", "glm", "poisson", "nbreg", "iv", "ivreg"}
)


def _reads_frequency_weights(payload: Dict[str, Any]) -> bool:
    """Whether the translated call can carry ``[fw=]`` as an argument."""
    tool = payload.get("tool")
    if tool not in _FW_AS_FREQUENCY:
        return False
    args = payload.get("arguments") or {}
    if tool == "glm":
        # the gaussian family reads weights= as analytic and refuses the
        # frequency reading (sp.regress has it)
        family = str(args.get("family") or "gaussian").lower()
        return family not in ("gaussian", "normal")
    if tool in ("regress", "iv", "ivreg"):
        # HAC / EWC variances have no meaning on repeated rows (sp.iv with
        # weights_as='frequency' equals the expanded rows for 2sls, liml,
        # gmm and their robust / cluster variances)
        kind = str(args.get("robust") or args.get("vce") or "").lower()
        return not kind.startswith(("hac", "newey", "ewc"))
    return True


def _apply_weight(payload: Dict[str, Any], weight: Tuple[str, str]) -> Dict[str, Any]:
    """Attach a Stata weight to a translated call, or refuse it."""
    import inspect

    import statspai as sp

    kind, var = weight
    fn = getattr(sp, str(payload.get("tool") or ""), None)
    try:
        params = inspect.signature(inspect.unwrap(fn)).parameters if fn else {}
    except (TypeError, ValueError):
        params = {}
    if "weights" not in params and payload.get("tool") not in _WEIGHTS_VIA_KWARGS:
        return _emit_error(
            f"[{kind}={var}] cannot be carried over: sp.{payload.get('tool')} "
            "takes no weights= argument.",
            command=payload.get("tool"),
            suggestions=[],
        )
    code = payload["python_code"]
    sem = payload.setdefault("semantics", [])
    if kind == "iw":
        return _emit_error(
            f"[iw={var}] (importance weights) has no StatsPAI equivalent; "
            "their scaling is estimator-specific in Stata.",
            command=payload.get("tool"),
            suggestions=[],
        )
    if kind == "fw" and _reads_frequency_weights(payload):
        # weights_as='frequency' is Stata's [fw=]: N, the degrees of freedom
        # and every variance are those of the expanded rows.
        payload["arguments"]["weights"] = var
        payload["arguments"]["weights_as"] = "frequency"
        code = _with_kwarg(code, f"weights={var!r}, weights_as='frequency'")
        sem.append(
            f"[fw={var}] -> weights={var!r}, weights_as='frequency' "
            "(frequency weights: the fit on the expanded rows)."
        )
    elif kind == "fw":
        # Frequency weights: each row stands for w identical rows. weights=
        # would treat them as analytic weights (other SEs / df), and a tool
        # call's arguments cannot carry a row expansion, so refuse with the
        # exact rewrite.
        expanded = code.replace(
            "data=df", f"data=df.loc[df.index.repeat(df[{var!r}])]", 1
        )
        return _emit_error(
            f"[fw={var}] (frequency weights) is exact only by expanding rows, "
            f"which a tool call cannot express; run: {expanded}",
            command=payload.get("tool"),
            suggestions=[expanded],
        )
    else:
        payload["arguments"]["weights"] = var
        code = _with_kwarg(code, f"weights={var!r}")
        if kind == "aw":
            sem.append(f"[aw={var}] -> weights={var!r} (analytic weights).")
        else:
            sem.append(f"[pw={var}] -> weights={var!r} (sampling weights).")
    payload["python_code"] = code
    return payload


# Handlers kept in their own modules register here. They import the helpers
# above, so the import has to come after them.
from . import _stata_akm as _akm  # noqa: E402
from . import _stata_basics as _basics  # noqa: E402
from . import _stata_decomp_tests as _decomp_tests  # noqa: E402
from . import _stata_design as _design  # noqa: E402
from . import _stata_did as _did  # noqa: E402
from . import _stata_extra as _extra  # noqa: E402
from . import _stata_gs as _gs  # noqa: E402
from . import _stata_ivinfer as _ivinfer  # noqa: E402
from . import _stata_limited as _limited  # noqa: E402
from . import _stata_matching as _matching  # noqa: E402
from . import _stata_mht as _mht  # noqa: E402
from . import _stata_models as _models  # noqa: E402
from . import _stata_more_models as _more_models  # noqa: E402
from . import _stata_panel as _panel  # noqa: E402
from . import _stata_panel_gls as _panel_gls  # noqa: E402
from . import _stata_postest as _postest  # noqa: E402
from . import _stata_rd as _rd  # noqa: E402
from . import _stata_sensitivity as _sensitivity  # noqa: E402
from . import _stata_survival as _survival  # noqa: E402
from . import _stata_systems as _systems  # noqa: E402
from . import _stata_ts as _ts  # noqa: E402

STATA_COMMAND_MAP.update(_postest.HANDLERS)
STATA_COMMAND_MAP.update(_ts.HANDLERS)
STATA_COMMAND_MAP.update(_panel.HANDLERS)
STATA_COMMAND_MAP.update(_design.HANDLERS)
STATA_COMMAND_MAP.update(_rd.HANDLERS)
STATA_COMMAND_MAP.update(_did.HANDLERS)
STATA_COMMAND_MAP.update(_basics.HANDLERS)
STATA_COMMAND_MAP.update(_sensitivity.HANDLERS)
STATA_COMMAND_MAP.update(_models.HANDLERS)
STATA_COMMAND_MAP.update(_matching.HANDLERS)
STATA_COMMAND_MAP.update(_survival.HANDLERS)
STATA_COMMAND_MAP.update(_extra.HANDLERS)
STATA_COMMAND_MAP.update(_gs.HANDLERS)
STATA_COMMAND_MAP.update(_mht.HANDLERS)
STATA_COMMAND_MAP.update(_ivinfer.HANDLERS)
STATA_COMMAND_MAP.update(_akm.HANDLERS)
STATA_COMMAND_MAP.update(_systems.HANDLERS)  # type: ignore[has-type]
STATA_COMMAND_MAP.update(_more_models.HANDLERS)  # type: ignore[has-type]
STATA_COMMAND_MAP.update(_limited.HANDLERS)  # type: ignore[has-type]
STATA_COMMAND_MAP.update(_panel_gls.HANDLERS)
STATA_COMMAND_MAP.update(_decomp_tests.HANDLERS)  # type: ignore[has-type]
STATA_COMMAND_MAP["treatreg"] = STATA_COMMAND_MAP["etregress"]

_POSTEST_HANDLERS = frozenset(
    {
        _h_margins,
        _h_marginsplot,
        _h_contrast,
        _h_test,
        _h_testparm,
        _h_lincom,
        _h_nlcom,
        _h_xtset,
        _h_boottest,
        _h_ttest,
    }
    | _postest.POSTEST
    | _ts.POSTEST
    | _did.POSTEST
)


def from_stata(line: str, columns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Translate a Stata command line to a StatsPAI tool-call payload.

    Parameters
    ----------
    line : str
        One Stata command. Multi-line ``do`` files must be split by
        the caller. Stata's option abbreviations (``r``, ``cl()``,
        ``a()``, ``vce(cl id)``) are expanded and output-only prefixes
        (``quietly``, ``capture``, ``eststo:``, ``xi:``) are peeled;
        macros and prefixes that change the estimate (``by``,
        ``bootstrap``, ``svy`` ...) are refused.
    columns : sequence of str, optional
        The dataset's columns, in order. Varlist wildcards (``t2pre*``,
        ``x?``) and ranges (``a-b``) name columns and are expanded against
        them; without ``columns`` such a command is refused rather than
        translated into a formula where ``*`` would mean an interaction.

    Returns
    -------
    dict
        On success::

            {
                "ok": True,
                "tool": <tool_name>,
                "arguments": {...},  # ready for execute_tool
                "python_code": "<sp.xxx(...)>",
                "notes": [<warning>, ...],
                "semantics": [<convention relied on>, ...],
                "untranslated_options": [<option name>, ...],
                "ignored_display_options": [<option name>, ...],
                "unapplied_sample": "<if / in qualifier>" or None,
                "dropped": [<option name or qualifier>, ...],
                "complete": <bool>,
            }

        ``untranslated_options`` lists the options the call does not carry
        over and ``unapplied_sample`` the ``if`` / ``in`` qualifier;
        ``dropped`` joins the two (the same key ``sp.from_r`` uses) and
        ``complete`` is True only when it is empty, i.e. the call fits the
        same model. Options that only change what Stata prints go to
        ``ignored_display_options`` and do not count as dropped.

        On failure::

            {
                "ok": False,
                "tool": null,
                "error": "<diagnosis>",
                "command": "<recognised stata command name or null>",
                "suggestions": [<close-match command names>],
            }

    Examples
    --------
    >>> import statspai as sp
    >>> out = sp.from_stata("reghdfe y x, absorb(id year) vce(cluster id)")
    >>> out["ok"]
    True
    >>> out["python_code"]
    "sp.hdfe_ols('y ~ x | id + year', data=df, cluster='id')"
    >>> sp.from_stata("qui reghdfe y x, a(id year) cl(id)")["python_code"]
    "sp.hdfe_ols('y ~ x | id + year', data=df, cluster='id')"
    >>> sp.from_stata("reg y x, nocons")["python_code"]
    "sp.regress('y ~ x - 1', data=df)"
    >>> sp.from_stata("reg y x, hascons")["untranslated_options"]
    ['hascons']
    >>> sp.from_stata("notacommand y x")["ok"]
    False
    """
    prefixes, refused_prefix, core = _opts.peel_prefixes(line or "")
    if refused_prefix is not None:
        return _emit_error(
            _opts.semantic_prefix_error(refused_prefix),
            command=refused_prefix,
            suggestions=[],
        )
    try:
        parsed = _parse_stata(core)
    except StataParseError as e:
        return _emit_error(f"parse_error: {e}", command=None, suggestions=[])

    parsed.command = _resolve_command(parsed.command)
    handler = STATA_COMMAND_MAP.get(parsed.command)
    if handler is None and parsed.command in _UNTRANSLATED_GUIDANCE:
        msg, funcs = _UNTRANSLATED_GUIDANCE[parsed.command]
        return _emit_error(
            f"{parsed.command!r} is not translated line by line: {msg}",
            command=parsed.command,
            suggestions=[],
            statspai_functions=funcs,
        )
    if handler is None:
        from difflib import get_close_matches

        suggestions = get_close_matches(
            parsed.command, list(STATA_COMMAND_MAP.keys()), n=5, cutoff=0.55
        )
        return _emit_error(
            f"unknown / unsupported Stata command {parsed.command!r}",
            command=parsed.command,
            suggestions=suggestions,
        )

    canonical, expanded = _opts.canonicalise_options(parsed.command, parsed.options)
    macro = _opts.find_macro_in_command(
        StataCommand(
            command=parsed.command,
            varlist=parsed.varlist,
            if_cond=parsed.if_cond,
            in_range=parsed.in_range,
            options=canonical,
        )
    )
    if macro is not None:
        return _emit_error(
            _opts.macro_error(macro), command=parsed.command, suggestions=[]
        )
    if columns is not None:
        err_opt = _unabbreviate_options(canonical, [str(c) for c in columns])
        if err_opt is not None:
            return _emit_error(err_opt, command=parsed.command, suggestions=[])
    tracked = _opts.TrackedOptions(canonical)
    parsed.options = tracked

    info: Dict[str, Any]
    if (
        handler in _POSTEST_HANDLERS
        or handler in _models.EXPRESSION
        or handler in _extra.LITERAL
        or handler in _gs.LITERAL
        or handler in _mht.LITERAL
        or handler in _ivinfer.LITERAL
        or handler in _systems.LITERAL
    ):
        # postestimation commands take variable names / expressions, which
        # their handlers interpret themselves (``contrast i.g`` -> ``g``);
        # so does ``nl (y = {a} + {b}*x)``
        err, info = None, {"weight": None, "semantics": []}
    else:
        err, info = _normalise_command(parsed, columns)
    if err is not None:
        return _emit_error(err, command=parsed.command, suggestions=[])
    weight = info["weight"]
    if weight is not None and weight[0] == "pw" and parsed.command in _PW_NOT_ALLOWED:
        return _emit_error(
            f"[pw={weight[1]}] is not allowed by Stata's "
            f"{parsed.command} ({_PW_NOT_ALLOWED[parsed.command]}; r(101)).",
            command=parsed.command,
            suggestions=[],
        )
    if weight is not None and weight[0] == "aw":
        problem = _aweight_error(parsed.command, tracked)
        if problem is not None:
            return _emit_error(
                f"[aw={weight[1]}] is not translated: {problem}.",
                command=parsed.command,
                suggestions=[],
            )
    implied = _pweight_variance(parsed.command, weight, tracked)
    if implied is not None:
        # Stata: pweights imply vce(robust). Give the handler the option
        # Stata acts on, so its vce(robust) mapping sets the sp argument.
        dict.__setitem__(tracked, "vce", implied)
        canonical = {**canonical, "vce": implied}
        info["semantics"].append(
            f"[pw={weight[1]}]: Stata's pweights imply vce({implied}) for "
            f"{parsed.command}; translated as if vce({implied}) were given."
        )
    parsed.columns = columns
    parsed.weight = weight
    payload = handler(parsed)
    if not payload.get("ok"):
        return payload
    lost = _lost_clusters(parsed.command, canonical, payload)
    if lost is not None:
        return lost
    payload.setdefault("semantics", [])
    payload["semantics"] = list(info["semantics"]) + payload["semantics"]
    if "noconstant" in canonical:
        if "noconstant" in tracked.unread() and _nocons.drop_constant(payload):
            tracked["noconstant"]  # carried by the formula
        why, terms = _nocons.base_levels(payload, info.get("based") or [])
        if why is not None:
            return _emit_error(why, command=parsed.command, suggestions=[])
        if terms:
            payload["omit_base"] = terms
            payload.setdefault("untranslated_options", []).append("noconstant")
            payload["semantics"].append(
                f"noconstant: Stata still omits the base level of {terms}, and "
                "`- 1` in the formula keeps every level. sp.stata(line, data=df) "
                "builds the indicators without the base; ibn. keeps them all."
            )
    elif info.get("unbased") and payload["tool"] in _nocons.FORMULA_TOOLS:
        payload["omit_last"] = info["unbased"]
        payload["semantics"].append(
            f"ibn. next to a constant: Stata omits the last level of "
            f"{info['unbased']}, the formula the first. The fit is the same; "
            "sp.stata(line, data=df) also omits the last one."
        )
    if info["weight"] is not None:
        payload = _apply_weight(payload, info["weight"])
    if payload.get("ok") and parsed.if_cond:
        payload["semantics"].append(
            "The `if` sample is not applied by this call. sp.stata(line, "
            "data=df) applies it with Stata's rules for missing values (a "
            "missing value is larger than any number, so `if x > 0` keeps "
            "the rows where x is missing); a pandas filter does not."
        )
    if payload.get("ok"):
        payload = _report_options(
            payload, tracked, dict(canonical), expanded, prefixes, parsed
        )
        # the saved fixed effects: python_script = fit + fixef + columns
        _akm.saved_effects_code(payload)
    return mark_completeness(payload)


def _carry_level(payload: Dict[str, Any], level: Optional[str]) -> Optional[str]:
    """``level(#)`` -> ``alpha=`` when the sp function takes it.

    The confidence level does not change the fit; where the function has no
    ``alpha`` it is chosen when the intervals are reported. ``None`` for a
    level Stata refuses (not a number, or outside 10 to 99.99): the caller
    then lists the option as untranslated.
    """
    import inspect

    import statspai as sp

    try:
        alpha = round(1 - float(level or "") / 100, 10)
    except ValueError:
        return None
    if not 10 <= float(level or "") <= 99.99:
        return None
    fn = getattr(sp, str(payload.get("tool") or ""), None)
    try:
        params = inspect.signature(inspect.unwrap(fn)).parameters if fn else {}
    except (TypeError, ValueError):
        params = {}
    code = str(payload.get("python_code") or "")
    if "alpha" in params and code.endswith(")"):
        payload["arguments"]["alpha"] = alpha
        payload["python_code"] = f"{code[:-1]}, alpha={alpha})"
        return f"level({level}) -> alpha={alpha}."
    # sp.stata sets this level on the fit it returns, or warns that it could
    # not; returning 95% intervals in silence was the bug.
    payload["report_alpha"] = alpha
    return (
        f"level({level}) only sets the confidence level of the printed "
        f"intervals; request alpha={alpha} when reporting them."
    )


def _report_options(
    payload: Dict[str, Any],
    tracked: "_opts.TrackedOptions",
    options: Dict[str, Optional[str]],
    expanded: List[str],
    prefixes: List[str],
    parsed: StataCommand,
) -> Dict[str, Any]:
    """Surface what the translation did with options, prefixes and sample.

    ``untranslated_options`` lists every option the call does not carry
    over and ``unapplied_sample`` the ``if`` / ``in`` qualifier, so a caller
    can tell a faithful translation from a partial one without reading the
    notes.
    """
    reported = list(payload.get("untranslated_options") or [])
    unread = [n for n in tracked.unread() if n not in reported]
    sem = payload.setdefault("semantics", [])
    if "level" in unread:
        carried = _carry_level(payload, options["level"])
        if carried is not None:
            unread.remove("level")
            sem.append(carried)
    display = [n for n in unread if _opts.is_display_option(parsed.command, n)]
    lossy = [n for n in unread if n not in display]
    notes = list(payload.get("notes") or [])
    notes += _opts.untranslated_notes(lossy, display, options)
    se, se_names = _opts.se_note(
        options, payload.get("arguments") or {}, reported + unread
    )
    if payload.pop("_vce_is_sp_default", False):
        # The handler checked that the call computes the vce() Stata was given.
        se, se_names = None, []
    if se:
        notes.append(se)
    payload["notes"] = notes
    payload["untranslated_options"] = reported + lossy + se_names
    payload["ignored_display_options"] = display
    sample = " ".join(
        part
        for part in (
            f"if {parsed.if_cond}" if parsed.if_cond else "",
            f"in {parsed.in_range}" if parsed.in_range else "",
        )
        if part
    )
    payload["unapplied_sample"] = sample or None
    if parsed.in_range:
        sem.append("The `in` range is not applied by the call; slice df first.")
    if expanded:
        sem.append("Stata abbreviations expanded: " + ", ".join(expanded) + ".")
    if prefixes:
        sem.append(
            "Prefix " + ", ".join(f"`{p}`" for p in prefixes) + " only affects "
            "what Stata prints or stores; dropped."
        )
    return payload


__all__ = ["from_stata", "STATA_COMMAND_MAP", "StataCommand", "StataParseError"]
