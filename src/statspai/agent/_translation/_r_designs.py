"""R calls for causal designs: ``did2s``, ``did_imputation``, ``drdid``,
``bacon``, ``gsynth``, ``rddensity`` and ``rdbwselect``.

Evidence: ``tests/reference_parity/test_r_calls_parity.py`` runs each translation
and compares it with the numbers of R.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ._r import (
    _dollar_column,
    _emit,
    _emit_error,
    _parse_c_vector,
    _split_top_level,
    _strip_quotes,
    _unread,
)
from ._r_models import _call, _formula_of, _number, _true

__all__ = ["HANDLERS"]

_NAME = r"(?:[^\W\d]|\.)[\w.]*"


def _name(kw: Dict[str, str], key: str) -> Optional[str]:
    """A column given as ``"y"``; also ``~y``."""
    text = _strip_quotes(kw.get(key, "")).strip().lstrip("~").strip()
    return text if re.fullmatch(_NAME, text) else None


def _terms(formula: str) -> Optional[List[str]]:
    """``~ x1 + x2`` as columns; None when a term is not a column."""
    text = _strip_quotes(formula).strip().lstrip("~")
    terms = [t.strip() for t in _split_top_level(text, "+")]
    terms = [t for t in terms if t not in ("", "0", "1")]
    return terms if all(re.fullmatch(_NAME, t) for t in terms) else None


def _two_way(
    formula: str,
) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    """``~ x | unit + year`` as (controls, fixed effects)."""
    before, _bar, after = _strip_quotes(formula).partition("|")
    return _terms(before), _terms(after)


def _h_did2s(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``did2s(data, yname, first_stage, second_stage, treatment, cluster_var)``."""
    y, treat, cluster = (
        _name(kw, "yname"),
        _name(kw, "treatment"),
        _name(kw, "cluster_var"),
    )
    controls, fe = _two_way(kw.get("first_stage", ""))
    if not (y and treat and cluster) or controls is None or not fe:
        return _emit_error(
            "did2s: yname, treatment, cluster_var and first_stage = ~ x | unit + time "
            "with columns are needed",
            command="did2s",
        )
    args: Dict[str, Any] = {"y": y, "treat": treat, "fe": fe}
    if controls:
        args["controls"] = controls
    second = re.sub(r"\s+", "", _strip_quotes(kw.get("second_stage", "")).lstrip("~ "))
    m = re.fullmatch(rf"(?:fixest::)?i\(({_NAME})(?:,ref=(\d+|FALSE|F))?\)", second)
    if m:
        base = {"FALSE": "0", "F": "0", None: None}.get(m.group(2), m.group(2))
        if base is None:
            return _emit_error(
                f"did2s: second_stage = ~{second} has no reference level; add ref =",
                command="did2s",
            )
        if m.group(1) != treat:
            args["second_stage"] = [f"ib{base}.{m.group(1)}"]
    elif second != treat:
        plain = _terms(second) if second else None
        if not plain:
            return _emit_error(
                "did2s: second_stage takes columns or i(var, ref = level) with one "
                "reference level that is not negative. For an event study call "
                "sp.gardner_did(event_study=True, first_treat=, horizon=)",
                command="did2s",
            )
        args["second_stage"] = plain
    args["cluster"] = cluster
    read = ["yname", "treatment", "cluster_var", "first_stage", "second_stage"]
    weights = _name(kw, "weights")
    if weights:
        args["weights"] = weights
        read.append("weights")
    if not _true(kw, "bootstrap"):
        read += ["bootstrap", "n_bootstraps", "return_bootstrap"]
        kw.get("n_bootstraps"), kw.get("return_bootstrap")
    kw.get("verbose")
    return _unread(
        _emit("gardner_did", args, _call("gardner_did", args)),
        kw,
        tuple(read + ["verbose"]),
    )


def _h_imputation(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``didimputation::did_imputation(data, yname, gname, tname, idname)``."""
    names = [_name(kw, k) for k in ("yname", "idname", "tname", "gname")]
    if None in names:
        return _emit_error(
            "did_imputation needs yname, gname, tname and idname",
            command="did_imputation",
        )
    args: Dict[str, Any] = dict(zip(("y", "group", "time", "first_treat"), names))
    read = ["yname", "idname", "tname", "gname"]
    if kw.get("first_stage") and _strip_quotes(kw["first_stage"]) != "NULL":
        controls, fe = _two_way(kw["first_stage"])
        if controls is None or not fe:
            return _emit_error(
                "did_imputation: first_stage = ~ x | unit + time with columns",
                command="did_imputation",
            )
        if controls:
            args["controls"] = controls
        if set(fe) != {names[1], names[2]}:
            args["fe"] = fe
        read.append("first_stage")
    horizon = kw.get("horizon")
    if horizon and _strip_quotes(horizon) not in ("NULL", "FALSE", "F"):
        steps = [_number(v) for v in _parse_c_vector(horizon)]
        if not steps or any(v is None or v < 0 for v in steps):
            return _emit_error(
                "did_imputation: horizon takes the periods, c(0, 1, 2)",
                command="did_imputation",
            )
        args["horizon"] = [int(v) for v in steps if v is not None]
    read.append("horizon")
    for r_name, name in (("cluster_var", "cluster"), ("wname", "weights")):
        column = _name(kw, r_name)
        if column:
            args[name] = column
            read.append(r_name)
    args["parity"] = "r"
    notes = []
    if "weights" in args:
        notes.append(
            "Standard error: that of Stata's did_imputation. With wname, "
            "didimputation 0.5.1 prints one that does not belong to its own "
            "weighted estimate; the estimates are equal."
        )
    out = _emit("did_imputation", args, _call("did_imputation", args), notes)
    return _unread(out, kw, tuple(read))


def _h_drdid(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``DRDID::drdid(yname, tname, idname, dname, xformla, data, panel)``."""
    y, time, treat = (_name(kw, k) for k in ("yname", "tname", "dname"))
    x = _terms(kw.get("xformla") or "~1")
    method = _strip_quotes(kw.get("estMethod", "imp"))
    if not (y and time and treat) or x is None or method not in ("imp", "trad"):
        return _emit_error(
            "drdid: yname, tname, dname and an xformla of columns are needed",
            command="drdid",
        )
    args: Dict[str, Any] = {"y": y, "treat": treat, "time": time}
    if x:
        args["covariates"] = x
    if _true(kw, "panel", True):
        unit = _name(kw, "idname")
        if not unit:
            return _emit_error(
                "drdid: idname is needed with panel data", command="drdid"
            )
        args["id"] = unit
    kw.get("idname")
    args.update(est_method="dr", method=method)
    read = ["yname", "tname", "dname", "idname", "xformla", "estMethod", "panel"]
    weights = _name(kw, "weightsname")
    if weights:
        args["weights"] = weights
        read.append("weightsname")
    trim = _number(kw.get("trim.level"))
    if trim is not None:
        args["trim_level"] = trim
        read.append("trim.level")
    if not _true(kw, "boot"):
        read.append("boot")
    kw.get("inffunc")
    return _unread(
        _emit("drdid", args, _call("drdid", args)), kw, tuple(read + ["inffunc"])
    )


def _h_bacon(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``bacondecomp::bacon(y ~ treat, data, id_var, time_var)``."""
    lhs, rhs = _formula_of(pos, kw)
    unit, time = _name(kw, "id_var"), _name(kw, "time_var")
    if not (lhs and unit and time) or not re.fullmatch(_NAME, rhs or ""):
        return _emit_error(
            "bacon: `y ~ treat` with id_var and time_var is translated; controls "
            "give another decomposition, see sp.bacon_decomposition(covariates=)",
            command="bacon",
        )
    args = {"y": lhs, "treat": rhs, "time": time, "id": unit}
    kw.get("quietly")
    return _unread(
        _emit("bacon_decomposition", args, _call("bacon_decomposition", args)),
        kw,
        ("formula", "id_var", "time_var", "quietly"),
    )


def _h_gsynth(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``gsynth(Y ~ D + X1, data, index = c("id", "time"), force = "two-way")``."""
    lhs, rhs = _formula_of(pos, kw)
    terms = _terms(rhs or "") or []
    index = _parse_c_vector(kw.get("index") or "")
    if lhs is None or not terms or len(index) != 2:
        return _emit_error(
            "gsynth: `Y ~ D + X` with columns and index = c(id, time) are needed",
            command="gsynth",
        )
    force = _strip_quotes(kw.get("force", "unit"))
    if force != "two-way" or _strip_quotes(kw.get("estimator", "gsynth")) != "gsynth":
        return _emit_error(
            f"gsynth(force = {force!r}): sp.gsynth has unit and time effects, "
            'force = "two-way" (the default in R is "unit"), and the interactive '
            "fixed effects estimator only",
            command="gsynth",
        )
    args: Dict[str, Any] = {"outcome": lhs, "unit": index[0], "time": index[1]}
    if len(terms) > 1:
        args["covariates"] = terms[1:]
    factors = [_number(v) for v in _parse_c_vector(kw.get("r") or "0")]
    if None in factors or not factors:
        return _emit_error("gsynth: r must be numbers", command="gsynth")
    if _true(kw, "CV", True):
        if len(factors) != 2 or factors[0] != 0:
            return _emit_error(
                "gsynth(CV = TRUE): write r = c(0, 5), the smallest and largest "
                "number of factors to compare",
                command="gsynth",
            )
        args["max_factors"] = int(factors[1] or 0)
    else:
        args["n_factors"] = int(factors[0] or 0)
    args["treat"] = terms[0]
    notes = []
    read = ["formula", "index", "force", "estimator", "r", "CV", "se", "tol"]
    read += ["parallel", "cores"]
    for harmless in ("tol", "parallel", "cores"):
        kw.get(harmless)
    if not _true(kw, "se"):
        args["inference"] = "none"
        read += ["inference", "nboots", "seed"]
        kw.get("inference"), kw.get("nboots"), kw.get("seed")
    else:
        how = _strip_quotes(kw.get("inference") or "parametric")
        if how not in ("parametric", "nonparametric"):
            return _emit_error(f"gsynth(inference = {how!r})", command="gsynth")
        args["inference"] = how
        boots = _number(kw.get("nboots", "200"))
        args["n_boot"] = int(boots or 200)
        kw.get("seed")
        read += ["inference", "nboots", "seed"]
        notes.append(
            "The bootstrap draws at random: standard errors agree within simulation "
            "error, not digit by digit, whatever the seed."
        )
    floor = _number(kw.get("min.T0"))
    if floor is not None:
        args["min_T0"] = int(floor)
        read.append("min.T0")
    return _unread(_emit("gsynth", args, _call("gsynth", args), notes), kw, tuple(read))


def _h_rddensity(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``rddensity(X = df$x, c = 0, p = 2, h = )``."""
    x = _dollar_column(pos[0] if pos else kw.get("X", ""))
    cut, degree = _number(kw.get("c", "0")), _number(kw.get("p", "2"))
    if x is None or cut is None or degree is None:
        return _emit_error(
            "rddensity needs the running variable as a column, df$x",
            command="rddensity",
        )
    args: Dict[str, Any] = {"x": x, "c": cut, "p": int(degree)}
    read = ["X", "c", "p"]
    if "h" in kw:
        widths = [_number(v) for v in _parse_c_vector(kw["h"])]
        if widths and None not in widths:
            args["h"] = widths if len(widths) > 1 else widths[0]
            read.append("h")
    return _unread(_emit("rddensity", args, _call("rddensity", args)), kw, tuple(read))


HANDLERS = {
    "did2s": _h_did2s,
    "did_imputation": _h_imputation,
    "drdid": _h_drdid,
    "bacon": _h_bacon,
    "gsynth": _h_gsynth,
    "rddensity": _h_rddensity,
}
