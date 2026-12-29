"""From the arguments of ``sp.eregress`` and its siblings to an
:class:`._erm_core.ERMModel`, its estimates and the result object."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._collinear import drop_collinear
from ..core._vcov import ml_vcov
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._design_rebuild import columns_of, design_names, first_design, rebuild
from ._erm_core import Equation, ERMModel, maximise, recentred, start_values
from ._erm_result import ERMResult, MainDesign
from ._ml_engine import information_inverse
from ._optim_helpers import require_two_clusters, se_from_vcov

_KINDS = ("linear", "probit", "oprobit")


def _split(formula: Any, who: str, what: str) -> Tuple[str, str]:
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise MethodIncompatibility(
            f"{who}: {what} must be a formula like 'w ~ x + z'; got {formula!r}.",
            recovery_hint="Write the variable, a tilde and its covariates.",
        )
    lhs, rhs = (s.strip() for s in formula.split("~"))
    return lhs.strip("`"), rhs


def _words(text: str) -> List[str]:
    quoted = [
        a or b for a, b in re.findall(r"`([^`]+)`|Q\(['\"]([^'\"]+)['\"]\)", text)
    ]
    return re.findall(r"[^\W\d]\w*", text) + quoted


def _design(
    rhs: str, frame: pd.DataFrame, constant: bool, who: str
) -> Tuple[np.ndarray, List[str], Any]:
    """Design, column names and what :func:`rebuild` needs."""
    X, info = first_design(rhs, frame)
    if len(X) != len(frame):
        raise DataInsufficient(
            f"{who}: a term of '{rhs}' is missing for some rows with complete "
            "columns.",
            recovery_hint="Check transformations such as log() of a "
            "non-positive value.",
        )
    names = [c for c in design_names(X) if constant or c != "_cons"]
    return columns_of(X, names, who), names, info


def _categories(col: pd.Series) -> Tuple[np.ndarray, List[Any]]:
    levels = sorted(col.dropna().unique())
    if all(isinstance(v, (float, np.floating)) and v == int(v) for v in levels):
        shown: List[Any] = [int(v) for v in levels]
    else:
        shown = [v.item() if isinstance(v, np.generic) else v for v in levels]
    codes = col.map({v: i for i, v in enumerate(levels)}).to_numpy(dtype=float)
    return codes, shown


def _discrete(
    col: pd.Series, name: str, who: str, role: str
) -> Tuple[np.ndarray, List[Any], str]:
    codes, levels = _categories(col)
    if len(levels) < 2:
        raise DataInsufficient(
            f"{who}: the {role} {name!r} takes only one value in the sample.",
            recovery_hint="Check the sample restriction.",
        )
    if len(levels) > 20:
        raise MethodIncompatibility(
            f"{who}: the {role} {name!r} takes {len(levels)} values; an ordered "
            "probit equation needs a discrete variable.",
            recovery_hint="Use a linear equation for a continuous variable.",
        )
    return codes, levels, "probit" if len(levels) == 2 else "oprobit"


def fit_erm(
    who: str,
    kind: str,
    formula: str,
    data: pd.DataFrame,
    lower: Optional[str],
    upper: Optional[str],
    endogenous: Optional[Union[str, Sequence[str]]],
    endogenous_kind: Union[str, Sequence[str]],
    select: Optional[str],
    entreat: Optional[str],
    extreat: Optional[str],
    interact: bool,
    povariance: bool,
    pocorrelation: bool,
    nomain: bool,
    vce: Optional[str],
    cluster: Optional[str],
    weights: Optional[str],
    weights_as: Optional[str],
    maxiter: int,
    tol: float,
    alpha: float,
    cuts_interact: Optional[bool] = None,
) -> ERMResult:
    from ..core._agent_summary import resolve_weights_as

    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a DataFrame.")
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"{who}: alpha must lie in (0, 1).")
    depvar, rhs = _split(formula, who, "formula")
    w_read = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry=f"sp.{who}",
    )
    vce_key = _vce(who, vce, cluster, w_read == "sampling")
    if entreat is not None and extreat is not None:
        raise MethodIncompatibility(
            f"{who}: give entreat= or extreat=, not both.",
            recovery_hint="A treatment is endogenous or exogenous.",
        )
    endo = [endogenous] if isinstance(endogenous, str) else list(endogenous or [])
    kinds = (
        [endogenous_kind] * len(endo)
        if isinstance(endogenous_kind, str)
        else list(endogenous_kind)
    )
    kinds = [str(k).lower() for k in kinds]
    if len(kinds) != len(endo) or any(k not in _KINDS for k in kinds):
        raise MethodIncompatibility(
            f"{who}: endogenous_kind must be one of {list(_KINDS)}, or a list "
            "with one entry per endogenous covariate.",
            recovery_hint="E.g. endogenous=['w ~ z', 'd ~ z'], "
            "endogenous_kind=['linear', 'probit'].",
        )
    endo_eqs = [_split(f, who, "endogenous=") for f in endo]
    sel = None if select is None else _split(select, who, "select=")
    trt = None if entreat is None else _split(entreat, who, "entreat=")
    tvar = trt[0] if trt is not None else extreat

    # rows
    texts = [rhs] + [r for _, r in endo_eqs] + [p[1] for p in (sel, trt) if p]
    named = [v for v, _ in endo_eqs] + [p[0] for p in (sel, trt) if p]
    named += [c for c in (extreat, cluster, weights) if c is not None]
    outcome = [c for c in (depvar, upper) if c is not None]
    lost = [c for c in named + outcome if c not in data.columns]
    if lost:
        raise ColumnNotFound(
            f"{who}: column(s) {sorted(set(map(str, lost)))} not in data.",
            recovery_hint="Check the spelling against data.columns.",
            diagnostics={"missing": sorted(set(map(str, lost)))},
        )
    frame = data
    used = sorted(
        {c for t in texts for c in _words(t) if c in frame.columns} | set(named)
    )
    ok = frame[used].notna().all(axis=1).to_numpy()
    has_y = (
        frame[depvar].notna().to_numpy()
        if upper is None
        else (frame[depvar].notna() | frame[upper].notna()).to_numpy()
    )
    selected = np.ones(len(frame), dtype=bool)
    if sel is not None:
        s = frame[sel[0]]
        if not s.dropna().isin([0, 1]).all():
            raise MethodIncompatibility(
                f"{who}: the selection indicator {sel[0]!r} must be 0 / 1.",
                recovery_hint="Code it 1 where the outcome is observed.",
            )
        selected = (s == 1).to_numpy()
        ok = ok & (has_y | ~selected)
    else:
        ok = ok & has_y
    frame = frame.loc[ok].copy()
    selected = selected[ok]
    n = len(frame)
    if n < 10:
        raise DataInsufficient(
            f"{who}: {n} complete rows.", recovery_hint="Check for missing values."
        )
    w = np.ones(n) if weights is None else frame[weights].to_numpy(dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise MethodIncompatibility(
            f"{who}: weights must be finite and non-negative with a positive sum.",
            recovery_hint="Drop or fix the rows with negative weights.",
        )

    coded: Dict[str, Tuple[np.ndarray, List[Any], str]] = {}
    for (v, _), k in zip(endo_eqs, kinds):
        if k == "linear":
            continue
        coded[v] = _discrete(frame[v], v, who, "endogenous covariate")
        if k == "probit" and coded[v][2] != "probit":
            raise MethodIncompatibility(
                f"{who}: {v!r} has {len(coded[v][1])} levels; a probit equation "
                "needs two.",
                recovery_hint="Use endogenous_kind='oprobit' or 'linear'.",
            )

    # the outcome equation
    main_rhs = rhs
    if not nomain:
        for (v, _), k in zip(endo_eqs, kinds):
            if v not in _words(rhs):
                levels = frame[v].nunique()
                plain = k == "linear" or (
                    levels == 2 and set(frame[v].unique()) <= {0, 1}
                )
                main_rhs += f" + {v}" if plain else f" + C({v})"
    levels_t: List[Any]
    position, levels_t, t_kind = None, [], ""
    if tvar is not None:
        position, levels_t, t_kind = _discrete(frame[tvar], tvar, who, "treatment")
        position = position.astype(int)
        if tvar in _words(rhs):
            raise MethodIncompatibility(
                f"{who}: the treatment {tvar!r} is also in formula.",
                recovery_hint="Leave it out; interact= decides how it enters.",
            )
    constant = kind != "oprobit"
    X0, terms0, info = _design(main_rhs, frame, constant, who)

    def build(f: pd.DataFrame) -> np.ndarray:
        return columns_of(rebuild(main_rhs, info, f, who), terms0, who)

    # the cutpoints of an ordered outcome are its intercepts: one set for
    # every treatment level, or one set and a shift per level
    by_cut = kind == "oprobit" and tvar is not None
    if cuts_interact is None:
        cuts_interact = interact
    elif not by_cut:
        raise MethodIncompatibility(
            f"{who}: cuts_interact= needs a treatment.",
            recovery_hint="Pass entreat= or extreat=.",
        )
    by_cut = by_cut and bool(cuts_interact)
    shift = not by_cut and (kind == "oprobit" or not interact)
    if tvar is None:
        terms = terms0
    elif interact:
        terms = [
            f"{lv}.{tvar}" if x == "_cons" else f"{lv}.{tvar}#{x}"
            for lv in levels_t
            for x in terms0
        ]
    else:
        terms = list(terms0)
    if tvar is not None and shift:
        terms = terms + [f"{lv}.{tvar}" for lv in levels_t[1:]]
    main = MainDesign(
        build=build,
        frame=frame,
        covariates=[
            c
            for c in dict.fromkeys(_words(main_rhs))
            if c in frame.columns and pd.api.types.is_scalar(c)
        ],
        treatment=tvar,
        levels=levels_t,
        position=position,
        interact=bool(interact),
        shift=shift,
        has_constant="_cons" in terms0,
        keep=np.arange(len(terms)),
    )
    X_main = main.expand(X0, position)
    fitted_rows = selected
    _, kept, omitted, _ = drop_collinear(X_main[fitted_rows], terms, who)
    main.keep = np.array([terms.index(c) for c in kept], dtype=int)
    X_main = X_main[:, main.keep]

    y0, levels_y, hi = _outcome(who, kind, frame, depvar, upper, selected)
    cut_group = position if by_cut else None
    eqs = [
        Equation(
            depvar, kind, X_main, list(kept), y0, selected, levels_y, hi, cut_group
        )
    ]
    everyone = np.ones(n, dtype=bool)

    def add(name: str, text: str, k: str, levels: Any, y: np.ndarray) -> None:
        X, names, _ = _design(text, frame, k != "oprobit", who)
        X, names, drop, _ = drop_collinear(X, names, who)
        omitted.extend({**d, "variable": f"{name}:{d['variable']}"} for d in drop)
        eqs.append(Equation(name, k, X, list(names), y, everyone, levels))

    if sel is not None:
        if selected.all():
            raise DataInsufficient(
                f"{who}: every row is selected; there is no selection to model.",
                recovery_hint="Drop select=.",
            )
        add(sel[0], sel[1], "probit", [0, 1], selected.astype(float))
    t_eq = None
    if trt is not None:
        assert position is not None
        t_eq = len(eqs)
        add(trt[0], trt[1], t_kind, levels_t, position.astype(float))
    for (v, r), k in zip(endo_eqs, kinds):
        if k == "linear":
            add(v, r, k, [], frame[v].to_numpy(dtype=float))
            continue
        codes, levels, found = coded[v]
        add(v, r, found, levels, codes)
    n_disc = sum(e.kind != "linear" for e in eqs)
    if n_disc > 4:
        raise MethodIncompatibility(
            f"{who}: {n_disc} discrete equations; at most four are supported.",
            recovery_hint="Treat a discrete covariate as exogenous or linear.",
        )
    multi = tvar is not None and (povariance or pocorrelation)
    if (povariance or pocorrelation) and tvar is None:
        raise MethodIncompatibility(
            f"{who}: povariance= and pocorrelation= need a treatment.",
            recovery_hint="Pass entreat= or extreat=.",
        )
    model = ERMModel(
        eqs,
        w,
        regime=position if multi else None,
        var_by=bool(multi and povariance and kind in ("linear", "interval")),
        corr_by=bool(multi and pocorrelation and len(eqs) > 1),
        treatment=(tvar, levels_t),
    )
    if n <= model.size:
        raise DataInsufficient(
            f"{who}: {n} rows for {model.size} parameters.",
            recovery_hint="Use fewer covariates.",
        )
    inner, back = recentred(model)
    fit = maximise(
        inner, start_values(inner, who), maxiter=int(maxiter), tol=float(tol), who=who
    )
    bread = information_inverse(fit.hessian, who)
    clusters = None if cluster is None else frame[cluster].to_numpy()
    if clusters is not None:
        require_two_clusters(clusters, who)
    V = _covariance(bread, fit.scores, w, vce_key, w_read == "sampling", clusters)
    if back is not None:
        fit = fit._replace(theta=back @ fit.theta)
        bread, V = back @ bread @ back.T, back @ V @ back.T
    names, est, J = _report(model, fit.theta)
    Vr = J @ V @ J.T
    se = se_from_vcov(Vr)
    if not np.all(np.isfinite(se)):
        raise IdentificationFailure(
            f"{who}: a standard error is not finite at the estimate.",
            recovery_hint="Simplify the model.",
        )
    return ERMResult(
        command=who,
        depvar=depvar,
        params=pd.Series(est, index=names),
        std_errors=pd.Series(se, index=names),
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        loglik=float(fit.ll),
        n_obs=(int(round(w.sum())) if weights and w_read != "sampling" else int(n)),
        n_selected=int(selected.sum()),
        equations=[e.name for e in eqs],
        vce=vce_key,
        alpha=float(alpha),
        converged=fit.converged,
        iterations=fit.n_iter,
        model_info={
            "model_type": "ERM",
            "formula": formula,
            "endogenous": endo,
            "endogenous_kind": kinds,
            "select": select,
            "entreat": entreat,
            "extreat": extreat,
            "treatment_equation": t_eq,
            "omitted": list(omitted),
            "cluster": cluster,
            "weights": weights,
            "weights_as": w_read or "frequency",
        },
        _model=model,
        _theta=fit.theta,
        _V=V,
        _bread=bread,
        _main=main,
        _clusters=clusters,
    )


def _vce(who: str, vce: Optional[str], cluster: Optional[str], sampling: bool) -> str:
    key = (
        str(vce).lower()
        if vce is not None
        else ("cluster" if cluster else ("robust" if sampling else "oim"))
    )
    if key not in ("oim", "robust", "cluster"):
        raise MethodIncompatibility(
            f"{who}: vce must be 'oim', 'robust' or 'cluster'; got {vce!r}.",
            recovery_hint="Use vce='robust', or cluster=<column>.",
        )
    if (key == "cluster") != (cluster is not None):
        raise MethodIncompatibility(
            f"{who}: vce='cluster' and cluster= go together.",
            recovery_hint="Pass cluster=<column> and leave vce unset.",
        )
    if sampling and key == "oim":
        raise MethodIncompatibility(
            f"{who}: sampling weights need a robust or cluster covariance.",
            recovery_hint="Leave vce unset, or use vce='robust'.",
        )
    return key


def _covariance(
    bread: np.ndarray,
    scores: np.ndarray,
    w: np.ndarray,
    kind: str,
    sampling: bool,
    clusters: Optional[np.ndarray],
) -> np.ndarray:
    if kind == "oim":
        return bread
    if kind == "robust" and not sampling:  # frequency weights repeat the row
        N = float(w.sum())
        meat = (scores * w[:, None]).T @ scores
        return np.asarray(N / (N - 1.0) * bread @ meat @ bread)
    return ml_vcov(
        bread,
        w[:, None] * scores,
        kind="cluster" if kind == "cluster" else "robust",
        clusters=clusters,
    )


def _outcome(
    who: str,
    kind: str,
    frame: pd.DataFrame,
    depvar: str,
    upper: Optional[str],
    selected: np.ndarray,
) -> Tuple[np.ndarray, List[Any], Optional[np.ndarray]]:
    col = frame[depvar].where(pd.Series(selected, index=frame.index))
    if kind == "linear":
        y = col.to_numpy(dtype=float)
        if np.unique(y[selected]).size < 2:
            raise DataInsufficient(
                f"{who}: the outcome is constant in the sample.",
                recovery_hint="Check the sample restriction.",
            )
        return np.where(selected, y, 0.0), [], None
    if kind == "interval":
        assert upper is not None
        lo = frame[depvar].to_numpy(dtype=float)
        hi = frame[upper].to_numpy(dtype=float)
        lo = np.where(np.isnan(lo), -np.inf, lo)
        hi = np.where(np.isnan(hi), np.inf, hi)
        if np.any(selected & (lo > hi)):
            raise MethodIncompatibility(
                f"{who}: {int(np.sum(selected & (lo > hi)))} rows have a lower "
                "bound above the upper one.",
                recovery_hint="Check the order of the bounds in formula.",
            )
        lo = np.where(selected, lo, 0.0)
        return lo, [], np.where(selected, hi, 0.0)
    codes, levels = _categories(col)
    if kind == "probit":
        if levels != [0, 1]:
            raise MethodIncompatibility(
                f"{who}: the outcome must be 0 / 1; it takes {levels[:6]}.",
                recovery_hint="Recode it, or use sp.eoprobit for an ordinal one.",
            )
        return np.nan_to_num(codes), levels, None
    if len(levels) < 3:
        raise MethodIncompatibility(
            f"{who}: the outcome needs three or more categories.",
            recovery_hint="Use sp.eprobit for a binary outcome.",
        )
    if len(levels) > 50:
        raise MethodIncompatibility(
            f"{who}: the outcome takes {len(levels)} values.",
            recovery_hint="Use sp.eregress for a continuous outcome.",
        )
    return np.nan_to_num(codes), levels, None


def _report(
    model: ERMModel, theta: np.ndarray
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Names, reported values (variances and correlations) and the diagonal
    Jacobian of the reported values in ``theta``."""
    names = [f"{e.name}:{t}" for e in model.eqs for t in e.terms]
    est = theta.copy()
    d = np.ones(theta.size)
    tname, levels = model.treatment
    for i, a in enumerate(model.anc):
        p = model.n_beta + i
        v = float(theta[p])
        if a[0] == "cut":
            _, k, g, j = a
            e = model.eqs[k]
            many = e.cut_group is not None
            tag = f"{levels[g]}.{tname}#" if many else ""
            names.append(f"/{e.name}:{tag}cut{j + 1}")
        elif a[0] == "lnsig":
            _, k, r = a
            tag = f"#{levels[r]}.{tname}" if (model.var_by and k == 0) else ""
            names.append(f"/var(e.{model.eqs[k].name}){tag}")
            est[p] = np.exp(2.0 * v)
            d[p] = 2.0 * est[p]
        else:
            _, i_, j_, r = a
            tag = f"#{levels[r]}.{tname}" if (model.corr_by and i_ == 0) else ""
            names.append(f"/corr(e.{model.eqs[j_].name},e.{model.eqs[i_].name}){tag}")
            est[p] = np.tanh(v)
            d[p] = 1.0 - est[p] ** 2
    return names, est, np.diag(d)
