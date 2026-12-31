"""Sample, designs and maximum-likelihood fit behind ``sp.count_reg``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._term_names import INTERCEPT
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ._count_observe import Observation
from ._count_pmf import DISTS
from ._index_ml import IndexFit, fit_index_ml, likelihood_tests

__all__ = ["CountSample", "build_sample", "fit_count", "CountFit"]


@dataclass
class CountSample:
    """The estimation rows and one design per equation."""

    y: np.ndarray
    offset: np.ndarray
    #: equation name -> (design, column names); ``"mean"`` first
    eqs: Dict[str, Tuple[np.ndarray, List[str]]]
    #: equation name -> the terms as written (for rebuilding the design)
    terms: Dict[str, List[str]]
    dep_var: str
    formula: Optional[str]
    weights: Optional[np.ndarray]
    clusters: Optional[np.ndarray]
    #: numeric columns asked for (censoring limits), aligned with ``y``
    extra: Dict[str, np.ndarray]
    index: pd.Index
    omitted: List[Dict[str, str]] = field(default_factory=list)


def _numeric(frame: pd.DataFrame, col: str, role: str, who: str) -> np.ndarray:
    v = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(v) & frame[col].notna().to_numpy()):
        raise MethodIncompatibility(
            f"{who}: {role} column {col!r} is not numeric and finite.",
            recovery_hint=f"Pass a numeric {role} column.",
        )
    return np.asarray(v)


def _list_design(
    work: pd.DataFrame, terms: Sequence[str], who: str
) -> Tuple[pd.DataFrame, List[str]]:
    """Columns of a list of terms (names, ``C(g)``, ``I(x**2)``, ``a:b``)."""
    from ..core.utils import refuse_label_columns
    from .zeroinflated import _expand_terms

    frame, names = _expand_terms(work, list(terms), who)
    missing = [c for c in names if c not in frame.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing, list(work.columns), message=f"{who}: not in data: {missing}."
        )
    refuse_label_columns(frame, names, function=who)
    return frame[names].astype(float), list(names)


def build_sample(
    who: str,
    data: Any,
    formula: Optional[str],
    y: Optional[str],
    x: Any,
    equations: Dict[str, Sequence[str]],
    *,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    extra: Sequence[str] = (),
) -> CountSample:
    """Read the outcome and every equation's design on the complete rows."""
    from ..core._collinear import drop_collinear
    from ..core.utils import create_design_matrices

    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass data=<DataFrame>.",
        )
    if formula is not None and (y is not None or x is not None):
        raise MethodIncompatibility(
            f"{who}: pass a formula or y= / x=, not both.",
            recovery_hint="Drop y= and x= when using a formula.",
        )
    if formula is None and y is None:
        raise MethodIncompatibility(
            f"{who}: the outcome and the regressors are needed.",
            recovery_hint=f"Call sp.{who}('y ~ x1 + x2', data=df).",
        )
    plain = [c for c in (exposure, offset, weights, cluster, *extra) if c is not None]
    absent = [c for c in dict.fromkeys(plain) if c not in data.columns]
    if absent:
        raise ColumnNotFound.from_missing(
            absent, list(data.columns), message=f"{who}: not in data: {absent}."
        )
    work = data.reset_index(drop=True)
    keep = np.ones(len(work), dtype=bool)
    if plain:
        keep &= work[list(dict.fromkeys(plain))].notna().all(axis=1).to_numpy()

    designs: Dict[str, pd.DataFrame] = {}
    terms: Dict[str, List[str]] = {}
    if formula is not None:
        y_df, X_df = create_design_matrices(formula, work)
        dep = str(y_df.columns[0])
        y_col = pd.Series(np.nan, index=work.index)
        y_col.loc[y_df.index] = np.asarray(y_df.iloc[:, 0], dtype=float)
        designs["mean"] = pd.DataFrame(
            np.asarray(X_df, dtype=float),
            index=X_df.index,
            columns=[str(c) for c in X_df.columns],
        )
        in_formula = np.zeros(len(work), dtype=bool)
        in_formula[np.asarray(X_df.index)] = True
        keep &= in_formula
        terms["mean"] = list(designs["mean"].columns)
    else:
        dep = str(y)
        if dep not in work.columns:
            raise ColumnNotFound.from_missing(
                [dep], list(data.columns), message=f"{who}: {dep!r} is not in data."
            )
        y_col = pd.Series(_numeric(work, dep, "outcome", who), index=work.index)
        equations = {"mean": [x] if isinstance(x, str) else list(x or []), **equations}
    keep &= y_col.notna().to_numpy()
    for name, entries in equations.items():
        X, names = _list_design(work, entries, who)
        keep &= X.notna().all(axis=1).to_numpy()
        X.insert(0, INTERCEPT, 1.0)
        designs[name] = X
        terms[name] = list(entries)

    pos = np.flatnonzero(keep)
    if pos.size == 0:
        raise DataInsufficient(
            f"{who}: no complete observation.",
            recovery_hint="Check the variables for missing values.",
        )
    rows = work.iloc[pos]
    yv = y_col.to_numpy()[pos]
    if np.any(yv < 0) or np.any(yv != np.round(yv)):
        raise MethodIncompatibility(
            f"{who}: the outcome {dep!r} must be a non-negative integer count.",
            recovery_hint="Check the outcome variable.",
        )
    eqs: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    omitted: List[Dict[str, str]] = []
    for name, X in designs.items():
        A, cols, out, _ = drop_collinear(
            X.loc[pos].to_numpy(dtype=float), list(X.columns), who, stacklevel=5
        )
        prefix = "" if name == "mean" else f"{name}:"
        omitted += [{**o, "variable": prefix + str(o["variable"])} for o in out]
        eqs[name] = (A, cols)
    off = np.zeros(pos.size)
    if offset is not None:
        off = off + _numeric(rows, offset, "offset", who)
    if exposure is not None:
        e = _numeric(rows, exposure, "exposure", who)
        if np.any(e <= 0):
            raise MethodIncompatibility(
                f"{who}: exposure {exposure!r} must be positive.",
                recovery_hint="Drop the rows without exposure.",
            )
        off = off + np.log(e)
    w = None
    if weights is not None:
        w = _numeric(rows, weights, "weights", who)
        if np.any(w < 0) or not np.any(w > 0):
            raise MethodIncompatibility(
                f"{who}: weights must be non-negative and not all zero.",
                recovery_hint="Check the weight column.",
            )
    return CountSample(
        y=yv,
        offset=off,
        eqs=eqs,
        terms=terms,
        dep_var=dep,
        formula=formula,
        weights=w,
        clusters=None if cluster is None else rows[cluster].to_numpy(),
        extra={c: _numeric(rows, c, "limit", who) for c in extra},
        index=data.index[pos],
        omitted=omitted,
    )


@dataclass
class CountFit:
    """The fit and what is reported beside it."""

    fit: IndexFit
    names: List[str]
    #: position of each index's coefficients in ``names``
    positions: List[np.ndarray]
    index_names: List[str]
    tests: Dict[str, Any]
    lr_poisson: Optional[Dict[str, Any]]
    at_boundary: bool


def _moment_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    a = float(np.sum((y - mu) ** 2 - mu) / max(float(np.sum(mu**2)), 1e-12))
    return float(np.clip(a if np.isfinite(a) else 1.0, 0.05, 5.0))


def _mean_start(s: CountSample, X: np.ndarray) -> np.ndarray:
    target = np.log(s.y + 0.5) - s.offset
    if X.shape[1] == 0:
        return np.zeros(0)
    b = _lstsq(X, target, rcond=None)[0]
    return np.asarray(0.5 * b if not np.all(np.isfinite(b)) else b)


def _solve(
    ob: Observation,
    s: CountSample,
    designs: List[np.ndarray],
    starts: List[np.ndarray],
    maxiter: int,
    who: str,
) -> IndexFit:
    """Best converged maximum over the starting vectors."""

    def obs(etas: List[np.ndarray]) -> np.ndarray:
        return np.asarray(ob.log_lik(s.y, [etas[0] + s.offset] + list(etas[1:])))

    kw: Dict[str, Any] = {"weights": s.weights, "maxiter": maxiter, "who": who}
    if len(starts) == 1 or len(ob.dist.anc) < 2:
        fit = fit_index_ml(obs, designs, starts, **kw)
        if fit.converged or len(starts) == 1:
            return fit
    fits = []

    def at(t: np.ndarray) -> float:
        etas = [D @ b for D, b in zip(designs, np.split(t, cuts))]
        with np.errstate(all="ignore"):
            v = float(np.sum(obs(etas)))
        return v if np.isfinite(v) else -np.inf

    cuts = np.cumsum([D.shape[1] for D in designs])[:-1]
    for t in sorted(starts, key=at, reverse=True)[:3]:
        try:
            fits.append(fit_index_ml(obs, designs, [t], **kw))
        except ArithmeticError:
            continue
    if not fits:
        return fit_index_ml(obs, designs, starts, **kw)
    return max(fits, key=lambda f: (f.converged, round(f.ll, 7)))


def fit_count(ob: Observation, s: CountSample, *, maxiter: int, who: str) -> CountFit:
    """Fit the model, its constant-only and its Poisson counterparts."""
    X, mean_names = s.eqs["mean"]
    n = X.shape[0]
    one = np.ones((n, 1))
    anc_designs: List[np.ndarray] = []
    names = list(mean_names)
    index_names = ["mean"]
    for a in ob.dist.anc:
        if a in s.eqs:
            Z, cols = s.eqs[a]
            anc_designs.append(Z)
            names += [f"{a}:{c}" for c in cols]
        else:
            anc_designs.append(one)
            names.append(a)
        index_names.append(a)
    rest_designs = []
    for eq, (Z, cols) in s.eqs.items():
        if eq == "mean" or eq in ob.dist.anc:
            continue
        rest_designs.append(Z)
        names += [f"{eq}:{c}" for c in cols]
        index_names.append(eq)
    if n <= len(names):
        raise DataInsufficient(
            f"{who}: {n} observations for {len(names)} parameters.",
            recovery_hint="Use fewer regressors or a larger sample.",
        )

    def solve_all(Xm: np.ndarray) -> Tuple[IndexFit, IndexFit]:
        """The Poisson version of the model, then the model itself."""
        k = Xm.shape[1]
        plain = Observation(
            DISTS["poisson"],
            ob.truncate,
            ob.censor,
            ob.inflate_link,
            ob.heap,
            ob.heap_method,
            ob.heap_width,
        )
        rest0 = [np.zeros(Z.shape[1]) for Z in rest_designs]
        base_starts = [np.concatenate([_mean_start(s, Xm), *rest0])]
        if rest_designs:
            shifted = [np.r_[-1.5, np.zeros(Z.shape[1] - 1)] for Z in rest_designs]
            base_starts.append(np.concatenate([_mean_start(s, Xm), *shifted]))
        pois = _solve(plain, s, [Xm] + rest_designs, base_starts, maxiter, who)
        if not ob.dist.anc:
            return pois, pois
        b, r = pois.theta[:k], pois.theta[k:]
        mu = np.exp(np.clip(Xm @ b + s.offset, -30, 30))
        alpha0 = _moment_alpha(s.y, mu)
        starts = []
        for values in ob.dist.starts(alpha0) + ob.dist.starts(1.0):
            anc = [
                np.r_[v, np.zeros(D.shape[1] - 1)] for v, D in zip(values, anc_designs)
            ]
            starts.append(np.concatenate([b, *anc, r]))
            if rest_designs:
                starts.append(np.concatenate([b, *anc, 0.5 * r]))
        full = _solve(ob, s, [Xm] + anc_designs + rest_designs, starts, maxiter, who)
        return pois, full

    pois, fit = solve_all(X)
    designs = [X] + anc_designs + rest_designs
    ends = np.cumsum([0] + [D.shape[1] for D in designs])
    positions = [np.arange(ends[i], ends[i + 1]) for i in range(len(designs))]

    # no overdispersion: the estimate runs to the Poisson limit
    boundary = False
    scalar_anc = len(ob.dist.anc) == 1 and ob.dist.anc[0] not in s.eqs
    if scalar_anc and ob.dist.lr_kind == "half" and ob.dist.nests_poisson:
        p = int(positions[1][0])
        size = float(np.exp(fit.theta[p]))
        if size < 1e-6 or (size < 1e-2 and fit.ll <= pois.ll + 1e-7):
            boundary = True
            fit = _at_poisson(pois, p, fit)
            warnings.warn(
                StatsPAIWarning(
                    f"{who}: {ob.dist.anc[0]} runs to minus infinity: the data "
                    "show no overdispersion and the model reduces to its Poisson "
                    "version, whose estimates are reported; the dispersion has "
                    "no standard error.",
                    recovery_hint="Report dist='poisson'.",
                ),
                stacklevel=5,
            )
    flat = _unidentified(fit, names, positions[1 : 1 + len(ob.dist.anc)])
    if fit.converged and flat and not boundary:
        warnings.warn(
            ConvergenceWarning(
                f"{who}: the likelihood is flat in {flat}: the ancillary "
                "parameter runs to a limit of the distribution, which is a "
                "simpler model. The coefficients of the mean are those of the "
                "limit; the ancillary estimates mean nothing.",
                recovery_hint="Fit a distribution with fewer parameters, such "
                "as dist='nb2' or 'pig'.",
                diagnostics={"flat": flat},
            ),
            stacklevel=5,
        )
    if not fit.converged and not boundary:
        warnings.warn(
            ConvergenceWarning(
                f"{who}: the likelihood did not reach an interior maximum "
                f"(scaled gradient {fit.criterion:.3g} after {fit.n_iter} "
                "iterations); the estimates are not reliable.",
                recovery_hint=(
                    "An ancillary parameter may be at its boundary or not "
                    "identified; try a distribution with fewer parameters."
                ),
            ),
            stacklevel=5,
        )
    has_const = INTERCEPT in mean_names
    slopes = len(mean_names) - int(has_const)
    if has_const and slopes:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ll0 = solve_all(X[:, [mean_names.index(INTERCEPT)]])[1].ll
        tests = likelihood_tests(fit.ll, ll0, slopes)
    else:
        tests = likelihood_tests(fit.ll, fit.ll if has_const else np.nan, 0)
    lr = None
    if ob.dist.nests_poisson and scalar_anc:
        c = max(2.0 * (fit.ll - pois.ll), 0.0)
        half = 0.5 if ob.dist.lr_kind == "half" else 1.0
        lr = {
            "statistic": "chibar2(01)" if half == 0.5 else "chi2(1)",
            "chi2": c,
            "p_value": half * float(stats.chi2.sf(c, 1)) if c > 0 else 1.0,
            "ll_poisson": pois.ll,
        }
    return CountFit(fit, names, positions, index_names, tests, lr, boundary)


def _unidentified(
    fit: IndexFit, names: Sequence[str], anc: Sequence[np.ndarray]
) -> List[str]:
    """Scalar ancillary parameters (log scale) whose standard error exceeds
    50: the estimate is wherever the iterations stopped."""
    out = []
    for p in anc:
        if p.size == 1 and fit.bread[p[0], p[0]] > 2500.0:
            out.append(names[int(p[0])])
    return out


def _at_poisson(pois: IndexFit, p: int, fit: IndexFit) -> IndexFit:
    """The Poisson fit with the dispersion put back at position ``p``, its
    row of the covariance missing."""
    theta = np.insert(pois.theta, p, fit.theta[p])

    def pad(M: np.ndarray, value: float) -> np.ndarray:
        M = np.insert(M, p, value, axis=0)
        return np.insert(M, p, value, axis=1)

    return IndexFit(
        theta=theta,
        ll=pois.ll,
        llobs=pois.llobs,
        scores=np.insert(pois.scores, p, 0.0, axis=1),
        hessian=pad(pois.hessian, 0.0),
        bread=pad(pois.bread, np.nan),
        converged=pois.converged,
        criterion=pois.criterion,
        n_iter=fit.n_iter,
    )


def count_vcov(
    res: CountFit,
    s: CountSample,
    kind: str,
    weights_as: Optional[str],
    who: str,
    opg: bool = False,
) -> Tuple[np.ndarray, int]:
    """Covariance under the requested convention, and the number of
    observations it counts."""
    from ..core._vcov import ml_vcov
    from ._count_vce import opg_vcov
    from ._optim_helpers import require_two_clusters
    from .count import _frequency_counts
    from .logit_probit import _frequency_vcov

    n = s.y.size
    fw, n_obs = _frequency_counts(weights_as, s.weights, n)
    live = np.ones(len(res.names), dtype=bool)
    if res.at_boundary:
        live[res.positions[1]] = False
    sel = np.ix_(live, live)
    bread, scores = res.fit.bread[sel], res.fit.scores[:, live]
    w = s.weights
    scores_w = scores if w is None else w[:, None] * scores
    if s.clusters is not None:
        rows = np.ones(n, bool) if w is None or not fw else w > 0
        require_two_clusters(s.clusters[rows], who)
    if opg:
        V = opg_vcov(scores, who)
    elif fw and w is not None:
        V = _frequency_vcov(bread, scores_w, w, kind, s.clusters, float(n_obs))
    else:
        V = ml_vcov(
            bread,
            scores_w if kind != "nonrobust" else None,
            kind=kind,
            clusters=s.clusters,
        )
    out = np.full((live.size, live.size), np.nan)
    out[sel] = V
    return out, n_obs
