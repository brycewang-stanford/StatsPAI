"""Regression for two correlated counts.

``sp.bivariate_count`` fits two count equations jointly under one of four
dependence models; ``sp.bipoisson`` is the common-shock bivariate Poisson on
its own. The joint probabilities are in :mod:`._bicount_joint`.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import offset_rule, weight_rule
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, MethodIncompatibility, StatsPAIWarning
from ._bicount_joint import COPULAS, MODELS, JointCount
from ._count_fit import CountFit, CountSample, build_sample, count_vcov, fit_count
from ._count_observe import Observation
from ._count_pmf import DISTS, CountDist, resolve_dist
from ._index_ml import IndexFit, fit_index_ml, likelihood_tests
from ._optim_helpers import se_from_vcov

__all__ = ["BivariateCountResults", "bivariate_count", "bipoisson"]

_OFFSETS = ("offset1", "offset2", "exposure1", "exposure2")

_LABELS = {
    "common_shock": "Bivariate Poisson (common shock)",
    "shared_frailty": "Bivariate negative binomial (Marshall-Olkin)",
    "famoye": "Famoye bivariate count model",
    "copula": "Copula bivariate count model",
}


class BivariateCountResults(EconometricResults):
    """Result of :func:`bivariate_count` and :func:`bipoisson`.

    ``params`` is named ``outcome:term``; the ancillary parameters of a
    margin follow its coefficients and the dependence parameter is last.
    ``model_info['dependence']`` has the latter on its natural scale.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> shock = rng.poisson(0.5, 600)
    >>> df = pd.DataFrame({"x": rng.normal(size=600)})
    >>> df["a"] = rng.poisson(np.exp(0.4 * df["x"])) + shock
    >>> df["b"] = rng.poisson(np.exp(0.2 - 0.3 * df["x"])) + shock
    >>> fit = sp.bipoisson("a ~ x", "b ~ x", data=df)
    >>> type(fit).__name__
    'BivariateCountResults'
    >>> bool(fit.predict(what="corr").min() > 0)
    True
    """

    _joint: JointCount
    _fitted_indices: List[np.ndarray]
    _count_terms: Dict[str, Any]
    _margins_adapter: Callable[..., Any]

    def predict(
        self, data: Optional[pd.DataFrame] = None, what: str = "n1"
    ) -> np.ndarray:
        """Predictions on the estimation rows or on ``data``.

        Parameters
        ----------
        data : pd.DataFrame, optional
        what : str, default 'n1'
            ``'n1'`` / ``'n2'`` the mean of a count; ``'xb1'`` / ``'xb2'``
            the linear predictions with the offsets; ``'pr(j,k)'`` the joint
            probability ``Pr(y1 = j, y2 = k)``; ``'corr'`` / ``'cov'`` the
            correlation and covariance given the regressors.

        Returns
        -------
        numpy.ndarray
        """
        from ..postestimation._ldv_count_reg import BivariateCountModel

        model = BivariateCountModel(self)
        opt = model.parse(what)
        if data is None:
            idx = self._fitted_indices
        else:
            idx = [
                D.build(data) @ model.theta[p]
                for D, p in zip(model.designs(data), model.eq_pos)
            ]
        return np.asarray(model.predict(model.theta, idx, opt)[:, 0], dtype=float)


def _refuse(who: str, message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"{who}: {message}", recovery_hint=hint)


def _samples(
    who: str,
    data: Any,
    formulas: Tuple[str, str],
    lnshock: Any,
    exposure: Sequence[Optional[str]],
    offset: Sequence[Optional[str]],
    weights: Optional[str],
    cluster: Optional[str],
) -> Tuple[CountSample, CountSample, pd.Index]:
    """Both equations on the rows complete for both."""
    from ._zi_design import equation_terms

    if not isinstance(data, pd.DataFrame):
        raise _refuse(who, "data must be a pandas DataFrame.", "Pass data=<DataFrame>.")
    for f in formulas:
        if not isinstance(f, str) or "~" not in f:
            raise _refuse(
                who,
                f"{f!r} is not a formula.",
                f"Call sp.{who}('y1 ~ x1 + x2', 'y2 ~ x1', data=df).",
            )
    extra: Dict[str, Sequence[str]] = {}
    if lnshock is not None:
        extra["lnshock"] = equation_terms(lnshock)
    work = data.reset_index(drop=True)

    def build(frame: pd.DataFrame) -> Tuple[CountSample, CountSample]:
        out = []
        for e in (0, 1):
            out.append(
                build_sample(
                    who,
                    frame,
                    formulas[e],
                    None,
                    None,
                    {} if e else extra,
                    exposure=exposure[e],
                    offset=offset[e],
                    weights=weights,
                    cluster=cluster,
                )
            )
        return out[0], out[1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s1, s2 = build(work)
    common = s1.index.intersection(s2.index)
    if len(common) == 0:
        raise _refuse(
            who,
            "no row is complete for both equations.",
            "Check the variables for missing values.",
        )
    s1, s2 = build(work.loc[common])
    if s1.dep_var == s2.dep_var:
        raise _refuse(
            who,
            f"both equations have the outcome {s1.dep_var!r}.",
            "Give two different outcomes.",
        )
    return s1, s2, data.index[np.asarray(common)]


def _quiet_fit(ob: Observation, s: CountSample, maxiter: int, who: str) -> CountFit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_count(ob, s, maxiter=maxiter, who=who)


def _margin(
    d: CountDist, s: CountSample, maxiter: int, who: str
) -> Tuple[CountDist, CountFit]:
    """The separate fit of one equation; a margin whose dispersion runs to
    zero becomes a Poisson one, with a warning."""
    fit = _quiet_fit(Observation(d), s, maxiter, who)
    if not fit.at_boundary:
        return d, fit
    _warn(
        f"{who}: {s.dep_var!r} shows no overdispersion; its {d.name} margin is "
        "fitted as Poisson, the limit its dispersion runs to.",
        "Use dist1= / dist2= 'poisson', or 'gpoisson' for underdispersion.",
    )
    return DISTS["poisson"], _quiet_fit(Observation(DISTS["poisson"]), s, maxiter, who)


def _dependence_starts(joint: JointCount, m1: np.ndarray, m2: np.ndarray) -> Any:
    if joint.model == "common_shock":
        low = float(np.log(max(min(m1.mean(), m2.mean()), 1e-3)))
        return [low - 3.0, low - 1.5, low - 0.7]
    if joint.model == "shared_frailty":
        return [-3.0, -1.0, 0.0]
    if joint.model == "copula" and joint.copula == "clayton":
        return [0.05, -0.1, 0.3]
    if joint.model == "copula" and joint.copula == "frank":
        return [0.1, 1.5, -1.5]
    return [0.0, 0.2, -0.2]


def _fit_joint(
    who: str,
    joint: JointCount,
    s1: CountSample,
    s2: CountSample,
    Z: Optional[np.ndarray],
    margins: Tuple[CountFit, CountFit],
    maxiter: int,
    null: bool = False,
) -> IndexFit:
    """Fit the joint model from the two separate fits."""
    designs: List[np.ndarray] = []
    start: List[np.ndarray] = []
    for s, m, d in zip((s1, s2), margins, (joint.dist1, joint.dist2)):
        X, cols = s.eqs["mean"]
        b = m.fit.theta[: X.shape[1]]
        if null:
            j = cols.index(INTERCEPT)
            y_mean = float(np.sum(s.y) / np.sum(np.exp(s.offset)))
            X, b = X[:, [j]], np.array([np.log(max(y_mean, 1e-8))])
        designs.append(X)
        start.append(b)
        if joint.model in ("famoye", "copula"):
            for v in m.fit.theta[len(cols) :]:
                designs.append(np.ones((s.y.size, 1)))
                start.append(np.array([np.clip(v, -4.0, 3.0)]))
    D0 = np.ones((s1.y.size, 1)) if Z is None or null else Z
    designs.append(D0)
    mean2 = 1 + (len(joint.dist1.anc) if joint.model in ("famoye", "copula") else 0)

    def obs(etas: List[np.ndarray]) -> np.ndarray:
        e = list(etas)
        e[0] = e[0] + s1.offset
        e[mean2] = e[mean2] + s2.offset
        return np.asarray(joint.log_lik(s1.y, s2.y, e))

    starts = []
    for t in _dependence_starts(joint, s1.y, s2.y):
        tail = np.zeros(D0.shape[1])
        tail[0] = t
        first = [v.copy() for v in start]
        if joint.model == "common_shock":
            # the intercepts are those of the means net of the shock
            for e, s in ((0, s1), (1, s2)):
                share = np.exp(t) / max(float(s.y.mean()), 1e-8)
                cols = s.eqs["mean"][1]
                j = 0 if null else (cols.index(INTERCEPT) if INTERCEPT in cols else -1)
                if j >= 0:
                    first[e][j] += np.log(max(1.0 - share, 0.05))
        starts.append(np.concatenate(first + [tail]))
    return fit_index_ml(
        obs, designs, starts, weights=s1.weights, maxiter=maxiter, who=who
    )


def _names(
    joint: JointCount, s1: CountSample, s2: CountSample, Z: Optional[List[str]]
) -> Tuple[List[str], List[str]]:
    """Parameter names and index names."""
    names: List[str] = []
    index: List[str] = []
    own = joint.model in ("famoye", "copula")
    for e, (s, d) in enumerate(((s1, joint.dist1), (s2, joint.dist2)), start=1):
        names += [f"{s.dep_var}:{c}" for c in s.eqs["mean"][1]]
        index.append(f"mean{e}")
        if own:
            names += [f"{s.dep_var}:{a}" for a in d.anc]
            index += [f"{a}{e}" for a in d.anc]
    dep = joint.dependence[0]
    names += [dep] if Z is None else [f"{dep}:{c}" for c in Z]
    index.append("dependence")
    return names, index


def _warn(message: str, hint: str, kind: Any = StatsPAIWarning) -> None:
    warnings.warn(kind(message, recovery_hint=hint), stacklevel=5)


def _checks(
    who: str,
    joint: JointCount,
    fit: IndexFit,
    ll0: float,
    etas: List[np.ndarray],
    names: List[str],
    scalar: bool,
) -> bool:
    """Warnings about the fit; True when the dependence runs to zero."""
    at_zero = (
        scalar
        and joint.model in ("common_shock", "shared_frailty")
        and (float(np.exp(fit.theta[-1])) < 1e-3 and fit.ll <= ll0 + 1e-6)
    )
    if at_zero:
        _warn(
            f"{who}: {names[-1]} runs to minus infinity: the data show no "
            "positive association and the model reduces to two separate "
            "Poisson regressions; the dependence has no standard error.",
            "Use model='copula' or 'famoye', which allow a negative association.",
        )
        return True
    if not fit.converged:
        _warn(
            f"{who}: the likelihood did not reach an interior maximum (scaled "
            f"gradient {fit.criterion:.3g} after {fit.n_iter} iterations); the "
            "estimates are not reliable.",
            "Try simpler margins or model='common_shock'.",
            ConvergenceWarning,
        )
    flat = [
        n
        for j, n in enumerate(names)
        if "ln" in n.split(":")[-1] and fit.bread[j, j] > 2500.0
    ]
    if fit.converged and flat:
        _warn(
            f"{who}: the likelihood is flat in {flat}: that dispersion runs to "
            "zero and the margin is Poisson.",
            "Use dist='poisson' for that margin.",
            ConvergenceWarning,
        )
    if joint.model == "famoye":
        lo, hi = joint.bounds(etas)
        lam = float(fit.theta[-1])
        if not lo <= lam <= hi:
            _warn(
                f"{who}: lambda = {lam:.4g} lies outside [{lo:.4g}, {hi:.4g}], "
                "where every joint probability is non-negative at every row; "
                "the model assigns negative probability to some unobserved pairs.",
                "Use model='copula', whose probabilities are always valid.",
            )
    return False


def _fit(
    who: str,
    formulas: Tuple[str, str],
    data: Any,
    model: str,
    dist1: str,
    dist2: Optional[str],
    copula: str,
    *,
    lnshock: Any = None,
    exposure: Sequence[Optional[str]] = (None, None),
    offset: Sequence[Optional[str]] = (None, None),
    vce: Any = None,
    cluster: Any = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> BivariateCountResults:
    from ..core._agent_summary import resolve_weights_as
    from ..core._vcov_spec import parse_se_request
    from ._count_vce import split_opg_request

    if model not in MODELS:
        raise _refuse(
            who,
            f"model={model!r} is not one of {list(MODELS)}.",
            "Use model='common_shock' for the bivariate Poisson.",
        )
    if copula not in COPULAS:
        raise _refuse(
            who,
            f"copula={copula!r} is not one of {list(COPULAS)}.",
            "Use copula='normal'.",
        )
    d1 = resolve_dist(dist1, who)
    d2 = d1 if dist2 is None else resolve_dist(dist2, who)
    if model in ("common_shock", "shared_frailty"):
        if d1.name != "poisson" or d2.name != "poisson":
            raise _refuse(
                who,
                f"model={model!r} fixes the margins; dist1= / dist2= do not apply.",
                "Use model='copula' or 'famoye' to choose the margins.",
            )
    if lnshock is not None and model != "common_shock":
        raise _refuse(
            who,
            "lnshock= belongs to model='common_shock'.",
            "Drop lnshock=.",
        )
    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry=f"sp.{who}",
    )
    if weights_as == "sampling" and cluster is None and vce is None:
        vce = "robust"
    vce, opg = split_opg_request(vce, cluster, weights, who)
    req = parse_se_request(
        vce,
        cluster,
        function=who,
        supported=("nonrobust", "robust", "hc0", "hc1", "cluster"),
    )
    s1, s2, index = _samples(
        who, data, formulas, lnshock, exposure, offset, weights, req.cluster
    )
    d1, m1 = _margin(d1, s1, maxiter, who)
    d2, m2 = _margin(d2, s2, maxiter, who)
    joint, margins = JointCount(model, d1, d2, copula), (m1, m2)
    Z, z_names = s1.eqs.get("lnshock", (None, None))
    fit = _fit_joint(who, joint, s1, s2, Z, margins, maxiter)
    names, index_names = _names(joint, s1, s2, z_names)
    widths = []
    eqs: Dict[str, List[str]] = {}
    for nm in index_names:
        if nm in ("mean1", "mean2"):
            cols = (s1 if nm == "mean1" else s2).eqs["mean"][1]
        elif nm == "dependence" and z_names is not None:
            cols = z_names
        else:
            cols = [INTERCEPT]
        eqs[nm] = list(cols)
        widths.append(len(cols))
    ends = np.cumsum([0] + widths)
    positions = [np.arange(ends[i], ends[i + 1]) for i in range(len(widths))]
    one = np.ones((s1.y.size, 1))
    designs = []
    for nm in index_names:
        if nm == "mean1":
            designs.append(s1.eqs["mean"][0])
        elif nm == "mean2":
            designs.append(s2.eqs["mean"][0])
        else:
            designs.append(Z if nm == "dependence" and Z is not None else one)
    raw = [D @ fit.theta[p] for D, p in zip(designs, positions)]
    full = list(raw)
    full[0] = full[0] + s1.offset
    second = index_names.index("mean2")
    full[second] = full[second] + s2.offset

    ll_sep = margins[0].fit.ll + margins[1].fit.ll
    boundary = _checks(who, joint, fit, ll_sep, full, names, Z is None)
    if boundary:
        fit = fit._replace(
            bread=_drop_last(fit, designs, positions),
        )
    held = CountFit(
        fit, names, [positions[0], positions[-1]], index_names, {}, None, boundary
    )
    V, n_obs = count_vcov(held, s1, req.kind, weights_as, who, opg)

    has_const = all(INTERCEPT in s.eqs["mean"][1] for s in (s1, s2))
    slopes = sum(len(s.eqs["mean"][1]) for s in (s1, s2)) - 2
    slopes += 0 if z_names is None else len(z_names) - 1
    if has_const and slopes > 0:
        ll0 = _fit_joint(who, joint, s1, s2, Z, margins, maxiter, null=True).ll
        tests = likelihood_tests(fit.ll, ll0, slopes)
    else:
        tests = likelihood_tests(fit.ll, np.nan, 0)
    extra = len(names) - sum(len(m.names) for m in margins)
    chi2 = max(2.0 * (fit.ll - ll_sep), 0.0)
    half = model in ("common_shock", "shared_frailty") and extra == 1
    independence = {
        "statistic": "chibar2(01)" if half else f"chi2({extra})",
        "chi2": chi2,
        "df": extra,
        "p_value": (
            1.0
            if chi2 == 0
            else (0.5 if half else 1.0) * float(stats.chi2.sf(chi2, extra))
        ),
        "ll_separate": ll_sep,
    }
    _, natural, f, df = joint.dependence
    z = float(stats.norm.ppf(1 - alpha / 2))
    dependence = None
    if Z is None:
        t, se = float(fit.theta[-1]), float(np.sqrt(V[-1, -1]))
        dependence = {
            "parameter": natural,
            "estimate": float(f(t)),
            "std_error": float(abs(df(t)) * se),
            "ci_low": float(f(t - z * se)),
            "ci_high": float(f(t + z * se)),
        }
    k_par = len(names)
    margin_names = (
        "poisson"
        if model == "common_shock"
        else ("nb2" if model == "shared_frailty" else d1.name)
    )
    second_name = margin_names if model in MODELS[:2] else d2.name
    info: Dict[str, Any] = {
        "model_type": _LABELS[model]
        + (f" ({copula}; {d1.name}, {d2.name})" if model == "copula" else "")
        + (f" ({d1.name}, {d2.name})" if model == "famoye" else ""),
        "family": f"{margin_names}, {second_name}",
        "link": "log",
        "method": "Maximum likelihood",
        "model": model,
        "dist1": margin_names,
        "dist2": second_name,
        "copula": copula if model == "copula" else None,
        "formula1": formulas[0],
        "formula2": formulas[1],
        "dependence": dependence,
        "lr_independence": independence,
        "converged": bool(fit.converged),
        "n_iter": fit.n_iter,
        "ll": fit.ll,
        **tests,
        "aic": -2 * fit.ll + 2 * k_par,
        "bic": -2 * fit.ll + np.log(n_obs) * k_par,
        "vce": "opg" if opg else req.kind,
        "robust": "opg" if opg else req.kind,
        "cluster": req.cluster,
        "exposure": tuple(exposure),
        "offset": tuple(offset),
        "weights": weights,
        "weights_as": weights_as,
        "omitted": s1.omitted + s2.omitted,
        "alpha": alpha,
    }
    if s1.clusters is not None:
        info["n_clusters"] = int(len(pd.unique(s1.clusters)))
    if model == "famoye":
        info["lambda_bounds"] = joint.bounds(full)
    diagnostics: Dict[str, Any] = {
        "Log-Likelihood": fit.ll,
        "LR chi2": tests["lr_chi2"],
        "Prob > chi2": tests["lr_pvalue"],
        "AIC": info["aic"],
        "BIC": info["bic"],
        "LR test of independence": independence["chi2"],
        "LR test of independence (p)": independence["p_value"],
    }
    if dependence is not None:
        diagnostics[natural] = dependence["estimate"]
    mu1, mu2, _, _ = joint.margins(full)
    out = BivariateCountResults(
        params=pd.Series(fit.theta, index=names),
        std_errors=pd.Series(se_from_vcov(V), index=names),
        model_info=info,
        data_info={
            "nobs": n_obs,
            "df_model": slopes,
            "df_resid": n_obs - k_par,
            "dependent_var": f"{s1.dep_var}, {s2.dep_var}",
            "fitted_values": np.asarray(mu1, dtype=float),
            "residuals": s1.y - mu1,
            "y": s1.y,
            "y2": s2.y,
            "fitted_values2": np.asarray(mu2, dtype=float),
            "var_cov": V,
            "var_names": names,
            "n_params": k_par,
            "inference": "z",
            "llobs": fit.llobs,
            "sample_index": index,
        },
        diagnostics=diagnostics,
    )
    out._joint = joint
    out._fitted_indices = raw + [s1.offset, s2.offset]
    out._count_terms = {
        "eqs": eqs,
        "written": {
            "mean1": s1.terms["mean"],
            "mean2": s2.terms["mean"],
            "dependence": s1.terms.get("lnshock", []),
        },
        "positions": positions,
        "index_names": index_names,
        "formulas": {"mean1": formulas[0], "mean2": formulas[1]},
        "offsets": [(offset[0], exposure[0]), (offset[1], exposure[1])],
    }

    def adapter(predict: Optional[str] = None) -> Any:
        from ..postestimation._ldv_count_reg import BivariateCountModel

        return BivariateCountModel(out)

    out._margins_adapter = adapter
    return out


def _drop_last(
    fit: IndexFit, designs: List[np.ndarray], positions: List[np.ndarray]
) -> np.ndarray:
    """Inverse information with the last parameter held fixed."""
    from ._index_ml import _information_inverse

    k = fit.theta.size
    B = np.full((k, k), np.nan)
    B[:-1, :-1] = _information_inverse(fit.hessian[:-1, :-1])
    return B


@records_call("bivariate_count")
@offset_rule("bivariate_count", offsets=_OFFSETS, drop=False)
@weight_rule("bivariate_count", recorded=True)
def bivariate_count(
    formula1: str,
    formula2: str,
    data: Optional[pd.DataFrame] = None,
    model: str = "common_shock",
    *,
    dist1: str = "poisson",
    dist2: Optional[str] = None,
    copula: str = "normal",
    lnshock: Optional[Sequence[str]] = None,
    exposure1: Optional[str] = None,
    exposure2: Optional[str] = None,
    offset1: Optional[str] = None,
    offset2: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> BivariateCountResults:
    """Joint regression for two correlated counts.

    Parameters
    ----------
    formula1, formula2 : str
        ``"y1 ~ x1 + x2"`` and ``"y2 ~ x1"``; the regressors may differ.
    data : pd.DataFrame
        Rows complete for both equations are used.
    model : {'common_shock', 'shared_frailty', 'famoye', 'copula'}, \
default 'common_shock'
        ``'common_shock'``: ``Y1 = U1 + V``, ``Y2 = U2 + V`` with independent
        Poissons; the covariance is ``E(V) > 0`` and the mean of ``Yk`` is
        ``exp(xk'bk) + E(V)``. ``'shared_frailty'``: Poissons that share one
        gamma heterogeneity (Marshall-Olkin, ``bivcnto, molkin``), positive
        association and one dispersion. ``'famoye'``: Famoye's
        multiplicative factor with margins ``dist1`` / ``dist2``
        (``pfamoye``, ``famoye``, ``gfamoye``), either sign. ``'copula'``:
        margins joined by ``copula=``.
    dist1, dist2 : str, default 'poisson'
        Margins for ``'famoye'`` and ``'copula'``, any distribution of
        :func:`count_reg`; ``dist2=None`` repeats ``dist1``.
    copula : {'normal', 'frank', 'clayton'}, default 'normal'
        ``'clayton'`` is ``bivcnto``'s ``kimeldorf``.
    lnshock : list of str, optional
        Regressors of the log mean of the common shock.
    exposure1, exposure2, offset1, offset2 : str, optional
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
    cluster : str, optional
    weights : str, optional
        Weights of the log-likelihood.
    weights_as : {'frequency', 'sampling'}, optional
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    BivariateCountResults
        ``params`` named ``outcome:term``; ``predict(data, what=)`` for the
        means, joint probabilities and the correlation; ``model_info``:
        ``dependence`` (natural scale), ``lr_independence`` (against two
        separate regressions), ``ll``.

    Notes
    -----
    Famoye's ``lambda`` is limited to the range in which every probability
    is non-negative; it is reported in ``model_info['lambda_bounds']`` and a
    warning is issued outside it, where ``bivcnto`` says nothing.

    ``lr_independence`` is twice the log-likelihood difference with the two
    separate regressions. After ``molkin``, ``bivcnto`` prints another
    statistic (18.69 for 19.31 on the test data) and refers it to
    ``chi2(1)``; the value tested is on the boundary, so half that p-value is
    reported here. The lines ``/atanhtheta`` and ``/lnthetap1`` of its
    copula output hold the dependence parameter itself, not a transform of
    it: compare them with ``model_info['dependence']``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> z = rng.multivariate_normal([0, 0], [[1, -0.6], [-0.6, 1]], 600)
    >>> from scipy import stats
    >>> df = pd.DataFrame({"x": rng.normal(size=600)})
    >>> u = stats.norm.cdf(z)
    >>> df["a"] = stats.poisson.ppf(u[:, 0], np.exp(0.5 + 0.3 * df["x"]))
    >>> df["b"] = stats.poisson.ppf(u[:, 1], np.exp(0.8 - 0.2 * df["x"]))
    >>> fit = sp.bivariate_count("a ~ x", "b ~ x", data=df, model="copula")
    >>> bool(-0.75 < fit.model_info["dependence"]["estimate"] < -0.45)
    True

    References
    ----------
    [@xu2016regression; @cameron2013regression; @marshall1985family]
    """
    return _fit(
        "bivariate_count",
        (formula1, formula2),
        data,
        model,
        dist1,
        dist2,
        copula,
        lnshock=lnshock,
        exposure=(exposure1, exposure2),
        offset=(offset1, offset2),
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )


@records_call("bipoisson")
@offset_rule("bipoisson", offsets=_OFFSETS, drop=False)
@weight_rule("bipoisson", recorded=True)
def bipoisson(
    formula1: str,
    formula2: str,
    data: Optional[pd.DataFrame] = None,
    *,
    lnshock: Optional[Sequence[str]] = None,
    exposure1: Optional[str] = None,
    exposure2: Optional[str] = None,
    offset1: Optional[str] = None,
    offset2: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> BivariateCountResults:
    """Bivariate Poisson regression with a common shock.

    ``Y1 = U1 + V`` and ``Y2 = U2 + V`` with independent Poissons of means
    ``exp(x1'b1)``, ``exp(x2'b2)`` and ``exp(lnshock)`` (R
    ``bivpois::lm.bp``). :func:`bivariate_count` with
    ``model='common_shock'``.

    Parameters
    ----------
    formula1, formula2 : str
        ``"y1 ~ x1 + x2"`` and ``"y2 ~ x1"``.
    data : pd.DataFrame
    lnshock : list of str, optional
        Regressors of the log mean of the shock; ``None`` is a constant.
    exposure1, exposure2, offset1, offset2 : str, optional
        They scale the idiosyncratic means, not the shock.
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
    cluster : str, optional
    weights : str, optional
    weights_as : {'frequency', 'sampling'}, optional
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    BivariateCountResults
        ``model_info['dependence']`` is the mean of the shock, which is the
        covariance of the two counts given the regressors.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> shock = rng.poisson(0.7, 1500)
    >>> df = pd.DataFrame({"x": rng.normal(size=1500)})
    >>> df["a"] = rng.poisson(np.exp(0.5 + 0.4 * df["x"])) + shock
    >>> df["b"] = rng.poisson(np.exp(0.3 - 0.2 * df["x"])) + shock
    >>> fit = sp.bipoisson("a ~ x", "b ~ x", data=df)
    >>> bool(abs(fit.model_info["dependence"]["estimate"] - 0.7) < 0.2)
    True

    References
    ----------
    [@cameron2013regression]
    """
    return _fit(
        "bipoisson",
        (formula1, formula2),
        data,
        "common_shock",
        "poisson",
        None,
        "normal",
        lnshock=lnshock,
        exposure=(exposure1, exposure2),
        offset=(offset1, offset2),
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )
