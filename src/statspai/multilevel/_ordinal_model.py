"""
Ordinal mixed models beyond one random intercept and fixed cutpoints.

For ordered ``y`` with ``K`` categories, ``F`` the logistic or the standard
normal distribution and ``eta = x'b + z'u``,

    P(y <= k | u) = F( (kappa_k + t'gamma_k - eta) / sigma ),
    sigma = exp(s'zeta).

* ``scale_covariates`` (``s``): the heteroskedastic ordered model, R
  ``ordinal::clmm2(scale = ~ s)``, Stata ``gllamm, link(soprobit) s()``;
* ``threshold_covariates`` (``t``): cutpoints that move with covariates
  (partial proportional odds), ``clmm2(nominal = ~ t)``, ``gllamm, thresh()``;
* nested or crossed grouping levels as in :func:`meglm`.

The same response model supplies the per-cluster likelihoods behind the
robust covariance of ``sp.meologit`` / ``sp.meoprobit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "OrdinalKernel",
    "OrdinalTail",
    "category_probabilities",
    "fit_ordinal_multilevel",
    "ordinal_robust",
]

_TINY = 1e-300


def _cdf(x: np.ndarray, link: str) -> np.ndarray:
    return np.asarray(special.ndtr(x) if link == "probit" else special.expit(x))


def _pdf(x: np.ndarray, link: str) -> np.ndarray:
    if link == "probit":
        return np.asarray(np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi))
    return np.asarray(special.expit(x) * special.expit(-x))


def _pdf_slope(x: np.ndarray, link: str) -> np.ndarray:
    """Derivative of the density; zero at the infinite cutpoints."""
    x0 = np.where(np.isfinite(x), x, 0.0)
    f = np.where(np.isfinite(x), _pdf(x0, link), 0.0)
    if link == "probit":
        return np.asarray(-x0 * f)
    return np.asarray(-f * np.tanh(0.5 * x0))


def _interval(hi: np.ndarray, lo: np.ndarray, link: str) -> np.ndarray:
    """``F(hi) - F(lo)``, from whichever tail keeps its digits."""
    upper = lo > 0
    a = np.where(upper, -lo, hi)
    b = np.where(upper, -hi, lo)
    return np.asarray(np.maximum(_cdf(a, link) - _cdf(b, link), _TINY))


@dataclass
class OrdinalKernel:
    """Row log-likelihoods given the cutpoints around each observed category."""

    hi: np.ndarray  # cutpoint above the observed category (inf for the last)
    lo: np.ndarray
    sigma: np.ndarray
    link: str
    cuts: Optional[np.ndarray] = None  # (n, K-1): use the expected curvature

    def curv_score(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a = (self.hi - eta) / self.sigma
        b = (self.lo - eta) / self.sigma
        p = _interval(a, b, self.link)
        score = (_pdf(b, self.link) - _pdf(a, self.link)) / p
        if self.cuts is not None:
            W = self._fisher(eta)
        else:
            slope = _pdf_slope(b, self.link) - _pdf_slope(a, self.link)
            # infinite where a trial value gives the category no probability
            with np.errstate(over="ignore", invalid="ignore"):
                W = score**2 + slope / p
        return W / self.sigma**2, score / self.sigma

    def _fisher(self, eta: np.ndarray) -> np.ndarray:
        assert self.cuts is not None
        n = eta.size
        inf = np.full((n, 1), np.inf)
        t = (self.cuts - eta[:, None]) / self.sigma[:, None]
        t = np.hstack([-inf, t, inf])
        p = _interval(t[:, 1:], t[:, :-1], self.link)
        d = _pdf(t[:, :-1], self.link) - _pdf(t[:, 1:], self.link)
        return np.asarray(np.sum(d**2 / p, axis=1))

    def loglik(self, eta: np.ndarray, rows: slice) -> np.ndarray:
        s = self.sigma[rows][:, None]
        a = (self.hi[rows][:, None] - eta) / s
        b = (self.lo[rows][:, None] - eta) / s
        return np.asarray(np.log(_interval(a, b, self.link)))


@dataclass
class OrdinalTail:
    """Parameters after the covariance block: cutpoints (first one, then log
    gaps), threshold effects (cutpoint by covariate) and scale effects."""

    y: np.ndarray  # 1..K
    K: int
    T: np.ndarray  # (n, m) threshold covariates
    S: np.ndarray  # (n, s) scale covariates
    link: str
    expected: bool = False

    @property
    def n(self) -> int:
        return int(self.K - 1 + (self.K - 1) * self.T.shape[1] + self.S.shape[1])

    def split(self, tail: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(kappa, gamma (K-1, m), zeta)``."""
        from ._ordinal import _unpack_thresholds

        c, m = self.K - 1, self.T.shape[1]
        gamma = tail[c : c + c * m].reshape(c, m)
        return _unpack_thresholds(tail[:c]), gamma, tail[c + c * m :]

    def kernel(self, tail: np.ndarray) -> OrdinalKernel:
        """Cutpoints that cross for some row give it probability zero: the
        likelihood is then minus infinity and the optimiser steps back."""
        kappa, gamma, zeta = self.split(tail)
        n = self.y.size
        cuts = kappa[None, :] + (self.T @ gamma.T if gamma.size else 0.0)
        cuts = np.broadcast_to(cuts, (n, self.K - 1))
        full = np.hstack([np.full((n, 1), -np.inf), cuts, np.full((n, 1), np.inf)])
        at = np.arange(n)
        return OrdinalKernel(
            hi=full[at, self.y],
            lo=full[at, self.y - 1],
            sigma=np.exp(self.S @ zeta) if zeta.size else np.ones(n),
            link=self.link,
            cuts=cuts if self.expected else None,
        )

    def scales(self) -> np.ndarray:
        """Steps that move the cutpoints / log scale by comparable amounts."""

        def inv_rms(M: np.ndarray) -> np.ndarray:
            rms = np.sqrt(np.mean(M**2, axis=0))
            return np.asarray(1.0 / np.where(rms > 0, rms, 1.0))

        return np.concatenate(
            [
                np.ones(self.K - 1),
                np.tile(inv_rms(self.T), self.K - 1),
                inv_rms(self.S),
            ]
        )


def encode_outcome(y_raw: pd.Series, name: str) -> Tuple[np.ndarray, List[Any]]:
    """Codes 1..K and the ordered categories of an ordinal outcome."""
    if isinstance(y_raw.dtype, pd.CategoricalDtype):
        # an unordered Categorical of text labels has alphabetical
        # categories unless they were declared; refuse it as sp.ologit does
        from ..regression.multinomial import require_ordered_outcome

        require_ordered_outcome(y_raw, function="meologit()")
        # The categories' order is the outcome order; a category with no
        # observation has no threshold to estimate (R clmm uses the
        # observed levels).
        levels = list(y_raw.cat.remove_unused_categories().cat.categories)
    elif pd.api.types.is_numeric_dtype(y_raw) or pd.api.types.is_bool_dtype(y_raw):
        levels = sorted(y_raw.dropna().unique().tolist())
    else:
        # Sorting labels alphabetically put "high" < "low" < "medium".
        raise MethodIncompatibility(
            f"meologit(): the outcome {name!r} is not numeric and not an ordered "
            "categorical, so the order of its categories is not known.",
            recovery_hint=(
                "Pass pd.Categorical(values, categories=[lowest, ..., highest], "
                "ordered=True), or numeric codes in outcome order."
            ),
            diagnostics={"dtype": str(y_raw.dtype)},
        )
    if len(levels) < 3:
        raise MethodIncompatibility(
            f"meologit() requires at least 3 outcome categories; got {len(levels)}."
        )
    where = {lev: k + 1 for k, lev in enumerate(levels)}
    return np.asarray([where[v] for v in y_raw], dtype=int), levels


def threshold_labels(levels: Sequence[Any]) -> List[str]:
    return [f"cut{k + 1}|{a}/{b}" for k, (a, b) in enumerate(zip(levels, levels[1:]))]


def fit_ordinal_multilevel(
    data: pd.DataFrame,
    y: str,
    x_fixed: List[str],
    levels: List[str],
    x_random: Union[Sequence[str], Mapping[str, Sequence[str]], None],
    cov_type: Union[str, Mapping[str, str]],
    noconstant: Union[bool, Sequence[str]],
    crossed: bool,
    offset: Optional[str],
    nAGQ: int,
    maxiter: int,
    tol: float,
    alpha: float,
    link: str,
    vce: str,
    cluster: Optional[str],
    scale: List[str],
    threshold: List[str],
) -> Any:
    """Fit on the general multi-level likelihood (:mod:`._glmm_nested`)."""
    from ._core import _independent_regressors, _prepare_frame
    from ._glmm_nested import (
        Layout,
        MarginalModel,
        _delta_se,
        _random_spec,
        check_node_count,
        fit_marginal,
        initial_covariances,
        random_designs,
    )
    from ._glmm_problem import SparseLaplace, TreeLikelihood
    from ._ordinal import _ordinal_glm_init
    from .glmm import MEGLMResult

    func = "meoprobit" if link == "probit" else "meologit"
    names, covs = _random_spec(levels, x_random, cov_type, noconstant, func)
    check_node_count(nAGQ, names, func)
    if crossed and nAGQ > 1:
        raise MethodIncompatibility(
            f"{func}(): crossed factors are fitted by the Laplace approximation "
            f"only (nAGQ=1), got nAGQ={nAGQ}.",
            recovery_hint="Pass nAGQ=1 with crossed=True.",
        )
    slopes = sorted({c for v in names.values() for c in v if c != "_cons"})
    extra = scale + threshold + ([offset] if offset else [])
    groups = levels + ([cluster] if cluster and cluster not in levels else [])
    df = _prepare_frame(data, y, x_fixed + extra, groups, slopes)
    if len(df) == 0:
        raise DataInsufficient(
            f"{func}(): no rows remain after dropping missing values.",
            recovery_hint="Check the outcome, regressors and group columns.",
        )
    x_fixed = _independent_regressors(df, x_fixed, func)
    codes, cats = encode_outcome(df[y], y)
    Zs = random_designs(df, levels, names)
    lik: Any = (
        SparseLaplace(df, levels, Zs) if crossed else TreeLikelihood(df, levels, Zs, 1)
    )
    df, codes = df.iloc[lik.order], codes[lik.order]
    X = df[x_fixed].to_numpy(dtype=float)
    off = df[offset].to_numpy(dtype=float) if offset else np.zeros(len(df))
    tail = OrdinalTail(
        y=codes,
        K=len(cats),
        T=df[threshold].to_numpy(dtype=float),
        S=df[scale].to_numpy(dtype=float),
        link=link,
    )
    _check_tail_design(tail, X, scale, threshold, x_fixed, func)
    model = MarginalModel(
        lik=lik,
        X=X,
        off=off,
        qs=[len(names[lev]) for lev in levels],
        cov_types=[covs[lev] for lev in levels],
        make_kernel=tail.kernel,
        n_extra=tail.n,
        extra_scale=tail.scales(),
    )
    layout = Layout(levels, names, covs, crossed, list(x_fixed))
    beta0, delta0 = _ordinal_glm_init(X, codes, tail.K, off)
    theta = np.concatenate(
        [beta0, initial_covariances(layout), delta0, np.zeros(tail.n - delta0.size)]
    )
    fit = fit_marginal(
        model,
        theta,
        df,
        layout,
        nAGQ,
        maxiter,
        tol,
        vce,
        cluster,
        lambda _t: ([], []),
        func,
    )
    k = model.p + model.n_cov

    def reported(t: np.ndarray) -> np.ndarray:
        kappa, gamma, zeta = tail.split(t)
        return np.concatenate([kappa, gamma.ravel(), zeta])

    est = reported(fit.theta[k:])
    se = np.full(est.size, np.nan)
    if fit.cov_full is not None:
        se = _delta_se(reported, fit.theta[k:], fit.cov_full[k:, k:])
    c, m = tail.K - 1, len(threshold)
    cuts = threshold_labels(cats)

    def table(v: np.ndarray) -> Optional[pd.DataFrame]:
        if not m:
            return None
        return pd.DataFrame(
            v[c : c + c * m].reshape(c, m), index=cuts, columns=threshold
        )

    def series(v: np.ndarray) -> Optional[pd.Series]:
        return pd.Series(v[c + c * m :], index=scale) if scale else None

    return MEGLMResult(
        family="ordinal",
        link=link,
        _x_fixed=list(x_fixed),
        _y_name=y,
        _cov_type=cov_type if isinstance(cov_type, str) else str(dict(covs)),
        _alpha=alpha,
        _offset_name=offset,
        _outcome_levels=list(cats),
        thresholds=pd.Series(est[:c], index=cuts),
        thresholds_se=pd.Series(se[:c], index=cuts),
        threshold_effects=table(est),
        threshold_effects_se=table(se),
        scale_effects=series(est),
        scale_effects_se=series(se),
        **fit.fields,
    )


def _check_tail_design(
    tail: OrdinalTail,
    X: np.ndarray,
    scale: List[str],
    threshold: List[str],
    x_fixed: List[str],
    func: str,
) -> None:
    both = [c for c in threshold if c in x_fixed]
    if both:
        raise MethodIncompatibility(
            f"{func}(): {both} are in both x_fixed and threshold_covariates; a "
            "common effect is the threshold effects all equal, so the two are "
            "not separately identified.",
            recovery_hint="Keep them in threshold_covariates only.",
            diagnostics={"columns": both},
        )
    for M, cols, what in ((tail.S, scale, "scale"), (tail.T, threshold, "threshold")):
        one = np.column_stack([np.ones(len(M)), M])
        if M.shape[1] and _matrix_rank(one) < one.shape[1]:
            raise MethodIncompatibility(
                f"{func}(): the {what}_covariates {cols} are collinear or " "constant.",
                recovery_hint="Drop constant or redundant columns; the constant "
                "of the scale is fixed at 1 and cutpoints have their own.",
                diagnostics={"columns": cols},
            )


def ordinal_robust(
    df: pd.DataFrame,
    group: str,
    cluster: str,
    X: np.ndarray,
    codes: np.ndarray,
    K: int,
    off: np.ndarray,
    slopes: List[str],
    cov_type: str,
    n_cov: int,
    observed: bool,
    link: str,
    n_points: int,
    theta: np.ndarray,
    cov_full: np.ndarray,
    loglik: float,
) -> Tuple[np.ndarray, int]:
    """Sandwich for the one-level fits of ``meologit``.

    Their parameters run (b, cutpoints, covariance); the per-cluster
    likelihoods here run (b, covariance, cutpoints).
    """
    from ._glmm_nested import MarginalModel
    from ._glmm_problem import TreeLikelihood
    from ._glmm_single import sandwich_from_model

    Z = df[["__intercept__"] + slopes].to_numpy(dtype=float)
    lik = TreeLikelihood(df, [group], [Z], n_points)
    o, n = lik.order, len(df)
    tail = OrdinalTail(
        codes[o], K, np.zeros((n, 0)), np.zeros((n, 0)), link, expected=not observed
    )
    model = MarginalModel(
        lik=lik,
        X=X[o],
        off=off[o],
        qs=[Z.shape[1]],
        cov_types=[cov_type],
        make_kernel=tail.kernel,
        n_extra=tail.n,
    )
    p, c = X.shape[1], K - 1
    perm = np.r_[np.arange(p), p + c + np.arange(n_cov), p + np.arange(c)]
    V, n_clusters = sandwich_from_model(
        model,
        theta[perm],
        cov_full[np.ix_(perm, perm)],
        df[cluster].to_numpy()[o],
        cluster,
        loglik,
        "meoprobit" if link == "probit" else "meologit",
    )
    back = np.argsort(perm)
    return V[np.ix_(back, back)], n_clusters


def category_probabilities(
    result: Any, data: pd.DataFrame, eta: np.ndarray
) -> pd.DataFrame:
    """``P(y = k)`` for every category at linear predictor ``eta``."""
    from ._predict import numeric_columns, require_columns

    cuts = np.broadcast_to(
        result.thresholds.to_numpy()[None, :], (len(data), result.n_thresholds)
    )
    sigma = np.ones(len(data))
    effects: Dict[str, Any] = {
        "threshold": result.threshold_effects,
        "scale": result.scale_effects,
    }
    if effects["threshold"] is not None:
        cols = list(effects["threshold"].columns)
        require_columns(data, cols, "new data")
        T = numeric_columns(data, cols, "threshold")
        cuts = cuts + T @ effects["threshold"].to_numpy().T
    if effects["scale"] is not None:
        cols = list(effects["scale"].index)
        require_columns(data, cols, "new data")
        S = numeric_columns(data, cols, "scale")
        sigma = np.exp(S @ effects["scale"].to_numpy())
    t = (cuts - eta[:, None]) / sigma[:, None]
    inf = np.full((len(data), 1), np.inf)
    t = np.hstack([-inf, t, inf])
    return pd.DataFrame(
        _interval(t[:, 1:], t[:, :-1], result.link),
        index=data.index,
        columns=list(result._outcome_levels),
    )
