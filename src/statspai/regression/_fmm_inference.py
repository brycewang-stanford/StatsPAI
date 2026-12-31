"""Covariance, delta-method margins and prediction for ``sp.fmm``."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple, cast

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core.utils import create_design_matrices
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _fmm_core as core
from ._design_rebuild import columns_of, rebuild
from ._optim_helpers import inverse_information, require_two_clusters, se_from_vcov


def _cons(name: str) -> str:
    return "_cons" if name in ("Intercept", "const", "_cons") else str(name)


def _check_outcome(y: np.ndarray, fam: str) -> None:
    if fam == "logit" and not np.all(np.isin(y, (0.0, 1.0))):
        raise MethodIncompatibility(
            "fmm: family='logit' needs a 0 / 1 outcome.",
            recovery_hint="Recode the outcome to 0 / 1, or use family='gaussian'.",
        )
    if fam == "poisson" and np.any(y < 0):
        raise MethodIncompatibility(
            "fmm: family='poisson' needs a non-negative outcome.",
            recovery_hint="Use family='gaussian' for an outcome that can be negative.",
        )
    if np.unique(y).size < 2:
        raise DataInsufficient(
            "fmm: the outcome is constant in the estimation sample.",
            recovery_hint="Check the sample restriction.",
        )


def covariance(
    H: np.ndarray,
    scores: np.ndarray,
    w: np.ndarray,
    vce: str,
    sampling: bool,
    clusters: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[int]]:
    A = -H
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise IdentificationFailure(
            "fmm: the information matrix is not positive definite at the "
            "maximum; some parameters are not identified.",
            recovery_hint="Use fewer classes or drop class covariates.",
            diagnostics={"min_eigenvalue": float(np.linalg.eigvalsh(A).min())},
        ) from None
    Ainv = inverse_information(H)
    if vce == "oim":
        return Ainv, None
    if vce == "robust":
        if sampling:
            u = w[:, None] * scores
            meat = u.T @ u
            N = float(len(w))
        else:
            meat = (scores * w[:, None]).T @ scores
            N = float(w.sum())
        return N / (N - 1.0) * Ainv @ meat @ Ainv, None
    G = require_two_clusters(clusters, "fmm")
    codes = pd.factorize(pd.Series(clusters))[0]
    u = np.zeros((G, scores.shape[1]))
    np.add.at(u, codes, w[:, None] * scores)
    return G / (G - 1.0) * Ainv @ (u.T @ u) @ Ainv, G


def _cs_jacobian(f: Any, theta: np.ndarray, h: float = 1e-30) -> np.ndarray:
    cols = []
    for j in range(theta.size):
        tc = theta.astype(complex)
        tc[j] += 1j * h
        cols.append(np.imag(f(tc)) / h)
    return np.column_stack(cols)


def margins(
    model: core.MixtureModel, theta: np.ndarray, V: np.ndarray, alpha: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``estat lcprob`` and ``estat lcmean`` with delta-method errors."""
    crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    wn = model.w / model.w.sum()
    labels = [f"{j}.Class" for j in range(1, model.K + 1)]

    def prob(t: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, wn @ np.exp(model.class_log_prior(t)))

    def mean(t: np.ndarray) -> np.ndarray:
        mu = model.class_mean(t)
        if mu.ndim == 3:  # K x J outcome probabilities, class by class
            return cast(np.ndarray, np.einsum("i,ikj->kj", wn, mu).ravel())
        return cast(np.ndarray, wn @ mu)

    index = pd.Index(labels, name="class")
    mean_index: Any = index
    density = model.density
    if density is not None and density.outcomes:
        mean_index = pd.MultiIndex.from_product(
            [labels, density.outcomes], names=["class", "outcome"]
        )
    bounded = model.family in (
        "logit",
        "probit",
        "cloglog",
        "mlogit",
        "ologit",
        "oprobit",
    )
    out = []
    for f, logit_ci, idx in ((prob, True, index), (mean, bounded, mean_index)):
        est = np.real(f(theta.astype(complex)))
        Jm = _cs_jacobian(f, theta)
        se = se_from_vcov(Jm @ V @ Jm.T)
        if logit_ci:
            with np.errstate(divide="ignore", invalid="ignore"):
                lg = np.log(est / (1.0 - est))
                half = crit * se / (est * (1.0 - est))
            lo, hi = 1.0 / (1.0 + np.exp(-(lg - half))), 1.0 / (
                1.0 + np.exp(-(lg + half))
            )
        else:
            lo, hi = est - crit * se, est + crit * se
        out.append(
            pd.DataFrame(
                {"estimate": est, "std_error": se, "conf_low": lo, "conf_high": hi},
                index=idx,
            )
        )
    return out[0], out[1]


def mean_frame(
    model: core.MixtureModel, mu: np.ndarray, index: Any, labels: List[str]
) -> pd.DataFrame:
    """Class means as a frame: one column per class, or per (class, outcome)
    pair for a categorical outcome."""
    if mu.ndim == 2:
        return pd.DataFrame(mu, index=index, columns=labels)
    assert model.density is not None
    cols = pd.MultiIndex.from_product(
        [labels, model.density.outcomes], names=["class", "outcome"]
    )
    return pd.DataFrame(mu.reshape(mu.shape[0], -1), index=index, columns=cols)


def mixture_mean(prior: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``sum_k pi_k mu_k``: ``n``, or ``n x J`` for a categorical outcome."""
    if mu.ndim == 2:
        return np.asarray((prior * mu).sum(axis=1))
    return np.asarray(np.einsum("ik,ikj->ij", prior, mu))


def mixture_frame(model: core.MixtureModel, m: np.ndarray, index: Any) -> pd.DataFrame:
    if m.ndim == 1:
        return pd.DataFrame({"marginal": m}, index=index)
    assert model.density is not None
    return pd.DataFrame(
        m, index=index, columns=pd.Index(model.density.outcomes, name="outcome")
    )


def design_on(
    formula: str,
    frame: pd.DataFrame,
    xnames: List[str],
    zcols: List[str],
    info: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(X, Z, y, rows)`` of ``frame`` in the column order of the fit; the
    outcome column must be present (any finite value will do). ``info`` is
    the design information of the fit, if it had any."""
    lhs, rhs = formula.split("~", 1)
    y_new, _ = create_design_matrices(f"{lhs} ~ 1", frame)
    X_new = rebuild(rhs, info, frame.loc[y_new.index], "fmm.predict")
    rows = np.asarray(X_new.index)
    X = columns_of(X_new, xnames, "fmm.predict")
    sub = frame.loc[rows]
    Z = np.column_stack(
        [sub[c].to_numpy(dtype=float) for c in zcols] + [np.ones(len(rows))]
    )
    return X, Z, np.asarray(y_new.loc[rows], dtype=float).ravel(), rows


def make_predictor(
    model: core.MixtureModel,
    theta: np.ndarray,
    formula: str,
    xnames: List[str],
    zcols: List[str],
    labels: List[str],
    info: Any,
    event: Optional[str] = None,
    levels: Optional[np.ndarray] = None,
    responses: Optional[List[str]] = None,
) -> Any:
    depvar_raw = formula.split("~", 1)[0].strip()
    needed = responses or [depvar_raw]

    def predict(newdata: pd.DataFrame, key: str) -> pd.DataFrame:
        nd = newdata.reset_index(drop=True)
        has_y = all(c in nd.columns for c in needed)
        if key == "classposteriorpr" and not has_y:
            raise ColumnNotFound(
                f"fmm.predict: type='classposteriorpr' needs the outcome "
                f"{', '.join(needed)} in newdata.",
                recovery_hint="Add the outcome column, or use type='classpr'.",
            )
        if key != "classposteriorpr" or not has_y:
            frame = nd.assign(**{depvar_raw: 0.0})
        elif levels is not None:
            codes = {v: float(i) for i, v in enumerate(levels)}
            frame = nd.assign(**{depvar_raw: nd[depvar_raw].map(codes).astype(float)})
        else:
            frame = nd.dropna(subset=needed) if responses else nd
        X, Z, y, rows = design_on(formula, frame, xnames, zcols, info)
        idx = newdata.index[rows]
        if key == "mu":
            return mean_frame(model, np.real(model.class_mean(theta, X)), idx, labels)
        prior = np.exp(np.real(model.class_log_prior(theta, Z)))
        if key == "classpr":
            return pd.DataFrame(prior, index=idx, columns=labels)
        if key == "marginal":
            mu = np.real(model.class_mean(theta, X))
            return mixture_frame(model, mixture_mean(prior, mu), idx)
        extra = None
        if "event" in model.extra:
            sub = nd.loc[rows]
            extra = {
                "event": (
                    np.ones(len(rows))
                    if event is None
                    else sub[event].to_numpy(dtype=float)
                )
            }
        if responses:
            extra = {"ys": nd.loc[rows, responses].to_numpy(dtype=float)}
        with np.errstate(all="ignore"):
            post = np.real(model.joint(theta, X=X, Z=Z, y=y, extra=extra)[2])
        return pd.DataFrame(post, index=idx, columns=labels)

    return predict
