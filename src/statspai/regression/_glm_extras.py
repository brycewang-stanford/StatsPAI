"""Pieces of ``sp.glm`` for constrained fits and the canonical negative
binomial link.

* :func:`restrict` / :func:`unrestrict`: linear constraints by fitting the
  reduced model ``eta = (o + X b0) + (X N) g`` with ``b = b0 + N g``.
* :func:`nb_canonical_fit`: joint maximum likelihood of the coefficients and
  ``alpha`` under ``eta = ln(alpha mu / (1 + alpha mu))``. There the two are
  not orthogonal, so the standard errors of the coefficients come from the
  joint information. Stata's ``glm, family(nbinomial ml) link(nbinomial)``
  takes ``alpha`` from a log-link ``nbreg`` and holds it fixed instead.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..core._reframe import Frame
from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._index_ml import IndexFit, fit_index_ml
from ._nb_loglik import nb_log_pmf

__all__ = ["Restriction", "nb_canonical_cov", "nb_canonical_fit", "restrict"]


class Restriction(NamedTuple):
    """``b = b0 + N g``."""

    b0: np.ndarray
    N: np.ndarray
    labels: List[str]


def restrict(constraints: Any, names: Sequence[str], frame: Frame) -> Restriction:
    """Read ``constraints=`` (the grammar of :func:`statspai.test`).

    The restriction returned is on the coefficients of ``frame.Z``.
    """
    from ._ml_engine import linear_restrictions

    b0, N, labels, _, _ = linear_restrictions(constraints, names, "glm")
    if N.shape[1] == 0:
        raise MethodIncompatibility(
            "glm: the constraints fix every coefficient.",
            recovery_hint="Leave at least one coefficient free.",
            diagnostics={"constraints": labels},
        )
    if frame.changed:
        # b = T g: the same set of coefficients, with an orthonormal basis and
        # its shortest member on the centred columns
        back = np.linalg.inv(frame.T)
        N = np.linalg.qr(back @ N)[0]
        b0 = back @ b0
        b0 = b0 - N @ (N.T @ b0)
    return Restriction(b0, N, labels)


def unrestrict(results: Dict[str, Any], c: Restriction, frame: Frame) -> None:
    """Coefficients and covariance of the full vector, in place. A
    coefficient fixed by the constraints has variance zero."""
    V = c.N @ results["var_cov"] @ c.N.T
    V[np.abs(V) <= 1e-14 * np.max(np.abs(V))] = 0.0
    V = frame.vcov(V)
    results["params"] = frame.coef(c.b0 + c.N @ results["params"])
    results["var_cov"] = V
    results["std_errors"] = np.sqrt(np.clip(np.diag(V), 0.0, None))


def nb_canonical_fit(
    y: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray,
    offset: np.ndarray,
    maxiter: int,
) -> Tuple[IndexFit, float]:
    """``(joint fit, alpha)``; the last parameter of the fit is ``ln alpha``.

    The linear predictor is negative: a step that leaves the domain has
    likelihood minus infinity and is halved.
    """

    def obs(etas: List[np.ndarray]) -> np.ndarray:
        eta, size = etas[0] + offset, np.exp(-etas[1])
        ok = np.real(eta) < -1e-12
        e = np.where(ok, eta, -1.0)
        mu = size * np.exp(e) / -np.expm1(e)
        return np.where(ok, nb_log_pmf(y, mu, size), -np.inf)

    n, k = X.shape
    ybar = max(float(np.average(y, weights=weights)), 1e-8)
    constant = np.flatnonzero(np.all(X == X[:1], axis=0) & (X[0] != 0))
    starts = []
    for lna in (-1.0, 0.0, 1.0):
        b = np.zeros(k)
        target = -np.log1p(np.exp(-lna) / ybar)
        if constant.size:
            b[constant[0]] = (target - float(np.mean(offset))) / X[0, constant[0]]
        else:
            b = _lstsq(X, target - offset, rcond=None)[0]
        starts.append(np.r_[b, lna])
    fit = fit_index_ml(
        obs, [X, np.ones((n, 1))], starts, weights=weights, maxiter=maxiter, who="glm"
    )
    if not fit.converged:
        warnings.warn(
            ConvergenceWarning(
                "glm: the joint maximum of the coefficients and alpha under "
                "link='nbinomial' was not reached (scaled gradient "
                f"{fit.criterion:.3g}).",
                recovery_hint="Pass nb_alpha=, or use link='log'.",
            ),
            stacklevel=5,
        )
    return fit, float(np.exp(fit.theta[-1]))


def nb_canonical_cov(
    fit: IndexFit,
    robust: str,
    cluster: Any,
    weights: np.ndarray,
    frequency: bool,
    n_obs: int,
) -> np.ndarray:
    """Covariance of ``(b, ln alpha)`` from the joint fit."""
    from ..core._vcov import ml_vcov
    from .logit_probit import _frequency_vcov

    kind = "cluster" if cluster is not None else robust
    if kind not in ("nonrobust", "robust", "hc0", "hc1", "cluster"):
        raise MethodIncompatibility(
            f"glm: robust={robust!r} is not available with link='nbinomial' "
            "and an estimated alpha.",
            recovery_hint="Use 'robust', cluster=, or fix alpha with nb_alpha=.",
            diagnostics={"robust": robust},
        )
    clusters: Optional[np.ndarray] = None if cluster is None else np.asarray(cluster)
    scores = weights[:, None] * fit.scores
    if frequency:
        return np.asarray(
            _frequency_vcov(fit.bread, scores, weights, kind, clusters, float(n_obs))
        )
    return np.asarray(
        ml_vcov(
            fit.bread,
            scores if kind != "nonrobust" else None,
            kind=kind,
            clusters=clusters,
        )
    )
