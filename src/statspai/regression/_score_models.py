"""Derivatives of the conditional logit and of the models that nest it.

Each function returns the log-likelihood, the scores per case and the
Hessian, so a score (LM) test needs nothing but the evaluation of the larger
model at the restricted estimate.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

__all__ = ["clogit_derivatives", "mixing_scores", "nested_loglik"]


def clogit_derivatives(
    b: np.ndarray, X: np.ndarray, present: np.ndarray, chosen: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Conditional logit on ``(case, alternative, column)`` arrays."""
    n = X.shape[0]
    V = np.where(present, X @ b, -np.inf)
    top = V.max(axis=1, keepdims=True)
    e = np.exp(V - top)
    total = e.sum(axis=1)
    p = e / total[:, None]
    rows = np.arange(n)
    mean = np.einsum("nj,njk->nk", p, X)
    S = X[rows, chosen] - mean
    ll = float((V[rows, chosen] - top[:, 0] - np.log(total)).sum())
    H = mean.T @ mean - np.einsum("nj,njk,njl->kl", p, X, X)
    return ll, S, H


def nested_loglik(
    b: np.ndarray,
    lam: np.ndarray,
    X: np.ndarray,
    present: np.ndarray,
    chosen: np.ndarray,
    nest_of: np.ndarray,
    own: np.ndarray,
) -> np.ndarray:
    """Log-likelihood per case of the nested logit, complex-safe.

    ``nest_of[j]`` is the nest of alternative ``j`` and ``own[m]`` the
    position in ``lam`` of the dissimilarity parameter of nest ``m``
    (-1: one alternative, parameter fixed at 1). The utility-consistent
    normalisation: ``V / lambda`` within the nest.
    """
    n, J, _ = X.shape
    V = X @ b
    M = len(own)
    lam_m = np.array([1.0 if k < 0 else lam[k] for k in own])
    inclusive = np.zeros((n, M), dtype=V.dtype)
    here = np.zeros((n, M), bool)
    for m in range(M):
        inside = present & (nest_of == m)
        here[:, m] = inside.any(axis=1)
        Vm = V / lam_m[m]
        top = np.where(inside, Vm.real, -np.inf).max(axis=1)
        top = np.where(here[:, m], top, 0.0)
        terms = np.where(inside, np.exp(Vm - top[:, None]), 0.0)
        total = np.where(here[:, m], terms.sum(axis=1), 1.0)
        inclusive[:, m] = top + np.log(total)
    W = inclusive * lam_m
    top = np.where(here, W.real, -np.inf).max(axis=1)
    total = np.where(here, np.exp(W - top[:, None]), 0.0).sum(axis=1)
    rows = np.arange(n)
    mine = nest_of[chosen]
    return np.asarray(
        V[rows, chosen] / lam_m[mine]
        - inclusive[rows, mine]
        + W[rows, mine]
        - top
        - np.log(total)
    )


def mixing_scores(
    S: np.ndarray,
    X: np.ndarray,
    prob: np.ndarray,
    pairs: Sequence[Tuple[int, int]],
    person: np.ndarray,
) -> np.ndarray:
    """Scores of the covariances of random coefficients at zero variance.

    Averaging a likelihood ``L(b + e)`` over ``e`` with covariance ``W``
    gives ``L + tr(W L'') / 2``, so the score of ``W[k, l]`` is
    ``s_k s_l + h_kl`` (half of it for ``k = l``) with ``s`` and ``h`` the
    score and the Hessian of one person's log-likelihood. With one choice
    per person this is the score of the artificial variable
    ``(x_k - mean_k)(x_l - mean_l)`` of McFadden and Train.
    """
    n_people = int(person.max()) + 1
    total = np.zeros((n_people, S.shape[1]))
    np.add.at(total, person, S)
    mean = np.einsum("nj,njk->nk", prob, X)
    out = np.empty((n_people, len(pairs)))
    for q, (k, m) in enumerate(pairs):
        h = -(np.einsum("nj,nj,nj->n", prob, X[:, :, k], X[:, :, m]))
        h = h + mean[:, k] * mean[:, m]
        h_person = np.bincount(person, weights=h, minlength=n_people)
        value = total[:, k] * total[:, m] + h_person
        out[:, q] = 0.5 * value if k == m else value
    return out
