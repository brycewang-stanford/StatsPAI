"""
Marginal likelihoods of multi-level GLMMs, one value per independent unit.

Two evaluators share one interface -- ``unit_loglik(eta, Gs, ...)`` and the
``unit`` (independent cluster) of every row:

* :class:`TreeLikelihood`: nested levels, adaptive quadrature of any order
  (:mod:`._glmm_tree`);
* :class:`SparseLaplace`: any random-effects design, crossed factors
  included, by the joint Laplace approximation

      log L ~ log f(y | b_hat) - b_hat' G^{-1} b_hat / 2
              - log|G| / 2 - log|Z' W Z + G^{-1}| / 2,

  ``W`` the observed information of the conditional log-likelihood in the
  linear predictor: Stata ``intmethod(laplace)``, glmmTMB, and lme4
  ``glmer`` for canonical links.

:class:`FamilyKernel` supplies the response model of ``meglm``; the ordinal
models pass their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

from ._glmm_tree import Tree, TreeState, tree_loglik

__all__ = [
    "Kernel",
    "FamilyKernel",
    "TreeLikelihood",
    "SparseLaplace",
    "quadrature_rule",
]


class Kernel(Protocol):
    """Row log-likelihoods at fixed model parameters, rows as at construction."""

    def curv_score(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Negative second and first derivative in the linear predictor."""

    def loglik(self, eta: np.ndarray, rows: slice) -> np.ndarray:
        """Log-likelihoods ``(rows, nodes)`` of ``eta`` of the same shape."""


@dataclass
class FamilyKernel:
    """A ``meglm`` family with its data (rows in the evaluator's order)."""

    fam: Any
    y: np.ndarray
    w: np.ndarray
    disp: Optional[float] = None
    observed: bool = True

    def curv_score(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = self.fam.inv_link(eta)
        if self.observed:
            W = self.fam.obs_weight(self.y, mu, self.w, self.disp)
        else:
            W = self.fam.irls_weight(mu, self.w, self.disp)
        return W, self.fam.score_eta(self.y, mu, self.w, self.disp)

    def loglik(self, eta: np.ndarray, rows: slice) -> np.ndarray:
        mu = self.fam.inv_link(eta)
        y, w = self.y[rows][:, None], self.w[rows][:, None]
        return np.asarray(self.fam.log_lik_vec(y, mu, w, self.disp))


def quadrature_rule(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and log weights (``k = 1``: Laplace)."""
    if k == 1:
        return np.zeros(1), np.array([0.5 * np.log(np.pi)])
    x, w = np.polynomial.hermite.hermgauss(k)
    return np.asarray(x), np.asarray(np.log(w))


class TreeLikelihood:
    """Nested levels: Laplace (``n_points=1``) or adaptive quadrature."""

    def __init__(
        self,
        df: pd.DataFrame,
        levels: Sequence[str],
        Zs: Sequence[np.ndarray],
        n_points: int,
    ) -> None:
        self.tree = Tree.build(df, levels, Zs)
        self.order = self.tree.order  # rows this evaluator expects
        self.nodes, self.log_weights = quadrature_rule(n_points)
        self.state = TreeState.zeros(self.tree)

    @property
    def unit_of_row(self) -> np.ndarray:
        return self.tree.row_group[0]

    @property
    def converged(self) -> bool:
        return self.state.converged

    def restart(self) -> None:
        self.state = TreeState.zeros(self.tree)

    def unit_loglik(
        self, eta_fixed: np.ndarray, Gs: Sequence[np.ndarray], kernel: Kernel
    ) -> Optional[np.ndarray]:
        return tree_loglik(
            self.tree,
            eta_fixed,
            Gs,
            kernel.curv_score,
            kernel.loglik,
            self.state,
            self.nodes,
            self.log_weights,
        )

    def modes(self) -> List[np.ndarray]:
        """Conditional modes per level, groups in order of first appearance."""
        out = []
        for b, pos in zip(self.state.b, self.tree.appearance):
            full = np.empty_like(b)
            full[pos] = b
            out.append(full)
        return out

    @property
    def labels(self) -> List[List[Any]]:
        return self.tree.labels


class SparseLaplace:
    """Joint Laplace approximation over any sparse random-effects design."""

    def __init__(
        self, df: pd.DataFrame, levels: Sequence[str], Zs: Sequence[np.ndarray]
    ) -> None:
        n = len(df)
        self.order = np.arange(n)
        blocks, self.labels, self.n_groups, self.q = [], [], [], []
        for lev, Zl in zip(levels, Zs):
            codes, labs = pd.factorize(df[lev])
            Zl = np.asarray(Zl, dtype=float).reshape(n, -1)
            q = Zl.shape[1]
            rows = np.repeat(np.arange(n), q)
            cols = (np.asarray(codes)[:, None] * q + np.arange(q)).ravel()
            blocks.append(
                sparse.csc_matrix((Zl.ravel(), (rows, cols)), (n, len(labs) * q))
            )
            self.labels.append(list(labs))
            self.n_groups.append(len(labs))
            self.q.append(q)
        self.Z = sparse.hstack(blocks, format="csc")
        self.Zt = self.Z.T.tocsc()
        self.b = np.zeros(self.Z.shape[1])
        self.converged = False
        # independent units: connected components of the row-effect graph
        from scipy.sparse.csgraph import connected_components

        graph = sparse.bmat([[None, self.Z], [self.Zt, None]], format="csr")
        graph.data = np.ones_like(graph.data)
        lab = np.asarray(connected_components(graph, directed=False)[1])
        self.n_units = int(lab.max()) + 1
        self.unit_of_row = lab[:n]
        self._unit_of_effect = lab[n:]

    def restart(self) -> None:
        self.b = np.zeros_like(self.b)

    def modes(self) -> List[np.ndarray]:
        out, k = [], 0
        for m, q in zip(self.n_groups, self.q):
            out.append(self.b[k : k + m * q].reshape(m, q))
            k += m * q
        return out

    def _factor(self, W: np.ndarray, Ginv: Any) -> Any:
        H = (self.Zt @ sparse.diags(W) @ self.Z + Ginv).tocsc()
        return splu(
            H,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )

    def unit_loglik(
        self, eta_fixed: np.ndarray, Gs: Sequence[np.ndarray], kernel: Kernel
    ) -> Optional[np.ndarray]:
        inv_blocks, logdet_G = [], []
        for G, m, q in zip(Gs, self.n_groups, self.q):
            sign, ld = np.linalg.slogdet(G)
            if sign <= 0 or not np.isfinite(ld):
                return None
            inv_blocks.append(sparse.kron(sparse.identity(m), np.linalg.inv(G)))
            logdet_G.append(np.full(m * q, ld / q))
        Ginv = sparse.block_diag(inv_blocks, format="csc")
        rows = slice(0, self.Z.shape[0])

        def integrand(b: np.ndarray) -> float:
            ll = kernel.loglik((eta_fixed + self.Z @ b)[:, None], rows)
            return float(np.sum(ll)) - 0.5 * float(b @ (Ginv @ b))

        b = self.b.copy()
        f_cur = integrand(b)
        done = self.converged = False
        for _ in range(60):
            W, s = kernel.curv_score(eta_fixed + self.Z @ b)
            try:
                step = self._factor(W, Ginv).solve(self.Zt @ s - Ginv @ b)
            except RuntimeError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            size = float(np.max(np.abs(step)))
            t = min(1.0, 5.0 * max(float(np.max(np.abs(b))), 1.0) / max(size, 1e-300))
            f_new = integrand(b + t * step)
            while not f_new >= f_cur - 1e-12 * abs(f_cur) and t > 1e-9:
                t *= 0.5
                f_new = integrand(b + t * step)
            b, f_cur = b + t * step, f_new
            if done:
                self.converged = True
                break
            # one more quadratically convergent step after the criterion
            done = t * size < 1e-10 * (1.0 + float(np.max(np.abs(b))))
        self.b = b
        eta = eta_fixed + self.Z @ b
        W, _ = kernel.curv_score(eta)
        try:
            lu = self._factor(W, Ginv)
        except RuntimeError:
            return None
        pivots = lu.U.diagonal()[lu.perm_c]
        if np.any(pivots <= 0):
            return None
        per_row = kernel.loglik(eta[:, None], rows)[:, 0]
        per_effect = (
            -0.5 * b * (Ginv @ b)
            - 0.5 * np.concatenate(logdet_G)
            - 0.5 * np.log(pivots)
        )
        out = np.bincount(
            self.unit_of_row, weights=per_row, minlength=self.n_units
        ) + np.bincount(
            self._unit_of_effect, weights=per_effect, minlength=self.n_units
        )
        return out if np.all(np.isfinite(out)) else None
