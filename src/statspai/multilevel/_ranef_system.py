"""
Conditional distribution of the random effects, and predictions with them.

At the estimates write ``b = Lam u`` with ``Lam Lam' = G`` and let ``W`` be
the precision of the response given ``b`` (linear models: ``R^{-1}``;
GLMMs: the curvature of the conditional log-likelihood at the mode).  With
``M = Lam' Z'WZ Lam + I``,

    Var(b | y)  = Lam M^{-1} Lam'  =  (Z'WZ + G^{-1})^{-1},

also when ``G`` is singular.  Estimating ``beta`` as well, the inverse of
the joint precision ``[[X'WX, X'WZ], [Z'WX, Z'WZ + G^{-1}]]`` gives, for a
row with ``eta = x'beta + z'b`` and ``T = Var(b | y) Z'WX``,

    Var(eta_hat - eta) = (x - T'z)' V_beta (x - T'z) + z' Var(b | y) z,

the standard error of lme4 ``predict(se.fit = TRUE, re.form = NULL)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

from ..exceptions import MethodIncompatibility

__all__ = ["RanefTerm", "RanefSystem", "build_system"]

_BATCH = 2000


@dataclass
class RanefTerm:
    """One random-effects term: ``names`` per distinct value of ``key_cols``."""

    level: str
    key_cols: List[str]
    names: List[str]  # "_cons" or a column of the data
    labels: List[Any]
    G: np.ndarray
    b: np.ndarray  # (levels, q)

    @property
    def q(self) -> int:
        return len(self.names)

    def codes(self, data: pd.DataFrame) -> np.ndarray:
        """Position of every row's key among ``labels`` (-1: not in the fit)."""
        if len(self.key_cols) == 1:
            keys = list(data[self.key_cols[0]])
        else:
            keys = list(data[self.key_cols].itertuples(index=False, name=None))
        where = {
            (tuple(v) if len(self.key_cols) > 1 else v): i
            for i, v in enumerate(self.labels)
        }
        return np.asarray([where.get(k, -1) for k in keys], dtype=np.intp)

    def z(self, data: pd.DataFrame) -> np.ndarray:
        cols = [
            np.ones(len(data)) if n == "_cons" else data[n].to_numpy(dtype=float)
            for n in self.names
        ]
        return np.column_stack(cols)


@dataclass
class RanefSystem:
    """Everything :meth:`predict` needs, in sparse form."""

    terms: List[RanefTerm]
    A: Any  # Z'WZ (sparse)
    ZtWX: np.ndarray  # (Q, p), columns as the reported coefficients
    XtWX: np.ndarray
    X: Optional[np.ndarray] = None  # estimation rows, in data order
    Z: Any = None
    _lu: Any = field(default=None, repr=False)
    _Lam: Any = field(default=None, repr=False)
    _T: Optional[np.ndarray] = field(default=None, repr=False)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_lu"] = None  # SuperLU objects do not pickle
        return state

    def _prepare(self) -> None:
        if self._lu is not None:
            return
        blocks = []
        for t in self.terms:
            # symmetric square root: defined for singular G too
            val, vec = np.linalg.eigh(0.5 * (t.G + t.G.T))
            root = vec * np.sqrt(np.clip(val, 0.0, None))
            blocks.append(sparse.kron(sparse.identity(len(t.labels)), root))
        self._Lam = sparse.block_diag(blocks, format="csc")
        M = self._Lam.T @ self.A @ self._Lam + sparse.identity(self.A.shape[0])
        self._lu = splu(M.tocsc())
        self._T = self.cov_times(self.ZtWX)

    def cov_times(self, B: np.ndarray) -> np.ndarray:
        """``Var(b | y) B``."""
        self._prepare()
        return np.asarray(self._Lam @ self._lu.solve(np.asarray(self._Lam.T @ B)))

    @property
    def cov_beta(self) -> np.ndarray:
        """``Var(beta_hat)`` with the variance parameters held fixed."""
        self._prepare()
        assert self._T is not None
        return np.asarray(np.linalg.inv(self.XtWX - self.ZtWX.T @ self._T))

    def conditional_sd(self) -> List[np.ndarray]:
        """``sqrt(diag Var(b | y))`` per term, shaped like its effects."""
        from scipy.sparse.csgraph import connected_components

        self._prepare()
        Q = self.A.shape[0]
        # Effects in different connected components do not interact, so one
        # solve serves one effect of every component.
        pattern = abs(self._Lam) @ (abs(self.A) + sparse.identity(Q)) @ abs(self._Lam.T)
        comp = connected_components(pattern, directed=False)[1]
        order = np.argsort(comp, kind="stable")
        first = np.r_[True, comp[order][1:] != comp[order][:-1]]
        start = np.flatnonzero(first)
        rank = np.empty(Q, dtype=np.intp)
        rank[order] = np.arange(Q) - np.repeat(start, np.diff(np.r_[start, Q]))
        var = np.empty(Q)
        for a in range(0, int(rank.max()) + 1, _BATCH):
            hit = np.flatnonzero((rank >= a) & (rank < a + _BATCH))
            E = np.zeros((Q, int(min(rank.max() + 1 - a, _BATCH))))
            E[hit, rank[hit] - a] = 1.0
            var[hit] = self.cov_times(E)[hit, rank[hit] - a]
        out, k = [], 0
        for t in self.terms:
            m = t.b.size
            out.append(np.sqrt(np.clip(var[k : k + m], 0.0, None)).reshape(t.b.shape))
            k += m
        return out

    def joint_sd(self) -> List[np.ndarray]:
        """``sqrt(diag Var(b_hat - b))``: :meth:`conditional_sd` plus the
        estimation error of ``beta`` (Stata ``predict, reses`` after
        ``mixed``)."""
        self._prepare()
        T = np.asarray(self._T)
        extra = np.einsum("ij,jk,ik->i", T, self.cov_beta, T)
        out, k = [], 0
        for sd in self.conditional_sd():
            part = extra[k : k + sd.size].reshape(sd.shape)
            out.append(np.sqrt(sd**2 + part))
            k += sd.size
        return out

    def ranef_se(self, like: pd.DataFrame, joint: bool = False) -> pd.DataFrame:
        """Standard errors laid out as the frame of random effects."""
        rows = []
        for t, sd in zip(
            self.terms, self.joint_sd() if joint else self.conditional_sd()
        ):
            rows.append(pd.DataFrame(sd, columns=t.names))
        out = pd.concat(rows, ignore_index=True)[list(like.columns)]
        out.index = like.index
        return out

    def set_modes(self, ZtWr: np.ndarray) -> None:
        """Best linear unbiased predictions ``b = Var(b | y) Z'W(y - Xb)``."""
        b, k = self.cov_times(ZtWr), 0
        for t in self.terms:
            m = len(t.labels) * t.q
            t.b = b[k : k + m].reshape(len(t.labels), t.q)
            k += m

    def design(self, data: pd.DataFrame) -> Tuple[Any, np.ndarray, int]:
        """Sparse ``Z`` of new rows, the prior variance of effects of unseen
        levels per row, and the number of rows with one."""
        n = len(data)
        blocks = []
        extra = np.zeros(n)
        unseen = np.zeros(n, dtype=bool)
        for t in self.terms:
            codes, Zt = t.codes(data), t.z(data)
            new = codes < 0
            extra[new] += np.einsum("ni,ij,nj->n", Zt[new], t.G, Zt[new])
            unseen |= new
            rows = np.repeat(np.flatnonzero(~new), t.q)
            cols = (codes[~new][:, None] * t.q + np.arange(t.q)).ravel()
            blocks.append(
                sparse.csr_matrix(
                    (Zt[~new].ravel(), (rows, cols)), (n, len(t.labels) * t.q)
                )
            )
        return sparse.hstack(blocks, format="csr"), extra, int(unseen.sum())

    def effect(self, Z: Any) -> np.ndarray:
        return np.asarray(Z @ np.concatenate([t.b.ravel() for t in self.terms]))

    def variance(
        self, X: np.ndarray, Z: Any, extra: np.ndarray, V_beta: Optional[np.ndarray]
    ) -> np.ndarray:
        """``Var(eta_hat - eta)`` per row (``V_beta=None``: the conditional one)."""
        self._prepare()
        V = self.cov_beta if V_beta is None else np.asarray(V_beta)
        D = X - np.asarray(Z @ self._T)
        out = np.einsum("ni,ij,nj->n", D, V, D) + extra
        for a in range(0, Z.shape[0], _BATCH):
            Zb = Z[a : a + _BATCH]
            half = np.asarray((Zb @ self._Lam).todense())
            out[a : a + _BATCH] += np.sum(half * self._lu.solve(half.T).T, axis=1)
        return np.asarray(out)


def build_system(
    df: pd.DataFrame, terms: Sequence[RanefTerm], X: np.ndarray, W: np.ndarray
) -> RanefSystem:
    """System of a fit with independent rows of precision ``W``."""
    shell = RanefSystem(list(terms), None, np.zeros((0, 0)), np.zeros((0, 0)))
    Z, _, unseen = shell.design(df)
    if unseen:
        raise MethodIncompatibility("random-effect labels do not cover the sample.")
    WX = W[:, None] * X
    shell.A = (Z.T @ sparse.diags(W) @ Z).tocsc()
    shell.ZtWX = np.asarray(Z.T @ WX)
    shell.XtWX = np.asarray(X.T @ WX)
    shell.X, shell.Z = X, Z
    return shell


def linear_model_system(result: Any) -> RanefSystem:
    """System of a two-level or three-level random-intercept ``sp.mixed`` fit.

    Built on first use from the group blocks the result keeps.
    """
    blocks = result._blocks
    n, s2 = int(result.n_obs), float(result._sigma2)
    rows = np.concatenate([b.row_idx for b in blocks])
    inv = np.empty(n, dtype=np.intp)
    inv[rows] = np.arange(n)
    X = np.vstack([b.X for b in blocks])[inv]
    y = np.concatenate([b.y for b in blocks])[inv]
    sizes = [b.n for b in blocks]
    cols = list(result._group_cols)
    vc = result.variance_components
    frame = pd.DataFrame(index=range(n))
    terms = []
    if len(cols) == 2:  # blocks keyed by (outer, inner)
        for j, c in enumerate(cols):
            vals = np.empty(len(blocks), dtype=object)
            vals[:] = [b.key[j] for b in blocks]
            frame[c] = np.repeat(vals, sizes)[inv]
        for j, c in enumerate(cols):
            labels = (
                list(dict.fromkeys(b.key[0] for b in blocks))
                if j == 0
                else [b.key for b in blocks]
            )
            G = np.array([[float(vc[f"var(_cons|{c})"])]])
            terms.append(
                RanefTerm(
                    c, cols[: j + 1], ["_cons"], labels, G, np.zeros((len(labels), 1))
                )
            )
    else:
        vals = np.empty(len(blocks), dtype=object)
        vals[:] = [b.key for b in blocks]
        frame[cols[0]] = np.repeat(vals, sizes)[inv]
        names = list(result._random_names)
        Z = np.vstack([b.Z for b in blocks])[inv]
        for k, name in enumerate(names):
            if name != "_cons":
                frame[name] = Z[:, k]
        b = np.vstack([result.blups[bl.key] for bl in blocks])
        terms.append(
            RanefTerm(cols[0], cols, names, list(vals), np.asarray(result._G), b)
        )
    system = build_system(frame, terms, X, np.full(n, 1.0 / s2))
    if len(cols) == 2:
        resid = y - X @ np.asarray(result.fixed_effects, dtype=float)
        system.set_modes(np.asarray(system.Z.T @ (resid / s2)))
    return system


def general_system(fit: Any, rows: np.ndarray) -> Optional[RanefSystem]:
    """System of a :func:`._lmm_general.fit_general_lmm` fit (residual
    structures included); ``rows`` puts its rows in data order."""
    model = fit.model
    if not model.Q:
        return None
    nat = model.natural(fit.full)
    terms, k = [], 0
    for ti, t in enumerate(model.terms):
        n_nat = len(t.natural_names())
        G = np.asarray(t.cov_from_natural(nat[k : k + n_nat]))
        k += n_nat
        b = fit.b[model.offsets[ti] : model.offsets[ti + 1]]
        terms.append(
            RanefTerm(
                t.level,
                list(t.key_cols),
                list(t.names),
                list(t.labels),
                G,
                b.reshape(t.n_levels, t.q),
            )
        )
    ZtZ, ZtD, DtD, _ = model._cross_products(fit.par[model.n_term_par :])
    p, Rx, s2 = model.p, model.Rx, fit.sigma2
    return RanefSystem(
        terms,
        ZtZ / s2,
        ZtD[:, :p] @ Rx / s2,
        Rx.T @ DtD[:p, :p] @ Rx / s2,
        X=model.X[rows],
        Z=model.Z.tocsr()[rows],
    )
