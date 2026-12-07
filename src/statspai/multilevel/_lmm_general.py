"""
General linear mixed model engine for ``sp.mixed``.

The two-level and three-level random-intercept fits in :mod:`.lmm` use
specialised reduced forms.  This module handles everything beyond them:

* any number of random-effect terms, nested (``group=[school, child]``
  with random slopes at any level) or crossed (``crossed=True``, Stata
  ``|| _all: R.a || b:``, lme4 ``(1|a) + (1|b)``);
* level-1 residual covariance structures within the lowest-level groups
  (Stata ``residuals(independent | exchangeable | ar 1 | unstructured,
  t() by())``, R ``nlme::lme(correlation=, weights=varIdent())``).

Model and criterion
-------------------
``y = X beta + Z b + e`` with ``b ~ N(0, sigma2 Lambda Lambda')`` and
``e ~ N(0, sigma2 Omega)``, ``Omega`` block diagonal over the residual
blocks.  Whitening each block by ``K_b^{-1}`` (``Omega_b = K_b K_b'``)
reduces the model to the penalised least-squares form of Bates et al.
(lme4): with ``A = W Z Lambda`` and ``M = A'A + I``,

    -2 l_ML   = log|M| + log|Omega| + n (1 + log(2 pi r2 / n))
    -2 l_REML = log|M| + log|Omega| + log|S_XX| + (n-p)(1 + log(2 pi r2/(n-p)))

where ``S = D'D - D'A M^{-1} A'D`` for ``D = W [X, y]`` and ``r2`` is the
penalised residual sum of squares.  ``M`` is sparse; it is factorised
with SuperLU in a symmetric fill-reducing order.  ``sigma2`` is profiled
out; the relative covariance parameters are optimised with L-BFGS-B on a
central-difference gradient and finished with Newton steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from ..exceptions import MethodIncompatibility

__all__ = ["ReTerm", "ResidualSpec", "GeneralLMM", "fit_general_lmm"]

_LOG_2PI = float(np.log(2.0 * np.pi))
RESIDUAL_KINDS = ("independent", "exchangeable", "ar1", "unstructured")


@dataclass
class ReTerm:
    """One random-effect term: a grouping factor and its design columns."""

    level: str
    codes: np.ndarray  # (n,) integer codes 0..L-1
    labels: List[Any]  # level keys, length L
    Zt: np.ndarray  # (n, q) design (intercept first when present)
    names: List[str]
    cov_type: str
    key_cols: List[str] = field(default_factory=list)

    @property
    def q(self) -> int:
        return int(self.Zt.shape[1])

    @property
    def n_levels(self) -> int:
        return len(self.labels)

    @property
    def n_par(self) -> int:
        q = self.q
        if self.cov_type == "identity":
            return 1
        if self.cov_type == "diagonal":
            return q
        return q * (q + 1) // 2

    def lower(self, par: np.ndarray) -> np.ndarray:
        """Relative Cholesky factor from raw (unconstrained) entries."""
        q = self.q
        if self.cov_type == "identity":
            return np.asarray(par[0] * np.eye(q))
        if self.cov_type == "diagonal":
            return np.asarray(np.diag(par[:q]))
        L = np.zeros((q, q))
        L[np.tril_indices(q)] = par[: self.n_par]
        return L

    def raw_from_cov(self, G: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`lower` for a positive-definite ``G``."""
        if self.cov_type == "identity":
            return np.array([np.sqrt(G[0, 0])])
        if self.cov_type == "diagonal":
            return np.asarray(np.sqrt(np.diag(G)))
        return np.asarray(np.linalg.cholesky(G)[np.tril_indices(self.q)])

    def start(self) -> np.ndarray:
        if self.cov_type == "unstructured":
            return np.asarray(np.eye(self.q)[np.tril_indices(self.q)] * 0.5)
        return np.full(self.n_par, 0.5)

    def natural_names(self) -> List[str]:
        """Labels of the natural parameters (variances, covariances)."""
        lab = self.level
        if self.cov_type == "identity":
            if self.q == 1:
                return [f"var({self.names[0]}|{lab})"]
            return [f"var({','.join(self.names)}|{lab})"]
        out = [f"var({nm}|{lab})" for nm in self.names]
        if self.cov_type == "unstructured":
            for i in range(self.q):
                for j in range(i):
                    out.append(f"cov({self.names[j]},{self.names[i]}|{lab})")
        return out

    def natural(self, G: np.ndarray) -> List[float]:
        if self.cov_type == "identity":
            return [float(G[0, 0])]
        out = [float(G[i, i]) for i in range(self.q)]
        if self.cov_type == "unstructured":
            for i in range(self.q):
                for j in range(i):
                    out.append(float(G[i, j]))
        return out

    def cov_from_natural(self, v: np.ndarray) -> np.ndarray:
        q = self.q
        if self.cov_type == "identity":
            return np.asarray(v[0] * np.eye(q))
        G = np.diag(np.asarray(v[:q], dtype=float))
        if self.cov_type == "unstructured":
            k = q
            for i in range(q):
                for j in range(i):
                    G[i, j] = G[j, i] = v[k]
                    k += 1
        return np.asarray(G)

    def derivative_basis(self) -> List[np.ndarray]:
        """``dG / d psi_k`` for each natural parameter (all linear)."""
        q = self.q
        if self.cov_type == "identity":
            return [np.eye(q)]
        out = []
        for i in range(q):
            E = np.zeros((q, q))
            E[i, i] = 1.0
            out.append(E)
        if self.cov_type == "unstructured":
            for i in range(q):
                for j in range(i):
                    E = np.zeros((q, q))
                    E[i, j] = E[j, i] = 1.0
                    out.append(E)
        return out


@dataclass
class ResidualSpec:
    """Level-1 residual covariance within the residual blocks."""

    kind: str  # one of RESIDUAL_KINDS
    block: np.ndarray  # (n,) residual block code per row (contiguous after sort)
    by_codes: np.ndarray  # (n,) by-level code per row (zeros without by)
    by_labels: List[Any]
    by_name: Optional[str]
    time: Optional[np.ndarray]  # (n,) time values (ar1) or positions (unstructured)
    time_values: Optional[np.ndarray]  # distinct times (unstructured)
    #: per pattern: (by level, positions tuple, row index matrix (nb, m))
    patterns: List[Tuple[int, Tuple[float, ...], np.ndarray]] = field(
        default_factory=list
    )
    max_block: Dict[int, int] = field(default_factory=dict)

    @property
    def n_by(self) -> int:
        return len(self.by_labels)

    @property
    def T(self) -> int:
        return 0 if self.time_values is None else int(len(self.time_values))

    @property
    def trivial(self) -> bool:
        return self.kind == "independent" and self.n_by == 1

    # -- raw parameter layout ------------------------------------------------
    def n_par_level(self, lev: int) -> int:
        if self.kind == "unstructured":
            k = self.T * (self.T + 1) // 2
            return k - 1 if lev == 0 else k
        base = 0 if lev == 0 else 1  # log sd ratio vs the reference level
        if self.kind in ("exchangeable", "ar1"):
            base += 1
        return base

    @property
    def n_par(self) -> int:
        return int(sum(self.n_par_level(lev) for lev in range(self.n_by)))

    def start(self) -> np.ndarray:
        out: List[float] = []
        for lev in range(self.n_by):
            if self.kind == "unstructured":
                n_full = self.T * (self.T + 1) // 2
                v = np.zeros(n_full)  # log-Cholesky of the identity
                out.extend(v[1:] if lev == 0 else v)
            else:
                out.extend([0.0] * self.n_par_level(lev))
        return np.asarray(out, dtype=float)

    def _exch_lower(self, lev: int) -> float:
        m = self.max_block.get(lev, 2)
        return -1.0 / max(m - 1, 1)

    def level_pars(self, par: np.ndarray) -> List[np.ndarray]:
        out, k = [], 0
        for lev in range(self.n_by):
            n = self.n_par_level(lev)
            out.append(np.asarray(par[k : k + n]))
            k += n
        return out

    def relative_matrix(
        self,
        lev: int,
        pl: np.ndarray,
        positions: Sequence[float],
        times: Optional[np.ndarray],
    ) -> np.ndarray:
        """Relative covariance ``Omega_b`` of one block (sigma2 factored out)."""
        m = len(positions)
        if self.kind == "unstructured":
            T = self.T
            full = np.concatenate([[0.0], pl]) if lev == 0 else pl
            L = np.zeros((T, T))
            L[np.tril_indices(T)] = full
            d = np.arange(T)
            L[d, d] = np.exp(L[d, d])
            C = L @ L.T
            idx = np.asarray(positions, dtype=np.intp)
            return np.asarray(C[np.ix_(idx, idx)])
        scale = 1.0 if lev == 0 else float(np.exp(2.0 * pl[0]))
        off = 0 if lev == 0 else 1
        if self.kind == "independent":
            return np.asarray(scale * np.eye(m))
        if self.kind == "exchangeable":
            lo = self._exch_lower(lev)
            rho = lo + (1.0 - lo) / (1.0 + np.exp(-pl[off]))
            C = np.full((m, m), rho)
            np.fill_diagonal(C, 1.0)
            return np.asarray(scale * C)
        # ar1
        rho = float(np.tanh(pl[off]))
        t = np.asarray(times, dtype=float)
        lag = np.abs(t[:, None] - t[None, :])
        return np.asarray(scale * rho**lag)

    # -- natural parameters ----------------------------------------------------
    def natural_names(self) -> List[str]:
        names: List[str] = []
        for lev in range(self.n_by):
            tag = (
                ""
                if self.by_name is None
                else f": {self.by_name}={self.by_labels[lev]}"
            )
            if self.kind == "unstructured":
                tv: Any = self.time_values if self.time_values is not None else []
                for t in tv:
                    names.append(f"var(e{_fmt_time(t)}{tag})")
                for i in range(self.T):
                    for j in range(i):
                        names.append(
                            f"cov(e{_fmt_time(tv[j])},e{_fmt_time(tv[i])}{tag})"
                        )
                continue
            names.append(f"var(Residual{tag})")
            if self.kind == "exchangeable":
                names.append(f"cov(Residual{tag})")
            elif self.kind == "ar1":
                names.append(f"rho(Residual{tag})")
        return names

    def natural(self, par: np.ndarray, sigma2: float) -> List[float]:
        out: List[float] = []
        for lev, pl in enumerate(self.level_pars(par)):
            if self.kind == "unstructured":
                pos = list(range(self.T))
                C = sigma2 * self.relative_matrix(lev, pl, pos, None)
                out.extend(float(C[i, i]) for i in range(self.T))
                for i in range(self.T):
                    for j in range(i):
                        out.append(float(C[i, j]))
                continue
            scale = 1.0 if lev == 0 else float(np.exp(2.0 * pl[0]))
            var = sigma2 * scale
            out.append(var)
            off = 0 if lev == 0 else 1
            if self.kind == "exchangeable":
                lo = self._exch_lower(lev)
                rho = lo + (1.0 - lo) / (1.0 + np.exp(-pl[off]))
                out.append(var * rho)
            elif self.kind == "ar1":
                out.append(float(np.tanh(pl[off])))
        return out

    def raw_from_natural(self, v: np.ndarray) -> Tuple[np.ndarray, float]:
        """Inverse of :meth:`natural`: raw parameters and sigma2."""
        raw: List[float] = []
        k = 0
        sigma2 = np.nan
        for lev in range(self.n_by):
            if self.kind == "unstructured":
                T = self.T
                C = np.diag(np.asarray(v[k : k + T], dtype=float))
                kk = k + T
                for i in range(T):
                    for j in range(i):
                        C[i, j] = C[j, i] = v[kk]
                        kk += 1
                k = kk
                if lev == 0:
                    sigma2 = float(C[0, 0])
                L = np.linalg.cholesky(C / sigma2)
                d = np.arange(T)
                L[d, d] = np.log(L[d, d])
                flat = L[np.tril_indices(T)]
                raw.extend(flat[1:] if lev == 0 else flat)
                continue
            var = float(v[k])
            k += 1
            if lev == 0:
                sigma2 = var
            else:
                raw.append(0.5 * np.log(var / sigma2))
            if self.kind == "exchangeable":
                rho = float(v[k]) / var
                k += 1
                lo = self._exch_lower(lev)
                s = (rho - lo) / (1.0 - lo)
                raw.append(float(np.log(s / (1.0 - s))))
            elif self.kind == "ar1":
                raw.append(float(np.arctanh(v[k])))
                k += 1
        return np.asarray(raw, dtype=float), sigma2


def _fmt_time(t: Any) -> str:
    try:
        tf = float(t)
        return str(int(tf)) if tf == int(tf) else str(tf)
    except (TypeError, ValueError):
        return str(t)


# ---------------------------------------------------------------------------
# Profiled criterion
# ---------------------------------------------------------------------------


@dataclass
class _Eval:
    logdet_M: float
    logdet_R: float
    S: np.ndarray  # (p+1, p+1)
    lu: Any
    A: Any  # whitened Z Lambda (sparse)
    C: np.ndarray  # M^{-1} A' D  (Q, p+1)
    Lam: Any


class GeneralLMM:
    """Data and criterion of one general LMM (see the module docstring)."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        terms: Sequence[ReTerm],
        resid: ResidualSpec,
        reml: bool,
    ) -> None:
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.terms = list(terms)
        self.resid = resid
        self.reml = reml
        self.n, self.p = self.X.shape
        # Centre the response on pooled OLS: the criterion is unchanged and
        # the penalised residual sum of squares carries less cancellation.
        # The criterion is computed with the orthonormal factor of X = Q R
        # (better conditioned); log|X'V^-1 X| = log|Q'V^-1 Q| + log|R|^2.
        Qx, Rx = np.linalg.qr(self.X)
        self.Rx = Rx
        self.logdet_RtR = 2.0 * float(np.sum(np.log(np.abs(np.diag(Rx)))))
        self.beta0 = Qx.T @ self.y
        self.D = np.column_stack([Qx, self.y - Qx @ self.beta0])
        blocks, offsets = [], [0]
        for t in self.terms:
            rows = np.repeat(np.arange(self.n), t.q)
            cols = (t.codes[:, None] * t.q + np.arange(t.q)[None, :]).ravel()
            blocks.append(
                sparse.csr_matrix(
                    (t.Zt.ravel(), (rows, cols)), shape=(self.n, t.n_levels * t.q)
                )
            )
            offsets.append(offsets[-1] + t.n_levels * t.q)
        self.offsets = offsets
        self.Q = offsets[-1]
        self.Z = (
            sparse.hstack(blocks, format="csr")
            if blocks
            else sparse.csr_matrix((self.n, 0))
        )
        self.n_term_par = int(sum(t.n_par for t in self.terms))
        self.n_par = self.n_term_par + resid.n_par
        self._lambda_setup()
        self._resid_setup()

    # -- fixed sparsity structures ---------------------------------------------
    def _lambda_setup(self) -> None:
        """Sparsity of ``Lambda`` and the raw parameter behind each entry."""
        rows_l, cols_l, src_l = [], [], []
        poff, coff = 0, 0
        for t in self.terms:
            q = t.q
            if t.cov_type == "unstructured":
                ii, jj = np.tril_indices(q)
                src = poff + np.arange(ii.size)
            else:
                ii = jj = np.arange(q)
                src = poff + (
                    np.zeros(q, dtype=int) if t.cov_type == "identity" else np.arange(q)
                )
            lev = np.arange(t.n_levels)[:, None] * q
            rows_l.append((coff + lev + ii[None, :]).ravel())
            cols_l.append((coff + lev + jj[None, :]).ravel())
            src_l.append(np.tile(src, t.n_levels))
            poff += t.n_par
            coff += t.n_levels * q
        if not rows_l:
            self._lam: Any = None
            return
        ids = np.arange(sum(r.size for r in rows_l)) + 1.0
        lam = sparse.csc_matrix(
            (ids, (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(self.Q, self.Q),
        )
        self._lam = lam
        self._lam_src = np.concatenate(src_l)[(lam.data - 1).astype(np.intp)]

    def _resid_setup(self) -> None:
        rs = self.resid
        self._cache: Optional[Tuple[Any, np.ndarray, np.ndarray, float]] = None
        self._by_parts: Optional[List[Tuple[Any, np.ndarray, np.ndarray]]] = None
        self._W: Any = None
        self._DD: Optional[List[np.ndarray]] = None
        if rs.trivial:
            self._cache = self._products(self.Z, self.D, 0.0)
            return
        if rs.kind == "independent":
            # Diagonal whitening: one set of cross-products per by level.
            parts = []
            for lev in range(rs.n_by):
                rows = np.flatnonzero(rs.by_codes == lev)
                parts.append(self._products(self.Z[rows], self.D[rows], 0.0)[:3])
            self._by_parts = parts
            self._by_count = np.bincount(rs.by_codes, minlength=rs.n_by)
            # Z' diag(w) Z on the union sparsity: its data is linear in w.
            coos = [pt[0].tocoo() for pt in parts]
            lin = [c.row.astype(np.int64) * max(self.Q, 1) + c.col for c in coos]
            keys = np.unique(np.concatenate(lin)) if lin else np.zeros(0, np.int64)
            Wmap = np.zeros((keys.size, rs.n_by))
            for lev, (c, li) in enumerate(zip(coos, lin)):
                np.add.at(Wmap[:, lev], np.searchsorted(keys, li), c.data)
            rows_u, cols_u = keys // max(self.Q, 1), keys % max(self.Q, 1)
            U = sparse.csc_matrix(
                (np.arange(keys.size) + 1.0, (rows_u, cols_u)), shape=(self.Q, self.Q)
            )
            self._by_U = U
            self._by_Wmap = Wmap[(U.data - 1).astype(np.intp)]
            return
        rows_l, cols_l = [], []
        for _lev, _pos, idx in rs.patterns:
            m = idx.shape[1]
            rows_l.append(np.repeat(idx, m, axis=1).ravel())
            cols_l.append(np.tile(idx, (1, m)).ravel())
        ids = np.arange(sum(r.size for r in rows_l)) + 1.0
        W = sparse.csr_matrix(
            (ids, (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(self.n, self.n),
        )
        self._W = W
        self._W_perm = (W.data - 1).astype(np.intp)

    @staticmethod
    def _products(
        Zw: Any, Dw: np.ndarray, logdet: float
    ) -> Tuple[Any, np.ndarray, np.ndarray, float]:
        ZtZ = (Zw.T @ Zw).tocsc()
        ZtD = np.asarray(Zw.T @ Dw)
        DtD = np.asarray(Dw.T @ Dw)
        return ZtZ, ZtD, DtD, logdet

    # -- whitening ---------------------------------------------------------
    def _block_factors(self, rpar: np.ndarray) -> Tuple[List[np.ndarray], float]:
        rs = self.resid
        levs = rs.level_pars(rpar)
        out, logdet = [], 0.0
        for lev, pos, idx in rs.patterns:
            times = rs.time[idx[0]] if rs.time is not None else None
            C = rs.relative_matrix(lev, levs[lev], pos, times)
            K = np.linalg.cholesky(C)
            out.append(np.linalg.inv(K))
            logdet += idx.shape[0] * 2.0 * float(np.sum(np.log(np.diag(K))))
        return out, logdet

    def _cross_products(
        self, rpar: np.ndarray
    ) -> Tuple[Any, np.ndarray, np.ndarray, float]:
        rs = self.resid
        if self._cache is not None:
            return self._cache
        if self._by_parts is not None:
            levs = rs.level_pars(rpar)
            w = np.array([1.0] + [float(np.exp(-2.0 * pl[0])) for pl in levs[1:]])
            ZtZ = self._by_U.copy()
            ZtZ.data = self._by_Wmap @ w
            ZtD = sum(wl * pt[1] for wl, pt in zip(w, self._by_parts))
            DtD = sum(wl * pt[2] for wl, pt in zip(w, self._by_parts))
            logdet = float(np.sum(self._by_count * -np.log(w)))
            return ZtZ, np.asarray(ZtD), np.asarray(DtD), logdet
        Kinvs, logdet = self._block_factors(rpar)
        if self.Q == 0:
            # D' Omega^{-1} D from per-pattern position-pair cross-products.
            if self._DD is None:
                self._DD = [
                    np.einsum("bik,bjl->ijkl", self.D[idx], self.D[idx])
                    for _l, _p, idx in rs.patterns
                ]
            DtD = np.zeros((self.p + 1, self.p + 1))
            for DD, Ki in zip(self._DD, Kinvs):
                DtD += np.einsum("ij,ijkl->kl", Ki.T @ Ki, DD)
            return sparse.csc_matrix((0, 0)), np.zeros((0, self.p + 1)), DtD, logdet
        vals = np.concatenate(
            [
                np.tile(Ki.ravel(), idx.shape[0])
                for (_l, _p, idx), Ki in zip(rs.patterns, Kinvs)
            ]
        )
        W = self._W.copy()
        W.data = vals[self._W_perm]
        return self._products(W @ self.Z, W @ self.D, logdet)

    def Lambda(self, tpar: np.ndarray) -> Any:
        lam = self._lam.copy()
        lam.data = np.asarray(tpar, dtype=float)[self._lam_src]
        return lam

    def evaluate(self, par: np.ndarray) -> _Eval:
        par = np.asarray(par, dtype=float)
        tpar, rpar = par[: self.n_term_par], par[self.n_term_par :]
        ZtZ, ZtD, DtD, logdet_R = self._cross_products(rpar)
        if self.Q == 0:
            return _Eval(
                0.0, logdet_R, DtD, None, None, np.zeros((0, self.p + 1)), None
            )
        Lam = self.Lambda(tpar)
        M = (Lam.T @ ZtZ @ Lam + sparse.identity(self.Q)).tocsc()
        B = np.asarray(Lam.T @ ZtD)
        lu = splu(
            M,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        diagU = lu.U.diagonal()
        if np.any(diagU <= 0):
            raise np.linalg.LinAlgError("penalised system not positive definite")
        logdet_M = float(np.sum(np.log(diagU)))
        C = lu.solve(B)
        S = DtD - B.T @ C
        return _Eval(logdet_M, logdet_R, S, lu, None, C, Lam)

    def profiled_deviance(self, par: np.ndarray) -> float:
        try:
            ev = self.evaluate(par)
            p = self.p
            Sxx = ev.S[:p, :p]
            Lx = np.linalg.cholesky(Sxx)
            delta = np.linalg.solve(Sxx, ev.S[:p, p])
            r2 = float(ev.S[p, p] - ev.S[:p, p] @ delta)
        except np.linalg.LinAlgError:
            return 1e15
        if not np.isfinite(r2) or r2 <= 0:
            return 1e15
        dev = ev.logdet_M + ev.logdet_R
        if self.reml:
            nd = self.n - p
            dev += 2.0 * float(np.sum(np.log(np.diag(Lx)))) + self.logdet_RtR
            dev += nd * (1.0 + _LOG_2PI + np.log(r2 / nd))
        else:
            dev += self.n * (1.0 + _LOG_2PI + np.log(r2 / self.n))
        return float(dev)

    def deviance_sigma(self, full: np.ndarray) -> float:
        """Deviance with ``log sigma2`` as the last parameter (not profiled)."""
        par, log_s2 = full[:-1], float(full[-1])
        s2 = float(np.exp(log_s2))
        try:
            ev = self.evaluate(par)
            p = self.p
            Sxx = ev.S[:p, :p]
            Lx = np.linalg.cholesky(Sxx)
            delta = np.linalg.solve(Sxx, ev.S[:p, p])
            r2 = float(ev.S[p, p] - ev.S[:p, p] @ delta)
        except np.linalg.LinAlgError:
            return 1e15
        dev = ev.logdet_M + ev.logdet_R + r2 / s2
        if self.reml:
            nd = self.n - p
            dev += 2.0 * float(np.sum(np.log(np.diag(Lx)))) - p * log_s2
            dev += self.logdet_RtR
            dev += nd * _LOG_2PI + self.n * log_s2
        else:
            dev += self.n * (_LOG_2PI + log_s2)
        return float(dev)

    # -- natural parameters --------------------------------------------------
    def natural_names(self) -> List[str]:
        out: List[str] = []
        for t in self.terms:
            out.extend(t.natural_names())
        out.extend(self.resid.natural_names())
        return out

    def natural(self, full: np.ndarray) -> np.ndarray:
        par, s2 = full[:-1], float(np.exp(full[-1]))
        out: List[float] = []
        k = 0
        for t in self.terms:
            L = t.lower(par[k : k + t.n_par])
            k += t.n_par
            out.extend(t.natural(s2 * (L @ L.T)))
        out.extend(self.resid.natural(par[self.n_term_par :], s2))
        return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def _central_grad(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    g = np.zeros(x.size)
    for i in range(x.size):
        h = 1e-6 * max(1.0, abs(x[i]))
        e = np.zeros(x.size)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2.0 * h)
    return g


@dataclass
class GeneralFit:
    model: GeneralLMM
    par: np.ndarray
    deviance: float
    sigma2: float
    beta: np.ndarray
    cov_beta: np.ndarray
    converged: bool
    b: np.ndarray  # (Q,) BLUPs in the Z column order
    b_var: Optional[np.ndarray]  # (Q,) conditional variances or None
    full: np.ndarray  # par + log sigma2
    theta_cov: Optional[np.ndarray]  # inverse information of ``full``


def _sigma2_at(model: GeneralLMM, x: np.ndarray) -> float:
    ev = model.evaluate(x)
    p = model.p
    Sxx = ev.S[:p, :p]
    r2 = float(ev.S[p, p] - ev.S[:p, p] @ np.linalg.solve(Sxx, ev.S[:p, p]))
    return r2 / (model.n - p if model.reml else model.n)


def fit_general_lmm(
    model: GeneralLMM,
    maxiter: int = 1000,
    tol: float = 1e-10,
    start: Optional[np.ndarray] = None,
) -> GeneralFit:
    """Maximise the profiled (RE)ML criterion of ``model``."""
    from .glmm import _numerical_oim_cov

    f = model.profiled_deviance
    if start is None:
        x0 = np.concatenate([t.start() for t in model.terms] + [model.resid.start()])
    else:
        x0 = np.asarray(start, dtype=float)

    def half_full(z: np.ndarray) -> float:
        return 0.5 * model.deviance_sigma(z)

    def full_at(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, [np.log(_sigma2_at(model, x))]])

    converged = True
    x = x0
    theta_cov: Optional[np.ndarray] = None
    if model.n_par > 0:
        res = minimize(
            f,
            x0,
            jac=lambda z: _central_grad(f, z),
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": tol * 1e-3, "gtol": 1e-10},
        )
        x = res.x
        # Newton finish: the inverse of the profiled Hessian is the leading
        # block of the inverse full-parameter Hessian (log sigma2 last).
        theta_cov = _numerical_oim_cov(half_full, full_at(x))
        k = model.n_par
        moved = 0.0
        certified = False
        if theta_cov is not None:
            Hinv = theta_cov[:k, :k]
            fx = f(x)
            for _ in range(20):
                g = 0.5 * _central_grad(f, x)
                dec = float(g @ Hinv @ g)
                if dec < 1e-14 * max(1.0, abs(fx)):
                    certified = True
                    break
                step = Hinv @ g
                t = 1.0
                while t > 1e-4:
                    cand = x - t * step
                    fc = f(cand)
                    if fc <= fx:
                        break
                    t *= 0.5
                else:
                    # No decrease along the Newton direction: the noise
                    # floor of the numerical derivatives.
                    certified = dec < 1e-8 * max(1.0, abs(fx))
                    break
                moved = max(moved, float(np.max(np.abs(t * step))))
                x, fx = cand, fc
            if moved > 1e-7:
                theta_cov = _numerical_oim_cov(half_full, full_at(x))
        converged = certified or (bool(res.success) and theta_cov is None)
    dev = f(x)
    ev = model.evaluate(x)
    p = model.p
    Sxx = ev.S[:p, :p]
    delta = np.linalg.solve(Sxx, ev.S[:p, p])
    r2 = float(ev.S[p, p] - ev.S[:p, p] @ delta)
    nd = model.n - p if model.reml else model.n
    sigma2 = r2 / nd
    Rinv = np.linalg.inv(model.Rx)
    beta = Rinv @ (model.beta0 + delta)
    cov_beta = sigma2 * Rinv @ np.linalg.inv(Sxx) @ Rinv.T
    # BLUPs: b = Lambda M^{-1} A'(y - X beta) in whitened coordinates.
    b = np.zeros(model.Q)
    b_var: Optional[np.ndarray] = None
    if model.Q > 0:
        u = ev.C[:, p] - ev.C[:, :p] @ delta
        b = np.asarray(ev.Lam @ u)
        if model.Q <= 4000:
            Minv = ev.lu.solve(np.eye(model.Q))
            CX = ev.C[:, :p]
            Vu = Minv + CX @ np.linalg.solve(Sxx, CX.T)
            LV = np.asarray(ev.Lam @ Vu)
            b_var = sigma2 * np.asarray(ev.Lam.multiply(LV).sum(axis=1)).ravel()
    full = np.concatenate([x, [np.log(sigma2)]])
    if model.n_par == 0:
        theta_cov = _numerical_oim_cov(half_full, full)
    return GeneralFit(
        model=model,
        par=x,
        deviance=dev,
        sigma2=sigma2,
        beta=beta,
        cov_beta=cov_beta,
        converged=converged,
        b=b,
        b_var=b_var,
        full=full,
        theta_cov=theta_cov,
    )


def on_boundary(fit: GeneralFit, rel: float = 1e-4) -> bool:
    """Does some random-effect covariance sit on the singular boundary?"""
    k = 0
    for t in fit.model.terms:
        L = t.lower(fit.par[k : k + t.n_par])
        k += t.n_par
        d = np.abs(np.diag(L))
        if d.size and float(d.min()) < rel * max(float(d.max()), 1e-300):
            return True
        if d.size and float(d.max()) < 1e-6:
            return True
    return False


def natural_se(fit: GeneralFit) -> Optional[np.ndarray]:
    """Delta-method standard errors of the natural parameters."""
    if fit.theta_cov is None or not np.all(np.isfinite(fit.theta_cov)):
        return None
    if on_boundary(fit):
        # A singular random-effect covariance: the information is not
        # defined there (Stata prints no standard errors either).
        return None
    full = fit.full
    base = fit.model.natural(full)
    jac = np.zeros((base.size, full.size))
    for k in range(full.size):
        h = 1e-5 * max(1.0, abs(full[k]))
        up, dn = full.copy(), full.copy()
        up[k] += h
        dn[k] -= h
        jac[:, k] = (fit.model.natural(up) - fit.model.natural(dn)) / (2.0 * h)
    var = np.einsum("ij,jk,ik->i", jac, fit.theta_cov, jac)
    return np.asarray(np.sqrt(np.clip(var, 0.0, None)))


def residual_spec(
    df: pd.DataFrame,
    block_codes: np.ndarray,
    kind: str,
    time_col: Optional[str],
    by_col: Optional[str],
    func: str = "sp.mixed",
) -> ResidualSpec:
    """Build a :class:`ResidualSpec`; rows of ``df`` must be sorted by block."""
    n = len(df)
    if by_col is not None:
        by_codes, by_labels = pd.factorize(df[by_col], sort=True)
        by_labels = list(by_labels)
    else:
        by_codes, by_labels = np.zeros(n, dtype=np.intp), [None]
    by_codes = np.asarray(by_codes, dtype=np.intp)
    time: Optional[np.ndarray] = None
    time_values: Optional[np.ndarray] = None
    if kind in ("ar1", "unstructured"):
        if time_col is None:
            raise MethodIncompatibility(
                f"{func}: residuals={kind!r} needs residuals_time=<time column> "
                "(Stata: residuals(..., t(varname)))."
            )
        tv = pd.to_numeric(df[time_col], errors="raise").to_numpy(dtype=float)
        if kind == "ar1" and not np.allclose(tv, np.round(tv)):
            raise MethodIncompatibility(
                f"{func}: residuals='ar1' needs integer time values in "
                f"{time_col!r} (Stata: t() must be integer)."
            )
        if kind == "unstructured":
            time_values = np.unique(tv)
            time = np.searchsorted(time_values, tv).astype(float)
        else:
            time = tv
    # Independent residuals are uncorrelated: every row is its own block.
    blk = np.arange(n) if kind == "independent" else np.asarray(block_codes)
    starts = np.flatnonzero(np.r_[True, blk[1:] != blk[:-1]])
    if len(np.unique(blk)) != len(starts):
        raise MethodIncompatibility(
            f"{func}: residual blocks are not contiguous (internal)."
        )
    ends = np.r_[starts[1:], n]
    pats: Dict[Tuple[int, Tuple[float, ...]], List[np.ndarray]] = {}
    max_block: Dict[int, int] = {}
    for s, e in zip(starts, ends):
        rows = np.arange(s, e)
        levs = np.unique(by_codes[rows])
        if levs.size != 1:
            raise MethodIncompatibility(
                f"{func}: residuals_by={by_col!r} must be constant within each "
                "lowest-level group for residuals other than 'independent'."
            )
        lev = int(levs[0])
        if time is not None:
            tt = time[rows]
            if len(np.unique(tt)) != tt.size:
                raise MethodIncompatibility(
                    f"{func}: repeated time values within a group in "
                    f"{time_col!r}; residuals={kind!r} needs distinct times."
                )
            order = np.argsort(tt, kind="stable")
            rows = rows[order]
            key_pos: Tuple[float, ...] = (
                tuple(int(v) for v in time[rows])
                if kind == "unstructured"
                else tuple(float(v) - float(time[rows][0]) for v in time[rows])
            )
        else:
            key_pos = tuple(range(e - s))
        max_block[lev] = max(max_block.get(lev, 0), e - s)
        pats.setdefault((lev, key_pos), []).append(rows)
    patterns = [
        (lev, pos, np.vstack(rs).astype(np.intp)) for (lev, pos), rs in pats.items()
    ]
    if kind == "exchangeable" and max(max_block.values()) < 2:
        raise MethodIncompatibility(
            f"{func}: residuals='exchangeable' needs groups with two or more rows."
        )
    return ResidualSpec(
        kind=kind,
        block=blk,
        by_codes=by_codes,
        by_labels=by_labels,
        by_name=by_col,
        time=time,
        time_values=time_values,
        patterns=patterns,
        max_block=max_block,
    )
