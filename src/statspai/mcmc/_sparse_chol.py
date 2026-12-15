"""Sparse Cholesky factor of a precision matrix.

SciPy has a sparse LU but no sparse Cholesky, and the packages that wrap
CHOLMOD carry a licence this project does not take. What a Gaussian Markov
random field needs is small: a fill-reducing order, ``L`` with
``P Q P' = L L'``, its log determinant, solves, draws and the marginal
variances ``diag(Q^{-1})``. The factor is computed row by row from the
elimination tree; the variances come from the backward recursion for the
selected inverse, which only visits the pattern of ``L``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import sparse

from ..exceptions import NumericalInstability

_KERNEL: Dict[str, Any] = {}


def _symbolic_py(n: Any, up: Any, ui: Any) -> Any:
    """Elimination tree and column counts of ``L``. ``up, ui`` hold the
    strict upper triangle by columns (the strict lower one by rows)."""
    parent = np.full(n, -1, np.int64)
    flag = np.full(n, -1, np.int64)
    count = np.ones(n, np.int64)
    for k in range(n):
        flag[k] = k
        for p in range(up[k], up[k + 1]):
            i = ui[p]
            while flag[i] != k:
                if parent[i] == -1:
                    parent[i] = k
                count[i] += 1
                flag[i] = k
                i = parent[i]
    return parent, count


def _numeric_py(
    n: Any, up: Any, ui: Any, ux: Any, diag: Any, parent: Any, lp: Any
) -> Any:
    """``L`` by columns, rows increasing, the diagonal first. Returns the
    row indices, the values and the first column with a pivot <= 0 (-1)."""
    nnz = lp[n]
    li = np.empty(nnz, np.int64)
    lx = np.empty(nnz)
    top = lp[:n].copy()  # next free slot of every column
    x = np.zeros(n)
    flag = np.full(n, -1, np.int64)
    stack = np.empty(n, np.int64)
    path = np.empty(n, np.int64)
    for k in range(n):
        flag[k] = k
        s = n
        for p in range(up[k], up[k + 1]):
            i = ui[p]
            x[i] = ux[p]
            m = 0
            while flag[i] != k:
                path[m] = i
                m += 1
                flag[i] = k
                i = parent[i]
            while m > 0:
                m -= 1
                s -= 1
                stack[s] = path[m]
        d = diag[k]
        for t in range(s, n):
            j = stack[t]
            v = x[j] / lx[lp[j]]
            x[j] = 0.0
            for q in range(lp[j] + 1, top[j]):
                x[li[q]] -= lx[q] * v
            d -= v * v
            li[top[j]] = k
            lx[top[j]] = v
            top[j] += 1
        if not d > 0.0:
            return li, lx, k
        li[top[k]] = k
        lx[top[k]] = np.sqrt(d)
        top[k] += 1
    return li, lx, -1


def _lower_py(n: Any, lp: Any, li: Any, lx: Any, b: Any) -> Any:
    """Solve ``L x = b`` in place, ``b`` with the right-hand sides in rows."""
    for r in range(b.shape[0]):
        x = b[r]
        for j in range(n):
            v = x[j] / lx[lp[j]]
            x[j] = v
            if v != 0.0:
                for q in range(lp[j] + 1, lp[j + 1]):
                    x[li[q]] -= lx[q] * v


def _upper_py(n: Any, lp: Any, li: Any, lx: Any, b: Any) -> Any:
    """Solve ``L' x = b`` in place, right-hand sides in rows."""
    for r in range(b.shape[0]):
        x = b[r]
        for j in range(n - 1, -1, -1):
            v = x[j]
            for q in range(lp[j] + 1, lp[j + 1]):
                v -= lx[q] * x[li[q]]
            x[j] = v / lx[lp[j]]


def _inverse_py(n: Any, lp: Any, li: Any, lx: Any) -> Any:
    """Entries of ``(L L')^{-1}`` on the pattern of ``L``."""
    z = np.zeros(lp[n])
    col = np.zeros(n)
    for j in range(n - 1, -1, -1):
        a, b = lp[j], lp[j + 1]
        d = lx[a]
        # col = Z[i, below] * L[below, j], accumulated over the symmetric
        # pattern: the rows below the diagonal of column j form a clique
        for q in range(a + 1, b):
            col[li[q]] = 0.0
        for q in range(a + 1, b):
            k, lkj = li[q], lx[q]
            r = lp[k]
            end = lp[k + 1]
            for p in range(q, b):
                i = li[p]
                while r < end and li[r] < i:
                    r += 1
                zik = z[r]
                col[i] += zik * lkj
                if i != k:
                    col[k] += zik * lx[p]
        acc = 0.0
        for q in range(a + 1, b):
            z[q] = -col[li[q]] / d
            acc += lx[q] * z[q]
        z[a] = (1.0 / d - acc) / d
    return z


def _kernel(name: str) -> Any:
    if not _KERNEL:
        from numba import njit

        for key, fn in (
            ("symbolic", _symbolic_py),
            ("numeric", _numeric_py),
            ("lower", _lower_py),
            ("upper", _upper_py),
            ("inverse", _inverse_py),
        ):
            _KERNEL[key] = njit(cache=True)(fn)
    return _KERNEL[name]


class SparsePattern:
    """A fill-reducing order for one sparsity pattern."""

    def __init__(self, pattern: Any) -> None:
        from scipy.sparse.linalg import splu

        n = pattern.shape[0]
        # the order is the one SuperLU finds for a symmetric pattern; the
        # values only have to make the matrix well conditioned
        a = sparse.csc_matrix(pattern)
        a = abs(a) + abs(a).T
        a = a + sparse.diags(np.asarray(a.sum(axis=1)).ravel() + 1.0)
        lu = splu(
            sparse.csc_matrix(a),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        self.n = n
        # perm[new] = old
        self.perm = np.argsort(np.asarray(lu.perm_c, dtype=np.int64))

    def _upper(self, q: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b = sparse.csc_matrix(q)[self.perm][:, self.perm]
        u = sparse.csc_matrix(sparse.triu(b, 1))
        u.sort_indices()
        return (
            u.indptr.astype(np.int64),
            u.indices.astype(np.int64),
            u.data.astype(float),
            np.asarray(b.diagonal(), dtype=float),
        )

    def factor(self, q: Any) -> "SparseFactor":
        # the symbolic step is repeated: adding sparse matrices drops entries
        # that cancel, so the pattern can shrink from one call to the next
        up, ui, ux, diag = self._upper(q)
        parent, count = _kernel("symbolic")(self.n, up, ui)
        lp = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
        li, lx, bad = _kernel("numeric")(self.n, up, ui, ux, diag, parent, lp)
        if bad >= 0:
            raise NumericalInstability(
                "The precision matrix of the latent field is not positive definite.",
                recovery_hint="Give the fixed effects a proper prior "
                "(prior_var=) or drop a collinear term.",
            )
        return SparseFactor(self, lp, li, lx)


class SparseFactor:
    """``P Q P' = L L'``."""

    def __init__(
        self, pattern: SparsePattern, lp: np.ndarray, li: np.ndarray, lx: np.ndarray
    ) -> None:
        self.pat, self.lp, self.li, self.lx = pattern, lp, li, lx
        self._var: Optional[np.ndarray] = None

    @property
    def logdet(self) -> float:
        return float(2.0 * np.log(self.lx[self.lp[:-1]]).sum())

    def solve(self, b: np.ndarray) -> np.ndarray:
        p = self.pat
        rows = np.array(np.atleast_2d(np.asarray(b, dtype=float).T)[:, p.perm])
        _kernel("lower")(p.n, self.lp, self.li, self.lx, rows)
        _kernel("upper")(p.n, self.lp, self.li, self.lx, rows)
        out = np.empty_like(rows)
        out[:, p.perm] = rows
        return out[0] if np.ndim(b) == 1 else out.T

    def scale_normal(self, z: np.ndarray) -> np.ndarray:
        """Map standard normals to ``N(0, Q^{-1})``."""
        p = self.pat
        rows = np.array(np.atleast_2d(z), dtype=float)
        _kernel("upper")(p.n, self.lp, self.li, self.lx, rows)
        out = np.empty_like(rows)
        out[:, p.perm] = rows
        return out[0] if np.ndim(z) == 1 else out

    def variances(self) -> np.ndarray:
        if self._var is None:
            p = self.pat
            z = _kernel("inverse")(p.n, self.lp, self.li, self.lx)
            out = np.empty(p.n)
            out[p.perm] = z[self.lp[:-1]]
            self._var = out
        return self._var


__all__ = ["SparsePattern", "SparseFactor"]
