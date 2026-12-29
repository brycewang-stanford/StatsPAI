"""Type III hypotheses of a linear model whose design is not full rank.

Dropping the sum-to-zero columns of a term gives the type III test only when
every cell of the interactions is observed. With an empty cell those columns
overlap the interaction's, and the drop no longer tests the term. The
hypotheses are then defined directly, as in Stata's ``anova`` and the "Type
III estimable functions" of SAS. Write the model with one indicator per level
of every factor. The hypotheses of a term ``E`` are the estimable functions
of the coefficients that

* involve only ``E`` and the terms containing it (the same continuous
  variables, and all the factors of ``E`` plus at least one more), and
* are orthogonal to the hypotheses of the terms containing it.

With every cell observed this is the usual test of unweighted averages.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq

_TOL = 1e-9


def _row_basis(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the row space (rows)."""
    if A.shape[0] == 0 or A.shape[1] == 0:
        return np.empty((0, A.shape[1]))
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    return np.asarray(vt[s > _TOL * s.max()] if s.max() > 0 else vt[:0])


def _null_basis(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis (rows) of ``{c : A c = 0}``."""
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    _, s, vt = np.linalg.svd(A, full_matrices=True)
    rank = int((s > _TOL * max(1.0, s.max())).sum()) if s.size else 0
    return np.asarray(vt[rank:])


def full_dummy_blocks(
    terms: Sequence[Any], frame: pd.DataFrame, env: Any
) -> Tuple[List[np.ndarray], List[FrozenSet[str]], List[FrozenSet[str]]]:
    """Columns of every term with one indicator per factor level, and the
    categorical and the continuous factors of the term."""
    import patsy

    columns: Dict[str, np.ndarray] = {}
    categorical: Dict[str, bool] = {}
    for term in terms:
        for factor in term.factors:
            code = factor.code
            if code in columns:
                continue
            built = patsy.dmatrix(f"0 + {code}", frame, eval_env=env)
            B = np.asarray(built, dtype=float)
            info = built.design_info.factor_infos
            is_cat = any(v.type == "categorical" for v in info.values())
            if is_cat:
                # whatever contrasts the code names, one indicator per level
                level = np.unique(B, axis=0, return_inverse=True)[1].ravel()
                B = np.eye(int(level.max()) + 1)[level]
            else:  # the tolerances below are for columns of order one
                rms = np.sqrt((B**2).mean(axis=0))
                B = B / np.where(rms > 0, rms, 1.0)
            columns[code] = B
            categorical[code] = is_cat
    n = len(frame)
    blocks, cats, nums = [], [], []
    for term in terms:
        X = np.ones((n, 1))
        for factor in term.factors:
            X = (X[:, :, None] * columns[factor.code][:, None, :]).reshape(n, -1)
        blocks.append(X)
        codes = [f.code for f in term.factors]
        cats.append(frozenset(c for c in codes if categorical[c]))
        nums.append(frozenset(c for c in codes if not categorical[c]))
    return blocks, cats, nums


def type3_sums(
    blocks: Sequence[np.ndarray],
    cats: Sequence[FrozenSet[str]],
    nums: Sequence[FrozenSet[str]],
    y: np.ndarray,
) -> List[Tuple[float, int]]:
    """``(sum of squares, df)`` of the type III hypotheses of every block."""
    X = np.hstack(list(blocks))
    edges = np.cumsum([0] + [b.shape[1] for b in blocks])
    # hypotheses are written as c R, R an orthonormal basis of the estimable
    # functions, so orthogonality of the c is orthogonality of the functions
    upper: np.ndarray = np.asarray(np.linalg.qr(X, mode="r"))
    R = _row_basis(upper)
    XR = X @ R.T
    gamma = _lstsq(XR, y, rcond=None)[0]
    cov = np.linalg.inv(XR.T @ XR)

    def contained(i: int, j: int) -> bool:
        return cats[i] < cats[j] and nums[i] == nums[j]

    spaces = []
    for i in range(len(blocks)):
        others = np.ones(X.shape[1], dtype=bool)
        for j in range(len(blocks)):
            if j == i or contained(i, j):
                others[edges[j] : edges[j + 1]] = False
        spaces.append(_null_basis(R[:, others].T))
    out = []
    for i, space in enumerate(spaces):
        above = [spaces[j] for j in range(len(blocks)) if contained(i, j)]
        L = space
        if above and len(L):
            Q = _row_basis(np.vstack(above))
            # the containing spaces lie inside this one: what is left has
            # singular values of 1 and 0
            _, s, vt = np.linalg.svd(L - (L @ Q.T) @ Q, full_matrices=False)
            L = vt[s > 0.5]
        if not len(L):
            out.append((0.0, 0))
            continue
        h = L @ gamma
        out.append((float(h @ np.linalg.solve(L @ cov @ L.T, h)), len(L)))
    return out
