"""Traces of ``G = W (I - par W)^{-1}`` for the large-``n`` ML variance.

The spatial ML fits (``sp.sar`` / ``sp.sem`` / ``sp.sdm``) build ``G``
densely while ``n <= 5000``. Above that this module supplies

* ``tr(G)``, ``tr(G G)`` and ``tr(G' G)`` exactly from a sparse LU
  factorisation of ``I - par W``, column block by column block, while
  ``n <= EXACT_TRACE_MAX_N``;
* a seeded Hutchinson estimate above that, announced with a
  ``UserWarning`` (the caller records the method in ``model_info``).

Through 1.47 the large-``n`` path always used 30 Hutchinson probes and did
so silently.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict

import numpy as np
from scipy import sparse

#: Largest ``n`` at which the traces are computed exactly (two sparse
#: triangular solves per unit; about 12 s at n = 6110 with 20 neighbours).
EXACT_TRACE_MAX_N = 10000

_BLOCK = 512
_PROBES = 30


def g_traces(M: sparse.csr_matrix, par: float) -> Dict[str, Any]:
    """``{'trG', 'trGG', 'trGtG', 'method'}`` for ``G = M (I - par M)^{-1}``.

    ``method`` is ``'sparse_lu'`` (exact) or ``'hutchinson'`` (stochastic,
    30 Rademacher probes, seed 0; warns).
    """
    from scipy.sparse.linalg import splu

    n = M.shape[0]
    lu = splu((sparse.identity(n, format="csr") - par * M).tocsc())
    if n <= EXACT_TRACE_MAX_N:
        Mt = sparse.csr_matrix(M.T)
        trG = trGG = trGtG = 0.0
        for start in range(0, n, _BLOCK):
            J = np.arange(start, min(start + _BLOCK, n))
            E = np.zeros((n, J.size))
            E[J, np.arange(J.size)] = 1.0
            GJ = M @ lu.solve(E)  # columns J of G
            # Rows J of G, transposed: A^{-T} W' e_J.
            RJ = lu.solve(np.asarray(Mt @ E), trans="T")
            trG += float(np.sum(GJ[J, np.arange(J.size)]))
            trGG += float(np.sum(RJ * GJ))
            trGtG += float(np.sum(GJ * GJ))
        return {"trG": trG, "trGG": trGG, "trGtG": trGtG, "method": "sparse_lu"}
    warnings.warn(
        f"spatial ML: n = {n} > {EXACT_TRACE_MAX_N}, so tr(G), tr(GG) and "
        f"tr(G'G) in the variance are Hutchinson estimates ({_PROBES} probes, "
        "seed 0) and the standard errors carry simulation noise.",
        UserWarning,
        stacklevel=3,
    )
    U = np.random.default_rng(0).choice([-1.0, 1.0], size=(_PROBES, n))
    GU = np.empty_like(U)
    G2U = np.empty_like(U)
    for i in range(_PROBES):
        GU[i] = M @ lu.solve(U[i])
        G2U[i] = M @ lu.solve(GU[i])
    return {
        "trG": float(np.mean(np.sum(U * GU, axis=1))),
        "trGG": float(np.mean(np.sum(U * G2U, axis=1))),
        "trGtG": float(np.mean(np.sum(GU * GU, axis=1))),
        "method": "hutchinson",
    }


def g_times(M: sparse.csr_matrix, par: float, v: np.ndarray) -> np.ndarray:
    """``G v = M (I - par M)^{-1} v`` by one sparse LU solve."""
    from scipy.sparse.linalg import splu

    n = M.shape[0]
    lu = splu((sparse.identity(n, format="csr") - par * M).tocsc())
    return np.asarray(M @ lu.solve(np.asarray(v, dtype=float)))
