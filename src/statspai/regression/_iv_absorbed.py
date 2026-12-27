"""What an absorbed fixed-effect block costs the statistics of an IV fit.

``sp.iv(absorb=)`` estimates on variables that are already net of the fixed
effects. The coefficients are those of the regression with the dummies
written out (Frisch-Waugh-Lovell), but a statistic that counts regressors or
uses the leverage of a row has to be told about the block. This module
carries that information from the absorption step to the estimators.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["AbsorbedBlock", "NO_BLOCK", "absorbed_leverage"]

# The levels of every fixed effect but the largest enter a dense matrix.
_MAX_DENSE_LEVELS = 4000
_CHUNK = 20000


class AbsorbedBlock(NamedTuple):
    """Degrees of freedom and leverage of the absorbed dummies."""

    #: rank of the block: what the dummies cost under i.i.d. errors
    rank: int = 0
    #: what they cost the variance of the fit; smaller than ``rank`` when a
    #: fixed effect is nested in the clusters (``ivreghdfe``, ``fixest``)
    charged: int = 0
    #: diagonal of the projection on the block, for HC2 / HC3 only
    leverage: Optional[np.ndarray] = None


NO_BLOCK = AbsorbedBlock()


def absorbed_leverage(
    fe_frame: pd.DataFrame, weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """Leverage of each row in the regression on the fixed-effect dummies.

    With weights, the leverage in the regression of the ``sqrt(w)``-scaled
    rows. The largest fixed effect is swept out exactly; the others, net of
    it, are projected on with a pseudo-inverse, so redundant levels do no
    harm.
    """
    codes: List[np.ndarray] = [
        pd.factorize(fe_frame.iloc[:, j])[0] for j in range(fe_frame.shape[1])
    ]
    sizes = [int(c.max()) + 1 for c in codes]
    n = len(fe_frame)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    first = int(np.argmax(sizes))
    g, n_g = codes[first], sizes[first]
    total = np.bincount(g, weights=w, minlength=n_g)
    h = w / total[g]
    rest = [j for j in range(len(codes)) if j != first and sizes[j] > 1]
    if not rest:
        return np.asarray(h)
    width = sum(sizes[j] for j in rest)
    if width > _MAX_DENSE_LEVELS:
        raise MethodIncompatibility(
            "robust='hc2' / 'hc3' with absorb= needs the leverage of the "
            f"fixed effects; apart from the largest one they have {width} "
            f"levels, more than the {_MAX_DENSE_LEVELS} supported.",
            recovery_hint="Use robust='hc1' or cluster=.",
            diagnostics={"levels": width},
        )
    from scipy import sparse

    offsets = np.cumsum([0] + [sizes[j] for j in rest])[:-1]
    rows = np.arange(n)
    D2 = sparse.csr_matrix(
        (
            np.ones(n * len(rest)),
            (
                np.tile(rows, len(rest)),
                np.concatenate([codes[j] + o for j, o in zip(rest, offsets)]),
            ),
        ),
        shape=(n, width),
    )
    D1 = sparse.csr_matrix((np.ones(n), (rows, g)), shape=(n, n_g))
    cross = (D1.T @ D2.multiply(w[:, None])).tocsr()  # level-by-level weights
    shares = sparse.diags(1.0 / total) @ cross
    gram = (D2.T @ D2.multiply(w[:, None])).toarray() - (cross.T @ shares).toarray()
    inverse = np.linalg.pinv(gram, rcond=1e-10, hermitian=True)
    for start in range(0, n, _CHUNK):
        part = slice(start, min(start + _CHUNK, n))
        M = D2[part].toarray() - shares[g[part]].toarray()
        h[part] += w[part] * np.einsum("ij,ij->i", M @ inverse, M)
    return np.asarray(h)
