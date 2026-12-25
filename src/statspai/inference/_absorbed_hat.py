"""Leverage of absorbed fixed effects inside each cluster.

The CR2 / CR3 adjustment of a cluster is a power of ``I - H_gg`` with ``H``
the hat matrix of the WHOLE regression, fixed effects included. On the
within-transformed regressors ``X`` alone, ``X_g (X'X)^-1 X_g'`` misses the
part of the fixed effects. That part drops out only when every fixed effect is
nested in the clusters (Pustejovsky and Tipton 2018); a year effect with
clusters of firms, or firm effects with clusters of years, has to be added.

:class:`AbsorbedHat` returns ``P_gg``, the block of the projection on the
absorbed columns, without forming the n x n matrix: one absorbed term (with a
diagonal cross product) or all the nested terms are swept out exactly and only
the remaining columns are decomposed.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from ..exceptions import MethodIncompatibility

#: Largest number of absorbed columns decomposed densely.
_MAX_DENSE = 4000


def _nested(codes: np.ndarray, cluster: np.ndarray) -> bool:
    level = np.full(int(codes.max()) + 1, -1, dtype=np.int64)
    level[codes] = cluster
    return bool(np.array_equal(level[codes], cluster))


class AbsorbedHat:
    """Per-cluster blocks of the projection on absorbed fixed effects.

    Parameters
    ----------
    terms : sequence of (codes, values)
        One entry per absorbed term: integer level codes and either ``None``
        (intercepts) or the variable whose slope varies over the levels.
    cluster : ndarray of int
        Cluster codes of the rows.
    root_w : ndarray, optional
        Square roots of the analytic weights the design is scaled by.
    """

    def __init__(
        self,
        terms: Sequence[Any],
        cluster: np.ndarray,
        root_w: Optional[np.ndarray] = None,
    ) -> None:
        from scipy import sparse

        n = len(cluster)
        blocks: List[Any] = []
        nested: List[bool] = []
        for codes, values in terms:
            codes = np.asarray(codes, dtype=np.int64)
            v = np.ones(n) if values is None else np.asarray(values, dtype=float)
            if root_w is not None:
                v = v * root_w
            scale = float(np.max(np.abs(v))) or 1.0
            blocks.append(
                sparse.csr_matrix(
                    (v / scale, (np.arange(n), codes)),
                    shape=(n, int(codes.max()) + 1),
                )
            )
            nested.append(_nested(codes, cluster))
        crossed = [b for b, inside in zip(blocks, nested) if not inside]
        #: False when the within design already has the exact adjustment.
        self.needed = bool(crossed)
        if not self.needed:
            return
        size = [b.shape[1] for b in blocks]
        big = int(np.argmax(size))
        sweep_nested = sum(b.shape[1] for b in crossed)
        sweep_big = sum(size) - size[big]
        if min(sweep_nested, sweep_big) > _MAX_DENSE:
            raise MethodIncompatibility(
                "CR2 / CR3 standard errors need the leverage of the absorbed "
                "fixed effects, and here two of them are large "
                f"({min(sweep_nested, sweep_big)} columns are left after the "
                f"largest one is swept out; the limit is {_MAX_DENSE}).",
                recovery_hint="Use cluster= without vce='CR2'/'CR3', or the "
                "wild cluster bootstrap (vce='wild').",
                diagnostics={"levels": size, "limit": _MAX_DENSE},
            )
        self._big: Any = None
        self._inside: Any = None
        if sweep_big <= sweep_nested:
            rest = [b for j, b in enumerate(blocks) if j != big]
            self._big = blocks[big]
            d = np.asarray(self._big.multiply(self._big).sum(axis=0)).ravel()
            self._inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
            self._rest: Any = sparse.hstack(rest, format="csr") if rest else None
            if self._rest is not None:
                self._mean = sparse.diags(self._inv) @ (self._big.T @ self._rest)
        else:
            self._inside = sparse.hstack(
                [b for b, inside in zip(blocks, nested) if inside], format="csr"
            )
            self._rest = sparse.hstack(crossed, format="csr")
        self._root: Optional[np.ndarray] = None
        if self._rest is not None:
            k = self._rest.shape[1]
            cross = np.zeros((k, k))
            order = np.argsort(cluster, kind="stable")
            cuts = np.flatnonzero(np.diff(cluster[order])) + 1
            for rows in np.split(order, cuts):
                part = self._swept(rows)
                cross += part.T @ part
            values_, vectors = np.linalg.eigh(cross)
            keep = values_ > 1e-10 * max(float(values_[-1]), 1e-300)
            if values_[-1] > 1e-12:
                self._root = vectors[:, keep] / np.sqrt(values_[keep])

    def _swept(self, rows: np.ndarray) -> np.ndarray:
        """The remaining columns, net of the terms swept out, for ``rows``."""
        part = np.asarray(self._rest[rows].todense())
        if self._big is not None:
            means = np.asarray((self._big[rows] @ self._mean).todense())
            return np.asarray(part - means, dtype=float)
        inside = self._inside[rows]
        inside = np.asarray(inside[:, np.unique(inside.indices)].todense())
        u, s, _ = np.linalg.svd(inside, full_matrices=False)
        u = u[:, s > 1e-10 * s[0]]
        return np.asarray(part - u @ (u.T @ part), dtype=float)

    def block(self, rows: np.ndarray) -> np.ndarray:
        """``P_gg``, up to nested columns when those were swept out.

        The nested columns are orthogonal to the scores and residuals of the
        cluster, so leaving them out changes nothing.
        """
        out = np.zeros((len(rows), len(rows)))
        if self._big is not None:
            part = self._big[rows]
            out += np.asarray((part.multiply(self._inv) @ part.T).todense())
        if self._root is not None:
            z = self._swept(rows) @ self._root
            out += z @ z.T
        return out


def terms_of_absorber(absorber: Any) -> List[Any]:
    """The absorbed terms of a :class:`statspai.panel.hdfe.Absorber`."""
    terms: List[Any] = [(codes, None) for codes in absorber.fe_codes]
    for op in absorber.slope_ops:
        if op.with_intercept:
            terms.append((op.codes, None))
        terms.append((op.codes, op.x))
    return terms


def terms_of_formula(fixed_effects: str, data: Any) -> List[Any]:
    """The absorbed terms of ``"f1 + f2^f3 + f4[x]"`` on the rows of ``data``."""
    import pandas as pd

    from ..panel.feols import _materialize_fe, _parse_formula

    parsed = _parse_formula("y ~ 1 | " + fixed_effects)[2]
    fe_mat, slopes, _ = _materialize_fe(data, parsed)
    terms: List[Any] = []
    if fe_mat is not None:
        terms += [(pd.factorize(col)[0], None) for col in fe_mat.T]
    for op in slopes:
        codes = pd.factorize(op.group)[0]
        terms += [(codes, None)] if op.with_intercept else []
        terms.append((codes, op.x))
    return terms
