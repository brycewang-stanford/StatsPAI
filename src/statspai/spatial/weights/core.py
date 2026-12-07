"""Sparse-backed spatial weights object."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy import sparse

from ...exceptions import NumericalInstability


class W:
    """Spatial weights matrix with CSR-sparse backing.

    Parameters
    ----------
    neighbors : dict[int, list[int]]
        Mapping observation id -> list of neighbour ids.
    weights : dict[int, list[float]], optional
        Matching weight values. If ``None``, binary (1.0) weights are used.
    id_order : sequence, optional
        Explicit ordering of observation ids. Defaults to ``sorted(neighbors)``.

    Notes
    -----
    ``w.transform`` re-weights the weights *as constructed* (never a
    previous transform): ``"O"`` original, ``"B"`` binary, ``"R"`` row
    standardised (spdep style ``"W"``), ``"V"`` variance stabilising
    (spdep ``"S"``: ``w_ij / sqrt(sum_j w_ij^2)`` rescaled to sum ``n``),
    ``"D"`` globally standardised to sum 1 (spdep ``"U"``). Each matches
    ``spdep::nb2listw(style=, glist=)`` and libpysal's ``transform``.

    Examples
    --------
    >>> import statspai as sp
    >>> # A 4-node chain graph 0-1-2-3
    >>> neighbors = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}
    >>> w = sp.W(neighbors)
    >>> w.n
    4
    >>> w.islands
    []
    >>> w.transform = "R"          # row-standardize the weights
    >>> float(w.full()[1].sum())   # each row now sums to 1
    1.0
    """

    _VALID_TRANSFORMS = {"O", "B", "R", "V", "D"}

    def __init__(
        self,
        neighbors: Mapping[int, Sequence[int]],
        weights: Optional[Mapping[int, Sequence[float]]] = None,
        id_order: Optional[Sequence[int]] = None,
    ) -> None:
        if not isinstance(neighbors, Mapping):
            raise TypeError("`neighbors` must be a dict-like mapping id -> list")
        self._id_order = list(id_order) if id_order is not None else sorted(neighbors)
        self._id_to_idx = {i: k for k, i in enumerate(self._id_order)}
        self._neighbors = {i: list(neighbors.get(i, [])) for i in self._id_order}
        if weights is None:
            self._weights = {i: [1.0] * len(v) for i, v in self._neighbors.items()}
        else:
            self._weights = {i: list(weights[i]) for i in self._id_order}
        # Weights as constructed; every transform is computed from these
        # (spdep ``nb2listw(glist = ...)`` / libpysal ``transformations["O"]``).
        self._original = {i: list(v) for i, v in self._weights.items()}
        self._transform = "O"
        self._sparse: Optional[Any] = None

    @property
    def n(self) -> int:
        return len(self._id_order)

    @property
    def neighbors(self) -> Dict[int, List[int]]:
        return {i: list(v) for i, v in self._neighbors.items()}

    @property
    def islands(self) -> List[int]:
        return [i for i, v in self._neighbors.items() if len(v) == 0]

    @property
    def sparse(self) -> Any:
        if self._sparse is None:
            self._sparse = self._build_sparse()
        return self._sparse

    @property
    def transform(self) -> str:
        return self._transform

    @transform.setter
    def transform(self, value: str) -> None:
        value = value.upper()
        if value not in self._VALID_TRANSFORMS:
            raise ValueError(f"transform must be one of {self._VALID_TRANSFORMS}")
        if value == self._transform:
            return
        orig = self._original
        if value == "O":
            base_weights = {i: list(ws) for i, ws in orig.items()}
        elif value == "B":
            base_weights = {i: [1.0] * len(ws) for i, ws in orig.items()}
        elif value == "R":
            # Row-standardise the ORIGINAL weights (spdep style "W"):
            # w_ij / sum_j w_ij. Kernel / inverse-distance weights keep their
            # relative magnitudes; only binary weights become 1 / k_i.
            base_weights = {}
            for i, ws in orig.items():
                s_ = float(sum(ws))
                base_weights[i] = [w / s_ for w in ws] if s_ > 0 else [0.0] * len(ws)
        elif value == "V":
            # Variance-stabilising (spdep style "S", Tiefelsdorf et al. 1999):
            # w_ij / sqrt(sum_j w_ij^2), then rescaled so all weights sum to n.
            scaled = {}
            for i, ws in orig.items():
                q = float(np.sqrt(sum(w * w for w in ws)))
                scaled[i] = [w / q for w in ws] if q > 0 else [0.0] * len(ws)
            big_q = float(sum(sum(ws) for ws in scaled.values()))
            if not big_q > 0:
                raise NumericalInstability(
                    "variance-stabilising transform: all weights are zero"
                )
            nq = self.n / big_q
            base_weights = {i: [w * nq for w in ws] for i, ws in scaled.items()}
        else:  # "D": globally standardised to sum 1 (spdep style "U")
            total = float(sum(sum(ws) for ws in orig.values()))
            if not total > 0:
                raise NumericalInstability(
                    "global standardisation: all weights are zero"
                )
            base_weights = {i: [w / total for w in ws] for i, ws in orig.items()}
        self._weights = base_weights
        self._transform = value
        self._sparse = None

    def _build_sparse(self) -> Any:
        rows, cols, data = [], [], []
        for i, nbrs in self._neighbors.items():
            row = self._id_to_idx[i]
            ws = self._weights[i]
            for j, w in zip(nbrs, ws):
                if j in self._id_to_idx:
                    rows.append(row)
                    cols.append(self._id_to_idx[j])
                    data.append(float(w))
        return sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))

    def full(self) -> np.ndarray:
        return np.asarray(self.sparse.toarray(), dtype=float)

    def subset(self, keep: Any) -> "W":
        """Weights restricted to a subset of the units (``spdep::subset.nb``
        / ``subset.listw``).

        Links to dropped units are removed; the rows of the new matrix are
        the kept units in their current order. The weights as constructed
        are subset and the current ``transform`` is applied again, so a
        row-standardised ``W`` stays row-standardised over the remaining
        neighbours (``subset.listw``).

        Parameters
        ----------
        keep : array_like of bool, or sequence of ids
            A boolean mask of length ``n`` in the order of the rows, or the
            ids to keep.

        Returns
        -------
        W
            The weights of the kept units. Units left without neighbours
            appear in ``islands`` (a warning names how many).

        Examples
        --------
        >>> import statspai as sp
        >>> w = sp.W({0: [1], 1: [0, 2], 2: [1, 3], 3: [2]})
        >>> w.subset([True, True, True, False]).neighbors
        {0: [1], 1: [0, 2], 2: [1]}
        """
        keep_arr = np.asarray(keep)
        if keep_arr.dtype == bool:
            if keep_arr.shape != (self.n,):
                raise ValueError(
                    f"subset: a boolean mask must have length n = {self.n}, "
                    f"got shape {keep_arr.shape}"
                )
            kept = [i for i, k in zip(self._id_order, keep_arr) if k]
        else:
            wanted = list(keep)
            unknown = [i for i in wanted if i not in self._id_to_idx]
            if unknown:
                raise KeyError(f"subset: ids not in the weights: {unknown[:10]}")
            want = set(wanted)
            kept = [i for i in self._id_order if i in want]
        if not kept:
            raise ValueError("subset: no unit is kept.")
        kset = set(kept)
        nbrs: Dict[Any, List[Any]] = {}
        wts: Dict[Any, List[float]] = {}
        for i in kept:
            pairs = [
                (j, w)
                for j, w in zip(self._neighbors[i], self._original[i])
                if j in kset
            ]
            nbrs[i] = [j for j, _ in pairs]
            wts[i] = [w for _, w in pairs]
        out = W(nbrs, wts, id_order=kept)
        new_islands = [i for i in out.islands if self._neighbors[i]]
        if new_islands:
            import warnings

            warnings.warn(
                f"subset: {len(new_islands)} kept unit(s) lost all their "
                f"neighbours (e.g. {new_islands[:5]}).",
                UserWarning,
                stacklevel=2,
            )
        if self._transform != "O":
            out.transform = self._transform
        return out

    def lag_order(self, k: int, cumulative: bool = False) -> "W":
        """Binary weights linking units ``k`` steps apart
        (``spdep::nblag`` / ``nblag_cumul``).

        Unit ``j`` is a lag-``k`` neighbour of ``i`` when the shortest path
        from ``i`` to ``j`` along the links of this ``W`` has exactly ``k``
        steps. Links with weight 0 count as links, and the weights' values
        and ``transform`` play no part.

        Parameters
        ----------
        k : int
            Order, at least 1. ``k = 1`` returns the links themselves.
        cumulative : bool, default False
            ``True`` links units at most ``k`` steps apart (orders
            ``1..k``, ``nblag_cumul``).

        Returns
        -------
        W
            Binary weights (``transform`` ``"O"``) in the same id order;
            set ``transform`` as needed.

        Examples
        --------
        >>> import statspai as sp
        >>> w = sp.W({0: [1], 1: [0, 2], 2: [1, 3], 3: [2]})
        >>> w.lag_order(2).neighbors
        {0: [2], 1: [3], 2: [0], 3: [1]}
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"lag_order: k must be an integer >= 1, got {k!r}")
        nbrs: Dict[Any, List[Any]] = {}
        for i in self._id_order:
            seen = {i}
            frontier = [i]
            found: List[Any] = []
            for step in range(1, int(k) + 1):
                nxt = []
                for a in frontier:
                    for b in self._neighbors[a]:
                        if b in self._id_to_idx and b not in seen:
                            seen.add(b)
                            nxt.append(b)
                if cumulative or step == k:
                    found.extend(nxt)
                frontier = nxt
                if not frontier:
                    break
            nbrs[i] = sorted(found, key=self._id_to_idx.__getitem__)
        return W(nbrs, id_order=self._id_order)

    def to_libpysal(self) -> Any:
        try:
            from libpysal.weights import W as _LPW
        except ImportError as e:
            raise ImportError(
                "libpysal is required for to_libpysal(). "
                "Install with `pip install libpysal`."
            ) from e
        return _LPW(self._neighbors, self._weights, id_order=self._id_order)

    @classmethod
    def from_libpysal(cls, w: Any) -> "W":
        return cls(dict(w.neighbors), dict(w.weights), id_order=list(w.id_order))
