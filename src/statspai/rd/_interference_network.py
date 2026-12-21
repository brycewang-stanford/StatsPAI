"""Networks, exposure mappings and boundary distances for RD under interference.

The pieces of the distance-based estimator of Dal Torrione, Arduini and
Forastiere (2024) that do not involve the local polynomial fit: the
neighbourhood treatment under an exposure mapping, the codimension of the
boundary between two effective treatments, and each unit's Euclidean distance
to that boundary in the space of its own and its neighbours' running
variables. Ported from the authors' MIT-licensed R package ``rddinterf``
0.1.0 (``exposure.R``, ``boundary.R``, ``distance.R``); the definitions are
the package's, the code is written for numpy.

Positions are 0-based row positions of the data the caller passes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import DataInsufficient, MethodIncompatibility

#: Exposure mappings of rddinterf 0.1.0, with the same spelling.
EXPOSURES = ("one.treated", "sum.treated", "frac.treated", "majority")

_FRAC_TOL = 1e-8


def parse_neighbors(neighbors: Any, n: int) -> List[np.ndarray]:
    """Return one integer array of neighbour positions per unit.

    ``neighbors`` is either a sequence of length ``n`` whose ``i``-th element
    lists the 0-based positions of unit ``i``'s neighbours, or an ``n x n``
    adjacency matrix (numpy, scipy sparse or a DataFrame) whose nonzero
    off-diagonal entries in row ``i`` are unit ``i``'s neighbours.
    """
    if hasattr(neighbors, "to_numpy") and getattr(neighbors, "ndim", 1) == 2:
        neighbors = neighbors.to_numpy()
    if _is_matrix(neighbors):
        A = _as_csr(neighbors, n, "neighbors")
        out = []
        for i in range(n):
            cols = A.indices[A.indptr[i] : A.indptr[i + 1]]
            vals = A.data[A.indptr[i] : A.indptr[i + 1]]
            keep = (cols != i) & (vals != 0)
            out.append(np.sort(cols[keep]).astype(np.int64))
        return out
    if isinstance(neighbors, (str, bytes)) or not hasattr(neighbors, "__len__"):
        raise TypeError(
            "neighbors must be a list with one list of neighbour positions per "
            "row of data, or an n x n adjacency matrix"
        )
    if len(neighbors) != n:
        raise DataInsufficient(
            f"neighbors has {len(neighbors)} entries but data has {n} rows; "
            "give one list of 0-based row positions per row",
            recovery_hint="Give neighbors= one entry per row of data, in the same order as the rows.",
        )
    out = []
    for i, nb in enumerate(neighbors):
        arr = np.asarray(
            [] if nb is None else list(np.atleast_1d(nb)), dtype=float
        ).ravel()
        if arr.size and (
            not np.all(np.isfinite(arr))
            or np.any(arr != np.round(arr))
            or np.any(arr < 0)
            or np.any(arr >= n)
        ):
            raise MethodIncompatibility(
                f"neighbors[{i}] must hold 0-based row positions between 0 "
                f"and {n - 1}",
                recovery_hint="Use 0-based row positions (not ids) in neighbors=; map ids to positions first.",
            )
        out.append(arr.astype(np.int64))
    return out


def dependency_matrix(dependency: Any, neighbors: List[np.ndarray], n: int) -> Any:
    """The dependency graph ``W`` as a CSR matrix.

    Without ``dependency``, ``W = 1{I + A + A' > 0}`` with ``A`` the
    adjacency of ``neighbors``: every unit depends on itself and on each unit
    it is linked to in either direction (the construction of the rddinterf
    examples).
    """
    from scipy import sparse

    if dependency is None:
        rows = np.concatenate(
            [np.arange(n)]
            + [np.full(len(nb), i, dtype=np.int64) for i, nb in enumerate(neighbors)]
        )
        cols = np.concatenate([np.arange(n)] + list(neighbors))
        A = sparse.csr_matrix(
            (np.ones(rows.size), (rows, cols)), shape=(n, n), dtype=float
        )
        A = A + A.T
        A.data[:] = 1.0
        A.eliminate_zeros()
        return A.tocsr()
    if hasattr(dependency, "to_numpy"):
        dependency = dependency.to_numpy()
    return _as_csr(dependency, n, "dependency")


def _is_matrix(obj: Any) -> bool:
    try:
        from scipy import sparse

        if sparse.issparse(obj):
            return True
    except ImportError:  # pragma: no cover - scipy is a core dependency
        pass
    return isinstance(obj, np.ndarray) and obj.ndim == 2


def _as_csr(M: Any, n: int, name: str) -> Any:
    from scipy import sparse

    if sparse.issparse(M):
        A = sparse.csr_matrix(M, dtype=float)
    else:
        arr = np.asarray(M, dtype=float)
        if arr.ndim != 2:
            raise MethodIncompatibility(
                f"{name} must be a square matrix",
                recovery_hint="Pass the matrix as an n x n array or scipy sparse matrix.",
            )
        A = sparse.csr_matrix(arr)
    if A.shape != (n, n):
        raise DataInsufficient(
            f"{name} must be {n} x {n} (one row and column per row of data), "
            f"got {A.shape[0]} x {A.shape[1]}",
            recovery_hint="Build the matrix with one row and one column per row of data.",
        )
    if A.nnz and not np.all(np.isfinite(A.data)):
        raise DataInsufficient(
            f"{name} must not contain missing or infinite values",
            recovery_hint="Replace missing or infinite entries of the matrix with finite weights (0 for no link).",
        )
    A.sort_indices()
    return A


# --------------------------------------------------------------------------- #
#  Exposure mappings
# --------------------------------------------------------------------------- #


def neighbourhood_treatment(
    D: np.ndarray, neighbors: List[np.ndarray], exposure: str
) -> np.ndarray:
    """``G_i`` under the exposure mapping (rddinterf ``exposure.R``).

    ``frac.treated`` and ``majority`` are undefined (NaN) for a unit without
    neighbours; ``one.treated`` and ``sum.treated`` give 0.
    """
    G = np.empty(len(neighbors))
    for i, nb in enumerate(neighbors):
        m = len(nb)
        s = float(D[nb].sum()) if m else 0.0
        if exposure == "one.treated":
            G[i] = 1.0 if s > 0 else 0.0
        elif exposure == "sum.treated":
            G[i] = s
        elif exposure == "frac.treated":
            G[i] = s / m if m else np.nan
        elif exposure == "majority":
            G[i] = (1.0 if s >= math.ceil(m / 2) else 0.0) if m else np.nan
        else:  # pragma: no cover - validated by the caller
            raise MethodIncompatibility(
                f"Unsupported exposure {exposure!r}",
                recovery_hint="Pass exposure='one.treated', 'sum.treated', 'frac.treated' or 'majority'.",
            )
    return G


def codimension(
    exposure: str, d: float, g: float, dprime: float, gprime: float, m: int
) -> float:
    """Codimension of the boundary between ``(d, g)`` and ``(d', g')``.

    For a neighbourhood of size ``m`` (rddinterf ``make_boundary_entry``).
    NaN when a fraction is not a whole number of neighbours out of ``m``.
    """
    dpart = float(d != dprime)
    if exposure in ("one.treated", "majority"):
        if exposure == "majority" and (g not in (0, 1) or gprime not in (0, 1)):
            raise MethodIncompatibility(
                "For majority exposure, g and gprime must be 0 or 1.",
                recovery_hint="Under exposure='majority' write the neighbour treatment g as 0 or 1 in contrasts=.",
            )
        return dpart + float(g != gprime)
    if exposure == "sum.treated":
        return dpart + abs(g - gprime)
    if exposure == "frac.treated":
        k, kp = g * m, gprime * m
        if abs(k - round(k)) > _FRAC_TOL or abs(kp - round(kp)) > _FRAC_TOL:
            return float("nan")
        return dpart + abs(int(round(k)) - int(round(kp)))
    raise MethodIncompatibility(
        f"Unsupported exposure {exposure!r}",
        recovery_hint="Pass exposure='one.treated', 'sum.treated', 'frac.treated' or 'majority'.",
    )  # pragma: no cover


def boundary_description(
    exposure: str, d: float, g: float, dprime: float, gprime: float, m: int
) -> str:
    """One-line description of the boundary for neighbourhoods of size ``m``."""
    dd = d + dprime
    own = {1: "Xi = 0", 2: "Xi >= 0", 0: "Xi < 0"}.get(int(dd), "")
    if exposure == "one.treated":
        gg = g + gprime
        nbr = {
            1: "some neighbour has Xj = 0",
            0: "Xj < 0 for every neighbour",
            2: "some neighbour has Xj >= 0",
        }.get(int(gg), "")
    elif exposure == "sum.treated":
        nbr = (
            f"Xj = 0 for {g - gprime:g} neighbours, Xj >= 0 for {gprime:g}, "
            f"Xj < 0 for {m - g:g}"
        )
    elif exposure == "frac.treated":
        k, kp = int(round(g * m)), int(round(gprime * m))
        if k == kp:
            nbr = f"same treated-neighbour fraction ({k} of {m})"
        else:
            lo, hi = min(k, kp), max(k, kp)
            nbr = (
                f"{hi - lo} neighbours at Xj = 0, {lo} with Xj >= 0, "
                f"{m - hi} with Xj < 0"
            )
    else:
        q = math.ceil(m / 2)
        nbr = (
            "no change in majority exposure"
            if g == gprime
            else f"the {q}-th largest neighbour score equals 0"
        )
    return f"{own}, {nbr}"


# --------------------------------------------------------------------------- #
#  Distances to the effective-treatment boundary
# --------------------------------------------------------------------------- #


def _dist_count_boundary(v: np.ndarray, g: int, gprime: int) -> float:
    """Distance from neighbour scores ``v`` to the count boundary (``g`` vs ``g'``).

    rddinterf ``dist_sum_treated_boundary_one``: move the scores ranked
    ``lo+1 .. hi`` to zero, keep the top ``lo`` non-negative and the rest
    negative, where ``lo, hi = min(g, g'), max(g, g')``.
    """
    m = v.size
    if m == 0:
        return float("nan")
    g, gprime = int(g), int(gprime)
    if g < 0 or gprime < 0 or g > m or gprime > m:
        return float("nan")
    lo, hi = min(g, gprime), max(g, gprime)
    if hi == lo:
        return 0.0
    a = np.sort(v)[::-1]
    cost = float(np.sum(a[lo:hi] ** 2))
    if lo > 0:
        top = a[:lo]
        cost += float(np.sum(top[top < 0] ** 2))
    if hi < m:
        rest = a[hi:]
        cost += float(np.sum(rest[rest > 0] ** 2))
    return math.sqrt(cost)


def _neighbour_distance2(
    exposure: str, v: np.ndarray, g: float, gprime: float
) -> float:
    """Squared distance of the neighbour scores ``v`` to the boundary."""
    m = v.size
    if m == 0:
        return float("nan")
    if exposure == "one.treated":
        # all positive scores to zero when one is treated, else the largest
        M = float(v.max())
        if M > 0:
            pos = v[v > 0]
            return float(np.sum(pos * pos))
        return M * M
    if exposure == "sum.treated":
        dg = _dist_count_boundary(v, int(g), int(gprime))
    elif exposure == "frac.treated":
        k, kp = g * m, gprime * m
        if abs(k - round(k)) > _FRAC_TOL or abs(kp - round(kp)) > _FRAC_TOL:
            return float("nan")
        dg = _dist_count_boundary(v, int(round(k)), int(round(kp)))
    elif exposure == "majority":
        q = math.ceil(m / 2)
        dg = _dist_count_boundary(v, q, q - 1)
    else:  # pragma: no cover - validated by the caller
        raise MethodIncompatibility(
            f"Unsupported exposure {exposure!r}",
            recovery_hint="Pass exposure='one.treated', 'sum.treated', 'frac.treated' or 'majority'.",
        )
    return dg * dg


def signed_distance(
    Xc: np.ndarray,
    neighbors: List[np.ndarray],
    keep: np.ndarray,
    treated: np.ndarray,
    control: np.ndarray,
    contrast: Tuple[float, float, float, float],
    exposure: str,
) -> np.ndarray:
    """Signed running variable of a contrast (rddinterf ``compute_dstar``).

    The distance to the boundary between the two effective treatments,
    positive for the treated effective treatment and negative for the
    control; NaN outside ``keep`` or where the distance is undefined (no
    neighbours, a fraction that is not a whole count).
    """
    d, g, dprime, gprime = contrast
    out = np.full(Xc.size, np.nan)
    idx = np.flatnonzero(keep)
    if g == gprime:
        out[idx] = Xc[idx]
    else:
        need_x = d != dprime
        for i in idx:
            dg2 = _neighbour_distance2(exposure, Xc[neighbors[i]], g, gprime)
            dx2 = Xc[i] * Xc[i] if need_x else 0.0
            out[i] = math.sqrt(dx2 + dg2) if np.isfinite(dg2) else np.nan
    sel_c = control & keep
    sel_t = treated & keep
    out[sel_c] = -np.abs(out[sel_c])
    out[sel_t] = np.abs(out[sel_t])
    return out


def nearest_neighbour_score(Xc: np.ndarray, neighbors: List[np.ndarray]) -> np.ndarray:
    """The neighbour score closest to the cutoff (first on ties); NaN if none."""
    out = np.full(Xc.size, np.nan)
    for i, nb in enumerate(neighbors):
        if len(nb):
            v = Xc[nb]
            out[i] = v[int(np.argmin(np.abs(v)))]
    return out


def parse_contrasts(
    contrasts: Optional[Mapping[str, Any]],
) -> Dict[str, Tuple[float, float, float, float]]:
    """``{name: ((d, g), (d', g'))}`` -> ``{name: (d, g, d', g')}``."""
    if contrasts is None:
        return {}
    if not isinstance(contrasts, Mapping) or not contrasts:
        raise MethodIncompatibility(
            "contrasts must be a non-empty dict {name: [[d, g], [d', g']]}, "
            "the treated effective treatment first",
            recovery_hint="Pass contrasts as {name: [[d, g], [d', g']]} with the treated effective treatment first.",
        )
    out: Dict[str, Tuple[float, float, float, float]] = {}
    for name, val in contrasts.items():
        if not isinstance(name, str) or not name:
            raise MethodIncompatibility(
                "contrast names must be non-empty strings",
                recovery_hint="Name each contrast with a non-empty string.",
            )
        if name in ("ov_direct", "ov_indirect"):
            raise MethodIncompatibility(
                f"contrast name {name!r} is reserved for the overall effects",
                recovery_hint="Rename the contrast; ov_direct and ov_indirect are the overall effects.",
            )
        try:
            (d, g), (dp, gp) = val
            vals = tuple(float(x) for x in (d, g, dp, gp))
        except (TypeError, ValueError):
            raise MethodIncompatibility(
                f"contrast {name!r} must be [[d, g], [d', g']] with numbers",
                recovery_hint="Write each contrast as [[d, g], [d', g']] with numeric d and g.",
            ) from None
        out[name] = vals  # type: ignore[assignment]
    return out


def resolve_bandwidth(value: Any, name: str) -> Optional[float]:
    """A manual bandwidth for one estimand: scalar, or a dict keyed by name."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        v = value.get(name)
        return None if v is None else float(v)
    if np.ndim(value) == 0:
        return float(value)
    raise TypeError("h and b must be a number or a dict {estimand name: number}")


def sizes_in(neighbors: Sequence[np.ndarray], keep: np.ndarray) -> List[int]:
    """Sorted distinct neighbourhood sizes among the units in ``keep``."""
    return sorted({len(neighbors[int(i)]) for i in np.flatnonzero(keep)})
