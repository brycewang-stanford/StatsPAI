"""Contiguity weights (queen / rook).

A GeoDataFrame / GeoSeries goes through geopandas (geometric intersection);
a list of shapely geometries or of coordinate rings is matched on shared
vertices (queen) or shared edges (rook) and needs neither geopandas nor
shapely.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

import numpy as np

from .core import W

try:
    import geopandas as _gpd
except ImportError:
    _gpd = None


def _require_gpd() -> None:
    if _gpd is None:
        raise ImportError(
            "geopandas is required for contiguity weights. "
            "Install with `pip install geopandas shapely`."
        )


def _rings_of(geom: Any, unit: int) -> List[np.ndarray]:
    """Every coordinate ring of one areal unit, as ``(m, 2)`` float arrays.

    Accepts a shapely (Multi)Polygon, an ``(m, 2)`` array of one ring, or
    nested lists of rings (a polygon with holes, a multipolygon).
    """
    if hasattr(geom, "geom_type"):
        if hasattr(geom, "geoms"):  # Multi* / GeometryCollection
            return [r for g in geom.geoms for r in _rings_of(g, unit)]
        if hasattr(geom, "exterior"):
            rings = [geom.exterior] + list(geom.interiors)
            return [np.asarray(r.coords, dtype=float)[:, :2] for r in rings]
        raise TypeError(
            f"contiguity weights: unit {unit} is a {geom.geom_type}, not a "
            "(Multi)Polygon."
        )
    try:
        arr = np.asarray(geom, dtype=float)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.ndim == 2 and arr.shape[1] >= 2:
        return [arr[:, :2]]
    if isinstance(geom, (list, tuple)) and len(geom) > 0:
        return [r for g in geom for r in _rings_of(g, unit)]
    raise TypeError(
        f"contiguity weights: unit {unit} is not a polygon. Pass a "
        "GeoDataFrame / GeoSeries, a list of shapely Polygons, or for each "
        "unit an (m, 2) array of ring coordinates (or a list of such rings)."
    )


def _contiguity_from_rings(geoms: Any, criterion: str) -> W:
    """Shared-vertex (queen) or shared-edge (rook) contiguity, matching
    coordinates exactly as libpysal ``Queen`` / ``Rook.from_iterable`` do."""
    units = list(geoms)
    owners: Dict[Any, Set[int]] = {}
    for i, g in enumerate(units):
        keys: Set[Any] = set()
        for ring in _rings_of(g, i):
            pts: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in ring]
            if criterion == "queen":
                keys.update(pts)
            else:
                if pts and pts[0] != pts[-1]:
                    pts.append(pts[0])  # an open ring: the closing edge counts
                keys.update(
                    (min(a, b), max(a, b)) for a, b in zip(pts[:-1], pts[1:]) if a != b
                )
        for key in keys:
            owners.setdefault(key, set()).add(i)
    nb: Dict[int, Set[int]] = {i: set() for i in range(len(units))}
    for members in owners.values():
        if len(members) > 1:
            for a in members:
                nb[a].update(members - {a})
    return W({i: sorted(s) for i, s in nb.items()})


def _contiguity(gdf: Any, criterion: str) -> W:
    if criterion not in {"queen", "rook"}:
        raise ValueError("criterion must be 'queen' or 'rook'")
    if not (hasattr(gdf, "geometry") and hasattr(gdf, "sindex")):
        if isinstance(gdf, (str, bytes)) or not hasattr(gdf, "__iter__"):
            raise TypeError(
                "contiguity weights need polygons: a GeoDataFrame / GeoSeries, "
                "a list of shapely Polygons, or a list of coordinate rings; "
                f"got {type(gdf).__name__}."
            )
        return _contiguity_from_rings(gdf, criterion)
    _require_gpd()
    geoms = list(gdf.geometry.values)
    n = len(geoms)
    sindex = gdf.sindex
    neighbors: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i in range(n):
        candidates = list(sindex.intersection(geoms[i].bounds))
        for j in candidates:
            if j == i:
                continue
            inter = geoms[i].intersection(geoms[j])
            if inter.is_empty:
                continue
            if criterion == "queen":
                neighbors[i].append(int(j))
            else:
                if inter.geom_type in {"LineString", "MultiLineString"} or (
                    hasattr(inter, "length") and inter.length > 0
                ):
                    neighbors[i].append(int(j))
    return W(neighbors)


def queen_weights(gdf: Any) -> W:
    """Queen-contiguity spatial weights from polygon geometries.

    Two areal units are queen-contiguous if their geometries share at least
    one boundary point (an edge *or* a single vertex).

    Parameters
    ----------
    gdf : GeoDataFrame, GeoSeries, or list of polygons
        A geopandas layer (neighbours by geometric intersection, through
        ``gdf.sindex``), or a sequence with one entry per unit: a shapely
        (Multi)Polygon, an ``(m, 2)`` array of one ring's coordinates, or a
        list of rings. A sequence is matched on shared vertices, exactly as
        libpysal ``Queen.from_iterable``, and needs neither geopandas nor
        shapely; vertices must be identical in the two units (polygons cut
        from one coverage).

    Returns
    -------
    W
        Spatial weights object whose neighbour lists encode queen contiguity.

    Raises
    ------
    TypeError
        If an entry is not a polygon.

    Examples
    --------
    >>> import statspai as sp
    >>> sq = lambda x, y: [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1), (x, y)]
    >>> cells = [sq(x, y) for y in range(3) for x in range(3)]  # 3 x 3 grid
    >>> len(sp.queen_weights(cells).neighbors[4])  # the centre cell
    8
    >>> import geopandas as gpd  # doctest: +SKIP
    >>> w = sp.queen_weights(gpd.read_file("counties.shp"))  # doctest: +SKIP

    See Also
    --------
    rook_weights : Edge-only contiguity (excludes shared vertices).
    """
    return _contiguity(gdf, "queen")


def rook_weights(gdf: Any) -> W:
    """Rook-contiguity spatial weights from polygon geometries.

    Two areal units are rook-contiguous if their geometries share a boundary
    segment of positive length (a shared edge); units touching only at a
    single vertex are *not* neighbours.

    Parameters
    ----------
    gdf : GeoDataFrame, GeoSeries, or list of polygons
        As in :func:`queen_weights`. A sequence is matched on shared edges
        (the same pair of consecutive vertices in both units), as libpysal
        ``Rook.from_iterable``.

    Returns
    -------
    W
        Spatial weights object whose neighbour lists encode rook contiguity.

    Raises
    ------
    TypeError
        If an entry is not a polygon.

    Examples
    --------
    >>> import statspai as sp
    >>> sq = lambda x, y: [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1), (x, y)]
    >>> cells = [sq(x, y) for y in range(3) for x in range(3)]
    >>> sp.rook_weights(cells).neighbors[4]
    [1, 3, 5, 7]
    >>> import geopandas as gpd  # doctest: +SKIP
    >>> w = sp.rook_weights(gpd.read_file("counties.shp"))  # doctest: +SKIP

    See Also
    --------
    queen_weights : Contiguity that also counts shared vertices.
    """
    return _contiguity(gdf, "rook")
