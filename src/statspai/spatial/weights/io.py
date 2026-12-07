"""Readers for GeoDa neighbour files (``.gal`` contiguity, ``.gwt`` weights)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .core import W

__all__ = ["read_gal", "read_gwt"]


def _id(tok: str) -> Any:
    """An id token as an int when it is one, else the string."""
    try:
        return int(tok)
    except ValueError:
        return tok


def _header(line: str, path: str) -> Tuple[int, Optional[str]]:
    """``(n, id variable)`` from a GeoDa header: ``n`` alone (old style) or
    ``0 n shapefile idvar``."""
    toks = line.split()
    if len(toks) == 1:
        n, idvar = toks[0], None
    elif len(toks) >= 2:
        n, idvar = toks[1], (toks[3] if len(toks) >= 4 else None)
    else:
        raise ValueError(f"{path}: empty header line.")
    try:
        n_int = int(n)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid header line {line!r}.") from exc
    if n_int < 1:
        raise ValueError(f"{path}: the header gives {n_int} units.")
    return n_int, idvar


def _read_lines(path: Any) -> List[str]:
    with open(os.fspath(path), encoding="utf-8") as fh:
        return fh.read().splitlines()


def read_gal(path: Any, id_order: Optional[Sequence[Any]] = None) -> W:
    """Read a GeoDa ``.gal`` contiguity file into a binary :class:`W`
    (``spdep::read.gal``).

    The file holds a header (``n``, or ``0 n shapefile idvar``) and, for
    each unit, a line ``id k`` followed by the ``k`` neighbour ids. The
    reader works on the stream of tokens, so a unit without neighbours may
    or may not have an empty line after its record.

    Parameters
    ----------
    path : str or path-like
        The ``.gal`` file (UTF-8 text).
    id_order : sequence, optional
        Row order of the weights. Defaults to the order of the records in
        the file, which is the order GeoDa writes the data in. Ids are
        integers when they parse as integers, strings otherwise.

    Returns
    -------
    W
        Binary weights (``transform`` ``"O"``); set ``w.transform = "R"``
        for row-standardised weights (``nb2listw(style = "W")``).

    Raises
    ------
    ValueError
        If the header is invalid, the file ends inside a record, the
        number of records differs from the header, or a neighbour id has
        no record of its own.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import statspai as sp
    >>> txt = "0 3 demo id\\n1 1\\n2\\n2 2\\n1 3\\n3 1\\n2\\n"
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = pathlib.Path(d) / "demo.gal"
    ...     _ = f.write_text(txt, encoding="utf-8")
    ...     w = sp.read_gal(f)
    >>> w.neighbors
    {1: [2], 2: [1, 3], 3: [2]}
    """
    path_s = os.fspath(path)
    lines = _read_lines(path_s)
    if not lines:
        raise ValueError(f"{path_s}: empty file.")
    n, _ = _header(lines[0], path_s)
    toks = " ".join(lines[1:]).split()
    nbrs: Dict[Any, List[Any]] = {}
    order: List[Any] = []
    pos = 0
    while pos < len(toks):
        if pos + 1 >= len(toks):
            raise ValueError(f"{path_s}: the file ends inside a record.")
        uid = _id(toks[pos])
        try:
            k = int(toks[pos + 1])
        except ValueError as exc:
            raise ValueError(
                f"{path_s}: record of unit {uid!r} has neighbour count "
                f"{toks[pos + 1]!r}."
            ) from exc
        if pos + 2 + k > len(toks):
            raise ValueError(f"{path_s}: the file ends inside the record of {uid!r}.")
        if uid in nbrs:
            raise ValueError(f"{path_s}: unit {uid!r} has two records.")
        nbrs[uid] = [_id(t) for t in toks[pos + 2 : pos + 2 + k]]
        order.append(uid)
        pos += 2 + k
    if len(order) != n:
        raise ValueError(
            f"{path_s}: the header gives {n} units but the file has "
            f"{len(order)} records."
        )
    missing = sorted({j for v in nbrs.values() for j in v if j not in nbrs}, key=str)
    if missing:
        raise ValueError(
            f"{path_s}: neighbour ids without a record of their own: {missing[:10]}"
        )
    return W(nbrs, id_order=_check_order(id_order, order, path_s))


def read_gwt(path: Any, id_order: Optional[Sequence[Any]] = None) -> W:
    """Read a GeoDa ``.gwt`` file (``origin destination value`` triples)
    into a :class:`W` (``spdep::read.gwt2nb``).

    Parameters
    ----------
    path : str or path-like
        The ``.gwt`` file: a header (``n``, or ``0 n shapefile idvar``) and
        one line ``i j value`` per link.
    id_order : sequence, optional
        Row order of the weights. A ``.gwt`` file lists only the units that
        have links, so the default is built from the ids: integer ids that
        all lie in ``1..n`` (``0..n-1``) give the order ``1, ..., n``
        (``0, ..., n-1``), as ``read.gwt2nb``'s default ``region.id = 1:n``;
        otherwise the ids in the order they first appear, which must then
        number ``n``.

    Returns
    -------
    W
        Weights whose values are the file's third column. GeoDa writes
        distances there for distance-band files, so set
        ``w.transform = "B"`` for binary links, or build the weights you
        need from ``w.neighbors``.

    Raises
    ------
    ValueError
        If the header or a line is invalid, a link appears twice, or the
        ids cannot be matched to ``n`` units.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import statspai as sp
    >>> txt = "0 3 demo id\\n1 2 1.5\\n2 1 1.5\\n2 3 2.0\\n3 2 2.0\\n"
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = pathlib.Path(d) / "demo.gwt"
    ...     _ = f.write_text(txt, encoding="utf-8")
    ...     w = sp.read_gwt(f)
    >>> w.full()[1].tolist()
    [1.5, 0.0, 2.0]
    """
    path_s = os.fspath(path)
    lines = _read_lines(path_s)
    if not lines:
        raise ValueError(f"{path_s}: empty file.")
    n, _ = _header(lines[0], path_s)
    links: List[Tuple[Any, Any, float]] = []
    seen_ids: List[Any] = []
    seen_set = set()
    pairs = set()
    for lineno, line in enumerate(lines[1:], start=2):
        toks = line.split()
        if not toks:
            continue
        if len(toks) < 3:
            raise ValueError(f"{path_s}, line {lineno}: expected 'i j value'.")
        a, b = _id(toks[0]), _id(toks[1])
        try:
            v = float(toks[2])
        except ValueError as exc:
            raise ValueError(
                f"{path_s}, line {lineno}: value {toks[2]!r} is not a number."
            ) from exc
        if (a, b) in pairs:
            raise ValueError(f"{path_s}, line {lineno}: link {a!r} -> {b!r} repeated.")
        pairs.add((a, b))
        links.append((a, b, v))
        for u in (a, b):
            if u not in seen_set:
                seen_set.add(u)
                seen_ids.append(u)
    if id_order is None:
        if all(isinstance(u, int) for u in seen_ids):
            if all(1 <= u <= n for u in seen_ids):
                default: List[Any] = list(range(1, n + 1))
            elif all(0 <= u < n for u in seen_ids):
                default = list(range(n))
            else:
                default = seen_ids
        else:
            default = seen_ids
        order = _check_order(None, default, path_s, n=n)
    else:
        order = _check_order(id_order, seen_ids, path_s, n=n, subset_ok=True)
    nbrs: Dict[Any, List[Any]] = {u: [] for u in order}
    wts: Dict[Any, List[float]] = {u: [] for u in order}
    pos = {u: i for i, u in enumerate(order)}
    for a, b, v in sorted(links, key=lambda t: (pos[t[0]], pos[t[1]])):
        nbrs[a].append(b)
        wts[a].append(v)
    return W(nbrs, wts, id_order=order)


def _check_order(
    id_order: Optional[Sequence[Any]],
    ids: List[Any],
    path: str,
    n: Optional[int] = None,
    subset_ok: bool = False,
) -> List[Any]:
    """Validate a user ``id_order`` against the ids found in the file."""
    if id_order is None:
        if n is not None and len(ids) != n:
            raise ValueError(
                f"{path}: found {len(ids)} distinct ids for the {n} units of "
                "the header; pass id_order= with all n ids."
            )
        return list(ids)
    order = list(id_order)
    if len(set(order)) != len(order):
        raise ValueError("id_order has repeated ids.")
    if n is not None and len(order) != n:
        raise ValueError(f"id_order has {len(order)} ids; the header gives {n}.")
    order_set = set(order)
    missing = [u for u in ids if u not in order_set]
    if missing:
        raise ValueError(f"{path}: ids not in id_order: {missing[:10]}")
    if not subset_ok and len(order) != len(ids):
        raise ValueError(
            f"id_order has {len(order)} ids; the file has {len(ids)} records."
        )
    return order
