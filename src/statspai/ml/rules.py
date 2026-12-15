"""``sp.association_rules``: frequent item sets and the rules between them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._frame import is_categorical

__all__ = ["association_rules", "AssociationRulesResult"]

_BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _ones(M: np.ndarray) -> np.ndarray:
    """Number of set bits of each row."""
    out = np.empty(len(M), dtype=np.int64)
    for a in range(0, len(M), 256):
        out[a : a + 256] = _BITS[M[a : a + 256]].sum(axis=1, dtype=np.int64)
    return out


def _transactions(
    data: Any, id: Optional[str], item: Optional[str], items: Any
) -> Tuple[np.ndarray, List[Any]]:
    """``(transactions by items, names)`` from any of the accepted shapes."""
    if (id is None) != (item is None):
        raise MethodIncompatibility(
            "association_rules: id= and item= go together.",
            recovery_hint="id= is the basket, item= what is in it.",
        )
    if isinstance(data, pd.DataFrame) and id is not None:
        if items is not None:
            raise MethodIncompatibility(
                "association_rules: pass id= and item=, or items=, not both."
            )
        check_columns(data, {"id": id, "item": item}, function="association_rules")
        d = data[[id, item]]
        if d[id].isna().any():
            raise MethodIncompatibility(
                f"association_rules: {id!r} has missing values.",
                recovery_hint="Drop those rows.",
            )
        row, groups = pd.factorize(d[id])
        code, names = pd.factorize(d[item], sort=True)
        X = np.zeros((len(groups), len(names)), dtype=bool)
        X[row[code >= 0], code[code >= 0]] = True  # an id without items stays
        return X, list(names)
    if isinstance(data, pd.DataFrame):
        use = list(data.columns) if items is None else list(items)
        check_columns(data, {"items": use}, function="association_rules")
        cols: List[np.ndarray] = []
        names = []
        for c in use:
            s = data[c]
            flag = pd.api.types.is_bool_dtype(s)
            if not flag and is_categorical(s):
                code, levels = pd.factorize(s, sort=True)
                for j, v in enumerate(levels):
                    cols.append(code == j)
                    names.append(f"{c}={v}")
                continue
            v = s.to_numpy(dtype=float, na_value=np.nan)
            if not np.isin(v[~np.isnan(v)], (0.0, 1.0)).all():
                raise MethodIncompatibility(
                    f"association_rules: {c!r} is a number other than 0 and 1.",
                    recovery_hint="Cut it into categories with pd.cut, or pass "
                    "counts > 0 for baskets with quantities.",
                )
            cols.append(v == 1.0)
            names.append(c)
        if not cols:
            raise DataInsufficient("association_rules: no items.")
        return np.column_stack(cols), names
    if isinstance(data, (str, bytes, dict)) or not isinstance(data, Iterable):
        raise MethodIncompatibility(
            "association_rules: data must be a DataFrame or a list of baskets."
        )
    baskets = []
    for b in data:
        if isinstance(b, (str, bytes)) or not isinstance(b, Iterable):
            raise MethodIncompatibility(
                "association_rules: every basket must be a list of items, got "
                f"{b!r}.",
                recovery_hint="Pass [['bread', 'milk'], ['milk']].",
            )
        baskets.append(set(b))
    every = set().union(*baskets) if baskets else set()
    try:
        names = sorted(every)
    except TypeError:
        names = sorted(every, key=str)
    at = {v: j for j, v in enumerate(names)}
    X = np.zeros((len(baskets), len(names)), dtype=bool)
    for i, b in enumerate(baskets):
        X[i, [at[v] for v in b]] = True
    return X, names


def _frequent(
    X: np.ndarray, least: float, longest: int, cap: int
) -> Dict[Tuple[int, ...], int]:
    """Counts of the item sets held by at least ``least`` transactions: a
    depth-first search on one bit vector per item."""
    total = X.sum(axis=0)
    keep = np.flatnonzero(total >= least)
    keep = keep[np.argsort(total[keep], kind="stable")]  # rare items first
    bits = np.packbits(X[:, keep], axis=0).T
    found: Dict[Tuple[int, ...], int] = {}
    stack: List[Tuple[Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]] = [
        ((), keep, bits, total[keep])
    ]
    while stack:
        prefix, items, vectors, count = stack.pop()
        for j, it in enumerate(items):
            now = prefix + (int(it),)
            found[tuple(sorted(now))] = int(count[j])
            if len(now) >= longest or j + 1 == len(items):
                continue
            both = vectors[j + 1 :] & vectors[j]
            n = _ones(both)
            ok = n >= least
            if ok.any():
                stack.append((now, items[j + 1 :][ok], both[ok], n[ok]))
        if len(found) > cap:
            raise MethodIncompatibility(
                f"association_rules: more than {cap} item sets are frequent.",
                recovery_hint="Raise min_support, lower max_length, or raise "
                "max_itemsets.",
            )
    return found


@dataclass(repr=False)
class AssociationRulesResult(ResultProtocolMixin):
    """Rules returned by :func:`statspai.association_rules`.

    Attributes
    ----------
    rules : pandas.DataFrame
        One row per rule ``lhs => rhs``: ``lhs`` (a tuple of items), ``rhs``,
        ``support``, ``confidence``, ``coverage``, ``lift``, ``count``,
        ``leverage``, ``conviction`` and ``pvalue``.
    itemsets : pandas.DataFrame
        Every frequent item set with its support and count.
    n_obs : int
        Transactions.

    Examples
    --------
    >>> import statspai as sp
    >>> baskets = [["beer", "chips"], ["beer", "chips"], ["beer"], ["milk"]]
    >>> r = sp.association_rules(baskets, min_support=0.5, min_confidence=0.6)
    >>> r.recommend(["chips"])["rhs"].tolist()    # {chips} => beer, {} => beer
    ['beer', 'beer']
    """

    _citation_keys = ("agrawal1993mining",)

    rules: pd.DataFrame
    itemsets: pd.DataFrame
    n_obs: int
    n_items: int
    min_support: float
    min_confidence: float
    model_info: Dict[str, Any] = field(default_factory=dict)

    def recommend(self, basket: Sequence[Any], n: int = 10) -> pd.DataFrame:
        """The rules that apply to ``basket`` (it holds the left side and not
        the right side), by decreasing confidence."""
        have = set(basket)
        use = [
            set(a) <= have and b not in have
            for a, b in zip(self.rules["lhs"], self.rules["rhs"])
        ]
        out = self.rules[np.array(use, dtype=bool)]
        out = out.sort_values("confidence", ascending=False, kind="stable")
        return out.head(n).reset_index(drop=True)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The rules, with the left side as text."""
        out = self.rules.copy()
        out["lhs"] = ["{" + ", ".join(map(str, a)) + "}" for a in out["lhs"]]
        return out

    def summary(self, n: int = 10) -> str:
        lines = [
            "Association rules",
            "-" * 60,
            f"Transactions      : {self.n_obs}",
            f"Items             : {self.n_items}",
            f"Thresholds        : support {self.min_support:g}, "
            f"confidence {self.min_confidence:g}",
            f"Frequent item sets: {len(self.itemsets)}",
            f"Rules             : {len(self.rules)}",
        ]
        if len(self.rules):
            top = self.tidy().sort_values("lift", ascending=False, kind="stable")
            shown = top.head(n)[["lhs", "rhs", "support", "confidence", "lift"]]
            table = shown.to_string(index=False, float_format=lambda v: f"{v:.4g}")
            lines += ["", "Highest lift", table]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _allowed(value: Any, names: List[Any], label: str) -> Optional[set]:
    if value is None:
        return None
    wanted = [value] if isinstance(value, str) else list(value)
    unknown = [v for v in wanted if v not in names]
    if unknown:
        raise ColumnNotFound.from_missing(
            unknown, names, context=f"association_rules {label}="
        )
    return {names.index(v) for v in wanted}


def association_rules(
    data: Any,
    *,
    id: Optional[str] = None,
    item: Optional[str] = None,
    items: Optional[Sequence[str]] = None,
    min_support: float = 0.1,
    min_confidence: float = 0.8,
    min_length: int = 1,
    max_length: int = 10,
    lhs: Union[None, str, Sequence[Any]] = None,
    rhs: Union[None, str, Sequence[Any]] = None,
    drop_redundant: bool = False,
    max_itemsets: int = 1_000_000,
) -> AssociationRulesResult:
    """Association rules: what tends to come with what.

    Finds every set of items held by at least ``min_support`` of the
    transactions, and from these every rule ``lhs => rhs`` with one item on
    the right and confidence of at least ``min_confidence``
    [@agrawal1993mining]. R equivalent: ``arules::apriori``.

    Parameters
    ----------
    data : pandas.DataFrame or list of lists
        One of three shapes. A list of baskets, each a list of items. A long
        table with a row per item bought, with ``id`` and ``item``. A wide
        table with a row per transaction: each 0/1 or boolean column is an
        item, and each text or categorical column gives one item
        ``'column=level'`` per level.
    id, item : str, optional
        Columns of a long table: the transaction, and the item.
    items : sequence of str, optional
        Columns to use of a wide table; by default all.
    min_support : float, default 0.1
        Least share of the transactions that hold all items of the rule.
    min_confidence : float, default 0.8
        Least share of the transactions with ``lhs`` that also hold ``rhs``.
    min_length, max_length : int, default 1 and 10
        Items in a rule, both sides counted. With 1, as in R, rules with an
        empty left side are listed; their confidence is the share of ``rhs``.
        Use 2 to leave them out.
    lhs, rhs : str or sequence, optional
        Only these items may stand on that side.
    drop_redundant : bool, default False
        Leave out a rule when one with fewer items on the left has at least
        the same confidence.
    max_itemsets : int, default 1000000
        Stop with an error beyond this many frequent item sets.

    Returns
    -------
    AssociationRulesResult

    Notes
    -----
    With ``s`` the support of a set, confidence is ``s(lhs, rhs) / s(lhs)``,
    coverage ``s(lhs)``, lift ``confidence / s(rhs)``, leverage ``s(lhs, rhs)
    - s(lhs) s(rhs)`` and conviction ``(1 - s(rhs)) / (1 - confidence)``.
    ``pvalue`` is Fisher's one-sided exact test that the two sides occur
    together no more often than by chance. The rules listed are the strongest
    of a very large number of candidates, so a small value is expected even
    among unrelated items.

    A rule is an association. It does not say that promoting ``lhs`` raises
    the sales of ``rhs``.

    Examples
    --------
    >>> import pandas as pd, statspai as sp
    >>> d = pd.DataFrame({"user": [1, 1, 2, 2, 3, 3, 4],
    ...                   "artist": list("abababb")})
    >>> r = sp.association_rules(d, id="user", item="artist",
    ...                          min_support=0.5, min_length=2)
    >>> r.rules[["lhs", "rhs", "confidence"]].values.tolist()
    [[('a',), 'b', 1.0]]

    References
    ----------
    [@agrawal1993mining]
    """
    from scipy.stats import hypergeom

    for name, v in (("min_support", min_support), ("min_confidence", min_confidence)):
        if not 0 <= v <= 1:
            raise MethodIncompatibility(
                f"association_rules: {name} must lie between 0 and 1, got {v!r}."
            )
    if not 1 <= int(min_length) <= int(max_length):
        raise MethodIncompatibility(
            "association_rules: min_length must be at least 1 and no larger than "
            "max_length."
        )
    X, names = _transactions(data, id, item, items)
    n = len(X)
    if n == 0 or not names:
        raise DataInsufficient("association_rules: no transactions.")
    left = _allowed(lhs, names, "lhs")
    right = _allowed(rhs, names, "rhs")
    # one transaction at least, and no loss to rounding at the threshold
    least = max(min_support * n * (1 - 1e-12), 1.0)
    found = _frequent(X, least, int(max_length), int(max_itemsets))
    order = sorted(found, key=lambda s: (len(s), s))
    rows = []
    found[()] = n
    for s in order:
        if len(s) < min_length:
            continue
        for r in s:
            if right is not None and r not in right:
                continue
            rest = tuple(i for i in s if i != r)
            if left is not None and not left.issuperset(rest):
                continue
            if found[s] >= min_confidence * found[rest] * (1 - 1e-12):
                rows.append((rest, r, found[s], found[rest], found[(r,)]))
    if drop_redundant:
        best = {(a, b): c / d for a, b, c, d, _ in rows}
        by_right: Dict[int, List[Tuple[set, float]]] = {}
        for (a, b), v in best.items():
            by_right.setdefault(b, []).append((set(a), v))
        rows = [
            row
            for row in rows
            if not any(
                a < set(row[0]) and v >= row[2] / row[3] * (1 - 1e-12)
                for a, v in by_right[row[1]]
            )
        ]
    count, cover, base = (
        np.array([r[k] for r in rows], dtype=float) for k in (2, 3, 4)
    )
    conf = count / cover
    with np.errstate(divide="ignore", invalid="ignore"):
        # infinite at confidence 1, undefined when every transaction has rhs
        conviction = (1 - base / n) / (1 - conf)
    rules = pd.DataFrame(
        {
            "lhs": pd.Series(
                [tuple(names[i] for i in r[0]) for r in rows], dtype=object
            ),
            "rhs": [names[r[1]] for r in rows],
            "support": count / n,
            "confidence": conf,
            "coverage": cover / n,
            "lift": conf / (base / n),
            "count": count.astype(int),
            "leverage": count / n - cover / n * base / n,
            "conviction": conviction,
            "pvalue": hypergeom.sf(count - 1, n, base, cover),
        }
    )
    sets = pd.DataFrame(
        {
            "items": pd.Series(
                [tuple(names[i] for i in s) for s in order], dtype=object
            ),
            "length": [len(s) for s in order],
            "support": [found[s] / n for s in order],
            "count": [found[s] for s in order],
        }
    )
    return AssociationRulesResult(
        rules=rules,
        itemsets=sets,
        n_obs=n,
        n_items=len(names),
        min_support=float(min_support),
        min_confidence=float(min_confidence),
        model_info={"min_length": int(min_length), "max_length": int(max_length)},
    )
