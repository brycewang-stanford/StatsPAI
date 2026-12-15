"""Cross-validation schemes: V-fold, leave-one-out, Monte Carlo, bootstrap,
rolling origin and rolling window, for rows, clusters and pooled panels.

A scheme is a list of (training rows, validation rows). The result works
wherever scikit-learn takes ``cv=``, and ``sp.super_learner`` takes it as
``fold_indices=``; ``.fold_indices`` gives the one-id-per-row vector that the
other estimators of the package use, when the validation sets split the sample.
"""

from __future__ import annotations

from typing import Any, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..exceptions import DataInsufficient, MethodIncompatibility

Pair = Tuple[np.ndarray, np.ndarray]
_SCHEMES = (
    "kfold",
    "loo",
    "montecarlo",
    "bootstrap",
    "resubstitution",
    "rolling_origin",
    "rolling_window",
)


class CVFolds(Sequence[Pair]):
    """A list of (training rows, validation rows) with its description.

    Iterating gives pairs of integer arrays, so the object can be passed to
    scikit-learn as ``cv=``. Returned by :func:`cv_folds`.

    Parameters
    ----------
    pairs : list of (ndarray, ndarray)
        Training and validation row positions of every fold.
    n : int
        Number of rows of the sample.
    scheme : str, default 'custom'
        The name of the scheme.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> cv = sp.cv_folds(6, scheme="kfold", n_folds=3, random_state=0)
    >>> len(cv), cv.is_partition
    (3, True)
    >>> sorted(np.bincount(cv.fold_indices).tolist())
    [2, 2, 2]
    """

    def __init__(self, pairs: Any, n: int, scheme: str = "custom") -> None:
        self.n = int(n)
        self.scheme = scheme
        self._pairs: List[Pair] = []
        for pair in pairs:
            train, valid = (np.asarray(a) for a in pair)
            for a in (train, valid):
                if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
                    raise MethodIncompatibility(
                        "CVFolds: every fold needs a non-empty vector of row "
                        "positions for training and one for validation.",
                        recovery_hint="Pass pairs of integer arrays.",
                    )
                if a.min() < 0 or a.max() >= self.n:
                    raise MethodIncompatibility(
                        f"CVFolds: a row position is outside 0..{self.n - 1}.",
                        recovery_hint="Positions count from 0.",
                    )
            self._pairs.append((train.astype(np.int64), valid.astype(np.int64)))
        if not self._pairs:
            raise DataInsufficient(
                "CVFolds: the scheme has no fold.",
                recovery_hint="Use a shorter window or more rows.",
            )

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, k: Any) -> Any:
        return self._pairs[k]

    def __iter__(self) -> Iterator[Pair]:
        return iter(self._pairs)

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator[Pair]:
        """The folds, as scikit-learn's splitters give them."""
        del y, groups
        if X is not None and len(X) != self.n:
            raise MethodIncompatibility(
                f"CVFolds.split(): {len(X)} rows, but the folds were made "
                f"for {self.n}.",
                recovery_hint="Make the folds on the sample being fitted.",
            )
        return iter(self._pairs)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Number of folds."""
        del X, y, groups
        return len(self._pairs)

    @property
    def is_partition(self) -> bool:
        """Is every row in exactly one validation set?"""
        rows = np.concatenate([v for _, v in self._pairs])
        return bool(rows.size == self.n and np.unique(rows).size == self.n)

    @property
    def fold_indices(self) -> np.ndarray:
        """The validation fold of every row (partition schemes only)."""
        if not self.is_partition:
            raise MethodIncompatibility(
                f"CVFolds: the validation sets of scheme {self.scheme!r} do not "
                "split the sample, so rows have no single fold id.",
                recovery_hint="Iterate over the (train, validation) pairs.",
            )
        out = np.empty(self.n, dtype=np.int64)
        for k, (_, valid) in enumerate(self._pairs):
            out[valid] = k
        return out

    def to_frame(self) -> pd.DataFrame:
        """One row per fold: sizes and the first and last rows of each set."""
        return pd.DataFrame(
            [
                {
                    "fold": k,
                    "n_train": t.size,
                    "n_valid": v.size,
                    "train_first": t.min(),
                    "train_last": t.max(),
                    "valid_first": v.min(),
                    "valid_last": v.max(),
                }
                for k, (t, v) in enumerate(self._pairs)
            ]
        )

    def summary(self) -> str:
        """Scheme, number of folds and sizes as text."""
        tab = self.to_frame()
        head = f"Cross-validation folds: {self.scheme}, {len(self)} folds, n={self.n}"
        return head + "\n" + str(tab.to_string(index=False, max_rows=20))

    def __repr__(self) -> str:
        return f"CVFolds(scheme={self.scheme!r}, n={self.n}, folds={len(self)})"


def _count(name: str, value: Any, low: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < low
    ):
        raise MethodIncompatibility(
            f"cv_folds: {name} must be a whole number >= {low}, got {value!r}.",
            recovery_hint=f"Pass {name} as an integer.",
        )
    return int(value)


def _codes(name: str, values: Any, n: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise MethodIncompatibility(
            f"cv_folds: {name} must hold one value per row ({n}).",
            recovery_hint=f"Pass the {name} column of the same sample.",
        )
    codes, _ = pd.factorize(arr, sort=True)
    if (codes < 0).any():
        raise MethodIncompatibility(
            f"cv_folds: {name} has missing values.",
            recovery_hint="Drop those rows first.",
        )
    return np.asarray(codes, dtype=np.int64)


def _kfold(
    m: int, k: int, strata: Optional[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Fold id of ``m`` units, sizes within one, balanced within strata."""
    if k > m:
        raise DataInsufficient(
            f"cv_folds: {m} units cannot fill {k} folds.",
            recovery_hint="Lower n_folds, or use scheme='loo'.",
        )
    order = rng.permutation(m)
    if strata is not None:
        order = order[np.argsort(strata[order], kind="stable")]
    out = np.empty(m, dtype=np.int64)
    out[order] = np.arange(m) % k
    return out


def _windows(
    T: int, train: int, valid: int, gap: int, batch: int, rolling: bool
) -> List[Pair]:
    """Training and validation periods (positions on the time axis)."""
    if train + gap + valid > T:
        raise DataInsufficient(
            f"cv_folds: the first fold needs {train + gap + valid} periods "
            f"(training {train}, gap {gap}, validation {valid}); there are {T}.",
            recovery_hint="Shorten the training window or validation_size.",
        )
    out = []
    end = train
    while end + gap + valid <= T:
        start = end - train if rolling else 0
        out.append((np.arange(start, end), np.arange(end + gap, end + gap + valid)))
        end += batch
    return out


@accepts_aliases(seed="random_state")
def cv_folds(
    n: Optional[int] = None,
    scheme: Literal[
        "kfold",
        "loo",
        "montecarlo",
        "bootstrap",
        "resubstitution",
        "rolling_origin",
        "rolling_window",
    ] = "kfold",
    n_folds: Optional[int] = None,
    *,
    id: Any = None,
    time: Any = None,
    cluster: Any = None,
    strata: Any = None,
    validation_share: float = 0.2,
    first_window: Optional[int] = None,
    window_size: Optional[int] = None,
    validation_size: int = 1,
    gap: int = 0,
    batch: int = 1,
    random_state: int = 42,
) -> CVFolds:
    """Cross-validation folds for independent rows, clusters and time series.

    The schemes of R ``origami``: V-fold, leave-one-out, Monte Carlo and
    bootstrap resampling, and the rolling forecast origins, alone or crossed
    with V folds of units in a pooled panel. A fold is a pair of training and
    validation row positions, counted from 0.

    Parameters
    ----------
    n : int, optional
        Number of rows. May be left out when ``id``, ``time``, ``cluster`` or
        ``strata`` is given.
    scheme : {'kfold', 'loo', 'montecarlo', 'bootstrap', 'resubstitution', \
'rolling_origin', 'rolling_window'}, default 'kfold'
        ``'montecarlo'`` draws ``n_folds`` validation sets of share
        ``validation_share`` without replacement; ``'bootstrap'`` trains on
        ``n_folds`` resamples and validates on the rows left out;
        ``'resubstitution'`` trains and validates on all rows (one fold);
        ``'rolling_origin'`` trains on all periods up to the origin and
        ``'rolling_window'`` on the last ``window_size`` of them.
    n_folds : int, optional
        Number of folds; default 5 for ``'kfold'`` and 100 for the two
        resampling schemes. In the rolling schemes it needs ``id``: the units
        are split into ``n_folds`` groups, and a fold trains on the other
        units' earlier periods and validates on this group's later periods.
    id : array-like, optional
        Unit of every row, for the rolling schemes in a panel.
    time : array-like, optional
        Period of every row. Rolling schemes move over the sorted distinct
        periods, and all rows of a period move together. Default: the rows
        are in time order, one period each.
    cluster : array-like, optional
        Cluster of every row (not in the rolling schemes). Whole clusters are
        assigned, left out or resampled.
    strata : array-like, optional
        Balance the folds of ``'kfold'`` over these values. With ``cluster``
        the value must be constant in a cluster.
    validation_share : float, default 0.2
        Share of the rows (or clusters) in a Monte Carlo validation set.
    first_window : int, optional
        Training periods of the first rolling-origin fold.
    window_size : int, optional
        Training periods of every rolling-window fold.
    validation_size : int, default 1
        Validation periods of a rolling fold.
    gap : int, default 0
        Periods skipped between training and validation.
    batch : int, default 1
        Periods by which the origin moves from fold to fold.
    random_state : int, default 42
        Seed of the random schemes.

    Returns
    -------
    CVFolds
        A sequence of ``(training rows, validation rows)`` with
        ``fold_indices`` (schemes whose validation sets split the sample),
        ``split`` and ``get_n_splits`` (scikit-learn's splitter interface) and
        ``to_frame``.

    Examples
    --------
    >>> import statspai as sp
    >>> cv = sp.cv_folds(8, scheme="rolling_origin", first_window=4,
    ...                  validation_size=2)
    >>> [(t.tolist(), v.tolist()) for t, v in cv][0]
    ([0, 1, 2, 3], [4, 5])
    >>> len(cv)
    3
    >>> by_unit = sp.cv_folds(scheme="kfold", n_folds=2,
    ...                       cluster=[1, 1, 2, 2, 3, 3, 4, 4])
    >>> [v.size for _, v in by_unit]
    [4, 4]

    References
    ----------
    Coyle, J. R. & Hejazi, N. S. (2018). origami: A Generalized Framework for
    Cross-Validation in R. *Journal of Open Source Software*, 3(21), 512.
    [@coyle2018origami]
    """
    if scheme not in _SCHEMES:
        raise MethodIncompatibility(
            f"cv_folds: unknown scheme {scheme!r}.",
            recovery_hint="One of " + ", ".join(repr(s) for s in _SCHEMES) + ".",
        )
    given = {"id": id, "time": time, "cluster": cluster, "strata": strata}
    if n is None:
        lengths = {len(v) for v in given.values() if v is not None}
        if len(lengths) != 1:
            raise MethodIncompatibility(
                "cv_folds: the number of rows is unknown.",
                recovery_hint="Pass n, or id / time / cluster / strata columns "
                "of one length.",
            )
        n = lengths.pop()
    n = _count("n", n, 2)
    rolling = scheme.startswith("rolling")
    misplaced = (
        [k for k in ("cluster", "strata") if given[k] is not None]
        if rolling
        else [k for k in ("id", "time") if given[k] is not None]
    )
    if strata is not None and scheme != "kfold" and not rolling:
        misplaced.append("strata")
    if misplaced:
        raise MethodIncompatibility(
            f"cv_folds: {', '.join(misplaced)} is not used by scheme {scheme!r}.",
            recovery_hint="id and time belong to the rolling schemes, cluster to "
            "the others, strata to 'kfold'.",
        )
    rng = np.random.default_rng(random_state)
    pairs: List[Pair]
    if rolling:
        sizes = (validation_size, gap, batch)
        pairs = _rolling_pairs(
            n, scheme, n_folds, id, time, first_window, window_size, sizes, rng
        )
        return CVFolds(pairs, n, scheme)

    unit = np.arange(n) if cluster is None else _codes("cluster", cluster, n)
    m = int(unit.max()) + 1

    def rows(units: np.ndarray) -> np.ndarray:
        """Rows of the listed units; a unit listed twice gives its rows twice."""
        if cluster is None:
            return units
        return np.concatenate([np.flatnonzero(unit == g) for g in units])

    if scheme == "resubstitution":
        pairs = [(np.arange(n), np.arange(n))]
    elif scheme in ("kfold", "loo"):
        if scheme == "loo":
            fold = np.arange(m)
        else:
            by = None
            if strata is not None:
                s = _codes("strata", strata, n)
                by = np.zeros(m, dtype=np.int64)
                by[unit] = s
                if (by[unit] != s).any():
                    raise MethodIncompatibility(
                        "cv_folds: strata varies within a cluster.",
                        recovery_hint="Stratify on a cluster-level variable.",
                    )
            k = _count("n_folds", 5 if n_folds is None else n_folds, 2)
            fold = _kfold(m, k, by, rng)
        of_row = fold[unit]
        pairs = [
            (np.flatnonzero(of_row != k), np.flatnonzero(of_row == k))
            for k in range(int(fold.max()) + 1)
        ]
    else:
        reps = _count("n_folds", 100 if n_folds is None else n_folds, 1)
        pairs = []
        if scheme == "montecarlo":
            if not 0 < validation_share < 1:
                raise MethodIncompatibility(
                    "cv_folds: validation_share must be inside (0, 1).",
                    recovery_hint="0.2 leaves out a fifth of the sample.",
                )
            held = min(max(int(round(validation_share * m)), 1), m - 1)
            for _ in range(reps):
                perm = rng.permutation(m)
                pairs.append((rows(np.sort(perm[held:])), rows(np.sort(perm[:held]))))
        else:
            while len(pairs) < reps:
                drawn = rng.integers(0, m, size=m)
                left = np.setdiff1d(np.arange(m), drawn)
                if left.size:  # a resample holding every unit validates nothing
                    pairs.append((rows(drawn), rows(left)))
    return CVFolds(pairs, n, scheme)


def _rolling_pairs(
    n: int,
    scheme: str,
    n_folds: Optional[int],
    id: Any,
    time: Any,
    first_window: Optional[int],
    window_size: Optional[int],
    sizes: Tuple[int, int, int],
    rng: np.random.Generator,
) -> List[Pair]:
    """The rolling folds; ``sizes`` is (validation_size, gap, batch)."""
    moving = scheme == "rolling_window"
    name = "window_size" if moving else "first_window"
    length: Union[int, None] = window_size if moving else first_window
    other = "first_window" if moving else "window_size"
    if (first_window if moving else window_size) is not None:
        raise MethodIncompatibility(
            f"cv_folds: {other} is not used by scheme {scheme!r}.",
            recovery_hint=f"Pass {name}.",
        )
    if length is None:
        raise MethodIncompatibility(
            f"cv_folds: scheme {scheme!r} needs {name}.",
            recovery_hint=f"{name} is the number of training periods.",
        )
    if id is not None and time is None:
        raise MethodIncompatibility(
            "cv_folds: id needs time in the rolling schemes.",
            recovery_hint="Pass the period of every row.",
        )
    if n_folds is not None and id is None:
        raise MethodIncompatibility(
            f"cv_folds: n_folds in scheme {scheme!r} splits the units, and "
            "there is no id.",
            recovery_hint="Pass id and time, or leave n_folds out: the window "
            "settings give the number of folds.",
        )
    period = np.arange(n) if time is None else _codes("time", time, n)
    steps = _windows(
        int(period.max()) + 1,
        _count(name, length, 1),
        _count("validation_size", sizes[0], 1),
        _count("gap", sizes[1], 0),
        _count("batch", sizes[2], 1),
        moving,
    )
    if n_folds is None:
        return [
            (
                np.flatnonzero(np.isin(period, train)),
                np.flatnonzero(np.isin(period, valid)),
            )
            for train, valid in steps
        ]
    unit = _codes("id", id, n)
    k = _count("n_folds", n_folds, 2)
    fold = _kfold(int(unit.max()) + 1, k, None, rng)[unit]
    out = []
    for g in range(k):
        for train, valid in steps:
            out.append(
                (
                    np.flatnonzero((fold != g) & np.isin(period, train)),
                    np.flatnonzero((fold == g) & np.isin(period, valid)),
                )
            )
    return out
