"""``sp.match_analyses``: are two analyses the same function of the data?"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Union,
)

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility, StatsPAIWarning
from ._calls import Triple, from_text, headline

Analysis = Union[str, Callable[[pd.DataFrame], Any]]


@dataclass
class AnalysisMatches:
    """Result of :func:`match_analyses`.

    Attributes
    ----------
    table : DataFrame
        One row per analysis: ``group`` (1 is the largest; missing when
        the analysis was not computed on every data set), ``group_size``,
        ``estimate``, ``se`` and ``p_value`` on the full data,
        ``status`` (``"computed"``, ``"failed"``, ``"not_reproducible"``)
        and ``error``. With a reference also ``matches_reference`` and
        ``same_inference`` (standard error and p-value agree too).
    estimates : DataFrame
        The estimates behind the comparison, analyses by data sets.
    n_analyses, n_groups : int
        Analyses passed, and distinct analyses among those computed.
    separation : float
        Smallest relative gap between two different groups. Far above
        ``tol`` means the grouping does not hinge on the tolerance.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.0, 4.0, 2.0, 8.0, 5.0, 7.0]})
    >>> m = sp.match_analyses(
    ...     {"mean": lambda d: d["y"].mean(),
    ...      "by hand": lambda d: d["y"].sum() / len(d),
    ...      "median": lambda d: d["y"].median()},
    ...     df, reference="mean",
    ... )
    >>> m.recognition({"by hand": False, "median": False})["recognized"].tolist()
    [0]
    """

    table: pd.DataFrame
    estimates: pd.DataFrame
    n_analyses: int
    n_groups: int
    separation: float
    reference: Optional[str]
    up_to: str
    tol: float
    n_subsets: int
    subset_size: int
    seed: int

    @property
    def matches(self) -> pd.Series:
        """Boolean per analysis: same as the reference. Missing when the
        analysis was not computed."""
        if self.reference is None:
            raise MethodIncompatibility(
                "no reference analysis was named",
                recovery_hint="Call sp.match_analyses(..., reference='<name>').",
            )
        return self.table["matches_reference"]

    def recognition(self, labels: Any, strata: Optional[Any] = None) -> pd.DataFrame:
        """Score another judge's match labels against the computed ones.

        Parameters
        ----------
        labels : mapping or Series of bool
            The judge's verdict per analysis name: same as the reference.
            Analyses without a label are left out.
        strata : mapping or Series, optional
            A group per analysis, for example ``"tail"`` and ``"body"``.

        Returns
        -------
        DataFrame
            One row per stratum and one for ``all``: ``n``, ``matches``
            (computed), ``recognized`` and ``recognition_rate`` of those,
            ``false_matches`` and ``false_match_rate`` among the rest.
        """
        truth = self.matches.drop(index=self.reference)
        said = pd.Series(labels, dtype="boolean").reindex(truth.index)
        frame = pd.DataFrame({"truth": truth, "said": said}).dropna()
        if frame.empty:
            raise DataInsufficient(
                "no computed analysis has a label",
                recovery_hint="Key labels by the analysis names in .table.",
            )
        parts = [("all", frame)]
        if strata is not None:
            by = pd.Series(strata).reindex(frame.index)
            parts = [(str(k), g) for k, g in frame.groupby(by)] + parts
        rows = []
        for name, g in parts:
            same, yes = g["truth"].astype(bool), g["said"].astype(bool)
            hit, false = int((same & yes).sum()), int((~same & yes).sum())
            rows.append(
                {
                    "stratum": name,
                    "n": len(g),
                    "matches": int(same.sum()),
                    "recognized": hit,
                    "recognition_rate": hit / same.sum() if same.any() else np.nan,
                    "false_matches": false,
                    "false_match_rate": (
                        false / (~same).sum() if (~same).any() else np.nan
                    ),
                }
            )
        return pd.DataFrame(rows).set_index("stratum")

    def summary(self) -> str:
        status = self.table["status"].value_counts()
        lines = [
            "Analyses matched by computation",
            f"  analyses           {self.n_analyses}"
            f"  (computed {int(status.get('computed', 0))},"
            f" failed {int(status.get('failed', 0))},"
            f" not reproducible {int(status.get('not_reproducible', 0))})",
            f"  distinct analyses  {self.n_groups}",
            f"  data sets          full data and {self.n_subsets} random subsets"
            f" of {self.subset_size} rows",
            f"  equal means        within {self.tol:g} relative, up to {self.up_to}",
        ]
        if np.isfinite(self.separation):
            lines.append(f"  closest two groups {self.separation:.2g} apart (relative)")
        if self.reference is not None:
            others = self.table.drop(index=self.reference)
            same = others["matches_reference"].fillna(False).astype(bool)
            inference = others["same_inference"].fillna(False).astype(bool)
            lines.append(
                f"  same as {self.reference!r}: {int(same.sum())} of {len(others)}"
                f"  (standard error and p-value too: {int(inference.sum())})"
            )
        sizes = (
            self.table.dropna(subset=["group"])
            .groupby("group")
            .agg(size=("group_size", "first"), estimate=("estimate", "first"))
        )
        lines.append("  largest groups")
        for group, row in sizes.head(5).iterrows():
            lines.append(
                f"    {group}: {int(row['size'])} analyses,"
                f" estimate {row['estimate']:.6g}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        table = self.table.reset_index()
        records = table.astype(object).where(table.notna(), None).to_dict("records")
        return {
            "n_analyses": self.n_analyses,
            "n_groups": self.n_groups,
            "separation": self.separation if np.isfinite(self.separation) else None,
            "reference": self.reference,
            "up_to": self.up_to,
            "tol": self.tol,
            "n_subsets": self.n_subsets,
            "subset_size": self.subset_size,
            "seed": self.seed,
            "table": records,
        }

    def __repr__(self) -> str:
        return self.summary()


def _named(analyses: Any) -> Dict[str, Analysis]:
    if isinstance(analyses, Mapping):
        out = {str(k): v for k, v in analyses.items()}
    elif isinstance(analyses, (list, tuple)):
        out = {str(i): v for i, v in enumerate(analyses)}
    else:
        raise MethodIncompatibility(
            "analyses must be a mapping of names to analyses, or a list",
            recovery_hint="Pass {'A': first_analysis, 'B': second_analysis}.",
        )
    if len(out) < 2 or len(out) != len(analyses):
        raise MethodIncompatibility(
            "need at least two analyses with distinct names",
            recovery_hint="Pass {'A': first_analysis, 'B': second_analysis}.",
        )
    return out


def _runner(name: str, analysis: Any) -> Callable[[pd.DataFrame], Any]:
    if isinstance(analysis, str):
        return from_text(name, analysis)
    if not callable(analysis) or inspect.isclass(analysis):
        raise MethodIncompatibility(
            f"analysis {name!r} is a {type(analysis).__name__}, not a function "
            "of the data or a call written as text",
            recovery_hint=(
                "Pass lambda d: sp.feols('y ~ x', data=d), or the text "
                "\"sp.feols('y ~ x', data=df)\"."
            ),
        )
    return analysis  # type: ignore[no-any-return]


def _data_sets(
    data: pd.DataFrame, n_subsets: int, size: int, cluster: Optional[str], seed: int
) -> List[pd.DataFrame]:
    """The full table and the subsets, rows in their original order."""
    rng = np.random.default_rng(seed)
    out = [data.reset_index(drop=True)]
    if cluster is None:
        for _ in range(n_subsets):
            rows = np.sort(rng.choice(len(data), size, replace=False))
            out.append(data.iloc[rows].reset_index(drop=True))
        return out
    codes, units = pd.factorize(data[cluster])
    n_units = max(2, int(round(len(units) * size / len(data))))
    for _ in range(n_subsets):
        keep = rng.choice(len(units), min(n_units, len(units)), replace=False)
        out.append(data.loc[np.isin(codes, keep)].reset_index(drop=True))
    return out


def _run_one(
    run: Callable[[pd.DataFrame], Any], sets: List[pd.DataFrame], term: Optional[str]
) -> Any:
    """Rows of (estimate, se, p) per data set, a status and an error text."""
    rows: List[Triple] = []
    for i, table in enumerate(sets):
        where = "full data" if i == 0 else f"subset {i}"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows.append(headline(run(table.copy()), term))
        except Exception as exc:  # noqa: BLE001  (reported in .table["error"])
            text = getattr(exc, "message", None) or str(exc)
            return rows, "failed", f"{where}: {type(exc).__name__}: {text}"[:300]
    return rows, "computed", ""


def _canonical(values: np.ndarray, up_to: str) -> np.ndarray:
    """Rows divided by what does not count as a difference."""
    size = np.abs(values).max(axis=1, keepdims=True)
    out: np.ndarray = np.asarray(values / np.where(size > 0, size, 1.0))
    if up_to != "nothing":
        # Sign of the first entry that is not rounding noise.
        lead = np.argmax(np.abs(out) > 1e-6, axis=1)
        sign = np.sign(out[np.arange(len(out)), lead])
        out = out * np.where(sign == 0, 1.0, sign)[:, None]
    return out


def _groups(values: np.ndarray, up_to: str, tol: float) -> Any:
    """Group label per row (0-based, first seen first) and the separation."""
    shape = _canonical(values, up_to)
    size = np.abs(values).max(axis=1)

    def gap(i: int, leaders: List[int]) -> np.ndarray:
        d: np.ndarray = np.asarray(np.abs(shape[leaders] - shape[i]).max(axis=1))
        if up_to != "scale":
            top = np.maximum(size[leaders], size[i])
            d = np.maximum(
                d, np.abs(size[leaders] - size[i]) / np.where(top > 0, top, 1.0)
            )
        else:
            # A zero analysis is not a rescaling of a nonzero one.
            d = np.where((size[leaders] > 0) != (size[i] > 0), np.inf, d)
        return np.asarray(d)

    leaders: List[int] = []
    label = np.empty(len(values), dtype=int)
    separation = np.inf
    for i in range(len(values)):
        if leaders:
            d = gap(i, leaders)
            best = int(np.argmin(d))
            if d[best] <= tol:
                label[i] = best
                continue
            separation = min(separation, float(d[best]))
        label[i] = len(leaders)
        leaders.append(i)
    return label, separation


def match_analyses(
    analyses: Any,
    data: pd.DataFrame,
    *,
    reference: Optional[str] = None,
    term: Union[None, str, Mapping[str, str]] = None,
    n_subsets: int = 5,
    subset_frac: float = 0.6,
    cluster: Optional[str] = None,
    up_to: Literal["nothing", "sign", "scale"] = "sign",
    tol: float = 1e-8,
    seed: int = 0,
) -> AnalysisMatches:
    """Decide by computation which analyses are the same.

    Two descriptions of an analysis can use different words for one
    computation, and one set of words can cover two computations. This
    function ignores descriptions. It runs every analysis on the full
    data and on random subsets, and puts two analyses in the same group
    when their estimates agree on all of them.

    Parameters
    ----------
    analyses : mapping or list
        The analyses, by name. Each is a function that takes the table
        and returns the estimate, or a call written as text such as
        ``"sp.feols('y ~ x', data=df)"`` (parsed, not evaluated; literal
        arguments only). A function may return a number, a tuple
        ``(estimate, se, p_value)``, a dict with key ``"estimate"``, or a
        StatsPAI result.
    data : DataFrame
        The table the analyses are run on.
    reference : str, optional
        Name of one analysis to compare the others with, for example the
        original one when the rest are replays of it.
    term : str or mapping, optional
        Coefficient to compare when a result has several, for all
        analyses or by analysis name.
    n_subsets : int, default 5
        Random subsets besides the full data. Estimates that agree on
        the full data only can be a coincidence.
    subset_frac : float, default 0.6
        Share of rows in a subset, drawn without replacement.
    cluster : str, optional
        Column whose units are kept whole, such as the unit of a panel.
        The share then applies to units.
    up_to : {'nothing', 'sign', 'scale'}, default 'sign'
        Differences that do not count. ``'sign'`` ignores the direction
        of a contrast. ``'scale'`` also ignores a constant factor, such
        as dollars against thousands of dollars.
    tol : float, default 1e-8
        Largest relative difference between two equal estimates. Raise
        it for estimators that stop at a looser tolerance.
    seed : int, default 0
        Seed for the subsets.

    Returns
    -------
    AnalysisMatches
        ``.table``, ``.estimates``, ``.n_groups``, ``.matches`` (against
        the reference), ``.recognition(labels)`` to score another judge,
        ``.summary()`` and ``.to_dict()``.

    Raises
    ------
    MethodIncompatibility
        The analyses, the reference or an option is not usable.
    DataInsufficient
        Too few rows for subsets, or no analysis could be computed.

    Warns
    -----
    StatsPAIWarning
        Some analyses failed, or gave another estimate when run again on
        the full data. Neither kind is matched to anything.

    Notes
    -----
    * Agreement on a few data sets is strong evidence that two analyses
      are the same function of *this* sample and its subsets. It is not a
      proof, and says nothing about other samples: two sample rules that
      select the same rows here can differ elsewhere.
    * Only estimates are compared. Two analyses in one group can use
      different standard errors; ``same_inference`` shows that. They can
      also rest on different assumptions, which numbers cannot show.
    * An analysis that uses random numbers must fix its own seed.
    * Passed functions are run as they are, in this process and without
      a sandbox. Do not pass code you would not run yourself.

    References
    ----------
    The replay design that needs this comparison is in
    [@gunsilius2026inference].

    Examples
    --------
    Two sample rules in different words select the same rows here, since
    refusals are the rows without an outcome:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"t": np.repeat([0, 1], 60), "x": rng.normal(size=120)})
    >>> df["y"] = df["t"] + df["x"] + rng.normal(size=120)
    >>> df["status"] = np.where(df.index % 10 == 0, "refused", "interviewed")
    >>> df.loc[df["status"] == "refused", "y"] = np.nan
    >>> m = sp.match_analyses(
    ...     {
    ...         "interviewed": lambda d: sp.regress(
    ...             "y ~ t + x", data=d[d["status"] == "interviewed"]
    ...         ),
    ...         "complete cases": "sp.regress('y ~ t + x', data=df)",
    ...         "no control": "sp.regress('y ~ t', data=df)",
    ...     },
    ...     df,
    ...     reference="interviewed",
    ...     term="t",
    ... )
    >>> m.n_groups
    2
    >>> m.matches.tolist()
    [True, True, False]
    """
    named = _named(analyses)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "data must be a DataFrame",
            recovery_hint="Pass the table the analyses take.",
        )
    if reference is not None and str(reference) not in named:
        raise MethodIncompatibility(
            f"reference {reference!r} is not one of the analyses",
            recovery_hint="Pass one of the names in analyses.",
            diagnostics={"analyses": list(named)[:50]},
        )
    if up_to not in ("nothing", "sign", "scale"):
        raise MethodIncompatibility(
            f"up_to={up_to!r} is not supported",
            recovery_hint="Use 'nothing', 'sign' or 'scale'.",
        )
    if not (isinstance(n_subsets, (int, np.integer)) and n_subsets >= 1):
        raise MethodIncompatibility(
            "n_subsets must be a positive integer",
            recovery_hint="Agreement on the full data alone can be a coincidence.",
        )
    if up_to == "scale" and n_subsets < 2:
        raise MethodIncompatibility(
            "up_to='scale' needs n_subsets >= 2",
            recovery_hint="Any two numbers are proportional. Use more subsets.",
        )
    if not 0 < subset_frac < 1:
        raise MethodIncompatibility(
            "subset_frac must lie strictly between 0 and 1",
            recovery_hint="Use a share such as 0.6.",
        )
    if not 0 < tol < 0.01:
        raise MethodIncompatibility(
            "tol must lie between 0 and 0.01",
            recovery_hint="It is a relative difference, for example 1e-8.",
        )
    if cluster is not None and cluster not in data.columns:
        raise MethodIncompatibility(
            f"cluster column {cluster!r} is not in data",
            recovery_hint="Pass a column of data, or None to draw rows.",
        )
    size = int(round(subset_frac * len(data)))
    if size < 2 or size >= len(data):
        raise DataInsufficient(
            f"data has {len(data)} rows, too few to draw subsets of {subset_frac:g}",
            recovery_hint="Use more rows or another subset_frac.",
        )

    runners = {k: _runner(k, v) for k, v in named.items()}
    terms = term if isinstance(term, Mapping) else {k: term for k in named}
    sets = _data_sets(data, int(n_subsets), size, cluster, seed)
    names = list(named)
    numbers = np.full((len(names), len(sets), 3), np.nan)
    status, errors = [], []
    for i, name in enumerate(names):
        rows, state, error = _run_one(runners[name], sets, terms.get(name))
        if rows:
            numbers[i, : len(rows)] = np.asarray(rows, dtype=float)
        if state == "computed":
            again, second, _ = _run_one(runners[name], sets[:1], terms.get(name))
            first = rows[0][0]
            if second != "computed" or abs(again[0][0] - first) > tol * abs(first):
                state = "not_reproducible"
                error = "a second run on the full data gave another estimate"
        status.append(state)
        errors.append(error)

    ok = np.array([s == "computed" for s in status])
    if not ok.any():
        raise DataInsufficient(
            "no analysis could be computed on every data set",
            recovery_hint="See diagnostics['errors'] for the first errors.",
            diagnostics={"errors": dict(zip(names[:10], errors[:10]))},
        )
    if not ok.all():
        warnings.warn(
            f"{int((~ok).sum())} of {len(names)} analyses were not compared "
            "(failed or not reproducible); see .table['error']",
            StatsPAIWarning,
            stacklevel=2,
        )

    label, separation = _groups(numbers[ok, :, 0], up_to, tol)
    counts = np.bincount(label)
    rank = np.empty(len(counts), dtype=int)
    rank[np.argsort(-counts, kind="stable")] = np.arange(1, len(counts) + 1)
    group = pd.array([pd.NA] * len(names), dtype="Int64")
    group_size = pd.array([pd.NA] * len(names), dtype="Int64")
    group[ok], group_size[ok] = rank[label], counts[label]
    table = pd.DataFrame(
        {
            "group": group,
            "group_size": group_size,
            "estimate": numbers[:, 0, 0],
            "se": numbers[:, 0, 1],
            "p_value": numbers[:, 0, 2],
            "status": status,
            "error": errors,
        },
        index=pd.Index(names, name="analysis"),
    )
    if reference is not None:
        reference = str(reference)
        at = names.index(reference)
        if not ok[at]:
            raise DataInsufficient(
                f"the reference {reference!r} could not be compared: {errors[at]}",
                recovery_hint="The reference must run on every data set.",
                diagnostics={"status": status[at], "error": errors[at]},
            )
        same = table["group"] == table["group"].iloc[at]
        table["matches_reference"] = same.astype("boolean")
        inference = np.zeros(len(names), dtype=bool)
        base = np.abs(numbers[at, :, 1:])
        with np.errstate(invalid="ignore"):
            close = np.abs(np.abs(numbers[:, :, 1:]) - base) <= 10 * tol * base
        # The p-value is compared on its own; under up_to='scale' the
        # standard error changes with the units and is left out.
        use = close[:, :, 1:] if up_to == "scale" else close
        inference[ok] = use[ok].all(axis=(1, 2))
        table["same_inference"] = (
            pd.Series(inference, index=table.index).astype("boolean") & same
        )
    columns = ["full"] + [f"subset_{i}" for i in range(1, len(sets))]
    return AnalysisMatches(
        table=table,
        estimates=pd.DataFrame(numbers[:, :, 0], index=table.index, columns=columns),
        n_analyses=len(names),
        n_groups=len(counts),
        separation=float(separation),
        reference=reference,
        up_to=up_to,
        tol=float(tol),
        n_subsets=int(n_subsets),
        subset_size=size,
        seed=int(seed),
    )


__all__: Sequence[str] = ["match_analyses", "AnalysisMatches"]
