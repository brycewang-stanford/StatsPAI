"""Diagnose a declared design by Monte Carlo simulation."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility, StatsPAIError
from .declare import ResearchDesign

__all__ = ["diagnose_design", "DesignDiagnosis"]

_WHO = "diagnose_design"
_KEYS = ["design", "inquiry", "estimator"]
_NEEDED = ["estimate", "estimand"]

Number = Tuple[float, float]  # a diagnosand and its Monte Carlo standard error


def _mean(v: np.ndarray) -> Number:
    n = len(v)
    if n == 0 or np.isnan(v).all():
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan


def _share(hit: np.ndarray) -> Number:
    n = len(hit)
    if n == 0:
        return np.nan, np.nan
    p = float(hit.mean())
    return p, float(np.sqrt(p * (1 - p) / n))


def _root(squares: np.ndarray, divisor: float) -> Number:
    """Root of a mean of squares, with the delta-method error."""
    n = len(squares)
    if n < 2:
        return np.nan, np.nan
    root = float(np.sqrt(squares.sum() / divisor))
    if root == 0:
        return 0.0, 0.0
    return root, float(squares.std(ddof=1) / np.sqrt(n) / (2 * root))


def _diagnosands(d: pd.DataFrame, alpha: float) -> Dict[str, Number]:
    """The standard diagnosands of one design, inquiry and estimator."""
    est, truth = d["estimate"].to_numpy(float), d["estimand"].to_numpy(float)
    n = len(d)
    out = {
        "mean_estimand": _mean(truth),
        "mean_estimate": _mean(est),
        "bias": _mean(est - truth),
        "sd_estimate": _root((est - est.mean()) ** 2, max(n - 1, 1)),
        "rmse": _root((est - truth) ** 2, n),
    }
    p = d["pvalue"].to_numpy(float)
    low, high = d["ci_lower"].to_numpy(float), d["ci_upper"].to_numpy(float)
    missing = (np.nan, np.nan)
    reject = p <= alpha
    out["power"] = missing if np.isnan(p).any() else _share(reject)
    covered = (low <= truth) & (truth <= high)
    bad = np.isnan(low).any() or np.isnan(high).any()
    out["coverage"] = missing if bad else _share(covered)
    out["mean_se"] = _mean(d["std_error"].to_numpy(float))
    wrong = (np.sign(est) != np.sign(truth))[reject]
    out["type_s_rate"] = _share(wrong) if (truth != 0).all() else missing
    return out


@dataclass(repr=False)
class DesignDiagnosis(ResultProtocolMixin):
    """Result of :func:`diagnose_design`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per design, inquiry and estimator. Every diagnosand has its
        Monte Carlo standard error in the column ``mcse_<name>``.
    simulations : pandas.DataFrame
        One row per simulation, inquiry and estimator.
    sims : int
        Simulations per design.
    warnings : dict
        Warnings raised inside the simulations and how often.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> def model(rng, n):
    ...     return pd.DataFrame({"Y": 0.5 + rng.normal(size=n)})
    >>> design = sp.declare_design(model, 0.5, lambda data: data["Y"].mean(), n=25)
    >>> res = sp.diagnose_design(design, sims=400, seed=1)
    >>> row = res.table.iloc[0]
    >>> bool(abs(row["sd_estimate"] - 0.2) < 3 * row["mcse_sd_estimate"])
    True
    """

    _citation_keys = ("blair2019declaring",)

    table: pd.DataFrame
    simulations: pd.DataFrame
    sims: int
    alpha: float
    diagnosands: List[str]
    warnings: Dict[str, int] = field(default_factory=dict)
    n_failed: int = 0

    def __repr__(self) -> str:
        return (
            f"DesignDiagnosis({self.table['design'].nunique()} designs, "
            f"{len(self.table)} rows, sims={self.sims})"
        )

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """Long form: one row per diagnosand, with its Monte Carlo error."""
        keys = [c for c in self.table.columns if c not in self._value_columns()]
        parts = []
        for name in self.diagnosands:
            part = self.table[keys].copy()
            part["diagnosand"] = name
            part["value"] = self.table[name]
            part["mcse"] = self.table[f"mcse_{name}"]
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    def _value_columns(self) -> List[str]:
        return self.diagnosands + [f"mcse_{d}" for d in self.diagnosands]

    def summary(self) -> str:
        """Diagnosands with their Monte Carlo errors in parentheses."""
        shown = self.table[_KEYS].copy()
        for name in self.diagnosands:
            error = self.table[f"mcse_{name}"]
            shown[name] = [
                (
                    "."
                    if np.isnan(v)
                    else f"{v:.3f}" + ("" if np.isnan(e) else f" ({e:.3f})")
                )
                for v, e in zip(self.table[name], error)
            ]
        lines = [
            "Design diagnosis",
            "================",
            f"{self.sims} simulations per design; Monte Carlo standard errors in "
            "parentheses",
            f"power: share of p-values at or below {self.alpha:g}",
            "",
            shown.to_string(index=False),
        ]
        if self.n_failed:
            lines.append(f"\n{self.n_failed} simulations failed and were left out.")
        return "\n".join(lines)

    def plot(self, x: str, y: str = "power", ax: Any = None) -> Any:
        """Plot a diagnosand against a design parameter, with 95% error bars.

        Parameters
        ----------
        x : str
            Parameter changed by :func:`redesign`, a column of ``.table``.
        y : str, default "power"
            Diagnosand.
        ax : matplotlib Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib Axes
        """
        import matplotlib.pyplot as plt

        if x not in self.table.columns or y not in self.diagnosands:
            raise MethodIncompatibility(
                f"{_WHO}: cannot plot {y!r} against {x!r}.",
                recovery_hint=f"x= is a design parameter, y= one of "
                f"{self.diagnosands}.",
            )
        ax = ax or plt.subplots()[1]
        for (inquiry, estimator), d in self.table.groupby(_KEYS[1:], sort=False):
            d = d.sort_values(x)
            ax.errorbar(
                d[x],
                d[y],
                yerr=1.96 * d[f"mcse_{y}"],
                marker="o",
                capsize=2,
                label=f"{estimator} ({inquiry})",
            )
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.legend(frameon=False)
        return ax


def diagnose_design(
    design: Union[ResearchDesign, Sequence[ResearchDesign], pd.DataFrame],
    *,
    sims: int = 500,
    alpha: float = 0.05,
    diagnosands: Optional[Mapping[str, Callable[[pd.DataFrame], float]]] = None,
    on_error: str = "raise",
    seed: Optional[int] = None,
) -> DesignDiagnosis:
    """Simulate a declared design and summarise how it performs.

    Every simulation draws a population, computes the inquiry, collects data
    and estimates. The estimates are then compared with the estimands
    [@blair2019declaring].

    Parameters
    ----------
    design : ResearchDesign, list of ResearchDesign, or DataFrame
        One design from :func:`declare_design`, several (from
        :func:`redesign`), or simulations made elsewhere: a frame with
        ``estimate`` and ``estimand`` and, if known, ``std_error``, ``pvalue``,
        ``ci_lower``, ``ci_upper``, ``design``, ``inquiry`` and ``estimator``.
    sims : int, default 500
        Simulations per design.
    alpha : float, default 0.05
        Significance level of ``power`` and ``type_s_rate``.
    diagnosands : dict, optional
        Further diagnosands by name, each a function of the simulations of one
        design, inquiry and estimator. Their Monte Carlo errors come from 200
        bootstrap resamples of the simulations.
    on_error : {"raise", "skip"}, default "raise"
        What to do when an estimator fails in a simulation. ``"skip"`` leaves
        the simulation out, counts it in ``.n_failed`` and warns.
    seed : int, optional
        Random seed. Simulation ``s`` uses the same random stream in all
        designs, which makes comparisons between them more precise.

    Returns
    -------
    DesignDiagnosis
        ``.table`` has for every design, inquiry and estimator:
        ``mean_estimand``, ``mean_estimate``, ``bias``, ``sd_estimate``,
        ``rmse``, ``power`` (share of p-values at or below ``alpha``),
        ``coverage`` (share of intervals that contain the estimand),
        ``mean_se`` and ``type_s_rate`` (share of significant estimates with
        the wrong sign; missing when the estimand can be zero), each with a
        Monte Carlo standard error ``mcse_<name>``.

    Warns
    -----
    UserWarning
        Warnings inside the simulations are collected and reported once, and
        simulations that failed are counted.

    Notes
    -----
    The first seven diagnosands are the default ones of R
    ``DeclareDesign::diagnose_design``, computed by the same formulas. R
    bootstraps their standard errors; here they are in closed form: ``s /
    sqrt(S)`` for means, ``sqrt(p (1 - p) / S)`` for shares, and the delta
    method for ``rmse`` and ``sd_estimate``. A share of exactly 0 or 1 thus has
    error 0, which does not mean that it is known.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> def model(rng, n, tau):
    ...     u = rng.normal(size=n)
    ...     return pd.DataFrame({"Y0": u, "Y1": u + tau})
    >>> design = sp.declare_design(model, "Y1 - Y0", "Y ~ Z",
    ...                            assignment={"prob": [0.5, 0.5]},
    ...                            measurement={"Y": ("Y0", "Y1")}, n=40, tau=0.5)
    >>> res = sp.diagnose_design(sp.redesign(design, n=[40, 160]), sims=40, seed=1)
    >>> res.table[["n", "power"]]
         n  power
    0   40   0.25
    1  160   0.85

    References
    ----------
    [@blair2019declaring]
    """
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"{_WHO}: alpha must lie strictly between 0 and 1.",
            recovery_hint="Use alpha=0.05.",
        )
    if on_error not in ("raise", "skip"):
        raise MethodIncompatibility(
            f"{_WHO}: on_error must be 'raise' or 'skip'; got {on_error!r}.",
            recovery_hint="Use 'skip' to leave failed simulations out.",
        )
    notes: Counter = Counter()
    failed = 0
    settings: Dict[str, Dict[str, Any]] = {}
    if isinstance(design, pd.DataFrame):
        data = _read_simulations(design)
        sims = int(data.groupby(_KEYS).size().max())
    else:
        designs = [design] if isinstance(design, ResearchDesign) else list(design)
        if not designs or not all(isinstance(d, ResearchDesign) for d in designs):
            raise MethodIncompatibility(
                f"{_WHO}: expected designs from sp.declare_design or a frame of "
                "simulations.",
                recovery_hint="Pass sp.declare_design(...) or sp.redesign(...).",
            )
        if int(sims) != sims or sims < 2:
            raise MethodIncompatibility(
                f"{_WHO}: sims must be a whole number of at least 2.",
                recovery_hint="Use sims=500 or more; 500 gives power to within "
                "about 0.02.",
            )
        labels = _unique_labels([d.label for d in designs])
        settings = {name: d.parameters for name, d in zip(labels, designs)}
        streams = np.random.SeedSequence(seed).spawn(int(sims))
        parts = []
        for name, one in zip(labels, designs):
            part, lost = _simulate(one, streams, on_error, notes)
            part.insert(0, "design", name)
            parts.append(part)
            failed += lost
        data = pd.concat(parts, ignore_index=True)
    table, names = _summarise(data, alpha, dict(diagnosands or {}), seed)
    varied = _varied(settings)
    for k, column in enumerate(varied):
        values = [settings[d][column] for d in table["design"]]
        table.insert(1 + k, column, values)
    if notes:
        worst = notes.most_common(1)[0]
        warnings.warn(
            f"{_WHO}: the simulations raised {sum(notes.values())} warnings "
            f"({len(notes)} different, in .warnings); most often ({worst[1]} times) "
            f"{worst[0]}",
            UserWarning,
            stacklevel=2,
        )
    if failed:
        warnings.warn(
            f"{_WHO}: {failed} simulations failed and were left out; the "
            "diagnosands describe the design given that the estimator works.",
            UserWarning,
            stacklevel=2,
        )
    return DesignDiagnosis(
        table=table,
        simulations=data,
        sims=int(sims),
        alpha=alpha,
        diagnosands=names,
        warnings=dict(notes),
        n_failed=failed,
    )


def _unique_labels(labels: List[str]) -> List[str]:
    seen: Counter = Counter(labels)
    count: Counter = Counter()
    out = []
    for name in labels:
        count[name] += 1
        out.append(name if seen[name] == 1 else f"{name}_{count[name]}")
    return out


def _varied(settings: Dict[str, Dict[str, Any]]) -> List[str]:
    """Parameters that differ between the designs and are plain values."""
    frames = list(settings.values())
    if len(frames) < 2:
        return []
    names = [n for n in frames[0] if all(n in f for f in frames)]
    reserved = set(_KEYS)
    return [
        n
        for n in names
        if n not in reserved
        and all(np.isscalar(f[n]) for f in frames)
        and len({f[n] for f in frames}) > 1
    ]


def _simulate(
    design: ResearchDesign,
    streams: List[np.random.SeedSequence],
    on_error: str,
    notes: Counter,
) -> Tuple[pd.DataFrame, int]:
    rows: List[Dict[str, Any]] = []
    failed = 0
    last: Optional[Exception] = None
    for s, stream in enumerate(streams):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                one = design._records(stream)
            except (StatsPAIError, ValueError, ArithmeticError) as exc:
                if on_error == "raise":
                    raise
                failed, last = failed + 1, exc
                one = []
        notes.update(str(w.message) for w in caught)
        rows.extend({"sim": s + 1, **row} for row in one)
    if not rows:
        raise DataInsufficient(
            f"{_WHO}: the design {design.label!r} failed in every simulation; the "
            f"last error was {last}",
            recovery_hint="Run design.run(seed=1) and fix the step that fails.",
        )
    return pd.DataFrame(rows), failed


def _read_simulations(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _NEEDED if c not in frame.columns]
    if missing or not len(frame):
        raise MethodIncompatibility(
            f"{_WHO}: a frame of simulations needs the columns {_NEEDED}; missing "
            f"{missing}.",
            recovery_hint="Use one row per simulation and estimator.",
        )
    data = frame.copy()
    for name in _KEYS:
        if name not in data:
            data[name] = name
    for name in ("std_error", "ci_lower", "ci_upper", "pvalue"):
        if name not in data:
            data[name] = np.nan
    return data


def _summarise(
    data: pd.DataFrame,
    alpha: float,
    extra: Dict[str, Callable[[pd.DataFrame], float]],
    seed: Optional[int],
) -> Tuple[pd.DataFrame, List[str]]:
    rows = []
    names: List[str] = []
    for key, d in data.groupby(_KEYS, sort=False):
        found = _diagnosands(d, alpha)
        clash = set(extra) & set(found)
        if clash:
            raise MethodIncompatibility(
                f"{_WHO}: diagnosands= repeats the names {sorted(clash)}.",
                recovery_hint="Choose other names for your own diagnosands.",
            )
        rng = np.random.default_rng(seed)
        for name, rule in extra.items():
            draws = [
                float(rule(d.iloc[rng.integers(0, len(d), len(d))])) for _ in range(200)
            ]
            found[name] = (float(rule(d)), float(np.std(draws, ddof=1)))
        names = list(found)
        row: Dict[str, Any] = dict(zip(_KEYS, key), n_sims=len(d))
        for name, (value, error) in found.items():
            row[name], row[f"mcse_{name}"] = value, error
        rows.append(row)
    return pd.DataFrame(rows), names
