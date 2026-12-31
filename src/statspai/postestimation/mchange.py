"""Marginal and discrete changes of a model's prediction (``mchange``).

``sp.mchange`` tabulates, for every regressor of a fitted model, how the
prediction changes when the regressor moves by one unit, by one standard
deviation, from 0 to 1, over its range, or marginally. It is the
counterpart of ``mchange`` in Long and Freese's SPost for Stata and uses
its rules:

* changes are averaged over the estimation sample (weighted when the fit
  was), each row starting from its own value of the regressor, or taken at
  the means of the regressors;
* ``+1`` and ``+SD`` start at the observed value; with ``centered=True``
  they run from half the amount below it to half above;
* a factor is compared level by level, and a 0/1 regressor changes from 0
  to 1;
* standard errors are delta-method, with the covariance between the two
  predictions included.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats as stats_dist
from ..exceptions import MethodIncompatibility
from ._table_exports import TableExports, with_interval

__all__ = ["mchange", "MChangeResult"]

_AMOUNTS = ("one", "sd", "marginal", "binary", "range")
_DEFAULT = ("one", "sd", "marginal")
_COLUMNS = [
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
]


class MChangeResult(TableExports):
    """Result of :func:`mchange`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per regressor, change and outcome: ``term``, ``change``,
        ``outcome`` (models or statistics with several), ``estimate``,
        ``std_error``, ``statistic``, ``p_value``, ``conf_low``,
        ``conf_high``, and the average predictions ``start`` and ``end``
        between which a discrete change is measured.
    base : pd.Series
        Average prediction (or prediction at the means), by outcome.
    expression : str
        The prediction whose changes are reported.
    nobs : int
        Rows of the estimation sample.
    df : float
        Degrees of freedom of the tests (infinite: normal distribution).

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=400)})
    >>> d["y"] = rng.poisson(np.exp(0.2 + 0.5 * d.x))
    >>> out = sp.mchange(sp.poisson("y ~ x", data=d))
    >>> out.table["change"].tolist()
    ['+1', '+SD', 'Marginal']
    """

    method = "Changes in the prediction (mchange)"
    _citation_keys = ("long2014regression",)

    def _tables(self) -> Dict[str, pd.DataFrame]:
        return {
            "changes": self.table,
            "base": self.base.rename("average").reset_index(),
        }

    def __init__(
        self,
        table: pd.DataFrame,
        base: pd.Series,
        expression: str,
        nobs: int,
        df: float = float("inf"),
    ) -> None:
        self.table = table
        self.base = base
        self.expression = expression
        self.nobs = nobs
        self.df = df

    def _index(self) -> pd.MultiIndex:
        keys = [c for c in ("term", "change", "outcome") if c in self.table]
        return pd.MultiIndex.from_frame(self.table[keys])

    @property
    def params(self) -> pd.Series:
        """The changes, indexed by regressor, change and outcome."""
        return pd.Series(self.table["estimate"].to_numpy(), index=self._index())

    @property
    def std_errors(self) -> pd.Series:
        """Delta-method standard errors, indexed like :attr:`params`."""
        return pd.Series(self.table["std_error"].to_numpy(), index=self._index())

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The table as a plain DataFrame.

        ``conf_level`` adds (or resets) ``conf_low`` and ``conf_high``.
        """
        return with_interval(self.table, "estimate", conf_level, self.df)

    def summary(self) -> str:
        lines = [
            f"Changes in {self.expression} | Number of obs = {self.nobs}",
            "",
        ]
        if "outcome" in self.table:
            for stat in ("estimate", "p_value"):
                wide = self.table.pivot_table(
                    index=["term", "change"],
                    columns="outcome",
                    values=stat,
                    sort=False,
                )
                lines += [stat, wide.to_string(float_format=lambda v: f"{v:.3f}"), ""]
        else:
            cols = ["term", "change"] + _COLUMNS
            lines += [
                self.table[cols].to_string(
                    index=False, float_format=lambda v: f"{v:.3f}"
                ),
                "",
            ]
        lines.append("Average prediction")
        lines.append(
            "  ".join(
                f"{v:.3f}" if k == "" else f"{k}: {v:.3f}" for k, v in self.base.items()
            )
        )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        return str(self.table.to_html(index=False))


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(
        v, (bool, np.bool_)
    )


def _parse_amount(amount: Any) -> List[Any]:
    if amount is None:
        return list(_DEFAULT)
    if isinstance(amount, str) and amount == "all":
        return ["binary", "one", "sd", "range", "marginal"]
    items = [amount] if isinstance(amount, str) or _is_number(amount) else list(amount)
    for a in items:
        if _is_number(a):
            if not np.isfinite(a) or a == 0:
                raise MethodIncompatibility(
                    f"mchange: a change of {a!r} is not a change.",
                    recovery_hint="Pass a finite non-zero number, e.g. amount=5.",
                )
        elif a not in _AMOUNTS:
            raise MethodIncompatibility(
                f"mchange: amount={a!r} is not known; use {list(_AMOUNTS)}, "
                "'all', or a number.",
                recovery_hint="amount=['one', 'sd', 'marginal'] is the default.",
            )
    if not items:
        raise MethodIncompatibility(
            "mchange: amount= is empty.", recovery_hint="Drop amount= for the default."
        )
    return items


def _numeric_changes(
    x: pd.Series,
    sample: np.ndarray,
    weights: Optional[np.ndarray],
    amounts: Sequence[Any],
    centered: bool,
    trim: float,
) -> List[Tuple[str, Any, Any]]:
    """``(label, low, high)`` of each requested change of a numeric column."""
    from ._listcoef_equations import weighted_sd

    out: List[Tuple[str, Any, Any]] = []
    for a in amounts:
        if a == "marginal":
            out.append(("Marginal", None, None))
        elif a == "binary":
            out.append(("0 to 1", 0.0, 1.0))
        elif a == "range":
            if trim:
                # Stata's centile: order statistics interpolated at (n + 1) q
                q = trim / 100.0
                lo, hi = np.quantile(sample, [q, 1.0 - q], method="weibull")
                label = f"{trim:g}% to {100 - trim:g}%"
                out.append((label, float(lo), float(hi)))
            else:
                out.append(("Range", float(sample.min()), float(sample.max())))
        else:
            if a == "one":
                step, label = 1.0, "+1"
            elif a == "sd":
                step, label = float(weighted_sd(sample, weights)), "+SD"
            else:
                step, label = float(a), f"{float(a):+g}"
            if centered:
                out.append((f"{label} centered", x - 0.5 * step, x + 0.5 * step))
            else:
                out.append((label, x, x + step))
    return out


def _changes(
    engine: Any, var: str, amounts: Sequence[Any], centered: bool, trim: float
) -> List[Tuple[str, Any, Any]]:
    levels = engine.levels(var)
    if levels is not None:
        return [
            (f"{levels[j]} vs {levels[i]}", levels[i], levels[j])
            for i in range(len(levels))
            for j in range(i + 1, len(levels))
        ]
    sample = pd.to_numeric(engine.sample[var], errors="raise").to_numpy(dtype=float)
    if set(np.unique(sample)) <= {0.0, 1.0}:
        return [("1 vs 0", 0.0, 1.0)]
    x = engine.frame[var].astype(float)
    return _numeric_changes(x, sample, engine.weights, amounts, centered, trim)


def mchange(
    result: Any,
    variables: Optional[Union[str, Sequence[str]]] = None,
    amount: Any = None,
    *,
    at: Optional[Dict[str, Any]] = None,
    atmeans: bool = False,
    predict: Optional[Union[str, Sequence[str]]] = None,
    centered: bool = False,
    trim: float = 0.0,
    alpha: float = 0.05,
    data: Optional[pd.DataFrame] = None,
    df: Optional[float] = None,
) -> MChangeResult:
    """Marginal and discrete changes in a model's prediction.

    The counterpart of ``mchange`` in Long and Freese's SPost for Stata:
    for every regressor, the average change of the prediction for a one
    unit, one standard deviation and marginal change (or the amounts asked
    for), with delta-method standard errors.

    Parameters
    ----------
    result : fitted result
        Any model ``sp.margins`` covers except the choice models: linear,
        binary, ordinal, multinomial, count, two-part count, tobit and
        parametric survival models among them.
    variables : str or list of str, optional
        Regressors to report (default: all).
    amount : str, number or list, optional
        Changes of a numeric regressor: ``'one'`` (+1), ``'sd'`` (one
        standard deviation), ``'marginal'`` (the derivative), ``'binary'``
        (from 0 to 1), ``'range'`` (minimum to maximum, see ``trim``), a
        number (that increase), a list of these, or ``'all'``. Default
        ``['one', 'sd', 'marginal']``. Factors are always compared level
        by level, and a regressor that only takes the values 0 and 1
        always changes from 0 to 1.
    at : dict, optional
        Fix regressors at given values, ``{"female": 1}``; the others stay
        as observed (or at their means with ``atmeans``).
    atmeans : bool, default False
        Evaluate at the means of the regressors instead of averaging over
        the sample.
    predict : str or list of str, optional
        The prediction, named as in :func:`sp.margins`: ``'pr(0)'`` after a
        count model, ``'mean time'`` after ``sp.survreg`` ... A list
        reports several, labelled in the ``outcome`` column. Default: the
        model's own (the probability of each outcome after binary and
        categorical models, the expected count after count models).
    centered : bool, default False
        Centre the ``'one'``, ``'sd'`` and numeric changes on the observed
        value instead of starting from it.
    trim : float, default 0
        Percent trimmed from each end for ``'range'``: ``trim=5`` compares
        the 95th percentile with the 5th (unweighted, computed as Stata's
        ``centile`` does).
    alpha : float, default 0.05
        One minus the confidence level.
    data : pd.DataFrame, optional
        The estimation data, needed when the DataFrame the model was
        fitted on is no longer in memory.
    df : float, optional
        Degrees of freedom of a t reference distribution for the p-values
        and intervals. Default: the fit's own distribution, which is the
        normal after ``sp.tobit``; Stata's ``tobit`` uses ``N`` minus the
        number of regressors, the constant not counted.

    Returns
    -------
    MChangeResult
        ``.table``, ``.base`` (the average prediction) and ``.summary()``.

    Raises
    ------
    MethodIncompatibility
        Unknown regressor, amount or prediction, or a choice model.

    References
    ----------
    [@long2014regression].

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> d = pd.DataFrame({"x": rng.normal(size=500), "f": rng.integers(0, 2, 500)})
    >>> d["y"] = (0.8 * d.x + 0.5 * d.f + rng.logistic(size=500) > 0).astype(int)
    >>> out = sp.mchange(sp.logit("y ~ x + f", data=d))
    >>> out.table[["term", "change"]].to_numpy().tolist()
    [['x', '+1'], ['x', '+SD'], ['x', 'Marginal'], ['f', '1 vs 0']]
    """
    from ._mchange_engine import make_engine

    amounts = _parse_amount(amount)
    if not 0 <= float(trim) < 50:
        raise MethodIncompatibility(
            f"mchange: trim must lie in [0, 50), got {trim!r}.",
            recovery_hint="trim=5 compares the 5th and 95th percentiles.",
        )
    if at:
        bad = [k for k, v in at.items() if not np.isscalar(v)]
        if bad:
            raise MethodIncompatibility(
                f"mchange: at= takes one value per regressor; {bad} have several.",
                recovery_hint="Call sp.mchange once per value, or use "
                "sp.margins(..., at=) with lists.",
            )
    several = not (predict is None or isinstance(predict, str))
    stats: List[Any] = list(predict or []) if several else [predict]
    if not stats:
        raise MethodIncompatibility(
            "mchange: predict= is empty.", recovery_hint="Drop predict=."
        )

    if df is not None and not float(df) > 0:
        raise MethodIncompatibility(
            f"mchange: df must be positive, got {df!r}.",
            recovery_hint="Stata uses N minus the number of regressors after tobit.",
        )
    rows: List[Dict[str, Any]] = []
    base: Dict[Any, float] = {}
    label, nobs, used_df = "", 0, float("inf")
    for stat in stats:
        engine = make_engine(result, data, at, atmeans, stat, alpha)
        nobs, used_df = len(engine.sample), engine.df
        label = engine.label if not label else label
        names = engine.variables
        if variables is not None:
            wanted = [variables] if isinstance(variables, str) else list(variables)
            unknown = [v for v in wanted if v not in names]
            if unknown:
                raise MethodIncompatibility(
                    f"mchange: {unknown} do not enter the model.",
                    recovery_hint=f"Variables in the model: {names}.",
                )
            names = wanted

        def key(j: int, _engine: Any = engine, _stat: Any = stat) -> Any:
            out = _engine.outcomes[j]
            if not several:
                return out
            return _stat if not _engine.multi else f"{_stat}: {out}"

        average = engine.mean_prediction({})
        for j in range(average.size):
            k = key(j)
            base["" if k is None else k] = float(average[j])
        tabulated = several or engine.multi
        for var in names:
            for change, low, high in _changes(engine, var, amounts, centered, trim):
                if change == "Marginal":
                    cells = engine.slope(var)
                    start = np.full(len(cells), np.nan)
                else:
                    cells = engine.change(var, low, high)
                    start = engine.mean_prediction({var: low})
                for j, cell in enumerate(cells):
                    row: Dict[str, Any] = {"term": var, "change": change}
                    if tabulated:
                        row["outcome"] = key(j)
                    row.update(dict(zip(_COLUMNS, cell)))
                    row["start"] = float(start[j])
                    row["end"] = float(start[j]) + cell[0]
                    rows.append(row)
    table = pd.DataFrame(rows)
    if df is not None:
        used_df = float(df)
        half = stats_dist.t.ppf(1 - alpha / 2, used_df) * table["std_error"]
        table["p_value"] = 2 * stats_dist.t.sf(table["statistic"].abs(), used_df)
        table["conf_low"] = table["estimate"] - half
        table["conf_high"] = table["estimate"] + half
    table.attrs["conf_level"] = 1.0 - alpha
    return MChangeResult(
        table, pd.Series(base), "the predictions" if several else label, nobs, used_df
    )
