"""Transformed coefficients of a regression model (SPost ``listcoef``).

``sp.listcoef`` lists the coefficients of a fitted model in the forms Long
and Freese interpret them in:

* **factor change** ``exp(b)`` and ``exp(b * sd_x)``: the multiplicative
  change in the odds (logit, ordinal, multinomial and conditional logit),
  in the hazard (cloglog) or in the expected count (count models) for a
  change of one unit and of one standard deviation;
* **percent change** ``100 * (exp(b) - 1)``;
* **standardized** ``b * sd_x``, ``b / sd_y``, ``b * sd_x / sd_y``: the
  change in the outcome, or in the latent outcome ``y*``, in standard
  deviations.

Conventions. Standard deviations are taken on the estimation sample with
``N - 1``, weighted when the fit was (Stata ``summarize [aw=]``). The
standard deviation of a latent outcome is
``sqrt(Var(x'b) + Var(e))`` with ``Var(e)`` fixed by the link
(``pi^2 / 3`` logit, 1 probit, ``pi^2 / 6`` cloglog) or estimated
(``sigma^2``, tobit and interval regression): McKelvey and Zavoina's
variance, used for standardization by Winship and Mare.

Two outputs of SPost13's ``listcoef`` 5.0.0 differ from these definitions,
seen by running it in Stata 18. After ``tobit`` it squares the error
*variance* that Stata has printed since version 15, so ``bStdY`` and
``bStdXY`` depend on the unit of the outcome there; here they do not. In
the inflation equation of ``zip`` / ``zinb`` it multiplies by the standard
deviations of the count equation's regressors, in order; here each
coefficient is paired with its own regressor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._table_exports import TableExports, with_interval

__all__ = ["listcoef", "ListCoefResult"]

_KINDS = ("factor", "percent", "std")
_PAIRS = ("all", "gt", "lt", "adjacent")


class ListCoefResult(TableExports):
    """Result of :func:`listcoef`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per coefficient (per pair of outcomes after ``mlogit``).
    kind : str
        'factor', 'percent' or 'std'.
    model : str
        The fitted model's kind ('logit', 'zinb' ...).
    nobs : int
        Rows of the estimation sample.
    df : float
        Degrees of freedom of the tests (infinite: normal distribution).
    sd_y, sd_latent, sd_error : float or None
        Standard deviation of the observed outcome, of the latent outcome
        and of its error, where the model has them.
    ancillary : dict
        ``lnalpha`` / ``alpha`` after a negative binomial model.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=400)})
    >>> d["y"] = rng.poisson(np.exp(0.2 + 0.5 * d.x))
    >>> out = sp.listcoef(sp.poisson("y ~ x", data=d))
    >>> bool(np.isclose(out.table.exp_b, np.exp(out.table.coefficient))[1])
    True
    """

    method = "Transformed coefficients (listcoef)"
    _citation_keys = ("long2014regression",)

    def _tables(self) -> Dict[str, pd.DataFrame]:
        return {"coefficients": self.table}

    def __init__(
        self,
        table: pd.DataFrame,
        kind: str,
        model: str,
        nobs: int,
        factor_of: Dict[str, Optional[str]],
        sd_y: Optional[float],
        sd_latent: Optional[float],
        sd_error: Optional[float],
        ancillary: Dict[str, float],
        df: float = float("inf"),
    ) -> None:
        self.table = table
        self.kind = kind
        self.model = model
        self.nobs = nobs
        self.factor_of = factor_of
        self.sd_y = sd_y
        self.sd_latent = sd_latent
        self.sd_error = sd_error
        self.ancillary = ancillary
        self.df = df

    def _index(self) -> pd.Index:
        keys = [c for c in ("equation", "term", "outcome", "versus") if c in self.table]
        if keys == ["term"]:
            return pd.Index(self.table["term"], name="term")
        return pd.MultiIndex.from_frame(self.table[keys])

    @property
    def params(self) -> pd.Series:
        """The untransformed coefficients."""
        return pd.Series(self.table["coefficient"].to_numpy(), index=self._index())

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors of the untransformed coefficients."""
        return pd.Series(self.table["std_error"].to_numpy(), index=self._index())

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The table as a plain DataFrame.

        ``conf_level`` adds (or resets) ``conf_low`` and ``conf_high`` of the
        coefficient.
        """
        return with_interval(self.table, "coefficient", conf_level, self.df)

    def summary(self) -> str:
        what = {
            "factor": "Factor change",
            "percent": "Percentage change",
            "std": "Standardized coefficients",
        }[self.kind]
        lines = [f"{self.model} (N={self.nobs}): {what}"]
        for label, value in (
            ("Observed SD of y", self.sd_y),
            ("Latent SD of y*", self.sd_latent),
            ("SD of the error", self.sd_error),
        ):
            if value is not None and self.kind == "std":
                lines.append(f"  {label}: {value:.4f}")
        blocks = (
            list(self.table.groupby("equation", sort=False))
            if "equation" in self.table
            else [("", self.table)]
        )
        for name, block in blocks:
            of = self.factor_of.get(str(name))
            head = f"{name} equation" if name else ""
            if of is not None and self.kind != "std":
                head = f"{head}: change in the {of}" if head else f"Change in the {of}"
            if head:
                lines += ["", head]
            lines.append(
                block.drop(columns=["equation"], errors="ignore").to_string(
                    index=False, float_format=lambda v: f"{v:.4f}", na_rep=""
                )
            )
        if self.ancillary:
            lines.append("  ".join(f"{k} = {v:.4f}" for k, v in self.ancillary.items()))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        return str(self.table.to_html(index=False))


def _resolve_kind(kind: Optional[str], has_factor: bool, has_y_scale: bool) -> str:
    if kind is None:
        return "factor" if has_factor else "std"
    if kind not in _KINDS:
        raise MethodIncompatibility(
            f"listcoef: kind must be one of {list(_KINDS)}, got {kind!r}.",
            recovery_hint="kind='factor' lists exp(b), 'percent' lists "
            "100*(exp(b) - 1) and 'std' the standardized coefficients.",
        )
    if kind != "std" and not has_factor:
        raise MethodIncompatibility(
            f"listcoef: kind={kind!r} needs a model whose exp(b) is a "
            "multiplicative effect (a logit, cloglog or count model).",
            recovery_hint="Use kind='std' after linear, probit, tobit and "
            "interval regression models.",
        )
    if kind == "std" and not has_y_scale:
        raise MethodIncompatibility(
            "listcoef: kind='std' needs a linear or latent outcome to "
            "standardize by.",
            recovery_hint="After count, multinomial and conditional logit models "
            "use kind='factor' or 'percent'; both list the effect of one "
            "standard deviation of x.",
        )
    return kind


def _columns(
    kind: str, b: np.ndarray, sd_x: np.ndarray, sd_y: Optional[float]
) -> Dict[str, np.ndarray]:
    if kind == "factor":
        return {"exp_b": np.exp(b), "exp_b_sd_x": np.exp(b * sd_x)}
    if kind == "percent":
        return {
            "pct": 100.0 * np.expm1(b),
            "pct_sd_x": 100.0 * np.expm1(b * sd_x),
        }
    scale = float("nan") if sd_y is None else sd_y
    return {"b_sd_x": b * sd_x, "b_sd_y": b / scale, "b_sd_xy": b * sd_x / scale}


def _wald(b: np.ndarray, se: np.ndarray, df: float) -> Dict[str, np.ndarray]:
    from .._deferred import stats

    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
    p = 2.0 * (stats.t.sf(np.abs(t), df) if np.isfinite(df) else stats.norm.sf(abs(t)))
    return {"coefficient": b, "std_error": se, "statistic": t, "p_value": p}


def _pair_kept(i: int, j: int, pairs: str) -> bool:
    if pairs == "gt":
        return i > j
    if pairs == "lt":
        return i < j
    return abs(i - j) == 1 if pairs == "adjacent" else True


def _multinomial_table(
    model: Any, kind: str, pairs: str, reverse: bool
) -> pd.DataFrame:
    """Every comparison of two outcomes, one block of rows per regressor."""
    eq = model.equations[0]
    k = len(eq.terms)
    J = len(model.categories)
    order = [j for j in range(J) if j != model.base_pos]
    sd = _term_sd(model, eq)
    rows: List[pd.DataFrame] = []
    for t, term in enumerate(eq.terms):
        if not np.isfinite(sd[t]):
            continue
        for i in range(J):
            for j in range(J):
                if i == j or not _pair_kept(i, j, pairs):
                    continue
                L = np.zeros(k * (J - 1))
                if i != model.base_pos:
                    L[order.index(i) * k + t] += 1.0
                if j != model.base_pos:
                    L[order.index(j) * k + t] -= 1.0
                b = np.array([float(L @ eq.coef)])
                se = np.sqrt(np.array([float(L @ eq.vcov @ L)]))
                rows.append(
                    pd.DataFrame(
                        {
                            "term": term,
                            "outcome": [model.categories[i]],
                            "versus": [model.categories[j]],
                            **_wald(b, se, model.df),
                            **_columns(kind, -b if reverse else b, sd[[t]], None),
                            "sd_x": sd[[t]],
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def _term_sd(model: Any, eq: Any) -> np.ndarray:
    """Standard deviation of each design column; NaN for the constant."""
    from ._listcoef_equations import _is_constant, weighted_sd

    sd = np.atleast_1d(weighted_sd(eq.X, model.weights)).astype(float)
    sd[[_is_constant(t) for t in eq.terms]] = np.nan
    return sd


def listcoef(
    result: Any,
    kind: Optional[str] = None,
    *,
    pairs: str = "all",
    reverse: bool = False,
    data: Optional[pd.DataFrame] = None,
) -> ListCoefResult:
    """List transformed coefficients: factor, percent and standardized.

    The counterpart of ``listcoef`` in Long and Freese's SPost for Stata.

    Parameters
    ----------
    result : fitted result
        From ``sp.regress``, ``logit``, ``probit``, ``cloglog``,
        ``ologit``, ``oprobit``, ``mlogit``, ``clogit``, ``poisson``,
        ``nbreg``, ``tpoisson``, ``tnbreg``, ``zip_model``, ``zinb``,
        ``hurdle``, ``tobit`` or ``intreg``.
    kind : {'factor', 'percent', 'std'}, optional
        ``'factor'``: ``exp(b)`` and ``exp(b * sd_x)``. ``'percent'``:
        ``100 * (exp(b) - 1)`` and its one-standard-deviation form.
        ``'std'``: ``b * sd_x``, ``b / sd_y`` and ``b * sd_x / sd_y``,
        where ``y`` is the outcome after linear regression and the latent
        outcome after binary, ordinal, tobit and interval models. Default:
        ``'factor'`` where ``exp(b)`` is a multiplicative effect, else
        ``'std'``.
    pairs : {'all', 'gt', 'lt', 'adjacent'}, default 'all'
        After ``mlogit``, the comparisons of outcomes to list: every
        ordered pair, only those whose first category comes later
        (``'gt'``) or earlier (``'lt'``), or only neighbours.
    reverse : bool, default False
        Factor and percent change of the opposite comparison
        (``exp(-b)``), e.g. the odds of ``y <= m`` against ``y > m``.
    data : pd.DataFrame, optional
        The estimation data, needed when the DataFrame the model was
        fitted on is no longer in memory.

    Returns
    -------
    ListCoefResult
        ``.table`` has ``term``, ``coefficient``, ``std_error``,
        ``statistic``, ``p_value``, the transformed columns and ``sd_x``;
        ``equation`` after two-part models, ``outcome`` and ``versus``
        after ``mlogit``. The constant has no transformed value.

    Raises
    ------
    MethodIncompatibility
        The model is not covered, or ``kind`` has no meaning for it.

    Notes
    -----
    The tests are those of the untransformed coefficients, on the
    reference distribution of the fit. SPost reports t statistics with
    ``N - K`` degrees of freedom after ``tobit``; ``sp.tobit`` uses the
    normal distribution and so does this table.

    References
    ----------
    [@long2014regression]; [@mckelvey1975statistical]; [@winship1984regression].

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> d = pd.DataFrame({"x": rng.normal(size=500), "w": rng.normal(size=500)})
    >>> d["y"] = (0.5 * d.x - d.w + rng.logistic(size=500) > 0).astype(int)
    >>> fit = sp.logit("y ~ x + w", data=d)
    >>> sp.listcoef(fit).table.columns.tolist()[:3]
    ['term', 'coefficient', 'std_error']
    >>> std = sp.listcoef(fit, kind="std")
    >>> bool(std.sd_latent > np.pi / np.sqrt(3))
    True
    """
    from ._listcoef_equations import read_model, weighted_sd

    if pairs not in _PAIRS:
        raise MethodIncompatibility(
            f"listcoef: pairs must be one of {list(_PAIRS)}, got {pairs!r}.",
            recovery_hint="pairs='all' lists every comparison of two outcomes.",
        )
    model, _ = read_model(result, data)
    multinomial = model.kind == "mlogit"
    if pairs != "all" and not multinomial:
        raise MethodIncompatibility(
            "listcoef: pairs= compares the outcomes of a multinomial logit; "
            f"this model is {model.kind}.",
            recovery_hint="Drop pairs=.",
        )
    has_factor = any(eq.factor_of is not None for eq in model.equations)
    has_scale = model.observed_y or model.error_var is not None
    kind = _resolve_kind(kind, has_factor, has_scale)
    if reverse and kind == "std":
        raise MethodIncompatibility(
            "listcoef: reverse= applies to factor and percent changes.",
            recovery_hint="Drop reverse=, or use kind='factor'.",
        )

    sd_y = None if model.y is None else float(weighted_sd(model.y, model.weights))
    sd_latent = sd_error = None
    if model.error_var is not None:
        eq = model.equations[0]
        var_xb = float(weighted_sd(eq.X @ eq.coef, model.weights)) ** 2
        sd_latent = float(np.sqrt(var_xb + model.error_var))
        sd_error = float(np.sqrt(model.error_var))
    scale = sd_y if model.observed_y else sd_latent

    if multinomial:
        table = _multinomial_table(model, kind, pairs, reverse)
    else:
        parts = []
        for eq in model.equations:
            b = np.asarray(eq.coef, dtype=float)
            se = np.sqrt(np.clip(np.diag(eq.vcov), 0.0, None))
            sd = _term_sd(model, eq)
            cols = _columns(kind, -b if reverse else b, sd, scale)
            for c in cols.values():
                c[~np.isfinite(sd)] = np.nan
            part = pd.DataFrame(
                {"term": eq.terms, **_wald(b, se, model.df), **cols, "sd_x": sd}
            )
            if len(model.equations) > 1:
                part.insert(0, "equation", eq.name)
            parts.append(part)
        table = pd.concat(parts, ignore_index=True)
    return ListCoefResult(
        table,
        kind,
        model.kind,
        model.nobs,
        {eq.name: eq.factor_of for eq in model.equations},
        sd_y,
        sd_latent,
        sd_error,
        model.ancillary,
        model.df,
    )
