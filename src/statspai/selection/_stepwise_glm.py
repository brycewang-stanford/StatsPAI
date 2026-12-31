"""Stepwise selection for logit, probit, cloglog, poisson and nbreg.

With ``criterion="pvalue"`` the moves are those of Stata's ``stepwise``
prefix, as its manual entry describes them: terms leave while the largest
p-value is at least ``pr()``, enter while the smallest is below ``pe()``,
and the two-sided modes start with two moves in their own direction before
they alternate. With ``"aic"`` / ``"bic"`` the single move that lowers the
criterion most is taken until none does (R's ``step``).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._joint_wald import wald_or_drop
from ..exceptions import MethodIncompatibility, StatsPAIWarning, warn

__all__ = ["stepwise_glm"]

FAMILIES = ("logit", "probit", "cloglog", "poisson", "nbreg")
_OPTIONS = (
    "robust",
    "vce",
    "cluster",
    "weights",
    "weights_as",
    "exposure",
    "offset",
    "dispersion",
    "maxiter",
    "tol",
)
Term = Tuple[str, ...]


class _Fit:
    """One fitted model: what the search reads from it."""

    def __init__(self, result: Any, n_columns: int) -> None:
        info = result.model_info
        self.result = result
        self.ll = float(info["ll"])
        self.beta = result.params
        self.V = np.asarray(result.data_info["var_cov"], dtype=float)
        self.n = int(result.data_info["nobs"])
        self.k = len(self.beta)
        self.names = [str(v) for v in self.beta.index]
        self.columns = n_columns
        # the estimator's own: the dispersion of nbreg counts as a parameter
        self.aic, self.bic = float(info["aic"]), float(info["bic"])

    def wald(self, term: Term) -> float:
        at = [self.names.index(v) for v in term]
        b = self.beta.to_numpy(dtype=float)[at]
        V = self.V[np.ix_(at, at)]
        stat, df, _ = wald_or_drop(
            b, V, "sp.stepwise: the Wald test of a term", names=term
        )
        return float(stats.chi2.sf(stat, df))


class _Search:
    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        terms: List[Term],
        family: str,
        test: str,
        options: Dict[str, Any],
    ) -> None:
        import statspai as sp

        self.data, self.y, self.terms = data, y, terms
        self.family, self.test, self.options = family, test, options
        self.estimator = getattr(sp, family)
        self._cache: Dict[Tuple[int, ...], _Fit] = {}

    def label(self, i: int) -> str:
        return " ".join(self.terms[i])

    def fit(self, included: Sequence[int]) -> _Fit:
        """The model with these terms, in the order of the candidates."""
        key = tuple(sorted(included))
        if key not in self._cache:
            columns = [v for i in key for v in self.terms[i]]
            frame = self.data
            if columns:
                kwargs = {"y": self.y, "x": columns, **self.options}
            else:
                name = self.y
                if not name.isidentifier():
                    name = "_outcome"
                    frame = frame.rename(columns={self.y: name})
                kwargs = {"formula": f"{name} ~ 1", **self.options}
            with warnings.catch_warnings():
                # about the model being searched over, once per fit
                warnings.simplefilter("ignore", UserWarning)
                result = self.estimator(data=frame, **kwargs)
            fit = _Fit(result, len(columns))
            absent = [v for v in columns if v not in fit.names]
            if absent:
                raise MethodIncompatibility(
                    f"stepwise: {absent} cannot be estimated next to the other "
                    f"candidates in the {self.family} model (collinear, or a "
                    "perfect predictor of the outcome).",
                    recovery_hint="Drop them from x=, as Stata's stepwise asks for.",
                    diagnostics={"not_identified": absent},
                )
            if not bool(result.model_info.get("converged", True)):
                raise MethodIncompatibility(
                    f"stepwise: the {self.family} model on {columns} does not "
                    "converge, so its p-values mean nothing.",
                    recovery_hint="Drop the regressor that separates the outcome, "
                    "or use family='poisson' when nbreg finds no overdispersion.",
                    diagnostics={"variables": columns},
                )
            self._cache[key] = fit
        return self._cache[key]

    def p_value(self, included: Sequence[int], i: int) -> float:
        """p-value of term ``i`` in the model that includes it."""
        full = self.fit(included)
        if self.test == "wald":
            return full.wald(self.terms[i])
        less = self.fit([j for j in included if j != i])
        return float(
            stats.chi2.sf(max(2.0 * (full.ll - less.ll), 0.0), full.k - less.k)
        )


def _terms(x: Any) -> List[Term]:
    items = [x] if isinstance(x, str) else list(x)
    terms = [(v,) if isinstance(v, str) else tuple(v) for v in items]
    names = [v for term in terms for v in term]
    repeated = sorted({str(v) for v in names if names.count(v) > 1})
    if repeated or not terms or any(len(t) == 0 for t in terms):
        raise MethodIncompatibility(
            "stepwise: x must be a list of columns or groups of columns, each "
            "column once" + (f"; repeated: {repeated}." if repeated else "."),
            recovery_hint="x=['age', ['edu_2', 'edu_3']].",
        )
    return terms


def _without_collinear(
    frame: pd.DataFrame, terms: List[Term]
) -> Tuple[List[Term], List[str]]:
    """The candidates without the columns that those before them (and the
    constant) determine, and the names of these."""
    basis: np.ndarray = np.full((len(frame), 1), 1.0 / np.sqrt(max(len(frame), 1)))
    kept: List[Term] = []
    gone: List[str] = []
    for term in terms:
        stays = []
        for v in term:
            column = frame[v].to_numpy(dtype=float)
            size = float(np.linalg.norm(column))
            rest = column
            for _ in range(2):  # the second pass removes rounding error
                rest = rest - basis @ (basis.T @ rest)
            left = float(np.linalg.norm(rest))
            if left <= 1e-9 * size or size == 0.0:
                gone.append(str(v))
                continue
            basis = np.column_stack([basis, rest / left])
            stays.append(v)
        if stays:
            kept.append(tuple(stays))
    return kept, gone


def stepwise_glm(
    data: pd.DataFrame,
    y: str,
    x: Any,
    *,
    family: str,
    method: str,
    criterion: str,
    alpha_in: float,
    alpha_out: float,
    start: Optional[str],
    path: bool,
    test: str,
    fit_options: Optional[Dict[str, Any]],
    verbose: bool,
) -> Any:
    from .stepwise import SelectionResult

    if family not in FAMILIES:
        raise MethodIncompatibility(
            f"stepwise: family must be 'ols' or one of {list(FAMILIES)}; got "
            f"{family!r}.",
            recovery_hint="E.g. family='logit'.",
        )
    for name, value, allowed in (
        ("method", method, ("forward", "backward", "both")),
        ("criterion", criterion, ("pvalue", "aic", "bic")),
        ("test", test, ("wald", "lr")),
    ):
        if value not in allowed:
            raise MethodIncompatibility(
                f"stepwise: {name}={value!r} is not available with "
                f"family={family!r}.",
                recovery_hint=f"Use one of {list(allowed)}.",
            )
    if path:
        raise MethodIncompatibility(
            "stepwise: path=True orders models by their residual sum of squares, "
            "which a likelihood model does not have.",
            recovery_hint="Read the sequence of models from result.history.",
        )
    start = start or ("full" if method == "backward" else "empty")
    if (method, start) in (("forward", "full"), ("backward", "empty")) or (
        start not in ("empty", "full")
    ):
        raise MethodIncompatibility(
            f"stepwise: method={method!r} cannot start from {start!r}.",
            recovery_hint="Use method='both' to start from either end.",
        )
    if criterion == "pvalue" and method == "both" and alpha_in >= alpha_out:
        raise MethodIncompatibility(
            f"stepwise: alpha_in={alpha_in} must be below alpha_out={alpha_out}, "
            "or a term could enter and leave in turn forever.",
            recovery_hint="Stata requires pe() < pr() too.",
        )
    terms = _terms(x)
    columns = [v for term in terms for v in term]
    options = dict(fit_options or {})
    unknown = sorted(set(options) - set(_OPTIONS))
    if unknown:
        raise MethodIncompatibility(
            f"stepwise: fit_options={unknown} cannot be passed on.",
            recovery_hint=f"Available: {list(_OPTIONS)}.",
        )
    used = [
        v
        for k in ("weights", "cluster", "exposure", "offset")
        if isinstance(v := options.get(k), str)
    ]
    check_columns(
        data, {"y": y, "x": columns, "fit_options": used}, function="stepwise"
    )
    # every model is fitted on the rows complete for all the candidates
    frame = data.dropna(subset=[y] + columns + used).reset_index(drop=True)
    terms, collinear = _without_collinear(frame, terms)
    if collinear:
        warn(
            StatsPAIWarning,
            f"stepwise: {collinear} left out of the search: each is a linear "
            "combination of the candidates listed before it.",
            recovery_hint="The order of x= decides which of them stays.",
            stacklevel=3,
        )
    search = _Search(frame, y, terms, family, test, options)
    included = list(range(len(terms))) if start == "full" else []
    rows: List[Dict[str, Any]] = []

    def move(action: str, i: int, p: float) -> None:
        if action == "add":
            included.append(i)
        else:
            included.remove(i)
        fit = search.fit(included)
        rows.append(
            {
                "step": len(rows) + 1,
                "action": action,
                "variable": search.label(i),
                "p_value": p,
                "log_likelihood": fit.ll,
                "aic": fit.aic,
                "bic": fit.bic,
                "variables": [v for j in included for v in terms[j]],
            }
        )
        if verbose:
            sign = "+" if action == "add" else "-"
            shown = f"p = {p:.4f}" if criterion == "pvalue" else criterion.upper()
            value = "" if criterion == "pvalue" else f" = {rows[-1][criterion]:.1f}"
            print(f"Step {len(rows)}: {sign} {search.label(i):20s} {shown}{value}")

    if criterion == "pvalue":
        _by_p_value(search, included, move, method, start, alpha_in, alpha_out)
    else:
        _by_criterion(search, included, move, method, criterion)

    fit = search.fit(included)
    null = search.fit([])
    # in the order of the candidates, as the coefficients of the model
    chosen = [v for i in sorted(included) for v in terms[i]]
    return SelectionResult(
        selected=chosen,
        dropped=[v for v in columns if v not in chosen],
        history=pd.DataFrame(rows),
        final_model={
            "n": fit.n,
            "k": fit.k,
            "log_likelihood": fit.ll,
            "pseudo_r_squared": 1.0 - fit.ll / null.ll,
            "aic": fit.aic,
            "bic": fit.bic,
        },
        method=f"stepwise_{method}_{family}_{criterion}",
        coefficients={k: float(v) for k, v in fit.beta.items()},
        fit=fit.result,
    )


def _by_p_value(
    search: _Search,
    included: List[int],
    move: Any,
    method: str,
    start: str,
    alpha_in: float,
    alpha_out: float,
) -> None:
    everything = range(len(search.terms))

    def drop() -> bool:
        if not included:
            return False
        p = [search.p_value(included, i) for i in included]
        worst = int(np.argmax(p))
        if p[worst] < alpha_out:
            return False
        move("remove", included[worst], p[worst])
        return True

    def add() -> bool:
        outside = [i for i in everything if i not in included]
        if not outside:
            return False
        p = [search.p_value(included + [i], i) for i in outside]
        best = int(np.argmin(p))
        if not p[best] < alpha_in:
            return False
        move("add", outside[best], p[best])
        return True

    first, second = (drop, add) if start == "full" else (add, drop)
    if method != "both":
        while first():
            pass
        return
    # two moves in the starting direction, then the other one is tried first
    if not first() or not first():
        return
    budget = 4 * len(search.terms) + 10
    for _ in range(budget):
        moved = second()
        moved = first() or moved
        if not moved:
            return
    warnings.warn(
        "stepwise: the search was stopped after "
        f"{budget} rounds without settling; terms keep entering and leaving.",
        UserWarning,
        stacklevel=5,
    )


def _by_criterion(
    search: _Search, included: List[int], move: Any, method: str, criterion: str
) -> None:
    while True:
        current = getattr(search.fit(included), criterion)
        best: Optional[Tuple[float, str, int]] = None
        for i in range(len(search.terms)):
            if i in included:
                if method == "forward":
                    continue
                action, trial = "remove", [j for j in included if j != i]
            else:
                if method == "backward":
                    continue
                action, trial = "add", included + [i]
            value = getattr(search.fit(trial), criterion)
            if value < current - 1e-10 and (best is None or value < best[0]):
                best = (value, action, i)
        if best is None:
            return
        move(best[1], best[2], float("nan"))
