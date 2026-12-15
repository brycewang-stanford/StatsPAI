"""``sp.ordinal_gof``: goodness of fit of ordinal regression models."""

from __future__ import annotations

import re
import warnings
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special, stats

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._ml_engine import newton_maximise, warn_not_converged
from ._ordinal_family import OrdinalProblem

__all__ = ["OrdinalGofResult", "ordinal_gof"]

_TESTS = ("hosmer", "lipsitz", "pulkstenis_chi2", "pulkstenis_deviance")
_TITLES = {
    "hosmer": "Ordinal Hosmer-Lemeshow",
    "lipsitz": "Lipsitz (LR)",
    "pulkstenis_chi2": "Pulkstenis-Robinson chi2",
    "pulkstenis_deviance": "Pulkstenis-Robinson deviance",
}


class OrdinalGofResult(DictResult):
    """Result of :func:`ordinal_gof`.

    A ``dict`` from the test's name to ``{'statistic', 'df', 'pvalue'}`` and,
    for the tests that compare counts, ``'observed'`` and ``'expected'``.

    Examples
    --------
    >>> from statspai.regression.ordinal_gof import OrdinalGofResult
    >>> r = OrdinalGofResult(lipsitz={"statistic": 8.0, "df": 9, "pvalue": 0.53})
    >>> int(r.tidy().loc[0, "df"])
    9
    """

    _title: ClassVar[str] = "Goodness of fit of an ordinal model"

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per test."""
        keys = ("statistic", "df", "pvalue")
        return pd.DataFrame(
            [{"test": name, **{k: v[k] for k in keys}} for name, v in self.items()]
        )

    def summary(self) -> str:
        table = self.tidy()
        table["test"] = [_TITLES.get(t, t) for t in table["test"]]
        body = table.to_string(index=False, float_format="%.4f")
        return f"{self._title}\n{'=' * 60}\n{body}"


def _quantile_groups(score: np.ndarray, groups: int) -> np.ndarray:
    """Groups cut at the sample quantiles; equal scores stay together."""
    edges = np.quantile(score, np.linspace(0.0, 1.0, groups + 1))
    edges = np.unique(edges)
    if len(edges) < 4:
        raise DataInsufficient(
            f"ordinal_gof: the fitted score takes too few values for {groups} "
            "groups.",
            recovery_hint="These tests need a continuous regressor or many "
            "covariate patterns; with categorical regressors only, use "
            "test='pulkstenis_chi2'.",
        )
    if len(edges) < groups + 1:
        warnings.warn(
            f"ordinal_gof: ties in the fitted score leave {len(edges) - 1} groups "
            f"instead of {groups}.",
            UserWarning,
            stacklevel=4,
        )
    # (a, b], the first one closed on the left
    return np.maximum(np.searchsorted(edges, score, side="left") - 1, 0)


def _counts(
    group: np.ndarray, y: np.ndarray, P: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    G, J = int(group.max()) + 1, P.shape[1]
    observed = np.zeros((G, J))
    np.add.at(observed, (group, y), 1.0)
    expected = np.zeros((G, J))
    np.add.at(expected, group, P)
    return observed, expected


def _warn_sparse(expected: np.ndarray, test: str) -> None:
    share = float(np.mean(expected < 5))
    if share > 0.2 or expected.min() < 1:
        warnings.warn(
            f"ordinal_gof: {share:.0%} of the expected counts of the {test} test "
            f"are below 5 (smallest {expected.min():.2g}); the chi-squared "
            "approximation is doubtful.",
            UserWarning,
            stacklevel=4,
        )


def _tables(
    observed: np.ndarray, expected: np.ndarray, categories: List[Any], index: Any
) -> Dict[str, pd.DataFrame]:
    return {
        "observed": pd.DataFrame(observed.astype(int), index=index, columns=categories),
        "expected": pd.DataFrame(expected, index=index, columns=categories),
    }


def _n_terms(names: Sequence[str], variable: str) -> int:
    """Design columns that belong to ``variable`` alone (its main effect)."""
    token = re.compile(rf"(?<![\w.]){re.escape(variable)}(?![\w.])")
    return sum(1 for n in names if ":" not in n and token.search(n)) or 1


def ordinal_gof(
    result: Any,
    test: Union[str, Sequence[str]] = "all",
    categorical: Union[str, Sequence[str], None] = None,
    data: Optional[pd.DataFrame] = None,
    groups: int = 10,
    n_terms: Optional[int] = None,
) -> OrdinalGofResult:
    """
    Goodness-of-fit tests for ordered logit, probit and other ordinal models.

    Counterpart of R ``generalhoslem``: the ordinal Hosmer-Lemeshow test
    (``logitgof(ord = TRUE)``), the Lipsitz test (``lipsitz.test``) and the
    two Pulkstenis-Robinson tests (``pulkrob.chisq``, ``pulkrob.deviance``).

    Parameters
    ----------
    result : EconometricResults
        A fit of :func:`sp.ologit`, :func:`sp.oprobit` or
        :func:`sp.ordinal_model`.
    test : {'all', 'hosmer', 'lipsitz', 'pulkstenis_chi2', 'pulkstenis_deviance'} \
or list of them, default 'all'
        ``'all'`` runs the Pulkstenis-Robinson tests only when
        ``categorical`` is given.
    categorical : str or list of str, optional
        Categorical covariates that define the covariate patterns of the
        Pulkstenis-Robinson tests; columns of ``data`` or regressors of the
        fit.
    data : pd.DataFrame, optional
        The estimation data, when a variable of ``categorical`` entered the
        model as indicators.
    groups : int, default 10
        Number of quantile groups of the fitted score (Hosmer-Lemeshow and
        Lipsitz).
    n_terms : int, optional
        Number ``k`` of categorical terms subtracted from the degrees of
        freedom of the Pulkstenis-Robinson tests. Default: the number of
        design columns of the variables in ``categorical``. R subtracts the
        number of variables, which is the same thing for 0/1 variables and
        smaller for a factor with more than two levels.

    Returns
    -------
    OrdinalGofResult
        ``dict`` from test to ``statistic``, ``df``, ``pvalue`` (and the
        tables); ``.tidy()``, ``.summary()``.

    Notes
    -----
    The score of an observation is ``sum_j j * Pr(y = j)``. With ``J``
    categories and ``G`` groups the Hosmer-Lemeshow statistic has
    ``(G - 2)(J - 1) + J - 2`` degrees of freedom, the Lipsitz test (the
    likelihood ratio for ``G - 1`` group indicators added to the model)
    ``G - 1``, and the Pulkstenis-Robinson tests on ``I`` covariate patterns,
    each split at its median score, ``(2I - 1)(J - 1) - k - 1``. A large
    p-value is no evidence that the model is right: each test has power
    against some departures only. The reference distributions were derived
    for the proportional-odds model; with other links they are an
    approximation.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=600),
    ...                   "b": rng.integers(0, 2, 600)})
    >>> d["y"] = np.digitize(d.x + 0.5 * d.b + rng.logistic(size=600), [-1, 1])
    >>> fit = sp.ologit("y ~ x + b", data=d)
    >>> gof = sp.ordinal_gof(fit, categorical="b")
    >>> [int(v) for v in gof.tidy()["df"]]
    [17, 9, 4, 4]

    References
    ----------
    [@fagerland2013goodness], [@lipsitz1996goodness], [@pulkstenis2004goodness]
    """
    state = getattr(result, "_ordinal_state", None)
    if state is None:
        raise MethodIncompatibility(
            f"ordinal_gof: {type(result).__name__} does not come from an ordinal "
            "model.",
            recovery_hint="Fit sp.ologit, sp.oprobit or sp.ordinal_model; after a "
            "binary logit use sp.logit_gof.",
        )
    cats = (
        None
        if categorical is None
        else [categorical] if isinstance(categorical, str) else list(categorical)
    )
    if isinstance(test, str) and test == "all":
        tests = [t for t in _TESTS if cats or not t.startswith("pulk")]
    else:
        tests = [test] if isinstance(test, str) else list(test)
    bad = [t for t in tests if t not in _TESTS]
    if bad or not tests:
        raise MethodIncompatibility(
            f"ordinal_gof: test={bad or tests} is not available.",
            recovery_hint=f"Use 'all' or some of {list(_TESTS)}.",
        )
    if not 4 <= int(groups) <= 100:
        raise MethodIncompatibility(
            f"ordinal_gof: groups={groups!r} is out of range.",
            recovery_hint="Use 4 to 100; 10 is customary.",
        )
    y, J = np.asarray(state["y"]), int(state["J"])
    if J < 3:
        raise MethodIncompatibility(
            "ordinal_gof: the outcome has two categories.",
            recovery_hint="Use sp.logit_gof after sp.logit.",
        )
    P = result.predicted_probs.to_numpy(dtype=float)
    categories = list(result.predicted_probs.columns)
    score = P @ np.arange(1, J + 1)
    out: Dict[str, Dict[str, Any]] = {}
    group = None
    if "hosmer" in tests or "lipsitz" in tests:
        group = _quantile_groups(score, int(groups))
    if "hosmer" in tests and group is not None:
        observed, expected = _counts(group, y, P)
        _warn_sparse(expected, "Hosmer-Lemeshow")
        G = observed.shape[0]
        stat = float(((observed - expected) ** 2 / expected).sum())
        df = (G - 2) * (J - 1) + J - 2
        out["hosmer"] = {
            "statistic": stat,
            "df": df,
            "pvalue": float(stats.chi2.sf(stat, df)),
            **_tables(observed, expected, categories, range(1, G + 1)),
        }
    if "lipsitz" in tests and group is not None:
        out["lipsitz"] = _lipsitz(state, group)
    if any(t.startswith("pulk") for t in tests):
        if not cats:
            raise MethodIncompatibility(
                "ordinal_gof: the Pulkstenis-Robinson tests need categorical=.",
                recovery_hint="Name the categorical covariates of the model.",
            )
        out.update(
            _pulkstenis(state, score, y, P, categories, cats, data, n_terms, tests)
        )
    return OrdinalGofResult({t: out[t] for t in _TESTS if t in out})


def _lipsitz(state: Dict[str, Any], group: np.ndarray) -> Dict[str, Any]:
    """Likelihood ratio for the group indicators, in the fitted model."""
    levels = np.unique(group)
    D = (group[:, None] == levels[None, 1:]).astype(float)
    X = np.asarray(state["X"], dtype=float)
    problem = OrdinalProblem(
        np.hstack([X, D]),
        state["y"],
        state["J"],
        state["family"],
        state["link"],
        list(state["free"]),
        state["Z"],
    )
    fit = newton_maximise(problem.derivatives(), problem.start(), who="ordinal_gof")
    if not fit.converged:
        warn_not_converged("ordinal_gof", fit.n_iter, stacklevel=4)
    stat = 2.0 * (fit.ll - float(state["ll"]))
    df = D.shape[1]
    return {
        "statistic": float(stat),
        "df": df,
        "pvalue": float(stats.chi2.sf(max(stat, 0.0), df)),
    }


def _pattern_columns(
    state: Dict[str, Any], cats: List[str], data: Optional[pd.DataFrame]
) -> pd.DataFrame:
    index = state["sample_index"]
    names = list(state["names"])
    columns = {}
    for v in cats:
        if v in names:
            columns[v] = np.asarray(state["X"])[:, names.index(v)]
            continue
        if data is None or v not in data.columns:
            raise MethodIncompatibility(
                f"ordinal_gof: {v!r} is neither a regressor of the fit nor a "
                "column of data=.",
                recovery_hint="Pass data= with the estimation frame.",
            )
        if not data.index.is_unique and len(data) != len(index):
            raise MethodIncompatibility(
                "ordinal_gof: data= has a repeated index and cannot be matched to "
                "the estimation sample.",
                recovery_hint="reset_index() before fitting.",
            )
        col = data[v] if len(data) == len(index) else data[v].loc[index]
        columns[v] = pd.factorize(col.to_numpy(), sort=True)[0]
    return pd.DataFrame(columns)


def _pulkstenis(
    state: Dict[str, Any],
    score: np.ndarray,
    y: np.ndarray,
    P: np.ndarray,
    categories: List[Any],
    cats: List[str],
    data: Optional[pd.DataFrame],
    n_terms: Optional[int],
    tests: List[str],
) -> Dict[str, Dict[str, Any]]:
    frame = _pattern_columns(state, cats, data)
    pattern = frame.groupby(cats, sort=True).ngroup().to_numpy()
    n_patterns = int(pattern.max()) + 1
    middle = pd.Series(score).groupby(pattern).median().to_numpy()[pattern]
    upper = score > middle
    cell = 2 * pattern + upper
    occupied, cell = np.unique(cell, return_inverse=True)
    if len(occupied) < 2 * n_patterns:
        raise DataInsufficient(
            "ordinal_gof: the fitted score does not vary within a covariate "
            "pattern, so it cannot be split at its median.",
            recovery_hint="The Pulkstenis-Robinson tests need a continuous "
            "regressor besides the categorical ones.",
        )
    observed, expected = _counts(cell, y, P)
    _warn_sparse(expected, "Pulkstenis-Robinson")
    J = P.shape[1]
    k = (
        sum(_n_terms(state["names"], v) for v in cats)
        if n_terms is None
        else int(n_terms)
    )
    df = (2 * n_patterns - 1) * (J - 1) - k - 1
    if df < 1:
        raise DataInsufficient(
            f"ordinal_gof: {n_patterns} covariate pattern(s) leave {df} degrees of "
            "freedom for the Pulkstenis-Robinson tests.",
            recovery_hint="Use more categorical covariates.",
        )
    index = [f"{o // 2 + 1}{'b' if o % 2 else 'a'}" for o in occupied]
    tables = _tables(observed, expected, categories, index)
    values = {
        "pulkstenis_chi2": ((observed - expected) ** 2 / expected).sum(),
        "pulkstenis_deviance": 2.0
        * (special.xlogy(observed, observed) - special.xlogy(observed, expected)).sum(),
    }
    return {
        name: {
            "statistic": float(v),
            "df": df,
            "pvalue": float(stats.chi2.sf(v, df)),
            **tables,
        }
        for name, v in values.items()
        if name in tests
    }
