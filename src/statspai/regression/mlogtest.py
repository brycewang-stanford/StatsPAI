"""``sp.mlogtest``: tests after a multinomial logit (SPost ``mlogtest``)."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._dict_result import DictResult
from ..core._joint_wald import wald_or_drop
from ..exceptions import MethodIncompatibility

__all__ = ["MlogTestResult", "mlogtest"]

_TESTS = ("wald", "lr", "combine", "lrcombine", "hausman", "suest", "smhsiao")
_GROUPS = {"all": _TESTS, "iia": ("hausman", "suest", "smhsiao")}
#: Tests built on a likelihood ratio or on the model-based covariance; they
#: have no meaning after a pseudolikelihood fit.
_NEED_OIM = ("lr", "lrcombine", "hausman", "smhsiao")
_TITLES = {
    "wald": "Wald tests that all coefficients of a regressor are 0",
    "lr": "LR tests that all coefficients of a regressor are 0",
    "combine": "Wald tests that two outcomes can be combined",
    "lrcombine": "LR tests that two outcomes can be combined",
    "hausman": "Hausman tests of IIA",
    "suest": "suest-based Hausman tests of IIA",
    "smhsiao": "Small-Hsiao tests of IIA",
}


class MlogTestResult(DictResult):
    """Result of :func:`mlogtest`: one table per test.

    A ``dict`` from the test's name to a DataFrame with the columns ``term``
    (the regressor, the pair of outcomes or the outcome left out), ``chi2``,
    ``df`` and ``pvalue``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=400)})
    >>> d["y"] = np.digitize(d.x + rng.logistic(size=400), [-1, 1])
    >>> tests = sp.mlogtest(sp.mlogit("y ~ x", data=d), test="combine")
    >>> len(tests["combine"])
    3
    >>> list(tests.tidy().columns)
    ['test', 'term', 'chi2', 'df', 'pvalue']
    """

    _title: ClassVar[str] = "Tests for the multinomial logit model"

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """All tables stacked, with the test's name in the first column."""
        parts = [
            frame[["term", "chi2", "df", "pvalue"]].assign(test=name)
            for name, frame in self.items()
            if isinstance(frame, pd.DataFrame)
        ]
        cols = ["test", "term", "chi2", "df", "pvalue"]
        return pd.concat(parts, ignore_index=True)[cols]

    def summary(self) -> str:
        lines = [self._title, "=" * 60]
        for name, frame in self.items():
            if isinstance(frame, pd.DataFrame):
                lines += ["", _TITLES.get(name, name) + ":"]
                lines.append(frame.to_string(index=False, float_format="%.3f"))
        return "\n".join(lines)


def _table(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["df"] = frame["df"].astype(int)
    return frame


def _term_sets(
    state: Dict[str, Any],
    variables: Union[str, Sequence[str], None],
    sets: Optional[Mapping[str, Sequence[str]]],
) -> Dict[str, List[int]]:
    """Positions in the design of each regressor (or set) to test."""
    names = list(state["names"])
    slopes = [v for v in names if v != "_cons"]
    if variables is None:
        wanted = list(slopes)
    else:
        wanted = [variables] if isinstance(variables, str) else list(variables)
    out = {str(v): [v] for v in wanted}
    out.update({str(k): list(v) for k, v in (sets or {}).items()})
    unknown = sorted({v for vs in out.values() for v in vs if v not in slopes})
    if unknown or not out:
        raise MethodIncompatibility(
            f"mlogtest: {unknown or 'no term'} is not a regressor of the model.",
            recovery_hint=f"The regressors are {slopes}.",
        )
    return {label: [names.index(v) for v in vs] for label, vs in out.items()}


def _wald_rows(
    state: Dict[str, Any], R: np.ndarray, what: str
) -> Tuple[float, int, float]:
    d = R @ state["theta"]
    V = R @ state["vcov"] @ R.T
    chi2, df, _ = wald_or_drop(d, V, f"sp.mlogtest: the Wald test of {what}")
    return chi2, df, float(stats.chi2.sf(chi2, df))


def _variable_tests(
    state: Dict[str, Any], kind: str, sets: Dict[str, List[int]]
) -> pd.DataFrame:
    from ._ml_newton import mlogit_newton

    J, k, X = state["J"], state["X"].shape[1], state["X"]
    rows = []
    for label, cols in sets.items():
        if kind == "wald":
            pos = [m * k + c for m in range(J - 1) for c in cols]
            chi2, df, p = _wald_rows(state, np.eye((J - 1) * k)[pos], label)
        else:
            keep = [c for c in range(k) if c not in cols]
            fit = mlogit_newton(
                X[:, keep], state["y"], J, state["base"], maxiter=200, tol=1e-9
            )
            chi2, df = 2.0 * (state["ll"] - fit[1]), (J - 1) * len(cols)
            p = float(stats.chi2.sf(chi2, df))
        rows.append({"term": label, "chi2": chi2, "df": df, "pvalue": p})
    return _table(rows)


def _combine_tests(state: Dict[str, Any], kind: str) -> pd.DataFrame:
    from ._ml_engine import newton_maximise, restricted_derivatives
    from ._ml_newton import mlogit_derivatives

    J, k, base = state["J"], state["X"].shape[1], state["base"]
    slopes = [c for c, v in enumerate(state["names"]) if v != "_cons"]
    non_base = [j for j in range(J) if j != base]
    _, derivs = mlogit_derivatives(state["X"], state["y"], J, base)
    eye = np.eye((J - 1) * k)
    rows = []
    for a in range(J):
        for b in range(a + 1, J):
            R = np.zeros((len(slopes), (J - 1) * k))
            for j, sign in ((a, 1.0), (b, -1.0)):
                if j != base:
                    at = non_base.index(j) * k
                    R += sign * eye[[at + c for c in slopes]]
            if kind == "combine":
                chi2, df, p = _wald_rows(state, R, "combining two outcomes")
            else:
                _, _, vt = np.linalg.svd(R)
                N = vt[len(slopes) :].T
                fit = newton_maximise(
                    restricted_derivatives(derivs, np.zeros((J - 1) * k), N),
                    np.zeros(N.shape[1]),
                    who="mlogtest",
                )
                chi2, df = 2.0 * (state["ll"] - fit.ll), len(slopes)
                p = float(stats.chi2.sf(chi2, df))
            cats = state["categories"]
            rows.append(
                {
                    "term": f"{cats[a]} & {cats[b]}",
                    "outcome1": cats[a],
                    "outcome2": cats[b],
                    "chi2": chi2,
                    "df": df,
                    "pvalue": p,
                }
            )
    return _table(rows)


def mlogtest(
    result: Any,
    test: Union[str, Sequence[str]] = "all",
    variables: Union[str, Sequence[str], None] = None,
    sets: Optional[Mapping[str, Sequence[str]]] = None,
    split: Any = None,
    seed: Optional[int] = 0,
) -> MlogTestResult:
    """
    Tests after a multinomial logit: regressors, combining outcomes, IIA.

    The tests of SPost's ``mlogtest`` (Long and Freese) for an
    :func:`sp.mlogit` fit.

    Parameters
    ----------
    result : EconometricResults
        An ``sp.mlogit`` fit without ``constraints=``.
    test : str or list of str, default "all"
        ``"wald"`` / ``"lr"``: all coefficients of a regressor (or of a set
        of regressors) are zero. ``"combine"`` / ``"lrcombine"``: two outcomes
        have the same slopes, so they can be merged (Wald, and likelihood
        ratio against the model with that cross-equation constraint).
        ``"hausman"``, ``"suest"``, ``"smhsiao"``: independence of irrelevant
        alternatives, leaving out each outcome in turn, the base category
        included. ``"iia"`` runs the last three, ``"all"`` every test.
    variables : str or list of str, optional
        Regressors to test with ``"wald"`` / ``"lr"``. Default: each one.
    sets : dict, optional
        Extra joint tests, ``{"education": ["educ2", "educ3"]}`` (the
        ``set()`` option of ``mlogtest``).
    split : Series or array, optional
        For ``"smhsiao"``: 0/1 values that fix the two half-samples, the
        smaller value being the first half. A Series is aligned on the index
        of the data; an array is in estimation order. Default: a random
        half of the rows. One split serves every outcome.
    seed : int or None, default 0
        Seed of the random halves.

    Returns
    -------
    MlogTestResult
        A ``dict`` of DataFrames, one per test, with ``term``, ``chi2``,
        ``df`` and ``pvalue``; ``.tidy()`` stacks them.

    Notes
    -----
    The Hausman statistic uses the generalised inverse of the difference of
    two covariance matrices, with the rank as its degrees of freedom (Stata's
    ``hausman``: singular values below ``p * 1e-9`` times the largest count
    as zero). The difference need not be positive definite in a sample, and
    the statistic can be negative; its p-value is then missing. ``"suest"``
    compares the same coefficients with their joint sandwich covariance and
    does not have this problem.

    The Small-Hsiao statistic depends on the random split; repeat it with
    other seeds before reading much into one value. SPost's
    ``smhsiao`` splits on ``runiform() < .5``; pass those halves in ``split=``
    to reproduce it.

    After a robust or clustered fit only ``"wald"``, ``"combine"`` and
    ``"suest"`` are available: the others need a likelihood.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n)})
    >>> u = np.column_stack([np.zeros(n), d.x, 0.5 * d.w]) + rng.gumbel(size=(n, 3))
    >>> d["y"] = u.argmax(axis=1)
    >>> fit = sp.mlogit("y ~ x + w", data=d)
    >>> res = sp.mlogtest(fit, test=["wald", "lrcombine"])
    >>> list(res["wald"]["df"])
    [2, 2]
    >>> len(res["lrcombine"])
    3

    References
    ----------
    [@hausman1984specification], [@small1985multinomial]
    """
    state = getattr(result, "_mlogit_state", None)
    if state is None:
        raise MethodIncompatibility(
            "mlogtest: the argument is not an sp.mlogit fit.",
            recovery_hint="Fit the model with sp.mlogit first.",
        )
    if state["constrained"]:
        raise MethodIncompatibility(
            "mlogtest: the fit was estimated with constraints=.",
            recovery_hint="Fit the unconstrained model, or compare the two "
            "fits with sp.lrtest.",
        )
    asked = [test] if isinstance(test, str) else list(test)
    tests: List[str] = []
    for t in asked:
        key = str(t).lower()
        if key not in _TESTS and key not in _GROUPS:
            raise MethodIncompatibility(
                f"mlogtest: test={t!r} is not available.",
                recovery_hint=f"Use one of {list(_TESTS) + list(_GROUPS)}.",
            )
        tests += [v for v in _GROUPS.get(key, (key,)) if v not in tests]
    iia_tests = [t for t in tests if t in _GROUPS["iia"]]
    if state["kind"] != "nonrobust":
        refused = [t for t in tests if t in _NEED_OIM]
        if refused and "all" not in asked and "iia" not in asked:
            raise MethodIncompatibility(
                f"mlogtest: {refused} need the model-based covariance; this fit "
                f"reports {state['kind']} standard errors.",
                recovery_hint="Use 'wald', 'combine' or 'suest', or refit "
                "without vce=.",
            )
        tests = [t for t in tests if t not in _NEED_OIM]
    if state["J"] < 3 and iia_tests:
        if set(asked) & set(iia_tests) or "iia" in asked:
            raise MethodIncompatibility(
                "mlogtest: a test of IIA needs at least three outcomes.",
                recovery_hint="With two outcomes the model is a binary logit.",
            )
        tests = [t for t in tests if t not in iia_tests]

    from ._mlogit_iia import hausman_tests, small_hsiao_tests, suest_tests

    if isinstance(split, pd.Series):
        split = split.reindex(state["sample_index"]).to_numpy()
    out: Dict[str, pd.DataFrame] = {}
    for t in tests:
        if t in ("wald", "lr"):
            out[t] = _variable_tests(state, t, _term_sets(state, variables, sets))
        elif t in ("combine", "lrcombine"):
            out[t] = _combine_tests(state, t)
        else:
            if t == "hausman":
                got = hausman_tests(state)[0]
            elif t == "suest":
                got = suest_tests(state)
            else:
                got = small_hsiao_tests(state, split, seed)
            out[t] = _table([{"term": str(c), **v} for c, v in got.items()])
    return MlogTestResult(out)
