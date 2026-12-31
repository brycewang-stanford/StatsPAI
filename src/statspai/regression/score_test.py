"""``sp.score_test``: score (LM) tests after a conditional or mixed logit."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._dict_result import DictResult
from ..exceptions import MethodIncompatibility, NumericalInstability
from ._choice_data import to_cube
from ._score_models import clogit_derivatives, mixing_scores, nested_loglik

__all__ = ["ScoreTestResult", "score_test"]


class ScoreTestResult(DictResult):
    """Result of :func:`score_test`.

    A ``dict`` with ``statistic``, ``df``, ``pvalue``, ``alternative``,
    ``terms`` (the parameters that are zero, or one, under the null) and
    ``information``.

    Examples
    --------
    >>> from statspai.regression.score_test import ScoreTestResult
    >>> r = ScoreTestResult(statistic=4.0, df=1, pvalue=0.0455)
    >>> r.statistic
    4.0
    """

    _title: ClassVar[str] = "Score (LM) test"


class _Evaluation(NamedTuple):
    """The larger model at the restricted estimate."""

    scores: np.ndarray  #: one row per independent unit
    hessian: Optional[np.ndarray]
    terms: List[str]
    label: str


class _Cases(NamedTuple):
    X: np.ndarray
    present: np.ndarray
    chosen: np.ndarray
    levels: List[Any]
    rows: np.ndarray  #: rows of the clogit sample in use
    case: np.ndarray
    slot: np.ndarray


def _bad(message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"score_test: {message}", recovery_hint=hint)


def _aligned(
    data: Optional[pd.DataFrame],
    cols: Sequence[str],
    index: pd.Index,
    state: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Columns of the caller's frame on the rows of the estimation sample.

    With the ``state`` of a clogit fit the outcome and the case on those rows
    must be those of the fit: a frame that was sorted and re-labelled has the
    same labels on other rows.
    """
    if data is None:
        raise _bad(
            f"{list(cols)} must be read from the data.",
            "Pass data= with the frame the model was fitted on.",
        )
    missing = [c for c in cols if c not in data.columns]
    if missing:
        from ..exceptions import ColumnNotFound

        raise ColumnNotFound.from_missing(
            missing, list(data.columns), context="score_test"
        )
    if len(data) == len(index) and data.index.equals(index):
        out = data[list(cols)]
    elif data.index.is_unique and index.isin(data.index).all():
        out = data.loc[index, list(cols)]
    else:
        raise _bad(
            "data= cannot be matched to the estimation sample by its index.",
            "Pass the frame the model was fitted on.",
        )
    if state is not None:
        for name, fitted in (("y_name", "y"), ("case_name", "case")):
            column = state.get(name)
            if column not in data.columns:
                continue
            values = data[column]
            if data.index.is_unique:
                values = values.loc[out.index]
            if not np.array_equal(values.to_numpy(), np.asarray(state[fitted])):
                raise _bad(
                    "the rows of data= are not in the order of the fit.",
                    "Pass the frame the model was fitted on, with the index "
                    "labels it had then.",
                )
    if out.isna().any().any():
        raise _bad(
            "a variable is missing on part of the estimation sample.",
            "Fit the restricted model on the complete rows first: both models "
            "must use the same sample.",
        )
    return out


def _clogit_cases(state: Dict[str, Any], alt: Optional[pd.Series]) -> _Cases:
    """Case-by-alternative arrays of the informative cases of a clogit fit."""
    y = np.asarray(state["y"]) != 0
    code = pd.factorize(state["case"], sort=True)[0]
    n_pos = np.bincount(code, weights=y.astype(float))
    size = np.bincount(code)
    if np.any((n_pos > 1) & (n_pos < size)):
        raise _bad(
            "a group has several positive outcomes.",
            "The tests are for one choice per case.",
        )
    keep = np.flatnonzero(((n_pos == 1) & (size > 1))[code])
    code = pd.factorize(code[keep], sort=True)[0]
    if alt is None:
        slot = pd.Series(code).groupby(code).cumcount().to_numpy()
        levels: List[Any] = list(range(int(slot.max()) + 1))
    else:
        slot, values = pd.factorize(np.asarray(alt)[keep], sort=True)
        levels = list(values)
        if pd.DataFrame({"c": code, "a": slot}).duplicated().any():
            raise _bad(
                "an alternative appears twice within a case.",
                "Each case needs one row per alternative.",
            )
    n, J = int(code.max()) + 1, len(levels)
    present = np.zeros((n, J), bool)
    present[code, slot] = True
    chosen = np.zeros(n, int)
    picked = y[keep]
    chosen[code[picked]] = slot[picked]
    X = to_cube(np.asarray(state["X"], dtype=float)[keep], code, slot, n, J)
    return _Cases(X, present, chosen, levels, keep, code, slot)


def _probabilities(b: np.ndarray, X: np.ndarray, present: np.ndarray) -> np.ndarray:
    V = np.where(present, X @ b, -np.inf)
    e = np.exp(V - V.max(axis=1, keepdims=True))
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def _test_heteroskedastic(
    b: np.ndarray, cs: _Cases, n_points: Optional[int]
) -> _Evaluation:
    from ._hev_likelihood import HevProblem, hev_derivatives

    # which scale is fixed at one does not matter: the overall scale is
    # already a direction of b
    free = list(range(1, len(cs.levels)))
    if len(free) < 2:
        raise _bad(
            "equal error scales cannot be tested with two alternatives.",
            "Only the sum of the two variances matters.",
        )
    problem = HevProblem(cs.X, cs.present, cs.chosen, free, n_points)
    _, S, H = hev_derivatives(np.r_[b, np.ones(len(free))], problem)
    terms = [f"scale:{cs.levels[j]} = 1" for j in free]
    return _Evaluation(S, H, terms, "one error scale per alternative")


def _test_nests(
    b: np.ndarray, cs: _Cases, nests: Mapping[Any, Sequence[Any]], common: bool
) -> _Evaluation:
    from ._optim_helpers import ml_scores_hessian

    labels = list(nests)
    nest_of = np.full(len(cs.levels), -1)
    for m, name in enumerate(labels):
        members = [nests[name]] if isinstance(nests[name], str) else list(nests[name])
        for a in members:
            if a not in cs.levels:
                raise _bad(
                    f"nest {name!r} has {a!r}, which is not an alternative.",
                    f"The alternatives are {cs.levels}.",
                )
            j = cs.levels.index(a)
            if nest_of[j] >= 0:
                raise _bad(
                    f"alternative {a!r} is in two nests.",
                    "Nests do not overlap.",
                )
            nest_of[j] = m
    if np.any(nest_of < 0):
        out = [cs.levels[j] for j in np.flatnonzero(nest_of < 0)]
        raise _bad(f"alternative(s) {out} are in no nest.", "Give every one a nest.")
    multi = [m for m in range(len(labels)) if (nest_of == m).sum() > 1]
    if not multi or (len(labels) == 1):
        raise _bad(
            "these nests are the conditional logit.",
            "Use at least two nests, one of them with two alternatives.",
        )
    own = np.full(len(labels), -1)
    for pos, m in enumerate(multi):
        own[m] = 0 if common else pos
    n_lam = 1 if common else len(multi)
    K = len(b)

    def loglik(theta: np.ndarray) -> np.ndarray:
        return nested_loglik(
            theta[:K], theta[K:], cs.X, cs.present, cs.chosen, nest_of, own
        )

    S, H = ml_scores_hessian(loglik, np.r_[b, np.ones(n_lam)])
    terms = ["lambda = 1"] if common else [f"lambda:{labels[m]} = 1" for m in multi]
    return _Evaluation(S, H, terms, "nested logit")


def _test_mixing(
    b: np.ndarray,
    cs: _Cases,
    names: List[str],
    random: List[str],
    correlated: bool,
    person: np.ndarray,
) -> _Evaluation:
    where = [names.index(v) for v in random]
    pairs = [(k, k) for k in where]
    if correlated:
        pairs += [(k, m) for i, k in enumerate(where) for m in where[i + 1 :]]
    _, S, _ = clogit_derivatives(b, cs.X, cs.present, cs.chosen)
    prob = _probabilities(b, cs.X, cs.present)
    extra = mixing_scores(S, cs.X, prob, pairs, person)
    base = np.zeros((int(person.max()) + 1, S.shape[1]))
    np.add.at(base, person, S)
    H = None
    if len(np.unique(person)) == len(person):
        # one choice per person: the artificial variables of McFadden and
        # Train, whose information is that of a conditional logit
        mean = np.einsum("nj,njk->nk", prob, cs.X)
        D = cs.X - mean[:, None, :]
        Z = np.stack(
            [D[:, :, k] * D[:, :, m] * (0.5 if k == m else 1.0) for k, m in pairs], -1
        )
        Z[~cs.present] = 0.0
        both = np.concatenate([cs.X, Z], axis=2)
        _, _, H = clogit_derivatives(
            np.r_[b, np.zeros(len(pairs))], both, cs.present, cs.chosen
        )
    terms = [
        f"var({names[k]}) = 0" if k == m else f"cov({names[k]},{names[m]}) = 0"
        for k, m in pairs
    ]
    return _Evaluation(np.hstack([base, extra]), H, terms, "random coefficients")


def _clogit_evaluation(
    state: Dict[str, Any], data: Optional[pd.DataFrame], opts: Dict[str, Any]
) -> _Evaluation:
    b = np.asarray(state["theta"], dtype=float)
    names = list(state["names"])
    alt = state["alt"]
    if opts["alt"] is not None:
        alt = _aligned(data, [opts["alt"]], state["index"], state)[opts["alt"]]
    if (opts["heteroskedastic"] or opts["nests"] is not None) and alt is None:
        raise _bad(
            "this alternative needs to know which alternative each row is.",
            "Pass alt= with data=, or fit sp.clogit(alt=...).",
        )
    cs = _clogit_cases(state, alt)
    if opts["add"] is not None:
        Z = _aligned(data, opts["add"], state["index"], state).to_numpy(dtype=float)
        n, J = cs.present.shape
        cube = to_cube(Z[cs.rows], cs.case, cs.slot, n, J)
        _, S, H = clogit_derivatives(
            np.r_[b, np.zeros(Z.shape[1])],
            np.concatenate([cs.X, cube], axis=2),
            cs.present,
            cs.chosen,
        )
        terms = [f"{v} = 0" for v in opts["add"]]
        return _Evaluation(S, H, terms, "additional regressors")
    if opts["heteroskedastic"]:
        return _test_heteroskedastic(b, cs, opts["n_points"])
    if opts["nests"] is not None:
        return _test_nests(b, cs, opts["nests"], opts["common_nest"])
    unknown = [v for v in opts["random"] if v not in names]
    if unknown:
        raise _bad(
            f"random= names {unknown}, not regressors of the fit.",
            f"The regressors are {names}.",
        )
    n_cases = cs.X.shape[0]
    person = np.arange(n_cases)
    if opts["id"] is not None:
        ids = _aligned(data, [opts["id"]], state["index"], state)[opts["id"]]
        codes = pd.factorize(ids.to_numpy()[cs.rows])[0]
        person[cs.case] = codes
        if np.any(person[cs.case] != codes):
            raise _bad("a case belongs to two people.", "Check id=.")
    if opts["at_sd"] is not None:
        from ._score_simulated import simulate_from_clogit

        S, terms = simulate_from_clogit(b, cs, names, person, opts)
        return _Evaluation(S, None, terms, "random coefficients (simulated)")
    return _test_mixing(b, cs, names, opts["random"], opts["correlated"], person)


def _statistic(ev: _Evaluation, information: str) -> float:
    g = ev.scores.sum(axis=0)
    if information == "opg":
        info = ev.scores.T @ ev.scores
    elif ev.hessian is None:
        raise _bad(
            "information='hessian' is not available for this alternative.",
            "Use information='opg'.",
        )
    else:
        info = -0.5 * (ev.hessian + ev.hessian.T)
    d = np.sqrt(np.maximum(np.abs(np.diag(info)), 1e-300))
    A = info / np.outer(d, d)
    w = np.linalg.eigvalsh(A)
    if w.min() <= 1e-10 * max(1.0, float(w.max())):
        raise NumericalInstability(
            "score_test: the information matrix of the larger model is "
            "singular or not positive definite at the restricted estimate.",
            recovery_hint="A tested variable is a combination of the "
            "regressors, or use information='opg'.",
            diagnostics={"smallest_scaled_eigenvalue": float(w.min())},
        )
    return float((g / d) @ np.linalg.solve(A, g / d))


def score_test(
    result: Any,
    data: Optional[pd.DataFrame] = None,
    *,
    add: Optional[Sequence[str]] = None,
    random: Optional[Sequence[str]] = None,
    correlated: bool = False,
    heteroskedastic: bool = False,
    nests: Optional[Mapping[Any, Sequence[Any]]] = None,
    common_nest: bool = False,
    alt: Optional[str] = None,
    id: Optional[str] = None,
    information: str = "opg",
    n_points: Optional[int] = None,
    at_sd: Optional[float] = None,
    n_draws: int = 100,
    halton_burn: int = 15,
    opg_by: str = "person",
) -> ScoreTestResult:
    """
    Score (Lagrange multiplier) test of a choice model against a larger one.

    Only the smaller model is estimated. After :func:`sp.clogit` the larger
    model can add regressors, error scales by alternative
    (:func:`sp.hevlogit`), nests (:func:`sp.nlogit`) or random coefficients
    (:func:`sp.mixlogit`); after :func:`sp.mixlogit` it can add regressors,
    further random coefficients or their correlation. Counterpart of R
    ``mlogit::scoretest``.

    Parameters
    ----------
    result : EconometricResults
        A fit of :func:`sp.clogit` (one choice per case) or
        :func:`sp.mixlogit`.
    data : pd.DataFrame, optional
        The frame the model was fitted on; needed by ``add``, ``alt`` and
        ``id``.
    add : list of str, optional
        Columns of ``data``: their coefficients are zero under the null.
    random : list of str, optional
        Regressors whose coefficients vary over people under the alternative.
    correlated : bool, default False
        With ``random`` after ``clogit``: test the covariances too. After
        ``mixlogit``: test that independent random coefficients are
        uncorrelated.
    heteroskedastic : bool, default False
        One error scale per alternative.
    nests : mapping, optional
        Name of the nest to its alternatives; the null is that every
        dissimilarity parameter is one. Nests with one alternative have none.
    common_nest : bool, default False
        One dissimilarity parameter for all nests.
    alt : str, optional
        Alternative identifier in ``data``; not needed after
        ``sp.clogit(alt=...)``.
    id : str, optional
        Person identifier in ``data`` when people make several choices and
        ``random`` is tested after ``clogit``.
    information : {'opg', 'hessian'}, default 'opg'
        Estimate of the information matrix: outer product of the scores or
        minus the Hessian. The outer product tends to reject too often in
        small samples. R ``scoretest`` uses it for the error structures and
        the random coefficients, and the Hessian for additional regressors.
    n_points : int, optional
        Gauss-Laguerre points of the heteroskedastic model; default an
        accurate rule, ``40`` for R ``mlogit``.
    at_sd : float, optional
        Default ``None``: ``random`` is tested through the score of the
        variance, which needs no draws of its own. A number evaluates the
        simulated score with the tested standard deviations (or every entry
        of the Cholesky factor) at that value instead;
        ``at_sd=0.1, n_draws=40, halton_burn=99, opg_by='situation'`` is what
        R ``scoretest(..., rpar=, halton = NA)`` does.
    n_draws : int, default 100
        Halton draws with ``at_sd``.
    halton_burn : int, default 15
        Leading Halton points dropped with ``at_sd``.
    opg_by : {'person', 'situation'}, default 'person'
        Unit of the outer product when scores are simulated for people with
        several choices. Choices of one person are dependent under the
        alternative, so ``'person'`` is the valid one; ``'situation'`` is R's.

    Returns
    -------
    ScoreTestResult
        ``statistic``, ``df``, ``pvalue``, ``terms``, ``alternative``,
        ``information``.

    Notes
    -----
    The statistic is ``g' I^{-1} g`` with ``g`` the score of the larger model
    at the estimates of the smaller one. The score of a standard deviation is
    identically zero where the standard deviation is zero, so the hypothesis
    of no random coefficient is tested through the variance, whose score is
    not. For one choice per person that is the test of McFadden and Train on
    the artificial variables ``(x - mean)^2 / 2``, the mean taken over the
    choice set with the estimated probabilities; ``information='hessian'``
    then gives the score form of their test. The variance is at the boundary
    of its range, so the chi-squared p-value is conservative for a one-sided
    alternative.

    R evaluates the score at a standard deviation of 0.1 rather than at the
    null, so its statistic depends on the units of the regressor and on the
    draws; see ``at_sd``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(n), 3),
    ...                   "mode": np.tile(["a", "b", "c"], n),
    ...                   "cost": rng.normal(size=3 * n),
    ...                   "time": rng.normal(size=3 * n)})
    >>> u = -d.cost - 0.4 * d.time + rng.gumbel(size=3 * n)
    >>> d["choice"] = (u == u.groupby(d.id).transform("max")).astype(int)
    >>> fit = sp.clogit("choice ~ cost", data=d, group="id", alt="mode")
    >>> sp.score_test(fit, d, add=["time"])["pvalue"] < 0.01
    True
    >>> sp.score_test(fit, heteroskedastic=True)["df"]
    2

    References
    ----------
    [@mcfadden2000mixed], [@train2009discrete]
    """
    state = getattr(result, "_score_state", None)
    if state is None:
        raise _bad(
            f"no score test is available after {type(result).__name__} from this "
            "estimator.",
            "Fit sp.clogit or sp.mixlogit.",
        )
    if information not in ("opg", "hessian"):
        raise _bad(
            f"information={information!r} is not available.",
            "Use 'opg' or 'hessian'.",
        )
    if opg_by not in ("person", "situation"):
        raise _bad(
            f"opg_by={opg_by!r} is not available.", "Use 'person' or 'situation'."
        )

    def as_list(v: Optional[Sequence[str]]) -> Optional[List[str]]:
        return None if v is None else ([v] if isinstance(v, str) else list(v))

    add, random = as_list(add), as_list(random)
    after_mixed = state["kind"] == "mixlogit"
    asked = {
        "add": bool(add),
        "random": bool(random),
        "heteroskedastic": heteroskedastic,
        "nests": nests is not None,
        "correlated": correlated and after_mixed,
    }
    chosen = [k for k, v in asked.items() if v]
    if len(chosen) != 1:
        raise _bad(
            f"state one alternative; got {chosen or 'none'}.",
            "Give one of add=, random=, heteroskedastic=True, nests= or, after "
            "sp.mixlogit, correlated=True.",
        )
    opts: Dict[str, Any] = {
        "add": add,
        "random": random,
        "correlated": correlated,
        "heteroskedastic": heteroskedastic,
        "nests": nests,
        "common_nest": common_nest,
        "alt": alt,
        "id": id,
        "n_points": n_points,
        "at_sd": at_sd,
        "n_draws": n_draws,
        "halton_burn": halton_burn,
        "opg_by": opg_by,
    }
    if after_mixed:
        if heteroskedastic or nests is not None:
            raise _bad(
                "after sp.mixlogit the alternatives are add=, random= and "
                "correlated=True.",
                "Test the error structure after sp.clogit.",
            )
        from ._score_simulated import simulate_from_mixed

        extra = None
        if add:
            design = state["design"]
            if data is None or len(data) != len(design["order"]):
                raise _bad(
                    "add= needs data=, the frame the model was fitted on.",
                    "Pass data=.",
                )
            extra = _aligned(data, add, data.index).to_numpy(dtype=float)
        S, terms, label = simulate_from_mixed(state, opts, extra)
        ev = _Evaluation(S, None, terms, label)
    else:
        ev = _clogit_evaluation(state, data, opts)
    stat = _statistic(ev, information)
    df = len(ev.terms)
    return ScoreTestResult(
        statistic=stat,
        df=df,
        pvalue=float(stats.chi2.sf(stat, df)),
        alternative=ev.label,
        terms=ev.terms,
        information=information,
        n_units=int(ev.scores.shape[0]),
    )
