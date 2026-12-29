"""Multinomial probit for choice data in long or wide form.

Each case chooses one of ``J`` alternatives; the utility of alternative
``j`` is ``x_ij'b + z_i'g_j + e_ij`` with jointly normal errors. Only
differences of utilities matter, so one alternative (``base``) fixes the
location and another (``scale``) fixes the scale: the model is written for
the ``J - 1`` errors differenced with the base, whose covariance has the
variance of the scale alternative set to 2. With independent errors of
variance one that covariance is ``I + 11'``, which is why 2 is the
normalisation (it is also Stata's).

A choice probability is a ``J - 1`` dimensional normal orthant
probability. It is written in the sequentially conditioned form of
Geweke, Hajivassiliou and Keane and then *integrated by Gauss-Legendre
quadrature* when there are at most four alternatives, so the likelihood is
a smooth deterministic function with no simulation noise and no seed. With
more alternatives the same recursion is averaged over Halton points, except
under independent errors, where the probability is a one-dimensional
integral evaluated by Gauss-Hermite quadrature (as Stata ``mprobit``).

References
----------
[@hansen2022econometrics]
"""

from __future__ import annotations

import functools
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._term_names import attach_constant_synonyms
from ..core._units import column_scales, unscale_matrix
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._mprobit_predict import bound_mprobit_predict, choice_effect
from ._mprobit_predict import covariance as _covariance
from ._mprobit_predict import difference_maps, long_design

__all__ = ["mprobit"]

_TINY = 1e-300


def _as_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _halton(n: int, dim: int) -> np.ndarray:
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    out = np.empty((n, dim))
    for d in range(dim):
        base, seq = primes[d], np.zeros(n)
        index: np.ndarray = np.arange(11, n + 11, dtype=float)
        f = 1.0 / base
        while np.any(index > 0):
            seq += f * (index % base)
            index = np.floor(index / base)
            f /= base
        out[:, d] = seq
    return out


def _nodes(dim: int, n_points: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Points in the unit cube of ``dim`` dimensions and their weights."""
    if dim == 0:
        return np.zeros((1, 0)), np.ones(1)
    if dim <= 2:
        m = int(n_points) if n_points else (32 if dim == 1 else 20)
        x: np.ndarray
        w: np.ndarray
        x, w = np.polynomial.legendre.leggauss(m)
        x, w = (x + 1.0) / 2.0, w / 2.0
        # The integrand has unbounded derivatives at the ends of the unit
        # interval (it goes through the normal quantile function). The
        # substitution u = s^3 (10 - 15 s + 6 s^2) has two vanishing
        # derivatives at both ends, which restores the fast convergence of
        # the Gauss rule: 24 points per dimension give 1e-7 where the plain
        # rule gives 1e-4.
        w = w * 30.0 * x**2 * (1.0 - x) ** 2
        x = x**3 * (10.0 - 15.0 * x + 6.0 * x**2)
        if dim == 1:
            return x[:, None], w
        grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
        return grid, np.outer(w, w).ravel()
    m = int(n_points) if n_points else 500
    return _halton(m, dim), np.full(m, 1.0 / m)


def _orthant(
    limits: np.ndarray, chol: np.ndarray, points: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """``P(w < limits)`` for ``w ~ N(0, chol chol')``, one row per case."""
    n, d = limits.shape
    a = limits[:, [0]] / chol[0, 0]
    prob = special.ndtr(a) * np.ones((1, len(weights)))
    if d == 1:
        return np.asarray(prob[:, 0])
    z = np.empty((d - 1, n, len(weights)))
    upper = prob
    for k in range(1, d):
        u = np.clip(points[None, :, k - 1] * upper, 1e-300, 1.0 - 1e-16)
        z[k - 1] = special.ndtri(u)
        mean = np.tensordot(chol[k, :k], z[:k], axes=(0, 0))
        upper = special.ndtr((limits[:, [k]] - mean) / chol[k, k])
        prob = prob * upper
    return np.asarray(prob @ weights)


def _independent_probability(
    V: np.ndarray, sd: np.ndarray, j: int, nodes: Tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """``P(alternative j)`` with independent errors, by 1-D quadrature.

    With ``e_k ~ N(0, sd_k^2)`` independent, ``j`` is chosen when
    ``V_j + e_j > V_k + e_k`` for every ``k``; conditioning on
    ``e_j = sd_j z`` gives
    ``P_j = int phi(z) prod_{k != j} Phi((V_j - V_k + sd_j z) / sd_k) dz``,
    a one-dimensional integral whatever the number of alternatives. It is
    evaluated by Gauss-Hermite quadrature (``nodes`` for the standard
    normal weight), the product in logs so far tails do not underflow.
    """
    z, w = nodes
    rest = [k for k in range(V.shape[1]) if k != j]
    arg = (
        V[:, [j]][:, :, None] - V[:, rest][:, :, None] + sd[j] * z[None, None, :]
    ) / sd[rest][None, :, None]
    return np.asarray(np.exp(special.log_ndtr(arg).sum(axis=1)) @ w)


def _hermite_nodes(m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite rule for ``E f(Z)``, ``Z ~ N(0, 1)``, ``m`` points."""
    z, w = np.polynomial.hermite_e.hermegauss(m)
    return z, w / np.sqrt(2.0 * np.pi)


def _start_vector(start: Any, names: List[str]) -> np.ndarray:
    """``start=`` in the order of ``names``."""
    if isinstance(start, (pd.Series, Mapping)):
        got = {str(k): v for k, v in dict(start).items()}
        missing = [v for v in names if v not in got]
        extra = [k for k in got if k not in names]
        if missing or extra:
            raise MethodIncompatibility(
                f"sp.mprobit: start= misses {missing} and has the unknown " f"{extra}.",
                recovery_hint=f"The parameters are {names}.",
            )
        out = np.array([got[v] for v in names], dtype=float)
    else:
        out = np.asarray(start, dtype=float).ravel()
    if out.size != len(names) or not np.all(np.isfinite(out)):
        raise MethodIncompatibility(
            f"sp.mprobit: start= needs {len(names)} finite values; got {out.size}.",
            recovery_hint=f"The parameters are {names}.",
        )
    return out


#: Columns of the long frame made from wide data: chosen, case, alternative.
_WIDE = ("__sp_chosen__", "__sp_case__", "__sp_alternative__")


def _wide_to_long(
    data: pd.DataFrame,
    y: str,
    xs: List[str],
    zs: List[str],
    case_vars: Any,
    cluster: Optional[str],
    base: Any,
    constants: bool,
) -> Tuple[pd.DataFrame, pd.Index, Any]:
    """One row per case to one row per case and alternative.

    Returns the long frame (columns ``_WIDE``, the case variables and the
    cluster), the row labels of the cases that were kept, and the base
    alternative: the one given, or the most frequent outcome.
    """
    if xs:
        raise MethodIncompatibility(
            "sp.mprobit: x= holds regressors that vary over alternatives, which "
            "data with one row per case do not have.",
            recovery_hint="Put the regressors in case_vars=, or reshape the data "
            "to one row per case and alternative and give chid= and alt=.",
        )
    if not zs and not constants:
        raise MethodIncompatibility(
            "sp.mprobit: the model has no regressor and no constant.",
            recovery_hint="Give case_vars=, or constants=True.",
        )
    check_columns(
        data,
        {
            "y": y,
            "case_vars": case_vars if isinstance(case_vars, str) else zs,
            "cluster": cluster,
        },
        function="sp.mprobit",
    )
    kept = data[list(dict.fromkeys([y, *zs, *([cluster] if cluster else [])]))].dropna()
    outcome = kept[y]
    if pd.api.types.is_float_dtype(outcome) and (outcome % 1 == 0).all():
        # an integer code stored as float because of missing values
        outcome = outcome.astype("int64")
    if isinstance(outcome.dtype, pd.CategoricalDtype):
        outcome = outcome.astype(outcome.cat.categories.dtype)
    alts = sorted(pd.unique(outcome).tolist())
    if len(alts) > 50:
        raise MethodIncompatibility(
            f"sp.mprobit: y={y!r} has {len(alts)} distinct values, which is not "
            "a set of alternatives.",
            recovery_hint="y is the alternative each case chose. For long data "
            "give chid= and alt=.",
        )
    if base is None and alts:
        counts = outcome.value_counts()
        base = max(alts, key=lambda a: counts[a])  # the first of equal counts
    J, n = len(alts), len(kept)
    long = kept.iloc[np.repeat(np.arange(n), J)].reset_index(drop=True)
    long[_WIDE[1]] = np.repeat(np.arange(n), J)
    long[_WIDE[2]] = np.tile(np.asarray(alts, dtype=object), n)
    if all(isinstance(a, (int, np.integer)) for a in alts):
        long[_WIDE[2]] = long[_WIDE[2]].astype("int64")
    chosen = np.repeat(outcome.to_numpy(dtype=object), J)
    long[_WIDE[0]] = (chosen == np.tile(np.asarray(alts, dtype=object), n)).astype(int)
    return long, kept.index, base


@records_call("mprobit")
def mprobit(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str], None] = None,
    case_vars: Union[str, Sequence[str], None] = None,
    chid: Optional[str] = None,
    alt: Optional[str] = None,
    base: Optional[Any] = None,
    scale: Optional[Any] = None,
    correlation: Optional[Literal["unstructured", "independent"]] = None,
    stddev: Optional[Literal["heteroskedastic", "homoskedastic"]] = None,
    constants: bool = True,
    n_points: Optional[int] = None,
    alpha: float = 0.05,
    start: Union[Mapping[str, float], Sequence[float], pd.Series, None] = None,
    maxiter: int = 1000,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
) -> EconometricResults:
    """
    Multinomial probit choice model, by maximum likelihood.

    Parameters
    ----------
    data : pandas.DataFrame
        Long form, one row per case and alternative; or wide form, one row
        per case, when ``chid`` and ``alt`` are both left out.
    y : str
        Long form: 1 for the chosen alternative, 0 otherwise. Wide form: the
        alternative chosen, two or more distinct values.
    x : str or sequence of str, optional
        Regressors that vary over alternatives (one coefficient each). Long
        form only.
    case_vars : str or sequence of str, optional
        Regressors that are constant within a case (one coefficient per
        alternative but the base).
    chid : str, optional
        Case identifier. Give both ``chid`` and ``alt``, or neither.
    alt : str, optional
        The variable naming the alternatives.
    base : optional
        Alternative that fixes the location. Default: the first in sorted
        order; in wide form the most frequent outcome (the smallest of
        equally frequent ones), as Stata ``mprobit``.
    scale : optional
        Alternative that fixes the scale. Default: the first one that is
        not the base.
    correlation : {'unstructured', 'independent'}, optional
    stddev : {'heteroskedastic', 'homoskedastic'}, optional
        Defaults: ``'unstructured'`` and ``'heteroskedastic'`` in long form
        (Stata ``cmmprobit``), ``'independent'`` and ``'homoskedastic'`` in
        wide form (Stata ``mprobit``). Structure of the error covariance.
        ``('independent', 'homoskedastic')`` has no covariance parameter;
        ``('independent', 'heteroskedastic')`` estimates a standard
        deviation for each alternative but the base and the scale;
        ``('unstructured', 'heteroskedastic')`` estimates the whole
        covariance of the differenced errors.
    constants : bool, default True
        A constant for each alternative but the base.
    n_points : int, optional
        Quadrature points per dimension (default 32 with three
        alternatives, 20 with four), or the number of Halton points with
        five alternatives or more (default 500). With five alternatives or
        more and independent errors the probability is a one-dimensional
        integral and ``n_points`` is the number of Gauss-Hermite points
        (default 64); no simulation is involved.
    alpha : float, default 0.05
    start : mapping, Series or sequence of float, optional
        Starting values of every parameter, in the order and under the names
        of ``params`` (``earlier_fit.params`` can be passed as it is).
        Default: the independent model, then the covariance it implies.
    maxiter : int, default 1000
        Iterations of the search. ``maxiter=0`` evaluates the log likelihood,
        the probabilities and the information at ``start`` without moving
        (Stata ``from(b0, copy) iterate(0)``); ``model_info['converged']`` is
        then False.
    vce : {None, 'nonrobust', 'robust', 'cluster'}, optional
        ``None``: observed information. ``'robust'``: sandwich with the case
        as the unit, times ``N / (N - 1)``, as Stata ``mprobit`` /
        ``cmmprobit``.
    cluster : str, optional
        Cluster variable, constant within cases; factor ``G / (G - 1)``.

    Returns
    -------
    EconometricResults
        ``params``: the coefficients of ``x``, then ``<alt>:<var>`` and
        ``<alt>:_cons`` for each alternative but the base, then the
        covariance parameters (``lnl2_2``, ``l2_1``, ... the Cholesky
        factor of the differenced covariance as Stata's ``cmmprobit``
        names it, or ``lnsigma:<alt>``). ``model_info`` has
        ``covariance`` and ``correlation`` of the errors differenced with
        the base, the log likelihood and ``probabilities`` (cases by
        alternatives).

    Notes
    -----
    The observed information and the scores of the sandwich are finite
    differences of the log likelihood.

    The covariance parameters of an unstructured model are weakly
    identified in most data: large changes in them move the likelihood
    little. Check ``model_info['correlation']`` for values at the boundary
    before reading the coefficients.

    The wide form is the model of Stata ``mprobit``: every regressor is
    constant within a case, and the errors are independent standard normal.
    Without a regressor that varies over alternatives a free error covariance
    is hardly identified, so it has to be asked for.

    Stata's ``cmmprobit`` simulates the same probabilities (Hammersley
    points by default), so its estimates carry simulation error that
    shrinks with ``intpoints()``; with a few thousand points the two agree
    to two or three digits.

    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        covariates.

    .. versionchanged:: 1.68.0
        Data in wide form are accepted.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> long = pd.DataFrame({
    ...     "case": np.repeat(np.arange(n), 3),
    ...     "mode": np.tile(["bus", "car", "train"], n),
    ...     "cost": rng.normal(size=3 * n),
    ... })
    >>> u = -1.0 * long.cost + rng.normal(size=3 * n)
    >>> long["choice"] = (u == u.groupby(long.case).transform("max")).astype(int)
    >>> fit = sp.mprobit(long, y="choice", x="cost", chid="case", alt="mode",
    ...                  correlation="independent", stddev="homoskedastic")
    >>> bool(abs(fit.params["cost"] + 1.0) < 0.3)
    True

    One row per person, as Stata ``mprobit travel age, baseoutcome(1)``:

    >>> age = rng.normal(size=n)
    >>> v = np.column_stack([np.zeros(n), 0.8 * age, -0.5 * age])
    >>> wide = pd.DataFrame({"age": age})
    >>> wide["travel"] = 1 + (v + rng.normal(size=(n, 3))).argmax(axis=1)
    >>> fit = sp.mprobit(wide, y="travel", case_vars="age", base=1)
    >>> list(fit.params.index)
    ['2:age', '2:_cons', '3:age', '3:_cons']

    References
    ----------
    [@hansen2022econometrics]
    """
    xs, zs = _as_list(x), _as_list(case_vars)
    wide = chid is None and alt is None
    correlation = str(
        correlation or ("independent" if wide else "unstructured")
    ).lower()  # type: ignore[assignment]
    stddev = str(
        stddev or ("homoskedastic" if wide else "heteroskedastic")
    ).lower()  # type: ignore[assignment]
    structure = (correlation, stddev)
    allowed = (
        ("independent", "homoskedastic"),
        ("independent", "heteroskedastic"),
        ("unstructured", "heteroskedastic"),
    )
    if structure not in allowed:
        raise MethodIncompatibility(
            f"sp.mprobit: correlation={correlation!r} with stddev={stddev!r} "
            "is not available.",
            recovery_hint=f"Available combinations: {allowed}.",
        )
    if not wide and (chid is None or alt is None):
        raise MethodIncompatibility(
            "sp.mprobit: chid= (case identifier) and alt= (alternatives "
            "variable) go together; only one was given.",
            recovery_hint="Give both for long data (one row per case and "
            "alternative), neither for wide data (one row per case, y the "
            "alternative chosen).",
        )
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function="mprobit", supported=("nonrobust", "robust", "cluster")
    )
    if int(maxiter) < 0:
        raise MethodIncompatibility(
            f"sp.mprobit: maxiter={maxiter} is negative.",
            recovery_hint="Use 0 to evaluate the likelihood at start=.",
        )
    outcome, row_labels = y, None
    if wide:
        data, row_labels, base = _wide_to_long(
            data, y, xs, zs, case_vars, req.cluster, base, constants
        )
        y, chid, alt = _WIDE
    assert chid is not None and alt is not None
    cols = [y, chid, alt] + xs + zs + ([req.cluster] if req.cluster else [])
    check_columns(
        data,
        {
            "y": y,
            "chid": chid,
            "alt": alt,
            "x": x if isinstance(x, str) else xs,
            "case_vars": case_vars if isinstance(case_vars, str) else zs,
            "cluster": req.cluster,
        },
        function="sp.mprobit",
    )
    df = data[list(dict.fromkeys(cols))].dropna().sort_values([chid, alt])
    alts = sorted(pd.unique(df[alt]).tolist())
    J = len(alts)
    if J < 2:
        raise MethodIncompatibility(
            f"sp.mprobit: {J} alternative; a choice needs at least two.",
            recovery_hint="Check the alternatives variable and the sample.",
        )
    # Two alternatives are allowed, as in Stata mprobit: the model is the
    # probit with coefficients scaled by sqrt(2) (differenced variance 2)
    # and no covariance parameter.
    sizes = df.groupby(chid, sort=False)[alt].agg(["size", "nunique"])
    if not (sizes["size"].eq(J).all() and sizes["nunique"].eq(J).all()):
        raise MethodIncompatibility(
            "sp.mprobit: every case must list each of the "
            f"{J} alternatives exactly once.",
            recovery_hint="Drop the incomplete cases first.",
        )
    if row_labels is not None:
        sizes.index = row_labels
    n = len(sizes)
    Y = df[y].to_numpy(dtype=float).reshape(n, J)
    if not (np.all(np.isin(Y, (0.0, 1.0))) and np.all(Y.sum(axis=1) == 1.0)):
        raise MethodIncompatibility(
            f"sp.mprobit: y={y!r} must mark exactly one chosen alternative "
            "per case.",
            recovery_hint="y is 1 on the chosen row and 0 on the others.",
        )
    if base is None:
        base = alts[0]
    if base not in alts:
        raise MethodIncompatibility(
            f"sp.mprobit: base={base!r} is not an alternative.",
            recovery_hint=f"Alternatives: {alts}.",
        )
    others = [a for a in alts if a != base]
    if scale is None:
        scale = others[0]
    if scale not in others:
        raise MethodIncompatibility(
            f"sp.mprobit: scale={scale!r} has to be an alternative other "
            "than the base.",
            recovery_hint=f"Choose one of {others}.",
        )
    # the differenced errors, the scale alternative first
    order = [scale] + [a for a in others if a != scale]
    d = J - 1
    col_of = {a: alts.index(a) for a in alts}

    # d V / d beta, cases by alternatives by coefficients
    design = long_design(df, xs, zs, alts, base, constants)
    k_beta = design.shape[2]
    if structure == ("independent", "homoskedastic"):
        cov_names: List[str] = []
    elif structure == ("independent", "heteroskedastic"):
        cov_names = [f"lnsigma:{a}" for a in order[1:]]
    else:
        cov_names = [f"lnl{i + 1}_{i + 1}" for i in range(1, d)] + [
            f"l{i + 1}_{j + 1}" for i in range(1, d) for j in range(i)
        ]
    k_cov = len(cov_names)
    k_total = k_beta + k_cov
    # The search and the test of a singular information matrix are in
    # coefficient units: bring the regressors to a size near 1.
    raw_design = design
    s_x = column_scales(design.reshape(-1, k_beta))
    design = design / s_x
    if n <= k_total:
        raise DataInsufficient(
            f"sp.mprobit: {n} cases for {k_total} parameters.",
            recovery_hint="Use fewer regressors or a simpler covariance.",
        )
    names = (
        xs
        + [f"{a}:{v}" for a in others for v in zs + (["_cons"] if constants else [])]
        + cov_names
    )
    D = np.append(1.0 / s_x, np.ones(k_cov))
    given = None if start is None else _start_vector(start, names) / D
    chosen = np.argmax(Y, axis=1)
    fine = _nodes(d - 1, n_points)
    # a coarse rule carries the search; the fine one finishes it
    coarse = _nodes(d - 1, {0: None, 1: 16, 2: 12}.get(d - 1, 100))
    rule: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"now": coarse}
    # With five or more alternatives the GHK recursion needs Halton points
    # (simulation error, ~0.6 in the log likelihood of a 5-alternative
    # model). Independent errors need only a 1-D integral: exact quadrature
    # (Stata mprobit). Three or four alternatives keep the GHK rule, which
    # is already deterministic there.
    hermite_fine = _hermite_nodes(int(n_points) if n_points else 64)
    hermite_coarse = _hermite_nodes(24)
    one_dim = {"on": False}

    def use_one_dim(kind: Tuple[str, str]) -> None:
        one_dim["on"] = kind[0] == "independent" and d - 1 > 2

    def covariance(tail: np.ndarray, kind: Tuple[str, str]) -> np.ndarray:
        """Covariance of the errors differenced with the base, in `order`."""
        return _covariance(tail, kind, d)

    # for each alternative j: the differences e_k - e_j, k != j, as a linear
    # map of the base-differenced errors (e_base = 0)
    maps = difference_maps(alts, base, order)

    def probability(V: np.ndarray, sigma: np.ndarray, j: int, rows: Any) -> np.ndarray:
        if one_dim["on"]:
            # sd of each alternative's own error: base 1, the others from
            # the differenced covariance diag(sd^2) + 1
            sd = np.ones(J)
            for m, a in enumerate(order):
                sd[col_of[a]] = np.sqrt(sigma[m, m] - 1.0)
            fine_now = rule["now"] is fine
            return _independent_probability(
                V[rows], sd, j, hermite_fine if fine_now else hermite_coarse
            )
        A, rest = maps[j]
        chol = np.linalg.cholesky(A @ sigma @ A.T)
        limits = V[rows][:, [j]] - V[rows][:, rest]
        return _orthant(limits, chol, *rule["now"])

    groups = {j: np.flatnonzero(chosen == j) for j in maps}

    def logp(V: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Log probability of the chosen alternative, case by case."""
        out = np.zeros(n)
        try:
            for j, rows in groups.items():
                if rows.size:
                    out[rows] = probability(V, sigma, j, rows)
        except np.linalg.LinAlgError:
            return np.full(n, -np.inf)
        return np.asarray(np.log(np.maximum(out, _TINY)))

    def difference(
        f: Callable[[np.ndarray], np.ndarray], V: np.ndarray, k: int, h: float
    ) -> np.ndarray:
        """df / d V[:, k] with an error of h^4. The wide step keeps rounding
        out: with central differences of step 1e-5 and 1e-4 the standard
        errors moved by 3e-7 with the last digit of the data."""

        def shifted(by: float) -> np.ndarray:
            W = V.copy()
            W[:, k] += by
            return f(W)

        near, far = shifted(h) - shifted(-h), shifted(2 * h) - shifted(-2 * h)
        return np.asarray((8.0 * near - far) / (12.0 * h))

    h_v = 1e-5

    def d_utility(V: np.ndarray, sigma: np.ndarray, exact: bool = False) -> np.ndarray:
        """d log P / d V. A common shift of the utilities changes nothing,
        so the last column is minus the sum of the others. ``exact``: for the
        variance, at twice the cost."""
        G = np.zeros((n, J))
        for k in range(J - 1):
            if exact:
                G[:, k] = difference(lambda W: logp(W, sigma), V, k, 1e-3)
                continue
            up, down = V.copy(), V.copy()
            up[:, k] += h_v
            down[:, k] -= h_v
            G[:, k] = (logp(up, sigma) - logp(down, sigma)) / (2.0 * h_v)
        G[:, J - 1] = -G[:, : J - 1].sum(axis=1)
        return G

    def fit_structure(
        kind: Tuple[str, str], start: np.ndarray, kc: int, search: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Maximise for one covariance structure (``search=False``: stay at
        ``start``). Returns the estimate, the Hessian of minus the log
        likelihood, the scores by case and the value."""

        def split(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return design @ theta[:k_beta], covariance(theta[k_beta:], kind)

        def value(theta: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                v = float(np.sum(logp(*split(theta))))
            return -v if np.isfinite(v) else 1e300

        def steps(theta: np.ndarray) -> np.ndarray:
            return np.asarray(1e-5 * np.maximum(1.0, np.abs(theta[k_beta:])))

        def grad(theta: np.ndarray) -> np.ndarray:
            V, sigma = split(theta)
            g = np.zeros(theta.size)
            g[:k_beta] = -np.einsum("ij,ijk->k", d_utility(V, sigma), design)
            for m, h in enumerate(steps(theta)):
                up, down = theta.copy(), theta.copy()
                up[k_beta + m] += h
                down[k_beta + m] -= h
                g[k_beta + m] = (value(up) - value(down)) / (2.0 * h)
            return g

        def scores(theta: np.ndarray) -> np.ndarray:
            V, sigma = split(theta)
            out = np.zeros((n, theta.size))
            out[:, :k_beta] = np.einsum("ij,ijk->ik", d_utility(V, sigma, True), design)
            for m, h in enumerate(steps(theta)):
                up, down = theta.copy(), theta.copy()
                up[k_beta + m] += h
                down[k_beta + m] -= h
                out[:, k_beta + m] = (logp(*split(up)) - logp(*split(down))) / (2 * h)
            return out

        def hess(theta: np.ndarray) -> np.ndarray:
            V, sigma = split(theta)
            k = theta.size
            H = np.zeros((k, k))
            # second derivatives in the utilities, then the chain rule
            HV: np.ndarray = np.zeros((n, J, J))
            for a in range(J - 1):
                HV[:, a, :] = difference(
                    lambda W: d_utility(W, sigma, True), V, a, 5e-3
                )
            HV[:, J - 1, :] = -HV[:, : J - 1, :].sum(axis=1)
            HV = (HV + HV.transpose(0, 2, 1)) / 2.0
            H[:k_beta, :k_beta] = -np.einsum("ija,ijl,ilb->ab", design, HV, design)
            hc = 1e-4 * np.maximum(1.0, np.abs(theta[k_beta:]))
            f0 = value(theta)
            single = np.zeros((kc, 2))
            for m in range(kc):
                tails = []
                for s_, sign in enumerate((1.0, -1.0)):
                    t = theta.copy()
                    t[k_beta + m] += sign * hc[m]
                    single[m, s_] = value(t)
                    Vt, st = split(t)
                    tails.append(d_utility(Vt, st, True))
                cross = -np.einsum(
                    "ij,ijk->k", (tails[0] - tails[1]) / (2.0 * hc[m]), design
                )
                H[:k_beta, k_beta + m] = H[k_beta + m, :k_beta] = cross
                H[k_beta + m, k_beta + m] = (
                    single[m, 0] - 2.0 * f0 + single[m, 1]
                ) / hc[m] ** 2
            for a in range(kc):
                for b in range(a):
                    t = theta.copy()
                    t[k_beta + a] += hc[a]
                    t[k_beta + b] += hc[b]
                    pp = value(t)
                    t = theta.copy()
                    t[k_beta + a] -= hc[a]
                    t[k_beta + b] -= hc[b]
                    mm = value(t)
                    H[k_beta + a, k_beta + b] = H[k_beta + b, k_beta + a] = (
                        pp - single[a, 0] - single[b, 0] + 2.0 * f0
                        - single[a, 1] - single[b, 1] + mm
                    ) / (2.0 * hc[a] * hc[b])  # fmt: skip
            return H

        use_one_dim(kind)
        if not search:
            rule["now"] = fine
            if value(start) >= 1e300:
                raise NumericalInstability(
                    "sp.mprobit: the log likelihood is not finite at start=.",
                    recovery_hint="Check the covariance parameters of start=.",
                )
            return start, hess(start), scores(start), -value(start)
        rule["now"] = coarse
        found = optimize.minimize(
            value, start, jac=grad, method="BFGS",
            options={"gtol": 1e-5 * n, "maxiter": int(maxiter)},
        )  # fmt: skip
        theta = np.asarray(found.x, dtype=float)
        rule["now"] = fine
        H = hess(theta)
        g = grad(theta)
        for _ in range(6):
            try:
                trial = theta - np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if not value(trial) < value(theta):
                break
            moved = float(
                np.max(np.abs(trial - theta) / np.maximum(1.0, np.abs(theta)))
            )
            theta = trial
            H, g = hess(theta), grad(theta)
            if moved < 1e-7:
                break
        return theta, H, scores(theta), -value(theta)

    def start_covariance() -> np.ndarray:
        if structure[0] == "independent":
            return np.zeros(k_cov)
        L = np.linalg.cholesky(np.eye(d) + 1.0)
        return np.concatenate(
            [
                np.log(np.diag(L)[1:]),
                [L[i, j] for i in range(1, d) for j in range(i)],
            ]
        )

    # the model with independent homoskedastic errors first: it is the
    # start of the richer ones, and its likelihood is their reference
    simple = ("independent", "homoskedastic")
    move = int(maxiter) > 0
    ll_independent = float("nan")
    if given is not None and (k_cov == 0 or not move):
        theta, H, S, ll = fit_structure(structure, given, k_cov, move)
        ll_independent = ll if k_cov == 0 else ll_independent
    else:
        theta, H, S, ll = fit_structure(simple, np.zeros(k_beta), 0, move)
        ll_independent = ll
        if k_cov:
            if given is None:
                given = np.concatenate([theta, start_covariance()])
            theta, H, S, ll = fit_structure(structure, given, k_cov, move)
    grad_norm = float(np.max(np.abs(S.sum(axis=0))))
    converged = move and bool(grad_norm < 1e-3 * max(1.0, np.sqrt(n)))
    if move and not converged:
        warnings.warn(
            f"sp.mprobit: the gradient is {grad_norm:.3g} at the reported "
            "estimate; the likelihood is nearly flat in some direction, "
            "usually a covariance parameter. Try a simpler covariance.",
            ConvergenceWarning,
            stacklevel=2,
        )
    eigen = np.linalg.eigvalsh((H + H.T) / 2.0)
    singular = not eigen.min() > 1e-10 * max(eigen.max(), 1.0)
    if singular and move:
        raise NumericalInstability(
            "sp.mprobit: the information matrix is singular at the estimate; "
            "a parameter is not identified.",
            recovery_hint="Use correlation='independent', or drop a regressor "
            "that does not vary enough across alternatives.",
        )
    if singular:
        # evaluated at given values, where the surface need not be concave
        cov = np.full_like(H, np.nan)
    else:
        from ..core._vcov import ml_vcov
        from ._optim_helpers import require_two_clusters

        clusters = None
        if req.cluster:
            labels_ = df[req.cluster].to_numpy().reshape(n, J)
            if not np.all(labels_ == labels_[:, [0]]):
                raise MethodIncompatibility(
                    "sp.mprobit: a case spans more than one cluster.",
                    recovery_hint="Cluster on a variable that is constant "
                    "within case.",
                )
            clusters = labels_[:, 0]
            require_two_clusters(clusters, "sp.mprobit")
        cov = np.asarray(
            ml_vcov(
                np.linalg.inv((H + H.T) / 2.0),
                S if req.kind != "nonrobust" else None,
                kind=req.kind,
                clusters=clusters,
            )
        )
    theta, cov, design = D * theta, unscale_matrix(cov, D), raw_design
    se = np.sqrt(np.diag(cov))

    def probabilities(theta: np.ndarray, V: Optional[np.ndarray] = None) -> np.ndarray:
        if V is None:
            V = design @ theta[:k_beta]
        sigma_ = covariance(theta[k_beta:], structure)
        return np.column_stack(
            [probability(V, sigma_, j, np.arange(n)) for j in range(J)]
        )

    use_one_dim(structure)
    sigma = covariance(theta[k_beta:], structure)
    scale_sd = np.sqrt(np.diag(sigma))
    labels = [str(a) for a in order]
    P = probabilities(theta)
    info: Dict[str, Any] = {
        "alpha": alpha,
        "model_type": "Multinomial probit",
        "method": "Maximum likelihood ("
        + (
            "Gauss-Hermite quadrature, 1-D"
            if one_dim["on"]
            else ("Gauss-Legendre quadrature" if d - 1 <= 2 else "Halton points")
        )
        + ")",
        "correlation_structure": correlation,
        "stddev_structure": stddev,
        "alternatives": alts,
        "base": base,
        "scale": scale,
        "covariance": pd.DataFrame(sigma, index=labels, columns=labels),
        "correlation": pd.DataFrame(
            sigma / np.outer(scale_sd, scale_sd), index=labels, columns=labels
        ),
        "ll": ll,
        "log_likelihood": ll,
        "ll_independent": ll_independent,
        "aic": -2.0 * ll + 2.0 * k_total,
        "bic": -2.0 * ll + np.log(n) * k_total,
        "gradient_norm": grad_norm,
        "converged": converged,
        "n_points": int(len((hermite_fine if one_dim["on"] else fine)[1])),
        "probabilities": pd.DataFrame(
            P, index=sizes.index, columns=[str(a) for a in alts]
        ),
        "evaluated_at_start": not move,
        "robust": req.kind if req.cluster is None else f"cluster({req.cluster})",
    }
    result = EconometricResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "nobs": int(n if wide else n * J),
            "n_cases": int(n),
            "df_model": k_total,
            "df_resid": int(n - k_total),
            "dependent_var": outcome,
            "var_names": names,
            "var_cov": cov,
        },
        diagnostics={
            "Log likelihood": ll,
            "AIC": info["aic"],
            "BIC": info["bic"],
        },
    )

    # predict(newdata=, params=): probabilities on new data or at given
    # parameters, from plain arrays (picklable, unlike closures)
    state = {
        "theta": np.asarray(theta, dtype=float),
        "names": list(names),
        "k_beta": int(k_beta),
        "structure": structure,
        "alts": list(alts),
        "base": base,
        "order": list(order),
        "n_points": n_points,
        "xs": list(xs),
        "zs": list(zs),
        "chid": chid,
        "alt": alt,
        # wide data: the other columns a row must have to be in the sample
        "wide": [c for c in (outcome, req.cluster) if c] if wide else None,
        "constants": bool(constants),
        "design": design,
        "case_index": sizes.index,
    }
    setattr(result, "predict", functools.partial(bound_mprobit_predict, state))
    setattr(result, "_choice_effect", functools.partial(choice_effect, state, cov))
    return attach_constant_synonyms(result, "mprobit")
