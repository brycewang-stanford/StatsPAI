"""``sp.mvprobit``: probit equations with correlated errors."""

from __future__ import annotations

import functools
import re
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._deferred import stats
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ._ml_engine import (
    NewtonFit,
    check_enough,
    likelihood_result,
    ml_covariance,
    newton_maximise,
    warn_not_converged,
)
from ._mvprobit_likelihood import MvpProblem, correlation, joint_probability, mvp_scores
from .multinomial import _design_for_new_data, _formula_design

__all__ = ["mvprobit"]

Equations = Union[Sequence[str], Mapping[str, str]]


def _integration_points(
    n: int, M: int, draws: Optional[np.ndarray], n_draws: Optional[int]
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Points ``(1 or n, M - 1, R)``, weights and the name of the rule."""
    if draws is not None:
        U = np.asarray(draws, dtype=float)
        if U.ndim != 3 or U.shape[0] != n or U.shape[1] < M - 1:
            raise MethodIncompatibility(
                f"mvprobit: draws= must be (observations, equations - 1, draws) = "
                f"({n}, {M - 1}, R); got {U.shape}.",
                recovery_hint="One uniform per observation, equation and "
                "replication, for the estimation sample.",
            )
        U = U[:, : M - 1, :]
        if not np.all((U > 0) & (U < 1)):
            raise MethodIncompatibility(
                "mvprobit: draws= must lie strictly between 0 and 1.",
                recovery_hint="Pass uniform, not normal, draws.",
            )
        R = U.shape[2]
        return U, np.full(R, 1.0 / R), f"GHK, {R} supplied draws"
    if M <= 3 and n_draws is None:
        from .mprobit import _nodes

        pts, w = _nodes(M - 1, None)
        return pts.T[None], w, f"GHK, Gauss-Legendre with {len(w)} points"
    from ._mixed_draws import _PRIMES, _halton

    R = 200 if n_draws is None else int(n_draws)
    if R < 2:
        raise MethodIncompatibility(
            f"mvprobit: n_draws={n_draws!r} is too small.",
            recovery_hint="Use at least 50 draws.",
        )
    U = np.stack(
        [_halton(n * R, _PRIMES[k], skip=15).reshape(n, R) for k in range(M - 1)],
        axis=1,
    )
    return U, np.full(R, 1.0 / R), f"GHK, {R} Halton draws per observation"


def _read_equations(
    equations: Equations, data: pd.DataFrame, cluster: Optional[str]
) -> Tuple[List[str], List[Optional[str]], List[np.ndarray], List[List[str]], Any]:
    """Outcome names, formulas, designs, names and the common sample."""
    items = (
        list(equations.items())
        if isinstance(equations, Mapping)
        else [(None, f) for f in equations]
    )
    if isinstance(equations, str) or len(items) < 2:
        raise MethodIncompatibility(
            "mvprobit: equations= needs two or more formulas.",
            recovery_hint="E.g. ['y1 ~ x', 'y2 ~ x + z', 'y3 ~ z'].",
        )
    work = data.reset_index(drop=True)
    extra = [cluster] if cluster else None
    labels: List[str] = []
    formulas: List[Optional[str]] = []
    designs, names, outcomes = [], [], []
    for label, formula in items:
        if not isinstance(formula, str) or formula.count("~") != 1:
            raise MethodIncompatibility(
                f"mvprobit: {formula!r} is not a formula 'y ~ x1 + x2'.",
                recovery_hint="One formula per equation.",
            )
        lhs, rhs = (part.strip() for part in formula.split("~"))
        constant = re.search(r"(^|[-+]\s*)0(\s|$)|-\s*1(\s|$)", rhs) is None
        if rhs in ("", "1"):
            if lhs not in work.columns:
                from ..exceptions import ColumnNotFound

                raise ColumnNotFound.from_missing(
                    [lhs], list(work.columns), context="mvprobit"
                )
            keep = work[[lhs] + (extra or [])].dropna()
            Y, X, v = keep[lhs].to_numpy(), np.ones((len(keep), 1)), [INTERCEPT]
            index, kept = keep.index, None
        else:
            Y, X, df, v, _ = _formula_design(formula, work, None, None, constant, extra)
            v = [INTERCEPT if t == "_cons" else t for t in v]
            kept = formula
            index = df.index
        values = pd.Series(np.asarray(Y, dtype=float), index=index)
        if not values.isin([0.0, 1.0]).all():
            raise MethodIncompatibility(
                f"mvprobit: {lhs!r} is not a 0/1 outcome.",
                recovery_hint="Recode it as 0 and 1.",
            )
        labels.append(str(label) if label is not None else lhs)
        formulas.append(kept)
        designs.append(pd.DataFrame(X, index=index))
        names.append(list(v))
        outcomes.append(values)
    if len(set(labels)) < len(labels):
        raise MethodIncompatibility(
            f"mvprobit: the equations {labels} do not have different names.",
            recovery_hint="Pass a mapping {name: formula}.",
        )
    common = designs[0].index
    for d in designs[1:]:
        common = common.intersection(d.index)
    common = common.sort_values()
    if not len(common):
        raise DataInsufficient("mvprobit: no row is complete in every equation.")
    Y_all = np.column_stack([s.loc[common].to_numpy() for s in outcomes])
    for m, lab in enumerate(labels):
        if Y_all[:, m].min() == Y_all[:, m].max():
            raise DataInsufficient(
                f"mvprobit: the outcome of equation {lab!r} does not vary in the "
                "estimation sample.",
                recovery_hint="Drop the equation.",
            )
    X_all = [d.loc[common].to_numpy() for d in designs]
    return labels, formulas, X_all, names, (common, Y_all)


def _single_probit(
    X: np.ndarray, y: np.ndarray, label: str
) -> Tuple[np.ndarray, float]:
    """Univariate probit, the start of the joint fit."""
    q = 2.0 * y - 1.0

    def derivs(b: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        a = q * (X @ b)
        logs = special.log_ndtr(a)
        m = np.exp(-0.5 * a * a - 0.5 * np.log(2.0 * np.pi) - logs)
        S = (q * m)[:, None] * X
        return float(logs.sum()), S, -(X * (m * (a + m))[:, None]).T @ X

    if X.shape[1] == 0:
        return np.zeros(0), float(len(y) * np.log(0.5))
    fit = newton_maximise(derivs, np.zeros(X.shape[1]), who="mvprobit")
    if not fit.converged or np.abs(X @ fit.theta).max() > 30:
        warnings.warn(
            f"mvprobit: the probit of equation {label!r} did not settle; an "
            "outcome may be predicted perfectly.",
            UserWarning,
            stacklevel=3,
        )
    return fit.theta, fit.ll


def _maximise(
    neg: Any,
    theta0: np.ndarray,
    problem: MvpProblem,
    coarse: MvpProblem,
    maxiter: int,
    tol: float,
) -> NewtonFit:
    """BFGS, then Newton steps that reuse one Hessian.

    The Hessian costs four score evaluations per parameter, so it is taken
    where BFGS stops and again at the estimate, not at every step.
    """
    gtol = 1e-4 * np.sqrt(len(problem.q))
    options = {"gtol": gtol, "maxiter": maxiter}
    theta = np.asarray(theta0, dtype=float)
    for prob in [coarse] if coarse is problem else [coarse, problem]:
        near = optimize.minimize(
            neg, theta, args=(prob,), jac=True, method="BFGS", options=options
        )
        if np.isfinite(near.fun) and near.fun < 1e299:
            theta = np.asarray(near.x, dtype=float)
    iterations = int(near.nit)
    ll_i, S = mvp_scores(theta, problem)
    ll, crit = float(ll_i.sum()), np.inf
    if not np.isfinite(ll) or S is None:
        raise NumericalInstability(
            "mvprobit: the log likelihood is not finite at the starting values.",
            recovery_hint="Rescale the regressors, or pass start=.",
        )
    for _ in range(5):
        neg_H = -_score_hessian(theta, coarse, extrapolate=False)
        w, Q = np.linalg.eigh(neg_H)
        w = np.maximum(np.abs(w), 1e-10 * max(1.0, float(np.abs(w).max())))
        last = np.inf
        for _ in range(8):
            assert S is not None
            g = S.sum(axis=0)
            step = Q @ ((Q.T @ g) / w)
            crit = float(g @ step)
            if crit < 1e-20 or crit > 0.5 * last:
                break
            new_i, new_S = mvp_scores(theta + step, problem)
            if not float(new_i.sum()) >= ll - 1e-11 * max(1.0, abs(ll)):
                break
            theta, ll, S, last = theta + step, float(new_i.sum()), new_S, crit
            iterations += 1
        if crit < 1e-16:
            break
    H = _score_hessian(theta, problem)
    assert S is not None
    concave = bool(np.linalg.eigvalsh(H).max() < 0)
    return NewtonFit(theta, ll, S, H, iterations, concave and crit < tol)


def _score_hessian(
    theta: np.ndarray, problem: MvpProblem, extrapolate: bool = True
) -> np.ndarray:
    """Central differences of the closed-form total score."""

    def total(t: np.ndarray) -> np.ndarray:
        S = mvp_scores(t, problem)[1]
        assert S is not None
        return np.asarray(S.sum(axis=0))

    k = len(theta)
    out = np.empty((k, k))
    _, S0 = mvp_scores(theta, problem)
    assert S0 is not None
    # the step follows the scale of the regressor: the index moves by 1e-4
    size = np.sqrt(np.mean(S0**2, axis=0))
    steps = 1e-4 / np.maximum(size, 1e-8)
    steps = np.minimum(steps, 1e-2 * np.maximum(1.0, np.abs(theta)))
    for j in range(k):
        e = np.zeros(k)
        e[j] = steps[j]
        near = (total(theta + e) - total(theta - e)) / (2 * steps[j])
        if not extrapolate:
            out[j] = near
            continue
        far = (total(theta + 2 * e) - total(theta - 2 * e)) / (4 * steps[j])
        out[j] = (4.0 * near - far) / 3.0
    return np.asarray(0.5 * (out + out.T))


def _predict_mvprobit(
    state: Dict[str, Any], data: Optional[pd.DataFrame] = None, what: str = "marginal"
) -> Union[pd.DataFrame, pd.Series]:
    """``'marginal'`` and ``'xb'``: one column per equation; ``'all_one'`` and
    ``'all_zero'``: the joint probabilities."""
    kinds = ("marginal", "xb", "all_one", "all_zero")
    if what not in kinds:
        raise MethodIncompatibility(
            f"mvprobit predict: what={what!r} is not available.",
            recovery_hint=f"Use one of {list(kinds)}.",
        )
    labels: List[str] = state["labels"]
    if data is None:
        X, index = state["X"], state["index"]
    else:
        X, index = [], data.index
        for names, formula in zip(state["names"], state["formulas"]):
            cols = [v for v in names if v != INTERCEPT]
            design = (
                _design_for_new_data(data, tuple(cols), formula)
                if cols
                else np.zeros((len(data), 0))
            )
            if INTERCEPT in names:
                design = np.column_stack([np.ones(len(data)), design])
            X.append(design)
    xb = np.column_stack([x @ b for x, b in zip(X, state["betas"])])
    if what == "xb":
        return pd.DataFrame(xb, index=index, columns=labels)
    if what == "marginal":
        return pd.DataFrame(special.ndtr(xb), index=index, columns=labels)
    sign = 1.0 if what == "all_one" else -1.0
    q = np.full(xb.shape, sign)
    ok = np.isfinite(xb).all(axis=1)
    M = xb.shape[1]
    out = np.full(len(xb), np.nan)
    if ok.any():
        n_draws = None if M <= 3 else 1000
        pts, w, _ = _integration_points(int(ok.sum()), M, None, n_draws)
        out[ok] = joint_probability(sign * xb[ok], q[ok], state["R"], pts, w)
    return pd.Series(out, index=index, name=what)


@records_call("mvprobit")
def mvprobit(
    equations: Equations,
    data: pd.DataFrame,
    n_draws: Optional[int] = None,
    draws: Optional[np.ndarray] = None,
    start: Optional[Sequence[float]] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Multivariate probit: any number of 0/1 outcomes with correlated errors.

    ``y_m = 1(x_m'b_m + e_m > 0)``, the errors jointly normal with unit
    variances and free correlations. Equivalent to the Stata user command
    ``mvprobit`` (and to ``biprobit`` with two equations).

    Parameters
    ----------
    equations : list of str or mapping of str to str
        One formula per outcome, e.g. ``["y1 ~ x", "y2 ~ x + z", "y3 ~ z"]``;
        a mapping names the equations. ``- 1`` removes a constant.
    data : pd.DataFrame
        One row per observation. Rows with a missing value in any equation
        are dropped.
    n_draws : int, optional
        Default: with two or three equations, a Gauss rule accurate to about
        1e-7, so no simulation; with more, 200 Halton draws per observation.
        A number asks for that many Halton draws.
    draws : array (observations, equations - 1, R), optional
        Uniform draws to use instead, for the rows of the estimation sample:
        reproduces another program that was given the same ones.
    start : sequence of float, optional
        Starting values in the order of ``params``. Default: the separate
        probits and correlations of zero.
    vce : {None, 'nonrobust', 'robust', 'cluster'}, optional
        ``None``: observed information.
    cluster : str, optional
        Cluster variable.
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``params``: ``<equation>:<variable>`` and ``atanhrho_<i><j>``, the
        inverse hyperbolic tangents of the correlations. ``model_info`` has
        ``correlation`` (a matrix), ``rho`` (a table with standard errors by
        the delta method) and the likelihood-ratio test of independent
        equations (``lr_independence``). ``predict(data=, what=)`` gives
        ``'marginal'`` probabilities, ``'xb'``, ``'all_one'`` or
        ``'all_zero'`` (Stata ``mvppred``).

    Notes
    -----
    Probabilities come from the recursion of Geweke, Hajivassiliou and Keane.
    With simulation draws the estimates carry simulation error, and its bias
    vanishes only as the number of draws grows faster than the square root of
    the sample size; refit with twice the draws to see how much is left.
    Stata's default is 5 pseudo-random draws, which is far too few for
    reporting.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> L = np.linalg.cholesky([[1, .5, .3], [.5, 1, .2], [.3, .2, 1]])
    >>> e = rng.normal(size=(n, 3)) @ L.T
    >>> d = pd.DataFrame({"x": rng.normal(size=n)})
    >>> for m in range(3):
    ...     d[f"y{m + 1}"] = (0.5 * d.x + e[:, m] > 0).astype(int)
    >>> fit = sp.mvprobit(["y1 ~ x", "y2 ~ x", "y3 ~ x"], d)
    >>> bool(abs(fit.model_info["correlation"].loc["y2", "y1"] - 0.5) < 0.15)
    True

    References
    ----------
    [@cappellari2003multivariate], [@train2009discrete]
    """
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function="mvprobit", supported=("nonrobust", "robust", "cluster")
    )
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "mvprobit: data= must be a DataFrame.", recovery_hint="Pass data=."
        )
    if req.cluster and req.cluster not in data.columns:
        from ..exceptions import ColumnNotFound

        raise ColumnNotFound.from_missing(
            [req.cluster], list(data.columns), context="mvprobit"
        )
    labels, formulas, X, names, (rows, Y) = _read_equations(
        equations, data, req.cluster
    )
    n, M = Y.shape
    pairs = [(a, b) for b in range(M) for a in range(b + 1, M)]
    full_names = [f"{lab}:{v}" for lab, vs in zip(labels, names) for v in vs]
    full_names += [f"atanhrho_{a + 1}{b + 1}" for a, b in pairs]
    check_enough(n, len(full_names), "mvprobit")
    points, weights, rule = _integration_points(n, M, draws, n_draws)
    problem = MvpProblem(X, 2.0 * Y - 1.0, points, weights, pairs)
    singles = [_single_probit(X[m], Y[:, m], labels[m]) for m in range(M)]
    ll_single = float(sum(s[1] for s in singles))
    if start is None:
        theta0 = np.r_[np.concatenate([s[0] for s in singles]), np.zeros(len(pairs))]
    else:
        theta0 = np.asarray(start, dtype=float).ravel()
        if theta0.size != len(full_names) or not np.isfinite(theta0).all():
            raise MethodIncompatibility(
                f"mvprobit: start= needs {len(full_names)} finite values.",
                recovery_hint=f"The parameters are {full_names}.",
            )

    # a coarse rule carries the search; the fine one finishes it
    coarse = problem
    if draws is None and n_draws is None and M == 3:
        from .mprobit import _nodes

        pts, w = _nodes(M - 1, 10)
        coarse = problem._replace(points=pts.T[None], weights=w)

    def neg(theta: np.ndarray, problem: MvpProblem) -> Tuple[float, np.ndarray]:
        ll, S = mvp_scores(theta, problem)
        value = float(ll.sum())
        if not np.isfinite(value) or S is None:
            return 1e300, np.zeros_like(theta)
        return -value, -S.sum(axis=0)

    fit = _maximise(neg, theta0, problem, coarse, maxiter, tol)
    if not fit.converged:
        warn_not_converged("mvprobit", fit.n_iter)
    clusters = data[req.cluster].to_numpy()[rows.to_numpy()] if req.cluster else None
    V = ml_covariance(fit, req.kind, clusters, "mvprobit")
    K = int(problem.sizes[-1])
    R = correlation(fit.theta[K:], pairs, M)
    at, se_at = fit.theta[K:], np.sqrt(np.diag(V))[K:]
    z = float(stats.norm.ppf(1 - alpha / 2))
    rho_table = pd.DataFrame(
        {
            "rho": np.tanh(at),
            "std_error": se_at / np.cosh(at) ** 2,
            "ci_lower": np.tanh(at - z * se_at),
            "ci_upper": np.tanh(at + z * se_at),
        },
        index=[f"rho_{a + 1}{b + 1}" for a, b in pairs],
    )
    lr = 2.0 * (fit.ll - ll_single)
    shares = Y.mean(axis=0)
    ll_null = float(
        n
        * np.sum(special.xlogy(shares, shares) + special.xlogy(1 - shares, 1 - shares))
    )
    info: Dict[str, Any] = {
        "model_type": "Multivariate Probit",
        "method": f"MLE ({rule})",
        "equations": list(labels),
        "n_points": int(len(weights)),
        "correlation": pd.DataFrame(R, index=labels, columns=labels),
        "rho": rho_table,
        "ll_independent": ll_single,
        "lr_independence": float(lr),
        "lr_independence_df": len(pairs),
        "lr_independence_pvalue": float(stats.chi2.sf(max(lr, 0.0), len(pairs))),
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "iterations": fit.n_iter,
        "robust": req.kind if req.cluster is None else f"cluster({req.cluster})",
    }
    n_const = sum(INTERCEPT in v for v in names)
    index = data.index[rows.to_numpy()]
    result = likelihood_result(
        names=full_names,
        theta=fit.theta,
        vcov=V,
        model_info=info,
        data_info={
            "dependent_var": ", ".join(labels),
            "n_obs": n,
            "nobs": n,
            "df_resid": n - len(full_names),
            "sample_index": index,
        },
        ll=fit.ll,
        # each outcome independent with its sample share
        ll_null=ll_null,
        df_lr=len(full_names) - n_const,
        n_params=len(full_names),
        n_bic=n,
        alpha=alpha,
        extra_diagnostics={"n_obs": n, "LR test of independence": float(lr)},
    )
    cut = problem.sizes
    state = {
        "labels": labels,
        "names": names,
        "formulas": formulas,
        "X": X,
        "betas": [fit.theta[cut[m] : cut[m + 1]] for m in range(M)],
        "R": R,
        "index": index,
    }
    setattr(result, "predict", functools.partial(_predict_mvprobit, state))
    setattr(result, "predicted_probs", _predict_mvprobit(state))
    return result
