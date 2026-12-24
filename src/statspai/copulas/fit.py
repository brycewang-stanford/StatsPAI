"""Fitting a copula: maximum likelihood, pseudo-likelihood, inference for
margins and inversion of Kendall's tau or Spearman's rho."""

from __future__ import annotations

import warnings
from typing import Any, List, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..core._call_record import records_call
from ..exceptions import (
    AssumptionWarning,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from . import _archimedean as arch
from . import _elliptical as ell
from ._estimation import (
    _DF_RANGE,
    _concordance,
    _empirical_copula,
    _hessian,
    _lower_bounds,
    _maximise,
    _numeric_scores,
    _rank_adjusted,
    _rank_adjusted_model,
    _Spec,
    _tau_matrix,
)
from .model import CopulaModel, Family, check_family

FitMethod = Literal["mpl", "ml", "ifm", "itau", "irho"]
_METHODS = ("mpl", "ml", "ifm", "itau", "irho")


class CopulaFitResult(DictResult):
    """Result of :func:`copula_fit`: ``params``, ``se``, ``vcov``, ``coef``
    (table), ``loglik``, ``aic``, ``bic``, ``n``, ``copula`` (the fitted
    :class:`CopulaModel`) and, for ``method="ifm"``, ``margins``.

    Examples
    --------
    >>> import statspai as sp
    >>> u = sp.copula("clayton", theta=2.0).rvs(400, seed=1)
    >>> fit = sp.copula_fit(u, "clayton", method="ml")
    >>> bool(1.5 < fit.params["theta"] < 2.6)
    True
    """

    _title = "Copula fit"

    def simulate(self, n: int, seed: Optional[int] = None) -> pd.DataFrame:
        """Draws from the fitted model.

        Parameters
        ----------
        n : int
            Number of draws.
        seed : int, optional
            Random seed.

        Returns
        -------
        pandas.DataFrame
            On the scale of the data after ``method="ifm"`` (fitted margins),
            otherwise uniforms.
        """
        U = self["copula"].rvs(n, seed=seed)
        margins = self.get("margins")
        if margins is not None:
            U = np.column_stack([m.ppf(U[:, j]) for j, m in enumerate(margins)])
        return pd.DataFrame(U, columns=self["variables"])


def pseudo_observations(
    data: Any, *, ties: Literal["average", "max", "min", "first"] = "average"
) -> pd.DataFrame:
    """Ranks divided by ``n + 1``: uniforms that keep only the dependence.

    Parameters
    ----------
    data : DataFrame or array
        One column per variable.
    ties : {"average", "max", "min", "first"}, default "average"
        Rank of equal values.

    Returns
    -------
    pandas.DataFrame

    Examples
    --------
    >>> import statspai as sp
    >>> sp.pseudo_observations([[3.0, 1.0], [1.0, 2.0], [2.0, 5.0]]).to_numpy()
    array([[0.75, 0.25],
           [0.25, 0.5 ],
           [0.5 , 0.75]])
    """
    from scipy.stats import rankdata

    from ..portfolio._inputs import return_matrix

    fn = "pseudo_observations"
    if ties not in ("average", "max", "min", "first"):
        raise MethodIncompatibility(
            f"{fn}: ties={ties!r} is not supported.",
            recovery_hint="Use 'average', 'max', 'min' or 'first'.",
        )
    X, names, index = return_matrix(data, fn)
    how = "ordinal" if ties == "first" else ties
    U = rankdata(X, method=how, axis=0) / (X.shape[0] + 1.0)
    return pd.DataFrame(U, columns=names, index=index)


# ---------------------------------------------------------------------------
# Parameter bookkeeping
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@records_call("copula_fit")
def copula_fit(
    data: Any,
    family: Union[Family, Sequence[Family]] = "gaussian",
    method: FitMethod = "mpl",
    *,
    corr: Literal["unstructured", "exchangeable"] = "unstructured",
    dof: Optional[float] = None,
    margins: Union[str, Sequence[str], None] = None,
    survival: bool = False,
    alpha: float = 0.05,
    vce: Literal["sandwich", "model"] = "sandwich",
) -> CopulaFitResult:
    """Fit a copula to data.

    Parameters
    ----------
    data : DataFrame or array
        One column per variable, at least two. Raw observations for
        ``"mpl"``, ``"ifm"``, ``"itau"`` and ``"irho"``; values already
        uniform on (0, 1) for ``"ml"``.
    family : str or list of str, default "gaussian"
        ``"gaussian"``, ``"t"``, ``"clayton"``, ``"gumbel"``, ``"frank"`` or
        ``"joe"``. A list fits the mixture of these copulas, weights
        included (two variables or more, one parameter per component;
        ``"mpl"``, ``"ml"`` or ``"ifm"``).
    method : {"mpl", "ml", "ifm", "itau", "irho"}, default "mpl"
        ``"mpl"``: maximum pseudo-likelihood on ranks divided by ``n + 1``;
        the standard errors allow for the estimated margins
        [@genest1995semiparametric]. ``"ml"``: maximum likelihood with known
        margins. ``"ifm"``: inference functions for margins
        [@joe2005asymptotic], each margin fitted first by
        :func:`fit_distribution` (``margins=``). ``"itau"`` / ``"irho"``: the
        parameter that reproduces Kendall's tau or Spearman's rho, pair by
        pair for the elliptical copulas and averaged over the pairs for the
        others; the
        degrees of freedom of a t copula are then found by maximum
        likelihood given the correlations.
    corr : {"unstructured", "exchangeable"}, default "unstructured"
        Correlation matrix of a Gaussian or t copula with more than two
        variables: one correlation per pair, or one for all.
    dof : float, optional
        Hold the degrees of freedom of the t copula at this value.
    margins : str or list of str, optional
        With ``method="ifm"``: the ``dist`` of :func:`fit_distribution`, one
        for all variables or one each (default ``"normal"``).
    survival : bool, default False
        Fit the survival (180 degrees rotated) copula.
    alpha : float, default 0.05
        Level of the intervals in ``coef``.
    vce : {"sandwich", "model"}, default "sandwich"
        Variance of ``"mpl"``, ``"itau"`` and ``"irho"``. ``"model"`` uses the
        formulas of R ``copula::fitCopula``: the fitted copula is taken as
        true, so the information is the outer product of the scores, and the
        ranks enter as R counts them. The degrees of freedom of a t copula
        are then held at their estimate and have no standard error.

    Returns
    -------
    CopulaFitResult
        ``params``, ``se``, ``vcov``, ``coef`` (with intervals), ``loglik``
        (of the copula, at the values the method uses), ``aic``, ``bic``,
        ``n``, ``converged`` and ``copula``, whose methods give densities,
        draws, Kendall's tau and tail dependence. ``simulate(n)`` draws from
        the fitted model.

    Notes
    -----
    The estimates are those of R ``copula::fitCopula`` with ``method =``
    ``"mpl"``, ``"ml"``, ``"itau"``, ``"irho"``, and for ``family="t",
    method="itau"`` of R ``QRM::fit.tcopula(method = "Kendall")``. Pairwise
    correlations that do not form a positive definite matrix are moved to
    one that is, with a warning. The ``"mpl"`` standard errors are of the
    sandwich type and so allow for a copula that is only approximately
    right; R's take the model as true, and the two agree when it is
    (``vce="model"`` gives R's). For Frank's copula and ``"itau"`` R 1.1.7
    divides by a slope that is not the derivative of its own ``tau()`` and
    reports a standard error about three times too small. Its ``"irho"``
    estimates for the Clayton and Gumbel copulas rest on an approximation of
    Spearman's rho and differ from the exact ones here in the third digit. Clayton
    parameters are positive here, also inside a mixture, where R lets the
    two-dimensional one fall to ``-1``. ``"ifm"`` standard errors take the margins
    as known, so they are too small when the margins matter. No standard
    errors are given for the degrees of freedom after ``"itau"`` or
    ``"irho"``.

    Examples
    --------
    >>> import statspai as sp
    >>> x = sp.copula("t", corr=0.6, dof=5).rvs(500, seed=2)
    >>> fit = sp.copula_fit(x, "t")
    >>> list(fit.params.index), fit.converged
    (['rho', 'df'], True)
    >>> tau = sp.copula_fit(x, "gumbel", method="itau").copula.tau()
    >>> bool(0.3 < tau < 0.5)
    True

    References
    ----------
    [@genest1995semiparametric], [@joe2005asymptotic], [@demarta2005copula]
    """
    from ..portfolio._inputs import return_matrix
    from ..risk._common import check_alpha

    fn = "copula_fit"
    if method not in _METHODS:
        raise MethodIncompatibility(
            f"{fn}: method={method!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(map(repr, _METHODS)) + ".",
        )
    if corr not in ("unstructured", "exchangeable"):
        raise MethodIncompatibility(
            f"{fn}: corr={corr!r} is not supported.",
            recovery_hint="Use 'unstructured' or 'exchangeable'.",
        )
    if vce not in ("sandwich", "model"):
        raise MethodIncompatibility(
            f"{fn}: vce={vce!r} is not supported.",
            recovery_hint="Use 'sandwich' or 'model'.",
        )
    if vce == "model" and method in ("ml", "ifm"):
        raise MethodIncompatibility(
            f"{fn}: vce= applies to the methods that use ranks.",
            recovery_hint="The variance of 'ml' and 'ifm' is the inverse of the "
            "information already; leave vce= out.",
        )
    if margins is not None and method != "ifm":
        raise MethodIncompatibility(
            f"{fn}: margins= applies to method='ifm'.",
            recovery_hint="The other methods do not model the margins.",
        )
    a = check_alpha(alpha, fn)
    mixture = not isinstance(family, str)
    families = [check_family(f, fn) for f in ([family] if not mixture else family)]
    if dof is not None and ("t" not in families or not float(dof) > 0):
        raise MethodIncompatibility(
            f"{fn}: dof= must be positive and belongs to the t copula.",
            recovery_hint="Leave it out to estimate it.",
        )
    X, names, _ = return_matrix(data, fn)
    n, d = X.shape
    if d < 2:
        raise DataInsufficient(
            f"{fn}: a copula joins two or more variables.",
            recovery_hint="Pass at least two columns.",
        )
    if n < 10:
        raise DataInsufficient(
            f"{fn}: {n} rows are too few to fit a copula.",
            recovery_hint="Provide more observations.",
            diagnostics={"n": int(n)},
        )
    constant = [names[j] for j in range(d) if np.ptp(X[:, j]) == 0]
    if constant:
        raise DataInsufficient(
            f"{fn}: column(s) {constant} are constant.",
            recovery_hint="Drop them: a constant has no dependence.",
        )
    fits = None
    if method == "ml":
        if X.min() <= 0 or X.max() >= 1:
            raise MethodIncompatibility(
                f"{fn}: method='ml' takes values strictly between 0 and 1.",
                recovery_hint="Use method='mpl' for raw data, or 'ifm' with "
                "margins=.",
            )
        U = X
    elif method == "ifm":
        U, fits = _fit_margins(X, names, margins, fn)
    else:
        U = pseudo_observations(X).to_numpy()
        share = max(1.0 - np.unique(X[:, j]).size / n for j in range(d))
        if share > 0.1:
            warnings.warn(
                f"{fn}: up to {share:.0%} of the values of a variable are tied. "
                "Ranks treat it as continuous, and the estimates can be biased.",
                AssumptionWarning,
                stacklevel=2,
            )
    V = 1.0 - U if survival else U
    if mixture:
        if method in ("itau", "irho"):
            raise MethodIncompatibility(
                f"{fn}: a mixture needs a likelihood method.",
                recovery_hint="Use method='mpl', 'ml' or 'ifm'.",
            )
        out = _fit_mixture(V, families, dof, method, survival, fn, vce)
    else:
        spec = _Spec(families[0], d, corr, None if dof is None else float(dof))
        if method in ("itau", "irho"):
            out = _fit_inversion(V, spec, method, survival, fn, vce)
        else:
            out = _fit_likelihood(V, spec, method, survival, fn, vce)
    par, vcov, ll, conv, model, labels = out
    if not conv:
        warnings.warn(
            f"{fn}: the optimiser did not reach an interior maximum; the estimates "
            "may sit at a boundary (converged=False).",
            ConvergenceWarning,
            stacklevel=2,
        )
    from scipy.stats import norm

    se = np.sqrt(np.where(np.diag(vcov) > 0, np.diag(vcov), np.nan))
    z = float(norm.ppf(1.0 - a / 2.0))
    k = len(labels)
    return CopulaFitResult(
        family="mixture: " + " + ".join(families) if mixture else families[0],
        method=method,
        params=pd.Series(par, index=labels, name="estimate"),
        se=pd.Series(se, index=labels, name="se"),
        vcov=pd.DataFrame(vcov, index=labels, columns=labels),
        coef=pd.DataFrame(
            {
                "param": labels,
                "estimate": par,
                "se": se,
                "ci_lower": par - z * se,
                "ci_upper": par + z * se,
            }
        ),
        loglik=float(ll),
        aic=float(-2.0 * ll + 2.0 * k),
        bic=float(-2.0 * ll + np.log(n) * k),
        n=int(n),
        dim=int(d),
        survival=bool(survival),
        converged=bool(conv),
        copula=model,
        variables=list(names),
        **({"margins": fits} if fits is not None else {}),
    )


def _fit_margins(
    X: np.ndarray, names: List[Any], margins: Any, fn: str
) -> Tuple[np.ndarray, List[Any]]:
    from ..risk.fit import fit_distribution

    d = X.shape[1]
    if margins is None:
        margins = "normal"
    dists = [margins] * d if isinstance(margins, str) else list(margins)
    if len(dists) != d:
        raise MethodIncompatibility(
            f"{fn}: {len(dists)} margins for {d} variables.",
            recovery_hint="Give one distribution name, or one per column.",
        )
    fits = [fit_distribution(X[:, j], dist=cast(Any, dists[j])) for j in range(d)]
    U = np.column_stack([fits[j].cdf(X[:, j]) for j in range(d)])
    edge = 1e-15
    if np.any((U <= 0) | (U >= 1)):
        warnings.warn(
            f"{fn}: some observations lie where a fitted margin has no mass left; "
            "their probabilities were moved to 1e-15 from the edge.",
            AssumptionWarning,
            stacklevel=3,
        )
    return np.clip(U, edge, 1.0 - 1e-15), fits


_Fit = Tuple[np.ndarray, np.ndarray, float, bool, CopulaModel, List[str]]


def _fit_likelihood(
    U: np.ndarray, spec: _Spec, method: str, survival: bool, fn: str, vce: str
) -> _Fit:
    _check_direction(U, spec.family, fn)
    par, conv = _maximise(spec, U, spec.start(U))
    lower = _lower_bounds(spec)

    def f(q: np.ndarray) -> np.ndarray:
        return spec.logpdf(U, q)

    ll = float(f(par).sum())
    p = par.size
    inner = np.ones(p, dtype=bool)
    if spec.free_df and par[-1] > 0.9 * _DF_RANGE[1]:
        warnings.warn(
            f"{fn}: the degrees of freedom run off to infinity: the data show no "
            "more tail dependence than the Gaussian copula.",
            AssumptionWarning,
            stacklevel=3,
        )
        inner[-1] = False
        conv = True
    vcov = np.full((p, p), np.nan)
    if vce == "model":
        with np.errstate(all="ignore"):
            keep = inner & (np.arange(p) < p - int(spec.free_df))
            V = _model_vcov(spec.logpdf, U, par, _numeric_scores(f, par, lower), keep)
        vcov[np.ix_(keep, keep)] = V
        return par, vcov, ll, conv, spec.model(par, survival), spec.names
    with np.errstate(all="ignore"):
        H = _hessian(f, par, lower)[np.ix_(inner, inner)]
        if np.all(np.isfinite(H)) and np.linalg.eigvalsh(-H)[0] > 0:
            Hi = np.linalg.inv(-H)
            if method == "mpl":
                S = _rank_adjusted(
                    lambda W, q: spec.logpdf(W, q),
                    U,
                    par,
                    lower,
                    _numeric_scores(f, par, lower),
                )[:, inner]
                n = U.shape[0]
                V = Hi @ (S.T @ S * n / (n - 1)) @ Hi
            else:
                V = Hi
            vcov[np.ix_(inner, inner)] = V
        else:
            conv = False
    return par, vcov, ll, conv, spec.model(par, survival), spec.names


def _model_vcov(
    f_model: Any, U: np.ndarray, par: np.ndarray, scores: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    """Variance of the pseudo-likelihood estimator under the fitted copula."""
    n = U.shape[0]
    s = scores[:, keep]
    bread = np.linalg.inv(s.T @ s / n)
    W = _rank_adjusted_model(f_model, U, par, s)
    return np.asarray(bread @ (W.T @ W / (n - 1)) @ bread / n)


def _check_direction(U: np.ndarray, family: str, fn: str) -> None:
    if family in ("clayton", "gumbel", "joe") or (family == "frank" and U.shape[1] > 2):
        T = _tau_matrix(U)
        low = float(T[np.triu_indices(U.shape[1], 1)].mean())
        if low < 0:
            raise MethodIncompatibility(
                f"{fn}: the average Kendall's tau is {low:.3f}, but the {family} "
                "copula only describes positive dependence here.",
                recovery_hint="Use 'frank' (two variables), 'gaussian' or 't', or "
                "change the sign of a variable.",
                diagnostics={"mean_tau": low},
            )


def _rho_of(family: str, theta: float) -> float:
    """Spearman's rho of a pair, ``12 * integral of C - 3``."""
    x, w = np.polynomial.legendre.leggauss(80)
    # u = sin^2 spreads the nodes into the corners
    t = 0.25 * np.pi * (x + 1.0)
    u, wu = np.sin(t) ** 2, 0.25 * np.pi * w * np.sin(2 * t)
    G = np.array(np.meshgrid(u, u)).reshape(2, -1).T
    C = arch.cdf(family, G, theta)
    return float(12.0 * (np.outer(wu, wu).ravel() @ C) - 3.0)


def _fit_inversion(
    U: np.ndarray, spec: _Spec, method: str, survival: bool, fn: str, vce: str
) -> _Fit:
    _check_direction(U, spec.family, fn)
    n, d = U.shape
    iu = np.triu_indices(d, 1)
    pairs = [(int(i), int(j)) for i, j in zip(*iu)]
    if method == "itau":
        stat = _tau_matrix(U)[iu]
        if vce == "model":
            parts = [
                4.0 * (2.0 * _empirical_copula(U, i, j) - U[:, i] - U[:, j])
                for i, j in pairs
            ]
        else:
            parts = [2.0 * _concordance(U, i, j) for i, j in pairs]
        infl = np.column_stack(parts)
    else:
        stat = np.corrcoef(U, rowvar=False)[iu]
        infl = np.column_stack(
            [_rho_influence(U, i, j, vce == "model") for i, j in pairs]
        )
    V_stat = np.atleast_2d(np.cov(infl, rowvar=False)) / n
    if spec.elliptical:
        if method == "itau":
            dep = np.sin(np.pi * stat / 2.0)
            slope = np.pi / 2.0 * np.cos(np.pi * stat / 2.0)
        else:
            dep = 2.0 * np.sin(np.pi * stat / 6.0)
            slope = np.pi / 3.0 * np.cos(np.pi * stat / 6.0)
        if spec.n_dep == 1 and len(pairs) > 1:
            m = np.full(len(pairs), 1.0 / len(pairs))
            dep, V_dep = np.array([dep.mean()]), np.atleast_2d(
                (m * slope) @ V_stat @ (m * slope)
            )
        else:
            V_dep = V_stat * np.outer(slope, slope)
            R, moved = ell.nearest_correlation(spec.matrix(dep))
            if moved:
                warnings.warn(
                    f"{fn}: the pairwise correlations are not positive definite "
                    "together; they were moved to the nearest eigenvalue-corrected "
                    "correlation matrix.",
                    AssumptionWarning,
                    stacklevel=3,
                )
                dep = R[iu]
        par, conv = dep, True
        p = len(spec.names)
        vcov: np.ndarray = np.full((p, p), np.nan)
        vcov[: spec.n_dep, : spec.n_dep] = V_dep
        if spec.free_df:
            from scipy.optimize import minimize_scalar

            R = spec.matrix(dep)
            res = minimize_scalar(
                lambda s: -float(ell.logpdf(U, R, float(np.exp(s))).mean()),
                bounds=tuple(np.log(_DF_RANGE)),
                method="bounded",
                options={"xatol": 1e-10},
            )
            par = np.append(dep, np.exp(res.x))
    else:
        each = [_invert(spec.family, method, float(s)) for s in stat]
        par, conv = np.array([np.mean([t for t, _ in each])]), True
        slopes = [slope for _, slope in each]
        if vce == "model" and len(each) > 1:
            # R takes every pair's slope at the averaged parameter
            slopes = [_slope(spec.family, method, float(par[0]))] * len(each)
        weight = 1.0 / np.array(slopes) / len(each)
        vcov = np.atleast_2d(weight @ V_stat @ weight)
    ll = float(spec.logpdf(U, par).sum())
    return par, vcov, ll, conv, spec.model(par, survival), spec.names


def _curve(family: str, method: str, theta: float) -> float:
    """Kendall's tau or Spearman's rho of a pair."""
    if method == "itau":
        return float(arch.tau(family, theta))
    return _rho_of(family, theta)


def _slope(family: str, method: str, theta: float) -> float:
    """Derivative of :func:`_curve` in the parameter."""
    h = 1e-4 * max(abs(theta), 1e-2)
    if family in ("gumbel", "joe"):
        h = min(h, 0.5 * (theta - 1.0))
    up, down = (_curve(family, method, theta + e) for e in (h, -h))
    return (up - down) / (2 * h)


def _invert(family: str, method: str, value: float) -> Tuple[float, float]:
    """Parameter whose Kendall's tau (Spearman's rho) is ``value`` and the
    derivative of the coefficient there."""
    from scipy.optimize import brentq

    if family != "frank":
        value = max(value, 1e-6)
    if method == "itau":
        theta = arch.theta_from_tau(family, value)
    else:
        lo = {"clayton": 1e-7, "gumbel": 1.0 + 1e-9, "joe": 1.0 + 1e-9}.get(
            family, -60.0
        )
        theta = float(
            brentq(lambda t: _curve(family, method, t) - value, lo, 60.0, xtol=1e-11)
        )
    return theta, _slope(family, method, theta)


def _rho_influence(U: np.ndarray, i: int, j: int, strict: bool = False) -> np.ndarray:
    """Influence values of Spearman's rho with estimated margins."""
    side: Literal["left", "right"] = "right" if strict else "left"
    n = U.shape[0]
    u, v = U[:, i], U[:, j]

    def above(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Mean over ``k`` of ``y_k * 1{x_i <= x_k}``."""
        order = np.argsort(x, kind="stable")
        tail = np.append(np.cumsum(y[order][::-1])[::-1], 0.0)
        return np.asarray(tail[np.searchsorted(x[order], x, side=side)] / n)

    return np.asarray(12.0 * (u * v + above(u, v) + above(v, u)))


def _fit_mixture(
    U: np.ndarray,
    families: List[str],
    dof: Optional[float],
    method: str,
    survival: bool,
    fn: str,
    vce: str,
) -> _Fit:
    """ML of a mixture: EM steps from the single fits, then quasi-Newton."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    n, d = U.shape
    m = len(families)
    if m < 2:
        raise MethodIncompatibility(
            f"{fn}: a mixture needs at least two families.",
            recovery_hint="Pass the family as a string to fit one copula.",
        )
    if "t" in families and dof is None:
        raise MethodIncompatibility(
            f"{fn}: a t component in a mixture needs fixed dof=.",
            recovery_hint="Tail weight and mixture weights are hardly separable.",
        )
    specs = [_Spec(f, d, "exchangeable", dof if f == "t" else None) for f in families]
    sizes = [1] * m

    def split(v: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        pars = [s.to_natural(v[j : j + 1]) for j, s in enumerate(specs)]
        e = np.append(v[sum(sizes) :], 0.0)
        e = np.exp(e - e.max())
        return pars, e / e.sum()

    def density(pars: List[np.ndarray], w: np.ndarray, W: np.ndarray) -> np.ndarray:
        parts = np.column_stack([s.logpdf(W, q) for s, q in zip(specs, pars)])
        return np.asarray(logsumexp(parts, axis=1, b=np.maximum(w, 1e-300)))

    def nll(v: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            val = float(density(*split(v), U).mean())
        return -val if np.isfinite(val) else 1e10

    base = [float(s.start(U)[0]) for s in specs]
    best = None
    for tilt in ((1.0, 1.0), (0.5, 2.0), (2.0, 0.5)):
        for w0 in (0.5, 0.25, 0.75):
            v0 = [
                float(s.to_free(np.array([_tilt(s.family, b, tilt[j % 2])]))[0])
                for j, (s, b) in enumerate(zip(specs, base))
            ]
            head = np.full(m - 1, (1.0 - w0) / max(m - 1, 1))
            head[0] = w0 if m == 2 else head[0]
            last = 1.0 - head.sum()
            res = minimize(
                nll,
                np.concatenate([v0, np.log(head / max(last, 1e-3))]),
                method="BFGS",
                options={"gtol": 1e-8, "maxiter": 500},
            )
            if best is None or res.fun < best.fun - 1e-10:
                best = res
    assert best is not None
    polish = minimize(
        nll,
        best.x,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000},
    )
    v = polish.x if polish.fun <= best.fun else best.x
    pars, w = split(v)
    labels = [f"{s.names[0]}_{f}" for s, f in zip(specs, families)]
    if len(set(labels)) < m:
        labels = [f"{lab}_{j + 1}" for j, lab in enumerate(labels)]
    labels = labels + [f"weight_{j + 1}" for j in range(m - 1)]
    par = np.concatenate([np.concatenate(pars), w[:-1]])
    lower = np.concatenate([*[_lower_bounds(s) for s in specs], np.zeros(m - 1)])

    def f_at(W: np.ndarray, q: np.ndarray) -> np.ndarray:
        ww = np.append(q[m:], 1.0 - q[m:].sum())
        return density([q[j : j + 1] for j in range(m)], ww, W)

    p = par.size
    vcov = np.full((p, p), np.nan)
    conv = bool(best.fun < 1e9)
    interior = w.min() > 1e-3
    if interior:
        with np.errstate(all="ignore"):
            H = _hessian(lambda q: f_at(U, q), par, lower)
        if vce == "model":
            sc = _numeric_scores(lambda q: f_at(U, q), par, lower)
            vcov = _model_vcov(f_at, U, par, sc, np.ones(p, dtype=bool))
        elif np.all(np.isfinite(H)) and np.linalg.eigvalsh(-H)[0] > 0:
            Hi = np.linalg.inv(-H)
            if method == "mpl":
                S = _rank_adjusted(
                    f_at,
                    U,
                    par,
                    lower,
                    _numeric_scores(lambda q: f_at(U, q), par, lower),
                )
                Hi = Hi @ (S.T @ S * n / (n - 1)) @ Hi
            vcov = Hi
        else:
            conv = False
    else:
        warnings.warn(
            f"{fn}: a mixture weight is (nearly) zero; the mixture is not needed and "
            "no standard errors are given.",
            AssumptionWarning,
            stacklevel=3,
        )
    parts = [s.model(q, survival) for s, q in zip(specs, pars)]
    model = CopulaModel("mixture", d, components=parts, weights=w)
    return par, vcov, float(density(pars, w, U).sum()), conv, model, labels


def _tilt(family: str, value: float, factor: float) -> float:
    """A start with more or less dependence than the single fit."""
    if family in ("gumbel", "joe"):
        return 1.0 + (value - 1.0) * factor + 1e-3
    if family in ("gaussian", "t"):
        return float(np.clip(value * min(factor, 1.3), -0.45, 0.95))
    return value * factor


__all__ = ["copula_fit", "pseudo_observations", "CopulaFitResult"]
