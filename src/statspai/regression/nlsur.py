"""Systems of nonlinear regression equations (Stata ``nlsur``)."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from scipy import optimize

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._erm_build import _vce
from ._optim_helpers import require_two_clusters, se_from_vcov
from .nls import (
    _difference_steps,
    _formula_function,
    _gauss_newton_polish,
    _jacobian,
    _upcast_low_precision,
)

_LINEAR = re.compile(r"\{\s*([^\W\d]\w*)\s*:\s*([^{}]+?)\s*\}")


@dataclass
class NLSURResult(ResultProtocolMixin):
    """Fit of a system of nonlinear regressions (:func:`statspai.nlsur`).

    Attributes
    ----------
    params, std_errors : pd.Series
        Parameters by the name in the braces.
    vcov : pd.DataFrame
        Covariance matrix of ``params``.
    sigma : pd.DataFrame
        Error covariance across equations that weighted the last step (Stata
        ``e(Sigma)``); diagonal for ``method="nls"``.
    residual_cov : pd.DataFrame
        ``U'U / n`` at the estimates.
    equations : pd.DataFrame
        Per equation: observations, parameters, root mean squared error and
        R-squared (about zero when the equation has no constant).
    loglik : float
        Gaussian log likelihood at the estimates.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, e, v = rng.normal(size=(3, 300))
    >>> df = pd.DataFrame({"x": x, "y1": np.exp(0.5 * x) + e,
    ...                    "y2": 1 + 0.5 * x + 0.7 * e + v})
    >>> res = sp.nlsur(["y1 ~ exp({b}*x)", "y2 ~ {a} + {b}*x"], df)
    >>> type(res).__name__, list(res.params.index)
    ('NLSURResult', ['b', 'a'])
    >>> res.sigma.shape
    (2, 2)
    """

    formulas: List[str]
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    sigma: pd.DataFrame
    residual_cov: pd.DataFrame
    equations: pd.DataFrame
    loglik: float
    n_obs: int
    method: str
    vce: str
    alpha: float
    converged: bool
    iterations: int
    residuals: pd.DataFrame
    fitted: pd.DataFrame
    model_info: Dict[str, Any] = field(default_factory=dict)
    _build: Any = field(default=None, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    @property
    def se(self) -> pd.Series:
        return self.std_errors

    @property
    def error_correlation(self) -> pd.DataFrame:
        """Correlation matrix of the residuals across equations."""
        d = np.sqrt(np.diag(self.residual_cov))
        return self.residual_cov / np.outer(d, d)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter, with normal tests and intervals."""
        level = 1.0 - self.alpha if conf_level is None else float(conf_level)
        crit = float(stats.norm.ppf(0.5 + level / 2.0))
        b, s = self.params.to_numpy(), self.std_errors.to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = b / s
        return pd.DataFrame(
            {
                "term": self.params.index,
                "estimate": b,
                "std_error": s,
                "statistic": z,
                "p_value": 2.0 * stats.norm.sf(np.abs(z)),
                "conf_low": b - crit * s,
                "conf_high": b + crit * s,
            }
        )

    @property
    def pvalues(self) -> pd.Series:
        return self.tidy().set_index("term")["p_value"]

    def predict(self, newdata: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Fitted values of every equation, on the sample or on new data."""
        if newdata is None:
            return self.fitted.copy()
        f = self._build(_upcast_low_precision(newdata))
        return pd.DataFrame(
            f(self.params.to_numpy()), index=newdata.index, columns=self.fitted.columns
        )

    def summary(self) -> str:
        rule = "-" * 78
        table = self.tidy().set_index("term")
        table.index.name = None

        def show(t: pd.DataFrame) -> str:
            return str(t.to_string(float_format=lambda v: f"{v: .6g}"))

        return "\n".join(
            [
                f"Nonlinear system of equations ({self.method.upper()})",
                "=" * 78,
                f"  Observations : {self.n_obs}   Std. err.: {self.vce}   "
                f"Log likelihood : {self.loglik:.4f}",
                rule,
                show(self.equations),
                rule,
                show(table),
                rule,
                "  Residual covariance across equations",
                show(self.residual_cov),
                rule,
            ]
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<NLSURResult {self.method}, {len(self.formulas)} equations, "
            f"n={self.n_obs}, k={len(self.params)}>"
        )


def _expand_linear(formula: str, who: str) -> str:
    """``{xb: x1 x2 _cons}`` to ``({xb_x1}*x1 + {xb_x2}*x2 + {xb__cons})``,
    with ``+`` allowed between the variables."""

    def one(m: "re.Match[str]") -> str:
        name, words = m.group(1), re.split(r"[\s+]+", m.group(2).strip())
        parts = []
        for w in words:
            if w == "_cons":
                parts.append(f"{{{name}_cons}}")
            elif re.fullmatch(r"[^\W\d]\w*", w):
                parts.append(f"{{{name}_{w}}}*{w}")
            else:
                raise MethodIncompatibility(
                    f"{who}: cannot read {{{m.group(1)}: {m.group(2)}}}.",
                    recovery_hint="Write a linear combination as "
                    "{xb: x1 x2 _cons}, with column names.",
                )
        return "(" + " + ".join(parts) + ")"

    return _LINEAR.sub(one, formula)


@records_call("nlsur")
def nlsur(
    formulas: Sequence[str],
    data: pd.DataFrame,
    start: Optional[Union[Mapping[str, float], Sequence[float], float]] = None,
    *,
    method: str = "fgnls",
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    tol: float = 1e-10,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> NLSURResult:
    """
    System of nonlinear regression equations by feasible generalized
    nonlinear least squares (Stata ``nlsur``).

    Equations ``y_m = f_m(x, theta) + u_m`` whose errors are correlated
    across equations within an observation, and which may share parameters::

        min_theta  sum_i u_i(theta)' S^{-1} u_i(theta)

    with ``S`` the error covariance estimated from a first step with
    ``S = I``. Two exponential-mean equations, a demand system with
    cross-equation restrictions, or a cost function with its share equations
    are typical uses.

    Parameters
    ----------
    formulas : list of str
        One ``"y ~ expression"`` per equation in the syntax of
        :func:`statspai.nls`: parameters in braces, ``"y1 ~ exp({b0} +
        {b1}*x)"``, starting values as ``{b1=0.5}``. A parameter name used in
        two equations is one parameter. ``{xb: x1 x2 _cons}`` is short for
        ``{xb_x1}*x1 + {xb_x2}*x2 + {xb_cons}``.
    data : pd.DataFrame
        Rows on which an outcome or a regression function is missing are
        dropped from every equation.
    start : dict, sequence or number, optional
        Starting values, as in :func:`statspai.nls`; 0 when omitted, as in
        Stata.
    method : {"fgnls", "ifgnls", "nls"}, default "fgnls"
        Two-step feasible GLS; iterated until the estimates and the error
        covariance settle (the Gaussian maximum likelihood estimate); or two
        steps that weight each equation by its error variance and ignore the
        correlation across equations. Without shared parameters ``"nls"`` is
        least squares equation by equation.
    vce : {"oim", "robust", "cluster"}, optional
        ``"oim"`` (default): the GLS covariance ``(sum X_i' S^{-1}
        X_i)^{-1}``. ``"robust"``: sandwich over observations, which allows
        heteroskedasticity, as counts with an exponential mean have;
        ``"cluster"`` sums the scores within ``cluster``.
    cluster : str, optional
        Cluster identifier.
    tol : float, default 1e-10
        Relative change of the parameters that ends the iteration of
        ``"ifgnls"``, and the tolerance of the searches.
    maxiter : int, default 200
        Rounds of ``"ifgnls"``.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    NLSURResult

    Notes
    -----
    Estimates, ``sigma`` and the three covariances are those of Stata 18.
    The covariances are computed with the weight matrix of the last step and
    carry no small-sample correction, except the factor ``G / (G - 1) * (n -
    1) / (n - k)`` with clusters. With ``method="nls"`` the default
    covariance takes the errors to be uncorrelated across equations; use
    ``vce="robust"`` otherwise. Equations that are linear in their parameters
    are faster in :func:`statspai.sureg`.

    Examples
    --------
    Two counts with correlated errors and exponential means:

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, u = rng.normal(size=(2, 600))
    >>> df = pd.DataFrame({"x": x,
    ...     "visits": rng.poisson(np.exp(0.5 + 0.3 * x + 0.5 * u)),
    ...     "stays": rng.poisson(np.exp(-0.2 + 0.2 * x + 0.5 * u))})
    >>> res = sp.nlsur(["visits ~ exp({v: x _cons})", "stays ~ exp({s: x _cons})"],
    ...                df, vce="robust")
    >>> list(res.params.index)
    ['v_x', 'v_cons', 's_x', 's_cons']
    >>> bool(res.error_correlation.iloc[0, 1] > 0)
    True

    References
    ----------
    [@gallant1975seemingly]
    """
    who = "nlsur"
    if isinstance(formulas, str):
        formulas = [f for f in re.split(r"[;\n]", formulas) if f.strip()]
    if not isinstance(data, pd.DataFrame) or len(formulas) < 1:
        raise MethodIncompatibility(
            f"{who}: pass a list of formulas and a DataFrame.",
            recovery_hint='sp.nlsur(["y1 ~ {a} + {b}*x", "y2 ~ {c}*x"], df)',
        )
    how = str(method).lower()
    if how not in ("fgnls", "ifgnls", "nls"):
        raise MethodIncompatibility(
            f"{who}: method must be 'fgnls', 'ifgnls' or 'nls'; got {method!r}.",
            recovery_hint="'fgnls' is the two-step estimator.",
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"{who}: alpha must lie in (0, 1).")
    vce_key = _vce(who, vce, cluster, False)
    if cluster is not None and cluster not in data.columns:
        raise ColumnNotFound(
            f"{who}: cluster column {cluster!r} not in data.",
            recovery_hint="Check the spelling against data.columns.",
        )
    data = _upcast_low_precision(data)
    texts = [_expand_linear(str(f), who) for f in formulas]
    M = len(texts)
    given: Dict[str, float] = {}
    if isinstance(start, Mapping):
        given = {str(k): float(v) for k, v in start.items()}
    names: List[str] = []
    outcomes: List[str] = []
    own: List[List[str]] = []
    for t in texts:
        y, ns, _ = _formula_function(t, data, given)
        outcomes.append(y)
        own.append(ns)
        names += [v for v in ns if v not in names]
    if len(set(outcomes)) < M:
        raise MethodIncompatibility(
            f"{who}: an outcome appears in two equations, so the error "
            "covariance is singular.",
            recovery_hint="Give each equation its own outcome.",
        )
    unknown = [v for v in given if v not in names]
    if unknown:
        raise MethodIncompatibility(
            f"{who}: start= names {unknown}, which are not parameters ({names}).",
            recovery_hint="Check the spelling of the parameter names.",
        )
    theta = np.array([given.get(v, 0.0) for v in names])
    if start is not None and not isinstance(start, Mapping):
        fill = np.atleast_1d(np.asarray(start, dtype=float))
        if fill.size not in (1, len(names)):
            raise MethodIncompatibility(
                f"{who}: {fill.size} starting values for {len(names)} parameters.",
                recovery_hint="Pass one value per parameter, or a dict.",
            )
        full = np.broadcast_to(fill, (len(names),)).astype(float)
        theta = np.array([given.get(v, full[i]) for i, v in enumerate(names)])
    where = [[names.index(v) for v in ns] for ns in own]

    def build(frame: pd.DataFrame) -> Callable[[np.ndarray], np.ndarray]:
        fs = [_formula_function(t, frame, {})[2] for t in texts]
        return lambda th: np.column_stack([f(th[ix]) for f, ix in zip(fs, where)])

    Y = data[outcomes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        first = build(data)(theta)
    keep = np.isfinite(Y).all(axis=1) & np.isfinite(first).all(axis=1)
    if cluster is not None:
        keep &= data[cluster].notna().to_numpy()
    frame, Y = data.loc[keep], Y[keep]
    n, k = Y.shape[0], len(names)
    if n * M <= k or n <= M:
        raise DataInsufficient(
            f"{who}: {n} usable observations in {M} equations for {k} parameters.",
            recovery_hint="Check the starting values: every regression function "
            "must be defined at them.",
        )
    F = build(frame)

    def step(th: np.ndarray, S: np.ndarray) -> Tuple[np.ndarray, int]:
        """Least squares on the rows whitened with the Cholesky factor of
        the inverse of ``S``."""
        P = np.linalg.cholesky(np.linalg.inv(S))
        y = (Y @ P).ravel()

        def f(t: np.ndarray) -> np.ndarray:
            return np.asarray((F(t) @ P).ravel())

        steps = _difference_steps(f, th)

        def resid(t: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                r = y - f(t)
            return np.where(np.isfinite(r), r, 1e150)

        out = optimize.least_squares(
            resid,
            th,
            jac=lambda t: -_jacobian(f, t, steps),
            method="lm",
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=2000,
        )
        t, offset, taken, _ = _gauss_newton_polish(
            f, y, out.x, _difference_steps(f, out.x)
        )
        if not np.isfinite(offset):
            raise NumericalInstability(
                f"{who}: the Jacobian is rank deficient where the search stopped: "
                "some parameter is not identified.",
                recovery_hint="Look for parameters that enter only as a product "
                "or a sum, or pass other starting values in start=.",
                diagnostics={"estimate": dict(zip(names, map(float, out.x)))},
            )
        if offset > 1e-5:
            raise ConvergenceFailure(
                f"{who}: the least-squares search stopped with a relative offset "
                f"of {offset:.3g}.",
                recovery_hint="Pass other starting values in start=; a "
                "parameter that is not identified at the start (a zero "
                "multiplier of another one) keeps the search from moving.",
                diagnostics={"estimate": dict(zip(names, map(float, out.x)))},
            )
        return t, int(out.nfev) + taken

    def moment(th: np.ndarray) -> np.ndarray:
        U = Y - F(th)
        return np.asarray(U.T @ U / n)

    theta, iters = step(theta, np.eye(M))
    converged = how != "ifgnls"
    for _ in range(1 if converged else int(maxiter)):
        S = _positive(moment(theta), who)
        if how == "nls":
            S = np.diag(np.diag(S))
        new, it = step(theta, S)
        iters += it
        gap = np.max(np.abs(new - theta) / (np.abs(theta) + 1e-3))
        theta = new
        if how == "ifgnls" and gap < max(float(tol), 1e-12):
            converged = True
            break
    if not converged:
        warnings.warn(
            f"sp.nlsur: the iteration between the estimates and the error "
            f"covariance did not settle in {maxiter} rounds.",
            ConvergenceWarning,
            stacklevel=2,
        )
    final = _positive(moment(theta), who)
    V, n_clusters = _covariance_system(F, theta, Y, S, vce_key, frame, cluster, who)
    fitted = F(theta)
    U = Y - fitted
    table = []
    for m, ns in enumerate(own):
        J = _jacobian(lambda t: F(t)[:, m], theta)[:, where[m]]
        flat = np.ptp(J, axis=0) <= 1e-8 * np.maximum(np.abs(J).max(axis=0), 1e-300)
        const = bool(np.any(flat & (np.abs(J).max(axis=0) > 0)))
        rss = float(U[:, m] @ U[:, m])
        y = Y[:, m]
        tss = float(np.sum((y - y.mean()) ** 2) if const else y @ y)
        table.append(
            {
                "obs": n,
                "parms": len(ns),
                "rmse": float(np.sqrt(rss / n)),
                "r2": 1.0 - rss / tss,
                "constant": const,
            }
        )
    sign, logdet = np.linalg.slogdet(final)
    loglik = -0.5 * n * (M * np.log(2.0 * np.pi) + logdet)
    loglik -= 0.5 * float(np.sum((U @ np.linalg.inv(final)) * U))
    return NLSURResult(
        formulas=[str(f) for f in formulas],
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se_from_vcov(V), index=names),
        vcov=pd.DataFrame(V, index=names, columns=names),
        sigma=pd.DataFrame(S, index=outcomes, columns=outcomes),
        residual_cov=pd.DataFrame(final, index=outcomes, columns=outcomes),
        equations=pd.DataFrame(table, index=outcomes),
        loglik=float(loglik),
        n_obs=n,
        method=how,
        vce=vce_key,
        alpha=float(alpha),
        converged=converged,
        iterations=iters,
        residuals=pd.DataFrame(U, index=frame.index, columns=outcomes),
        fitted=pd.DataFrame(fitted, index=frame.index, columns=outcomes),
        model_info={
            "model_type": "Nonlinear system of equations",
            "method": how,
            "cluster": cluster,
            "n_clusters": n_clusters,
        },
        _build=build,
    )


def _positive(S: np.ndarray, who: str) -> np.ndarray:
    d = np.sqrt(np.diag(S))
    if not np.all(d > 0) or np.linalg.eigvalsh(S / np.outer(d, d)).min() < 1e-12:
        raise NumericalInstability(
            f"{who}: the error covariance across equations is singular.",
            recovery_hint="Drop one equation: the outcomes may add up (shares).",
        )
    return S


def _covariance_system(
    F: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    Y: np.ndarray,
    S: np.ndarray,
    vce: str,
    frame: pd.DataFrame,
    cluster: Optional[str],
    who: str,
) -> Tuple[np.ndarray, Optional[int]]:
    n, M = Y.shape
    k = theta.size
    Sinv = np.linalg.inv(S)

    def flat(t: np.ndarray) -> np.ndarray:
        return np.asarray(F(t).ravel())

    J = _jacobian(flat, theta, _difference_steps(flat, theta)).reshape(n, M, k)
    A = np.einsum("imk,mr,irl->kl", J, Sinv, J)
    d = np.sqrt(np.diag(A))
    if not np.all(d > 0) or np.linalg.eigvalsh(A / np.outer(d, d)).min() < 1e-13:
        raise NumericalInstability(
            f"{who}: the Jacobian is rank deficient at the estimate: some "
            "parameter is not identified.",
            recovery_hint="Fix one of the parameters, or change the model.",
        )
    bread = np.linalg.inv(A / np.outer(d, d)) / np.outer(d, d)
    if vce == "oim":
        return bread, None
    U = Y - F(theta)
    g = np.einsum("imk,mr,ir->ik", J, Sinv, U)
    if vce == "robust":
        return bread @ (g.T @ g) @ bread, None
    groups = frame[cluster].to_numpy()
    G = require_two_clusters(groups, who)
    codes = pd.factorize(pd.Series(groups))[0]
    s = np.zeros((G, k))
    np.add.at(s, codes, g)
    scale = G / (G - 1.0) * (n - 1.0) / (n - k)
    return scale * bread @ (s.T @ s) @ bread, G
