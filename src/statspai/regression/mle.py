"""Maximum likelihood with a user-written log-likelihood.

``sp.mle`` is the counterpart of Stata ``mlexp`` / ``ml model lf`` and R
``maxLik`` / ``optim(..., hessian = TRUE)``: the user writes the
log-likelihood of one observation as a function of the parameter vector,
and gets the maximum, its covariance (observed information, outer product
of gradients, robust or cluster sandwich) and a regular coefficient table.

Derivatives are taken by the complex-step method when the log-likelihood
is written with complex-safe numpy / scipy primitives (``np.exp``,
``np.log``, ``scipy.special.ndtr`` / ``log_ndtr`` / ``gammaln`` ...),
which gives scores exact to rounding; otherwise by central differences, as
Stata's ``mlexp`` does. The complex-step scores are checked against a
finite difference at the start, so a function that silently drops the
imaginary part (``np.abs``, ``np.maximum``, ``astype(float)``) falls back
to finite differences instead of returning wrong derivatives.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

__all__ = ["mle"]

_VCE = {
    "oim": "oim",
    "nonrobust": "oim",
    "opg": "opg",
    "robust": "robust",
    "r": "robust",
    "cluster": "cluster",
}

_DERIVATIVES = ("auto", "complex", "numeric")

# numpy >= 1.25 moved the warning to np.exceptions
_ComplexWarning = getattr(getattr(np, "exceptions", np), "ComplexWarning")


def _as_start(
    start: Union[Sequence[float], np.ndarray, Mapping[str, float]],
    param_names: Optional[Sequence[str]],
) -> Tuple[np.ndarray, List[str]]:
    if isinstance(start, Mapping):
        if param_names is not None:
            raise MethodIncompatibility(
                "mle: start= is a dict, which already names the parameters; "
                "drop param_names=.",
                recovery_hint="Pass start={'b0': 0.0, ...} or start=[...] "
                "with param_names=[...], not both.",
            )
        names = [str(k) for k in start.keys()]
        theta = np.asarray([float(v) for v in start.values()], dtype=float)
    else:
        theta = np.atleast_1d(np.asarray(start, dtype=float)).ravel()
        if param_names is None:
            names = [f"theta{j + 1}" for j in range(theta.size)]
        else:
            names = [str(n) for n in param_names]
            if len(names) != theta.size:
                raise MethodIncompatibility(
                    f"mle: param_names has {len(names)} name(s) but start= has "
                    f"{theta.size} value(s).",
                    recovery_hint="Give one name per starting value.",
                )
    if theta.size == 0:
        raise MethodIncompatibility(
            "mle: start= is empty; there is no parameter to estimate.",
            recovery_hint="Pass one starting value per parameter.",
        )
    if not np.all(np.isfinite(theta)):
        raise MethodIncompatibility(
            "mle: start= contains a non-finite value.",
            recovery_hint="Start every parameter at a finite value.",
        )
    if len(set(names)) != len(names):
        raise MethodIncompatibility(
            "mle: parameter names must be unique.",
            recovery_hint="Rename the duplicated parameters.",
        )
    return theta, names


class _Likelihood:
    """The user's log-likelihood with its derivatives."""

    def __init__(
        self,
        loglik: Callable[..., Any],
        data: Optional[pd.DataFrame],
        gradient: Optional[Callable[..., Any]],
    ) -> None:
        self._f = loglik
        self._data = data
        self._gradient = gradient
        self.per_obs = True
        self.mode = "numeric"

    def raw(self, theta: np.ndarray) -> np.ndarray:
        out = self._f(theta) if self._data is None else self._f(theta, self._data)
        return np.asarray(out)

    def obs(self, theta: np.ndarray) -> np.ndarray:
        """Per-observation log-likelihood (a length-1 array for a total)."""
        out = self.raw(theta)
        if out.ndim == 0:
            out = out.reshape(1)
        return out.ravel()

    def total(self, theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(np.sum(np.real(self.obs(theta))))
        return value if np.isfinite(value) else -np.inf

    # -- scores ----------------------------------------------------------
    def _numeric_scores(self, theta: np.ndarray) -> np.ndarray:
        h = float(np.finfo(float).eps ** (1.0 / 3.0)) * np.maximum(1.0, np.abs(theta))
        cols = []
        for j in range(theta.size):
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h[j]
            tm[j] -= h[j]
            cols.append(
                (np.real(self.obs(tp)) - np.real(self.obs(tm))) / (tp[j] - tm[j])
            )
        return np.column_stack(cols)

    def scores(self, theta: np.ndarray) -> np.ndarray:
        if self._gradient is not None:
            g = (
                self._gradient(theta)
                if self._data is None
                else self._gradient(theta, self._data)
            )
            g = np.asarray(g, dtype=float)
            if g.ndim == 1:
                g = g.reshape(1, -1)
            return np.asarray(g)
        if self.mode == "complex":
            from ._optim_helpers import complex_step_scores

            return complex_step_scores(self.obs, theta)
        return self._numeric_scores(theta)

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Hessian of the total log-likelihood."""
        if self._gradient is None and self.mode == "complex":
            from ._optim_helpers import ml_scores_hessian

            return ml_scores_hessian(self.obs, theta)[1]
        if self._gradient is not None:
            h = 1e-6 * np.maximum(1.0, np.abs(theta))
            k = theta.size
            H = np.empty((k, k))
            for j in range(k):
                tp, tm = theta.copy(), theta.copy()
                tp[j] += h[j]
                tm[j] -= h[j]
                H[:, j] = (
                    self.scores(tp).sum(axis=0) - self.scores(tm).sum(axis=0)
                ) / (tp[j] - tm[j])
            return 0.5 * (H + H.T)
        from ._optim_helpers import numerical_hessian

        return np.asarray(numerical_hessian(self.total, theta, eps=1e-4))

    # -- set-up ----------------------------------------------------------
    def choose_mode(self, theta: np.ndarray, derivatives: str) -> None:
        """Complex step when the function supports it, else differences."""
        first = self.obs(theta)
        if first.size == 1:
            self.per_obs = False
        if not np.all(np.isfinite(np.real(first))):
            raise MethodIncompatibility(
                "mle: the log-likelihood is not finite at start=.",
                recovery_hint="Choose starting values where every "
                "observation's log-likelihood is finite (e.g. a positive "
                "scale, probabilities inside (0, 1)).",
            )
        if self._gradient is not None or derivatives == "numeric":
            self.mode = "numeric"
            return
        ok = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", _ComplexWarning)
                from ._optim_helpers import complex_step_scores

                cs = complex_step_scores(self.obs, theta).sum(axis=0)
            if np.all(np.isfinite(cs)):
                fd = self._numeric_scores(theta).sum(axis=0)
                scale = np.maximum(1.0, np.abs(fd))
                ok = bool(np.all(np.abs(cs - fd) <= 1e-4 * scale))
        except (TypeError, ValueError, _ComplexWarning):
            ok = False
        if derivatives == "complex" and not ok:
            raise MethodIncompatibility(
                "mle: derivatives='complex' was requested but the "
                "log-likelihood is not complex-safe (its complex-step "
                "scores do not match finite differences at start=).",
                recovery_hint="Write it with np.exp / np.log / "
                "scipy.special functions and no np.abs / np.maximum / "
                "astype(float), or pass derivatives='numeric'.",
            )
        self.mode = "complex" if ok else "numeric"


def _maximise(
    lik: _Likelihood, theta0: np.ndarray, maxiter: int, tol: float
) -> Tuple[np.ndarray, int]:
    from scipy import optimize

    def fun(t: np.ndarray) -> float:
        v = lik.total(t)
        return -v if np.isfinite(v) else 1e300

    def jac(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            g = -lik.scores(t).sum(axis=0)
        return np.asarray(np.where(np.isfinite(g), g, 0.0))

    res = optimize.minimize(
        fun, theta0, jac=jac, method="BFGS", options={"maxiter": maxiter, "gtol": tol}
    )
    theta = np.asarray(res.x, dtype=float)
    ll = lik.total(theta)
    # Newton-Raphson with step halving from the quasi-Newton point: BFGS
    # stops on a gradient tolerance several digits short of the maximum.
    for _ in range(100):
        g = lik.scores(theta).sum(axis=0)
        H = lik.hessian(theta)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        for _halving in range(40):
            cand = theta - step
            ll_new = lik.total(cand)
            if ll_new >= ll - 1e-12 * abs(ll):
                break
            step = step / 2.0
        else:
            break
        theta, ll = cand, ll_new
        if np.max(np.abs(step)) < 1e-11 * (1.0 + np.max(np.abs(theta))):
            break
    return theta, int(getattr(res, "nit", 0) or 0)


@records_call("mle")
def mle(
    loglik: Callable[..., Any],
    start: Union[Sequence[float], np.ndarray, Mapping[str, float]],
    data: Optional[pd.DataFrame] = None,
    *,
    param_names: Optional[Sequence[str]] = None,
    vce: str = "oim",
    cluster: Optional[Union[str, Sequence[Any], np.ndarray]] = None,
    gradient: Optional[Callable[..., Any]] = None,
    derivatives: str = "auto",
    maxiter: int = 500,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """Maximum likelihood estimation of a user-written log-likelihood.

    The analogue of Stata ``mlexp`` / ``ml model lf`` and R ``maxLik`` or
    ``optim(..., hessian = TRUE)``: ``loglik`` returns the log-likelihood
    contribution of every observation, ``sp.mle`` maximises their sum and
    reports the estimates with standard errors from the observed
    information (Stata's default ``vce(oim)``), the outer product of
    gradients, or a robust / cluster sandwich.

    Parameters
    ----------
    loglik : callable
        ``loglik(theta, data)`` (or ``loglik(theta)`` when ``data`` is
        None) returning the ``(n,)`` per-observation log-likelihood. A
        scalar total is accepted for ``vce='oim'`` only, since the other
        covariances need per-observation scores.
    start : sequence of float or dict
        Starting values. A dict ``{"name": value}`` also names the
        parameters.
    data : pd.DataFrame, optional
        Passed to ``loglik`` (and ``gradient``) as the second argument.
    param_names : sequence of str, optional
        Parameter names when ``start`` is a sequence; default
        ``theta1, theta2, ...``.
    vce : {'oim', 'opg', 'robust', 'cluster'}, default 'oim'
        ``'oim'`` inverse observed information (negative Hessian);
        ``'opg'`` inverse outer product of the per-observation scores;
        ``'robust'`` the sandwich with Stata's ``N/(N-1)`` factor;
        ``'cluster'`` the cluster sandwich with ``G/(G-1)`` (needs
        ``cluster=``). ``'nonrobust'`` is a synonym of ``'oim'``.
    cluster : str or array-like, optional
        Cluster variable (a column of ``data`` or one label per
        observation). Implies ``vce='cluster'``.
    gradient : callable, optional
        ``gradient(theta, data)`` returning the ``(n, k)`` per-observation
        scores (Stata ``mlexp, derivative()``). The Hessian is then a
        central difference of the summed scores.
    derivatives : {'auto', 'complex', 'numeric'}, default 'auto'
        How derivatives are taken when ``gradient`` is not given:
        complex step (exact scores; needs a complex-safe ``loglik``) or
        central differences. ``'auto'`` uses the complex step when the
        function supports it.
    maxiter : int, default 500
        Iterations of the quasi-Newton stage.
    tol : float, default 1e-8
        Gradient tolerance of the quasi-Newton stage; Newton-Raphson
        steps then polish the maximum.
    alpha : float, default 0.05
        Significance level of the confidence intervals.

    Returns
    -------
    EconometricResults
        ``params`` and ``std_errors`` named as the parameters; ``vcov()``
        the chosen covariance; ``diagnostics['log_likelihood']``,
        ``'aic'``, ``'bic'``; ``model_info['converged']`` (Stata's rule
        ``g'(-H)^{-1}g < 1e-5`` at a negative definite Hessian) and
        ``model_info['derivatives']`` (``'complex'``, ``'numeric'`` or
        ``'analytic'``). Inference is z-based, as Stata's ``mlexp``.

    Raises
    ------
    MethodIncompatibility
        Unknown ``vce`` / ``derivatives``, a non-finite log-likelihood at
        ``start``, or a scalar log-likelihood with a sandwich ``vce``.

    Notes
    -----
    Parameters are unrestricted: write a positive scale as ``exp(ln_s)``
    and a probability as ``expit(a)``, as with ``mlexp``. A singular
    Hessian at the maximum (a parameter not identified) gives NaN
    standard errors with a warning rather than numbers from a
    pseudo-inverse.

    Examples
    --------
    A probit written as a likelihood:

    >>> import numpy as np, pandas as pd
    >>> from scipy import special
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=500)})
    >>> df["y"] = (0.5 + 1.0 * df["x"] + rng.normal(size=500) > 0).astype(float)
    >>> def ll(theta, d):
    ...     xb = theta[0] + theta[1] * d["x"].to_numpy()
    ...     y = d["y"].to_numpy()
    ...     return y * special.log_ndtr(xb) + (1 - y) * special.log_ndtr(-xb)
    >>> fit = sp.mle(ll, {"_cons": 0.0, "x": 0.0}, data=df)
    >>> ref = sp.probit("y ~ x", data=df).params.to_numpy()
    >>> bool(np.allclose(fit.params.to_numpy(), ref, atol=1e-6))
    True
    """
    if derivatives not in _DERIVATIVES:
        raise MethodIncompatibility(
            f"mle: derivatives={derivatives!r} is not one of {_DERIVATIVES}.",
            recovery_hint="Use 'auto', 'complex' or 'numeric'.",
        )
    if not callable(loglik):
        raise MethodIncompatibility(
            "mle: loglik must be a callable returning the per-observation "
            "log-likelihood.",
            recovery_hint="Pass loglik=lambda theta, data: ...",
        )
    vce_key = str(vce).strip().lower()
    if vce_key not in _VCE:
        raise MethodIncompatibility(
            f"mle: vce={vce!r} is not supported.",
            recovery_hint="Use 'oim', 'opg', 'robust' or 'cluster'.",
        )
    kind = _VCE[vce_key]
    if cluster is not None:
        kind = "cluster"
    if kind == "cluster" and cluster is None:
        raise MethodIncompatibility(
            "mle: vce='cluster' needs cluster=.",
            recovery_hint="Pass cluster=<column name or labels>.",
        )
    theta0, names = _as_start(start, param_names)
    lik = _Likelihood(loglik, data, gradient)
    lik.choose_mode(theta0, derivatives)
    if not lik.per_obs and (kind != "oim" or gradient is not None):
        raise MethodIncompatibility(
            f"mle: vce={vce!r} needs per-observation scores, but loglik "
            "returns a single total.",
            recovery_hint="Return the (n,) vector of observation "
            "log-likelihoods instead of their sum.",
        )

    theta, n_iter = _maximise(lik, theta0, maxiter, tol)
    ll = lik.total(theta)
    if not np.isfinite(ll):
        raise MethodIncompatibility(
            "mle: the log-likelihood is not finite at the end of the search.",
            recovery_hint="Reparameterise (exp() for scales) or change start=.",
        )
    H = lik.hessian(theta)
    S = lik.scores(theta) if lik.per_obs else None

    from ._optim_helpers import newton_converged, se_from_vcov

    n = int(S.shape[0]) if S is not None else (len(data) if data is not None else 0)
    k = theta.size
    try:
        eig = np.linalg.eigvalsh(-0.5 * (H + H.T))
        concave = bool(np.all(eig > 0))
    except np.linalg.LinAlgError:
        concave = False
    g_tot = (
        S.sum(axis=0) if S is not None else np.zeros(k)
    )  # total score (0 for a scalar total, judged on concavity)
    converged = concave and (
        S is None or newton_converged(g_tot, H) or float(np.max(np.abs(g_tot))) < 1e-6
    )
    if not converged:
        warnings.warn(
            "mle: no maximum was reached (the Hessian is not negative "
            "definite or the gradient is not zero). The reported numbers "
            "are not maximum likelihood estimates; model_info['converged'] "
            "is False.",
            ConvergenceWarning,
            stacklevel=2,
        )

    if concave:
        bread = np.linalg.inv(-H)
    else:
        bread = np.full((k, k), np.nan)
    if kind == "oim":
        V = bread
    elif kind == "opg":
        assert S is not None
        try:
            V = np.linalg.inv(S.T @ S)
        except np.linalg.LinAlgError:
            V = np.full((k, k), np.nan)
    else:
        from ..core._vcov import ml_vcov

        assert S is not None
        cl = None
        if kind == "cluster":
            if isinstance(cluster, str):
                if data is None or cluster not in data.columns:
                    raise MethodIncompatibility(
                        f"mle: cluster={cluster!r} is not a column of data.",
                        recovery_hint="Pass a column of data or an array of labels.",
                    )
                cl = data[cluster].to_numpy()
            else:
                cl = np.asarray(cluster)
            if cl.shape[0] != n:
                raise MethodIncompatibility(
                    f"mle: cluster has {cl.shape[0]} labels for {n} observations.",
                    recovery_hint="Give one cluster label per observation.",
                )
            if pd.Series(cl).isna().any():
                raise MethodIncompatibility(
                    "mle: cluster labels contain missing values.",
                    recovery_hint="Drop or fill the rows with a missing cluster.",
                )
            if len(pd.unique(cl)) < 2:
                raise DataInsufficient(
                    "mle: the cluster sandwich needs at least two clusters.",
                    recovery_hint="Use vce='robust' or a coarser model.",
                )
        V = ml_vcov(bread, S, kind=kind, clusters=cl)
    se = se_from_vcov(V)
    if not np.all(np.isfinite(se)):
        warnings.warn(
            "mle: some standard errors are not defined (singular or "
            "indefinite information); the parameter may not be identified.",
            ConvergenceWarning,
            stacklevel=2,
        )

    params = pd.Series(theta, index=names)
    std_errors = pd.Series(se, index=names)
    bic = -2.0 * ll + np.log(n) * k if n > 0 else float("nan")
    model_info = {
        "model_type": "Maximum likelihood (user-written)",
        "method": "ML",
        "vce": kind,
        "derivatives": "analytic" if gradient is not None else lik.mode,
        "converged": bool(converged),
        "gradient_norm": float(np.max(np.abs(g_tot))) if S is not None else None,
        "n_iter": n_iter,
        "alpha": alpha,
    }
    if kind == "cluster":
        model_info["cluster"] = cluster if isinstance(cluster, str) else "array"
        model_info["n_clusters"] = int(len(pd.unique(np.asarray(cl))))
    result = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info=model_info,
        data_info={
            "n_obs": n,
            "nobs": n,
            "df_resid": max(n - k, 1) if n else 1,
            "inference": "z",
            "var_cov": V,
            "var_names": list(names),
        },
        diagnostics={
            "log_likelihood": float(ll),
            "aic": -2.0 * ll + 2.0 * k,
            "bic": float(bic),
        },
    )
    from ._ldv_predict import refuse_predict

    refuse_predict(
        result,
        "sp.mle",
        "the likelihood is user-written, so StatsPAI does not know what a "
        "prediction is.",
    )
    return result
