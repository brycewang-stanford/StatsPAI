"""Bayesian exponentially tilted empirical likelihood: ``sp.betel``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, special

from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    is_default,
    note_default_prior,
    numerical_hessian,
    refuse_idle,
)
from ._gibbs import run_sampler
from ._moment_models import AdaptiveMH, coefficient_prior, drop_history, iv_data
from .regress import BayesRegressResult

_FN = "sp.betel"


def _newton_py(H: np.ndarray, lam: np.ndarray) -> Tuple[float, np.ndarray, bool]:
    """Minimise ``log mean exp(H l)`` from ``lam`` (compiled with numba)."""
    n, m = H.shape
    p = np.empty(n)
    g = np.empty(m)
    C = np.empty((m, m))
    d = np.empty(m)

    def value(v: np.ndarray) -> float:
        e = np.empty(n)
        top = -np.inf
        for i in range(n):
            s = 0.0
            for j in range(m):
                s += H[i, j] * v[j]
            e[i] = s
            top = max(top, s)
        tot = 0.0
        for i in range(n):
            p[i] = np.exp(e[i] - top)
            tot += p[i]
        for i in range(n):
            p[i] /= tot
        return float(top + np.log(tot / n))

    f = value(lam)
    for _ in range(100):
        g[:] = 0.0
        C[:] = 0.0
        for i in range(n):
            for j in range(m):
                t = p[i] * H[i, j]
                g[j] += t
                for k in range(j + 1):
                    C[j, k] += t * H[i, k]
        for j in range(m):
            for k in range(j + 1):
                C[j, k] -= g[j] * g[k]
        # Cholesky in place; a pivot that vanishes means that the weights
        # collapse on a face of the hull
        for j in range(m):
            first = C[j, j]
            for k in range(j):
                for r in range(k):
                    C[j, k] -= C[j, r] * C[k, r]
                C[j, k] /= C[k, k]
                C[j, j] -= C[j, k] ** 2
            if not C[j, j] > 1e-13 * max(first, 1e-300) or not C[j, j] > 1e-280:
                return f, lam, False
            C[j, j] = np.sqrt(C[j, j])
        for j in range(m):
            d[j] = -g[j]
            for k in range(j):
                d[j] -= C[j, k] * d[k]
            d[j] /= C[j, j]
        dec = 0.0
        for j in range(m):
            dec += d[j] ** 2
        for j in range(m - 1, -1, -1):
            for k in range(j + 1, m):
                d[j] -= C[k, j] * d[k]
            d[j] /= C[j, j]
        if dec < 1e-12:
            # one more full step squares the error of a converged Newton run
            lam = lam + d
            return value(lam), lam, True
        step = 1.0
        f1 = value(lam + step * d)
        while f1 > f - 1e-4 * step * dec and step > 1e-10:
            step *= 0.5
            f1 = value(lam + step * d)
        if f1 < -30.0 or step <= 1e-10:
            return f, lam, False
        lam = lam + step * d
        f = f1
    return f, lam, False


_KERNEL: Dict[str, Any] = {}


def _newton(H: np.ndarray, lam: np.ndarray) -> Tuple[float, np.ndarray, bool]:
    if not _KERNEL:
        from numba import njit

        _KERNEL["newton"] = njit(cache=True)(_newton_py)
    out = _KERNEL["newton"](np.ascontiguousarray(H), lam)
    return float(out[0]), np.asarray(out[1]), bool(out[2])


def tilt(G: np.ndarray, start: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
    """Log of the exponentially tilted empirical likelihood of the moment
    matrix ``G`` (rows by conditions) and the tilting vector.

    The probabilities are ``p_i = exp(l'g_i) / sum exp(l'g_j)``, with ``l``
    the minimiser of ``log mean exp(l'g_i)``. Returns ``-inf`` when zero is
    not inside the convex hull of the rows: no reweighting of the sample
    satisfies the conditions.
    """
    n, m = G.shape
    if not np.isfinite(G).all():
        return -np.inf, np.zeros(m)
    scale = np.sqrt((G**2).mean(axis=0))
    if np.any(scale == 0.0):
        return -np.inf, np.zeros(m)
    H = G / scale
    ok = False
    if start is not None:
        f, lam, ok = _newton(H, np.asarray(start * scale, dtype=float))
    if not ok:
        # a start far away can end on a face of the hull
        f, lam, ok = _newton(H, np.zeros(m))
    if not ok:
        return -np.inf, lam / scale
    # sum log p_i = l' sum g_i - n log sum exp(l'g_j)
    val = n * float(lam @ H.mean(axis=0)) - n * (f + float(np.log(n)))
    return val, lam / scale


@dataclass
class BETELResult(BayesRegressResult):
    """Posterior of a moment condition model fitted by :func:`betel`.

    Everything of :class:`BayesRegressResult`.

    Attributes
    ----------
    mode : pd.Series
        Posterior mode. With a flat prior it is the exponentially tilted
        empirical likelihood estimator.
    log_likelihood_at_mode : float
        Log of the empirical likelihood there; ``-n log n`` is its maximum,
        reached when the sample moments hold exactly.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=80)})
    >>> df["y"] = 1 + df["x"] + rng.standard_t(4, size=80)
    >>> fit = sp.betel("y ~ x", df, draws=300, burnin=200, seed=1)
    >>> isinstance(fit, sp.BETELResult)
    True
    >>> fit.mode.index.tolist()
    ['Intercept', 'x']
    """

    mode: pd.Series = field(default_factory=pd.Series)
    log_likelihood_at_mode: float = float("nan")
    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("chib2018betel", "schennach2005bayesian")

    def probabilities(self, theta: Optional[Any] = None) -> np.ndarray:
        """Implied probabilities of the observations at a parameter vector
        (the posterior mode by default)."""
        t = self.mode.to_numpy() if theta is None else np.asarray(theta, dtype=float)
        G = self._parts["moments"](t)
        val, lam = tilt(G)
        if not np.isfinite(val):
            raise MethodIncompatibility(
                "probabilities: no reweighting of the sample satisfies the moment "
                "conditions at this parameter vector."
            )
        e = G @ lam
        w = np.exp(e - e.max())
        return np.asarray(w / w.sum())

    def log_marginal_likelihood(  # type: ignore[override]
        self, draws: int = 4000, seed: Optional[int] = 0, **_: Any
    ) -> float:
        """Log marginal likelihood by importance sampling from a Student-t
        matched to the posterior; its numerical standard error is stored in
        ``model_info['log_marginal_likelihood_se']``.

        Compare models that use the same moment conditions. A condition that
        one of them does not impose is kept and given a slack parameter
        (``slack=``), as Chib, Shin and Simoni (2018) explain.
        """
        rng = np.random.default_rng(seed)
        D = self.draws.to_numpy()
        m, k, nu = D.mean(axis=0), D.shape[1], 6.0
        L = np.linalg.cholesky(np.cov(D, rowvar=False).reshape(k, k) * 1.2)
        z = rng.standard_normal((int(draws), k))
        z /= np.sqrt(rng.chisquare(nu, int(draws)) / nu)[:, None]
        lq = (
            special.gammaln((nu + k) / 2)
            - special.gammaln(nu / 2)
            - 0.5 * k * np.log(nu * np.pi)
            - np.log(np.diag(L)).sum()
            - 0.5 * (nu + k) * np.log1p((z**2).sum(axis=1) / nu)
        )
        f = self._parts["log_post"]
        lw = np.array([f(t) for t in m + z @ L.T]) - lq
        top = lw.max()
        w = np.exp(lw - top)
        val = float(top + np.log(w.mean()))
        self.model_info["log_marginal_likelihood_se"] = float(
            w.std(ddof=1) / np.sqrt(len(w)) / w.mean()
        )
        return val


def _slack_columns(
    slack: Optional[Sequence[str]], names: List[str], k: int
) -> np.ndarray:
    own = [slack] if isinstance(slack, str) else list(slack or [])
    bad = [s for s in own if s not in names]
    if bad or len(set(own)) < len(own):
        raise MethodIncompatibility(
            f"{_FN}: slack names moment conditions, each once; got {own}, and the "
            f"conditions are {names}."
        )
    if len(names) - len(own) < k:
        raise MethodIncompatibility(
            f"{_FN}: {k} parameters and {len(own)} slack terms leave fewer than "
            f"{k} of the {len(names)} moment conditions to identify them."
        )
    return np.array([names.index(s) for s in own], dtype=int)


@records_provenance(_FN, record_defaults=("seed",))
def betel(
    moments: Union[str, Callable[..., Any]],
    data: pd.DataFrame,
    start: Optional[Mapping[str, float]] = None,
    moment_names: Optional[Sequence[str]] = None,
    slack: Optional[Sequence[str]] = None,
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    prior_df: Optional[float] = None,
    slack_prior_var: float = 1.0,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BETELResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BETELResult:
    """Bayesian inference from moment conditions alone.

    The likelihood is replaced by the exponentially tilted empirical
    likelihood: the probabilities closest to uniform, in Kullback-Leibler
    divergence, under which the sample satisfies ``E[g(z, theta)] = 0``. No
    distribution of the errors is assumed, and the posterior of a correctly
    specified model is asymptotically normal around the efficient GMM
    estimator with its variance.

    Parameters
    ----------
    moments : str or callable
        A formula: ``"y ~ x + (d ~ z1 + z2)"`` gives the instrumental
        variable conditions ``E[z (y - w'theta)] = 0``, and ``"y ~ x"`` those
        of least squares. Or a function ``g(theta, data)`` that takes the
        parameters as a dict and returns one row per observation and one
        column per condition.
    data : DataFrame
    start : dict, optional
        Required with a callable: the parameter names and starting values.
    moment_names : list of str, optional
        Names of the columns returned by a callable (``"g1"``, ...).
    slack : list of str, optional
        Moment conditions not imposed: condition ``j`` becomes
        ``E[g_j] = v_j`` and ``v_j`` is a parameter, ``slack:<name>``, in units
        of the standard deviation of ``g_j`` at the starting value. For the
        formula the names are those of the instruments. At most the number of
        overidentifying conditions.
    prior_mean, prior_var : float or sequence
        Location and squared scale of independent priors of the parameters.
    prior_df : float, optional
        Degrees of freedom of Student-t priors; normal by default. Chib, Shin
        and Simoni use 2.5.
    slack_prior_var : float
        Squared scale of the priors of the slack parameters, centred at zero.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`. The proposal is tuned during
        the burn-in only.
    continue_from : BETELResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BETELResult
        ``log_marginal_likelihood()`` compares sets of conditions.

    Notes
    -----
    Parameter values at which no reweighting of the sample satisfies the
    conditions have posterior density zero. With invalid overidentifying
    conditions the posterior concentrates on a pseudo-true value; comparing
    the marginal likelihoods with and without slack terms is the diagnostic.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 250
    >>> z1, z2, u = rng.normal(size=(3, n))
    >>> d = 0.8 * z1 + 0.5 * z2 + 0.6 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1 + 0.5 * d + u, "d": d, "z1": z1, "z2": z2})
    >>> fit = sp.betel("y ~ (d ~ z1 + z2)", df, draws=500, burnin=300, seed=1)
    >>> bool(abs(fit.params["d"] - 0.5) < 0.3)
    True

    The mean and variance of a sample, from two conditions on one variable:

    >>> g = lambda t, data: np.column_stack(
    ...     [data["y"] - t["m"], (data["y"] - t["m"]) ** 2 - t["v"]])
    >>> mv = sp.betel(g, df, start={"m": 1.0, "v": 1.0}, draws=300,
    ...               burnin=200, seed=1)
    >>> list(mv.params.index)
    ['m', 'v']

    References
    ----------
    [@chib2018betel; @schennach2005bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not slack_prior_var > 0:
        raise MethodIncompatibility(f"{_FN}: slack_prior_var must be positive.")
    refuse_idle(
        "betel", {"slack_prior_var": (slack_prior_var != 1.0 and not slack, "slack=")}
    )
    ctl = ChainRun(
        "betel",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    key: Dict[str, Any] = {}
    if callable(moments):
        if not isinstance(start, Mapping) or not start:
            raise MethodIncompatibility(
                f"{_FN}: start= must map the parameter names to starting values "
                "when the moments are given by a function.",
                recovery_hint="Pass start={'mu': 0.0, ...}.",
            )
        names = [str(v) for v in start]
        t0 = np.array([float(v) for v in start.values()])
        user = moments

        def g(t: np.ndarray) -> np.ndarray:
            out = np.asarray(user(dict(zip(names, t.tolist())), data), dtype=float)
            return out[:, None] if out.ndim == 1 else out

        G0 = g(t0)
        if G0.ndim != 2 or len(G0) != len(data):
            raise MethodIncompatibility(
                f"{_FN}: the moment function must return one row per observation "
                f"({len(data)}); got shape {G0.shape}."
            )
        if not np.isfinite(G0).all():
            raise MethodIncompatibility(
                f"{_FN}: the moment function returns missing or infinite values at "
                "start=.",
                recovery_hint="Drop the rows with missing values first.",
            )
        mnames = [f"g{j + 1}" for j in range(G0.shape[1])]
        if moment_names is not None:
            if len(moment_names) != G0.shape[1]:
                raise MethodIncompatibility(
                    f"{_FN}: {len(moment_names)} moment_names for {G0.shape[1]} "
                    "conditions."
                )
            mnames = [str(v) for v in moment_names]
        formula = "E[g(theta)] = 0"
        key = {"G0": G0, "G1": g(t0 * 1.01 + 0.01)}
    else:
        if moment_names is not None or start is not None:
            raise MethodIncompatibility(
                f"{_FN}: start= and moment_names= go with a moment function."
            )
        iv = iv_data(moments, data, _FN, need_iv="(" in moments.partition("~")[2])
        names, mnames, formula = iv.names, iv.znames, moments
        t0 = iv.two_stage()
        y, W, Z = iv.y, iv.W, iv.Z

        def g(t: np.ndarray) -> np.ndarray:
            return np.asarray(Z * (y - W @ t)[:, None])

        G0 = g(t0)
        key = {"y": y, "W": W, "Z": Z}
    n, M = G0.shape
    k = len(names)
    if M < k:
        raise MethodIncompatibility(
            f"{_FN}: {M} moment conditions do not identify {k} parameters."
        )
    if n < M + 2:
        raise DataInsufficient(f"{_FN}: {n} observations for {M} conditions.")
    cols = _slack_columns(slack, mnames, k)
    J = len(cols)
    unit = G0.std(axis=0, ddof=1)[cols]
    m0, s0, prior_t, text = coefficient_prior(k, prior_mean, prior_var, prior_df, _FN)
    _, _, prior_v, _ = coefficient_prior(max(J, 1), 0.0, slack_prior_var, prior_df, _FN)

    def augmented(t: np.ndarray) -> np.ndarray:
        G = g(t[:k])
        if J:
            G = G.copy()
            G[:, cols] -= t[k:] * unit
        return G

    warm: Dict[str, Optional[np.ndarray]] = {"lam": None}

    def log_lik(t: np.ndarray) -> float:
        val, lam = tilt(augmented(t), warm["lam"])
        if np.isfinite(val):
            warm["lam"] = lam
        return val

    def log_post(t: np.ndarray) -> float:
        lp = prior_t(t[:k]) + (prior_v(t[k:]) if J else 0.0)
        return lp + log_lik(t)

    x0 = np.concatenate([t0, G0[:, cols].mean(axis=0) / unit if J else np.empty(0)])
    if not np.isfinite(log_post(x0)):
        raise MethodIncompatibility(
            f"{_FN}: no reweighting of the sample satisfies the moment conditions "
            "at the starting value.",
            recovery_hint="Start nearer to a solution of the conditions, for "
            "example at a GMM estimate.",
        )
    S = np.cov(G0, rowvar=False).reshape(M, M)
    Jac = np.empty((M, k + J))
    for j in range(k + J):
        h = 1e-5 * max(abs(x0[j]), 1.0)
        e = np.zeros(k + J)
        e[j] = h
        up, down = augmented(x0 + e), augmented(x0 - e)
        Jac[:, j] = (up.mean(axis=0) - down.mean(axis=0)) / (2 * h)
    scale2 = np.concatenate([s0**2, np.full(J, slack_prior_var)])
    try:
        info_m = n * Jac.T @ np.linalg.solve(S, Jac) + np.diag(1.0 / scale2)
        cov = np.linalg.inv(0.5 * (info_m + info_m.T))
        root = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            f"{_FN}: the moment conditions are linearly dependent in the sample."
        ) from exc
    # mode, searched in units of the large-sample covariance
    big = 1e10

    def neg(u: np.ndarray) -> float:
        v = log_post(x0 + root @ u)
        return -v if np.isfinite(v) else big

    opt = optimize.minimize(neg, np.zeros(k + J), method="BFGS")
    for _ in range(3):
        again = optimize.minimize(
            neg, opt.x, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11}
        )
        done = opt.fun - again.fun < 1e-9
        opt = again if again.fun <= opt.fun else opt
        if done:
            break
    mode = x0 + root @ opt.x
    hess = numerical_hessian(neg, opt.x)
    try:
        cov = root @ np.linalg.inv(0.5 * (hess + hess.T)) @ root.T
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = root @ root.T  # the large-sample covariance starts the tuning
    sampler = AdaptiveMH(log_post, mode, 0.5 * (cov + cov.T))
    key["prior"] = [m0, s0, prior_df, slack_prior_var, cols]
    pieces, rate = run_sampler(
        ctl,
        sampler,
        key,
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
    )
    drop_history(ctl._end)
    all_names = names + [f"slack:{mnames[c]}" for c in cols]
    res = assemble(
        BETELResult,
        ctl,
        pieces,
        all_names,
        level=level,
        burnin=burnin,
        info={
            "moments": mnames,
            "overidentifying": M - k - J,
            "slack_units": dict(zip([mnames[c] for c in cols], unit.tolist())),
        },
        model="betel",
        formula=formula,
        n_obs=n,
        sampler="adaptive Metropolis-Hastings",
        acceptance_rate=ctl.rate(
            rate, None if ctl.prev is None else ctl.prev.acceptance_rate
        ),
        prior={
            "parameters": text,
            **(
                {"slack": f"scale {np.sqrt(slack_prior_var):g}, centred at zero"}
                if J
                else {}
            ),
        },
    )
    if prior_df is None and is_default(prior_var, 1000.0):
        t = res.table.loc[names]
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            m0,
            s0,
        )
    res.mode = pd.Series(mode, index=all_names)
    res.log_likelihood_at_mode = float(log_lik(mode))
    res._parts = {"moments": augmented, "log_post": log_post}
    return res  # type: ignore[no-any-return]


__all__ = ["betel", "BETELResult"]
