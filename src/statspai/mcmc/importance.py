"""Importance sampling of a user-written posterior: ``sp.importance_sampling``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._deferred import stats
from .._frame_input import accepts_frames
from ..exceptions import ConvergenceFailure, ConvergenceWarning, MethodIncompatibility
from ..output._lineage import records_provenance
from ._core import spawn_rngs
from ._userpost import UserPosterior, check_data, laplace
from .deterministic import _check_level, _PosteriorTable

__all__ = ["importance_sampling", "ImportanceSamplingResult"]


@dataclass
class ImportanceSamplingResult(_PosteriorTable):
    """Weighted posterior draws (:func:`importance_sampling`).

    Attributes
    ----------
    table : pd.DataFrame
        Weighted posterior mean, standard deviation, Monte Carlo standard
        error of the mean and credible interval.
    draws : pd.DataFrame
        Draws from the proposal, on the natural scale.
    weights : np.ndarray
        Normalised importance weights.
    ess : float
        Effective sample size, ``1 / sum(weights ** 2)``.
    pareto_k : float
        Shape of the generalized Pareto tail of the weights. Above 0.7 the
        estimates are unreliable at practical sample sizes.
    max_weight : float
        Largest normalised weight.
    log_integral, log_integral_mcse : float
        Log of the integral of the density and its simulation error.
    log_marginal_likelihood : float or None
        ``log_integral`` when every parameter has a proper prior in
        ``priors=``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> fit = sp.importance_sampling(
    ...     lambda t: -0.5 * float(t @ t), [0.0, 0.0], draws=2000, seed=1)
    >>> isinstance(fit, sp.ImportanceSamplingResult)
    True
    >>> fit.pareto_k < 0.7
    True
    """

    table: pd.DataFrame
    draws: pd.DataFrame
    weights: np.ndarray
    ess: float
    pareto_k: float
    max_weight: float
    log_integral: float
    log_integral_mcse: float
    log_marginal_likelihood: Optional[float]
    proposal: Dict[str, Any]
    level: float
    n_obs: int
    prior: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    _post: Any = field(default=None, repr=False)

    def expect(self, fn: Callable[..., Any]) -> Tuple[Any, Any]:
        """Posterior mean of ``fn(theta)`` and its Monte Carlo standard
        error."""
        vals = self._values(fn, self.draws.to_numpy())
        mean = self.weights @ vals
        se = np.sqrt(self.weights**2 @ (vals - mean) ** 2)
        if mean.size == 1:
            return float(mean[0]), float(se[0])
        return mean, se

    def resample(self, n: int, seed: Optional[int] = None) -> pd.DataFrame:
        """``n`` equally weighted draws (sampling-importance-resampling,
        systematic)."""
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise MethodIncompatibility(f"n must be a positive integer; got {n!r}.")
        u = (np.random.default_rng(seed).random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.weights), u).clip(max=len(self.draws) - 1)
        return self.draws.iloc[idx].reset_index(drop=True)

    def summary(self) -> str:
        pct = f"{100 * self.level:g}%"
        show = self.table.rename(columns={"lower": f"[{pct}", "upper": "interval]"})
        label = (
            "Log integral of the density"
            if self.log_marginal_likelihood is None
            else "Log marginal likelihood"
        )
        lines = [
            "Posterior by importance sampling",
            f"Observations: {self.n_obs}    Draws: {len(self.draws)}    "
            f"Effective: {self.ess:.0f}    Pareto k: {self.pareto_k:.2f}    "
            f"Largest weight: {self.max_weight:.2g}",
            f"{label}: {self.log_integral:.4f} (MCSE {self.log_integral_mcse:.4f})",
            "",
            show.to_string(float_format=lambda v: f"{v:.5g}"),
        ]
        lines += [""] + [f"Note: {w}" for w in self.warnings] if self.warnings else []
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _read_proposal(
    proposal: Any, post: UserPosterior, dof: float
) -> Tuple[np.ndarray, np.ndarray, str]:
    if proposal is None:
        mode, cov = laplace(post, "importance_sampling")
        return mode, cov, "Laplace approximation at the mode"
    try:
        mean, cov = proposal["mean"], proposal["cov"]
        mean = np.atleast_1d(np.asarray(mean, dtype=float))
        cov = np.atleast_2d(np.asarray(cov, dtype=float))
        ok = mean.shape == (post.k,) and cov.shape == (post.k, post.k)
        linalg.cholesky(cov, lower=True)
    except (TypeError, KeyError, ValueError, IndexError, linalg.LinAlgError):
        ok = False
    if not ok:
        raise MethodIncompatibility(
            "sp.importance_sampling: proposal must be a dict with 'mean' "
            f"({post.k} numbers) and 'cov' (a positive definite matrix).",
            recovery_hint="Leave it out for the Laplace approximation.",
        )
    if not np.all((mean > post.lower) & (mean < post.upper)):
        raise MethodIncompatibility(
            "sp.importance_sampling: the proposal mean is outside the bounds.",
            recovery_hint="Give the mean on the natural scale, inside bounds=.",
        )
    u = post.to_u(mean)
    # delta method from the natural to the sampling scale
    step = 1e-6
    d = np.array(
        [
            (post.from_u(u + step * e)[i] - post.from_u(u - step * e)[i]) / (2 * step)
            for i, e in enumerate(np.eye(post.k))
        ]
    )
    return u, cov / np.outer(d, d), "supplied by the user"


@records_provenance("sp.importance_sampling", record_defaults=("seed",))
@accepts_frames
def importance_sampling(
    logpost: Callable[..., float],
    init: Any,
    data: Optional[pd.DataFrame] = None,
    *,
    priors: Optional[Mapping[str, Any]] = None,
    bounds: Optional[Mapping[str, Any]] = None,
    param_names: Optional[Any] = None,
    proposal: Optional[Mapping[str, Any]] = None,
    dof: float = 5.0,
    inflate: float = 1.2,
    adapt: int = 2,
    draws: int = 10000,
    smooth: bool = False,
    level: float = 0.95,
    seed: Optional[int] = None,
) -> ImportanceSamplingResult:
    """Posterior by importance sampling, with the diagnostics of the weights.

    Draws from a Student-t proposal are weighted by the ratio of the
    posterior to the proposal (Geweke 1989). The proposal starts at the
    Laplace approximation and is re-fitted to the weighted draws ``adapt``
    times; only the last, independent set of draws enters the results.

    Parameters
    ----------
    logpost : callable
        Log posterior up to a constant, or the log likelihood when
        ``priors`` is given; called as in :func:`statspai.bayes_custom`.
    init : sequence of float or dict
        Starting values for the search of the mode.
    data : pd.DataFrame, optional
        Passed to ``logpost`` as its second argument.
    priors, bounds : dict, optional
        As in :func:`statspai.bayes_custom`. Sampling is on the log or logit
        scale of a bounded parameter.
    param_names : sequence of str, optional
        Names when ``init`` is a sequence.
    proposal : dict, optional
        ``{"mean": ..., "cov": ...}`` on the natural scale, in place of the
        Laplace approximation.
    dof : float, default 5
        Degrees of freedom of the proposal; ``np.inf`` for a normal one.
        The weights have finite variance only if the proposal has heavier
        tails than the posterior.
    inflate : float, default 1.2
        Factor on the proposal's standard deviations.
    adapt : int, default 2
        Number of rounds in which mean and covariance are re-estimated from
        the weighted draws; 0 keeps the first proposal.
    draws : int, default 10000
        Draws per round.
    smooth : bool, default False
        Use Pareto-smoothed weights (:func:`statspai.psis`) in the
        estimates. Less variance when the largest weights dominate, at the
        price of a small bias.
    level : float, default 0.95
        Mass of the credible intervals.
    seed : int, optional

    Returns
    -------
    ImportanceSamplingResult

    Notes
    -----
    The effective sample size ``1 / sum(w ** 2)`` is computed from the same
    weights it judges, so it looks fine when the draws have missed a region
    altogether. The Pareto shape ``k`` looks at the tail of the weights and
    catches the case of a proposal that is too narrow; a
    ``ConvergenceWarning`` is raised above 0.7.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"y": [1.2, 0.4, 2.2, 1.9, 0.8, 1.4]})
    >>> def loglik(p, d):
    ...     z = (d["y"].to_numpy() - p["mu"]) / p["sigma"]
    ...     return float(-z.size * np.log(p["sigma"]) - 0.5 * z @ z)
    >>> fit = sp.importance_sampling(
    ...     loglik, {"mu": 1.0, "sigma": 1.0}, data=df, seed=1, draws=4000,
    ...     priors={"mu": "normal(0, sd=5)", "sigma": "half_cauchy(0, 2)"})
    >>> fit.ess > 2000
    True

    References
    ----------
    geweke1989bayesian, vehtari2024pareto
    """
    from .crossval import psis

    _check_level(level)
    check_data("importance_sampling", data)
    for nm, val, low in (("draws", draws, 100), ("adapt", adapt, 0)):
        if not isinstance(val, (int, np.integer)) or val < low:
            raise MethodIncompatibility(
                f"sp.importance_sampling: {nm} must be an integer >= {low}; got "
                f"{val!r}."
            )
    if not dof > 0 or not inflate > 0:
        raise MethodIncompatibility(
            "sp.importance_sampling: dof and inflate must be positive."
        )
    post = UserPosterior(
        "importance_sampling",
        logpost,
        init,
        data,
        priors=priors,
        bounds=bounds,
        param_names=param_names,
    )
    if proposal is None and not np.isfinite(post.log_kernel(post.u0)):
        raise MethodIncompatibility(
            "sp.importance_sampling: the log posterior at init= is not finite.",
            recovery_hint="Pass starting values inside the support.",
        )
    mean, cov, source = _read_proposal(proposal, post, dof)
    rngs = spawn_rngs(seed, int(adapt) + 1)
    k = post.k
    for rnd, rng in enumerate(rngs):
        chol = inflate * linalg.cholesky(0.5 * (cov + cov.T), lower=True)
        z = rng.standard_normal((draws, k))
        if np.isfinite(dof):
            z = z / np.sqrt(rng.chisquare(dof, draws) / dof)[:, None]
            log_q = stats.multivariate_t.logpdf(z, np.zeros(k), np.eye(k), dof)
        else:
            log_q = -0.5 * (z * z).sum(axis=1) - 0.5 * k * np.log(2.0 * np.pi)
        log_q = np.atleast_1d(log_q) - np.log(np.diag(chol)).sum()
        u = mean + z @ chol.T
        lr = np.array([post.log_kernel(v) for v in u]) - log_q
        if not np.isfinite(lr).any():
            raise ConvergenceFailure(
                "sp.importance_sampling: no draw of the proposal has positive "
                "posterior density.",
                recovery_hint="Pass proposal= with a mean inside the posterior.",
            )
        lw = lr - special.logsumexp(lr)
        if rnd < len(rngs) - 1:
            # a tempered update: capped weights keep one draw from setting
            # the next proposal
            w = np.exp(lw)
            w = np.minimum(w, 1.0 / np.sqrt(draws))
            w /= w.sum()
            m = w @ u
            c = (u - m).T @ ((u - m) * w[:, None])
            if np.linalg.eigvalsh(c).min() > 1e-12 * np.trace(c):
                mean, cov = m, c
    finite = np.where(np.isfinite(lr), lr, np.min(lr[np.isfinite(lr)]) - 700.0)
    ps = psis(finite)
    khat = float(ps.pareto_k[0])
    log_int = float(special.logsumexp(lr) - np.log(draws))
    if smooth:
        # the smoothed ratios on their own scale keep the integral
        sm = ps.log_weights[:, 0]
        anchor = int(np.argsort(finite)[draws // 2])
        log_int = float(
            special.logsumexp(sm - sm[anchor] + finite[anchor]) - np.log(draws)
        )
        lw = sm
    w = np.exp(lw)
    w /= w.sum()
    ess = float(1.0 / (w @ w))
    theta = post.from_u(u)
    est = w @ theta
    sd = np.sqrt(w @ (theta - est) ** 2)
    mcse = np.sqrt(w**2 @ (theta - est) ** 2)
    lo_p = 0.5 * (1.0 - level)
    qs = np.empty((k, 3))
    for j in range(k):
        order = np.argsort(theta[:, j])
        cum = np.cumsum(w[order]) - 0.5 * w[order]
        qs[j] = np.interp([lo_p, 0.5, 1.0 - lo_p], cum, theta[order, j])
    table = pd.DataFrame(
        {
            "mean": est,
            "sd": sd,
            "mcse": mcse,
            "lower": qs[:, 0],
            "median": qs[:, 1],
            "upper": qs[:, 2],
        },
        index=post.names,
    )
    notes: List[str] = []
    if khat > 0.7:
        notes.append(
            f"Pareto k is {khat:.2f}: a few draws carry most of the weight and the "
            "estimates are unreliable. Raise inflate= or draws=, lower dof=, or use "
            "sp.bayes_custom."
        )
        warnings.warn(
            "sp.importance_sampling: " + notes[0], ConvergenceWarning, stacklevel=2
        )
    return ImportanceSamplingResult(
        table=table,
        draws=pd.DataFrame(theta, columns=post.names),
        weights=w,
        ess=ess,
        pareto_k=khat,
        max_weight=float(w.max()),
        log_integral=log_int,
        log_integral_mcse=float(np.sqrt(max(1.0 / ess - 1.0 / draws, 0.0))),
        log_marginal_likelihood=log_int if post.proper else None,
        proposal={"mean": mean, "cov": cov, "dof": float(dof), "source": source},
        level=level,
        n_obs=0 if data is None else len(data),
        prior=post.describe(),
        warnings=notes,
        _post=post,
    )
