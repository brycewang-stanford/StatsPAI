"""Bayesian stochastic frontier: ``sp.bayes_frontier``.

    y_it = x_it' b + v_it - u_i        (production; ``+ u_i`` for a cost frontier)
    v_it ~ N(0, sigma_v^2),   u_i >= 0

The inefficiencies integrate out in closed form for the exponential, the
half-normal and the truncated normal distribution, with one observation per
unit or a panel. The sampler therefore works on the posterior of
``(b, sigma_v, sigma_u, mu)`` alone; given these each ``u_i`` is a truncated
normal and is drawn afterwards. The usual Gibbs sampler that alternates
between ``u`` and the parameters has the same stationary distribution and
mixes more slowly the larger the noise is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._deferred import stats
from .._input_validation import check_columns, require_finite
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, is_default, normal_prior, note_default_prior
from ..mcmc._ts_common import (
    CITATIONS,
    TITLES,
    MarginalModel,
    check_level,
    choice,
    run_marginal,
)
from ..mcmc.regress import BayesRegressResult
from ..output._lineage import records_provenance

FN = "sp.bayes_frontier"
_LOG2PI = float(np.log(2.0 * np.pi))


@dataclass(repr=False)
class BayesFrontierResult(BayesRegressResult):
    """Posterior of :func:`bayes_frontier`.

    It has everything of :class:`BayesRegressResult` plus ``efficiency``:
    one row per unit with the posterior mean, standard deviation and
    credible interval of ``exp(-u_i)`` and the posterior mean of the
    inefficiency ``u_i``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=150)
    >>> y = 1 + 0.5 * x + 0.2 * rng.normal(size=150) - rng.exponential(0.4, 150)
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> fit = sp.bayes_frontier(df, "y", ["x"], draws=300, burnin=300, seed=1)
    >>> isinstance(fit, sp.BayesFrontierResult)
    True
    >>> bool(fit.efficiency["mean"].between(0, 1).all())
    True
    """

    efficiency: Optional[pd.DataFrame] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_citation_keys", CITATIONS["frontier"])

    @property
    def method(self) -> str:
        """Name of the model and its sampler, for the payload."""
        return f"{TITLES['frontier']} ({self.sampler})"

    def summary(self) -> str:
        """Text table of the posterior, with the mean efficiency."""
        lines = super().summary().split("\n")
        lines[0] = f"{TITLES['frontier']}    {self.formula}"
        lines.append("")
        lines.append(
            f"Mean efficiency {self.model_info['mean_efficiency']:.4f} over "
            f"{self.model_info['n_units']} units"
        )
        return "\n".join(lines)

    def _design(self, data: Optional[pd.DataFrame]) -> np.ndarray:
        raise MethodIncompatibility(
            f"{FN}: predict() is not available; the frontier is x'b with b in "
            "result.draws.",
            recovery_hint="Use result.efficiency for the units of the sample.",
        )


class FrontierModel(MarginalModel):
    """Kernel over ``(whitened b, log sigma_v^2, log sigma_u^2 or log
    lambda, mu)`` with the inefficiencies integrated out."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        unit: np.ndarray,
        names: Sequence[str],
        *,
        dist: str,
        sign: float,
        beta_prior: Tuple[np.ndarray, np.ndarray, np.ndarray],
        sigma2_prior: Tuple[float, float],
        ineff_prior: Tuple[float, float],
        mu_prior: Tuple[float, float],
    ) -> None:
        self.y, self.X, self.unit_code = y, X, unit
        self.n_units = int(unit.max()) + 1
        self.T = np.bincount(unit, minlength=self.n_units).astype(float)
        self.k = X.shape[1]
        self.dist, self.sign = dist, float(sign)
        self.b0, self.cov0, self.prec0 = beta_prior
        self.logdet0 = float(np.linalg.slogdet(self.cov0)[1])
        self.sigma2_prior, self.ineff_prior = sigma2_prior, ineff_prior
        self.mu_prior = mu_prior
        self.names = list(names) + ["sigma_v", "sigma_u"]
        if dist == "truncated-normal":
            self.names.append("mu")
        self.b_ols = _lstsq(X, y, rcond=None)[0]
        res = y - X @ self.b_ols
        self.s2 = float(res @ res) / max(y.size - self.k, 1)
        prec = X.T @ X / self.s2
        # b = b_ols + A z, so that z has unit scale
        self.A = linalg.solve_triangular(
            linalg.cholesky(prec, lower=True), np.eye(self.k), lower=True
        ).T
        self.log_A = float(np.log(np.abs(np.diag(self.A))).sum())
        self.A_inv = np.linalg.inv(self.A)
        self.resid = res

    # -- transforms --------------------------------------------------------
    def to_u(self, draws: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(draws, dtype=float))
        u = d.copy()
        u[:, : self.k] = (d[:, : self.k] - self.b_ols) @ self.A_inv.T
        u[:, self.k : self.k + 2] = 2.0 * np.log(d[:, self.k : self.k + 2])
        return u

    def from_u(self, u: np.ndarray) -> np.ndarray:
        d = np.array(np.atleast_2d(u), dtype=float)
        d[:, : self.k] = self.b_ols + d[:, : self.k] @ self.A.T
        d[:, self.k : self.k + 2] = np.exp(0.5 * d[:, self.k : self.k + 2])
        return d

    # -- densities ---------------------------------------------------------
    def conditional(self, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean and standard deviation of the normal whose positive part is
        the distribution of ``u_i`` given the parameters, and the composed
        residuals (``u + v`` sign convention)."""
        b, sv2 = th[: self.k], th[self.k] ** 2
        e = self.sign * (self.y - self.X @ b)
        ebar = np.bincount(self.unit_code, e, self.n_units) / self.T
        if self.dist == "exponential":
            s2 = sv2 / self.T
            m = ebar - s2 / th[self.k + 1]
        else:
            su2 = th[self.k + 1] ** 2
            mu = th[self.k + 2] if self.dist == "truncated-normal" else 0.0
            s2 = 1.0 / (self.T / sv2 + 1.0 / su2)
            m = s2 * (self.T * ebar / sv2 + mu / su2)
        return m, np.sqrt(s2), e

    def log_likelihood(self, th: np.ndarray) -> float:
        """Log-likelihood with the inefficiencies integrated out."""
        m, s, e = self.conditional(th)
        sv2 = th[self.k] ** 2
        val = -0.5 * e.size * (_LOG2PI + np.log(sv2)) - 0.5 * float(e @ e) / sv2
        val += float(
            (0.5 * (m / s) ** 2 + np.log(s) + special.log_ndtr(m / s)).sum()
        ) + (0.5 * _LOG2PI * self.n_units)
        if self.dist == "exponential":
            val -= self.n_units * np.log(th[self.k + 1])
        else:
            su = th[self.k + 1]
            mu = th[self.k + 2] if self.dist == "truncated-normal" else 0.0
            val -= self.n_units * (
                np.log(su)
                + 0.5 * _LOG2PI
                + 0.5 * (mu / su) ** 2
                + float(special.log_ndtr(mu / su))
            )
        return float(val)

    def log_prior(self, th: np.ndarray) -> float:
        """Log prior density of ``(b, sigma_v^2, sigma_u^2 or lambda, mu)``."""
        d = th[: self.k] - self.b0
        val = -0.5 * (self.k * _LOG2PI + self.logdet0 + float(d @ self.prec0 @ d))
        a, b = self.sigma2_prior
        val += float(stats.invgamma.logpdf(th[self.k] ** 2, a / 2.0, scale=b / 2.0))
        a, b = self.ineff_prior
        if self.dist == "exponential":
            val += float(stats.invgamma.logpdf(th[self.k + 1], a, scale=b))
        else:
            val += float(
                stats.invgamma.logpdf(th[self.k + 1] ** 2, a / 2.0, scale=b / 2.0)
            )
        if self.dist == "truncated-normal":
            m, v = self.mu_prior
            val += -0.5 * (_LOG2PI + np.log(v) + (th[self.k + 2] - m) ** 2 / v)
        return float(val)

    def log_kernel(self, u: np.ndarray) -> float:
        u = np.asarray(u, dtype=float)
        if np.any(np.abs(u[self.k : self.k + 2]) > 200.0):
            return -float("inf")
        th = self.from_u(u[None, :])[0]
        with np.errstate(all="ignore"):
            val = self.log_likelihood(th) + self.log_prior(th)
        # Jacobians: b = A z; sigma^2 = exp(w); lambda = exp(w / 2)
        val += self.log_A + u[self.k]
        if self.dist == "exponential":
            val += 0.5 * u[self.k + 1] - np.log(2.0)
        else:
            val += u[self.k + 1]
        return float(val) if np.isfinite(val) else -np.inf

    def start(self) -> np.ndarray:
        # corrected OLS by the method of moments, kept away from zero
        e = self.sign * self.resid
        m3 = max(float(np.mean((e - e.mean()) ** 3)), 1e-3 * self.s2**1.5)
        if self.dist == "exponential":
            su, shift = (m3 / 2.0) ** (1.0 / 3.0), 1.0
        else:
            su = (m3 / (np.sqrt(2.0 / np.pi) * (4.0 / np.pi - 1.0))) ** (1.0 / 3.0)
            shift = float(np.sqrt(2.0 / np.pi))
        su = min(su, 1.5 * np.sqrt(self.s2))
        sv2 = max(self.s2 - 0.4 * su * su, 0.1 * self.s2)
        z = np.zeros(self.k)
        ones = np.ptp(self.X, axis=0) == 0.0
        if ones.any():
            b = self.b_ols.copy()
            at = int(np.argmax(ones))
            b[at] -= self.sign * shift * su / self.X[0, at]
            z = self.A_inv @ (b - self.b_ols)
        tail = [np.log(sv2), 2.0 * np.log(su)]
        if self.dist == "truncated-normal":
            tail.append(0.0)
        return np.asarray(np.r_[z, tail])


def _inefficiency_prior(
    dist: str, prior: Optional[Tuple[float, float]], median: float
) -> Tuple[Tuple[float, float], str]:
    """The prior of the scale of ``u`` and its description."""
    if prior is None:
        if not 0.0 < median < 1.0:
            raise MethodIncompatibility(
                f"{FN}: median_efficiency must be in (0, 1); got {median!r}.",
                recovery_hint="0.875 says half of the units lose less than 12.5 "
                "percent of output, before seeing the data.",
            )
        r = -float(np.log(median))
        prior = (1.0, r) if dist == "exponential" else (1.0, r * r)
    else:
        prior = (float(prior[0]), float(prior[1]))
        if min(prior) <= 0:
            raise MethodIncompatibility(
                f"{FN}: inefficiency_prior needs two positive numbers.",
                recovery_hint="Or use median_efficiency= and leave it out.",
            )
    a, b = prior
    text = (
        f"1 / sigma_u ~ Gamma({a:g}, rate {b:g})"
        if dist == "exponential"
        else f"sigma_u^2 ~ IG({a / 2:g}, {b / 2:g})"
    )
    return prior, text


def _efficiencies(
    mdl: FrontierModel,
    draws: np.ndarray,
    rng: np.random.Generator,
    level: float,
    index: Any,
) -> pd.DataFrame:
    """Posterior of ``exp(-u_i)``: exact conditional means averaged over the
    draws, and quantiles of one draw of ``u`` per parameter draw."""
    take = np.linspace(0, len(draws) - 1, min(len(draws), 4000)).astype(int)
    te, ineff = np.zeros(mdl.n_units), np.zeros(mdl.n_units)
    sims = np.empty((take.size, mdl.n_units), dtype=np.float32)
    for i, th in enumerate(draws[take]):
        m, s, _ = mdl.conditional(th)
        r = m / s
        logp = special.log_ndtr(r)
        te += np.exp(-m + 0.5 * s * s + special.log_ndtr(r - s) - logp)
        ineff += m + s * np.exp(-0.5 * r * r - 0.5 * _LOG2PI - logp)
        # inverse cdf in the upper tail: u = m - s Phi^{-1}(p Phi(m / s))
        u = m - s * special.ndtri_exp(np.log(rng.random(m.size)) + logp)
        sims[i] = np.exp(-np.maximum(u, 0.0))
    lo = (1.0 - level) / 2.0
    q = np.quantile(sims, [lo, 1.0 - lo], axis=0)
    return pd.DataFrame(
        {
            "mean": te / take.size,
            "sd": sims.std(axis=0, ddof=1),
            "lower": q[0],
            "upper": q[1],
            "inefficiency": ineff / take.size,
        },
        index=index,
    )


@records_provenance(FN, record_defaults=("seed",))
def bayes_frontier(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    *,
    dist: str = "exponential",
    id: Optional[str] = None,  # noqa: A002
    cost: bool = False,
    prior_mean: Any = 0.0,
    prior_var: Any = 1e4,
    sigma2_prior: Tuple[float, float] = (0.001, 0.001),
    median_efficiency: float = 0.875,
    inefficiency_prior: Optional[Tuple[float, float]] = None,
    mu_prior: Tuple[float, float] = (0.0, 1.0),
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesFrontierResult:
    """Bayesian stochastic production or cost frontier, cross-section or panel.

    ``y_it = x_it' b + v_it - u_i`` with normal noise ``v`` and an
    inefficiency ``u_i >= 0`` that is exponential, half-normal or truncated
    normal (``+ u_i`` with ``cost=True``). With ``y`` in logs ``exp(-u_i)``
    is the efficiency of unit ``i``; its posterior carries the uncertainty of
    the parameters, which the point estimates of :func:`statspai.frontier`
    leave out.

    Parameters
    ----------
    data : DataFrame
        Rows with a missing value in a column used are dropped.
    y : str
        Dependent variable, in logs.
    x : list of str
        Regressors of the frontier; a constant is added.
    dist : {'exponential', 'half-normal', 'truncated-normal'}
        Distribution of ``u``, default ``'exponential'``. ``sigma_u`` is the
        mean of the exponential, and the scale of the normal before
        truncation otherwise; ``mu`` is the location of the truncated normal.
    id : str, optional
        Unit identifier of a panel: ``u_i`` is then constant over the rows of
        a unit (Pitt and Lee's model). Default: every row is a unit.
    cost : bool, default False
        Cost frontier: the composed error is ``v + u``.
    prior_mean, prior_var : float or array, default 0 and 1e4
        Normal prior of the coefficients, the constant first, as in
        :func:`statspai.bayes_regress`.
    sigma2_prior : (alpha0, delta0), default (0.001, 0.001)
        ``sigma_v^2 ~ IG(alpha0 / 2, delta0 / 2)``.
    median_efficiency : float, default 0.875
        Prior median ``r`` of the efficiency ``exp(-u)``. The exponential
        model then has ``1 / sigma_u ~ Gamma(1, -ln r)``; the half-normal one
        ``sigma_u^2 ~ IG(1/2, (ln r)^2 / 2)``, which makes ``u`` half-Cauchy
        with median ``-ln r``. The truncated normal model uses the second
        prior, and ``r`` is its median only at ``mu = 0``.
    inefficiency_prior : (a, b), optional
        Overrides ``median_efficiency``: ``1 / sigma_u ~ Gamma(a, rate b)``
        for the exponential, ``sigma_u^2 ~ IG(a / 2, b / 2)`` otherwise.
    mu_prior : (mean, variance), default (0, 1)
        Normal prior of ``mu`` (``dist='truncated-normal'``). The data say
        little about ``mu`` and ``sigma_u`` separately, so this prior
        matters.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits, continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesFrontierResult
        ``params`` holds ``Intercept``, the coefficients, ``sigma_v``,
        ``sigma_u`` and ``mu``; ``efficiency`` one row per unit.
        ``log_marginal_likelihood()`` compares the distributions of ``u``.

    Notes
    -----
    The likelihood is the one :func:`statspai.frontier` maximises for a
    cross-section. A flat prior on the scale of ``u`` would leave the
    posterior improper, because the likelihood does not vanish as
    ``sigma_u`` goes to zero; the prior above is proper and weak.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=200)
    >>> y = 1 + 0.5 * x + 0.2 * rng.normal(size=200) - rng.exponential(0.4, 200)
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> fit = sp.bayes_frontier(df, "y", ["x"], draws=1000, burnin=500, seed=1)
    >>> list(fit.params.index)
    ['Intercept', 'x', 'sigma_v', 'sigma_u']
    >>> fit.efficiency.shape
    (200, 5)

    References
    ----------
    [@vandenbroeck1994stochastic], [@koop1997bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    dist = choice(
        dist, ("exponential", "half-normal", "truncated-normal"), "dist", FN
    )  # fmt: skip
    x = [x] if isinstance(x, str) else list(x)
    ctl = ChainRun(
        "bayes_frontier",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    check_columns(
        data,
        {"y": y, **{f"x[{i}]": c for i, c in enumerate(x)}, "id": id},
        function=FN,
    )
    cols = [y, *x] + ([] if id is None else [id])
    df = data[list(dict.fromkeys(cols))].dropna()
    require_finite(df, [y, *x], function=FN)
    for c in [y, *x]:
        if not (
            pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
        ):
            raise MethodIncompatibility(
                f"{FN}: column {c!r} is not numeric.",
                recovery_hint="Make indicator columns from a text variable first "
                "(pd.get_dummies).",
            )
    from ..core._collinear import drop_collinear_names

    x, omitted = drop_collinear_names(df, x, FN, stacklevel=3)
    yv = df[y].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df)), df[x].to_numpy(dtype=float)])
    if id is None:
        unit, index = np.arange(len(df)), df.index
    else:
        unit, index = pd.factorize(df[id], sort=True)
        index = pd.Index(index, name=id)
    n, k = X.shape
    if n < k + 5 or len(index) < 5:
        raise DataInsufficient(
            f"{FN}: {n} rows in {len(index)} units are too few for {k} "
            "coefficients and the two variances.",
            recovery_hint="Use more units or fewer regressors.",
        )
    a0, d0 = (float(v) for v in sigma2_prior)
    m0, v0 = (float(v) for v in mu_prior)
    if min(a0, d0, v0) <= 0:
        raise MethodIncompatibility(
            f"{FN}: sigma2_prior and the variance in mu_prior must be positive.",
            recovery_hint="Use sigma2_prior=(0.001, 0.001), mu_prior=(0, 1).",
        )
    names = ["Intercept", *x]
    ineff, ineff_text = _inefficiency_prior(dist, inefficiency_prior, median_efficiency)
    mdl = FrontierModel(
        yv,
        X,
        unit,
        names,
        dist=dist,
        sign=1.0 if cost else -1.0,
        beta_prior=normal_prior(k, prior_mean, prior_var, names),
        sigma2_prior=(a0, d0),
        ineff_prior=ineff,
        mu_prior=(m0, v0),
    )
    pieces, rate = run_marginal(
        ctl,
        mdl,
        {
            "y": yv,
            "X": X,
            "unit": unit,
            "spec": [dist, bool(cost)],
            "prior": [mdl.b0, mdl.cov0, a0, d0, *ineff, m0, v0],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
        support_text="sigma_v and sigma_u must be positive",
    )
    stated: Dict[str, Any] = {
        "coefficients": "N(prior_mean, prior_var)",
        "sigma_v2": f"IG({a0 / 2:g}, {d0 / 2:g})",
        "sigma_u": ineff_text,
    }
    if dist == "truncated-normal":
        stated["mu"] = f"N({m0:g}, {v0:g})"
    info: Dict[str, Any] = {
        "dist": dist,
        "cost": bool(cost),
        "n_units": int(mdl.n_units),
        "panel": id is not None,
        "omitted_collinear": list(omitted),
    }
    res: BayesFrontierResult = assemble(
        BayesFrontierResult,
        ctl,
        pieces,
        mdl.names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="frontier",
        formula=f"{y} ~ " + " + ".join(x) + f", {dist} inefficiency",
        n_obs=n,
        sampler="Metropolis mixture, inefficiencies integrated out",
        acceptance_rate=rate,
        prior=stated,
        _model=mdl,
    )
    rng = np.random.default_rng(None if seed is None else [int(seed), 1])
    res.efficiency = _efficiencies(mdl, res.draws.to_numpy(), rng, level, index)
    info["mean_efficiency"] = float(res.efficiency["mean"].mean())
    if is_default(prior_mean, 0.0) and is_default(prior_var, 1e4):
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            res.params.to_numpy()[:k],
            res.std_errors.to_numpy()[:k],
            mdl.b0,
            np.sqrt(np.diag(mdl.cov0)),
            stacklevel=4,
        )
    return res


__all__: List[str] = ["bayes_frontier", "BayesFrontierResult"]
