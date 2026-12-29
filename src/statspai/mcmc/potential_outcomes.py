"""Model-based imputation of missing potential outcomes in randomised
experiments: ``sp.bayes_impute_po``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._input_validation import check_columns, require_finite
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, rinvgamma, rinvwishart, rmvnorm_prec
from ._gibbs import run_sampler
from ._polyagamma import rpolyagamma
from .regress import BayesRegressResult

_FN = "sp.bayes_impute_po"


@dataclass
class BayesPOResult(BayesRegressResult):
    """Posterior of the causal effects of an experiment, from
    :func:`bayes_impute_po`.

    Everything of :class:`BayesRegressResult`. The first parameters are the
    effects: ``ate``, the average over the units of the experiment;
    ``ate_super``, the average in the population they were drawn from;
    ``att``, the average over the treated units; ``qte[q]``, the difference
    between the ``q`` quantiles of the two sets of potential outcomes. The
    parameters of the outcome model follow.

    Attributes
    ----------
    potential_outcomes : pd.DataFrame
        For every unit, both potential outcomes: the observed one and the
        posterior mean and sd of the other.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"w": rng.permutation([0, 1] * 30)})
    >>> d["y"] = 1 + 0.5 * d["w"] + rng.normal(size=60)
    >>> fit = sp.bayes_impute_po(d, "y", "w", draws=500, burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesPOResult)
    True
    >>> bool(fit.std_errors["ate"] < fit.std_errors["ate_super"])
    True
    """

    potential_outcomes: pd.DataFrame = field(default_factory=pd.DataFrame)

    _citation_keys = ("imbens2015causal", "rubin1978bayesian")


class _Base:
    """Imputation and the effects, shared by the two outcome models."""

    def __init__(
        self, y: np.ndarray, w: np.ndarray, X: np.ndarray, quantiles: Sequence[float]
    ) -> None:
        self.y, self.w, self.X, self.q = y, w, X, list(quantiles)
        self.n, self.p = X.shape
        self.total = np.zeros(self.n)
        self.square = np.zeros(self.n)
        self.count = 0

    def effects(self, other: np.ndarray, supers: float) -> np.ndarray:
        y1 = np.where(self.w, self.y, other)
        y0 = np.where(self.w, other, self.y)
        d = y1 - y0
        out = [d.mean(), supers, d[self.w].mean()]
        if self.q:
            out += list(np.quantile(y1, self.q) - np.quantile(y0, self.q))
        return np.array(out)

    def keep(self, st: Dict[str, Any]) -> None:
        self.total += st["other"]
        self.square += st["other"] ** 2
        self.count += 1


class _Normal(_Base):
    """Normal outcomes; arm-specific constants, slopes and variances, and
    stratum effects drawn after the coefficients, which are drawn with them
    integrated out."""

    def __init__(
        self,
        y: np.ndarray,
        w: np.ndarray,
        X: np.ndarray,
        quantiles: Sequence[float],
        common: bool,
        equal: bool,
        rho: float,
        strata: Optional[np.ndarray],
        strata_common: bool,
        prior: Dict[str, Any],
    ) -> None:
        super().__init__(y, w, X, quantiles)
        self.equal, self.rho, self.pr = equal, rho, prior
        one = np.ones(self.n)
        self.D = [self._rows(0, common, one), self._rows(1, common, one)]
        self.k = self.D[0].shape[1]
        self.own = np.where(w[:, None], self.D[1], self.D[0])
        self.arm = [~w, w]
        self.XX = [self.own[a].T @ self.own[a] for a in self.arm]
        self.Xy = [self.own[a].T @ y[a] for a in self.arm]
        self.N = [int(a.sum()) for a in self.arm]
        self.g = strata
        if strata is not None:
            self.J = int(strata.max()) + 1
            self.m = 1 if strata_common else 2
            self.c = np.zeros((2, self.J))
            self.sx = np.zeros((2, self.J, self.k))
            self.sy = np.zeros((2, self.J))
            for a in (0, 1):
                s = strata[self.arm[a]]
                np.add.at(self.c[a], s, 1.0)
                np.add.at(self.sx[a], s, self.own[self.arm[a]])
                np.add.at(self.sy[a], s, y[self.arm[a]])

    def _rows(self, a: int, common: bool, one: np.ndarray) -> np.ndarray:
        """Design of everyone under arm ``a``."""
        zero = np.zeros(self.n)
        cols = [one if a == 0 else zero, one if a == 1 else zero]
        if common:
            return np.column_stack([*cols, self.X])
        Z = np.zeros_like(self.X)
        pair = [self.X, Z] if a == 0 else [Z, self.X]
        return np.column_stack([*cols, *pair])

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        s2 = [float(np.var(self.y[a], ddof=1)) for a in self.arm]
        if jitter:
            s2 = [v * float(rng.uniform(0.5, 2.0)) for v in s2]
        st: Dict[str, Any] = {"s2": np.array(s2)}
        if self.g is not None:
            st["Om"] = 0.3 * float(np.mean(s2)) * np.eye(self.m)
        return st

    def _group_terms(
        self, s2: np.ndarray, Om: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(Om^-1 + Z'R^-1 Z)^-1``, ``Z'R^-1 X`` and ``Z'R^-1 y`` by stratum."""
        c, sx, sy = self.c / s2[:, None], self.sx / s2[:, None, None], None
        sy = self.sy / s2[:, None]
        Oi = np.linalg.inv(Om)
        if self.m == 1:
            V = 1.0 / (Oi[0, 0] + c.sum(axis=0))
            return V[:, None, None], sx.sum(axis=0)[:, None], sy.sum(axis=0)[:, None]
        P = np.broadcast_to(Oi, (self.J, 2, 2)).copy()
        P[:, 0, 0] += c[0]
        P[:, 1, 1] += c[1]
        return np.linalg.inv(P), np.stack([sx[0], sx[1]], axis=1), sy.T

    def step(
        self, rng: np.random.Generator, st: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        s2, pr = st["s2"], self.pr
        P = self.XX[0] / s2[0] + self.XX[1] / s2[1] + np.diag(1.0 / pr["var"])
        r = self.Xy[0] / s2[0] + self.Xy[1] / s2[1] + pr["mean"] / pr["var"]
        out: Dict[str, Any] = {}
        if self.g is not None:
            V, zx, zy = self._group_terms(s2, st["Om"])
            P = P - np.einsum("jak,jab,jbl->kl", zx, V, zx)
            r = r - np.einsum("jak,jab,jb->k", zx, V, zy)
        b, _ = rmvnorm_prec(rng, r, 0.5 * (P + P.T))
        fit = [self.D[0] @ b, self.D[1] @ b]
        if self.g is not None:
            m = np.einsum("jab,jb->ja", V, zy - np.einsum("jak,k->ja", zx, b))
            L = np.linalg.cholesky(V)
            u = m + np.einsum("jab,jb->ja", L, rng.standard_normal(m.shape))
            nu, S0 = pr["strata"]
            out["Om"] = rinvwishart(rng, nu + self.J, S0 + u.T @ u)
            out["u"] = u
            fit = [fit[0] + u[self.g, 0], fit[1] + u[self.g, -1]]
        e = self.y - np.where(self.w, fit[1], fit[0])
        ss = [float(e[a] @ e[a]) for a in self.arm]
        a0, b0 = pr["ig"]
        if self.equal:
            v = rinvgamma(rng, a0 + 0.5 * self.n, b0 + 0.5 * sum(ss))
            s2 = np.array([v, v])
        else:
            s2 = np.array(
                [rinvgamma(rng, a0 + 0.5 * self.N[j], b0 + 0.5 * ss[j]) for j in (0, 1)]
            )
        # the missing outcome given the observed one
        so = np.sqrt(np.where(self.w, s2[1], s2[0]))
        sm = np.sqrt(np.where(self.w, s2[0], s2[1]))
        mean = np.where(self.w, fit[0], fit[1]) + self.rho * sm / so * e
        z = rng.standard_normal(self.n)
        out["other"] = mean + sm * np.sqrt(1.0 - self.rho**2) * z
        out["super"] = float((fit[1] - fit[0]).mean())
        out.update(b=b, s2=s2)
        return out, 1.0

    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        out = [self.effects(st["other"], st["super"]), st["b"], np.sqrt(st["s2"])]
        if self.g is not None:
            Om = st["Om"]
            sd = np.sqrt(np.diag(Om))
            out.append(sd)
            if self.m == 2:
                out.append(np.array([Om[0, 1] / (sd[0] * sd[1])]))
        return np.concatenate(out)


class _TwoPart(_Base):
    """A logit for a positive outcome and a normal model for its log, both
    separate by arm."""

    def __init__(
        self,
        y: np.ndarray,
        w: np.ndarray,
        X: np.ndarray,
        quantiles: Sequence[float],
        prior: Dict[str, Any],
    ) -> None:
        super().__init__(y, w, X, quantiles)
        self.D = np.column_stack([np.ones(self.n), X])
        self.k, self.pr = self.D.shape[1], prior
        self.pos = y > 0
        self.arm = [~w, w]
        self.ly = np.log(np.where(self.pos, y, 1.0))

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        g: np.ndarray = np.zeros((2, self.k))
        if jitter:
            g = rng.normal(0, 0.5, g.shape)
        s2 = [float(np.var(self.ly[a & self.pos], ddof=1)) for a in self.arm]
        return {"g": g, "s2": np.array(s2)}

    def step(
        self, rng: np.random.Generator, st: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        pr = self.pr
        P0 = np.diag(1.0 / pr["var"])
        g, b, s2 = np.empty((2, self.k)), np.empty((2, self.k)), np.empty(2)
        for j, a in enumerate(self.arm):
            D = self.D[a]
            om = rpolyagamma(rng, D @ st["g"][j])
            kappa = self.pos[a] - 0.5
            g[j], _ = rmvnorm_prec(rng, D.T @ kappa, (D * om[:, None]).T @ D + P0)
            k = a & self.pos
            D, ly = self.D[k], self.ly[k]
            v = st["s2"][j]
            r = D.T @ ly / v + pr["mean"] / pr["var"]
            b[j], _ = rmvnorm_prec(rng, r, D.T @ D / v + P0)
            e = ly - D @ b[j]
            s2[j] = rinvgamma(
                rng, pr["ig"][0] + 0.5 * len(ly), pr["ig"][1] + 0.5 * float(e @ e)
            )
        to = np.where(self.w, 0, 1)  # arm of the missing outcome
        prob = special.expit((self.D * g[to]).sum(axis=1))
        mu = (self.D * b[to]).sum(axis=1)
        z = rng.standard_normal(self.n)
        other = np.where(
            rng.random(self.n) < prob, np.exp(mu + np.sqrt(s2[to]) * z), 0.0
        )
        full = [
            (special.expit(self.D @ g[j]) * np.exp(self.D @ b[j] + 0.5 * s2[j])).mean()
            for j in (0, 1)
        ]
        return {"g": g, "b": b, "s2": s2, "other": other, "super": full[1] - full[0]}, 1

    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        return np.concatenate(
            [
                self.effects(st["other"], st["super"]),
                st["g"].reshape(-1),
                st["b"].reshape(-1),
                np.sqrt(st["s2"]),
            ]
        )


@records_provenance(_FN, record_defaults=("seed",))
def bayes_impute_po(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Optional[Sequence[str]] = None,
    model: Literal["normal", "two_part"] = "normal",
    slopes: Literal["separate", "common"] = "separate",
    equal_variance: bool = False,
    rho: float = 0.0,
    strata: Optional[str] = None,
    strata_effects: Literal["separate", "common"] = "separate",
    quantiles: Sequence[float] = (),
    prior_var: float = 10000.0,
    sigma_prior: Union[str, Tuple[float, float]] = (1.0, 0.01),
    strata_prior: Union[str, Tuple[float, Any], None] = None,
    draws: int = 10000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesPOResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesPOResult:
    """Bayesian inference for a randomised experiment by imputing the missing
    potential outcomes.

    Each unit has an outcome with and one without treatment, and one of them
    is observed. A model for both outcomes gives the posterior predictive
    distribution of the missing one; every draw completes the table of
    potential outcomes, from which any contrast of the two columns follows.
    The approach of Rubin (1978) and of Imbens and Rubin (2015, chapters 8
    to 10).

    Parameters
    ----------
    data : DataFrame
        One row per unit. Rows with a missing value are dropped.
    y : str
        Observed outcome.
    treat : str
        0/1 treatment.
    covariates : list of str, optional
        Numeric pre-treatment variables. They are centred, so the constants
        are outcomes at the average covariate values.
    model : {'normal', 'two_part'}
        ``'two_part'`` is for a non-negative outcome with many zeros: a logit
        for a positive value and a normal model for its logarithm, by arm.
    slopes : {'separate', 'common'}
        Covariate coefficients by arm or shared (normal model).
    equal_variance : bool
        One residual variance for both arms (normal model).
    rho : float
        Correlation between the two potential outcomes of a unit given the
        covariates and strata, between -1 and 1 (normal model). The data say
        nothing about it. It changes the uncertainty of ``ate`` and the
        unit-level effects, not ``ate_super``; 1 is the conservative choice
        for ``ate``.
    strata : str, optional
        Block, pair or cluster-like group within which treatment was
        randomised: random effects, drawn from a normal distribution.
    strata_effects : {'separate', 'common'}
        An effect for each arm, with an unstructured 2 x 2 covariance matrix,
        so that the treatment effect varies between strata; or one effect
        shared by the arms. Pairs with one unit per arm need ``'common'``.
    quantiles : sequence of float
        Quantiles whose difference is reported as ``qte[q]``.
    prior_var : float
        Variance of the normal priors, centred at zero, of all coefficients.
    sigma_prior : (float, float) or 'uniform'
        Shape and rate of the inverse gamma prior of each residual variance,
        or a uniform prior on the standard deviations (the default of Stan).
        The defaults of both priors are those of Imbens and Rubin and are
        vague only for outcomes of ordinary size: rescale an outcome in the
        thousands.
    strata_prior : (df, scale) or 'uniform', optional
        ``InvWishart(df, scale)`` prior of the covariance of the stratum
        effects. Default one degree of freedom more than its dimension and
        0.02 times the variance of the outcome. ``'uniform'``, for
        ``strata_effects='common'``, is a uniform prior on their standard
        deviation.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesPOResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesPOResult

    Notes
    -----
    Treatment must be ignorable given the covariates and strata, as it is in
    an experiment; nothing here adjusts for self-selection.

    With ``model='two_part'`` the mean of a lognormal outcome has no finite
    posterior expectation under an inverse gamma prior, so with few positive
    outcomes the draws of ``ate`` contain extreme values: read the median and
    the interval, or ``quantiles=``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"w": rng.permutation([0, 1] * 50),
    ...                   "x": rng.normal(size=100)})
    >>> d["y"] = 1 + d["x"] + 0.8 * d["w"] + rng.normal(size=100)
    >>> fit = sp.bayes_impute_po(d, "y", "w", covariates=["x"], rho=0.5,
    ...                          quantiles=[0.5], draws=1000, burnin=100, seed=1)
    >>> list(fit.params.index)[:4]
    ['ate', 'ate_super', 'att', 'qte[0.5]']
    >>> bool(fit.prob("ate > 0") > 0.99)
    True

    References
    ----------
    [@rubin1978bayesian; @imbens2015causal]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    for nm, v, ok in (
        ("model", model, ("normal", "two_part")),
        ("slopes", slopes, ("separate", "common")),
        ("strata_effects", strata_effects, ("separate", "common")),
    ):
        if v not in ok:
            raise MethodIncompatibility(f"{_FN}: {nm} must be one of {ok}; got {v!r}.")
    if not -1.0 <= rho <= 1.0:
        raise MethodIncompatibility(f"{_FN}: rho must be in [-1, 1]; got {rho}.")
    if model == "two_part" and (
        rho != 0.0 or strata or equal_variance or slopes != "separate"
    ):
        raise MethodIncompatibility(
            f"{_FN}: rho, strata, equal_variance and slopes are options of the "
            "normal model."
        )
    qs = [float(q) for q in quantiles]
    if any(not 0.0 < q < 1.0 for q in qs):
        raise MethodIncompatibility(f"{_FN}: quantiles must be in (0, 1); got {qs}.")
    flat = sigma_prior == "uniform"
    # a uniform density of the sd is the improper IG(-1/2, 0) of the variance
    ig: Any = (-0.5, 0.0) if flat else sigma_prior
    if (
        not prior_var > 0
        or isinstance(ig, str)
        or len(ig) != 2
        or (not flat and min(ig) <= 0)
    ):
        raise MethodIncompatibility(
            f"{_FN}: prior_var must be positive and sigma_prior two positive "
            f"numbers or 'uniform'; got {prior_var!r} and {sigma_prior!r}."
        )
    ctl = ChainRun(
        "bayes_impute_po",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    covs = [covariates] if isinstance(covariates, str) else list(covariates or [])
    roles: Dict[str, Any] = {"y": y, "treat": treat}
    if covs:
        roles["covariates"] = covs
    if strata:
        roles["strata"] = strata
    check_columns(data, roles, function=_FN)
    work = data[[y, treat, *covs, *([strata] if strata else [])]].dropna()
    require_finite(work, [y, treat, *covs], function=_FN)
    Y = work[y].to_numpy(dtype=float)
    tv = work[treat].to_numpy(dtype=float)
    if not np.isin(tv, (0.0, 1.0)).all():
        raise MethodIncompatibility(f"{_FN}: '{treat}' must be 0 or 1.")
    W = tv == 1
    X = work[covs].to_numpy(dtype=float).reshape(len(Y), len(covs))
    X = X - X.mean(axis=0)
    n, p = X.shape
    need = p + 2
    if min(W.sum(), (~W).sum()) < need:
        raise DataInsufficient(
            f"{_FN}: {int(W.sum())} treated and {int((~W).sum())} control units; "
            f"each arm needs at least {need}."
        )
    if p and min(_matrix_rank(X[a]) for a in (W, ~W)) < p:
        raise MethodIncompatibility(
            f"{_FN}: the covariates are collinear or constant within an arm.",
            recovery_hint="Drop a redundant covariate.",
        )
    if np.ptp(Y[W]) == 0.0 or np.ptp(Y[~W]) == 0.0:
        raise DataInsufficient(f"{_FN}: the outcome does not vary within an arm.")
    g: Optional[np.ndarray] = None
    levels: List[Any] = []
    prior: Dict[str, Any] = {"ig": (float(ig[0]), float(ig[1]))}
    common = slopes == "common"
    head = ["ate", "ate_super", "att", *[f"qte[{q:g}]" for q in qs]]
    sampler: Any
    if model == "two_part":
        if np.any(Y < 0):
            raise MethodIncompatibility(
                f"{_FN}: model='two_part' needs a non-negative outcome."
            )
        for a, nm in ((W, "treated"), (~W, "control")):
            if (Y[a] > 0).sum() < need or (Y[a] == 0).sum() == 0:
                raise DataInsufficient(
                    f"{_FN}: the {nm} units have {int((Y[a] > 0).sum())} positive and "
                    f"{int((Y[a] == 0).sum())} zero outcomes; model='two_part' needs "
                    "both."
                )
        prior.update(var=np.full(p + 1, float(prior_var)), mean=np.zeros(p + 1))
        sampler = _TwoPart(Y, W, X, qs, prior)
        terms = ["Intercept", *covs]
        names = [f"positive{a}:{c}" for a in (0, 1) for c in terms]
        names += [f"log{a}:{c}" for a in (0, 1) for c in terms]
        names += ["sigma0", "sigma1"]
    else:
        if strata:
            g, levels = pd.factorize(work[strata], sort=True)
            levels = list(levels)
            m = 1 if strata_effects == "common" else 2
            if len(levels) < m + 2:
                raise DataInsufficient(
                    f"{_FN}: {len(levels)} strata; stratum effects need at least "
                    f"{m + 2}.",
                    recovery_hint="Pass stratum indicators as covariates instead.",
                )
            if m == 2 and np.bincount(g * 2 + W).max() < 2:
                raise MethodIncompatibility(
                    f"{_FN}: with one unit per arm and stratum the effects of the "
                    "strata by arm are confounded with the residuals.",
                    recovery_hint="Use strata_effects='common'.",
                )
            if strata_prior is None:
                prior["strata"] = (m + 1.0, 0.02 * float(np.var(Y)) * np.eye(m))
            elif isinstance(strata_prior, str):
                if strata_prior != "uniform" or m != 1:
                    raise MethodIncompatibility(
                        f"{_FN}: strata_prior must be (df, scale), or 'uniform' with "
                        f"strata_effects='common'; got {strata_prior!r}."
                    )
                prior["strata"] = (-1.0, np.zeros((1, 1)))
            else:
                sc = np.asarray(strata_prior[1], dtype=float)
                S0 = sc * np.eye(m) if sc.ndim == 0 else sc
                if (
                    S0.shape != (m, m)
                    or not strata_prior[0] > m - 1
                    or np.linalg.eigvalsh(S0)[0] <= 0
                ):
                    raise MethodIncompatibility(
                        f"{_FN}: strata_prior must be (df, scale) with df > {m - 1} "
                        f"and scale positive, a number or a {m} x {m} matrix."
                    )
                prior["strata"] = (float(strata_prior[0]), S0)
        k = 2 + (p if common else 2 * p)
        prior.update(var=np.full(k, float(prior_var)), mean=np.zeros(k))
        sampler = _Normal(
            Y,
            W,
            X,
            qs,
            common,
            equal_variance,
            float(rho),
            g,
            strata_effects == "common",
            prior,
        )
        names = ["mean0", "mean1"]
        names += covs if common else [f"{c}:{a}" for a in (0, 1) for c in covs]
        names += ["sigma0", "sigma1"]
        if strata:
            names += (
                ["sd_strata"]
                if strata_effects == "common"
                else ["sd_strata0", "sd_strata1", "corr_strata"]
            )
    pieces, _ = run_sampler(
        ctl,
        sampler,
        {
            "y": Y,
            "w": W,
            "X": X,
            "g": g,
            "options": [model, slopes, equal_variance, rho, strata_effects, qs],
            "prior": [prior_var, prior["ig"], prior.get("strata")],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )
    if equal_variance and model == "normal":
        at = len(head) + names.index("sigma1")
        pieces = [np.delete(b, at, axis=1) for b in pieces]
        ctl.map_rows(lambda b: np.delete(b, at, axis=1))
        names = ["sigma" if v == "sigma0" else v for v in names if v != "sigma1"]
    res = assemble(
        BayesPOResult,
        ctl,
        pieces,
        head + names,
        level=level,
        burnin=burnin,
        info={
            "treated": int(W.sum()),
            "control": int((~W).sum()),
            "outcome_model": model,
            "rho": float(rho),
            **({"strata": len(levels)} if strata else {}),
        },
        model="potential_outcomes",
        formula=f"{y} ~ {treat}" + "".join(f" + {c}" for c in covs),
        n_obs=n,
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "coefficients": f"N(0, {prior_var:g})",
            "residual variances": (
                "uniform on the standard deviations"
                if flat
                else f"InvGamma({ig[0]:g}, {ig[1]:g})"
            ),
            **(
                {
                    "stratum effects": (
                        "uniform on their standard deviation"
                        if strata_prior == "uniform"
                        else f"InvWishart(df {prior['strata'][0]:g}, scale diag "
                        f"{np.diag(prior['strata'][1]).round(4).tolist()})"
                    )
                }
                if strata
                else {}
            ),
        },
    )
    m1 = sampler.total / sampler.count
    sd = np.sqrt(np.maximum(sampler.square / sampler.count - m1**2, 0.0))
    res.potential_outcomes = pd.DataFrame(
        {
            "treat": W.astype(int),
            "y0": np.where(W, m1, Y),
            "y1": np.where(W, Y, m1),
            "sd_missing": sd,
        },
        index=work.index,
    )
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_impute_po", "BayesPOResult"]
