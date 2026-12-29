"""Bayesian principal stratification for experiments with non-compliance:
``sp.bayes_principal_strat``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args
from ..mcmc._gibbs import run_sampler
from ..mcmc.regress import BayesRegressResult
from ._strata_sampler import Cell, StrataSampler

_FN = "sp.bayes_principal_strat"
_GROUPS = ("complier", "never", "always")


@dataclass
class BayesStrataResult(BayesRegressResult):
    """Posterior of :func:`bayes_principal_strat`.

    Everything of :class:`BayesRegressResult`. The first parameters are the
    effects: ``cace`` and ``cace_super``, the complier average causal effect
    among the units of the experiment and in the population they were drawn
    from; with a relaxed exclusion restriction, ``itt_never`` /
    ``itt_always`` and their ``_super`` versions, the effect of assignment on
    units whose treatment it does not change. Then the ``share_`` of each
    stratum in the experiment and the parameters of the model.

    Attributes
    ----------
    strata : pd.DataFrame
        For every unit, the posterior probability of being a complier,
        never-taker and always-taker.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, c = rng.permutation([0, 1] * 60), rng.random(120) < 0.7
    >>> d = pd.DataFrame({"z": z, "w": z * c})
    >>> d["y"] = 1 + c + d["w"] + rng.normal(size=120)
    >>> fit = sp.bayes_principal_strat(d, "y", "w", "z", draws=300,
    ...                                burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesStrataResult)
    True
    >>> list(fit.strata.columns)
    ['complier', 'never']
    """

    strata: pd.DataFrame = field(default_factory=pd.DataFrame)

    _citation_keys = ("imbens1997bayesian", "hirano2000assessing")


def bayes_principal_strat(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instrument: str,
    covariates: Optional[Sequence[str]] = None,
    outcome: Literal["normal", "binary"] = "normal",
    exclusion: Literal["both", "never", "always", "none"] = "both",
    slopes: Literal["separate", "common"] = "separate",
    prior_sd: float = 2.5,
    prior_obs: float = 0.0,
    sigma_prior: Tuple[float, float] = (3.0, 1.0),
    draws: int = 5000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesStrataResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesStrataResult:
    """Complier average causal effect by Bayesian principal stratification.

    Assignment is randomised but units may not comply. Without defiers each
    unit is a complier, a never-taker or an always-taker, whatever its
    assignment. Which one is only partly observed: a control unit without
    the treatment is a complier or a never-taker. A multinomial logit for the
    stratum and an outcome model for each stratum and arm give a mixture,
    and data augmentation draws the strata together with the parameters.

    Compared with two-stage least squares this uses the covariates to tell
    the strata apart, gives proper intervals for small or binary outcomes,
    and lets the exclusion restriction be dropped, for one stratum or both.

    Parameters
    ----------
    data : DataFrame
        One row per unit. Rows with a missing value are dropped.
    y : str
        Outcome, 0/1 with ``outcome='binary'``.
    treat : str
        0/1 treatment received.
    instrument : str
        0/1 randomised assignment (or encouragement).
    covariates : list of str, optional
        Numeric pre-assignment variables, for the stratum probabilities and
        for the outcomes. They are centred, so the constants are for average
        covariate values.
    outcome : {'normal', 'binary'}
        Linear regressions with a residual variance for each stratum and
        arm, or logits.
    exclusion : {'both', 'never', 'always', 'none'}
        Strata in which assignment is assumed to have no effect on the
        outcome: never-takers and always-takers, only one of them, or
        neither. Without it the effect in that stratum is estimated.
    slopes : {'separate', 'common'}
        Outcome coefficients of the covariates by stratum and arm, or shared
        by all of them.
    prior_sd : float
        Standard deviation of the normal priors, centred at zero, of all
        coefficients, for standardised covariates and, if normal, a
        standardised outcome. ``np.inf`` gives a flat prior, which needs
        ``prior_obs``.
    prior_obs : float
        Weight, in observations, of a prior made of artificial data: at the
        covariates of every unit, each stratum, arm and value of a binary
        outcome is seen equally often. The prior of Hirano et al. and of
        chapter 25 of Imbens and Rubin, who use 30. For a normal outcome it
        concerns the stratum model only.
    sigma_prior : (float, float)
        Shape and rate of the inverse gamma prior of the residual variances
        of the standardised outcome.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesStrataResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesStrataResult

    Notes
    -----
    Always-takers are left out of the model if no unit assigned to control
    was treated, and never-takers if every unit assigned to treatment was:
    ``result.model_info['strata']`` lists those in use.

    Parameter names: ``never:x`` is a coefficient of the stratum logit
    (compliers are the reference), ``y_complier0:x`` one of the outcome model
    of compliers in the control arm, ``y_never:x`` one of never-takers in
    both arms, ``y_never0:x`` and ``y_never1:x`` by arm without the exclusion
    restriction.

    Without the exclusion restriction two outcome distributions are told
    apart only through the shape of a mixture and the covariates: the
    posterior can be wide, have several modes and depend on the priors. Run
    several chains and vary ``prior_sd``. Missing potential outcomes are
    drawn independently of the observed ones given the stratum and the
    covariates, which matters for ``cace`` but not for ``cace_super``.

    See Also
    --------
    statspai.principal_strat : Bounds and principal scores.
    statspai.iv : Two-stage least squares.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x, z = rng.normal(size=n), rng.permutation([0, 1] * (n // 2))
    >>> g = np.where(x + rng.logistic(size=n) > -0.5, "c", "n")
    >>> d = pd.DataFrame({"x": x, "z": z, "w": z * (g == "c")})
    >>> d["y"] = 1.0 * (g == "n") + 0.5 * x + 1.5 * d["w"] + rng.normal(size=n)
    >>> fit = sp.bayes_principal_strat(d, "y", "w", "z", covariates=["x"],
    ...                                draws=500, burnin=100, seed=1)
    >>> bool(1.0 < fit.params["cace_super"] < 2.0)
    True
    >>> bool(fit.params["share_complier"] > 0.5)
    True

    References
    ----------
    [@imbens1997bayesian; @hirano2000assessing; @imbens2015causal;
    @frangakis2002principal]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"{_FN}: level must be in (0, 1); got {level}.")
    for nm, v, ok in (
        ("outcome", outcome, ("normal", "binary")),
        ("exclusion", exclusion, ("both", "never", "always", "none")),
        ("slopes", slopes, ("separate", "common")),
    ):
        if v not in ok:
            raise MethodIncompatibility(f"{_FN}: {nm} must be one of {ok}; got {v!r}.")
    if len(sigma_prior) != 2 or min(sigma_prior) <= 0:
        raise MethodIncompatibility(
            f"{_FN}: sigma_prior must be two positive numbers; got {sigma_prior!r}."
        )
    if not prior_sd > 0 or not 0 <= prior_obs < np.inf:
        raise MethodIncompatibility(
            f"{_FN}: prior_sd must be positive and prior_obs a non-negative number; "
            f"got {prior_sd!r} and {prior_obs!r}."
        )
    if np.isinf(prior_sd) and (prior_obs == 0 or outcome == "normal"):
        raise MethodIncompatibility(
            f"{_FN}: with prior_sd=inf the posterior of a mixture can be improper.",
            recovery_hint="Give a finite prior_sd; with outcome='binary', "
            "prior_obs > 0 also makes the prior proper.",
        )
    ctl = ChainRun(
        "bayes_principal_strat",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    covs = [covariates] if isinstance(covariates, str) else list(covariates or [])
    roles: Dict[str, Any] = {"y": y, "treat": treat, "instrument": instrument}
    if covs:
        roles["covariates"] = covs
    check_columns(data, roles, function=_FN)
    cols = [y, treat, instrument, *covs]
    if len(set(cols)) < len(cols):
        raise MethodIncompatibility(f"{_FN}: the columns {cols} must be distinct.")
    work = data[cols].dropna()
    require_finite(work, cols, function=_FN)
    Y, W, Z = (work[c].to_numpy(dtype=float) for c in (y, treat, instrument))
    for c, v in ((treat, W), (instrument, Z)) + (
        ((y, Y),) if outcome == "binary" else ()
    ):
        if not np.isin(v, (0.0, 1.0)).all():
            raise MethodIncompatibility(f"{_FN}: '{c}' must be 0 or 1.")
    w, z = W.astype(int), Z.astype(int)
    X = work[covs].to_numpy(dtype=float).reshape(len(Y), len(covs))
    n, p = X.shape
    obs = {(a, b): int(((z == a) & (w == b)).sum()) for a in (0, 1) for b in (0, 1)}
    if min(obs[0, 0], obs[1, 1]) < 2:
        raise DataInsufficient(
            f"{_FN}: {obs[0, 0]} untreated units assigned to control and "
            f"{obs[1, 1]} treated units assigned to treatment; both groups are "
            "needed to observe compliers.",
            recovery_hint="Check that treat is the treatment received and "
            "instrument the assignment, coded in the same direction.",
        )
    if obs[1, 0] == 0 and obs[0, 1] == 0:
        raise MethodIncompatibility(
            f"{_FN}: every unit took the treatment it was assigned.",
            recovery_hint="Use sp.bayes_impute_po for an experiment without "
            "non-compliance.",
        )
    if obs[1, 1] / (obs[1, 0] + obs[1, 1]) <= obs[0, 1] / (obs[0, 0] + obs[0, 1]):
        raise MethodIncompatibility(
            f"{_FN}: assignment does not raise the share treated, so there is no "
            "evidence of compliers.",
            recovery_hint="Check the coding of treat and instrument.",
        )
    mx, sx = X.mean(axis=0), X.std(axis=0)
    if p and (
        np.any(sx <= 1e-12 * np.maximum(np.abs(mx), 1e-300))
        or _matrix_rank((X - mx) / np.where(sx > 0, sx, 1.0)) < p
    ):
        raise MethodIncompatibility(
            f"{_FN}: the covariates are collinear or constant.",
            recovery_hint="Drop a redundant covariate.",
        )
    my, sy = (0.0, 1.0) if outcome == "binary" else (Y.mean(), Y.std())
    if np.ptp(Y) == 0.0:
        raise DataInsufficient(f"{_FN}: the outcome does not vary.")
    groups = [0] + [1] * (obs[1, 0] > 0) + [2] * (obs[0, 1] > 0)
    cells = [Cell("y_complier0", 0, 0), Cell("y_complier1", 0, 1)]
    relaxed: List[int] = []
    for g in groups[1:]:
        nm = f"y_{_GROUPS[g]}"
        if exclusion in ("both", _GROUPS[g]):
            cells.append(Cell(nm, g, None))
        else:
            relaxed.append(g)
            cells += [Cell(f"{nm}{a}", g, a) for a in (0, 1)]
    unit = float(prior_obs) / (len(groups) * n)
    sampler = StrataSampler(
        (Y - my) / sy,
        w,
        z,
        (X - mx) / sx,
        groups,
        cells,
        outcome == "binary",
        slopes == "common",
        float(prior_sd),
        (float(sigma_prior[0]), float(sigma_prior[1])),
        (unit, unit / 4.0),
    )
    head: List[str] = []
    for g in [0, *relaxed]:
        nm = "cace" if g == 0 else f"itt_{_GROUPS[g]}"
        head += [nm, f"{nm}_super"]
    effects = len(head)
    head += [f"share_{_GROUPS[g]}" for g in groups]
    terms = ["Intercept", *covs]
    names = [f"{_GROUPS[g]}:{c}" for g in groups[1:] for c in terms]
    scale = [*[1.0 / v for v in [1.0, *sx]] * (len(groups) - 1)]
    shift = [0.0] * len(names)
    own = [f"{c.name}:Intercept" for c in cells]
    if slopes == "common" and p:
        names += own + [f"y:{c}" for c in covs]
        scale += [sy] * len(cells) + [sy / v for v in sx]
        shift += [my] * len(cells) + [0.0] * p
    else:
        names += [f"{c.name}:{t}" for c in cells for t in terms]
        scale += [sy / v for v in [1.0, *sx]] * len(cells)
        shift += [my, *[0.0] * p] * len(cells)
    if outcome == "normal":
        names += [f"sigma_{c.name[2:]}" for c in cells]
        scale += [sy] * len(cells)
        shift += [0.0] * len(cells)
    by = np.array([sy] * effects + [1.0] * len(groups) + scale)
    add = np.array([0.0] * (effects + len(groups)) + shift)

    def natural(b: np.ndarray) -> np.ndarray:
        # no unit of a stratum in this draw: its sample effect is undefined
        b = np.array(b, dtype=float)
        for j in range(0, effects, 2):
            b[:, j] = np.where(np.isnan(b[:, j]), b[:, j + 1], b[:, j])
        return np.asarray(b * by + add)

    pieces, rate = run_sampler(
        ctl,
        sampler,
        {
            "y": Y,
            "w": w,
            "z": z,
            "X": X,
            "options": [outcome, exclusion, slopes],
            "prior": [prior_sd, prior_obs, list(sigma_prior)],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )
    empty = float(np.mean([np.isnan(b[:, 0]).mean() for b in pieces]))
    if empty > 0.01:
        warnings.warn(
            f"{_FN}: {100 * empty:.0f}% of the draws have no complier in the "
            "sample, so the complier effect is identified by the priors only; "
            "'cace' equals 'cace_super' in those draws.",
            AssumptionWarning,
            stacklevel=2,
        )
    pieces = [natural(b) for b in pieces]
    ctl.map_rows(natural)
    prior = {"coefficients": f"N(0, {prior_sd:g}^2), standardised data"}
    if np.isinf(prior_sd):
        prior["coefficients"] = "flat"
    if prior_obs:
        prior["artificial data"] = f"{prior_obs:g} observations"
    if outcome == "normal":
        prior["residual variances"] = (
            f"InvGamma({sigma_prior[0]:g}, {sigma_prior[1]:g}), standardised outcome"
        )
    res = assemble(
        BayesStrataResult,
        ctl,
        pieces,
        head + names,
        level=level,
        burnin=burnin,
        info={
            "strata": [_GROUPS[g] for g in groups],
            "exclusion": exclusion,
            "outcome": outcome,
            "n_control_untreated": obs[0, 0],
            "n_control_treated": obs[0, 1],
            "n_assigned_untreated": obs[1, 0],
            "n_assigned_treated": obs[1, 1],
            "draws_without_compliers": empty,
        },
        model="principal_stratification",
        formula=f"{y} ~ {treat}"
        + "".join(f" + {c}" for c in covs)
        + f" | {instrument}",
        n_obs=n,
        sampler="data augmentation"
        + (" + Metropolis" if sampler.others or outcome == "binary" else ""),
        acceptance_rate=rate,
        prior=prior,
    )
    res.strata = pd.DataFrame(
        (sampler.total / sampler.count)[:, groups],
        index=work.index,
        columns=[_GROUPS[g] for g in groups],
    )
    return res  # type: ignore[no-any-return]


__all__ = ["BayesStrataResult", "bayes_principal_strat"]
