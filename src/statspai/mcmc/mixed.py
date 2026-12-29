"""
Bayesian hierarchical (random-effects) models for longitudinal data:
``sp.bayes_mixed``.

``y_it = x_it' beta + w_it' b_i + e_it`` with ``b_i ~ N(0, D)``, a normal
prior on ``beta`` and an inverse-Wishart prior on ``D``. Gaussian outcomes
use the blocked Gibbs sampler of Chib and Carlin (1999), which draws
``beta`` with the random effects integrated out. Binary or binomial
(logit) and count (Poisson, negative binomial) outcomes use Metropolis
steps inside the same scheme (``_mixed_glmm.py``). A 0/1 logit, Student-t
errors, an error variance per group, an observation-level error in the
index and group-level regressors with a prior scaled by ``D`` use the
partially collapsed Gibbs sampler of ``_mixed_gibbs.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import check_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ..output._lineage import records_provenance
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    is_default,
    normal_prior,
    note_default_prior,
    refuse_idle,
    rows_by_position,
    spawn_rngs,
)
from ._mixed_gibbs import ScaledBlock, sample_mixed
from ._mixed_glmm import sample_glmm
from ._mixed_normal import _sample_normal
from ._mixed_result import (
    KEEP_RANDOM_LIMIT,
    BayesMixedResult,
    _MixedShim,
    _re_names,
    _Running,
    add_group_interactions,
    group_regressors,
    group_variance_table,
)
from .diagnostics import gelman_rubin, mcmc_summary

_FAMILIES = ("normal", "logit", "poisson", "negbin", "t")
#: sum of squares the default prior adds to each variance component
_DEFAULT_PRIOR_SS = 0.02
_ALIASES = {
    "gaussian": "normal",
    "linear": "normal",
    "binomial": "logit",
    "logistic": "logit",
    "count": "poisson",
    "nbreg": "negbin",
    "negative_binomial": "negbin",
    "nb": "negbin",
    "student": "t",
    "student_t": "t",
}


def _scaled_block(
    delta_prior: Optional[Tuple[Any, Any]], index: np.ndarray
) -> ScaledBlock:
    """Prior of the coefficients on the group-level regressors."""
    m, q = index.shape
    mean, prec = (0.0, 0.01) if delta_prior is None else delta_prior
    mu = np.asarray(mean, dtype=float)
    if mu.ndim == 0:
        mu = np.full((m, q), float(mu))
    A = np.asarray(prec, dtype=float)
    if A.ndim == 0:
        A = np.eye(m) * float(A)
    if mu.shape != (m, q) or A.shape != (m, m):
        raise MethodIncompatibility(
            "sp.bayes_mixed: delta_prior must be (mean, precision) with mean a "
            f"number or a {m} x {q} matrix (constant and unit_regressors by "
            f"random term) and precision a number or a {m} x {m} matrix; got "
            f"shapes {mu.shape} and {A.shape}."
        )
    A = 0.5 * (A + A.T)
    if np.linalg.eigvalsh(A).min() <= 0:
        raise MethodIncompatibility(
            "sp.bayes_mixed: the precision in delta_prior must be positive " "definite."
        )
    return ScaledBlock(index, mu, A)


def _group_variance_prior(
    prior: Optional[Tuple[float, Any]], y: np.ndarray, codes: np.ndarray, n_groups: int
) -> Tuple[float, np.ndarray]:
    """``(nu, ssq_i)``; the default is ``(3, var(y_i))``."""
    nu, ssq = (3.0, None) if prior is None else prior
    if ssq is None:
        sizes = np.bincount(codes, minlength=n_groups)
        mean = np.bincount(codes, y, n_groups) / sizes
        ss = np.bincount(codes, (y - mean[codes]) ** 2, n_groups)
        val = ss / np.maximum(sizes - 1, 1)
        # one row, or a constant outcome, says nothing about the scale
        val = np.where(val > 0, val, np.var(y, ddof=1))
    else:
        val = np.asarray(ssq, dtype=float)
        val = np.full(n_groups, float(val)) if val.ndim == 0 else val
    if val.shape != (n_groups,) or not (float(nu) > 0 and np.all(val > 0)):
        raise MethodIncompatibility(
            "sp.bayes_mixed: group_variance_prior must be (df, scale) with df "
            f"positive and scale a positive number or one per group ({n_groups})."
        )
    return float(nu), val


def _choose_engine(
    fam: str,
    sampler: str,
    error_variance: str,
    obs_error: bool,
    scaled: bool,
    bernoulli: bool,
) -> Tuple[str, str]:
    """The sampler (``'normal'``, ``'glmm'`` or ``'gibbs'``) and the error
    structure the partially collapsed sampler needs to know."""
    if error_variance not in ("common", "group"):
        raise MethodIncompatibility(
            "sp.bayes_mixed: error_variance must be 'common' or 'group'; got "
            f"{error_variance!r}."
        )
    if sampler not in ("auto", "metropolis", "polya-gamma", "collapsed"):
        raise MethodIncompatibility(
            "sp.bayes_mixed: sampler must be 'auto', 'metropolis', "
            f"'polya-gamma' or 'collapsed'; got {sampler!r}."
        )
    if sampler == "collapsed" and fam != "normal":
        raise MethodIncompatibility(
            "sp.bayes_mixed: sampler='collapsed' is for family='normal'; the "
            "other families that have it use it already."
        )
    if sampler == "metropolis" and (fam in ("normal", "t") or obs_error):
        raise MethodIncompatibility(
            "sp.bayes_mixed: sampler='metropolis' is for the logit, Poisson and "
            "negative binomial families without obs_error; this model has a "
            "Gibbs sampler."
        )
    if sampler == "polya-gamma" and (fam != "logit" or obs_error):
        raise MethodIncompatibility(
            "sp.bayes_mixed: sampler='polya-gamma' is for family='logit' "
            "without obs_error."
        )
    if error_variance == "group" and fam != "normal":
        raise MethodIncompatibility(
            "sp.bayes_mixed: error_variance='group' is for family='normal'; "
            f"got family={fam!r}."
        )
    if obs_error and fam not in ("logit", "poisson"):
        raise MethodIncompatibility(
            "sp.bayes_mixed: obs_error=True adds a normal error to the index "
            f"of a logit or Poisson model; family={fam!r} has its own "
            "dispersion."
        )
    if obs_error:
        return "gibbs", "index"
    if fam == "t":
        return "gibbs", "t"
    if error_variance == "group":
        return "gibbs", "group"
    if fam == "normal":
        collapsed = scaled or sampler == "collapsed"
        return ("gibbs" if collapsed else "normal"), "common"
    if fam == "logit":
        if sampler == "polya-gamma" or (sampler == "auto" and (bernoulli or scaled)):
            return "gibbs", "common"
    if scaled:
        raise MethodIncompatibility(
            "sp.bayes_mixed: unit_regressors= and delta_prior= need a sampler "
            "with normal full conditionals: family='normal', 't', 'logit' "
            "(not sampler='metropolis'), or 'poisson' with obs_error=True.",
            recovery_hint="Write the interactions with the group-level "
            "variables in the formula; their prior is then prior_mean= / "
            "prior_var=.",
        )
    return "glmm", "common"


@records_provenance("sp.bayes_mixed", record_defaults=("seed",))
def bayes_mixed(
    formula: str,
    data: pd.DataFrame,
    group: str,
    random: Optional[Sequence[str]] = None,
    family: str = "normal",
    random_intercept: bool = True,
    prior_mean: Any = 0.0,
    prior_var: Any = None,
    sigma2_prior: Tuple[float, float] = (0.001, 0.001),
    re_prior: Optional[Tuple[float, Any]] = None,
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
    trials: Optional[str] = None,
    size_prior: Optional[Tuple[float, float]] = None,
    error_variance: str = "common",
    group_variance_prior: Optional[Tuple[float, Any]] = None,
    unit_regressors: Optional[Sequence[str]] = None,
    delta_prior: Optional[Tuple[Any, Any]] = None,
    obs_error: bool = False,
    dof: float = 5.0,
    sampler: str = "auto",
    keep_random: Optional[bool] = None,
) -> BayesMixedResult:
    """Bayesian hierarchical model for longitudinal / panel data.

    ``y_it = x_it' beta + w_it' b_i + e_it``, where the random effects of
    group ``i`` are ``b_i ~ N(0, D)``. The fixed effects have a normal
    prior and ``D`` an inverse-Wishart prior. The random effects are
    assumed independent of the regressors (a random-effects model, not a
    fixed-effects one).

    Parameters
    ----------
    formula : str
        Fixed part, ``'y ~ x1 + x2'``.
    data : DataFrame
        Rows with a missing value in the outcome, a regressor or the group
        column are dropped before fitting (listwise deletion), with an
        ``AssumptionWarning`` that counts them; ``n_obs`` on the result is the
        number of rows used.
    group : str
        Column identifying the groups (units of the panel).
    random : list of str, optional
        Columns with a random slope. They should also appear in the
        formula, so that the random slope is a deviation from the fixed
        one.
    family : {'normal', 'logit', 'poisson', 'negbin', 't'}
        ``'normal'``: Gaussian errors with variance ``sigma2``; blocked
        Gibbs sampler of Chib and Carlin (1999). ``'logit'`` /
        ``'poisson'`` / ``'negbin'``: the usual generalised linear mixed
        model (Stata ``melogit`` / ``mepoisson`` / ``menbreg``). A 0/1
        logit is sampled with Polya-Gamma variables, the others by
        Metropolis steps for the fixed and the random effects (see
        ``sampler``).
        ``'negbin'`` is the mean-dispersion negative binomial, variance
        ``mu + alpha mu^2``, with a random-walk step on ``log(1 / alpha)``
        and ``alpha`` reported after the fixed effects. ``'t'``: Student-t
        errors with ``dof`` degrees of freedom and squared scale
        ``sigma2``, for outcomes with outliers.
    random_intercept : bool, default True
    prior_mean, prior_var
        Normal prior of the fixed effects, as in
        :func:`statspai.bayes_regress`. Default variance 1000 (100 for
        logit).
    sigma2_prior : (alpha0, delta0), default (0.001, 0.001)
        ``sigma2 ~ InvGamma(alpha0 / 2, delta0 / 2)``: the error variance
        of the normal family, the squared scale of ``'t'`` and the
        variance of the observation-level error with ``obs_error=True``.
    re_prior : (df, scale), optional
        ``D ~ InvWishart(df, df * scale)``, whose mean is
        ``df * scale / (df - q - 1)``. ``scale`` may be a number, a vector
        of variances or a ``q x q`` matrix. Default ``df = q + 1`` and
        ``scale = 0.02 / df`` (``q`` the number of random effects): in the
        full conditional of ``D`` the prior then adds 0.02 to the sum of
        squares of each random effect, which is negligible unless the
        effects are tiny or the groups very few. R ``MCMCpack`` and the
        textbook use an identity scale, ``re_prior=(q + 2, 1.0)``, which
        asserts variances near one whatever the units of the outcome.
        The scale is multiplied by ``df``: ``re_prior=(df, s)`` is Stata
        ``iwishart(q, df, df * s)``. ``sp.bayes_sur`` and
        ``sp.bayes_ivreg`` read their ``sigma_prior=(df, S)`` without that
        factor, as ``InvWishart(df, S)`` (Stata ``iwishart(M, df, S)``),
        so the same tuple is not the same prior across the three; to pass
        a Stata / ``bayesm`` scale matrix ``S`` here, use
        ``re_prior=(df, S / df)``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`. Proposals of the Metropolis
        steps are tuned during the burn-in only.
    inits : dict, list of dicts or array, optional
        Starting values for every chain or one set per chain.
        family='normal': sigma2 and the var(...) / cov(...) terms of
        the random effects (the first step draws the fixed effects with
        the random effects integrated out, so values for those are
        accepted and not used). Logit and Poisson: the fixed effects
        and the covariance terms; negative binomial: also ``alpha``;
        the random effects start at zero.
        ``result.inits`` records the starting state of each chain.
    continue_from : BayesMixedResult, optional
        Extend the chains of an earlier ``bayes_mixed`` fit of the same
        data, prior and settings by ``draws`` more draws each, from
        where each chain stopped and with its own generator, with no
        new burn-in. The sampler draws its random numbers iteration by
        iteration, so a fit of ``m`` draws continued by ``m'`` equals
        one fit of ``m + m'`` draws with the same seed, draw for draw.
        A continued logit, Poisson or negative binomial chain keeps the
        proposal scales tuned in the first run's burn-in.
    verbose : bool, default False
        Print a line to standard output when each chain starts and
        ends. Warnings are not affected.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` (shown
        by ``plot(kind='trace')``); they are never used in the
        summaries.
    trials : str, optional
        ``family='logit'`` only: column with the number of trials of a
        grouped binomial outcome (positive integers), the outcome then
        being the number of successes out of it (Stata ``melogit y x
        || id:, binomial(n)``). Default: a 0/1 outcome.
    size_prior : (shape, rate), optional
        ``family='negbin'`` only: Gamma prior on the size ``1 / alpha``,
        as in :func:`statspai.bayes_regress`. Default ``(0.5, 0.1)``.
    error_variance : {'common', 'group'}
        ``'group'`` (normal family) gives every group its own error
        variance ``sigma2_i``, reported in ``result.group_sigma2`` in place
        of ``sigma2``. With ``unit_regressors`` this is the hierarchical
        linear model of Rossi, Allenby and McCulloch (R
        ``bayesm::rhierLinearModel``).
    group_variance_prior : (df, scale), optional
        Prior of those variances, ``sigma2_i ~ df * scale_i / chi2(df)``;
        ``scale`` a number or one value per group (in sorted order).
        Default ``(3, var(y_i))``, the one of ``bayesm``.
    unit_regressors : list of str, optional
        Columns describing the groups (constant within a group). Each one
        shifts the mean of every random coefficient: the coefficients of
        group ``i`` are ``N(Delta' (1, z_i), D)``. The effects are reported
        as ``<term>:<z>``, and ``<z>`` for the random intercept. The
        random terms must also be in the formula; their coefficients are
        the first row of ``Delta``. Center the columns to read those as
        the effects at the average group.
    delta_prior : (mean, precision), optional
        ``vec(Delta) | D ~ N(vec(mean), D (x) precision^{-1})``, a prior
        scaled by the covariance of the random effects; default
        ``(0, 0.01)`` when ``unit_regressors`` is given. Passed alone it
        puts this prior on the coefficients of the random terms.
        ``prior_mean`` / ``prior_var`` then apply to the other columns of
        the formula only.
    obs_error : bool, default False
        ``family='poisson'`` or ``'logit'``: add ``e_it ~ N(0, sigma2)`` to
        the linear index of every row, for overdispersion (R
        ``MCMCpack::MCMChpoisson`` / ``MCMChlogit``, Stata
        ``|| id: || obs:``). For a 0/1 outcome the data hardly speak about
        ``sigma2``, so that model asks for an explicit ``sigma2_prior``.
    dof : float, default 5
        Degrees of freedom of ``family='t'``.
    sampler : {'auto', 'metropolis', 'polya-gamma', 'collapsed'}
        ``family='logit'``: ``'polya-gamma'`` is a Gibbs sampler with
        Polya-Gamma variables, the fixed effects and ``D`` drawn with the
        random effects integrated out; ``'metropolis'`` the random-walk
        sampler of earlier releases; ``'auto'`` takes the first for a 0/1
        outcome and the second for grouped binomial data.
        ``family='normal'``: ``'collapsed'`` also draws ``D`` with the
        random effects integrated out, which mixes far better than the
        default when a variance component is small next to the noise in
        each group's data.
    keep_random : bool, optional
        Keep every draw of the group effects in ``result.random_draws``,
        which predictions for a group need. Default: keep them up to ten
        million numbers (draws x groups x terms).

    Returns
    -------
    BayesMixedResult
        The reported parameters are the fixed effects, ``sigma2`` (normal
        family) or ``alpha`` (negative binomial) and the elements of
        ``D`` (``var(<term>)``, ``cov(<term>,<term>)``).

    Notes
    -----
    A prior on ``D`` with a scale far from the variance of the random
    effects is informative, and with few groups even a well-scaled prior
    matters. The fit measures the prior's share of each variance
    component (``model_info['re_prior_share']``) and warns above 25
    percent; set ``re_prior`` and report how the results move.

    R ``MCMCpack::MCMChlogit`` and ``MCMChpoisson`` add an
    observation-level normal error to the linear index; that model is
    ``obs_error=True``. Without it the models are the ones ``sp.melogit`` /
    ``sp.mepoisson`` and Stata ``melogit`` / ``mepoisson`` fit by maximum
    likelihood. An observation-level effect with no other group is a group
    per row (Stata ``|| obs:``), which ``family='poisson'`` and the
    binomial ``family='logit'`` with ``trials`` accept; the normal, t,
    Bernoulli and negative binomial models refuse it, since there the
    effect is not separable from the error distribution (or, for the
    negative binomial, only through its shape).

    The result's ``posterior_epred`` includes the group effects, and so do
    ``sp.avg_predictions``, ``sp.avg_comparisons`` and ``sp.poststratify``
    (multilevel regression and poststratification); see
    :class:`BayesMixedResult`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(40), 5)
    >>> df = pd.DataFrame({"id": g, "x": rng.normal(size=200)})
    >>> u = rng.normal(size=40)[g]
    >>> df["y"] = 1 + 0.5 * df["x"] + u + rng.normal(size=200)
    >>> fit = sp.bayes_mixed("y ~ x", df, group="id", draws=1000,
    ...                      burnin=300, seed=1)
    >>> bool(fit.prob("x > 0") > 0.99)
    True
    >>> slopes = sp.bayes_mixed("y ~ x", df, group="id", random=["x"],
    ...                         draws=1000, burnin=300, seed=1)
    >>> list(slopes.re_cov.columns)
    ['Intercept', 'x']

    Group-level regressors and a variance per group (``rhierLinearModel``):

    >>> df["z"] = rng.normal(size=40)[g]
    >>> own = sp.bayes_mixed("y ~ x", df, group="id", random=["x"],
    ...                      unit_regressors=["z"], error_variance="group",
    ...                      draws=500, burnin=200, seed=1)
    >>> list(own.params.index[:4])
    ['Intercept', 'x', 'z', 'x:z']

    References
    ----------
    chib1999mcmc, polson2013bayesian, rossi2005bayesian,
    ramirezhassan2026introduction
    """
    fam = _ALIASES.get(str(family).lower(), str(family).lower())
    if fam not in _FAMILIES:
        raise MethodIncompatibility(
            f"Unknown family {family!r}. Available: {', '.join(_FAMILIES)}."
        )
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_mixed",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.bayes_mixed: "
            f"data must be a pandas DataFrame; got {type(data).__name__}."
        )
    # the design is lined up with its rows by label below
    data = rows_by_position(data)
    check_columns(
        data,
        {"group": group},
        message=f"group column {group!r} is not in data.",
    )
    random = list(random or [])
    check_columns(data, {"random": random}, function="sp.bayes_mixed")
    if not random and not random_intercept:
        raise MethodIncompatibility(
            "The model has no random effect: pass random= or keep "
            "random_intercept=True. Without one use sp.bayes_regress."
        )
    # complete cases on everything the model touches
    if "~" not in formula:
        raise MethodIncompatibility(
            f"formula must look like 'y ~ x1 + x2'; got {formula!r}."
        )
    no_sigma2 = fam not in ("normal", "t") and not obs_error
    refuse_idle(
        "bayes_mixed",
        {
            "dof": (dof != 5.0 and fam != "t", "family='t'"),
            "sigma2_prior": (
                no_sigma2 and not is_default(sigma2_prior, (0.001, 0.001)),
                "family='normal' or 't', or obs_error=True",
            ),
        },
    )
    if trials is not None and fam != "logit":
        raise MethodIncompatibility(
            f"sp.bayes_mixed: trials= is for family='logit' (a grouped "
            f"binomial outcome); got family={family!r}."
        )
    if size_prior is not None and fam != "negbin":
        raise MethodIncompatibility(
            f"sp.bayes_mixed: size_prior= is for family='negbin'; got "
            f"family={family!r}."
        )
    if trials is not None:
        check_columns(data, {"trials": trials}, function="sp.bayes_mixed")
    unit = (
        [unit_regressors]
        if isinstance(unit_regressors, str)
        else (list(unit_regressors or []))
    )
    check_columns(data, {"unit_regressors": unit}, function="sp.bayes_mixed")
    extra_cols = ([trials] if trials is not None else []) + unit
    work = data.loc[data[[group] + random + extra_cols].notna().all(axis=1)]
    y_df, X_df = create_design_matrices(formula, work)
    idx = X_df.index if hasattr(X_df, "index") else work.index
    work = work.loc[idx]
    y = np.asarray(y_df, dtype=float).reshape(-1)
    X = np.asarray(X_df, dtype=float)
    xnames = [str(c) for c in X_df.columns]
    design_info = getattr(X_df, "design_info", None)
    n, k = X.shape
    wcols: List[np.ndarray] = []
    wnames: List[str] = []
    if random_intercept:
        wcols.append(np.ones(n))
        wnames.append("Intercept")
    for c in random:
        wcols.append(work[c].to_numpy(dtype=float))
        wnames.append(str(c))
    W = np.column_stack(wcols)
    q = W.shape[1]
    codes, uniques = pd.factorize(work[group], sort=True)
    n_groups = len(uniques)
    if n_groups < 3:
        raise DataInsufficient(
            f"Only {n_groups} groups; the covariance of the random effects "
            "cannot be learned from so few."
        )
    n_trials: Optional[np.ndarray] = None
    if trials is not None:
        n_trials = work[trials].to_numpy(dtype=float)
        if np.any(n_trials < 1) or np.any(n_trials != np.round(n_trials)):
            raise MethodIncompatibility(
                f"sp.bayes_mixed: trials column {trials!r} must hold positive "
                "integers."
            )
    bernoulli = fam == "logit" and (n_trials is None or bool(np.all(n_trials == 1)))
    scaled = bool(unit) or delta_prior is not None
    engine, errors = _choose_engine(
        fam, str(sampler).lower(), error_variance, bool(obs_error), scaled, bernoulli
    )
    if group_variance_prior is not None and errors != "group":
        raise MethodIncompatibility(
            "sp.bayes_mixed: group_variance_prior= is for error_variance='group'."
        )
    if fam == "t" and not float(dof) > 0:
        raise MethodIncompatibility(
            f"sp.bayes_mixed: dof must be positive; got {dof!r}."
        )
    if obs_error and n_groups == n:
        raise DataInsufficient(
            "Every group has a single observation; its effect and the "
            "observation-level error of obs_error=True are the same thing."
        )
    if obs_error and bernoulli and is_default(sigma2_prior, (0.001, 0.001)):
        raise MethodIncompatibility(
            "sp.bayes_mixed: a 0/1 outcome carries almost no information on "
            "the variance of an observation-level error, so its posterior is "
            "the prior's doing.",
            recovery_hint="State the prior, e.g. sigma2_prior=(6, 2) (mean "
            "0.5), or drop obs_error=True.",
        )
    if n_groups == n and (fam in ("normal", "negbin", "t") or bernoulli):
        what = {
            "normal": "the Gaussian errors",
            "t": "the errors",
            "negbin": "the negative binomial's own overdispersion (use "
            "family='poisson' for an observation-level effect)",
        }.get(fam, "a binary outcome")
        raise DataInsufficient(
            "Every group has a single observation; the random effects are "
            f"not separable from {what}."
        )
    if n_groups == n and q > 1:
        raise DataInsufficient(
            "Every group has a single observation: only a random intercept "
            "(an observation-level effect) can be estimated, not random "
            "slopes."
        )
    if n <= k:
        raise DataInsufficient(f"{n} observations for {k} fixed effects.")
    if _matrix_rank(X) < k:
        raise MethodIncompatibility("The fixed-effect regressors are collinear.")
    if fam == "logit" and n_trials is not None:
        if np.any(y < 0) or np.any(y > n_trials) or np.any(y != np.round(y)):
            raise MethodIncompatibility(
                "sp.bayes_mixed: with trials= the outcome must be a count of "
                f"successes between 0 and {trials!r}."
            )
        if np.all(y == 0) or np.all(y == n_trials):
            raise DataInsufficient(
                "Every trial is a failure (or every one a success); a "
                "binomial model is not identified."
            )
    elif fam == "logit" and not np.all(np.isin(np.unique(y), (0.0, 1.0))):
        raise MethodIncompatibility(
            "family='logit' needs a 0/1 outcome, or trials= for counts of " "successes."
        )
    elif fam == "logit" and y.min() == y.max():
        raise DataInsufficient(
            f"The outcome is constant (all {int(y[0])}); a binary model is "
            "not identified."
        )
    if fam in ("poisson", "negbin") and (np.any(y < 0) or np.any(y != np.round(y))):
        raise MethodIncompatibility(
            f"sp.bayes_mixed: family={fam!r} needs non-negative counts."
        )
    not_fixed = [w for w in wnames if w not in xnames]
    if not_fixed:
        warnings.warn(
            f"The random-effect terms {not_fixed} are not in the fixed part "
            "of the formula; their effects are then centred on zero rather "
            "than on an estimated mean.",
            stacklevel=2,
        )

    block: Optional[ScaledBlock] = None
    free = np.arange(k)  # columns under prior_mean / prior_var
    if scaled:
        if not_fixed:
            raise MethodIncompatibility(
                f"sp.bayes_mixed: {not_fixed} must be in the formula: with "
                "unit_regressors= or delta_prior= the coefficients of the "
                "random terms are the mean of the groups' coefficients."
            )
        index = np.empty((1 + len(unit), q), dtype=int)
        index[0] = [xnames.index(w) for w in wnames]
        free = np.setdiff1d(free, index[0])
        if unit:
            index[1:] = k + np.arange(len(unit) * q).reshape(len(unit), q)
            X = add_group_interactions(X, W, group_regressors(work, group, unit))
            xnames = xnames + [
                z if w == "Intercept" else f"{w}:{z}" for z in unit for w in wnames
            ]
            k = X.shape[1]
            if len(set(xnames)) < k or _matrix_rank(X) < k:
                raise MethodIncompatibility(
                    f"sp.bayes_mixed: the unit_regressors {unit} and their "
                    "products with the random terms are collinear with the "
                    "formula's columns.",
                    recovery_hint="Do not repeat them in the formula, and do "
                    "not pass more of them than there are groups.",
                )
        block = _scaled_block(delta_prior, index)

    default_prior = prior_var is None
    if prior_var is None:
        prior_var = 100.0 if fam == "logit" else 1000.0
    b0, B0inv, B0_sd = np.zeros(k), np.zeros((k, k)), np.full(k, np.inf)
    if len(free):
        free_names = [xnames[j] for j in free]
        b0[free], B0, B0inv[np.ix_(free, free)] = normal_prior(
            len(free), prior_mean, prior_var, free_names
        )
        B0_sd[free] = np.sqrt(np.diag(B0))
    a0, d0 = (float(v) for v in sigma2_prior)
    if a0 <= 0 or d0 <= 0:
        raise MethodIncompatibility(
            "sp.bayes_mixed: sigma2_prior must be two positive numbers."
        )
    if re_prior is None:
        # weak on every scale: the prior adds 0.02 to the sum of squares of
        # each random effect, whatever the units of the outcome
        r0 = float(q + 1)
        R0 = np.eye(q) * (_DEFAULT_PRIOR_SS / r0)
    else:
        r0 = float(re_prior[0])
        sc = np.asarray(re_prior[1], dtype=float)
        if sc.ndim == 0:
            R0 = np.eye(q) * float(sc)
        elif sc.ndim == 1 and sc.shape == (q,):
            R0 = np.diag(sc)
        elif sc.shape == (q, q):
            R0 = 0.5 * (sc + sc.T)
        else:
            raise MethodIncompatibility(
                f"re_prior scale must be a number, {q} variances or a "
                f"{q} x {q} matrix."
            )
        if r0 <= q - 1:
            raise MethodIncompatibility(
                f"re_prior degrees of freedom must exceed q - 1 = {q - 1}."
            )
        try:
            linalg.cholesky(R0)
        except linalg.LinAlgError as exc:
            raise MethodIncompatibility(
                "re_prior scale must be positive definite."
            ) from exc
    prior: Dict[str, Any] = {
        "b0": b0,
        "B0inv": B0inv,
        "a0": a0,
        "d0": d0,
        "r0": r0,
        "R0": R0,
    }
    if fam == "negbin":
        size_sh, size_rt = (float(v) for v in (size_prior or (0.5, 0.1)))
        if not (size_sh > 0 and size_rt > 0):
            raise MethodIncompatibility(
                "sp.bayes_mixed: size_prior must be two positive numbers "
                "(shape, rate) of the Gamma prior on the size 1 / alpha."
            )
        prior["size_prior"] = (size_sh, size_rt)
    if block is not None:
        prior["block"] = block
        prior["delta"] = (block.index, block.mean, block.A)
    if errors == "group":
        prior["group_nu"], prior["group_ssq"] = _group_variance_prior(
            group_variance_prior, y, codes, n_groups
        )
    if fam == "t":
        prior["dof"] = float(dof)

    re_names, pos = _re_names(wnames)
    aux = {"normal": ["sigma2"], "negbin": ["alpha"], "t": ["sigma2"]}.get(fam, [])
    if errors == "index":
        aux = ["sigma2"]
    elif errors == "group":
        aux = []
    names = xnames + aux + re_names

    def cov_from(vals: np.ndarray) -> np.ndarray:
        Dm = np.zeros((q, q))
        for (i, j), v in zip(pos, vals):
            Dm[i, j] = Dm[j, i] = v
        return Dm

    # the state a chain starts from: (sigma2, D) for the normal model,
    # (beta, D) for logit and Poisson, (beta, D, alpha) for the negative
    # binomial, (beta, D, sigma2) for the partially collapsed sampler
    plain = engine == "normal"
    gibbs = engine == "gibbs"
    n_lead = 1 if plain else k + len(aux)
    init_names = (["sigma2"] if plain else xnames + aux) + re_names

    def to_state(row: np.ndarray) -> Tuple[Any, ...]:
        if plain:
            return float(row[0]), cov_from(row[n_lead:])
        if fam == "negbin" or (gibbs and aux):
            return np.array(row[:k], dtype=float), cov_from(row[n_lead:]), row[k]
        if gibbs:
            return np.array(row[:k], dtype=float), cov_from(row[n_lead:]), np.var(y)
        return np.array(row[:k], dtype=float), cov_from(row[n_lead:])

    def support(row: np.ndarray) -> bool:
        positive = (not plain or row[0] > 0) and (plain or not aux or row[k] > 0)
        return bool(positive and np.linalg.eigvalsh(cov_from(row[n_lead:])).min() > 0)

    parts: Dict[str, Any] = {
        "y": y,
        "X": X,
        "W": W,
        "groups": codes,
        "family": fam,
        "names": names,
        "prior": {a: b for a, b in prior.items() if a != "block"},
    }
    if n_trials is not None:
        parts["trials"] = n_trials
    if gibbs:
        parts["engine"] = ["gibbs", errors]
    ctl.setup(
        parts,
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=init_names,
        drawn_first=xnames if plain else (),
        support=support,
        support_text=(
            "the variances (and alpha) must be positive and the covariance "
            "of the random effects positive definite"
        ),
        to_state=to_state,
    )
    chains, thin, run_burnin, n_iter = ctl.chains, ctl.thin, ctl.burnin, ctl.n_iter
    pieces = []
    running = _Running((n_groups, q))
    accepts: List[float] = []
    match = [(xnames.index(w), j) for j, w in enumerate(wnames) if w in xnames]
    if keep_random is None:
        keep_random = chains * draws * n_groups * q <= KEEP_RANDOM_LIMIT
    stores: List[Optional[np.ndarray]] = [
        np.empty((draws, n_groups, q)) if keep_random else None for _ in range(chains)
    ]
    tau_pieces: List[np.ndarray] = []
    tau_running = _Running((n_groups, 1))
    for ch in range(chains):
        ctl.begin(ch)
        if gibbs:
            got = sample_mixed(
                ctl.rngs[ch],
                y,
                X,
                W,
                codes,
                n_groups,
                prior,
                n_iter,
                run_burnin,
                thin,
                chains > 1,
                family=fam,
                errors=errors,
                start=ctl.starts[ch],
                keep_burn=ctl.keep_burnin,
                trials=(
                    None
                    if bernoulli and not obs_error
                    else (
                        np.ones(n) if fam == "logit" and n_trials is None else n_trials
                    )
                ),
                store=stores[ch],
            )
            if got["tau"] is not None:
                tau_pieces.append(got["tau"])
                tau_running.merge(got["tau_running"])
        elif plain:
            got = _sample_normal(
                ctl.rngs[ch],
                y,
                X,
                W,
                codes,
                n_groups,
                prior,
                n_iter,
                run_burnin,
                thin,
                chains > 1,
                start=ctl.starts[ch],
                keep_burn=ctl.keep_burnin,
                store=stores[ch],
            )
        else:
            got = sample_glmm(
                ctl.rngs[ch],
                y,
                X,
                W,
                codes,
                n_groups,
                prior,
                fam,
                match,
                n_iter,
                run_burnin,
                thin,
                chains > 1,
                start=ctl.starts[ch],
                keep_burn=ctl.keep_burnin,
                trials=n_trials,
                store=stores[ch],
            )
        pieces.append(got["out"])
        running.merge(got["running"])
        if got["accept"] is not None:
            accepts.append(got["accept"])
        ctl.end(
            ch, got["state"], start=got["first"], burn=got["burn"], accept=got["accept"]
        )
    prev = ctl.prev
    arr = ctl.stack(
        pieces,
        None if prev is None else prev.draws.to_numpy(),
        None if prev is None else prev.chain,
    )
    d_df = pd.DataFrame(arr, columns=names)
    chain_idx = ctl.chain_index()
    earlier = None if prev is None else prev.random_draws
    random_draws: Optional[np.ndarray] = None
    if keep_random and (prev is None or earlier is not None):
        random_draws = ctl.stack(
            [s for s in stores if s is not None],
            earlier,
            None if prev is None else prev.chain,
        )
    group_sigma2 = group_sigma2_draws = None
    if errors == "group":
        group_sigma2 = group_variance_table(tau_running, uniques, group)
        group_sigma2_draws = ctl.stack(
            tau_pieces,
            None if prev is None else prev.group_sigma2_draws,
            None if prev is None else prev.chain,
        )

    ess = np.zeros(len(names))
    for ch in range(chains):
        ess += mcmc_summary(d_df.loc[chain_idx == ch], quantiles=())["ess"].to_numpy()
    lo = (1.0 - level) / 2.0
    sd = d_df.std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mcse = sd.to_numpy() / np.sqrt(ess)
    table = pd.DataFrame(
        {
            "mean": d_df.mean(),
            "sd": sd,
            "mcse": mcse,
            "ess": ess,
            "lower": d_df.quantile(lo),
            "median": d_df.quantile(0.5),
            "upper": d_df.quantile(1.0 - lo),
            "prob_positive": (d_df > 0).mean(),
        }
    )
    mean_b, sd_b = running.moments()
    re_df = pd.DataFrame(mean_b, index=pd.Index(uniques, name=group), columns=wnames)
    for j, w in enumerate(wnames):
        re_df[f"{w}_sd"] = sd_b[:, j]
    Dbar = np.zeros((q, q))
    for nm, (i, j) in zip(re_names, pos):
        Dbar[i, j] = Dbar[j, i] = table.loc[nm, "mean"]
    re_cov = pd.DataFrame(Dbar, index=wnames, columns=wnames)

    sizes = np.bincount(codes)
    info: Dict[str, Any] = {
        "family": fam,
        "random_terms": wnames,
        "random_columns": random,
        "group": group,
        **({"unit_regressors": unit} if unit else {}),
        **({"obs_error": True} if obs_error else {}),
        **({"error_variance": "group"} if errors == "group" else {}),
        **({"dof": float(dof)} if fam == "t" else {}),
        **({"trials": trials} if trials is not None else {}),
        "group_sizes": {
            "min": int(sizes.min()),
            "mean": float(sizes.mean()),
            "max": int(sizes.max()),
        },
    }
    if fam == "normal" and errors == "common" and q == 1:
        icc = d_df[re_names[0]] / (d_df[re_names[0]] + d_df["sigma2"])
        info["icc"] = {
            "mean": float(icc.mean()),
            "lower": float(icc.quantile(lo)),
            "upper": float(icc.quantile(1.0 - lo)),
        }
    diag_info: Dict[str, Any] = {"warnings": [], "min_ess": float(table["ess"].min())}
    # How much of each variance component is the prior? The full conditional
    # of D is InvWishart(r0 + G, r0 * R0 + sum_i b_i b_i'): the prior adds
    # r0 * R0_jj to the sum of squares of the group effects.
    ss = (mean_b**2 + sd_b**2).sum(axis=0)
    prior_ss = r0 * np.diag(R0)
    share = prior_ss / (prior_ss + ss)
    info["re_prior_share"] = {w: float(v) for w, v in zip(wnames, share)}
    try:
        gr = gelman_rubin([d_df.loc[chain_idx == c] for c in range(chains)], split=True)
        diag_info["max_split_rhat"] = float(gr.table["psrf"].max())
    except (MethodIncompatibility, DataInsufficient):
        diag_info["max_split_rhat"] = float("nan")
    polya = gibbs and fam == "logit" and not obs_error
    how = (
        "partially collapsed Gibbs"
        + (" with Polya-Gamma variables" if polya else "")
        + " (fixed effects and covariance drawn with the random effects "
        "integrated out)"
        if gibbs
        else (
            "blocked Gibbs (random effects integrated out of the fixed-effect draw)"
            if plain
            else "Metropolis within Gibbs, proposals tuned in the burn-in"
        )
    )
    info["citation_keys"] = ["chib1999mcmc"]
    if polya:
        info["citation_keys"].insert(0, "polson2013bayesian")
    if scaled or errors == "group":
        info["citation_keys"].insert(0, "rossi2005bayesian")
    res = BayesMixedResult(
        model=fam,
        formula=formula,
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=n,
        n_draws=len(d_df),
        burnin=burnin,
        thin=thin,
        chains=chains,
        sampler=how,
        acceptance_rate=float(np.mean(accepts)) if accepts else None,
        prior={
            "coefficients": "normal",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
            "random_effects": f"InvWishart({r0:g}, {r0:g} * scale)",
            "re_scale": R0,
            **(
                {"sigma2": f"InvGamma({a0 / 2:g}, {d0 / 2:g})"}
                if "sigma2" in aux
                else {}
            ),
            **(
                {
                    "group_sigma2": f"{prior['group_nu']:g} * scale / "
                    f"chi2({prior['group_nu']:g})",
                    "group_sigma2_scale": prior["group_ssq"],
                }
                if errors == "group"
                else {}
            ),
            **(
                {
                    "Delta": "normal, covariance D (x) inverse(precision)",
                    "delta_mean": block.mean,
                    "delta_precision": block.A,
                }
                if block is not None
                else {}
            ),
            **(
                {"size": "Gamma({:g}, {:g}) on 1 / alpha".format(*prior["size_prior"])}
                if fam == "negbin"
                else {}
            ),
        },
        level=level,
        model_info=info,
        diagnostics_info=diag_info,
        _model=_MixedShim(X, xnames, fam),
        _design_info=design_info,
        _frame=work,
        random_effects=re_df,
        re_cov=re_cov,
        n_groups=n_groups,
        random_draws=random_draws,
        group_sigma2=group_sigma2,
        group_sigma2_draws=group_sigma2_draws,
    )
    ctl.attach(res, names, info)
    ctl.done(diag_info["min_ess"], diag_info["max_split_rhat"])
    msgs = []
    if diag_info["min_ess"] < 100:
        worst = str(table["ess"].idxmin())
        msgs.append(
            f"effective sample size is {diag_info['min_ess']:.0f} for '{worst}'"
        )
    rhat = diag_info["max_split_rhat"]
    if np.isfinite(rhat) and rhat > 1.05:
        msgs.append(f"split potential scale reduction factor is {rhat:.3f}")
    heavy = [
        (w, float(v), float(m))
        for w, v, m in zip(wnames, share, ss / n_groups)
        if v > 0.25
    ]
    if heavy:
        heavy_text = "; ".join(
            f"{w}: {100 * v:.0f}% of the sum of squares comes from the prior, "
            f"the groups' own effects have mean square {m:.3g}"
            for w, v, m in heavy
        )
        text = (
            "The prior on the covariance of the random effects is driving "
            "the variance components ("
            + heavy_text
            + "). Pass re_prior=(df, scale) with a scale near the plausible "
            "variance of these effects (the scale is now "
            + ", ".join(f"{v:.3g}" for v in np.diag(R0))
            + f" with df {r0:g}), and report the sensitivity."
        )
        diag_info["warnings"].append(text)
        warnings.warn(text, StatsPAIWarning, stacklevel=2)
    if msgs:
        text = (
            "The chain may not have converged or mixes slowly: "
            + "; ".join(msgs)
            + ". Increase draws / burnin or thin the chain."
        )
        diag_info["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    if default_prior and len(free):
        note_default_prior(
            diag_info["warnings"],
            [xnames[j] for j in free],
            table["mean"].to_numpy()[free],
            table["sd"].to_numpy()[free],
            b0[free],
            B0_sd[free],
        )
    return res
