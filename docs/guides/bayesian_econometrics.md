# Bayesian econometrics without PyMC

StatsPAI has two Bayesian toolkits.

`statspai.bayes` holds the causal designs (difference in differences,
regression discontinuity, instrumental variables, synthetic control,
marginal treatment effects). They are written in PyMC and need the `bayes`
extra.

`statspai.mcmc` holds the models of a first course in Bayesian
econometrics. They are plain NumPy samplers and need nothing beyond the
core install. This guide covers them. It follows the chapters of
Ramirez-Hassan, *Introduction to Bayesian Econometrics* (2026), whose
examples use the R packages `MCMCpack`, `bayesm`, `coda` and `BMA`.

```python
import statspai as sp
```

## Chapter by chapter

| chapter | the book runs | StatsPAI |
| --- | --- | --- |
| 3 | conjugate normal / inverse-gamma regression, marginal likelihood, Bayes factor | `sp.bayes_regress(model='conjugate')`, `.log_marginal_likelihood()`, `sp.bayes_factor` |
| 4 | Gibbs, Metropolis-Hastings, convergence diagnostics | the samplers below; `sp.geweke_diag`, `sp.raftery_diag`, `sp.heidel_diag`, `sp.gelman_rubin`, `sp.mcmc_ess` |
| 6 | `MCMCregress` | `sp.bayes_regress(model='normal')` |
| 6 | `MCMClogit`, `rbprobitGibbs` | `model='logit'`, `model='probit'` |
| 6 | `rordprobitGibbs` | `model='oprobit'` |
| 6 | negative binomial by Metropolis-Hastings | `model='negbin'`, also `model='poisson'` |
| 6 | multinomial logit by Metropolis-Hastings | `model='mlogit'` |
| 6 | `MCMCtobit` | `model='tobit', lower=, upper=` |
| 6 | `MCMCquantreg` | `model='quantile', quantile=` |
| 6 | heteroskedastic errors by a scale mixture (exercise) | `model='t', dof=` |
| 6 | Bayesian bootstrap | `sp.bayes_bootstrap` |
| 8 | `dlm::dlmModReg`, `dlmMLE`, `dlmFilter`, `dlmSmooth`, `dlmGibbsDIG` | `sp.dlm("y ~ x", df)`, `method='mle'` or `'gibbs'` |
| 8 | Minnesota-prior VAR | `sp.bvar` |
| 8 | ARMA processes | `sp.bayes_arima(y, order=(p, d, q), horizon=)` |
| 8 | stochastic volatility (`stochvol::svsample`) | `sp.stochvol(returns)` |
| 7 | `MCMCregress` on several outcomes, `bayesm::rsurGibbs` | `sp.bayes_sur(["y1 ~ x", "y2 ~ z"], df)` |
| 7 | `bayesm::rmvpGibbs` (multivariate probit) | `sp.bayes_mvprobit(["y1 ~ x", "y2 ~ x"], df)` |
| 6 | `bayesm::rmnpGibbs` (multinomial probit) | `sp.bayes_mnprobit("choice ~ x", df)`; with attributes of the alternatives `sp.bayes_mnprobit("choice ~ price", long, chid=, alt=)` |
| 6 | `bayesm::rmnlIndepMetrop` (logit with attributes of the alternatives) | `sp.bayes_clogit(long, "choice", ["price"], chid=, alt=)` |
| 11 | finite mixtures, Dirichlet process mixtures | `sp.bayes_mixture("y ~ 1", df, components=3 / 'dp')` |
| 7, 13 | `bayesm::rivGibbs` | `sp.bayes_ivreg("y ~ x + (d ~ z)", df)` |
| 9 | `MCMChregress`, hierarchical logit and Poisson | `sp.bayes_mixed(family='normal' / 'logit' / 'poisson')` |
| 10 | `BMA::bicreg`, `BMA::bic.glm` | `sp.bma(method='bic')` |
| 10 | g-prior model averaging, MC3 | `sp.bma(method='gprior')` |
| 10 | Savage-Dickey, Chib, Gelfand-Dey | `sp.savage_dickey`; `.log_marginal_likelihood(method=)` |
| 12 | Bayesian lasso, stochastic search variable selection | `sp.bayes_shrink(prior='lasso' / 'ssvs')` |
| 12 | BART | `sp.bart("y ~ x1 + x2", df)`, `family='binary'` |
| 12 | Gaussian process regression | `sp.gp_regress("y ~ x", df)` |
| 14 | approximate Bayesian computation, synthetic likelihood | `sp.abc(simulate, s_obs, prior, method='rejection' / 'synthetic')` |
| 14 | variational Bayes for the linear model, logit, probit and Poisson | `sp.bayes_regress(inference='vb')` |
| 14 | importance sampling; subsampling MCMC | `sp.importance_sampling`; `inference='subsample'` |
| 13 | Bayesian IV, DiD, RD | `sp.bayes_iv`, `sp.bayes_did`, `sp.bayes_rd`, `sp.bayes_fuzzy_rd` (PyMC) |

Not covered: more than one endogenous regressor in `sp.bayes_ivreg`,
Bayesian splines, INLA, and chapter 13's exponentially tilted empirical
likelihood and general Bayes posteriors.

## How each sampler is checked

A Markov chain cannot be compared digit by digit with another package, so
each sampler is tested against a posterior obtained without it.

- A small model whose posterior is integrated on a grid, with the
  integrand written separately from `scipy.stats` (all of
  `sp.bayes_regress`, `sp.bayes_mixed`, `sp.bayes_ivreg`, `sp.bayes_sur`,
  `sp.bayes_shrink`, `sp.bayes_arima`).
- Enumeration: all 4,140 partitions of eight observations for
  `sp.bayes_mixture`, all five trees of a two-cutpoint problem for
  `sp.bart`.
- Importance sampling from the prior for the probit systems.
- The joint-distribution test, for samplers with latent states
  (`sp.stochvol`, the probit systems, `sp.bart`). Each sweep is followed
  by a fresh draw of the data given the current state. If every
  conditional is right, the parameters are then distributed as the prior.
- Deterministic pieces against a reference to 1e-9 or better: `coda`,
  `BMA`, `BMS`, `dlm`, scikit-learn.

Comparisons with long runs of MCMCpack and other packages are screens.
Both sides are simulation output. Where a package samples the same
posterior, 20 independent runs a side are tested for equivalence instead:
posterior means within 0.1 posterior standard deviations and posterior
standard deviations within 5%. `sp.bayes_clogit` (bayesm, Stata),
`sp.bayes_mnprobit` and `sp.bayes_mvn_mixture` (bayesm), `sp.bart`
(dbarts), `sp.bart_causal(method='bart')` (bartCause) and `sp.stochvol`
(stochvol) are in that group. Three of them need an option to have the
reference's posterior: `min_leaf=1` for dbarts, which has no lower bound
on the size of a leaf, `min_leaf=1, cut_grid='range'` for bartCause, and
`correct_mixture=True` for stochvol, which removes the normal-mixture
approximation on our side as `correct_model_misspecification = TRUE` does
on R's.

`sp.bart_causal` (the Bayesian causal forest, `method='bcf'`, and a BART
response surface, `method='bart'`) reuses the `sp.bart` engine, whose
backfitting kernel now takes precision weights; with unit weights every
`sp.bart` draw is bit for bit what it was. Its evidence is known truth
(credible intervals cover the true ATE / ATT, the effect forest recovers
the heterogeneity) and an identity (constant weights `c` equal noise
`sigma^2 / c`). Against R `bcf` it is an equivalence study over seeds
with a margin of 0.15 posterior SDs, against `bartCause` one with the
margin above. With the default `min_leaf=5, cut_grid='uniform'` the BART
version has a slightly different prior from bartCause's. Since 1.41
`sp.bcf` is `sp.bart_causal(method='bcf')` with
`sp.bcf`'s argument names (`n_trees_mu`, `n_trees_tau`, `alpha`,
`random_state`); through 1.40 it was a random-forest / boosting
approximation, which `sp.BayesianCausalForest(...).fit()` still gives and
which warns that it is one.
`sp.bcf_longitudinal` is not a sampler either: per-period forests with a
unit random intercept and a unit-level bootstrap, in the spirit of BCFLong
(Prevot et al. 2025). The paper's model puts soft-tree (SoftBART) priors on
both forests and samples random intercepts and time slopes by Gibbs; the
authors' R scripts run it, and StatsPAI has no soft-tree sampler, so its
numbers are not that posterior.

## A regression

```python
fit = sp.bayes_regress(
    "lv ~ Perf + Age + Age2 + NatTeam + Goals + Exp + Exp2", players,
    prior_var=1000, sigma2_prior=(0.001, 0.001), draws=20000, seed=1,
)
print(fit.summary())
fit.prob("NatTeam > 0")          # posterior probability of a statement
fit.conf_int(kind="hpd")         # highest posterior density intervals
fit.predict(new, what="interval")
fit.diagnostics()                # Geweke, Heidelberger-Welch, Raftery-Lewis
fit.plot()                       # traces and densities
```

The table has the posterior mean and standard deviation, the Monte Carlo
standard error of the mean, the effective sample size, the credible
interval and the posterior probability that the parameter is positive.

`draws` is the number of draws kept. Each chain runs
`burnin + draws * thin` iterations. `chains=4` starts four chains from
dispersed values and adds the Gelman-Rubin factor to `fit.diagnostics()`.

Rows with a missing value in the outcome or a formula variable are dropped
before fitting, with an `AssumptionWarning` that counts them. The
time-series samplers `sp.bayes_arima` and `sp.stochvol` refuse missing
values instead.

## Starting, continuing and watching a chain

```python
fit = sp.bayes_regress("y ~ x", df, chains=2, draws=5000, seed=1,
                       inits=[{"Intercept": 0, "x": 0, "sigma2": 1},
                              {"Intercept": 5, "x": -5, "sigma2": 10}],
                       keep_burnin=True, verbose=True)
fit.inits                    # the starting state of each chain
fit.plot(kind="trace")       # burn-in shaded, kept draws after the line
more = sp.bayes_regress("y ~ x", df, draws=5000, continue_from=fit)
```

`inits=` takes one dict for every chain, one dict per chain or an array,
on the scale of `fit.params`. The Gibbs normal model draws `sigma2` first,
so its starting `sigma2` is not used, and `fit.inits` shows it as NaN.

`continue_from=` resumes each chain from its last state with its own
random-number generator, with no new burn-in, and returns the earlier
draws followed by the new ones. For the Gibbs samplers (normal, t, probit,
tobit, quantile, oprobit) the result is draw for draw the run one would
have got by asking for all the draws at once with the same seed. The
Metropolis samplers (logit, poisson, negbin, ologit, mlogit) draw all of
a run's proposals in one block, so a continued chain is the same Markov
chain from the same state, and reproducible, but its draws are not those
of the single longer run. `fit.model_info["continued"]["exact"]` says
which case applies.

`verbose=True` prints a line as each chain starts and ends. It is off by
default: the result already reports the same numbers, and agents and
notebooks read standard output. Convergence warnings are raised either
way.

The other samplers take the same four arguments, with the same rules and
the same error messages:

| Sampler | `inits=` | `continue_from=` equals one longer run |
| --- | --- | --- |
| `bayes_sur` | coefficients (the covariance is drawn first) | yes |
| `bayes_ivreg` | `rho`, `sigma2_y`, `sigma2_d`, `fs:` terms (the structural coefficients are drawn first) | yes |
| `bayes_mvprobit`, `bayes_mnprobit` | every reported parameter, on the identified scale | yes |
| `stochvol` | `mu`, `phi`, `sigma` | yes |
| `bayes_arima` | every reported parameter | no: block-drawn proposals |
| `bayes_mixed` | normal: `sigma2` and the `var()` / `cov()` terms; logit and Poisson: the fixed effects too | yes |
| `bayes_shrink` | the scales (`sigma2`, `lam`, `tau`, `slab`); `family='logit'` also the coefficients | yes |
| `bayes_mixture` | refused: the state is the allocations | yes |
| `semiparametric_bayes` | on the sampler scale (`model_info['sampler_scale']`, `delta:` terms) | yes |
| `abc(method='synthetic')` | the parameters | yes |
| `bart`, `bart_causal` | refused: the trees start as single leaves | no: numba's generator is seeded again |

A parameter that the first step draws before it uses it can be named in
`inits=` (so `fit.params` can be passed as it is), is not used, and shows
as NaN in `fit.inits`. A continued run summarises everything over the draws
of both runs: the volatility path of `stochvol`, the allocations and the
density of `bayes_mixture`, the random effects of `bayes_mixed`, the
inclusion probabilities and shrinkage factors of `bayes_shrink`, the CATEs
of `bart_causal`. Two exceptions keep the first run's value:
`semiparametric_bayes` does not sample its baseline posterior again, and
in burn-in rows `bayes_shrink` records the intercept's conditional mean
and `bayes_mixture` leaves the component parameters empty, because those
are drawn only at kept iterations and drawing them in the burn-in would
change the kept draws.

`sp.bayes_bootstrap` and `sp.abc(method='rejection')` draw independently,
so `inits=`, `continue_from=` and `keep_burnin=` raise
`MethodIncompatibility` there; `verbose=` works. `sp.gp_regress` has a
closed-form posterior and `sp.bma` computes model probabilities exactly
over the models its search finds, so neither has a chain and neither takes
these arguments.

## Priors

Coefficients have a normal prior, `prior_mean` and `prior_var`. The
variance can be one number, one per coefficient or a full matrix.

The default variance is 1000 (100 for logit, probit and ordered probit,
whose coefficients live on a bounded scale). That is vague only when the
regressors are on a moderate scale. A wage regression with income in
dollars, or a regressor measured in thousandths, can have a coefficient in
the hundreds, and then a standard deviation of 31.6 is an informative prior
that pulls the estimate to zero. StatsPAI checks this after sampling and
warns when the default prior is not vague for a coefficient. Set
`prior_var` or rescale the regressor.

The error variance has the prior `sigma2 ~ InvGamma(alpha0 / 2, delta0 /
2)`, given as `sigma2_prior=(alpha0, delta0)`. This is the convention of
the book and of `MCMCpack` (`c0`, `d0`).

Other models add one prior each.

| model | extra parameter | prior argument |
| --- | --- | --- |
| `negbin` | `alpha`, with variance `mu + alpha mu^2` | `size_prior=(shape, rate)` on `1 / alpha` |
| `quantile` | scale `sigma` of the asymmetric Laplace | `scale_prior=(n0, s0)`, or fix it with `scale=` |
| `oprobit` | cutpoints | `cut_prior_var` on the log distance between cutpoints |
| `t` | none with a fixed `dof`; `dof` with `dof='estimate'` | `dof_prior`, an exponential with mean 25 by default |

### Other priors, constraints and cutpoints

`coef_prior=` replaces the normal prior, for all slopes or by name. The
spread of a normal is written out as `sd=` or `var=`, because Stan reads the
second number as a standard deviation and Stata as a variance.

```python
sp.bayes_regress("y ~ x + z", df, seed=1,
                 coef_prior={"x": "cauchy(0, 2.5)", "z": "laplace(0, 0.5)"})
sp.bayes_regress("y ~ x + z", df, constraints=["x > 0", "x + z < 1"], seed=1)
sp.bayes_regress("rating ~ x", df, model="ologit", seed=1,
                 cut_prior={"cut1": "normal(0, sd=1)", "cut2": "normal(1, sd=0.5)"})
```

A constraint cuts the prior to the region, so the marginal likelihood is
that of the constrained model and two fits give the Bayes factor of the
constraint.

The regularised horseshoe is `sp.bayes_shrink(prior="horseshoe",
slab_scale=, slab_df=, p0=)`. `prior="pointmass"` sets coefficients to
exactly zero under a g-prior, and its inclusion probabilities are averages
of conditional probabilities.

### Errors that are not iid normal

| the book's model | call |
| --- | --- |
| t errors, degrees of freedom unknown | `model="t", dof="estimate"` |
| skew-normal errors | `model="skewnormal"` |
| known weights | `weights="w"` |
| variance `sigma2 * z^g` | `variance="np.log(z)"` |
| variance `sigma2 * (1 + a z)^2` | `variance="z", variance_link="square"` |
| AR(p) or MA(q) errors | `ar=1` or `ma=1`, with `time=` to order the rows |

`sp.savage_dickey(fit, "ar1")` and `sp.savage_dickey(fit, "lnsigma2:z")` test
the structure of the errors. The intercept of the skew-normal model is a
location; the mean of `y` differs from it by `delta * sqrt(2 / pi)`.

## Things that differ from the R packages

**Quantile regression estimates the scale.** `MCMCpack::MCMCquantreg`
fixes the scale of the asymmetric Laplace likelihood at one. The posterior
spread then depends on the units of the outcome. Multiply `y` by ten and
the credible intervals do not grow by ten. `sp.bayes_regress` estimates the
scale by default (Kozumi and Kobayashi 2011). `scale=1.0` reproduces
`MCMCquantreg`.

**The ordered probit always has free cutpoints.** `bayesm::rordprobitGibbs`
fixes the first cutpoint at zero and expects a constant in the design. The
book's example passes a design without a constant, which forces the first
threshold to zero and moves every coefficient. `sp.bayes_regress` reports
the slopes and `J - 1` cutpoints, the parameterisation of `sp.oprobit` and
Stata, and cannot be given the restricted model by accident.

**The hierarchical logit and Poisson have no extra error term by
default.** `MCMChlogit` and `MCMChpoisson` add an observation-level normal
error to the linear index; that model is `obs_error=True`. Without it
`sp.bayes_mixed` fits the usual generalised linear mixed model, the one
`sp.melogit` and Stata's `melogit` fit by maximum likelihood.

**The fixed effects of a hierarchical model have their marginal
spread.** On the public-capital panel `MCMChregress` reports a posterior
sd of 0.008 for the intercept. With 48 states and a state-effect variance
of 0.106 the intercept cannot be known better than
`sqrt(0.106 / 48) = 0.047`. `sp.bayes_mixed` reports 0.17 under the same
prior, and agrees with `lme4` under its own default prior.

**`sp.bma` finds every model inside Occam's window.** `bicreg` keeps the
best 150 models of each size and then applies the window. `sp.bma` runs an
exact branch and bound for the window itself. The two agree whenever
`bicreg`'s cap does not bind. `bicreg` also computes BIC from an R-squared
rounded to five decimals, so its probabilities agree with the exact ones
to about three digits.

**The multivariate Gelman-Rubin factor follows the paper.** `coda` puts the
number of parameters where Brooks and Gelman (1998) have the number of
chains. The univariate factors are identical.

## Comparing models

```python
small = sp.bayes_regress("y ~ x1", df, model="conjugate", prior_var=4)
large = sp.bayes_regress("y ~ x1 + x2", df, model="conjugate", prior_var=4)
sp.bayes_factor(small, large)
sp.savage_dickey(large, "x2")
```

Four estimators of the log marginal likelihood are available through
`fit.log_marginal_likelihood(method=)`.

| method | models | what it is |
| --- | --- | --- |
| `'exact'` | conjugate | closed form |
| `'chib'` | normal, probit | Chib (1995), from the Gibbs output |
| `'gelfand-dey'` | all | Gelfand and Dey (1994) with Geweke's truncated normal |
| `'laplace'` | all but quantile | Laplace approximation at the posterior mode |

A Bayes factor needs proper priors and depends on them. With a prior
variance of `c` on an extra coefficient, the Bayes factor in favour of the
smaller model grows like the square root of `c`. A "vague" default prior
therefore favours the smaller model by an arbitrary amount. Choose the
prior variance of the coefficients under test on purpose, and report how
the Bayes factor moves when it changes.

Under the conjugate prior the Savage-Dickey ratio compares with a
restricted model whose prior for `sigma2` has one more degree of freedom.
The docstring gives the exact statement.

## Bayes factors of the classical tests

```python
sp.bf_ttest("score", data=df, group="treated")       # t tests
sp.bf_correlation("x", "y", data=df)
sp.bf_contingency("smoker", "ill", data=df, sampling="rows")
sp.bf_anova("rt ~ cond * group", df, random="subject")
sp.bf_regression("y ~ x1 + x2 + x3", df)
```

These are the defaults of R `BayesFactor` and JASP, computed by quadrature
instead of simulation. The numbers depend on the scale of the prior, so
report it: `scale="medium"` is a Cauchy with scale `sqrt(2) / 2` on the
standardised mean difference.

## Model averaging

```python
out = sp.bma("y ~ x1 + x2 + x3 + x4 + x5 + x6", df)            # BIC
out = sp.bma("d ~ x1 + x2 + x3", df, family="binomial")        # logit
out = sp.bma("y ~ x1 + x2 + x3", df, method="gprior")          # g-prior
out = sp.bma("y ~ treat + x1 + x2 + x3", df, always=["treat"]) # controls only
out.table        # inclusion probabilities, averaged coefficients
out.models       # the models and their probabilities
```

`always=` keeps a term in every model, which is how to ask how an estimate
moves across sets of controls. A posterior inclusion probability is a
statement about prediction. It does not say that a control is a valid
adjustment variable.

## Panel data

```python
fit = sp.bayes_mixed("lgsp ~ lpcap + lpc + lemp + unemp", df, group="id")
fit = sp.bayes_mixed("y ~ x", df, group="id", random=["x"])        # random slope
fit = sp.bayes_mixed("d ~ x", df, group="id", family="logit")
fit.random_effects    # posterior mean and sd of every group's effects
fit.re_cov            # posterior mean of their covariance matrix
```

The random effects are assumed independent of the regressors. When that is
in doubt and the target is a within-unit effect, use `sp.panel(...,
method='fe')`.

The covariance of the random effects has the prior
`InvWishart(df, df * scale)`. The textbook and `MCMCpack` use an identity
scale, which says the random effects have a variance near one. For a log
outcome that is usually far too large. In the book's public-capital panel
(48 states, log gross state product) the prior `InvWishart(5, 5)` supplies
91 percent of the sum of squares behind the variance of the state
effects, and the posterior mean of that variance is 0.106 against a
restricted maximum likelihood estimate of 0.0076.

The default of `sp.bayes_mixed` is therefore different: `df = q + 1` and
`scale = 0.02 / df`. In the full conditional of the covariance matrix the
prior then adds 0.02 to the sum of squares of each random effect, which
is negligible on any ordinary scale. On the same panel the default gives
the `lme4` estimates and standard errors to two digits.
`re_prior=(q + 2, 1.0)` is the textbook prior.

Whatever the prior, `fit.model_info['re_prior_share']` is the share of
each variance component that comes from it, and a warning is raised above
25 percent. That happens with the default too when the effects are tiny
or the groups very few. Report how the variance components move when
`re_prior` changes.

The hierarchical linear model of Rossi, Allenby and McCulloch
(`bayesm::rhierLinearModel`) gives every group its own coefficients and its
own error variance, and lets characteristics of the group shift the
coefficients.

```python
fit = sp.bayes_mixed("y ~ x", df, group="id", random=["x"],
                     unit_regressors=["z"], error_variance="group")
fit.group_sigma2
```

`family="t"` replaces the normal errors by Student-t errors, and
`obs_error=True` adds overdispersion to a logit or Poisson model.

A 0/1 logit is sampled with Polya-Gamma variables, with the fixed effects
and the covariance matrix drawn after integrating out the group effects.
`sampler="metropolis"` is the sampler of releases through 1.52 and returns
the same draws for the same seed.

### Predictions for groups, and MRP

`fit.random_draws` keeps the draws of every group's effects.
`posterior_epred`, `sp.avg_predictions` and `sp.poststratify` include them,
so multilevel regression and poststratification needs no extra step.

```python
fit = sp.bayes_mixed("vote ~ age + educ", survey, group="state", family="logit")
sp.poststratify(fit, census_cells, count="N", by="state")   # state estimates
fit.posterior_epred(new, include_random=False)              # the fixed part
fit.posterior_epred(new, new_groups="sample")               # states not sampled
```

`fit.predict()` still gives the fixed part unless `include_random=True`.

## Choice models

Long data, one row per case and alternative, as for `sp.clogit`.

| model | R `bayesm` | StatsPAI |
| --- | --- | --- |
| conditional logit | `rmnlIndepMetrop` | `sp.bayes_clogit` |
| probit with correlated errors | `rmnpGibbs` | `sp.bayes_mnprobit(..., chid=, alt=)` |
| coefficients that differ by person | `rhierMnlRwMixture`, `rhierMnlDP` | `sp.bayes_mixlogit(components=1 / K / 'dp')` |
| brands people trade up to | `llnhlogit` (likelihood) | `sp.bayes_nhlogit` |

```python
fit = sp.bayes_mixlogit(df, "buy", "trip", x_random=["price", "feature"],
                        alt="brand", panel_id="household",
                        unit_regressors=["income"], seed=1)
fit.unit_coefficients()                  # every household, with intervals
fit.heterogeneity_density("price")       # their distribution
fit.predict(scenario, population=True)   # market shares
```

The inverse-Wishart prior of the spread of the coefficients is on the scale
of the coefficients. Measure prices so that coefficients are of order one,
and look at the warning that tells how much of the spread is prior.

`sp.bayes_mvn_mixture` is the mixture of multivariate normals on its own
(`rnmixGibbs`, `rDPGibbs`), and `sp.bayes_scale_usage` separates how
respondents use a rating scale from what they think (`rscaleUsage`).

## Instrumental variables

```python
fit = sp.bayes_ivreg("y ~ x + (d ~ z1 + z2)", df, seed=1)
fit.conf_int().loc["d"]          # the effect
fit.prob("rho > 0")              # is the regressor endogenous, and which way
fit.model_info["first_stage_F"]
```

`sp.bayes_ivreg` samples the joint normal model of the first stage and
the structural equation by Gibbs, with the formula syntax of `sp.ivreg`.
`rho` is the correlation of the two errors. Zero means the regressor is
exogenous, so its posterior is the Bayesian counterpart of a Hausman
test.

With a strong instrument the posterior of the effect is close to normal
around 2SLS with the 2SLS standard error. With a weak instrument it is
wide and skewed and depends on the priors, and the fit warns when the
first-stage F is below 10.

`sp.bayes_iv` fits the same model in PyMC, with half-normal priors on the
error scales. The two agree. `bayesm::rivGibbs` uses an identity scale for
the inverse-Wishart prior of the error covariance; the default here adds
0.02 to the sums of squared residuals, and `sigma_prior=(3, 1.0)` is the
`bayesm` prior.

`errors="dp"` gives the two errors a Dirichlet process mixture of normals
(`bayesm::rivDP`). With skewed or heavy-tailed errors the interval for the
effect is shorter than under normality.

### Policy effects from a Bayesian MTE

`sp.bayes_mte` gives a posterior for the marginal treatment effect curve,
and `res.policy_effect(weight)` averages it with a policy weight. The
weights that matter in practice depend on the distribution of the
propensity score, so pass the fitted scores:

```python
res = sp.bayes_mte(df, y="y", treat="d", instrument="z")
p = res.model_info["propensity"]
res.policy_effect(sp.policy_weight_prte(0.1, propensity=p))        # P + 0.1
res.policy_effect(sp.policy_weight_marginal(propensity=p))         # MPRTE, P + a
res.policy_effect(sp.policy_weight_marginal(propensity=p, policy="index"))
```

`policy_weight_prte(shift, propensity=)` is the Carneiro, Heckman and
Vytlacil (2011) weight from the empirical distribution of the scores,
the one Stata `mtefe, prte()` stores. `policy_weight_marginal(propensity=,
policy=)` gives the marginal PRTE weights: `"index"`, `"additive"` and
`"proportional"` are `mtefe`'s MPRTE1, MPRTE2 and MPRTE3, and a function
`lambda(p)` gives the general policy of Zhou and Xie (2019) that R
`localIV::ace(estimand = "mprte")` estimates. Both match the references to
1e-9 on their weights (the MTE is not part of that comparison). Two
conventions: `mtefe` stores masses on its 99 support points where StatsPAI
returns a density, and after a logit first stage `mtefe`'s MPRTE1 uses
the logistic density at `invlogit(u)` rather than at the index, which
StatsPAI does not copy.

Without `propensity=` the two builders return their older stylised
windows (around 0.5, or around `u_star`). These are not policy-relevant
weights, and `policy_effect` says so in the `"weight"` entry of its
summary.

## Time-varying coefficients

```python
fit = sp.dlm("y ~ x", df)                      # variances by maximum likelihood
fit = sp.dlm("y ~ x", df, method="gibbs", constant=["Intercept"], seed=1)
fit.smoothed       # coefficient paths given the whole sample, with intervals
fit.filtered       # given the data up to each date
fit.variances      # observation variance and one state variance per term
fit.forecast(4, new)
fit.plot()
```

Each coefficient follows a random walk. `"y ~ 1"` is the local level
model, and `constant=` holds a coefficient fixed. A state variance
estimated at zero says the data do not ask for that coefficient to move.
The filter, smoother and likelihood are those of the R package `dlm` and
agree with it to nine digits; `dlm::dlmLL` is the negative log likelihood
without the `2 pi` constant.

## Models with their own function

| question | call |
| --- | --- |
| when did the rate change, and how often | `sp.bayes_changepoint("count", df, time="year", prior=(2, 1), n_changes=range(4))` |
| hazard ratios | `sp.bayes_cox("Surv(time, event) ~ x", df)`, `baseline="piecewise"` for survival curves from a full likelihood |
| a dose chosen on unobservables | `sp.bayes_ordered_treatment("y ~ x", "dose ~ x + z", df)` and `.effects()` |
| a growth or dose-response curve | `sp.bayes_nl("y ~ {a} - {b} * {g}^x", df, priors={...})` |
| one proportion, rate or mean | `sp.bayes_conjugate("deaths", df, model="poisson", prior=(2, 1))` |
| the likelihood of a state-space model without a Kalman filter | `sp.smc_filter(y, init, transition, log_obs)` |
| volatility, with the GARCH likelihood of `sp.garch` | `sp.bayes_garch(returns, p=1, q=1, dist="t", seed=1)` |
| a threshold or Markov-switching autoregression | `sp.bayes_tar(y, ar_order=2, delay=[1, 2])`, `sp.bayes_mswitch(y, regimes=2, ar_order=1)` |
| trend and cycle, with or without stochastic volatility | `sp.bayes_ucm(gdp, trend="smooth", cycle="ar2")`, `volatility="sv"` for UC-SV |
| common factors of a panel of series, gaps allowed | `sp.bayes_dfm(panel_wide, factors=1)` |
| cointegration | `sp.bayes_vecm(df, ["m", "y", "r"], lags=1, rank=1)`, `prior="space"` or `"linear"` |
| inefficiency of firms | `sp.bayes_frontier(df, "lny", ["lnk", "lnl"], dist="exponential")` |
| a latent Gaussian model without MCMC (INLA) | `sp.inla("y ~ x", df, effects={"region": "iid", "year": "rw2"}, family="poisson", exposure="pop")` |
| smooth terms | `sp.bayes_gam('y ~ s(age) + s(region, bs="re")', df, family="poisson")` |
| age, period and cohort effects | `sp.bayes_apc(df, "deaths", "age", "year", exposure="pop")` |
| repeated events of one subject | `sp.bayes_recurrent("stop + event ~ treat", df, id="id", entry="start")` |
| repeated measures with an unstructured covariance | `sp.bayes_mvn("y ~ t + x", df, id="id", time="t")` |
| sample selection | `sp.bayes_heckman("wage ~ educ", df, select="work ~ educ + kids")` |
| a quantile with an endogenous regressor | `sp.bayes_ivqr("y ~ x + (d ~ z)", df, tau=0.25)` |
| moment conditions without a likelihood (BETEL) | `sp.betel("y ~ x + (d ~ z1 + z2)", df, slack=["z2"])` |
| a regressor measured with error, two methods of measurement | `sp.bayes_measurement_error("y ~ x + z", df, error={"x": ["x1", "x2"]})`, `sp.bayes_method_comparison(df, "old", "new", id="patient")` |
| synthetic difference in differences with a posterior | `sp.bayes_sdid(df, "packs", "state", "year", "treated")` |
| missing potential outcomes of an experiment | `sp.bayes_impute_po(df, "earnings", "treat", covariates=["age"])` |
| noncompliance, by principal strata | `sp.bayes_principal_strat(df, "flu", "vaccinated", "reminder", outcome="binary")` |

## Your own posterior

`sp.bayes_custom` takes a log likelihood and priors by name. A parameter can
be a vector, and bounds come from the prior or from `bounds=`.

```python
def loglik(p, d):
    e = d["y"] - p["a"] - d[["x", "z"]].to_numpy() @ p["b"]
    return float(-len(d) * np.log(p["sigma"]) - 0.5 * e @ e / p["sigma"] ** 2)

start = {"a": 0.0, "b": np.zeros(2), "sigma": 1.0}
priors = {"a": "normal(0, sd=10)", "b": "normal(0, sd=2)",
          "sigma": "half_cauchy(0, 2.5)"}
sp.bayes_custom(loglik, start, df, priors=priors, sampler="nuts", seed=1)
```

`sampler=` is a random walk by default, `"nuts"` or `"hmc"` (with `grad=` or
numerical derivatives), or `"griddy"` for the griddy Gibbs sampler. With up
to three parameters `sp.bayes_quadrature` integrates the same function
without simulation error, and `sp.importance_sampling` draws independently
and says through the Pareto k when its weights cannot be trusted.

For very many rows, `sp.bayes_regress(model="logit", inference="vb")` is a
Gaussian approximation and `inference="subsample"` a chain that reads only
part of the data at each step. The first has too little spread when the
posterior is skewed; the second reports the variance of its likelihood
estimate, which should stay below one.

## Diagnostics for any chain

The diagnostic functions take any array or DataFrame of draws, including
draws produced elsewhere.

```python
sp.mcmc_summary(draws)     # mean, sd, naive and time-series SE, ESS, quantiles
sp.geweke_diag(draws)      # early mean against late mean
sp.heidel_diag(draws)      # stationarity, then precision of the mean
sp.raftery_diag(draws)     # how long a chain a quantile needs
sp.gelman_rubin([c1, c2])  # several chains, or one chain with split=True
sp.hpd_interval(draws)
```

They return the same numbers as `coda` to nine digits or more.

## What the evidence is

MCMC output cannot be compared digit for digit across programs. Two
correct samplers differ by Monte Carlo error. The checks are therefore of
three kinds.

Deterministic functions are compared with R on committed files. This
covers the diagnostics (`coda`), model averaging by BIC (`BMA`) and by
g-prior (`BMS`).

Every sampler is compared with the exact posterior of a small model. With
two coefficients and one auxiliary parameter the posterior can be
integrated on a grid without simulation. The posterior means must be
within four Monte Carlo standard errors of the exact ones, the standard
deviations within five percent, and the marginal likelihood estimators
must reproduce the exact normalising constant. The hierarchical models are
checked the same way, with the random effects integrated out analytically
or by Gauss-Hermite quadrature, and the IV sampler with the error
covariance integrated out in closed form.

The book's examples are rerun on its own data against long runs of
`MCMCpack` and `bayesm`. This is a screen, not a parity claim. The choice
models are compared in the same way with `bayesm` and Stata's `bayes:`
prefix on committed files
(`tests/reference_parity/test_bayes_choice_parity.py`).

Priors by coefficient, estimated degrees of freedom, cutpoint priors and the
variance function are compared with Stata's `bayes:` and `bayesmh`
(`tests/reference_parity/test_bayes_extensions_parity.py`), the Bayes factors
with `BayesFactor` and the change-point model with `MCMCpack`.

The models in the table above have their own reference: R-INLA for
`sp.inla` and `sp.bayes_apc`, `rstan` for `sp.bayes_gam`, `momentfit` and
`gmm` for the ETEL step of `sp.betel`, `bvartools` and `bayesGARCH` for
the time-series samplers, and Stata 18 `bayesmh` / `bayes:` for
`sp.bayes_mvn`, `sp.bayes_heckman` and `sp.bayes_recurrent`. The others
are checked against exact integration, closed forms or importance
sampling, as above.
