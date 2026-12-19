# Reference numbers of the Bayesian closure round (2026-12-20, package bayes1).
#
# Reads bayes1_data.csv (written by _generate_bayes1_data.py) and writes
# bayes1_R.json. Deterministic throughout: the only random numbers are the
# Dirichlet weights of bayesboot, which are captured and stored so that
# StatsPAI is run on the very same weights.
#
# Packages outside base R live in a private library:
#   R_LIBS=~/.statspai-rlib-pc-bayes1 Rscript _generate_bayes1_R.R
# (bayesics, Bolstad, binom, EnvStats, bayesboot, MCMCpack, bayesrules from
# CRAN; metafor, bridgesampling, numDeriv, jsonlite from the user library.)
# The packages are GPL and are run as black boxes.

suppressMessages({
  library(jsonlite)
  library(bayesics)
  library(binom)
  library(EnvStats)
  library(bayesboot)
  library(MCMCpack)
  library(bayesrules)
  library(metafor)
  library(bridgesampling)
  library(numDeriv)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "bayes1_data.csv"))
out <- list()
out$versions <- list(
  R = R.version.string,
  bayesics = as.character(packageVersion("bayesics")),
  Bolstad = as.character(packageVersion("Bolstad")),
  binom = as.character(packageVersion("binom")),
  EnvStats = as.character(packageVersion("EnvStats")),
  bayesboot = as.character(packageVersion("bayesboot")),
  MCMCpack = as.character(packageVersion("MCMCpack")),
  bayesrules = as.character(packageVersion("bayesrules")),
  metafor = as.character(packageVersion("metafor")),
  bridgesampling = as.character(packageVersion("bridgesampling")),
  numDeriv = as.character(packageVersion("numDeriv"))
)

# ---------------------------------------------------------------- mad_sd
out$mad <- list(
  y = stats::mad(d$y),
  x1 = stats::mad(d$x1),
  duration = stats::mad(d$duration),
  count = stats::mad(d$count),
  first7 = stats::mad(d$y[1:7])
)

# ------------------------------------------------------- bayes_conjugate
q3 <- c(0.025, 0.5, 0.975)
conj <- list()

# Beta-binomial, successes out of trials, Beta(2, 3) prior: Bolstad::binobp
b <- Bolstad::binobp(sum(d$succ), sum(d$trials), 2, 3, plot = FALSE, quiet = TRUE)
conj$binomial_trials <- list(
  prior = c(2, 3), mean = b$mean, sd = b$sd,
  q = unname(b$quantiles[c("0.025", "0.5", "0.975")])
)
br <- bayesrules::summarize_beta_binomial(2, 3, y = sum(d$succ), n = sum(d$trials))
conj$binomial_trials$bayesrules <- list(mean = br$mean[2], sd = br$sd[2])

# Jeffreys Beta(1/2, 1/2), 0/1 outcome, whole sample and by group:
# binom::binom.bayes (central interval)
jb <- function(x, n) {
  r <- binom::binom.bayes(x, n, conf.level = 0.95, type = "central")
  list(x = x, n = n, mean = r$mean, lower = r$lower, upper = r$upper)
}
conj$binomial_jeffreys <- jb(sum(d$ybin), nrow(d))
conj$binomial_jeffreys_by <- lapply(
  split(d$ybin, d$group), function(v) jb(sum(v), length(v))
)

# Gamma-Poisson, Gamma(2, 4) prior, unit exposure: Bolstad::poisgamp
p <- Bolstad::poisgamp(d$count, 2, 4, plot = FALSE, quiet = TRUE)
conj$poisson <- list(
  prior = c(2, 4), mean = p$mean, sd = sqrt(p$var),
  q = p$quantileFun(q3), shape = p$shape, rate = p$rate
)
# Gamma-Poisson with exposure (the rate parameter gains the total exposure):
# bayesrules::summarize_gamma_poisson with n = total exposure
gp <- bayesrules::summarize_gamma_poisson(2, 4, sum_y = sum(d$count), n = sum(d$exposure))
conj$poisson_exposure <- list(
  prior = c(2, 4), shape = gp$shape[2], rate = gp$rate[2],
  mean = gp$mean[2], sd = gp$sd[2]
)

# Exponential durations, Jeffreys prior 1 / rate: the posterior
# Gamma(n, sum y) has the quantiles of the exact confidence interval of
# the rate, EnvStats::eexp
e <- EnvStats::eexp(d$duration, ci = TRUE, ci.type = "two-sided", conf.level = 0.95)
conj$exponential_jeffreys <- list(
  mean = unname(e$parameters["rate"]),
  lower = unname(e$interval$limits["LCL"]),
  upper = unname(e$interval$limits["UCL"])
)

# Normal mean, known sigma = 1.3, N(0.5, 2^2) prior: Bolstad::normnp
nn <- Bolstad::normnp(d$y, m.x = 0.5, s.x = 2, sigma.x = 1.3, plot = FALSE, quiet = TRUE)
conj$normal_known <- list(
  prior = c(0.5, 2), sigma = 1.3, mean = nn$mean, sd = nn$sd,
  q = unname(nn$quantiles[c("0.025", "0.5", "0.975")])
)
nr <- bayesrules::summarize_normal_normal(0.5, 2, sigma = 1.3, y_bar = mean(d$y), n = nrow(d))
conj$normal_known$bayesrules <- list(mean = nr$mean[2], sd = nr$sd[2])

# Normal, mean and variance unknown, Jeffreys prior 1 / variance: the
# posterior of the mean is the t interval (stats::t.test), the posterior of
# the variance has the quantiles of the chi-square interval
# (EnvStats::varTest)
tt <- stats::t.test(d$y, conf.level = 0.95)
vt <- EnvStats::varTest(d$y, conf.level = 0.95)
conj$normal_jeffreys <- list(
  mean = unname(tt$estimate),
  mean_lower = tt$conf.int[1], mean_upper = tt$conf.int[2],
  var_lower = unname(vt$conf.int[1]), var_upper = unname(vt$conf.int[2])
)

# Normal observations with their own standard errors, flat prior: the
# fixed-effect (inverse-variance) estimate, metafor::rma(method = "FE")
fe <- metafor::rma(yi = d$y, sei = d$se, method = "FE", level = 95)
conj$normal_se <- list(
  mean = as.numeric(fe$beta), sd = fe$se, lower = fe$ci.lb, upper = fe$ci.ub
)
out$conjugate <- conj

# --------------------------------------------------------- savage_dickey
# Conjugate normal-inverse-gamma regression: beta | sigma2 ~ N(b0, sigma2 *
# P0^-1), sigma2 ~ IG(shape / 2, rate / 2). bayesics::bayes_factors is the
# Savage-Dickey ratio in favour of the alternative, one per coefficient.
sd_case <- function(prec, b0, shape, rate) {
  f <- bayesics::lm_b(
    y ~ x1 + x2, data = d, prior = "conjugate",
    prior_beta_mean = b0, prior_beta_precision = prec,
    prior_var_shape = shape, prior_var_rate = rate
  )
  bfs <- as.data.frame(bayes_factors(f))
  s <- as.data.frame(f$summary)
  list(
    prior_mean = b0, prior_var = diag(solve(prec)), shape = shape, rate = rate,
    names = c("Intercept", "x1", "x2"),
    post_mean = s[["Post Mean"]], lower = s[["Lower"]], upper = s[["Upper"]],
    bf10 = bfs[[2]]
  )
}
out$savage_dickey <- list(
  a = sd_case(diag(3) / 25, rep(0, 3), 4, 3),
  b = sd_case(diag(c(1 / 100, 1 / 4, 1 / 9)), c(0.5, 0.2, -0.1), 6, 2.5)
)

# ---------------------------------------------------------- bayes_factor
# Laplace log marginal likelihoods of three normal regressions with the
# independent prior beta ~ N(0, 25 I), sigma2 ~ IG(4 / 2, 3 / 2)
# (MCMCpack::MCMCregress), their Bayes factors (MCMCpack::BayesFactor) and
# posterior model probabilities (MCMCpack::PostProbMod); the same numbers
# through bridgesampling::bf and post_prob with unequal prior odds.
forms <- c("y ~ x1 + x2", "y ~ x1", "y ~ 1")
fits <- lapply(forms, function(f) {
  MCMCregress(as.formula(f), data = d, b0 = 0, B0 = 1 / 25, c0 = 4, d0 = 3,
              marginal.likelihood = "Laplace", mcmc = 1000, burnin = 100, seed = 1)
})
lml <- sapply(fits, function(m) attr(m, "logmarglike"))
bfm <- BayesFactor(fits[[1]], fits[[2]], fits[[3]])
pp <- PostProbMod(bfm)
prior_prob <- c(0.5, 0.3, 0.2)
bs <- bridgesampling::post_prob(lml[1], lml[2], lml[3], prior_prob = prior_prob)
# The same Laplace approximation recomputed at tight tolerance, to decide
# between StatsPAI and MCMCpack where they differ in the 7th digit:
# parameters (beta, log sigma2), mode by Newton steps on the exact gradient.
laplace_tight <- function(f) {
  X <- model.matrix(as.formula(f), d)
  y <- d$y
  k <- ncol(X)
  lp <- function(th) {
    b <- th[1:k]
    s2 <- exp(th[k + 1])
    sum(dnorm(y, X %*% b, sqrt(s2), log = TRUE)) +
      sum(dnorm(b, 0, 5, log = TRUE)) +
      (2 * log(1.5) - lgamma(2) - 3 * log(s2) - 1.5 / s2) + log(s2)
  }
  o <- optim(c(coef(lm(as.formula(f), d)), 0), function(t) -lp(t),
             method = "BFGS", control = list(reltol = 1e-15, maxit = 5000))
  th <- o$par
  for (i in 1:20) {
    g <- numDeriv::grad(lp, th, method.args = list(r = 6))
    H <- numDeriv::hessian(lp, th, method.args = list(r = 6))
    th <- th - solve(H, g)
  }
  H <- numDeriv::hessian(lp, th, method.args = list(r = 6))
  lp(th) + 0.5 * (k + 1) * log(2 * pi) - 0.5 * as.numeric(determinant(-H)$modulus)
}
out$bayes_factor <- list(
  formulas = forms,
  log_marglik_MCMCpack = lml,
  log_marglik_tight = sapply(forms, laplace_tight, USE.NAMES = FALSE),
  log_bf_matrix = unname(bfm$BF.log.mat),
  post_prob_equal = unname(pp),
  prior_prob = prior_prob,
  post_prob_bridgesampling = unname(bs),
  log_bf12_bridgesampling = bridgesampling::bf(lml[1], lml[2], log = TRUE)$bf
)

# ------------------------------------------------------- bayes_bootstrap
# bayesboot draws flat Dirichlet weights and hands them to the statistic;
# the statistic stores them. Its first call (uniform weights) is a check
# made by bayesboot before the draws and is dropped.
boot_case <- function(stat, R, seed) {
  W <- list()
  set.seed(seed)
  bb <- bayesboot(d, function(dd, w) {
    W[[length(W) + 1]] <<- w
    stat(dd, w)
  }, R = R, use.weights = TRUE)
  W <- do.call(rbind, W)
  stopifnot(nrow(W) == R + 1, all(W[1, ] == W[1, 1]))
  draws <- as.matrix(bb)
  list(
    weights = W[-1, ], draws = unname(draws),
    mean = unname(colMeans(draws)), sd = unname(apply(draws, 2, stats::sd)),
    q025 = unname(apply(draws, 2, quantile, 0.025)),
    q975 = unname(apply(draws, 2, quantile, 0.975))
  )
}
out$bayes_bootstrap <- list(
  ols = boot_case(function(dd, w) coef(lm(y ~ x1 + x2, data = dd, weights = w)), 80, 20261220),
  wmean = boot_case(function(dd, w) weighted.mean(dd$duration, w), 40, 7)
)

# ------------------------------------------------------- conjugate_mvreg
# Matrix-normal inverse-Wishart regression of three outcomes on (1, x1,
# trials): B | Sigma ~ MN(B0, V0, Sigma), Sigma ~ IW(nu0, Psi0).
# Deterministic reference, equation by equation: the marginal posterior of
# column j of B, and of Sigma[j, j], is the univariate conjugate posterior
# with sigma2 ~ IG((nu0 - m + 1) / 2, Psi0[j, j] / 2) (the marginal of a
# diagonal element of an inverse Wishart), which bayesics::lm_b fits in
# closed form. Cross-equation terms: bayesm::rmultireg draws from the same
# posterior (prior Bbar = B0, A = V0^-1, nu = nu0, V = Psi0); 20,000 draws,
# a Monte Carlo screen only.
suppressMessages(library(bayesm))
ynames <- c("y", "duration", "exposure")
m <- length(ynames)
V0 <- diag(c(100, 4, 9))
B0 <- matrix(c(0.5, 0.2, 0.0, 1.0, 0.0, 0.1, 1.5, -0.1, 0.05), 3, m)
nu0 <- 7
Psi0 <- matrix(c(2.0, 0.3, -0.2, 0.3, 1.5, 0.4, -0.2, 0.4, 1.0), m, m)
eq <- lapply(seq_len(m), function(j) {
  f <- bayesics::lm_b(
    as.formula(paste(ynames[j], "~ x1 + trials")), data = d, prior = "conjugate",
    prior_beta_mean = B0[, j], prior_beta_precision = solve(V0),
    prior_var_shape = nu0 - m + 1, prior_var_rate = Psi0[j, j]
  )
  s <- as.data.frame(f$summary)
  pp <- f$posterior_parameters
  list(
    post_mean = s[["Post Mean"]], lower = s[["Lower"]], upper = s[["Upper"]],
    sigma2_mean = pp$b_tilde / (pp$a_tilde - 2)
  )
})
Xm <- cbind(1, d$x1, d$trials)
Ym <- as.matrix(d[, ynames])
set.seed(20261220)
nrep <- 20000
Bs <- array(0, c(nrep, 3, m))
Ss <- array(0, c(nrep, m, m))
for (r in seq_len(nrep)) {
  dr <- bayesm::rmultireg(Ym, Xm, Bbar = B0, A = solve(V0), nu = nu0, V = Psi0)
  Bs[r, , ] <- dr$B
  Ss[r, , ] <- dr$Sigma
}
out$versions$bayesm <- as.character(packageVersion("bayesm"))
out$conjugate_mvreg <- list(
  outcomes = ynames, regressors = c("Intercept", "x1", "trials"),
  V0_diag = diag(V0), B0 = B0, nu0 = nu0, Psi0 = Psi0,
  equations = eq,
  rmultireg = list(
    n = nrep,
    B_mean = apply(Bs, c(2, 3), mean), B_mcse = apply(Bs, c(2, 3), sd) / sqrt(nrep),
    B_sd = apply(Bs, c(2, 3), sd),
    Sigma_mean = apply(Ss, c(2, 3), mean),
    Sigma_mcse = apply(Ss, c(2, 3), sd) / sqrt(nrep)
  )
)

# ------------------------------------------------------------- bayes_dml
# The conjugate step of sp.bayes_dml: a N(m0, s0^2) prior updated by one
# Gaussian estimate with a known standard error. In units of the estimate
# (estimate 0, standard error 1): Bolstad::normnp with one observation.
dml_case <- function(a, b) {
  r <- Bolstad::normnp(0, m.x = a, s.x = b, sigma.x = 1, plot = FALSE, quiet = TRUE)
  list(a = a, b = b, mean = r$mean, sd = r$sd,
       lower = unname(r$quantiles["0.025"]), upper = unname(r$quantiles["0.975"]))
}
out$bayes_dml <- list(dml_case(-1.5, 0.8), dml_case(0.4, 3))

writeLines(
  toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = FALSE),
  file.path(here, "bayes1_R.json")
)
cat("wrote bayes1_R.json\n")
