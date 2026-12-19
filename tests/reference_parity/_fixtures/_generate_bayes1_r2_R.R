# Bayesian R-squared and leave-one-out R-squared: rstanarm / rstantools / loo
# (2026-12-20, package bayes1).
#
# Reads bayes1_data.csv, fits two rstanarm models (Gaussian and Bernoulli
# logit) and writes bayes1_r2_R.json with the posterior draws and what the R
# packages compute FROM THOSE DRAWS. sp.bayes_r2 and sp.loo_r2 are functions
# of (draws, data), so the test hands them the same draws: the sampler is not
# part of the comparison.
#
#   Rscript _generate_bayes1_r2_R.R     (rstanarm, rstantools, loo, jsonlite)
# The packages are GPL and are run as black boxes.

suppressMessages({
  library(jsonlite)
  library(rstanarm)
  library(rstantools)
  library(loo)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "bayes1_data.csv"))

one <- function(formula, family, yname) {
  fit <- stan_glm(formula, data = d, family = family, chains = 2, iter = 350,
                  warmup = 200, seed = 20261220, refresh = 0)
  draws <- as.matrix(fit)
  y <- d[[yname]]
  epred <- posterior_epred(fit)
  ll <- log_lik(fit)
  # PSIS with r_eff = 1 on both sides: r_eff sets the tail length of the
  # smoothing, and each package has its own estimate of it
  ps <- suppressWarnings(loo::psis(-ll, r_eff = 1))
  yloo <- loo::E_loo(epred, ps, type = "mean", log_ratios = -ll)$value
  set.seed(1)
  lr <- suppressWarnings(rstanarm::loo_R2(fit))
  list(
    names = colnames(draws),
    draws = unname(draws),
    chain = rep(0:1, each = nrow(draws) / 2),
    # rstanarm::bayes_R2: Var(fit) / (Var(fit) + modelled residual variance)
    bayes_R2_rstanarm = as.numeric(rstanarm::bayes_R2(fit)),
    # rstantools default method: residual variance from y - fit
    bayes_R2_rstantools = as.numeric(rstantools::bayes_R2(epred, y = y)),
    yloo = as.numeric(yloo),
    pareto_k = as.numeric(ps$diagnostics$pareto_k),
    loo_R2_plugin = 1 - var(y - yloo) / var(y),
    # rstanarm::loo_R2 returns Bayesian-bootstrap draws (its own r_eff and
    # R's random numbers): a screen for the interval, not a parity number
    loo_R2_rstanarm_mean = mean(lr), loo_R2_rstanarm_sd = sd(lr),
    loo_R2_rstanarm_median = median(lr), loo_R2_rstanarm_n = length(lr)
  )
}

out <- list(
  versions = list(
    R = R.version.string,
    rstanarm = as.character(packageVersion("rstanarm")),
    rstantools = as.character(packageVersion("rstantools")),
    loo = as.character(packageVersion("loo"))
  ),
  gaussian = one(y ~ x1 + x2, gaussian(), "y"),
  logit = one(ybin ~ x1, binomial(), "ybin")
)
writeLines(
  toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = FALSE),
  file.path(here, "bayes1_r2_R.json")
)
cat("wrote bayes1_r2_R.json\n")
