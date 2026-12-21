# Marginal PRTE of R localIV (Zhou) for
# sp.policy_weight_marginal(propensity=..., policy=...) (2026-12-22).
#
# Reads bayes1_mte.csv (written by _generate_bayes1_data.py) and writes
# dec22_policy_localIV_R.json: localIV's propensity scores (probit first
# stage), its MTE at each unit's own covariates and score,
# x_i (beta2 - beta1) + ufun(p_i) (the documented components of
# mte()$coefs and mte()$ufun; the intercepts are inside ufun), and
# ace(mod, "mprte", policy = ) for five policies.
#
# localIV (CRAN, GPL >= 3) lives in a private library and is run as a
# black box:
#   R_LIBS=~/.statspai-rlib-pc-bayes1 Rscript _generate_dec22_policy_localIV_R.R
# (localIV 0.3.2 from CRAN; jsonlite from the user library.)

suppressMessages({
  library(jsonlite)
  library(localIV)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "bayes1_mte.csv"))

mod <- mte(selection = d ~ x + z, outcome = y ~ x, data = d)
p <- as.numeric(mod$ps)
cf <- mod$coefs
mte_i <- as.numeric(d$x * (cf$beta2 - cf$beta1)) + mod$ufun(p)

policies <- list(
  additive = quote(1),
  proportional = quote(p),
  one_minus_p = quote(1 - p),
  below_quarter = quote(I(p < 0.25)),
  index_probit = quote(dnorm(qnorm(p)))
)
ace_mprte <- lapply(policies, function(pol) {
  eval(substitute(ace(mod, "mprte", policy = POL), list(POL = pol)))
})

out <- list(
  meta = list(
    R = R.version.string,
    localIV = as.character(packageVersion("localIV")),
    first_stage = paste(family(mod$ps_model)$family, family(mod$ps_model)$link),
    policies = lapply(policies, deparse)
  ),
  ps = p,
  mte = mte_i,
  ace_mprte = ace_mprte,
  ace_ate = ace(mod, "ate")
)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
  file.path(here, "dec22_policy_localIV_R.json")
)
