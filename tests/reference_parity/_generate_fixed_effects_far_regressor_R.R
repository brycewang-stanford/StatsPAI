#!/usr/bin/env Rscript
# Frozen reference for fixed-effects fits with a Unix timestamp regressor.
# Regenerate from the repository root:
#   Rscript tests/reference_parity/_generate_fixed_effects_far_regressor_R.R
suppressPackageStartupMessages(library(fixest)); library(jsonlite)
fix <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fix, "fixed_effects_far_regressor_data.csv"))
stopifnot(mean(d$stamp) > 1.6e9, sd(d$stamp) < 10)
out <- list()
keep <- function(m, k) list(coef = unname(coef(m)[k]), se = unname(se(m)[k]))
xs <- c("stamp", "x")
for (f in c("| unit", "| unit + wave")) {
  fml <- function(y) as.formula(paste(y, "~ stamp + x", f))
  out[[paste("ols iid", f)]] <- keep(feols(fml("y"), d, vcov = "iid"), xs)
  out[[paste("ols cluster", f)]] <- keep(feols(fml("y"), d, cluster = ~unit), xs)
  out[[paste("ols weights", f)]] <- keep(feols(fml("y"), d, weights = ~w, vcov = "hetero"), xs)
  # tighter stopping rules than the defaults (1e-8), which leave 1e-9
  out[[paste("poisson iid", f)]] <- keep(
    fepois(fml("count"), d, vcov = "iid", glm.tol = 1e-12, fixef.tol = 1e-10), xs)
}
# fixest loses the digits of a varying slope on the raw timestamp (the x
# coefficient comes out as 1.01 rather than 1.05), so the reference is the
# same model with the timestamp measured from 1.7e9: unit[stamp] absorbs the
# unit intercepts, and with them the change of origin.
d$stamp0 <- d$stamp - 1.7e9
out[["slope unit"]] <- keep(feols(y ~ x | unit[stamp0], d, vcov = "iid"), "x")
out[["slope unit + wave"]] <- keep(
  feols(y ~ x | unit[stamp0] + wave, d, vcov = "iid", fixef.tol = 1e-10), "x")
out$provenance <- list(
  r_version = R.version.string, fixest_version = as.character(packageVersion("fixest")))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           paste0(fix, "fixed_effects_far_regressor_R.json"))
