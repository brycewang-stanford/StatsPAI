#!/usr/bin/env Rscript
# Sup-t reference for sp.uniform_bands on the reference covariances of
# event_study_vcov_R.json. The study plan is in
# test_uniform_bands_supt_equivalence.py (written before this script was run).
#
#   crit   the c with P(max_j |Z_j| <= c) = 1 - alpha, Z ~ N(0, R): the root of
#          mvtnorm::pmvnorm in c, by uniroot. Up to five coefficients Miwa's
#          algorithm, which is deterministic; above that Genz-Bretz with a
#          fixed seed and an error estimate below 5e-5 in probability (5e-4
#          in c, a tenth of the margin; the did2s correlation matrix is nearly
#          singular and the slowest). qmvnorm itself is not used: since mvtnorm 1.2 it stops at
#          ptol = 0.001 in probability, 3e-4 off in c here.
#   p      1 - pmvnorm(-max|t|, max|t|), the sup-t p-value
#   lower, upper  multcomp::confint(glht(parm(b, V)), calpha = crit)
#
#   Rscript tests/reference_parity/_fixtures/_generate_uniform_bands_supt_R.R
suppressMessages({library(mvtnorm); library(multcomp); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
ref <- fromJSON(file.path(here, "event_study_vcov_R.json"))
prob <- function(c, R) {
  alg <- if (nrow(R) <= 5) Miwa(steps = 1024) else
    GenzBretz(maxpts = 1e7, abseps = 4e-6, releps = 0)
  set.seed(20261220)
  p <- pmvnorm(rep(-c, nrow(R)), rep(c, nrow(R)), corr = R, algorithm = alg)
  stopifnot(nrow(R) <= 5 || attr(p, "error") < 5e-5)
  as.numeric(p)
}
cell <- function(b, sel, alpha) {
  V <- b$vcov[sel, sel]; beta <- b$beta[sel]; R <- cov2cor(V)
  crit <- uniroot(function(c) prob(c, R) - (1 - alpha), c(1.5, 5), tol = 1e-8)$root
  ci <- confint(glht(parm(beta, V), linfct = diag(length(beta))), calpha = crit)$confint
  max_t <- max(abs(beta / sqrt(diag(V))))
  list(times = b$times[sel], alpha = alpha, crit = crit, max_t = max_t,
       p = 1 - prob(max_t, R), lower = unname(ci[, "lwr"]), upper = unname(ci[, "upr"]))
}
out <- list(versions = list(R = R.version.string,
                            mvtnorm = as.character(packageVersion("mvtnorm")),
                            multcomp = as.character(packageVersion("multcomp"))))
for (key in c("cs", "sunab", "twfe", "did2s")) {
  b <- ref[[key]]; t <- b$times
  out[[key]] <- list(all_05 = cell(b, t > -Inf, 0.05), all_10 = cell(b, t > -Inf, 0.10),
                     post_05 = cell(b, t >= 0, 0.05), pre_05 = cell(b, t < 0, 0.05))
  cat(key, "\n")
}
write_json(out, file.path(here, "uniform_bands_supt_R.json"), digits = I(15), auto_unbox = TRUE)
