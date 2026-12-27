# Imputation and two-stage DiD, option values against R (2026-12-27):
# did2s 1.2.1 (covariates, weights, fixed effects by cell, second stage) and
# didimputation 0.5.1, with both cluster bootstraps replayed on recorded draws.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_imputation_R.R
suppressPackageStartupMessages({
  library(did2s); library(didimputation); library(fixest); library(jsonlite)
})
setFixest_nthreads(1); setFixest_notes(FALSE)
# fixest stops its alternating projections at 1e-6 by default
setFixest_estimation(fixef.tol = 3e-12, fixef.iter = 100000)
fx <- "tests/reference_parity/_fixtures"
dat <- read.csv(file.path(fx, "opt27_did_panel.csv"))
out <- list()
two <- function(...) {
  m <- did2s(dat, yname = "y", treatment = "d", verbose = FALSE, ...)
  ct <- coeftable(m); ci <- confint(m)
  list(term = I(rownames(ct)), b = I(ct[, 1]), se = I(ct[, 2]), p = I(ct[, 4]),
       lo = I(ci[, 1]), hi = I(ci[, 2]), n = nobs(m))
}
out$did2s <- list(
  plain = two(first_stage = ~0 | id + year, second_stage = ~i(d, ref = 0), cluster_var = "state"),
  x = two(first_stage = ~0 + x1 | id + year, second_stage = ~i(d, ref = 0), cluster_var = "state"),
  xw = two(first_stage = ~0 + x1 | id + year, second_stage = ~i(d, ref = 0),
           cluster_var = "state", weights = "wt"),
  xw_unit = two(first_stage = ~0 + x1 | id + year, second_stage = ~i(d, ref = 0),
                cluster_var = "id", weights = "wt"),
  es = two(first_stage = ~0 | id + year, second_stage = ~i(rel, ref = -99),
           cluster_var = "state", weights = "w"),
  cells = two(first_stage = ~0 + x1 | id + region^year, second_stage = ~i(d, ref = 0),
              cluster_var = "state", weights = "wt"),
  # some state-years have no untreated row
  lost = two(first_stage = ~0 | id + state^year, second_stage = ~i(d, ref = 0), cluster_var = "state"),
  two_terms = two(first_stage = ~0 + x1 | id + year, second_stage = ~d + x1, cluster_var = "id"))
imp <- function(...) {
  e <- as.data.frame(did_imputation(dat, "y", "g", "year", "id", cluster_var = "state", ...))
  list(term = I(e$term), b = I(e$estimate), se = I(e$std.error))
}
out$didimputation <- list(
  plain = imp(),
  x = imp(first_stage = ~x1 | id + year),
  x_h = imp(first_stage = ~x1 | id + year, horizon = 0:3, pretrends = -3:-1),
  cells = imp(first_stage = ~x1 | id + region^year))
# the bootstraps: every draw is a new cluster and has new units
draws <- fromJSON(file.path(fx, "opt27_did_draws.json"), simplifyVector = FALSE)$draws
use <- dat[!is.na(dat$y) & !is.na(dat$x1), ]
rows <- split(seq_len(nrow(use)), use$state)
rep_b <- sapply(draws, function(s) {
  dd <- do.call(rbind, lapply(seq_along(s), function(j) {
    r <- use[rows[[as.character(s[[j]])]], ]
    r$id <- r$id + 10000 * j; r$state <- j; r
  }))
  a <- did2s(dd, yname = "y", treatment = "d", first_stage = ~0 + x1 | id + year,
             second_stage = ~i(d, ref = 0), cluster_var = "state", weights = "wt", verbose = FALSE)
  b <- as.data.frame(did_imputation(dd, "y", "g", "year", "id", cluster_var = "state",
                                    first_stage = ~x1 | id + region^year))
  c(coef(a)[[1]], b$estimate)
})
out$bootstrap <- list(did2s = I(rep_b[1, ]), didimputation = I(rep_b[2, ]),
                      sd = I(apply(rep_b, 1, sd)))
out$versions <- list(did2s = as.character(packageVersion("did2s")),
                     didimputation = as.character(packageVersion("didimputation")),
                     fixest = as.character(packageVersion("fixest")), R = R.version.string)
write_json(out, file.path(fx, "opt27_did_imputation_R.json"), digits = NA,
           auto_unbox = TRUE, pretty = TRUE)
