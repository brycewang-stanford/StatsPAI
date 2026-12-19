#!/usr/bin/env Rscript
# =====================================================================
#  Reference for the headline of sp.twfe_decomposition: the two-way
#  fixed-effects coefficient it decomposes and its unit-clustered
#  standard error, by fixest::feols on Track A module 16's CSV (mpdta):
#
#      feols(lemp ~ D | countyreal + year, cluster = ~countyreal)
#
#  with D = 1 from a county's first treated year on. fixest's demeaning
#  tolerance is tightened to 1e-11 (its floor is 2.2e-12) so the reference carries no solver
#  error. The 2x2 rows and the dCDH weights are in did_synth_twfew_R.json
#  (bacondecomp, TwoWayFEWeights); neither package reports a standard
#  error for the coefficient.
#
#  Environment: R 4.5.2 / fixest 0.14.x
# =====================================================================
suppressPackageStartupMessages({library(fixest); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
OUT <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
mp <- read.csv(file.path(OUT, "..", "..", "r_parity", "data", "16_bjs.csv"))
mp$D <- as.integer(mp$first_treat > 0 & mp$year >= mp$first_treat)
fit <- feols(lemp ~ D | countyreal + year, data = mp, cluster = ~countyreal,
             fixef.tol = 1e-11)
ct <- coeftable(fit)
res <- list(
  `_meta` = list(R = R.version.string,
                 fixest = as.character(packageVersion("fixest"))),
  beta = unname(ct["D", "Estimate"]), se = unname(ct["D", "Std. Error"]),
  t = unname(ct["D", "t value"]), p = unname(ct["D", "Pr(>|t|)"]),
  n = nobs(fit), n_clusters = length(unique(mp$countyreal)))
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(OUT, "twfe_decomposition_se_R.json"))
print(unlist(res[-1]))
