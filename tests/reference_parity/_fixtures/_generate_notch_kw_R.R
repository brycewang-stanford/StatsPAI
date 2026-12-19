#!/usr/bin/env Rscript
# Reference numbers for sp.notch from bunching::bunchit (Mavrokonstantis,
# CRAN) with the upper end of the excluded region estimated
# (force_notch = FALSE), run as a black box on notch_kw.csv.
#
# Alignment, from the help page and the package vignettes:
#   * binv = "max": the notch is the closed upper end of its bin, the bins of
#     sp.notch. bins_excl_l = l is exclude_range = (zstar - (l + 1) w, None).
#   * correct = FALSE: sp.notch has no integration-constraint correction.
#   * n_boot = 0: bunchit resamples residuals, sp.notch observations.
#   * marginal_buncher is zstar + B w / ((1 - alpha) cf(zstar)); e uses the
#     response without (1 - alpha).
# Not used: e_parametric = TRUE. On these data bunchit returns the lower
# bound of its search (1e-04) whatever the tax rates are, and warns.
# bunchit rounds B, alpha, e and the counterfactual to nine decimals.
#
#   R_LIBS=~/.statspai-rlib-pc-rd Rscript \
#     tests/reference_parity/_fixtures/_generate_notch_kw_R.R
suppressPackageStartupMessages({library(bunching); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
z <- read.csv(file.path(HERE, "notch_kw.csv"))$z
run <- function(poly, excl_l, w, t0, t1, forced = NA) {
  nb <- round(2000 / w)
  r <- suppressWarnings(bunchit(
    z, binv = "max", zstar = 10000, binwidth = w, bins_l = nb, bins_r = nb,
    poly = poly, bins_excl_l = excl_l,
    bins_excl_r = if (is.na(forced)) 0 else forced, n_boot = 0, correct = FALSE,
    t0 = t0, t1 = t1, notch = TRUE, force_notch = !is.na(forced)))
  list(poly = poly, excl_l = excl_l, w = w, t0 = t0, t1 = t1,
       forced = forced, B = r$B, b = r$b, e = r$e,
       marginal_buncher = r$marginal_buncher, zU_bin = r$zU_bin, zD = r$zD,
       zD_bin = r$zD_bin, alpha = r$alpha, cf = r$cf, freq = r$data$freq,
       bin_upper = r$data$bin)
}
out <- list(
  p3 = run(3, 2, 50, .10, .14), p4 = run(4, 1, 50, .10, .14),
  p5_w40 = run(5, 2, 40, .10, .14), p3_small_tax = run(3, 2, 50, .20, .22),
  p3_w100 = run(3, 1, 100, .05, .08),
  p4_forced = run(4, 2, 50, .10, .14, forced = 17),
  `_meta` = list(generated_by = "_generate_notch_kw_R.R", R = R.version.string,
                 bunching = as.character(packageVersion("bunching"))))
write_json(out, file.path(HERE, "notch_kw_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
for (k in names(out)[1:6]) with(out[[k]], cat(k, B, e, marginal_buncher, zU_bin, zD, zD_bin, alpha, "\n"))
