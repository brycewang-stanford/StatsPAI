#!/usr/bin/env Rscript
# Reference numbers for sp.bunching and sp.notch from bunching::bunchit
# (Mavrokonstantis, CRAN), run as a black box on bunching_closure.csv.
#
# Alignment of the two parameterisations (from the bunchit help page and its
# `$data` output, not from its source):
#   * binv = "max" puts zstar at the upper edge of its bin, so bin j covers
#     (zstar + (j - 1) w, zstar + j w]: the same grid as StatsPAI's, whose bin
#     edges are zstar + k w. bins_l = bins_r = n is StatsPAI's n_bins = n.
#   * bins_excl_l = 2, bins_excl_r = 1 excludes (zstar - 3 w, zstar + w].
#   * correct = FALSE: no integration-constraint shift (StatsPAI has none).
#   * n_boot = 0: point estimates only. bunchit resamples residuals, StatsPAI
#     resamples observations; the standard errors are not comparable.
# bunchit rounds what it returns to nine decimals.
#
#   R_LIBS=~/.statspai-rlib-pc-rd Rscript \
#     tests/reference_parity/_fixtures/_generate_bunching_closure_R.R
suppressPackageStartupMessages({library(bunching); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(HERE, "bunching_closure.csv"))
zstar <- 10000; w <- 200

kink <- function(poly, n, excl_l, excl_r) {
  r <- suppressWarnings(bunchit(
    d$earn, binv = "max", zstar = zstar, binwidth = w, bins_l = n, bins_r = n,
    poly = poly, bins_excl_l = excl_l, bins_excl_r = excl_r, n_boot = 0,
    correct = FALSE, t0 = 0.1, t1 = 0.2))
  list(poly = poly, n_bins = n,
       region = c(zstar - (excl_l + 1) * w, zstar + excl_r * w),
       B = r$B, b = r$b, bin_upper = r$data$bin, freq = r$data$freq, cf = r$cf)
}
# The notch comparison uses the observations inside the bin window only,
# because StatsPAI's notch estimator bins the whole range it is given.
zin <- d$earn[d$earn > zstar - 25 * w & d$earn <= zstar + 25 * w]
notch <- function(poly, excl_l, excl_r) {
  r <- suppressWarnings(bunchit(
    zin, binv = "max", zstar = zstar, binwidth = w, bins_l = 25, bins_r = 25,
    poly = poly, bins_excl_l = excl_l, bins_excl_r = excl_r, n_boot = 0,
    correct = FALSE, t0 = 0.1, t1 = 0.2, notch = TRUE, force_notch = TRUE))
  list(poly = poly, exclude = c(zstar - (excl_l + 1) * w, zstar + excl_r * w),
       B = r$B, bin_upper = r$data$bin, freq = r$data$freq, cf = r$cf,
       marginal_buncher = r$marginal_buncher, e = r$e)
}
# sp.general_bunching excludes the two bins that touch the cutoff
# (bins_excl_l = 0, bins_excl_r = 1) and fits orders 2 ("naive") and 4.
out <- list(
  kink = list(p7 = kink(7, 25, 2, 1), p5 = kink(5, 20, 1, 1), p9 = kink(9, 30, 3, 2)),
  general = list(order2 = kink(2, 25, 0, 1), order4 = kink(4, 25, 0, 1), n = nrow(d)),
  notch = list(p5 = notch(5, 2, 4), p7 = notch(7, 1, 5)),
  window = c(zstar - 25 * w, zstar + 25 * w), n_window = length(zin),
  `_meta` = list(generated_by = "_generate_bunching_closure_R.R",
                 data = "bunching_closure.csv", R = R.version.string,
                 bunching = as.character(packageVersion("bunching"))))
write_json(out, file.path(HERE, "bunching_closure_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
cat("wrote bunching_closure_R.json\n")
