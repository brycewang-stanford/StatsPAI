#!/usr/bin/env Rscript
# grf side of the SECOND, powered seed study of four GRF-family forests
# (lm, multi-task regression, probability, quantile). The first study
# (_generate_grf_family_seed_mc_R.R, 50 seeds) did not establish equivalence
# for them. Specified before any fit of this study was run, not pooled with
# the first:
#   * same data, same statistics, same margin (0.1 sampling SD, the
#     `*_sampling_sd` frozen in grf_family_seed_mc_R.json), defaults;
#   * 300 NEW seeds per engine, 900000001 + 100000 k, k = 1..300;
#   * reported whichever way it comes out; no further seeds afterwards.
#
#   Rscript tests/reference_parity/_fixtures/_generate_grf_family_seed_mc2_R.R
suppressMessages({library(grf); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(here, "grf_family_stat_data.csv"))
K <- 300; N <- 1000; THREADS <- 1
seeds <- 900000001 + 100000 * (1:K)
P <- matrix(0, 5, 5); P[2, 1] <- 1; P[3, 1] <- -1; P[4, 2] <- 1; P[5, 2] <- -1
qs <- c(0.1, 0.5, 0.9)
xs <- function(d) as.matrix(d[, paste0("x", 1:5)])
take <- function(design) df[df$design == design, ][1:N, ]
rows <- function(m) lapply(seq_len(nrow(m)), function(i) unname(m[i, ]))
fits <- list(
  lm = function(d, s) {
    f <- lm_forest(xs(d), d$Y, cbind(d$W, d$W2), seed = s, num.threads = THREADS)
    predict(f, P, num.threads = THREADS)$predictions[, , 1]
  },
  multi_regression = function(d, s) {
    f <- multi_regression_forest(xs(d), cbind(d$Y, d$Y^2), seed = s,
                                 num.threads = THREADS)
    predict(f, P, num.threads = THREADS)$predictions
  },
  probability = function(d, s) {
    f <- probability_forest(xs(d), factor(d$W), seed = s, num.threads = THREADS)
    predict(f, P, num.threads = THREADS)$predictions
  },
  quantile = function(d, s) {
    f <- quantile_forest(xs(d), d$Y, quantiles = qs, seed = s, num.threads = THREADS)
    predict(f, P, quantiles = qs, num.threads = THREADS)$predictions
  }
)
design_of <- c(lm = "lm", multi_regression = "quantile", probability = "multiarm",
               quantile = "quantile")
out <- list(meta = list(
  R_version = R.version.string, grf_version = as.character(packageVersion("grf")),
  n = N, seeds = "900000001 + 100000 k, k = 1..300",
  margin = "0.1 sampling SD (first study's), fixed before the fits",
  points = rows(P), quantiles = qs))
for (kind in names(fits)) {
  d <- take(design_of[[kind]])
  out[[kind]] <- lapply(seeds, function(s) list(seed = s, points = rows(fits[[kind]](d, s))))
  cat(kind, "done\n")
}
write_json(out, file.path(here, "grf_family_seed_mc2_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote grf_family_seed_mc2_R.json\n")
