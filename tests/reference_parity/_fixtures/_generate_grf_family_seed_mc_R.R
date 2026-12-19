#!/usr/bin/env Rscript
# grf side of the GRF-family seed-replication study (T3).
#
# Data fixed (grf_family_stat_data.csv, first 1,000 rows of each design);
# every grf forest is refitted under K = 50 well-separated seeds
# (1000 + 100000 k: grf forests from consecutive seeds share most of their
# draws) at its defaults. Mirror of _generate_grf_family_seed_mc_py.py.
#
# Equivalence margin, fixed before any fit was run: 0.1 x the SAMPLING
# standard error of the statistic.
#   * ACLATE / multi-arm ATE: grf's own reported standard error (mean over
#     seeds), as in the causal-forest study (_generate_grf_seed_mc_R.R).
#   * predictions at the five test points: grf reports no standard error
#     for several of these forests, so the sampling SD is measured: the
#     standard deviation of grf's prediction over R = 40 independent
#     datasets drawn here from the design's data-generating process
#     (`sampling_sd`; it includes one forest's Monte Carlo noise, which
#     is small next to it).
#
#   Rscript tests/reference_parity/_fixtures/_generate_grf_family_seed_mc_R.R
suppressMessages({library(grf); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(here, "grf_family_stat_data.csv"))
K <- 50; N <- 1000; R_DRAWS <- 40
# grf output does not depend on the number of threads for a given seed; the
# committed fixture was produced with four.
THREADS <- 1
seeds <- 1000 + 100000 * (1:K)
P <- matrix(0, 5, 5); P[2, 1] <- 1; P[3, 1] <- -1; P[4, 2] <- 1; P[5, 2] <- -1
times <- c(0.25, 0.5, 1.0); qs <- c(0.1, 0.5, 0.9)
xs <- function(d) as.matrix(d[, paste0("x", 1:5)])
take <- function(design) df[df$design == design, ][1:N, ]
rows <- function(m) lapply(seq_len(nrow(m)), function(i) unname(m[i, ]))
surv_at <- function(f, newdata) {
  p <- predict(f, newdata, num.threads = THREADS)
  cur <- p$predictions; ft <- p$failure.times
  sapply(times, function(t) {
    k <- findInterval(t, ft); if (k == 0) rep(1, nrow(cur)) else cur[, k]
  })
}

# One fit of each prediction forest: the 5 x q matrix of test-point values.
fits <- list(
  lm = function(d, s) {
    f <- lm_forest(xs(d), d$Y, cbind(d$W, d$W2), seed = s, num.threads = THREADS)
    predict(f, P, num.threads = THREADS)$predictions[, , 1]
  },
  regression = function(d, s) {
    f <- regression_forest(xs(d), d$Y, seed = s, num.threads = THREADS)
    matrix(predict(f, P, num.threads = THREADS)$predictions, ncol = 1)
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
  },
  survival = function(d, s) {
    f <- survival_forest(xs(d), d$Y, d$D, seed = s, num.threads = THREADS)
    surv_at(f, P)
  }
)
design_of <- c(lm = "lm", regression = "quantile", multi_regression = "quantile",
               probability = "multiarm", quantile = "quantile", survival = "survival")

# The data-generating processes of _generate_grf_family_stat_data.py, for
# the sampling-SD redraws only (the compared fits all use the CSV).
dgp <- list(
  lm = function() {
    X <- matrix(rnorm(N * 5), N, 5); W <- rnorm(N); W2 <- rnorm(N)
    Y <- X[, 3] + (1 + X[, 1]) * W + (-1 + 0.5 * pmax(X[, 2], 0)) * W2 + rnorm(N)
    d <- data.frame(X); names(d) <- paste0("x", 1:5); d$Y <- Y; d$W <- W; d$W2 <- W2; d
  },
  quantile = function() {
    X <- matrix(rnorm(N * 5), N, 5)
    d <- data.frame(X); names(d) <- paste0("x", 1:5)
    d$Y <- X[, 1] + (1 + (X[, 2] > 0)) * rnorm(N); d
  },
  multiarm = function() {
    X <- matrix(rnorm(N * 5), N, 5)
    l <- cbind(0, 0.5 * X[, 2], -0.5 * X[, 2]); p <- exp(l) / rowSums(exp(l))
    u <- runif(N); A <- (u > p[, 1]) + (u > p[, 1] + p[, 2])
    d <- data.frame(X); names(d) <- paste0("x", 1:5); d$W <- A; d
  },
  survival = function() {
    X <- matrix(rnorm(N * 5), N, 5)
    T <- rexp(N, exp(0.8 * X[, 1])); C <- rexp(N, 1 / 2)
    d <- data.frame(X); names(d) <- paste0("x", 1:5)
    d$Y <- pmin(T, C); d$D <- as.integer(T <= C); d
  }
)

out <- list(meta = list(
  R_version = R.version.string, grf_version = as.character(packageVersion("grf")),
  n = N, seeds = "1000 + 100000 k, k = 1..50", sampling_draws = R_DRAWS,
  margin = "0.1 sampling SE, fixed before the fits", points = rows(P),
  times = times, quantiles = qs))

## Instrumental forest: ACLATE
d <- take("iv")
out$iv <- lapply(seeds, function(s) {
  f <- instrumental_forest(xs(d), d$Y, d$W, d$Z, seed = s, num.threads = THREADS)
  a <- average_treatment_effect(f)
  list(seed = s, aclate = unname(a["estimate"]), aclate_se = unname(a["std.err"]))
})
cat("iv done\n")

## Multi-arm causal forest: ATE of each arm against arm 0
d <- take("multiarm")
out$multiarm <- lapply(seeds, function(s) {
  f <- multi_arm_causal_forest(xs(d), d$Y, factor(d$W), seed = s, num.threads = THREADS)
  a <- average_treatment_effect(f)
  list(seed = s, ate1 = a[1, "estimate"], ate2 = a[2, "estimate"],
       ate1_se = a[1, "std.err"], ate2_se = a[2, "std.err"])
})
cat("multiarm done\n")

## Prediction forests: test-point values under K seeds, and their sampling SD
set.seed(20261220)
for (kind in names(fits)) {
  d <- take(design_of[[kind]])
  out[[kind]] <- lapply(seeds, function(s) list(seed = s, points = rows(fits[[kind]](d, s))))
  draws <- sapply(seq_len(R_DRAWS), function(r) {
    as.vector(fits[[kind]](dgp[[design_of[[kind]]]](), 5000 + 100000 * r))
  })
  shape <- dim(fits[[kind]](d, seeds[1]))
  out[[paste0(kind, "_sampling_sd")]] <- rows(matrix(apply(draws, 1, sd), shape[1], shape[2]))
  cat(kind, "done\n")
}

write_json(out, file.path(here, "grf_family_seed_mc_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote grf_family_seed_mc_R.json\n")
