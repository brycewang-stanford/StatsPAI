#!/usr/bin/env Rscript
# grf side of the causal survival forest seed study (T3). Plan, margins and
# seeds: test_causal_survival_forest_seed_mc_equivalence.py (written before
# this script was run). Fixed data, 200 seeds 1000 + 100000 k per target,
# grf's defaults, horizon 1.5. `<target>_sampling_sd`: SD of grf's test-point
# prediction over 40 independent datasets from the design's data-generating
# process (_generate_grf_family_stat_data.py, design csf, n = 1000).
#
#   Rscript tests/reference_parity/_fixtures/_generate_csf_seed_mc_R.R
suppressMessages({library(grf); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
N <- 1000; K <- 200; H <- 1.5; DRAWS <- 40
df <- read.csv(file.path(here, "grf_family_stat_data.csv"))
d <- df[df$design == "csf", ][1:N, ]
P <- matrix(0, 5, 5); P[2, 1] <- 1; P[3, 1] <- -1; P[4, 2] <- 1; P[5, 2] <- -1
xs <- function(d) as.matrix(d[, paste0("x", 1:5)])
grf_target <- c(RMST = "RMST", survival_probability = "survival.probability")
fit <- function(d, target, s) causal_survival_forest(
  xs(d), d$Y, d$W, d$D, horizon = H, target = grf_target[[target]],
  seed = s, num.threads = 1)
points <- function(f) as.vector(predict(f, P, num.threads = 1)$predictions)
draw <- function() {
  X <- matrix(rnorm(N * 5), N, 5)
  W <- rbinom(N, 1, 1 / (1 + exp(-0.5 * X[, 2])))
  r0 <- exp(0.3 * X[, 2]); r1 <- r0 * exp(-0.7 * (X[, 1] > 0))
  T <- rexp(N, ifelse(W == 1, r1, r0)); C <- rexp(N, 1 / 3)
  z <- data.frame(X); names(z) <- paste0("x", 1:5)
  z$Y <- pmin(T, C); z$W <- W; z$D <- as.integer(T <= C); z
}
out <- list(meta = list(R = R.version.string,
                        grf = as.character(packageVersion("grf")),
                        sampling_draws = DRAWS))
set.seed(20261220)
for (target in names(grf_target)) {
  out[[target]] <- lapply(1000 + 100000 * (1:K), function(s) {
    f <- fit(d, target, s); a <- average_treatment_effect(f)
    list(seed = s, ate = unname(a["estimate"]), ate_se = unname(a["std.err"]),
         points = points(f))
  })
  sim <- sapply(seq_len(DRAWS), function(r) points(fit(draw(), target, 5000 + 100000 * r)))
  out[[paste0(target, "_sampling_sd")]] <- apply(sim, 1, sd)
  cat(target, "done\n")
}
write_json(out, file.path(here, "csf_seed_mc_R.json"), digits = I(17), auto_unbox = TRUE)
