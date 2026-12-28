#!/usr/bin/env Rscript
# R reference for sp.hal_tmle on hal_tmle_data.csv: the same construction
# assembled from the R packages that compute each step.
#
#   outcome regression  hal9001::fit_hal, main terms (max_degree = 1),
#                       zero-order splines (step functions), a knot at every
#                       observed value, no basis reduction, lambda = 0.002 on
#                       the outcome rescaled to [0, 1], treatment as a column
#   propensity score    the same basis of the covariates, family = "binomial",
#                       lambda = 1 / (C n) at C = 1; glmnet leaves the
#                       intercept out of the penalty
#   targeting, variance tmle::tmle with those initial fits, gbound 0.025
#
# hal9001 drops, by default, basis functions that are 1 on fewer than
# n / sqrt(n) rows; reduce_basis = 1e-9 keeps them all (0 is refused).
#
#   R_LIBS=~/.cache/statspai-refs/Rlib Rscript \
#       tests/reference_parity/_fixtures/_generate_hal_tmle_R.R
suppressMessages({library(hal9001); library(tmle); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "hal_tmle_data.csv")); n <- nrow(d)
W <- as.matrix(d[, c("x1", "x2", "x3")]); A <- d$d
lo <- min(d$y); span <- max(d$y) - min(d$y) + 1e-10
ys <- (d$y - lo) / span
X <- cbind(d = A, W)
LAMBDA <- 0.002

basis <- enumerate_basis(X, max_degree = 1, smoothness_orders = rep(0, 4), num_knots = NULL)
fit <- fit_hal(X, ys, family = "gaussian", lambda = LAMBDA, basis_list = basis,
               max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9,
               fit_control = list(cv_select = FALSE, thresh = 1e-15, maxit = 1e7,
                                  prediction_bounds = c(-Inf, Inf)))
Q1 <- as.vector(predict(fit, new_data = cbind(d = 1, W)))
Q0 <- as.vector(predict(fit, new_data = cbind(d = 0, W)))

gb <- enumerate_basis(W, max_degree = 1, smoothness_orders = rep(0, 3), num_knots = NULL)
gfit <- fit_hal(W, A, family = "binomial", lambda = 1 / n, basis_list = gb,
                max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9,
                fit_control = list(cv_select = FALSE, thresh = 1e-15, maxit = 1e7,
                                   prediction_bounds = c(-Inf, Inf)))
g <- as.vector(predict(gfit, new_data = W))

t <- tmle(d$y, A, W, Q = cbind(Q0, Q1) * span + lo, g1W = g, gbound = c(0.025, 0.975),
          family = "gaussian")
est <- function(e) list(psi = e$psi, se = sqrt(e$var.psi), ci = e$CI, p = e$pvalue)
out <- list(
  versions = list(R = R.version.string, hal9001 = as.character(packageVersion("hal9001")),
                  tmle = as.character(packageVersion("tmle")),
                  glmnet = as.character(packageVersion("glmnet"))),
  lambda = LAMBDA, basis_enumerated = length(basis), basis_kept = length(fit$basis_list),
  Q0_scaled = Q0, Q1_scaled = Q1, g = g,
  EY1 = est(t$estimates$EY1), EY0 = est(t$estimates$EY0), ATE = est(t$estimates$ATE))
write_json(out, file.path(here, "hal_tmle_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote hal_tmle_R.json\n")
