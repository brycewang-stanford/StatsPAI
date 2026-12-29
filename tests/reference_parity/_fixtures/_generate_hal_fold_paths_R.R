#!/usr/bin/env Rscript
# hal9001::fit_hal where its default search ends one penalty away from the
# exact one, on the samples and folds of hal_fold_paths_data.csv.
#
#   R_LIBS=~/.cache/statspai-refs/Rlib Rscript \
#       tests/reference_parity/_fixtures/_generate_hal_fold_paths_R.R
#
# help(cv.glmnet), argument lambda: by default every fold gets a penalty sequence
# of its own and the fits are aligned with the sequence of all rows. help(
# predict.glmnet), argument exact: at other penalties the coefficients are
# interpolated linearly, "often a good approximation" but "sometimes a bit
# coarse". "own": the search with such paths, solved to convergence (at thresh =
# 1e-14 its weak end is still 4e-6 off). "given": all folds at the penalties of the full
# path. star_default: nothing set but the folds.
suppressMessages({library(hal9001); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
all <- read.csv(file.path(here, "hal_fold_paths_data.csv"))
hal <- function(W, A, basis, lambda = NULL, ...) fit_hal(W, A, family = "binomial", lambda = lambda,
  basis_list = basis, max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9,
  fit_control = list(prediction_bounds = c(-Inf, Inf), maxit = 1e7, use_min = TRUE, ...))
# the knots of sp.HALClassifier(max_anchors_per_col = 12), as in _generate_hal_propensity_R.R
capped <- function(W, K) Filter(function(b) {
  x <- W[, b$cols]; if (length(unique(x)) <= K) return(TRUE)
  q <- quantile(x, seq(0, 1, length.out = K + 1)[2:K], type = 7, names = FALSE)
  b$cutoffs %in% sapply(q, function(v) min(x[x > v]))
}, enumerate_basis(W, max_degree = 1, smoothness_orders = rep(0, ncol(W)), num_knots = NULL))
out <- list()
for (s in unique(all$set)) {
  d <- all[all$set == s, ]; W <- as.matrix(d[, c("x1", "x2", "x3", "x4")]); A <- d$d; f <- d$fold + 1
  basis <- capped(W, 12)
  default <- hal(W, A, basis, cv_select = TRUE, lambda.min.ratio = 1e-4, foldid = f)
  own <- hal(W, A, basis, cv_select = TRUE, lambda.min.ratio = 1e-4, foldid = f, thresh = 1e-18)
  path <- own$lasso_fit$lambda
  given <- hal(W, A, basis, path[1:45], cv_select = TRUE, foldid = f, thresh = 1e-18)
  g <- function(star) as.vector(predict(hal(W, A, basis, star, cv_select = FALSE, thresh = 1e-15), new_data = W))
  out[[as.character(s)]] <- list(lambda = path, star_default = default$lambda_star,
    own = list(deviance = own$lasso_fit$cvm, star = own$lambda_star, g = g(own$lambda_star)),
    given = list(deviance = given$lasso_fit$cvm, star = given$lambda_star, g = g(given$lambda_star)))
}
v <- function(p) as.character(packageVersion(p))
out$versions <- list(R = R.version.string, hal9001 = v("hal9001"), glmnet = v("glmnet"))
write_json(out, file.path(here, "hal_fold_paths_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote hal_fold_paths_R.json\n")
