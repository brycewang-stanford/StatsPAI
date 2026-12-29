#!/usr/bin/env Rscript
# hal9001::fit_hal with its cross-validated penalty, main terms and zero-order
# splines, on the folds of hal_propensity_data.csv.
#
#   R_LIBS=~/.cache/statspai-refs/Rlib Rscript \
#       tests/reference_parity/_fixtures/_generate_hal_propensity_R.R
#
# "every": a knot at every observed value. "capped": the knots that
# sp.HALClassifier(max_anchors_per_col = 12) takes, handed to hal9001 as its
# basis list (its own num_knots picks other ones, see knots_*).
# The path and the penalty chosen are those of a call that sets nothing but the
# folds. cv.glmnet then interpolates the coefficients of a fold between that
# fold's own penalties, so the held-out deviances come from a second call that
# is given the first 45 penalties of the path. On these data both choose the same
# one, which the script checks; _generate_hal_fold_paths_R.R has data where they
# do not.
# With a knot at every value, steps next to each other are the same column in a
# training fold and glmnet divides the coefficient among them as its search goes.
# "reversed" is the second call on the same columns in the opposite order.
suppressMessages({library(hal9001); library(tmle); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "hal_propensity_data.csv")); d <- d[complete.cases(d), ]
COV <- c("x1", "x2", "x3", "x4"); W <- as.matrix(d[, COV]); A <- d$d; n <- nrow(d)
FREE <- c(-Inf, Inf)
all_steps <- function(X) enumerate_basis(X, max_degree = 1, smoothness_orders = rep(0, ncol(X)), num_knots = NULL)
hal <- function(X, y, family, basis, lambda = NULL, ...) fit_hal(X, y, family = family, lambda = lambda,
  basis_list = basis, max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9,
  fit_control = list(prediction_bounds = FREE, maxit = 1e7, ...))

# 1(x <= q) at an interpolated quantile q is 1 - 1(x >= v), v the next value
capped <- function(K) Filter(function(b) {
  x <- W[, b$cols]; if (length(unique(x)) <= K) return(TRUE)
  q <- quantile(x, seq(0, 1, length.out = K + 1)[2:K], type = 7, names = FALSE)
  b$cutoffs %in% sapply(q, function(v) min(x[x > v]))
}, all_steps(W))
out <- list(n = n)
for (kind in c("every", "capped")) {
  basis <- if (kind == "every") all_steps(W) else capped(12)
  for (fold in c("given", "drawn")) {
    f <- d[[fold]] + 1
    first <- hal(W, A, "binomial", basis, cv_select = TRUE, use_min = TRUE, lambda.min.ratio = 1e-4,
                 foldid = f, thresh = 1e-10)
    path <- first$lasso_fit$lambda
    second <- hal(W, A, "binomial", basis, path[1:45], cv_select = TRUE, use_min = TRUE, foldid = f, thresh = 1e-14)
    star <- first$lambda_star; stopifnot(star == second$lambda_star)
    last <- hal(W, A, "binomial", basis, star, cv_select = FALSE, thresh = 1e-15)
    turned <- hal(W, A, "binomial", rev(basis), path[1:45], cv_select = TRUE, use_min = TRUE, foldid = f, thresh = 1e-14)
    out[[paste(kind, fold, sep = "_")]] <- list(basis = length(basis), lambda = path, lambda_star = star,
      deviance = second$lasso_fit$cvm, reversed = turned$lasso_fit$cvm, g = as.vector(predict(last, new_data = W)))
  }
}
# ---- sp.hal_tmle: both penalties searched
lo <- min(d$y); span <- max(d$y) - lo; ys <- (d$y - lo) / span; X <- cbind(d = A, W)
basis <- all_steps(X)
B <- as.matrix(make_design_matrix(X, basis)); top <- max(abs(crossprod(B, ys - mean(ys)))) / n
grid <- top * 1e-3^((0:19) / 19)                  # the penalties of sp.HALRegressor
block <- rep(1:5, each = n / 5)                   # and its folds
cv <- hal(X, ys, "gaussian", basis, grid, cv_select = TRUE, use_min = TRUE, foldid = block, thresh = 1e-12)
q <- hal(X, ys, "gaussian", basis, cv$lambda_star, cv_select = FALSE, thresh = 1e-15)
Q <- cbind(as.vector(predict(q, new_data = cbind(d = 0, W))), as.vector(predict(q, new_data = cbind(d = 1, W))))
t <- tmle(d$y, A, W, Q = Q * span + lo, g1W = out$every_drawn$g, gbound = c(.025, .975), family = "gaussian")
est <- function(e) list(psi = e$psi, se = sqrt(e$var.psi), ci = e$CI)
out$outcome <- list(lambda_star = cv$lambda_star, Q0 = Q[, 1], Q1 = Q[, 2])
out$EY1 <- est(t$estimates$EY1); out$EY0 <- est(t$estimates$EY0)
# ---- where num_knots puts its knots, on the integers 1..n
for (m in c(20, 23)) out[[paste0("knots_", m)]] <- sort(sapply(enumerate_basis(cbind(as.numeric(1:m)),
  max_degree = 1, smoothness_orders = 0, num_knots = 5), function(b) b$cutoffs))
v <- function(p) as.character(packageVersion(p))
out$versions <- list(R = R.version.string, hal9001 = v("hal9001"), glmnet = v("glmnet"), tmle = v("tmle"))
write_json(out, file.path(here, "hal_propensity_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote hal_propensity_R.json\n")
