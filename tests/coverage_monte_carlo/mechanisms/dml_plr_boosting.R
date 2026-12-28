# R side of dml_plr_boosting.py: DoubleML with boosted trees on each draw.
#
#   Rscript dml_plr_boosting.R DIR LO HI N
#
# xgboost set to scikit-learn's GradientBoostingRegressor defaults: 100 trees
# of depth 3, step 0.1, exact splits, no penalty on leaves or splits. The two
# grow the same trees up to ties (a split that isolates the same rows through
# either covariate): scikit-learn breaks them by its random_state, xgboost by
# column order. Columns: seed + 1, then estimate, SE, interval on the folds of
# sp.dml, then the same on DoubleML's own folds.
suppressPackageStartupMessages({
  library(DoubleML); library(mlr3); library(mlr3learners); library(data.table)
})
lgr::get_logger("mlr3")$set_threshold("warn")
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; lo <- as.integer(a[2]); hi <- as.integer(a[3]); n <- as.integer(a[4])
Z <- array(readBin(file.path(dir, "draws.bin"), "double", 500 * 5 * n), c(500, 5, n))
boost <- function() lrn("regr.xgboost", nrounds = 100, eta = 0.1, max_depth = 3,
  lambda = 0, alpha = 0, gamma = 0, min_child_weight = 1, tree_method = "exact",
  booster = "gbtree", nthread = 1)
out <- NULL
for (s in lo:hi) {
  M <- Z[, , s]
  data <- DoubleMLData$new(data.table(x1 = M[, 1], x2 = M[, 2], d = M[, 3], y = M[, 4]),
    y_col = "y", d_cols = "d", x_cols = c("x1", "x2"))
  fit <- function(own) {
    set.seed(s)
    m <- DoubleMLPLR$new(data, ml_l = boost(), ml_m = boost(), n_folds = 5,
      draw_sample_splitting = own)
    if (!own) m$set_sample_splitting(list(list(
      train_ids = lapply(1:5, function(k) which(M[, 5] != k)),
      test_ids = lapply(1:5, function(k) which(M[, 5] == k)))))
    m$fit(); ci <- m$confint(); c(m$coef, m$se, ci[1], ci[2])
  }
  out <- rbind(out, c(s, fit(FALSE), fit(TRUE)))
}
writeBin(as.double(out), file.path(dir, sprintf("r_%d_%d.bin", lo, hi)))
