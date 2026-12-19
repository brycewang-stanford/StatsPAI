# Reference values for
# tests/reference_parity/test_conformal_regression_r_parity.py
#
# Jackknife+ and CV+ (Barber, Candes, Ramdas and Tibshirani 2021) from
# predictset (CRAN, MIT), and the full conformal interval (Lei et al. 2018)
# from conformalInference (Tibshirani et al.; GPL-2, GitHub ryantibs/conformal),
# both run as black boxes with least squares as the learner. The data are the
# 101 train + calibration rows and the 16 test rows of the "wcp" block of
# conformal_cfcausal_data.csv (the file of the cfcausal comparison, read as
# the same bytes).
#
# * jackknife+: predictset::conformal_jackknife(plus = TRUE) at the test
#   points for three levels, and "in sample" for the first six rows (each
#   predicted from the other 100, the reading of newdata = None).
# * CV+ with one row per fold: predictset::conformal_cv(n_folds = n). With
#   fewer folds the two sides draw different folds, so only this case is a
#   same-input comparison.
# * full conformal: conformalInference::conformal.pred searches a grid of
#   trial outcomes (999 points here, on [-f max|y|, f max|y|]); StatsPAI
#   solves for the end points exactly. The grid step is written to the
#   fixture: the two can differ by up to one step.
#
# Install into a private library outside the repository:
#   R_LIBS=~/.statspai-rlib-pc-mlcausal2 Rscript -e 'install.packages("predictset")'
# Run from the repository root:
#   R_LIBS=~/.statspai-rlib-pc-mlcausal2 Rscript \
#     tests/reference_parity/_fixtures/_generate_conformal_regression_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(predictset)
  library(conformalInference)
  library(jsonlite)
})

d <- read.csv(file.path(fx, "conformal_cfcausal_data.csv"))
w <- d[d$block == "wcp", ]
tr <- w[w$role != "test", ]
te <- w[w$role == "test", ]
X <- as.matrix(tr[, c("x1", "x2")])
Y <- tr$y
X0 <- as.matrix(te[, c("x1", "x2")])
n <- nrow(X)

ols <- make_model(
  train_fun = function(x, y) lm(y ~ ., data = data.frame(y = y, x)),
  predict_fun = function(object, x_new) {
    unname(predict(object, newdata = data.frame(x_new)))
  },
  type = "regression"
)
band <- function(o) list(point = o$pred, lower = o$lower, upper = o$upper)

jack <- list()
for (a in c(0.05, 0.1, 0.2)) {
  jack[[sprintf("%.2f", a)]] <- band(
    conformal_jackknife(X, Y, ols, x_new = X0, alpha = a, plus = TRUE)
  )
}

rows <- 1:6
insample <- lapply(rows, function(i) {
  band(conformal_jackknife(X[-i, , drop = FALSE], Y[-i], ols,
                           x_new = X[i, , drop = FALSE], alpha = 0.1,
                           plus = TRUE))
})
insample <- list(
  rows = rows,
  point = sapply(insample, `[[`, "point"),
  lower = sapply(insample, `[[`, "lower"),
  upper = sapply(insample, `[[`, "upper")
)

cv_loo <- band(conformal_cv(X, Y, ols, x_new = X0, alpha = 0.1, n_folds = n,
                            seed = 1))

grid_pts <- 999
grid_factor <- 1.25
funs <- lm.funs()
full <- list()
for (a in c(0.1, 0.2)) {
  f <- conformal.pred(X, Y, X0, alpha = a, train.fun = funs$train.fun,
                      predict.fun = funs$predict.fun,
                      num.grid.pts = grid_pts, grid.factor = grid_factor,
                      verbose = FALSE)
  full[[sprintf("%.2f", a)]] <- list(point = drop(f$pred), lower = drop(f$lo),
                                     upper = drop(f$up))
}

out <- list(
  versions = list(
    R = R.version.string,
    predictset = as.character(packageVersion("predictset")),
    conformalInference = as.character(packageVersion("conformalInference"))
  ),
  n = n, n_test = nrow(X0),
  jackknife_plus = jack,
  jackknife_plus_in_sample = insample,
  cv_plus_one_row_per_fold = cv_loo,
  full = full,
  full_grid_step = 2 * grid_factor * max(abs(Y)) / (grid_pts - 1)
)
write(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = FALSE),
      file.path(fx, "conformal_regression_R.json"))
cat("wrote conformal_regression_R.json; grid step", out$full_grid_step, "\n")
