# Reference values for tests/reference_parity/test_lasso_select_R_parity.py
# (sp.lasso_select against glmnet, cv.glmnet and gamlr).
#
# Run from this folder, with gamlr in a private library:
#   R_LIBS=~/.statspai-rlib-pc-iv2 Rscript _generate_lasso_select_R.R
# Reads shrinkage.csv (tall design), lasso_select_wide.csv and
# lasso_select_folds.csv; writes lasso_select_R.json at 17 significant
# digits. glmnet and gamlr are GPL and are run as black boxes.
suppressPackageStartupMessages({
  library(glmnet)
  library(gamlr)
  library(jsonlite)
})
THRESH <- 1e-20  # glmnet's default (1e-7) is far from converged
folds <- read.csv("lasso_select_folds.csv")

one <- function(file, xs, design) {
  d <- read.csv(file)
  X <- as.matrix(d[xs])
  y <- d$y
  n <- nrow(d)
  fold <- folds$fold[folds$design == design]
  # the documented grid: lambda_max = max |x_j' y| / n on standardised x
  # (divisor n), 100 values log-spaced down to lambda_max / 1000
  Xs <- scale(X, scale = apply(X, 2, function(v) sqrt(mean((v - mean(v))^2))))
  lmax <- max(abs(crossprod(Xs, y - mean(y)))) / n
  lam <- exp(seq(log(lmax), log(1e-3 * lmax), length.out = 100))
  # glmnet's own sequence under the same two settings (it may stop early)
  own <- glmnet(X, y, nlambda = 100, lambda.min.ratio = 1e-3)$lambda
  g <- glmnet(X, y, lambda = lam, standardize = TRUE, thresh = THRESH,
              maxit = 1e8)
  cf <- as.matrix(coef(g))
  cv <- cv.glmnet(X, y, lambda = lam, foldid = fold, standardize = TRUE,
                  thresh = THRESH, maxit = 1e8, grouped = TRUE)
  rss <- deviance(g)
  k <- g$df  # non-zero coefficients, intercept not counted
  bic <- n * log(rss / n) + log(n) * k
  aic <- n * log(rss / n) + 2 * k
  # gamma lasso with gamma = 0 is the lasso path; its AICc counts the
  # intercept in the degrees of freedom
  # gamlr's tol is relative to the null deviance too: at 1e-13 its deviance
  # on the wide design is still 1e-4 from glmnet's, at 1e-18 it is 3e-7
  ga <- gamlr(X, y, gamma = 0, nlambda = 100, lambda.min.ratio = 1e-3,
              standardize = TRUE, tol = 1e-18, maxit = 1e8)
  aicc <- as.numeric(AICc(ga))
  pick <- function(i) list(index = i, lambda = lam[i],
                           intercept = unname(cf[1, i]),
                           coef = as.numeric(cf[-1, i]))
  list(
    n = n, p = ncol(X), lambda = lam, glmnet_own_lambda = as.numeric(own),
    gamlr_lambda = as.numeric(ga$lambda),
    df = as.integer(k), rss = as.numeric(rss),
    path_rows = c(1, 10, 25, 40, 55, 70, 85, 100),
    path = lapply(c(1, 10, 25, 40, 55, 70, 85, 100), pick),
    cvm = as.numeric(cv$cvm),
    cv = pick(which(lam == cv$lambda.min)),
    bic = pick(which.min(bic)),
    aic = pick(which.min(aic)),
    # which.min skips the NaN / Inf entries gamlr reports where no degree
    # of freedom is left
    aicc = pick(which.min(aicc)),
    aicc_values = aicc,
    gamlr_aicc_coef = as.numeric(coef(ga, select = which.min(aicc)))
  )
}

out <- list(
  versions = list(R = R.version.string,
                  glmnet = as.character(packageVersion("glmnet")),
                  gamlr = as.character(packageVersion("gamlr"))),
  thresh = THRESH,
  tall = one("shrinkage.csv", paste0("x", 1:8), "tall"),
  wide = one("lasso_select_wide.csv", paste0("w", 1:60), "wide")
)
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "null"),
      "lasso_select_R.json")
