# Reference values for tests/reference_parity/test_shrinkage_R_parity.py
# (sp.shrinkage against glmnet, pls::pcr and lm).
#
# Run from this folder, with pls in a private library:
#   R_LIBS=~/.statspai-rlib-pc-iv2 Rscript _generate_shrinkage_R.R
# Reads shrinkage.csv; writes shrinkage_R.json at 17 significant digits.
# glmnet and pls are run as black boxes.
#
# Mapping of the penalty. sp.shrinkage minimises
#   SSR + penalty * sum(|b|)   (lasso)      SSR + penalty * sum(b^2)  (ridge)
# on predictors scaled by the divisor-(n - 1) standard deviation. glmnet
# minimises RSS / (2n) + lambda * penalty on predictors scaled by the
# divisor-n standard deviation and, for the ridge, on an outcome scaled to
# unit (divisor-n) variance. Hence, with n the rows of the fit:
#   lasso  lambda = penalty / (2 n sqrt((n - 1) / n))
#   ridge  lambda = penalty * sd_n(y) / (n - 1)
# In cross-validation sp.shrinkage holds its penalty fixed across folds, so
# the glmnet lambda of a training fold uses that fold's n (and sd of y).
suppressPackageStartupMessages({
  library(glmnet)
  library(pls)
  library(jsonlite)
})
d <- read.csv("shrinkage.csv")
xs <- paste0("x", 1:8)
X <- as.matrix(d[xs])
y <- d$y
n <- nrow(d)
sdn <- function(v) sqrt(mean((v - mean(v))^2))
lam_lasso <- function(pen, m) pen / (2 * m * sqrt((m - 1) / m))
lam_ridge <- function(pen, yy) pen * sdn(yy) / (length(yy) - 1)
# glmnet stops on a change relative to the null deviance. At its default
# (1e-7) the ridge coefficients are 1e-3 from the closed form, at 1e-15 they
# are 1e-7 away and at 1e-20 they are 3e-10 away, so 1e-20 it is.
THRESH <- 1e-20

fit_glmnet <- function(Xtr, ytr, alpha, pen) {
  lam <- if (alpha == 1) lam_lasso(pen, length(ytr)) else lam_ridge(pen, ytr)
  # glmnet wants a decreasing sequence
  o <- order(lam, decreasing = TRUE)
  f <- glmnet(Xtr, ytr, alpha = alpha, lambda = lam[o], standardize = TRUE,
              thresh = THRESH, maxit = 1e7)
  cf <- as.matrix(coef(f))[, order(o), drop = FALSE]  # back to the order of pen
  list(coef = cf, lambda = lam)
}

path_case <- function(alpha, pen) {
  f <- fit_glmnet(X, y, alpha, pen)
  # pooled out-of-fold squared error, glmnet refitted on every training fold
  sse <- numeric(length(pen))
  for (k in sort(unique(d$fold))) {
    te <- d$fold == k
    g <- fit_glmnet(X[!te, ], y[!te], alpha, pen)
    pred <- cbind(1, X[te, ]) %*% g$coef
    sse <- sse + colSums((y[te] - pred)^2)
  }
  list(penalty = pen, lambda_full = f$lambda,
       intercept = as.numeric(f$coef[1, ]),
       coef = lapply(seq_along(pen), function(j) as.numeric(f$coef[-1, j])),
       cv_mspe = sse / n)
}

out <- list(versions = list(
  R = R.version.string,
  glmnet = as.character(packageVersion("glmnet")),
  pls = as.character(packageVersion("pls"))
), n = n, thresh = THRESH)

pens_lasso <- c(1, 5, 15, 40, 90, 200, 400)
pens_ridge <- c(0.5, 3, 12, 50, 200, 1000)
out$lasso <- path_case(1, pens_lasso)
out$ridge <- path_case(0, pens_ridge)

# With equal fold sizes the lasso mapping is the same in every fold, so
# cv.glmnet itself gives the cross-validated curve on the mapped lambdas.
ntr <- n - n / 6
cv <- cv.glmnet(X, y, alpha = 1, lambda = lam_lasso(pens_lasso, ntr),
                foldid = d$fold, standardize = TRUE, thresh = THRESH,
                maxit = 1e7, grouped = TRUE)
o <- order(cv$lambda)  # cv.glmnet reports in decreasing lambda
out$lasso$cv_glmnet_cvm <- as.numeric(cv$cvm[o])
out$lasso$cv_glmnet_lambda_min_index <- which(sort(cv$lambda) == cv$lambda.min)

# principal components regression, scaled within every segment
folds <- split(seq_len(n), d$fold)
p <- pcr(y ~ ., data = d[c("y", xs)], ncomp = 8, scale = TRUE,
         validation = "CV", segments = folds)
cf <- coef(p, ncomp = 1:8, intercept = TRUE)
out$pcr <- list(
  coef_scaled = lapply(1:8, function(a) as.numeric(cf[-1, 1, a])),
  intercept = as.numeric(cf[1, 1, ]),
  sd_x = as.numeric(apply(X, 2, sd)),
  cv_mspe = as.numeric(MSEP(p, estimate = "CV", intercept = FALSE)$val),
  fitted = lapply(1:8, function(a) as.numeric(p$fitted.values[, 1, a]))
)

ols <- lm(y ~ ., data = d[c("y", xs)])
out$ols <- list(coef = as.numeric(coef(ols)),
                rmse_in = sqrt(mean(residuals(ols)^2)))

write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "shrinkage_R.json")
