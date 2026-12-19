# Reference values for tests/reference_parity/test_pls_cv_error_R_parity.py
# (sp.pls against pls::plsr, sp.cv_error against boot::cv.glm).
#
# Run from this folder, with the pls package in a private library:
#   R_LIBS=~/.statspai-rlib-pc-iv2 Rscript _generate_pls_cv_error_R.R
# Reads pls_plsr.csv and cv_error_cvglm.csv (written by
# _generate_pls_cv_error_data.py); writes pls_cv_error_R.json at 17
# significant digits. Both packages are run as black boxes.
suppressPackageStartupMessages({
  library(pls)
  library(boot)
  library(jsonlite)
})

out <- list(versions = list(
  R = R.version.string,
  pls = as.character(packageVersion("pls")),
  boot = as.character(packageVersion("boot"))
))

# ---------------------------------------------------------------- plsr
d <- read.csv("pls_plsr.csv")
n <- nrow(d)
xs <- c("a", "b", "c", "d", "e")
mat <- function(m) {
  m <- unclass(m)
  lapply(seq_len(ncol(m)), function(j) as.numeric(m[, j]))
}

pls_case <- function(ncomp, scale, method, ...) {
  fit <- plsr(y ~ a + b + c + d + e, ncomp = ncomp, data = d, scale = scale,
              method = method, ...)
  cf <- coef(fit, ncomp = 1:ncomp, intercept = TRUE)
  res <- list(
    ncomp = ncomp, scale = scale, method = method,
    # coefficients of the (scaled, if scale = TRUE) predictors, one vector
    # per number of components; the intercept is on the outcome's scale
    coef = lapply(1:ncomp, function(a) as.numeric(cf[-1, 1, a])),
    intercept = as.numeric(cf[1, 1, ]),
    sd_x = as.numeric(sapply(d[xs], sd)),
    explvar = as.numeric(explvar(fit)) / 100,
    r2_train = as.numeric(R2(fit, estimate = "train", intercept = FALSE)$val),
    fitted = lapply(1:ncomp, function(a) as.numeric(fit$fitted.values[, 1, a]))
  )
  # SIMPLS normalises its scores and has no loading weights, so its
  # components are compared through the fit only.
  if (method != "simpls") {
    res$loading_weights <- mat(fit$loading.weights)
    res$loadings <- mat(fit$loadings)
    res$yloadings <- as.numeric(fit$Yloadings)
    res$scores <- mat(fit$scores)
  }
  if (!is.null(fit$validation)) {
    rm <- RMSEP(fit, estimate = "CV")
    # element 1 is the intercept-only model, then 1..ncomp components
    res$rmsep_cv <- as.numeric(rm$val)
  }
  res
}

folds <- split(seq_len(n), d$fold)
out$pls <- list(
  scaled_given_folds = pls_case(4, TRUE, "kernelpls", validation = "CV",
                                segments = folds),
  scaled_nipals = pls_case(4, TRUE, "oscorespls"),
  scaled_simpls = pls_case(3, TRUE, "simpls"),
  unscaled_consecutive = pls_case(3, FALSE, "kernelpls", validation = "CV",
                                  segments = 6, segment.type = "consecutive"),
  scaled_loo = pls_case(5, TRUE, "kernelpls", validation = "LOO"),
  unscaled_loo = pls_case(2, FALSE, "kernelpls", validation = "LOO")
)
# with five components and five predictors the fit is least squares
ols <- lm(y ~ a + b + c + d + e, data = d)
out$pls$ols_coef <- as.numeric(coef(ols))
# out-of-sample prediction: fit on the first 40 rows, predict the rest
fit40 <- plsr(y ~ a + b + c + d + e, ncomp = 3, data = d[1:40, ], scale = TRUE)
out$pls$predict_41_60 <- lapply(1:3, function(a) {
  as.numeric(predict(fit40, newdata = d[41:n, ], ncomp = a))
})

# ---------------------------------------------------------------- cv.glm
v <- read.csv("cv_error_cvglm.csv", stringsAsFactors = TRUE)
m <- nrow(v)
cv_case <- function(formula, K = NULL, seed = NULL) {
  fit <- glm(formula, data = v)
  if (is.null(K)) {
    return(list(delta = as.numeric(cv.glm(v, fit)$delta)))
  }
  # cv.glm draws its folds from the generator; the assignment it uses after
  # set.seed(seed) is reproduced by the documented expression below, and the
  # test passes these folds to sp.cv_error(foldid=).
  set.seed(seed)
  delta <- as.numeric(cv.glm(v, fit, K = K)$delta)
  set.seed(seed)
  fold <- sample(rep(1:K, ceiling(m / K)), m)
  list(delta = delta, K = K, seed = seed, fold = as.integer(fold))
}
out$cv_error <- list(
  n = m,
  loo_linear = cv_case(y ~ x),
  loo_poly2_factor = cv_case(y ~ poly(x, 2) + g),
  loo_raw_poly3 = cv_case(y ~ x + I(x^2) + I(x^3)),
  loo_interaction = cv_case(y ~ x * g),
  k5_poly2_factor = cv_case(y ~ poly(x, 2) + g, K = 5, seed = 7),
  k10_linear = cv_case(y ~ x, K = 10, seed = 11),
  k4_factor = cv_case(y ~ x + g, K = 4, seed = 3)
)

write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
      "pls_cv_error_R.json")
