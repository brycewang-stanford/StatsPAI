# Penalised models: option values (test_option_values_selection_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_selection_R.R
# R glmnet as a black box, run to convergence on the whole path (fdev = 0).
# With gamma = 0 the gamma lasso is this lasso; its penalty factors are used as
# given while glmnet rescales them to sum to the number of predictors, so the
# penalties are divided by the mean factor.
suppressMessages({library(glmnet); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
glmnet.control(fdev = 0, devmax = 1)
d <- read.csv(file.path(fx, "penalised_R_data.csv"))
X <- as.matrix(d[paste0("x", 1:10)])
n <- nrow(X)
counts <- as.matrix(d[paste0("c", 1:6)])
out <- list()

criteria <- function(f, family) {
  dev <- deviance(f)
  k <- f$df + 1
  fit <- if (family == "gaussian") n * log(dev / n) else dev
  list(aic = fit + 2 * k, bic = fit + log(n) * k,
       aicc = fit + 2 * k * n / (n - k - 1))
}
picks <- function(y, family, nlambda = 100, ratio = 0.01, pf = rep(1, 10), ...) {
  f <- glmnet(X, y, family = family, nlambda = nlambda, lambda.min.ratio = ratio,
              penalty.factor = pf, thresh = 1e-22, maxit = 1e7, ...)
  crit <- criteria(f, family)
  res <- list(n_lambda = length(f$lambda), lambda_max = f$lambda[1] / mean(pf))
  for (rule in names(crit)) {
    j <- which.min(crit[[rule]])
    res[[rule]] <- list(lambda = f$lambda[j] / mean(pf), intercept = f$a0[[j]],
                        beta = as.numeric(f$beta[, j]), df = f$df[j])
  }
  res
}
y <- list(gaussian = d$yg, binomial = d$yb, poisson = d$yp)
free <- c(1, 0, 1, 1, 1, 1, 0, 1, 1, 1)
pf <- c(1, 2, 0.5, 1, 1, 3, 1, 0.2, 1, 1)
for (fam in names(y)) {
  out[[fam]] <- list(
    plain = picks(y[[fam]], fam),
    short = picks(y[[fam]], fam, nlambda = 23),
    raw = picks(y[[fam]], fam, standardize = FALSE),
    free = picks(y[[fam]], fam, pf = free),
    factor = picks(y[[fam]], fam, pf = pf))
  lam <- c(0.3, 0.1, 0.03)
  f <- glmnet(X, y[[fam]], family = fam, lambda = lam, thresh = 1e-22, maxit = 1e7)
  out[[fam]]$given <- lapply(seq_along(lam), function(j)
    list(intercept = f$a0[[j]], beta = as.numeric(f$beta[, j])))
}
total <- log(rowSums(counts))
for (j in 1:6) {
  out$dmr[[j]] <- list(
    plain = picks(counts[, j], "poisson", offset = total),
    short = picks(counts[, j], "poisson", nlambda = 23, offset = total),
    raw = picks(counts[, j], "poisson", standardize = FALSE, offset = total),
    free = picks(counts[, j], "poisson", pf = free, offset = total))
}
# glmnet's own path length and floor
glmnet.control(factory = TRUE)
for (fam in c("gaussian", "binomial")) for (k in c(100, 23)) {
  f <- glmnet(X, y[[fam]], family = fam, nlambda = k, thresh = 1e-22, maxit = 1e7)
  crit <- criteria(f, fam)
  out$own[[sprintf("%s_%d", fam, k)]] <- c(
    list(n_lambda = length(f$lambda), last = min(f$lambda)),
    lapply(crit, function(v) {
      j <- which.min(v)
      list(lambda = f$lambda[j], intercept = f$a0[[j]], beta = as.numeric(f$beta[, j]))
    }))
}
write_json(out, file.path(fx, "option_values_selection_R.json"),
           digits = I(17), auto_unbox = TRUE)
