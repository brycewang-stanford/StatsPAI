# Options of the penalised models and of the subset search
# (test_opt27_selection_R_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_selection.R
# * R glmnet run to convergence (thresh 1e-22), with an offset and a path that
#   ends at 5% of the first penalty. With gamma = 0 the gamma lasso is this
#   lasso.
# * Cross-validation of the gamma lasso (composed): a glmnet fit per fold on
#   the penalties of the full sample, the mean deviance of the left-out rows
#   from predict(), averaged over folds with sd / sqrt(K - 1), the standard
#   error that cv.gamlr documents.
# * The path with gamma = 2 and an offset (composed): the gamma lasso is a lasso
#   whose penalty on x_j is divided by 1 + gamma |b_j|, b_j the coefficient at
#   the penalty before, so every step is a glmnet fit with those
#   penalty.factor (which glmnet rescales to add up to the number of columns).
#   Cross-validated by folds as above.
# * glmnet::cv.glmnet with lambda.min.ratio and given folds.
# * leaps::regsubsets(nvmax = 2) and the criteria from lm().
suppressMessages({library(glmnet); library(leaps); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
glmnet.control(fdev = 0, devmax = 1)
d <- read.csv(file.path(fx, "penalised_R_data.csv"))
X <- as.matrix(d[paste0("x", 1:10)])
n <- nrow(X)
off <- log(1 + (seq_len(n) %% 5)) / 2 + d$x3 / 4
y <- list(gaussian = d$yg, binomial = d$yb, poisson = d$yp)
fit <- function(y, family, rows = seq_len(n), ...)
  glmnet(X[rows, ], y[rows], family = family, offset = off[rows],
         thresh = 1e-22, maxit = 1e7, ...)
at <- function(f, j) list(lambda = f$lambda[j], intercept = f$a0[[j]],
                          beta = as.numeric(f$beta[, j]))
aicc <- function(f, family) {
  dev <- deviance(f); k <- f$df + 1
  (if (family == "gaussian") n * log(dev / n) else dev) + 2 * k * n / (n - k - 1)
}
dev_ <- function(y, mu, family) switch(family,
  gaussian = (y - mu)^2,
  binomial = -2 * (y * log(mu) + (1 - y) * log(1 - mu)),
  poisson = 2 * (y * log(pmax(y, 1) / mu) - (y - mu)))
out <- list()
for (fam in names(y)) {
  f <- fit(y[[fam]], fam, nlambda = 30, lambda.min.ratio = 0.05)
  err <- sapply(sort(unique(d$fold)), function(k) {
    tr <- which(d$fold != k); te <- which(d$fold == k)
    g <- fit(y[[fam]], fam, tr, lambda = f$lambda)
    mu <- predict(g, X[te, ], newoffset = off[te], type = "response")
    colMeans(dev_(y[[fam]][te], mu, fam))
  })
  cvm <- rowMeans(err); cvsd <- apply(err, 1, sd) / sqrt(ncol(err) - 1)
  i <- which.min(cvm); se <- which(cvm <= cvm[i] + cvsd[i])[1]
  out$offset[[fam]] <- list(last = min(f$lambda), n_lambda = length(f$lambda),
    aicc = at(f, which.min(aicc(f, fam))), cvm = cvm, cvsd = cvsd,
    min = at(f, i), se1 = at(f, se))
}
gpath <- function(y, family, rows, lambda, gamma) {
  s <- apply(X[rows, ], 2, function(v) sqrt(mean((v - mean(v))^2)))
  Z <- sweep(X, 2, s, "/")
  b <- rep(0, ncol(X))
  t(sapply(lambda, function(l) {
    w <- 1 / (1 + gamma * abs(b))
    f <- glmnet(Z[rows, ], y[rows], family = family, offset = off[rows],
                standardize = FALSE, penalty.factor = w, thresh = 1e-22,
                lambda = l * mean(w) * c(4, 2, 1), maxit = 1e7)
    b <<- as.numeric(f$beta[, 3]) / s
    c(f$a0[[3]], b)
  }))
}
for (fam in names(y)) {
  lambda <- fit(y[[fam]], fam, nlambda = 30, lambda.min.ratio = 0.05)$lambda
  full <- gpath(y[[fam]], fam, seq_len(n), lambda, 2)
  link <- switch(fam, gaussian = identity, binomial = plogis, poisson = exp)
  err <- sapply(sort(unique(d$fold)), function(k) {
    te <- which(d$fold == k)
    B <- gpath(y[[fam]], fam, which(d$fold != k), lambda, 2)
    apply(B, 1, function(b)
      mean(dev_(y[[fam]][te], link(off[te] + b[1] + X[te, ] %*% b[-1]), fam)))
  })
  cvm <- rowMeans(err); cvsd <- apply(err, 1, sd) / sqrt(ncol(err) - 1)
  i <- which.min(cvm); se <- which(cvm <= cvm[i] + cvsd[i])[1]
  pick <- function(j) list(lambda = lambda[j], intercept = full[j, 1],
                           beta = full[j, -1])
  out$gamma2[[fam]] <- list(cvm = cvm, cvsd = cvsd, min = pick(i), se1 = pick(se))
}
for (j in 1:6) {
  f <- fit(d[[paste0("c", j)]], "poisson", nlambda = 30, lambda.min.ratio = 0.05)
  out$dmr[[j]] <- c(list(last = min(f$lambda)),
                    at(f, which.min(aicc(f, "poisson"))))
}
glmnet.control(factory = TRUE)
for (fam in c("gaussian", "binomial")) {
  cv <- cv.glmnet(X, y[[fam]], family = fam, foldid = d$fold, nlambda = 40,
                  lambda.min.ratio = 0.05, thresh = 1e-22, maxit = 1e7)
  f <- cv$glmnet.fit
  out$cv[[fam]] <- list(last = min(f$lambda), n_lambda = length(f$lambda),
    cvm = cv$cvm, cvsd = cv$cvsd, min = at(f, which(f$lambda == cv$lambda.min)),
    se1 = at(f, which(f$lambda == cv$lambda.1se)))
}
full <- d[c("yg", paste0("x", 1:10))]
s <- summary(regsubsets(yg ~ ., full, nvmax = 2, method = "exhaustive"))
big <- summary(lm(yg ~ ., full))$sigma^2
sizes <- lapply(1:2, function(k) names(which(s$which[k, -1])))
m <- lapply(sizes, function(v) lm(reformulate(v, "yg"), full))
out$subsets <- list(which = sizes, rss = s$rss, cp = s$cp, adjr2 = s$adjr2,
  dbic = diff(s$bic), daic = diff(sapply(m, AIC)),
  coef = as.list(coef(m[[2]])), full_bic_size = which.min(summary(
    regsubsets(yg ~ ., full, nvmax = 10))$bic))
write_json(out, file.path(fx, "opt27_selection_R.json"), digits = I(17),
           auto_unbox = TRUE)
