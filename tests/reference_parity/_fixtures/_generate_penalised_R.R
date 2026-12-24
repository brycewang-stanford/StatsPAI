# R reference values for sp.gamma_lasso, sp.dmr, sp.glmnet(multinomial, sparse).
# Run in this folder: Rscript _generate_penalised_R.R
# Writes penalised_R_data.csv and penalised_R.json (versions inside).
suppressMessages({library(gamlr); library(glmnet); library(distrom); library(textir)
library(Matrix); library(jsonlite)})
set.seed(20261214)
n <- 160; p <- 10
L <- chol(0.5^abs(outer(1:p, 1:p, "-")))
x <- matrix(rnorm(n * p), n) %*% L %*% diag(exp(rnorm(p, 0, .5)))
x[, 9] <- rbinom(n, 1, .2); x[, 10] <- rbinom(n, 1, .1) * rpois(n, 3)
colnames(x) <- paste0("x", 1:p)
eta <- .8 * x[, 1] / sd(x[, 1]) - .5 * x[, 3] / sd(x[, 3]) + .4 * x[, 9]
E4 <- cbind(eta, -eta / 2 + .5 * x[, 10], .4 * x[, 4] / sd(x[, 4]), 0)
draw <- function(K) {P <- exp(E4[, 1:K]); apply(P, 1, function(q) sample(K, 1, prob = q))}
Q <- exp(cbind(0, .5 * eta, -.5 * eta, .3 * x[, 9], -1, -2 + .4 * x[, 10]))
C <- t(sapply(1:n, function(i) rmultinom(1, 5 + rpois(1, 20), Q[i, ])))
colnames(C) <- paste0("c", 1:6)
d <- data.frame(yg = eta + rnorm(n), yb = rbinom(n, 1, plogis(eta)),
  yp = rpois(n, exp(.5 + eta / 2)), y3 = draw(3), y4 = draw(4),
  fold = sample(rep(1:5, length.out = n)), C, x)
d <- round(d, 5)
write.csv(d, "penalised_R_data.csv", row.names = FALSE)
d <- read.csv("penalised_R_data.csv")
x <- as.matrix(d[, paste0("x", 1:p)]); C <- as.matrix(d[, paste0("c", 1:6)])
pick <- c(1, 4, 9, 16, 25); out <- list()
# ---- gamlr
for (f in c("gaussian", "binomial", "poisson")) for (g in c(0, 2, 10)) {
  y <- d[[c(gaussian = "yg", binomial = "yb", poisson = "yp")[f]]]
  m <- gamlr(x, y, family = f, gamma = g, tol = 1e-16, nlambda = 25)
  cv <- cv.gamlr(x, y, family = f, gamma = g, tol = 1e-16, nlambda = 25, foldid = d$fold)
  out[[paste("gamlr", f, g, sep = "_")]] <- list(lambda = m$lambda, df = m$df,
    deviance = m$deviance, aicc = AICc(m), bic = BIC(m), a0 = m$alpha[pick],
    beta = as.matrix(m$beta)[, pick], coef = as.numeric(coef(m)),
    cvm = cv$cvm, cvs = cv$cvs, seg_min = cv$seg.min, seg_1se = cv$seg.1se)
}
# ---- distrom / textir
for (g in c(0, 1)) {
  m <- dmr(NULL, x, C, gamma = g, tol = 1e-16); B <- coef(m)
  out[[paste0("dmr_", g)]] <- list(coef = as.matrix(B),
    prob = as.matrix(predict(B, x[1:3, ], type = "response")),
    srproj = as.matrix(srproj(B, C[1:5, ])))
}
m <- dmr(NULL, x[, c(1, 9)], C, tol = 1e-16, bins = 5)
out$dmr_bins <- list(coef = as.matrix(coef(m)), nobs = attributes(m)$nobs)
m <- dmr(NULL, x[, 1:4], factor(d$y4), tol = 1e-16)
out$dmr_factor <- list(coef = as.matrix(coef(m)))
# ---- glmnet
# 1e-22 never ends: the changes are rounding by then
tight <- function(...) glmnet(..., thresh = 1e-18, maxit = 1e8)
for (K in 3:4) for (tm in c("ungrouped", "grouped")) for (al in c(1, .5)) {
  y <- d[[paste0("y", K)]]
  f <- tight(x, y, family = "multinomial", type.multinomial = tm, alpha = al)
  s <- c(5, 15, 30)
  r <- list(lambda = f$lambda, dev = f$dev.ratio, df = f$df, nulldev = f$nulldev,
    segments = s, a0 = t(f$a0[, s]),
    beta = lapply(f$beta, function(b) as.matrix(b)[, s]))
  if (K == 3) {
    cv <- cv.glmnet(x, y, family = "multinomial", type.multinomial = tm, alpha = al,
      foldid = d$fold, thresh = 1e-18, maxit = 1e8)
    r <- c(r, list(cvm = cv$cvm, cvsd = cv$cvsd, lambda_min = cv$lambda.min,
      lambda_1se = cv$lambda.1se))
  }
  out[[paste("multinomial", K, tm, al, sep = "_")]] <- r
}
S <- Matrix(x, sparse = TRUE)
for (f in c("gaussian", "binomial")) for (al in c(1, .5)) {
  y <- d[[c(gaussian = "yg", binomial = "yb")[f]]]
  m <- tight(S, y, family = f, alpha = al); s <- c(5, 15, 30)
  cv <- cv.glmnet(S, y, family = f, alpha = al, foldid = d$fold, thresh = 1e-18, maxit = 1e8)
  out[[paste("sparse", f, al, sep = "_")]] <- list(lambda = m$lambda, dev = m$dev.ratio,
    segments = s, a0 = m$a0[s], beta = as.matrix(m$beta)[, s], cvm = cv$cvm,
    lambda_min = cv$lambda.min, lambda_1se = cv$lambda.1se)
}
v <- function(q) as.character(packageVersion(q))
out$versions <- list(R = R.version.string, gamlr = v("gamlr"), distrom = v("distrom"),
  textir = v("textir"), glmnet = v("glmnet"))
write_json(out, "penalised_R.json", digits = 12, auto_unbox = TRUE)
