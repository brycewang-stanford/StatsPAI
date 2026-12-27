#!/usr/bin/env Rscript
# penalty= and control= of hdm's rigorous Lasso functions, for
# test_opt27_rlasso_R_parity.py. The robust / classical variances of an effect
# are the ones lm() and sandwich give for hdm's last regression.
suppressPackageStartupMessages({library(hdm); library(sandwich); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", .a[grep("^--file=", .a)])[1]))
rd <- function(f) read.csv(file.path(here, f))
cols <- function(d, s) as.matrix(d[grepl(paste0("^", s, "[0-9]+$"), names(d))])
pen <- function(n, ...) modifyList(list(homoscedastic = FALSE, X.dependent.lambda = FALSE,
  lambda.start = NULL, c = 1.1, gamma = .1 / log(n)), list(...))
ctl <- function(...) modifyList(list(numIter = 15, tol = 1e-5, threshold = NULL), list(...))
cells <- function(n) list(
  strict = list(penalty = pen(n, c = 1.6, gamma = .01)), loose = list(penalty = pen(n, c = .6, gamma = .3)),
  homoscedastic = list(penalty = pen(n, homoscedastic = TRUE)),
  none = list(penalty = pen(n, homoscedastic = "none", lambda.start = 60)),
  one_fit = list(control = ctl(numIter = 1)), two_fits = list(control = ctl(numIter = 2)),
  early_stop = list(control = ctl(tol = .3)), threshold = list(control = ctl(threshold = .25)))
go <- function(f, ..., extra) do.call(f, c(list(...), extra))
out <- list()

e <- rd("rlasso_effect.csv"); X <- cols(e, "x")
for (k in names(cells(200))) { a <- cells(200)[[k]]
  for (post in c(TRUE, FALSE)) {
    f <- go(rlasso, X, e$y, post = post, extra = a)
    out$core[[paste(k, post, sep = "_")]] <- list(b = unname(f$beta), a = unname(f$intercept),
      lambda0 = f$lambda0, loadings = as.numeric(f$loadings), sigma = as.numeric(f$sigma), iter = f$iter) }
  for (m in c("partialling out", "double selection")) {
    f <- go(rlassoEffect, X, e$y, e$d, method = m, extra = a)
    out$effect[[paste(k, m, sep = "_")]] <- c(f$alpha, f$se) }
  f <- go(rlassoEffects, X, e$y, index = 1:3, extra = a)
  out$effects[[k]] <- list(alpha = unname(f$coefficients), se = unname(f$se)) }

# variances: hdm's own regressions, other covariances
last <- function(m) { y <- e$y; d <- e$d
  if (m == "partialling out") { ry <- rlasso(X, y)$residuals; rd <- rlasso(X, d)$residuals
    f <- lm(ry ~ rd) } else { s <- rlasso(X, y)$index | rlasso(X, d)$index
    f <- lm(y ~ d + X[, s]) }
  c(coef(f)[[2]], sqrt(vcovHC(f, "HC0")[2, 2]), sqrt(vcov(f)[2, 2]), nobs(f), sum(coef(f) != 0)) }
out$variance <- list(partialling_out = last("partialling out"), double_selection = last("double selection"))

i <- rd("rlasso_iv_synth.csv"); X <- cols(i, "x"); Z <- cols(i, "z")
for (k in names(cells(300))) { a <- cells(300)[[k]]
  # hdm's second stage has no constant when only the instruments are selected
  # (test_rlasso_iv_selectZ_nonzero_mean_is_2sls): its first stage, then its tsls
  p <- as.numeric(predict(go(rlasso, cbind(Z, X), i$d, extra = a)))
  f <- tsls(x = X, d = i$d, y = i$y, z = p, intercept = TRUE, homoscedastic = FALSE)
  out$iv[[paste(k, "TRUE_FALSE", sep = "_")]] <- as.numeric(c(f$coefficients[1], f$se[1]))
  for (s in list(c(TRUE, TRUE), c(FALSE, TRUE))) {
    f <- go(rlassoIV, X, i$d, i$y, if (s[1]) Z else Z[, 1, drop = FALSE], select.Z = s[1], select.X = s[2], extra = a)
    out$iv[[paste(k, s[1], s[2], sep = "_")]] <- as.numeric(c(f$coefficients[1], f$se[1])) } }

g <- rd("rlassologit_data.csv"); X <- cols(g, "V"); n <- nrow(g)
G <- list(threshold = list(control = list(threshold = .6)),
  strict = list(penalty = list(lambda = NULL, c = 1.5, gamma = .02)),
  lambda = list(penalty = list(lambda = 25, c = 1.1, gamma = .1 / log(n))))
# hdm calls glmnet at its default threshold; the fits without post-Lasso are
# glmnet's at a tight one, at hdm's penalty
for (k in names(G)) for (post in c(TRUE, FALSE)) {
  f <- go(rlassologit, X, g$y, post = post, extra = G[[k]])
  if (!post) { h <- glmnet::glmnet(X, g$y, "binomial", lambda = f$lambda0 / (2 * n), thresh = 1e-14, maxit = 1e7)
    b <- as.numeric(h$beta); p <- predict(h, X, type = "response"); f$intercept <- as.numeric(h$a0)
    t <- G[[k]]$control$threshold; if (!is.null(t)) b[abs(b) < t] <- 0
    stopifnot(max(abs(b - f$beta)) < 1e-4); f$beta <- b; f$sigma <- sd(g$y - p) }
  out$logit[[paste(k, post, sep = "_")]] <- list(b = unname(f$beta), a = unname(f$intercept),
    lambda0 = f$lambda0, sigma = f$sigma) }
out$versions <- list(hdm = as.character(packageVersion("hdm")), glmnet = as.character(packageVersion("glmnet")))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE), file.path(here, "opt27_rlasso_R.json"))
