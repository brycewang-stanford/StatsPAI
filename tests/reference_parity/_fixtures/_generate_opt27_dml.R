#!/usr/bin/env Rscript
# =====================================================================
#  Options of sp.dml, sp.dml_did, sp.dml_model_averaging, sp.dml_panel
#  and sp.dml_sensitivity, for test_opt27_dml_R_parity.py.
#
#  DoubleML has no observation weights and no averaging over candidates,
#  so those are written with lm(weights = ) and sandwich. The same lines
#  without weights are held to DoubleML's own numbers (stopifnot).
#
#  Penalised learners: scikit-learn's C = 1 logistic regression on
#  standardised columns is glmnet(alpha = 0, lambda = 1 / n).
#  Reads opt27_dml.csv, opt27_dml_panel.csv; writes opt27_dml_R.json
# =====================================================================
suppressPackageStartupMessages({
  library(DoubleML); library(mlr3); library(mlr3learners); library(data.table)
  library(sandwich); library(glmnet); library(jsonlite); library(fixest)
})
lgr::get_logger("mlr3")$set_threshold("warn")
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
here <- dirname(normalizePath(.f[1]))
d <- read.csv(file.path(here, "opt27_dml.csv"))
d$wt <- d$wt / mean(d$wt) # sp.* puts weights on this scale before a penalised fit
n <- nrow(d); x <- c("x1", "x2", "x3"); X <- as.matrix(d[x])
out <- list()
same <- function(a, b, tol = 1e-10) stopifnot(max(abs(unlist(a) / unlist(b) - 1)) < tol)

# ---- learners: fit(X, y, w) returns a prediction function --------------------
ols <- function(X, y, w) {
  b <- coef(lm(y ~ X, weights = w)); b[is.na(b)] <- 0
  function(N) drop(cbind(1, N) %*% b)
}
quad <- function(X, y, w) {
  e <- function(X) cbind(X, X^2, X[, 1] * X[, 2])
  f <- ols(e(X), y, w); function(N) f(e(N))
}
free <- function(X, y, w) {
  g <- suppressWarnings(glm(y ~ X, quasibinomial, weights = w,
    control = glm.control(1e-15, 100)))
  function(N) plogis(drop(cbind(1, N) %*% coef(g)))
}
spread <- function(X, w) { # weighted mean and sd, divisor sum(w)
  m <- colSums(X * w) / sum(w); s <- sqrt(colSums(sweep(X, 2, m)^2 * w) / sum(w)); list(m, s)
}
logit1 <- function(X, y, w) { # C = 1 on standardised columns
  q <- spread(X, w); Z <- scale(X, q[[1]], q[[2]])
  g <- glmnet(Z, y, "binomial", weights = w, alpha = 0, lambda = 1 / sum(w),
    standardize = FALSE, thresh = 1e-22, maxit = 1e6)
  function(N) plogis(drop(g$a0 + scale(N, q[[1]], q[[2]]) %*% as.matrix(g$beta)))
}
ridge <- function(X, y, w) { # penalty .1, 1, 10 chosen by leave-one-out error
  q <- spread(X, w); Z <- scale(X, q[[1]], q[[2]])
  Zc <- Z; yc <- y - sum(w * y) / sum(w); n <- nrow(X)
  loo <- function(a) {
    H <- Zc %*% solve(crossprod(Zc) + a * diag(ncol(Z)), t(Zc)) + 1 / n
    mean(((yc - H %*% yc) / (1 - diag(H)))^2)
  }
  a <- c(.1, 1, 10)[which.min(sapply(c(.1, 1, 10), loo))]
  b <- solve(crossprod(Zc) + a * diag(ncol(Z)), crossprod(Zc, yc))
  function(N) drop(sum(w * y) / sum(w) + scale(N, q[[1]], q[[2]]) %*% b)
}
cross <- function(fit, y, X, fold, w = rep(1, length(y)), arm = rep(TRUE, length(y))) {
  p <- numeric(length(y))
  for (k in unique(fold)) {
    tr <- fold != k & arm
    p[fold == k] <- fit(X[tr, , drop = FALSE], y[tr], w[tr])(X[fold == k, , drop = FALSE])
  }
  p
}
# ---- estimates from predictions -------------------------------------------
E2 <- function(m) unname(c(coef(m), sqrt(vcovHC(m, type = "HC0")[1])))
one <- rep(1, n)
iv <- function(y, a, z, w) { # one instrument, no constant, HC0
  m <- feols(y ~ 0 | a ~ z, data.frame(y, a, z), weights = w, vcov = "hetero",
    ssc = ssc(adj = FALSE, cluster.adj = FALSE))
  unname(c(coef(m), se(m)))
}
plr <- function(ey, ed, w = one) E2(lm(ey ~ 0 + ed, weights = w))
pliv <- function(ey, ed, ez, w = one) iv(ey, ed, ez, w)
dr <- function(y, a, g1, g0, m) g1 - g0 + a * (y - g1) / m - (1 - a) * (y - g0) / (1 - m)
irm <- function(s, w = one) E2(lm(s ~ 1, weights = w))
late <- function(s, r, w = one) { # ratio of weighted means
  o <- survey::svyratio(~s, ~r, survey::svydesign(~1, weights = ~w, data = data.frame(s, r, w)))
  c(unname(coef(o)), unname(survey::SE(o)) * sqrt((n - 1) / n))
}
clip <- function(p, e = .01) pmin(pmax(p, e), 1 - e)
dbl <- function(cl, y, dv, args, z = NULL, folds = list(d$fold)) {
  o <- do.call(cl$new, c(list(DoubleMLData$new(as.data.table(d[c(y, dv, z, x)]), y_col = y,
    d_cols = dv, x_cols = x, z_cols = z)), args, n_folds = 4L, n_rep = length(folds),
    draw_sample_splitting = FALSE))
  o$set_sample_splitting(lapply(folds, function(f) list(
    train_ids = lapply(0:3, function(k) which(f != k)),
    test_ids = lapply(0:3, function(k) which(f == k)))))
  o$fit(store_predictions = TRUE); o
}
est <- function(o) unname(c(o$coef, o$se))
rl <- function() lrn("regr.lm")
rg <- function() lrn("classif.glmnet", predict_type = "prob", alpha = 0, lambda = 1 / 270,
  s = 1 / 270, thresh = 1e-22, maxit = 1e6)
fr <- function() lrn("classif.log_reg", predict_type = "prob", epsilon = 1e-15, maxit = 100)

# ---- sp.dml: named learners and observation weights --------------------------
res <- function(fit, y, w = one, arm = rep(TRUE, n)) cross(fit, y, X, d$fold, w, arm)
nuis <- function(g, c1, w) {
  P <- list(ly = res(g, d$y, w), ld = res(g, d$d, w), lz = res(c1, d$z, w),
    lb = res(c1, d$db, w), g1 = res(g, d$yb, w, d$db == 1), g0 = res(g, d$yb, w, d$db == 0),
    h1 = res(g, d$yb, w, d$z == 1), h0 = res(g, d$yb, w, d$z == 0),
    r1 = res(c1, d$db, w, d$z == 1), r0 = res(c1, d$db, w, d$z == 0))
  list(plr = plr(d$y - P$ly, d$d - P$ld, w),
    pliv = pliv(d$y - P$ly, d$d - P$ld, d$z - P$lz, w),
    irm = irm(dr(d$yb, d$db, P$g1, P$g0, clip(P$lb)), w),
    iivm = late(dr(d$yb, d$z, P$h1, P$h0, clip(P$lz)), dr(d$db, d$z, P$r1, P$r0, clip(P$lz)), w))
}
out$linear <- nuis(ols, logit1, one)
out$ridge <- list(plr = plr(d$y - res(ridge, d$y), d$d - res(ridge, d$d)))
out$free <- nuis(ols, free, one)
out$weighted <- nuis(ols, free, d$wt)
out$weighted_linear <- nuis(ols, logit1, d$wt)
own <- list(
  plr = dbl(DoubleMLPLR, "y", "d", list(ml_l = rl(), ml_m = rl())),
  irm = dbl(DoubleMLIRM, "yb", "db", list(ml_g = rl(), ml_m = rg(), trimming_threshold = .01)))
out$doubleml <- lapply(own, est)
same(out$linear$plr, est(own$plr)); same(out$linear$irm, est(own$irm), 1e-8)

# ---- sp.dml: one cluster variable, on the folds of clusters that DoubleML draws
clustered <- function(cl, y, dv, args, z = NULL) {
  set.seed(20)
  o <- do.call(cl$new, c(list(DoubleMLClusterData$new(as.data.table(d[c(y, dv, z, x, "cl")]),
    y_col = y, d_cols = dv, x_cols = x, z_cols = z, cluster_cols = "cl")), args, n_folds = 4L))
  o$fit()
  fold <- rep(NA, n); for (k in 1:4) fold[o$smpls[[1]]$test_ids[[k]]] <- k - 1
  stopifnot(!anyNA(fold), rowSums(table(d$cl, fold) > 0) == 1)
  list(est = est(o), fold = fold)
}
out$cluster <- list(plr = clustered(DoubleMLPLR, "y", "d", list(ml_l = rl(), ml_m = rl())),
  pliv = clustered(DoubleMLPLIV, "y", "d", list(ml_l = rl(), ml_m = rl(), ml_r = rl()), "z"),
  irm = clustered(DoubleMLIRM, "yb", "db", list(ml_g = rl(), ml_m = fr(), trimming_threshold = .01)),
  iivm = clustered(DoubleMLIIVM, "yb", "db", list(ml_g = rl(), ml_m = fr(), ml_r = fr(),
    trimming_threshold = .01), "z"))

# ---- the cross-validated L1 and L2 logits: cv.glmnet's penalty with the smallest
# held-out deviance, on a grid of ten 1 / C and scikit-learn's stratified folds
grid <- 10^seq(-4, 4, length.out = 10)
blocks <- function(y, k = 5) { # StratifiedKFold without shuffling
  a <- match(y, unique(y)); o <- sort(a); f <- integer(length(y))
  for (c in unique(a)) f[a == c] <- rep(1:k, sapply(1:k, function(i) sum(o[seq(i, length(o), k)] == c)))
  f
}
stopifnot(blocks(d$db) - 1 == d$cv_db, blocks(d$rare) - 1 == d$cv_rare)
cvlogit <- function(l1) function(X, y, w) {
  q <- spread(X, w); Z <- scale(X, q[[1]], q[[2]])
  cv <- cv.glmnet(Z, y, family = "binomial", weights = w, alpha = l1, foldid = blocks(y),
    lambda = 1 / (grid * sum(w)), type.measure = "deviance", standardize = FALSE,
    thresh = 1e-20, maxit = 1e7)
  structure(function(N) as.numeric(predict(cv, scale(N, q[[1]], q[[2]]), s = "lambda.min",
    type = "response")), C = 1 / (cv$lambda.min * sum(w)), deviance = unname(cv$cvm))
}
chosen <- function(l1, w) lapply(c(db = "db", rare = "rare"), function(v) {
  f <- cvlogit(l1)(X, d[[v]], w)
  list(C = attr(f, "C"), deviance = attr(f, "deviance"), p = f(X))
})
rarely <- function(c1, w) irm(dr(d$y, d$rare, res(ols, d$y, w, d$rare == 1),
  res(ols, d$y, w, d$rare == 0), clip(res(c1, d$rare, w))), w)
for (v in 1:0) {
  k <- c("l2logit", "l1logit")[v + 1]
  out[[k]] <- chosen(v, one); out[[k]]$weighted <- chosen(v, d$wt)
  for (u in c("dml", "dml_weighted")) {
    w <- if (u == "dml") one else d$wt
    out[[k]][[u]] <- c(nuis(ols, cvlogit(v), w)[c("irm", "iivm")], list(rare = rarely(cvlogit(v), w)))
  }
}

# ---- the cross-validated lasso regression on standardised columns: 100 penalties
# from the empty model down to a thousandth of it, chosen by the mean squared
# error on five blocks of consecutive rows
lasso <- function(X, y, w) {
  q <- spread(X, one[seq_along(y)]); Z <- scale(X, q[[1]], q[[2]]); n <- length(y)
  m <- mean(y); s <- sqrt(mean((y - m)^2)); u <- (y - m) / s
  block <- rep(1:5, n %/% 5 + (1:5 <= n %% 5))
  path <- function(i, l) glmnet(Z[i, ], u[i], lambda = l, standardize = FALSE, thresh = 1e-22, maxit = 1e7)
  grid <- max(abs(crossprod(Z, u))) / n * 10^seq(0, -3, length.out = 100)
  risk <- rowMeans(sapply(1:5, function(k) colMeans(
    (u[block == k] - predict(path(block != k, grid), Z[block == k, ]))^2)))
  at <- which.min(risk); g <- path(rep(TRUE, n), grid[1:at])
  function(N) m + s * as.numeric(predict(g, scale(N, q[[1]], q[[2]]))[, at])
}
out$lasso <- list(plr = plr(d$y - res(lasso, d$y), d$d - res(lasso, d$d)))

# ---- sp.dml_did: repetitions, clipping -----------------------------------------
atte <- function(ml, e, folds) {
  o <- dbl(DoubleMLIRM, "yb", "db", list(ml_g = rl(), ml_m = ml, score = "ATTE",
    trimming_threshold = e), folds = folds)
  t <- as.numeric(o$all_coef); s <- as.numeric(o$all_se)
  list(theta = t, se = s, med = c(median(t), sqrt(median(s^2 + (t - median(t))^2))),
    clipped = if (length(folds) == 1) sum(o$predictions$ml_m > 1 - e | o$predictions$ml_m < e))
}
sk <- list(d$sk0, d$sk1, d$sk2)
out$did <- list(reps = atte(fr(), .01, sk), linear = atte(rg(), .01, list(d$fold)),
  trim = lapply(c(".01" = .01, ".2" = .2, ".35" = .35), function(e) atte(fr(), e, list(d$fold))))

# ---- sp.dml_model_averaging: rules, weights, clusters, repetitions ------------
average <- function(w, fold, cl = NULL) {
  C <- list(ols, quad)
  ey <- sapply(C, function(f) d$y - cross(f, d$y, X, fold, w))
  ed <- sapply(C, function(f) d$d - cross(f, d$d, X, fold, w))
  risk <- (colSums(w * ey^2) + colSums(w * ed^2)) / sum(w)
  if (is.null(cl)) {
    # both candidates in one stacked regression, clustered by row, give the
    # joint covariance of the two estimates
    s <- data.frame(ey = c(ey), ed = c(ed), k = factor(rep(1:2, each = n)), i = rep(1:n, 2), w = w)
    m <- lm(ey ~ 0 + ed:k, s, weights = w)
    b <- coef(m); V <- vcovCL(m, s$i, type = "HC0", cadjust = FALSE)
  } else { # one-way DML1-weighted cluster score: fold sums over clusters per fold
    G <- length(unique(cl)); K <- 4
    m <- as.numeric(tapply(cl, fold, function(g) length(unique(g)))[as.character(fold)])
    b <- colSums(w * ey * ed / m) / colSums(w * ed^2 / m)
    J <- colSums(w * ed^2 / m) / K
    P <- w * (ey - sweep(ed, 2, b, "*")) * ed
    S <- rowsum(P / sqrt(m), cl)
    V <- crossprod(S) / K / tcrossprod(J) / G
  }
  rule <- function(a) c(sum(a * b), sqrt(drop(a %*% V %*% a)))
  list(theta = unname(b), se = unname(sqrt(diag(V))), risk = unname(risk), equal = rule(c(.5, .5)),
    inverse_risk = rule((1 / risk) / sum(1 / risk)),
    single_best = rule(as.numeric(risk == min(risk))))
}
out$average <- list(plain = average(one, d$kf0), weighted = average(d$wt, d$fold),
  cluster = average(one, d$cfold, d$cl), weighted_cluster = average(d$wt, d$cfold, d$cl),
  reps = lapply(list(d$kf0, d$kf1, d$kf2), function(f) average(one, f)))
same(sapply(out$average$reps, function(r) r$theta[1]),
  as.numeric(dbl(DoubleMLPLR, "y", "d", list(ml_l = rl(), ml_m = rl()),
    folds = list(d$kf0, d$kf1, d$kf2))$all_coef))

# ---- sp.dml_panel: weights ----------------------------------------------------
p <- read.csv(file.path(here, "opt27_dml_panel.csv"))
panel <- function(w, fe, dv) {
  D <- demean(p[c("y", dv, "x1", "x2")], p[fe], weights = w, tol = 1e-15, iter = 1e5)
  D <- as.matrix(D); Z <- D[, 3:4]
  ey <- D[, 1] - cross(ols, D[, 1], Z, p$fold, w); ed <- D[, 2] - cross(ols, D[, 2], Z, p$fold, w)
  m <- lm(ey ~ 0 + ed, weights = w)
  unname(c(coef(m), sqrt(vcovCL(m, p$id, type = "HC0", cadjust = FALSE)[1])))
}
for (dv in c("d", "db")) for (k in 1:2) for (w in c("one", "wt"))
  out$panel[[paste(dv, k, w, sep = "_")]] <-
    panel(if (w == "wt") p$wt else rep(1, nrow(p)), c("id", "t")[1:k], dv)

# ---- sp.dml_sensitivity: q, k_y, k_d ------------------------------------------
library(dml.sensemakr)
fit <- dml(d$y, d$d, X, model = "plm", cf.folds = 4, cf.seed = 3, yreg = "lm", dreg = "lm",
  verbose = FALSE)
# the package does not return its folds; the rows of one fold are those whose
# predictions lie on one plane in x
h <- fit$fits[[1]]$preds$dhat; fold <- rep(NA, n); set.seed(1); k <- 0; X1 <- cbind(1, X)
while (anyNA(fold)) {
  i <- sample(which(is.na(fold)), 5)
  r <- .lm.fit(X1[i, ], h[i])
  if (sqrt(sum(r$residuals^2)) < 1e-12) {
    hit <- abs(h - X1 %*% r$coefficients) < 1e-8 & is.na(fold)
    if (sum(hit) > 50) { fold[hit] <- k; k <- k + 1 }
  }
}
stopifnot(k == 4)
th <- unname(coef(fit)); low <- function(cf) confidence_bounds(fit, cf.y = cf, cf.d = cf,
  rho2 = 1, level = 0)
sens <- list(fold = fold, theta = th, se = unname(se(fit)),
  rv = sapply(c(".5" = .5, "1" = 1, "1.5" = 1.5), function(q)
    unname(robustness_value(fit, theta = (1 - q) * th, alpha = 1))),
  rva = sapply(c(".5" = .5, "1" = 1), function(q)
    unname(robustness_value(fit, theta = (1 - q) * th, alpha = .05))))
b <- dml_benchmark(fit, "x1")
z <- benchmark_bounds(fit, b, kY = 2, kD = .5, rho2 = 1)
z1 <- benchmark_bounds(fit, b, rho2 = 1)
sens$k11 <- c(z1$theta.minus, z1$theta.plus); sens$k2h <- c(z$theta.minus, z$theta.plus)
out$sens <- sens

out$versions <- lapply(c(DoubleML = "DoubleML", glmnet = "glmnet", sandwich = "sandwich",
  fixest = "fixest", dml.sensemakr = "dml.sensemakr"),
  function(v) as.character(packageVersion(v)))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
  file.path(here, "opt27_dml_R.json"))
