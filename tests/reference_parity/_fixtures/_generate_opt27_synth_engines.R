#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_synth_engines_R_parity.py:
# the engines of sp.synth(method=) / sp.geolift(method=) for which no R package
# is installed or exists. Each is composed from standard commands, on the
# Proposition 99 panel that ships with StatsPAI (38 donors, 19 pre-periods).
#
# * fdid:    the difference-in-differences regressions of Li (2024),
#            lm(y - mean(selected donors) ~ 1) over the pre-period, donors added
#            one at a time by the residual sum of squares, best step kept.
# * penscm:  quadprog::solve.QP on the programme of Abadie and L'Hour.
# * penalized (ridge), demeaned, detrended: quadprog::solve.QP, after lm() of
#            each unit on a constant (and the year) for the last two.
# * sparse:  glmnet(intercept = FALSE, standardize = FALSE).
# * bsts:    KFAS, local level (local linear trend) plus regression with
#            N(0, tau^2) coefficients; optim() and Newton steps over the
#            variances. Exact diffuse start of the level (sp: variance 1e6).
#
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_synth_engines.R
suppressPackageStartupMessages({library(quadprog); library(glmnet); library(KFAS); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
d <- read.csv(file.path(here, "../../../src/statspai/datasets/data/california_prop99.csv"))
wide <- function(v) { m <- tapply(d[[v]], list(d$year, d$state), identity); m }
Y <- wide("cigsale"); pre <- as.numeric(rownames(Y)) < 1989
y <- Y[, "California"]; X <- Y[, colnames(Y) != "California"]
att <- function(w) mean((y - X %*% w)[!pre])
out <- list()

## forward difference-in-differences ------------------------------------------
fdid <- function(y, X, best = FALSE) {
  fit <- function(s) lm(y[pre] - rowMeans(X[pre, s, drop = FALSE]) ~ 1)
  rss <- function(s) sum(resid(fit(s))^2)
  if (best) {
    sets <- unlist(lapply(seq_len(ncol(X)), function(k) combn(ncol(X), k, simplify = FALSE)), FALSE)
    s <- sets[[which.min(vapply(sets, rss, 0))]]
  } else {
    s <- integer(0); path <- numeric(0)
    while (length(s) < ncol(X)) {
      left <- setdiff(seq_len(ncol(X)), s)
      v <- vapply(left, function(j) rss(c(s, j)), 0)
      s <- c(s, left[which.min(v)]); path <- c(path, min(v))
    }
    s <- s[seq_len(which.min(path))]
  }
  gap <- y - rowMeans(X[, s, drop = FALSE]) - coef(fit(s))
  s2 <- mean(gap[pre]^2)
  list(donors = colnames(X)[s], att = mean(gap[!pre]), pre_rmspe = sqrt(s2),
       se = sqrt(s2 * (1 / sum(pre) + 1 / sum(!pre))), effect = unname(gap[!pre]))
}
out$fdid <- fdid(y, X)
out$fdid$placebo_att <- lapply(setNames(nm = colnames(X)), function(j)
  fdid(Y[, j], Y[, colnames(Y) != j])$att)
small <- c("Colorado", "Connecticut", "Montana", "Nebraska", "Nevada", "Ohio", "Texas", "Utah")
out$fdid_best <- fdid(y, X[, small], best = TRUE)
out$small <- small

## penalised synthetic control --------------------------------------------------
# solve.QP needs a definite matrix: 15 donors, 19 pre-periods.
few <- colnames(X)[seq(1, 38, by = 2)][1:15]; F <- X[, few]; J <- length(few)
G <- F[pre, ] - y[pre]; P <- crossprod(G)
one <- function(w, lambda, kind) list(lambda = lambda, kind = kind,
  att = mean((y - F %*% w)[!pre]), w = as.list(setNames(w, few)))
pen <- function(lambda, kind) {
  dist <- if (kind == "l1_pairwise") colSums(abs(G)) else colSums(G^2)
  if (kind == "max_dev") {  # w and t >= w_j * dist_j; no curvature in t
    # t = the largest w_j * dist_j. Given t a QP with w_j <= t / dist_j, whose
    # multipliers give the slope of the objective in t; t is its root.
    f <- function(t) solve.QP(2 * P, rep(0, J), cbind(1, diag(J), -diag(J)),
                              c(1, rep(0, J), -t / dist), meq = 1)
    slope <- function(t) lambda - sum(f(t)$Lagrangian[1 + J + seq_len(J)] / dist)
    lo <- 1 / sum(1 / dist)
    t <- uniroot(slope, c(lo * (1 + 1e-6), max(dist)), tol = 1e-14 * max(dist))$root
    return(c(one(f(t)$solution, lambda, kind), list(objective = f(t)$value + lambda * t)))
  }
  s <- solve.QP(2 * P, -lambda * dist, cbind(1, diag(J)), c(1, rep(0, J)), meq = 1)
  c(one(s$solution, lambda, kind), list(objective = s$value))
}
out$few <- few
out$penscm <- list(pen(0, "pairwise"), pen(0.05, "pairwise"), pen(0.5, "pairwise"),
                   pen(2, "l1_pairwise"), pen(20, "l1_pairwise"), pen(0.02, "max_dev"), pen(0.5, "max_dev"))

## ridge, de-meaned and de-trended synthetic control ----------------------------
simplex <- function(G, ridge = 0) solve.QP(2 * crossprod(G) + 2 * ridge * diag(J), rep(0, J),
                                           cbind(1, diag(J)), c(1, rep(0, J)), meq = 1)$solution
ridge0 <- 0.01 * mean(sweep(F[pre, ], 2, colMeans(F[pre, ]))^2)
out$ridge <- lapply(c(ridge0, 50, 2000), function(r) one(simplex(G, r), r, "ridge"))
year <- as.numeric(rownames(Y))
adjusted <- function(form) {
  off <- function(v) { f <- lm(form, data = data.frame(v = v, year = year)[pre, ])
                       v - predict(f, data.frame(year = year)) }
  ya <- off(y); Fa <- apply(F, 2, off); w <- simplex(Fa[pre, ] - ya[pre])
  list(att = mean((ya - Fa %*% w)[!pre]), w = as.list(setNames(w, few)))
}
out$demeaned <- adjusted(v ~ 1); out$detrended <- adjusted(v ~ year)

## lasso weights -----------------------------------------------------------------
glmnet.control(fdev = 0)
out$sparse <- lapply(c(5, 50, 2000), function(lambda) {
  f <- glmnet(X[pre, ], y[pre], intercept = FALSE, standardize = FALSE,
              lambda = lambda / sum(pre) * c(50, 20, 10, 5, 2, 1), thresh = 1e-22, maxit = 1e8)
  w <- f$beta[, 6]
  g <- drop(crossprod(X[pre, ], y[pre] - X[pre, ] %*% w))
  list(lambda = lambda, att = att(w), w = as.list(w), kkt = max(abs(g)) / lambda)
})

## structural time series --------------------------------------------------------
bsts <- function(donors, trend) {
  sdp <- function(v) sqrt(mean((v - mean(v))^2))
  ys <- y / sdp(y[pre]); Z <- scale(X[, donors, drop = FALSE], center = FALSE,
                                    scale = apply(X[pre, donors, drop = FALSE], 2, sdp))
  colnames(Z) <- paste0("z", seq_along(donors)); k <- length(donors)
  build <- function(p, yy) {
    s <- exp(2 * p); df <- data.frame(yy = yy, Z)
    f <- reformulate(colnames(Z))
    if (trend) SSModel(yy ~ SSMtrend(2, Q = list(matrix(s[2]), matrix(s[3]))) +
                         SSMregression(f, data = df, Q = matrix(0, k, k), P1 = diag(s[4], k),
                                       P1inf = matrix(0, k, k)), H = matrix(s[1]), data = df)
    else SSModel(yy ~ SSMtrend(1, Q = list(matrix(s[2]))) +
                   SSMregression(f, data = df, Q = matrix(0, k, k), P1 = diag(s[3], k),
                                 P1inf = matrix(0, k, k)), H = matrix(s[1]), data = df)
  }
  yy <- ifelse(pre, ys, NA)
  nll <- function(p) -as.numeric(logLik(build(p, yy)))
  np <- if (trend) 4 else 3; best <- NULL
  lo <- c(rep(-14, np - 1), log(1e-4)); hi <- c(rep(3, np - 1), log(1e2))
  for (s in list(rep(-1, np), c(rep(-2, np - 1), 0), c(-1, -3, rep(-3, np - 2)))) {
    f <- optim(s, nll, method = "L-BFGS-B", lower = lo, upper = hi,
               control = list(factr = 10, pgtol = 0, maxit = 5000))
    if (is.null(best) || f$value < best$value) best <- f
  }
  # L-BFGS-B stops early on the flat top: Newton steps on numerical derivatives
  inner <- best$par > lo + 1e-6 & best$par < hi - 1e-6 & best$par > -10
  p <- best$par
  g <- function(q) { v <- p; v[inner] <- q; nll(v) }
  for (i in 1:8) {
    q <- p[inner]; h <- 1e-3; m <- length(q); E <- diag(m)
    # five-point first derivatives: error of order h^4
    gr <- vapply(seq_len(m), function(j) (8 * (g(q + h * E[, j]) - g(q - h * E[, j])) -
                                            g(q + 2 * h * E[, j]) + g(q - 2 * h * E[, j])) / (12 * h), 0)
    H <- optimHess(q, g)
    p[inner] <- q - solve(H, gr)
  }
  best$value <- nll(p); kf <- KFS(build(p, yy), smoothing = c("state", "mean"))
  a <- kf$alphahat; n <- nrow(a); jz <- match(colnames(Z), colnames(a))
  unit <- sdp(y[pre])
  list(donors = donors, trend = trend, nll = best$value, sd = exp(p),
       beta = unname(a[n, jz]) * unit / apply(X[pre, donors, drop = FALSE], 2, sdp),
       counterfactual = unname(kf$muhat[!pre, 1]) * unit,
       # sd of a new observation in each post period
       sd_post = unname(sqrt(kf$V_mu[1, 1, !pre] + exp(2 * p[1]))) * unit)
}
out$bsts <- list(bsts(small[1:3], FALSE), bsts(small, FALSE), bsts(small[1:3], TRUE))
out$versions <- lapply(setNames(nm = c("quadprog", "glmnet", "KFAS")),
                       function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"),
           file.path(here, "opt27_synth_engines_R.json"))
cat("fdid", out$fdid$att, out$fdid$se, out$fdid$donors, "\nbest", out$fdid_best$donors, out$fdid_best$att,
    "\npen", sapply(out$penscm, `[[`, "att"),
    "\nsparse", sapply(out$sparse, `[[`, "att"), sapply(out$sparse, `[[`, "kkt"), "\n")
for (b in out$bsts) print(b[c("nll", "sd", "beta")])
