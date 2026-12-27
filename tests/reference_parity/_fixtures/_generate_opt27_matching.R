#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_matching_R_parity.py, run from
# the repository root. Every package is used as a black box.
#
# * probit: WeightIt weights with a probit link, cobalt balance table with
#   thresholds (sp.ps_balance / sp.balance_diagnostics(method = "probit")).
# * bal_tab: cobalt on a treatment coded 1, 2, 3 read as categories and as a dose.
# * clip: composed, glm + pmin / pmax + weighted.mean (sp.overlap_weights(trim=)).
# * focal: WeightIt, a binary treatment with either group as the focal one.
# * sbw: sbw weights with quadprog; the variance is composed from var() and
#   sandwich::vcovHC(lm(y ~ 1, weights), "HC0") (sp.sbw(vce = "naive")).
# * nearfine: rcbalance, near-fine balance when a level is short of controls.
# * distance: glm score, then DOS2::mahal + DOS2::addcaliper.
# * elnet: composed, cv.glmnet on the folds of opt27_matching_folds.csv and the
#   balancing weights by quadprog (sp.residual_balance(l1_ratio = )).
suppressMessages({library(WeightIt); library(cobalt); library(sbw); library(sandwich)
  library(rcbalance); library(DOS2); library(glmnet); library(quadprog); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(fx, f))
num <- function(x) unname(as.numeric(x))
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
out <- list()

## probit ------------------------------------------------------------------------
d <- rd("matching_balance_data.csv"); V <- c("x1", "x2", "x3", "b")
f <- t ~ x1 + x2 + x3 + b
e <- num(fitted(glm(f, d, family = binomial("probit"), control = ctl)))
w <- ifelse(d$t == 1, 1 / e, 1 / (1 - e))
wi <- weightit(f, d, method = "glm", link = "probit", estimand = "ATE")
stopifnot(max(abs(wi$weights / w - 1)) < 1e-5)   # weightit stops at glm's default
M <- as.matrix(d[V]); nb <- rep(FALSE, 4); tr <- d$t == 1
sdw <- function(g) col_w_sd(M[g, ], weights = w[g], bin.vars = nb)
out$probit <- list(
  smd_raw = num(col_w_smd(M, d$t, bin.vars = nb, s.d.denom = "pooled")),
  smd = num((col_w_mean(M[tr, ], w[tr]) - col_w_mean(M[!tr, ], w[!tr])) /
              sqrt((sdw(tr)^2 + sdw(!tr)^2) / 2)),
  vr = num(col_w_vr(M, d$t, weights = w, bin.vars = nb)),
  ks = num(col_w_ks(M, d$t, weights = w, bin.vars = nb)))

## bal_tab -----------------------------------------------------------------------
g <- rd("weightit_cobalt_data.csv"); K <- c("x1", "x2", "x3")
g$code <- match(g$treat, c("a", "b", "c"))
set.seed(1)
s <- round(runif(nrow(g), 0.5, 2), 3)
cut <- 0.1
m <- bal.tab(g[K], treat = factor(g$code), weights = s, s.d.denom = "pooled", un = TRUE,
             stats = c("m", "v", "ks"), thresholds = c(m = cut), which.treat = .all,
             multi.summary = TRUE, binary = "raw")
b <- m$Balance.Across.Pairs
k <- bal.tab(g[K], treat = g$code, weights = s, un = TRUE,
             stats = c("cor", "sp"), thresholds = c(cor = cut))$Balance
out$bal_tab <- list(
  weights = s, threshold = cut,
  multinomial = list(terms = rownames(b), diff = num(b$Max.Diff.Adj), diff_un = num(b$Max.Diff.Un),
                     ks = num(b$Max.KS.Adj), ok = grepl("^Balanced", b$M.Threshold)),
  continuous = list(terms = rownames(k), corr = num(k$Corr.Adj), corr_un = num(k$Corr.Un),
                    scorr = num(k$S.Corr.Adj), ok = grepl("^Balanced", k$R.Threshold)))
z <- bal.tab(d[V], treat = d$t, weights = w, s.d.denom = "pooled", un = TRUE,
             thresholds = c(m = 0.05), binary = "raw")$Balance
out$bal_tab$binary <- list(weights = w, threshold = 0.05, diff = num(z$Diff.Adj),
                           diff_un = num(z$Diff.Un), ok = grepl("^Balanced", z$M.Threshold))

## clip, focal -------------------------------------------------------------------
o <- rd("option_values_matching.csv"); X <- c("x1", "x2", "x3")
ps <- num(fitted(glm(t ~ x1 + x2 + x3, o, family = binomial, control = ctl)))
p <- pmin(pmax(ps, 0.3), 0.7)
tilt <- list(ATE = 1 + 0 * p, ATT = p, ATC = 1 - p, ATO = p * (1 - p),
             entropy = -(p * log(p) + (1 - p) * log(1 - p)))
out$clip <- c(list(n = sum(ps < 0.3 | ps > 0.7)), lapply(tilt, function(h) {
  v <- h / ifelse(o$t == 1, p, 1 - p)
  weighted.mean(o$y[o$t == 1], v[o$t == 1]) - weighted.mean(o$y[o$t == 0], v[o$t == 0])
}))
out$focal <- lapply(c(f1 = 1, f0 = 0), function(k)
  num(weightit(t ~ x1 + x2 + x3, o, method = "ebal", estimand = "ATT", focal = k,
               reltol = 1e-14)$weights))

## sbw ---------------------------------------------------------------------------
fit <- function(est) suppressMessages(sbw(
  dat = o[c("t", X)], ind = "t", out = NULL,
  bal = list(bal_cov = X, bal_alg = FALSE, bal_tol = 0.05, bal_std = "target"),
  par = list(par_est = est), sol = list(sol_nam = "quadprog")))$dat_weights$sbw_weights
plain <- function(k) var(o$y[o$t == k]) / sum(o$t == k)
# rows of weight zero are left out first: with them vcovHC divides by another n
hc <- function(k, w) { q <- cbind(o, w)[o$t == k & w > 1e-12, ]
  num(vcovHC(lm(y ~ 1, q, weights = w), type = "HC0")) }
out$sbw <- lapply(c(att = "att", atc = "atc"), function(est) {
  w <- fit(est); k <- as.integer(est == "att")
  list(est = weighted.mean(o$y[o$t == 1], w[o$t == 1]) - weighted.mean(o$y[o$t == 0], w[o$t == 0]),
       se = sqrt(plain(k) + hc(1 - k, w)))
})

## near-fine balance ---------------------------------------------------------------
q <- rd("opt27_matching_nearfine.csv")
D <- abs(outer(q$x[q$z == 1], q$x[q$z == 0], "-"))
r <- rcbalance(D, fb.list = list("g"), treated.info = q[q$z == 1, "g", drop = FALSE],
               control.info = q[q$z == 0, "g", drop = FALSE], tol = 1e-3)
i <- as.integer(rownames(r$matches)); j <- r$matches[, 1]
out$nearfine <- list(total = sum(D[cbind(i, j)]), n = length(i),
                     controls = as.integer(table(factor(q$g[q$z == 0][j], c("a", "b", "c")))))

## distance ------------------------------------------------------------------------
h <- rd("match_distance_data.csv")
h$e <- num(fitted(glm(z ~ x1 + x2, h, family = binomial, control = ctl)))
dm <- DOS2::mahal(h$z, cbind(h$x1, h$x2))
out$distance <- as.vector(t(unname(
  DOS2::addcaliper(dm, h$z, h$e, caliper = 0.5, penalty = 1000))))

## residual balancing ----------------------------------------------------------------
rb <- rd("residual_balance_data.csv"); fo <- rd("opt27_matching_folds.csv")
XX <- as.matrix(rb[grep("^x", names(rb))])
qp <- function(M, target, zeta) {      # weights g and the largest imbalance delta
  n <- nrow(M); p <- ncol(M)
  A <- cbind(c(rep(1, n), 0), rbind(M, 1), rbind(-M, 1), rbind(diag(n), 0))
  solve.QP(diag(c(rep(1 - zeta, n), zeta)), rep(0, n + 1), A,
           c(1, target, -target, rep(0, n)), meq = 1)$solution[1:n]
}
# glmnet scales y to unit variance and then penalises with lambda / sd(y), so its
# quadratic part is divided by sd(y); this undoes it: the problem solved is
# RSS / (2 n) + lambda * (a * |b|_1 + (1 - a) / 2 * |b|_2^2)
enet <- function(x, y, lam, a, thresh) {
  k <- a + sqrt(mean((y - mean(y))^2)) * (1 - a)
  glmnet(x, y, alpha = a / k, lambda = lam * k, standardize = FALSE, thresh = thresh,
         maxit = 1e7)
}
arm <- function(k, target, a) {
  # both steps see the covariates in standard deviations of the whole sample
  s1 <- apply(XX, 2, sd); target <- target / s1
  s <- rb$W == k; x <- sweep(XX[s, ], 2, s1, "/"); y <- rb$Y[s]; size <- sqrt(mean((y - mean(y))^2))
  u <- y / size; id <- fo$fold[s]
  # the grid of scikit-learn: 100 values down to a thousandth of the largest
  top <- max(abs(crossprod(scale(x, scale = FALSE), u - mean(u)))) / (length(y) * a)
  lam <- top * 10^(-3 * (0:99) / 99)
  mse <- sapply(sort(unique(id)), function(v) {
    m <- enet(x[id != v, ], u[id != v], lam, a, 1e-16)
    colMeans((u[id == v] - predict(m, x[id == v, ]))^2)
  })
  lam <- lam[which.min(rowMeans(mse))]
  co <- num(coef(enet(x, u, lam * c(10, 3, 1), a, 1e-24))[, 3]) * size
  g <- qp(x, target, 0.5); r <- num(y - co[1] - x %*% co[-1]); n <- length(y)
  list(lambda = lam, coef = co,
       mean = co[1] + sum(target * co[-1]) + sum(g * r),
       var = sum(g^2 * r^2) * n / (n - sum(co[-1] != 0) - 1))
}
out$elnet <- lapply(c(l1_05 = 0.5, l1_09 = 0.9, l1_1 = 1), function(a) {
  t1 <- arm(1, colMeans(XX), a); t0 <- arm(0, colMeans(XX), a)
  list(l1_ratio = a, ate = t1$mean - t0$mean, se = sqrt(t1$var + t0$var), coef1 = t1$coef, coef0 = t0$coef,
       lambda = c(t1$lambda, t0$lambda))
})
P <- c("WeightIt", "cobalt", "sbw", "sandwich", "rcbalance", "DOS2", "glmnet", "quadprog")
out$versions <- lapply(setNames(P, P), function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE),
           file.path(fx, "opt27_matching_R.json"))
