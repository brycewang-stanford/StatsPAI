#!/usr/bin/env Rscript
# Reference numbers for the StatsPAI RD functions that are kernel-weighted
# least squares fits: sp.kink_unified (level and kink parts),
# sp.rd_multi_score, sp.rd_interference, sp.rdit, sp.rd_lasso and the
# regression-adjustment core of sp.rd_extrapolate.
#
# The references are stats::lm with kernel weights, rdrobust (conventional
# estimate at a fixed bandwidth), sandwich::NeweyWest / vcovHC, and glmnet for
# the lasso paths.
#
#   R_LIBS=~/.statspai-rlib-rd411 Rscript \
#     tests/reference_parity/_fixtures/_generate_rd_closure_wls_R.R
suppressPackageStartupMessages({
  library(rdrobust); library(sandwich); library(glmnet); library(jsonlite)
})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(HERE, "rd_closure.csv"))
tri <- function(u) pmax(0, 1 - abs(u))
se_of <- function(m, nm) unname(sqrt(diag(vcov(m)))[nm])
out <- list()

# ---- sp.kink_unified: jump and kink of E[y | x] at the cutoff -------------
kink <- function(h) {
  w <- tri(d$x / h); s <- d[w > 0, ]; s$w <- w[w > 0]; s$t <- as.numeric(s$x >= 0)
  m <- lm(y ~ x + t + t:x, data = s, weights = w)
  list(h = h, jump = unname(coef(m)["t"]), kink = unname(coef(m)["x:t"]),
       se_jump = se_of(m, "t"), se_kink = se_of(m, "x:t"),
       sum_w = sum(s$w), n_w = nrow(s),
       rdrobust_jump = rdrobust(d$y, d$x, h = h)$coef[1],
       rdrobust_kink = rdrobust(d$y, d$x, h = h, p = 1, deriv = 1)$coef[1])
}
iqr <- as.numeric(diff(quantile(d$x, c(0.25, 0.75), type = 7)))
out$kink <- list(default = kink(iqr), h04 = kink(0.4))

# ---- sp.rd_multi_score: treated when both scores cross --------------------
multi <- function(h) {
  dist <- pmin(d$x, d$x2); w <- tri(dist / h)
  s <- d[w > 0, ]; s$w <- w[w > 0]; s$t <- as.numeric(pmin(s$x, s$x2) >= 0)
  m <- lm(y2 ~ x + x2 + t + t:x + t:x2, data = s, weights = w)
  list(h = h, effect = unname(coef(m)["t"]), se = se_of(m, "t"),
       sum_w = sum(s$w), n_w = nrow(s), share = nrow(s) / nrow(d))
}
iqr2 <- median(c(iqr, as.numeric(diff(quantile(d$x2, c(0.25, 0.75), type = 7)))))
out$multi_score <- list(default = multi(iqr2), h05 = multi(0.5))

# ---- sp.rd_interference: own-score and neighbour-score discontinuities ----
side <- function(v, h) {
  w <- tri(v / h); s <- data.frame(y = d$y, r = v, w = w)[w > 0, ]
  s$t <- as.numeric(s$r >= 0)
  m <- lm(y ~ r + t + t:r, data = s, weights = w)
  list(effect = unname(coef(m)["t"]), se = se_of(m, "t"), sum_w = sum(s$w), n_w = nrow(s))
}
out$interference <- list(h = 0.5, direct = side(d$x, 0.5), spillover = side(d$xn, 0.5),
                         rdrobust_direct = rdrobust(d$y, d$x, h = 0.5)$coef[1])

# ---- sp.rdit: local polynomial in time with Newey-West errors -------------
# Bartlett kernel, lag = floor(4 (n / 100)^(2/9)), no prewhitening, no
# small-sample factor. Stata's `newey` multiplies the variance by n / (n - k)
# (`se_adjusted`). `se_cluster` clusters on the week, g = floor((t - 1) / 7),
# with the CR1 factor (Stata's `regress, vce(cluster g)`).
tt <- read.csv(file.path(HERE, "rd_closure_time.csv"))
rdit <- function(h, p, kern, donut = 0) {
  s <- data.frame(y = tt$y, x = tt$t - 200.5, g = floor((tt$t - 1) / 7))
  s <- s[abs(s$x) > donut & abs(s$x) <= h, ]
  s$w <- if (kern == "triangular") tri(s$x / h) else rep(1, nrow(s))
  s$D <- as.numeric(s$x >= 0)
  s <- s[order(s$x), ]
  f <- if (p == 1) y ~ x + D + D:x else y ~ x + I(x^2) + D + D:x + D:I(x^2)
  m <- lm(f, data = s, weights = w)
  lag <- max(1, floor(4 * (nrow(s) / 100)^(2 / 9)))
  V <- NeweyWest(m, lag = lag, prewhite = FALSE, adjust = FALSE)
  list(h = h, p = p, kernel = kern, donut = donut, n = nrow(s), lag = lag,
       tau = unname(coef(m)["D"]), se = unname(sqrt(diag(V))["D"]),
       se_adjusted = unname(sqrt(diag(V))["D"]) * sqrt(nrow(s) / (nrow(s) - length(coef(m)))),
       se_cluster = unname(sqrt(diag(vcovCL(m, cluster = ~g, type = "HC1")))["D"]),
       n_clusters = length(unique(s$g)),
       coef = unname(coef(m)))
}
out$rdit <- list(tri_p1 = rdit(120, 1, "triangular"), uni_p1 = rdit(120, 1, "uniform"),
                 tri_p2 = rdit(150, 2, "triangular"), tri_donut = rdit(120, 1, "triangular", 3))

# ---- sp.rd_lasso: lasso selection, then weighted least squares + HC1 ------
# The penalty rule is scikit-learn's LassoCV (its documentation): 100
# penalties log-spaced from alpha_max = max|X'(y - mean(y))| / n down to
# alpha_max / 1000, five consecutive folds, the penalty with the smallest
# mean test MSE, refit on all rows. glmnet solves every path; with
# standardize = FALSE its objective RSS / (2 n) + lambda |b|_1 is
# scikit-learn's.
lasso_cv <- function(X, y, nfold = 5) {
  n <- nrow(X)
  amax <- max(abs(crossprod(sweep(X, 2, colMeans(X)), y - mean(y)))) / n
  alphas <- exp(seq(log(amax), log(amax * 1e-3), length.out = 100))
  sizes <- rep(n %/% nfold, nfold); sizes[seq_len(n %% nfold)] <- sizes[seq_len(n %% nfold)] + 1
  fold <- rep(seq_len(nfold), sizes)
  mse <- sapply(seq_len(nfold), function(k) {
    tr <- fold != k
    g <- glmnet(X[tr, ], y[tr], lambda = alphas, standardize = FALSE, thresh = 1e-14,
                maxit = 1e6)
    colMeans((y[!tr] - predict(g, X[!tr, ], s = alphas))^2)
  })
  best <- alphas[which.min(rowMeans(mse))]
  g <- glmnet(X, y, lambda = alphas, standardize = FALSE, thresh = 1e-14, maxit = 1e6)
  b <- as.numeric(coef(g, s = best))[-1]
  list(alpha = best, selected = which(abs(b) > 1e-10))
}
lasso <- function(h) {
  s <- d[d$x >= -h & d$x <= h, ]
  w <- tri(s$x / h); sw <- sqrt(w)
  covs <- paste0("z", 1:8)
  Zw <- as.matrix(s[, covs]) * sw
  Zs <- scale(Zw, center = TRUE, scale = apply(Zw, 2, function(v) sqrt(mean((v - mean(v))^2))))
  D <- as.numeric(s$x >= 0)
  sy <- lasso_cv(Zs, s$y * sw); sd_ <- lasso_cv(Zs, D * sw)
  sel <- sort(union(sy$selected, sd_$selected))
  s$D <- D; s$w <- w
  f <- as.formula(paste("y ~ D + x + D:x", if (length(sel)) paste("+", paste(covs[sel], collapse = " + ")) else ""))
  m <- lm(f, data = s, weights = w)
  list(h = h, n = nrow(s), alpha_y = sy$alpha, alpha_d = sd_$alpha,
       selected_y = covs[sy$selected], selected_d = covs[sd_$selected], selected = covs[sel],
       tau = unname(coef(m)["D"]),
       se_hc1 = unname(sqrt(diag(vcovHC(m, type = "HC1")))["D"]),
       coef = unname(coef(m)), names = names(coef(m)))
}
out$lasso <- list(h04 = lasso(0.4), h07 = lasso(0.7))

# ---- sp.rd_extrapolate(method = "ols"): regression adjustment -------------
# Outcome regressions on the covariates on each side, both predicted at the
# pooled covariate mean; and the F test of the score given the covariates.
ctl <- d[d$x < 0, ]; trt <- d[d$x >= 0, ]
zbar <- as.data.frame(t(colMeans(d[, c("z1", "z2")])))
pf <- function(s) {
  a <- anova(lm(y ~ z1 + z2, data = s), lm(y ~ z1 + z2 + x, data = s))
  list(f = a$F[2], p = a$`Pr(>F)`[2])
}
out$extrapolate <- list(
  ate = unname(predict(lm(y ~ z1 + z2, data = trt), zbar) - predict(lm(y ~ z1 + z2, data = ctl), zbar)),
  control = pf(ctl), treated = pf(trt), n_control = nrow(ctl), n_treated = nrow(trt))

out$`_meta` <- list(
  generated_by = "_generate_rd_closure_wls_R.R",
  data = c("rd_closure.csv", "rd_closure_time.csv"), R = R.version.string,
  rdrobust = as.character(packageVersion("rdrobust")),
  sandwich = as.character(packageVersion("sandwich")),
  glmnet = as.character(packageVersion("glmnet")))
write_json(out, file.path(HERE, "rd_closure_wls_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
cat("wrote rd_closure_wls_R.json\n")
