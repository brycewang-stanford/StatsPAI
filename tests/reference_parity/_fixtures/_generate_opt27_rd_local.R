# Options of the local-regression and local-randomization RD functions that
# had no number of R next to them: cutoffs other than zero, kernels, the
# variances of a covariate-adjusted window, the bandwidth b of rdhte.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_local.R
# Data: rd_closure.csv and rd_open_discrete.csv, with rows made missing and
# clusters formed by the rules below (test_opt27_rd_local_R_parity.py has the
# same two lines). "composed" cells are lm(weights =) with the covariance of
# sandwich; the others call the named package.
suppressMessages({
  library(jsonlite); library(sandwich); library(glmnet); library(rdhte)
  library(rdrobust); library(rdlocrand); library(RDHonest)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "rd_closure.csv"))
i <- seq_len(nrow(d))
d$y[i %% 17 == 0] <- NA
d$x[i %% 41 == 0] <- NA
d$z1[i %% 23 == 0] <- NA
d$g <- (i * i) %% 97 %/% 8 * 5 + 3   # 13 uneven clusters, numbered with gaps
d$post <- as.numeric(i %% 3 == 0)
d$m <- (i * 7) %% 5 %/% 2             # a moderator 0 / 1 / 2 with ties
quiet <- function(e) { r <- NULL; invisible(capture.output(r <- suppressWarnings(suppressMessages(e)))); r }
K <- function(u, k) switch(k,
  triangular = pmax(0, 1 - abs(u)), uniform = 0.5 * (abs(u) <= 1),
  epanechnikov = 0.75 * pmax(0, 1 - u^2), gaussian = dnorm(u))
hc <- function(m, nm, type = "HC1") unname(sqrt(diag(vcovHC(m, type = type)))[nm])
cc <- function(...) d[complete.cases(d[, c(...)]), ]
kernels <- c("triangular", "uniform", "epanechnikov", "gaussian")
out <- list()

# composed: sp.rd_multi_score
out$multi_score <- sapply(kernels, function(k) {
  s <- cc("y2", "x", "x2"); s$r1 <- s$x - 0.1; s$r2 <- s$x2 + 0.15
  dist <- pmin(s$r1, s$r2); s$w <- K(dist / 0.5, k); s$t <- as.numeric(dist >= 0)
  n <- nrow(s); s <- s[s$w > 0, ]
  m <- lm(y2 ~ (r1 + r2) * t, data = s, weights = w)
  list(effect = unname(coef(m)["t"]), se = hc(m, "t"), share = nrow(s) / n)
}, simplify = FALSE)

# composed: sp.rd_interference(neighbour_running=)
out$interference <- sapply(kernels, function(k) {
  s <- cc("y", "x", "xn")
  one <- function(v) {
    s$r <- v - 0.1; s$w <- K(s$r / 0.5, k); s$t <- as.numeric(s$r >= 0)
    m <- lm(y ~ r * t, data = s[s$w > 0, ], weights = w)
    c(unname(coef(m)["t"]), hc(m, "t"))
  }
  list(direct = one(s$x), spillover = one(s$xn))
}, simplify = FALSE)

# composed: sp.kink_unified; the bunching part from hist() and lm(poly())
out$kink <- lapply(list(default = c(0.1, 0.4, 0.02, 2), width = c(0.1, 0.4, 0.05, 2),
                        order1 = c(0.1, 0.4, 0.02, 1), order4 = c(-0.2, 0.45, 0.03, 4)),
  function(a) {
    s <- cc("y", "x"); s$r <- s$x - a[1]; h <- a[2]; bw <- a[3]
    f <- s; f$w <- K(f$r / h, "triangular"); f$t <- as.numeric(f$r >= 0)
    m <- lm(y ~ r * t, data = f[f$w > 0, ], weights = w)
    br <- seq(-h, h, length.out = round(2 * h / bw) + 1)
    b <- hist(s$r[s$r >= -h & s$r <= h], breaks = br, plot = FALSE, right = FALSE)
    near <- abs(b$mids) < 0.999 * bw
    cf <- lm(n ~ poly(z, a[4], raw = TRUE), data = data.frame(n = b$counts, z = b$mids),
             subset = !near)
    excess <- sum(b$counts[near] - predict(cf, data.frame(z = b$mids[near])))
    dens <- mean(b$counts[!near]) / (nrow(s) * bw)
    list(c = a[1], h = h, bin_width = bw, order = a[4],
         jump = unname(coef(m)["t"]), se_jump = hc(m, "t"),
         kink = unname(coef(m)["r:t"]), se_kink = hc(m, "r:t"),
         bunching = excess / (nrow(s) * dens * h^2),
         se_bunching = sqrt(sum(b$counts[near])) / (nrow(s) * dens * h^2))
  })

# composed: sp.rd_lasso. scikit-learn's LassoCV rule on glmnet paths, as in
# _generate_rd_closure_wls_R.R, then lm + HC1 on the rows of positive weight
lasso_cv <- function(X, y, nfold) {
  n <- nrow(X)
  amax <- max(abs(crossprod(sweep(X, 2, colMeans(X)), y - mean(y)))) / n
  alphas <- exp(seq(log(amax), log(amax * 1e-3), length.out = 100))
  sizes <- rep(n %/% nfold, nfold); sizes[seq_len(n %% nfold)] <- sizes[seq_len(n %% nfold)] + 1
  fold <- rep(seq_len(nfold), sizes)
  path <- function(A, b) glmnet(A, b, lambda = alphas, standardize = FALSE, thresh = 1e-14, maxit = 1e6)
  mse <- sapply(seq_len(nfold), function(k) {
    tr <- fold != k
    colMeans((y[!tr] - predict(path(X[tr, ], y[tr]), X[!tr, ], s = alphas))^2)
  })
  best <- alphas[which.min(rowMeans(mse))]
  list(alpha = best, selected = which(abs(as.numeric(coef(path(X, y), s = best))[-1]) > 1e-10))
}
covs <- paste0("z", 1:8)
lasso <- function(k, folds) {
  s <- cc("y", "x", covs); s$r <- s$x - 0.1; s <- s[abs(s$r) <= 0.6, ]
  s$w <- K(s$r / 0.6, k); sw <- sqrt(s$w); s$t <- as.numeric(s$r >= 0)
  Zw <- as.matrix(s[, covs]) * sw
  Zs <- scale(Zw, scale = apply(Zw, 2, function(v) sqrt(mean((v - mean(v))^2))))
  a <- lasso_cv(Zs, s$y * sw, folds); b <- lasso_cv(Zs, s$t * sw, folds)
  sel <- sort(union(a$selected, b$selected))
  m <- lm(reformulate(c("r * t", covs[sel]), "y"), data = s, weights = w)
  list(kernel = k, folds = folds, n = nrow(s), alpha_y = a$alpha, alpha_d = b$alpha,
       selected = I(covs[sel]), tau = unname(coef(m)["t"]), se = hc(m, "t"))
}
out$lasso <- c(sapply(kernels, lasso, folds = 5, simplify = FALSE),
               list(folds3 = lasso("triangular", 3), folds10 = lasso("epanechnikov", 10)))

# composed: sp.rd_diff_in_disc at a cutoff of 0.1
did <- function(k, p, z = FALSE) {
  s <- if (z) cc("y", "x", "z1") else cc("y", "x")
  s$r <- s$x - 0.1; s$w <- K(s$r / 0.5, k); s$t <- as.numeric(s$r >= 0); s <- s[s$w > 0, ]
  P <- if (p == 1) "r" else "(r + I(r^2))"
  m <- lm(reformulate(c(paste(P, "* t * post"), if (z) "z1"), "y"), data = s, weights = w)
  list(kernel = k, p = p, z = z, est = unname(coef(m)["t:post"]), se = hc(m, "t:post"),
       se_cluster = unname(sqrt(diag(vcovCL(m, cluster = s$g, type = "HC1")))["t:post"]))
}
out$diff_in_disc <- list(tri = did("triangular", 1), uni2 = did("uniform", 2),
                         epa_z = did("epanechnikov", 1, TRUE))

# composed: sp.rd_distribution / sp.rd_distributional_design at 0.1
out$distribution <- {
  s <- cc("y", "x"); q <- unname(quantile(s$y, c(0.2, 0.5, 0.9)))
  s$r <- s$x - 0.1; s$w <- K(s$r / 0.5, "triangular"); s$t <- as.numeric(s$r >= 0)
  f <- s[s$w > 0, ]
  lapply(q, function(v) {
    m <- lm(as.numeric(y <= v) ~ r * t, data = f, weights = w)
    list(at = v, jump = unname(coef(m)["t"]), se = hc(m, "t"), kink = unname(coef(m)["r:t"]))
  })
}

# composed: sp.rd_extrapolate(method="ols") and the tests of
# sp.rd_external_validity at 0.1
out$extrapolate <- {
  s <- cc("y", "x", "z1", "z2"); a <- s[s$x < 0.1, ]; b <- s[s$x >= 0.1, ]
  at <- as.data.frame(t(colMeans(s[, c("z1", "z2")])))
  ft <- function(v) { u <- anova(lm(y ~ z1 + z2, v), lm(y ~ z1 + z2 + x, v)); c(u$F[2], u$`Pr(>F)`[2]) }
  list(effect = unname(predict(lm(y ~ z1 + z2, b), at) - predict(lm(y ~ z1 + z2, a), at)),
       control = ft(a), treated = ft(b), n = c(nrow(a), nrow(b)))
}

# rdlocrand 2.0. rdrandinf() has no covariate adjustment (its covariates=
# choose the window), so the covariates are partialled out by lm() first
lr <- function(p, kernel, stat = "diffmeans", covariates = c("z1", "z2"), vce = "hc2") {
  s <- if (length(covariates)) cc("y", "x", covariates) else cc("y", "x")
  s <- s[s$x >= -0.15 & s$x <= 0.4, ]
  s$e <- if (length(covariates)) unname(resid(lm(reformulate(covariates, "y"), data = s))) else s$y
  r <- quiet(rdrandinf(s$e, s$x, cutoff = 0.1, wl = -0.15, wr = 0.4, p = p, kernel = kernel,
                       statistic = stat, reps = 5, seed = 1))
  list(p = p, kernel = kernel, statistic = stat, covs = I(covariates),
       stat = unname(r$obs.stat), asy = unname(r$asy.pvalue))
}
out$randinf <- list(means = lr(0, "uniform"), ranks = lr(0, "uniform", "ranksum"),
                    ks = lr(0, "uniform", "ksmirnov"),
                    tri = lr(0, "triangular"), linear = lr(1, "uniform"),
                    linear_epan = lr(1, "epan"), plain = lr(0, "uniform", covariates = character()),
                    plain_linear = lr(1, "uniform", covariates = character()))
# windows of sp.rdsensitivity around 0.1
out$sensitivity <- lapply(c(0.1, 0.2, 0.35), function(w) {
  s <- cc("y", "x")
  one <- function(p) { r <- quiet(rdrandinf(s$y, s$x, cutoff = 0.1, wl = 0.1 - w, wr = 0.1 + w,
                                            p = p, reps = 5, seed = 1))
    c(unname(r$obs.stat), unname(r$asy.pvalue)) }
  list(w = w, means = one(0), linear = one(1))
})
# composed: sp.rdwinselect(approx=True, p=1, vce=): rdlocrand 2.0
# stops with an error for approx = TRUE with p = 1
out$winselect <- sapply(c("hc1", "hc2", "hc3"), function(v) sapply(c("uniform", "triangular"), function(k)
  lapply(1:4, function(j) {
    w <- 0.1 + 0.08 * (j - 1)
    s <- cc("x", "z1", "z2"); s$r <- s$x - 0.1; s <- s[abs(s$r) <= w, ]
    s$w <- K(s$r / w, k); s$t <- as.numeric(s$r >= 0)
    n <- c(sum(s$t == 0), sum(s$t == 1)); s <- s[s$w > 0, ]
    z <- sapply(c("z1", "z2"), function(cv) {
      m <- lm(reformulate("r * t", cv), data = s, weights = w)
      abs(coef(m)["t"]) / hc(m, "t", toupper(v)) })
    list(w = w, n = n, z = max(z), variable = c("z1", "z2")[which.max(z)])
  }), simplify = FALSE), simplify = FALSE)

# rdhte 0.2.0. It has no b: with a bandwidth b for the bias, the conventional
# part is the fit at h and the robust part the order-q fit at b
hte <- function(z, h, b, ...) {
  s <- d; f <- if (z == "m") s$m else s$z1
  A <- quiet(rdhte(s$y, s$x, c = 0.1, covs.hte = f, h = h, ...))
  B <- quiet(rdhte(s$y, s$x, c = 0.1, covs.hte = f, h = b, ...))
  list(coef = unname(A$Estimate), bc = unname(B$Estimate.bc), se = unname(B$se.rb),
       vce = A$vce_select)
}
out$rdhte_b <- list(z1 = hte("z1", 0.4, 0.6), m = hte("m", 0.5, 0.4),
                    q3 = hte("z1", 0.4, 0.7, q = 3), epa_hc2 = hte("z1", 0.4, 0.6, kernel = "epa", vce = "hc2"),
                    cluster = hte("z1", 0.4, 0.6, cluster = d$g))
grid <- list(epa = list(kernel = "epa"), epa_q3 = list(kernel = "epa", q = 3),
             q3 = list(q = 3), hc3 = list(vce = "hc3"), hc2 = list(vce = "hc2"), hc0 = list(vce = "hc0"),
             uni_hc3_two = list(kernel = "uni", vce = "hc3", bwselect = "msetwo"),
             p2_q4 = list(p = 2, q = 4), cluster_epa = list(kernel = "epa", cluster = d$g),
             cluster_q3 = list(q = 3, cluster = d$g, bwselect = "certwo"))
bw <- function(f) lapply(grid, function(a) {
  r <- quiet(do.call(rdbwhte, c(list(d$y, d$x, c = 0.1, covs.hte = f), a)))
  as.numeric(t(r$h))
})
out$rdbwhte <- list(z1 = bw(d$z1), group = bw(factor(d$m)))

# RDHonest on a discrete score
a <- read.csv(file.path(fx, "rd_open_discrete.csv"))
out$discrete <- lapply(list(mse = list(opt.criterion = "MSE"), flci = list(opt.criterion = "FLCI"),
                            oci = list(opt.criterion = "OCI"),
                            flci_uni = list(opt.criterion = "FLCI", kern = "uniform"),
                            oci_rot = list(opt.criterion = "OCI", M = "rot")), function(v) {
  v$M <- if (is.null(v$M)) 0.05  # NULL: the rule of thumb of RDHonest
  r <- quiet(do.call(RDHonest, c(list(y ~ age, data = a, cutoff = 18), v)))$coefficients
  list(est = r$estimate, se = r$std.error, bias = r$maximum.bias, h = r$bandwidth, M = r$M,
       lo = r$conf.low, hi = r$conf.high)
})

# rdrobust 4.0.0: tables of fits at a cutoff of 0.1, and with clusters
rr <- function(...) { r <- quiet(rdrobust(d$y, d$x, c = 0.1, masspoints = "off", ...))
  list(h = unname(r$bws[1, 1]), conv = r$coef[1], se_conv = r$se[1], bc = r$coef[2], se_rob = r$se[3]) }
out$bwsens <- lapply(c(0.3, 0.55), function(h) rr(h = h))
out$robust_table <- lapply(c("triangular", "epanechnikov", "uniform"), function(k)
  lapply(1:2, function(p) lapply(c("mserd", "certwo"), function(b)
    c(list(kernel = k, p = p, bwselect = b),
      rr(kernel = k, p = p, bwselect = b, cluster = d$g, vce = "hc1")))))

out$meta <- c(list(R = R.version.string), sapply(c("rdhte", "rdrobust", "rdlocrand", "RDHonest",
  "sandwich", "glmnet"), function(p) as.character(packageVersion(p)), simplify = FALSE))
write_json(out, file.path(fx, "opt27_rd_local_R.json"), digits = I(17), auto_unbox = TRUE)
