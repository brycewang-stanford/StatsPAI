#!/usr/bin/env Rscript
# Reference numbers for the StatsPAI functions that are built from rdrobust
# fits: sp.rd, sp.rdbalance, sp.rdplacebo, sp.rdbwsensitivity, sp.rdsummary,
# sp.rd_compare, sp.rd_robustness_table, sp.rd_external_validity,
# sp.rd_multi_extrapolate, sp.rd_flex, sp.rd_distributional_design and the
# CDF part of sp.rd_distribution.
#
# Each block calls the reference packages the way the StatsPAI docstring
# describes the computation (a loop of rdrobust fits, a density test, an
# honest interval, a regression of the cutoff-specific effects).
#
#   R_LIBS=~/.statspai-rlib-rd411 Rscript \
#     tests/reference_parity/_fixtures/_generate_rd_closure_rdrobust_R.R
suppressPackageStartupMessages({
  library(rdrobust); library(rddensity); library(RDHonest); library(rdpower)
  library(jsonlite)
})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(HERE, "rd_closure.csv"))

grab <- function(r) list(
  coef = as.numeric(r$coef), se = as.numeric(r$se), pv = as.numeric(r$pv),
  ci_l = as.numeric(r$ci[, 1]), ci_u = as.numeric(r$ci[, 2]),
  h = as.numeric(r$bws[1, ]), b = as.numeric(r$bws[2, ]),
  N = as.numeric(r$N), N_h = as.numeric(r$N_h))
out <- list()

# ---- sp.rd / the headline of sp.rdsummary and sp.rd_compare ---------------
main <- rdrobust(d$y, d$x)
out$main <- grab(main)
h_opt <- main$bws[1, 1]

# ---- sp.rdbalance ---------------------------------------------------------
out$balance <- list(); out$balance_h <- list()
for (z in c("z1", "z2", "z3")) {
  out$balance[[z]] <- grab(rdrobust(d[[z]], d$x))
  out$balance_h[[z]] <- grab(rdrobust(d[[z]], d$x, h = 0.3))
}

# ---- sp.rdplacebo ---------------------------------------------------------
# A placebo cutoff below the true one uses only the untreated side, one above
# it only the treated side.
placebo <- function(cut) {
  s <- if (cut < 0) d[d$x < 0, ] else d[d$x >= 0, ]
  grab(rdrobust(s$y, s$x, c = cut))
}
out$placebo <- list(cutoffs = c(-0.5, -0.25, 0.25, 0.5))
out$placebo$fits <- lapply(out$placebo$cutoffs, placebo)
# The automatic grid: deciles 10, 30, ..., 90 of the score on each side.
qs <- seq(0.1, 0.9, length.out = 5)
auto <- c(quantile(d$x[d$x < 0], qs, type = 7), quantile(d$x[d$x >= 0], qs, type = 7))
out$placebo_auto <- list(cutoffs = as.numeric(auto))
out$placebo_auto$fits <- lapply(out$placebo_auto$cutoffs, placebo)

# ---- sp.rdbwsensitivity ---------------------------------------------------
out$bw_grid <- list(h = c(0.15, 0.25, 0.4, 0.6))
out$bw_grid$fits <- lapply(out$bw_grid$h, function(h) grab(rdrobust(d$y, d$x, h = h)))
auto_h <- seq(0.5 * h_opt, 2 * h_opt, length.out = 7)
out$bw_auto <- list(h = auto_h)
out$bw_auto$fits <- lapply(auto_h, function(h) grab(rdrobust(d$y, d$x, h = h)))

# ---- sp.rdsummary(full = TRUE): density, honest CI, power, selectors ------
dens <- rddensity(X = d$x, c = 0)
out$density <- list(t_jk = dens$test$t_jk, p_jk = dens$test$p_jk)
hon <- RDHonest(y ~ x, data = d, kern = "triangular")
out$honest <- as.list(hon$coefficients[1, c(
  "estimate", "std.error", "maximum.bias", "conf.low", "conf.high",
  "bandwidth", "M")])
pw <- rdpower(data = cbind(d$y, d$x), tau = main$coef[3], plot = FALSE)
out$power <- list(power_rbc = pw$power.rbc, se_rbc = pw$se.rbc, tau = main$coef[3],
                  N_l = pw$sampsi.l, N_r = pw$sampsi.r)
bwall <- rdbwselect(d$y, d$x, all = TRUE)
out$bwselect_all <- list(names = rownames(bwall$bws),
                         h_l = bwall$bws[, 1], h_r = bwall$bws[, 2],
                         b_l = bwall$bws[, 3], b_r = bwall$bws[, 4])

# ---- sp.rd_robustness_table -----------------------------------------------
# A donut of radius r drops the observations with |x - c| <= r.
rob <- list()
for (k in c("triangular", "epanechnikov", "uniform"))
  for (bw in c("mserd", "cerrd", "msetwo"))
    for (p in c(1, 2))
      for (dn in c(0, 0.05)) {
        s <- d[abs(d$x) > dn, ]
        r <- grab(rdrobust(s$y, s$x, p = p, kernel = k, bwselect = bw))
        rob[[length(rob) + 1]] <- c(list(kernel = k, bwselect = bw, p = p, donut = dn), r)
      }
out$robustness <- rob
out$robustness_covs <- grab(rdrobust(d$y, d$x, covs = cbind(d$z1, d$z2), vce = "hc1"))

# ---- sp.rd_external_validity ----------------------------------------------
partial_f <- function(s) {
  a <- anova(lm(y ~ z1 + z2, data = s), lm(y ~ z1 + z2 + x, data = s))
  list(f = a$F[2], p = a$`Pr(>F)`[2])
}
near <- abs(d$x) <= h_opt
ov <- list()
for (z in c("z1", "z2")) {
  loc <- d[[z]][near]; tgt <- d[[z]]
  br <- seq(min(loc, tgt), max(loc, tgt), length.out = 50)
  dens_of <- function(v) {
    h <- hist(v[v >= br[1] & v <= br[50]], breaks = br, plot = FALSE,
              right = FALSE, include.lowest = TRUE)
    h$density
  }
  # The local sample is a subset of the target, so the two samples share
  # values. ks.test's exact p-value conditions on those ties; SciPy's exact
  # p-value is the tie-free one, psmirnov() without `z`. Both are stored.
  ks <- suppressWarnings(ks.test(loc, tgt, exact = TRUE))
  ov[[z]] <- list(
    smd = (mean(loc) - mean(tgt)) / sqrt((var(loc) + var(tgt)) / 2),
    ks = as.numeric(ks$statistic), ks_p_ties = ks$p.value,
    ks_p = as.numeric(psmirnov(ks$statistic, sizes = c(length(loc), length(tgt)),
                               exact = TRUE, lower.tail = FALSE)),
    overlap = sum(pmin(dens_of(loc), dens_of(tgt))) * (br[2] - br[1]),
    local_mean = mean(loc), target_mean = mean(tgt))
}
out$external <- list(
  control = partial_f(d[d$x < 0, ]), treated = partial_f(d[d$x >= 0, ]),
  n_local = sum(near), n_target = nrow(d), h = h_opt, overlap = ov)

# ---- sp.rd_multi_extrapolate ----------------------------------------------
# rdrobust at each cutoff (bias-corrected estimate, robust SE), then a
# regression of the effects on the cutoff; "weighted" uses 1 / se^2.
cuts <- c(-0.6, -0.3, 0, 0.3, 0.6)
fits <- lapply(cuts, function(cc) rdrobust(d$y, d$x, c = cc))
tau <- sapply(fits, function(r) r$coef[3]); se <- sapply(fits, function(r) r$se[3])
ev <- seq(-0.8, 0.8, length.out = 9)
extrap <- function(formula, w = NULL) {
  dd <- data.frame(tau = tau, c = cuts, w = if (is.null(w)) 1 else w)
  m <- lm(formula, data = dd, weights = w)
  p <- predict(m, newdata = data.frame(c = ev), se.fit = TRUE)
  X <- model.matrix(delete.response(terms(m)), data.frame(c = ev))
  vbar <- colMeans(X)
  list(coef = as.numeric(coef(m)), pred = as.numeric(p$fit), se = as.numeric(p$se.fit),
       ate = mean(p$fit), ate_se = sqrt(as.numeric(t(vbar) %*% vcov(m) %*% vbar)))
}
iw <- 1 / se^2; tbar <- sum(iw * tau) / sum(iw); wald <- sum(iw * (tau - tbar)^2)
out$multi <- list(
  cutoffs = cuts, eval = ev, tau = tau, se = se,
  ci_l = sapply(fits, function(r) r$ci[3, 1]), ci_u = sapply(fits, function(r) r$ci[3, 2]),
  linear = extrap(tau ~ c), weighted = extrap(tau ~ c, w = iw),
  polynomial = extrap(tau ~ c + I(c^2) + I(c^3)),
  wald = wald, wald_df = length(cuts) - 1,
  wald_p = pchisq(wald, length(cuts) - 1, lower.tail = FALSE))

# ---- sp.rd_flex with a linear learner -------------------------------------
# (a) outcome residualised on the covariates in the full sample;
# (b) cross-fitted on the five folds stored in the data.
eta_full <- fitted(lm(y ~ z1 + z2 + z3, data = d))
eta_cf <- rep(NA_real_, nrow(d))
for (f in 0:4) {
  m <- lm(y ~ z1 + z2 + z3, data = d[d$fold != f, ])
  eta_cf[d$fold == f] <- predict(m, newdata = d[d$fold == f, ])
}
out$flex <- list(
  full = grab(rdrobust(d$y - eta_full, d$x)),
  crossfit = grab(rdrobust(d$y - eta_cf, d$x)),
  r2_full = 1 - sum((d$y - eta_full)^2) / sum((d$y - mean(d$y))^2),
  r2_crossfit = 1 - sum((d$y - eta_cf)^2) / sum((d$y - mean(d$y))^2))

# ---- sp.rd_distributional_design / sp.rd_distribution (CDF part) ----------
# Jump and kink at the cutoff of P(Y <= y_q | X), y_q the pooled quantile.
probs <- c(0.1, 0.25, 0.5, 0.75, 0.9)
dist <- function(h, kern) {
  yq <- as.numeric(quantile(d$y, probs, type = 7))
  w <- if (kern == "triangular") pmax(0, 1 - abs(d$x) / h) else
    0.75 * pmax(0, 1 - (d$x / h)^2)
  s <- d[w > 0, ]; ww <- w[w > 0]; s$t <- as.numeric(s$x >= 0)
  rows <- lapply(yq, function(v) {
    ind <- as.numeric(d$y <= v)
    lvl <- rdrobust(ind, d$x, h = h, kernel = kern)
    knk <- rdrobust(ind, d$x, h = h, kernel = kern, p = 1, deriv = 1)
    s$ind <- as.numeric(s$y <= v)
    m <- lm(ind ~ x + t + t:x, data = s, weights = ww)
    list(y_q = v, jump = lvl$coef[1], kink = knk$coef[1],
         lm_jump = unname(coef(m)["t"]), lm_kink = unname(coef(m)["x:t"]),
         lm_se_jump = unname(sqrt(diag(vcov(m)))["t"]),
         sum_w = sum(ww), n_w = length(ww))
  })
  list(h = h, kernel = kern, rows = rows)
}
iqr <- as.numeric(diff(quantile(d$x, c(0.25, 0.75), type = 7)))
out$dist <- list(default = dist(iqr, "triangular"), h05 = dist(0.5, "triangular"),
                 epa = dist(0.4, "epanechnikov"))

out$`_meta` <- list(
  generated_by = "_generate_rd_closure_rdrobust_R.R", data = "rd_closure.csv",
  R = R.version.string,
  rdrobust = as.character(packageVersion("rdrobust")),
  rddensity = as.character(packageVersion("rddensity")),
  RDHonest = as.character(packageVersion("RDHonest")),
  rdpower = as.character(packageVersion("rdpower")))
write_json(out, file.path(HERE, "rd_closure_rdrobust_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
cat("wrote rd_closure_rdrobust_R.json\n")
