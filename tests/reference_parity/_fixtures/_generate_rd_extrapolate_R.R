# References for sp.rd_extrapolate(method = "ols") and
# sp.rd_multi_extrapolate(cutoff_var = ).
#
# * rd_extrapolate: lm of the outcome on the covariates in each arm, lm of each
#   covariate on powers of the score, and the sandwich of the stacked system
#   (the bread and scores are read off the lm fits), factor n / (n - 1).
# * rd_multi_extrapolate: nprobust::lprobust at the points of the formula of
#   Cattaneo, Keele, Titiunik and Vazquez-Bare (2021, Section 3.2), with
#   covgrid = TRUE for the covariance of the two fits on the same controls;
#   anova of nested lm for the test of parallel control curves.
#
#   Rscript tests/reference_parity/_fixtures/_generate_rd_extrapolate_R.R
suppressPackageStartupMessages({library(nprobust); library(jsonlite); library(sandwich)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
out <- list()

# ---- linear reweighting -----------------------------------------------------
d <- read.csv(file.path(HERE, "rd_extrapolate.csv"))
n <- nrow(d)
points <- c(-0.75, -0.25, 0, 0.4, 0.9)
reweight <- function(degree) {
  f <- function(v) as.formula(paste(v, "~", paste0("I(x^", 1:degree, ")", collapse = " + ")))
  mt <- lm(w ~ z1 + z2, data = d[d$x >= 0, ]); mc <- lm(w ~ z1 + z2, data = d[d$x < 0, ])
  g1 <- lm(f("z1"), data = d); g2 <- lm(f("z2"), data = d)
  # influence functions of the stacked coefficients, one row per unit
  infl <- function(m, rows) {
    I <- matrix(0, n, length(coef(m)))
    I[rows, ] <- estfun(m) %*% (bread(m) / nobs(m)); I
  }
  IF <- cbind(infl(mt, d$x >= 0), infl(mc, d$x < 0), infl(g1, rep(TRUE, n)), infl(g2, rep(TRUE, n)))
  V <- crossprod(IF) * n / (n - 1)
  at <- data.frame(x = points)
  m1 <- predict(g1, at); m2 <- predict(g2, at)
  delta <- coef(mt) - coef(mc)
  cate <- unname(delta[1] + delta[2] * m1 + delta[3] * m2)
  P <- outer(points, 0:degree, "^")
  J <- cbind(1, m1, m2, -1, -m1, -m2, delta[2] * P, delta[3] * P)
  W <- J %*% V %*% t(J)
  list(cate = cate, se = unname(sqrt(diag(W))), ate = mean(cate), ate_se = sqrt(mean(W)))
}
out$reweight <- list(points = points, degree1 = reweight(1), degree2 = reweight(2))

# ---- constant bias ----------------------------------------------------------
s <- d
lo <- -0.4; hi <- 0.5
pts <- c(-0.2, 0, 0.1, 0.3, 0.5)
two <- function(h) {
  lp <- function(rows, at) {
    a <- list(y = s$y[rows], x = s$x[rows], eval = at, kernel = "tri", covgrid = TRUE)
    if (is.null(h)) a$bwselect <- "mse-dpi" else a$h <- h
    do.call(lprobust, a)
  }
  tr <- lp(s$cutoff == lo & s$x >= lo, pts)
  lc <- lprobust(y = s$y[s$cutoff == lo & s$x < lo], x = s$x[s$cutoff == lo & s$x < lo],
                 eval = lo, kernel = "tri", h = h, bwselect = if (is.null(h)) "mse-dpi" else NULL)
  hc <- lp(s$cutoff == hi & s$x < hi, c(lo, pts))
  C <- cbind(1, -diag(length(pts)))
  one <- function(v, se, cov) {
    tau <- tr$Estimate[, v] - hc$Estimate[-1, v] - (lc$Estimate[1, v] - hc$Estimate[1, v])
    V <- tr[[cov]] + lc$Estimate[1, se]^2 + C %*% hc[[cov]] %*% t(C)
    list(tau = unname(tau), se = unname(sqrt(diag(V))), ate = mean(tau), ate_se = sqrt(mean(V)),
         bias = unname(lc$Estimate[1, v] - hc$Estimate[1, v]),
         bias_se = unname(sqrt(lc$Estimate[1, se]^2 + hc$Estimate[1, se]^2)))
  }
  list(us = one("tau.us", "se.us", "cov.us"), rb = one("tau.bc", "se.rb", "cov.rb"),
       h_treated = unname(tr$Estimate[, "h"]), h_control = unname(hc$Estimate[-1, "h"]))
}
b <- s[s$x < lo, ]; b$g <- b$cutoff == hi
a <- anova(lm(y ~ g + x + I(x^2), data = b), lm(y ~ g * (x + I(x^2)), data = b))
out$two_cutoffs <- list(points = pts, fixed_h = c(h = 0.35, two(0.35)), mse = two(NULL),
                        parallel = list(f = a$F[2], p = a$`Pr(>F)`[2], n = nrow(b)))
out$`_meta` <- list(generated_by = "_generate_rd_extrapolate_R.R",
                    data = "rd_extrapolate.csv", R = R.version.string,
                    nprobust = as.character(packageVersion("nprobust")),
                    sandwich = as.character(packageVersion("sandwich")))
write_json(out, file.path(HERE, "rd_extrapolate_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
