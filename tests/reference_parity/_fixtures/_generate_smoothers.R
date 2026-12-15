# R stats, KernSmooth and nprobust results for sp.smooth_spline, sp.loess,
# sp.lowess().predict, sp.lpoly(deriv=, bandwidth="dpi") and
# sp.kdensity(bw_method="dpi"). Rscript _generate_smoothers.R (this folder)
suppressMessages({library(KernSmooth); library(nprobust); library(jsonlite)})
options(digits = 17, warn = -1)
d <- read.csv("smooth_basis_data.csv")
out <- list()
at <- c(0.5, 3, 7.5, 12, 20, 36)

# ---- smoothing spline --------------------------------------------------
tight <- list(tol = 1e-13, maxit = 1000)
ss <- function(...) {
  f <- smooth.spline(d$x, d$y, ...)
  list(lambda = f$lambda, spar = f$spar, df = f$df, cv = f$cv.crit,
       pred = predict(f, c(at, -2, 50))$y,
       d1 = predict(f, c(at, -2, 50), deriv = 1)$y,
       d2 = predict(f, at, deriv = 2)$y)
}
out$spline <- list(
  spar = ss(spar = 0.6), spar_weights = ss(spar = 0.6, w = d$w),
  lambda = ss(lambda = 1e-4), all_knots = ss(lambda = 1e-4, all.knots = TRUE),
  knots20 = ss(lambda = 1e-4, nknots = 20), loo = ss(spar = 0.6, cv = TRUE),
  gcv = ss(control.spar = tight), gcv_weights = ss(w = d$w, control.spar = tight),
  df8 = ss(df = 8, control.spar = tight))
out$nknots <- list(n = c(10, 49, 51, 100, 125, 200, 500, 800, 2000, 3200, 10000))
out$nknots$k <- sapply(out$nknots$n, .nknots.smspl)

# ---- loess -------------------------------------------------------------
lo <- function(formula, new, ..., surface = "interpolate", se = TRUE) {
  f <- do.call(loess, list(formula, d, ..., control =
    loess.control(surface = surface, statistics = "exact")))
  r <- list(fitted = unname(fitted(f)[1:12]), pred = unname(predict(f, new)))
  if (se) {
    p <- predict(f, new, se = TRUE)
    r <- c(r, list(se = unname(p$se.fit), sigma = f$s, enp = f$enp, df = p$df))
  }
  r
}
one <- data.frame(x = at)
two <- data.frame(x = at, z = c(-.8, -.4, 0, .3, .6, .9))
out$loess <- list(
  base = lo(y ~ x, one), span3 = lo(y ~ x, one, span = 0.3),
  degree1 = lo(y ~ x, one, span = 0.5, degree = 1),
  degree0 = lo(y ~ x, one, span = 0.4, degree = 0),
  wide = lo(y ~ x, one, span = 1.5), weights = lo(y ~ x, one, weights = d$w),
  direct = lo(y ~ x, one, span = 0.4, surface = "direct"),
  robust = lo(y ~ x, one, span = 0.5, family = "symmetric", se = FALSE),
  robust_weights = lo(y ~ x, one, span = 0.5, family = "symmetric",
                      weights = d$w, se = FALSE),
  two = lo(y ~ x + z, two, span = 0.6, surface = "direct"),
  two_raw = lo(y ~ x + z, two, span = 0.6, degree = 1, normalize = FALSE,
               surface = "direct"),
  three_wide = lo(y ~ x + z + w, cbind(two, w = c(1, 2, 3, 4, 2, 1)), span = 1.8,
                  degree = 1, surface = "direct"),
  two_wide = lo(y ~ x + z, two, span = 1.4, surface = "direct"))
out$vertices <- sort(c(loess(y ~ x, d, span = 0.3)$kd$vert,
                       with(loess(y ~ x, d, span = 0.3)$kd, xi[a != 0])))

# ---- plug-in bandwidths (binned, so on fine grids) ----------------------
fine <- 20001L
out$dpik <- list(
  x = dpik(d$x, gridsize = fine, truncate = FALSE),
  y = dpik(d$y, gridsize = fine, truncate = FALSE),
  z_epan = dpik(d$z, kernel = "epanech", gridsize = fine, truncate = FALSE),
  y_default = dpik(d$y), y_truncated = dpik(d$y, gridsize = fine),
  y_level3 = dpik(d$y, level = 3, gridsize = fine, truncate = FALSE))
np <- read.csv("np_kernel_data.csv")
out$dpill <- list(a = dpill(np$a, np$y, gridsize = fine),
                  b = dpill(np$b, np$y, gridsize = fine),
                  a_default = dpill(np$a, np$y), b_default = dpill(np$b, np$y))

# ---- derivatives of local polynomials -----------------------------------
nd <- function(p, v, h) {
  r <- lprobust(d$y, d$x, eval = c(2, 5, 9, 14), p = p, deriv = v, h = h, b = h,
                kernel = "epa", vce = "hc0")$Estimate
  list(est = unname(r[, "tau.us"]), se = unname(r[, "se.us"]), m = unname(r[, "N"]))
}
out$deriv <- list(p1v1 = nd(1, 1, 3), p2v1 = nd(2, 1, 4), p3v2 = nd(3, 2, 6),
                  p2v0 = nd(2, 0, 4))

out$versions <- list(R = as.character(getRversion()),
                     KernSmooth = as.character(packageVersion("KernSmooth")),
                     nprobust = as.character(packageVersion("nprobust")))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "smoothers_R.json")
