# Reference numbers for tests/reference_parity/test_option_values_rd_R_parity.py.
# Packages used as black boxes: rd2d 1.0.0, rdlocrand, rdmulti, rdrobust,
# sandwich. Run from the repository root; reads option_values_rd.csv and
# rd_open_bd.csv.
suppressMessages({
  library(rd2d); library(rdlocrand); library(rdmulti); library(sandwich)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "option_values_rd.csv"))
bd <- read.csv(file.path(fx, "rd_open_bd.csv"))
out <- list(versions = lapply(
  c(rd2d = "rd2d", rdlocrand = "rdlocrand", rdmulti = "rdmulti",
    rdrobust = "rdrobust", sandwich = "sandwich"),
  function(p) as.character(packageVersion(p))))
num <- function(x) unname(as.numeric(x))

# rd2d: the interval selector on each side, the correction scale, two kernels
bb <- c(-0.6, 0, 0.6); b <- cbind(bb, 0.3 * bb)
two <- function(...) {
  r <- suppressWarnings(rd2d(bd$y, cbind(bd$x1, bd$x2), bd$t, b, ...))
  m <- r$main
  lapply(as.list(m[c("estimate.p", "std.err.p", "estimate.q", "std.err.q",
                     "h01", "h02", "h11", "h12")]), num)
}
out$rd2d <- list(
  icerrd = two(bwselect = "icerrd"),
  scalebiascrct = two(scalebiascrct = 0.5),
  epanechnikov = two(kernel = "epa"),
  gaussian = two(kernel = "gau"))

# difference in discontinuities: weighted regression with the kernel weights
kern <- list(
  triangular = function(u) pmax(1 - abs(u), 0),
  uniform = function(u) 0.5 * (abs(u) <= 1),
  epanechnikov = function(u) 0.75 * pmax(1 - u^2, 0))
dd <- list()
for (k in names(kern)) for (p in 1:2) {
  w <- kern[[k]](d$x / 0.5); s <- d[w > 0, ]; s$w <- w[w > 0]
  s$D <- as.numeric(s$x >= 0)
  rhs <- if (p == 1) "D * post * x" else "D * post * (x + I(x^2))"
  m <- lm(as.formula(paste("y ~", rhs)), s, weights = w)
  j <- "D:post"
  dd[[paste0(k, "_p", p)]] <- list(
    est = num(coef(m)[j]),
    hc1 = num(sqrt(vcovHC(m, type = "HC1")[j, j])),
    cluster = num(sqrt(vcovCL(m, cluster = s$g, type = "HC1")[j, j])))
}
out$diff_in_disc <- dd

# window selection with large-sample p-values: kernels, missing covariates
ws <- function(...) {
  r <- rdwinselect(d$x, cbind(z = d$z, zm = d$zm), wmin = 0.1, wstep = 0.05,
                   nwindows = 5, approx = TRUE, quietly = TRUE, ...)
  list(results = unname(as.matrix(r$results)))
}
# windows grown by a number of observations: whether incomplete rows count
# changes the windows themselves
wo <- function(...) {
  r <- rdwinselect(d$x, cbind(z = d$z, zm = d$zm), obsmin = 20, wobs = 8,
                   nwindows = 5, approx = TRUE, quietly = TRUE, ...)
  list(results = unname(as.matrix(r$results)))
}
# (rdlocrand 2.0 stops with "subscript out of bounds" in rdwinselect() when
# kernel= is not uniform or p > 0 and approx = TRUE; the balance test of a
# window is rdrandinf() on the covariate, which runs)
bal <- function(k, p) sapply(c(z = "z", zm = "zm"), function(v)
  sapply(seq(0.1, 0.3, 0.05), function(w) {
    ok <- !is.na(d$z) & !is.na(d$zm)  # as rdwinselect: rows complete in both
    suppressWarnings(rdrandinf(d[[v]][ok], d$x[ok], wl = -w, wr = w, p = p,
      kernel = k, reps = 5, quietly = TRUE))$asy.pvalue
  }))
out$rdwinselect <- list(
  uniform = ws(), dropmissing = ws(dropmissing = TRUE),
  by_count = wo(), by_count_dropmissing = wo(dropmissing = TRUE),
  epanechnikov = unname(bal("epan", 0)), triangular = unname(bal("triangular", 0)),
  epanechnikov_p1 = unname(bal("epan", 1)), uniform_p1 = unname(bal("uniform", 1)))

# cumulative cutoffs and two scores, one bandwidth, three kernels
ms <- list()
for (k in c("tri", "uni", "epa")) {
  r <- suppressWarnings(rdms(Y = d$y, X = d$x, C = c(-0.3, 0.3),
    hmat = matrix(0.3, 2, 2), bmat = matrix(0.3, 2, 2),
    kernelvec = rep(k, 2)))
  zz <- as.numeric(d$x >= 0 & d$x2 >= 0)
  q <- suppressWarnings(rdms(Y = d$y, X = d$x, X2 = d$x2, zvar = zz,
    C = c(0, 0), C2 = c(0.2, 0.5), hmat = matrix(0.6, 2, 2),
    bmat = matrix(0.6, 2, 2), kernelvec = rep(k, 2)))
  cc <- suppressWarnings(rdmc(Y = d$y, X = d$x, C = d$cut,
    hmat = matrix(0.4, 2, 2), bmat = matrix(0.4, 2, 2), kernelvec = rep(k, 2)))
  ms[[k]] <- list(cum_b = num(r$B), cum_v = num(r$V), two_b = num(q$B),
                  two_v = num(q$V), mc_b = num(cc$B), mc_v = num(cc$V))
}
out$rdmulti <- ms
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null"),
           file.path(fx, "option_values_rd_R.json"))
