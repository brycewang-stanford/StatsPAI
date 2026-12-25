# More options of the RD functions that no comparison had used (2026-12-25).
# Data: rd_iv_hte.csv, rd_iv_kink.csv, rd_open_bd.csv.
# Run: Rscript _generate_option_gaps_rd2_R.R
# rdrobust 4.0.0, rd2d 1.0.0, RDHonest 1.0.1, rdlocrand 2.0, rddensity 2.6,
# nprobust 1.0.0 as black boxes.
suppressMessages({
  library(rdrobust); library(rd2d); library(RDHonest); library(rdlocrand)
  library(rddensity); library(nprobust); library(jsonlite)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "rd_iv_hte.csv")); y <- d$y; x <- d$x
kink <- read.csv(file.path(here, "rd_iv_kink.csv"))
bd <- read.csv(file.path(here, "rd_open_bd.csv"))
quiet <- function(e) { r <- NULL; invisible(capture.output(r <- suppressWarnings(e))); r }
flat <- function(m) unname(as.numeric(t(m)))
kern <- c(triangular = "tri", epanechnikov = "epa", uniform = "uni")
rules <- c("mserd", "msetwo", "msesum", "msecomb1", "msecomb2", "cerrd", "certwo",
           "cersum", "cercomb1", "cercomb2")
out <- list()

for (k in names(kern)) for (r in rules) {
  key <- paste(k, r, sep = "_")
  out$bw[[key]] <- flat(quiet(rdbwselect(y, x, bwselect = r, kernel = kern[[k]]))$bws)
  out$bw2[[key]] <- flat(quiet(rdbwselect(y, x, c = 0.1, p = 2, bwselect = r,
    kernel = kern[[k]], vce = "hc1", masspoints = "off"))$bws)
}
for (k in names(kern)) for (p in 1:2) {
  r <- quiet(rdrobust(kink$y, kink$x, deriv = 1, p = p, kernel = kern[[k]], h = 0.5,
                      vce = "hc1", level = 90))
  out$kink[[paste(k, p, sep = "_")]] <- list(coef = unname(r$coef[, 1]),
    se = unname(r$se[, 1]), ci = flat(r$ci))
  r <- quiet(rdrobust(kink$y, kink$x, deriv = 1, p = p, kernel = kern[[k]], vce = "hc1",
                      level = 90))
  out$kink_auto[[paste(k, p, sep = "_")]] <- list(coef = unname(r$coef[, 1]),
    se = unname(r$se[, 1]), ci = flat(r$ci), h = r$bws[1, 1])
}

b <- cbind(c(0, 0, 0), c(-0.5, 0, 0.5))
X <- cbind(bd$x1, bd$x2)
bw <- function(...) {
  r <- quiet(rdbw2d(bd$y, X, bd$t, b, ...))
  as.list(as.data.frame(r$bws))
}
for (r in c("mserd", "msetwo", "cerrd", "certwo", "imserd", "imsetwo", "icerrd",
            "icertwo")) out$rd2d_rule[[r]] <- bw(bwselect = r)
for (k in c("tri", "epa", "uni", "gau")) for (m in c("dpi", "rot"))
  out$rd2d_kernel[[paste(k, m, sep = "_")]] <- bw(kernel = k, method = m)
for (v in c("hc0", "hc1", "hc2", "hc3")) out$rd2d_vce[[v]] <- bw(vce = v)
for (m in c("check", "adjust", "off")) out$rd2d_mass[[m]] <- bw(masspoints = m)
out$rd2d_p2 <- bw(p = 2)
out$rd2d_deriv <- bw(p = 2, deriv = c(1, 0))
out$rd2d_scale <- bw(scaleregul = 0, scalebiascrct = 0.5)

# a nearly linear outcome without regularisation: the plug-ins leave the data
D <- sapply(1:3, function(k) sqrt((bd$x1 - b[k, 1])^2 + (bd$x2 - b[k, 2])^2) *
              ifelse(bd$t == 1, 1, -1))
set.seed(4)
for (i in 1:3) {
  v <- round(rnorm(nrow(bd)) + bd$x1 + 0.2 * bd$x2, 6)
  out$cap_y[[i]] <- v
  for (r in c("mserd", "msetwo", "cerrd", "imsetwo", "imserd")) {
    key <- paste(i, r, sep = "_")
    out$cap_location[[key]] <- as.list(as.data.frame(
      quiet(rdbw2d(v, X, bd$t, b, bwselect = r, scaleregul = 0))$bws))
    out$cap_distance[[key]] <- as.list(as.data.frame(
      quiet(rdbw2d.distance(v, D, b = b, bwselect = r, scaleregul = 0))$bws))
  }
}

grab <- function(r) as.list(r$coefficients[c("estimate", "std.error",
  "maximum.bias", "conf.low", "conf.high", "bandwidth", "M", "p.value")])
for (k in c("triangular", "epanechnikov", "uniform"))
  for (o in c("MSE", "FLCI", "OCI")) for (s in c("H", "T"))
    out$honest[[paste(k, o, s, sep = "_")]] <-
      grab(quiet(RDHonest(y ~ x, data = d, M = 2, kern = k, opt.criterion = o,
                          sclass = s, alpha = 0.1)))

for (s in c("diffmeans", "ksmirnov", "ranksum")) for (w in c(0.1, 0.2, 0.4)) {
  r <- quiet(rdrandinf(y, x, wl = -w, wr = w, statistic = s, reps = 20, seed = 1))
  out$randinf[[paste(s, w, sep = "_")]] <- list(stat = unname(r$obs.stat),
    p = unname(r$asy.pvalue))
}
r <- quiet(rdrandinf(y, x, wl = -0.2, wr = 0.2, statistic = "all", reps = 20, seed = 1))
out$randinf_all <- list(stat = flat(r$obs.stat), p = flat(r$asy.pvalue))

for (n in c(10, 20, 30)) {
  r <- quiet(rddensity(x, binoN = n))
  out$binoN[[as.character(n)]] <- list(left = r$bino$LeftWindow, right = r$bino$RightWindow,
    n_left = r$bino$LeftN, n_right = r$bino$RightN, p = r$bino$pval)
}
for (s in c("mse-dpi", "mse-rot", "imse-dpi", "imse-rot", "ce-rot"))
  for (k in c("epa", "tri", "uni", "gau")) {
    r <- quiet(lprobust(y, x, eval = c(-0.5, 0, 0.5), bwselect = s, kernel = k))
    out$lprobust[[paste(k, s, sep = "_")]] <- as.list(as.data.frame(r$Estimate))
  }
out[["_meta"]] <- list(R = R.version.string)
write_json(out, file.path(here, "option_gaps_rd2_R.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE)
