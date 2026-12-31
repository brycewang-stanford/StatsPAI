# The kink design under every vce of R rdrobust, called as a black box.
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_vce.R 4.0.0
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_vce.R 4.1.4 LIB
# LIB is a library holding that release. Data: _generate_rkd_release.R.
# Writes rkd_vce_R_<release>.csv. "default" names no vce at all.
a <- commandArgs(TRUE)
if (length(a) > 1) .libPaths(c(a[2], .libPaths()))
suppressMessages(library(rdrobust))
stopifnot(packageVersion("rdrobust") == a[1])
fx <- "tests/reference_parity/_fixtures"
data <- list(small = list(read.csv(file.path(fx, "rkd_release_small.csv")), 0),
             messy = list(read.csv(file.path(fx, "rkd_default_order.csv"), na.strings = ""), 0.25),
             clean = list(read.csv(file.path(fx, "rd_iv_kink.csv")), 0))
out <- list()
for (k in names(data)) for (f in c("sharp", "fuzzy")) for (g in c("iid", "cluster"))
  for (v in c("default", "nn", "hc0", "hc1", "hc2", "hc3")) for (s in c("auto", "h")) {
  d <- data[[k]][[1]]
  b <- list(y = d$y, x = d$x, c = data[[k]][[2]], deriv = 1)
  if (v != "default") b$vce <- v
  if (s == "h") b$h <- .6
  if (f == "fuzzy") b$fuzzy <- d$t
  if (g == "cluster") b$cluster <- d$g
  m <- suppressWarnings(suppressMessages(do.call(rdrobust, b)))
  q <- c(m$bws[1, 1], m$bws[2, 1], m$coef[c(1, 3)], m$se[c(1, 3)], m$pv[c(1, 3)], m$ci[1, ], m$ci[3, ])
  out[[length(out) + 1]] <- c(k, paste(f, g, v, s, sep = "_"), sprintf("%.17g", q))
}
r <- as.data.frame(do.call(rbind, out))
names(r) <- c("data", "cell", "h", "b", "conv", "robust", "se_conv", "se_robust", "pv_conv",
              "pv_robust", "ll_conv", "ul_conv", "ll_robust", "ul_robust")
write.csv(r, file.path(fx, paste0("rkd_vce_R_", a[1], ".csv")), row.names = FALSE, quote = FALSE)
