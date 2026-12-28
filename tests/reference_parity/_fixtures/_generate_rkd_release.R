# The kink design under three releases of R rdrobust, called as a black box.
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_release.R 4.0.0
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_release.R 4.1.1 LIB
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_release.R 4.1.4 LIB
# LIB is a library holding that release (4.1.1 is in the CRAN archive). Each run
# writes rkd_release_R_<release>.csv; the first also writes rkd_release_small.csv,
# the one of 150 samples of 400 rows whose bandwidth the releases move most.
a <- commandArgs(TRUE)
if (length(a) > 1) .libPaths(c(a[2], .libPaths()))
suppressMessages(library(rdrobust))
stopifnot(packageVersion("rdrobust") == a[1])
fx <- "tests/reference_parity/_fixtures"
small <- file.path(fx, "rkd_release_small.csv")
if (a[1] == "4.0.0") {
  set.seed(15); n <- 400
  x <- rnorm(n, .2, 1)
  t <- .5 * x + 1.5 * pmax(x, 0) + rnorm(n, 0, .3)
  y <- .8 * t + sin(x) + rnorm(n, 0, .5)
  g <- rep(1:40, 10)
  write.csv(format(data.frame(y, x, t, g), digits = 17), small, row.names = FALSE, quote = FALSE)
}
data <- list(small = list(read.csv(small), 0),
             messy = list(read.csv(file.path(fx, "rkd_default_order.csv"), na.strings = ""), 0.25),
             clean = list(read.csv(file.path(fx, "rd_iv_kink.csv")), 0))
specs <- list(auto = list(), p1 = list(p = 1), p3 = list(p = 3), h = list(h = .6),
              uni = list(kernel = "uni"), p4h = list(p = 4, h = .9))
out <- list()
for (k in names(data)) for (f in c("sharp", "fuzzy")) for (v in c("hc1", "cluster")) for (s in names(specs)) {
  d <- data[[k]][[1]]
  b <- c(list(y = d$y, x = d$x, c = data[[k]][[2]], deriv = 1, vce = "hc1"), specs[[s]])
  if (f == "fuzzy") b$fuzzy <- d$t
  if (v == "cluster") b$cluster <- d$g
  m <- suppressWarnings(suppressMessages(do.call(rdrobust, b)))
  q <- c(m$bws[1, 1], m$bws[2, 1], m$coef[c(1, 3)], m$se[c(1, 3)], m$pv[c(1, 3)], m$ci[1, ], m$ci[3, ])
  out[[length(out) + 1]] <- c(k, paste(f, v, s, sep = "_"), sprintf("%.17g", q))
}
r <- as.data.frame(do.call(rbind, out))
names(r) <- c("data", "cell", "h", "b", "conv", "robust", "se_conv", "se_robust", "pv_conv",
              "pv_robust", "ll_conv", "ul_conv", "ll_robust", "ul_robust")
write.csv(r, file.path(fx, paste0("rkd_release_R_", a[1], ".csv")), row.names = FALSE, quote = FALSE)
