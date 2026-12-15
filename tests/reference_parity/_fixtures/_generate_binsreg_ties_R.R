# R reference for the default bins of sp.binscatter(method = "binsreg"):
# binsreg 2.2, run from this folder after _generate_binsreg_ties_data.py.
suppressMessages(library(binsreg))
d <- read.csv("binsreg_ties.csv")
out <- NULL
for (v in c("unit", "normal", "large", "small", "coarse")) {
  for (J in c(28, 33, 40, 50)) {
    b <- suppressWarnings(binsreg(d$y, d[[v]], nbins = J, dots = c(0, 0),
                                  ci = c(1, 1), vce = "HC1", noplot = TRUE))
    g <- b$data.plot[[1]]
    k <- g$data.bin
    n <- table(cut(d[[v]], c(k$left.endpoint, tail(k$right.endpoint, 1)),
                   include.lowest = TRUE))
    out <- rbind(out, data.frame(x = v, spec = J, bin = seq_along(n),
      n = as.integer(n), xbar = g$data.dots$x, dot = g$data.dots$fit,
      lo = g$data.ci$ci.l, hi = g$data.ci$ci.r))
  }
}
write.csv(format(out, digits = 16, trim = TRUE), "binsreg_ties_R.csv",
          row.names = FALSE, quote = FALSE)
cat("binsreg", as.character(packageVersion("binsreg")), R.version.string, "\n")
