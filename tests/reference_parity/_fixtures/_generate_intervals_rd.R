# p-values and 95% / 90% limits that R rdrobust prints for its three rows
# (conventional, bias-corrected, robust), and rdd::DCdensity's z test, for
# test_intervals_rd_parity.py.
# Data: rd_weights_data.csv. Run from this folder:
#   Rscript _generate_intervals_rd.R
suppressPackageStartupMessages(library(rdrobust))
source("_intervals_dump.R")
d <- read.csv("rd_weights_data.csv")
cat("rdrobust", as.character(packageVersion("rdrobust")), "\n")
put <- function(spec, ...) {
  a <- rdrobust(d$y, d$x, level = 95, ...)
  b <- rdrobust(d$y, d$x, level = 90, ...)
  for (i in 1:3) {
    iv_row(spec, c("conventional", "bias_corrected", "robust")[i], a$coef[i], a$se[i],
           a$pv[i], a$ci[i, 1], a$ci[i, 2], b$ci[i, 1], b$ci[i, 2])
  }
}

put("nn")
put("hc1", vce = "hc1")
put("hc3", vce = "hc3")
put("cluster", vce = "cr1", cluster = d$cl)
put("weights", weights = d$w)
put("p2_covs", p = 2, covs = d$z1)
put("fuzzy", fuzzy = d$d)
put("kink", deriv = 1, p = 2)
put("manual", h = 0.4)
iv_write("intervals_rd_R.csv")
