# rifreg::rifreg(statistic = "gini") with the package as it is, and with the
# stats::integrate it imports replaced by the trapezoid rule on the kinks of the
# empirical Lorenz curve (exact for a piecewise-linear function). Nothing else
# in the package changes, so the difference is its quadrature error.
#   Rscript _generate_rif_gini_tight_R.R      (from this folder)
suppressMessages({library(rifreg); library(jsonlite)})
d <- read.csv("decomp_cps.csv")
fit <- function() as.numeric(
  rifreg(log_wage ~ education + experience, data = d, statistic = "gini")$estimates[, 1])
stock <- fit()
n <- nrow(d); calls <- 0
exact <- function(f, lower, upper, ...) {
  stopifnot(lower == 0, upper == 1)
  calls <<- calls + 1
  g <- (0:n) / n
  # the interpolant ends one rounding error below 1
  v <- f(c(g[-(n + 1)], 1 - 1e-13))
  stopifnot(!anyNA(v))
  list(value = sum(diff(g) * (head(v, -1) + tail(v, -1)) / 2))
}
imports <- parent.env(asNamespace("rifreg"))
unlockBinding("integrate", imports)
assign("integrate", exact, imports)
out <- list(stock = stock, exact = fit(), calls = calls,
            versions = list(R = as.character(getRversion()),
                            rifreg = as.character(packageVersion("rifreg"))))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "rif_gini_tight_R.json")
