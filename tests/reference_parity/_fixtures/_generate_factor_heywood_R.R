# factanal() with one and with many starts, and with a lower bound of 1e-6.
# Run from tests/reference_parity/_fixtures: Rscript _generate_factor_heywood_R.R
library(jsonlite)
d <- read.csv("factor_heywood_data.csv")
out <- list(version = R.version.string)
for (s in unique(d$design)) {
  x <- d[d$design == s, paste0("x", 1:7)]
  for (lo in c(0.005, 0.05, 1e-6)) for (ns in c(1, 60)) {
    # optim's default tolerance (factr = 1e7) leaves 1e-5 in the
    # uniquenesses; the tightest one that its line search survives is kept
    m <- NULL
    for (f in c(1e1, 1e2, 1e3, 1e4, 1e5, 1e6)) {
      set.seed(1)
      m <- tryCatch(
        factanal(x, 3, rotation = "none",
                 control = list(nstart = ns, lower = lo,
                                opt = list(factr = f, maxit = 10000))),
        error = function(e) NULL)
      if (!is.null(m)) break
    }
    if (is.null(m)) next
    key <- paste0("d", s, "_lower", format(lo, scientific = FALSE), "_n", ns)
    out[[key]] <- list(factr = f, uniqueness = unname(m$uniquenesses),
                       loadings = unname(unclass(m$loadings)[, ]),
                       criterion = unname(m$criteria["objective"]))
  }
}
write_json(out, "factor_heywood_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
