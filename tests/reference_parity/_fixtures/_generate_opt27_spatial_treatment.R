# Reference numbers for tests/reference_parity/test_opt27_spatial_treatment_R_parity.py.
# Composed: distances from s2 (great circle on a sphere) or stats::dist, ring
# means from stats::weighted.mean over the (unit, candidate) pairs of Pollmann's
# Equation 3, a control pair weighing p / (1 - p).
# Run from the repository root: Rscript <this file>
suppressMessages({library(s2); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
U <- read.csv(file.path(fx, "spatial_treatment_units.csv"))
L <- read.csv(file.path(fx, "spatial_treatment_locations.csv"))
bins <- c(0, 0.05, 0.10, 0.15)
RADIUS <- c(km = 6371.0088, mi = 3958.7613)
out <- list(s2 = as.character(packageVersion("s2")))
for (g in 1:2) for (metric in c("euclidean", "km", "mi")) {
  u <- U[U$design == g, ]; l <- L[L$design == g, ]
  if (metric == "euclidean") {
    D <- as.matrix(dist(rbind(as.matrix(u[, c("x", "y")]), as.matrix(l[, c("x", "y")]))))
    D <- D[seq_len(nrow(u)), nrow(u) + seq_len(nrow(l))]
    e <- bins
  } else {                                 # x is a latitude, y a longitude
    D <- s2_distance_matrix(s2_lnglat(u$y, u$x), s2_lnglat(l$y, l$x), radius = RADIUS[[metric]])
    e <- bins * 111
  }
  W <- matrix(l$W == 1, nrow(u), nrow(l), byrow = TRUE)
  P <- matrix(l$p, nrow(u), nrow(l), byrow = TRUE)
  Y <- matrix(u$Y, nrow(u), nrow(l))
  for (kernel in c("bin", "triangular")) for (each in c(FALSE, TRUE)) {
    est <- sapply(1:3, function(k) {
      w <- if (kernel == "bin") (D > e[k] | (k == 1 & D == e[k])) & D <= e[k + 1] else
        pmax(0, 1 - abs(D - (e[k] + e[k + 1]) / 2) / (e[k + 1] - e[k]))
      w <- matrix(as.numeric(w), nrow(D))
      if (each) w <- t(t(w) / pmax(colSums(w), 1e-300))
      weighted.mean(Y[W], w[W]) - weighted.mean(Y[!W], (w * P / (1 - P))[!W])
    })
    out[[paste(g, metric, kernel, each, sep = ".")]] <- est
  }
}
write_json(out, file.path(fx, "opt27_spatial_treatment_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
