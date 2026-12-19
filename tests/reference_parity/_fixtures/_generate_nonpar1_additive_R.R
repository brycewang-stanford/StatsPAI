# R references for sp.npadditive on np_kernel_data.csv (150 rows):
# RBF::backf.cl (classical backfitting with local polynomial kernel
# smoothers) and rmargint::margint.cl (classical marginal integration), both
# by Martinez and Salibian-Barrera, both with the Epanechnikov kernel on
# [-1, 1]. Run as black boxes.
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.statspai-rlib-pc-nonpar1 Rscript _generate_nonpar1_additive_R.R
# Writes nonpar1_additive_R.json.
# * backf.cl stops on a relative change; epsilon = 1e-14 runs it to
#   convergence.
# * margint.cl integrates over the sample (Qmeasure = NULL); type "0" is
#   local constant and type "1" local linear in every direction. Its
#   components are not centred at their sample mean (the fixture records
#   them as returned, with mu).
# * point = : predictions of each component at new values.
suppressMessages({library(RBF); library(rmargint); library(jsonlite)})
options(digits = 17, warn = 1)
d <- read.csv("np_kernel_data.csv")
pt <- cbind(a = c(-1, 0, 0.5, 1.2), b = c(0.5, 1.5, 2.5, 3))
bf <- function(h, degree) {
  r <- backf.cl(y ~ a + b, data = d, windows = h, degree = degree,
                epsilon = 1e-14, max.it = 5000, point = pt)
  list(windows = h, degree = degree, alpha = r$alpha, a = r$g.matrix[, 1],
       b = r$g.matrix[, 2], point_a = r$prediction[, 1], point_b = r$prediction[, 2])
}
mi <- function(h, type) {
  r <- margint.cl(y ~ a + b, data = d, windows = h, type = type, point = pt)
  list(windows = h, type = type, mu = r$mu, a = r$g.matrix[, 1], b = r$g.matrix[, 2],
       point_a = r$prediction[, 1], point_b = r$prediction[, 2])
}
out <- list(
  point = list(a = pt[, "a"], b = pt[, "b"]),
  backfit_d0 = bf(c(0.9, 1.2), 0),
  backfit_d1 = bf(c(1.1, 1.4), 1),
  backfit_d2 = bf(c(1.6, 2.0), 2),
  integration_d0 = mi(c(2.4, 3.0), "0"),
  integration_d1 = mi(c(2.4, 3.0), "1"),
  versions = list(R = R.version.string, RBF = as.character(packageVersion("RBF")),
                  rmargint = as.character(packageVersion("rmargint"))))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
      "nonpar1_additive_R.json")
