# Reference values for the scale of the nearest-neighbour distances in
# rdrobust 4.0.0, and for what rdmulti 2.0.0 hands to rdrobust.
#
# The score sits on a grid of 0.001 and the cutoff is 75, so x_j - x_i and
# (x_j - 75) - (x_i - 75) can differ in the last bit. That bit decides
# whether the two neighbours of a grid point are tied, so rdrobust(y, x, c = 75)
# and rdrobust(y, x - 75) are different numbers here. Both are recorded:
# sp.rdrobust has to give the first for c = 75 and the second for the centred
# score, and sp.rdmc / sp.rdms have to give what rdmulti gives.
#
# Every column of the CSV is an integer; both languages divide by the same
# power of ten, so they hold the same doubles (read.csv and pandas do not
# parse every decimal to the same double).
#
# Run from this directory: Rscript _generate_rd_nn_score_scale_R.R
library(rdrobust); library(rdmulti); library(jsonlite)

draw <- function(seed) {
  set.seed(seed)
  n <- 1200
  x_milli <- round(exp(rnorm(n, 4.2, 0.8)) * 1000)
  x <- x_milli / 1000
  z_micro <- round((3 + 0.01 * x + rnorm(n)) * 1e6)
  t <- as.integer(runif(n) < ifelse(x >= 75, 0.8, 0.2))
  y_micro <- round((0.2 * sin(x / 40) + 0.4 * t + 0.3 * z_micro / 1e6 + rnorm(n)) * 1e6)
  g <- ifelse(runif(n) < 0.5, 60L, 90L)
  data.frame(y_micro = y_micro, x_milli = x_milli, t = t, z_micro = z_micro, g = g)
}
gap <- function(d, ...) {
  x <- d$x_milli / 1000; y <- d$y_micro / 1e6
  a <- rdrobust(y, x, c = 75, ...)$bws[1, 1]
  b <- rdrobust(y, x - 75, c = 0, ...)$bws[1, 1]
  abs(a - b) / b
}
# The first seed on which the two calls are clearly apart, sharp and fuzzy.
seed <- 0
repeat {
  seed <- seed + 1
  d <- draw(seed)
  if (gap(d) > 1e-5 && gap(d, fuzzy = d$t) > 1e-5) break
}
write.csv(d, "rd_nn_score_scale.csv", row.names = FALSE)
d <- read.csv("rd_nn_score_scale.csv")
y <- d$y_micro / 1e6; x <- d$x_milli / 1000; z <- d$z_micro / 1e6

pick <- function(r) list(
  coef = unname(r$coef[1, 1]), coef_bc = unname(r$coef[2, 1]),
  se = unname(r$se[1, 1]), se_rb = unname(r$se[3, 1]),
  h = unname(r$bws[1, ]), b = unname(r$bws[2, ]))
specs <- list(
  sharp = list(), fuzzy = list(fuzzy = d$t), covs = list(covs = z),
  fuzzy_covs = list(fuzzy = d$t, covs = z),
  epanechnikov = list(kernel = "epanechnikov"), p2 = list(p = 2),
  msetwo = list(bwselect = "msetwo"), cerrd = list(bwselect = "cerrd"),
  nnmatch5 = list(nnmatch = 5), masspoints_off = list(masspoints = "off"),
  hc1 = list(vce = "hc1"))
score <- list(); centred <- list()
for (nm in names(specs)) {
  score[[nm]] <- pick(do.call(rdrobust, c(list(y = y, x = x, c = 75), specs[[nm]])))
  centred[[nm]] <- pick(do.call(rdrobust, c(list(y = y, x = x - 75, c = 0), specs[[nm]])))
}
multi <- function(r, k) list(
  coefs = unname(as.numeric(r$Coefs))[1:k], coefs_rb = unname(as.numeric(r$B))[1:k],
  var_rb = unname(as.numeric(r$V))[1:k], h = unname(as.numeric(r$H[1, 1:k])))
sink("/dev/null")
ms <- rdms(y, x, c(60, 90))
mc <- rdmc(y, x, d$g)
sink()
out <- list(cutoff = 75, score = score, centred = centred,
            rdms = multi(ms, 2), rdmc = multi(mc, 2), cutoffs = c(60, 90),
            `_meta` = list(seed = seed, n = nrow(d),
                           rdrobust_version = as.character(packageVersion("rdrobust")),
                           rdmulti_version = as.character(packageVersion("rdmulti")),
                           R = R.version.string))
write_json(out, "rd_nn_score_scale_R.json", auto_unbox = TRUE, digits = 15, pretty = TRUE)
cat("seed", seed, "wrote rd_nn_score_scale_R.json\n")
