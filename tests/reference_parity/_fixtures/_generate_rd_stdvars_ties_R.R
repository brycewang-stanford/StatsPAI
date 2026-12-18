# Reference values for rdrobust 4.0.0 with stdvars = TRUE on a score with ties.
#
# Two things decide the numbers here, and the seed is chosen so that R itself
# tells each of them apart:
#
#   * the bandwidths are selected on x / s with s = sd(x) of the score sorted
#     ascending. On a grid the last bit of s decides which neighbours are tied,
#     so s computed in another order (here: the order of the file) gives other
#     bandwidths;
#   * after selection the estimate is computed on x / s * s, whose last bit
#     can differ from x. The robust SE then differs from the one of a call
#     that is given the selected h and b.
#
# It also records R's sd() of short vectors in hexadecimal, to check that
# StatsPAI reproduces it bit for bit.
#
# Every column of the CSV is an integer; both languages divide by the same
# power of ten, so they hold the same doubles.
#
# Run from this directory: Rscript _generate_rd_stdvars_ties_R.R
library(rdrobust); library(jsonlite)

draw <- function(seed) {
  set.seed(seed)
  n <- 900
  x_tenths <- round(runif(n, 500, 1000))
  x <- x_tenths / 10
  z_micro <- round((1 + 0.02 * x + rnorm(n)) * 1e6)
  t <- as.integer(runif(n) < ifelse(x >= 75, 0.8, 0.2))
  y_micro <- round((0.03 * x + 0.5 * t + 0.4 * z_micro / 1e6 + rnorm(n)) * 1e6)
  data.frame(y_micro = y_micro, x_tenths = x_tenths, t = t, z_micro = z_micro)
}
rel <- function(a, b) abs(a - b) / abs(b)
apart <- function(d) {
  x <- d$x_tenths / 10; y <- d$y_micro / 1e6
  r <- suppressWarnings(rdrobust(y, x, c = 75, stdvars = TRUE))
  s <- sd(x)  # the order of the file, not sorted
  h_unsorted <- suppressWarnings(
    rdrobust(y / sd(y), x / s, c = 75 / s)$bws[1, 1] * s)
  se_given <- suppressWarnings(
    rdrobust(y, x, c = 75, h = r$bws[1, 1], b = r$bws[2, 1])$se[3, 1])
  c(rel(h_unsorted, r$bws[1, 1]), rel(se_given, r$se[3, 1]))
}
seed <- 0
repeat {
  seed <- seed + 1
  d <- draw(seed)
  g <- apart(d)
  if (all(g > 1e-5)) break
}
write.csv(d, "rd_stdvars_ties.csv", row.names = FALSE)
d <- read.csv("rd_stdvars_ties.csv")
y <- d$y_micro / 1e6; x <- d$x_tenths / 10; z <- d$z_micro / 1e6

pick <- function(r) list(
  coef = unname(r$coef[1, 1]), coef_bc = unname(r$coef[2, 1]),
  se = unname(r$se[1, 1]), se_rb = unname(r$se[3, 1]),
  h = unname(r$bws[1, ]), b = unname(r$bws[2, ]))
specs <- list(
  sharp = list(), fuzzy = list(fuzzy = d$t), covs = list(covs = z),
  p2 = list(p = 2), msetwo = list(bwselect = "msetwo"),
  cerrd = list(bwselect = "cerrd"), nnmatch5 = list(nnmatch = 5),
  masspoints_off = list(masspoints = "off"))
score <- list(); centred <- list()
for (nm in names(specs)) {
  score[[nm]] <- pick(suppressWarnings(do.call(
    rdrobust, c(list(y = y, x = x, c = 75, stdvars = TRUE), specs[[nm]]))))
  centred[[nm]] <- pick(suppressWarnings(do.call(
    rdrobust, c(list(y = y, x = x - 75, c = 0, stdvars = TRUE), specs[[nm]]))))
}
# What R's own calls give when one of the two steps is done otherwise.
s_file <- sd(x)
h_unsorted <- suppressWarnings(
  rdrobust(y / sd(y), x / s_file, c = 75 / s_file)$bws[1, 1] * s_file)
given <- pick(suppressWarnings(rdrobust(
  y, x, c = 75, h = score$sharp$h[1], b = score$sharp$b[1])))

# sd() of short vectors: v = k / 1000 for integer k, lengths 2 to 40.
set.seed(7)
vecs <- lapply(1:300, function(i) sample(-99999:99999, sample(2:40, 1)))
sds <- vapply(vecs, function(k) sprintf("%a", sd(k / 1000)), "")

out <- list(cutoff = 75, score = score, centred = centred,
            unsorted_sd_h = h_unsorted, given_h_b = given,
            sd_sorted_score = sprintf("%a", sd(sort(x))),
            sd_vectors = list(k = vecs, sd_hex = sds),
            `_meta` = list(seed = seed, n = nrow(d),
                           rdrobust_version = as.character(packageVersion("rdrobust")),
                           R = R.version.string,
                           platform = R.version$platform))
write_json(out, "rd_stdvars_ties_R.json", auto_unbox = TRUE, digits = 15, pretty = TRUE)
cat("seed", seed, "wrote rd_stdvars_ties_R.json\n")
