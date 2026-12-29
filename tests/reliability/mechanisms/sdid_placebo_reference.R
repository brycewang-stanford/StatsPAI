# R side of sdid_placebo_reference.py: synthdid's placebo SE on each draw.
#
#   Rscript sdid_placebo_reference.R DIR LO HI N
#
# placebo_se() refits the estimator with one control, sample(1:N0)[N0], in
# the treated slot. With one treated unit only N0 refits exist, so each is
# computed once and the 100 draws of set.seed(s) are looked up; on the first
# 25 datasets synthdid_se() itself is run as well, from the same seed.
suppressPackageStartupMessages(library(synthdid))
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; lo <- as.integer(a[2]); hi <- as.integer(a[3]); n <- as.integer(a[4])
N0 <- 20; T0 <- 12; REPS <- 100
Y <- array(readBin(file.path(dir, "panels.bin"), "double", 21 * 18 * n), c(21, 18, n))
out <- matrix(NA_real_, hi - lo + 1, 4 + N0)
for (s in lo:hi) {
  est <- synthdid_estimate(Y[, , s], N0, T0)
  setup <- attr(est, "setup"); opts <- attr(est, "opts"); w <- attr(est, "weights")
  theta <- vapply(1:N0, function(k) {
    ind <- c(setdiff(1:N0, k), k)
    wk <- w; wk$omega <- synthdid:::sum_normalize(w$omega[ind[1:(N0 - 1)]])
    as.numeric(do.call(synthdid_estimate, c(list(Y = setup$Y[ind, ], N0 = N0 - 1, T0 = T0,
      X = setup$X[ind, , , drop = FALSE], weights = wk), opts)))
  }, numeric(1))
  set.seed(s)
  draws <- theta[replicate(REPS, sample(1:N0)[N0])]
  se <- sqrt((REPS - 1) / REPS) * sd(draws)
  direct <- NA
  if (s <= 25) { set.seed(s); direct <- synthdid_se(est, method = "placebo", replications = REPS) }
  out[s - lo + 1, ] <- c(s, as.numeric(est), se, direct, theta)
}
writeBin(as.double(out), file.path(dir, sprintf("r_%d_%d.bin", lo, hi)))
