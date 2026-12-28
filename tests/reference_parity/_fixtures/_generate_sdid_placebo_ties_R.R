# synthdid 0.0.9 on an integer panel whose Frank-Wolfe gradients tie.
#
# synthdid moves at each step towards the unit with the smallest gradient and
# stops before convergence. On this panel two units have the same gradient up
# to rounding, so the order in which the controls are listed decides the path,
# and the answer. The script refits estimate and placebo estimates under 40
# orders of the controls and stores the range of each: what the program itself
# determines on these data. The first order is alphabetical.
#
#   Rscript tests/reference_parity/_fixtures/_generate_sdid_placebo_ties_R.R
suppressPackageStartupMessages({library(synthdid); library(jsonlite)})
fix <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(fix, "sdid_placebo_ties_panel.csv"))
pm <- panel.matrices(df, unit = "u", time = "t", outcome = "y", treatment = "d")

placebo_theta <- function(est, ind) {
  setup <- attr(est, "setup"); w <- attr(est, "weights")
  n0 <- length(ind) - 1
  w$omega <- synthdid:::sum_normalize(w$omega[ind[1:n0]])
  as.numeric(do.call(synthdid_estimate, c(list(Y = setup$Y[ind, ], N0 = n0,
    T0 = setup$T0, X = setup$X[ind, , , drop = FALSE], weights = w), attr(est, "opts"))))
}

N0 <- pm$N0
controls <- sort(rownames(pm$Y)[1:N0])
one <- function(order) {
  Y <- pm$Y[c(order, rownames(pm$Y)[N0 + 1]), ]
  est <- synthdid_estimate(Y, N0, pm$T0)
  w <- vapply(1:N0, function(k) placebo_theta(est, c(setdiff(1:N0, k), k)), numeric(1))
  c(as.numeric(est), w[match(controls, order)])
}
set.seed(29)
fits <- sapply(1:40, function(b) one(if (b == 1) controls else sample(controls)))
res <- list(
  provenance = list(R = R.version.string, synthdid = as.character(packageVersion("synthdid"))),
  controls = controls, orders = ncol(fits),
  estimate = range(fits[1, ]),
  placebo_min = apply(fits[-1, ], 1, min), placebo_max = apply(fits[-1, ], 1, max))
write_json(res, file.path(fix, "sdid_placebo_ties_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
