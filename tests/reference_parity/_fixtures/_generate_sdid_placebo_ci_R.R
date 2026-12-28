# The placebo distribution behind synthdid's placebo standard error, and the
# test and interval read off it, for sp.sdid(ci_method = "placebo").
#
# synthdid 0.0.9 returns the standard deviation of the placebo estimates
# only. Every number here is still its own: each placebo estimate is
# synthdid_estimate() called the way placebo_se() calls it (control k in the
# treated slot, the full fit's weights renormalised as starting values, its
# regularisation constants). The p-value and the interval are then written
# out in base R from their definition, the set of effects a that the placebo
# test does not reject.
#
# Data: tests/r_parity/data/12_sdid.csv (Track A's Proposition 99 replica, 38 controls) and
# did_synth_sdid_panel.csv with one of its five treated units ("u26", 25
# controls). The five-treated panel uses the draws recorded by
# _generate_did_synth_R.R.
#
#   Rscript tests/reference_parity/_fixtures/_generate_sdid_placebo_ci_R.R
suppressPackageStartupMessages({library(synthdid); library(jsonlite)})
fix <- "tests/reference_parity/_fixtures"

placebo_theta <- function(est, ind) {
  setup <- attr(est, "setup"); w <- attr(est, "weights")
  N0 <- length(ind) - (nrow(setup$Y) - setup$N0)
  w$omega <- synthdid:::sum_normalize(w$omega[ind[1:N0]])
  as.numeric(do.call(synthdid_estimate, c(list(Y = setup$Y[ind, ], N0 = N0,
    T0 = setup$T0, X = setup$X[ind, , , drop = FALSE], weights = w), attr(est, "opts"))))
}

# p(a) on both sides of every point where it can change.
invert <- function(tau, w, alpha) {
  p <- function(a) (1 + sum(abs(w) >= abs(tau - a))) / (1 + length(w))
  knots <- sort(c(tau - abs(w), tau + abs(w)))
  keep <- knots[vapply(knots, function(a) p(a + 1e-9 * (tau - a)) > alpha, logical(1))]
  if (1 / (1 + length(w)) > alpha) c(-Inf, Inf) else range(keep)
}

run <- function(df, unit, time, outcome) {
  pm <- panel.matrices(df, unit = unit, time = time, outcome = outcome, treatment = "treated")
  out <- list(controls = rownames(pm$Y)[1:pm$N0])
  for (m in c("sdid", "sc", "did")) {
    est <- switch(m, sdid = synthdid_estimate(pm$Y, pm$N0, pm$T0),
                  sc = sc_estimate(pm$Y, pm$N0, pm$T0), did = did_estimate(pm$Y, pm$N0, pm$T0))
    w <- vapply(1:pm$N0, function(k) placebo_theta(est, c(setdiff(1:pm$N0, k), k)), numeric(1))
    tau <- as.numeric(est)
    out[[m]] <- list(estimate = tau, placebo = w,
      pvalue = (1 + sum(abs(w) >= abs(tau))) / (1 + length(w)),
      ci_05 = invert(tau, w, 0.05), ci_10 = invert(tau, w, 0.10), ci_20 = invert(tau, w, 0.20))
  }
  out
}

p99 <- read.csv("tests/r_parity/data/12_sdid.csv")
p5 <- read.csv(file.path(fix, "did_synth_sdid_panel.csv"))
p1 <- p5[!(p5$unit %in% c("u27", "u28", "u29", "u30")), ]
old <- fromJSON(file.path(fix, "did_synth_R.json"), simplifyVector = TRUE)$panel
res <- list(
  provenance = list(R = R.version.string, synthdid = as.character(packageVersion("synthdid"))),
  prop99 = run(p99, "state", "year", "cigsale"),
  one_of_five = run(p1, "unit", "year", "y"),
  five = lapply(old[c("sdid", "sc", "did")], function(o) {
    w <- o$placebo_theta; tau <- o$estimate
    list(pvalue = (1 + sum(abs(w) >= abs(tau))) / (1 + length(w)),
         ci_05 = invert(tau, w, 0.05), ci_10 = invert(tau, w, 0.10)) }))
write_json(res, file.path(fix, "sdid_placebo_ci_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
