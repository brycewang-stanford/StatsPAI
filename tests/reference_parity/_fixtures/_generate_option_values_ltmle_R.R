# Reference numbers for tests/reference_parity/test_option_values_ltmle_R_parity.py:
# regimes other than always against never. ltmle (GPL-2) as a black box, with
# the conventions of _generate_ltmle_weights_R.R. Run from the repository root.
suppressPackageStartupMessages({ library(ltmle); library(jsonlite) })
fx <- "tests/reference_parity/_fixtures"
d0 <- read.csv(file.path(fx, "teffects_wide.csv"))
pairs <- list("10_01" = list(c(1, 0), c(0, 1)), "01_11" = list(c(0, 1), c(1, 1)),
              "10_00" = list(c(1, 0), c(0, 0)))
out <- list(version = as.character(packageVersion("ltmle")))
for (y in c("Yb", "Y")) for (p in names(pairs)) {
  d <- d0[, c("v", "L0", "A0", "L1", "A1", y)]
  s <- summary(suppressMessages(ltmle(d, Anodes = c("A0", "A1"), Lnodes = "L1",
    Ynodes = y, abar = pairs[[p]], SL.library = NULL, estimate.time = FALSE,
    variance.method = "ic")))$effect.measures
  out[[paste(y, p, sep = "_")]] <- c(s$treatment$estimate, s$control$estimate,
                                     s$ATE$estimate, s$ATE$std.dev)
}
# a regime that reads the history: treat where L is positive
rule <- function(d) cbind(d$L0 > 0, d$L1 > 0) * 1
for (y in c("Yb", "Y")) {
  d <- d0[, c("v", "L0", "A0", "L1", "A1", y)]
  A <- rule(d); zero <- A * 0
  s <- summary(suppressMessages(ltmle(d, Anodes = c("A0", "A1"), Lnodes = "L1",
    Ynodes = y, abar = list(A, zero), SL.library = NULL, estimate.time = FALSE,
    variance.method = "ic")))$effect.measures
  out[[paste(y, "rule", sep = "_")]] <- c(s$treatment$estimate, s$control$estimate,
                                          s$ATE$estimate, s$ATE$std.dev)
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
           file.path(fx, "option_values_ltmle_R.json"))
