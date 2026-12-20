#!/usr/bin/env Rscript
# R side of the sp.qcount seed study: Qtools::rq.counts, M = 200 jittered
# samples, log transformation, floor zeta = 1e-5 (its defaults). Plan and
# margins: test_qcount_seed_mc_equivalence.py (written before this was run).
#
#   Rscript tests/reference_parity/_fixtures/_generate_qcount_seed_mc_R.R
suppressMessages({library(Qtools); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "b7_count_data.csv"))
out <- list(versions = list(R = R.version.string,
                            Qtools = as.character(packageVersion("Qtools")),
                            quantreg = as.character(packageVersion("quantreg"))))
for (q in c(25, 50, 75, 90)) {
  out[[paste0("q", q)]] <- t(sapply(1000 + 100000 * (1:30), function(s) {
    set.seed(s)
    f <- rq.counts(y ~ x1 + x2, data = d, tau = q / 100, M = 200)
    stopifnot(f$Mn == 200)
    c(f$tTable[, "Value"], f$tTable[, "Std. Error"])
  }))
}
write_json(out, file.path(here, "qcount_seed_mc_R.json"), digits = I(17), auto_unbox = TRUE)
