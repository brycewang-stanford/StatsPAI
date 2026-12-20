#!/usr/bin/env Rscript
# quantreg::rq.fit.br on the jittered samples of sp.qcount
# (qcount_jitter_draws.csv): one row of (constant, x1, x2) per sample.
#
#   Rscript tests/reference_parity/_fixtures/_generate_qcount_jitter_R.R
suppressMessages({library(quantreg); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "b7_count_data.csv"))
U <- as.matrix(read.csv(file.path(here, "qcount_jitter_draws.csv"), header = FALSE))
out <- list(R = R.version.string, quantreg = as.character(packageVersion("quantreg")))
for (q in c(25, 50, 75, 90)) {
  out[[paste0("q", q)]] <- t(sapply(seq_len(ncol(U)), function(r) {
    w <- log(pmax(d$y + U[, r] - q / 100, 1e-5))
    suppressWarnings(unname(rq.fit.br(cbind(1, d$x1, d$x2), w, tau = q / 100)$coefficients))
  }))
}
write_json(out, file.path(here, "qcount_jitter_R.json"), digits = I(17), auto_unbox = TRUE)
