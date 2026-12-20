#!/usr/bin/env Rscript
# R reference for sp.bjs_pretrend_joint: didimputation::did_imputation
# refitted on the cluster resamples that numpy draws
# (bjs_pretrend_boot_draws.json, recorded by _generate_bjs_pretrend_boot_data.py).
# A cluster drawn twice enters as distinct units. The covariance of the leads
# is stats::var over the refits, the statistic the Wald form of the leads on
# the full data, the p-value pchisq. didimputation calls fixest, whose
# demeaning tolerance is tightened from 1e-6 to 1e-11.
#
#   Rscript tests/reference_parity/_fixtures/_generate_bjs_pretrend_boot_R.R
suppressMessages({library(didimputation); library(fixest); library(jsonlite)})
setFixest_nthreads(1); setFixest_notes(FALSE)
setFixest_estimation(fixef.tol = 1e-11, fixef.iter = 1e5)
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "bjs_pretrend_boot_data.csv"))
draws <- fromJSON(file.path(here, "bjs_pretrend_boot_draws.json"))
LEADS <- -3:-1
leads <- function(x) {
  e <- as.data.frame(did_imputation(x, "y", "first", "time", "unit",
                                    horizon = TRUE, pretrends = LEADS))
  e$estimate[match(as.character(LEADS), as.character(e$term))]
}
full <- leads(d)
out <- list(versions = list(R = R.version.string,
                            didimputation = as.character(packageVersion("didimputation")),
                            fixest = as.character(packageVersion("fixest"))),
            leads = LEADS, estimate = full)
for (case in names(draws)) {
  picks <- draws[[case]]$picks; by <- draws[[case]]$cluster
  boot <- t(apply(picks, 1, function(p) {
    parts <- lapply(seq_along(p), function(j) {
      z <- d[d[[by]] == p[j], ]; z$unit <- z$unit + 1000 * j; z
    })
    leads(do.call(rbind, parts))
  }))
  V <- var(boot); W <- drop(full %*% solve(V, full))
  out[[case]] <- list(replicates = boot, cov = V, statistic = W, df = length(LEADS),
                      pvalue = pchisq(W, length(LEADS), lower.tail = FALSE))
}
write_json(out, file.path(here, "bjs_pretrend_boot_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = FALSE)
