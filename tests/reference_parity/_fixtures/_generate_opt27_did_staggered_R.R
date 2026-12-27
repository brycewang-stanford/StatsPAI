#!/usr/bin/env Rscript
# R staggered 1.2.2 (public functions only): the Callaway-Sant'Anna and
# Sun-Abraham plug-ins at several event times, for
# tests/reference_parity/test_opt27_did_staggered_R_parity.py.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_staggered_R.R
suppressPackageStartupMessages({ library(staggered); library(jsonlite) })
FIX <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(FIX, "staggered_rollout_panel.csv"))
out <- list(version = as.character(packageVersion("staggered")))
for (which in c("cs", "sa")) {
  fn <- if (which == "cs") staggered_cs else staggered_sa
  for (e in 0:2) {
    r <- fn(df = d, i = "unit", t = "time", g = "first_treat", y = "y",
            estimand = "eventstudy", eventTime = e)
    out[[which]][[as.character(e)]] <- list(estimate = r$estimate, se = r$se,
                                            se_neyman = r$se_neyman)
  }
}
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "opt27_did_staggered_R.json"))
