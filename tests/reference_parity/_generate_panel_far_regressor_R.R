#!/usr/bin/env Rscript
# Frozen reference: plm's variance components with a Unix timestamp regressor.
# plm drops the raw timestamp without a message (its column is numerically
# collinear with the constant), so the models are fitted on stamp - 1.7e9; only
# the constant depends on the origin.
# Regenerate from the repository root:
#   Rscript tests/reference_parity/_generate_panel_far_regressor_R.R
suppressPackageStartupMessages(library(plm)); library(jsonlite)
fix <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fix, "fixed_effects_far_regressor_data.csv"))
d$stamp <- d$stamp - 1.7e9
d <- d[, c("unit", "wave", "stamp", "x", "y")]
samples <- list(balanced = d, unbalanced = d[-seq(3, nrow(d), 11), ])
out <- list()
for (s in names(samples)) for (e in c("individual", "twoways"))
  for (m in c("swar", "amemiya", "walhus", "nerlove")) {
    # not comparable, see test_panel_re_components_parity.py
    if (s == "unbalanced" && e == "twoways" && m == "nerlove") next
    f <- plm(y ~ stamp + x, samples[[s]], index = c("unit", "wave"),
             model = "random", effect = e, random.method = m)
    out[[paste(s, e, m)]] <- list(coef = unname(coef(f)), se = unname(sqrt(diag(vcov(f)))))
  }
out$provenance <- list(
  r_version = R.version.string, plm_version = as.character(packageVersion("plm")))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           paste0(fix, "panel_far_regressor_R.json"))
