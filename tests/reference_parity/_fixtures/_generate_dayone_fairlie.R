#!/usr/bin/env Rscript
# R side of sp.fairlie: CRAN fairlieR on two groups of the same size, where
# every observation has a partner and nothing is drawn at random. From the
# repository root:
#
#   Rscript tests/reference_parity/_fixtures/_generate_dayone_fairlie.R
lib <- Sys.getenv("DAYONE_RLIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
library(fairlieR)
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "dayone_fairlie.csv"))
out <- do.call(rbind, lapply(0:1, function(r) {
  o <- fairlieR(y ~ x1 + x2 + x3, d, "g", base_group = 0, reference = r,
                reps = 2, seed = 1, verbose = FALSE)
  data.frame(reference = r, variable = o$Variable,
             coef = sprintf("%.17g", o$Coef), se = sprintf("%.17g", o$Std.Err))
}))
out$version <- as.character(packageVersion("fairlieR"))
write.csv(out, file.path(here, "dayone_fairlie_R.csv"), row.names = FALSE, quote = FALSE)
