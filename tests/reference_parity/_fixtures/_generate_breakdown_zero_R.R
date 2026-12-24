# regsensitivity's own lower bound at sp.breakdown_frontier's breakdown points
# and at the ones it reports itself (its search stops at tol = 1e-4), for
# tests/reference_parity/test_parts_m2_te_parity.py. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_breakdown_zero_R.R
.libPaths(c(path.expand("~/.statspai-rlib-dec22-bf"), .libPaths()))
suppressPackageStartupMessages(library(regsensitivity))
here <- "tests/reference_parity/_fixtures"
r <- read.csv(file.path(here, "dmp_regsens.csv"))
ref <- jsonlite::fromJSON(file.path(here, "parts_m2_te_R.json"))$rybar
fr <- y ~ x + w1 + w2 + w3
low <- function(x, ry) as.numeric(identified_set(
  regsen_bounds(fr, r, rxbar = x, rybar = ry, cbar = .5))$bmin)
ours <- c(ry1 = 0.8959317081337014, ry2 = 0.6714125722375419)
out <- list(version = as.character(packageVersion("regsensitivity")),
            point = as.list(ours),
            at_ours = list(ry1 = low(ours[["ry1"]], 1), ry2 = low(ours[["ry2"]], 2)),
            at_theirs = list(ry1 = low(ref$breakdown_ry1, 1),
                             ry2 = low(ref$breakdown_ry2, 2)))
writeLines(jsonlite::toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "breakdown_zero_R.json"))
