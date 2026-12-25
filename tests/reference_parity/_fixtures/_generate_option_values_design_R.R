# rosenbaum_mstat(bound = , scale_quantile = ), informed_sensitivity(scale_quantile = )
# (test_option_values_design_R_parity.py). senstrat.
#   cd tests/reference_parity/_fixtures; Rscript _generate_option_values_design_R.R
suppressPackageStartupMessages({library(senstrat); library(jsonlite)})
v <- function(p) as.character(packageVersion(p))
out <- list(versions = list(senstrat = v("senstrat")))
d <- read.csv("rosenbaum_mstat_data.csv")
for (ds in c("sets", "triples")) for (lam in c(0.5, 0.8)) for (g in c(1.3, 2)) {
  s <- d[d$design == ds, ]
  sc <- senstrat::mscores(s$y, s$z, s$mset, inner = 0, trim = 3, lambda = lam)
  r <- senstrat(sc, s$z, s$mset, gamma = g, detail = TRUE)
  out$cases[[length(out$cases) + 1]] <- list(design = ds, lambda = lam, gamma = g,
    separable = as.numeric(r$Separable), taylor = as.numeric(r$LinearBoundResult))
}
# scores of the primary and of a second outcome (here the first one reversed)
s <- d[d$design == "triples", ]
out$scores <- lapply(list(y = s$y, u = rev(s$y)), function(o)
  senstrat::mscores(o, s$z, s$mset, inner = 0.2, trim = 2.5, lambda = 0.8))
write_json(out, "option_values_design_R.json", digits = NA, auto_unbox = TRUE)
