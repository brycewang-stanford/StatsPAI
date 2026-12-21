# R references for the DMP regression sensitivity of
# sp.breakdown_frontier(data=...) (2026-12-22): regsensitivity 0.3.1 (CRAN,
# MIT; Mike Nguyen's R port of the Diegert-Masten-Poirier Stata module),
# default analysis "dmp" with rybar = Inf. Same cases as
# _generate_dmp_Stata.do, plus the lower bound clow on control endogeneity
# that only the R port exposes.
# Run from tests/reference_parity/_fixtures:
#   Rscript _generate_dmp_R.R
# regsensitivity is read from a private library (~/.statspai-rlib-dec22-bf).
.libPaths(c(path.expand("~/.statspai-rlib-dec22-bf"), .libPaths()))
suppressPackageStartupMessages({ library(regsensitivity); library(jsonlite) })

d <- read.csv("dmp_regsens.csv")
d$g <- factor(d$g)
w1 <- c("w1", "w2", "w3")
fA <- y ~ x + w1 + w2 + w3 + w0 + g
fC <- y2 ~ x + w1 + w2 + w3 + w0 + g
fE <- y ~ x + w1 + w2 + w3

ss <- function(r) {
  s <- r$summary_stats
  setNames(as.list(s[[2]]), s[[1]])
}
bf <- function(r) {
  f <- breakdown_frontier(r)
  list(index = f[[1]], breakdown = f$breakdown)
}
bd <- function(r) {
  b <- identified_set(r)
  list(rxbar = b$rxbar, cbar = b$cbar, lower = b$bmin, upper = b$bmax,
       breakdown = breakdown_point(r))
}

out <- list()
out$A_bf <- bf(regsen_breakdown(fA, d, compare = w1, cbar = seq(0, 1, 0.1)))
out$A_summary <- ss(regsen_breakdown(fA, d, compare = w1))
for (c in c(1, 0.5, 0)) {
  out[[paste0("A_bounds_c", sub(".", "p", c, fixed = TRUE))]] <-
    bd(regsen_bounds(fA, d, compare = w1, rxbar = seq(0, 1.5, 0.1), cbar = c))
}
out$C_bf <- bf(regsen_breakdown(fC, d, compare = w1, cbar = c(0, 0.3, 0.6, 1)))
for (c in c(1, 0.4)) {
  tag <- sub(".", "p", c, fixed = TRUE)
  out[[paste0("D_lb_c", tag)]] <- bf(regsen_breakdown(fA, d, compare = w1, cbar = c,
                                                   beta = bnd_lb(c(0.1, 0.2, 0.3))))
  out[[paste0("D_ub_c", tag)]] <- bf(regsen_breakdown(fA, d, compare = w1, cbar = c,
                                                   beta = bnd_ub(c(0.6, 1, 1.5))))
}
out$E_bf <- bf(regsen_breakdown(fE, d, cbar = seq(0, 1, 0.25)))
out$E_bounds <- bd(regsen_bounds(fE, d, rxbar = seq(0, 1, 0.1)))
# R only: controls at least 0.2-correlated with the omitted variable
out$F_bf <- bf(regsen_breakdown(fA, d, compare = w1, clow = 0.2,
                                cbar = c(0.2, 0.3, 0.6, 1)))
out$F_bounds <- bd(regsen_bounds(fA, d, compare = w1, rxbar = seq(0, 1.5, 0.1),
                                 clow = 0.2, cbar = 0.6))
out$`_provenance` <- list(regsensitivity = as.character(packageVersion("regsensitivity")),
                          R = R.version.string)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "dmp_regsens_R.json")
