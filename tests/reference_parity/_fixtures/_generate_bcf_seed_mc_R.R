# R side of the seed-replication study in test_bcf_seed_mc_equivalence.py.
#
#   Rscript tests/reference_parity/_fixtures/_generate_bcf_seed_mc_R.R
#
# bcf 2.0.2 (GPL, run as a black box) on bart_causal_data.csv (n = 300, the
# DGP of bcf's help page, true propensity `pi` supplied). One chain, 1000
# burn-in, 1000 kept, as in the eight-seed screen of
# test_bart_causal_seed_screen.py. That screen used seeds 1000 + 100000 k
# for k = 1..8 and is the development data on which the equivalence margin
# was chosen; this study uses twenty fresh seeds, k = 9..28.
suppressPackageStartupMessages({ library(bcf); library(jsonlite) })
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "bart_causal_data.csv"))
X <- as.matrix(d[, c("x1", "x2", "x3")])
runs <- lapply(9:28, function(k) {
  s <- 1000 + 100000 * k
  f <- bcf(d$y, d$z, X, X, d$pi, nburn = 1000, nsim = 1000, n_chains = 1,
           random_seed = s, no_output = TRUE, verbose = FALSE, n_threads = 1)
  ate <- rowMeans(f$tau)
  list(seed = s, ate_mean = mean(ate), ate_sd = sd(ate),
       cate_mean = colMeans(f$tau))
})
out <- list(
  versions = list(R = R.version.string, bcf = as.character(packageVersion("bcf"))),
  runs = runs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17)),
           file.path(here, "bcf_seed_mc_R.json"))
