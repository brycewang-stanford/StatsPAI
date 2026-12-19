# R side of the seed-replication study in test_rate_split_seed_mc.py.
#
#   Rscript tests/reference_parity/_fixtures/_generate_rate_split_seed_mc_R.R
#
# grf's train / evaluate recipe for a rank-weighted average treatment
# effect: a causal forest on the fitting half gives the priorities of the
# held-out rows, a second causal forest on the held-out half gives their
# doubly-robust scores, and rank_average_treatment_effect() evaluates the
# ranking. Same rows in each half as the Python side
# (rate_split_seed_mc_split.csv), same 100 forest seeds 1000 + 100000 k,
# 2000 trees. grf is GPL and is run as a black box.
suppressMessages({ library(grf); library(jsonlite) })
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
df <- read.csv(file.path(here, "ml_causal_cate.csv"))
tr <- read.csv(file.path(here, "rate_split_seed_mc_split.csv"))$train == 1
X <- as.matrix(df[, paste0("x", 1:5)])
runs <- lapply(1:100, function(k) {
  s <- 1000 + 100000 * k
  fit <- causal_forest(X[tr, ], df$y[tr], df$w[tr], num.trees = 2000, seed = s)
  ev <- causal_forest(X[!tr, ], df$y[!tr], df$w[!tr], num.trees = 2000, seed = s)
  prio <- predict(fit, X[!tr, ])$predictions
  one <- function(target) {
    set.seed(s)
    r <- rank_average_treatment_effect(ev, prio, target = target, R = 200)
    list(estimate = unname(r$estimate), se = unname(r$std.err))
  }
  list(seed = s, AUTOC = one("AUTOC"), QINI = one("QINI"))
})
out <- list(
  versions = list(R = R.version.string, grf = as.character(packageVersion("grf"))),
  num_trees = 2000, runs = runs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
           file.path(here, "rate_split_seed_mc_R.json"))
