# R side of the seed-replication study in test_dml_sequence_seed_screen.py.
#
#   R_LIBS=~/.statspai-rlib-pc-forest1 Rscript \
#     tests/reference_parity/_fixtures/_generate_dml_sequence_seed_mc_R.R
#
# causalweight::dyntreatDML draws its own cross-fitting folds and takes no
# fold or seed argument. The data are held fixed (dml_sequence.csv) and the
# estimator is rerun after set.seed(1000 + 100000 k), k = 1..30; the Python
# generator varies its fold seed the same way. Result: the thirty R runs are
# identical, i.e. the function does not respond to the session seed, so the
# R side is one draw and the test is a screen.
# causalweight is GPL and is run as a black box.
suppressPackageStartupMessages({library(causalweight); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
df <- read.csv(file.path(here, "dml_sequence.csv"))
runs <- lapply(1:30, function(k) {
  s <- 1000 + 100000 * k
  set.seed(s)
  r <- dyntreatDML(y2 = df$y, d1 = df$d1, d2 = df$d2,
                   x0 = cbind(df$x0, df$z0), x1 = cbind(df$x1, df$z1))
  list(seed = s, effect = r$effect, se = r$se, mean_treat = r$meantreat,
       mean_control = r$meancontrol, n_trimmed = as.integer(r$ntrimmed))
})
out <- list(
  versions = list(R = R.version.string,
                  causalweight = as.character(packageVersion("causalweight"))),
  call = "dyntreatDML(y2, d1, d2, x0, x1), package defaults (lasso, k = 3, trim = 0.01)",
  runs = runs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
           file.path(here, "dml_sequence_seed_mc_R.json"))
