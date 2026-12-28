# Bayes factor of a fixed factor next to a random one, for two scales of the
# prior of the random effects: R BayesFactor, whose integral over the two
# variances is a Monte Carlo average with the stated relative error.
# Run from this folder: Rscript _generate_opt27_bf_random.R
.libPaths(c(.libPaths(), "~/.cache/statspai-refs/Rlib"))
suppressPackageStartupMessages({library(BayesFactor); library(jsonlite)})
set.seed(1)
d <- read.csv("opt27_bayes_closed.csv")
d$a <- factor(d$a); d$id <- factor(d$id)
one <- function(r) {
  m <- lmBF(y ~ a + id, d, whichRandom = "id", rscaleFixed = .5, rscaleRandom = r, progress = FALSE)
  m <- recompute(m, iterations = 1e6, progress = FALSE)
  b <- lmBF(y ~ id, d, whichRandom = "id", rscaleRandom = r, progress = FALSE)
  m <- extractBF(m); b <- extractBF(b)
  list(log_bf = log(m$bf) - log(b$bf), error = m$error + b$error)
}
write_json(list(versions = list(R = R.version.string, BayesFactor = as.character(packageVersion("BayesFactor"))),
                wide = one(1), narrow = one(.3)),
           "opt27_bf_random_R.json", digits = I(17), auto_unbox = TRUE)
