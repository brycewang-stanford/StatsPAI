# Which control MatchIt and arm take among equally close ones.
# Usage: Rscript _generate_match_ties.R   (in this directory)
suppressMessages({library(MatchIt); library(arm); library(jsonlite)})
set.seed(20261214)
n <- 120
d <- data.frame(id = 1:n, z = as.integer(runif(n) < 0.25))
d$s <- sample(1:12, n, TRUE) / 16        # exact ties and equal gaps
d$s2 <- round(runif(n), 6)               # no ties
d$y <- round(2 * d$z + 5 * d$s + rnorm(n), 4)
write.csv(d, "match_ties_data.csv", row.names = FALSE)
run <- function(...) {
  m <- suppressWarnings(matchit(z ~ s, d, distance = d$s, ...))
  g <- matrix(as.integer(m$match.matrix), ncol = ncol(m$match.matrix))
  lapply(seq_len(nrow(g)), function(i) sort(g[i, ][!is.na(g[i, ])]))
}
cases <- list()
for (k in 1:3) for (o in c("data", "largest", "smallest"))
  cases <- c(cases, list(list(ratio = k, replace = FALSE, order = o,
    caliper = NULL, matches = run(ratio = k, m.order = o))))
for (k in 1:3)
  cases <- c(cases, list(list(ratio = k, replace = TRUE, order = "data",
    caliper = NULL, matches = run(ratio = k, replace = TRUE))))
for (r in c(TRUE, FALSE))
  cases <- c(cases, list(list(ratio = 2, replace = r, order = "largest",
    caliper = 0.05, matches = run(ratio = 2, replace = r, m.order = "largest",
      caliper = 0.05, std.caliper = FALSE))))
hill <- function(s, ...) arm::matching(d$z, s, ...)
arm_ties <- hill(d$s)$match.ind[d$z == 1]
rep2 <- hill(d$s2, replace = TRUE)
k <- sum(d$z)
write_json(list(matchit = cases,
  arm = list(ties = arm_ties, plain = hill(d$s2)$match.ind[d$z == 1],
    replace = rep2$match.ind[(k + 1):(2 * k)], counts = rep2$cnts,
    att_replace = unname(coef(lm(y ~ z, d, weights = rep2$cnts))[2])),
  versions = list(R = R.version.string,
    MatchIt = as.character(packageVersion("MatchIt")),
    arm = as.character(packageVersion("arm")))),
  "match_ties_R.json", digits = NA, auto_unbox = TRUE, null = "null")
