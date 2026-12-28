# Split points that dbarts puts in its trees, read off the sampled trees.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_bart_cuts.R
suppressPackageStartupMessages({
  library(dbarts)
  library(jsonlite)
})
dir <- "tests/reference_parity/_fixtures"
set.seed(27)
n <- 60
d <- data.frame(
  many = round(rexp(n), 3), # more distinct values than cutpoints
  ties = sample(c(-1.3, 0.2, 0.45, 2, 5.1, 7, 8, 9.5, 11), n, TRUE),
  few = rep(1:4, 15), # fewer distinct values than cutpoints
  binary = rep(0:1, each = 30)
)
d$y <- d$many + 0.3 * d$ties + d$few + d$binary + rnorm(n)
write.csv(d, file.path(dir, "opt27_bart_cuts.csv"), row.names = FALSE)
d <- read.csv(file.path(dir, "opt27_bart_cuts.csv"))
x <- as.matrix(d[1:4])

cuts <- function(numcut) {
  fit <- bart(x, d$y,
    ntree = 60, ndpost = 600, nskip = 50, numcut = numcut,
    usequants = FALSE, keeptrees = TRUE, verbose = FALSE
  )
  trees <- extract(fit, "trees")
  used <- lapply(1:4, function(v) sort(unique(trees$value[trees$var == v])))
  names(used) <- colnames(x)
  used
}
out <- list(
  versions = list(R = R.version.string, dbarts = as.character(packageVersion("dbarts"))),
  numcut_6 = cuts(6), numcut_3 = cuts(3)
)
write(toJSON(out, digits = I(17), auto_unbox = TRUE), file.path(dir, "opt27_bart_cuts_R.json"))
