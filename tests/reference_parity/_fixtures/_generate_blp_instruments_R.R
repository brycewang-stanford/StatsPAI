# Reference values for sp.blp_instruments from R hdm::constructIV (hdm 0.3.2, MIT;
# an internal function of the package, reached with `:::`).
#   Rscript _generate_blp_instruments_R.R <fixtures dir>
# constructIV sums each characteristic over the firm's other products (sum.other)
# and over rival products (sum.rival) in the same market. Calling it with the nest,
# or with one common firm, in place of the firm gives the nest and market sums.
suppressMessages(library(hdm)); library(jsonlite)
out <- commandArgs(TRUE)[1]
set.seed(20261226)
n_m <- 15; size <- sample(1:14, n_m, TRUE); size[1] <- 1
d <- data.frame(cdid = rep(seq_len(n_m), size))
d$id <- seq_len(nrow(d))
d$firm <- sample(1:4, nrow(d), TRUE); d$nest <- sample(1:3, nrow(d), TRUE)
d$hp <- round(rlnorm(nrow(d), 0, 1), 6); d$size <- round(rnorm(nrow(d), 3, 2), 6)
d$air <- rbinom(nrow(d), 1, .4)
d <- d[sample(nrow(d)), ]
write.csv(d, file.path(out, "blp_instruments.csv"), row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(out, "blp_instruments.csv"))
X <- as.matrix(cbind(count = 1, d[, c("hp", "size", "air")]))
civ <- function(f) as.list(as.data.frame(hdm:::constructIV(f, d$cdid, d$id, X)))
write_json(list(firm = civ(d$firm), nest = civ(d$nest), market = civ(rep(1, nrow(d))),
  versions = list(R = R.version.string, hdm = as.character(packageVersion("hdm")))),
  file.path(out, "blp_instruments_R.json"), digits = NA, auto_unbox = TRUE)
