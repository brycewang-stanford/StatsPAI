# R reference values for sp.causal_tree: causalTree (github.com/susanathey/
# causalTree, version 0.0 of the repository, master of 2026-12-14).
# Run in this folder: Rscript _generate_causal_tree_R.R
suppressMessages({library(causalTree); library(jsonlite)})
set.seed(1); n <- 600
d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = runif(n), w = rbinom(n, 1, .4))
d$y <- .5 * d$x2 + 2 * d$w * (d$x1 > 0) + d$w * (d$x3 > .6) * (d$x1 > 0) + rnorm(n)
d$est <- as.integer(seq_len(n) > 400)
d[] <- lapply(d, round, 4); write.csv(d, "causal_tree_R_data.csv", row.names = FALSE)
d <- read.csv("causal_tree_R_data.csv"); tr <- d[d$est == 0, ]; es <- d[d$est == 1, ]
out <- list()
for (R in c("CT", "fit", "tstats")) for (H in c(FALSE, TRUE)) {
  f <- suppressWarnings(causalTree(y ~ x1 + x2 + x3, data = tr, treatment = tr$w,
    split.Rule = R, split.Honest = H, cv.option = "CT", cv.Honest = H,
    split.Bucket = FALSE, xval = 0, cp = 0, minsize = 20, HonestSampleSize = 200))
  fr <- f$frame; leaf <- fr$var == "<leaf>"
  g <- estimate.causalTree(f, data = es, treatment = es$w)
  out[[paste(R, H, sep = "_")]] <- list(train = fr$yval[leaf], n = fr$n[leaf],
    gain = fr$complexity[!leaf] * fr$dev[1], variable = as.character(fr$var[!leaf]),
    first_gain = f$splits[1, "improve"], first_cut = f$splits[1, "index"],
    honest = g$frame$yval[leaf],
    pred = unname(predict(g, newdata = es))[1:10])
}
out$versions <- list(R = R.version.string, causalTree = "0.0 (master, 2026-12-14)",
  rpart = as.character(packageVersion("rpart")))
write_json(out, "causal_tree_R.json", digits = 12, auto_unbox = TRUE)
