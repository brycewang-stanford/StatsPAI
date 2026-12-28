# Reference numbers for tests/reference_parity/test_forest_zero_weights_R_parity.py.
# grf as a black box; run from the repository root. The data, the nuisances and
# the settings under which a tree has no random part are those of
# _generate_opt27_forest_R.R (whose first lines are evaluated here). New is a
# weight column with zeros: every fifth row, and every row at the low end of x1,
# where a child of zero total weight would be possible.
fx <- "tests/reference_parity/_fixtures"
text <- readLines(file.path(fx, "_generate_opt27_forest_R.R"))
kept <- readLines(file.path(fx, "opt27_forest.csv"))
upto <- grep("^out <- list\\(version", text) - 1
write_csv <- write.csv
write.csv <- function(...) invisible(NULL)     # the data file stays as it is
eval(parse(text = text[1:upto]))
write.csv <- write_csv
stopifnot(identical(kept, readLines(file.path(fx, "opt27_forest.csv"))))
d$v0 <- ifelse(seq_len(nrow(d)) %% 5 == 0 | d$x1 < sort(d$x1)[30], 0, d$v)
show <- c(1:60, 341:400)
out <- list(version = as.character(packageVersion("grf")), v0 = d$v0)
for (kind in c("iv", "arms", "lm", "one", "reg", "multi", "surv")) for (k in 1:3) {
  a <- list(sample.weights = d$v0, min.node.size = size(kind, k))
  f <- grow(kind, d, a)
  p <- pred(f, d)
  p2 <- pred(grow(kind, d, a, seed = 9713), d)
  rows <- if (kind == "surv") show[seq(1, length(show), 6)] else show
  out$tree[[kind]][[k]] <- list(
    deterministic = isTRUE(all.equal(p, p2, tolerance = 1e-9)),
    leaves = sum(sapply(get_tree(f, 1)$nodes, function(z) z$is_leaf)),
    pred = if (is.matrix(p)) p[rows, ] else p[rows])
}
write_json(out, file.path(fx, "forest_zero_weights_R.json"), digits = NA, auto_unbox = TRUE)
for (kind in names(out$tree)) for (k in 1:3)
  cat(kind, k, out$tree[[kind]][[k]]$deterministic, out$tree[[kind]][[k]]$leaves,
      sum(is.na(out$tree[[kind]][[k]]$pred)), "\n")
