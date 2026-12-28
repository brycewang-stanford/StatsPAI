# Split points of the R package BART (bartModelMatrix), by quantiles and by
# equal steps, for the regressors of opt27_bart_cuts.csv.
# Run from this folder: Rscript _generate_opt27_bart_matrix.R
.libPaths(c(.libPaths(), "~/.statspai-rlib-pc-bayes2", "~/.cache/statspai-refs/Rlib"))
suppressPackageStartupMessages({library(BART); library(jsonlite)})
X <- as.matrix(read.csv("opt27_bart_cuts.csv")[1:4])
cuts <- function(numcut, usequants) {
  m <- bartModelMatrix(X, numcut = numcut, usequants = usequants)
  setNames(lapply(1:4, function(j) I(unname(m$xinfo[j, seq_len(m$numcut[j])]))), colnames(X))
}
out <- list(versions = list(R = R.version.string, BART = as.character(packageVersion("BART"))))
for (k in c(3, 6)) out[[paste0("numcut_", k)]] <- list(quantile = cuts(k, TRUE), uniform = cuts(k, FALSE))
write_json(out, "opt27_bart_matrix_R.json", digits = I(17), auto_unbox = TRUE)
