# R side of the seed-replication study of sp.sequential_design (protocol in
# _generate_dec20_design1_ego_study.py, fixed before either side was run).
#
#   R_LIBS=~/.statspai-rlib-pc-design1 \
#     Rscript tests/reference_parity/_fixtures/_generate_dec20_design1_ego_study_R.R
suppressMessages({library(jsonlite); library(DiceKriging); library(DiceOptim); library(SFDesign)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("--file=", "", args[grep("--file=", args)]))
minimum <- 0.397887357729739
one <- function(s) {
  set.seed(s)
  X <- as.data.frame(maximinLHD(10, 2)$design); names(X) <- c("x1", "x2")
  y <- apply(X, 1, branin)
  sink(tempfile())
  model <- km(~1, design = X, response = y, covtype = "gauss",
              control = list(trace = FALSE))
  res <- EGO.nsteps(model, branin, nsteps = 15, lower = c(0, 0), upper = c(1, 1),
                    control = list(print.level = 0))
  sink()
  min(c(y, res$value)) - minimum
}
regret <- sapply(1:20, one)
pk <- c("DiceOptim", "DiceKriging", "SFDesign")
out <- list(seeds = 1:20, regret = regret,
            versions = c(list(R = R.version.string),
                         setNames(lapply(pk, function(p) as.character(packageVersion(p))), pk)))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "dec20_design1_ego_study_R.json"))
cat("wrote dec20_design1_ego_study_R.json\n")
