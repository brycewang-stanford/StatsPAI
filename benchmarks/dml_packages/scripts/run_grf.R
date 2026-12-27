# R grf, the reference for causal forests. Used from its documentation. Usage: Rscript run_grf.R <data>
library(grf); a <- commandArgs(TRUE); P <- read.csv(file.path(a[1], "pension.csv")); cat("VERSION grf", as.character(packageVersion("grf")), "\n")
X <- as.matrix(P[, c("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown")])
for (s in 0:2) { f <- causal_forest(X, P$net_tfa, P$e401, num.trees = 2000, seed = s + 1, num.threads = 2); e <- average_treatment_effect(f)
  cat("RESULT pension", paste0("R_grf_causal_forest_ate_seed", s), formatC(e[1], digits = 8, format = "g"), formatC(e[2], digits = 8, format = "g"), "\n") }
