# R synthdid on the Proposition 99 panel. Usage: Rscript run_sdid_R.R <data dir> <lib>
a <- commandArgs(TRUE); .libPaths(c(a[2], .libPaths())); library(synthdid)
cat("synthdid", as.character(packageVersion("synthdid")), "\n")
d <- read.csv(file.path(a[1], "smoking.csv")); s <- panel.matrices(d[, c("state", "year", "cigsale", "treated")])
e <- synthdid_estimate(s$Y, s$N0, s$T0)
for (n in c("sdid", "sc", "did")) { f <- switch(n, sdid = e, sc = sc_estimate(s$Y, s$N0, s$T0), did = did_estimate(s$Y, s$N0, s$T0))
  cat("POINT", n, sprintf("%.10f", as.numeric(f)), "\n") }
w <- attr(e, "weights"); o <- setNames(w$omega, rownames(s$Y)[1:s$N0]); l <- setNames(w$lambda, colnames(s$Y)[1:s$T0])
cat("UNIT WEIGHTS", paste(names(sort(-o))[1:6], sprintf("%.6f", sort(o, decreasing = TRUE)[1:6])), sep = " | "); cat("\nTIME WEIGHTS", paste(names(l)[l > 1e-6], sprintf("%.6f", l[l > 1e-6])), sep = " | "); cat("\n")
for (seed in 1:5) { set.seed(seed); cat("PLACEBO SE seed", seed, "200 replications", sprintf("%.4f", sqrt(vcov(e, method = "placebo", replications = 200))), "\n") }
# With one treated unit there are only 38 possible placebos. Their spread is what the random draws approximate.
p <- sapply(1:s$N0, function(i) { k <- c(setdiff(1:s$N0, i), i); as.numeric(synthdid_estimate(s$Y[k, ], s$N0 - 1, s$T0)) })
cat("ALL 38 PLACEBOS sd (n)", sprintf("%.6f", sqrt(mean((p - mean(p))^2))), " sd (n-1)", sprintf("%.6f", sd(p)), "\n")
