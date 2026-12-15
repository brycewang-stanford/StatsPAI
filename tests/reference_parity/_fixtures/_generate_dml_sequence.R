# R side of test_dml_sequence_parity.py: causalweight 1.1.6, ltmle 1.3-0.
.libPaths(c(.libPaths(), path.expand("~/.cache/statspai-refs/Rlib")))
suppressPackageStartupMessages({library(causalweight); library(ltmle)})
set.seed(20261214)
n <- 2000
x0 <- round(rnorm(n), 6)
d1 <- rbinom(n, 1, plogis(.4 * x0))
z0 <- round(rnorm(n), 6)
x1 <- round(.4 * x0 + .5 * d1 + rnorm(n), 6)
z1 <- round(.3 * z0 + rnorm(n), 6)
d2 <- rbinom(n, 1, plogis(.4 * x1 + .3 * d1 - .2))
y <- round(d1 + .8 * d2 + .4 * d1 * d2 + x0 + x1 + .3 * z0 + rnorm(n), 6)
df <- data.frame(y, d1, d2, x0, z0, x1, z1)
write.csv(df, "dml_sequence.csv", row.names = FALSE)
set.seed(1)
r <- dyntreatDML(y2 = y, d1 = d1, d2 = d2, x0 = cbind(x0, z0),
  x1 = cbind(x1, z1))
out <- c(sprintf("dyntreatDML,%.17g,%.17g,%.17g,%.17g,%d", r$effect, r$se,
  r$meantreat, r$meancontrol, as.integer(r$ntrimmed)))
l <- ltmle(df[, c("x0", "z0", "d1", "x1", "z1", "d2", "y")], Anodes = c("d1", "d2"),
  Lnodes = c("x1", "z1"), Ynodes = "y", abar = list(c(1, 1), c(0, 0)),
  gbounds = c(1e-6, 1), variance.method = "ic", estimate.time = FALSE)
s <- summary(l)$effect.measures
out <- c(out, sprintf("ltmle,%.17g,%.17g,%.17g,%.17g,0", s$ATE$estimate,
  s$ATE$std.dev, s$treatment$estimate, s$control$estimate))
writeLines(c("case,effect,se,mean_treat,mean_control,n_trimmed", out),
  "dml_sequence_r.csv")
cat(as.character(packageVersion("causalweight")),
  as.character(packageVersion("ltmle")), "\n")
