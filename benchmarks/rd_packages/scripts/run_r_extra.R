# R references for honest CIs, local randomization, power and the plain local-linear fits. Usage: run_r_extra.R <data> <lib>
a <- commandArgs(trailingOnly = TRUE); .libPaths(c(a[2], .libPaths()))
suppressPackageStartupMessages({library(RDHonest); library(rdlocrand); library(rdpower); library(rddensity)})
for (p in c("RDHonest", "rdlocrand", "rdpower", "rddensity")) cat(p, as.character(packageVersion(p)), "\n")
s <- read.csv(file.path(a[1], "senate.csv")); d <- s[!is.na(s$y), ]
options(digits = 12)
cat("\n== RDHonest: estimate, std.error, maximum.bias, conf.low, conf.high, bandwidth\n")
hon <- function(lab, ...) { r <- RDHonest(y ~ x, data = d, cutoff = 0, ...)$coefficients
  cat(lab, sprintf("%.9f", unlist(r[c("estimate", "std.error", "maximum.bias", "conf.low", "conf.high", "bandwidth")])), "\n") }
hon("defaults"); hon("M=0.1", M = 0.1); hon("h=10", h = 10); hon("M=0.1,h=10", M = 0.1, h = 10)
hon("M=0.1,uniform", M = 0.1, kern = "uniform"); hon("M=0.1,uniform,h=10", M = 0.1, kern = "uniform", h = 10)
cat("\n== RDHonest, fuzzy, rcp, h = 10, M = (0.001, 0.001)\n"); q <- read.csv(file.path(a[1], "rcp.csv"))
for (v in c("nn", "EHW")) { r <- RDHonest(y | d ~ x, data = q, h = 10, M = c(0.001, 0.001), se.method = v)$coefficients
  cat(v, sprintf("%.9f", c(r$estimate, r$std.error)), "\n") }
cat("\n== rdrandinf, window [-0.75, 0.75], 10,000 permutations\n")
r <- rdrandinf(d$y, d$x, wl = -0.75, wr = 0.75, reps = 10000, quietly = TRUE)
print(r$sumstats); cat("obs.stat", r$obs.stat, "p.value", r$p.value, "asy.pvalue", r$asy.pvalue, "\n")
cat("\n== rdpower, tau = 5\n")
p <- rdpower(data = d[, c("y", "x")], tau = 5); cat("power.rbc", p$power.rbc, "se.rbc", p$se.rbc, "power.conv", p$power.conv, "se.conv", p$se.conv, "\n")
q <- rdsampsi(data = d[, c("y", "x")], tau = 5); cat("sampsi.h.tot", q$sampsi.h.tot, "sampsi.h.l", q$sampsi.h.l, "sampsi.h.r", q$sampsi.h.r, "\n")
cat("\n== lm, |x| <= 17.75, uniform weights\n")
w <- d[abs(d$x) <= 17.75, ]; w$t <- as.numeric(w$x >= 0)
print(coef(summary(lm(y ~ t * x, w)))); cat("common slope\n"); print(coef(summary(lm(y ~ t + x, w))))
f <- d; f$t <- as.numeric(f$x >= 0); cat("all data, separate slopes\n"); print(coef(summary(lm(y ~ t * x, f))))
cat("\n== rddensity binomial tests\n"); b <- rddensity(s$x)$bino; print(as.data.frame(b)[1:3, ])
