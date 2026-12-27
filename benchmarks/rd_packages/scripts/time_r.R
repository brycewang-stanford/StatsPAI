# Wall time of R rdrobust and rddensity, for scale. Usage: Rscript time_r.R <data dir> <R library>
a <- commandArgs(trailingOnly = TRUE); .libPaths(c(a[2], .libPaths()))
suppressPackageStartupMessages({library(rdrobust); library(rddensity)})
rd <- function(n) { d <- read.csv(file.path(a[1], n)); d[complete.cases(d), ] }
s <- rd("senate.csv"); m <- rd("mortgages.csv"); z <- rd("sim100k.csv")
bench <- function(name, f, reps) {
  t <- sapply(seq_len(reps + 1), function(i) system.time(suppressWarnings(f()))[["elapsed"]]) * 1000
  cat(sprintf('TIME {"package": "R", "task": "%s", "first_ms": %.1f, "median_ms": %.1f, "reps": %d}\n', name, t[1], median(t[-1]), reps)) }
bench("sharp, Senate (n = 1,297)", function() rdrobust(s$y, s$x), 20)
bench("density test, Senate", function() rddensity(s$x), 10)
bench("sharp, simulated (n = 100,000)", function() rdrobust(z$y, z$x), 3)
bench("fuzzy, mortgages (n = 214,144, 84 distinct x)", function() rdrobust(m$y, m$x, fuzzy = m$d), 3)
