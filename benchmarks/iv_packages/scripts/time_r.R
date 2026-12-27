# R timings on the same files. Usage: Rscript time_r.R DATA_DIR
suppressPackageStartupMessages({library(ivreg); library(fixest); library(sandwich)}); setFixest_nthreads(2)
dir <- commandArgs(trailingOnly = TRUE)[1]; card <- read.csv(file.path(dir, "card.csv")); sim <- as.data.frame(data.table::fread(file.path(dir, "sim.csv")))
clock <- function(lab, reps, f) { g <- function() { t <- proc.time()[["elapsed"]]; f(); 1000 * (proc.time()[["elapsed"]] - t) }
  a <- g(); if (reps > 3) { inner <- 20; f0 <- f; f <- function() for (i in 1:inner) f0() } else inner <- 1
  s <- replicate(reps, g()) / inner; cat(sprintf("TIME %-26s first %9.1f ms  median %9.1f  min %9.1f  max %9.1f\n", lab, a, median(s), min(s), max(s))) }
clock("R-ivreg+vcovHC card", 15, function() vcovHC(ivreg(lwage ~ educ + exper + expersq + black + south + smsa | nearc2 + nearc4 + exper + expersq + black + south + smsa, data = card), type = "HC1"))
clock("R-fixest       card", 15, function() feols(lwage ~ exper + expersq + black + south + smsa | educ ~ nearc2 + nearc4, card, vcov = "HC1"))
clock("R-fixest       big", 3, function() feols(y ~ x1 + x2 + x3 + x4 + x5 | d ~ z1 + z2, sim, vcov = "HC1"))
clock("R-fixest       bigfe", 3, function() feols(y ~ x1 + x2 + x3 + x4 + x5 | f1 + f2 | d ~ z1 + z2, sim, cluster = ~f1))
