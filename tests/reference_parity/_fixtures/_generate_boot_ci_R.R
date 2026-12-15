# Bootstrap intervals of R boot::boot.ci (black box) for given resamples:
# the resampled row numbers are stored, so that both sides see the same draws.
suppressPackageStartupMessages({library(boot); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
d <- head(read.csv(file.path(here, "marginaleffects_data.csv")), 30)
ratio <- function(data, i) {
  u <- data[i, ]
  mean(exp(u$x)) / mean(exp(u$z))
}
set.seed(20261214)
b <- boot(d, ratio, R = 199)
accel <- function(L) sum(L^3) / (6 * sum(L^2)^1.5)
out <- list(versions = list(boot = as.character(packageVersion("boot")), R = R.version.string),
  indices = boot.array(b, indices = TRUE), t0 = b$t0, t = b$t[, 1],
  accel_regression = accel(empinf(b, type = "reg")),
  influence_jackknife = empinf(b, type = "jack"))
for (level in c(0.8, 0.95)) {
  ci <- boot.ci(b, conf = level, type = c("norm", "basic", "perc", "bca"))
  out[[paste0("ci", 100 * level)]] <- list(norm = ci$normal[2:3], basic = ci$basic[4:5],
    perc = ci$percent[4:5], bca = ci$bca[4:5])
}
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(here, "boot_ci_R.json"))
