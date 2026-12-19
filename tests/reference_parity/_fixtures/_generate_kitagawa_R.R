# ---------------------------------------------------------------------------
# R reference for tests/reference_parity/test_kitagawa_parity.py
#
# The statistic of Kitagawa's (2015) test of instrument validity from
# ivcheck::iv_kitagawa (CRAN, MIT), on kitagawa_data.csv (written by
# _generate_kitagawa_data.py). Only the statistic and the interval where it
# is attained are kept: they are deterministic. The p-value is a multiplier
# bootstrap one and is not a reference number.
#
# Requires ivcheck in a private library:
#   R_LIBS=~/.statspai-rlib-pc-iv1 Rscript \
#     tests/reference_parity/_fixtures/_generate_kitagawa_R.R
# ---------------------------------------------------------------------------
suppressMessages({library(ivcheck); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
all <- read.csv(file.path(here, "kitagawa_data.csv"))
out <- list(versions = list(R = R.version.string,
                            ivcheck = as.character(packageVersion("ivcheck"))))
one <- function(dat, ...) {
  set.seed(1)
  r <- iv_kitagawa(dat$y, dat$d, dat$z, n_boot = 20, parallel = FALSE, ...)
  b <- r$binding
  list(statistic = r$statistic, direction = b$direction,
       y_lower = if (is.null(b)) NA else if (is.finite(b$y_lower)) b$y_lower else "-Inf",
       y_upper = if (is.null(b)) NA else b$y_upper, n = r$n)
}
for (s in unique(all$sample)) {
  dat <- all[all$sample == s, ]
  flip <- transform(dat, z = 1 - z)
  out[[s]] <- list(
    n = nrow(dat), n_z1 = sum(dat$z == 1),
    variance_xi010 = one(dat, weighting = "variance", se_floor = 0.10),
    variance_xi015 = one(dat, weighting = "variance"),
    variance_xi030 = one(dat, weighting = "variance", se_floor = 0.30),
    variance_xi005 = one(dat, weighting = "variance", se_floor = 0.05),
    unweighted = one(dat, weighting = "unweighted"),
    flipped_variance_xi010 = one(flip, weighting = "variance", se_floor = 0.10),
    flipped_unweighted = one(flip, weighting = "unweighted"))
}
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE, force = TRUE),
      file.path(here, "kitagawa_R.json"))
