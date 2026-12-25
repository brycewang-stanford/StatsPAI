# Reference numbers for tests/reference_parity/test_option_values_mr_R_parity.py.
# MendelianRandomization (leave one out under a fixed / random model) and
# TwoSampleMR (Steiger's test from allele frequencies) as black boxes.
# Run from the repository root.
suppressMessages({library(MendelianRandomization); library(TwoSampleMR); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
set.seed(11)
k <- 14
d <- data.frame(bx = runif(k, 0.02, 0.09), sx = runif(k, 0.004, 0.008),
                sy = runif(k, 0.006, 0.012), eaf = runif(k, 0.1, 0.6))
d$by <- 0.3 * d$bx + rnorm(k, 0, 1.8 * d$sy)
d$nx <- round(runif(k, 4e4, 6e4)); d$ny <- round(runif(k, 1e4, 2e4))
d <- signif(d, 12)
write.csv(d, file.path(fx, "option_values_mr.csv"), row.names = FALSE)
d <- read.csv(file.path(fx, "option_values_mr.csv"))
out <- list(versions = lapply(c(MendelianRandomization = "MendelianRandomization",
  TwoSampleMR = "TwoSampleMR"), function(p) as.character(packageVersion(p))))
for (m in c("default", "fixed", "random")) {
  t <- t(sapply(1:k, function(i) {
    z <- d[-i, ]
    f <- MendelianRandomization::mr_ivw(mr_input(z$bx, z$sx, z$by, z$sy), model = m)
    c(f$Estimate, f$StdError, f$CILower, f$CIUpper)
  }))
  out$leave_one_out[[m]] <- list(estimate = t[, 1], se = t[, 2], lower = t[, 3], upper = t[, 4])
}
r <- function(b) sqrt(2 * b^2 * d$eaf * (1 - d$eaf))
s <- mr_steiger(p_exp = NULL, p_out = NULL, n_exp = d$nx, n_out = d$ny,
                r_exp = r(d$bx), r_out = r(d$by))
out$steiger <- list(r2_exp = num(s$r2_exp), r2_out = num(s$r2_out), p = num(s$steiger_test),
                    direction = s$correct_causal_direction)
write_json(out, file.path(fx, "option_values_mr_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
