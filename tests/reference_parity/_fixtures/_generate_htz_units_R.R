# clubSandwich HTZ tests on the regressors in their own units. The test in
# test_zero_variance_tests_Stata_parity.py rescales the regressors, which must
# not change the statistic. (clubSandwich itself loses digits on the rescaled
# ones, so they are not the reference.)
# Run from this directory: Rscript _generate_htz_units_R.R
suppressMessages(library(clubSandwich))
d <- read.csv("singular_joint_tests_wald.csv")
d$h <- (d$id - 1) %/% 2 + 1
m <- lm(y ~ x1 + x2 + x3 + x4 + x5, d)
out <- NULL
for (cl in c("g", "h")) for (q in 2:3) {
  w <- Wald_test(m, constrain_zero(2:(q + 1)), vcov = "CR2", cluster = d[[cl]], test = "HTZ")
  out <- rbind(out, data.frame(cluster = cl, q = q, F = w$Fstat, df_denom = w$df_denom, p = w$p_val))
}
out$version <- as.character(packageVersion("clubSandwich"))
options(digits = 15)
write.csv(format(out, digits = 15), "htz_units_R.csv", row.names = FALSE, quote = FALSE)
