# Decompositions: option values (test_option_values_decomp_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_decomp_R.R
# RIF regressions by group under the quantile rules of rifreg and dineq, and
# the omitted-variable decomposition of each base coefficient from lm().
suppressMessages({library(rifreg); library(dineq); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "decomp_cps.csv"))
fm <- log_wage ~ education + experience + tenure
out <- list()
for (q in c(10, 25, 50, 90)) for (g in 0:1) {
  s <- d[d$female == g, ]
  a <- rifreg(fm, data = s, statistic = "quantiles", probs = q / 100)
  out[[sprintf("rifreg_q%d_g%d", q, g)]] <- unname(a$estimates[, 1])
  b <- rifr(fm, data = s, method = "quantile", quantile = q / 100)
  out[[sprintf("dineq_q%d_g%d", q, g)]] <- unname(b$Coef[, 1])
}
# contribution of each added variable to the change of each base coefficient
long <- coef(lm(log_wage ~ education + female + experience + tenure, d))
for (v in c("education", "female")) for (a in c("experience", "tenure")) {
  gamma <- coef(lm(reformulate(c("education", "female"), a), d))[[v]]
  out$gelbach[[v]][[a]] <- gamma * long[[a]]
}
write_json(out, file.path(fx, "option_values_decomp_R.json"),
           digits = I(17), auto_unbox = TRUE, pretty = TRUE)
