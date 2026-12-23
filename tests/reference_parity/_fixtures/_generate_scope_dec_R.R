# Reference numbers for test_scope_decomposition_parity.py.
# dineq 0.1.0, rifreg 1.1.0, oaxaca 0.1.5 run as black boxes.
suppressMessages({library(jsonlite); library(dineq); library(rifreg); library(oaxaca)})
d <- read.csv("scope_dec_data.csv")
out <- list()
fm <- ~ educ + exper + urban
put <- function(case, m) {
  s <- summary(m)$coefficients
  out[[case]] <<- list(b = unname(s[, 1]), se = unname(s[, 2]))
}
for (q in c(.1, .25, .5, .9)) {
  d$r <- dineq::rif(d$y, method = "quantile", quantile = q)
  put(paste0("dineq.q", 100 * q), lm(update(fm, r ~ .), d))
}
d$r <- dineq::rif(d$y, quantile = .75) - dineq::rif(d$y, quantile = .25)
put("dineq.iqr", lm(update(fm, r ~ .), d))
d$r <- dineq::rif(d$wage, method = "gini"); put("dineq.gini", lm(update(fm, r ~ .), d))
d$r <- dineq::rif(d$y, method = "variance"); put("dineq.variance", lm(update(fm, r ~ .), d))
rq <- rifreg::rifreg(update(fm, y ~ .), data = d, statistic = "quantiles", probs = c(.1, .25, .5, .9))
cf <- as.matrix(rq$estimates)
for (j in 1:4) {
  q <- c(10, 25, 50, 90)[j]
  # classical OLS standard errors of the regression on rifreg's own RIF
  d$r <- rq$rif[, j]
  put(paste0("rifreg.q", q), lm(update(fm, r ~ .), d))
  stopifnot(max(abs(out[[paste0("rifreg.q", q)]]$b - cf[, j])) < 1e-9)
}
rv <- rifreg::rifreg(update(fm, y ~ .), data = d, statistic = "variance")
d$r <- rv$rif[, 1]; put("rifreg.variance", lm(update(fm, r ~ .), d))
set.seed(1)
o <- oaxaca::oaxaca(y ~ educ + exper + urban | g, data = d, R = 2)
tw <- o$twofold$overall
out$oaxaca <- list(weight = unname(tw[, 1]), explained = unname(tw[, "coef(explained)"]),
                   unexplained = unname(tw[, "coef(unexplained)"]))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = 1), "scope_dec_R.json")
