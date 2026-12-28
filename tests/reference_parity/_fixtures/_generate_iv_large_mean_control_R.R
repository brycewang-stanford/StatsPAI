# Reference numbers of tests/reference_parity/test_iv_large_mean_control_parity.py.
# 2SLS (ivreg::ivreg) and OLS (lm) with a control whose mean is large beside
# its spread: a Unix timestamp (sec), and a calendar year with its square.
# Variances: homoskedastic, sandwich HC1 and clustered HC1 (vcovCL).
# Run in this folder: Rscript _generate_iv_large_mean_control_R.R
suppressMessages({library(ivreg); library(sandwich); library(jsonlite)})
d <- read.csv("opt27_iv_data.csv")
d <- d[complete.cases(d[c("y", "d", "z1", "z2", "z3", "x1", "x2", "firm")]), ]
d$sec <- floor(1.7e9 + 2592000 * d$x1 + .5)
d$yr <- 2000 + sign(d$x1) * floor(5 * abs(d$x1) + .5); d$yr2 <- d$yr^2
sets <- list(sec = c("sec", "x2"), year = c("yr", "yr2", "x2"))
out <- list(n = nrow(d))
for (s in names(sets)) {
  ctl <- paste(sets[[s]], collapse = " + ")
  tsls <- ivreg(as.formula(sprintf("y ~ d + %s | z1 + z2 + %s", ctl, ctl)), data = d, tol = 1e-12)
  ols <- lm(as.formula(sprintf("y ~ d + %s", ctl)), d, tol = 1e-12)
  se <- function(m) c(unadjusted = sqrt(vcov(m)["d", "d"]),
                      robust = sqrt(vcovHC(m, type = "HC1")["d", "d"]),
                      cluster = sqrt(vcovCL(m, ~firm, type = "HC1")["d", "d"]))
  out[[s]] <- list(b = coef(tsls)[["d"]], se = as.list(se(tsls)),
                   ols_b = coef(ols)[["d"]], ols_se = as.list(se(ols)))
}
pk <- c("ivreg", "sandwich")
out$versions <- c(list(R = as.character(getRversion())),
                  lapply(setNames(pk, pk), function(p) as.character(packageVersion(p))))
write_json(out, "iv_large_mean_control_R.json", digits = I(17), auto_unbox = TRUE, pretty = 1)
