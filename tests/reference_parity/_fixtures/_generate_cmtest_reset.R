# ---------------------------------------------------------------------------
# R reference for tests/reference_parity/test_cmtest_reset_parity.py
#
# Requires: R with micsr (>= 0.1-5), survival and jsonlite.
# Run:      Rscript _generate_cmtest_reset.R      (from this directory)
#
# micsr::cmtest(test = "reset") for a probit and a tobit, and the unit
# exponential test of a Weibull duration model (micsr::weibreg). micsr is
# GPL: it is run as a program and only its numbers are stored. The durations
# are the t column of survival_models_data.csv taken as complete, because
# micsr raises the first censored moment to the power k instead of using
# E(e^k | e > c), so the two agree on uncensored data only. opt = "nr"
# because the default BFGS of weibreg stops at a score of 6e-3 here.
# ---------------------------------------------------------------------------
suppressMessages({library(micsr); library(survival); library(jsonlite)})
ht <- function(z) list(statistic = unname(z$statistic), df = unname(z$parameter), pvalue = z$p.value)
out <- list()
d <- read.csv("cmtest_data.csv")
pb <- binomreg(yb ~ x1 + x2 + x3, d, link = "probit")
tb <- tobit1(yc ~ x1 + x2 + x3, d)
out$probit_reset <- ht(cmtest(pb, test = "reset"))
out$probit_reset_opg <- ht(cmtest(pb, test = "reset", opg = TRUE))
out$probit_reset_234 <- ht(cmtest(pb, test = "reset", powers = 2:4))
out$probit_reset_2 <- ht(cmtest(pb, test = "reset", powers = 2))
out$tobit_reset_opg <- ht(cmtest(tb, test = "reset", opg = TRUE))
out$tobit_reset_micsr_hessian <- ht(cmtest(tb, test = "reset"))
s <- read.csv("survival_models_data.csv")
s$one <- 1
wb <- weibreg(Surv(t, one) ~ x1 + x2, s, opt = "nr")
out$weibull_coef <- unname(coef(wb))
out$weibull_score <- max(abs(colSums(wb$gradient)))
for (o in c(FALSE, TRUE)) {
    k <- if (o) "_opg" else ""
    out[[paste0("weibull_23", k)]] <- ht(cmtest(wb, opg = o))
    out[[paste0("weibull_234", k)]] <- ht(cmtest(wb, opg = o, powers = 2:4))
}
out$`_meta` <- list(R = R.version.string, micsr = as.character(packageVersion("micsr")))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "cmtest_reset_micsr.json")
