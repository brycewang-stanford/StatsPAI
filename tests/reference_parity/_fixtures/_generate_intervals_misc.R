# p-values and 95% / 90% limits of R survey fits, for
# test_intervals_misc_parity.py: svyglm (t with degf(design) + 1 - K) and
# svycoxph and svykm (normal), and of stats::arima (confint: normal; no p-value). Data:
# survey_causal_data.csv + survey_causal_surv.csv, scope_ts_data.csv.
# Run from this folder: Rscript _generate_intervals_misc.R
suppressPackageStartupMessages({library(survey); library(survival)})
source("_intervals_dump.R")
d <- cbind(read.csv("survey_causal_data.csv"), read.csv("survey_causal_surv.csv"))
des <- svydesign(~psu, strata = ~stratum, weights = ~w, data = d, nest = TRUE)
f <- svyglm(y ~ d + x1, design = des)
s <- coef(summary(f))
iv_wald("svyglm", s[, 1], s[, 2], s[, 4], confint(f), confint(f, level = 0.90),
        df = f$df.residual)
h <- svycoxph(Surv(time, status) ~ d + x1, design = des)
s <- coef(summary(h))
iv_wald("svycoxph", s[, "coef"], s[, "robust se"], s[, "Pr(>|z|)"],
        confint(h), confint(h, level = 0.90))
# svykm: limits on the log scale with normal quantiles. Its own curve with
# se = TRUE is not the product-limit one, so its confint() is also applied to
# the weighted survfit curve with the svyrecvar variance of its influence.
km_rows <- function(spec, k, at) {
  ci95 <- confint(k, parm = at); ci90 <- confint(k, parm = at, level = 0.90)
  for (i in seq_along(at)) {
    j <- max(which(k$time <= at[i]))
    iv_row(spec, at[i], k$surv[j], k$surv[j] * sqrt(k$varlog[j]), NA,
           ci95[i, 1], ci95[i, 2], ci90[i, 1], ci90[i, 2])
  }
}
km <- svykm(Surv(time, status) ~ 1, design = des, se = TRUE)
at <- unname(quantile(d$time[d$status == 1], c(0.1, 0.25, 0.5, 0.75), type = 1))
km_rows("svykm", km, at)
sf <- survfit(Surv(time, status) ~ 1, data = d, weights = w)
u <- sf$time[sf$n.event > 0 & sf$surv > 0]
infl <- as.matrix(resid(sf, times = u, type = "surv")) * d$w
v <- svyrecvar(infl, des$cluster, des$strata, des$fpc)
s <- summary(sf, times = u)$surv
pl <- structure(list(time = u, surv = s, varlog = diag(as.matrix(v)) / s^2),
                class = "svykm")
km_rows("svykm_product_limit", pl, at)
a <- arima(read.csv("scope_ts_data.csv")$a, order = c(1, 0, 1), method = "CSS",
           optim.control = list(reltol = 1e-15, maxit = 1000))
iv_wald("arima_css", coef(a), sqrt(diag(vcov(a))), rep(NA, length(coef(a))),
        confint(a), confint(a, level = 0.90))
iv_write("intervals_misc_R.csv")
