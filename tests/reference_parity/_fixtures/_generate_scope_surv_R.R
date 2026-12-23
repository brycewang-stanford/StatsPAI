# Reference numbers for test_scope_survival_parity.py (R survival).
# Rscript _generate_scope_surv_R.R   (from this directory)
suppressMessages({library(survival); library(jsonlite)})
options(digits = 17)
d <- read.csv("scope_surv_data.csv")
ctl <- coxph.control(eps = 1e-14, toler.chol = 1e-15, iter.max = 100)
out <- list(meta = list(R = R.version.string, survival = as.character(packageVersion("survival"))))
cox <- list()
# summary() prints the Wald statistic rounded; the fit keeps it in full
tst <- function(v) c(unname(v), 2, unname(pchisq(v, 2, lower.tail = FALSE)))
rec <- function(m, level = 0.95) {
  sm <- summary(m, conf.int = level)
  s <- sm$coefficients
  ci <- confint(m, level = level)
  list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
       p = unname(s[, ncol(s)]), lo = unname(ci[, 1]), hi = unname(ci[, 2]),
       loglik = m$loglik, lr = tst(2 * diff(m$loglik)), wald = tst(m$wald.test), score = tst(m$score))
}
# robust: one row per unit, so cluster = id (coxph wants it with entry times)
forms <- list(plain = Surv(time, event) ~ x1 + x2,
              strata = Surv(time, event) ~ x1 + x2 + strata(st),
              entry = Surv(entry, time, event) ~ x1 + x2,
              entry_strata = Surv(entry, time, event) ~ x1 + x2 + strata(st))
for (ties in c("efron", "breslow")) for (f in names(forms)) {
  k <- function(v) paste(ties, f, v, sep = ".")
  fo <- forms[[f]]
  cox[[k("none.model")]] <- rec(coxph(fo, d, ties = ties, control = ctl))
  cox[[k("none.robust")]] <- rec(coxph(fo, d, ties = ties, cluster = id, control = ctl))
  cox[[k("none.cluster")]] <- rec(coxph(fo, d, ties = ties, cluster = cl, control = ctl))
  cox[[k("fw.model")]] <- rec(coxph(fo, d, ties = ties, weights = fw, robust = FALSE, control = ctl))
  cox[[k("pw.robust")]] <- rec(coxph(fo, d, ties = ties, weights = pw, cluster = id, control = ctl))
  cox[[k("pw.cluster")]] <- rec(coxph(fo, d, ties = ties, weights = pw, cluster = cl, control = ctl))
}
cox[["exact.plain.none.model"]] <- rec(coxph(forms$plain, d, ties = "exact", control = ctl))
cox[["exact.strata.none.model"]] <- rec(coxph(forms$strata, d, ties = "exact", control = ctl))
cox[["efron.plain.none.model.90"]] <- rec(coxph(forms$plain, d, control = ctl), 0.90)
out$cox <- cox

km <- list()
one <- function(s) list(time = s$time, surv = s$surv, se = s$std.err, lo = s$lower, hi = s$upper,
                        strata = if (is.null(s$strata)) NULL else as.character(s$strata))
for (ct in c("plain", "log", "log-log")) for (lev in c(0.95, 0.9)) {
  k <- function(v) paste(ct, lev, v, sep = "|")
  a <- function(fo, ...) one(summary(do.call(survfit, list(fo, data = d, conf.type = ct, conf.int = lev, ...)), censored = TRUE))
  km[[k("plain")]] <- a(Surv(time, event) ~ 1)
  km[[k("group")]] <- a(Surv(time, event) ~ x2)
  km[[k("entry")]] <- a(Surv(entry, time, event) ~ 1)
  km[[k("fw")]] <- a(Surv(time, event) ~ 1, weights = d$fw)
  km[[k("pw")]] <- a(Surv(time, event) ~ 1, weights = d$pw)
  km[[k("cluster")]] <- a(Surv(time, event) ~ 1, cluster = d$cl)
}
out$km <- km

sr <- list()
sctl <- survreg.control(rel.tolerance = 1e-14, maxiter = 200)
srec <- function(m) {
  t <- summary(m)$table
  b <- t[, 1]; s <- t[, if ("(Naive SE)" %in% colnames(t)) 2 else 2]
  list(names = rownames(t), coef = unname(b), se = unname(s), p = unname(t[, "p"]),
       loglik = m$loglik[2],
       lo = unname(confint(m)[, 1]), hi = unname(confint(m)[, 2]))
}
for (ds in c("weibull", "exponential", "lognormal", "loglogistic")) {
  sr[[paste0(ds, ".model")]] <- srec(survreg(Surv(time, event) ~ x1 + x2, d, dist = ds, control = sctl))
}
out$survreg <- sr
write(toJSON(out, digits = 17, auto_unbox = FALSE, null = "null", na = "null"), "scope_surv_R.json")
