#!/usr/bin/env Rscript
# Fits without a constant in R, for sp.qreg, sp.tobit, sp.truncreg, sp.intreg
# and sp.survreg with "- 1" in the formula. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_noconst_R.R
suppressPackageStartupMessages({library(quantreg); library(survival); library(truncreg)})
dir <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(dir, "noconst_data.csv"))
out <- list()
add <- function(case, term, b, se) out[[length(out) + 1]] <<-
  data.frame(case = case, term = term, b = b, se = se)
for (tau in c(0.25, 0.5, 0.8)) for (kind in c("nid", "ker")) {
  s <- summary(rq(y ~ x1 + x2 - 1, tau = tau, data = d), se = kind)$coefficients
  add(sprintf("qreg_%s_%g", kind, tau), rownames(s), s[, 1], s[, 2])
}
s <- summary(rq(y ~ factor(g) + x1 - 1, data = d), se = "nid")$coefficients
add("qreg_factor", rownames(s), s[, 1], s[, 2])
ctl <- survreg.control(rel.tolerance = 1e-14, maxiter = 200)
sv <- function(case, m) {
  k <- length(coef(m)); se <- sqrt(diag(m$var))
  add(case, names(coef(m)), coef(m), se[1:k])
  if (length(se) > k) add(case, "log(sigma)", log(m$scale), se[k + 1])
  add(case, "loglik", m$loglik[length(m$loglik)], NA)
}
lim <- with(d, Surv(ifelse(yc <= 0, NA, yc), ifelse(yc >= 3, NA, yc), type = "interval2"))
sv("tobit", survreg(lim ~ x1 + x2 - 1, d, dist = "gaussian", control = ctl))
sv("tobit_factor", survreg(lim ~ factor(g) + x1 - 1, d, dist = "gaussian", control = ctl))
sv("intreg", survreg(Surv(lo, hi, type = "interval2") ~ x1 + x2 - 1, d,
                     dist = "gaussian", control = ctl))
for (f in c("weibull", "exponential", "lognormal", "loglogistic"))
  sv(paste0("survreg_", f), survreg(Surv(t, event) ~ x1 + x2 - 1, d, dist = f, control = ctl))
sv("survreg_factor", survreg(Surv(t, event) ~ factor(g) + x1 - 1, d, control = ctl))
m <- truncreg(y ~ x1 + x2 - 1, data = d[d$y > 0, ], point = 0, direction = "left",
              method = "NR", tol = 1e-13, gtol = 1e-10, steptol = 1e-14, iterlim = 500)
add("truncreg", names(coef(m)), coef(m), sqrt(diag(vcov(m))))
add("truncreg", "loglik", as.numeric(logLik(m)), NA)
r <- do.call(rbind, out)
r$b <- sprintf("%.17g", r$b); r$se <- sprintf("%.17g", r$se)
write.csv(r, file.path(dir, "noconst_R.csv"), row.names = FALSE, quote = FALSE)
for (p in c("quantreg", "survival", "truncreg")) cat(p, as.character(packageVersion(p)), "\n")
